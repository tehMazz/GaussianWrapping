"""Object completion, wedge hold-out evaluation (GW env): the completed side against the views it was hidden from.

    python gaussian_wrapping/completion_eval.py -m <full model> --iteration N --label k --prep <prep dir> \
        --completed <completed model dir> [--out <json>]

completion_prepare.py --holdout_width W ignored the train cameras in an azimuth wedge, so the side they saw was
"never observed" and was completed from the remaining views only. Here, on those held-out cameras, label k alone
(white background) is rendered from
    reference      the full model (trained on every view: the best available ground truth of that side),
    observed-only  the full model minus the closure Gaussians (label k, seen < tau without the wedge),
    completed      the completion result (completion_gs.py),
and PSNR / LPIPS (on the union of the reference and prediction masks' bounding box) and mask IoU (alpha > 0.5)
are reported against the reference. Writes <out> (default <completed>/eval_heldout.json) and
<completed>/eval_heldout.jpg (reference | observed-only | completed per held-out view).
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
sys.path.insert(0, BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'submodules'))

import copy

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from beags.common import load_model, parse_args
from completion.gw_utils import keep_rows
from gaussian_renderer.beags_api import render_labels
from lpipsPyTorch import lpips
from scene import GaussianModel
from utils.system_utils import searchForMaxIteration


def add_args(parser):
    parser.add_argument("--label", type=int, required=True)
    parser.add_argument("--prep", required=True)
    parser.add_argument("--completed", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--max_views", type=int, default=8, help="views in the jpg grid (metrics use all)")


def load_ply_model(model_dir, sh_degree):
    pc = os.path.join(model_dir, "point_cloud")
    it = searchForMaxIteration(pc)
    g = GaussianModel(sh_degree, use_radegs_densification=True)
    g.load_ply(os.path.join(pc, f"iteration_{it}", "point_cloud.ply"))
    return g


@torch.no_grad()
def render_k(cam, g, pipe, k):
    out = render_labels(cam, g, pipe, torch.ones(3, device="cuda"), mask=g.labels == k)
    return out["render"].clamp(0, 1), out["alpha"][0]


def scores(pred, a_pred, ref, a_ref):
    m_ref, m_pred = a_ref > 0.5, a_pred > 0.5
    union = m_ref | m_pred
    iou = float((m_ref & m_pred).sum() / union.sum().clamp_min(1))
    ys, xs = torch.nonzero(union, as_tuple=True)
    if len(ys) == 0:
        return {"psnr": float("nan"), "lpips": float("nan"), "iou": iou}
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    p, r = pred[:, y0:y1, x0:x1], ref[:, y0:y1, x0:x1]
    psnr = float(-10 * torch.log10(F.mse_loss(p, r).clamp_min(1e-10)))
    lp = float(lpips(p[None], r[None], net_type="vgg")) if min(y1 - y0, x1 - x0) >= 32 else float("nan")
    return {"psnr": psnr, "lpips": lp, "iou": iou}


def main():
    dataset, pipe, opt, args = parse_args("Object completion: wedge hold-out evaluation", add_args)
    scene, full = load_model(dataset, args.iteration, with_labels=True)
    k = args.label
    with open(os.path.join(args.prep, "object.json")) as f:
        heldout = set(json.load(f)["stats"].get("heldout", []))
    assert heldout, "prep was made without --holdout_width: nothing to evaluate"
    cams = [c for c in scene.getTrainCameras() if c.image_name in heldout]
    seen = torch.load(os.path.join(args.prep, "seen.pt"))
    observed_only = copy.copy(full)
    observed_only.extras = dict(full.extras)
    keep_rows(observed_only, ~seen["closure"].cuda())
    completed = load_ply_model(args.completed, dataset.sh_degree)

    models = {"observed_only": observed_only, "completed": completed}
    per_view, grid = {n: [] for n in models}, []
    for i, cam in enumerate(cams):
        ref, a_ref = render_k(cam, full, pipe, k)
        row = [ref]
        for name, g in models.items():
            img, a = render_k(cam, g, pipe, k)
            per_view[name].append(scores(img, a, ref, a_ref))
            row.append(img)
        if i < args.max_views:
            grid.append(F.interpolate(torch.cat(row, 2)[None], scale_factor=0.5, mode="area")[0].cpu())
    summary = {name: {m: float(np.nanmean([v[m] for v in vals])) for m in ("psnr", "lpips", "iou")}
               for name, vals in per_view.items()}
    out = args.out or os.path.join(args.completed, "eval_heldout.json")
    with open(out, "w") as f:
        json.dump({"label": k, "heldout_views": len(cams), "summary": summary, "per_view": per_view}, f, indent=1)
    if grid:
        w = min(g.shape[2] for g in grid)
        torchvision.utils.save_image(torch.cat([g[:, :, :w] for g in grid], 1),
                                     os.path.join(args.completed, "eval_heldout.jpg"))
    for name, s in summary.items():
        print(f"[EVAL] {name:14s} PSNR {s['psnr']:.2f}  LPIPS {s['lpips']:.4f}  IoU {s['iou']:.4f}  "
              f"({len(cams)} held-out views)")


if __name__ == "__main__":
    main()
