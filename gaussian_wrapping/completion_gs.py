"""Gaussian-native object completion, merge step (GW env): generated Gaussians into the GW + BEA-GS model.

    python gaussian_wrapping/completion_gs.py -m <model> --iteration N --label k --prep <prep dir> \
        --gen <dir with gen_gs.npz> --out <completed model dir> [--refit_iters 500] [--keep_closure] \
        [--gen_file gen_gs.npz] [--select unknown|notknown|given]

1. Observed label-k Gaussians (prep seen.pt) are copied unchanged; the closure ones (label k, seen < tau: GW's guess
   of the never-seen side) are removed unless --keep_closure.
2. Generated Gaussians (completion/trellis_complete.py, world frame) are kept only in never-observed voxels: not
   known dilated by --seam_vox, not free, not other, opacity >= --min_opacity (--select unknown); or all of them
   (--select given: the union arm, completion/union.py, already chose them); --select notknown (arm 2a-noempty, with
   --gen_file gen_gs_noempty.npz): every generated Gaussian not in known dilated by --seam_vox and not in other,
   opacity >= --min_opacity (free / outside voxels no longer veto).
3. Colour match: a per-channel moment-matching map (generated -> observed SH0 colour) fitted on generated Gaussians within
   --band_vox voxels of the observed part and their nearest observed label-k Gaussian, applied to all generated.
4. GW conversion: 3D filter computed for the new rows (train cameras); scale and opacity un-baked so the filtered
   Gaussian matches the generated one; f_rest = 0; label k; other per-Gaussian fields from the nearest observed
   label-k Gaussian.
5. Refit (--refit_iters): L1 + D-SSIM on the train views, gradients on the new rows only (colour, opacity), so
   generated Gaussians that show where the photos see something else fade; every other row stays bit-identical.
Writes <out>/point_cloud/iteration_<N>/{point_cloud.ply, labels.pt} (+ cfg_args, cameras.json: a GW model dir),
<out>/completion.json, <out>/orbit/{before,after}_<view>.png (label k alone) and <out>/orbit_grid.jpg.
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
sys.path.insert(0, BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'submodules'))

from random import randint

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from fused_ssim import fused_ssim
from scipy.spatial import cKDTree

from beags.common import load_model, parse_args
from completion.frame import ObjectFrame, dilate, load_grids, lookup
from completion.gw_utils import (PARAMS, append_rows, keep_rows, orbit_cameras, rgb_to_sh0, save_model, sh0_to_rgb)
from gaussian_renderer.beags_api import render_labels
from utils.general_utils import inverse_sigmoid


def add_args(parser):
    parser.add_argument("--label", type=int, required=True)
    parser.add_argument("--prep", required=True)
    parser.add_argument("--gen", required=True, help="dir with gen_gs.npz (or --gen_file)")
    parser.add_argument("--gen_file", default="gen_gs.npz",
                        help="file name in --gen, e.g. gen_gs_noempty.npz (trellis_complete.py --no_empty)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep_closure", action="store_true")
    parser.add_argument("--seam_vox", type=int, default=1)
    parser.add_argument("--band_vox", type=int, default=4)
    parser.add_argument("--min_opacity", type=float, default=0.05)
    parser.add_argument("--select", choices=("unknown", "notknown", "given"), default="unknown",
                        help="unknown: keep generated Gaussians in never-observed voxels (step 2); notknown: keep those "
                             "not near known and not in other (free / outside allowed: arm 2a-noempty); given: keep "
                             "every row of gen_gs.npz (opacity >= --min_opacity), already selected by completion/union.py")
    parser.add_argument("--no_colour_match", action="store_true")
    parser.add_argument("--filter_cap", type=float, default=None,
                        help="cap the new rows' 3D filter at this x their thinnest axis (0.25: thin generated Gaussians "
                             "keep their opacity; default: the train cameras' filter as it is)")
    parser.add_argument("--refit_iters", type=int, default=500)
    parser.add_argument("--refit_lr_dc", type=float, default=0.0025)
    parser.add_argument("--refit_lr_opacity", type=float, default=0.025)


def colour_match(gen_rgb, gen_p, obs_rgb, obs_p, near):
    """per-channel moment match a * x + b (a = std ratio clamped to [1/3, 3]) on the band pairs (generated Gaussian,
    nearest observed one), applied to all generated colours; identity if < 50 pairs."""
    if near.sum() < 50:
        return gen_rgb, None
    _, j = cKDTree(obs_p).query(gen_p[near])
    x, y = gen_rgb[near], obs_rgb[j]
    a = np.clip(y.std(0) / np.maximum(x.std(0), 1e-6), 1 / 3, 3)
    b = y.mean(0) - a * x.mean(0)
    return np.clip(gen_rgb * a + b, 0, 1), [(float(ai), float(bi)) for ai, bi in zip(a, b)]


def append_generated(gaussians, xyz, scale, rot, opa, rgb, obs_idx, obs_xyz, train, label, filter_cap=None):
    """Appends generated Gaussians (world frame, activated scale / opacity, rgb) as GW rows with label `label`: 3D
    filter from the train cameras, scale and opacity un-baked so the filtered Gaussian matches the generated one,
    f_rest = 0, other per-Gaussian fields from the nearest of obs_idx (world positions obs_xyz).
    filter_cap: the new rows' filter is at most filter_cap x their thinnest axis. Without it a Gaussian thinner than
    the filter (a surfel, a dense generator's small Gaussians) is fattened to the filter's width and keeps only
    thin / filter of its opacity, which the stored opacity (capped at 0.995) cannot give back: a see-through shell
    (gen7 merge probe: MV-SAM3D on blue_sofa kept a median 0.245 of its opacity)."""
    _, nearest = cKDTree(obs_xyz).query(xyz)
    parent = obs_idx[torch.from_numpy(nearest).cuda()]
    n_old = gaussians._xyz.shape[0]
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device="cuda")  # noqa: E731
    new = {"_xyz": t(xyz), "_features_dc": rgb_to_sh0(t(rgb))[:, None],
           "_features_rest": torch.zeros((len(xyz),) + tuple(gaussians._features_rest.shape[1:]), device="cuda"),
           "_rotation": t(rot), "_scaling": torch.zeros((len(xyz), 3), device="cuda"),
           "_opacity": torch.zeros((len(xyz), 1), device="cuda"), "filter_3D": torch.zeros((len(xyz), 1), device="cuda")}
    append_rows(gaussians, new, parent)
    old_filter = gaussians.filter_3D[:n_old].clone()
    with torch.no_grad():
        gaussians.compute_3D_filter(train)
        s_t, o_t = t(scale), t(opa)[:, None]
        f = gaussians.filter_3D[n_old:]
        if filter_cap is not None:
            f = torch.minimum(f, filter_cap * s_t.min(1, keepdim=True).values)
            gaussians.filter_3D[n_old:] = f
        gaussians.filter_3D[:n_old] = old_filter
        raw = torch.sqrt(torch.clamp(s_t ** 2 - f ** 2, min=(0.3 * s_t) ** 2))
        coef_f = torch.sqrt(torch.prod(raw ** 2, 1, keepdim=True) / torch.prod(raw ** 2 + f ** 2, 1, keepdim=True))
        gaussians._scaling[n_old:] = torch.log(raw)
        gaussians._opacity[n_old:] = inverse_sigmoid(torch.clamp(o_t / coef_f, 1e-4, 0.995))
        gaussians.labels[n_old:] = label
        # a Gaussian thinner than the filter cannot keep its opacity (the stored one is capped at 0.995): say how many
        ratio = torch.sigmoid(gaussians._opacity[n_old:]) * coef_f / o_t.clamp_min(1e-6)
        print(f"[INFO] 3D filter on the {len(xyz)} new rows: opacity after / before the filter, median "
              f"{ratio.median().item():.3f}, below 0.5 on {(ratio < 0.5).float().mean().item():.1%} of them", flush=True)


def select_generated(gen, p, grids, mode="unknown", seam_vox=1, min_opacity=0.05):
    """rows of gen_gs.npz to merge: `unknown` = in never-observed voxels more than seam_vox from known; `notknown` =
    more than seam_vox from known and not in other (free / outside allowed); `given` = all (completion/union.py
    selected them); all with opacity >= min_opacity. Points beyond the object cube are dropped (unknown, notknown)."""
    sel = gen["opacity"] >= min_opacity
    if mode == "unknown":
        sel &= lookup(grids["unknown"] & ~dilate(grids["known"], seam_vox), p)
    elif mode == "notknown":
        sel &= lookup(~dilate(grids["known"], seam_vox) & ~grids["other"], p)
    elif mode != "given":
        raise ValueError(f"select mode {mode}: unknown, notknown or given")
    return sel


@torch.no_grad()
def render_orbits(gaussians, pipe, cams, mask, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    white = torch.ones(3, device="cuda")
    imgs = []
    for name, cam in cams:
        img = render_labels(cam, gaussians, pipe, white, mask=mask)["render"].clamp(0, 1)
        torchvision.utils.save_image(img, os.path.join(out_dir, f"{tag}_{name}.png"))
        imgs.append(img)
    return imgs


def main():
    dataset, pipe, opt, args = parse_args("Object completion: Gaussian merge", add_args)
    scene, gaussians = load_model(dataset, args.iteration, with_labels=True)
    train = list(scene.getTrainCameras())
    k = args.label
    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
    grids = load_grids(os.path.join(args.prep, "grids.npz"))
    seen = torch.load(os.path.join(args.prep, "seen.pt"))
    n0 = gaussians._xyz.shape[0]
    assert seen["labels"].shape[0] == n0 and torch.equal(seen["labels"].cuda(), gaussians.labels.int()), \
        "prep was made on another model / iteration"
    observed, closure = seen["observed"].cuda(), seen["closure"].cuda()
    assert not gaussians.use_unbounded_opacity, "the scale / opacity un-bake assumes sigmoid opacity with the 3D filter"
    with open(os.path.join(args.prep, "object.json")) as f:
        heldout = set(json.load(f)["stats"].get("heldout", []))
    fit_cams = [c for c in train if c.image_name not in heldout]  # the wedge hold-out stays unseen by the refit
    cams = orbit_cameras(frame, train[0], train)
    before = render_orbits(gaussians, pipe, cams, gaussians.labels == k, os.path.join(args.out, "orbit"), "before")

    # 1. closure out
    if not args.keep_closure:
        keep_rows(gaussians, ~closure)
        observed = observed[~closure]
    # 2. generated Gaussians in never-observed voxels
    gen = np.load(os.path.join(args.gen, args.gen_file))
    p = frame.to_obj(gen["xyz"])
    sel = select_generated(gen, p, grids, args.select, args.seam_vox, args.min_opacity)
    print(f"[INFO] generated: {len(p)} Gaussians, {sel.sum()} kept (--select {args.select})")
    assert sel.any(), f"no generated Gaussian kept (--select {args.select})"
    xyz = gen["xyz"][sel].astype(np.float64)
    scale, rot, opa = gen["scale"][sel], gen["rotation"][sel], gen["opacity"][sel]
    rgb = np.clip(sh0_to_rgb(gen["f_dc"][sel]), 0, 1)

    # 3. colour match on the seam band
    obs_idx = torch.nonzero(observed & (gaussians.labels == k)).squeeze(1)
    obs_xyz = gaussians.get_xyz[obs_idx].detach().double().cpu().numpy()
    obs_rgb = np.clip(sh0_to_rgb(gaussians._features_dc[obs_idx, 0].detach().cpu().numpy()), 0, 1)
    band = lookup(dilate(grids["known"], args.band_vox), frame.to_obj(xyz))
    coef = None
    if not args.no_colour_match:
        rgb, coef = colour_match(rgb, xyz, obs_rgb, obs_xyz, band)

    # 4. GW rows: filter, un-baked scale / opacity, parents = nearest observed label-k Gaussian
    n_old = gaussians._xyz.shape[0]
    append_generated(gaussians, xyz, scale, rot, opa, rgb, obs_idx, obs_xyz, train, k, args.filter_cap)
    is_new = torch.zeros(gaussians._xyz.shape[0], dtype=torch.bool, device="cuda")
    is_new[n_old:] = True

    # 5. refit of the new rows (colour, opacity) on the train views
    snapshot = {n: getattr(gaussians, n)[:n_old].detach().clone() for n in ("_features_dc", "_opacity")}
    if args.refit_iters > 0:
        for n in PARAMS:
            prm = getattr(gaussians, n, None)
            if isinstance(prm, torch.Tensor) and prm.requires_grad:
                prm.requires_grad_(False)
        params = [gaussians._features_dc, gaussians._opacity]
        for prm in params:
            prm.requires_grad_(True)
            prm.register_hook(lambda g: g * is_new.view(-1, *([1] * (g.dim() - 1))).to(g))
        optim = torch.optim.Adam([{"params": [gaussians._features_dc], "lr": args.refit_lr_dc},
                                  {"params": [gaussians._opacity], "lr": args.refit_lr_opacity}], eps=1e-15)
        bg = torch.zeros(3, device="cuda")
        for it in range(args.refit_iters):
            cam = fit_cams[randint(0, len(fit_cams) - 1)]
            img = render_labels(cam, gaussians, pipe, bg)["render"]
            gt = cam.original_image.cuda()[:3]
            loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1 - fused_ssim(img[None], gt[None]))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            if it % 100 == 0:
                print(f"[REFIT] it {it}: loss {loss.item():.4f}", flush=True)
        for prm in params:
            prm.requires_grad_(False)
    for n, v in snapshot.items():  # the hook zeroes their gradients, Adam leaves them: checked, not assumed
        assert torch.equal(getattr(gaussians, n)[:n_old].detach(), v), f"{n} of an existing Gaussian changed"

    it_out = args.iteration if args.iteration > 0 else scene.loaded_iter
    save_model(gaussians, dataset.model_path, args.out, it_out)
    after = render_orbits(gaussians, pipe, cams, gaussians.labels == k, os.path.join(args.out, "orbit"), "after")
    rows = [torch.cat([b, a], 1) for b, a in zip(before, after)]  # before over after, per orbit view
    grid = torch.cat([torch.cat(rows[i:i + 4], 2) for i in range(0, len(rows), 4)], 1)
    torchvision.utils.save_image(F.interpolate(grid[None], scale_factor=0.5, mode="area")[0],
                                 os.path.join(args.out, "orbit_grid.jpg"))
    info = {"label": k, "gaussians_before": n0, "closure_removed": 0 if args.keep_closure else int(closure.sum()),
            "generated": int(len(p)), "added": int(len(xyz)), "band_pairs": int(band.sum()), "colour_affine": coef,
            "refit_iters": args.refit_iters, "gaussians_after": int(gaussians._xyz.shape[0]),
            "iteration": it_out, "gen": os.path.abspath(args.gen)}
    if args.filter_cap is not None:
        info["filter_cap"] = args.filter_cap
    if args.select == "notknown" or args.gen_file != "gen_gs.npz":  # default runs keep today's completion.json keys
        info.update(gen_file=args.gen_file, select=args.select)
    with open(os.path.join(args.out, "completion.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[INFO] {info['added']} Gaussians added, {info['closure_removed']} closure removed -> {args.out}")


if __name__ == "__main__":
    main()
