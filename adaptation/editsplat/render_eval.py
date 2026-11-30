#!/usr/bin/env python
"""Render original vs EditSplat-edited Gaussians at the COLMAP test views, grid image and metrics.json (ours).

Renders with upstream EditSplat's GaussianModel.load_ply + gaussian_renderer.render (kernel-0 rasterizer by default,
es_common.setup_editsplat), black background, native images_4 resolution (779x520), into <out>/renders/:
  gt/ orig/ edited/                     every test view (every 8th view by sorted name, as upstream --eval)
  orig_label{1,0}/ edited_label{1,0}/   label-1 (bulldozer) and label-0 (background) Gaussians alone, both modes.
                                        Edited labels: nearest original Gaussian (cKDTree on xyz) ->
                                        <out>/edited_labels.npy; label-0 Gaussians that the edit did not move keep
                                        their exact position, so they map at distance 0 (labels.label0_kept_exact_frac)
<out>/grid.png   rows = grid views (input views.json grid_views, >= 5), cols = original | edited
                 | label_1 original | label_1 edited | label_0 original | label_0 edited
<out>/metrics.json
  psnr edited vs original render: full / outside / inside the bulldozer mask (Omni3DEdit/data/.../masks, dilated)
  psnr original render vs GT (sanity check of the conversion + renderer), edited vs GT outside the mask
  CLIP ViT-L/14 (openai/clip-vit-large-patch14, offline HF cache): text-image direction similarity
    cos(E_I(edited) - E_I(orig), E_T(target caption) - E_T(source caption)) and cos(E_I(edited), E_T(target))
  run_stats.json (run_bea.py) and the sbatch profile (<out>/profile/edit.time|gpu) when present
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es_common import KITCHEN, load_mask, masked_psnr, setup_editsplat  # noqa: E402

CAPTIONS = {
    "object": ("a photo of a yellow LEGO bulldozer in a kitchen",
               "a photo of a chrome silver metal LEGO bulldozer in a kitchen"),
    "global": ("a photo of a kitchen", "a photo of a kitchen in a snowy winter scene"),
}


def to_u8(t):
    return (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def nn_labels(orig_xyz, orig_labels, xyz):
    from scipy.spatial import cKDTree
    d, i = cKDTree(orig_xyz).query(xyz, k=1, workers=-1)
    return orig_labels[i], d


def make_grid(rows, col_names, row_names, scale=0.5):
    """rows: list of lists of HxWx3 uint8 -> one image with a header row and view names on the left."""
    from PIL import Image, ImageDraw
    h, w = rows[0][0].shape[:2]
    th, tw = int(h * scale), int(w * scale)
    head, left, pad = 28, 110, 4
    W = left + len(col_names) * (tw + pad)
    H = head + len(rows) * (th + pad)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for j, c in enumerate(col_names):
        dr.text((left + j * (tw + pad) + 4, 8), c, fill=(0, 0, 0))
    for r, (row, rn) in enumerate(zip(rows, row_names)):
        y = head + r * (th + pad)
        dr.text((4, y + th // 2 - 6), rn, fill=(0, 0, 0))
        for j, img in enumerate(row):
            canvas.paste(Image.fromarray(img).resize((tw, th), Image.LANCZOS), (left + j * (tw + pad), y))
    return canvas


def clip_scores(images_orig, images_edit, src_caption, tgt_caption, model_id, device):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    dt = torch.float16 if str(device).startswith("cuda") else torch.float32
    model = CLIPModel.from_pretrained(model_id, torch_dtype=dt).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_id)
    with torch.no_grad():
        def img_emb(imgs):
            out = []
            for k in range(0, len(imgs), 16):
                px = proc(images=list(imgs[k:k + 16]), return_tensors="pt")["pixel_values"].to(device, dt)
                out.append(torch.nn.functional.normalize(model.get_image_features(pixel_values=px).float(), dim=-1))
            return torch.cat(out)
        tok = proc(text=[src_caption, tgt_caption], return_tensors="pt", padding=True).to(device)
        te = torch.nn.functional.normalize(model.get_text_features(**tok).float(), dim=-1)
        eo, ee = img_emb(images_orig), img_emb(images_edit)
    d_img = torch.nn.functional.normalize(ee - eo, dim=-1)
    d_txt = torch.nn.functional.normalize(te[1] - te[0], dim=-1)
    direction = (d_img @ d_txt).cpu().numpy()
    sim_edit_tgt = (ee @ te[1]).cpu().numpy()
    sim_orig_tgt = (eo @ te[1]).cpu().numpy()
    sim_edit_src = (ee @ te[0]).cpu().numpy()
    return dict(model=model_id, source_caption=src_caption, target_caption=tgt_caption,
                direction_similarity=float(direction.mean()),
                edited_target_similarity=float(sim_edit_tgt.mean()),
                original_target_similarity=float(sim_orig_tgt.mean()),
                edited_source_similarity=float(sim_edit_src.mean()),
                per_view_direction=[round(float(x), 4) for x in direction])


def finite(x):
    """inf / nan -> "inf" / null so metrics.json stays strict JSON."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return "inf" if x > 0 else None
    return x


def read_profile(out):
    prof = {}
    for tag in ("edit", "eval"):
        t = os.path.join(out, "profile", f"{tag}.time")
        g = os.path.join(out, "profile", f"{tag}.gpu")
        if os.path.exists(t):
            for line in open(t):
                if "Maximum resident set size" in line:
                    prof[f"{tag}_peak_rss_gib"] = round(int(line.split(":")[-1]) / 2**20, 2)
                if "Elapsed (wall clock)" in line:
                    prof[f"{tag}_wall"] = line.split("):")[-1].strip()
        if os.path.exists(g):
            vals = [float(x) for x in open(g).read().split() if x.replace(".", "", 1).isdigit()]
            if vals:
                prof[f"{tag}_peak_gpu_mib_nvidia_smi"] = max(vals)
    return prof


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="run dir of run_bea.py (edited.ply, run_stats.json)")
    ap.add_argument("--mode", choices=["object", "global"], required=True)
    ap.add_argument("--input_dir", default=KITCHEN["input_dir"])
    ap.add_argument("--orig_ply", default=KITCHEN["ply"])
    ap.add_argument("--edited_ply", default=None, help="default <out>/edited.ply")
    ap.add_argument("--mask_dir", default=KITCHEN["mask_dir"])
    ap.add_argument("--raster", choices=["k0", "inria"], default="k0")
    ap.add_argument("--label_id", type=int, default=1)
    ap.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--src_caption", default=None)
    ap.add_argument("--tgt_caption", default=None)
    ap.add_argument("--no_clip", action="store_true")
    ap.add_argument("--max_views", type=int, default=0, help="limit the number of test views (0 = all)")
    args = ap.parse_args()
    t0 = time.time()
    setup_editsplat(args.raster)
    import torch
    from PIL import Image
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from scene.gaussian_model import GaussianModel
    from utils.camera_utils import cameraList_from_camInfos
    from gaussian_renderer import render

    views = json.load(open(os.path.join(args.input_dir, "views.json")))
    scene_dir = os.path.join(args.input_dir, "scene")
    info = sceneLoadTypeCallbacks["Colmap"](scene_dir, views["images"], True)
    test_infos = info.test_cameras
    if args.max_views:
        keep = set(views["grid_views"])
        rest = [c for c in test_infos if c.image_name not in keep]
        test_infos = [c for c in test_infos if c.image_name in keep] + rest[:max(0, args.max_views - len(keep))]
    cams = cameraList_from_camInfos(test_infos, 1.0, argparse.Namespace(resolution=1, data_device="cpu"))
    names = [c.image_name for c in cams]
    edited_ply = args.edited_ply or os.path.join(args.out, "edited.ply")

    pipe = argparse.Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    bg = torch.zeros(3, device="cuda")
    g_orig, g_edit = GaussianModel(3), GaussianModel(3)
    g_orig.load_ply(args.orig_ply)
    g_edit.load_ply(os.path.realpath(edited_ply))
    lab_orig = np.load(os.path.join(args.input_dir, "labels.npy"))
    assert lab_orig.shape[0] == g_orig._xyz.shape[0]
    lab_edit, dist = nn_labels(g_orig._xyz.detach().cpu().numpy(), lab_orig, g_edit._xyz.detach().cpu().numpy())
    np.save(os.path.join(args.out, "edited_labels.npy"), lab_edit.astype(np.int8))
    # background check: fraction of original non-label Gaussians whose exact position survives in the edited PLY
    # (object mode with --agt gate/label should give 1.0: background frozen, never pruned)
    from scipy.spatial import cKDTree
    bg_xyz = g_orig._xyz.detach().cpu().numpy()[lab_orig != args.label_id]
    d_bg, _ = cKDTree(g_edit._xyz.detach().cpu().numpy()).query(bg_xyz, k=1, workers=-1)
    label_stats = dict(
        n_orig=int(lab_orig.shape[0]), n_edited=int(lab_edit.shape[0]),
        label1_orig=int((lab_orig == args.label_id).sum()), label1_edited_nn=int((lab_edit == args.label_id).sum()),
        nn_dist_median=float(np.median(dist)), nn_dist_p99=float(np.percentile(dist, 99)),
        frac_exact_position=float((dist == 0).mean()),
        label0_kept_exact_frac=float((d_bg == 0).mean()))
    # label 1 and label 0 alone (CLAUDE.md: show label 0 and label 1 alone), before and after, in both modes
    subsets = {"orig_label1": (g_orig, lab_orig == args.label_id), "edited_label1": (g_edit, lab_edit == args.label_id),
               "orig_label0": (g_orig, lab_orig != args.label_id), "edited_label0": (g_edit, lab_edit != args.label_id)}

    def draw(g, cam, sel=None):
        if sel is not None:
            g.mask, g.localize = torch.from_numpy(sel).cuda(), True
        try:
            return render(cam, g, pipe, bg)["render"]
        finally:
            g.localize = False

    rdir = os.path.join(args.out, "renders")
    for d in ["gt", "orig", "edited"] + list(subsets):
        os.makedirs(os.path.join(rdir, d), exist_ok=True)
    per_view, imgs = {}, {k: {} for k in ["orig", "edited"] + list(subsets)}
    size_wh = None
    with torch.no_grad():
        for cam in cams:
            n = cam.image_name
            ro, re_ = draw(g_orig, cam), draw(g_edit, cam)
            gt = cam.original_image
            o, e, gtu = to_u8(ro), to_u8(re_), to_u8(gt)
            size_wh = (o.shape[1], o.shape[0])
            Image.fromarray(gtu).save(os.path.join(rdir, "gt", f"{n}.png"))
            Image.fromarray(o).save(os.path.join(rdir, "orig", f"{n}.png"))
            Image.fromarray(e).save(os.path.join(rdir, "edited", f"{n}.png"))
            imgs["orig"][n], imgs["edited"][n] = o, e
            for k, (g, sel) in subsets.items():
                s = to_u8(draw(g, cam, sel))
                Image.fromarray(s).save(os.path.join(rdir, k, f"{n}.png"))
                imgs[k][n] = s
            of, ef, gf = o / 255.0, e / 255.0, gtu / 255.0
            m = None
            mp = os.path.join(args.mask_dir, f"{n}.png")
            if os.path.exists(mp):
                m = load_mask(args.mask_dir, n, size_wh)
            pv = dict(psnr_edit_vs_orig=masked_psnr(ef, of), psnr_orig_vs_gt=masked_psnr(of, gf),
                      psnr_edit_vs_gt=masked_psnr(ef, gf))
            if m is not None:
                pv.update(mask_fraction=round(float(m.mean()), 4),
                          psnr_edit_vs_orig_outside_mask=masked_psnr(ef, of, ~m),
                          psnr_edit_vs_orig_inside_mask=masked_psnr(ef, of, m),
                          psnr_edit_vs_gt_outside_mask=masked_psnr(ef, gf, ~m),
                          psnr_orig_vs_gt_outside_mask=masked_psnr(of, gf, ~m))
            per_view[n] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pv.items()}
            print(f"[eval] {n}: {per_view[n]}", flush=True)

    def mean(key):  # over finite values; "inf" only if every view is identical
        raw = [v[key] for v in per_view.values() if v.get(key) is not None]
        vals = [x for x in raw if np.isfinite(x)]
        return round(float(np.mean(vals)), 4) if vals else ("inf" if raw else None)
    keys = sorted({k for v in per_view.values() for k in v if k.startswith("psnr") or k == "mask_fraction"})
    means = {k: mean(k) for k in keys}

    grid_views = [v for v in views["grid_views"] if v in imgs["orig"]] or names[:6]
    cols = ["original", "edited", "label_1 original", "label_1 edited", "label_0 original", "label_0 edited"]
    rows = [[imgs["orig"][v], imgs["edited"][v]] + [imgs[k][v] for k in subsets] for v in grid_views]
    make_grid(rows, cols, grid_views).save(os.path.join(args.out, "grid.png"))

    clip = None
    if not args.no_clip:
        src, tgt = CAPTIONS[args.mode]
        clip = clip_scores([imgs["orig"][n] for n in names], [imgs["edited"][n] for n in names],
                           args.src_caption or src, args.tgt_caption or tgt, args.clip_model, "cuda")
        print(f"[eval] CLIP direction {clip['direction_similarity']:.4f}, "
              f"edited-target {clip['edited_target_similarity']:.4f} (original {clip['original_target_similarity']:.4f})")

    run_stats = None
    rs = os.path.join(args.out, "run_stats.json")
    if os.path.exists(rs):
        run_stats = json.load(open(rs))
    metrics = dict(
        method="EditSplat (CVPR 2025, kuai-lab/cvpr25_EditSplat@631f266)", scene="mip360 kitchen", mode=args.mode,
        edited_ply=os.path.realpath(edited_ply), orig_ply=args.orig_ply, raster=args.raster,
        n_views=len(names), views=names, grid_views=grid_views, mean=means, clip=clip, labels=label_stats,
        gaussians=dict(orig=int(g_orig._xyz.shape[0]), edited=int(g_edit._xyz.shape[0])),
        run=run_stats, profile=read_profile(args.out), eval_seconds=round(time.time() - t0, 1),
        mask_dir=args.mask_dir, per_view=per_view)
    json.dump(finite(metrics), open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: metrics[k] for k in ("mode", "n_views", "mean", "gaussians", "labels")}, indent=1))
    if clip:
        print(json.dumps({k: v for k, v in clip.items() if k != "per_view_direction"}, indent=1))


if __name__ == "__main__":
    main()
