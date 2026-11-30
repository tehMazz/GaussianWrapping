#!/usr/bin/env python
"""Convert our kitchen into EditSplat's input format (ours). CPU only; runs on the login node in ~1 min.

EditSplat (run_editing.py) needs
  -s <COLMAP dir> -i <image folder>      : upstream readColmapSceneInfo (sorted names, every 8th view held out)
  --source_checkpoint chkpnt30000.pth   : (GaussianModel.capture() tuple, 30000), normally from Inria train.py
We write, under --out (default output/editsplat/kitchen/input):
  scene/{images_4 -> <source>/images_4, sparse/0/* -> <source>/sparse/0/*}  symlinks, so upstream never writes
                                          into the dataset (it creates sparse/0/points3D.ply when missing)
  chkpnt30000.pth   our GW Gaussians (export_beags/point_cloud.ply: Inria PLY, 3D filter baked) as the capture tuple:
                    raw params as nn.Parameter (device --device, default cpu; run_bea.py loads it with
                    map_location=cuda), max_radii2D / grad accum / denom = 0, a fresh Adam state_dict with
                    upstream training_setup's param groups and learning rates, spatial_lr_scale = scene.cameras_extent
                    (getNerfppNorm over the train cameras, as Scene() computes it)
  labels.npy        BEA-GS label per Gaussian (int8, same order as the PLY / checkpoint), from labels.pt next to the
                    GW model; checked against export_beags/label_1.ply (same xyz, same order)
  views.json        train / test names, extent, image size, per-test-view bulldozer mask fraction, grid views
  conversion_info.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es_common import KITCHEN, ES_ROOT, colmap_split, load_mask, pick_grid_views, read_inria_ply  # noqa: E402


def build_capture(g, spatial_lr_scale, device="cpu"):
    """GaussianModel.capture() tuple for Inria PLY arrays g (read_inria_ply), as upstream restore() expects."""
    import torch
    from torch import nn
    if ES_ROOT not in sys.path:
        sys.path.insert(0, ES_ROOT)
    from argparse import ArgumentParser
    from arguments import OptimizationParams  # upstream, pure python
    p = ArgumentParser()
    op = OptimizationParams(p)
    opt = op.extract(p.parse_args([]))

    def P(a):
        return nn.Parameter(torch.tensor(a, dtype=torch.float32, device=device).contiguous().requires_grad_(True))

    n = g["xyz"].shape[0]
    xyz = P(g["xyz"])
    f_dc = P(g["f_dc"][:, None, :])                                   # (N, 1, 3)
    f_rest = P(g["f_rest"].reshape(n, 3, -1).transpose(0, 2, 1))      # (N, 15, 3), as load_ply
    opacity = P(g["opacity"])
    scaling = P(g["scale"])
    rotation = P(g["rot"])
    # upstream GaussianModel.training_setup param groups (lr values are restored by optimizer.load_state_dict)
    groups = [
        {"params": [xyz], "lr": opt.position_lr_init * spatial_lr_scale, "name": "xyz"},
        {"params": [f_dc], "lr": opt.feature_lr, "name": "f_dc"},
        {"params": [f_rest], "lr": opt.feature_lr / 20.0, "name": "f_rest"},
        {"params": [opacity], "lr": opt.opacity_lr, "name": "opacity"},
        {"params": [scaling], "lr": opt.scaling_lr, "name": "scaling"},
        {"params": [rotation], "lr": opt.rotation_lr, "name": "rotation"},
    ]
    adam = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
    zeros = lambda *s: torch.zeros(s, device=device)  # noqa: E731
    return (g["sh_degree"], xyz, f_dc, f_rest, scaling, rotation, opacity,
            zeros(n), zeros(n, 1), zeros(n, 1), adam.state_dict(), spatial_lr_scale)


def link_scene(source, images, scene_dir):
    os.makedirs(os.path.join(scene_dir, "sparse/0"), exist_ok=True)
    pairs = [(os.path.join(source, images), os.path.join(scene_dir, images))]
    for f in sorted(os.listdir(os.path.join(source, "sparse/0"))):
        pairs.append((os.path.join(source, "sparse/0", f), os.path.join(scene_dir, "sparse/0", f)))
    for src, dst in pairs:
        if os.path.islink(dst) and os.readlink(dst) == src:
            continue
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)


def align_labels(labels_path, n, label_ply, xyz):
    """labels.pt (GW model order) -> int8 (N,); verify label_1.ply == xyz[labels == 1] (same order)."""
    import torch
    labels = torch.load(labels_path, map_location="cpu")
    labels = (labels.numpy() if hasattr(labels, "numpy") else np.asarray(labels)).astype(np.int64).reshape(-1)
    assert labels.shape[0] == n, f"labels {labels.shape[0]} != Gaussians {n}"
    check = None
    if label_ply and os.path.exists(label_ply):
        l1 = read_inria_ply(label_ply)["xyz"]
        sel = xyz[labels == 1]
        check = dict(label_ply=label_ply, n_label_ply=int(l1.shape[0]),
                     same_order_xyz=bool(l1.shape == sel.shape and np.array_equal(l1, sel)))
        assert check["same_order_xyz"], f"label_1.ply does not match labels.pt == 1 ({l1.shape} vs {sel.shape})"
    return labels.astype(np.int8), check


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=KITCHEN["source"])
    ap.add_argument("--images", default=KITCHEN["images"])
    ap.add_argument("--ply", default=KITCHEN["ply"])
    ap.add_argument("--labels", default=KITCHEN["labels"])
    ap.add_argument("--label_ply", default=KITCHEN["label_ply"])
    ap.add_argument("--mask_dir", default=KITCHEN["mask_dir"])
    ap.add_argument("--out", default=KITCHEN["input_dir"])
    ap.add_argument("--iteration", type=int, default=30000, help="iteration stored in the checkpoint (upstream: 30000)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n_grid", type=int, default=6)
    ap.add_argument("--skip_ckpt", action="store_true", help="only scene links / labels / views.json")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)

    scene_dir = os.path.join(args.out, "scene")
    link_scene(args.source, args.images, scene_dir)
    split = colmap_split(scene_dir, args.images)
    print(f"[prepare] {len(split['names'])} views: {len(split['train'])} train / {len(split['test'])} test, "
          f"extent {split['extent']:.4f}, image size {split['size']}")

    g = read_inria_ply(args.ply)
    n = g["xyz"].shape[0]
    print(f"[prepare] {args.ply}: {n} Gaussians, SH degree {g['sh_degree']}")
    labels, check = align_labels(args.labels, n, args.label_ply, g["xyz"])
    np.save(os.path.join(args.out, "labels.npy"), labels)
    counts = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    print(f"[prepare] labels {counts}; label_1.ply check: {check}")

    ckpt = os.path.join(args.out, f"chkpnt{args.iteration}.pth")
    if not args.skip_ckpt:
        import torch
        cap = build_capture(g, split["extent"], args.device)
        torch.save((cap, args.iteration), ckpt)
        print(f"[prepare] wrote {ckpt} ({os.path.getsize(ckpt) / 1e6:.1f} MB)")

    mask_frac = {}
    if args.mask_dir and os.path.isdir(args.mask_dir):
        for v in split["test"]:
            p = os.path.join(args.mask_dir, f"{v}.png")
            if os.path.exists(p):
                mask_frac[v] = round(float(load_mask(args.mask_dir, v, split["size"]).mean()), 5)
    grid = pick_grid_views(split["test"], mask_frac, args.n_grid)
    views = dict(source=args.source, images=args.images, train=split["train"], test=split["test"],
                 extent=split["extent"], size_wh=list(split["size"]), test_mask_fraction=mask_frac, grid_views=grid)
    json.dump(views, open(os.path.join(args.out, "views.json"), "w"), indent=1)
    info = dict(ply=args.ply, n_gaussians=n, sh_degree=g["sh_degree"], labels=args.labels, label_counts=counts,
                label_check=check, checkpoint=None if args.skip_ckpt else ckpt, iteration=args.iteration,
                spatial_lr_scale=split["extent"], scene_dir=scene_dir, grid_views=grid,
                note="3D filter already baked into scale/opacity; render with kernel 0 (es_common raster='k0')",
                seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(args.out, "conversion_info.json"), "w"), indent=1)
    print(f"[prepare] grid views {grid}; done in {info['seconds']} s -> {args.out}")


if __name__ == "__main__":
    main()
