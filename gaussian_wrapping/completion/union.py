"""Union completion ("ours where we have it + TRELLIS where we don't"), selection step: numpy / scipy / PIL, CPU.

    python gaussian_wrapping/completion/union.py --prep output/completion/complete/<scene>/k<k>/prep \
        --gen output/completion/complete_voxhammer/<scene>/k<k>/merge_in/gen_gs.npz [--fill <gs>/gen/gen_gs_free.npz] \
        --out output/completion/complete_union/<scene>/k<k>/select

Structure, per 128^3 voxel of the prep object cube (prep/object.json, grids.npz):
  ours    = dilate(known, --seam_vox): our observed Gaussians stay there, bit-exact (completion_gs.py does the merge)
  veto    = space we are sure is empty or not ours: in front of a valid GW depth (d > 0, z < d - --free_margin voxels)
            in >= --min_free_views of the 8 prep views; outside k's silhouette in >= --hull_views of them; grids
            `outside` (the 52-view visual hull); other objects. A depth of 0 is never read as empty: the GW median
            depth fails (0) on far scenes (SPIn-NeRF: ~69% of the box pixels), and grids `free` counts those pixels as
            seen through, which carves the hidden sides of the object, so grids `free` is NOT used here.
  T1      = --gen (TRELLIS + 3D (VoxHammer) full decode minus its copy of our preserved voxels, world frame): every
            Gaussian outside ours and veto, opacity >= --min_opacity
  T2      = --fill (views-only TRELLIS, registered onto our observed Gaussians): only where ours and T1 left a gap
            (more than --fill_seam_vox voxels from both), above the floor (lowest known voxels - --floor_vox)
  attached: generated voxels in 26-connected components that do not reach dilate(known, --seam_vox + 1) are
            dropped (floaters)
Writes <out>/gen_gs.npz (the taken Gaussians, gen_gs.npz keys + `source` 1 = T1, 2 = T2; completion_gs.py
--select given merges them), <out>/union_info.json and <out>/union_preview.jpg (titled columns).
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import (ObjectFrame, dilate, load_grids, lookup, register_gen_to_observed, splat,  # noqa: E402
                   voxel_centres)

GEN_KEYS = ("xyz", "scale", "rotation", "opacity", "f_dc")


def load_views(prep):
    """prep/views -> list of (c2w OpenCV, K, W, H, depth (H, W) full-scene GW median depth, sil (H, W) bool k alone)."""
    vd = os.path.join(prep, "views")
    with open(os.path.join(vd, "cams.json")) as f:
        cams = json.load(f)
    views = []
    for c in cams:
        depth = np.load(os.path.join(vd, f"depth_{c['name']}.npy"))
        sil = np.asarray(Image.open(os.path.join(vd, f"rgba_{c['name']}.png")))[..., 3] > 127
        views.append((np.asarray(c["c2w"], np.float64), np.asarray(c["K"], np.float64), int(c["W"]), int(c["H"]),
                      depth, sil))
    return views


def project(X, c2w, K, W, H):
    """(N, 3) world -> int cols, rows, camera z, in-image flags (completion_prepare.project on numpy)."""
    w2c = np.linalg.inv(c2w)
    cam = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    zc = np.maximum(z, 1e-6)
    u = cam[:, 0] / zc * K[0, 0] + K[0, 2]
    v = cam[:, 1] / zc * K[1, 1] + K[1, 2]
    inside = (z > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return np.clip(u.astype(np.int64), 0, W - 1), np.clip(v.astype(np.int64), 0, H - 1), z, inside


def union_veto(frame, grids, views, min_free_views=2, hull_views=2, free_margin=1.5, chunk=1 << 20):
    """-> dict of res^3 bools: valid_free, hull_out, veto (= valid_free | hull_out | grids outside | other, minus
    dilate(known, 1))."""
    res = grids["known"].shape[0]
    edge = frame.scale / res
    pts = voxel_centres(res)
    free_c = np.zeros(len(pts), np.int16)
    hull_c = np.zeros(len(pts), np.int16)
    for c2w, K, W, H, depth, sil in views:
        for a in range(0, len(pts), chunk):
            X = frame.to_world(pts[a:a + chunk])
            u, v, z, inside = project(X, c2w, K, W, H)
            d = depth[v, u]
            free_c[a:a + chunk] += inside & (d > 0) & (z < d - free_margin * edge)
            hull_c[a:a + chunk] += inside & ~sil[v, u]
    shape = (res,) * 3
    valid_free = (free_c >= min_free_views).reshape(shape)
    hull_out = (hull_c >= hull_views).reshape(shape)
    veto = (valid_free | hull_out | grids["outside"] | grids["other"]) & ~dilate(grids["known"], 1)
    veto |= grids["other"]
    return {"valid_free": valid_free, "hull_out": hull_out, "veto": veto}


def attached_voxels(occ, near):
    """voxels of occ in 26-connected components of occ that reach `near` (ours dilated past the seam gap)."""
    from scipy.ndimage import label
    comp, _ = label(occ, structure=np.ones((3, 3, 3), bool))
    keep = np.unique(comp[near & occ])
    return np.isin(comp, keep[keep > 0])


def union_select(frame, grids, veto, t1, t2=None, seam_vox=1, fill_seam_vox=2, min_opacity=0.05, attached=True,
                 floor_vox=1):
    """-> (take1, take2 or None, info). t1 / t2: dicts with world 'xyz' and 'opacity' (activated)."""
    res = grids["known"].shape[0]
    known = grids["known"]
    ours = dilate(known, seam_vox)
    allowed1 = ~ours & ~veto
    p1 = frame.to_obj(t1["xyz"])
    take1 = lookup(allowed1, p1) & (t1["opacity"] >= min_opacity)
    kz = np.nonzero(known)[2]
    floor_p = (np.percentile(kz, 1) - floor_vox) / res - 0.5 if len(kz) else -0.5  # object-cube z of the floor
    take2, p2 = None, None
    if t2 is not None:
        occ1 = splat(p1[take1], res) > 0
        allowed2 = allowed1 & ~dilate(occ1 | known, fill_seam_vox)
        p2 = frame.to_obj(t2["xyz"])
        take2 = lookup(allowed2, p2) & (t2["opacity"] >= min_opacity) & (p2[:, 2] >= floor_p)
    info = {"t1_in": int(len(p1)), "t1_taken_before_attached": int(take1.sum()),
            "t2_in": None if t2 is None else int(len(p2)),
            "t2_taken_before_attached": None if t2 is None else int(take2.sum()), "floor_obj_z": float(floor_p)}
    if attached:  # the seams leave gaps: T1 must reach across ours' seam, T2 across its fill seam to ours or kept T1
        occ1 = splat(p1[take1], res) > 0
        keep1 = attached_voxels(occ1, dilate(known, seam_vox + 1))
        take1 &= lookup(keep1, p1)
        dropped = int(occ1.sum() - keep1.sum())
        if t2 is not None:
            occ2 = splat(p2[take2], res) > 0
            keep2 = attached_voxels(occ2, dilate(known | keep1, fill_seam_vox + 1))
            take2 &= lookup(keep2, p2)
            dropped += int(occ2.sum() - keep2.sum())
        info["floating_voxels_dropped"] = dropped
    occ_all = known.copy()
    occ_all |= splat(p1[take1], res) > 0
    if t2 is not None:
        occ_all |= splat(p2[take2], res) > 0
    info.update({"t1_taken": int(take1.sum()), "t2_taken": None if t2 is None else int(take2.sum()),
                 "voxels_known": int(known.sum()), "voxels_union": int(occ_all.sum()),
                 "voxels_added": int((occ_all & ~known).sum()), "two_wall_xyz": two_wall(occ_all)})
    return take1, take2, info


def two_wall(occ):
    """per axis: fraction of occupied columns that hit >= 2 separate runs of voxels (a closed shell: ~1)."""
    out = []
    for ax in range(3):
        o = np.moveaxis(occ, ax, -1).reshape(-1, occ.shape[ax])
        o = o[o.any(1)]
        starts = (o[:, 1:] & ~o[:, :-1]).sum(1) + o[:, 0]
        out.append(round(float((starts >= 2).mean()), 3) if len(o) else 0.0)
    return out


def load_gen(path):
    with np.load(path) as d:
        return {k: d[k] for k in GEN_KEYS}


def subset(g, m):
    return {k: v[m] for k, v in g.items()}


def observed_xyz(prep):
    """world positions of the observed label-k Gaussians (prep seen.pt over the prep's model)."""
    import torch
    from plyfile import PlyData
    with open(os.path.join(prep, "object.json")) as f:
        st = json.load(f)["stats"]
    ply = os.path.join(st["model"], "point_cloud", f"iteration_{st['iteration']}", "point_cloud.ply")
    v = PlyData.read(ply)["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    obs = torch.load(os.path.join(prep, "seen.pt"))["observed"].numpy()
    assert len(obs) == len(xyz), "seen.pt and the model differ"
    return xyz[obs]


def preview(frame, grids, veto, layers, path, size=260):
    """columns (titled): one per layer (name, object-cube points, rgb colour); rows: front / side / top max-projection
    silhouettes in the object cube."""
    from PIL import ImageDraw
    axes = [("front (x, z)", 0, 2), ("side (y, z)", 1, 2), ("top (x, y)", 0, 1)]
    head, lab = 22, 90
    img = Image.new("RGB", (lab + size * len(layers), head + size * len(axes)), "white")
    dr = ImageDraw.Draw(img)
    for c, (name, _, _) in enumerate(layers):
        dr.text((lab + c * size + 6, 5), name, fill="black")
    for r, (aname, a, b) in enumerate(axes):
        dr.text((4, head + r * size + size // 2), aname, fill="black")
        for c, (_, pts, col) in enumerate(layers):
            tile = np.full((size, size, 3), 255, np.uint8)
            if len(pts):
                x = np.clip(((pts[:, a] + 0.5) * size).astype(int), 0, size - 1)
                y = np.clip(((0.5 - pts[:, b]) * size).astype(int), 0, size - 1)
                tile[y, x] = col
            img.paste(Image.fromarray(tile), (lab + c * size, head + r * size))
    img.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--gen", required=True, help="T1: gen_gs.npz (VoxHammer merge_in), world frame")
    ap.add_argument("--fill", default="", help="T2: views-only TRELLIS gen_gs_free*.npz (registered here)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seam_vox", type=int, default=1)
    ap.add_argument("--fill_seam_vox", type=int, default=2)
    ap.add_argument("--min_opacity", type=float, default=0.05)
    ap.add_argument("--min_free_views", type=int, default=2)
    ap.add_argument("--hull_views", type=int, default=2)
    ap.add_argument("--free_margin", type=float, default=1.5)
    ap.add_argument("--floor_vox", type=int, default=1)
    ap.add_argument("--no_attached", action="store_true")
    a = ap.parse_args()
    frame = ObjectFrame.load(os.path.join(a.prep, "object.json"))
    grids = load_grids(os.path.join(a.prep, "grids.npz"))
    V = union_veto(frame, grids, load_views(a.prep), a.min_free_views, a.hull_views, a.free_margin)
    t1 = load_gen(a.gen)
    t2, reg = None, None
    if a.fill:
        t2, reg = register_gen_to_observed(load_gen(a.fill), frame, observed_xyz(a.prep))
        reg = {k: float(v) for k, v in reg.items()}
    take1, take2, info = union_select(frame, grids, V["veto"], t1, t2, a.seam_vox, a.fill_seam_vox, a.min_opacity,
                                      not a.no_attached, a.floor_vox)
    parts = [subset(t1, take1)] + ([subset(t2, take2)] if t2 is not None else [])
    out = {k: np.concatenate([p[k] for p in parts]).astype(np.float32) for k in GEN_KEYS}
    out["source"] = np.concatenate([np.full(int(take1.sum()), 1, np.int8)]
                                   + ([np.full(int(take2.sum()), 2, np.int8)] if t2 is not None else []))
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "gen_gs.npz"), **out)
    unknown_hidden = grids["unknown"].sum()
    info.update({"params": {k: v for k, v in vars(a).items()}, "registration_fill": reg,
                 "veto": {k: int(v.sum()) for k, v in V.items()},
                 "grids": {k: int(v.sum()) for k, v in grids.items()}, "grids_unknown": int(unknown_hidden)})
    with open(os.path.join(a.out, "union_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    res = grids["known"].shape[0]
    known_p = voxel_centres(res)[grids["known"].reshape(-1)]
    veto_p = voxel_centres(res)[(V["veto"] & dilate(grids["known"], 6)).reshape(-1)]
    p1 = frame.to_obj(t1["xyz"][take1])
    p2 = frame.to_obj(t2["xyz"][take2]) if t2 is not None else np.zeros((0, 3))
    grey, blue, orange, red = (90, 90, 90), (40, 90, 220), (235, 140, 20), (220, 40, 40)
    layers = [("ours (known voxels)", known_p, grey), ("T1 taken (VoxHammer decode)", p1, blue),
              ("T2 taken (views-only fill)", p2, orange), ("veto near the object", veto_p, red),
              ("union", np.concatenate([known_p, p1, p2]), grey)]
    preview(frame, grids, V["veto"], layers, os.path.join(a.out, "union_preview.jpg"))
    print(f"[union] T1 {info['t1_taken']}/{info['t1_in']} T2 {info['t2_taken']}/{info['t2_in']} "
          f"voxels +{info['voxels_added']} on {info['voxels_known']} known, two-wall x/y/z {info['two_wall_xyz']} "
          f"(ours only {two_wall(grids['known'])}), veto {info['veto']} -> {a.out}")


if __name__ == "__main__":
    main()
