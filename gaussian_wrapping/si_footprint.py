"""Footprint inpainting mask (SI, CPU only): after object removal, the only background no training camera saw is the
patch of the support surface the object stood on. So the 2D inpainting mask of a key view = the object's FOOTPRINT on
the support plane, projected into that view. No AuraFusion360 unseen vote, no K-obs reprojection, no edit lobe.

Run from the repo root (login node is fine, no GPU, a few seconds to ~1 min per scene):
    python gaussian_wrapping/si_footprint.py --model output/recon/gw_beags_final/<scene>/beags \
        --key_dirs output/editing/fv/<scene>/g5_inpaint/fps/k1,...

Outputs per key dir K: K/footprint/{mask_shadow.png, mask_contact.png, mask_hidden.png, footprint.json, grid.jpg,
plane.png}.

Choices (every number is a flag):
 0. Labels. The PLY is the model's point_cloud/iteration_<it>/point_cloud.ply. labels.pt is read from the model
    named in the key's prep.json (--labels_from prep, default): that is the CLEANED label set (residue rows moved to
    label 1) that produced removal_render.png and silhouette.png. --labels_from model reads the --model labels.pt.
 1. Points. Object = label-1 Gaussian centres with finite xyz/opacity and sigmoid(opacity) >= --min_opa (0.1).
    Background = label-0 centres under the same filter. Object centre = median of the object points.
 2. Support plane, tried for four "up" guesses: cam_up = mean of the cameras' up vectors (-row 1 of the COLMAP
    world->cam rotation; right for upright 360 / forward captures), minus_view = minus the mean viewing direction
    (right for cameras looking down), bisector = normalised sum of the two (cameras looking down at ~45 deg, e.g.
    SPIn-NeRF), to_cams = object centre -> mean camera centre. Per guess: object horizontal extent ext_h = max over
    the two axes orthogonal to up of the p2..p98 range; height = p2..p98 range along up; background kept within 3D
    distance r = --radius_mult (2.0) x ext_h of the object centre; candidates = those whose height lies within
    +-(--band 0.3) x max(height, ext_h) of the object's lowest part (p2 of the object heights). RANSAC
    (--ransac_iters 800 three-point samples, max 60k candidates), inlier threshold tau = --tau_frac (0.01) x
    max(height, ext_h), only normals within --max_tilt (35 deg) of the guess; the winner is refit by SVD on its
    inliers and oriented so most camera centres are on its + side. Then obj_h = p2..p98 range of the object's signed
    plane distances. Per guess: inlier share (inliers / candidates), bottom gap = p1 of the object's plane distances
    / obj_h, share of object points below -2 tau; "not_on_plane" if inlier share < 0.25, |gap| > 0.15 or below
    share > 0.15 (or no plane). Chosen guess = an on-plane one if any, then one whose plane is not pinned at the tilt limit (tilt <
    max_tilt - 3 deg), then the highest inlier share. If all are
    flagged the masks are still written with the flag (a flagged scene must not be trusted; it does not crash).
 3. Footprint. Object centres are projected along the normal into 2D plane coordinates (u, v); grid cell =
    --cell_frac (0.0075) x object extent in the plane; grid bounds = p0.5..p99.5 of (u, v) + 10 % margin.
    SHADOW = every object point; CONTACT = object points with plane height <= max(0, p1 height) + h,
    h = --contact_frac (0.05) x obj_h (reported). Each occupancy grid: morphological close with a disk of radius
    --close_cells (3) cells, fill holes, keep the connected components holding >= --min_comp (1 %) of the points.
 4. Projection. The plane grid maps to the key image by a homography (plane cell (col,row) -> world point ->
    K [R|t]); cv2.warpPerspective (nearest) pulls every key pixel back to its grid cell, so the projected cells are
    exact quads with no gaps and no z-test (the object that would occlude the footprint is removed). The plane is
    lifted by --lift (0) x obj_h along the normal. Intrinsics: COLMAP focal(s) scaled to prep.json W,H with the
    principal point at the image centre (the 3DGS/GW renderer convention, which ignores cx, cy). The warped mask is
    dilated by --dilate (6) px (ellipse). If any footprint corner is behind the key camera the key is flagged.
 4b. HIDDEN (front-facing captures, where the ground BEHIND the object was never seen either). A larger plane grid
    (footprint grid + --hidden_margin (0.75) x plane extent on each side, cell x --hidden_cell_mult (2)). Each cell
    centre is projected into every TRAINING camera (same split as training: sorted names, every --llffhold-th view
    held out when cfg eval=True). Per camera the object's silhouette is splatted from up to --hidden_pts (80k)
    object centres at --hidden_res (400) px width, closed with a disk of 1 % of the width, holes filled, with a
    min-depth buffer (min-filtered over the same disk). The cell is hidden in that camera if it falls inside the
    silhouette and the object is in front of it. HIDDEN = cells inside >= 1 training frustum and seen (not hidden) by
    fewer than --hidden_min_seen (1) cameras, OR-ed with SHADOW, closed, holes filled, only components touching
    SHADOW kept. No z-test against other background (conservative: other occluders count as "seen"). For an
    all-around capture HIDDEN ~= SHADOW; for a forward capture it adds the strip of ground behind the object.
 5. Validation (mandatory). All object centres are projected into the key view, splatted as single pixels, closed
    with a disk of ~1 % of the image width, holes filled; IoU of that against silhouette.png is reported
    (silhouette_iou). It must be high (> ~0.6), otherwise the camera convention is wrong.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _colmap_loader():
    """scene/colmap_loader.py loaded as a stand-alone module: importing it through the `scene` package pulls in
    gaussian_model -> simple_knn (CUDA ext, needs gcc-12 libstdc++), which is not wanted on the login node."""
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene", "colmap_loader.py")
    spec = importlib.util.spec_from_file_location("_gw_colmap_loader", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CL = _colmap_loader()


def read_colmap(src):
    read_extrinsics_binary, read_extrinsics_text = CL.read_extrinsics_binary, CL.read_extrinsics_text
    read_intrinsics_binary, read_intrinsics_text = CL.read_intrinsics_binary, CL.read_intrinsics_text
    for sub in ("sparse/0", "sparse"):
        d = os.path.join(src, sub)
        if os.path.exists(os.path.join(d, "images.bin")):
            return read_extrinsics_binary(os.path.join(d, "images.bin")), \
                read_intrinsics_binary(os.path.join(d, "cameras.bin"))
        if os.path.exists(os.path.join(d, "images.txt")):
            return read_extrinsics_text(os.path.join(d, "images.txt")), \
                read_intrinsics_text(os.path.join(d, "cameras.txt"))
    raise FileNotFoundError(f"no COLMAP sparse model under {src}")


def focal_xy(cam):
    if cam.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        return cam.params[0], cam.params[0]
    return cam.params[0], cam.params[1]


def load_points(model, it, labels_path):
    from plyfile import PlyData
    v = PlyData.read(os.path.join(model, "point_cloud", f"iteration_{it}", "point_cloud.ply"))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    opa = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float64)))
    lab = torch.load(labels_path, map_location="cpu").reshape(-1).numpy()
    assert lab.shape[0] == xyz.shape[0], (lab.shape, xyz.shape)
    return xyz, opa, lab


def disk(r):
    r = max(int(round(r)), 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def fit_plane(P, cams, up0, scale, a):
    """RANSAC plane on P (N,3). Returns n (unit, cameras on + side), d (n.x + d = 0), inlier mask."""
    rng = np.random.default_rng(0)
    if len(P) > 60000:
        P = P[rng.choice(len(P), 60000, replace=False)]
    tau = a.tau_frac * scale
    best, bn, bd = -1, None, None
    cos_t = np.cos(np.radians(a.max_tilt))
    for _ in range(a.ransac_iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if abs(n @ up0) < cos_t:
            continue
        d = -n @ s[0]
        c = int((np.abs(P @ n + d) < tau).sum())
        if c > best:
            best, bn, bd = c, n, d
    if bn is None:
        return None, None, None, P, tau
    inl = np.abs(P @ bn + bd) < tau
    Q = P[inl]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    if n @ bn < 0:
        n = -n
    d = -n @ c
    inl = np.abs(P @ n + d) < tau
    if (np.sign(cams @ n + d) > 0).mean() < 0.5:
        n, d = -n, -d
    return n, d, inl, P, tau


def footprint_grid(uv, keep, lo, cell, shape, a):
    """Occupancy of uv[keep] on the grid, closed, holes filled, small components dropped."""
    g = np.zeros(shape, np.uint8)
    ij = np.floor((uv[keep] - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] < shape[0])
    ij = ij[ok]
    cnt = np.zeros(shape, np.int64)
    np.add.at(cnt, (ij[:, 1], ij[:, 0]), 1)
    g[cnt > 0] = 1
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, disk(a.close_cells))
    g = ndimage.binary_fill_holes(g).astype(np.uint8)
    lab, nl = ndimage.label(g)
    if nl:
        pts = ndimage.sum(cnt, lab, index=np.arange(1, nl + 1))
        good = np.where(pts >= a.min_comp * max(len(ij), 1))[0] + 1
        g = np.isin(lab, good).astype(np.uint8)
    return g


def train_cameras(ex, intr, eval_, llffhold):
    """(R, t, fx, fy, width, height) of the training cameras, split as beags/splits.py (sorted by name)."""
    es = sorted(ex.values(), key=lambda e: os.path.splitext(e.name)[0])
    out = []
    for i, e in enumerate(es):
        if "test" in e.name or (eval_ and i % llffhold == 0):
            continue
        c = intr[e.camera_id]
        fx, fy = focal_xy(c)
        out.append((CL.qvec2rotmat(e.qvec), np.asarray(e.tvec, np.float64), fx, fy, c.width, c.height))
    return out


def hidden_grid(O, cams, o, u, v, lo, cell, shape, a):
    """Per plane cell: number of training frusta containing it and number of cameras that see it (not behind the
    object). Returns the boolean HIDDEN grid and the two count grids."""
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    P = o + (lo[0] + (xs.ravel() + 0.5) * cell)[:, None] * u + (lo[1] + (ys.ravel() + 0.5) * cell)[:, None] * v
    rng = np.random.default_rng(0)
    Os = O[rng.choice(len(O), a.hidden_pts, replace=False)] if len(O) > a.hidden_pts else O
    n_in = np.zeros(len(P), np.int32)
    n_seen = np.zeros(len(P), np.int32)
    for R, t, fx, fy, cw, ch in cams:
        s = a.hidden_res / cw
        w, h = int(round(cw * s)), int(round(ch * s))
        f = np.array([fx * w / cw, fy * h / ch])  # same scaling rule as the key view
        c0 = np.array([w / 2, h / 2])
        pc = Os @ R.T + t
        pc = pc[pc[:, 2] > 1e-6]
        q = pc[:, :2] / pc[:, 2:3] * f + c0
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        zb = np.full((h, w), np.inf)
        np.minimum.at(zb, (q[ok, 1].astype(int), q[ok, 0].astype(int)), pc[ok, 2])
        r = max(2, int(round(0.01 * w)))
        occ = cv2.morphologyEx((zb < np.inf).astype(np.uint8), cv2.MORPH_CLOSE, disk(r))
        occ = ndimage.binary_fill_holes(occ)
        zb = ndimage.minimum_filter(zb, size=2 * r + 1)
        if ok.any():
            zb[occ & ~np.isfinite(zb)] = pc[ok, 2].min()
        pq = P @ R.T + t
        fz = pq[:, 2] > 1e-6
        qq = np.zeros((len(P), 2))
        qq[fz] = pq[fz, :2] / pq[fz, 2:3] * f + c0
        inb = fz & (qq[:, 0] >= 0) & (qq[:, 0] < w) & (qq[:, 1] >= 0) & (qq[:, 1] < h)
        hid = np.zeros(len(P), bool)
        yi, xi = qq[inb, 1].astype(int), qq[inb, 0].astype(int)
        hid[inb] = occ[yi, xi] & (zb[yi, xi] < pq[inb, 2])
        n_in += inb
        n_seen += inb & ~hid
    hidden = (n_in >= 1) & (n_seen < a.hidden_min_seen)
    return hidden.reshape(shape), n_in.reshape(shape), n_seen.reshape(shape)


def plane_to_image(g, lo, cell, o, u, v, n, lift, R, t, K, W, H, dil):
    """Warp a plane grid (rows along v, cols along u, cell centres at lo + (i + 0.5) cell) into the key image.
    Returns the uint8 0/255 mask (dilated by dil px) and the min camera depth of the occupied cells."""
    base3 = o + lift * n + (lo[0] + 0.5 * cell) * u + (lo[1] + 0.5 * cell) * v
    Hm = K @ np.stack([R @ (u * cell), R @ (v * cell), R @ base3 + t], 1)
    ys, xs = np.nonzero(g)
    zmin = None
    if len(xs):
        P3 = base3 + np.outer(xs, cell * u) + np.outer(ys, cell * v)
        zmin = float(((P3 @ R.T + t)[:, 2]).min())
    m = cv2.warpPerspective(g.astype(np.uint8) * 255, Hm, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    if dil > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1,) * 2))
    return (m > 127).astype(np.uint8) * 255, zmin


def iou(a_, b_):
    a_, b_ = a_ > 0, b_ > 0
    u = (a_ | b_).sum()
    return float((a_ & b_).sum() / u) if u else 0.0


def outline(img, m, col, tint=0.18):
    o = img.copy()
    mb = m > 0
    o[mb] = ((1 - tint) * o[mb] + tint * np.array(col)).astype(np.uint8)
    cs, _ = cv2.findContours((mb * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cs, -1, col, 2)
    return o


def titled(img, title):
    bar = np.full((34, img.shape[1], 3), 255, np.uint8)
    fs = 0.55 if img.shape[1] < 500 else 0.7
    cv2.putText(bar, title, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--key_dirs", required=True, help="comma-separated key folders (prep.json etc.)")
    ap.add_argument("--iteration", type=int, default=33000)
    ap.add_argument("--obj_label", type=int, default=1)
    ap.add_argument("--labels_from", default="prep", choices=["prep", "model"])
    ap.add_argument("--min_opa", type=float, default=0.1)
    ap.add_argument("--radius_mult", type=float, default=2.0)
    ap.add_argument("--band", type=float, default=0.3)
    ap.add_argument("--tau_frac", type=float, default=0.01)
    ap.add_argument("--max_tilt", type=float, default=35.0)
    ap.add_argument("--ransac_iters", type=int, default=800)
    ap.add_argument("--cell_frac", type=float, default=0.0075)
    ap.add_argument("--close_cells", type=float, default=3)
    ap.add_argument("--min_comp", type=float, default=0.01)
    ap.add_argument("--contact_frac", type=float, default=0.05)
    ap.add_argument("--lift", type=float, default=0.0)
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--out_name", default="footprint", help="output subfolder of each key dir")
    ap.add_argument("--hidden_margin", type=float, default=0.75)
    ap.add_argument("--hidden_cell_mult", type=float, default=2.0)
    ap.add_argument("--hidden_pts", type=int, default=80000)
    ap.add_argument("--hidden_res", type=int, default=400)
    ap.add_argument("--hidden_min_seen", type=int, default=1)
    ap.add_argument("--llffhold", type=int, default=8)
    a = ap.parse_args()

    keys = [k for k in a.key_dirs.split(",") if k]
    preps = [json.load(open(os.path.join(k, "prep.json"))) for k in keys]
    cfg = open(os.path.join(a.model, "cfg_args")).read()
    src = cfg.split("source_path='")[1].split("'")[0]
    ex, intr = read_colmap(src)
    byname = {os.path.splitext(e.name)[0]: e for e in ex.values()}

    lab_path = os.path.join(a.model, "point_cloud", f"iteration_{a.iteration}", "labels.pt")
    if a.labels_from == "prep" and preps[0].get("model"):
        lp = os.path.join(preps[0]["model"], "point_cloud", f"iteration_{preps[0].get('iteration', a.iteration)}",
                          "labels.pt")
        if os.path.exists(lp):
            lab_path = lp
    xyz, opa, lab = load_points(a.model, a.iteration, lab_path)
    fin = np.isfinite(xyz).all(1) & np.isfinite(opa)
    good = fin & (opa >= a.min_opa)
    om, bm = good & (lab == a.obj_label), good & (lab == 0)
    counts = {"total": int(len(xyz)), "object_label": int((lab == a.obj_label).sum()),
              "object_nonfinite": int(((lab == a.obj_label) & ~fin).sum()),
              "object_lowopa": int(((lab == a.obj_label) & fin & (opa < a.min_opa)).sum()),
              "object_kept": int(om.sum()), "background_kept": int(bm.sum())}
    O, B = xyz[om], xyz[bm]

    # training-camera centres and up guesses
    Cs, ups, views = [], [], []
    for e in ex.values():
        R = CL.qvec2rotmat(e.qvec)
        Cs.append(-R.T @ e.tvec)
        ups.append(-R[1])
        views.append(R[2])
    Cs = np.array(Cs)
    oc = np.median(O, 0)
    nrm = lambda x: x / np.linalg.norm(x)
    g_up, g_view = nrm(np.mean(ups, 0)), nrm(-np.mean(views, 0))
    guesses = {"cam_up": g_up, "minus_view": g_view, "bisector": nrm(g_up + g_view), "to_cams": nrm(Cs.mean(0) - oc)}
    rng_ = lambda x: float(np.percentile(x, 98) - np.percentile(x, 2))

    def try_up(up0):
        ax1 = nrm(np.cross(up0, [1, 0, 0] if abs(up0[0]) < 0.9 else [0, 1, 0]))
        ax2 = np.cross(up0, ax1)
        hgt = (O - oc) @ up0
        ext_h = max(rng_((O - oc) @ ax1), rng_((O - oc) @ ax2))
        obj_h0 = rng_(hgt)
        scale = max(ext_h, obj_h0)
        low = float(np.percentile(hgt, 2))
        Bn = B[np.linalg.norm(B - oc, axis=1) <= a.radius_mult * ext_h]
        cand = Bn[np.abs((Bn - oc) @ up0 - low) <= a.band * scale]
        n, d, inl, _, tau = fit_plane(cand, Cs, up0, scale, a) if len(cand) >= 50 else (None, None, None, cand, 0)
        r = {"up_guess": up0.tolist(), "ext_h": ext_h, "obj_h_guess": obj_h0, "radius": a.radius_mult * ext_h,
             "n_background_in_radius": int(len(Bn)), "n_candidates": int(len(cand)), "tau": tau, "fl": []}
        if n is None:
            r["fl"].append("no_plane")
            n, d = up0, -(up0 @ (oc + low * up0))  # fallback: plane at the object's lowest part, normal = guess
            r["inlier_share"] = 0.0
        else:
            r["inlier_share"] = float(inl.mean())
        sd = O @ n + d
        obj_h = rng_(sd) if rng_(sd) > 0 else obj_h0
        r.update({"n": n.tolist(), "d": float(d), "obj_h": obj_h,
                  "bottom_gap_over_h": float(np.percentile(sd, 1)) / obj_h,
                  "object_below_share": float((sd < -2 * tau).mean()) if tau else float((sd < 0).mean()),
                  "tilt_deg": float(np.degrees(np.arccos(min(1, abs(n @ up0)))))})
        if r["inlier_share"] < 0.25 or abs(r["bottom_gap_over_h"]) > 0.15 or r["object_below_share"] > 0.15 \
                or "no_plane" in r["fl"]:
            r["fl"].append("not_on_plane")
        return r, (np.asarray(n), float(d), ax1, ax2, up0, sd)

    tries = {k: try_up(g) for k, g in guesses.items()}
    best = max(tries, key=lambda k: ("not_on_plane" not in tries[k][0]["fl"],
                                     tries[k][0]["tilt_deg"] < a.max_tilt - 3, tries[k][0]["inlier_share"]))
    all_guesses = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in r.items()
                       if kk in ("inlier_share", "bottom_gap_over_h", "object_below_share", "tilt_deg", "fl")}
                   | {"n": [round(x, 4) for x in r["n"]]} for k, (r, _) in tries.items()}
    plane, (n, d, ax1, ax2, up0, sd) = tries[best]
    plane = dict(plane)
    flags = plane.pop("fl")
    plane["up_choice"] = best
    plane["all_guesses"] = all_guesses
    obj_h, tau, inl_share = plane["obj_h"], plane["tau"], plane["inlier_share"]

    # footprint on the plane
    u = np.cross(n, ax1 if abs(n @ ax1) < 0.9 else ax2)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    o = -d * n  # plane point closest to origin
    uv = np.stack([(O - o) @ u, (O - o) @ v], 1)
    lo_, hi_ = np.percentile(uv, 0.5, 0), np.percentile(uv, 99.5, 0)
    ext_p = float((hi_ - lo_).max())
    lo_, hi_ = lo_ - 0.1 * ext_p, hi_ + 0.1 * ext_p
    cell = a.cell_frac * ext_p
    shape = (int(np.ceil((hi_[1] - lo_[1]) / cell)), int(np.ceil((hi_[0] - lo_[0]) / cell)))
    hc = a.contact_frac * obj_h
    base = max(0.0, float(np.percentile(sd, 1)))
    shadow = footprint_grid(uv, np.ones(len(O), bool), lo_, cell, shape, a)
    cmask = sd <= base + hc
    contact = footprint_grid(uv, cmask, lo_, cell, shape, a)
    fp = {"cell": cell, "grid_shape": list(shape), "ext_plane": ext_p, "contact_h": hc, "contact_base": base,
          "contact_points": int(cmask.sum()), "shadow_cells": int(shadow.sum()), "contact_cells": int(contact.sum()),
          "shadow_area_world": float(shadow.sum() * cell ** 2), "contact_area_world": float(contact.sum() * cell ** 2)}
    # HIDDEN: plane cells no training camera saw except through the object (on a larger, coarser grid)
    eval_ = "eval=True" in cfg
    tcams = train_cameras(ex, intr, eval_, a.llffhold)
    hcell = a.hidden_cell_mult * cell
    hlo = lo_ - a.hidden_margin * ext_p
    hshape = (int(np.ceil((hi_[1] - lo_[1] + 2 * a.hidden_margin * ext_p) / hcell)),
              int(np.ceil((hi_[0] - lo_[0] + 2 * a.hidden_margin * ext_p) / hcell)))
    hid, n_in, n_seen = hidden_grid(O, tcams, o, u, v, hlo, hcell, hshape, a)
    hy, hx = np.mgrid[0:hshape[0], 0:hshape[1]]  # shadow resampled onto the hidden grid (cell centres)
    sx = np.floor((hlo[0] + (hx + 0.5) * hcell - lo_[0]) / cell).astype(int)
    sy = np.floor((hlo[1] + (hy + 0.5) * hcell - lo_[1]) / cell).astype(int)
    inside = (sx >= 0) & (sy >= 0) & (sx < shape[1]) & (sy < shape[0])
    sh_on_h = np.zeros(hshape, bool)
    sh_on_h[inside] = shadow[sy[inside], sx[inside]] > 0
    hg = (hid | sh_on_h).astype(np.uint8)
    hg = cv2.morphologyEx(hg, cv2.MORPH_CLOSE, disk(max(1, a.close_cells / a.hidden_cell_mult)))
    hg = ndimage.binary_fill_holes(hg)
    lab_h, nl_h = ndimage.label(hg)
    keep_ids = np.unique(lab_h[sh_on_h & hg])
    hidden = np.isin(lab_h, keep_ids[keep_ids > 0]).astype(np.uint8)
    fp.update({"hidden_cell": hcell, "hidden_grid_shape": list(hshape), "train_cameras": len(tcams),
               "hidden_cells_raw": int(hid.sum()), "hidden_area_world": float(hidden.sum() * hcell ** 2),
               "hidden_over_shadow_area": float(hidden.sum() * hcell ** 2 / max(shadow.sum() * cell ** 2, 1e-12)),
               "shadow_cells_seen_by_any_train_cam": float((n_seen[sh_on_h] > 0).mean()) if sh_on_h.any() else 0.0})
    print(json.dumps({"counts": counts, "labels": lab_path, "plane": plane, "flags": flags, "footprint": fp}))

    # top-down plane picture (shared by all keys), drawn on the HIDDEN grid: light blue = HIDDEN, red = SHADOW,
    # yellow = CONTACT
    pv = np.full(hshape + (3,), 255, np.uint8)
    pv[hidden > 0] = (235, 200, 150)
    pv[sh_on_h] = (90, 90, 230)
    ct_on_h = np.zeros(hshape, bool)
    ct_on_h[inside] = contact[sy[inside], sx[inside]] > 0
    pv[ct_on_h] = (0, 220, 255)
    sc = max(1, int(round(600 / max(hshape))))
    pv = cv2.resize(pv, (hshape[1] * sc, hshape[0] * sc), interpolation=cv2.INTER_NEAREST)

    lift = a.lift * obj_h
    for kd, pr in zip(keys, preps):
        W, H = int(pr["W"]), int(pr["H"])
        e = byname[pr["key"]]
        R, t = CL.qvec2rotmat(e.qvec), np.asarray(e.tvec, np.float64)
        cam = intr[e.camera_id]
        fx, fy = focal_xy(cam)
        K = np.array([[fx * W / cam.width, 0, W / 2], [0, fy * H / cam.height, H / 2], [0, 0, 1]])
        out = os.path.join(kd, a.out_name)
        os.makedirs(out, exist_ok=True)
        rd = lambda f, fl=cv2.IMREAD_GRAYSCALE: cv2.imread(os.path.join(kd, f), fl)
        sil, hole, gm = rd("silhouette.png"), rd("hole.png"), rd("g_mask.png")
        photo, rem = rd("key_photo.png", cv2.IMREAD_COLOR), rd("removal_render.png", cv2.IMREAD_COLOR)

        # validation: object centres -> key view vs silhouette.png
        pc = O @ R.T + t
        z = pc[:, 2]
        fr = z > 1e-6
        px = (pc[fr] @ K.T)
        px = px[:, :2] / px[:, 2:3]
        ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        occ = np.zeros((H, W), np.uint8)
        occ[px[ok, 1].astype(int), px[ok, 0].astype(int)] = 1
        occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, disk(max(2, 0.005 * W)))
        occ = ndimage.binary_fill_holes(occ).astype(np.uint8)
        sil_iou = iou(occ, sil)

        # homography plane grid (col, row, 1) -> key pixel
        corners = []
        masks = {}
        extra_flags = []
        for name, g, glo, gc in (("shadow", shadow, lo_, cell), ("contact", contact, lo_, cell),
                                 ("hidden", hidden, hlo, hcell)):
            masks[name], zmin = plane_to_image(g, glo, gc, o, u, v, n, lift, R, t, K, W, H, a.dilate)
            if zmin is not None and name != "hidden":
                corners.append(zmin)
            if name == "hidden" and zmin is not None and zmin <= 0:
                masks[name] = masks["shadow"].copy()  # hidden region reaches behind the key camera: fall back
                extra_flags.append("hidden_behind_camera_fallback_to_shadow")
            cv2.imwrite(os.path.join(out, f"mask_{name}.png"), masks[name])
        kflags = list(flags) + extra_flags
        if corners and min(corners) <= 0:
            kflags.append("footprint_behind_camera")
        if sil_iou < 0.6:
            kflags.append("low_silhouette_iou")
        st = {}
        ha, ga = max((hole > 127).sum(), 1), max((gm > 127).sum(), 1)
        for name, m in masks.items():
            mb = m > 127
            st[name] = {"area_px": int(mb.sum()), "share_of_image": float(mb.mean()),
                        "area_over_hole": float(mb.sum() / ha), "area_over_g_mask": float(mb.sum() / ga),
                        "iou_hole": iou(mb, hole > 127), "iou_g_mask": iou(mb, gm > 127),
                        "inside_hole": float((mb & (hole > 127)).sum() / max(mb.sum(), 1)),
                        "inside_g_mask": float((mb & (gm > 127)).sum() / max(mb.sum(), 1)),
                        "covers_g_mask": float((mb & (gm > 127)).sum() / ga),
                        "inside_silhouette": float((mb & (sil > 127)).sum() / max(mb.sum(), 1))}
        rep = {"key": pr["key"], "W": W, "H": H, "model": a.model, "labels": lab_path, "counts": counts,
               "plane": plane, "footprint": fp, "flags": kflags, "silhouette_iou": sil_iou,
               "object_points_in_view": int(ok.sum()), "hole_px": int(ha), "g_mask_px": int(ga),
               "masks": st, "args": vars(a)}
        json.dump(rep, open(os.path.join(out, "footprint.json"), "w"), indent=1)
        cv2.imwrite(os.path.join(out, "plane.png"), pv)

        # grid: full row + native crop row around the hole
        sil_o = outline(photo, sil, (0, 220, 0), 0.0)
        cols = [(sil_o, "key photo + silhouette (green)"), (rem, "removal_render"),
                (outline(rem, gm, (255, 255, 0)), "removal + g_mask (cyan)"),
                (outline(rem, masks["shadow"], (0, 0, 255)), "removal + SHADOW (red)"),
                (outline(rem, masks["contact"], (0, 230, 255)), "removal + CONTACT (yellow)"),
                (outline(rem, masks["hidden"], (255, 160, 0)), "removal + HIDDEN (blue)")]
        top = np.hstack([titled(c, f"{tt}") for c, tt in cols])
        mm = (hole > 127) | (masks["shadow"] > 127) | (masks["hidden"] > 127) | (sil > 127)
        ys, xs = np.nonzero(mm)
        if len(xs):
            pad = int(0.06 * max(W, H))
            y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
            x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
            crop = np.hstack([titled(c[y0:y1, x0:x1], f"crop 1:1 {tt.split(' (')[0]}") for c, tt in cols])
            if crop.shape[1] < top.shape[1]:
                crop = np.hstack([crop, np.full((crop.shape[0], top.shape[1] - crop.shape[1], 3), 255, np.uint8)])
            top = np.vstack([top, crop])
        hdr = np.full((30, top.shape[1], 3), 255, np.uint8)
        cv2.putText(hdr, f"{pr['key']}  sil IoU {sil_iou:.2f}  plane inl {inl_share:.2f} tilt {plane['tilt_deg']:.0f}"
                    f"  shadow/hole {st['shadow']['area_over_hole']:.2f} contact/hole "
                    f"{st['contact']['area_over_hole']:.2f} hidden/hole {st['hidden']['area_over_hole']:.2f}  {' '.join(kflags)}", (6, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, "grid.jpg"), np.vstack([hdr, top]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(json.dumps({"key_dir": kd, "key": pr["key"], "sil_iou": round(sil_iou, 3), "flags": kflags,
                          **{k: {kk: round(vv, 3) for kk, vv in s.items()} for k, s in st.items()}}))


if __name__ == "__main__":
    main()
