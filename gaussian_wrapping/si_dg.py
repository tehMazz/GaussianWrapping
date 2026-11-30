"""SI-DG: scene inpainting after removal, DecoupledGaussian-style (GLOSSARY section 10, "SI-DG").

Inspired by DecoupledGaussian (CVPR 2025, arXiv 2503.05484): the GEOMETRY of the hole comes from a surface
reconstruction of the scene, the new surface is covered with flattened Gaussians bound to it, and 2D inpainted images
only supply COLOUR / opacity. Here the surface is the GW multi-label mesh (`slurm/gw_mesh.sh <model> 33000 --remove 1`):
  <mesh>/hole_1_closure.ply   background surface that bounded a label-1 tet (+ h-dilated contact) = the CONTACT PATCH
                              left under / behind the removed object. Faces oriented from the background tets into the
                              emptied region (utils/multilabel_meshing.removal_closure / contact_patch).
  <mesh>/tets.npz             labelled Delaunay (points, simplices, neighbors, tet_labels; -1 = empty).
No AuraFusion360 vote, no VACE video, no MoGe. Three subcommands, run in this order by slurm/si_dg.sh
(the order differs from "patch seed fit" on purpose: the patch z-test must not be blocked by residue Gaussians,
and seed's residue removal is CPU-only, so seed goes first and patch reads its model):

  seed   (CPU)  (a) residue removal WITHOUT the vote: background (label 0) Gaussians whose CENTRE lies inside the object
                volume of tets.npz are relabelled as the object (dropped by every later stage). Object volume = the
                label-1 tets + (--cavities 1) empty tet components enclosed by label-1 tets (no convex-hull face, >= 90 %
                of their non-empty boundary faces against label 1): BEA-GS hollowing can leave the object's interior
                empty, and residue sitting inside such a cavity is exactly what the vote used to find. Exact point-in-
                tet test (signed volumes) through a uniform grid hash, no Delaunay rebuild. Counts are compared with the
                U-vote clean of the same scene (g5_inpaint/fps|final/clean.json) when it exists.
                (b) new patch Gaussians on the closure: area-weighted samples, one flattened Gaussian per sample:
                local z axis = face normal, tangent scales = the sample spacing, normal scale = --normal_ratio (1e-3,
                the paper) x spacing, opacity 0.9, SH DC = opacity-weighted mean of the k = 8 nearest KEPT background
                Gaussians, higher SH 0. Spacing = median sqrt(mid x max scale) of the background Gaussians near the
                object. The raw closure samples (cap --max_raw) are clipped to the object's shadow (then capped at
                --max_patch, the spacing grown to match) and
                snapped onto the background surface height (clip_and_snap: on kitchen the closure's big Delaunay faces
                lie 1.5-3 cm under the table and 70 % of the area is outside the footprint; --clip none --snap none
                = the literal closure). --fill_shadow 1 (default; fill_shadow): the closure exists only where
                background tets touched / neared the object tets, so on kitchen the clipped closure covered 26 % of
                the object's shadow; every uncovered shadow cell gets one sample (normal m, then snapped like the
                rest). --knn_outside 1 (default): the kNN colour comes only from kept background rows OUTSIDE the
                object's shadow (+ --knn_margin cells), i.e. the observed rim, not the dark unseen table under the
                object (kitchen interior samples: median luminance 0.24 -> 0.56, rim 0.63). Background rows lying ON the snapped patch (<= 1.5 x spacing) are dropped
                too (--drop_under 1, default): the tet test only finds rows inside the object volume (kitchen 322),
                while the dark never-seen table surface UNDER the object lies in background tets (kitchen: 5852 of
                the 7017 rows on the patch are U-vote residue); left in, they would also feed the patch's kNN colour.
                3D filter of the patch rows: GW models keep the Mip-Splatting 3D filter
                (filter_3D in the PLY), which adds filter_3D^2 to EVERY axis and multiplies opacity by
                sqrt(det S^2 / det(S^2 + f^2)); with a 1e-3 normal axis that factor is ~0.003 (kitchen: f ~ 1.5e-3,
                spacing ~ 6e-3), i.e. the patch would be invisible. --patch_filter zero (default) stores filter_3D = 0
                for the patch rows (the vanilla-3DGS setting of the paper: opacity 0.9 renders as 0.9); knn copies the
                neighbours' filter (the model's anti-aliasing contract; then the effective opacity is reported).
                Writes <out>/model/{cfg_args, point_cloud/iteration_<it>/{point_cloud.ply, labels.pt},
                patch_gaussians.pt}: the ORIGINAL rows unchanged (object label 1, residue now label 1) + the patch rows
                appended with label 0, in the exact layout GaussianModel.load_ply / beags.common.load_model read.
                patch_gaussians.pt: rows, n_orig, normals, anchors, faces, spacing, residue_rows. Report <out>/seed.json.
  patch  (GPU)  for every TRAINING camera (scene.getTrainCameras() = beags.splits' train split; test cameras are never
                touched) the patch is rasterised filled: --source gaussians (default when seed ran) = the seeded patch
                Gaussians (after clip / snap) as tangent squares of half-side --quad x spacing, so the mask is exactly
                where the new Gaussians are; --source closure = the raw closure mesh. nvdiffrast, pinhole of
                beags.vse_geom.View, own near/far so the stock zfar = 100 cannot clip SPIn-NeRF. A pixel is kept
                when the patch is not behind the
                removal-state depth (render_geom D of the background rows only: object, residue and patch rows
                excluded) by more than --ztol (2 %, relative); empty removal depth counts as visible. Dilated by
                --dilate px (6). Writes <out>/patch_masks/<stem>.png, <out>/patch.json, <out>/grid_patch.jpg and, for
                each --keys dir, <key dir>/dg/{patch_mask.png, grid_patch.jpg, overlap.json}: overlap with g_mask.png,
                hole.png and footprint/mask_{shadow,contact}.png when present (coverage of each by the patch, share of
                the patch inside each, IoU).
  fit    (GPU)  texture fit of the seed model. Targets per training view that sees the object / patch:
                OUTSIDE (patch mask U dilated object silhouette) = the removal replay (render of the background rows,
                residue and patch excluded; --outside photo uses the real photo; the replay is the default because GW
                trains with a per-view bilateral grid, so raw photos would pull colours toward the grid-free average);
                INSIDE the patch mask only views with a fill (--fills "STEM=comp.png,..."): there the fill is the target
                on patch mask U the fill's own mask (mask.png next to comp.png, when present; for a Qwen fill
                <key>/compose/comp_*.png it is <key>/g_mask.png, the mask Qwen inpainted). Every other view has
                weight 0 in its patch mask and in its dilated object silhouette. Patch colours are first initialised by
                projecting the fills onto the patch centres (z-tested, averaged over fills, weight |cos| of the view
                angle). Optimised: SH (DC + rest) and opacity of every background row in the object's padded box and
                of every patch row; patch geometry CONSTRAINED, not frozen (user rule): xyz with a penalty on the offset
                along the face normal + hard trust region (--normal_trust, --tan_trust x spacing), rotation with
                penalty 1 - <axis_z, n>^2, normal scale kept <= --max_flat_ratio x tangent scale; non-patch rows in
                the box: xyz inside a trust region (--xyz_trust x spacing), scale / rotation fixed; everything outside
                the box frozen. Loss L1 + 0.2 D-SSIM (weighted), --iters 1000, no densification. Writes
                <out>/<tag>/model (same layout as seed's, loadable by load_model / beags_render_labels.py), fit.json,
                eval/grid_eval.jpg (8 training views by angle about the object, fill views marked, titled columns:
                photo | removal (original labels) | removal after DG clean | DG seed | DG fit | patch mask),
                eval/eval.json (PSNR vs photo outside the hole) and eval/orbit_removal_vs_dg.mp4. si_inpaint.py eval is
                not reused: it needs a vse_s2 state.pt + fit.json with VACE probe paths.

Paths: --out = output/editing/fv/<scene>/g5_inpaint/dg (tests) . Images always on the CPU (--data_device cpu).
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

C0 = 0.28209479177387814          # SH band 0: rgb = C0 * dc + 0.5


def log(msg):
    print(f"[si_dg] {msg} [{time.strftime('%H:%M:%S')}]", flush=True)


def _plain(name):
    return name.replace("train/", "").replace("/", "_")


def _need_gpu(what, rest=()):
    if any(x in ("-h", "--help") for x in rest):            # --help works on the login node
        return
    if not torch.cuda.is_available():
        raise SystemExit(f"[si_dg] {what} needs a GPU: submit through slurm/si_dg.sh")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.tolist()
    return o


def dump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=1)


# ====================================================================== pure geometry (CPU, numpy)
def read_mesh(path):
    """PLY triangle mesh -> verts (V, 3) float64, faces (F, 3) int64 (orientation kept)."""
    from plyfile import PlyData
    p = PlyData.read(path)
    v = p["vertex"].data
    verts = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    faces = np.stack(list(p["face"].data["vertex_indices"]), 0).astype(np.int64) if len(p["face"].data) else \
        np.zeros((0, 3), np.int64)
    return verts, faces


def face_normals_areas(verts, faces):
    p = verts[faces]
    c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    a = 0.5 * np.linalg.norm(c, axis=1)
    n = c / np.maximum(2 * a, 1e-30)[:, None]
    return n, a


def _vol(a, b, c, d):
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))


def in_tet(x, P, eps=1e-9):
    """x (N, 3), P (N, 4, 3) -> (N,) bool: x inside (or on) tet P (signed volumes; degenerate tets never contain)."""
    a, b, c, d = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    V = _vol(a, b, c, d)
    s = np.sign(V)
    tol = -eps * np.abs(V)
    ok = np.abs(V) > 0
    for Vi in (_vol(x, b, c, d), _vol(a, x, c, d), _vol(a, b, x, d), _vol(a, b, c, x)):
        ok &= Vi * s >= tol
    return ok


def points_in_tets(pts, P, cell=None, big=64, chunk=250_000):
    """(N, 3) points, (T, 4, 3) tets -> (N,) bool, exact. Uniform grid hash: each tet registered in the cells its
    bounding box overlaps (cell = 75th percentile tet extent); a point is tested against the tets of its cell. Tets
    spanning > `big` cells are tested separately against the points in their box (sorted by x)."""
    pts = np.asarray(pts, np.float64)
    inside = np.zeros(len(pts), bool)
    T = P.shape[0]
    if T == 0 or len(pts) == 0:
        return inside
    lo, hi = P.min(1), P.max(1)
    ext = (hi - lo).max(1)
    cell = float(cell or np.quantile(ext, 0.75)) or 1e-6
    org = lo.min(0)
    ilo = np.floor((lo - org) / cell).astype(np.int64)
    ihi = np.floor((hi - org) / cell).astype(np.int64)
    dims = ihi.max(0) + 1
    span = ihi - ilo + 1
    cnt = span.prod(1)
    small = cnt <= big
    st = np.flatnonzero(small)
    c = cnt[st]
    tid = np.repeat(st, c)
    k = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
    sx, sy = span[tid, 0], span[tid, 1]
    ix = ilo[tid, 0] + k % sx
    iy = ilo[tid, 1] + (k // sx) % sy
    iz = ilo[tid, 2] + k // (sx * sy)
    key = (ix * dims[1] + iy) * dims[2] + iz
    o = np.argsort(key, kind="stable")
    key, tid = key[o], tid[o]
    del ix, iy, iz, k, sx, sy, o
    ip = np.floor((pts - org) / cell).astype(np.int64)
    okp = ((ip >= 0) & (ip < dims)).all(1)
    pidx = np.flatnonzero(okp)
    pk = (ip[pidx, 0] * dims[1] + ip[pidx, 1]) * dims[2] + ip[pidx, 2]
    s = np.searchsorted(key, pk, "left")
    n = np.searchsorted(key, pk, "right") - s
    keep = n > 0
    pidx, s, n = pidx[keep], s[keep], n[keep]
    cum = np.cumsum(n)
    start = 0
    while start < len(pidx):
        base = cum[start - 1] if start else 0
        stop = int(np.searchsorted(cum, base + chunk, "right"))
        stop = max(stop, start + 1)
        pc, sc, nc = pidx[start:stop], s[start:stop], n[start:stop]
        tot = int(nc.sum())
        pi = np.repeat(pc, nc)
        ti = tid[np.repeat(sc, nc) + (np.arange(tot) - np.repeat(np.cumsum(nc) - nc, nc))]
        live = ~inside[pi]
        pi, ti = pi[live], ti[live]
        hit = in_tet(pts[pi], P[ti])
        inside[pi[hit]] = True
        start = stop
    bigs = np.flatnonzero(~small)
    if bigs.size:
        ox = np.argsort(pts[:, 0])
        xs = pts[ox, 0]
        for t in bigs:
            a, b = np.searchsorted(xs, lo[t, 0], "left"), np.searchsorted(xs, hi[t, 0], "right")
            cand = ox[a:b]
            cand = cand[~inside[cand] & (pts[cand, 1:] >= lo[t, 1:]).all(1) & (pts[cand, 1:] <= hi[t, 1:]).all(1)]
            if cand.size:
                hit = in_tet(pts[cand], np.broadcast_to(P[t], (cand.size, 4, 3)))
                inside[cand[hit]] = True
    return inside


def enclosed_cavities(tet_labels, neighbors, k, share=0.9):
    """(T,) bool: empty tets (-1) in a connected empty component (face adjacency) that has no convex-hull face and
    whose non-empty boundary faces are >= `share` against label k. Returns (mask, info)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    lab = tet_labels
    eidx = np.flatnonzero(lab == -1)
    if eidx.size == 0:
        return np.zeros(lab.size, bool), {"components": 0}
    pos = -np.ones(lab.size, np.int64)
    pos[eidx] = np.arange(eidx.size)
    nb = neighbors[eidx].reshape(-1)
    src = np.repeat(np.arange(eidx.size), 4)
    hull = nb < 0
    nbl = np.where(hull, -2, lab[np.where(hull, 0, nb)])
    ee = nbl == -1
    A = sp.csr_matrix((np.ones(int(ee.sum()), np.int8), (src[ee], pos[nb[ee]])), shape=(eidx.size, eidx.size))
    ncomp, comp = connected_components(A, directed=False)
    c_hull = np.bincount(comp[src[hull]], minlength=ncomp)
    nonempty = (nbl >= 0)
    c_k = np.bincount(comp[src[nonempty & (nbl == k)]], minlength=ncomp)
    c_o = np.bincount(comp[src[nonempty & (nbl != k)]], minlength=ncomp)
    cav = (c_hull == 0) & (c_k > 0) & (c_k >= share * (c_k + c_o))
    mask = np.zeros(lab.size, bool)
    mask[eidx[cav[comp]]] = True
    return mask, {"components": int(ncomp), "cavity_components": int(cav.sum()), "cavity_tets": int(mask.sum())}


def frame_from_normal(n):
    """(N, 3) unit normals -> (N, 3, 3) right-handed rotation with columns [t1, t2, n]."""
    a = np.where((np.abs(n[:, 0]) < 0.9)[:, None], np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    return np.stack([t1, t2, n], 2)


def rotmat_to_quat(R):
    """(N, 3, 3) rotations -> (N, 4) unit quaternions (w, x, y, z), the GaussianModel / build_rotation convention."""
    m = R
    q = np.zeros((len(R), 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    c0 = tr > 0
    c1 = ~c0 & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    c2 = ~c0 & ~c1 & (m[:, 1, 1] > m[:, 2, 2])
    c3 = ~c0 & ~c1 & ~c2
    s = np.sqrt(np.maximum(tr[c0] + 1, 1e-12)) * 2
    q[c0] = np.stack([0.25 * s, (m[c0, 2, 1] - m[c0, 1, 2]) / s, (m[c0, 0, 2] - m[c0, 2, 0]) / s,
                      (m[c0, 1, 0] - m[c0, 0, 1]) / s], 1)
    s = np.sqrt(np.maximum(1 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2], 1e-12)) * 2
    q[c1] = np.stack([(m[c1, 2, 1] - m[c1, 1, 2]) / s, 0.25 * s, (m[c1, 0, 1] + m[c1, 1, 0]) / s,
                      (m[c1, 0, 2] + m[c1, 2, 0]) / s], 1)
    s = np.sqrt(np.maximum(1 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2], 1e-12)) * 2
    q[c2] = np.stack([(m[c2, 0, 2] - m[c2, 2, 0]) / s, (m[c2, 0, 1] + m[c2, 1, 0]) / s, 0.25 * s,
                      (m[c2, 1, 2] + m[c2, 2, 1]) / s], 1)
    s = np.sqrt(np.maximum(1 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1], 1e-12)) * 2
    q[c3] = np.stack([(m[c3, 1, 0] - m[c3, 0, 1]) / s, (m[c3, 0, 2] + m[c3, 2, 0]) / s,
                      (m[c3, 1, 2] + m[c3, 2, 1]) / s, 0.25 * s], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def patch_quads(anchors, normals, half):
    """One square (2 triangles) per anchor in its tangent plane, half-side `half` -> verts (4M, 3), faces (2M, 3)."""
    R = frame_from_normal(normals)
    t1, t2 = R[:, :, 0] * half, R[:, :, 1] * half
    v = np.stack([anchors - t1 - t2, anchors + t1 - t2, anchors + t1 + t2, anchors - t1 + t2], 1).reshape(-1, 3)
    b = 4 * np.arange(len(anchors))[:, None]
    f = np.concatenate([b + np.array([[0, 1, 2]]), b + np.array([[0, 2, 3]])], 0)
    return v, f


def sample_faces(verts, faces, areas, n, rng):
    """n area-weighted uniform samples -> points (n, 3), face index (n,)."""
    fi = rng.choice(len(faces), size=n, p=areas / areas.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    b = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    p = verts[faces[fi]]
    return (b[:, :, None] * p).sum(1), fi


def clip_and_snap(anchors, nrm, fi, xo, xb, spacing, a, frame=None):
    """Closure samples -> the ones the hole needs, on the real surface height. Why (kitchen CPU check 2026-11-30):
    the closure is the label-0 / label-1 tet interface, triangulated by the Delaunay of the Gaussian pivots; where
    the support was never seen the tets are huge (10 faces = 50 % of the closure area, one face ~1 unit^2), their
    faces chord 1.5-3 cm (0.06-0.13 units) BELOW the table and reach far outside the object's footprint (only 30 %
    of the area-weighted samples lie in the object's shadow). Samples over the observed table would duplicate a
    surface that is already right and nothing would correct them (no loss inside patch masks without a fill).
      dominant normal m = top eigenvector of mean(n n^T) of the sample normals, oriented toward the object;
      planarity = its eigenvalue share (shadow / snap only when >= --planar_min, else only `near` clipping).
      clip shadow: keep samples within --clip_near x object diagonal of an object Gaussian OR inside the object's
           shadow along m (object centres projected on the plane _|_ m, 2 x spacing grid, closing 2 + dilation
           --clip_dilate cells) = the 3D analogue of the footprint SHADOW mask.  near: the first test only.
      snap local: per sample, the background (kept, label 0) Gaussian centres within --snap_r x spacing in the plane
           _|_ m and within --snap_h x object diagonal in height; the sample moves along m to their median height
           and takes m as its normal (the support is locally the plane of its neighbours). Fewer than --snap_min
           neighbours (no Gaussian at all there): the mean snapped height of the 8 nearest snapped samples.
           Geometry still comes from the scene (its Gaussians), not from 2D inpainting.
    frame = (m, planarity) from an earlier call (the snap after the clip must use the RAW closure's frame: the
    clipped samples alone are less planar, kitchen 0.78 -> 0.59). Returns anchors, normals, face idx, report."""
    from scipy.spatial import cKDTree
    from scipy import ndimage
    rep = {"n_in": int(len(anchors)), "clip": a.clip, "snap": a.snap}
    lo_o, hi_o = np.quantile(xo, 0.01, 0), np.quantile(xo, 0.99, 0)
    diag = float(np.linalg.norm(hi_o - lo_o))
    if frame is None:
        C = (nrm[:, :, None] * nrm[:, None, :]).mean(0)
        w, U = np.linalg.eigh(C)
        m = U[:, -1]
        if np.median(xo @ m) < np.median(anchors @ m):
            m = -m
        planar = float(w[-1] / max(w.sum(), 1e-12))
    else:
        m, planar = np.asarray(frame[0], np.float64), float(frame[1])
    rep.update({"dominant_normal": m.tolist(), "planarity": planar, "object_diag": diag})
    e1 = np.cross(m, [1.0, 0, 0] if abs(m[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(m, e1)

    def uv(p):
        return np.stack([p @ e1, p @ e2], 1)
    keep = np.ones(len(anchors), bool)
    if a.clip in ("shadow", "near"):
        dn, _ = cKDTree(xo).query(anchors, k=1, workers=4)
        near = dn <= a.clip_near * diag
        keep = near.copy()
        rep["near"] = int(near.sum())
        if a.clip == "shadow" and planar >= a.planar_min:
            cell = 2 * spacing
            uo, ua = uv(xo), uv(anchors)
            lo = np.minimum(uo.min(0), ua.min(0))
            io = np.floor((uo - lo) / cell).astype(np.int64)
            ia = np.floor((ua - lo) / cell).astype(np.int64)
            shape = np.maximum(io.max(0), ia.max(0)) + 1
            if int(shape.prod()) <= 50_000_000:
                G = np.zeros(shape, bool)
                G[io[:, 0], io[:, 1]] = True
                G = ndimage.binary_closing(G, iterations=2)
                if a.clip_dilate > 0:
                    G = ndimage.binary_dilation(G, iterations=a.clip_dilate)
                insh = G[ia[:, 0], ia[:, 1]]
                keep |= insh
                rep["shadow"] = int(insh.sum())
            else:
                rep["shadow"] = f"skipped (grid {shape.tolist()} too large)"
        elif a.clip == "shadow":
            rep["shadow"] = f"skipped (planarity {planar:.2f} < {a.planar_min})"
    anchors, nrm, fi = anchors[keep], nrm[keep], fi[keep]
    rep["n_after_clip"] = int(len(anchors))
    if a.snap == "local" and planar >= a.planar_min and len(anchors):
        R, Hw = a.snap_r * spacing, a.snap_h * diag
        ua, ha = uv(anchors), anchors @ m
        ulo, uhi = ua.min(0) - R, ua.max(0) + R
        ub, hb = uv(xb), xb @ m
        sel = (ub >= ulo).all(1) & (ub <= uhi).all(1) & (hb >= ha.min() - Hw) & (hb <= ha.max() + Hw)
        ub, hb = ub[sel], hb[sel]
        shift = np.zeros(len(anchors))
        ok = np.zeros(len(anchors), bool)
        if len(ub):
            lists = cKDTree(ub).query_ball_point(ua, r=R, workers=4)
            for i, li in enumerate(lists):
                if len(li) < a.snap_min:
                    continue
                h = hb[li]
                h = h[np.abs(h - ha[i]) <= Hw]
                if len(h) >= a.snap_min:
                    shift[i] = float(np.median(h)) - ha[i]
                    ok[i] = True
        # samples with no background below/above them (the support was never seen there at all): the mean snapped
        # height of the 8 nearest snapped samples in the plane (a continuous surface instead of a 2-3 cm step)
        interp = ~ok & bool(ok.any())
        if interp.any():
            hs = ha[ok] + shift[ok]
            _, nn_ = cKDTree(ua[ok]).query(ua[interp], k=min(8, int(ok.sum())), workers=4)
            nn_ = nn_.reshape(int(interp.sum()), -1)
            shift[interp] = hs[nn_].mean(1) - ha[interp]
        moved = ok | interp
        anchors = anchors + shift[:, None] * m[None]
        nrm = np.where(moved[:, None], m[None], nrm)
        rep.update({"snapped": int(ok.sum()), "interpolated": int(interp.sum()),
                    "shift_median": float(np.median(shift[ok])) if ok.any() else None,
                    "shift_abs_p90": float(np.quantile(np.abs(shift[ok]), 0.9)) if ok.any() else None,
                    "interp_shift_median": float(np.median(shift[interp])) if interp.any() else None})
    elif a.snap == "local":
        rep["snapped"] = f"skipped (planarity {planar:.2f} < {a.planar_min})"
    log(f"clip/snap: {json.dumps(rep)}")
    return anchors, nrm, fi, rep


class ShadowGrid:
    """The object's shadow on the support plane: object centres projected on the plane _|_ m (m = the raw closure's
    dominant normal), grid cell = spacing, closing `close` cells + hole filling. contains(p, dilate) -> (N,) bool."""

    def __init__(self, xo, m, spacing, close, extra=None, pad_cells=None):
        from scipy import ndimage
        pad_cells = max(close, 0) + 2 if pad_cells is None else pad_cells   # closing must not erode at the border
        self.m = np.asarray(m, np.float64)
        e1 = np.cross(self.m, [1.0, 0, 0] if abs(self.m[0]) < 0.9 else [0, 1.0, 0])
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(self.m, self.e1)
        self.cell = float(spacing)
        uo = self.uv(xo)
        lo = uo.min(0) if extra is None or not len(extra) else np.minimum(uo.min(0), self.uv(extra).min(0))
        hi = uo.max(0) if extra is None or not len(extra) else np.maximum(uo.max(0), self.uv(extra).max(0))
        self.lo = lo - pad_cells * self.cell
        self.shape = np.floor((hi - self.lo) / self.cell).astype(np.int64) + pad_cells + 1
        self.ok = int(self.shape.prod()) <= 50_000_000
        if not self.ok:
            return
        io = self.ij(xo)
        G = np.zeros(self.shape, bool)
        G[io[:, 0], io[:, 1]] = True
        if close > 0:
            G = ndimage.binary_closing(G, iterations=close)
        self.G = ndimage.binary_fill_holes(G)

    def uv(self, p):
        return np.stack([p @ self.e1, p @ self.e2], 1)

    def ij(self, p):
        return np.floor((self.uv(p) - self.lo) / self.cell).astype(np.int64)

    def contains(self, p, dilate=0):
        from scipy import ndimage
        G = ndimage.binary_dilation(self.G, iterations=dilate) if dilate > 0 else self.G
        ij = self.ij(p)
        inb = ((ij >= 0) & (ij < self.shape)).all(1)
        out = np.zeros(len(p), bool)
        out[inb] = G[ij[inb, 0], ij[inb, 1]]
        return out


def fill_shadow(anchors, nrm, fi, xo, spacing, frame, a):
    """Cover the object's shadow where the closure has no sample (review 2026-11-30: on kitchen the closure exists
    only where background tets touched / neared the object tets (149 contact faces), so the clipped closure covered
    26 % of the object's shadow cells in 3D and 29 % of footprint/mask_shadow.png in the key view; the rest of the
    hole kept the dark never-seen table). Shadow = ShadowGrid (closing --fill_close cells + hole filling, no extra
    dilation). Every shadow cell without a sample within 1 cell gets one sample at its centre, normal m, face index
    -1, height = mean height of the 8 nearest closure samples; the snap that follows moves it to the background
    Gaussians' height (or interpolates). Only when planarity >= --planar_min (a plane is meaningful)."""
    from scipy.spatial import cKDTree
    from scipy import ndimage
    m, planar = np.asarray(frame[0], np.float64), float(frame[1])
    rep = {"planarity": planar}
    if planar < a.planar_min or not len(anchors):
        rep["added"] = f"skipped (planarity {planar:.2f} < {a.planar_min} or no samples)"
        log(f"fill_shadow: {rep}")
        return anchors, nrm, fi, rep
    sg = ShadowGrid(xo, m, spacing, a.fill_close, extra=anchors)
    if not sg.ok:
        rep["added"] = f"skipped (grid {sg.shape.tolist()} too large)"
        log(f"fill_shadow: {rep}")
        return anchors, nrm, fi, rep
    ia = sg.ij(anchors)
    C = np.zeros(sg.shape, bool)
    C[ia[:, 0], ia[:, 1]] = True
    C = ndimage.binary_dilation(C, iterations=1)
    add = np.argwhere(sg.G & ~C)
    rep.update({"shadow_cells": int(sg.G.sum()),
                "covered_before": round(float((sg.G & C).sum()) / max(int(sg.G.sum()), 1), 4), "added": int(len(add))})
    if len(add):
        uvn = sg.lo + (add + 0.5) * spacing
        ha = anchors @ m
        _, nn_ = cKDTree(sg.uv(anchors)).query(uvn, k=min(8, len(anchors)), workers=4)
        h = ha[nn_.reshape(len(add), -1)].mean(1)
        pn = uvn[:, :1] * sg.e1 + uvn[:, 1:] * sg.e2 + h[:, None] * m
        anchors = np.concatenate([anchors, pn])
        nrm = np.concatenate([nrm, np.broadcast_to(m, pn.shape)])
        fi = np.concatenate([fi, -np.ones(len(add), fi.dtype)])
    log(f"fill_shadow: {rep}")
    return anchors, nrm, fi, rep


def object_box(xyz, obj, pad):
    lo, hi = np.quantile(xyz[obj], 0.01, axis=0), np.quantile(xyz[obj], 0.99, axis=0)
    p = pad * float(np.linalg.norm(hi - lo))
    return lo - p, hi + p


def _scene_of(model):
    """output/recon/gw_beags_final/<scene>/beags -> <scene>."""
    return os.path.basename(os.path.dirname(os.path.realpath(model)))


def _repo_root():
    return os.path.dirname(HERE)


def find_uvote(scene, given=""):
    if given:
        return given if given.endswith(".json") else os.path.join(given, "clean.json")
    for run in ("fps", "final"):
        p = os.path.join(_repo_root(), "output", "editing", "fv", scene, "g5_inpaint", run, "clean.json")
        if os.path.exists(p):
            return p
    return ""


def _save_labels_like(ref, lab_np, path):
    t = torch.from_numpy(lab_np.astype(np.int32))
    if ref.dim() == 2:
        t = t[:, None]
    torch.save(t, path)


def write_model_dir(src_model, dst_model, it, data, labels_ref, labels_np, extra=None):
    """dst_model/{cfg_args (model_path rewritten), point_cloud/iteration_<it>/{point_cloud.ply, labels.pt}}."""
    from plyfile import PlyData, PlyElement
    pcd = os.path.join(dst_model, "point_cloud", f"iteration_{it}")
    os.makedirs(pcd, exist_ok=True)
    cfg = open(os.path.join(src_model, "cfg_args")).read()
    cfg = re.sub(r"model_path='[^']*'", f"model_path='{os.path.realpath(dst_model)}'", cfg)
    open(os.path.join(dst_model, "cfg_args"), "w").write(cfg)
    ply = os.path.join(pcd, "point_cloud.ply")
    if os.path.lexists(ply):
        os.remove(ply)
    PlyData([PlyElement.describe(data, "vertex")]).write(ply)
    _save_labels_like(labels_ref, labels_np, os.path.join(pcd, "labels.pt"))
    if extra:
        for k, v in extra.items():
            torch.save(v, os.path.join(dst_model, k))
    return ply


# ====================================================================== seed (CPU)
def cmd_seed(rest):
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    ap = argparse.ArgumentParser("si_dg seed")
    ap.add_argument("--model", required=True, help="removal-state model dir (output/recon/gw_beags_final/<s>/beags)")
    ap.add_argument("--iteration", type=int, default=33000)
    ap.add_argument("--mesh_dir", default="", help="default <model>/../mesh")
    ap.add_argument("--out", required=True)
    ap.add_argument("--obj_label", type=int, default=1)
    ap.add_argument("--cavities", type=int, default=1, help="1: empty components enclosed by object tets count too")
    ap.add_argument("--cavity_share", type=float, default=0.9)
    ap.add_argument("--uvote", default="", help="U-vote clean.json (default auto: g5_inpaint/fps|final)")
    ap.add_argument("--spacing", type=float, default=0.0, help="absolute sample spacing (0 = auto)")
    ap.add_argument("--spacing_mult", type=float, default=1.0)
    ap.add_argument("--max_patch", type=int, default=200000, help="cap on the patch Gaussians after the clip")
    ap.add_argument("--max_raw", type=int, default=2000000, help="cap on the raw closure samples before the clip")
    ap.add_argument("--normal_ratio", type=float, default=1e-3)
    ap.add_argument("--opacity", type=float, default=0.9)
    ap.add_argument("--knn", type=int, default=8)
    ap.add_argument("--patch_filter", default="zero", help="zero | knn (3D filter of the patch rows, see docstring)")
    ap.add_argument("--box_pad", type=float, default=0.15)
    ap.add_argument("--clip", default="shadow", help="shadow | near | none: which closure samples to keep (docstring)")
    ap.add_argument("--clip_near", type=float, default=0.05, help="near: dist to the object <= this x object diagonal")
    ap.add_argument("--clip_dilate", type=int, default=2, help="shadow grid dilation (cells of 2 x spacing)")
    ap.add_argument("--snap", default="local", help="local | none: move samples onto the background surface height")
    ap.add_argument("--snap_r", type=float, default=4.0, help="snap: tangential radius (x spacing)")
    ap.add_argument("--snap_h", type=float, default=0.15, help="snap: height window (x object diagonal)")
    ap.add_argument("--snap_min", type=int, default=5, help="snap: min neighbours")
    ap.add_argument("--planar_min", type=float, default=0.6, help="shadow / snap need this share of the normal tensor")
    ap.add_argument("--under_dist", type=float, default=1.5, help="background rows within this x spacing of the patch")
    ap.add_argument("--drop_under", type=int, default=1, help="1: drop the background rows on the patch (0: keep)")
    ap.add_argument("--fill_shadow", type=int, default=1,
                    help="1: add samples on the object's shadow cells the clipped closure misses (fill_shadow)")
    ap.add_argument("--fill_close", type=int, default=3, help="fill_shadow: closing of the shadow grid (cells)")
    ap.add_argument("--knn_outside", type=int, default=1,
                    help="1: patch kNN colour only from background rows outside the object's shadow (observed rim)")
    ap.add_argument("--knn_margin", type=int, default=2, help="knn_outside: shadow dilation (cells of 1 x spacing)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_write", action="store_true", help="counts only (CPU check)")
    a = ap.parse_args(rest)
    t0 = time.time()
    k = a.obj_label
    model = os.path.realpath(a.model)
    mesh_dir = a.mesh_dir or os.path.join(os.path.dirname(model), "mesh")
    it = a.iteration
    pcd0 = os.path.join(model, "point_cloud", f"iteration_{it}")
    v = PlyData.read(os.path.join(pcd0, "point_cloud.ply"))["vertex"].data
    lab_t = torch.load(os.path.join(pcd0, "labels.pt"), map_location="cpu")
    lab = lab_t.reshape(-1).numpy().astype(np.int64)
    N0 = len(v)
    assert lab.size == N0, f"labels {lab.size} != rows {N0}"
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    obj = lab == k
    bg = lab == 0
    log(f"model {model}: {N0} rows, object {int(obj.sum())}, background {int(bg.sum())}")

    # ---- (a) residue: background centres inside the object volume of tets.npz
    tp = os.path.join(mesh_dir, "tets.npz")
    with np.load(tp) as d:
        tpts, simp, tl = d["points"], d["simplices"].astype(np.int64), d["tet_labels"].astype(np.int64)
        nbrs = d["neighbors"].astype(np.int64) if a.cavities else None
    vol = tl == k
    cav_info = {}
    if a.cavities:
        cav, cav_info = enclosed_cavities(tl, nbrs, k, a.cavity_share)
        del nbrs
    else:
        cav = np.zeros_like(vol)
    log(f"tets {tp}: {len(tl)} tets, label-{k} {int(vol.sum())}, enclosed empty {int(cav.sum())} ({cav_info})")
    P = tpts[simp[vol | cav]]
    is_cav = cav[vol | cav]
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    cand = np.flatnonzero(bg & (xyz >= lo).all(1) & (xyz <= hi).all(1))
    t1 = time.time()
    hit_k = points_in_tets(xyz[cand], P[~is_cav])
    hit_c = points_in_tets(xyz[cand[~hit_k]], P[is_cav]) if is_cav.any() else np.zeros(int((~hit_k).sum()), bool)
    res_k = cand[hit_k]
    res_c = cand[~hit_k][hit_c]
    residue = np.zeros(N0, bool)
    residue[res_k] = True
    residue[res_c] = True
    op = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    log(f"inside test {time.time() - t1:.1f} s: {cand.size} candidates in the tets box -> residue {int(residue.sum())} "
        f"(in label-{k} tets {res_k.size}, in enclosed cavities {res_c.size})")
    rep = {"model": model, "mesh_dir": os.path.realpath(mesh_dir), "rows": N0, "object": int(obj.sum()),
           "background": int(bg.sum()), "tets": {"total": int(len(tl)), "label": int(vol.sum()), **cav_info},
           "residue": {"candidates_in_box": int(cand.size), "total": int(residue.sum()), "in_object_tets": int(res_k.size),
                       "in_cavities": int(res_c.size),
                       "mean_opacity": float(op[residue].mean()) if residue.any() else None,
                       "mean_opacity_background": float(op[bg].mean())}}
    del P, tpts, simp, tl

    # ---- compare with the U-vote clean
    up = find_uvote(_scene_of(model), a.uvote)
    if up and os.path.exists(up):
        cj = json.load(open(up))
        same = os.path.realpath(cj.get("orig_model", "")) == model
        lu = torch.load(os.path.join(cj["model"], "point_cloud", f"iteration_{it}", "labels.pt"),
                        map_location="cpu").reshape(-1).numpy()
        if lu.size == N0 and same:
            uv = (lu == k) & ~obj
            rep["uvote"] = {"clean_json": up, "residue": int(uv.sum()), "both": int((uv & residue).sum()),
                            "tet_only": int((residue & ~uv).sum()), "uvote_only": int((uv & ~residue).sum()),
                            "uvote_only_mean_opacity": float(op[uv & ~residue].mean()) if (uv & ~residue).any() else None}
            log(f"U-vote ({up}): {rep['uvote']}")
        else:
            rep["uvote"] = {"clean_json": up, "skipped": f"different model or row count (same={same}, {lu.size})"}
    else:
        rep["uvote"] = {"skipped": "no clean.json found"}

    # ---- (b) patch Gaussians on the closure
    cp = os.path.join(mesh_dir, f"hole_{k}_closure.ply")
    verts, faces = read_mesh(cp)
    fn, fa = face_normals_areas(verts, faces)
    good = fa > 0
    faces, fn, fa = faces[good], fn[good], fa[good]
    area = float(fa.sum())
    blo, bhi = object_box(xyz, obj, a.box_pad)
    near = bg & ~residue & (xyz >= blo).all(1) & (xyz <= bhi).all(1)
    sc = np.sort(np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64)), 1)
    sp_auto = float(np.median(np.sqrt(sc[near, 1] * sc[near, 2]))) if near.any() else float(np.median(sc[bg, 2]))
    spacing = a.spacing or sp_auto * a.spacing_mult
    # raw samples at the target spacing (cap --max_raw), clip, THEN cap the kept ones at --max_patch (the clip drops
    # 70-90 % of the closure area: carton closure 31.8 units^2, kitchen 6.1, mostly outside the footprint)
    M = int(math.ceil(area / spacing ** 2))
    if M > a.max_raw:
        spacing = math.sqrt(area / a.max_raw)
        M = a.max_raw
    rng = np.random.default_rng(a.seed)
    anchors, fi = sample_faces(verts, faces, fa, M, rng)
    nrm = fn[fi]
    keep = np.flatnonzero(bg & ~residue)
    a_clip, a_snap = argparse.Namespace(**vars(a)), argparse.Namespace(**vars(a))
    a_clip.snap, a_snap.clip = "none", "none"
    anchors, nrm, fi, cs = clip_and_snap(anchors, nrm, fi, xyz[obj], xyz[keep], spacing, a_clip)
    olo, ohi = object_box(xyz, obj, 0.1)                    # shadow grids: stray far label-k rows left out
    xo_core = xyz[obj][((xyz[obj] >= olo) & (xyz[obj] <= ohi)).all(1)]
    if a.fill_shadow and a.clip != "none":
        anchors, nrm, fi, cs["fill_shadow"] = fill_shadow(anchors, nrm, fi, xo_core, spacing,
                                                          (cs["dominant_normal"], cs["planarity"]), a)
    if len(anchors) > a.max_patch:
        sub = np.sort(rng.choice(len(anchors), a.max_patch, replace=False))
        spacing *= math.sqrt(len(anchors) / a.max_patch)
        cs["subsampled"] = {"from": int(len(anchors)), "to": a.max_patch, "spacing": spacing}
        anchors, nrm, fi = anchors[sub], nrm[sub], fi[sub]
    anchors, nrm, fi, cs2 = clip_and_snap(anchors, nrm, fi, xyz[obj], xyz[keep], spacing, a_snap,
                                          frame=(cs["dominant_normal"], cs["planarity"]))
    cs.update({k_: v_ for k_, v_ in cs2.items() if k_ in ("snapped", "interpolated", "shift_median", "shift_abs_p90",
                                                          "interp_shift_median")})
    cs["snap"] = a.snap
    M = len(anchors)
    q = rotmat_to_quat(frame_from_normal(nrm))
    # background rows lying ON the new patch (within --under_dist x spacing of an anchor): the never-seen surface under
    # the object (kitchen: the U-vote residue sits there). Counted always; dropped with --drop_under 1 (default),
    # BEFORE the kNN colour, so the patch does not inherit their dark colour.
    du, _ = cKDTree(anchors).query(xyz[keep], k=1, distance_upper_bound=a.under_dist * spacing, workers=4)
    under = keep[np.isfinite(du)]
    rep["under_patch"] = {"rows": int(under.size), "dropped": bool(a.drop_under), "dist": a.under_dist * spacing}
    if "uvote" in rep and "residue" in rep["uvote"]:
        rep["under_patch"]["also_uvote_residue"] = int(uv[under].sum())
    if a.drop_under and under.size:
        residue[under] = True
        keep = np.flatnonzero(bg & ~residue)
    log(f"background rows on the patch (<= {a.under_dist} x spacing): {under.size} "
        f"({'dropped' if a.drop_under else 'kept'}); {rep['under_patch']}")
    pad = max(20 * spacing, 0.25 * float(np.linalg.norm(verts.max(0) - verts.min(0))))
    sel = keep[((xyz[keep] >= anchors.min(0) - pad) & (xyz[keep] <= anchors.max(0) + pad)).all(1)]
    knn_rep = {"candidates": int(sel.size)}
    if a.knn_outside and cs["planarity"] >= a.planar_min:
        # colour source = background OUTSIDE the object's shadow (+ --knn_margin cells): inside it the kept rows are
        # the never-seen table / contact smear (kitchen review: interior fill samples got median luminance 0.24 from
        # them vs 0.64 for the observed rim), and patch rows no fill sees get no loss in the fit
        sg = ShadowGrid(xo_core, cs["dominant_normal"], spacing, a.fill_close, extra=anchors)
        if sg.ok:
            ins = sg.contains(xyz[sel], a.knn_margin)
            if int((~ins).sum()) >= a.knn:
                sel = sel[~ins]
            knn_rep.update({"in_shadow_excluded": int(ins.sum()), "used": int(sel.size)})
    if sel.size < a.knn:
        sel = keep
    tree = cKDTree(xyz[sel])
    dist, nn = tree.query(anchors, k=a.knn, workers=-1)
    nn = sel[nn]
    w = op[nn]
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    dc = np.stack([(v[f"f_dc_{c}"].astype(np.float64)[nn] * w).sum(1) for c in range(3)], 1)
    log(f"closure {cp}: {len(faces)} faces, area {area:.4g}; spacing {spacing:.4g} (auto {sp_auto:.4g}) -> {M} patch "
        f"Gaussians; kNN colour from {sel.size} kept rows (median distance {float(np.median(dist[:, 0])):.4g})")

    names = v.dtype.names
    new = np.zeros(M, dtype=v.dtype)
    near1 = nn[:, 0]
    for f in names:                          # anything not set below (gaussian_features, occupancy, ...): nearest row
        new[f] = v[f][near1]
    new["x"], new["y"], new["z"] = anchors[:, 0], anchors[:, 1], anchors[:, 2]
    for f in ("nx", "ny", "nz"):
        if f in names:
            new[f] = 0.0
    for c in range(3):
        new[f"f_dc_{c}"] = dc[:, c]
    for f in names:
        if f.startswith("f_rest_"):
            new[f] = 0.0
    new["opacity"] = math.log(a.opacity / (1 - a.opacity))
    new["scale_0"] = new["scale_1"] = math.log(spacing)
    new["scale_2"] = math.log(a.normal_ratio * spacing)
    for i in range(4):
        new[f"rot_{i}"] = q[:, i]
    eff = a.opacity
    if "filter_3D" in names:
        if a.patch_filter == "zero":
            new["filter_3D"] = 0.0
        else:
            f3 = v["filter_3D"].astype(np.float64)[near1]
            s3 = np.array([spacing, spacing, a.normal_ratio * spacing])
            coef = np.sqrt(np.prod(s3 ** 2) / np.prod(s3[None] ** 2 + f3[:, None] ** 2, 1))
            eff = float(np.median(a.opacity * coef))
            log(f"patch_filter knn: median effective opacity {eff:.4f} (raw {a.opacity})")
    rep["patch"] = {"closure": cp, "faces": int(len(faces)), "area": area, "spacing": spacing, "spacing_auto": sp_auto,
                    "n": M, "clip_snap": cs, "normal_ratio": a.normal_ratio, "opacity": a.opacity, "effective_opacity": eff,
                    "patch_filter": a.patch_filter, "knn_rows": int(sel.size), "knn_source": knn_rep,
                    "knn_dist_median": float(np.median(dist[:, 0])), "object_box": [blo.tolist(), bhi.tolist()]}
    rep["dropped_background_total"] = int(residue.sum())     # tet residue + (with --drop_under) rows on the patch
    rep["seconds"] = round(time.time() - t0, 1)
    out = os.path.realpath(a.out)
    os.makedirs(out, exist_ok=True)
    if not a.no_write:
        data = np.concatenate([v, new])
        lab_new = np.concatenate([np.where(residue, k, lab), np.zeros(M, np.int64)])
        dm = os.path.join(out, "model")
        pg = {"rows": torch.arange(N0, N0 + M), "n_orig": N0, "normals": torch.from_numpy(nrm).float(),
              "anchors": torch.from_numpy(anchors).float(), "faces": torch.from_numpy(fi), "spacing": float(spacing),
              "normal_ratio": a.normal_ratio, "residue_rows": torch.from_numpy(np.flatnonzero(residue)),
              "obj_label": k, "closure": cp, "orig_model": model}
        ply = write_model_dir(model, dm, it, data, lab_t, lab_new, {"patch_gaussians.pt": pg})
        rep["model_out"] = dm
        log(f"model -> {ply} ({N0} + {M} rows; labels: object {int((lab_new == k).sum())})")
    dump(os.path.join(out, "seed.json"), rep)
    log(f"seed done in {time.time() - t0:.1f} s -> {out}/seed.json")
    return rep


# ====================================================================== GPU helpers
def _outline(img, m, colour, r=2):
    """(3, H, W) image with the r-px inner outline of bool mask m painted in colour (0-1 rgb)."""
    from beags import vse_masks as vm
    e = m & ~vm.erode(m, r)
    out = img.clone()
    for c in range(3):
        out[c][e] = colour[c]
    return out


def _load_mask_sized(path, W, H):
    from PIL import Image
    im = Image.open(path).convert("L")
    if im.size != (W, H):
        im = im.resize((W, H), Image.NEAREST)
    return torch.from_numpy(np.asarray(im) >= 128)


def _overlap(p, r):
    p, r = p.bool(), r.bool()
    i = int((p & r).sum())
    return {"ref_px": int(r.sum()), "patch_px": int(p.sum()), "inter_px": i,
            "ref_covered_by_patch": round(i / max(int(r.sum()), 1), 4),
            "patch_inside_ref": round(i / max(int(p.sum()), 1), 4),
            "iou": round(i / max(int((p | r).sum()), 1), 4)}


class PatchRaster:
    """nvdiffrast rasteriser of a triangle mesh in a beags.vse_geom.View pinhole (pixel = floor(x/z f + W/2), the
    rasterizer convention; nvdiffrast row 0 = NDC y -1 = image row 0). Own near/far from the mesh depth range."""

    def __init__(self, verts, faces):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.ctx = dr.RasterizeCudaContext()
        self.v = torch.as_tensor(verts, dtype=torch.float32, device="cuda")
        self.f = torch.as_tensor(faces, dtype=torch.int32, device="cuda").contiguous()
        p = self.v[self.f.long()]
        self.fn = torch.nn.functional.normalize(torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=-1), dim=-1)

    @torch.no_grad()
    def __call__(self, view):
        R, t = view.R.cuda(), view.t.cuda()
        xc = self.v @ R + t
        z = xc[:, 2]
        zp = z[z > 0]
        if zp.numel() == 0:                                 # mesh entirely behind the camera
            return (torch.zeros(view.H, view.W, dtype=torch.bool, device="cuda"),
                    torch.zeros(view.H, view.W, device="cuda"),
                    -torch.ones(view.H, view.W, dtype=torch.long, device="cuda"))
        n_, f_ = max(float(zp.min()) * 0.5, 1e-4), float(zp.max()) * 2.0 + 1e-3
        clip = torch.stack([2 * view.fx / view.W * xc[:, 0], 2 * view.fy / view.H * xc[:, 1],
                            (f_ + n_) / (f_ - n_) * z - 2 * f_ * n_ / (f_ - n_), z], -1)
        rast, _ = self.dr.rasterize(self.ctx, clip[None].contiguous(), self.f, resolution=[view.H, view.W])
        tri = rast[0, ..., 3].long() - 1
        hit = tri >= 0
        zpix = self.dr.interpolate(z[None, :, None].contiguous(), rast, self.f)[0][0, ..., 0]
        return hit, zpix, tri


def _ssim_map(x, y, win=11, sigma=1.5):
    g = torch.exp(-(torch.arange(win, device=x.device, dtype=x.dtype) - win // 2) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())
    w = (g[:, None] * g[None, :])[None, None].expand(3, 1, win, win).contiguous()

    def f(t):
        return torch.nn.functional.conv2d(t[None], w, padding=win // 2, groups=3)[0]
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))


def _patch_info(model_path):
    p = os.path.join(model_path, "patch_gaussians.pt")
    return torch.load(p, map_location="cpu", weights_only=False) if os.path.exists(p) else None


# ====================================================================== patch (GPU)
def cmd_patch(rest):
    _need_gpu("patch", rest)
    sys.argv = [sys.argv[0]] + rest
    from beags.common import load_model, parse_args
    from beags import vse_geom as vg
    from beags import vse_masks as vm
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_g5_probe as g5

    def add_args(p):
        p.add_argument("--out", required=True)
        p.add_argument("--closure", default="", help="default: patch_gaussians.pt 'closure', else <model>/../mesh")
        p.add_argument("--source", default="gaussians", help="gaussians (seeded patch, needs seed) | closure (raw mesh)")
        p.add_argument("--quad", type=float, default=1.0, help="gaussians: square half-side x spacing")
        p.add_argument("--keys", default="", help="comma list of key dirs (prep.json 'key')")
        p.add_argument("--dilate", type=int, default=6)
        p.add_argument("--ztol", type=float, default=0.02)
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--n_show", type=int, default=6)

    dataset, pipe, opt, a = parse_args("SI-DG patch masks", add_args)
    out = os.path.realpath(a.out)
    mp = os.path.realpath(dataset.model_path)
    scene, g = load_model(dataset, a.iteration, with_labels=True)
    labels = g.labels.reshape(-1)
    obj = labels == a.obj_label
    keep = ~obj
    pg = _patch_info(mp)
    if pg is not None:
        keep[int(pg["n_orig"]):] = False
    closure = a.closure or (pg["closure"] if pg is not None else
                            os.path.join(os.path.dirname(mp), "mesh", f"hole_{a.obj_label}_closure.ply"))
    source = a.source if pg is not None else "closure"
    if source == "gaussians":
        # the patch AS SEEDED (after clip / snap): one tangent square of half-side --quad x spacing per patch Gaussian
        verts, faces = patch_quads(pg["anchors"].double().numpy(), pg["normals"].double().numpy(),
                                   a.quad * float(pg["spacing"]))
    else:
        verts, faces = read_mesh(closure)
        _, fa = face_normals_areas(verts, faces)
        faces = faces[fa > 0]
    pr = PatchRaster(verts, faces)
    train = list(scene.getTrainCameras())
    log(f"{len(train)} training cameras; patch source {source} ({len(faces)} triangles; closure {closure}); background rows {int(keep.sum())} "
        f"(object/residue {int(obj.sum())}, patch rows excluded: {pg is not None})")
    pdir = os.path.join(out, "patch_masks")
    os.makedirs(pdir, exist_ok=True)
    per, masks, facing = {}, {}, []
    for c in train:
        view = vg.View.from_camera(c, "cuda")
        with torch.no_grad():
            D = vg.render_geom(c, g, pipe, mask=keep)["D"]
        hit, zpix, tri = pr(view)
        vis = hit & ((D <= 0) | (zpix <= D * (1 + a.ztol)))
        m = vm.dilate(vis.cpu(), a.dilate)
        nm = _plain(c.image_name)
        s2.save_mask(os.path.join(pdir, f"{nm}.png"), m)
        masks[c.image_name] = m
        if bool(vis.any()):
            # orientation check: face normal toward the camera on visible pixels (informational; Gaussians are sign-free)
            dirs, o = vg.pixel_rays(view, "cuda")
            nf = pr.fn[tri[vis]]
            facing.append(float(((nf * -dirs[vis]).sum(-1) > 0).float().mean()))
        per[nm] = {"hit_px": int(hit.sum()), "visible_px": int(vis.sum()), "mask_px": int(m.sum()),
                   "occluded_share": round(1 - float(vis.sum()) / max(float(hit.sum()), 1), 4)}
    nz = [k_ for k_, v_ in per.items() if v_["mask_px"] > 0]
    log(f"patch masks: {len(nz)}/{len(train)} views see the patch -> {pdir}")

    # ---- overview grid: views with the largest masks spread over the camera list
    order = [c for c in train if per[_plain(c.image_name)]["mask_px"] > 0]
    pick = [order[int(i)] for i in np.unique(np.linspace(0, len(order) - 1, min(a.n_show, len(order))).round()
                                            .astype(int))] if order else []
    rows = []
    for c in pick:
        with torch.no_grad():
            rm = vg.render_geom(c, g, pipe, mask=keep)["rgb"].clamp(0, 1).cpu()
        ph = c.original_image[:3].float().cpu()
        m = masks[c.image_name]
        rows.append((_plain(c.image_name), [g5.img_tile(ph), g5.img_tile(rm), g5.img_tile(_outline(rm, m, (1, 0, 0))),
                                            g5.mask_tile(m)]))
    if rows:
        s1.save_grid(os.path.join(out, "grid_patch.jpg"), rows,
                     ["photo", "removal render (background rows)", "removal + DG patch mask (red outline)",
                      "DG patch mask (white = patch visible)"], 320,
                     header=f"SI-DG patch masks ({source}: {'seeded patch Gaussians as tangent squares' if source == 'gaussians' else 'raw closure mesh'}), z-tested against the removal depth "
                            f"(tol {a.ztol}), dilated {a.dilate} px; rows = training views")

    # ---- key dirs
    by = {_plain(c.image_name): c for c in train}
    keys_rep = {}
    for kd in [x for x in a.keys.split(",") if x]:
        kd = os.path.realpath(kd)
        pj = os.path.join(kd, "prep.json")
        if not os.path.exists(pj):
            log(f"WARNING {pj} missing: key dir skipped")
            continue
        prep = json.load(open(pj))
        stem = prep["key"]
        if stem not in by:
            log(f"WARNING key {stem} of {kd} is not a training camera: skipped")
            keys_rep[kd] = {"key": stem, "skipped": "not a training camera"}
            continue
        c = by[stem]
        W, H = int(prep.get("W", c.image_width)), int(prep.get("H", c.image_height))
        m = masks[c.image_name]
        if tuple(m.shape) != (H, W):
            m = torch.nn.functional.interpolate(m[None, None].float(), size=(H, W), mode="nearest")[0, 0] > 0.5
        dd = os.path.join(kd, "dg")
        os.makedirs(dd, exist_ok=True)
        s2.save_mask(os.path.join(dd, "patch_mask.png"), m)
        refs = {}
        for nm_, rel in (("g_mask", "g_mask.png"), ("hole", "hole.png"), ("footprint_shadow", "footprint/mask_shadow.png"),
                         ("footprint_contact", "footprint/mask_contact.png"), ("silhouette", "silhouette.png")):
            pth = os.path.join(kd, rel)
            if os.path.exists(pth):
                refs[nm_] = _load_mask_sized(pth, W, H)
        ov = {nm_: _overlap(m, r) for nm_, r in refs.items()}
        kp = os.path.join(kd, "key_photo.png")
        rp = os.path.join(kd, "removal_render.png")
        photo = s2.load_img(kp, (W, H)) if os.path.exists(kp) else c.original_image[:3].float().cpu()
        if os.path.exists(rp):
            rem = s2.load_img(rp, (W, H))
        else:
            with torch.no_grad():
                rem = vg.render_geom(c, g, pipe, mask=keep)["rgb"].clamp(0, 1).cpu()
        t_patch = _outline(rem, m, (1, 0, 0))
        t_cur = rem
        if "g_mask" in refs:
            t_cur = _outline(t_cur, refs["g_mask"], (1, 1, 0))
        if "hole" in refs:
            t_cur = _outline(t_cur, refs["hole"], (0, 1, 1))
        t_cur = _outline(t_cur, m, (1, 0, 0))
        tiles = [g5.img_tile(photo), g5.img_tile(rem), g5.img_tile(t_patch), g5.img_tile(t_cur)]
        titles = ["key photo", "removal render", "removal + DG patch mask (red)",
                  "red = DG patch, yellow = current g_mask, cyan = hole"]
        if "footprint_shadow" in refs:
            t_fp = _outline(_outline(rem, refs["footprint_shadow"], (0, 1, 0)), m, (1, 0, 0))
            tiles.append(g5.img_tile(t_fp))
            titles.append("red = DG patch, green = footprint SHADOW")
        cov = ", ".join(f"{k_}: covers {v_['ref_covered_by_patch']:.2f} / inside {v_['patch_inside_ref']:.2f}"
                        for k_, v_ in ov.items())
        s1.save_grid(os.path.join(dd, "grid_patch.jpg"), [(stem, tiles)], titles, 360,
                     header=f"SI-DG patch mask at key {stem} ({os.path.basename(kd)}): {cov}")
        dump(os.path.join(dd, "overlap.json"), {"key": stem, "closure": closure, "ztol": a.ztol, "dilate": a.dilate,
                                                "overlap": ov})
        keys_rep[kd] = {"key": stem, "overlap": ov}
        log(f"key {stem} ({kd}): {json.dumps(ov)}")
    dump(os.path.join(out, "patch.json"), {
        "model": mp, "closure": closure, "source": source, "faces": int(len(faces)), "ztol": a.ztol, "dilate": a.dilate,
        "views_with_patch": len(nz), "views": len(train),
        "facing_share_median": float(np.median(facing)) if facing else None, "keys": keys_rep, "per_view": per})
    log(f"patch done -> {out}")


# ====================================================================== fit (GPU)
class FitModel:
    """Just what gaussian_renderer.ours.render_ours reads from a GaussianModel, over the KEPT rows, with the
    trainable subset composed in every iteration (frozen base tensors + trainable rows)."""

    def __init__(self, base, filt, sh_degree):
        self.b = base
        self.filt = filt
        self.active_sh_degree = sh_degree
        self.use_unbounded_opacity = False
        self.cur = dict(base)

    def compose(self, T, P, pT, pP):
        c = {}
        for k_ in ("xyz", "dc", "rest", "opa"):
            t = self.b[k_].clone()
            t[T] = pT[k_]
            c[k_] = t
        for k_ in ("scl", "rot"):
            t = self.b[k_].clone()
            t[P] = pP[k_]
            c[k_] = t
        self.cur = c
        return c

    @property
    def _xyz(self):
        return self.cur["xyz"]

    @property
    def get_xyz(self):
        return self.cur["xyz"]

    @property
    def get_rotation(self):
        return torch.nn.functional.normalize(self.cur["rot"], dim=-1)

    @property
    def get_features(self):
        return torch.cat([self.cur["dc"], self.cur["rest"]], 1)

    @property
    def get_scaling_n_opacity_with_3D_filter(self):
        s = torch.exp(self.cur["scl"])
        o = torch.sigmoid(self.cur["opa"])
        s2_ = s * s
        s2f = s2_ + self.filt * self.filt
        coef = torch.sqrt(s2_.prod(1) / s2f.prod(1))
        return torch.sqrt(s2f), o * coef[:, None]


def cmd_fit(rest):
    _need_gpu("fit", rest)
    sys.argv = [sys.argv[0]] + rest
    from beags.common import load_model, parse_args
    from beags import vse_geom as vg
    from beags import vse_masks as vm
    from gaussian_renderer.ours import render_ours
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_g5_probe as g5

    def add_args(p):
        p.add_argument("--out", required=True, help="DG dir (reads <out>/patch_masks, writes <out>/<tag>)")
        p.add_argument("--fills", default="", help="STEM=comp.png,... (inpainted key images; mask.png beside = fill mask)")
        p.add_argument("--tag", default="fit")
        p.add_argument("--iters", type=int, default=1000)
        p.add_argument("--p_fill", type=float, default=0.4, help="share of iterations on a fill view")
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--box_pad", type=float, default=0.15)
        p.add_argument("--sil_grow", type=int, default=8)
        p.add_argument("--outside", default="replay", help="replay | photo (target outside patch + silhouette)")
        p.add_argument("--ztol", type=float, default=0.02)
        p.add_argument("--w_ssim", type=float, default=0.2)
        p.add_argument("--lr_dc", type=float, default=0.0025)
        p.add_argument("--lr_rest_div", type=float, default=20.0)
        p.add_argument("--lr_opa", type=float, default=0.025)
        p.add_argument("--lr_xyz", type=float, default=0.02, help="x spacing")
        p.add_argument("--lr_scale", type=float, default=0.005)
        p.add_argument("--lr_rot", type=float, default=0.001)
        p.add_argument("--w_normal", type=float, default=1.0, help="(offset along n / spacing)^2")
        p.add_argument("--w_rot", type=float, default=1.0, help="1 - <axis_z, n>^2")
        p.add_argument("--w_flat", type=float, default=1.0)
        p.add_argument("--max_flat_ratio", type=float, default=0.01)
        p.add_argument("--normal_trust", type=float, default=0.5, help="|offset along n| <= this x spacing")
        p.add_argument("--tan_trust", type=float, default=1.0, help="|tangential offset| <= this x spacing")
        p.add_argument("--xyz_trust", type=float, default=0.5, help="non-patch rows in the box: |dx| <= this x spacing")
        p.add_argument("--n_eval", type=int, default=8)
        p.add_argument("--orbit_frames", type=int, default=90)
        p.add_argument("--orbit_fps", type=int, default=10)
        p.add_argument("--log_every", type=int, default=100)

    dataset, pipe, opt, a = parse_args("SI-DG texture fit", add_args)
    if dataset.use_unbounded_opacity:
        raise SystemExit("[si_dg] use_unbounded_opacity models are not supported by the DG fit")
    out = os.path.realpath(a.out)
    mp = os.path.realpath(dataset.model_path)
    pg = _patch_info(mp)
    if pg is None:
        raise SystemExit(f"[si_dg] {mp}/patch_gaussians.pt missing: run seed first and fit its <out>/model")
    pdir = os.path.join(out, "patch_masks")
    if not os.path.isdir(pdir):
        raise SystemExit(f"[si_dg] {pdir} missing: run patch first")
    fdir = os.path.join(out, a.tag)
    os.makedirs(fdir, exist_ok=True)
    t0 = time.time()
    scene, g = load_model(dataset, a.iteration, with_labels=True)
    it = int(scene.loaded_iter)
    k = a.obj_label
    labels = g.labels.reshape(-1)
    n_all = labels.numel()
    n_orig = int(pg["n_orig"])
    is_patch_all = torch.zeros(n_all, dtype=torch.bool, device="cuda")
    is_patch_all[n_orig:] = True
    obj_all = labels == k
    keep_all = ~obj_all
    res_all = torch.zeros(n_all, dtype=torch.bool, device="cuda")
    res_all[pg["residue_rows"].cuda()] = True
    orig_obj_all = obj_all & ~res_all                       # the original label-1 rows (for "removal (original)")
    kidx = torch.nonzero(keep_all, as_tuple=True)[0]
    pos = -torch.ones(n_all, dtype=torch.long, device="cuda")
    pos[kidx] = torch.arange(kidx.numel(), device="cuda")
    is_patch = is_patch_all[kidx]
    P = torch.nonzero(is_patch, as_tuple=True)[0]
    sp = float(pg["spacing"])
    nrm = pg["normals"].cuda()
    anc = pg["anchors"].cuda()

    def nf(t):
        return torch.nan_to_num(t.detach().float(), nan=0.0, posinf=9.0, neginf=-9.0)
    base = {"xyz": nf(g._xyz[kidx]), "dc": nf(g._features_dc[kidx]), "rest": nf(g._features_rest[kidx]),
            "opa": nf(g._opacity[kidx]), "scl": nf(g._scaling[kidx]), "rot": nf(g._rotation[kidx])}
    filt = g.filter_3D.detach()[kidx].float() if getattr(g, "use_mip_filter", False) and g.filter_3D is not None \
        else torch.zeros(kidx.numel(), 1, device="cuda")
    fm = FitModel(base, filt, g.active_sh_degree)

    # ---- trainable rows: background rows in the object's padded box (+ the patch box) and every patch row
    xyz_np = g._xyz.detach().cpu().numpy()
    blo, bhi = object_box(xyz_np, obj_all.cpu().numpy(), a.box_pad)
    a_np = anc.cpu().numpy()
    plo, phi = a_np.min(0) - 2 * sp, a_np.max(0) + 2 * sp
    blo, bhi = np.minimum(blo, plo), np.maximum(bhi, phi)
    bx = base["xyz"]
    inbox = ((bx >= torch.tensor(blo, device="cuda").float()) & (bx <= torch.tensor(bhi, device="cuda").float())).all(1)
    T = torch.nonzero(inbox | is_patch, as_tuple=True)[0]
    tpos = -torch.ones(kidx.numel(), dtype=torch.long, device="cuda")
    tpos[T] = torch.arange(T.numel(), device="cuda")
    PT = tpos[P]                                            # patch rows inside the trainable subset
    nonpatch_T = ~is_patch[T]
    log(f"model {mp}: {n_all} rows, kept {kidx.numel()} (patch {P.numel()}), trainable {T.numel()} "
        f"({int(nonpatch_T.sum())} background rows in the box); spacing {sp:.4g}")

    train = list(scene.getTrainCameras())
    by = {_plain(c.image_name): c for c in train}
    fills = {}
    for item in [x for x in a.fills.split(",") if x]:
        stem, path = item.split("=", 1)
        if stem not in by:
            raise SystemExit(f"[si_dg] fill stem {stem} is not a training camera")
        fills[stem] = path
    log(f"fills: {fills or 'none (no loss inside any patch mask)'}")

    @torch.no_grad()
    def sil_of(c):
        return (vg.render_geom(c, g, pipe, mask=obj_all)["A"] >= 0.5).cpu()

    # ---- targets
    keep_np = keep_all & ~is_patch_all                       # background rows without the patch (cleaned removal)
    views = []
    fill_meta = {}
    for c in train:
        nm = _plain(c.image_name)
        pm = s2.load_mask(os.path.join(pdir, f"{nm}.png"))
        sil = sil_of(c)
        if not (bool(pm.any()) or bool(sil.any())) and nm not in fills:
            continue
        H, W = int(c.image_height), int(c.image_width)
        with torch.no_grad():
            rep = vg.render_geom(c, g, pipe, mask=keep_np)["rgb"].clamp(0, 1).cpu() if a.outside == "replay" else \
                c.original_image[:3].float().cpu().clamp(0, 1)
        hole = vm.dilate(sil, a.sil_grow)
        if nm in fills:
            fimg = s2.load_img(fills[nm], (W, H))
            mpth = os.path.join(os.path.dirname(fills[nm]), "mask.png")
            if not os.path.exists(mpth) and os.path.basename(os.path.dirname(fills[nm])) == "compose":
                # Qwen fill (<key>/compose/comp_qg5a2.png, FILL_TAG=qwen): it was inpainted inside <key>/g_mask.png
                # (outside it the comp = removal render, review check: mean |comp - removal| 1.3/255 on kitchen k1)
                mpth = os.path.join(os.path.dirname(os.path.dirname(fills[nm])), "g_mask.png")
            fmask = _load_mask_sized(mpth, W, H) if os.path.exists(mpth) else torch.zeros(H, W, dtype=torch.bool)
            Mf = pm | fmask
            tgt = torch.where(Mf[None], fimg, rep)
            Wt = ~(hole & ~Mf)
            fill_meta[nm] = {"fill": fills[nm], "fill_mask": mpth if os.path.exists(mpth) else None,
                             "patch_px": int(pm.sum()), "fill_mask_px": int(fmask.sum()), "target_px": int(Mf.sum())}
            views.append({"cam": c, "name": nm, "tgt": tgt.half(), "W": Wt, "fill": True, "Mf": Mf, "pm": pm})
        else:
            Wt = ~(hole | pm)
            views.append({"cam": c, "name": nm, "tgt": rep.half(), "W": Wt, "fill": False, "pm": pm})
    fv_ = [v_ for v_ in views if v_["fill"]]
    rv_ = [v_ for v_ in views if not v_["fill"]]
    log(f"targets: {len(views)} views see the object or the patch ({len(fv_)} fill views, {len(rv_)} replay views; "
        f"outside = {a.outside})")

    # ---- patch colour init from the fills (z-tested projection, |cos|-weighted average)
    acc = torch.zeros(P.numel(), 3, device="cuda")
    wsum = torch.zeros(P.numel(), device="cuda")
    keep_wp = keep_all                                       # with the patch: the patch itself is the visible surface
    for v_ in fv_:
        c = v_["cam"]
        view = vg.View.from_camera(c, "cuda")
        with torch.no_grad():
            D = vg.render_geom(c, g, pipe, mask=keep_wp)["D"]
        col, row, z, inside = vg.project(view, anc)
        ok = inside.clone()
        dz = torch.zeros_like(z)
        dz[inside] = D[row[inside], col[inside]]
        ok &= (dz <= 0) | (z <= dz * (1 + a.ztol))
        Mf = v_["Mf"].cuda()
        ok[inside] &= Mf[row[inside], col[inside]]
        fimg = v_["tgt"].float().cuda()
        cosw = (nrm * torch.nn.functional.normalize(view.centre.cuda()[None] - anc, dim=-1)).sum(-1).abs()
        idx = torch.nonzero(ok, as_tuple=True)[0]
        acc[idx] += cosw[idx, None] * fimg[:, row[idx], col[idx]].T
        wsum[idx] += cosw[idx]
        v_["init_seen"] = int(idx.numel())
    seen = wsum > 1e-6
    if bool(seen.any()):
        rgb0 = (acc[seen] / wsum[seen, None]).clamp(0, 1)
        dc_new = base["dc"].clone()
        dc_new[P[seen], 0, :] = (rgb0 - 0.5) / C0
        base["dc"] = dc_new
        fm.b = base
    log(f"colour init: {int(seen.sum())}/{P.numel()} patch Gaussians seen by a fill")

    # ---- parameters
    pT = {k_: base[k_][T].clone().requires_grad_(True) for k_ in ("xyz", "dc", "rest", "opa")}
    pP = {k_: base[k_][P].clone().requires_grad_(True) for k_ in ("scl", "rot")}
    xyz_start = base["xyz"][T].clone()
    optim = torch.optim.Adam([
        {"params": [pT["dc"]], "lr": a.lr_dc}, {"params": [pT["rest"]], "lr": a.lr_dc / a.lr_rest_div},
        {"params": [pT["opa"]], "lr": a.lr_opa}, {"params": [pT["xyz"]], "lr": a.lr_xyz * sp},
        {"params": [pP["scl"]], "lr": a.lr_scale}, {"params": [pP["rot"]], "lr": a.lr_rot}], eps=1e-15)
    bg = torch.zeros(3, device="cuda")
    rng = np.random.default_rng(0)
    hist = []

    def render_fm(c):
        return render_ours(c, fm, pipe, bg)["render"]

    with torch.no_grad():
        fm.compose(T, P, pT, pP)
        seed_state = {k_: v_.detach().clone() for k_, v_ in fm.cur.items()}
    t1 = time.time()
    for i in range(1, a.iters + 1):
        pool = fv_ if (fv_ and (rng.random() < a.p_fill or not rv_)) else rv_
        v_ = pool[int(rng.integers(len(pool)))]
        fm.compose(T, P, pT, pP)
        rgb = render_fm(v_["cam"])
        tgt = v_["tgt"].cuda().float()
        Wm = v_["W"].cuda().float()[None]
        den = Wm.sum() * 3 + 1e-6
        l1 = ((rgb - tgt).abs() * Wm).sum() / den
        ds = ((1 - _ssim_map(rgb, tgt)) * Wm).sum() / den
        xp = pT["xyz"][PT]
        off = xp - anc
        on = (off * nrm).sum(-1)
        l_n = ((on / sp) ** 2).mean()
        R = vg.quat_to_rotmat(pP["rot"])
        l_r = (1 - (R[:, :, 2] * nrm).sum(-1) ** 2).mean()
        l_f = torch.relu(pP["scl"][:, 2] - torch.minimum(pP["scl"][:, 0], pP["scl"][:, 1])
                         - math.log(a.max_flat_ratio)).mean()
        loss = l1 + a.w_ssim * ds + a.w_normal * l_n + a.w_rot * l_r + a.w_flat * l_f
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        with torch.no_grad():                               # trust regions (constraints, not freezing)
            xp = pT["xyz"][PT]
            off = xp - anc
            on = (off * nrm).sum(-1, keepdim=True)
            tan = off - on * nrm
            tl = tan.norm(dim=-1, keepdim=True)
            tan = tan * torch.clamp(a.tan_trust * sp / tl.clamp_min(1e-12), max=1.0)
            on = on.clamp(-a.normal_trust * sp, a.normal_trust * sp)
            pT["xyz"][PT] = anc + tan + on * nrm
            npi = torch.nonzero(nonpatch_T, as_tuple=True)[0]
            d = pT["xyz"][npi] - xyz_start[npi]
            dl = d.norm(dim=-1, keepdim=True)
            pT["xyz"][npi] = xyz_start[npi] + d * torch.clamp(a.xyz_trust * sp / dl.clamp_min(1e-12), max=1.0)
        if i % a.log_every == 0 or i == 1 or i == a.iters:
            h = {"it": i, "loss": float(loss), "l1": float(l1), "dssim": float(ds), "l_normal": float(l_n),
                 "l_rot": float(l_r), "l_flat": float(l_f), "view": v_["name"], "fill": v_["fill"]}
            hist.append(h)
            log(f"it {i}/{a.iters} {json.dumps(h)} ({time.time() - t1:.0f} s)")
    with torch.no_grad():
        fm.compose(T, P, pT, pP)
        fit_state = {k_: v_.detach().clone() for k_, v_ in fm.cur.items()}

    # ---- write the fitted model (all rows: object / residue unchanged, kept rows updated)
    from plyfile import PlyData
    src_ply = os.path.join(mp, "point_cloud", f"iteration_{it}", "point_cloud.ply")
    data = PlyData.read(src_ply)["vertex"].data.copy()
    ki = kidx.cpu().numpy()
    st = {k_: v_.cpu().numpy() for k_, v_ in fit_state.items()}
    data["x"][ki], data["y"][ki], data["z"][ki] = st["xyz"][:, 0], st["xyz"][:, 1], st["xyz"][:, 2]
    for c_ in range(3):
        data[f"f_dc_{c_}"][ki] = st["dc"][:, 0, c_]
    rest_names = sorted([f for f in data.dtype.names if f.startswith("f_rest_")], key=lambda s_: int(s_.split("_")[-1]))
    rest_flat = np.transpose(st["rest"], (0, 2, 1)).reshape(len(ki), -1)   # save_ply layout: (N, 3 * n_rest)
    for j, f in enumerate(rest_names):
        data[f][ki] = rest_flat[:, j]
    data["opacity"][ki] = st["opa"][:, 0]
    for j in range(3):
        data[f"scale_{j}"][ki] = st["scl"][:, j]
    for j in range(4):
        data[f"rot_{j}"][ki] = st["rot"][:, j]
    lab_ref = torch.load(os.path.join(mp, "point_cloud", f"iteration_{it}", "labels.pt"), map_location="cpu")
    dm = os.path.join(fdir, "model")
    write_model_dir(mp, dm, it, data, lab_ref, lab_ref.reshape(-1).numpy(), {"patch_gaussians.pt": pg})
    log(f"fitted model -> {dm}")

    # ---- eval: 8 training views by angle about the object, fill views marked; orbit video
    obj_c = g._xyz.detach()[obj_all].mean(0).cpu()
    ref_cam = by[next(iter(fills))] if fills else max(views, key=lambda v_: int(v_["pm"].sum()))["cam"]
    kd = torch.nn.functional.normalize((vg.View.from_camera(ref_cam).centre - obj_c).reshape(1, 3), dim=-1)[0]
    cand = []
    for c in train:
        sil = sil_of(c)
        if float(sil.float().mean()) > 0.001:
            cand.append((g5.obj_angle(vg.View.from_camera(c).centre, obj_c, kd), c))
    cand.sort(key=lambda t_: t_[0])
    fl = [t_ for t_ in cand if _plain(t_[1].image_name) in fills][:max(2, a.n_eval // 2)]   # every fill view (4 keys)
    nf_ = [t_ for t_ in cand if _plain(t_[1].image_name) not in fills]
    n_rest = max(1, a.n_eval - len(fl))
    pk = np.unique(np.linspace(0, len(nf_) - 1, min(n_rest, len(nf_))).round().astype(int)) if nf_ else []
    ev = sorted(fl + [nf_[int(j)] for j in pk], key=lambda t_: t_[0])
    edir = os.path.join(fdir, "eval")
    os.makedirs(os.path.join(edir, "renders"), exist_ok=True)

    def render_state(c, stt):
        fm.cur = stt
        with torch.no_grad():
            return render_ours(c, fm, pipe, bg)["render"].clamp(0, 1).cpu()
    rows, per = [], {}
    for ang, c in ev:
        nm = _plain(c.image_name)
        with torch.no_grad():
            r_orig = vg.render_geom(c, g, pipe, mask=~orig_obj_all & ~is_patch_all)["rgb"].clamp(0, 1).cpu()
            r_clean = vg.render_geom(c, g, pipe, mask=keep_np)["rgb"].clamp(0, 1).cpu()
        r_seed = render_state(c, seed_state)
        r_fit = render_state(c, fit_state)
        ph = c.original_image[:3].float().cpu().clamp(0, 1)
        pm = s2.load_mask(os.path.join(pdir, f"{nm}.png"))
        hole = vm.dilate(sil_of(c), a.sil_grow) | pm
        for tag_, im in (("removal", r_orig), ("clean", r_clean), ("seed", r_seed), ("fit", r_fit)):
            s2.save_png(os.path.join(edir, "renders", f"{nm}_{tag_}.png"), im)
        per[nm] = {"angle_deg": round(float(ang), 1), "fill": nm in fills,
                   "psnr_fit_vs_photo_outside": vm.psnr_on(r_fit, ph, ~hole),
                   "psnr_removal_vs_photo_outside": vm.psnr_on(r_orig, ph, ~hole)}
        rows.append((f"{nm} {ang:.0f} deg{' FILL' if nm in fills else ''}",
                     [g5.img_tile(ph), g5.img_tile(r_orig), g5.img_tile(r_clean), g5.img_tile(r_seed),
                      g5.img_tile(r_fit), g5.mask_tile(pm)]))
    d_ = [v_["psnr_fit_vs_photo_outside"] - v_["psnr_removal_vs_photo_outside"] for v_ in per.values()
          if v_["psnr_fit_vs_photo_outside"] is not None and v_["psnr_removal_vs_photo_outside"] is not None]
    s1.save_grid(os.path.join(edir, "grid_eval.jpg"), rows,
                 ["photo", "removal render (original labels)", "removal after DG clean (tet + under-patch rows, no patch)",
                  "DG seed (patch Gaussians, kNN / fill colour)", f"DG fit ({a.iters} it)",
                  "patch mask (white; FILL rows = fill target)"], 300,
                 header=f"SI-DG eval: training views by angle about the object (row label = view, FILL = has a fill); "
                        f"outside-hole PSNR delta vs removal {np.mean(d_) if d_ else float('nan'):+.2f} dB; judge by eye")
    try:
        import vse_video as vv
        from PIL import Image as _I, ImageDraw as _D
        oc = cand[::max(1, len(cand) // a.orbit_frames)]
        wr = vv.Writer(edir, "orbit_removal_vs_dg")
        for ang, c in oc:
            with torch.no_grad():
                r0 = vv.fit_w(vv.to_pil(vg.render_geom(c, g, pipe, mask=~orig_obj_all & ~is_patch_all)["rgb"]
                                        .clamp(0, 1)), 480)
            rf = vv.fit_w(vv.to_pil(render_state(c, fit_state)), 480)
            fr = _I.new("RGB", (r0.width * 2 + (r0.width * 2) % 2, r0.height + 22 + r0.height % 2), (255, 255, 255))
            fr.paste(r0, (0, 22))
            fr.paste(rf, (r0.width, 22))
            dr_ = _D.Draw(fr)
            dr_.text((6, 5), f"removal state (original labels)  {_plain(c.image_name)}  {ang:.0f} deg", fill=(0, 0, 0))
            dr_.text((r0.width + 6, 5), f"SI-DG ({a.tag})", fill=(0, 0, 0))
            wr.add(fr)
        wr.close(a.orbit_fps)
    except Exception as e:                                   # the video is a convenience, never fail the fit on it
        log(f"WARNING orbit video failed: {e!r}")
    dump(os.path.join(edir, "eval.json"), {"views": per, "mean_delta_outside_db": float(np.mean(d_)) if d_ else None})
    dump(os.path.join(fdir, "fit.json"), {
        "model_in": mp, "model_out": dm, "fills": fill_meta, "iters": a.iters, "seconds": round(time.time() - t0, 1),
        "rows": {"all": n_all, "kept": int(kidx.numel()), "patch": int(P.numel()), "trainable": int(T.numel())},
        "colour_init_seen": int(seen.sum()), "views": len(views), "fill_views": len(fv_), "outside": a.outside,
        "flags": {k_: getattr(a, k_) for k_ in ("p_fill", "box_pad", "sil_grow", "ztol", "w_ssim", "lr_dc", "lr_opa",
                                                 "lr_xyz", "lr_scale", "lr_rot", "w_normal", "w_rot", "w_flat",
                                                 "max_flat_ratio", "normal_trust", "tan_trust", "xyz_trust")},
        "history": hist})
    log(f"fit done in {time.time() - t0:.0f} s -> {fdir}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = {"seed": cmd_seed, "patch": cmd_patch, "fit": cmd_fit}
    if not argv or argv[0] not in cmds:
        raise SystemExit(f"[si_dg] usage: si_dg.py {{{'|'.join(cmds)}}} ... (see the module docstring)")
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
