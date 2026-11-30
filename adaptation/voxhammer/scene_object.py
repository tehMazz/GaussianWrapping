#!/usr/bin/env python
"""Kitchen object (BEA-GS label 1) <-> VoxHammer / TRELLIS adapter (ours; upstream files are not edited).

Frames
  C  COLMAP world of the GW/BEA-GS model (label_1 mesh + Gaussians, cameras in opencv_cameras.json).
  N  VoxHammer/TRELLIS normalized frame: Blender world, Z up, object in [-0.5, 0.5]^3. Every TRELLIS
     quantity (render/transforms.json, mesh.ply, voxels.ply, SS / SLat coords, decoded GS and mesh) is in N.
  Similarity T (transform.json):  p_N = s * R @ p_C + o,   p_C = R^T @ (p_N - o) / s.
     R rows = the N axes written in C: z = scene up (table normal, or camera mean up), y = -front
     (front = the object's main horizontal principal axis, signed by skewness: glTF "front" = +Z_gltf = -Y_N),
     x = y cross z. s, o = bpy_render.normalize_scene's rule applied to the rotated mesh:
     s = 1 / max(bbox extent), o centres the bbox, so model.glb lands exactly where upstream would put it
     (upstream re-normalization of model.glb is then the identity up to float32, checked in transform.json).
  glTF files are Y-up: (x, y, z)_gltf = (x_N, z_N, -y_N); Blender's importer maps them back to N.
  run_edit.py's output_gaussians.ply (Gaussian.save_ply default transform) is (x_N, -z_N, y_N).

Subcommands (outputs flat in --out, default $BG/output/voxhammer/kitchen/roundtrip)
  prep       CPU: T, transform.json, model.glb, render/{mesh.ply, voxels.ply, transforms.json};
             GPU (unless --no_render): render/{000..149}.png from our label-1 Gaussians (RGBA, straight alpha),
             images/{2d_render,2d_edit,2d_mask}.png at upstream's conditioning camera, prep_preview.jpg.
  roundtrip  GPU: upstream extract_features -> SS enc/dec (occupancy IoU) + SLat enc -> dec (gaussian, mesh);
             decoded_gs_{N,colmap}.ply (Inria, SH0), decoded_mesh_{N,colmap}.ply, roundtrip_stats.json.
  metrics    GPU: (a) 150 canonical views, (b) COLMAP test views (composites with label_0), (c) Chamfer-L1 /
             F-score, (d) bboxes -> metrics[_tag].json, roundtrip_grid[_tag].jpg, canonical_grid[_tag].jpg.
  splice     CPU: original label-1 Gaussians outside a box + TRELLIS Gaussians inside -> label_1_edited.ply,
             scene_edited.ply (+ labels .npy), splice_info.json; with --mesh_edited also mesh_edited.ply (label_1
             mesh outside the box + edited mesh inside, C) and mesh_edited_full_colmap.ply.
  mask       CPU: box (C or N) -> mask.glb (N, glTF Y-up), voxels_delete_preview.ply (exact vectorized volume
             rule of util_voxel_filtering), images/2d_mask.png at the conditioning camera (--mask2d box | voxels |
             union, --mask2d_dilate), mask_preview.png, mask2d_overlay.png.
  preset     print an edit preset of edits/kitchen.json as shell assignments (kitchen_edit.sbatch).
  sheet2d    CPU: edit2d_sheet.jpg = 2d_render | 2d_mask | 2d_edit (full + cropped).
  edit_metrics GPU: renders + metrics of a spliced edit -> metrics.json, edit_grid.jpg, edit_regions.jpg,
             canonical_edited_150.jpg, canonical_compare.jpg (kitchen_edit.sbatch `render`).

Run with the voxhammer env (source adaptation/runtime_env.sh). Login node: only prep --no_render, splice, mask,
preset, sheet2d.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VH_REPO = os.path.dirname(HERE)
BG = os.path.dirname(VH_REPO)
KITCHEN = os.path.join(BG, "output/gw_beags/mip360_kitchen")
DATA = "/leonardo_work/IscrC_EditGS/datasets/mip360/kitchen"
WEIGHTS = os.environ.get("VH_WEIGHTS", "/leonardo_work/IscrC_EditGS/weights")

C0 = 0.28209479177387814  # SH DC constant
GLTF_FROM_N = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)  # p_gltf = GLTF_FROM_N @ p_N
VHPLY_FROM_N = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # Gaussian.save_ply transform

# upstream render settings (bpy_render.render_object, inference.run_3d_rendering defaults)
VH_N_VIEWS, VH_RES, VH_RADIUS, VH_FOV = 150, 512, 2.0, 40 / 180 * np.pi
# upstream conditioning camera (utils/render_rgb_and_mask.py + bpyrenderer add_camera defaults)
COND_RADIUS, COND_ELEV, COND_RES, COND_LENS, COND_SENSOR = 1.8, 15.0, 1024, 35.0, 32.0
COND_AZIMUTHS = [0, -45, -90, 225, 180]  # [item - 90 for item in [90, 45, 0, 315, 270]]


def log(*a):
    print("[scene_object]", *a, flush=True)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ----------------------------------------------------------------------------------------------- PLY io
def _stack(v, prefix):
    keys = sorted([n for n in v.dtype.names if n.startswith(prefix)], key=lambda n: int(n.split("_")[-1]))
    if not keys:
        return np.zeros((len(v), 0), np.float32)
    return np.stack([np.asarray(v[k], np.float32) for k in keys], 1)


def read_gs_ply(path):
    """Inria 3DGS PLY -> dict(xyz, f_dc (N,3), f_rest (N,3*(K-1)) channel-major, opacity logit (N,1),
    scale log (N,3), rot raw wxyz (N,4))."""
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"].data
    return {"xyz": np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32),
            "f_dc": _stack(v, "f_dc_"), "f_rest": _stack(v, "f_rest_"),
            "opacity": np.asarray(v["opacity"], np.float32)[:, None],
            "scale": _stack(v, "scale_"), "rot": _stack(v, "rot_")}


def gs_len(g):
    return g["xyz"].shape[0]


def gs_subset(g, m):
    return {k: v[m] for k, v in g.items()}


def gs_pad_rest(g, n_rest):
    g = dict(g)
    fr = g["f_rest"]
    if fr.shape[1] < n_rest:
        # channel-major layout (3, K-1): pad each channel block
        k_old, k_new = fr.shape[1] // 3, n_rest // 3
        out = np.zeros((fr.shape[0], 3, k_new), np.float32)
        out[:, :, :k_old] = fr.reshape(fr.shape[0], 3, k_old)
        g["f_rest"] = out.reshape(fr.shape[0], n_rest)
    elif fr.shape[1] > n_rest:
        raise ValueError(f"cannot shrink f_rest {fr.shape[1]} -> {n_rest}")
    return g


def gs_concat(gs):
    n_rest = max(g["f_rest"].shape[1] for g in gs)
    gs = [gs_pad_rest(g, n_rest) for g in gs]
    return {k: np.concatenate([g[k] for g in gs], 0) for k in gs[0]}


def write_gs_ply(path, g, n_rest=None):
    from plyfile import PlyData, PlyElement
    if n_rest is not None:
        g = gs_pad_rest(g, n_rest)
    n = gs_len(g)
    cols = [("x", g["xyz"][:, 0]), ("y", g["xyz"][:, 1]), ("z", g["xyz"][:, 2])]
    cols += [(f"n{a}", np.zeros(n, np.float32)) for a in "xyz"]
    cols += [(f"f_dc_{i}", g["f_dc"][:, i]) for i in range(g["f_dc"].shape[1])]
    cols += [(f"f_rest_{i}", g["f_rest"][:, i]) for i in range(g["f_rest"].shape[1])]
    cols += [("opacity", g["opacity"][:, 0])]
    cols += [(f"scale_{i}", g["scale"][:, i]) for i in range(g["scale"].shape[1])]
    cols += [(f"rot_{i}", g["rot"][:, i]) for i in range(g["rot"].shape[1])]
    el = np.empty(n, dtype=[(k, "f4") for k, _ in cols])
    for k, v in cols:
        el[k] = v
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(el, "vertex")]).write(path)


def read_mesh_ply(path):
    from plyfile import PlyData
    p = PlyData.read(path)
    v = p["vertex"].data
    V = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    F = np.vstack(p["face"].data["vertex_indices"]).astype(np.int64) if "face" in p else np.zeros((0, 3), np.int64)
    return V, F


def write_mesh_ply(path, V, F=None):
    from plyfile import PlyData, PlyElement
    v = np.empty(len(V), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    v["x"], v["y"], v["z"] = V[:, 0], V[:, 1], V[:, 2]
    els = [PlyElement.describe(v, "vertex")]
    if F is not None and len(F):
        f = np.empty(len(F), dtype=[("vertex_indices", "i4", (3,))])
        f["vertex_indices"] = F
        els.append(PlyElement.describe(f, "face"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData(els).write(path)


def load_mesh_any(path, fmt):
    """fmt: ply_N | ply_colmap (as stored) | glb (run_edit output.glb, glTF Y-up of N)."""
    if fmt == "glb":
        import trimesh
        m = trimesh.load(path, force="mesh", process=False)
        return np.asarray(m.vertices, np.float64) @ GLTF_FROM_N, np.asarray(m.faces, np.int64)  # p_N = A^T p_gltf
    return read_mesh_ply(path)


# ----------------------------------------------------------------------------------------- quaternions
def quat_mul(a, b):
    """Hamilton product, wxyz, broadcasting."""
    aw, ax, ay, az = np.moveaxis(np.asarray(a, np.float64), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, np.float64), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_to_mat(q):
    q = unit(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_to_quat(M):
    """Single 3x3 rotation -> unit wxyz quaternion (Shepperd)."""
    M = np.asarray(M, np.float64)
    t = np.trace(M)
    if t > 0:
        r = np.sqrt(1 + t) * 2
        q = [0.25 * r, (M[2, 1] - M[1, 2]) / r, (M[0, 2] - M[2, 0]) / r, (M[1, 0] - M[0, 1]) / r]
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        r = np.sqrt(1 + M[0, 0] - M[1, 1] - M[2, 2]) * 2
        q = [(M[2, 1] - M[1, 2]) / r, 0.25 * r, (M[0, 1] + M[1, 0]) / r, (M[0, 2] + M[2, 0]) / r]
    elif M[1, 1] > M[2, 2]:
        r = np.sqrt(1 + M[1, 1] - M[0, 0] - M[2, 2]) * 2
        q = [(M[0, 2] - M[2, 0]) / r, (M[0, 1] + M[1, 0]) / r, 0.25 * r, (M[1, 2] + M[2, 1]) / r]
    else:
        r = np.sqrt(1 + M[2, 2] - M[0, 0] - M[1, 1]) * 2
        q = [(M[1, 0] - M[0, 1]) / r, (M[0, 2] + M[2, 0]) / r, (M[1, 2] + M[2, 1]) / r, 0.25 * r]
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def gs_apply_similarity(g, A, s=1.0, t=None, drop_sh_rest=False):
    """x -> s A x + t for a Gaussian dict: log-scale += log s, rotation A @ R(q) (q' = q_A (x) q).
    View-dependent SH (f_rest) would need an SH rotation: refused unless it is all zeros or drop_sh_rest."""
    A = np.asarray(A, np.float64)
    assert abs(np.linalg.det(A) - 1) < 1e-6, "A must be a proper rotation"
    if g["f_rest"].shape[1] and np.any(g["f_rest"] != 0) and not drop_sh_rest:
        raise ValueError("f_rest is not zero: rotating SH>0 is not implemented (pass drop_sh_rest)")
    out = dict(g)
    xyz = s * (g["xyz"].astype(np.float64) @ A.T)
    if t is not None:
        xyz = xyz + np.asarray(t, np.float64)
    out["xyz"] = xyz.astype(np.float32)
    out["scale"] = (g["scale"].astype(np.float64) + np.log(s)).astype(np.float32)
    out["rot"] = quat_mul(mat_to_quat(A)[None], g["rot"].astype(np.float64)).astype(np.float32)
    if drop_sh_rest:
        out["f_rest"] = np.zeros((gs_len(g), 0), np.float32)
    return out


class Similarity:
    """p_N = s R p_C + o."""

    def __init__(self, R, s, o, meta=None):
        self.R = np.asarray(R, np.float64).reshape(3, 3)
        self.s = float(s)
        self.o = np.asarray(o, np.float64).reshape(3)
        self.meta = meta or {}

    @property
    def matrix(self):
        M = np.eye(4)
        M[:3, :3] = self.s * self.R
        M[:3, 3] = self.o
        return M

    @property
    def inverse_matrix(self):
        M = np.eye(4)
        M[:3, :3] = self.R.T / self.s
        M[:3, 3] = -self.R.T @ self.o / self.s
        return M

    def to_N(self, p):
        return self.s * (np.asarray(p, np.float64) @ self.R.T) + self.o

    def to_C(self, p):
        return ((np.asarray(p, np.float64) - self.o) / self.s) @ self.R

    def gs_to_N(self, g, drop_sh_rest=False):
        return gs_apply_similarity(g, self.R, self.s, self.o, drop_sh_rest)

    def gs_to_C(self, g, drop_sh_rest=False):
        return gs_apply_similarity(g, self.R.T, 1 / self.s, -self.R.T @ self.o / self.s, drop_sh_rest)

    def cam_N_to_C(self, c2w_cv_N):
        """OpenCV c2w in N -> OpenCV c2w in C (same image: X_cam scales by s)."""
        out = np.eye(4)
        out[:3, :3] = self.R.T @ c2w_cv_N[:3, :3]
        out[:3, 3] = self.to_C(c2w_cv_N[:3, 3][None])[0]
        return out

    def to_dict(self):
        return {"convention": "p_N = s * R @ p_C + o ; p_C = R^T (p_N - o) / s ; N = VoxHammer/TRELLIS frame (Z up, "
                              "[-0.5,0.5]^3), C = COLMAP world",
                "R": self.R.tolist(), "s": self.s, "o": self.o.tolist(),
                "matrix_C_to_N": self.matrix.tolist(), "matrix_N_to_C": self.inverse_matrix.tolist(), **self.meta}

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["R"], d["s"], d["o"], {k: v for k, v in d.items() if k not in ("R", "s", "o")})


def similarity_from_mesh(V, R):
    """normalize_scene's rule on the rotated mesh: s = 1/max extent, bbox centred at the origin."""
    q = np.asarray(V, np.float64) @ np.asarray(R).T
    lo, hi = q.min(0), q.max(0)
    s = 1.0 / float(np.max(hi - lo))
    return Similarity(R, s, -s * (lo + hi) / 2)


def blender_renormalization(V_N):
    """What bpy_render.normalize_scene would do to model.glb (float32 vertices): (scale, offset)."""
    v = np.asarray(V_N, np.float32).astype(np.float64)
    lo, hi = v.min(0), v.max(0)
    sc = 1 / np.max(hi - lo)
    return sc, -(lo * sc + hi * sc) / 2


# --------------------------------------------------------------------------------- up / yaw estimation
def load_colmap_cams(path):
    with open(path) as f:
        d = json.load(f)
    cams = []
    for fr in d["frames"]:
        w2c = np.array(fr["w2c"], np.float64)
        cams.append({"name": os.path.splitext(os.path.basename(fr["file_path"]))[0], "file_path": fr["file_path"],
                     "w2c": w2c, "fx": float(fr["fx"]), "fy": float(fr["fy"]), "cx": float(fr["cx"]),
                     "cy": float(fr["cy"]), "W": int(fr["w"]), "H": int(fr["h"])})
    cams.sort(key=lambda c: c["name"])  # GW readColmapSceneInfo sorts by image name
    return cams


def test_cams(cams, llffhold=8):
    """GW split with eval=True: every llffhold-th view of the name-sorted list (+ names containing 'test')."""
    return [c for i, c in enumerate(cams) if i % llffhold == 0 or "test" in c["name"]]


def eval_views(cams, n_views):
    """n_views evenly sub-sampled from the GW test split (the views of metrics.json `colmap_views`)."""
    tc = test_cams(cams)
    return [tc[int(round(j))] for j in np.linspace(0, len(tc) - 1, n_views)]


def camera_mean_up(cams):
    ups = np.stack([-np.linalg.inv(c["w2c"])[:3, 1] for c in cams])  # OpenCV y is down
    return unit(ups.mean(0))


def estimate_table_plane(xyz0, opacity0, V, up0, thr=None, iters=2000, seed=0, max_tilt_deg=25.0, n_sub=30000):
    """RANSAC plane on opaque label-0 Gaussians around the object's base. Returns (n, d, info), n.x = d, n ~ up0."""
    up0 = unit(up0)
    h = V @ up0
    base, top = np.percentile(h, [1, 99])
    H = top - base
    ctr = V.mean(0)
    hv = V - ctr
    r = np.percentile(np.linalg.norm(hv - np.outer(hv @ up0, up0), axis=1), 99)
    d0 = xyz0 - ctr
    h0 = xyz0 @ up0
    hh = np.linalg.norm(d0 - np.outer(d0 @ up0, up0), axis=1)
    op = 1 / (1 + np.exp(-opacity0.reshape(-1)))
    sel = (op > 0.3) & (hh < 2 * r) & (h0 > base - 0.25 * H) & (h0 < base + 0.15 * H)
    P = xyz0[sel].astype(np.float64)
    if thr is None:
        thr = 0.005 * np.linalg.norm(V.max(0) - V.min(0))
    info = {"candidates": int(len(P)), "thr": float(thr), "object_radius": float(r), "object_height": float(H)}
    if len(P) < 100:
        info["status"] = "too few candidates"
        return None, None, info
    rng = np.random.default_rng(seed)
    Q = P[rng.choice(len(P), min(n_sub, len(P)), replace=False)]
    cos_max = np.cos(np.deg2rad(max_tilt_deg))
    best, best_cnt = None, -1
    for _ in range(iters):
        a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if n @ up0 < 0:
            n = -n
        if n @ up0 < cos_max:
            continue
        cnt = int((np.abs((Q - a) @ n) < thr).sum())
        if cnt > best_cnt:
            best, best_cnt = (n, n @ a), cnt
    n, d = best
    for _ in range(3):  # least-squares refits on all candidates
        inl = np.abs(P @ n - d) < thr
        c = P[inl].mean(0)
        n = np.linalg.svd(P[inl] - c, full_matrices=False)[2][-1]
        n = n if n @ up0 > 0 else -n
        d = float(n @ c)
    inl = np.abs(P @ n - d) < thr
    hm = V @ n - d
    info.update({"status": "ok", "inliers": int(inl.sum()), "inlier_frac": float(inl.mean()),
                 "angle_to_camera_up_deg": float(np.degrees(np.arccos(np.clip(n @ up0, -1, 1)))),
                 "mesh_height_above_table": {"min": float(hm.min()), "p1": float(np.percentile(hm, 1)),
                                             "p99": float(np.percentile(hm, 99)), "max": float(hm.max())}})
    return n, d, info


def principal_horizontal_axis(V, F, up):
    """Area-weighted PCA of face centroids projected on the plane normal to up; skewness along the axis."""
    up = unit(up)
    tri = V[F]
    c = tri.mean(1)
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    m = (c * a[:, None]).sum(0) / a.sum()
    x = c - m
    x = x - np.outer(x @ up, up)
    C = (x * a[:, None]).T @ x / a.sum()
    w, U = np.linalg.eigh(C)
    ax = U[:, -1] - (U[:, -1] @ up) * up
    ax = unit(ax)
    t = x @ ax
    var = (a * t ** 2).sum() / a.sum()
    skew = float((a * t ** 3).sum() / a.sum() / var ** 1.5)
    return ax, skew, w[::-1].tolist(), m


def build_rotation(up, front):
    """Rows = N axes in C: z = up, y = -front (glTF front +Z_gltf = -Y_N), x = y cross z."""
    z = unit(up)
    y = -np.asarray(front, np.float64)
    y = unit(y - (y @ z) * z)
    x = np.cross(y, z)
    return np.stack([x, y, z], 0)


def estimate_transform(mesh_path, gs0_path, cams_path, up_mode="table", front_hint=None, flip_front=False,
                       seed=0):
    V, F = read_mesh_ply(mesh_path)
    cams = load_colmap_cams(cams_path)
    up_cam = camera_mean_up(cams)
    meta = {"mesh": mesh_path, "up_mode": up_mode, "camera_mean_up": up_cam.tolist(), "n_cams": len(cams)}
    up, table = up_cam, None
    if up_mode == "table":
        g0 = read_gs_ply(gs0_path)
        n, d, info = estimate_table_plane(g0["xyz"], g0["opacity"], V, up_cam, seed=seed)
        meta["table_ransac"] = info
        if n is not None:
            up, table = n, (n, d)
        else:
            log("table RANSAC failed, falling back to the camera mean up:", info)
            meta["up_mode"] = "cameras (table fallback)"
    ax, skew, eig, centroid = principal_horizontal_axis(V, F, up)
    front = np.sign(skew) * ax if skew != 0 else ax  # front = the side of the long tail of the area distribution
    rule = "skew: front = sign(skewness) * principal axis (the long-tail end)"
    if front_hint is not None:
        front = ax if ax @ np.asarray(front_hint) >= 0 else -ax
        rule = "front_hint"
    if flip_front:
        front = -front
        rule += " (flipped)"
    R = build_rotation(up, front)
    sim = similarity_from_mesh(V, R)
    VN = sim.to_N(V)
    t = (V - centroid) @ front
    meta.update({"up": up.tolist(), "principal_axis": ax.tolist(), "principal_eigvals": eig, "skewness": skew,
                 "front_C": unit(front).tolist(), "front_rule": rule,
                 "front_end_vs_back_end": {"front_extent": float(t.max()), "back_extent": float(-t.min())},
                 "bbox_C": [V.min(0).tolist(), V.max(0).tolist()],
                 "bbox_N": [VN.min(0).tolist(), VN.max(0).tolist()]})
    if table is not None:
        n, d = table
        meta["table_plane_C"] = {"n": n.tolist(), "d": float(d)}
        meta["table_z_N"] = float(sim.s * d + sim.o[2])  # R[2] = n exactly
    sim.meta = meta
    return sim, V, F, cams


# ---------------------------------------------------------------------------------------------- cameras
def sphere_hammersley_sequence(n, num_samples, offset=(0, 0)):
    """Verbatim copy of voxhammer/bpy_render.py:sphere_hammersley_sequence (that module imports bpy)."""
    PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]

    def radical_inverse(base, n):
        val = 0
        inv_base = 1.0 / base
        inv_base_n = inv_base
        while n > 0:
            digit = n % base
            val += digit * inv_base_n
            n //= base
            inv_base_n *= inv_base
        return val

    def halton_sequence(dim, n):
        return [radical_inverse(PRIMES[dim], n) for dim in range(dim)]

    def hammersley_sequence(dim, n, num_samples):
        return [n / num_samples] + halton_sequence(dim - 1, n)

    u, v = hammersley_sequence(2, n, num_samples)
    u += offset[0] / num_samples
    v += offset[1]
    u = 2 * u if u < 0.25 else 2 / 3 * u + 1 / 3
    theta = np.arccos(1 - 2 * u) - np.pi / 2
    phi = v * 2 * np.pi
    return [phi, theta]


def lookat_c2w_gl(loc, target=(0.0, 0.0, 0.0)):
    """Blender TRACK_TO (track -Z, up Y, world +Z) == Vector.to_track_quat('-Z', 'Y'): OpenGL camera axes."""
    loc = np.asarray(loc, np.float64)
    back = unit(loc - np.asarray(target, np.float64))
    right = np.cross([0.0, 0.0, 1.0], back)
    right = unit(right) if np.linalg.norm(right) > 1e-9 else np.array([1.0, 0, 0])
    up = np.cross(back, right)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, up, back, loc
    return M


def gl_to_cv(c2w):
    return np.asarray(c2w, np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])


def upstream_offset(seed):
    """upstream draws offset = (np.random.rand(), np.random.rand()) unseeded; we fix it."""
    rs = np.random.RandomState(seed)
    return (float(rs.rand()), float(rs.rand()))


def upstream_transforms(offset, n=VH_N_VIEWS, scale=1.0, shift=(0.0, 0.0, 0.0)):
    """render/transforms.json exactly as bpy_render.render_object writes it (given the Hammersley offset)."""
    out = {"aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], "scale": scale, "offset": list(shift), "frames": []}
    for i in range(n):
        yaw, pitch = sphere_hammersley_sequence(i, n, offset)
        loc = VH_RADIUS * np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
        out["frames"].append({"file_path": f"{i:03d}.png", "camera_angle_x": VH_FOV,
                              "transform_matrix": lookat_c2w_gl(loc).tolist()})
    return out


def cond_camera(azimuth_deg):
    """bpyrenderer get_camera_positions_on_sphere(radius 1.8, elevation 15) + add_camera(lens 35, sensor 32)."""
    phi = 0.5 * np.pi - np.deg2rad(COND_ELEV)
    th = np.deg2rad(azimuth_deg)
    loc = COND_RADIUS * np.array([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)])
    fov = 2 * np.arctan(COND_SENSOR / 2 / COND_LENS)
    return lookat_c2w_gl(loc), fov


def pinhole(c2w_cv, fov, res):
    f = res / 2 / np.tan(fov / 2)
    return {"w2c": np.linalg.inv(c2w_cv), "fx": f, "fy": f, "cx": res / 2, "cy": res / 2, "W": res, "H": res}


def project(cam, X):
    Xc = X @ cam["w2c"][:3, :3].T + cam["w2c"][:3, 3]
    return np.stack([cam["fx"] * Xc[:, 0] / Xc[:, 2] + cam["cx"], cam["fy"] * Xc[:, 1] / Xc[:, 2] + cam["cy"]], 1), Xc[:, 2]


# --------------------------------------------------------------------------------------------- 2D masks
MASK2D_MODES = ("box", "voxels", "union")
_CUBE = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)


def _fill_hull(m, uv):
    """fill the convex hull of projected points (pixel-centre convention of render_gs: index = round(u - 0.5))."""
    import cv2
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv - 0.5).astype(np.int32).reshape(-1, 1, 2)), 255)


def box_mask2d(cam, corners):
    """silhouette of a convex box (8 corners, same frame as cam) -> uint8 HxW, or None if a corner is behind."""
    uv, z = project(cam, np.asarray(corners, np.float64))
    if np.any(z <= 0):
        return None
    m = np.zeros((int(cam["H"]), int(cam["W"])), np.uint8)
    _fill_hull(m, uv)
    return m


def voxels_mask2d(cam, centers, half=0.5 / 64):
    """union of the silhouettes of axis-aligned cubes (voxel centres, half side `half`, same frame as cam)."""
    m = np.zeros((int(cam["H"]), int(cam["W"])), np.uint8)
    if len(centers) == 0:
        return m
    P = (np.asarray(centers, np.float64)[:, None] + half * _CUBE[None]).reshape(-1, 3)
    uv, z = project(cam, P)
    uv, z = uv.reshape(-1, 8, 2), z.reshape(-1, 8)
    for q, zz in zip(uv, z):
        if np.all(zz > 0):
            _fill_hull(m, q)
    return m


def dilate_mask(m, px):
    if px <= 0:
        return m
    import cv2
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))


def mask2d_at_cam(cam, corners, vox_centers, mode="box", dilate_px=0):
    """2D edit mask: box silhouette | silhouettes of the source voxels inside the box | both, then dilated."""
    if mode not in MASK2D_MODES:
        raise ValueError(f"mask2d mode {mode!r} not in {MASK2D_MODES}")
    m = np.zeros((int(cam["H"]), int(cam["W"])), np.uint8)
    if mode in ("box", "union"):
        b = box_mask2d(cam, corners)
        if b is None:
            raise ValueError("a box corner is behind the camera")
        m = np.maximum(m, b)
    if mode in ("voxels", "union"):
        m = np.maximum(m, voxels_mask2d(cam, vox_centers))
    return dilate_mask(m, dilate_px)


def overlay_mask(rgb_u8, m, color=(255, 0, 0), a=0.45):
    """tint a uint8 mask over an RGB image and draw its outline."""
    import cv2
    o = rgb_u8.astype(np.float32).copy()
    sel = m > 127
    o[sel] = (1 - a) * o[sel] + a * np.asarray(color, np.float32)
    o = o.round().clip(0, 255).astype(np.uint8)
    cs, _ = cv2.findContours((sel * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cs, -1, tuple(int(c) for c in color), 2)
    return o


def rgba_on_white(rgba):
    rgba = np.asarray(rgba)
    if rgba.ndim == 2:
        return np.repeat(rgba[..., None], 3, -1)
    if rgba.shape[-1] == 3:
        return rgba
    al = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3].astype(np.float32) * al + 255 * (1 - al)).round().astype(np.uint8)


def crop_box(masks, margin=40):
    """(y0, y1, x0, x1) around the union of boolean masks, with a margin, square-ish; full image if empty."""
    u = np.any(np.stack(masks), 0)
    H, W = u.shape
    if not u.any():
        return 0, H, 0, W
    ys, xs = np.where(u)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    h = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + margin
    y0, x0 = int(max(0, cy - h)), int(max(0, cx - h))
    return y0, int(min(H, cy + h)), x0, int(min(W, cx + h))


# --------------------------------------------------------------------------------------------- boxes
BOX_HELP = ('box JSON: {"frame": "colmap"|"N", "corners": 8x3} | {"frame": ..., "center": 3, "axes": 3x3 rows '
            '(unit), "half_extents": 3} | {"frame": ..., "lo": 3, "hi": 3} (axis-aligned in that frame)')


def box_corners(box):
    if "corners" in box:
        return np.asarray(box["corners"], np.float64)
    if "lo" in box:
        lo, hi = np.asarray(box["lo"], np.float64), np.asarray(box["hi"], np.float64)
        return np.array([[(hi if (i >> k) & 1 else lo)[k] for k in range(3)] for i in range(8)])
    c, A, h = (np.asarray(box[k], np.float64) for k in ("center", "axes", "half_extents"))
    return np.array([c + sum(((1 if (i >> k) & 1 else -1) * h[k]) * A[k] for k in range(3)) for i in range(8)])


def load_box(path_or_dict, sim):
    """-> (corners_C, corners_N)."""
    box = path_or_dict
    if isinstance(box, str):
        with open(box) as f:
            box = json.load(f)
    cs = box_corners(box)
    if box.get("frame", "colmap").lower() in ("n", "normalized", "trellis"):
        return sim.to_C(cs), cs
    return cs, sim.to_N(cs)


def inside_hull(corners, P, eps=1e-9):
    from scipy.spatial import ConvexHull
    eq = ConvexHull(corners).equations  # a.x + b <= 0 inside
    P = np.asarray(P, np.float64)
    out = np.ones(len(P), bool)
    for i in range(0, len(P), 2_000_000):
        out[i:i + 2_000_000] = np.all(P[i:i + 2_000_000] @ eq[:, :3].T + eq[:, 3] <= eps, axis=1)
    return out


def preset_grid64():
    c = (np.arange(64) + 0.5) / 64 - 0.5
    return np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)


def volume_rule_voxels(corners_N, threshold=0.1):
    """util_voxel_filtering volume method on the 64^3 preset grid (27 samples at {-h,0,h}^3, h = 1/128;
    a voxel is in when mean(inside) >= threshold), vectorized; pysdf 'inside' = inside the closed hull."""
    cen = preset_grid64()
    lo, hi = corners_N.min(0) - 1 / 64, corners_N.max(0) + 1 / 64
    cand = np.where(np.all((cen >= lo) & (cen <= hi), axis=1))[0]
    d = np.stack(np.meshgrid(*[np.linspace(-1 / 128, 1 / 128, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pts = (cen[cand][:, None] + d[None]).reshape(-1, 3)
    frac = inside_hull(corners_N, pts).reshape(len(cand), 27).mean(1)
    return cen[cand[frac >= threshold]]


def voxel_keys(p):
    """N-frame points -> (k,3) int indices on the 64^3 grid."""
    return np.floor((np.asarray(p, np.float64) + 0.5) * 64).astype(np.int64)


def new_geometry_mask(xyz_N, src_centers_N, dilate=1):
    """True for points whose 64^3 voxel is more than `dilate` voxels (Chebyshev) from every source voxel:
    geometry VoxHammer created where the source had none (points outside the grid count as new)."""
    from scipy.ndimage import binary_dilation
    occ = np.zeros((64, 64, 64), bool)
    k = np.clip(voxel_keys(src_centers_N), 0, 63)
    occ[k[:, 0], k[:, 1], k[:, 2]] = True
    if dilate > 0:
        occ = binary_dilation(occ, structure=np.ones((3, 3, 3), bool), iterations=int(dilate))
    p = voxel_keys(xyz_N)
    inb = np.all((p >= 0) & (p < 64), 1)
    out = np.ones(len(p), bool)
    out[inb] = ~occ[p[inb, 0], p[inb, 1], p[inb, 2]]
    return out


def mesh_subset(V, F, face_mask):
    """keep the faces in face_mask, drop unused vertices, reindex."""
    F = np.asarray(F)[face_mask]
    used = np.unique(F.reshape(-1))
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return np.asarray(V)[used], remap[F]


def mesh_concat(parts):
    Vs, Fs, n = [], [], 0
    for V, F in parts:
        Vs.append(np.asarray(V, np.float64))
        Fs.append(np.asarray(F, np.int64) + n)
        n += len(V)
    return np.concatenate(Vs, 0), np.concatenate(Fs, 0)


# ------------------------------------------------------------------------------------- GPU rendering
def to_torch_gs(g, device="cuda"):
    import torch
    n = gs_len(g)
    k = 1 + g["f_rest"].shape[1] // 3
    shs = np.concatenate([g["f_dc"].reshape(n, 1, 3), g["f_rest"].reshape(n, 3, k - 1).transpose(0, 2, 1)], 1)
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
    return {"xyz": T(g["xyz"]), "opacity": torch.sigmoid(T(g["opacity"])), "scale": torch.exp(T(g["scale"])),
            "rot": torch.nn.functional.normalize(T(g["rot"]), dim=-1), "shs": T(shs),
            "sh_degree": int(round(np.sqrt(k))) - 1}


def gs_cat_torch(a, b):
    import torch
    assert a["sh_degree"] == b["sh_degree"]
    return {k: (torch.cat([a[k], b[k]], 0) if k != "sh_degree" else a[k]) for k in a}


def render_gs(gt, cam, bg=(0.0, 0.0, 0.0), kernel_size=0.0, near=0.01, far=1000.0, alpha=True):
    """mip-splatting rasterizer (dda02ab) with an OpenCV camera; returns rgb (3,H,W) on bg and alpha (H,W)."""
    import torch
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    dev = gt["xyz"].device
    W, H = int(cam["W"]), int(cam["H"])
    w2c = torch.as_tensor(cam["w2c"], dtype=torch.float32, device=dev)
    P = torch.zeros(4, 4, device=dev)
    P[0, 0], P[1, 1] = 2 * cam["fx"] / W, 2 * cam["fy"] / H
    P[0, 2], P[1, 2] = 2 * cam["cx"] / W - 1, 2 * cam["cy"] / H - 1  # pixel = f X/Z + c - 0.5 (pixel-centre grid)
    P[2, 2], P[2, 3], P[3, 2] = far / (far - near), -near * far / (far - near), 1.0

    def run(bgc, colors=None):
        st = GaussianRasterizationSettings(
            image_height=H, image_width=W, tanfovx=W / (2 * cam["fx"]), tanfovy=H / (2 * cam["fy"]),
            kernel_size=float(kernel_size), subpixel_offset=torch.zeros(H, W, 2, device=dev),
            bg=torch.tensor(bgc, dtype=torch.float32, device=dev), scale_modifier=1.0,
            viewmatrix=w2c.T.contiguous(), projmatrix=(P @ w2c).T.contiguous(), sh_degree=gt["sh_degree"],
            campos=torch.inverse(w2c)[:3, 3].contiguous(), prefiltered=False, debug=False)
        means2d = torch.zeros_like(gt["xyz"])
        img, _ = GaussianRasterizer(st)(means3D=gt["xyz"], means2D=means2d, opacities=gt["opacity"],
                                        shs=None if colors is not None else gt["shs"], colors_precomp=colors,
                                        scales=gt["scale"], rotations=gt["rot"], cov3D_precomp=None)
        return img

    with torch.no_grad():
        rgb = run(list(bg))
        a = run([0.0, 0.0, 0.0], torch.ones_like(gt["xyz"]))[0] if alpha else None
    return rgb, a


def rgba_straight(rgb_black, a):
    """premultiplied-on-black render -> uint8 RGBA with straight colour (what Blender's film_transparent writes)."""
    import torch
    a = a.clamp(0, 1)
    rgb = torch.where(a[None] > 1e-4, rgb_black / a[None].clamp(min=1e-4), torch.zeros_like(rgb_black)).clamp(0, 1)
    out = torch.cat([rgb, a[None]], 0).permute(1, 2, 0).cpu().numpy()
    out = (out * 255 + 0.5).astype(np.uint8)
    out[out[..., 3] == 0, :3] = 0
    return out


def to_u8(img):  # (3,H,W) torch [0,1] -> HxWx3 uint8
    return (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def canonical_cams(transforms):
    cams = []
    for fr in transforms["frames"]:
        cams.append(pinhole(gl_to_cv(np.array(fr["transform_matrix"])), fr["camera_angle_x"], VH_RES))
    return cams


def cam_N_to_C(sim, cam):
    c = dict(cam)
    c["w2c"] = np.linalg.inv(sim.cam_N_to_C(np.linalg.inv(cam["w2c"])))
    return c


# --------------------------------------------------------------------------------------------- image io
def save_png(path, arr):
    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(arr).save(path)


def tile(rows, labels=None, width=None, path=None, quality=90):
    """rows: list of lists of HxWx3 uint8 -> one image (optional header labels)."""
    from PIL import Image, ImageDraw
    ims = [[Image.fromarray(x) for x in r] for r in rows]
    if width:
        ims = [[im.resize((width, int(round(im.height * width / im.width))), Image.LANCZOS) for im in r] for r in ims]
    w = max(im.width for r in ims for im in r)
    h = max(im.height for r in ims for im in r)
    hdr = 28 if labels else 0
    canvas = Image.new("RGB", (w * max(len(r) for r in ims), hdr + h * len(ims)), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    if labels:
        for j, s in enumerate(labels):
            d.text((j * w + 6, 7), s, fill=(0, 0, 0))
    for i, r in enumerate(ims):
        for j, im in enumerate(r):
            canvas.paste(im, (j * w, hdr + i * h))
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        canvas.save(path, quality=quality)
    return canvas


# ------------------------------------------------------------------------------------------------ prep
def voxelize_like_upstream(mesh_ply, voxels_ply):
    """extract_feature.voxelize_mesh, verbatim ops (open3d), without importing torch."""
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(mesh_ply)
    vertices = np.clip(np.asarray(mesh.vertices), -0.5 + 1e-6, 0.5 - 1e-6)
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    vg = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    idx = np.array([v.grid_index for v in vg.get_voxels()])
    assert np.all(idx >= 0) and np.all(idx < 64)
    write_mesh_ply(voxels_ply, (idx + 0.5) / 64 - 0.5)  # utils3d.io.write_ply layout: float x y z
    return idx


def write_model_glb(path, V_N, F, colors_u8=None):
    import trimesh
    m = trimesh.Trimesh(vertices=V_N @ GLTF_FROM_N.T, faces=F, process=False,
                        vertex_colors=None if colors_u8 is None else colors_u8)
    m.export(path, file_type="glb")


def gs_vertex_colours(V_C, g1, min_opacity=0.05):
    from scipy.spatial import cKDTree
    op = 1 / (1 + np.exp(-g1["opacity"][:, 0]))
    keep = op > min_opacity
    _, j = cKDTree(g1["xyz"][keep]).query(V_C, workers=2)
    rgb = np.clip(0.5 + C0 * g1["f_dc"][keep][j], 0, 1)
    return np.concatenate([(rgb * 255 + 0.5).astype(np.uint8), np.full((len(V_C), 1), 255, np.uint8)], 1)


def cmd_prep(a):
    out = a.out
    rd = os.path.join(out, "render")
    img_dir = os.path.join(out, "images")
    os.makedirs(rd, exist_ok=True)
    t0 = time.time()
    sim, V, F, cams = estimate_transform(a.mesh, a.gs0, a.cams, a.up, a.front_hint, a.flip_front, a.seed)
    VN = sim.to_N(V)
    lo, hi = VN.min(0), VN.max(0)
    fits = bool(np.all(lo >= -0.5 - 1e-9) and np.all(hi <= 0.5 + 1e-9))
    offset = upstream_offset(a.cam_seed)
    rs, ro = blender_renormalization(VN)
    sim.meta.update({"normalized_bbox_fits_unit_cube": fits, "hammersley_offset": offset, "cam_seed": a.cam_seed,
                     "cond_azimuth_deg": a.cond_azimuth,
                     "blender_renormalization_of_model_glb": {"scale": float(rs), "offset": ro.tolist()}})
    log("up (C):", np.round(sim.meta["up"], 5), "| camera mean up:", np.round(sim.meta["camera_mean_up"], 5))
    if "table_ransac" in sim.meta:
        log("table RANSAC:", {k: v for k, v in sim.meta["table_ransac"].items() if k != "mesh_height_above_table"})
    log("front (C):", np.round(sim.meta["front_C"], 5), sim.meta["front_rule"], "skew", round(sim.meta["skewness"], 4))
    log("s =", sim.s, " o =", np.round(sim.o, 6))
    log("T (C->N) =\n" + np.array2string(sim.matrix, precision=6, suppress_small=True))
    log("normalized bbox:", np.round(lo, 5), np.round(hi, 5), "fits [-0.5,0.5]^3:", fits)
    g1 = read_gs_ply(a.gs1)
    yN = sim.to_N(g1["xyz"])
    ends = {}
    for nm, m in (("front_end(y_N<-0.3)", yN[:, 1] < -0.3), ("back_end(y_N>0.3)", yN[:, 1] > 0.3)):
        ends[nm] = {"n_gs": int(m.sum()), "mean_rgb": np.clip(0.5 + C0 * g1["f_dc"][m], 0, 1).mean(0).round(3).tolist(),
                    "max_z_N": float(np.percentile(yN[m, 2], 99)) if m.any() else None}
    sim.meta["ends"] = ends
    log("ends (sanity: bucket = low and yellow):", ends, "| table z_N:", round(sim.meta.get("table_z_N", np.nan), 4))
    log("upstream re-normalization of model.glb: scale", rs, "offset", ro)
    assert fits
    with open(os.path.join(out, "transform.json"), "w") as f:
        json.dump(sim.to_dict(), f, indent=2)

    if a.min_component_faces > 0:
        import trimesh
        m = trimesh.Trimesh(V, F, process=False)
        comps = m.split(only_watertight=False)
        keep = [c for c in comps if len(c.faces) >= a.min_component_faces]
        m = trimesh.util.concatenate(keep)
        V, F, VN = np.asarray(m.vertices), np.asarray(m.faces), sim.to_N(np.asarray(m.vertices))
        log(f"kept {len(keep)}/{len(comps)} components ({len(F)} faces)")
    write_mesh_ply(os.path.join(rd, "mesh.ply"), VN, F)
    idx = voxelize_like_upstream(os.path.join(rd, "mesh.ply"), os.path.join(rd, "voxels.ply"))
    log(f"voxels.ply: {len(idx)} occupied voxels (64^3 surface shell)")
    write_model_glb(os.path.join(out, "model.glb"), VN, F, gs_vertex_colours(V, g1) if a.glb_colours else None)
    tf = upstream_transforms(offset, scale=1.0, shift=(0.0, 0.0, 0.0))
    with open(os.path.join(rd, "transforms.json"), "w") as f:
        json.dump(tf, f, indent=4)
    log(f"CPU part done in {time.time() - t0:.1f} s -> {out}")
    if a.no_render:
        return

    import torch
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    gt = to_torch_gs(g1)  # SH3, COLMAP frame: render with cameras mapped N -> C (SH directions stay right)
    ccams = canonical_cams(tf)
    previews = []
    for i, cam in enumerate(ccams):
        rgb, al = render_gs(gt, cam_N_to_C(sim, cam), (0, 0, 0), 0.0)
        rgba = rgba_straight(rgb, al)
        save_png(os.path.join(rd, f"{i:03d}.png"), rgba)
        if i % 15 == 0:
            previews.append(to_u8(rgb + (1 - al[None])))
    c2w, fov = cond_camera(a.cond_azimuth)
    ccam = pinhole(gl_to_cv(c2w), fov, COND_RES)
    rgb, al = render_gs(gt, cam_N_to_C(sim, ccam), (0, 0, 0), 0.0)
    save_png(os.path.join(img_dir, "2d_render.png"), rgba_straight(rgb, al))
    save_png(os.path.join(img_dir, "2d_edit.png"), rgba_straight(rgb, al))  # identity edit placeholder
    save_png(os.path.join(img_dir, "2d_mask.png"), np.zeros((COND_RES, COND_RES), np.uint8))  # set by `mask`
    with open(os.path.join(img_dir, "camera.json"), "w") as f:
        json.dump({"azimuth_deg": a.cond_azimuth, "elevation_deg": COND_ELEV, "radius": COND_RADIUS, "fov": fov,
                   "res": COND_RES, "c2w_gl_N": c2w.tolist()}, f, indent=2)
    tile([previews[:5], previews[5:10]], width=256, path=os.path.join(out, "prep_preview.jpg"))
    st = {"render_wall_s": round(time.time() - t1, 1), "n_views": len(ccams),
          "torch_peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    log("render:", st)
    with open(os.path.join(out, "prep_stats.json"), "w") as f:
        json.dump(st, f, indent=2)


# ------------------------------------------------------------------------------------------- roundtrip
def trellis_gs_to_dict(gs):
    import torch
    with torch.no_grad():
        op = gs.get_opacity.clamp(1e-6, 1 - 1e-6)
        return {"xyz": gs.get_xyz.float().cpu().numpy(),
                "f_dc": gs._features_dc.reshape(gs._features_dc.shape[0], 3).float().cpu().numpy(),
                "f_rest": np.zeros((gs._xyz.shape[0], 0), np.float32),
                "opacity": torch.log(op / (1 - op)).float().cpu().numpy(),
                "scale": torch.log(gs.get_scaling).float().cpu().numpy(),
                "rot": (gs._rotation + gs.rots_bias[None]).float().cpu().numpy()}


def load_decoded(path, fmt, sim):
    """-> (decoded GS in N, decoded GS in C). fmt: N (ours) | voxhammer (run_edit output_gaussians.ply) | colmap."""
    g = read_gs_ply(path)
    if fmt == "voxhammer":
        gN = gs_apply_similarity(g, VHPLY_FROM_N.T)
    elif fmt == "colmap":
        return sim.gs_to_N(g), g
    else:
        gN = g
    return gN, sim.gs_to_C(gN)


def cmd_roundtrip(a):
    out = a.out
    rd = os.path.join(out, "render")
    sim = Similarity.load(os.path.join(out, "transform.json"))
    sys.path[:0] = [VH_REPO, HERE]
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")
    import torch
    from run_edit import patch_torch_hub
    patch_torch_hub()
    stats = {"steps": {}}

    def step(name, t0):
        torch.cuda.synchronize()
        stats["steps"][name] = {"wall_s": round(time.time() - t0, 1),
                                "torch_peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        log(name, stats["steps"][name])
        torch.cuda.reset_peak_memory_stats()

    t = time.time()
    from voxhammer.extract_feature import extract_features
    fpath = os.path.join(rd, "features.npz")
    if os.path.exists(fpath):
        os.remove(fpath)
    extract_features(rd, model="dinov2_vitl14_reg", batch_size=10)
    if not os.path.exists(fpath):
        raise RuntimeError("extract_features failed (upstream swallows the error: see the log above)")
    torch.cuda.empty_cache()
    step("extract_features", t)

    t = time.time()
    from voxhammer.edit_pipeline import ply_to_coords, coords_to_voxel, feats_to_slat
    from trellis.pipelines import TrellisImageTo3DPipeline
    pipe = TrellisImageTo3DPipeline.from_pretrained(a.trellis_dir or os.path.join(WEIGHTS, "TRELLIS-image-large"))
    pipe.cuda()
    step("load_pipeline", t)

    t = time.time()
    with torch.no_grad():
        coords = ply_to_coords(os.path.join(rd, "voxels.ply"))
        vox = coords_to_voxel(coords)
        z_s = pipe.models["sparse_structure_encoder"](vox)  # sample_posterior=False: posterior mean
        logits = pipe.models["sparse_structure_decoder"](z_s)
        rec = (logits[0, 0] > 0)
        src = vox[0, 0] > 0
        inter, union = (rec & src).sum().item(), (rec | src).sum().item()
        stats["ss"] = {"n_src": int(src.sum().item()), "n_rec": int(rec.sum().item()), "iou": inter / union,
                       "precision": inter / max(1, rec.sum().item()), "recall": inter / max(1, src.sum().item()),
                       "z_s_shape": list(z_s.shape)}
        crec = torch.argwhere(rec).cpu().numpy()
        write_mesh_ply(os.path.join(out, "ss_rec_voxels_N.ply"), (crec + 0.5) / 64 - 0.5)
        log("SS round trip:", stats["ss"])
        slat = feats_to_slat(pipe, fpath)
        stats["slat"] = {"n": int(slat.feats.shape[0]), "feat_dim": int(slat.feats.shape[1]),
                         "mean": float(slat.feats.mean()), "std": float(slat.feats.std())}
        dec = pipe.decode_slat(slat, ["gaussian", "mesh"])
    step("ss_and_slat_encode_decode", t)

    gN = trellis_gs_to_dict(dec["gaussian"][0])
    write_gs_ply(os.path.join(out, "decoded_gs_N.ply"), gN)
    write_gs_ply(os.path.join(out, "decoded_gs_colmap.ply"), sim.gs_to_C(gN))
    m = dec["mesh"][0]
    VN = m.vertices.detach().float().cpu().numpy().astype(np.float64)
    FN = m.faces.detach().cpu().numpy().astype(np.int64)
    write_mesh_ply(os.path.join(out, "decoded_mesh_N.ply"), VN, FN)
    write_mesh_ply(os.path.join(out, "decoded_mesh_colmap.ply"), sim.to_C(VN), FN)
    stats["decoded"] = {"n_gaussians": gs_len(gN), "mesh_vertices": int(len(VN)), "mesh_faces": int(len(FN)),
                        "mesh_success": bool(m.success),
                        "gs_bbox_N": [gN["xyz"].min(0).tolist(), gN["xyz"].max(0).tolist()]}
    log("decoded:", stats["decoded"])
    with open(os.path.join(out, "roundtrip_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


# --------------------------------------------------------------------------------------------- metrics
class LPIPSAlex:
    """LPIPS v0.1 (alex), offline: torchvision AlexNet (alexnet-owt-7be5be79.pth) + lpips linear heads (alex.pth),
    both from $TORCH_HOME/hub/checkpoints. Same ops as lpips.LPIPS(net='alex'); inputs in [0,1]."""

    def __init__(self, device="cuda"):
        import torch
        import torchvision
        ck = os.path.join(os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")), "hub/checkpoints")
        net = torchvision.models.alexnet(weights=None)
        net.load_state_dict(torch.load(os.path.join(ck, "alexnet-owt-7be5be79.pth"), map_location="cpu", weights_only=True))
        f = net.features.eval().to(device)
        self.slices = [f[0:2], f[2:5], f[5:8], f[8:10], f[10:12]]
        lin = torch.load(os.path.join(ck, "alex.pth"), map_location="cpu", weights_only=True)
        self.lins = [lin[f"lin{i}.model.1.weight"].to(device) for i in range(5)]
        self.shift = torch.tensor([-.030, -.088, -.188], device=device)[None, :, None, None]
        self.scale = torch.tensor([.458, .448, .450], device=device)[None, :, None, None]

    def __call__(self, x, y, mask=None):
        """x, y: (3,H,W) in [0,1]; mask (H,W) bool -> (full-image LPIPS, mean of the spatial map in mask)."""
        import torch
        import torch.nn.functional as Fn
        with torch.no_grad():
            hx, hy = [(2 * t[None] - 1 - self.shift) / self.scale for t in (x, y)]
            full, smap = 0.0, 0.0
            for sl, w in zip(self.slices, self.lins):
                hx, hy = sl(hx), sl(hy)
                nx = hx / (hx.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
                ny = hy / (hy.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
                d = Fn.conv2d((nx - ny) ** 2, w)
                full += d.mean().item()
                if mask is not None:
                    smap = smap + Fn.interpolate(d, size=x.shape[1:], mode="bilinear", align_corners=False)[0, 0]
            m = None if mask is None else (smap[mask].mean().item() if mask.any() else float("nan"))
        return full, m


def ssim_map(x, y):
    import torch
    import torch.nn.functional as Fn
    g = torch.exp(-((torch.arange(11, device=x.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    win = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda t: Fn.conv2d(t[None], win, padding=5, groups=3)[0]
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean(0)


def psnr(x, y, mask=None):
    import torch
    se = ((x - y) ** 2).mean(0)
    mse = se[mask].mean() if mask is not None else se.mean()
    return float(10 * torch.log10(1 / mse.clamp(min=1e-12)))


def sample_surface(V, F, n, seed=0):
    rng = np.random.default_rng(seed)
    tri = V[F]
    ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    fi = rng.choice(len(F), n, p=ar / ar.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[fi]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def mesh_metrics(Vd, Fd, Vg, Fg, unit_len, n=200_000, taus=(0.005, 0.01, 0.02)):
    """Chamfer-L1 (0.5*(acc+comp)) and F-score@tau*unit_len, distances also in units of unit_len."""
    from scipy.spatial import cKDTree
    pd, pg = sample_surface(Vd, Fd, n, 0), sample_surface(Vg, Fg, n, 1)
    d_pg = cKDTree(pg).query(pd, workers=2)[0]  # accuracy (decoded -> GT)
    d_gp = cKDTree(pd).query(pg, workers=2)[0]  # completeness (GT -> decoded)
    res = {"n_samples": n, "unit_len_C": unit_len,
           "accuracy_C": float(d_pg.mean()), "completeness_C": float(d_gp.mean()),
           "chamfer_l1_C": float(0.5 * (d_pg.mean() + d_gp.mean())),
           "chamfer_l1_unit": float(0.5 * (d_pg.mean() + d_gp.mean()) / unit_len)}
    for tau in taus:
        th = tau * unit_len
        p, r = float((d_pg < th).mean()), float((d_gp < th).mean())
        res[f"fscore@{tau * 100:g}%"] = {"precision": p, "recall": r, "f": 2 * p * r / max(p + r, 1e-12)}
    return res


def bbox_stats(P):
    P = np.asarray(P)
    return {"min": P.min(0).tolist(), "max": P.max(0).tolist(),
            "p1": np.percentile(P, 1, axis=0).tolist(), "p99": np.percentile(P, 99, axis=0).tolist()}


def box_iou(a, b):
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    va, vb = np.prod(np.subtract(a[1], a[0])), np.prod(np.subtract(b[1], b[0]))
    return float(inter / (va + vb - inter))


def load_gt_photo(path, W, H):
    from PIL import Image
    import torch
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().cuda() / 255


def cmd_metrics(a):
    import torch
    import torch.nn.functional as Fn
    out = a.out
    tag = f"_{a.tag}" if a.tag else ""
    sim = Similarity.load(os.path.join(out, "transform.json"))
    with open(os.path.join(out, "render", "transforms.json")) as f:
        tf = json.load(f)
    dec_path = a.decoded or os.path.join(out, "decoded_gs_N.ply")
    gN, gC = load_decoded(dec_path, a.decoded_format, sim)
    g1 = read_gs_ply(a.gs1)
    g0 = read_gs_ply(a.gs0)
    lp = LPIPSAlex()
    M = {"decoded": dec_path, "decoded_format": a.decoded_format, "kernel_decoded_canonical": a.dec_kernel}
    torch.cuda.reset_peak_memory_stats()

    # (a) canonical views: our label-1 GS (C frame, mapped cameras, kernel 0) vs decoded (N frame)
    t = time.time()
    t1, tN = to_torch_gs(g1), to_torch_gs(gN)
    per = {k: [] for k in ("psnr", "ssim", "lpips_masked", "lpips_full", "alpha_iou")}
    per0 = {k: [] for k in ("psnr", "lpips_masked")}
    rows = []
    for i, cam in enumerate(canonical_cams(tf)):
        ro, ao = render_gs(t1, cam_N_to_C(sim, cam), (0, 0, 0), 0.0)
        rd_, ad = render_gs(tN, cam, (0, 0, 0), a.dec_kernel)
        m = torch.maximum(ao, ad) > 0.05
        ia, ua = ((ao > 0.5) & (ad > 0.5)).sum().item(), ((ao > 0.5) | (ad > 0.5)).sum().item()
        per["psnr"].append(psnr(ro, rd_, m))
        per["ssim"].append(float(ssim_map(ro, rd_)[m].mean()))
        lf, lm = lp(ro, rd_, m)
        per["lpips_full"].append(lf)
        per["lpips_masked"].append(lm)
        per["alpha_iou"].append(ia / max(ua, 1))
        if a.dec_kernel != 0:
            r0, _ = render_gs(tN, cam, (0, 0, 0), 0.0)
            per0["psnr"].append(psnr(ro, r0, m))
            per0["lpips_masked"].append(lp(ro, r0, m)[1])
        if i % 19 == 0 and len(rows) < 8:
            rows.append([to_u8(ro + (1 - ao[None])), to_u8(rd_ + (1 - ad[None]))])
    M["canonical"] = {"n_views": len(per["psnr"]), "mask": "max(alpha_orig, alpha_dec) > 0.05, premultiplied on black",
                      "orig_kernel": 0.0, "dec_kernel": a.dec_kernel,
                      **{k: float(np.nanmean(v)) for k, v in per.items()}}
    if per0["psnr"]:
        M["canonical"]["dec_kernel0"] = {k: float(np.nanmean(v)) for k, v in per0.items()}
    tile([list(r) for r in zip(*rows)], width=256, path=os.path.join(out, f"canonical_grid{tag}.jpg"))
    log("(a) canonical:", M["canonical"], f"{time.time() - t:.1f} s")

    # (b) COLMAP test views: label_0 + original label_1 vs label_0 + decoded label_1 (all kernel 0, white bg)
    t = time.time()
    sel = eval_views(load_colmap_cams(a.cams), a.n_views)
    t0 = to_torch_gs(g0)
    tdC = to_torch_gs(gs_pad_rest(gC, g1["f_rest"].shape[1]))
    t_full_o, t_full_d = gs_cat_torch(t0, t1), gs_cat_torch(t0, tdC)
    white = (1.0, 1.0, 1.0)
    views, grid = [], []
    for c in sel:
        assert abs(c["cx"] - c["W"] / 2) < 1 and abs(c["cy"] - c["H"] / 2) < 1
        fo, _ = render_gs(t_full_o, c, white, 0.0, alpha=False)
        fd, _ = render_gs(t_full_d, c, white, 0.0, alpha=False)
        l0, _ = render_gs(t0, c, white, 0.0, alpha=False)
        l1o, a1o = render_gs(t1, c, white, 0.0)
        l1d, a1d = render_gs(tdC, c, white, 0.0)
        m = ((a1o > 0.5) | (a1d > 0.5)).float()[None, None]
        m = Fn.max_pool2d(m, 2 * a.dilate + 1, 1, a.dilate)[0, 0] > 0
        gt = load_gt_photo(os.path.join(os.path.dirname(a.cams), c["file_path"]), c["W"], c["H"])
        v = {"name": c["name"], "mask_frac": float(m.float().mean()),
             "psnr_full": psnr(fo, fd), "psnr_mask": psnr(fo, fd, m),
             "lpips_full": lp(fo, fd)[0], "lpips_mask": lp(fo, fd, m)[1],
             "ssim_full": float(ssim_map(fo, fd).mean()), "ssim_mask": float(ssim_map(fo, fd)[m].mean()),
             "orig_vs_gt": {"psnr_full": psnr(fo, gt), "psnr_mask": psnr(fo, gt, m), "lpips_mask": lp(fo, gt, m)[1]},
             "dec_vs_gt": {"psnr_full": psnr(fd, gt), "psnr_mask": psnr(fd, gt, m), "lpips_mask": lp(fd, gt, m)[1]}}
        views.append(v)
        grid.append([to_u8(x) for x in (gt, fo, fd, l0, l1o, l1d)])
        log("  ", c["name"], {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()
                             if not isinstance(x, dict)})
    agg = {k: float(np.mean([v[k] for v in views])) for k in views[0] if isinstance(views[0][k], float)}
    for who in ("orig_vs_gt", "dec_vs_gt"):
        agg[who] = {k: float(np.mean([v[who][k] for v in views])) for k in views[0][who]}
    M["colmap_views"] = {"views": views, "mean": agg, "dilate_px": a.dilate, "kernel": 0.0,
                         "mask": "dilated (label1_orig alpha > 0.5 | label1_dec alpha > 0.5)",
                         "split": "GW eval split (name-sorted, idx % 8 == 0), evenly sub-sampled"}
    labels = ["GT photo", "label0 + label1 (orig)", "label0 + label1 (decoded)", "label 0 alone",
              "label 1 orig alone", "label 1 decoded alone"]
    tile(grid, labels=labels, width=390, path=os.path.join(out, f"roundtrip_grid{tag}.jpg"))
    log("(b) colmap views mean:", agg, f"{time.time() - t:.1f} s")
    del t_full_o, t_full_d, t0
    torch.cuda.empty_cache()

    # (c) mesh: decoded (C frame) vs label_1.ply;  (d) bboxes
    Vg, Fg = read_mesh_ply(a.mesh)
    mpath = a.decoded_mesh or os.path.join(out, "decoded_mesh_N.ply")
    if os.path.exists(mpath):
        VdN, Fd = load_mesh_any(mpath, a.decoded_mesh_format)
        VdC = VdN if a.decoded_mesh_format == "ply_colmap" else sim.to_C(VdN)
        M["mesh"] = {"decoded_mesh": mpath, **mesh_metrics(VdC, Fd, Vg, Fg, unit_len=1 / sim.s)}
        log("(c) mesh:", M["mesh"])
    bo, bd = bbox_stats(Vg), bbox_stats(gC["xyz"])
    M["bbox_C"] = {"orig_mesh": bo, "orig_gs": bbox_stats(g1["xyz"]), "decoded_gs": bd,
                   "iou_minmax_mesh_vs_decoded_gs": box_iou((bo["min"], bo["max"]), (bd["min"], bd["max"])),
                   "iou_p1p99_mesh_vs_decoded_gs": box_iou((bo["p1"], bo["p99"]), (bd["p1"], bd["p99"]))}
    if "mesh" in M:
        bm = bbox_stats(VdC)
        M["bbox_C"]["decoded_mesh"] = bm
        M["bbox_C"]["iou_minmax_mesh_vs_decoded_mesh"] = box_iou((bo["min"], bo["max"]), (bm["min"], bm["max"]))
    log("(d) bbox IoU:", {k: v for k, v in M["bbox_C"].items() if k.startswith("iou")})
    M["torch_peak_alloc_GiB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    with open(os.path.join(out, f"metrics{tag}.json"), "w") as f:
        json.dump(M, f, indent=2)
    log("->", os.path.join(out, f"metrics{tag}.json"))


# ---------------------------------------------------------------------------------------------- splice
def cmd_splice(a):
    out = a.splice_out or os.path.join(a.out, "splice")
    sim = Similarity.load(os.path.join(a.out, "transform.json"))
    cC, cN = load_box(a.box, sim)
    gN, gC = load_decoded(a.gs or os.path.join(a.out, "decoded_gs_N.ply"), a.gs_format, sim)
    g1, g0 = read_gs_ply(a.gs1), read_gs_ply(a.gs0)
    in1 = inside_hull(cC, g1["xyz"])
    ind = inside_hull(cC, gC["xyz"])
    in0 = inside_hull(cC, g0["xyz"]) if not a.keep_label0_in_box else np.zeros(gs_len(g0), bool)
    # VoxHammer may also add voxels outside the box (its editable set is "not preserved", not "in the box"):
    # count the edited Gaussians in voxels with no source geometry nearby; take them only if asked
    src_vox = read_mesh_ply(a.src_voxels or os.path.join(a.out, "render", "voxels.ply"))[0]
    new_out = new_geometry_mask(gN["xyz"], src_vox, a.new_dilate) & ~ind
    take = ind | new_out if a.take_new_outside else ind
    n_rest = g1["f_rest"].shape[1]
    lab1 = gs_concat([gs_subset(g1, ~in1), gs_pad_rest(gs_subset(gC, take), n_rest)])
    g0k = gs_subset(g0, ~in0)
    write_gs_ply(os.path.join(out, "label_1_edited.ply"), lab1)
    write_gs_ply(os.path.join(out, "scene_edited.ply"), gs_concat([g0k, lab1]))
    np.save(os.path.join(out, "scene_edited_labels.npy"),
            np.concatenate([np.zeros(gs_len(g0k), np.int64), np.ones(gs_len(lab1), np.int64)]))
    info = {"box_corners_C": cC.tolist(), "box_corners_N": cN.tolist(), "edited_gs": a.gs, "gs_format": a.gs_format,
            "label1_orig_total": gs_len(g1), "label1_orig_removed_in_box": int(in1.sum()),
            "edited_total": gs_len(gC), "edited_taken_in_box": int(ind.sum()),
            "edited_new_outside_box": int(new_out.sum()), "new_dilate_vox": a.new_dilate,
            "take_new_outside": bool(a.take_new_outside), "edited_taken_total": int(take.sum()),
            "label0_total": gs_len(g0), "label0_removed_in_box": int(in0.sum()),
            "label_1_edited": gs_len(lab1), "scene_edited": gs_len(g0k) + gs_len(lab1),
            "scene_layout": "label_0 kept first, then label_1_edited (scene_edited_labels.npy: 0/1)"}
    if a.mesh_edited:
        # mesh: our label_1 mesh (C) faces with centroid outside the box + edited TRELLIS mesh faces inside it
        VeN, Fe = load_mesh_any(a.mesh_edited, a.mesh_edited_format)
        VeC = sim.to_C(VeN)
        Vo, Fo = read_mesh_ply(a.mesh)
        keep_o = ~inside_hull(cC, Vo[Fo].mean(1))
        take_e = inside_hull(cC, VeC[Fe].mean(1))
        new_e = new_geometry_mask(VeN[Fe].mean(1), src_vox, a.new_dilate) & ~take_e
        if a.take_new_outside:
            take_e = take_e | new_e
        V, F = mesh_concat([mesh_subset(Vo, Fo, keep_o), mesh_subset(VeC, Fe, take_e)])
        write_mesh_ply(os.path.join(out, "mesh_edited.ply"), V, F)
        write_mesh_ply(os.path.join(out, "mesh_edited_full_colmap.ply"), VeC, Fe)
        info["mesh"] = {"edited_mesh": a.mesh_edited, "edited_mesh_format": a.mesh_edited_format,
                        "rule": "label_1 mesh faces with centroid outside the box + edited mesh faces with centroid "
                                "inside it" + (" or in new voxels" if a.take_new_outside else "") + " (C frame)",
                        "orig_faces": int(len(Fo)), "orig_faces_kept": int(keep_o.sum()),
                        "edited_faces": int(len(Fe)), "edited_faces_taken": int(take_e.sum()),
                        "edited_faces_new_outside_box": int(new_e.sum()), "mesh_edited_faces": int(len(F)),
                        "full_edited_mesh_colmap": os.path.join(out, "mesh_edited_full_colmap.ply")}
    with open(os.path.join(out, "splice_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    log("splice:", {k: v for k, v in info.items() if not k.startswith("box")}, "->", out)


# ------------------------------------------------------------------------------------------------ mask
def tiny_box_N(out, half=1.5 / 64):
    """A box of ~3 voxels around the highest vertex of render/mesh.ply (identity runs)."""
    V, _ = read_mesh_ply(os.path.join(out, "render", "mesh.ply"))
    p = V[np.argmax(V[:, 2])]
    return {"frame": "N", "lo": (p - half).tolist(), "hi": (p + half).tolist()}


def cmd_mask(a):
    import trimesh
    out = a.mask_out or os.path.join(a.out, "mask")
    os.makedirs(out, exist_ok=True)
    sim = Similarity.load(os.path.join(a.out, "transform.json"))
    box = tiny_box_N(a.out) if a.tiny else a.box
    cC, cN = load_box(box, sim)
    hull = trimesh.convex.convex_hull(cN)
    assert hull.is_watertight and hull.is_winding_consistent and hull.volume > 0
    glb = trimesh.Trimesh(vertices=np.asarray(hull.vertices) @ GLTF_FROM_N.T, faces=hull.faces, process=False)
    glb.export(os.path.join(out, "mask.glb"), file_type="glb")
    vdel = volume_rule_voxels(cN)
    write_mesh_ply(os.path.join(out, "voxels_delete_preview.ply"), vdel)
    if a.write_voxels_delete:
        write_mesh_ply(os.path.join(a.out, "render", "voxels_delete.ply"), vdel)
    src, _ = read_mesh_ply(os.path.join(a.out, "render", "voxels.ply"))
    key = lambda p: tuple(map(tuple, np.floor((p + 0.5) * 64).astype(int)))
    sk, dk = set(key(src)), set(key(vdel))
    info = {"box": box if isinstance(box, dict) else os.path.abspath(box), "corners_C": cC.tolist(),
            "corners_N": cN.tolist(), "clipped_to_unit_cube": bool(np.any(np.abs(cN) > 0.5)),
            "n_delete_voxels": int(len(vdel)), "n_source_voxels": len(sk), "n_source_in_mask": len(sk & dk),
            "n_preserved": len(sk - dk)}
    # 2D mask at the conditioning camera (no occlusion test): box silhouette | silhouettes of the source voxels in
    # the box | both, dilated by --mask2d_dilate px
    cj = os.path.join(a.out, "images", "camera.json")
    if os.path.exists(cj):
        from PIL import Image
        with open(cj) as f:
            cc = json.load(f)
        cam = pinhole(gl_to_cv(np.array(cc["c2w_gl_N"])), cc["fov"], cc["res"])
        box_vox = (np.array(sorted(sk & dk), np.float64) + 0.5) / 64 - 0.5 if sk & dk else np.zeros((0, 3))
        m = mask2d_at_cam(cam, cN, box_vox, a.mask2d, a.mask2d_dilate)
        img_dir = a.image_out or os.path.join(out, "images")
        os.makedirs(img_dir, exist_ok=True)
        save_png(os.path.join(img_dir, "2d_mask.png"), m)
        names = ("2d_render.png",) if a.no_edit_placeholder else ("2d_render.png", "2d_edit.png")
        for n in names:
            src_img, dst_img = os.path.join(a.out, "images", n), os.path.join(img_dir, n)
            if not os.path.exists(src_img) or os.path.abspath(src_img) == os.path.abspath(dst_img):
                continue
            # 2d_render must come from the same camera.json as this 2d_mask: always refresh it; keep a user's 2d_edit
            if n == "2d_render.png" or not os.path.exists(dst_img):
                import shutil
                shutil.copy(src_img, dst_img)
        info.update({"mask2d_mode": a.mask2d, "mask2d_dilate_px": a.mask2d_dilate, "mask2d_frac": float((m > 0).mean()),
                     "image_dir": img_dir})
        rp = os.path.join(img_dir, "2d_render.png")
        if os.path.exists(rp):
            rgba = np.asarray(Image.open(rp).convert("RGBA"))
            obj = rgba[..., 3] > 127
            info["mask2d_covers_object_frac"] = float((obj & (m > 0)).sum() / max(1, obj.sum()))
            info["object_alpha_frac"] = float(obj.mean())
            ov = overlay_mask(rgba_on_white(rgba), m)
            y0, y1, x0, x1 = crop_box([obj, m > 0], margin=40)
            H = ov.shape[0]
            crop = np.asarray(Image.fromarray(ov[y0:y1, x0:x1]).resize((round((x1 - x0) * H / (y1 - y0)), H),
                                                                         Image.LANCZOS))
            save_png(os.path.join(out, "mask2d_overlay.png"), np.concatenate([ov, crop], 1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for k, (i, j, nm) in enumerate([(0, 1, "top (x,y)"), (0, 2, "front (x,z)"), (1, 2, "side (y,z)")]):
        ax[k].scatter(src[:, i], src[:, j], s=0.3, c="0.6")
        ax[k].scatter(vdel[:, i], vdel[:, j], s=0.5, c="r", alpha=0.3)
        ax[k].set_xlim(-0.5, 0.5), ax[k].set_ylim(-0.5, 0.5), ax[k].set_aspect("equal"), ax[k].set_title(nm)
    fig.suptitle(f"N frame: source voxels (grey), mask voxels (red): {info['n_source_in_mask']} of {len(sk)} in mask")
    fig.savefig(os.path.join(out, "mask_preview.png"), dpi=100, bbox_inches="tight")
    with open(os.path.join(out, "mask_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    log("mask:", {k: v for k, v in info.items() if not k.startswith("corners")}, "->", out)


# ----------------------------------------------------------------------------------------- edit presets
EDITS_JSON = os.path.join(HERE, "edits", "kitchen.json")
PRESET_DEFAULTS = {"clip_text": "", "source_text": "", "mask2d": "box", "mask2d_dilate": 0, "take_new_outside": False,
                   "new_dilate": 1, "seed": 0}


def load_edit_preset(name=None, path=EDITS_JSON):
    """preset `name` (default: the file's "default") with defaults filled in and the box path made absolute
    (relative paths are relative to the VoxHammer repo root)."""
    with open(path) as f:
        d = json.load(f)
    name = name or d.get("default")
    if name not in d.get("presets", {}):
        raise KeyError(f"unknown edit preset {name!r} in {path}; known: {sorted(d.get('presets', {}))}")
    p = {**PRESET_DEFAULTS, "source_text": d.get("source_text", ""), **d["presets"][name], "name": name}
    for k in ("box", "prompt"):
        if not p.get(k):
            raise ValueError(f"preset {name!r}: missing {k!r}")
    if p["mask2d"] not in MASK2D_MODES:
        raise ValueError(f"preset {name!r}: mask2d {p['mask2d']!r} not in {MASK2D_MODES}")
    p["box"] = p["box"] if os.path.isabs(p["box"]) else os.path.join(VH_REPO, p["box"])
    if not os.path.isfile(p["box"]):
        raise FileNotFoundError(p["box"])
    p["clip_text"] = p["clip_text"] or p["prompt"]
    return p


def preset_shell(p):
    """shell assignments for kitchen_edit.sbatch (eval)."""
    import shlex
    m = {"EDIT": p["name"], "BOX": p["box"], "PROMPT": p["prompt"], "CLIP_TEXT": p["clip_text"],
         "SOURCE_TEXT": p["source_text"], "MASK2D": p["mask2d"], "MASK2D_DILATE": int(p["mask2d_dilate"]),
         "TAKE_NEW_OUTSIDE": int(bool(p["take_new_outside"])), "NEW_DILATE": int(p["new_dilate"]),
         "SEED": int(p["seed"])}
    return "\n".join(f"{k}={shlex.quote(str(v))}" for k, v in m.items())


def cmd_preset(a):
    print(preset_shell(load_edit_preset(a.edit, a.edits_json)))


# ------------------------------------------------------------------------------------- 2D edit sheet
def cmd_sheet2d(a):
    """2d_render | 2d_mask | 2d_edit (full frame), and the same cropped around the object (mask as overlay)."""
    from PIL import Image
    d = a.images or os.path.join(a.out, "images")
    rgba = np.asarray(Image.open(os.path.join(d, "2d_render.png")).convert("RGBA"))
    H, W = rgba.shape[:2]
    rend = rgba_on_white(rgba)
    m = np.asarray(Image.open(os.path.join(d, "2d_mask.png")).convert("L").resize((W, H), Image.NEAREST))
    ed = Image.open(os.path.join(d, "2d_edit.png"))
    ed = rgba_on_white(np.asarray(ed.convert("RGBA")))
    if ed.shape[:2] != (H, W):
        ed = np.asarray(Image.fromarray(ed).resize((W, H), Image.LANCZOS))
    y0, y1, x0, x1 = crop_box([rgba[..., 3] > 127, m > 127], margin=40)
    c = lambda x: x[y0:y1, x0:x1]
    inp = a.inpainter or (open(os.path.join(d, "inpainter.txt")).read().strip()
                          if os.path.exists(os.path.join(d, "inpainter.txt")) else "?")
    path = a.sheet_out or os.path.join(a.out, "edit2d_sheet.jpg")
    tile([[rend, rgba_on_white(m), ed], [c(rend), c(overlay_mask(rend, m)), c(ed)]], width=512, path=path,
         labels=["2d_render (our GS, cond. camera)", "2d_mask (row 2: over the render)", f"2d_edit ({inp})"])
    log("2D sheet ->", path, "| mask frac", round(float((m > 127).mean()), 4),
        "| mean |edit - render| inside / outside mask:",
        [round(float(np.abs(ed.astype(np.float32) - rend)[s].mean()), 2) for s in (m > 127, m <= 127)])


# ------------------------------------------------------------------------------------- edit metrics
def clip_similarities(images_u8, texts, model_id="openai/clip-vit-large-patch14", device="cuda"):
    """unit CLIP image embeddings (n, d) and text embeddings (t, d)."""
    import torch
    import torch.nn.functional as Fn
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    dt = torch.float16 if device == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(model_id, torch_dtype=dt).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_id)
    with torch.no_grad():
        ti = proc(text=list(texts), return_tensors="pt", padding=True)
        T = Fn.normalize(model.get_text_features(input_ids=ti["input_ids"].to(device),
                                                 attention_mask=ti["attention_mask"].to(device)).float(), dim=-1)
        E = []
        for i in range(0, len(images_u8), 25):
            px = proc(images=[Image.fromarray(x) for x in images_u8[i:i + 25]], return_tensors="pt")["pixel_values"]
            E.append(Fn.normalize(model.get_image_features(pixel_values=px.to(device, dt)).float(), dim=-1))
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(E).cpu().numpy(), T.cpu().numpy()


def clip_report(E_o, E_e, T, names):
    """mean cosine of original / edited object renders to each text, and CLIP directional similarity
    cos(E_e - E_o, T[clip_text] - T[source_text]) per view, averaged."""
    so_, se_ = E_o @ T.T, E_e @ T.T
    r = {"original": dict(zip(names, so_.mean(0).tolist())), "edited": dict(zip(names, se_.mean(0).tolist()))}
    r["edited_minus_original"] = {k: r["edited"][k] - r["original"][k] for k in names}
    ip, isrc, ict = names.index("prompt"), names.index("source_text"), names.index("clip_text")
    r["edited_views_prompt_gt_source_frac"] = float((se_[:, ip] > se_[:, isrc]).mean())
    r["original_views_prompt_gt_source_frac"] = float((so_[:, ip] > so_[:, isrc]).mean())
    dI = E_e - E_o
    dT = T[ict] - T[isrc]
    nI = np.linalg.norm(dI, axis=1)
    ok = nI > 1e-8
    r["directional_clip_text_vs_source"] = float(np.mean((dI[ok] @ dT) / (nI[ok] * np.linalg.norm(dT)))) \
        if ok.any() else float("nan")
    return r


def mean_tree(ds):
    """element-wise mean over a list of nested dicts (numbers only; NaNs ignored)."""
    out = {}
    for k, v in ds[0].items():
        if isinstance(v, dict):
            out[k] = mean_tree([d[k] for d in ds])
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(np.nanmean([d[k] for d in ds])) if any(np.isfinite(d[k]) for d in ds) else float("nan")
    return out


def cmd_edit_metrics(a):
    """GPU: renders and metrics of a spliced edit (kitchen_edit.sbatch `render`)."""
    import torch
    import torch.nn.functional as Fn
    out = a.out
    sp = a.splice_out or os.path.join(out, "splice")
    sim = Similarity.load(os.path.join(out, "transform.json"))
    cC, cN = load_box(a.box, sim)
    with open(os.path.join(out, "render", "transforms.json")) as f:
        tf = json.load(f)
    g1, g0 = read_gs_ply(a.gs1), read_gs_ply(a.gs0)
    gsc = read_gs_ply(os.path.join(sp, "scene_edited.ply"))
    lab = np.load(os.path.join(sp, "scene_edited_labels.npy"))
    g0k, l1e = gs_subset(gsc, lab == 0), gs_subset(gsc, lab == 1)
    lp = LPIPSAlex()
    M = {"edit": a.edit_name, "prompt": a.prompt, "inpainter": a.inpainter,
         "box": os.path.abspath(a.box) if isinstance(a.box, str) else a.box, "splice_dir": sp,
         "n_gaussians": {"label0_orig": gs_len(g0), "label0_kept": gs_len(g0k), "label1_orig": gs_len(g1),
                         "label1_edited": gs_len(l1e)}}
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    t0o, t1o, t0k, t1e = (to_torch_gs(g) for g in (g0, g1, g0k, l1e))
    full_o, full_e = gs_cat_torch(t0o, t1o), gs_cat_torch(t0k, t1e)
    white = (1.0, 1.0, 1.0)

    # (a) GW test views: label_0 + original label_1 vs label_0 (kept) + edited label_1, kernel 0, white bg
    views, grid, mgrid = [], [], []
    for c in eval_views(load_colmap_cams(a.cams), a.n_views):
        fo = render_gs(full_o, c, white, 0.0, alpha=False)[0]
        fe = render_gs(full_e, c, white, 0.0, alpha=False)[0]
        l0 = render_gs(t0k, c, white, 0.0, alpha=False)[0]
        l1o, a1o = render_gs(t1o, c, white, 0.0)
        l1d, a1d = render_gs(t1e, c, white, 0.0)
        obj = ((a1o > 0.5) | (a1d > 0.5)).float()[None, None]
        obj = Fn.max_pool2d(obj, 2 * a.dilate + 1, 1, a.dilate)[0, 0] > 0
        b = box_mask2d(c, cC)
        box_ok = b is not None
        b = dilate_mask(b, a.box_dilate) if box_ok else np.full((int(c["H"]), int(c["W"])), 255, np.uint8)
        box2d = torch.from_numpy(b > 127).cuda()
        regions = {"outside_bulldozer": ~obj,                      # should be ~unchanged
                   "bulldozer_outside_box": (a1o > 0.5) & ~box2d,  # unedited bulldozer: original Gaussians kept
                   "edit_region": obj & box2d}                     # expected to change
        S = ssim_map(fo, fe)
        gt = load_gt_photo(os.path.join(os.path.dirname(a.cams), c["file_path"]), c["W"], c["H"])
        v = {"name": c["name"], "box_in_front": box_ok, "full": {"psnr": psnr(fo, fe), "lpips": lp(fo, fe)[0]}}
        for k, m in regions.items():
            ok = bool(m.any())
            v[k] = {"frac": float(m.float().mean()),
                    "psnr": psnr(fo, fe, m) if ok else float("nan"),
                    "lpips": lp(fo, fe, m)[1] if ok else float("nan"),
                    "ssim": float(S[m].mean()) if ok else float("nan"),
                    "orig_vs_gt_psnr": psnr(fo, gt, m) if ok else float("nan"),
                    "edited_vs_gt_psnr": psnr(fe, gt, m) if ok else float("nan")}
        views.append(v)
        grid.append([to_u8(x) for x in (gt, fo, fe, l0, l1o, l1d)])
        fe8 = to_u8(fe)
        diff = to_u8(((fo - fe).abs() * 4).clamp(0, 1).max(0, keepdim=True)[0].repeat(3, 1, 1))
        mgrid.append([overlay_mask(fe8, b), overlay_mask(fe8, regions["outside_bulldozer"].cpu().numpy() * 255,
                                                         (0, 160, 255)),
                      overlay_mask(fe8, regions["bulldozer_outside_box"].cpu().numpy() * 255, (0, 200, 0)), diff])
        log("  ", c["name"], {k: (round(x["psnr"], 2) if isinstance(x, dict) else x) for k, x in v.items()})
    M["colmap_views"] = {"views": views, "mean": mean_tree(views), "kernel": 0.0, "dilate_px": a.dilate,
                         "box_dilate_px": a.box_dilate,
                         "regions": {"outside_bulldozer": "not in the dilated union of the original / edited label-1 "
                                                          "masks (alpha > 0.5)",
                                     "bulldozer_outside_box": "original label-1 alpha > 0.5, not in the dilated "
                                                              "projected edit box",
                                     "edit_region": "dilated object mask inside the dilated projected box"},
                         "metrics": "edited composite vs original composite (PSNR capped by mse 1e-12 = 120 dB); "
                                    "*_vs_gt_psnr against the GT photo",
                         "split": "GW eval split (name-sorted, idx % 8 == 0), evenly sub-sampled (as metrics.json)"}
    tile(grid, labels=["GT photo", "label0 + label1 (orig)", "label0 + label1 (edited)", "label 0 alone (kept)",
                       "label 1 orig alone", "label 1 edited alone"], width=390,
         path=os.path.join(out, "edit_grid.jpg"))
    tile(mgrid, labels=["edited + projected box (red)", "outside bulldozer (blue)", "bulldozer outside box (green)",
                        "|edited - orig| x4"], width=390, path=os.path.join(out, "edit_regions.jpg"))
    log("(a) colmap views mean:", M["colmap_views"]["mean"], f"{time.time() - t:.1f} s")
    del full_o, full_e, t0o, t0k
    torch.cuda.empty_cache()

    # (b) 150 canonical views of the edited object (and the original, for CLIP and preservation)
    t = time.time()
    ccams = canonical_cams(tf)
    upper = [i for i, fr in enumerate(tf["frames"]) if fr["transform_matrix"][2][3] > 0]
    ims_o, ims_e, keep_psnr = [], [], []
    for cam in ccams:
        camC = cam_N_to_C(sim, cam)
        ro, ao = render_gs(t1o, camC, white, 0.0)
        re, ae = render_gs(t1e, camC, white, 0.0)
        ims_o.append(to_u8(ro))
        ims_e.append(to_u8(re))
        b = box_mask2d(cam, cN)
        if b is not None:
            keep = (ao > 0.5) & ~torch.from_numpy(dilate_mask(b, a.box_dilate // 2) > 127).cuda()
            if keep.any():
                keep_psnr.append(psnr(ro, re, keep))
    tile([ims_e[r * 15:(r + 1) * 15] for r in range(10)], width=128, path=os.path.join(out, "canonical_edited_150.jpg"))
    pick = list(range(0, 150, 15))
    tile([[ims_o[i] for i in pick], [ims_e[i] for i in pick]], labels=[f"view {i:03d}" for i in pick], width=256,
         path=os.path.join(out, "canonical_compare.jpg"))
    M["canonical"] = {"n_views": len(ccams), "bulldozer_outside_box_psnr": float(np.mean(keep_psnr)),
                      "n_views_psnr": len(keep_psnr), "box_dilate_px": a.box_dilate // 2,
                      "figures": {"canonical_edited_150.jpg": "150 views of label_1_edited (15 per row, view order)",
                                  "canonical_compare.jpg": "row 1 original label 1, row 2 edited, every 15th view"}}
    log("(b) canonical:", M["canonical"], f"{time.time() - t:.1f} s")

    # (c) CLIP text-image similarity (upper-hemisphere canonical views)
    t = time.time()
    names = ["prompt", "clip_text", "source_text"]
    texts = [a.prompt, a.clip_text or a.prompt, a.source_text]
    try:
        E, T = clip_similarities([ims_o[i] for i in upper] + [ims_e[i] for i in upper], texts, a.clip_model)
        M["clip"] = {"model": a.clip_model, "n_views": len(upper), "views": "canonical views with camera z_N > 0",
                     "texts": dict(zip(names, texts)), **clip_report(E[:len(upper)], E[len(upper):], T, names)}
    except Exception as e:  # CLIP is optional
        M["clip"] = {"model": a.clip_model, "error": repr(e)}
    log("(c) CLIP:", M["clip"], f"{time.time() - t:.1f} s")

    for k, p in (("splice_info", os.path.join(sp, "splice_info.json")), ("mask_info", os.path.join(out, "mask",
                 "mask_info.json")), ("voxhammer_stats", os.path.join(out, "edit", "stats.json"))):
        if os.path.exists(p):
            with open(p) as f:
                d = json.load(f)
            M[k] = {kk: vv for kk, vv in d.items() if not kk.startswith(("box_corners", "corners", "args", "env"))}
    M["figures"] = {"edit_grid.jpg": "rows = GW test views; GT | orig composite | edited composite | label 0 alone | "
                                     "label 1 orig alone | label 1 edited alone",
                    "edit_regions.jpg": "metric regions and |edited - orig|", "edit2d_sheet.jpg": "2D edit",
                    **M["canonical"]["figures"]}
    M["torch_peak_alloc_GiB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(M, f, indent=2)
    log("->", os.path.join(out, "metrics.json"))


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["prep", "roundtrip", "metrics", "splice", "mask", "preset", "sheet2d", "edit_metrics"])
    p.add_argument("--out", default=os.path.join(BG, "output/voxhammer/kitchen/roundtrip"))
    p.add_argument("--mesh", default=os.path.join(KITCHEN, "mesh/label_1.ply"))
    p.add_argument("--gs1", default=os.path.join(KITCHEN, "export_beags/label_1.ply"))
    p.add_argument("--gs0", default=os.path.join(KITCHEN, "export_beags/label_0.ply"))
    p.add_argument("--cams", default=os.path.join(DATA, "opencv_cameras.json"))
    # prep
    p.add_argument("--up", choices=["table", "cameras"], default="table")
    p.add_argument("--front_hint", type=lambda s: [float(x) for x in s.split(",")], default=None,
                   help="C-frame vector: the front end of the principal axis is the one along it")
    p.add_argument("--flip_front", action="store_true")
    p.add_argument("--seed", type=int, default=0, help="RANSAC seed")
    p.add_argument("--cam_seed", type=int, default=0, help="seed of the Hammersley offset (upstream: unseeded)")
    p.add_argument("--cond_azimuth", type=float, default=-45.0, help=f"upstream azimuths {COND_AZIMUTHS}")
    p.add_argument("--min_component_faces", type=int, default=0, help="drop smaller mesh components (0: keep all)")
    p.add_argument("--no_glb_colours", dest="glb_colours", action="store_false")
    p.add_argument("--no_render", action="store_true", help="CPU part only")
    # roundtrip
    p.add_argument("--trellis_dir", default=None)
    # metrics
    p.add_argument("--decoded", default=None, help="decoded GS PLY (default <out>/decoded_gs_N.ply)")
    p.add_argument("--decoded_format", choices=["N", "voxhammer", "colmap"], default="N")
    p.add_argument("--decoded_mesh", default=None)
    p.add_argument("--decoded_mesh_format", choices=["ply_N", "ply_colmap", "glb"], default="ply_N")
    p.add_argument("--dec_kernel", type=float, default=0.1, help="2D kernel for decoded GS at canonical views")
    p.add_argument("--n_views", type=int, default=6)
    p.add_argument("--dilate", type=int, default=15)
    p.add_argument("--tag", default="")
    # splice / mask
    p.add_argument("--box", default=None, help=BOX_HELP)
    p.add_argument("--gs", default=None, help="edited TRELLIS GS (splice)")
    p.add_argument("--gs_format", choices=["N", "voxhammer", "colmap"], default="N")
    p.add_argument("--keep_label0_in_box", action="store_true")
    p.add_argument("--splice_out", default=None)
    p.add_argument("--tiny", action="store_true", help="mask: ~3-voxel box at the top of the object")
    p.add_argument("--mask_out", default=None)
    p.add_argument("--image_out", default=None, help="mask: dir for 2d_mask.png (+ copies of 2d_render/2d_edit)")
    p.add_argument("--write_voxels_delete", action="store_true", help="mask: also write render/voxels_delete.ply")
    p.add_argument("--mask2d", choices=MASK2D_MODES, default="box",
                   help="mask: 2D mask = box silhouette | source voxels in the box | union")
    p.add_argument("--mask2d_dilate", type=int, default=0, help="mask: dilate the 2D mask by this many px")
    p.add_argument("--no_edit_placeholder", action="store_true",
                   help="mask: do not create 2d_edit.png as a copy of 2d_render.png (real edits)")
    p.add_argument("--src_voxels", default=None, help="splice: source voxels (default <out>/render/voxels.ply)")
    p.add_argument("--take_new_outside", action="store_true",
                   help="splice: also take edited Gaussians / faces outside the box in voxels with no source geometry")
    p.add_argument("--new_dilate", type=int, default=1, help="splice: slack (voxels) around the source geometry")
    p.add_argument("--mesh_edited", default=None, help="splice: edited mesh -> mesh_edited.ply (C)")
    p.add_argument("--mesh_edited_format", choices=["ply_N", "ply_colmap", "glb"], default="ply_N")
    # edit presets / 2D sheet / edit metrics
    p.add_argument("--edit", default=None, help="preset: name (default: the file's default)")
    p.add_argument("--edits_json", default=EDITS_JSON)
    p.add_argument("--images", default=None, help="sheet2d: images dir (default <out>/images)")
    p.add_argument("--sheet_out", default=None)
    p.add_argument("--inpainter", default=None)
    p.add_argument("--edit_name", default=None)
    p.add_argument("--prompt", default="")
    p.add_argument("--clip_text", default="")
    p.add_argument("--source_text", default="a yellow LEGO bulldozer")
    p.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    p.add_argument("--box_dilate", type=int, default=15, help="edit_metrics: dilation (px) of the projected box")
    a = p.parse_args(argv)
    if a.cmd in ("splice", "mask", "edit_metrics") and a.box is None and not a.tiny:
        p.error("--box is required")
    if a.cmd != "preset":
        os.makedirs(a.out, exist_ok=True)
    {"prep": cmd_prep, "roundtrip": cmd_roundtrip, "metrics": cmd_metrics, "splice": cmd_splice,
     "mask": cmd_mask, "preset": cmd_preset, "sheet2d": cmd_sheet2d, "edit_metrics": cmd_edit_metrics}[a.cmd](a)


if __name__ == "__main__":
    main()
