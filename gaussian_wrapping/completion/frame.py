"""Object frame and grids shared by the completion steps (numpy only: imported in the GW, TRELLIS and Pixal3D envs).

Object frame (object.json, written by completion_prepare.py):
    x_world = centre + scale * R @ p,   p in the object cube [-0.5, 0.5]^3, R's columns = object axes in world,
    R[:, 2] = up (gravity from the cameras), |p| <= 0.5 * PAD_FILL for the padded object sphere.
Grids (grids.npz): res^3 booleans over the object cube, voxel (i, j, k) centred at p = (idx + 0.5) / res - 0.5,
    axis order (x, y, z) = (i, j, k), the same convention as TRELLIS' 64^3 sparse structure.
"""
import json

import numpy as np

PAD_FILL = 0.98  # the object sphere's diameter as a fraction of the cube edge


class ObjectFrame:
    def __init__(self, centre, R, scale):
        self.centre = np.asarray(centre, dtype=np.float64).reshape(3)
        self.R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        self.scale = float(scale)

    @classmethod
    def from_sphere(cls, centre, radius, up, forward):
        """Cube around the sphere (centre, radius); z = up, y = -forward (horizontal), x = y x z."""
        z = _unit(up)
        y = -np.asarray(forward, dtype=np.float64)
        y = _unit(y - (y @ z) * z)
        x = np.cross(y, z)
        return cls(centre, np.stack([x, y, z], 1), 2.0 * radius / PAD_FILL)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["centre"], d["R"], d["scale"])

    def to_dict(self):
        return {"centre": self.centre.tolist(), "R": self.R.tolist(), "scale": self.scale}

    def to_obj(self, x):
        return (np.asarray(x, dtype=np.float64) - self.centre) @ self.R / self.scale

    def to_world(self, p):
        return self.centre + self.scale * np.asarray(p, dtype=np.float64) @ self.R.T


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def voxel_centres(res):
    """(res^3, 3) object-cube centres in C order of (i, j, k)."""
    c = (np.arange(res) + 0.5) / res - 0.5
    return np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)


def voxel_index(p, res):
    """(N, 3) object-cube points -> (N, 3) int indices and (N,) inside-the-cube flags."""
    idx = np.floor((np.asarray(p) + 0.5) * res).astype(np.int64)
    inside = np.all((idx >= 0) & (idx < res), axis=1)
    return np.clip(idx, 0, res - 1), inside


def lookup(grid, p, outside=False):
    """grid[voxel of p] for (N, 3) object-cube points, `outside` beyond the cube."""
    idx, inside = voxel_index(p, grid.shape[0])
    out = grid[idx[:, 0], idx[:, 1], idx[:, 2]]
    return np.where(inside, out, outside)


def splat(p, res, weights=None):
    """(N, 3) object-cube points -> res^3 counts (or weight sums) of the points per voxel (outside dropped)."""
    idx, inside = voxel_index(p, res)
    flat = np.ravel_multi_index(idx[inside].T, (res,) * 3)
    w = None if weights is None else np.asarray(weights)[inside]
    return np.bincount(flat, weights=w, minlength=res ** 3).reshape((res,) * 3)


def dilate(grid, r=1):
    """Binary dilation by r voxels (26-neighbourhood)."""
    from scipy.ndimage import binary_dilation
    return binary_dilation(grid, structure=np.ones((3, 3, 3), bool), iterations=r) if r > 0 else grid.copy()


def rot_z(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def mat_to_quat(R):
    """3x3 rotation -> (w, x, y, z)."""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def quat_mul(a, b):
    """Hamilton product, (w, x, y, z); a (4,) or (N, 4), b (N, 4)."""
    a, b = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(b, np.float64))
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_to_mat(q):
    """(N, 4) (w, x, y, z) -> (N, 3, 3)."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def load_grids(path):
    """grids.npz -> dict of bool res^3 arrays (known, free, other, outside) + 'unknown' = none of them."""
    with np.load(path) as d:
        g = {k: d[k].astype(bool) for k in ("known", "free", "other")}
        g["outside"] = d["outside"].astype(bool) if "outside" in d.files else np.zeros_like(g["known"])
    g["unknown"] = ~(g["known"] | g["free"] | g["other"] | g["outside"])
    return g


def fit_similarity_yaw(src, dst, yaws=range(0, 360, 15), iters=30, trim=0.9, trim_dst=0.3, height_q=(2.0, 98.0)):
    """Register a partial cloud onto a complete one, both upright (z = up): x_dst ~ s * Rz @ x_src + t.

    The scale is fixed from the vertical extents (height_q percentiles of z): a rotation about z does not change them,
    and a partial view of an upright object usually still spans its height. Letting ICP fit the scale fails: the
    partial cloud shrinks onto a dense part of the complete one (kitchen: s ~ 0.6 instead of ~1.4, and a different
    yaw for every input). Yaw and translation come from trimmed ICP (each src point to its nearest dst point, the
    worst 1 - trim dropped), started from every yaw in `yaws`. The start with the lowest symmetric trimmed Chamfer
    distance wins: src -> dst (trim) plus dst -> src (trim_dst, lower because the generator also fills the parts
    that src never saw; 0.7 let a dense unseen cluster flip the yaw by 180 deg in tests). Returns (s, R (3, 3), t (3,), err = that symmetric distance). Used to place a pose-free
    generator output (TRELLIS from views only) on the observed object for the comparison renders.
    """
    from scipy.spatial import cKDTree
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    tree, q = cKDTree(dst), list(height_q)
    zs, zd = np.percentile(src[:, 2], q), np.percentile(dst[:, 2], q)
    s = float((zd[1] - zd[0]) / max(zs[1] - zs[0], 1e-12))

    def trimmed_mean(d, frac):
        return float(np.sort(d)[: max(1, int(frac * len(d)))].mean())

    best = None
    for yaw in yaws:
        R = rot_z(yaw)
        t = np.median(dst, 0) - s * R @ np.median(src, 0)
        t[2] = zd[0] - s * zs[0]
        for _ in range(iters):
            d, idx = tree.query(src @ (s * R).T + t)
            keep = d <= np.quantile(d, trim)
            x, y = src[keep], dst[idx[keep]]
            xc, yc = s * (x - x.mean(0)), y - y.mean(0)
            a = np.arctan2((xc[:, 0] * yc[:, 1] - xc[:, 1] * yc[:, 0]).sum(), (xc[:, :2] * yc[:, :2]).sum())
            R = rot_z(np.rad2deg(a))
            t = y.mean(0) - s * R @ x.mean(0)
        moved = src @ (s * R).T + t
        err = trimmed_mean(tree.query(moved)[0], trim) + trimmed_mean(cKDTree(moved).query(dst)[0], trim_dst)
        if best is None or err < best[3]:
            best = (s, R, t, err)
    return best


def register_gen_to_observed(g, frame, obs_xyz, n_dst=20000, n_src=5000, seed=0):
    """Views-only TRELLIS knows no pose or scale: fit x_gen ~ s Rz x_obs + t (object frame, frame.fit_similarity_yaw)
    from the observed label-k Gaussians onto the generated ones (opacity >= 0.1), then move the generated Gaussians
    by the inverse (positions, rotations, scales)."""
    rng = np.random.default_rng(seed)
    p_gen = frame.to_obj(g["xyz"])
    dst = p_gen[g["opacity"] >= 0.1]
    dst = dst[rng.choice(len(dst), min(n_dst, len(dst)), replace=False)]
    src = frame.to_obj(obs_xyz)
    src = src[rng.choice(len(src), min(n_src, len(src)), replace=False)]
    s, R, t, err = fit_similarity_yaw(src, dst)
    out = dict(g)
    out["xyz"] = frame.to_world((p_gen - t) @ R / s).astype(np.float32)  # R^T (p - t) / s, row form
    M = frame.R @ R.T @ frame.R.T  # the same rotation in world axes
    out["rotation"] = quat_mul(mat_to_quat(M), g["rotation"]).astype(np.float32)
    out["scale"] = (g["scale"] / s).astype(np.float32)
    return out, {"scale": s, "yaw": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), "err": err}


def estimate_up(c2ws, scene_xyz=None, centre=None, radius=None, min_spread=0.1, iters=2000, seed=0):
    """Gravity up from OpenCV c2w cameras (x right, y down), robust to the cameras' pitch.

    Photos have ~zero roll, so every camera's right axis is horizontal: up = the direction most orthogonal to all of
    them (smallest eigenvector of mean x x^T), signed like the mean camera up (-y). That needs right axes that turn
    (a 360 capture: second eigenvalue >= min_spread). A forward-facing capture's right axes are nearly parallel and
    leave the pitch free: then up = the normal of the largest plane (RANSAC) in scene_xyz within 3 radius of centre
    (the ground / table the object stands on) among normals orthogonal to the mean right axis (<= 15 deg off) and
    within 70 deg of the mean camera up. Fallback: the mean camera up made orthogonal to the mean right axis.
    The mean camera up (the old estimate) is tilted by the cameras' mean pitch on forward-facing captures.
    Returns (up (3,), source str).
    """
    c2ws = np.asarray(c2ws, np.float64)
    x = c2ws[:, :3, 0] / np.linalg.norm(c2ws[:, :3, 0], axis=1, keepdims=True)
    cam_up = _unit(-c2ws[:, :3, 1].mean(0))
    w, v = np.linalg.eigh(x.T @ x / len(x))
    if w[1] >= min_spread:
        up = v[:, 0]
        return (up if up @ cam_up >= 0 else -up), "camera_right_axes"
    x_mean = _unit(x.mean(0))
    fallback = _unit(cam_up - (cam_up @ x_mean) * x_mean)
    if scene_xyz is None or centre is None or radius is None:
        return fallback, "camera_up_no_roll"
    p = np.asarray(scene_xyz, np.float64)
    p = p[np.linalg.norm(p - np.asarray(centre), axis=1) <= 3 * radius]
    if len(p) < 100:
        return fallback, "camera_up_no_roll"
    rng = np.random.default_rng(seed)
    tol = 0.05 * radius
    best, best_count = None, int(0.2 * len(p))  # a plane must hold >= 20% of the nearby points
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n = _unit(n)
        n = n if n @ cam_up >= 0 else -n
        if abs(n @ x_mean) > np.sin(np.deg2rad(15)) or n @ cam_up < np.cos(np.deg2rad(70)):
            continue
        count = int((np.abs((p - a) @ n) <= tol).sum())
        if count > best_count:
            best, best_count = (n, a), count
    if best is None:
        return fallback, "camera_up_no_roll"
    n, a = best
    inl = p[np.abs((p - a) @ n) <= tol]  # least-squares refit on the best plane's inliers
    _, _, vt = np.linalg.svd(inl - inl.mean(0), full_matrices=False)
    return _unit(vt[-1] if vt[-1] @ n >= 0 else -vt[-1]), "ground_plane"
