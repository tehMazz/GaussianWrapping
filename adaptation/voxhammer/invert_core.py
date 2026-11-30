"""Pure helpers of the "2b-invert" completion arm (invert_complete.py). numpy (+ torch only where a tensor is passed
in); no trellis / voxhammer import, so every function here is CPU-testable in seconds
(adaptation/tests/test_invert_complete.py).

Conventions:
  TRELLIS 64^3 grid in N: voxel (i, j, k) centred at (idx + 0.5) / 64 - 0.5 (scene_object.preset_grid64);
  our 128^3 object cube grids: the same rule with res 128 (gaussian_wrapping/completion/frame.py);
  flow schedule: t_seq = rescale_t * s / (1 + (rescale_t - 1) * s), s = linspace(1, 0, steps + 1)
  (trellis/pipelines/samplers/flow_euler.py:108-110), x_t = (1 - t) x0 + (sigma_min + (1 - sigma_min) t) eps.
"""
import numpy as np

RES = 64
SIGMA_MIN = 1e-5
H = 1 / 128  # half a TRELLIS voxel: the 27 sub-samples are centre + {-H, 0, H}^3


# ------------------------------------------------------------------------------------------------ schedule
def schedule(steps=25, rescale_t=3.0):
    """(steps + 1,) decreasing t grid from 1 to 0, exactly FlowEulerSampler.sample's t_seq."""
    t = np.linspace(1, 0, steps + 1)
    return rescale_t * t / (1 + (rescale_t - 1) * t)


def snap_up(t0, steps=25, rescale_t=3.0):
    """requested strength t0 in (0, 1] -> (i0, t_eff): the smallest grid t >= t0 and its index (denoising runs the
    steps i0 .. steps-1). VoxHammer's skip_step = i is the same start as t0 = t_seq[i]."""
    t0 = float(t0)
    if not (0.0 < t0 <= 1.0):
        raise ValueError(f"t0 = {t0}: must be in (0, 1]")
    ts = schedule(steps, rescale_t)
    i0 = int(np.flatnonzero(ts >= t0 - 1e-12).max())
    return i0, float(ts[i0])


def n_cfg_steps(i0, params):
    """number of the steps i0 .. steps-1 whose t lies in the CFG interval (GuidanceIntervalSamplerMixin rule)."""
    ts = schedule(params["steps"], params["rescale_t"])[i0:-1]
    lo, hi = params["cfg_interval"]
    return int(((ts >= lo) & (ts <= hi)).sum())


def noise_to(x0, eps, t, sigma_min=SIGMA_MIN):
    """SDEdit start: the flow's forward marginal at t, (1 - t) x0 + (sigma_min + (1 - sigma_min) t) eps.
    Works on numpy arrays, torch tensors and TRELLIS SparseTensors (arithmetic only)."""
    return (1 - t) * x0 + (sigma_min + (1 - sigma_min) * t) * eps


def _sample_once(sampler, model, x, t, t_next, cond, params, cfg=None):
    return sampler.sample_once(model, x, t, t_next, cond["cond"], neg_cond=cond["neg_cond"],
                               cfg_strength=params["cfg_strength"] if cfg is None else cfg,
                               cfg_interval=params["cfg_interval"]).pred_x_prev


def denoise_from(sampler, model, x, i0, cond, params, anchor=None):
    """FlowEulerSampler.sample (flow_euler.py:80-119) started at grid index i0 instead of 0: Euler steps
    t_seq[i] -> t_seq[i + 1] for i = i0 .. steps-1 through sampler.sample_once (so a multi-image injection of
    sampler._inference_model applies, and the guidance-interval CFG with the pipeline's params). i0 = 0 is exactly
    the stock sampling. anchor(x, t) -> x, if given, is applied before every step (strength map)."""
    ts = schedule(params["steps"], params["rescale_t"])
    for i in range(int(i0), len(ts) - 1):
        if anchor is not None:
            x = anchor(x, float(ts[i]))
        x = _sample_once(sampler, model, x, ts[i], ts[i + 1], cond, params)
    return x


def invert_ss(sampler, model, x0, cond, params, cfg=0.0):
    """--ss_noise ode (ablation): reverse Euler from t = 0 to t = 1 on the same grid, x_{t'} = x_t + (t' - t) v(x_t, t)
    (sample_once with t_prev > t is exactly that). -> list traj with traj[i] = x at t_seq[i] (traj[steps] = x0)."""
    ts = schedule(params["steps"], params["rescale_t"])
    n = len(ts) - 1
    traj = [None] * (n + 1)
    traj[n] = x0
    x = x0
    for i in range(n, 0, -1):
        x = _sample_once(sampler, model, x, ts[i], ts[i - 1], cond, params, cfg=cfg)
        traj[i - 1] = x
    return traj


def strength_anchor(cell_mask, x0, eps, t_eff, sigma_min=SIGMA_MIN):
    """--strength_map: stage 1 starts at t = 1; while t >= t_eff, the latent cells in cell_mask (float, broadcastable,
    1 = cell holds a source voxel) are reset to noise_to(x0, eps, t), so they start at strength t_eff with the same
    eps as plain SDEdit, and the other cells get full strength. Below t_eff every cell is free."""
    def anchor(x, t):
        if t >= t_eff - 1e-12:
            return x * (1 - cell_mask) + noise_to(x0, eps, t, sigma_min) * cell_mask
        return x
    return anchor


def sparse_strength_anchor(row_mask, x0, eps, t_eff, sigma_min=SIGMA_MIN):
    """--slat_start strength_map: the structured-latent version of strength_anchor on a SparseTensor's rows. Stage 2
    starts every voxel at t = 1 (x = eps); while t >= t_eff the rows in row_mask ((n, 1) float, 1 = source voxel) are
    reset to noise_to(x0, eps, t), so source voxels start at strength t_eff (their own latent as context) and new
    voxels get full strength with the right noise variance. x0, eps: (n, C) tensors in the row order of x.feats
    (the samplers keep it: every update is feats-wise arithmetic). Works on anything with .feats / .replace(feats)."""
    def anchor(x, t):
        if t >= t_eff - 1e-12:
            f = x.feats
            return x.replace(f * (1 - row_mask) + noise_to(x0, eps, t, sigma_min) * row_mask)
        return x
    return anchor


# --------------------------------------------------------------------------------------------------- grids
def grid_centres(g):
    return (np.argwhere(g) + 0.5) / g.shape[0] - 0.5


def all_centres(res=RES):
    c = (np.arange(res) + 0.5) / res - 0.5
    return np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)


def grid_keys(p, res=RES):
    return np.floor((np.asarray(p, np.float64) + 0.5) * res).astype(np.int64)


def keys_to_grid(keys, res=RES):
    g = np.zeros((res,) * 3, bool)
    k = np.asarray(keys, np.int64).reshape(-1, 3)
    k = k[np.all((k >= 0) & (k < res), 1)]
    g[k[:, 0], k[:, 1], k[:, 2]] = True
    return g


def lookup(grid, p, outside=False):
    """grid[voxel of p] for object-cube points p (frame.lookup semantics: `outside` beyond the cube)."""
    res = grid.shape[0]
    idx = np.floor((np.asarray(p, np.float64) + 0.5) * res).astype(np.int64)
    inside = np.all((idx >= 0) & (idx < res), axis=1)
    idx = np.clip(idx, 0, res - 1)
    return np.where(inside, grid[idx[:, 0], idx[:, 1], idx[:, 2]], outside)


def sub_offsets(h=H):
    """(27, 3) sub-sample offsets in C order of {-h, 0, h}^3; index 13 is the centre (= complete_object.sub_offsets for
    h = H). h = H puts them on the voxel's faces / edges / corners (shared with the neighbours); h = H / 2 keeps them
    strictly inside the voxel (--src_rule interior)."""
    d = np.linspace(-h, h, 3)
    return np.stack(np.meshgrid(d, d, d, indexing="ij"), -1).reshape(-1, 3)


def known_to_n64(known, to_obj, to_n, h=H):
    """our 128^3 `known` grid (object cube) -> TRELLIS 64^3 source voxels in N.
    pull: a TRELLIS voxel is on when any of its 27 sub-samples (centre + {-h, 0, h}^3; h = H = half a TRELLIS voxel puts
    them on the shared faces, so one known sheet turns on the TRELLIS voxels on both sides; h = H / 2 samples strictly
    inside) falls in a known voxel (to_obj: N -> object cube); push: the TRELLIS voxel of every known voxel centre
    (to_n: object cube -> N) is on, a safety net when a TRELLIS voxel is smaller than ours. -> (src, pull, push)."""
    known = np.asarray(known, bool)
    cen = all_centres(RES)
    hit = np.zeros(len(cen), bool)
    for d in sub_offsets(h):
        hit |= lookup(known, to_obj(cen + d))
    pull = hit.reshape((RES,) * 3)
    kc = all_centres(known.shape[0])[known.reshape(-1)]
    push = keys_to_grid(grid_keys(to_n(kc))) if len(kc) else np.zeros((RES,) * 3, bool)
    return pull | push, pull, push


def dilate(g, r=1):
    from scipy.ndimage import binary_dilation
    return binary_dilation(g, structure=np.ones((3, 3, 3), bool), iterations=r) if r > 0 else g.copy()


def close(g, r=1):
    from scipy.ndimage import binary_closing
    if r <= 0:
        return g.copy()
    pad = np.pad(g, r)  # closing near the border must not erode it
    out = binary_closing(pad, structure=np.ones((3, 3, 3), bool), iterations=r)
    return out[(slice(r, -r),) * 3] | g


def attached(occ, src, reach=1):
    """keep the 26-connected components of occ that touch dilate(src, reach) (floaters dropped; same rule as
    trellis_complete.attached). -> (kept, n_dropped_voxels, n_components_dropped)."""
    from scipy.ndimage import label
    occ = np.asarray(occ, bool)
    lab, n = label(occ, structure=np.ones((3, 3, 3), int))
    if n == 0:
        return occ.copy(), 0, 0
    touch = np.unique(lab[dilate(np.asarray(src, bool), reach) & occ])
    touch = touch[touch > 0]
    kept = np.isin(lab, touch)
    return kept, int((occ & ~kept).sum()), int(n - len(touch))


def cells16(g):
    """64^3 -> 16^3: does the 4^3 cell (one sparse-structure latent cell) hold a True voxel."""
    return np.asarray(g, bool).reshape(16, 4, 16, 4, 16, 4).any(axis=(1, 3, 5))


def iou(a, b):
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else 1.0


def recall_tol(target, occ, r=1):
    """share of target's voxels within r voxels of occ: |target & dilate(occ, r)| / |target| (1 if target is empty).
    A one-voxel offset between two independently built shells does not count as a miss."""
    n = int(np.asarray(target, bool).sum())
    return float((np.asarray(target, bool) & dilate(np.asarray(occ, bool), r)).sum() / n) if n else 1.0


def enclosed(g, r=1):
    """closedness without any GW guess: voxels that a flood fill from the cube boundary through ~dilate(g, r) cannot
    reach, minus dilate(g, r) itself (the cavity the shell closes). About 0 for an open relief or a shell with holes
    wider than 2 r voxels. -> int."""
    from scipy.ndimage import label
    shell = dilate(np.asarray(g, bool), r)
    lab, _ = label(np.pad(~shell, 1, constant_values=True))  # 6-connected; the pad joins the whole boundary
    reached = (lab == lab[0, 0, 0])[(slice(1, -1),) * 3]
    return int((~reached & ~shell).sum())


# ------------------------------------------------------------------------------------------ yaw (exact 90 deg)
def rot90_z_coords(c, k):
    """(m, 3) int voxel indices rotated by k quarter turns about z through the grid centre: (i, j) -> (63 - j, i) per
    turn, the same as rotating the voxel centres by Rz(90 deg * k) (exact on the grid)."""
    c = np.asarray(c, np.int64).copy()
    for _ in range(int(k) % 4):
        c = np.stack([RES - 1 - c[:, 1], c[:, 0], c[:, 2]], 1)
    return c


def rot90_z_grid(g, k):
    return np.rot90(np.asarray(g), int(k) % 4, axes=(0, 1)).copy()


def rot90_z_matrix(k):
    """Rz(90 deg * k), exact integers."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][int(k) % 4]
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def yaw_ious(occ, src):
    """IoU of occ with src rotated by k quarter turns, k = 0..3 (exact overlap: only a diagnostic at t0 = 1)."""
    return [iou(occ, rot90_z_grid(src, k)) for k in range(4)]


def yaw_tolerant(occ, src, r=1):
    """for k = 0..3: tolerant recall |rot_k(src) & dilate(occ, r)| / |src| and precision |occ & dilate(rot_k(src), r)|
    / |occ| (a diagnostic: for t0 < 1 occ is anchored to the source, so k = 0 wins by construction)."""
    out = []
    for k in range(4):
        s = rot90_z_grid(src, k)
        n_occ = int(np.asarray(occ, bool).sum())
        out.append({"recall": round(recall_tol(s, occ, r), 4),
                    "precision": round(float((occ & dilate(s, r)).sum() / n_occ) if n_occ else 1.0, 4)})
    return out


# --------------------------------------------------------------------------------------- structured latent
def voxel_key(c):
    c = np.asarray(c, np.int64)
    return (c[:, 0] * RES + c[:, 1]) * RES + c[:, 2]


def slat_x0(coords, src_coords, src_feats, mode="zero", seed=0):
    """clean (normalised) structured latent for the decoded occupancy: voxels that are source voxels take their
    encoded latent (join on the voxel key, any order), new voxels get `mode`: zero (x0 = 0, the latent mean),
    randn (seeded N(0, 1): the right variance), nn (latent of the nearest source voxel).
    -> (x0 (m, C) float32, is_src (m,) bool)."""
    coords, src_coords = np.asarray(coords, np.int64), np.asarray(src_coords, np.int64)
    src_feats = np.asarray(src_feats, np.float32)
    C = src_feats.shape[1]
    ks, kc = voxel_key(src_coords), voxel_key(coords)
    order = np.argsort(ks)
    pos = np.searchsorted(ks[order], kc)
    pos = np.clip(pos, 0, max(len(ks) - 1, 0))
    is_src = (ks[order][pos] == kc) if len(ks) else np.zeros(len(kc), bool)
    x0 = np.zeros((len(kc), C), np.float32)
    x0[is_src] = src_feats[order[pos[is_src]]]
    new = ~is_src
    if new.any():
        if mode == "randn":
            x0[new] = np.random.default_rng(seed).standard_normal((int(new.sum()), C)).astype(np.float32)
        elif mode == "nn":
            from scipy.spatial import cKDTree
            _, j = cKDTree(src_coords.astype(np.float64)).query(coords[new].astype(np.float64))
            x0[new] = src_feats[j]
        elif mode != "zero":
            raise ValueError(f"new_init {mode}: zero, randn or nn")
    return x0, is_src


class CoordNoise:
    """eps for the structured latent indexed by voxel coordinate: one dense (64^3, C) N(0, 1) table per seed, so a voxel
    gets the same noise in every t0 run of the sweep (and in two coord sets)."""

    def __init__(self, seed, C=8):
        self.table = np.random.default_rng(seed).standard_normal((RES ** 3, C), dtype=np.float32)

    def __call__(self, coords):
        return self.table[voxel_key(coords)]


def coord_noise(seed, coords, C=8):
    return CoordNoise(seed, C)(coords)


def ss_noise(seed, shape):
    """eps of the sparse-structure latent: seeded on the CPU (same on every machine)."""
    return np.random.default_rng(seed).standard_normal(tuple(shape), dtype=np.float32)


# ----------------------------------------------------------------------------------------------- naming
def tag(t0, seed=0, variant=""):
    """output folder of one sample: t<100 t0, 3 digits>, plus _s<seed> for seeds other than 0, plus _<variant> when a
    variant name is given (t070, t070_s1, t070_sm, t070_s1_sm)."""
    s = f"t{int(float(t0) * 100 + 0.5):03d}"  # = the awk rule of slurm/gw_complete_invert.sh
    s = s if int(seed) == 0 else f"{s}_s{int(seed)}"
    return f"{s}_{variant}" if variant else s
