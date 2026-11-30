"""gen7 study, MV-SAM3D arm (multi-view SAM 3D Objects with DA3 pointmaps; code, env and weights = a colleague's
read-only clone, see slurm/gw_g7_mvsam.sh): complete an object from its prep dir.

    python gaussian_wrapping/completion/mvsam3d_complete.py prepare --prep <prep> --kind p1|p2|p3 --out <run dir>   (CPU)
    python gaussian_wrapping/completion/mvsam3d_complete.py run --prep <prep> --out <.../complete_gen7/NAME/kK> \
        --runs mvsam_p1 mvsam_p2 mvsam_p3 [mvsam_p3i]            (GPU; MV-SAM3D env, cwd = the MV-SAM3D repo)
    python gaussian_wrapping/completion/mvsam3d_complete.py export --run <run dir> --prep <prep>                   (CPU)
    python gaussian_wrapping/completion/mvsam3d_complete.py compare --run <run dir> --prep <prep>   (CPU, after register.py)
    python gaussian_wrapping/completion/mvsam3d_complete.py summary --out <.../complete_gen7/NAME/kK> [...]   (one line per run)

Runs (<out>/<run>/; the models are loaded once for all the runs of an object):
  mvsam_p1   images = the GT photos, masks = the object's visible mask (vis_<i>.png); pointmaps = DA3 on the photos,
             conditioned on our cameras (MV-SAM3D's leonardo/gen_object.py, unchanged)
  mvsam_p2   images = our GW render of the object alone on white (render_<i>.png; rgba_<i>.png until it exists),
             masks = its alpha; pointmaps = DA3 on those renders
  mvsam_p3   p2's images and masks; pointmaps = OUR geometry, no DA3 call: the GW depth of the object alone
             (rdepth_<i>.npy; fallback depth_<i>.npy where the object is visible), NaN where there is no surface
             (SAM 3D's pointmap embedder has an invalid-point token: embedder/pointmap.py embed_pointmap_windows)
  mvsam_p3s  p3 with the scene around the object in the pointmaps: our full-scene GW depth (depth_<i>.npy) outside
             the mask, the object's own depth inside it. SAM 3D normalises a pointmap by the median over ALL its
             valid pixels of the largest offset from the object's median point (ObjectCentricSSI, use_scene_scale):
             cut to the object (p3) that scale is the object's own size, with the scene it is the scene's.
  mvsam_p3i  p3 + "inversion" in SAM 3D's shape stage: our known voxels are put in the canonical cube of a base run
             (default mvsam_p3, registered by completion/register.py), encoded with SAM 3D's sparse-structure
             ENCODER (checkpoints/hf/ss_encoder.ckpt), and the 16^3 latent cells that hold a known voxel are held on
             the line noise -> that latent until t = --inv_t (0.5) while every other cell is denoised from pure noise
             over the full schedule; after --inv_t all cells are free (the model can repair the seam).
  mvsam_p3is the literal SDEdit start: stage 1 begins at the step nearest --inv_t, known cells = the latent noised to
             that t, every other cell (and the pose tokens) = pure noise.
  mvsam_p3ie p3i that also holds the latent cells lying entirely in proven-empty space (grids free / other / outside)
             on the "nothing here" latent (= --inv_pin_empty for one run).

A run name may end in _<tag>; the prefix mvsam2_ is accepted too (for when another writer already owns mvsam_<kind>:
a run dir that holds files this adapter and the shared chain do not write is refused, never cleaned).

Unit dir <run>/inputs/ (gen_object.py's layout, the exact inputs):
  rgbs/00000.png ..       RGB
  segmentations/00000.png L uint8, strictly 0 / 1 (1 = the object)
  poses.json              {"cameras": [{"frame": j, "view": j, "c2w": 4x4 OpenCV cam->world, "K": 3x3 pixels}]}, in the
                          NORMALISED frame x_n = scale * (x_world - centre): centre = the mean camera position,
                          scale = 1 / median camera-to-object-centre distance (no rotation; prepare.json "norm")
  prepare.json            {"mvsam3d_pose_opt": false, kind, norm, views, sources}
  pointmaps.npz (p3)      da3_output.npz's layout: depth (N, h, w), pointmaps (N, h, w, 3), pointmaps_sam3d
                          (N, 3, h, w), extrinsics (N, 4, 4) = inv(c2w_j) @ c2w_0 (view 0's camera frame -> camera j,
                          what gen_object.py gives DA3), intrinsics (N, 3, 3), image_files. As in MV-SAM3D every
                          pointmap is in ITS OWN camera's OpenCV frame (x right, y down, z forward;
                          scripts/run_da3.py depth_to_pointmap), normalised units; view 0's frame enters only through
                          the predicted object pose (decoded with view 0's pointmap scale / shift). The depth is
                          sampled (nearest, no mixing across depth edges) to DA3's working size (longest side 504).
  da3_depth.npz (p1, p2)  DA3's depth / intrinsics / extrinsics, kept for reference
  known_canon.npz (p3i)   occ (64^3 bool, canonical cube), cells (16^3 bool), cube_from_canon (4x4), base run

Outputs in <run>/: result.ply (canonical cube, MV-SAM3D's output), params.npz (the object pose in view 0's PyTorch3D
camera, normalised units), gen_gs_own.npz (WORLD frame: MV-SAM3D's own placement through view 0's c2w),
gen_gs_raw.npz (completion/gen_io.py RAW file, no `up`), mvsam.json. MV-SAM3D's own pose is often off, so the placed
output is never trusted: register.py --mode free places it. gen_gs_raw.npz holds that placement expressed in the prep
object cube (frame.ObjectFrame.to_obj of gen_gs_own.npz; --raw_frame world keeps world axes): register.py's
candidates are cube rotations + a yaw about the cube's up, so only in cube axes is "MV-SAM3D's pose was right" one of
them (identity). For p3i the raw file is placed with the transform the known voxels were encoded with instead.
`compare` adds to mvsam.json how far register.py's solution is from MV-SAM3D's own placement.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_io  # noqa: E402
from frame import ObjectFrame, load_grids, lookup, mat_to_quat, quat_mul, quat_to_mat, voxel_centres  # noqa: E402

MVS_ROOT = os.environ.get("MVSAM3D_ROOT", "/leonardo_work/IscrC_GH-3DGS/gabri/repos/MV-SAM3D")
DA3_MODEL = "depth-anything/DA3NESTED-GIANT-LARGE"  # scripts/run_da3.py's default
PROCESS_RES = 504  # run_da3.py's default; also the longest side of our pointmaps
P3D_TO_CV = np.diag([-1.0, -1.0, 1.0])  # PyTorch3D camera (x left, y up, z forward) <-> OpenCV
KINDS = {"p1": {"image": "photo", "pointmaps": "da3"},
         "p2": {"image": "render", "pointmaps": "da3"},
         "p3": {"image": "render", "pointmaps": "gw"},          # our depth of the object alone, NaN elsewhere
         "p3s": {"image": "render", "pointmaps": "gw_scene"}}   # + our full-scene depth around the object
INV_MODES = {"i": "blend", "is": "sdedit", "ie": "blend_empty"}
# what this adapter and the shared chain (slurm/gw_g7_merge.sh) write in a run dir; anything else is another writer's
OUR_ENTRIES = {"inputs", "work", "result.ply", "params.npz", "inference.log", "gen_gs_own.npz", "gen_gs_raw.npz",
               "gen_gs.npz", "mvsam.json", "failed.json", "register.json", "register_preview.jpg", "select", "model",
               "renders_labels"}
CANON_RES, LATENT_RES = 64, 16
GEN_KEYS = gen_io.RAW_KEYS


def parse_run(name):
    """'mvsam_p3', 'mvsam_p3s', 'mvsam_p3i', 'mvsam2_p3is_tag' -> (kind, inversion mode or None). The prefix is mvsam
    or mvsam2 (the fallback name when another writer already uses mvsam_<kind>)."""
    m = re.fullmatch(r"mvsam2?_(p1|p2|p3s|p3)(is|ie|i)?(_\w+)?", name)
    if not m:
        raise ValueError(f"run name {name!r}: expected mvsam[2]_<p1|p2|p3|p3s>[i|is|ie][_tag]")
    return m.group(1), INV_MODES.get(m.group(2))


def foreign_entries(run_dir):
    """entries of a run dir that this adapter and the shared chain do not write (another writer's run: its files are
    never touched, the run is refused)."""
    if not os.path.isdir(run_dir):
        return []
    bad = sorted(set(os.listdir(run_dir)) - OUR_ENTRIES)
    unit = os.path.join(run_dir, "inputs")
    if os.path.isdir(unit) and os.listdir(unit) and not os.path.exists(os.path.join(unit, "prepare.json")):
        bad.append("inputs/ (no prepare.json of ours)")
    return bad


# ---------------------------------------------------------------- geometry (numpy only; tests/test_completion_mvsam3d.py)

class Norm:
    """x_n = scale * (x_world - centre): no rotation, the mean camera position at the origin, the median
    camera-to-object-centre distance at 1."""

    def __init__(self, centre, scale):
        self.centre = np.asarray(centre, np.float64).reshape(3)
        self.scale = float(scale)

    @classmethod
    def from_cams(cls, c2w, obj_centre):
        pos = np.asarray(c2w, np.float64)[:, :3, 3]
        return cls(pos.mean(0), 1.0 / np.median(np.linalg.norm(pos - np.asarray(obj_centre, np.float64), axis=1)))

    def apply(self, x):
        return self.scale * (np.asarray(x, np.float64) - self.centre)

    def invert(self, x):
        return np.asarray(x, np.float64) / self.scale + self.centre

    def cams(self, c2w):
        out = np.array(c2w, np.float64)
        out[..., :3, 3] = self.apply(out[..., :3, 3])
        return out

    def world_from_norm(self):
        return sim_matrix(1.0 / self.scale, np.eye(3), self.centre)

    def to_dict(self):
        return {"centre": self.centre.tolist(), "scale": self.scale, "formula": "x_n = scale * (x_world - centre)"}


def sim_matrix(s, R, t):
    """4x4 of x -> s R x + t."""
    T = np.eye(4)
    T[:3, :3] = float(s) * np.asarray(R, np.float64)
    T[:3, 3] = np.asarray(t, np.float64).reshape(3)
    return T


def sim_parts(T):
    """4x4 similarity -> (s, R, t)."""
    A = np.asarray(T, np.float64)[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    return s, A / s, np.asarray(T, np.float64)[:3, 3].copy()


def apply_sim(g, T):
    """Gaussians (xyz, scale activated, rotation wxyz, opacity, f_dc) moved by the 4x4 similarity T."""
    s, R, t = sim_parts(T)
    q = np.asarray(g["rotation"], np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return {"xyz": np.asarray(g["xyz"], np.float64) @ (s * R).T + t, "scale": np.asarray(g["scale"], np.float64) * s,
            "rotation": quat_mul(mat_to_quat(R), q), "opacity": np.asarray(g["opacity"], np.float64).reshape(-1),
            "f_dc": np.asarray(g["f_dc"], np.float64)}


def depth_to_pointmap(depth, K, valid=None, cols=None, rows=None):
    """z-depth (h, w) -> (h, w, 3) points in the camera's OpenCV frame, NaN where invalid. cols / rows: the source
    pixel of every sample (default the pixel itself); a pixel's ray goes through its centre (u + 0.5, v + 0.5), the
    convention of our K (principal point W / 2)."""
    depth = np.asarray(depth, np.float64)
    h, w = depth.shape
    u = (np.arange(w) if cols is None else np.asarray(cols)) + 0.5
    v = (np.arange(h) if rows is None else np.asarray(rows)) + 0.5
    x = (u[None, :] - K[0, 2]) / K[0, 0] * depth
    y = (v[:, None] - K[1, 2]) / K[1, 1] * depth
    pm = np.stack([x, y, depth], -1)
    if valid is not None:
        pm[~np.asarray(valid, bool)] = np.nan
    return pm


def resample_pointmap(depth, valid, K, long_side=PROCESS_RES):
    """Depth (H, W) with a validity mask -> pointmap (h, w, 3) (NaN invalid), depth (h, w) (NaN invalid) and the
    scaled K, longest side `long_side` (0 or >= the image: no resampling). Nearest sampling: every output pixel takes
    the source pixel under its centre and that pixel's exact ray, so nothing is averaged across depth edges."""
    H, W = depth.shape
    f = 1.0 if not long_side or long_side >= max(H, W) else long_side / max(H, W)
    h, w = max(1, round(H * f)), max(1, round(W * f))
    cols = np.minimum(((np.arange(w) + 0.5) * W / w).astype(np.int64), W - 1)
    rows = np.minimum(((np.arange(h) + 0.5) * H / h).astype(np.int64), H - 1)
    d, ok = depth[np.ix_(rows, cols)].astype(np.float64), np.asarray(valid, bool)[np.ix_(rows, cols)]
    pm = depth_to_pointmap(d, K, ok, cols, rows)
    Kl = np.diag([w / W, h / H, 1.0]) @ np.asarray(K, np.float64)
    return pm, np.where(ok, d, np.nan), Kl


def relative_w2c(c2w):
    """(N, 4, 4) inv(c2w_j) @ c2w_0: view 0's camera frame -> camera j (gen_object.py's DA3 extrinsics)."""
    c2w = np.asarray(c2w, np.float64)
    return np.linalg.inv(c2w) @ c2w[0]


def own_similarity(scale, rotation_wxyz, translation, c2w0):
    """MV-SAM3D's object pose (PyTorch3D Transform3d, row vectors: x_cam = s x R + t, view 0's PyTorch3D camera)
    through view 0's OpenCV c2w -> 4x4 canonical cube -> the frame of c2w0 (gen_object.py world_gaussians)."""
    s = np.asarray(scale, np.float64).reshape(-1)
    if not np.allclose(s, s[0], rtol=1e-4):
        raise ValueError(f"anisotropic object scale {s}")
    R = quat_to_mat(np.asarray(rotation_wxyz, np.float64).reshape(1, 4))[0]
    c2w0 = np.asarray(c2w0, np.float64)
    M = c2w0[:3, :3] @ P3D_TO_CV @ R.T
    t = c2w0[:3, :3] @ P3D_TO_CV @ np.asarray(translation, np.float64).reshape(3) + c2w0[:3, 3]
    return sim_matrix(s[0], M, t)


def cube_from_world(frame):
    """4x4 of frame.to_obj."""
    return sim_matrix(1.0 / frame.scale, frame.R.T, -frame.R.T @ frame.centre / frame.scale)


def in_mask(xyz, c2w, K, mask):
    """fraction of the points projecting into the mask (frame check)."""
    x = (np.asarray(xyz, np.float64) - c2w[:3, 3]) @ c2w[:3, :3]
    z = np.maximum(x[:, 2], 1e-8)
    u = np.floor(x[:, 0] / z * K[0, 0] + K[0, 2]).astype(np.int64)
    v = np.floor(x[:, 1] / z * K[1, 1] + K[1, 2]).astype(np.int64)
    ok = (x[:, 2] > 0) & (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    hit = np.zeros(len(x), bool)
    hit[ok] = mask[v[ok], u[ok]]
    return float(hit.mean())


def umeyama(src, dst):
    """closed-form similarity dst ~ s R src + t (register.py's)."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ S @ Vt
    s = float((D * np.diag(S)).sum() / (xs ** 2).sum(1).mean())
    return s, R, md - s * R @ ms


def similarity_gap(src, dst, radius):
    """How far the placement dst is from src (same points, (N, 3) each): rotation angle (deg), scale ratio dst / src,
    displacement of the points' centroid / radius."""
    s, R, _ = umeyama(np.asarray(src, np.float64), np.asarray(dst, np.float64))
    cos = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return {"rotation_deg": float(np.degrees(np.arccos(cos))), "scale_ratio": float(s),
            "translation_over_radius": float(np.linalg.norm(dst.mean(0) - src.mean(0)) / radius)}


# ---------------------------------------------------------------- inversion helpers (numpy only)

def canon_index(x, res=CANON_RES):
    """(N, 3) canonical-cube points ([-0.5, 0.5]^3, voxel (i, j, k) centred at (idx + 0.5) / res - 0.5, axes
    (x, y, z) = SAM 3D's coords columns 1..3) -> int indices and inside flags."""
    idx = np.floor((np.asarray(x, np.float64) + 0.5) * res).astype(np.int64)
    return idx, np.all((idx >= 0) & (idx < res), axis=1)


def in_voxels(xyz, coords, res=CANON_RES, grow=1):
    """fraction of the canonical points that lie in the voxels `coords` (N, 3 int) grown by `grow` voxels."""
    from scipy.ndimage import binary_dilation
    occ = np.zeros((res,) * 3, bool)
    occ[tuple(np.clip(np.asarray(coords, np.int64), 0, res - 1).T)] = True
    if grow:
        occ = binary_dilation(occ, np.ones((3, 3, 3), bool), iterations=grow)
    idx, inside = canon_index(xyz, res)
    hit = np.zeros(len(idx), bool)
    hit[inside] = occ[tuple(idx[inside].T)]
    return float(hit.mean())


def fit_into_canon(points, margin=0.01, q=0.5):
    """4x4 canonical -> canonical correction that brings `points` inside the cube: identity when they already are,
    else their box is centred and shrunk to the cube minus `margin` per side. The box is robust (the q and 100 - q
    percentiles per axis): a few stray known voxels far from the object must not move it (the pig: 1 voxel in 10^4
    outside the cube shifted everything by 8 voxels with the plain min / max box)."""
    lo, hi = np.percentile(points, q, axis=0), np.percentile(points, 100 - q, axis=0)
    lim = 0.5 - margin
    if (lo >= -lim).all() and (hi <= lim).all():
        return np.eye(4)
    k = min(1.0, 2 * lim / float((hi - lo).max()))
    return sim_matrix(k, np.eye(3), -k * (lo + hi) / 2)


def known_to_canon(known, cube_from_canon, res=CANON_RES, sub=2):
    """Our known voxels (grid^3 bool over the object cube) splatted into the canonical res^3 grid: every known voxel
    as sub^3 points (so a coarser canonical grid gets no holes). -> occ (res^3 bool), fraction of the points inside."""
    grid = known.shape[0]
    idx = np.argwhere(known)
    o = (np.arange(sub) + 0.5) / sub
    off = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
    p = ((idx[:, None, :] + off[None]) / grid - 0.5).reshape(-1, 3)
    T = np.linalg.inv(cube_from_canon)
    ci, inside = canon_index(p @ T[:3, :3].T + T[:3, 3], res)
    occ = np.zeros((res,) * 3, bool)
    occ[tuple(ci[inside].T)] = True
    return occ, float(inside.mean()) if len(inside) else 0.0


def empty_in_canon(grids, cube_from_canon, res=CANON_RES):
    """canonical voxels whose centre lies in proven-not-ours space of the object cube (free / other / outside)."""
    p = voxel_centres(res) @ cube_from_canon[:3, :3].T + cube_from_canon[:3, 3]
    return lookup(grids["free"] | grids["other"] | grids["outside"], p, outside=False).reshape((res,) * 3)


def latent_cells(vox, how="any", cells=LATENT_RES):
    """res^3 bool -> cells^3 bool: a latent cell holds (res / cells)^3 voxels; any / all of them set."""
    k = vox.shape[0] // cells
    b = vox.reshape(cells, k, cells, k, cells, k)
    return b.any((1, 3, 5)) if how == "any" else b.all((1, 3, 5))


def inversion_plan(times, t_hold, mode):
    """Which Euler steps run and at which of them the known cells are overwritten. times: the sampler's t sequence
    (0 = noise .. 1 = data), step i goes times[i] -> times[i + 1].
    blend: every step runs, the known cells are reset before each step with times[i] <= t_hold.
    sdedit: the steps before `start` (the last i with times[i] <= t_hold) are skipped, the known cells are set once.
    -> (start index, bool per step)."""
    t = np.asarray(times, np.float64)[:-1]
    if mode == "blend":
        return 0, t <= t_hold
    if mode == "sdedit":
        start = int(np.flatnonzero(t <= t_hold).max()) if (t <= t_hold).any() else 0
        hold = np.zeros(len(t), bool)
        hold[start] = True
        return start, hold
    raise ValueError(f"inversion mode {mode!r}")


def held_state(eps, z, t):
    """flow-matching state of a known latent z at time t along the line from its noise eps: (1 - t) eps + t z."""
    return (1.0 - t) * eps + t * z


def known_cells_solver(Euler, torch, z, cell, t_hold, mode):
    """MV-SAM3D's Euler sampler (flow_matching/solver.py; passed in, this module imports no torch) with the known
    latent cells of stage 1 imposed: z (1, 4096, 8) latent tokens, cell (4096,) bool (inversion_plan / held_state).
    The state is the MM-DiT's dict; only its "shape" entry is touched, the pose tokens are left to the model."""

    class KnownCellsEuler(Euler):
        def __init__(self):
            self.log = {}

        def solve_iter(self, dynamics_fn, x_init, times, *a, **kw):
            if len(times) - 1 < 3:  # the 1-step attention pass of the entropy weighting: untouched
                yield from Euler.solve_iter(self, dynamics_fn, x_init, times, *a, **kw)
                return
            start, hold = inversion_plan([float(t) for t in times], t_hold, mode)
            x_t, eps = x_init, x_init["shape"].clone()
            zt, m = z.to(eps), cell.to(eps.device)[None, :, None]
            self.log = {"steps": len(times) - 1, "first_step": start, "held_steps": int(hold.sum()),
                        "t_first": float(times[start]), "t_last_held": float(np.asarray(times[:-1], float)[hold].max())}
            for i, (t0, t1) in enumerate(zip(times[:-1], times[1:])):
                if i < start:
                    continue
                if hold[i]:
                    x_t = dict(x_t)
                    x_t["shape"] = torch.where(m, held_state(eps, zt, float(t0)), x_t["shape"])
                x_t = self.step(dynamics_fn, x_t, t0, t1 - t0, *a, **kw)
                yield x_t, t0

    return KnownCellsEuler()


# ---------------------------------------------------------------- prepare

def load_view_inputs(prep, name, kind):
    """-> rgb (H, W, 3) uint8, mask (H, W) bool, source tag."""
    vd = os.path.join(prep, "views")
    if KINDS[kind]["image"] == "photo":
        rgb = np.asarray(Image.open(os.path.join(vd, f"photo_{name}.png")).convert("RGB"))
        mask = np.asarray(Image.open(os.path.join(vd, f"vis_{name}.png")).convert("L")) > 127
        return rgb, mask, "photo+vis"
    path, src = os.path.join(vd, f"render_{name}.png"), "render"
    if not os.path.exists(path):
        path, src = os.path.join(vd, f"rgba_{name}.png"), "rgba_fallback"
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    mask = rgba[..., 3] > 127
    return np.where(mask[..., None], rgba[..., :3], 255).astype(np.uint8), mask, src


def load_view_depth(prep, name, mask, scene=False):
    """our depth in view `name` -> depth (H, W) float, valid (H, W) bool, source tag. The object alone (rdepth_<i>.npy;
    without it the full-scene depth where the object is visible); scene=True adds the full-scene depth outside the
    object's mask (inside the mask the depth is always the object's: the images show it without its occluders)."""
    vd = os.path.join(prep, "views")
    path = os.path.join(vd, f"rdepth_{name}.npy")
    full = np.load(os.path.join(vd, f"depth_{name}.npy"))  # an occluder's depth where the object is hidden
    if os.path.exists(path):
        d, valid, src = np.load(path), None, "rdepth"
        valid = mask & (d > 0)
    else:
        occ = np.asarray(Image.open(os.path.join(vd, f"occ_{name}.png")).convert("L")) > 127
        d, valid, src = full, mask & ~occ & (full > 0), "depth_visible_fallback"
    if scene:
        around = ~mask & (full > 0)
        return np.where(mask, np.where(valid, d, 0.0), full), valid | around, src + "+scene_depth"
    return d, valid, src


def prepare(prep, kind, run_dir, pm_res=PROCESS_RES, max_views=0):
    """prep + kind -> <run_dir>/inputs (module docstring). -> prepare.json's dict."""
    with open(os.path.join(prep, "object.json")) as f:
        obj = json.load(f)
    with open(os.path.join(prep, "views", "cams.json")) as f:
        cams = json.load(f)
    if max_views:
        cams = cams[:max_views]
    c2w = np.array([c["c2w"] for c in cams], np.float64)
    K = np.array([c["K"] for c in cams], np.float64)
    norm = Norm.from_cams(c2w, obj["sphere_centre"])
    c2w_n = norm.cams(c2w)
    unit = os.path.join(run_dir, "inputs")
    shutil.rmtree(unit, ignore_errors=True)
    os.makedirs(os.path.join(unit, "rgbs"))
    os.makedirs(os.path.join(unit, "segmentations"))
    masks, sources = [], set()
    for j, c in enumerate(cams):
        rgb, mask, src = load_view_inputs(prep, c["name"], kind)
        if not mask.any():
            raise ValueError(f"view {c['name']}: empty mask ({kind})")
        Image.fromarray(rgb).save(os.path.join(unit, "rgbs", f"{j:05d}.png"))
        Image.fromarray(mask.astype(np.uint8)).save(os.path.join(unit, "segmentations", f"{j:05d}.png"))
        masks.append(mask)
        sources.add(src)
    with open(os.path.join(unit, "poses.json"), "w") as f:
        json.dump({"cameras": [{"frame": j, "view": j, "c2w": c2w_n[j].tolist(), "K": K[j].tolist()}
                               for j in range(len(cams))]}, f, indent=1)
    info = {"mvsam3d_pose_opt": False, "kind": kind, "prep": os.path.abspath(prep), "norm": norm.to_dict(),
            "views": [c["name"] for c in cams], "image_names": [c.get("image_name") for c in cams],
            "image_source": sorted(sources), "pointmaps": KINDS[kind]["pointmaps"],
            "mask_px": [int(m.sum()) for m in masks]}
    if KINDS[kind]["pointmaps"].startswith("gw"):
        pms, depths, Ks, dsrc, cover = [], [], [], set(), []
        for j, c in enumerate(cams):
            d, valid, src = load_view_depth(prep, c["name"], masks[j], KINDS[kind]["pointmaps"] == "gw_scene")
            pm, dl, Kl = resample_pointmap(d * norm.scale, valid, K[j], pm_res)
            pms.append(pm.astype(np.float32))
            depths.append(dl.astype(np.float32))
            Ks.append(Kl)
            dsrc.add(src)
            cover.append(float((valid & masks[j]).sum() / masks[j].sum()))
        if len({p.shape for p in pms}) != 1:
            raise ValueError(f"views of different sizes: {sorted({p.shape for p in pms})}")
        pm = np.stack(pms)
        np.savez_compressed(os.path.join(unit, "pointmaps.npz"), depth=np.stack(depths), pointmaps=pm,
                            pointmaps_sam3d=pm.transpose(0, 3, 1, 2), extrinsics=relative_w2c(c2w_n).astype(np.float32),
                            intrinsics=np.stack(Ks).astype(np.float32), process_res=pm_res,
                            image_files=np.array([f"{j}.png" for j in range(len(cams))]))
        info.update(depth_source=sorted(dsrc), pointmap_size=list(pm.shape[1:3]), mask_covered_by_depth=cover)
    with open(os.path.join(unit, "prepare.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


# ---------------------------------------------------------------- export / compare

def read_unit(run_dir):
    unit = os.path.join(run_dir, "inputs")
    with open(os.path.join(unit, "poses.json")) as f:
        cams = json.load(f)["cameras"]
    with open(os.path.join(unit, "prepare.json")) as f:
        info = json.load(f)
    return unit, cams, info


def update_json(path, **kw):
    d = {}
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
    d.update(kw)
    with open(path, "w") as f:
        json.dump(d, f, indent=1)
    return d


def export_run(run_dir, prep, raw_frame="object", extra=None):
    """result.ply + params.npz + inputs -> gen_gs_own.npz (world, MV-SAM3D's own placement), gen_gs_raw.npz (RAW,
    for register.py), mvsam.json. -> mvsam.json's dict."""
    unit, cams, info = read_unit(run_dir)
    norm = Norm(info["norm"]["centre"], info["norm"]["scale"])
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    canon = gen_io.from_3dgs_ply(os.path.join(run_dir, "result.ply"))
    with np.load(os.path.join(run_dir, "params.npz")) as z:
        p = {k: z[k] for k in z.files}
    c2w_n = np.array([c["c2w"] for c in cams], np.float64)
    T_norm = own_similarity(p["scale"], p["rotation"], p["translation"], c2w_n[0])  # canonical -> normalised world
    T_world = norm.world_from_norm() @ T_norm
    own = apply_sim(canon, T_world)
    np.savez_compressed(os.path.join(run_dir, "gen_gs_own.npz"), **{k: own[k].astype(np.float32) for k in GEN_KEYS})
    known = os.path.join(unit, "known_canon.npz")
    if os.path.exists(known):  # inversion: the frame the known voxels were encoded in, not the model's pose
        with np.load(known) as z:
            T_raw, raw_desc = cube_from_world(frame) @ z["world_from_canon"], "object_cube_via_known_voxels"
    elif raw_frame == "object":
        T_raw, raw_desc = cube_from_world(frame) @ T_world, "object_cube"
    else:
        T_raw, raw_desc = T_world, "world"
    gen_io.save_raw(os.path.join(run_dir, "gen_gs_raw.npz"), **apply_sim(canon, T_raw))
    xn = np.asarray(canon["xyz"]) @ T_norm[:3, :3].T + T_norm[:3, 3]
    hits = [in_mask(xn, c2w_n[j], np.asarray(c["K"], np.float64),
                    np.asarray(Image.open(os.path.join(unit, "segmentations", f"{j:05d}.png"))) > 0)
            for j, c in enumerate(cams)]
    res = {"run": os.path.basename(os.path.normpath(run_dir)), "kind": info["kind"], "views": info["views"],
           "num_views": len(cams), "image_source": info["image_source"], "pointmaps": info["pointmaps"],
           "depth_source": info.get("depth_source"), "normalisation": info["norm"],
           "num_gaussians": int(len(canon["xyz"])), "opaque_gaussians": int((canon["opacity"] >= 0.1).sum()),
           "centres_in_mask": [round(h, 3) for h in hits], "centres_in_mask_mean": float(np.mean(hits)),
           "own_pose_view0_p3d": {"scale": np.asarray(p["scale"], float).reshape(-1).tolist(),
                                  "rotation_wxyz": np.asarray(p["rotation"], float).reshape(-1).tolist(),
                                  "translation": np.asarray(p["translation"], float).reshape(-1).tolist(),
                                  "downsample_factor": float(p.get("downsample_factor", 1.0))},
           "world_from_canonical": T_world.tolist(), "raw_frame": raw_desc, "raw_from_canonical": T_raw.tolist(),
           "own_world_scale": sim_parts(T_world)[0]}
    if "coords" in p:  # frame check: the Gaussians sit in (or next to) the voxels stage 1 decoded: axes x, y, z, no flip
        res.update(stage1_voxels=int(len(p["coords"])),
                   gaussians_in_stage1_voxels=in_voxels(canon["xyz"], np.asarray(p["coords"])[:, -3:]))
    res.update(extra or {})
    return update_json(os.path.join(run_dir, "mvsam.json"), **res)


def placement_score(prep, xyz_world, f_dc):
    """register.py's silhouette IoU and colour error (its load_views / view_terms) of points placed in the world."""
    import register as reg  # completion/register.py: numpy / scipy / PIL
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    views = reg.load_views(prep, frame)
    iou, col = reg.view_terms(frame.to_obj(xyz_world), reg.sh0_rgb(f_dc), views)
    return {"mean_iou": float(iou.mean()), "colour": float(col.mean()),
            "iou": {v["name"]: float(x) for v, x in zip(views, iou)}}


def compare(run_dir, prep, n=20000, seed=0):
    """register.py's solution vs MV-SAM3D's own placement (and vs the raw placement) -> mvsam.json. Also the
    silhouette IoU of MV-SAM3D's OWN placement, scored like register.py scores its solution (own_placement): when it
    is the higher one, the registration made things worse (near-symmetric objects)."""
    with open(os.path.join(prep, "object.json")) as f:
        radius = float(json.load(f)["sphere_radius"])
    with open(os.path.join(run_dir, "register.json")) as f:
        reg = json.load(f)
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    arrays = {}
    for key in ("own", "raw", ""):
        with np.load(os.path.join(run_dir, f"gen_gs{'_' + key if key else ''}.npz")) as z:
            arrays[key] = (z["xyz"].astype(np.float64), z["opacity"], z["f_dc"])
    pick = np.flatnonzero(arrays["own"][1] >= 0.1)
    pick = pick[np.random.default_rng(seed).choice(len(pick), min(n, len(pick)), replace=False)]
    with open(os.path.join(run_dir, "mvsam.json")) as f:
        raw_frame = json.load(f)["raw_frame"]
    raw_world = arrays["raw"][0][pick] if raw_frame == "world" else frame.to_world(arrays["raw"][0][pick])
    out = {"register_vs_own": similarity_gap(arrays["own"][0][pick], arrays[""][0][pick], radius),
           "register_vs_raw": similarity_gap(raw_world, arrays[""][0][pick], radius),
           "register": {k: reg.get(k) for k in ("mode", "candidate", "scale", "world_scale", "mean_iou", "chamfer",
                                                "colour", "score", "margin", "yaw", "tilt")}}
    try:
        out["own_placement"] = placement_score(prep, arrays["own"][0][pick], arrays["own"][2][pick])
        out["registered_placement"] = placement_score(prep, arrays[""][0][pick], arrays[""][2][pick])
    except Exception as e:  # register.py is shared and may change: the gaps above do not depend on it
        out["own_placement"] = {"error": repr(e)}
    update_json(os.path.join(run_dir, "mvsam.json"), **out)
    return out


def summary(obj_dirs):
    """One line per mvsam_* run of the object dirs: generation, registration (after `compare`) and merge numbers."""
    def load(path):
        if not os.path.exists(path):
            return {}
        with open(path) as f:
            return json.load(f)

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    rows = []
    for obj in obj_dirs:
        for name in sorted(os.listdir(obj)):
            run_dir = os.path.join(obj, name)
            if not re.match(r"mvsam2?_", name) or not os.path.isdir(run_dir) or foreign_entries(run_dir):
                continue
            m, u = load(os.path.join(run_dir, "mvsam.json")), load(os.path.join(run_dir, "select", "union_info.json"))
            c, reg, gap = load(os.path.join(run_dir, "model", "completion.json")), m.get("register", {}), \
                m.get("register_vs_own", {})
            own = m.get("own_placement", {})
            status = "FAILED" if os.path.exists(os.path.join(run_dir, "failed.json")) else ("ok" if m else "missing")
            rows.append(f"{os.path.basename(os.path.dirname(os.path.normpath(obj)))[:22]:22s} {name:11s} {status:7s} "
                        f"{fmt(m.get('seconds'), '6.1f')}s {fmt(m.get('peak_gpu_gb'), '5.1f')}GB "
                        f"N {fmt(m.get('num_gaussians'), '7d')} inmask {fmt(m.get('centres_in_mask_mean'), '.2f')} | "
                        f"reg s {fmt(reg.get('scale'), '.3f')} IoU {fmt(reg.get('mean_iou'), '.3f')} vs own: rot "
                        f"{fmt(gap.get('rotation_deg'), '5.1f')} deg, scale x{fmt(gap.get('scale_ratio'), '.3f')}, "
                        f"shift {fmt(gap.get('translation_over_radius'), '.3f')} R, own IoU {fmt(own.get('mean_iou'), '.3f')} | union {fmt(u.get('t1_taken'), 'd')}"
                        f"/{fmt(u.get('t1_in'), 'd')} added {fmt(c.get('added'), 'd')}")
    print("\n".join(rows))
    return rows


# ---------------------------------------------------------------- run (GPU, MV-SAM3D env, cwd = the MV-SAM3D repo)

def run(args):
    if not os.path.isfile("checkpoints/hf/pipeline.yaml"):
        raise SystemExit(f"cwd {os.getcwd()} is not the MV-SAM3D repo (no checkpoints/hf/pipeline.yaml)")
    for name in args.runs:
        parse_run(name)
    # our module names (frame, register, union ...) must not shadow MV-SAM3D's imports (the script's own dir is
    # on sys.path too)
    sys.path[:] = [q for q in sys.path if os.path.abspath(q or ".") != HERE]
    sys.path.insert(0, "scripts")
    import torch
    from loguru import logger
    import run_da3 as RD
    import run_inference_weighted as RIW
    from sam3d_objects.model.backbone.generator.flow_matching.solver import Euler

    t_load = time.time()
    inference = RIW.Inference("checkpoints/hf/pipeline.yaml", compile=False)
    RIW.Inference = lambda config_path, compile=False: inference  # resident across runs
    out_dir, seconds = {}, {}
    RIW.get_output_dir = lambda **kw: out_dir["dir"]  # never MV-SAM3D's visualization/ (a read-only clone)
    pipe = inference._pipeline
    need_da3 = any(KINDS[parse_run(n)[0]]["pointmaps"] == "da3" for n in args.runs)
    da3 = RD.DepthAnything3.from_pretrained(DA3_MODEL).to("cuda") if need_da3 else None
    print(f"[mvsam] models loaded in {time.time() - t_load:.0f} s (DA3: {need_da3})", flush=True)

    def tick():
        torch.cuda.synchronize()
        return time.perf_counter()

    def timed(key, fn):
        def wrapped(*a, **kw):
            t0 = tick()
            r = fn(*a, **kw)
            seconds[key] = seconds.get(key, 0.0) + tick() - t0
            return r
        return wrapped

    pipe.run_multi_view = timed("run_multi_view", pipe.run_multi_view)

    def da3_pointmaps(unit, mv, cams, images):
        c2w = np.array([c["c2w"] for c in cams], dtype=np.float32)
        K = np.array([c["K"] for c in cams], dtype=np.float32)
        w2c = np.linalg.inv(c2w) @ c2w[0]  # DA3's native frame: view 0 = world (gen_object.py)
        t0 = tick()
        pred = da3.inference(image=images, extrinsics=w2c, intrinsics=K, process_res=PROCESS_RES)
        pm = np.stack([RD.depth_to_pointmap(d, k) for d, k in zip(pred.depth, pred.intrinsics)])
        seconds["da3"] = tick() - t0
        path = os.path.join(mv, "da3_output.npz")
        np.savez(path, depth=pred.depth, pointmaps=pm, pointmaps_sam3d=pm.transpose(0, 3, 1, 2),
                 extrinsics=pred.extrinsics, intrinsics=pred.intrinsics, process_res=PROCESS_RES,
                 image_files=np.array([os.path.join(mv, "images", f"{j}.png") for j in range(len(cams))]))
        return path, {"depth": pred.depth, "extrinsics": pred.extrinsics, "intrinsics": pred.intrinsics}

    def generate(run_dir, kind, solver=None, keep=True, **kw):
        """The unit as MV-SAM3D's input (mv/images, mv/object RGBA), the pointmaps, then run_inference_weighted's
        single-object run (README Quick Start: entropy weighting in both stages) into <run_dir>/work/run."""
        from pathlib import Path
        seconds.clear()
        unit, cams, _ = read_unit(run_dir)
        work = os.path.join(run_dir, "work")
        shutil.rmtree(work, ignore_errors=True)
        mv = os.path.join(work, "mv")
        os.makedirs(os.path.join(mv, "images"))
        os.makedirs(os.path.join(mv, "object"))
        images = []
        for j in range(len(cams)):
            rgb = np.array(Image.open(os.path.join(unit, "rgbs", f"{j:05d}.png")))
            alpha = np.array(Image.open(os.path.join(unit, "segmentations", f"{j:05d}.png"))) * 255
            Image.fromarray(rgb).save(os.path.join(mv, "images", f"{j}.png"))
            Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8), "RGBA").save(os.path.join(mv, "object", f"{j}.png"))
            images.append(rgb)
        if KINDS[kind]["pointmaps"] == "da3":
            pm_path, pred = da3_pointmaps(unit, mv, cams, images)
            if keep:
                np.savez_compressed(os.path.join(unit, "da3_depth.npz"), **pred)
        else:
            pm_path = os.path.join(unit, "pointmaps.npz")
        out = Path(work) / "run"
        out.mkdir(parents=True)
        out_dir["dir"] = out
        gen = pipe.models["ss_generator"]
        old = gen._solver
        if solver is not None:
            assert isinstance(old, Euler) and not gen.reversed_timestamp, "stage 1 is expected to be plain Euler, t 0 -> 1"
            gen._solver = solver
        try:
            RIW.run_weighted_inference(input_path=Path(mv), mask_prompt="object", da3_output_path=str(pm_path),
                                       run_pose_optimization=False, seed=args.seed, **kw)
        finally:
            gen._solver = old
            logger.remove()  # run_weighted_inference adds a file sink per call
            logger.add(sys.stderr, level="INFO")
        torch.cuda.empty_cache()
        if keep:
            for f in ("result.ply", "params.npz", "inference.log"):
                if os.path.exists(out / f):
                    shutil.move(str(out / f), os.path.join(run_dir, f))
        shutil.rmtree(work, ignore_errors=True)

    def encode_known(run_dir, base_name, mode):
        """Our known voxels in the base run's canonical cube -> stage-1 latent + cell mask (module docstring)."""
        base = os.path.join(args.out, base_name)
        for f in ("gen_gs_raw.npz", "mvsam.json", "params.npz"):
            if not os.path.exists(os.path.join(base, f)):
                raise FileNotFoundError(f"inversion base {base}: no {f} (run {base_name} first)")
        reg_path, raw_path = os.path.join(base, "register.json"), os.path.join(base, "gen_gs_raw.npz")
        if not os.path.exists(reg_path) or os.path.getmtime(reg_path) < os.path.getmtime(raw_path):
            t0 = time.time()
            subprocess.run([sys.executable, os.path.join(HERE, "register.py"), "--prep", args.prep, "--raw", raw_path,
                            "--out", base, "--mode", "free"], check=True)
            print(f"[mvsam] registered {base_name} in {time.time() - t0:.0f} s", flush=True)
        with open(reg_path) as f:
            reg = json.load(f)
        with open(os.path.join(base, "mvsam.json")) as f:
            bj = json.load(f)
        if not bj["raw_frame"].startswith("object_cube"):
            raise ValueError(f"inversion base {base_name}: raw frame {bj['raw_frame']} (needs --raw_frame object)")
        frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
        grids = load_grids(os.path.join(args.prep, "grids.npz"))
        cube_from_canon = sim_matrix(reg["scale"], reg["R"], reg["t"]) @ np.asarray(bj["raw_from_canonical"])
        kp = (np.argwhere(grids["known"]) + 0.5) / grids["known"].shape[0] - 0.5
        Ti = np.linalg.inv(cube_from_canon)
        fit = fit_into_canon(kp @ Ti[:3, :3].T + Ti[:3, 3])
        cube_from_canon = cube_from_canon @ np.linalg.inv(fit)
        occ, inside = known_to_canon(grids["known"], cube_from_canon)
        empty = empty_in_canon(grids, cube_from_canon) & ~occ
        cells_occ = latent_cells(occ, "any")
        cells_empty = latent_cells(empty, "all") & ~cells_occ
        pin_empty = args.inv_pin_empty or mode.endswith("_empty")
        cells = cells_occ | cells_empty if pin_empty else cells_occ
        if "ss_encoder" not in pipe.models or pipe.models["ss_encoder"] is None:
            pipe.models["ss_encoder"] = pipe.init_ss_encoder("ss_encoder.yaml", "ss_encoder.ckpt")
        enc, dec = pipe.models["ss_encoder"], pipe.models["ss_decoder"]

        def roundtrip(o):
            with torch.no_grad():
                x = torch.from_numpy(o)[None, None].float().cuda()
                mean = enc(x)["mean"].float()
                back = (dec(mean) > 0)[0, 0].cpu().numpy()
            return mean, float((back & o).sum() / max((back | o).sum(), 1))

        mean, iou = roundtrip(occ)
        with np.load(os.path.join(base, "params.npz")) as z:
            bc = np.asarray(z["coords"])[:, -3:].astype(np.int64)
        base_occ = np.zeros_like(occ)
        base_occ[tuple(bc.T)] = True
        from scipy.spatial import cKDTree  # how well the base run's registration puts our surface on its surface
        known_to_base = float(np.median(cKDTree(bc + 0.5).query(np.argwhere(occ) + 0.5)[0]))
        tokens = mean.reshape(1, mean.shape[1], -1).permute(0, 2, 1).contiguous()  # (1, 4096, 8), index x*256+y*16+z
        np.savez_compressed(os.path.join(run_dir, "inputs", "known_canon.npz"), occ=occ, empty=empty,
                            cells=cells, cells_occ=cells_occ, cells_empty=cells_empty,
                            cube_from_canon=cube_from_canon, base=base_name,
                            world_from_canon=np.linalg.inv(cube_from_world(frame)) @ cube_from_canon)
        info = {"mode": mode, "t_hold": args.inv_t, "base": base_name, "base_register_iou": reg.get("mean_iou"),
                "known_voxels_canon": int(occ.sum()), "known_inside_canon": inside, "canon_refit": fit.tolist(),
                "cells_known": int(cells_occ.sum()), "cells_empty": int(cells_empty.sum()),
                "cells_held": int(cells.sum()), "pin_empty": bool(pin_empty),
                "encoder_roundtrip_iou_known": iou, "encoder_roundtrip_iou_base": roundtrip(base_occ)[1],
                "known_to_base_voxels_median": known_to_base, "canon_scale_in_cube": sim_parts(cube_from_canon)[0],
                "latent_mean_std": [float(mean.mean()), float(mean.std())]}
        solver = known_cells_solver(Euler, torch, tokens, torch.from_numpy(cells.reshape(-1)), args.inv_t,
                                    mode.split("_")[0])
        return solver, info, occ

    failed, warm = [], False
    for name in args.runs:
        run_dir = os.path.join(args.out, name)
        try:
            kind, inv = parse_run(name)
            if foreign_entries(run_dir):
                raise RuntimeError(f"{run_dir} holds another writer's files {foreign_entries(run_dir)}: nothing "
                                   f"touched, use the mvsam2_ prefix for this run")
            os.makedirs(run_dir, exist_ok=True)
            for f in ("gen_gs_raw.npz", "gen_gs_own.npz", "mvsam.json", "failed.json", "result.ply", "params.npz"):
                if os.path.exists(os.path.join(run_dir, f)):
                    os.remove(os.path.join(run_dir, f))
            info = prepare(args.prep, kind, run_dir, args.pm_res, args.max_views)
            print(f"[mvsam] {name}: kind {kind}, {len(info['views'])} views, images {info['image_source']}, "
                  f"pointmaps {info['pointmaps']} {info.get('depth_source', '')}", flush=True)
            solver, extra, occ = None, {}, None
            if inv:
                solver, inv_info, occ = encode_known(run_dir, args.inv_base or f"{name.split('_')[0]}_{kind}", inv)
                extra["inversion"] = inv_info
                print(f"[mvsam] {name}: inversion {json.dumps(inv_info)}", flush=True)
            if not warm:  # untimed: lazily loaded kernels (gen_object.py's WARMUP)
                generate(run_dir, kind, keep=False, stage1_steps=2, stage2_steps=2)
                warm = True
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            generate(run_dir, kind, solver, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps)
            extra.update(seconds=float(sum(seconds.values())), seconds_parts=dict(seconds),
                         seconds_wall=time.time() - t0, warm=True,
                         peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                         da3_model=DA3_MODEL if KINDS[kind]["pointmaps"] == "da3" else None,
                         settings={"seed": args.seed, "stage1_steps": args.stage1_steps,
                                   "stage2_steps": args.stage2_steps, "weighting": "entropy (stage 1 and 2)",
                                   "pose_optimization": False, "pm_res": args.pm_res})
            if inv:
                extra["inversion"]["sampler"] = solver.log
                with np.load(os.path.join(run_dir, "params.npz")) as z:  # our voxels within 1 voxel of the output's
                    extra["inversion"]["known_kept_in_output"] = in_voxels(
                        (np.argwhere(occ) + 0.5) / CANON_RES - 0.5, np.asarray(z["coords"])[:, -3:])
            res = export_run(run_dir, args.prep, args.raw_frame, extra)
            print(f"[mvsam] {name}: {res['num_gaussians']} gaussians in {res['seconds']:.1f} s ({seconds}) | peak "
                  f"{res['peak_gpu_gb']} GB | centres in mask {res['centres_in_mask']}", flush=True)
        except Exception:
            traceback.print_exc()
            if not foreign_entries(run_dir):
                os.makedirs(run_dir, exist_ok=True)
                with open(os.path.join(run_dir, "failed.json"), "w") as f:
                    json.dump({"run": name, "error": traceback.format_exc()}, f, indent=1)
                shutil.rmtree(os.path.join(run_dir, "work"), ignore_errors=True)
            failed.append(name)
    if failed:
        raise SystemExit(f"[mvsam] failed runs: {failed}")
    print("[mvsam] OK:", " ".join(args.runs), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--prep", required=True)
    p.add_argument("--kind", required=True, choices=sorted(KINDS))
    p.add_argument("--out", required=True, help="run dir (gets inputs/)")
    p.add_argument("--pm_res", type=int, default=PROCESS_RES, help="p3: longest side of our pointmaps (0 = the image's)")
    p.add_argument("--max_views", type=int, default=0, help="0 = every prep view")
    p = sub.add_parser("run")
    p.add_argument("--prep", required=True)
    p.add_argument("--out", required=True, help="object dir output/completion/complete_gen7/NAME/kK")
    p.add_argument("--runs", nargs="+", default=["mvsam_p1", "mvsam_p2", "mvsam_p3"])
    p.add_argument("--seed", type=int, default=42)             # run_inference_weighted's defaults
    p.add_argument("--stage1_steps", type=int, default=50)
    p.add_argument("--stage2_steps", type=int, default=25)
    p.add_argument("--pm_res", type=int, default=PROCESS_RES)
    p.add_argument("--max_views", type=int, default=0)
    p.add_argument("--raw_frame", default="object", choices=["object", "world"])
    p.add_argument("--inv_t", type=float, default=0.5, help="inversion: the known cells are imposed up to this t")
    p.add_argument("--inv_base", default="", help="inversion: the run whose canonical cube is used (default mvsam_<kind>)")
    p.add_argument("--inv_pin_empty", action="store_true",
                   help="inversion: also hold the latent cells that lie entirely in proven-empty space")
    p = sub.add_parser("export")
    p.add_argument("--run", required=True)
    p.add_argument("--prep", required=True)
    p.add_argument("--raw_frame", default="object", choices=["object", "world"])
    p = sub.add_parser("compare")
    p.add_argument("--run", required=True)
    p.add_argument("--prep", required=True)
    p = sub.add_parser("summary")
    p.add_argument("--out", required=True, nargs="+", help="object dirs output/completion/complete_gen7/NAME/kK")
    args = ap.parse_args()
    if args.cmd == "summary":
        summary(args.out)
        return
    if args.cmd == "prepare":
        info = prepare(args.prep, args.kind, args.out, args.pm_res, args.max_views)
        print(f"[mvsam] prepared {args.out}/inputs: {len(info['views'])} views, kind {args.kind}, images "
              f"{info['image_source']}, pointmaps {info['pointmaps']} {info.get('depth_source', '')}")
    elif args.cmd == "run":
        args.prep, args.out = os.path.abspath(args.prep), os.path.abspath(args.out)
        run(args)
    elif args.cmd == "export":
        res = export_run(args.run, args.prep, args.raw_frame)
        print(f"[mvsam] exported {args.run}: {res['num_gaussians']} gaussians, raw frame {res['raw_frame']}, centres "
              f"in mask {res['centres_in_mask']}")
    else:
        print(json.dumps(compare(args.run, args.prep), indent=1))


if __name__ == "__main__":
    main()
