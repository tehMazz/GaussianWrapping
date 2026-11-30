"""gen7 study, LaS-Comp arm (lascomp overlay env): zero-shot 3D completion of our observed part + one image.

    python gaussian_wrapping/completion/lascomp2_complete.py --prep <prep dir> --out <object dir> \
        [--runs lascomp_p1 lascomp_p2 lascomp_p3 lascomp_p2mv] [--tilts auto | all | +z -z +x -x +y -y] \
        [--yaws 0 90 180 270] [--probe_steps 50] [--full_top 2] [--score_tmax 0.9] [--seed 1] [--tag _x]

(completion/lascomp_complete.py is another session's adapter of the same method, runs lascomp_p3a / lascomp_p3b; this
file has the "2" only to keep the two apart.)

LaS-Comp (github.com/DavidYan2001/LaS-Comp, a TRELLIS v1 fork; our patched clone $LASCOMP) completes a partial shape
with TRELLIS-image-large: at each of 100 sparse-structure steps the predicted x0 is decoded to the 64^3 occupancy,
the partial's voxels are forced ON, the grid is re-encoded (SS encoder) and re-noised; a 16^3 mask (cells holding a
partial voxel) keeps the predicted noise there and resamples it elsewhere while t > 0.5; one Adam step pulls the
decoded partial voxels on. Then TRELLIS' structured latent (25 steps) on the final voxels, decoded to Gaussians (the
authors decode a mesh only; our clone has the Gaussian decoder back on). One model load (the authors' build_pipeline:
SS 100 steps cfg 1, SLat 25 steps cfg 1; --slat_cfg changes the latter), then one dir <out>/<run> per run.

Every run feeds OUR partial 3D: the centres of the prep `known` voxels (128^3; they voxelise to the same 64^3 grid as
the observed Gaussian centres of observed.npz), written as a PLY in the prep object cube (z up, [-0.5, 0.5]^3, no
normalisation, no y/z swap) and read back with the authors' loader + voxelize_unit_cube. Stray voxels are left out
(--min_component: 64^3 components under 8 voxels, 3 - 19 single voxels per object): LaS-Comp grows a blob around
each, far from the object, and the Union merge keeps it because it touches a known voxel. Runs (RUNS):
  lascomp_p1    image = the photo cut by the object's visible mask (cond photo_vis), the prep view with the largest
                visible area (cams.json visible_px)
  lascomp_p2    image = the object alone rendered by our GW model (cond gw_render = views/render_<i>.png; gw =
                rgba_<i>.png while the renders are missing), same view
  lascomp_p3    lascomp_p2 + our proven-empty-space rule (arm 2a): 64^3 voxels whose eight 128^3 children are all
                free | other | outside and hold no known voxel are forced OFF in the same per-step replacement, and
                dropped from the final structure
  lascomp_p2mv  lascomp_p2 with all the prep views: TRELLIS' "multidiffusion" multi-image mode (the conditional
                velocity is the mean over the views) injected into both samplers (optional)
The image always enters as RGBA through the pipeline's preprocess_image (alpha bbox x 1.2, square, 518 px, black
background); the authors' script converts to RGB first, which sends every image through rembg.
Orientation: TRELLIS wants the object in its own pose in its cube. Usually that is the prep cube up to a yaw about z
(both z up), but prep's z is not always up (3dovs_bench: the up estimate took the bench's backrest for the ground).
So the partial (and the forbidden grid) is rotated into the generator cube by an axis-aligned rotation q = M p,
M = Rz(yaw) T(tilt); a tilt names OUR axis that becomes the generator's up ("+z" = upright; 6 tilts x 4 yaws = the
24 cube rotations). --tilts auto (default) reads the real up from the prep cameras (photos have no roll, so the
normal of their right axes is up): if the cube axis nearest to it is +z the frame is upright and only the 4 yaws
are tried (the common case, as trellis_complete.py); otherwise all 24, that axis' tilt first.
Score of a candidate = mean over the steps with t <= --score_tmax of (known voxels missed + voxels predicted in the
forbidden grid) / known voxels, measured on the decoded x0 BEFORE the replacement (the model's own prediction; above
t ~ 0.92 it decodes to an almost empty grid, then to a burst of voxels, whatever the orientation: those steps only
add noise). Up to 4 candidates all run the full schedule. More get a probe first = the first --probe_steps steps of
the real schedule, and the --full_top best probes (ties: the earlier candidate) run in full. The lowest full score
is kept. The search always uses the stock sampler, once per image: lascomp_p3 takes lascomp_p2's orientation (same
image) and runs it once more with the forbidden voxels forced off, because forcing them off flattens the score (the
pig's 4 yaws: 0.14 - 0.34 stock, 0.068 - 0.080 forced), and so that p2 and p3 differ by the rule only (run alone,
lascomp_p3 does the stock search first). Probe length, measured on 3dovs_bench (24 full runs): the rank correlation
of the prefix score with the full one is 0.41 / 0.72 / 0.85 / 0.96 after 30 / 40 / 50 / 60 steps; the first 10 steps
(t > 0.96) and a whole sampling on a 12-step schedule do not rank the candidates at all. The result is rotated back:
gen_gs.npz is in the scene world frame, no registration.
Writes <out>/<run>/: inputs/{partial.ply (prep cube), partial_fed.ply (rotated as fed for the kept orientation),
image_<view>.png (RGBA as given), image_<view>_518.png (as encoded)}, gen_gs.npz (world frame, activated: xyz,
scale, rotation wxyz, opacity, f_dc; coords64 = the final structure in the generator cube before un-rotating, rot =
M, yaw, orientation), sparse_structure.ply (voxel centres, prep cube), lascomp.json (every candidate's probe score,
the full runs' scores, counts, seconds, peak GPU GB) and steps.json (per-step rows [t, voxels, known missed, in
forbidden] of every probe, full and enforced run). A run that fails writes failed.json and does not stop the others
(exit 1 at the end). --tag is appended to the run dir names (side experiments next to the canonical runs).
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # frame.py, cond_views.py, gen_io.py only: gaussian_wrapping/ stays off the path

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from cond_views import load_cond_rgba  # noqa: E402
from frame import ObjectFrame, load_grids, lookup, mat_to_quat, quat_mul, rot_z, voxel_centres  # noqa: E402

LASCOMP = os.environ.get("LASCOMP", "/leonardo_work/IscrC_EditGS/repos/LaS-Comp")
RES = 64  # TRELLIS' sparse-structure grid
RUNS = {  # cond: completion/cond_views.py kind; forbid: the proven-empty rule is enforced; views: best | all
    "lascomp_p1": {"cond": "photo_vis", "forbid": False, "views": "best"},
    "lascomp_p2": {"cond": "gw_render", "forbid": False, "views": "best"},
    "lascomp_p3": {"cond": "gw_render", "forbid": True, "views": "best"},
    "lascomp_p2mv": {"cond": "gw_render", "forbid": False, "views": "all"},
}


# ---- env-independent helpers (numpy; tests/test_completion_lascomp2.py) ----

def rot_z90(yaw):
    """frame.rot_z, exact (entries 0 / +-1) for multiples of 90 degrees."""
    R = rot_z(yaw)
    return np.round(R) if float(yaw) % 90 == 0 else R


def partial_points(known):
    """bool res^3 grid -> (N, 3) centres of its voxels in the object cube (the partial shape fed to LaS-Comp)."""
    return (np.argwhere(known) + 0.5) / known.shape[0] - 0.5


TILTS = {  # OUR axis that becomes the generator's up: T maps it to +z ("+z" = upright)
    "+z": np.eye(3),
    "-z": np.diag([1.0, -1.0, -1.0]),
    "+x": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
    "-x": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
    "+y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    "-y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
}


def orientations(yaws=(0, 90, 180, 270), tilts=tuple(TILTS)):
    """-> [(name, tilt, yaw, M)]: the candidate rotations q = M p from the object cube into the generator cube,
    M = Rz(yaw) @ TILTS[tilt], tilts in the given order. The 6 tilts x 4 yaws are the 24 axis-aligned cube
    rotations."""
    return [(f"{a}up_yaw{int(round(float(y))) % 360:03d}", a, float(y), rot_z90(y) @ TILTS[a])
            for a in dict.fromkeys(tilts) for y in yaws]


def camera_up(frame, cams):
    """the real up direction in the object cube, from the prep cameras (cams.json entries, OpenCV c2w): photos have
    ~zero roll, so every camera's right axis is horizontal and up is the direction most orthogonal to all of them,
    signed like the mean camera up (as frame.estimate_up's first rule, without its spread test: only the nearest
    cube axis is used). -> unit (3,)."""
    c2w = np.asarray([c["c2w"] for c in cams], np.float64)
    x = c2w[:, :3, 0] / np.linalg.norm(c2w[:, :3, 0], axis=1, keepdims=True)
    up = np.linalg.eigh(x.T @ x / len(x))[1][:, 0]
    up = up if up @ (-c2w[:, :3, 1].mean(0)) >= 0 else -up
    return frame.R.T @ up


def nearest_axis(v):
    """unit (3,) -> the name of the nearest signed cube axis ("+z", "-x", ...)."""
    i = int(np.argmax(np.abs(v)))
    return ("+" if v[i] >= 0 else "-") + "xyz"[i]


def choose_tilts(tilts, up_axis):
    """--tilts -> the tilts to try, in order. auto: the frame is upright (the cameras' up is nearest to +z) ->
    ["+z"] (the yaw-only search); else all six, the cameras' up first, then +z. all: the six, +z first."""
    tilts = list(tilts)
    if tilts == ["auto"]:
        if up_axis == "+z":
            return ["+z"]
        return [up_axis] + [a for a in TILTS if a != up_axis]
    if tilts == ["all"]:
        return list(TILTS)
    bad = [a for a in tilts if a not in TILTS]
    if bad:
        raise ValueError(f"--tilts {' '.join(bad)}: auto, all or some of {' '.join(TILTS)}")
    return list(dict.fromkeys(tilts))


def rotate_points(p, M):
    """object cube p -> generator cube q = M p (row vectors)."""
    return np.asarray(p, np.float64) @ np.asarray(M, np.float64).T


def unrotate_points(q, M):
    """generator cube q -> object cube p = M^T q."""
    return np.asarray(q, np.float64) @ np.asarray(M, np.float64)


def rotate_grid(grid, M):
    """grid over the object cube -> the same grid over the generator cube: out[voxel of q] = grid[voxel of M^T q]
    (a permutation of the voxels for the axis-aligned rotations; unrotate_grid inverts it)."""
    q = voxel_centres(grid.shape[0])
    return lookup(grid, unrotate_points(q, M)).reshape(grid.shape)


def unrotate_grid(grid, M):
    return rotate_grid(grid, np.asarray(M, np.float64).T)


def pool(grid, res, fn):
    """bool (n res)^3 grid -> res^3: fn (np.any / np.all) over each voxel's n^3 children."""
    n = grid.shape[0] // res
    if grid.shape[0] != n * res:
        raise ValueError(f"grid {grid.shape[0]} is not a multiple of {res}")
    return fn(grid.reshape(res, n, res, n, res, n), axis=(1, 3, 5))


def known_grid(grids, res=RES):
    """res^3 voxels holding a known voxel (= what the partial points voxelise to)."""
    return pool(grids["known"], res, np.any)


def partial_grid(known, min_component=8, res=RES):
    """the known voxels fed as the partial: known (128^3) minus stray voxels = those whose res^3 voxel lies in a
    26-connected component of the pooled grid with fewer than min_component voxels (isolated outlier Gaussians:
    LaS-Comp grows a blob around each, and the Union merge keeps it because it touches a known voxel). Everything is
    kept when nothing is that large or min_component <= 1. -> (bool like known, res^3 voxels dropped)."""
    k = pool(known, res, np.any)
    if min_component <= 1:
        return known.copy(), 0
    from scipy.ndimage import label
    lab, n = label(k, structure=np.ones((3, 3, 3), bool))
    keep = (np.bincount(lab.ravel(), minlength=n + 1) >= min_component)[lab] & k
    if not keep.any():
        return known.copy(), 0
    r = known.shape[0] // res
    return known & np.repeat(np.repeat(np.repeat(keep, r, 0), r, 1), r, 2), int(k.sum() - keep.sum())


def forbid_grid(grids, res=RES):
    """res^3 voxels LaS-Comp must leave empty (lascomp_p3): ALL the children are free | other | outside (proven empty
    or another object) and none is known."""
    return pool((grids["free"] | grids["other"] | grids["outside"]) & ~grids["known"], res, np.all)


def choose_view(cams):
    """index of the prep view with the largest visible area (cams.json visible_px; the first one on a tie)."""
    return int(np.argmax([c["visible_px"] for c in cams]))


def cond_image(prep, name, cond):
    """-> ((H, W, 4) uint8 RGBA, the kind used): gw_render falls back to gw while render_<name>.png is missing."""
    if cond == "gw_render" and not os.path.exists(os.path.join(prep, "views", f"render_{name}.png")):
        cond = "gw"
    return load_cond_rgba(prep, name, cond), cond


def score_rows(rows, n_known, tmax=1.0):
    """per-step [t, voxels, known missed, voxels in forbid] -> the orientation score and its two parts (means over
    the steps with t <= tmax, per known voxel; every step when none is that late), the mean number of predicted
    voxels and the number of steps counted."""
    a = np.asarray(rows, np.float64).reshape(-1, 4)
    late = a[a[:, 0] <= tmax]
    a = late if len(late) else a
    missed, spill = float(a[:, 2].mean() / n_known), float(a[:, 3].mean() / n_known)
    return {"score": missed + spill, "known_missed": missed, "spill": spill, "pred_voxels": float(a[:, 1].mean()),
            "steps_scored": int(len(a))}


def rank_probes(names, scores, top):
    """candidate names in their order (upright first) + {name: probe score} -> the `top` names with the lowest
    score; a tie keeps the earlier candidate."""
    return sorted(names, key=lambda n: scores[n])[:top]


def to_world(g, frame, M):
    """Gaussians in the generator cube (gen_io.from_trellis_gaussian) -> scene world, as trellis_complete.py with
    M for its Rz(yaw): q -> object cube p = M^T q -> world."""
    Rq2w = frame.R @ np.asarray(M, np.float64).T
    return {"xyz": (frame.centre + frame.scale * np.asarray(g["xyz"], np.float64) @ Rq2w.T).astype(np.float32),
            "scale": (frame.scale * np.asarray(g["scale"], np.float64)).astype(np.float32),
            "rotation": quat_mul(mat_to_quat(Rq2w), g["rotation"]).astype(np.float32),
            "opacity": np.asarray(g["opacity"], np.float32).reshape(-1),
            "f_dc": np.asarray(g["f_dc"], np.float32).reshape(-1, 3)}


def write_points_ply(path, xyz):
    """(N, 3) -> binary PLY point cloud (x, y, z float32), the layout LaS-Comp's loader reads."""
    from plyfile import PlyData, PlyElement
    v = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    v["x"], v["y"], v["z"] = np.asarray(xyz, np.float32).T
    PlyData([PlyElement.describe(v, "vertex")]).write(path)


# ---- LaS-Comp (torch, the clone) ----

def load_lascomp(root, ckpt):
    """-> (the authors' single-image script as a module, their pipeline on the GPU)."""
    os.environ.setdefault("SPCONV_ALGO", "native")
    os.environ.setdefault("SPARSE_BACKEND", "spconv")
    sys.path.insert(0, root)  # `trellis` = LaS-Comp's fork
    import run_lascomp_image_condition_single as las  # sets ATTN_BACKEND=xformers, CUDA_LAUNCH_BLOCKING=1
    os.environ.pop("CUDA_LAUNCH_BLOCKING", None)  # a debugging aid that only slows the sampling down
    import trellis
    if not os.path.abspath(trellis.__file__).startswith(os.path.abspath(root) + os.sep):
        raise RuntimeError(f"`trellis` is {trellis.__file__}, not the LaS-Comp clone {root}")
    return las, las.build_pipeline(ckpt)


class ProbeDone(Exception):
    """raised by StepScore after max_steps steps: ends a probe inside the authors' sampling loop."""


class StepScore:
    """sample_lascomp's step_callback: the decoded x0 before the replacement vs our voxels. max_steps: stop the
    sampling (ProbeDone) once that many steps are scored."""

    def __init__(self, known, forbid, max_steps=None):
        self.known, self.forbid, self.max_steps, self.rows = known, forbid, max_steps, []

    def __call__(self, t, pred_voxel):
        occ = pred_voxel[0, 0] > 0.5
        self.rows.append([t, int(occ.sum()), int((self.known & ~occ).sum()), int((occ & self.forbid).sum())])
        if self.max_steps and len(self.rows) >= self.max_steps:
            raise ProbeDone


@contextlib.contextmanager
def quiet(on=True):
    """the sampler prints 3 lines per step and a progress bar: keep them out of the job log."""
    if not on:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


@contextlib.contextmanager
def multi_image(pipeline, sampler, n, steps):
    """TRELLIS' multidiffusion multi-image mode on one sampler (a no-op for one image)."""
    if n == 1:
        yield
        return
    with pipeline.inject_sampler_multi_image(sampler, n, steps, mode="multidiffusion"):
        yield


def sample_structure(las, pipeline, cond, n_img, pts_q, forbid_q, enforce, args, max_steps=None):
    """one LaS-Comp sparse-structure run in the generator cube. pts_q: PLY path of the rotated partial. enforce:
    forbid_q is forced off (else only scored). max_steps: a probe, only the first steps of the schedule. -> coords
    (N, 4) int cuda (None for a probe), known (64^3 bool cuda), per-step rows."""
    import torch
    import torch.nn.functional as F
    from plyfile import PlyData
    xyz = las.load_points_from_ply(PlyData.read(pts_q), "custom", "none", yz_flip=False)
    ss, kept, _ = las.voxelize_unit_cube(xyz, resolution=RES, open_upper_bound=False)  # the authors' main()
    if kept.numel() < xyz.shape[0]:
        print(f"[WARN] {xyz.shape[0] - kept.numel()} / {xyz.shape[0]} partial points outside the cube", flush=True)
    mask_down = (F.avg_pool3d(ss.float().squeeze(0).unsqueeze(0), kernel_size=4, stride=4) > 0.0).float()
    known = ss[0].bool().cuda()
    if bool((known & forbid_q).any()):
        raise RuntimeError("a forbidden voxel holds a known one")
    scorer = StepScore(known, forbid_q, max_steps)
    params = {"step_callback": scorer}
    if enforce:
        params["forbid_voxel"] = forbid_q[None, None]
    torch.manual_seed(args.seed)
    n_steps = pipeline.sparse_structure_sampler_params["denoise"]["steps"]
    coords = None
    with quiet(not args.verbose), multi_image(pipeline, "sparse_structure_sampler", n_img, n_steps):
        try:  # caught inside the with: the multi-image hook is only undone on a normal exit
            coords = pipeline.lascomp_sample_sparse_structure(
                mask=mask_down.unsqueeze(0).cuda().float(), ss=ss.unsqueeze(0).cuda().float(),
                alpha_eta=args.alpha_eta, optimization_step=args.optimization_step, lr_sample=args.lr_sample,
                rescale_t=args.rescale_t, cond=cond, num_samples=1, sampler_params=params)
        except ProbeDone:
            pass
    return coords, known, scorer.rows


def run_one(run, las, pipeline, prep, out, frame, grids, cams, args, search_cache):
    import torch
    from gen_io import from_trellis_gaussian
    spec = RUNS[run]
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    rd = os.path.join(out, run + args.tag)
    inputs = os.path.join(rd, "inputs")
    os.makedirs(inputs, exist_ok=True)
    for f in ("failed.json", "lascomp.json", "gen_gs.npz", "steps.json"):  # no older result next to a failure
        if os.path.exists(os.path.join(rd, f)):
            os.remove(os.path.join(rd, f))

    # image(s): RGBA -> the pipeline's own preprocess (alpha bbox crop, 518 px, black background)
    names = [cams[choose_view(cams)]["name"]] if spec["views"] == "best" else [c["name"] for c in cams]
    images, kinds = [], []
    for name in names:
        rgba, kind = cond_image(prep, name, spec["cond"])
        Image.fromarray(rgba).save(os.path.join(inputs, f"image_{name}.png"))
        im = pipeline.preprocess_image(Image.fromarray(rgba, "RGBA"))
        im.save(os.path.join(inputs, f"image_{name}_518.png"))
        images.append(im)
        kinds.append(kind)
    with torch.no_grad():
        cond = pipeline.get_cond(images)
    cond["neg_cond"] = cond["neg_cond"][:1]

    # partial: the known voxel centres (stray voxels dropped), prep cube
    part, n_stray = partial_grid(grids["known"], args.min_component)
    pts = partial_points(part)
    write_points_ply(os.path.join(inputs, "partial.ply"), pts)
    forbid_p = forbid_grid(grids)
    n_known = int(pool(part, RES, np.any).sum())

    def structure(name, M, enforce=False, probe=False):
        tmp = os.path.join(inputs, f"partial_{name}.tmp.ply")
        write_points_ply(tmp, rotate_points(pts, M))
        forbid_q = torch.from_numpy(rotate_grid(forbid_p, M)).cuda()
        try:
            coords, known_q, rows = sample_structure(las, pipeline, cond, len(images), tmp, forbid_q, enforce, args,
                                                     args.probe_steps if probe else None)
        finally:
            os.remove(tmp)
        return coords, known_q, forbid_q, rows

    def full(name, enforce):
        """one full-schedule run -> occupancy (64^3 bool), forbidden grid (generator cube), stats, per-step rows."""
        ty = time.time()
        coords, known_q, forbid_q, rows = structure(name, mats[name], enforce=enforce)
        occ = torch.zeros((RES,) * 3, dtype=torch.bool, device="cuda")
        occ[coords[:, 1], coords[:, 2], coords[:, 3]] = True
        st = {**score_rows(rows, int(known_q.sum()), args.score_tmax), "voxels": int(occ.sum()),
              "final_known_missed": int((known_q & ~occ).sum()), "final_in_forbid": int((occ & forbid_q).sum()),
              "seconds": time.time() - ty}
        print(f"[{run}] full {name}{' with the forbidden voxels forced off' if enforce else ''}: score "
              f"{st['score']:.4f} (known missed {st['known_missed']:.4f}, in forbidden {st['spill']:.4f}), final "
              f"{st['voxels']} voxels ({st['final_known_missed']} / {int(known_q.sum())} known missed, "
              f"{st['final_in_forbid']} in forbidden), {st['seconds']:.0f} s", flush=True)
        return occ, forbid_q, st, rows

    up_cube = camera_up(frame, cams)
    tilts = choose_tilts(args.tilts, nearest_axis(up_cube))
    cands = orientations(args.yaws, tilts)
    mats = {name: M for name, _, _, M in cands}

    # orientation: searched with the stock sampler, once per image (lascomp_p3 takes lascomp_p2's)
    key = (tuple(kinds), tuple(names))
    if key in search_cache:
        search = search_cache[key]
        print(f"[{run}] orientation of {search['run']} reused (same image, stock sampler): {search['best']}",
              flush=True)
    else:
        print(f"[{run}] cameras' up in the cube {np.round(up_cube, 2).tolist()} (nearest axis "
              f"{nearest_axis(up_cube)}) -> tilts {' '.join(tilts)}: {len(cands)} candidates", flush=True)
        steps_log = {"columns": ["t", "pred_voxels", "known_missed", "in_forbidden"], "probe": {}, "full": {}}
        probes, full_names = {}, [c[0] for c in cands]
        if len(cands) > max(args.full_top, 4) and args.probe_steps > 0:  # probes: the first steps of the schedule
            tp = time.time()
            for name, tilt, yaw, M in cands:
                _, known_q, _, rows = structure(name, M, probe=True)
                probes[name] = {"tilt": tilt, "yaw": yaw, **score_rows(rows, int(known_q.sum()), args.score_tmax)}
                steps_log["probe"][name] = rows
                print(f"[{run}] probe {name}: score {probes[name]['score']:.4f} (known missed "
                      f"{probes[name]['known_missed']:.4f}, in forbidden {probes[name]['spill']:.4f})", flush=True)
            full_names = rank_probes(full_names, {n: p["score"] for n, p in probes.items()}, args.full_top)
            print(f"[{run}] {len(cands)} probes of {args.probe_steps} steps in {time.time() - tp:.0f} s -> full "
                  f"schedule for {' '.join(full_names)}", flush=True)
        fulls, best = {}, None
        for name in full_names:
            occ, _, fulls[name], steps_log["full"][name] = full(name, False)
            if best is None or fulls[name]["score"] < fulls[best[0]]["score"]:
                best = (name, occ)
        search = {"run": run + args.tag, "best": best[0], "occ": best[1], "probes": probes, "fulls": fulls,
                  "steps": steps_log}
        search_cache[key] = search
    name, occ, probes, fulls = search["best"], search["occ"], search["probes"], search["fulls"]
    steps_log = dict(search["steps"])
    tilt, yaw, M = next((c[1], c[2], c[3]) for c in cands if c[0] == name)
    write_points_ply(os.path.join(inputs, "partial_fed.ply"), rotate_points(pts, M))
    enforced, dropped = None, 0
    if spec["forbid"]:  # the kept orientation again, forbidden voxels forced off; the final structure is projected too
        occ, forbid_q, enforced, steps_log["enforced"] = full(name, True)
        dropped = int((occ & forbid_q).sum())
        occ = occ & ~forbid_q
    idx = occ.nonzero()
    if len(idx) == 0:
        raise RuntimeError("empty structure")
    coords = torch.cat([torch.zeros_like(idx[:, :1]), idx], 1).int()

    # structured latent on the kept structure -> Gaussians (generator cube) -> world
    torch.manual_seed(args.seed)
    with torch.no_grad(), quiet(not args.verbose), \
            multi_image(pipeline, "slat_sampler", len(images), pipeline.slat_sampler_params["steps"]):
        slat = pipeline.sample_slat(cond, coords, {} if args.slat_cfg is None else {"cfg_strength": args.slat_cfg})
        gs = pipeline.decode_slat(slat, formats=["gaussian"])["gaussian"][0]
    g = to_world(from_trellis_gaussian(gs), frame, M)
    np.savez_compressed(os.path.join(rd, "gen_gs.npz"), **g, coords64=idx.cpu().numpy(), rot=M,
                        yaw=np.float64(yaw), orientation=np.asarray(name))
    centres_q = (idx.cpu().numpy() + 0.5) / RES - 0.5
    write_points_ply(os.path.join(rd, "sparse_structure.ply"), unrotate_points(centres_q, M))
    with open(os.path.join(rd, "steps.json"), "w") as f:
        json.dump(steps_log, f)

    info = {"run": run + args.tag, "method": "LaS-Comp (image-conditioned, TRELLIS-image-large)", "cond": kinds[0],
            "views": names, "image_names": [c["image_name"] for c in cams if c["name"] in names],
            "partial": "centres of the prep known voxels (128^3) minus stray 64^3 components, prep cube",
            "partial_points": int(len(pts)), "known64": n_known, "stray64_dropped": n_stray,
            "min_component": args.min_component, "forbid64": int(forbid_p.sum()), "forbid_enforced": spec["forbid"],
            "orientation": name, "tilt": tilt, "yaw": yaw, "rot": np.asarray(M).tolist(),
            "camera_up_cube": up_cube.tolist(), "camera_up_axis": nearest_axis(up_cube), "tilts": tilts,
            "candidates": len(cands),
            "orientation_rule": "q = rot p, rot = Rz(yaw) T(tilt), tilt = our axis that is the generator's up; "
                                "score = mean over the steps with t <= score_tmax of (known missed + predicted in "
                                "forbidden) / known, on the x0 before the replacement; more than 4 candidates: "
                                "probes = the first probe_steps steps (stock sampler), the full_top best run in "
                                "full; the lowest full score is kept; forbid_enforced: that orientation is run "
                                "once more with the forbidden voxels forced off (enforced)",
            "orientation_from": search["run"], "probe_steps": args.probe_steps if probes else 0,
            "full_top": args.full_top, "score_tmax": args.score_tmax, "probes": probes, "full": fulls,
            "enforced": enforced, "voxels": int(len(idx)),
            "voxels_dropped_in_forbid": dropped, "gaussians": int(len(g["xyz"])), "seed": args.seed,
            "params": {"ss_steps": pipeline.sparse_structure_sampler_params["denoise"]["steps"],
                       "ss_cfg": pipeline.sparse_structure_sampler_params["denoise"]["cfg_strength"],
                       "slat_steps": pipeline.slat_sampler_params["steps"],
                       "slat_cfg": pipeline.slat_sampler_params["cfg_strength"] if args.slat_cfg is None
                       else args.slat_cfg, "rescale_t": args.rescale_t,
                       "alpha_eta": args.alpha_eta, "optimization_step": args.optimization_step,
                       "lr_sample": args.lr_sample},
            "seconds": time.time() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    with open(os.path.join(rd, "lascomp.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[{run}] kept {name}: {len(idx)} voxels ({dropped} dropped in forbidden) -> {len(g['xyz'])} Gaussians, "
          f"{info['seconds']:.0f} s, peak {info['peak_gb']:.1f} GB -> {rd}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="object dir: output/completion/complete_gen7/<name>/k<k>")
    ap.add_argument("--runs", nargs="+", default=["lascomp_p1", "lascomp_p2", "lascomp_p3"], choices=list(RUNS))
    ap.add_argument("--lascomp", default=LASCOMP, help="our patched LaS-Comp clone")
    ap.add_argument("--ckpt", default=None, help="TRELLIS-image-large dir whose pipeline.json lists "
                                                 "sparse_structure_encoder (default <lascomp>/ckpt/image-large)")
    ap.add_argument("--yaws", type=float, nargs="+", default=[0, 90, 180, 270], help="yaw candidates per tilt")
    ap.add_argument("--tilts", nargs="+", default=["auto"],
                    help="our axes that may become the generator's up: auto (the cameras' up: +z alone when the "
                         "prep frame is upright, else all six) | all | some of +z -z +x -x +y -y")
    ap.add_argument("--probe_steps", type=int, default=50,
                    help="orientation probe when there are more than 4 candidates: the first steps of the schedule "
                         "(0 = no probe: every candidate runs in full)")
    ap.add_argument("--tag", default="", help="appended to the run dir names")
    ap.add_argument("--full_top", type=int, default=2, help="candidates with the best probes that run in full")
    ap.add_argument("--score_tmax", type=float, default=0.9,
                    help="the orientation score counts the steps with t <= this (earlier x0 are empty or noise)")
    ap.add_argument("--min_component", type=int, default=8,
                    help="partial: known 64^3 voxels in a connected component smaller than this are not fed (stray "
                         "outliers; 1 = feed every known voxel)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rescale_t", type=float, default=3.0)       # the four LaS-Comp defaults
    ap.add_argument("--alpha_eta", type=float, default=0.1)
    ap.add_argument("--optimization_step", type=int, default=1)
    ap.add_argument("--lr_sample", type=float, default=1e-5)
    ap.add_argument("--slat_cfg", type=float, default=None,
                    help="structured-latent guidance (default: the authors' 1.0, chosen for meshes; TRELLIS' own "
                         "pipeline.json has 5.0): it only changes the appearance of the generated Gaussians")
    ap.add_argument("--load_only", action="store_true", help="smoke: load the pipeline, print its models, stop")
    ap.add_argument("--verbose", action="store_true", help="keep the sampler's per-step prints")
    args = ap.parse_args()
    ckpt = args.ckpt or os.path.join(args.lascomp, "ckpt", "image-large")

    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
    grids = load_grids(os.path.join(args.prep, "grids.npz"))
    with open(os.path.join(args.prep, "views", "cams.json")) as f:
        cams = json.load(f)

    t0 = time.time()
    las, pipeline = load_lascomp(args.lascomp, ckpt)
    import torch
    print(f"[INFO] LaS-Comp pipeline loaded in {time.time() - t0:.0f} s: {sorted(pipeline.models)}; "
          f"{torch.cuda.memory_allocated() / 2 ** 30:.1f} GB on {torch.cuda.get_device_name(0)}", flush=True)
    if args.load_only:
        return
    failed, search_cache = [], {}
    for run in args.runs:
        try:
            run_one(run, las, pipeline, args.prep, args.out, frame, grids, cams, args, search_cache)
        except Exception as e:  # one run failing does not stop the others
            traceback.print_exc()
            os.makedirs(os.path.join(args.out, run + args.tag), exist_ok=True)
            with open(os.path.join(args.out, run + args.tag, "failed.json"), "w") as f:
                json.dump({"run": run, "error": f"{type(e).__name__}: {e}"}, f, indent=1)
            failed.append(run)
            torch.cuda.empty_cache()
    if failed:
        print(f"[ERROR] failed runs: {' '.join(failed)}", flush=True)
        sys.exit(1)
    print(f"[INFO] lascomp OK: {' '.join(args.runs)}", flush=True)


if __name__ == "__main__":
    main()
