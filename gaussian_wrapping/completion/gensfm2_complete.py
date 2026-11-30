"""gen7 study, GenSfM arm (overlay env g7_gensfm): joint shape + camera generation from 2-4 masked views, and our
3D inside its appearance stage.

    python gaussian_wrapping/completion/gensfm2_complete.py --prep <prep dir> --out <object dir> \
        [--variants p1 p2 p3] [--seed 1] [--views 4] [--p3_views 4] [--p3_yaw 0] [--coords <coords64.npy>] [--tag _x]

(gensfm_complete.py in this folder is another agent's adapter of the same generator, written at the same time with
other conventions: runs / gensfm.json, p3 = pinned stage 1. This file follows the gen7 "variants" conventions.)

GenSfM (github.com/dotb1ue/GenSfm, weights dotblue/GenSfm; clone in $GENSFM_ROOT) is a TRELLIS-v1 fork. Stage 1
denoises a 16^3 structure latent jointly with one "UV volume" per view (for every voxel its pixel in that view) and
solves each camera (OpenCV world-to-camera + a full K normalised by the crop) by DLT from the decoded volumes. Stage 2
(structured latent) takes the 64^3 voxels, DINOv2 tokens and, per voxel, image features sampled at its projection
(uv = K [R|t] p, p = the voxel centre in the cube [-0.5, 0.5]^3, z up). One model load, then one dir
<out>/gensfm_<variant><tag> per variant:
  p1  views only, kind photo_vis (the photo cut by the object's visible mask)            -> gen_gs_raw.npz
  p2  views only, kind gw_render (the object alone rendered by our GW model; gw while
      views/render_<i>.png are missing)                                                  -> gen_gs_raw.npz
  p3  our 3D: stage 1 is skipped. Stage 2 gets OUR completed structure (<out>/rvg_p3/coords64.npy: (N, 3) voxel
      indices at 64^3 in the prep object cube; --coords) and OUR cameras mapped into that cube (cube_extrinsics,
      crop_intrinsics), so it only generates appearance and fine geometry in our frame   -> gen_gs.npz (world)
      Skipped (skipped.json, not a failure) while coords64.npy is missing. The prep cube is TRELLIS' cube up to a
      yaw about z: --p3_yaw (a multiple of 90) turns voxels and cameras into the cube at that yaw before sampling.
Views: at most 4 (the stage-1 checkpoint's view slots): select_views = the largest visible_px first, the others
farthest in azimuth about the object's up, fed by decreasing visible_px. Every view is cut by pad_crop to the square
GenSfM's own crop keeps (alpha bbox x 1.2 about its centre, transparent padding where it leaves the photo: GenSfM
refuses a crop the image border would shrink); the window GenSfM then cuts is read back from its own record
(fed_window), so the crop in photo pixels, hence K in its normalised convention, is exact.
p1 / p2 write gen_gs_raw.npz in GenSfM's data frame (cube, z up: up = (0, 0, 1)) with cam_c2w = the inverse of the
predicted world-to-camera matrices (same frame) and cam_names = the prep view names: register.py's camera prior.
Every variant keeps GenSfM's native files (gaussian.ply: its save_ply turns the data frame by PLY_T and writes log
scales / logit opacities; ply_to_data_frame undoes it and the run checks it against the npz; cameras.json; mesh.glb
unless --no_glb), inputs/<view>.png (the RGBA images fed), views_check.jpg (the result rendered by GenSfM's renderer
from the cameras used: predicted ones for p1 / p2, ours for p3; one titled column per view) and info.json (variant,
views, crop windows, samplers, seconds, peak GPU GB, counts, checks). A variant that fails writes failed.json and
does not stop the others (exit 1 at the end). --check: imports + CUDA + bundle files only (the job's first step).
"""
import argparse
import copy
import glob
import json
import os
import random
import shutil
import sys
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)  # frame.py, cond_views.py, gen_io.py only: gaussian_wrapping/ stays off the path
from cond_views import load_cond_rgba  # noqa: E402
from frame import ObjectFrame, mat_to_quat, quat_mul, rot_z  # noqa: E402
from gen_io import from_3dgs_ply, from_trellis_gaussian, save_raw  # noqa: E402

GENSFM_ROOT = os.environ.get("GENSFM_ROOT", "/leonardo_work/IscrC_EditGS/repos/gen7_ext/GenSfm")
HF_REPO_DIR = "models--dotblue--GenSfm"
VARIANTS = {"p1": {"kind": "photo_vis", "mode": "free"}, "p2": {"kind": "gw_render", "mode": "free"},
            "p3": {"kind": "gw_render", "mode": "ours"}}
PREFIX = "gensfm"
MAX_VIEWS = 4         # the stage-1 checkpoint's view slots (pipeline.json preprocessing.max_views)
CROP_RATIO = 1.2      # pipeline.json preprocessing.crop_size_ratio (checked against the bundle at run time)
ALPHA_FLOOR = 26      # alpha below 0.1 is set to 0: GenSfM's crop is the bbox of alpha > 0 (splat halos widen it)
MIN_ALPHA_PX = 256    # a view with less foreground is not fed
PAD_MARGIN = 2        # px of transparent canvas around the crop window (pad_crop)
PLY_T = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # Gaussian.save_ply: xyz_ply = PLY_T @ xyz
CHAIN_FILES = ("gen_gs.npz", "gen_gs_raw.npz", "register.json", "register_preview.jpg", "views_check.jpg", "info.json",
               "failed.json", "skipped.json", "inputs", "gaussian.ply", "mesh.glb", "cameras.json", "coords64.npy",
               "select", "model", "renders_labels")
BUNDLE_FILES = ["pipeline.json"] + [f"ckpts/{m}.{e}" for m in ("stage1_joint", "stage2_slat", "ss_decoder", "uv_decoder",
                                                               "slat_decoder_gs", "slat_decoder_mesh", "slat_encoder")
                                    for e in ("json", "safetensors")]


# ------------------------------------------------------------------------------------------- views (CPU)
def view_azimuths(c2ws, frame):
    """azimuth (deg) of every camera centre about the object's up (z of the object cube), 0 = the cube's x."""
    p = frame.to_obj(np.asarray(c2ws, np.float64)[:, :3, 3])
    return np.degrees(np.arctan2(p[:, 1], p[:, 0]))


def angle_gap(a, b):
    """|a - b| on the circle, deg in [0, 180]."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def select_views(visible_px, azimuth, n=MAX_VIEWS, min_frac=0.25):
    """Indices of at most n views, the largest visible_px first: the first one has the largest visible_px, every
    next one is the view farthest in azimuth from the ones taken (ties: the larger visible_px) among the views with
    visible_px >= min_frac x the largest; views below that only fill up when too few pass. Views with visible_px
    <= 0 are never taken. Returned by decreasing visible_px (GenSfM's view slots are ordered)."""
    px, az = np.asarray(visible_px, np.float64), np.asarray(azimuth, np.float64)
    order = [int(i) for i in np.argsort(-px, kind="stable") if px[i] > 0]
    if not order:
        return []
    pool = [i for i in order if px[i] >= min_frac * px[order[0]]]
    chosen = [pool[0]]
    while len(chosen) < min(n, len(pool)):
        rest = [i for i in pool if i not in chosen]
        gap = [min(angle_gap(az[i], az[j]) for j in chosen) for i in rest]
        chosen.append(rest[int(np.argmax(np.round(gap, 6)))])  # rest is by decreasing visible_px: first max wins
    chosen += [i for i in order if i not in chosen][:max(0, n - len(chosen))]
    return sorted(chosen, key=lambda i: (-px[i], i))


def clean_rgba(rgba, floor=ALPHA_FLOOR):
    """(H, W, 4) uint8 with the pixels of alpha < floor set to 0 (colour too)."""
    out = np.array(rgba, np.uint8)
    out[out[..., 3] < floor] = 0
    return out


def crop_bbox(alpha, ratio=CROP_RATIO, allow_padding=False):
    """GenSfM's crop of an alpha map (H, W) (trellis/datasets/components.py ImageConditionedMixin.get_crop_bbox for a
    float ratio): the square of half side round(ratio x half the longer side of the bbox of alpha > 0) about the
    bbox centre; without padding the half side is cut to what fits in the image. -> (left, top, right, bottom)."""
    alpha = np.asarray(alpha)
    height, width = alpha.shape
    ys, xs = alpha.nonzero()
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cx, cy = int(round((x0 + (x1 + 1)) / 2)), int(round((y0 + (y1 + 1)) / 2))
    hsize = int(round(0.5 * max(x1 - x0 + 1, y1 - y0 + 1) * ratio))
    if not allow_padding:
        hsize = min(hsize, min(cx, cy, width - cx, height - cy))
        left, top = max(0, min(cx - hsize, width - 2 * hsize)), max(0, min(cy - hsize, height - 2 * hsize))
    else:
        left, top = cx - hsize, cy - hsize
    return left, top, left + 2 * hsize, top + 2 * hsize


def pad_crop(rgba, ratio=CROP_RATIO, margin=PAD_MARGIN):
    """(H, W, 4) uint8 -> (canvas (S, S, 4), (left, top) of the canvas in photo pixels): the padded crop_bbox window
    of the view plus `margin` px on every side, transparent where it leaves the photo. GenSfM's unpadded crop of
    this canvas then has the full ratio x bbox side (the margin absorbs its centre rounding): fed_window composes
    the two."""
    rgba = np.asarray(rgba, np.uint8)
    left, top, right, bottom = crop_bbox(rgba[..., 3], ratio, allow_padding=True)
    left, top, right, bottom = left - margin, top - margin, right + margin, bottom + margin
    side = right - left
    canvas = np.zeros((side, side, 4), np.uint8)
    H, W = rgba.shape[:2]
    x0, y0, x1, y1 = max(left, 0), max(top, 0), min(right, W), min(bottom, H)
    canvas[y0 - top:y1 - top, x0 - left:x1 - left] = rgba[y0:y1, x0:x1]
    return canvas, (left, top)


def fed_window(origin, crop):
    """origin = pad_crop's (left, top); crop = GenSfM's crop of the canvas (left, top, right, bottom: crop_bbox
    without padding, or the pipeline's own record) -> (left, top, side) in photo pixels of the square that becomes
    the 518 px network input: u = (x - left) / side, v = (y - top) / side."""
    l, t, r, b = [int(v) for v in crop]
    if r - l != b - t or r <= l:
        raise ValueError(f"crop {crop} is not a square")
    return origin[0] + l, origin[1] + t, r - l


def crop_intrinsics(K, win):
    """pixel K of the photo -> K of its fed_window normalised by the window side (u, v in [0, 1], origin top left),
    GenSfM's intrinsics convention (components.crop_image on K / (W, H))."""
    left, top, side = win
    N = np.array([[1.0 / side, 0.0, -left / side], [0.0, 1.0 / side, -top / side], [0.0, 0.0, 1.0]])
    return N @ np.asarray(K, np.float64)


def photo_intrinsics(Kn, win):
    """inverse of crop_intrinsics: a normalised crop K (e.g. GenSfM's prediction) -> pixel K of the photo."""
    left, top, side = win
    M = np.array([[side, 0.0, left], [0.0, side, top], [0.0, 0.0, 1.0]])
    return M @ np.asarray(Kn, np.float64)


# ------------------------------------------------------------------------------------------- frames (CPU)
def cube_extrinsics(c2w, frame, yaw=0.0):
    """OpenCV world c2w -> (4, 4) OpenCV world-to-camera of the same camera in the generator cube at yaw (q = Rz(yaw)
    p, p = the prep object cube), in cube units: x_cam / frame.scale = E @ (q, 1)."""
    c2w = np.asarray(c2w, np.float64)
    E = np.eye(4)
    E[:3, :3] = c2w[:3, :3].T @ frame.R @ rot_z(yaw).T
    E[:3, 3] = c2w[:3, :3].T @ (frame.centre - c2w[:3, 3]) / frame.scale
    return E


def w2c_to_c2w(extrinsics):
    """(n, 4, 4) world-to-camera -> camera-to-world."""
    return np.linalg.inv(np.asarray(extrinsics, np.float64))


def quarter_turns(yaw):
    """yaw (deg) -> k with yaw = 90 k (mod 360); ValueError otherwise."""
    k = int(round(float(yaw) / 90.0))
    if abs(float(yaw) - 90.0 * k) > 1e-6:
        raise ValueError(f"yaw {yaw}: only multiples of 90 deg keep the voxel grid")
    return k % 4


def rot90_coords(coords, yaw, res=64):
    """(N, 3) voxel indices of the cube p -> indices of the same voxels in the cube q = Rz(yaw) p, yaw a multiple of
    90 deg (voxel i is centred at (i + 0.5) / res - 0.5, so -x is index res - 1 - i)."""
    c = np.array(coords, np.int64)
    for _ in range(quarter_turns(yaw)):
        c = np.stack([res - 1 - c[:, 1], c[:, 0], c[:, 2]], 1)  # (qx, qy) = (-py, px)
    return c


def check_coords(coords, res=64):
    """coords64.npy content -> unique (N, 3) int64 indices in [0, res)."""
    c = np.asarray(coords)
    if c.ndim != 2 or c.shape[1] != 3 or len(c) == 0:
        raise ValueError(f"coords: shape {c.shape}, expected (N, 3) with N > 0")
    if c.dtype.kind not in "iu":
        if not np.allclose(c, np.round(c)):
            raise ValueError("coords: not integer voxel indices")
        c = np.round(c)
    c = c.astype(np.int64)
    if c.min() < 0 or c.max() >= res:
        raise ValueError(f"coords: indices in [{c.min()}, {c.max()}], expected [0, {res})")
    return np.unique(c, axis=0)


def project_uv(coords, E, Kn, res=64):
    """numpy twin of GenSfM's _make_sparse_uvs_from_pose (before its clamp to [0, 1]): voxel centres
    (idx + 0.5) / res - 0.5 through Kn @ E[:3] -> (uv (N, 2) in crop units, depth (N,) in cube units)."""
    p = (np.asarray(coords, np.float64) + 0.5) / res - 0.5
    E = np.asarray(E, np.float64)
    x = (p @ E[:3, :3].T + E[:3, 3]) @ np.asarray(Kn, np.float64).T
    return x[:, :2] / x[:, 2:3], x[:, 2]


def uv_cover(uv, depth, alpha, grid=64):
    """Frame check of p3 for one view; alpha (S, S) = the fed crop's alpha. Fractions -> {in_front: voxels with
    depth > 0; in_frame: of those, uv inside [0, 1)^2; on_alpha: voxels that land on alpha > 0; alpha_hit: cells of a
    grid^2 raster with alpha > 0 that hold a voxel}. A complete structure in the right frame covers the silhouette
    (alpha_hit ~ 1) and mostly stays on it (on_alpha high)."""
    alpha = np.asarray(alpha) > 0
    S = alpha.shape[0]
    front = depth > 0
    inside = front & (uv >= 0).all(1) & (uv < 1).all(1)
    px = np.clip((uv[inside] * S).astype(int), 0, S - 1)
    on = alpha[px[:, 1], px[:, 0]]
    cell = np.zeros((grid, grid), bool)
    c = np.clip((uv[inside] * grid).astype(int), 0, grid - 1)
    cell[c[:, 1], c[:, 0]] = True
    ys, xs = np.nonzero(alpha)
    a_cell = np.zeros((grid, grid), bool)
    a_cell[np.clip(ys * grid // S, 0, grid - 1), np.clip(xs * grid // S, 0, grid - 1)] = True
    n = max(len(uv), 1)
    return {"in_front": float(front.sum() / n), "in_frame": float(inside.sum() / max(int(front.sum()), 1)),
            "on_alpha": float(on.sum() / n), "alpha_hit": float((cell & a_cell).sum() / max(int(a_cell.sum()), 1))}


def ply_to_data_frame(d):
    """from_3dgs_ply(gaussian.ply) -> the same Gaussians in GenSfM's data frame (z up, the cameras' frame): undoes
    Gaussian.save_ply's default transform (xyz_ply = PLY_T @ xyz, R_ply = PLY_T @ R)."""
    out = dict(d)
    out["xyz"] = np.asarray(d["xyz"], np.float64) @ PLY_T  # PLY_T^T @ x, row form
    q = np.asarray(d["rotation"], np.float64)
    out["rotation"] = quat_mul(mat_to_quat(PLY_T.T), q / np.linalg.norm(q, axis=1, keepdims=True))
    return out


def raw_gap(a, b):
    """max abs difference per array between two Gaussian dicts of the same order (rotation: 1 - |q_a . q_b|)."""
    n = len(a["xyz"])
    gap = {k: float(np.abs(np.asarray(a[k], np.float64).reshape(n, -1) - np.asarray(b[k], np.float64).reshape(n, -1)).max())
           for k in ("xyz", "scale", "opacity", "f_dc")}
    qa, qb = np.asarray(a["rotation"], np.float64), np.asarray(b["rotation"], np.float64)
    qa, qb = qa / np.linalg.norm(qa, axis=1, keepdims=True), qb / np.linalg.norm(qb, axis=1, keepdims=True)
    gap["rotation"] = float((1.0 - np.abs((qa * qb).sum(1))).max())
    return gap


def to_world(g, frame, yaw=0.0):
    """Gaussians in the generator cube q (= Rz(yaw) p, p the prep object cube) -> the scene's world frame: the five
    gen_gs.npz arrays (float32)."""
    Rq2w = frame.R @ rot_z(yaw).T
    return {"xyz": (frame.centre + frame.scale * np.asarray(g["xyz"], np.float64) @ Rq2w.T).astype(np.float32),
            "scale": (frame.scale * np.asarray(g["scale"], np.float64)).astype(np.float32),
            "rotation": quat_mul(mat_to_quat(Rq2w), g["rotation"]).astype(np.float32),
            "opacity": np.asarray(g["opacity"], np.float32).reshape(-1),
            "f_dc": np.asarray(g["f_dc"], np.float32).reshape(-1, 3)}


def default_weights():
    """the GenSfM bundle dir: $GENSFM_WEIGHTS, else the newest dotblue/GenSfm snapshot in $HF_HOME (else the hub id)."""
    if os.environ.get("GENSFM_WEIGHTS"):
        return os.environ["GENSFM_WEIGHTS"]
    hf = os.environ.get("HF_HOME", "/leonardo_work/IscrC_EditGS/tmp_amazzucc/hf_cache")
    snaps = sorted(glob.glob(os.path.join(hf, "hub", HF_REPO_DIR, "snapshots", "*", "pipeline.json")))
    return os.path.dirname(snaps[-1]) if snaps else "dotblue/GenSfm"


def missing_bundle_files(weights):
    return [f for f in BUNDLE_FILES if not os.path.isfile(os.path.join(weights, f))]


def find_coords(root, explicit=None):
    """-> (path or None, note): --coords, else <object dir>/rvg_p3/coords64.npy."""
    path = explicit or os.path.join(root, "rvg_p3", "coords64.npy")
    return (path, "") if os.path.exists(path) else (None, f"{path} is missing (written by the rvg_p3 run)")


# ------------------------------------------------------------------------------------------- inputs
def prepare_inputs(prep, frame, variant, n_views, out):
    """Select, cut and save the views of a variant. -> (kind fed, [{name, c2w, K, W, H, visible_px, azimuth,
    alpha_px, path, origin (pad_crop), alpha (canvas)}]); writes <out>/inputs/<name>.png."""
    with open(os.path.join(prep, "views", "cams.json")) as f:
        cams = json.load(f)
    kind = VARIANTS[variant]["kind"]
    if kind == "gw_render" and not all(os.path.exists(os.path.join(prep, "views", f"render_{c['name']}.png")) for c in cams):
        kind = "gw"
    rgba = [clean_rgba(load_cond_rgba(prep, c["name"], kind)) for c in cams]
    fg = [int((a[..., 3] > 0).sum()) for a in rgba]
    az = view_azimuths([c["c2w"] for c in cams], frame)
    px = [c.get("visible_px", n) if n >= MIN_ALPHA_PX else 0 for c, n in zip(cams, fg)]
    views = []
    for i in select_views(px, az, n_views):
        canvas, origin = pad_crop(rgba[i])
        path = os.path.join(out, "inputs", f"{cams[i]['name']}.png")
        Image.fromarray(canvas).save(path)
        views.append({**{k: cams[i][k] for k in ("name", "c2w", "K", "W", "H")}, "visible_px": int(px[i]),
                      "azimuth": float(az[i]), "alpha_px": fg[i], "path": path, "origin": origin,
                      "alpha": canvas[..., 3]})
    if len(views) < 2:
        raise RuntimeError(f"{len(views)} usable views (GenSfM needs at least 2 with >= {MIN_ALPHA_PX} foreground px)")
    return kind, views


# ------------------------------------------------------------------------------------------- model (GPU)
def use_gensfm(root):
    """`trellis` = GenSfM's package (not this repo's TRELLIS/ submodule)."""
    sys.path[:] = [p for p in sys.path if os.path.abspath(p) != os.path.join(REPO, "TRELLIS")]
    sys.path.insert(0, os.path.abspath(root))
    os.environ.setdefault("SPCONV_ALGO", "native")


def gpu_check(root, weights):
    """The job's first step: the imports the run needs (the CUDA extensions too), a CUDA device, the bundle files and
    the DINOv2 hub cache. -> list of problems (empty = fine)."""
    use_gensfm(root)
    problems = []
    import torch
    print(f"[CHECK] torch {torch.__version__} cuda {torch.version.cuda} available {torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        problems.append("no CUDA device")
    else:
        print(f"[CHECK] {torch.cuda.get_device_name(0)}", flush=True)
    for mod in ("spconv.pytorch", "diff_gaussian_rasterization", "nvdiffrast.torch", "trellis.pipelines.gensfm",
                "trellis.evaluators.flow_matching.sparse_flow_matching", "trellis.utils.postprocessing_utils",
                "trellis.utils.render_utils", "trellis.renderers.gaussian_render"):
        try:
            __import__(mod)
            print(f"[CHECK] import {mod}: ok", flush=True)
        except Exception as e:
            problems.append(f"import {mod}: {type(e).__name__}: {e}")
    if torch.cuda.is_available():
        try:  # one sparse convolution and one SDPA call on the GPU
            import spconv.pytorch as spconv
            x = spconv.SparseConvTensor(torch.randn(8, 4).cuda(), torch.tensor([[0, i, i, i] for i in range(8)]).int().cuda(),
                                        [16, 16, 16], 1)
            spconv.SubMConv3d(4, 4, 3).cuda()(x)
            torch.nn.functional.scaled_dot_product_attention(*[torch.randn(1, 2, 8, 16).cuda().half()] * 3)
            print("[CHECK] spconv + SDPA on the GPU: ok", flush=True)
        except Exception as e:
            problems.append(f"GPU op: {type(e).__name__}: {e}")
    miss = missing_bundle_files(weights)
    print(f"[CHECK] bundle {weights}: {'ok' if not miss else 'missing ' + ' '.join(miss)}", flush=True)
    problems += [f"bundle file {m}" for m in miss]
    hub = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    ckpt = os.path.join(torch.hub.get_dir(), "checkpoints", "dinov2_vitl14_reg4_pretrain.pth")
    for p in (hub, ckpt):
        print(f"[CHECK] {p}: {'ok' if os.path.exists(p) else 'MISSING'}", flush=True)
        problems += [] if os.path.exists(p) else [f"DINOv2 cache {p}"]
    return problems


def load_evaluator(weights, inputs, workdir, steps=None):
    """GenSfMPipeline.run's setup, done once: -> (pipeline, evaluator with the six models + DINOv2 on the GPU, the
    evaluator options). `inputs` (an InputViews) only feeds the evaluator's unused dataloader."""
    from trellis import evaluators
    from trellis.pipelines.gensfm import NATIVE_INFERENCE_OPTIONS, GenSfMPipeline
    pipe = GenSfMPipeline.from_pretrained(weights).cuda()
    options = copy.deepcopy(pipe.inference)
    options.update(NATIVE_INFERENCE_OPTIONS)
    if steps is not None:
        for key in ("ssuv_sampler_args", "slat_sampler_args"):
            options[key]["params"]["steps"] = steps
    ev = evaluators.VisualImageConditionedMultiPoseSparseFlowMatchingEvaluator(
        pipe.model_cfgs, inputs, output_dir=workdir, **options)
    for m in ev.models.values():
        m.eval()
    ev._init_image_cond_model()
    return pipe, ev, options


def seed_all(seed):
    """the seeding of trellis.pipelines.gensfm.reconstruct."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_free(ev, inputs, seed):
    """the authors' reconstruct (stage 1 + pose solve + stage 2), untouched; the 64^3 structure it builds is caught
    on the way. -> (outputs {gaussian, mesh}, extrinsics (V, 4, 4) w2c, intrinsics (V, 3, 3) normalised, coords)."""
    from trellis.pipelines.gensfm import reconstruct
    seen, orig = {}, ev._make_randn_sparse_latent_from_ss

    def capture(ss):
        x = orig(ss)
        seen["coords"] = x.coords[:, 1:].detach().cpu().numpy()
        return x
    ev._make_randn_sparse_latent_from_ss = capture
    try:
        outputs, extr, intr = reconstruct(ev, inputs, seed)
    finally:
        del ev._make_randn_sparse_latent_from_ss
    return outputs, extr, intr, seen["coords"]


def run_ours(ev, inputs, coords, extr, intr, seed):
    """Stage 2 alone, as reconstruct calls it, on OUR structure and cameras: coords (N, 3) voxel indices in the
    generator cube, extr (V, 4, 4) world-to-camera in that cube, intr (V, 3, 3) normalised by the fed crop."""
    import torch
    seed_all(seed)
    res = ev.models["slat_denoiser"].resolution
    c = torch.as_tensor(coords, dtype=torch.long, device=ev.device)
    ss = torch.zeros((1, 1, res, res, res), dtype=torch.int32, device=ev.device)
    ss[0, 0, c[:, 0], c[:, 1], c[:, 2]] = 1
    condition = inputs.condition[None].to(ev.device)
    with torch.no_grad():
        noise = ev._make_randn_sparse_latent_from_ss(ss)
        uvs = ev._make_sparse_uvs_from_pose(noise, extr[None], intr[None])
        return ev._sample_slat(cond=condition, noise=noise, uvs=uvs)


def views_check(gs, inputs, names, extr, intr, path, cams):
    """The result rendered by GenSfM's Gaussian renderer from the cameras used (extr, intr) against the 518 px
    inputs. -> per-view silhouette IoU (render: accumulated alpha > 0.5, from a white-colour pass on black);
    path: one titled column per view, the input above its render."""
    import torch
    from trellis.utils import render_utils
    opt = {"resolution": 518, "bg_color": (0, 0, 0), "near": 0.05, "far": 50.0}
    with torch.no_grad():
        col = render_utils.render_frames(gs, list(extr), list(intr), opt, verbose=False)["color"]
        acc = render_utils.render_frames(gs, list(extr), list(intr), opt, verbose=False,
                                         colors_overwrite=torch.ones_like(gs.get_xyz))["color"]
    ious, cols = [], []
    for rgba, c, a in zip(inputs.rgba, col, acc):
        rgba = (rgba.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        fed, m = rgba[..., 3] > 127, a[..., 0] > 127
        ious.append(float((fed & m).sum() / max(int((fed | m).sum()), 1)))
        shown = (rgba[..., :3] * (rgba[..., 3:] / 255.0)).astype(np.uint8)
        cols.append(Image.fromarray(np.concatenate([shown, c], 0)).resize((259, 518)))
    bar = 30
    sheet = Image.new("RGB", (259 * len(cols), 518 + bar), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (c, n, iou) in enumerate(zip(cols, names, ious)):
        sheet.paste(c, (259 * i, bar))
        draw.text((259 * i + 4, 2), f"view {n}: input fed (top)", fill=(0, 0, 0))
        draw.text((259 * i + 4, 15), f"result, {cams} camera (bottom) IoU {iou:.2f}", fill=(0, 0, 0))
    sheet.save(path, quality=90)
    return ious


def save_native(out, outputs, extr, intr, views, wins, glb):
    """GenSfM's own files: gaussian.ply (save_ply, frame turned by PLY_T), cameras.json (example_multi_image.py's
    fields + the prep view names and crop windows), mesh.glb (to_glb; `glb` False or a failure: skipped).
    -> note on the GLB."""
    import torch
    outputs["gaussian"][0].save_ply(os.path.join(out, "gaussian.ply"))
    k, e = intr.detach().cpu().numpy(), extr.detach().cpu().numpy()
    with open(os.path.join(out, "cameras.json"), "w") as f:
        json.dump({"convention": "OpenCV world-to-camera; normalized complete K; data coordinates are Z-up",
                   "intrinsics": k.tolist(), "extrinsics": e.tolist(), "names": [v["name"] for v in views],
                   "crop_window_photo_px": [list(w) for w in wins],
                   "intrinsics_photo_px": [photo_intrinsics(a, w).tolist() for a, w in zip(k, wins)],
                   "data_to_ply": PLY_T.tolist()}, f, indent=1)
    if not glb:
        return "not requested"
    if not outputs.get("mesh"):
        return "no mesh output"
    try:
        from trellis.utils import postprocessing_utils
        with torch.enable_grad():
            mesh = postprocessing_utils.to_glb(outputs["gaussian"][0], outputs["mesh"][0], simplify=0.95,
                                               texture_size=1024, verbose=False)
        mesh.export(os.path.join(out, "mesh.glb"))
        return "ok"
    except Exception as e:  # the GLB is a by-product: the Gaussians are the result
        traceback.print_exc()
        torch.cuda.empty_cache()
        return f"failed ({type(e).__name__}: {e})"


def git_head(root):
    try:
        with open(os.path.join(root, ".git", "HEAD")) as f:
            head = f.read().strip()
        if head.startswith("ref: "):
            with open(os.path.join(root, ".git", head[5:])) as f:
                return f.read().strip()
        return head
    except OSError:
        return "unknown"


# ---------------------------------------------------------------------------------------------------- runs
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep")
    ap.add_argument("--out", help="object dir: output/completion/complete_gen7/<name>/k<k>")
    ap.add_argument("--variants", nargs="+", default=["p1", "p2", "p3"], choices=list(VARIANTS))
    ap.add_argument("--gensfm", default=GENSFM_ROOT, help="GenSfM clone")
    ap.add_argument("--weights", default=None, help="bundle dir (pipeline.json + ckpts/); default: default_weights()")
    ap.add_argument("--seed", type=int, default=1, help="the authors' default")
    ap.add_argument("--steps", type=int, default=None, help="override both samplers' steps (bundle: 25)")
    ap.add_argument("--views", type=int, default=MAX_VIEWS, help="p1 / p2: views fed (the checkpoint takes 2-4)")
    ap.add_argument("--p3_views", type=int, default=4, help="p3: views fed to stage 2 (mean over views: up to 8)")
    ap.add_argument("--p3_yaw", type=float, default=0.0, help="p3: generator cube = prep cube turned by this (k x 90)")
    ap.add_argument("--coords", default=None, help="p3: coords64.npy (default <out>/rvg_p3/coords64.npy)")
    ap.add_argument("--tag", default="", help="suffix of the run dirs")
    ap.add_argument("--no_glb", action="store_true", help="skip mesh.glb (texture baking: the slowest step)")
    ap.add_argument("--workdir", default=None, help="scratch dir of the evaluator (default: $TMPDIR/gensfm_eval)")
    ap.add_argument("--check", action="store_true", help="imports + CUDA + bundle files, then exit")
    args = ap.parse_args()
    weights = args.weights or default_weights()
    if args.check:
        problems = gpu_check(args.gensfm, weights)
        sys.exit("[CHECK] FAILED:\n  " + "\n  ".join(problems) if problems else print("[CHECK] GenSfM env OK"))
    if not args.prep or not args.out:
        ap.error("--prep and --out are required")
    prep, root = os.path.abspath(args.prep), os.path.abspath(args.out)
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    workdir = args.workdir or os.path.join(os.environ.get("TMPDIR", "/tmp"), "gensfm_eval")
    quarter_turns(args.p3_yaw)

    use_gensfm(args.gensfm)
    import torch
    from trellis.pipelines.gensfm import InputViews
    state = {}

    def evaluator(inputs):
        if not state:
            t = time.time()
            os.makedirs(workdir, exist_ok=True)
            state["pipe"], state["ev"], state["options"] = load_evaluator(weights, inputs, workdir, args.steps)
            pre = state["pipe"].preprocessing
            if abs(pre["crop_size_ratio"] - CROP_RATIO) > 1e-9:
                raise RuntimeError(f"bundle crop_size_ratio {pre['crop_size_ratio']} != {CROP_RATIO} (pad_crop)")
            state["load_s"] = time.time() - t
            print(f"[INFO] GenSfM models loaded in {state['load_s']:.0f} s from {weights}", flush=True)
        return state["ev"]

    failed, skipped = [], []
    for variant in args.variants:
        run, mode = f"{PREFIX}_{variant}{args.tag}", VARIANTS[variant]["mode"]
        out = os.path.join(root, run)
        try:
            for stale in CHAIN_FILES:
                p = os.path.join(out, stale)
                shutil.rmtree(p) if os.path.isdir(p) else (os.remove(p) if os.path.exists(p) else None)
            os.makedirs(os.path.join(out, "inputs"))
            coords = coords_path = None
            if mode == "ours":
                coords_path, note = find_coords(root, args.coords)
                if coords_path is None:
                    with open(os.path.join(out, "skipped.json"), "w") as f:
                        json.dump({"variant": variant, "reason": note}, f, indent=1)
                    skipped.append(variant)
                    print(f"[SKIP] {run}: {note}", flush=True)
                    continue
                coords = check_coords(np.load(coords_path))
            n_views = min(args.p3_views, 8) if mode == "ours" else min(args.views, MAX_VIEWS)
            kind, views = prepare_inputs(prep, frame, variant, n_views, out)
            inputs = InputViews([v["path"] for v in views], CROP_RATIO, False)
            wins = [fed_window(v["origin"], r["crop_pixels"]) for v, r in zip(views, inputs.records)]
            ev = evaluator(inputs)
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            names = [v["name"] for v in views]
            info = {"variant": variant, "run": run, "mode": mode, "kind": kind,
                    "kind_requested": VARIANTS[variant]["kind"], "views": names, "seed": args.seed,
                    "visible_px": [v["visible_px"] for v in views], "azimuth": [v["azimuth"] for v in views],
                    "alpha_px": [v["alpha_px"] for v in views], "crop_window_photo_px": [list(w) for w in wins],
                    "crop_ratio": CROP_RATIO, "weights": weights, "gensfm": os.path.abspath(args.gensfm),
                    "gensfm_commit": git_head(args.gensfm), "torch": torch.__version__,
                    "attn_backend": os.environ.get("ATTN_BACKEND", "default"), "seconds_model_load": state["load_s"]}
            if mode == "free":
                outputs, extr, intr, coords_gen = run_free(ev, inputs, args.seed)
                gs = outputs["gaussian"][0]
                c2w = w2c_to_c2w(extr.detach().cpu().numpy())
                raw = save_raw(os.path.join(out, "gen_gs_raw.npz"), **from_trellis_gaussian(gs), cam_c2w=c2w,
                               cam_names=names)
                np.save(os.path.join(out, "coords64.npy"), coords_gen.astype(np.int16))
                kp = [photo_intrinsics(k, w) for k, w in zip(intr.detach().cpu().numpy(), wins)]
                info.update({"frame": "GenSfM data frame (cube [-0.5, 0.5]^3, z up); cam_c2w in the same frame",
                             "voxels": int(len(coords_gen)), "gaussians": int(len(raw["xyz"])),
                             "pred_focal_px": [[float(k[0, 0]), float(k[1, 1])] for k in kp],
                             "our_focal_px": [[float(v["K"][0][0]), float(v["K"][1][1])] for v in views],
                             "pred_cam_distance": [float(np.linalg.norm(c[:3, 3])) for c in c2w]})
                cams_used = "predicted"
            else:
                yaw = float(args.p3_yaw)
                res = ev.models["slat_denoiser"].resolution
                if res != 64:
                    raise RuntimeError(f"stage-2 resolution {res}: coords64.npy is a 64^3 grid")
                coords_gen = rot90_coords(coords, yaw, res)
                E = np.stack([cube_extrinsics(v["c2w"], frame, yaw) for v in views])
                Kn = np.stack([crop_intrinsics(v["K"], w) for v, w in zip(views, wins)])
                cover = [uv_cover(*project_uv(coords_gen, e, k, res), v["alpha"][s[1]:s[3], s[0]:s[2]])
                         for e, k, v, s in zip(E, Kn, views, [r["crop_pixels"] for r in inputs.records])]
                if min(c["in_front"] for c in cover) < 1.0:
                    raise RuntimeError(f"voxels behind a camera: {cover}")
                extr = torch.tensor(E, dtype=torch.float32, device=ev.device)
                intr = torch.tensor(Kn, dtype=torch.float32, device=ev.device)
                outputs = run_ours(ev, inputs, coords_gen, extr, intr, args.seed)
                gs = outputs["gaussian"][0]
                raw = from_trellis_gaussian(gs)
                np.savez_compressed(os.path.join(out, "gen_gs.npz"), **to_world(raw, frame, yaw),
                                    coords64=coords_gen.astype(np.int16), yaw=np.float64(yaw))
                info.update({"frame": "scene world frame (no registration)", "coords": coords_path, "yaw": yaw,
                             "voxels": int(len(coords_gen)), "gaussians": int(len(raw["xyz"])), "uv_cover": cover,
                             "uv_on_alpha_mean": float(np.mean([c["on_alpha"] for c in cover])),
                             "uv_alpha_hit_mean": float(np.mean([c["alpha_hit"] for c in cover]))})
                if info["uv_alpha_hit_mean"] < 0.5:
                    print(f"[WARN] {run}: our voxels cover only {info['uv_alpha_hit_mean']:.2f} of the input "
                          "silhouettes: check the frame / yaw", flush=True)
                cams_used = "our"
            info["seconds_generate"] = time.time() - t0
            info["glb"] = save_native(out, outputs, extr, intr, views, wins, not args.no_glb)
            info["ply_vs_npz_max_abs"] = raw_gap(ply_to_data_frame(from_3dgs_ply(os.path.join(out, "gaussian.ply"))), raw)
            try:
                ious = views_check(gs, inputs, names, extr, intr, os.path.join(out, "views_check.jpg"), cams_used)
                info.update({"view_iou": ious, "view_iou_mean": float(np.mean(ious)), "view_iou_cameras": cams_used})
            except Exception as e:  # a check, not the result
                traceback.print_exc()
                info["view_iou_error"] = f"{type(e).__name__}: {e}"
            info.update({"ssuv_sampler": state["options"]["ssuv_sampler_args"] if mode == "free" else None,
                         "slat_sampler": state["options"]["slat_sampler_args"], "seconds": time.time() - t0,
                         "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
            with open(os.path.join(out, "info.json"), "w") as f:
                json.dump(info, f, indent=1)
            print(f"[INFO] {run}: {len(views)} {kind} views {names} -> {info['voxels']} voxels, "
                  f"{info['gaussians']} Gaussians"
                  + (f", view IoU {info['view_iou_mean']:.3f} ({cams_used} cameras)" if "view_iou_mean" in info else "")
                  + f", glb {info['glb']}, {info['seconds']:.0f} s, peak {info['peak_gb']:.1f} GB -> {out}", flush=True)
            del outputs, gs
            torch.cuda.empty_cache()
        except Exception as e:
            traceback.print_exc()
            failed.append(variant)
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "failed.json"), "w") as f:
                json.dump({"variant": variant, "error": f"{type(e).__name__}: {e}",
                           "traceback": traceback.format_exc()}, f, indent=1)
            print(f"[ERROR] {run} failed", flush=True)
            torch.cuda.empty_cache()
    if failed:
        sys.exit(f"[ERROR] failed variants: {' '.join(failed)}")
    print("[INFO] GenSfM OK:", " ".join(v for v in args.variants if v not in skipped),
          f"(skipped: {' '.join(skipped)})" if skipped else "")


if __name__ == "__main__":
    main()
