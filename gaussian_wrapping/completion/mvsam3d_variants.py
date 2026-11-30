"""gen7 study, MV-SAM3D arms (SAM 3D Objects + multi-view weighted fusion; the colleague's install, our overlay venv):
complete an object from its prep dir, one process for all the variants.

    python gaussian_wrapping/completion/mvsam3d_variants.py --prep <prep dir> --out <.../complete_gen7/NAME/kK> \
        --variants p1 p2 p3 [--seed 42] [--p3_depth scene_obj|scene|object] [--raw_up z|none] [--tag _x] \
        [--min_mask_px 100] [--workdir <writable cwd>] [--mvsam_root <MV-SAM3D checkout>] [--no_warmup] [--prepare_only]

The models are loaded once (SAM 3D pipeline; Depth-Anything-3 only when a variant needs it); every variant writes
  <out>/mvsam_<variant><tag>/     inputs/{images/<j>.png, object/<j>.png, da3_output.npz}  exactly what the model read
                                  work/        run_inference_weighted's own output (result.ply, params.npz, result.glb,
                                               inference.log, debug_masked_images/)
                                  gen_gs.npz   the Gaussians in the scene WORLD frame, placed by the method's own pose
                                  info.json
  <out>/mvsam_<variant><tag>reg/  gen_gs_raw.npz  the canonical result.ply activated (generator frame, completion/gen_io.py)
                                  for completion/register.py, which places it without the method's pose; info.json
A failing variant writes failed.json, the others still run, and the process exits 1 at the end.
--prepare_only writes inputs/ only (no torch; p1 / p2 then have no da3_output.npz): the CPU check of the writer.

Variants (all prep views, in cams.json's order; view j is file <j>.png, view 0 is the method's reference view):
  p1  photo_<i>.png + the object's visible mask vis_<i>.png. Geometry: Depth-Anything-3 conditioned on our cameras.
  p2  render_<i>.png (the object alone, rendered by our model) on white where its alpha is 0, mask = the alpha.
      Geometry: Depth-Anything-3 on those images, conditioned on our cameras.
  p3  p2's images, geometry from OUR reconstruction: Depth-Anything-3 is skipped and da3_output.npz is written from the
      prep depths (--p3_depth) with our K and our cameras.

This is leonardo/gen_object.py of the MV-SAM3D checkout (the colleague's working batch runner) with other inputs:
  inputs/ is its mv/ (README data format: images/<j>.png RGB, object/<j>.png RGBA whose alpha > 0 is the mask);
  da3_output.npz has the keys run_inference_weighted reads: pointmaps_sam3d (N, 3, H, W) in the OpenCV camera frame
  (x right, y down, z forward), extrinsics (N, 3, 4) w2c with view 0 = the world (inv(c2w_i) @ c2w_0), intrinsics
  (N, 3, 3), image_files (matched to the images by file stem), plus depth and process_res;
  run_inference_weighted.run_weighted_inference(input_path, mask_prompt="object", da3_output_path) = the README's
  single-object run (entropy weighting in both stages, 50 / 25 steps, seed 42) with the pipeline resident;
  A view whose mask has fewer than --min_mask_px pixels is left out (the pipeline crops every view around its mask).
  seconds (info.json) = DA3 + run_multi_view with the models resident, as gen_object.py's timing.json; peak_gb covers
  the whole variant (DA3, the untimed 2-step warm-up before the first variant, the run).
  world_gaussians: result.ply (canonical cube, logit opacity, log scale, wxyz) moved by params.npz's pose into view
  0's PyTorch3D camera (x_cam = s x R + t, row vectors), flipped to OpenCV (diag(-1, -1, 1)), then through view 0's
  c2w: x_world = s M x + t with M = R_c2w0 P R^T, t = R_c2w0 P translation + C_0.

Why the p3 point map is the FULL frame and not cut to the object (read in the MV-SAM3D code):
  compute_pointmap (inference_pipeline_pointmap.py) flips the external map to PyTorch3D and does not mask it (checkpoints/
  hf/pipeline.yaml sets no clip_pointmap_beyond_scale); the ss_preprocessor then normalises it with ObjectCentricSSI
  (use_scene_scale: true): shift = the median of the points INSIDE the mask, scale = the median over ALL finite pixels
  of the largest |offset| from that shift, i.e. the scene's size around the object. Cut to the object, that scale would
  become the object's own size and every normalised coordinate would be several times larger than what the model was
  trained on. The crop around the mask (box 1.2x) keeps the neighbourhood's points too. NaN is the pipeline's own
  "no point" value (padding, the embedder's valid mask, nanmedian everywhere), so depth 0 becomes NaN.
  --p3_depth scene_obj (default) = depth_<i>.npy everywhere and, inside the mask, rdepth_<i>.npy (the object alone,
  completion_extra_views.py) where it exists: the images show the object without its occluders, so the depth under the
  mask must be the object's and not the occluder's. scene = depth_<i>.npy only. object = NaN outside the mask (the
  out-of-distribution case above, for comparison only).
  Our maps have the image size, so compute_pointmap's nearest resize does nothing. Pixel i is centred at i + 0.5 (our
  K's convention; scripts/run_da3.py uses i, half a pixel away).

cwd: MV-SAM3D reads checkpoints/hf/pipeline.yaml, notebook/ and scripts/ relative to the cwd, and its checkout is not
  writable for us. The process therefore runs in --workdir, a directory of ours holding one symlink per top-level
  entry of the checkout (except its output dirs visualization/, da3_outputs/ and __pycache__): every relative read
  resolves as in the checkout, and a relative write (none on this code path: get_output_dir is redirected to work/,
  the loguru sink, debug images and exports all go under it, hydra only instantiates) could only land in our dir.
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_io  # noqa: E402
from frame import mat_to_quat, quat_mul, quat_to_mat  # noqa: E402

VARIANTS = ("p1", "p2", "p3")
P3_DEPTH = ("scene_obj", "scene", "object")
PREFIX = "mvsam"
MASK_PROMPT = "object"  # the mask folder's name (README data format)
DEFAULT_ROOT = os.environ.get("MVSAM_ROOT", "/leonardo_work/IscrC_GH-3DGS/gabri/repos/MV-SAM3D")
SKIP_LINKS = ("visualization", "da3_outputs", "__pycache__")  # the checkout's output dirs: real dirs of ours if needed
DA3_MODEL = "depth-anything/DA3NESTED-GIANT-LARGE"  # run_da3.py's default, as gen_object.py
PROCESS_RES = 504  # run_da3.py's default
MIN_MASK_PX = 100  # a view with a smaller object mask is left out
WARMUP = dict(stage1_steps=2, stage2_steps=2)  # gen_object.py: untimed, lazily loaded kernels
P3D_TO_CV = np.diag([-1.0, -1.0, 1.0])  # PyTorch3D camera (x left, y up, z forward) <-> OpenCV; its own inverse
WORLD_KEYS = ("xyz", "scale", "rotation", "opacity", "f_dc")


def log(msg):
    print(f"[mvsam3d] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- inputs (numpy / PIL)
def load_cams(prep):
    with open(os.path.join(prep, "views", "cams.json")) as f:
        return json.load(f)


def _mask(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def variant_view(prep, name, variant):
    """-> (rgb (H, W, 3) uint8, mask (H, W) bool) of one prep view. p1: the photo and the visible mask. p2 / p3: the
    GW render of the object alone, white where its alpha is off, and that alpha."""
    d = os.path.join(prep, "views")
    if variant == "p1":
        rgb = np.asarray(Image.open(os.path.join(d, f"photo_{name}.png")).convert("RGB"))
        mask = _mask(os.path.join(d, f"vis_{name}.png"))
    elif variant in ("p2", "p3"):
        path = os.path.join(d, f"render_{name}.png")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{variant}: {path} is missing, run completion_extra_views.py on this prep dir")
        rgba = np.asarray(Image.open(path).convert("RGBA"))
        mask = rgba[..., 3] > 127
        rgb = np.where(mask[..., None], rgba[..., :3], 255).astype(np.uint8)
    else:
        raise ValueError(f"variant {variant}: one of {VARIANTS}")
    if rgb.shape[:2] != mask.shape:
        raise ValueError(f"view {name}: image {rgb.shape[:2]} and mask {mask.shape} differ")
    return rgb, mask


def write_inputs(inputs, views):
    """MV-SAM3D's data format, as gen_object.py writes its mv/: images/<j>.png (RGB) and object/<j>.png (RGBA, alpha
    255 = the object; the loader takes alpha > 0). views = [(rgb, mask)]. -> the image paths (absolute)."""
    os.makedirs(os.path.join(inputs, "images"))
    os.makedirs(os.path.join(inputs, MASK_PROMPT))
    files = []
    for j, (rgb, mask) in enumerate(views):
        if not mask.any():
            raise ValueError(f"view {j}: empty object mask (MV-SAM3D crops around the mask)")
        path = os.path.join(inputs, "images", f"{j}.png")
        Image.fromarray(rgb).save(path)
        alpha = np.where(mask, 255, 0).astype(np.uint8)
        Image.fromarray(np.dstack([rgb, alpha])).save(os.path.join(inputs, MASK_PROMPT, f"{j}.png"))
        files.append(os.path.abspath(path))
    return files


def relative_w2c(c2w):
    """(N, 4, 4) OpenCV c2w -> (N, 4, 4) w2c in the frame of view 0's camera (gen_object.py: DA3's and the pipeline's
    world is view 0): inv(c2w_i) @ c2w_0, so view 0 is the identity."""
    c2w = np.asarray(c2w, np.float64)
    return np.linalg.inv(c2w) @ c2w[0]


def depth_to_pointmap(depth, K):
    """(H, W) z-depth (0 / non-finite = invalid) -> (3, H, W) float32 points in the OpenCV camera frame, NaN where
    invalid. Pixel (row v, column u) is centred at (u + 0.5, v + 0.5)."""
    depth = np.asarray(depth, np.float64)
    K = np.asarray(K, np.float64)
    h, w = depth.shape
    v, u = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    return np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]).astype(np.float32)


def p3_depth(prep, name, mask, mode="scene_obj"):
    """Our depth for one view, 0 = invalid (module docstring, --p3_depth). mask = the object's mask of the images."""
    d = os.path.join(prep, "views")
    depth = np.load(os.path.join(d, f"depth_{name}.npy")).astype(np.float32)
    if depth.shape != mask.shape:
        raise ValueError(f"view {name}: depth {depth.shape} and image {mask.shape} differ")
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0).astype(np.float32)
    if mode == "scene":
        return depth
    if mode == "object":
        return np.where(mask, depth, 0.0).astype(np.float32)
    if mode != "scene_obj":
        raise ValueError(f"--p3_depth {mode}: one of {P3_DEPTH}")
    path = os.path.join(d, f"rdepth_{name}.npy")
    if os.path.exists(path):
        obj = np.load(path)
        if obj.shape != mask.shape:
            raise ValueError(f"view {name}: rdepth {obj.shape} and image {mask.shape} differ")
        depth = np.where(mask & np.isfinite(obj) & (obj > 0), obj, depth).astype(np.float32)
    return depth


def write_geometry_npz(path, depths, K, c2w, image_files, masks=None, process_res=0):
    """da3_output.npz from OUR depths (p3), with the keys and layouts of scripts/run_da3.py that
    run_inference_weighted reads. depths [(H, W)], K (N, 3, 3) pixels, c2w (N, 4, 4) OpenCV. With masks, a view whose
    mask holds no valid point raises (ObjectCentricSSI would silently fall back to scale 1, shift 0).
    -> per view the fraction of mask pixels with a point (None without masks)."""
    depths = np.stack([np.asarray(d, np.float32) for d in depths])
    K = np.asarray(K, np.float32)
    if not (len(depths) == len(K) == len(c2w) == len(image_files)):
        raise ValueError("depths, K, c2w and image_files must have one entry per view")
    pm = np.stack([depth_to_pointmap(d, k) for d, k in zip(depths, K)])
    cover = None
    if masks is not None:
        cover = []
        for j, m in enumerate(masks):
            ok = np.isfinite(pm[j, 2]) & m
            if not ok.any():
                raise ValueError(f"view {j}: no valid depth inside the object mask")
            cover.append(float(ok.sum() / m.sum()))
    np.savez(path, depth=depths, pointmaps_sam3d=pm, extrinsics=relative_w2c(c2w)[:, :3].astype(np.float32),
             intrinsics=K, process_res=process_res, image_files=np.array([str(f) for f in image_files]))
    return cover


def prepare_variant(prep, run, variant, cams, p3_mode="scene_obj", min_mask_px=MIN_MASK_PX):
    """inputs/ of one variant (CPU). p3 also gets da3_output.npz from our depth; p1 / p2 get it from DA3 later.
    A view whose mask has fewer than min_mask_px pixels is left out (MV-SAM3D crops every view around its mask); the
    first view kept is the reference. -> dict(cams (kept), dropped (names), views [(rgb, mask)], files, c2w, K,
    da3 (path), geometry (p3))."""
    inputs = os.path.join(run, "inputs")
    views = [variant_view(prep, c["name"], variant) for c in cams]
    for c, (rgb, _) in zip(cams, views):
        if rgb.shape[:2] != (c["H"], c["W"]):
            raise ValueError(f"view {c['name']}: image {rgb.shape[:2]}, cams.json says {(c['H'], c['W'])}")
    keep = [int(m.sum()) >= max(min_mask_px, 1) for _, m in views]
    dropped = [c["name"] for c, k in zip(cams, keep) if not k]
    cams = [c for c, k in zip(cams, keep) if k]
    views = [v for v, k in zip(views, keep) if k]
    if len(views) < 2:
        raise ValueError(f"{variant}: {len(views)} view(s) with a mask of >= {min_mask_px} px, the multi-view run needs 2")
    files = write_inputs(inputs, views)
    c2w = np.array([c["c2w"] for c in cams], np.float64)
    K = np.array([c["K"] for c in cams], np.float64)
    res = {"cams": cams, "dropped": dropped, "views": views, "files": files, "c2w": c2w, "K": K,
           "da3": os.path.join(inputs, "da3_output.npz")}
    if variant == "p3":
        depths = [p3_depth(prep, c["name"], m, p3_mode) for c, (_, m) in zip(cams, views)]
        cover = write_geometry_npz(res["da3"], depths, K, c2w, files, masks=[m for _, m in views])
        res["geometry"] = {"source": f"prep depth ({p3_mode})", "mask_pixels_with_depth": [round(c, 4) for c in cover],
                           "frame_pixels_with_depth": [round(float((d > 0).mean()), 4) for d in depths]}
    return res


# ------------------------------------------------------------------------------------------------- outputs (numpy)
def read_result_ply(path):
    """result.ply (GaussianModel.save_ply: logit opacity, log scale, wxyz rotation, SH0 only) -> the activated dict
    in the canonical frame (gen_io.from_3dgs_ply's keys)."""
    from plyfile import PlyData
    names = PlyData.read(path)["vertex"].data.dtype.names
    if any(n.startswith("f_rest_") for n in names):
        raise ValueError(f"{path}: DC-only SH expected")
    return gen_io.from_3dgs_ply(path)


def finite_only(can):
    """Drop the Gaussians with a non-finite value, a non-positive scale or a zero quaternion. -> (dict, number dropped)."""
    ok = np.ones(len(can["xyz"]), bool)
    for k in WORLD_KEYS:
        ok &= np.isfinite(np.asarray(can[k]).reshape(len(ok), -1)).all(1)
    with np.errstate(invalid="ignore"):
        ok &= (np.asarray(can["scale"]) > 0).all(1) & (np.linalg.norm(can["rotation"], axis=1) > 1e-8)
    return {k: np.asarray(can[k])[ok] for k in WORLD_KEYS}, int((~ok).sum())


def pose_similarity(rotation, translation, scale, c2w0):
    """params.npz's pose (rotation wxyz, translation, scale of the canonical object in view 0's PyTorch3D camera:
    x_cam = s x R + t with row vectors) and view 0's OpenCV c2w -> (s, M, t) with x_world = s M x + t (columns)."""
    s = np.asarray(scale, np.float64).reshape(-1)
    if not np.allclose(s, s[0]):
        raise ValueError(f"anisotropic object scale {s}")
    c2w0 = np.asarray(c2w0, np.float64)
    R0 = c2w0[:3, :3]
    if not np.allclose(R0 @ R0.T, np.eye(3), atol=1e-4):
        raise ValueError("view 0's c2w is not a rigid transform")
    R = quat_to_mat(np.asarray(rotation, np.float64).reshape(1, 4))[0]
    M = R0 @ P3D_TO_CV @ R.T
    t = R0 @ P3D_TO_CV @ np.asarray(translation, np.float64).reshape(3) + c2w0[:3, 3]
    return float(s[0]), M, t


def world_gaussians(can, s, M, t):
    """gen_object.py's world_gaussians on the activated canonical dict: centres s M x + t, scales x s, rotations
    q(M) * q. -> float32 dict of WORLD_KEYS."""
    rot = np.asarray(can["rotation"], np.float64)
    rot = rot / np.linalg.norm(rot, axis=1, keepdims=True)
    out = {"xyz": s * np.asarray(can["xyz"], np.float64) @ M.T + t, "scale": s * np.asarray(can["scale"], np.float64),
           "rotation": quat_mul(mat_to_quat(M), rot), "opacity": np.clip(np.asarray(can["opacity"]).reshape(-1), 0, 1),
           "f_dc": np.asarray(can["f_dc"])}
    return {k: np.ascontiguousarray(v, np.float32) for k, v in out.items()}


def similarity_matrix(s, M, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * M, t
    return T


def centres_in_mask(xyz, c2w, K, mask):
    """Fraction of the centres that project into the view's mask (frame check, as gen_object.py's in_mask)."""
    c2w, K = np.asarray(c2w, np.float64), np.asarray(K, np.float64)
    x = (np.asarray(xyz, np.float64) - c2w[:3, 3]) @ c2w[:3, :3]
    z = np.maximum(x[:, 2], 1e-8)
    u = np.floor(x[:, 0] / z * K[0, 0] + K[0, 2]).astype(np.int64)
    v = np.floor(x[:, 1] / z * K[1, 1] + K[1, 2]).astype(np.int64)
    ok = (x[:, 2] > 0) & (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    hit = np.zeros(len(x), bool)
    hit[ok] = mask[v[ok], u[ok]]
    return float(hit.mean())


def run_dirs(out, variant, tag=""):
    run = os.path.join(out, f"{PREFIX}_{variant}{tag}")
    return run, run + "reg"


def clean_run(run, reg):
    """No stale result next to a failure."""
    for d in (run, reg):
        os.makedirs(d, exist_ok=True)
        for f in ("gen_gs.npz", "gen_gs_raw.npz", "info.json", "failed.json"):
            if os.path.exists(os.path.join(d, f)):
                os.remove(os.path.join(d, f))
    for sub in ("inputs", "work"):
        shutil.rmtree(os.path.join(run, sub), ignore_errors=True)


def export_variant(run, reg, cams, masks, raw_up):
    """work/{result.ply, params.npz} -> run/gen_gs.npz (world, the method's pose) and reg/gen_gs_raw.npz (canonical).
    -> (info of the world file, info of the raw file)."""
    work = os.path.join(run, "work")
    can, bad = finite_only(read_result_ply(os.path.join(work, "result.ply")))
    with np.load(os.path.join(work, "params.npz")) as p:
        pose = {k: p[k] for k in p.files if k != "coords"}
    s, M, t = pose_similarity(pose["rotation"], pose["translation"], pose["scale"], cams[0]["c2w"])
    world = world_gaussians(can, s, M, t)
    np.savez(os.path.join(run, "gen_gs.npz"), **world)
    raw = gen_io.save_raw(os.path.join(reg, "gen_gs_raw.npz"), **can, up=[0.0, 0.0, 1.0] if raw_up == "z" else None)
    hit = [centres_in_mask(world["xyz"], c["c2w"], c["K"], m) for c, m in zip(cams, masks)]
    lo, hi = can["xyz"].min(0), can["xyz"].max(0)

    def flat(key):
        return np.asarray(pose[key], np.float64).reshape(-1).tolist() if key in pose else None
    norm = {"world_from_canonical": similarity_matrix(s, M, t).tolist(), "scale": s,
            "pose_in_view0_pytorch3d": {k: flat(k) for k in ("rotation", "translation", "scale")},
            "pointmap_scale": flat("pointmap_scale"), "pointmap_shift": flat("pointmap_shift"),
            "reference_view": cams[0]["name"], "canonical_bbox": [lo.tolist(), hi.tolist()]}
    world_info = {"output": "gen_gs.npz", "frame": "world (the method's own pose through view 0's camera)",
                  "gaussians": int(len(world["xyz"])), "gaussians_dropped_non_finite": bad, "normalisation": norm,
                  "centres_in_mask": [round(h, 3) for h in hit]}
    raw_info = {"output": "gen_gs_raw.npz", "gaussians": int(len(raw["xyz"])),
                "frame": "generator (SAM 3D canonical cube [-0.5, 0.5]^3)" + (", up +z" if raw_up == "z" else ""),
                "up": [0.0, 0.0, 1.0] if raw_up == "z" else None,
                "normalisation": {"canonical_bbox": norm["canonical_bbox"],
                                  "note": "placed by completion/register.py; the method's pose is not used"}}
    return world_info, raw_info


# ------------------------------------------------------------------------------------------------- MV-SAM3D (GPU)
def link_workdir(root, workdir):
    """workdir = our writable stand-in for the checkout as cwd (module docstring)."""
    os.makedirs(workdir, exist_ok=True)
    for name in sorted(os.listdir(root)):
        dst = os.path.join(workdir, name)
        if name in SKIP_LINKS or name.startswith(".") or os.path.lexists(dst):
            continue
        os.symlink(os.path.join(root, name), dst)
    for need in ("checkpoints", "notebook", "scripts"):
        if not os.path.exists(os.path.join(workdir, need)):
            raise FileNotFoundError(f"{workdir}/{need}: not in the MV-SAM3D checkout {root}")
    return workdir


class MVSAM3D:
    """The resident models, as leonardo/gen_object.py sets them up."""

    def __init__(self, root, workdir):
        self.root = os.path.abspath(root)
        os.environ.setdefault("LIDRA_SKIP_INIT", "1")
        if "CONDA_PREFIX" not in os.environ:  # notebook/inference.py: CUDA_HOME = $CONDA_PREFIX
            if "CUDA_HOME" not in os.environ:
                raise RuntimeError("set CUDA_HOME (and CONDA_PREFIX=$CUDA_HOME) as MV-SAM3D's leonardo/env.sh does")
            os.environ["CONDA_PREFIX"] = os.environ["CUDA_HOME"]
        os.chdir(link_workdir(self.root, os.path.abspath(workdir)))
        for p in (self.root, os.path.join(self.root, "scripts"), os.path.join(self.root, "notebook")):
            sys.path.insert(1, p)  # absolute: found whatever the cwd; our completion/ dir stays first
        import torch
        from loguru import logger
        import run_inference_weighted as RIW
        self.torch, self.logger, self.RIW = torch, logger, RIW
        t = time.time()
        inference = RIW.Inference("checkpoints/hf/pipeline.yaml", compile=False)
        RIW.Inference = lambda config_path, compile=False: inference  # resident: run_weighted_inference builds one per call
        self.out = {}
        RIW.get_output_dir = lambda **kw: self.out["dir"]  # visualization/<...>_<timestamp> -> the run's work/
        self.seconds = {}
        inference._pipeline.run_multi_view = self._timed("run_multi_view", inference._pipeline.run_multi_view)
        self.da3, self.warm = None, False
        log(f"SAM 3D pipeline loaded in {time.time() - t:.0f} s (cwd {os.getcwd()})")

    def _tick(self):
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def _timed(self, key, fn):
        def wrapped(*args, **kwargs):
            t0 = self._tick()
            result = fn(*args, **kwargs)
            self.seconds[key] = self.seconds.get(key, 0.0) + self._tick() - t0
            return result
        return wrapped

    def run_da3(self, images, c2w, K, files, path):
        """gen_object.py's DA3 step: conditioned on our cameras (its pose-conditioned mode rescales the depth to
        them), view 0 = world -> da3_output.npz in scripts/run_da3.py's layout."""
        import run_da3 as RD
        if self.da3 is None:
            t = time.time()
            self.da3 = RD.DepthAnything3.from_pretrained(DA3_MODEL).to("cuda")
            log(f"{DA3_MODEL} loaded in {time.time() - t:.0f} s")
        t0 = self._tick()
        pred = self.da3.inference(image=list(images), extrinsics=relative_w2c(c2w).astype(np.float32),
                                  intrinsics=np.asarray(K, np.float32), process_res=PROCESS_RES)
        pm = np.stack([RD.depth_to_pointmap(d, k) for d, k in zip(pred.depth, pred.intrinsics)])
        self.seconds["da3"] = self.seconds.get("da3", 0.0) + self._tick() - t0
        np.savez(path, depth=pred.depth, pointmaps=pm, pointmaps_sam3d=pm.transpose(0, 3, 1, 2),
                 extrinsics=pred.extrinsics, intrinsics=pred.intrinsics, process_res=PROCESS_RES,
                 image_files=np.array([str(f) for f in files]))
        return {"source": f"{DA3_MODEL} conditioned on our cameras", "process_res": PROCESS_RES,
                "pointmap_hw": [int(x) for x in pred.depth.shape[1:]]}

    def infer(self, inputs, da3, work, seed, **kwargs):
        """run_inference_weighted's single-object run into work/ (its defaults: entropy weighting in both stages)."""
        from pathlib import Path
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        self.out["dir"] = Path(work)
        try:
            self.RIW.run_weighted_inference(input_path=Path(inputs), mask_prompt=MASK_PROMPT, da3_output_path=str(da3),
                                            seed=seed, run_pose_optimization=False, **kwargs)
        finally:
            self.logger.remove()  # run_weighted_inference adds a file sink per call
            self.logger.add(sys.stderr, level="INFO")
            self.torch.cuda.empty_cache()


def run_variant(model, variant, args, cams):
    torch = model.torch
    run, reg = run_dirs(args.out, variant, args.tag)
    clean_run(run, reg)
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        model.seconds.clear()
        prep = prepare_variant(args.prep, run, variant, cams, args.p3_depth, args.min_mask_px)
        cams = prep["cams"]
        inputs, work = os.path.join(run, "inputs"), os.path.join(run, "work")
        if variant == "p3":
            geometry = prep["geometry"]
        else:
            geometry = model.run_da3([rgb for rgb, _ in prep["views"]], prep["c2w"], prep["K"], prep["files"], prep["da3"])
        if args.warmup and not model.warm:
            try:
                model.infer(inputs, prep["da3"], work, args.seed, **WARMUP)
            except Exception:
                log(f"[{variant}] warm-up failed (the run itself follows):\n{traceback.format_exc()}")
            model.warm = True
            model.seconds.pop("run_multi_view", None)
        model.infer(inputs, prep["da3"], work, args.seed)
        torch.cuda.synchronize()
        seconds = {"seconds": sum(model.seconds.values()), **{f"{k}_seconds": v for k, v in model.seconds.items()}}
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        world_info, raw_info = export_variant(run, reg, cams, [m for _, m in prep["views"]], args.raw_up)
        common = {"variant": variant, "generator": "MV-SAM3D (SAM 3D Objects, run_inference_weighted defaults)",
                  "images": "photo + visible mask" if variant == "p1" else "GW render of the object alone on white + its alpha",
                  "views": [c["name"] for c in cams], "views_dropped": prep["dropped"], "num_views": len(cams),
                  "geometry": geometry, "seed": args.seed, "warm": bool(args.warmup),
                  **seconds, "wall_seconds": time.time() - t, "peak_gb": peak, "prep": args.prep}
        for d, info in ((run, world_info), (reg, raw_info)):
            with open(os.path.join(d, "info.json"), "w") as f:
                json.dump({"run": os.path.basename(d), **common, **info,
                           **({"source_run": os.path.basename(run)} if d == reg else {})}, f, indent=1)
        log(f"[{variant}] {len(cams)} views -> {world_info['gaussians']} Gaussians, {seconds['seconds']:.0f} s "
            f"({ {k: round(v, 1) for k, v in model.seconds.items()} }), peak {peak:.1f} GB, centres in mask "
            f"{world_info['centres_in_mask']} -> {run}/gen_gs.npz, {reg}/gen_gs_raw.npz")
        return True
    except Exception:
        err = traceback.format_exc()
        for d in (run, reg):
            with open(os.path.join(d, "failed.json"), "w") as f:
                json.dump({"variant": variant, "error": err}, f, indent=1)
        log(f"[{variant}] FAILED\n{err}")
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="output/completion/complete_gen7/<name>/k<k>")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=42, help="run_inference_weighted's default")
    ap.add_argument("--p3_depth", default="scene_obj", choices=P3_DEPTH)
    ap.add_argument("--raw_up", default="z", choices=("z", "none"),
                    help="`up` written to gen_gs_raw.npz (SAM 3D's canonical frame is z-up); none = leave it out")
    ap.add_argument("--min_mask_px", type=int, default=MIN_MASK_PX, help="views with a smaller object mask are left out")
    ap.add_argument("--tag", default="", help="suffix of the run dirs")
    ap.add_argument("--mvsam_root", default=DEFAULT_ROOT)
    ap.add_argument("--workdir", default=None, help="writable cwd of the run (default: <out>/_mvsam_cwd)")
    ap.add_argument("--no_warmup", dest="warmup", action="store_false",
                    help="skip the untimed 2-step run before the first variant (lazily loaded kernels)")
    ap.add_argument("--prepare_only", action="store_true", help="write inputs/ and stop (CPU)")
    args = ap.parse_args()
    args.prep, args.out = os.path.abspath(args.prep), os.path.abspath(args.out)
    cams = load_cams(args.prep)
    os.makedirs(args.out, exist_ok=True)
    failed = []
    if args.prepare_only:
        for v in args.variants:
            run, _ = run_dirs(args.out, v, args.tag)
            try:
                if os.path.exists(os.path.join(run, "info.json")):
                    raise FileExistsError(f"{run} holds a finished run: --prepare_only would replace its inputs (use --tag)")
                os.makedirs(run, exist_ok=True)
                shutil.rmtree(os.path.join(run, "inputs"), ignore_errors=True)
                res = prepare_variant(args.prep, run, v, cams, args.p3_depth, args.min_mask_px)
                log(f"[{v}] {len(res['cams'])} views (left out: {res['dropped']}) -> {run}/inputs"
                    + (f" ({res['geometry']})" if v == "p3" else ""))
            except Exception:
                log(f"[{v}] FAILED\n{traceback.format_exc()}")
                failed.append(v)
    else:
        model = MVSAM3D(args.mvsam_root, args.workdir or os.path.join(args.out, "_mvsam_cwd"))
        failed = [v for v in args.variants if not run_variant(model, v, args, cams)]
    if failed:
        log(f"failed variants: {' '.join(failed)}")
        sys.exit(1)
    log(f"done: {' '.join(args.variants)}")


if __name__ == "__main__":
    main()
