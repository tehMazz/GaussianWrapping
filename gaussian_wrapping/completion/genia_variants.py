"""gen7 study, GenIA arms (SAM 3D Objects + map-anything, the colleague's install): complete an object from its prep dir.
One process, several variants, the gen7 run-dir conventions (inputs/, work/, info.json, gen_gs.npz).

    python gaussian_wrapping/completion/genia_variants.py --prep <prep dir> --out <.../complete_gen7/NAME/kK> \
        --variants p1 p2 p3 [--seed 42] [--tag _x] [--p3_depth auto|rdepth|scene] [--norm cameras|none] [--prepare_only]

Run with the overlay venv python (slurm/gw_g7_genia.sh). The models are loaded once; every variant writes its own run
dir <out>/genia_<variant><tag>/:
    inputs/        the GenIA "mvcustom" capture, exactly what the generator reads:
                     rgbs/NNNNN.png           RGB (p1: the photo; p2 / p3: the GW render of the object alone on white)
                     segmentations/NNNNN.png  uint8, 1 = the object, 0 = the rest (p1: vis_NN; p2 / p3: the render's alpha)
                     poses.json               {"cameras": [{"frame": i, "view": i, "c2w": 4x4 OpenCV, "K": 3x3 px}]} in
                                              the NORMALISED world (below)
                     depth/NNNNN.npy          p3 only: our z-depth in scene units, 0 = not used (outside the mask / no
                                              surface)
                     rgba/NNNNN.png           the same image with the mask as alpha (for the eye; GenIA does not read it)
                     views.json               prep view name per frame, normalisation, depth source, checks
    work/          GenIA's own output tree (config.yaml, final/{gaussians/world.ply, poses.json, timing.json})
    info.json      variant, views, seconds, peak GPU GB, counts, normalisation, depth statistics
    gen_gs.npz     the Gaussians in the scene WORLD frame, un-normalised (gen_io keys: xyz, scale activated, rotation
                   wxyz, opacity, f_dc raw SH0). GenIA runs on OUR cameras, so no registration is needed.
A failing variant writes failed.json, the others still run, and the process exits 1 at the end.

Variants (all prep views are fed):
  p1  photos + the object's visible mask (photo_NN.png, vis_NN.png).
  p2  the object rendered alone by our model (render_NN.png: rgb, white where alpha = 0; mask = alpha).
  p3  p2's images, and the generator's geometry input comes from OUR reconstruction: after GenIA's preprocessing built
      its Sequence (map-anything depth on our cameras), every frame's depth_map_z / valid_mask / pointmap is replaced
      by our depth (override_depth). Source --p3_depth: rdepth = views/rdepth_NN.npy (the object alone, as the image),
      scene = views/depth_NN.npy (full scene) where the object is the visible surface (vis_NN), auto = rdepth when
      every view has it, else scene. Valid = mask on and depth > 0.

GenIA facts this relies on (read in its code, core/utils/sequence.py, core/utils/depth.py, leonardo/gen_object.py):
  * leonardo/gen_object.py's recipe is copied below (RECIPE, WARMUP, the three monkeypatches); it cannot be imported
    (argparse at module level). test_completion_genia_variants.py compares the copies with the file.
  * With processing.camera_poses_source=gt the frames carry poses.json's c2w and K (K moved into map-anything's
    resolution by crop_resize_intrinsics: scale-to-cover then centre crop, e.g. 779x520 -> 518x336); map-anything's
    depth is rescaled to our camera baselines.
  * The only per-frame products of the depth are FrameData.depth_map_z (H, W), valid_mask (H, W) bool and pointmap
    (H, W, 3) camera space, NaN where invalid; every block reads them from the Sequence when it runs, nothing is
    cached elsewhere (Sequence._ma_predicted_cameras holds cameras only). So p3 rewrites those three after
    run_preprocessing returns. Our depth is moved to the model resolution with GenIA's _crop_resize_image(INTER_NEAREST),
    the transform its masks get, so depth and mask stay aligned pixel for pixel.
  * Half pixel: our K (completion_prepare.cam_c2w_K: cx = W / 2) is in continuous pixel coordinates, pixel i covers
    [i, i + 1) and its centre is at i + 0.5. That is gsplat's convention (GenIA renders with it) and the one under
    which crop_resize_intrinsics is exact, so K is passed unchanged. GenIA's depth_to_pointmap unprojects INTEGER
    pixel coordinates with the same K ("the convention every stored pointmap and rendered cloud shares"), i.e. its
    point maps sit half a model pixel off: z * 0.5 / f (~0.1 % of the depth). p3 uses GenIA's function, so our point
    maps have the same offset as the rendered clouds they are compared with.
  * Thresholds are absolute (near plane 0.1, ICP steps), so the world is normalised as the colleague's benchmark
    harness does: x_norm = s * (x_world - t), t = mean camera position, s = 1 / the largest camera distance to t.
    Depth is multiplied by s; the output is mapped back (xyz / s + t, scale / s).

p3inv (GenIA's gt_shapes_inversion with a masked BCE on our known / proven-empty voxels) is NOT implemented here:
  * the block only fits the 16^3 x 8 latent to the occupancy (shape_inversion.invert_decoder, Adam from one seeded
    noise draw, moment prior on mean / variance). Voxels left out of the loss stay whatever the decoder makes of that
    noise: nothing generates the unseen side. And the fitted shape is then HELD (pose_init follows it with
    gt_shape_trajectory, Stage 2 takes state.canonical_shape_coords), so it is an injection, not a completion.
  * in mode=global the Stage-2 voxels are the voxelised mesh itself (voxelize_mesh_to_canonical_coords), not the
    decoded latent: with our known voxels as "mesh" the output would be the known part only.
  * the mesh is re-normalised to fill the cube (compute_sam3d_normalization) and the object pose comes from
    gt_object_poses_from_c2w, which assumes GSO's unit cube at the world origin: our cube -> world pose would have to
    be written into the state by hand, through SAM 3D's y-up / PyTorch3D conventions, with no GPU to check it.
  A monkeypatch (no edit of the colleague's repo) would replace shape_inversion.invert_decoder (BCE x weight, weight
  0 on unknown voxels; compute_iou_per_sample likewise), gt_geometry.voxelize_mesh_to_canonical_coords +
  gt_shape_latent_from_mesh (our 64^3 grids instead of a mesh) and populate_gt_object_poses_in_state (our pose), and
  would still need a new Stage-1 pass that re-noises and denoises the shape under the known cells (what
  reconviagen_complete.py's inversion arm does with TRELLIS' flow) inside inference.stage1_batched. Not a contained
  change.
"""
import argparse
import ast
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
from cond_views import load_cond_rgba  # noqa: E402

GENIA_ROOT = os.environ.get("GENIA_ROOT", "/leonardo_work/IscrC_GH-3DGS/gabri/repos/GenIA")
OBJECT_ID = 1                       # the palette value of the object in segmentations/
VARIANTS = {"p1": ("photo_vis", False), "p2": ("gw_render", False), "p3": ("gw_render", True)}  # kind, our depth
CAPTURE = "inputs"                  # dataset.scene_name: <run>/inputs is the mvcustom capture

# --- copied from GenIA's leonardo/gen_object.py (the colleague's working batch generator) ---------------------------
RECIPE = [
    # demo/run_demo.py multiview: its default (per-frame appearance pass + photometric first refinement), no caches
    "+experiment=mv_static", "dataset=mvcustom", "pipeline=mv_ours", "processing=map_anything",
    "processing.resume_from_cache=false", "output.save_cache=false", "shape_init.shape_cache_dir=null",
    "output.suppress_intermediate_renders=true", "output.suppress_intermediate_metrics=true",
    "appearance_init=perframe", "global_pose_refine@global_pose_refine_1=low_rgb",
    # on the capture's cameras (poses.json), map-anything conditioned on them
    "processing.camera_poses_source=gt", "processing.condition_recon_model_on_gt_poses=true",
    # exports: the per-object and world-space gaussians only
    "output.save_compressed_ply=false", "output.save_output_mesh=false", "output.save_colmap=false",
    "output.save_tracks_2d=false", "output.save_tracks_3d=false", "output.save_viz_tracks_2d=false",
    "output.save_viz_tracks_3d=false", "output.save_viz_orbit=false", "output.save_viz_world_space=false",
    "output.save_synth_nvs=false", "output.save_output_renders=false", "output.save_renders=false",
    "output.save_metrics=false",
]  # fmt: skip
WARMUP = [  # every block at a few steps: the lazily loaded models and kernels, untimed
    "shape_init.inference_steps=4", "pose_init.inference_steps=4", "appearance_init.inference_steps=4",
    "appearance_init_2.inference_steps=4", "global_pose_refine_1.num_iterations=4", "global_pose_refine_2.num_iterations=4",
    "finetuning.num_iterations=4", "finetuning.losses.num_iterations=4", "finetuning.lr_warmup_steps=0",
    "appearance_init.rendering_guidance_losses.num_iterations=4", "appearance_init_2.rendering_guidance_losses.num_iterations=4",
]  # fmt: skip


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------- normalisation
def world_normalisation(c2ws, mode="cameras"):
    """-> (s, t): x_norm = s * (x_world - t). cameras: t = the mean camera position, s = 1 / the largest camera
    distance to it (the farthest camera ends at distance 1); none: identity."""
    if mode == "none":
        return 1.0, np.zeros(3)
    if mode != "cameras":
        raise ValueError(f"--norm {mode}: cameras or none")
    pos = np.asarray(c2ws, np.float64)[:, :3, 3]
    t = pos.mean(0)
    far = float(np.linalg.norm(pos - t, axis=1).max())
    if far < 1e-9:
        raise ValueError("world normalisation: all cameras are at the same position")
    return 1.0 / far, t


def normalise_c2w(c2w, s, t):
    """OpenCV c2w (4, 4) in the world -> the same camera in the normalised world (rotation unchanged)."""
    out = np.array(c2w, np.float64)
    out[:3, 3] = s * (out[:3, 3] - np.asarray(t, np.float64))
    return out


def denormalise_gaussians(g, s, t):
    """Gaussians of the normalised world -> the scene world: xyz / s + t, scale / s (a uniform scale and a shift:
    rotations, opacities and colours do not change)."""
    out = dict(g)
    out["xyz"] = np.asarray(g["xyz"], np.float64) / s + np.asarray(t, np.float64)
    out["scale"] = np.asarray(g["scale"], np.float64) / s
    return out


# ------------------------------------------------------------------------------------------------- inputs
def load_view(prep, name, kind):
    """-> (rgb (H, W, 3) uint8, mask (H, W) bool) of a prep view. photo_vis: the photo untouched, mask = vis_NN.
    gw_render: render_NN, white where its alpha is off, mask = its alpha."""
    rgba = load_cond_rgba(prep, name, kind)
    mask = rgba[..., 3] > 127
    rgb = rgba[..., :3]
    if kind == "gw_render":
        rgb = np.where(mask[..., None], rgb, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb), mask


def depth_source(prep, names, choice="auto"):
    """--p3_depth -> "rdepth" or "scene" (auto: rdepth when every view has views/rdepth_NN.npy)."""
    have = all(os.path.exists(os.path.join(prep, "views", f"rdepth_{n}.npy")) for n in names)
    if choice == "auto":
        return "rdepth" if have else "scene"
    if choice == "rdepth" and not have:
        raise FileNotFoundError(f"--p3_depth rdepth: {prep}/views/rdepth_<i>.npy is missing for some view, run "
                                "completion_extra_views.py on this prep dir (or use --p3_depth scene)")
    if choice not in ("rdepth", "scene"):
        raise ValueError(f"--p3_depth {choice}: auto, rdepth or scene")
    return choice


def load_depth(prep, name, mask, source):
    """our z-depth of a prep view, masked to the object -> (H, W) float32, 0 = not used.
    rdepth: rdepth_NN.npy (GW depth of the object alone) where the mask is on.
    scene:  depth_NN.npy (full scene) where the mask is on AND the object is the visible surface (vis_NN): under an
            occluder the full-scene depth is the occluder's, not the object's."""
    d = os.path.join(prep, "views")
    depth = np.load(os.path.join(d, f"{'rdepth' if source == 'rdepth' else 'depth'}_{name}.npy")).astype(np.float32)
    if depth.shape != mask.shape:
        raise ValueError(f"view {name}: depth {depth.shape} and image {mask.shape} differ")
    valid = mask & np.isfinite(depth) & (depth > 0)
    if source == "scene":
        valid &= np.asarray(Image.open(os.path.join(d, f"vis_{name}.png")).convert("L")) > 127
    return np.where(valid, depth, 0.0).astype(np.float32)


def unproject(depth, K, c2w):
    """(H, W) z-depth, K in continuous pixel coordinates (pixel centre at index + 0.5), OpenCV c2w -> (M, 3) world
    points of the pixels with depth > 0."""
    v, u = np.nonzero(depth > 0)
    z = depth[v, u].astype(np.float64)
    K, c2w = np.asarray(K, np.float64), np.asarray(c2w, np.float64)
    cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def sphere_check(prep, depth, K, c2w, pad=1.1):
    """share of the unprojected depth pixels inside the object sphere of object.json (x pad): ~1 when depth, K and
    c2w agree with the prep dir's object frame. None without object.json / without a valid pixel."""
    path = os.path.join(prep, "object.json")
    if not os.path.exists(path) or not (depth > 0).any():
        return None
    with open(path) as f:
        obj = json.load(f)
    if "sphere_centre" not in obj:
        return None
    p = unproject(depth, K, c2w)
    return float((np.linalg.norm(p - np.asarray(obj["sphere_centre"]), axis=1) <= pad * obj["sphere_radius"]).mean())


def write_inputs(prep, variant, dst, max_views=8, min_px=64, p3_depth="auto", norm="cameras"):
    """Write the GenIA capture of a variant to dst (module docstring, "inputs/") -> the meta dict (also views.json).
    Views whose mask has fewer than min_px pixels are left out (GenIA cannot crop them); frames are renumbered."""
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant}: one of {tuple(VARIANTS)}")
    kind, with_depth = VARIANTS[variant]
    with open(os.path.join(prep, "views", "cams.json")) as f:
        cams = json.load(f)[:max_views]
    source = depth_source(prep, [c["name"] for c in cams], p3_depth) if with_depth else None

    shutil.rmtree(dst, ignore_errors=True)
    for sub in ("rgbs", "segmentations", "rgba") + (("depth",) if with_depth else ()):
        os.makedirs(os.path.join(dst, sub))
    kept, dropped = [], []
    for cam in cams:
        rgb, mask = load_view(prep, cam["name"], kind)
        if rgb.shape[:2] != (cam["H"], cam["W"]):
            raise ValueError(f"view {cam['name']}: image {rgb.shape[:2]} but cams.json says {(cam['H'], cam['W'])}")
        depth = load_depth(prep, cam["name"], mask, source) if with_depth else None
        n_mask = int(mask.sum())
        n_depth = int((depth > 0).sum()) if with_depth else None
        if n_mask < min_px or (with_depth and n_depth < min_px):
            dropped.append({"name": cam["name"], "mask_px": n_mask, "depth_px": n_depth})
            continue
        kept.append({"cam": cam, "rgb": rgb, "mask": mask, "depth": depth, "mask_px": n_mask, "depth_px": n_depth})
    if not kept:
        raise RuntimeError(f"{variant}: no usable view (every mask has fewer than {min_px} px)")
    if len({v["rgb"].shape[:2] for v in kept}) != 1:
        raise ValueError(f"{variant}: the views differ in size, GenIA takes one size per capture")

    s, t = world_normalisation([v["cam"]["c2w"] for v in kept], norm)
    cameras, views = [], []
    for i, v in enumerate(kept):
        stem, cam = f"{i:05d}", v["cam"]
        Image.fromarray(v["rgb"]).save(os.path.join(dst, "rgbs", stem + ".png"))
        Image.fromarray(v["mask"].astype(np.uint8) * OBJECT_ID).save(os.path.join(dst, "segmentations", stem + ".png"))
        Image.fromarray(np.dstack([v["rgb"], v["mask"].astype(np.uint8) * 255])).save(os.path.join(dst, "rgba", stem + ".png"))
        row = {"frame": i, "name": cam["name"], "mask_px": v["mask_px"]}
        if with_depth:
            np.save(os.path.join(dst, "depth", stem + ".npy"), v["depth"])
            d = v["depth"][v["depth"] > 0]
            row.update(depth_px=v["depth_px"], depth_min=float(d.min()), depth_median=float(np.median(d)),
                       depth_max=float(d.max()), depth_in_sphere=sphere_check(prep, v["depth"], cam["K"], cam["c2w"]))
        views.append(row)
        cameras.append({"frame": i, "view": i, "c2w": normalise_c2w(cam["c2w"], s, t).tolist(),
                        "K": np.asarray(cam["K"], np.float64).tolist()})
    with open(os.path.join(dst, "poses.json"), "w") as f:
        json.dump({"cameras": cameras}, f)
    meta = {"variant": variant, "kind": kind, "depth_source": source, "views": views, "dropped": dropped,
            "size_hw": list(kept[0]["rgb"].shape[:2]),
            "normalisation": {"s": s, "t": np.asarray(t).tolist(), "mode": norm,
                              "formula": "x_norm = s * (x_world - t); depth_norm = s * depth"}}
    with open(os.path.join(dst, "views.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def load_capture_depths(dst, meta):
    """inputs/depth/NNNNN.npy -> {frame index: (H, W) float32 in NORMALISED units, 0 = not used}."""
    s = meta["normalisation"]["s"]
    return {v["frame"]: np.load(os.path.join(dst, "depth", f"{v['frame']:05d}.npy")) * np.float32(s)
            for v in meta["views"]}


# ------------------------------------------------------------------------------------------ p3: our depth
def _nearest_crop_resize(image, target_hw):
    """GenIA's core.utils.sequence._crop_resize_image with cv2.INTER_NEAREST (scale to cover, centre crop)."""
    import cv2
    from genia.core.utils.sequence import _crop_resize_image
    return _crop_resize_image(image, tuple(target_hw), interp=cv2.INTER_NEAREST)


def _genia_pointmap(depth, K, valid):
    from genia.core.utils.depth import depth_to_pointmap
    return depth_to_pointmap(depth, K, valid_mask=valid)


def override_depth(sequence, depths, crop=None, pointmap=None, obj_id=OBJECT_ID):
    """Replace the depth products of every frame of a GenIA Sequence by ours (module docstring, p3).

    sequence: genia.core.utils.sequence.Sequence after run_preprocessing (duck-typed: _frame_keys, _asset_indices,
    downscale_factor, sequence[key] -> FrameData with masks, K_matrix, depth_map_z, valid_mask, pointmap).
    depths: {asset index = frame of poses.json: (H0, W0) z-depth at the ORIGINAL image size, in the units of
    poses.json's world, 0 = not used}.
    Per frame: depth -> crop(depth, model (H, W)); valid = object mask & depth > 0; depth_map_z = depth (0 where
    invalid), valid_mask = valid, pointmap = pointmap(depth, K_matrix, valid) with NaN where invalid.
    -> per-frame statistics, incl. the median ratio of the replaced (map-anything) depth to ours on the valid pixels.
    """
    crop = crop or _nearest_crop_resize
    pointmap = pointmap or _genia_pointmap
    if getattr(sequence, "downscale_factor", 1) != 1:
        raise ValueError("override_depth: dataset.downscale_factor must be 1")
    rows = []
    for fk, asset in zip(sequence._frame_keys, sequence._asset_indices):
        if asset not in depths:
            raise KeyError(f"override_depth: no depth for frame {asset}")
        frame = sequence[fk]
        hw = tuple(frame.depth_map_z.shape)
        ours = np.asarray(crop(np.ascontiguousarray(depths[asset], dtype=np.float32), hw), np.float32)
        if ours.shape != hw:
            raise ValueError(f"frame {asset}: cropped depth {ours.shape}, model resolution {hw}")
        mask = np.asarray(frame.masks[obj_id], bool)
        valid = mask & np.isfinite(ours) & (ours > 0)
        if not valid.any():
            raise ValueError(f"frame {asset}: no pixel with our depth inside the object mask")
        old, old_valid = np.asarray(frame.depth_map_z), frame.valid_mask
        both = valid & np.isfinite(old) & (old > 0) & (True if old_valid is None else np.asarray(old_valid, bool))
        ratio = float(np.median(old[both] / ours[both])) if both.any() else None
        depth = np.where(valid, ours, 0.0).astype(np.float32)
        pm = np.asarray(pointmap(depth, frame.K_matrix, valid), np.float32)
        pm[~valid] = np.nan
        frame.depth_map_z, frame.valid_mask, frame.pointmap = depth, valid, pm
        rows.append({"frame": int(asset), "model_hw": list(hw), "mask_px": int(mask.sum()), "valid_px": int(valid.sum()),
                     "replaced_over_ours_median": ratio, "depth_median": float(np.median(depth[valid]))})
    return rows


def crop_stats(sequence, obj_id=OBJECT_ID):
    """per frame: the model resolution and the object's mask pixels there (a centre crop can cut the object)."""
    return [{"frame": int(a), "model_hw": list(sequence[fk].depth_map_z.shape),
             "mask_px": int(np.asarray(sequence[fk].masks[obj_id]).sum())}
            for fk, a in zip(sequence._frame_keys, sequence._asset_indices)]


# ------------------------------------------------------------------------------------------------ output
def export_world(ply, out_npz, s, t):
    """GenIA's final/gaussians/world.ply (3DGS PLY, DC only, in the normalised world) -> gen_gs.npz in the scene world.
    -> the number of Gaussians."""
    from plyfile import PlyData
    names = PlyData.read(ply)["vertex"].data.dtype.names
    if any(n.startswith("f_rest_") for n in names):
        raise ValueError(f"{ply}: DC-only SH expected")
    g = denormalise_gaussians(gen_io.from_3dgs_ply(ply), s, t)
    return len(gen_io.save_raw(out_npz, **g)["xyz"])


def recipe_of(gen_object_py):
    """(RECIPE, WARMUP) as written in GenIA's leonardo/gen_object.py (parsed, not imported)."""
    with open(gen_object_py) as f:
        tree = ast.parse(f.read())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in ("RECIPE", "WARMUP"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found.get("RECIPE"), found.get("WARMUP")


# ------------------------------------------------------------------------------------------------- GenIA
class Genia:
    """GenIA in this process, as leonardo/gen_object.py sets it up: the SAM 3D backbone and map-anything stay
    resident between runs; run_preprocessing is wrapped (timing, the p3 depth override, the crop statistics)."""

    def __init__(self, workdir):
        os.environ["LIDRA_SKIP_INIT"] = "1"  # as genia.core.run: before any sam3d_objects import
        os.makedirs(workdir, exist_ok=True)
        os.chdir(workdir)                    # a writable cwd: nothing relative may land in the colleague's checkout
        import torch
        from hydra import compose, initialize_config_dir

        import genia.core.preprocessing as GP
        from genia.core.paths import GENIA_ROOT as root
        from genia.core.run import run
        from genia.core.utils.model_cache import ModelCache

        self.torch, self.compose, self.initialize, self.run_cfg = torch, compose, initialize_config_dir, run
        self.config_dir = str(root / "core/configs")
        self.depths = None   # set per run: {frame: normalised depth} (p3) or None
        self.prep = {}
        original = GP.run_preprocessing

        def preprocessing(*args, **kwargs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sequence = original(*args, **kwargs)
            torch.cuda.synchronize()
            self.prep = {"seconds": time.perf_counter() - t0, "orig_hw": list(getattr(sequence, "orig_hw", ())),
                         "frames": crop_stats(sequence)}
            if self.depths is not None:
                self.prep["depth_override"] = override_depth(sequence, self.depths)
                for r in self.prep["depth_override"]:
                    log(f"  [p3] frame {r['frame']}: our depth on {r['valid_px']} of {r['mask_px']} mask px at "
                        f"{r['model_hw']}, replaced / ours = {r['replaced_over_ours_median']}")
            return sequence

        GP.run_preprocessing = preprocessing                           # core/run.py imports it at call time
        GP.emit_preprocessing_outputs = lambda cfg, sequence: None     # the preprocessing/ panels: viz only
        ModelCache.release_reconstruction_models = lambda self, keep=None: None  # map-anything stays resident

    def run(self, capture, out, overrides, depths=None):
        """One GenIA run on <capture> (= <dataset.path>/<scene>) into out -> the preprocessing record."""
        self.depths, self.prep = depths, {}
        try:
            with self.initialize(config_dir=self.config_dir, version_base=None):
                cfg = self.compose("genia", [*RECIPE, f"dataset.path={os.path.dirname(capture)}",
                                             f"dataset.scene_name={os.path.basename(capture)}",
                                             f"output.output_dir={out}", *overrides])
            self.run_cfg(cfg)
        finally:
            self.depths = None
            self.torch.cuda.empty_cache()
        return self.prep


# -------------------------------------------------------------------------------------------------- main
RESULTS = ("gen_gs.npz", "info.json", "failed.json")


def run_dir(args, variant):
    return os.path.join(args.out, f"genia_{variant}{args.tag}")


def prepare_variant(args, variant):
    """Clear the run dir's results and write inputs/ -> meta."""
    run = run_dir(args, variant)
    os.makedirs(run, exist_ok=True)
    for f in RESULTS:  # no stale result next to a failure
        if os.path.exists(os.path.join(run, f)):
            os.remove(os.path.join(run, f))
    shutil.rmtree(os.path.join(run, "work"), ignore_errors=True)
    meta = write_inputs(args.prep, variant, os.path.join(run, CAPTURE), args.max_views, args.min_px, args.p3_depth,
                        args.norm)
    for d in meta["dropped"]:
        log(f"[{variant}] view {d['name']} left out: mask {d['mask_px']} px, depth {d['depth_px']} px")
    if meta["depth_source"]:
        inside = [v["depth_in_sphere"] for v in meta["views"] if v["depth_in_sphere"] is not None]
        log(f"[{variant}] depth source {meta['depth_source']}; share of the depth pixels inside the object sphere: "
            f"{'n/a' if not inside else f'{min(inside):.3f}..{max(inside):.3f}'}")
    return meta


def fail(args, variant, error):
    os.makedirs(run_dir(args, variant), exist_ok=True)
    with open(os.path.join(run_dir(args, variant), "failed.json"), "w") as f:
        json.dump({"variant": variant, "error": error}, f, indent=1)


def run_variant(genia, args, variant, meta, overrides):
    torch = genia.torch
    run = run_dir(args, variant)
    capture, work = os.path.join(run, CAPTURE), os.path.join(run, "work")
    depths = load_capture_depths(capture, meta) if meta["depth_source"] else None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    prep = genia.run(capture, work, overrides, depths)
    torch.cuda.synchronize()
    seconds = time.time() - t0
    norm = meta["normalisation"]
    n = export_world(os.path.join(work, "final/gaussians/world.ply"), os.path.join(run, "gen_gs.npz"), norm["s"], norm["t"])
    with open(os.path.join(work, "final/timing.json")) as f:
        timing = json.load(f)
    blocks = {k: b["core_seconds"] for k, b in timing["blocks"].items() if b["status"] == "ran"}
    final_pt = os.path.join(work, "final/final.pt")  # the whole pipeline state, never read again
    if os.path.exists(final_pt):
        os.remove(final_pt)
    info = {"variant": variant, "run": os.path.basename(run), "generator": "GenIA (SAM 3D Objects + map-anything)",
            "cond": meta["kind"], "views": [v["name"] for v in meta["views"]],
            "views_dropped": [d["name"] for d in meta["dropped"]], "size_hw": meta["size_hw"],
            "gaussians": n, "output": "gen_gs.npz", "frame": "world", "seconds": seconds,
            "peak_gb": max(torch.cuda.max_memory_allocated() / 2 ** 30, (timing.get("peak_alloc_mb") or 0) / 1024),
            "genia_seconds": prep.get("seconds", 0.0) + sum(blocks.values()),
            "preprocessing_seconds": prep.get("seconds"), "block_seconds": blocks,
            "genia_peak_alloc_mb": timing.get("peak_alloc_mb"), "warm": not args.no_warmup,
            "normalisation": norm, "depth_source": meta["depth_source"], "input_views": meta["views"],
            "preprocessing": {k: v for k, v in prep.items() if k != "seconds"},
            "K_convention": "poses.json K = cams.json K (continuous pixel coordinates, centre of pixel i at i + 0.5)",
            "seed": args.seed, "recipe": RECIPE, "overrides": overrides, "prep": args.prep}
    with open(os.path.join(run, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    log(f"[{variant}] {len(meta['views'])} views -> {n} Gaussians, {seconds:.0f} s (GenIA {info['genia_seconds']:.0f} s),"
        f" peak {info['peak_gb']:.1f} GB -> {run}/gen_gs.npz")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="output/completion/complete_gen7/<name>/k<k>; runs go to genia_<variant>")
    ap.add_argument("--variants", "--variant", nargs="+", default=["p1", "p2", "p3"], choices=list(VARIANTS))
    ap.add_argument("--tag", default="", help="appended to the run names")
    ap.add_argument("--max_views", type=int, default=8)
    ap.add_argument("--min_px", type=int, default=64, help="views whose mask (p3: masked depth) has fewer pixels are left out")
    ap.add_argument("--p3_depth", choices=["auto", "rdepth", "scene"], default="auto",
                    help="p3: rdepth_NN.npy (object alone) | depth_NN.npy (full scene) where the object is visible")
    ap.add_argument("--norm", choices=["cameras", "none"], default="cameras", help="world normalisation fed to GenIA")
    ap.add_argument("--seed", type=int, default=42, help="processing.seed (GenIA's default: 42)")
    ap.add_argument("--override", nargs="*", default=[], help="extra hydra overrides for GenIA (after the recipe)")
    ap.add_argument("--no_warmup", action="store_true", help="skip gen_object.py's few-step warm-up run")
    ap.add_argument("--prepare_only", action="store_true", help="write inputs/ and stop (no GPU, no model)")
    ap.add_argument("--workdir", default=None, help="writable cwd for GenIA (default $TMPDIR/genia_cwd)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.prep, args.out = os.path.abspath(args.prep), os.path.abspath(args.out)  # the cwd changes below
    args.variants = list(dict.fromkeys(args.variants))
    workdir = os.path.abspath(args.workdir or os.path.join(os.environ.get("TMPDIR", "/tmp"), "genia_cwd"))
    overrides = [f"processing.seed={args.seed}", *args.override]
    os.makedirs(args.out, exist_ok=True)

    failed, metas = [], {}
    for variant in args.variants:  # inputs first: cheap, and a missing file shows before the models load
        try:
            metas[variant] = prepare_variant(args, variant)
        except Exception:
            traceback.print_exc()
            fail(args, variant, traceback.format_exc())
            log(f"[ERROR] variant {variant}: inputs failed, continuing")
            failed.append(variant)
    if args.prepare_only or not metas:
        if failed:
            log(f"[ERROR] failed variants: {' '.join(failed)}")
            sys.exit(1)
        log(f"[INFO] inputs written: {' '.join(metas)}")
        return

    genia = Genia(workdir)
    if not args.no_warmup:
        first = next(iter(metas))
        capture, warm = os.path.join(run_dir(args, first), CAPTURE), os.path.join(run_dir(args, first), "warmup")
        try:  # every block at a few steps: loads the lazily loaded models, so the variants' seconds are warm
            t0 = time.time()
            genia.run(capture, warm, [*overrides, *WARMUP],
                      load_capture_depths(capture, metas[first]) if metas[first]["depth_source"] else None)
            log(f"[INFO] warm-up on {first}: {time.time() - t0:.0f} s")
        except Exception:
            traceback.print_exc()
            log("[WARN] the warm-up run failed; running the variants anyway")
        shutil.rmtree(warm, ignore_errors=True)
    for variant, meta in metas.items():
        try:
            run_variant(genia, args, variant, meta, overrides)
        except Exception:
            traceback.print_exc()
            fail(args, variant, traceback.format_exc())
            log(f"[ERROR] variant {variant} failed, continuing")
            failed.append(variant)
        genia.torch.cuda.empty_cache()
    if failed:
        log(f"[ERROR] failed variants: {' '.join(failed)}")
        sys.exit(1)
    log(f"[INFO] all variants done: {' '.join(args.variants)}")


if __name__ == "__main__":
    main()
