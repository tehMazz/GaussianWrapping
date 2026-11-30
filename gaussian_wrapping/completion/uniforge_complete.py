"""gen7 study, UniForge3D arm (g7_uniforge overlay env): UniForge3D on the prep views, without and with our 3D.

    python gaussian_wrapping/completion/uniforge_complete.py --prep <prep dir> --out <object dir> \
        [--variants p1 p2 p3] [--seed 0] [--max_views 8] [--yaw_offset auto|0|90|180|270] [--p3_fill 0.97]
    python gaussian_wrapping/completion/uniforge_complete.py --check      (GPU import check + weight files, no model load)

UniForge3D (github.com/xibushu/UniForge3D, arXiv 2610.15357; TRELLIS.2 backbone): unposed RGBA views -> stage 1 joint
VGGT + DiT sparse structure (64^3) -> shape 512 on its 32^3 cells -> mesh -> re-voxelised, AABB-normalised 64^3 ->
shape 1024 -> PBR texture -> prediction.glb. View 0 (sorted file names) is the anchor: the model's frame follows the
anchor's azimuth and keeps the object upright. One model load, then one dir <out>/uniforge_<variant> per variant:
  p1  views only, kind photo_vis (the photo cut by the object's visible mask)                  -> gen_gs_raw.npz
  p2  views only, kind gw_render (the object alone rendered by our GW model; gw while
      views/render_<i>.png are missing)                                                        -> gen_gs_raw.npz
  p3  our 3D inside the generator: stage 1 is skipped, _generate_structure returns OUR completed 64^3 structure
      (<out>/rvg_p3/coords64.npy, (N, 3) voxel indices in our object cube; fallback: coords64 + yaw of
      <out>/rvg_p3/gen_gs.npz) moved into the model's frame, the rest of pipeline.run() is untouched   -> gen_gs.npz
Views: the --max_views prep views (order_views: the largest visible_px first = the anchor; all 8 by default).
The background remover (gated briaai/RMBG-2.0, built unconditionally upstream) is replaced by a stub: every input
has alpha. DINOv3 = the ungated byte-identical mirror camenduru/dinov3-vitl16-pretrain-lvd1689m, by local path.

Frames. Model cube [-0.5, 0.5]^3, z up, voxel (i, j, k) = floor(((x, y, z) + 0.5) * 64) as ours (decoded_coordinates,
view_router, surface_voxelize). prediction.glb is y up: (x, y, z)_model -> (x, z, -y)_glb (utils/mesh.py,
utils/texture_baking.py), undone by GLB_TO_MODEL. p1 / p2: gen_gs_raw.npz = from_mesh_file(prediction.glb) in the
model's z-up frame, up = (0, 0, 1); completion/register.py finds the similarity.
p3: q_model = s1 Rz(yaw) (p_obj - c1). yaw = MODEL_ANCHOR_AZ - (azimuth of the anchor camera in our object cube)
+ --yaw_offset. MODEL_ANCHOR_AZ = -90 deg (the anchor camera on the model's -y side, x to its right) is the
TRELLIS.2-family front view (completion/pixal3d_complete.py FRONT, validated there; the GLB export sends model -y to
glTF +z, glTF's front): the paper only says "front direction = the anchor's viewing azimuth", the released code has
no camera, so this is NOT verified. --yaw_offset auto (default) therefore probes 0 / 90 / 180 / 270: the
structure-conditioned VGGT point maps of the views are predicted for each rotated structure and the share of
foreground pixels that land in an occupied voxel is the score; an offset other than 0 is taken only when it beats
0 by PROBE_MARGIN. s1, c1: the rotated structure's box centred and its longest side scaled to --p3_fill of the cube
(the training structures are AABB-normalised objects; 0 = keep our scale and centre). The pipeline then normalises
the shape-512 mesh again (normalize_to_cube, target 0.9998; captured) before shape 1024: q_final = N q_model. The
Gaussians of the GLB are moved by the inverse chain and frame.to_world -> gen_gs.npz (world; no registration).
Every run writes inputs/<order>_<view>.png (the RGBA files fed), prediction.glb, coords64_gen.npy (the structure the
shape stage got, model frame) and info.json; a failed run writes failed.json and does not stop the others (exit 1).
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)  # frame.py, cond_views.py, gen_io.py only: gaussian_wrapping/ stays off the path

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from cond_views import load_cond_rgba  # noqa: E402
from frame import ObjectFrame, mat_to_quat, quat_mul, rot_z  # noqa: E402
from gen_io import from_mesh_file, rgb_to_f_dc, save_raw  # noqa: E402

UNIFORGE = os.environ.get("UNIFORGE_ROOT", "/leonardo_work/IscrC_EditGS/repos/gen7_ext/UniForge3D")
WEIGHTS_REPO, WEIGHTS_REV = "xibushu/UniForge3D", "a084333f2aae0213e85b9a4541752d1221d618db"
DINO_MIRROR = "camenduru/dinov3-vitl16-pretrain-lvd1689m"  # = the gated facebook/dinov3-vitl16-pretrain-lvd1689m
VARIANTS = {"p1": "photo_vis", "p2": "gw_render", "p3": "gw_render"}
GLB_TO_MODEL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # (x, y, z)_glb -> (x, -z, y)
MODEL_ANCHOR_AZ = -90.0  # deg, azimuth of the anchor camera in the model's frame (module docstring: not verified)
PROBE_OFFSETS, PROBE_MARGIN = (0.0, 90.0, 180.0, 270.0), 0.10
ALPHA_FLOOR = 13     # alpha below 5% is zeroed: upstream crops to alpha > 0, a faint halo would shrink the object
MIN_ALPHA_PX = 256   # a view with less foreground is not fed
CHAIN_FILES = ("gen_gs.npz", "gen_gs_raw.npz", "register.json", "register_preview.jpg", "info.json", "failed.json",
               "prediction.glb", "coords64_gen.npy", "inputs", "select", "model", "renders_labels")


# ------------------------------------------------------------------------------------------- views (CPU)
def camera_azimuth(c2w, frame):
    """deg, azimuth (atan2(y, x)) of an OpenCV c2w camera's centre in the object cube."""
    p = frame.to_obj(np.asarray(c2w, np.float64)[:3, 3])
    return float(np.degrees(np.arctan2(p[1], p[0])))


def order_views(cams, frame, max_views=8, min_frac=0.3):
    """cams.json entries -> the views fed, the largest visible_px first (the anchor). When max_views caps them: the
    anchor, then greedily the view farthest in azimuth from those taken, among the views with visible_px >=
    min_frac x the anchor's (all of them when too few)."""
    cams = sorted(cams, key=lambda c: -c["visible_px"])
    if len(cams) <= max_views:
        return cams
    good = [c for c in cams if c["visible_px"] >= min_frac * cams[0]["visible_px"]]
    pool = good if len(good) >= max_views else cams
    az = {c["name"]: camera_azimuth(c["c2w"], frame) for c in pool}
    taken = [pool[0]]
    while len(taken) < max_views:
        def gap(c):
            return min(abs((az[c["name"]] - az[t["name"]] + 180.0) % 360.0 - 180.0) for t in taken)
        taken.append(max((c for c in pool if c not in taken), key=gap))  # ties: the larger visible_px (pool order)
    return sorted(taken, key=lambda c: -c["visible_px"])


def input_kind(prep, cams, variant):
    """the kind fed: gw_render falls back to gw while a views/render_<i>.png is missing."""
    kind = VARIANTS[variant]
    if kind == "gw_render" and not all(os.path.exists(os.path.join(prep, "views", f"render_{c['name']}.png")) for c in cams):
        kind = "gw"
    return kind


def clean_alpha(rgba, floor=ALPHA_FLOOR):
    out = np.array(rgba, dtype=np.uint8)
    out[..., 3][out[..., 3] < floor] = 0
    return out


def write_inputs(prep, cams, kind, out_dir):
    """-> (paths in feeding order, views kept, names dropped). Files <order>_<name>.png: upstream sorts by name and
    uses a non-opaque RGBA input's alpha as is (a fully opaque one would go to the background remover: refused)."""
    paths, kept, dropped = [], [], []
    for c in cams:
        rgba = clean_alpha(load_cond_rgba(prep, c["name"], kind))
        if int((rgba[..., 3] > 127).sum()) < MIN_ALPHA_PX:
            dropped.append(c["name"])
            continue
        if (rgba[..., 3] == 255).all():
            raise ValueError(f"view {c['name']} ({kind}): fully opaque alpha, no object mask")
        path = os.path.join(out_dir, f"{len(paths):02d}_{c['name']}.png")
        Image.fromarray(rgba).save(path)  # (H, W, 4) uint8 = RGBA
        paths.append(path)
        kept.append(c)
    if not paths:
        raise ValueError(f"no {kind} view with >= {MIN_ALPHA_PX} foreground pixels")
    return paths, kept, dropped


# ------------------------------------------------------------------------------------------- frames (CPU)
def anchor_yaw(azimuth_deg, offset=0.0):
    """yaw (deg) of q_model = Rz(yaw) p_obj that puts a camera at azimuth_deg (object cube) at MODEL_ANCHOR_AZ."""
    return float((MODEL_ANCHOR_AZ - azimuth_deg + offset + 180.0) % 360.0 - 180.0)


def similarity(s=1.0, R=None, t=None):
    """4x4 of x -> s R x + t."""
    M = np.eye(4)
    M[:3, :3] = s * (np.eye(3) if R is None else np.asarray(R, np.float64))
    M[:3, 3] = 0.0 if t is None else np.asarray(t, np.float64)
    return M


def decompose(M):
    """4x4 similarity -> (s, R, t)."""
    A = np.asarray(M, np.float64)[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    return s, A / s, np.asarray(M, np.float64)[:3, 3].copy()


def model_from_obj(coords, yaw, fill=0.97, res=64):
    """4x4 of q_model = s Rz(yaw) (p_obj - c): the occupied voxels' box after the yaw (voxel boxes, not centres)
    centred in the cube and its longest side scaled to `fill` (0: s = 1, c = 0)."""
    R = rot_z(yaw)
    if not fill:
        return similarity(1.0, R)
    q = ((np.asarray(coords, np.float64) + 0.5) / res - 0.5) @ R.T
    a = np.deg2rad(yaw)
    h = 0.5 / res * np.array([abs(np.cos(a)) + abs(np.sin(a))] * 2 + [1.0])  # half extent of a rotated voxel
    lo, hi = q.min(0) - h, q.max(0) + h
    s = fill / float((hi - lo).max())
    return similarity(s, R, -s * (lo + hi) / 2)


def resample_structure(coords, M, res=64, sub=2):
    """(N, 3) occupied voxels of the object cube -> (M, 3) int32 occupied voxels of the model cube under the 4x4
    similarity M (q = M p), in np.argwhere order. Backward mapping: a model voxel is on when any of its sub^3 inner
    sample points (at +-1/4 voxel for sub = 2) falls in an occupied source voxel; exact (a permutation of the
    voxels) for s = 1 and a yaw of k x 90 deg, no holes otherwise (at most ~half a voxel thicker)."""
    src = np.zeros((res,) * 3, bool)
    c = np.asarray(coords, np.int64)
    src[c[:, 0], c[:, 1], c[:, 2]] = True
    s, R, t = decompose(M)
    centre = (np.arange(res) + 0.5) / res - 0.5
    q = np.stack(np.meshgrid(centre, centre, centre, indexing="ij"), -1).reshape(-1, 3)
    d = (np.arange(sub) + 0.5) / sub - 0.5
    occ = np.zeros(len(q), bool)
    for off in np.stack(np.meshgrid(d, d, d, indexing="ij"), -1).reshape(-1, 3) / res:
        p = ((q + off) - t) @ R / s  # R^T (q - t) / s, row form
        idx = np.floor((p + 0.5) * res + 1e-9).astype(np.int64)
        inside = np.all((idx >= 0) & (idx < res), axis=1)
        idx = np.clip(idx, 0, res - 1)
        occ |= inside & src[idx[:, 0], idx[:, 1], idx[:, 2]]
    return np.argwhere(occ.reshape((res,) * 3)).astype(np.int32)


def coords32_from_64(coords64):
    """occupied 32^3 cells of a 64^3 structure (max-pool 2, as decoded_coordinates), argwhere order."""
    return np.unique(np.asarray(coords64, np.int64) // 2, axis=0).astype(np.int32)


def batch_coords(xyz):
    """(N, 3) -> (N, 4) int32 [batch = 0, x, y, z], the pipelines' coords format."""
    xyz = np.asarray(xyz, np.int32)
    return np.concatenate([np.zeros((len(xyz), 1), np.int32), xyz], 1)


def load_our_structure(obj_dir, res=64):
    """OUR completed 64^3 structure in the object cube -> ((N, 3) int, source) or (None, reason).
    <obj_dir>/rvg_p3/coords64.npy, else rvg_p3/gen_gs.npz (coords64 in the generator cube at `yaw`: p = Rz(yaw)^T q)."""
    path = os.path.join(obj_dir, "rvg_p3", "coords64.npy")
    if os.path.exists(path):
        c = np.load(path)
        if c.ndim == 2 and c.shape[1] == 4:  # [batch, x, y, z]
            c = c[:, 1:]
        src = "rvg_p3/coords64.npy"
    else:
        path = os.path.join(obj_dir, "rvg_p3", "gen_gs.npz")
        if not os.path.exists(path):
            return None, f"{os.path.join(obj_dir, 'rvg_p3')}/coords64.npy (or gen_gs.npz with coords64) is missing"
        with np.load(path) as z:
            if "coords64" not in z.files or "yaw" not in z.files:
                return None, f"{path} has no coords64 / yaw"
            c = resample_structure(z["coords64"], similarity(1.0, rot_z(-float(z["yaw"]))), res)
        src = "rvg_p3/gen_gs.npz"
    c = np.asarray(c)
    if c.ndim != 2 or c.shape[1] != 3 or len(c) == 0 or c.min() < 0 or c.max() >= res:
        return None, f"{path}: not (N, 3) voxel indices in [0, {res})"
    return np.unique(c.astype(np.int64), axis=0), src


def move_gaussians(g, M):
    """save_raw-style dict (xyz, scale, rotation wxyz, opacity, rgb | f_dc) moved by the 4x4 similarity M."""
    s, R, t = decompose(M)
    out = dict(g)
    out["xyz"] = np.asarray(g["xyz"], np.float64) @ (s * R).T + t
    out["scale"] = np.asarray(g["scale"], np.float64) * s
    out["rotation"] = quat_mul(mat_to_quat(R), g["rotation"])
    return out


def world_from_final(frame, M_model_from_obj, M_norm):
    """4x4 of x_world = W p_obj, p_obj = M_model_from_obj^-1 N^-1 q_final (N = upstream's normalize_to_cube)."""
    W = similarity(frame.scale, frame.R, frame.centre)
    return W @ np.linalg.inv(M_model_from_obj) @ np.linalg.inv(np.asarray(M_norm, np.float64))


def glb_gaussians(glb, n):
    """prediction.glb -> Gaussians (save_raw arguments, with rgb) in the model's z-up frame."""
    return move_gaussians(from_mesh_file(glb, n=n), similarity(1.0, GLB_TO_MODEL))


def save_world(path, g, **extra):
    """gen_gs.npz, trellis_complete.py's keys (world frame, activated)."""
    q = np.asarray(g["rotation"], np.float64)
    np.savez_compressed(
        path, xyz=g["xyz"].astype(np.float32), scale=g["scale"].astype(np.float32),
        rotation=(q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32),
        opacity=np.asarray(g["opacity"], np.float32), f_dc=rgb_to_f_dc(g["rgb"]).astype(np.float32), **extra)
    return len(g["xyz"])


def weight_files(config, snapshot):
    """every file pipeline.json needs -> [(label, path or None)], resolved in the offline HF cache."""
    from huggingface_hub import try_to_load_from_cache

    def hub(ref, suffixes=("",)):
        out = []
        for suf in suffixes:
            p = try_to_load_from_cache(ref["repo_id"], ref["filename"] + suf, revision=ref.get("revision"))
            out.append((f"{ref['repo_id']}:{ref['filename']}{suf}", p if isinstance(p, str) else None))
        return out

    def local(rel):
        p = os.path.join(snapshot, rel)
        return [(rel, p if os.path.isfile(p) else None)]

    files, dec = [], (".json", ".safetensors")
    for stage in ("sparse_structure", "structured_latent_512", "structured_latent_1024", "texture"):
        w = config[stage]["weights"]
        for key in ("checkpoint", "adapter_checkpoint", "dit_base", "vggt_base", "base_checkpoint"):
            if key in w:
                files += hub(w[key]) if isinstance(w[key], dict) else local(w[key])
        if "decoder" in config[stage]:
            files += hub(config[stage]["decoder"]["checkpoint"], dec)
    for key in ("shape_decoder_checkpoint", "texture_decoder_checkpoint"):
        files += hub(config["texture"][key], dec)
    files += local(config["conditioner"]["vggt_feature_extractor"]["checkpoint_path"])
    return files


def local_config(weights=None, dino=None):
    """-> (config dict with DINOv3 remapped to the local mirror, UniForge3D snapshot dir). Offline HF cache."""
    from huggingface_hub import snapshot_download
    snapshot = weights or os.environ.get("UNIFORGE_WEIGHTS") or snapshot_download(
        WEIGHTS_REPO, revision=WEIGHTS_REV, local_files_only=True)
    with open(os.path.join(snapshot, "pipeline.json")) as f:
        config = json.load(f)
    config["external_models"]["dino"] = dino or os.environ.get("UNIFORGE_DINO") or snapshot_download(
        DINO_MIRROR, local_files_only=True)
    return config, snapshot


# ------------------------------------------------------------------------------------------- model (GPU)
def import_uniforge():
    """UniForge3D's module (flex_gemm / o_voxel need a GPU at import: Triton's driver) with the gated background
    remover replaced by a stub."""
    import torch
    sys.path.insert(0, UNIFORGE)
    import o_voxel  # noqa: F401  before the pipeline, as completion/pixal3d_complete.py (FlexGEMM autotune cache)
    import uniforge3d.pipelines.uniforge3d_image_to_3d as U

    class NoBackgroundRemover:
        def __init__(self, *a, **k):
            self.model = torch.nn.Identity()

        def __call__(self, image):
            raise RuntimeError("an input without alpha reached the background remover (gated model: not installed)")

    U.BackgroundRemover = NoBackgroundRemover
    return U


def load_pipeline(args):
    import tempfile
    U = import_uniforge()
    config, snapshot = local_config(args.weights, args.dino)
    missing = [k for k, p in weight_files(config, snapshot) if p is None]
    if missing:
        raise FileNotFoundError(f"weights missing from the offline cache: {missing}")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(config, f)
    try:
        pipe = U.UniForge3DImageTo3DPipeline.from_config(f.name, weights_root=snapshot, low_vram=not args.high_vram,
                                                         local_files_only=True)
    finally:
        os.remove(f.name)
    return U, pipe


def pointmap_hit(pipe, batch, coords_b):
    """share of the views' foreground pixels whose structure-conditioned point (conditioner's frozen VGGT, as
    StructuredLatentConditioner.encode calls it) lands in an occupied voxel of coords_b ([N, 4]) or a 26-neighbour."""
    import torch
    import torch.nn.functional as F
    dev = pipe.device
    with torch.no_grad(), pipe._use_models(pipe.conditioner):
        packed = coords_b[:, 1:].to(device=dev, dtype=torch.int32).contiguous()
        offsets = torch.tensor([0, len(packed)], device=dev, dtype=torch.long)
        _, _, points, _ = pipe.conditioner.frozen_vggt(
            batch.vggt_images.to(device=dev, dtype=torch.float32), packed, offsets, return_points=True)
        occ = torch.zeros((64,) * 3, device=dev)
        occ[packed[:, 0].long(), packed[:, 1].long(), packed[:, 2].long()] = 1
        occ = F.max_pool3d(occ[None, None], 3, 1, 1)[0, 0] > 0
        p = points.reshape(-1, 3).float()
        m = batch.input_masks.to(dev).reshape(-1) & torch.isfinite(p).all(-1) & ((p >= -0.5) & (p < 0.5)).all(-1)
        n_fg = int(batch.input_masks.sum())
        idx = torch.floor((p[m] + 0.5) * 64).long().clamp(0, 63)
        return float(occ[idx[:, 0], idx[:, 1], idx[:, 2]].sum()) / max(n_fg, 1)


def choose_yaw(pipe, batch, ours, azimuth, yaw_offset, fill):
    """-> (offset used, {offset: point-map hit}); the probe never stops the run."""
    import torch
    scores = {}
    try:
        for off in PROBE_OFFSETS:
            c = resample_structure(ours, model_from_obj(ours, anchor_yaw(azimuth, off), fill))
            scores[off] = pointmap_hit(pipe, batch, torch.from_numpy(batch_coords(c)))
            print(f"[p3] yaw offset {off:5.0f}: point-map hit {scores[off]:.3f}", flush=True)
    except Exception:
        traceback.print_exc()
        print("[WARN] p3 yaw probe failed: offset 0 unless --yaw_offset says otherwise", flush=True)
    if yaw_offset != "auto":
        return float(yaw_offset), scores
    if len(scores) == len(PROBE_OFFSETS):
        best = max(scores, key=scores.get)
        if scores[best] >= scores[0.0] + PROBE_MARGIN:
            return best, scores
    return 0.0, scores


def run_variant(U, pipe, variant, prep, obj_dir, frame, args):
    import torch
    out = os.path.join(obj_dir, f"uniforge_{variant}")
    for stale in CHAIN_FILES:
        p = os.path.join(out, stale)
        shutil.rmtree(p) if os.path.isdir(p) else (os.remove(p) if os.path.exists(p) else None)
    os.makedirs(os.path.join(out, "inputs"))
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    with open(os.path.join(prep, "views", "cams.json")) as f:
        cams = order_views(json.load(f), frame, args.max_views)
    kind = input_kind(prep, cams, variant)
    paths, cams, dropped = write_inputs(prep, cams, kind, os.path.join(out, "inputs"))
    info = {"variant": variant, "kind": kind, "kind_requested": VARIANTS[variant], "views": [c["name"] for c in cams],
            "anchor": cams[0]["name"], "dropped_views": dropped, "seed": args.seed, "low_vram": not args.high_vram,
            "sampler": {k: pipe.config[k]["sampler"] for k in
                        ("sparse_structure", "structured_latent_512", "structured_latent_1024", "texture")}}

    captured, glb = {}, os.path.join(out, "prediction.glb")
    orig_norm, orig_structure = U.normalize_to_cube, pipe._generate_structure

    def norm(vertices, target):
        res = orig_norm(vertices, target)
        captured["norm"] = res[1]
        return res

    M = None
    if variant == "p3":
        ours, src = load_our_structure(obj_dir)
        if ours is None:
            raise FileNotFoundError(f"p3 skipped: {src}")
        az = camera_azimuth(cams[0]["c2w"], frame)
        batch = pipe._preprocess_images(paths)
        off, scores = choose_yaw(pipe, batch, ours, az, args.yaw_offset, args.p3_fill)
        yaw = anchor_yaw(az, off)
        M = model_from_obj(ours, yaw, args.p3_fill)
        c64 = resample_structure(ours, M)
        c32 = coords32_from_64(c64)
        info.update({"structure_source": src, "anchor_azimuth_deg": az, "model_anchor_azimuth_deg": MODEL_ANCHOR_AZ,
                     "yaw_offset": off, "yaw_offset_requested": args.yaw_offset, "yaw_deg": yaw,
                     "pointmap_hit": {str(int(k)): v for k, v in scores.items()}, "p3_fill": args.p3_fill,
                     "model_from_obj": M.tolist(), "voxels_ours": int(len(ours)), "stage1": "skipped (our structure)"})

        def structure(batch, feats):
            return U.SparseStructure(torch.from_numpy(batch_coords(c32)), torch.from_numpy(batch_coords(c64)))
    else:
        def structure(batch, feats):
            s = orig_structure(batch, feats)
            captured["c64"] = s.coords64[:, 1:].cpu().numpy()
            return s
    U.normalize_to_cube, pipe._generate_structure = norm, structure
    try:
        t1 = time.time()
        pipe.run(paths, glb, seed=args.seed, overwrite=True)
        t2 = time.time()
    finally:
        U.normalize_to_cube = orig_norm
        del pipe._generate_structure
    c64 = c64 if variant == "p3" else captured["c64"]
    np.save(os.path.join(out, "coords64_gen.npy"), c64.astype(np.int16))

    g = glb_gaussians(glb, args.gaussians)
    if variant == "p3":
        Wf = world_from_final(frame, M, captured["norm"]["model_to_normalized_4x4"])
        n = save_world(os.path.join(out, "gen_gs.npz"), move_gaussians(g, Wf), yaw=np.float64(info["yaw_deg"]))
        info.update({"world_from_final": Wf.tolist(), "frame": "world"})
    else:
        n = len(save_raw(os.path.join(out, "gen_gs_raw.npz"), up=[0.0, 0.0, 1.0], **g)["xyz"])
        info["frame"] = "generator (z up)"
    import trimesh
    mesh = trimesh.load(glb, force="mesh", process=False)
    info.update({"voxels": int(len(c64)), "gaussians": n, "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
                 "shape512_normalization": captured.get("norm"),
                 "seconds": {"inputs": t1 - t0, "generate": t2 - t1, "export": time.time() - t2, "total": time.time() - t0},
                 "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
    with open(os.path.join(out, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[INFO] uniforge_{variant}: {len(cams)} {kind} views (anchor {info['anchor']}) -> {info['voxels']} voxels, "
          f"{info['faces']} faces, {n} Gaussians ({info['frame']})"
          + (f", yaw {info['yaw_deg']:.1f} (offset {info['yaw_offset']:.0f})" if variant == "p3" else "")
          + f", {info['seconds']['total']:.0f} s, peak {info['peak_gb']:.1f} GB -> {out}", flush=True)


def check():
    """GPU-only imports + every weight file, without loading a model."""
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", flush=True)
    import flash_attn
    import flex_gemm  # noqa: F401
    import cumesh  # noqa: F401
    import nvdiffrast.torch  # noqa: F401
    import peft
    U = import_uniforge()
    print("flash_attn", flash_attn.__version__, "| peft", peft.__version__, "| uniforge3d", os.path.dirname(U.__file__))
    config, snapshot = local_config()
    files = weight_files(config, snapshot)
    for k, p in files:
        print(("  ok      " if p else "  MISSING ") + k)
    print("  dino    ", config["external_models"]["dino"])
    if any(p is None for _, p in files) or not os.path.isfile(os.path.join(config["external_models"]["dino"], "config.json")):
        sys.exit("[ERROR] UniForge3D check: files missing")
    print("[INFO] UniForge3D check OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="GPU import check and weight files only")
    ap.add_argument("--prep")
    ap.add_argument("--out", help="object dir: output/completion/complete_gen7/<name>/k<k>")
    ap.add_argument("--variants", nargs="+", default=["p1", "p2", "p3"], choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_views", type=int, default=8)
    ap.add_argument("--gaussians", type=int, default=200000, help="Gaussians sampled on the mesh")
    ap.add_argument("--yaw_offset", default="auto", choices=["auto", "0", "90", "180", "270"],
                    help="p3: added to the yaw from the anchor camera; auto = point-map probe (module docstring)")
    ap.add_argument("--p3_fill", type=float, default=0.97,
                    help="p3: longest side of our structure's box in the model cube (0 = keep our scale and centre)")
    ap.add_argument("--high_vram", action="store_true", help="keep the stage models on the GPU (upstream --no-low-vram)")
    ap.add_argument("--weights", default=None, help="UniForge3D snapshot dir (default: the offline HF cache)")
    ap.add_argument("--dino", default=None, help="DINOv3 ViT-L/16 dir (default: the ungated mirror in the HF cache)")
    args = ap.parse_args()
    if args.check:
        return check()
    if not args.prep or not args.out:
        ap.error("--prep and --out are required")
    prep, root = os.path.abspath(args.prep), os.path.abspath(args.out)
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    t_load = time.time()
    U, pipe = load_pipeline(args)
    print(f"[INFO] models loaded in {time.time() - t_load:.0f} s", flush=True)

    import torch
    failed = []
    for variant in args.variants:
        try:
            run_variant(U, pipe, variant, prep, root, frame, args)
        except Exception as e:
            traceback.print_exc()
            failed.append(variant)
            out = os.path.join(root, f"uniforge_{variant}")
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "failed.json"), "w") as f:
                json.dump({"variant": variant, "error": f"{type(e).__name__}: {e}"}, f, indent=1)
            print(f"[ERROR] uniforge_{variant} failed: {type(e).__name__}: {e}", flush=True)
            torch.cuda.empty_cache()
    if failed:
        sys.exit(f"[ERROR] failed variants: {' '.join(failed)}")
    print("[INFO] UniForge3D OK:", " ".join(args.variants))


if __name__ == "__main__":
    main()
