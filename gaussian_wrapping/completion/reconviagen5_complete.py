"""gen7 study, ReconViaGen v0.5 arm (rvg5 env): ReconViaGen's TRELLIS-VGGT structure stage + TRELLIS.2 shape and
texture (trellis/pipelines/trellis_hybrid_pipeline.py of the v0.5 branch) on the prep views, without and with our 3D.

    python gaussian_wrapping/completion/reconviagen5_complete.py --prep <prep dir> --out <object dir> \
        [--runs rvg5_p1 rvg5_p2 rvg5_p3 [rvg5_p3u rvg5_p3it]] [--seed 0] [--pipeline_type 1024_cascade] [--ss_source mesh] \
        [--load_only]

One model load (the headless part of app_v05.py's __main__: TrellisVGGTTo3DPipeline "Stable-X/trellis-vggt-v0-2" +
Trellis2ImageTo3DPipeline "microsoft/TRELLIS.2-4B", low-VRAM mode as the app, combined in TrellisHybridPipeline from
OUR clone $RVG5_ROOT), then one dir <out>/<run> per run. Settings = the app's defaults (strategy
adaptive_guidance_weight, seed 0, 1024_cascade, ss_source mesh, the four samplers below, GLB with 500k faces and a
2048 px texture). Every view goes through the pipeline's own preprocess_image (tight alpha-bbox crop, black
background), after a cut to its alpha box at the photo's resolution (--precrop on: preprocess_image shrinks the whole
image to 1024 px before it crops, which costs the 1600 px scenes a third of the object's pixels); no view is ever
sent to a background-removal model (never loaded: every input has real alpha).
Runs:
  rvg5_p1  views only, kind photo_vis (the photo cut by the object's visible mask)            -> gen_gs_raw.npz
  rvg5_p2  views only, kind gw_render (the object alone rendered by our GW model; kind gw
           while views/render_<i>.png are missing)                                            -> gen_gs_raw.npz
  rvg5_p3  our 3D decides the sparse structure, TRELLIS.2 does the shape detail and the texture on it: the
           structure stage is replaced by given voxels (ss_source "direct" with its sampler swapped for the given
           coords, max-pooled to the stage's resolution: 32^3 for the cascades, 64^3 for "1024"), the views are
           rvg5_p2's. Structure (--structure): the 64^3 coords + yaw that the v0.2 arm's rvg_p3 saved in
           <out>/rvg_p3/gen_gs.npz (ReconViaGen v0.2 with our known voxels pinned on and the proven-empty ones off,
           in our object cube turned by yaw); when that file is missing: our known voxels (128^3 -> 64^3) united
           with the registered rvg5_p2 result's voxels in never-observed space (yaw 0; <out>/rvg5_p2 is
           registered here with register.py --mode --reg_mode when the chain has not done it yet). The output is
           in our cube, so the run writes the WORLD file gen_gs.npz directly (no registration) and views_check.jpg
           (the result on the prep views, IoU per view in rvg5.json: the frame check).
  rvg5_p3u rvg5_p3 with the second structure always (known voxels + registered rvg5_p2 in never-observed space),
           whatever <out>/rvg_p3 holds. Not in the default list.
  rvg5_p3it the same on the structure of the v0.2 arm's rvg_p3it (<out>/rvg_p3it/gen_gs.npz, --structure_it: its
           two-pass inversion, sampled in the cube the v0.2 MODEL chose, so the object is centred and fills the
           cube as the generator expects; rvg5_p3's pinned structure sits small and off-centre in OUR cube). The
           file's sim_s, sim_R, sim_t (p_obj = s R q + t, q in that cube) place the result in the world: gen_gs.npz
           directly, no registration, + views_check.jpg. Not in the default list.
           In all three, components of the given structure smaller than MIN_COMPONENT x the largest are dropped
           (stray label-k Gaussians far from the object); gen_gs.npz also holds coords64, yaw and the similarity.
Output per run: inputs/<view>.png (the exact images fed: the pipeline's crops), gen.glb (o_voxel to_glb, the
generator's own export: GLB axes (x, z, -y) of the Z-up cube), gen_gs_raw.npz (p1, p2: flat surfel Gaussians sampled
on the GLB, in the generator's Z-up cube, up = +z; completion/gen_io.py) or gen_gs.npz (p3: the same in the scene's
world frame, + coords64 and yaw), structure.npz (the sparse structure the TRELLIS.2 stages ran on: coords (N, 3)
[x, y, z], res), rvg5.json (views, settings, seconds, peak GPU GB). A run that fails writes failed.json and does not
stop the others (exit 1 at the end). Files that the gen7 chain (slurm/gw_g7_merge.sh) derives are removed first.

Frames: the TRELLIS cube q in [-0.5, 0.5]^3 is z-up for both stacks (the hybrid hands the v1 coords to TRELLIS.2 as
they are); voxel (i, j, k) of a res^3 structure is centred at (idx + 0.5) / res - 0.5, coords are [x, y, z]
(completion/frame.py's convention). Our object cube p and the generator cube q of a pinned structure: q = Rz(yaw) p;
in general p = s R q + t (yaw_similarity for the pinned case).

The mesh-to-structure step of ss_source "mesh" (open3d's VoxelGrid.create_from_triangle_mesh_within_bounds in the
authors' code; open3d has no numpy-2 build for this cluster's glibc) is voxelize_triangles below: the same exact
triangle / box test (checked against open3d in tests/test_completion_reconviagen5.py).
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
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RVG5_ROOT = os.environ.get("RVG5_ROOT", "/leonardo_work/IscrC_EditGS/repos/ReconViaGen_v05")
sys.path.insert(0, HERE)  # frame.py, cond_views.py, gen_io.py, register.py only: gaussian_wrapping/ stays off the path

from cond_views import load_cond_rgba  # noqa: E402
from frame import ObjectFrame, load_grids, lookup, mat_to_quat, quat_mul, rot_z, voxel_index  # noqa: E402
import gen_io  # noqa: E402

VGGT_REPO, T2_REPO = "Stable-X/trellis-vggt-v0-2", "microsoft/TRELLIS.2-4B"
T1_REPO = "microsoft/TRELLIS-image-large"                    # TRELLIS.2-4B's pipeline.json takes its SS decoder there
DINOV3_GATED = "facebook/dinov3-vitl16-pretrain-lvd1689m"    # what TRELLIS.2-4B's pipeline.json names (gated)
DINOV3_PUBLIC = "camenduru/dinov3-vitl16-pretrain-lvd1689m"  # the public mirror we load instead
# app_v05.py's UI defaults
SS = {"steps": 12, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0], "guidance_rescale": 0.7, "rescale_t": 5.0}
SLAT = {"steps": 12, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0], "guidance_rescale": 0.5, "rescale_t": 3.0}
SHAPE = {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0}
TEX = {"steps": 12, "guidance_strength": 1.0, "guidance_rescale": 0.0, "rescale_t": 3.0}
STRATEGY = "adaptive_guidance_weight"
SS_RES = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}  # TrellisHybridPipeline's target_ss_res
RUNS = {"rvg5_p1": {"kind": "photo_vis", "frame": "generator"}, "rvg5_p2": {"kind": "gw_render", "frame": "generator"},
        "rvg5_p3": {"kind": "gw_render", "frame": "ours", "structure": "pinned"},
        "rvg5_p3u": {"kind": "gw_render", "frame": "ours", "structure": "union"},
        "rvg5_p3it": {"kind": "gw_render", "frame": "model", "structure": "p3it"}}
MIN_COMPONENT = 0.02  # given structures: 26-connected components below this share of the largest one are dropped
ALPHA_T = 0.8 * 255   # preprocess_image's foreground threshold
MIN_ALPHA_PX = 256    # a view with less foreground is not fed
GLB_TO_CUBE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # to_glb writes (x, z, -y) of the cube
CHAIN_FILES = ("gen_gs.npz", "gen_gs_raw.npz", "register.json", "register_preview.jpg", "views_check.jpg", "rvg5.json",
               "failed.json", "structure.npz", "gen.glb", "inputs", "select", "model", "renders_labels")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------- inputs (CPU)
def select_inputs(prep, run, max_views=8, min_px=MIN_ALPHA_PX):
    """-> (kept, dropped, kind): the prep views a run feeds, in cams.json order (the first max_views). kept = dicts
    name, rgba ((H, W, 4) uint8), opaque_px; dropped = name + opaque_px of the views with fewer than min_px pixels
    above preprocess_image's alpha threshold (it cannot crop them). kind: the cond_views mode actually read
    (gw_render falls back to gw for the whole run when a render_<i>.png is missing)."""
    if run not in RUNS:
        raise ValueError(f"run {run}: one of {tuple(RUNS)}")
    kind = RUNS[run]["kind"]
    with open(os.path.join(prep, "views", "cams.json")) as f:
        names = [c["name"] for c in json.load(f)[:max_views]]
    if kind == "gw_render" and not all(os.path.exists(os.path.join(prep, "views", f"render_{n}.png")) for n in names):
        kind = "gw"
    kept, dropped = [], []
    for n in names:
        rgba = load_cond_rgba(prep, n, kind)
        px = int((rgba[..., 3] > ALPHA_T).sum())
        (kept if px >= min_px else dropped).append({"name": n, "opaque_px": px, **({"rgba": rgba} if px >= min_px else {})})
    return kept, dropped, kind


def precrop(rgba, margin=8):
    """(H, W, 4) -> the alpha box (alpha above preprocess_image's threshold) grown by margin px, cut at the image
    border, at the photo's own resolution. preprocess_image first shrinks the WHOLE image to 1024 px and only then
    crops the object: a 620 px object in a 1600 px photo would be fed at 394 px. Its crop of this box is the same
    framing (it pads what is missing with transparent black)."""
    ys, xs = np.nonzero(rgba[..., 3] > ALPHA_T)
    y0, y1 = max(0, ys.min() - margin), min(rgba.shape[0], ys.max() + 1 + margin)
    x0, x1 = max(0, xs.min() - margin), min(rgba.shape[1], xs.max() + 1 + margin)
    return rgba[y0:y1, x0:x1]


# ------------------------------------------------------------------------------------------- frames (CPU)
def glb_to_cube(v):
    """to_glb vertices (x, z, -y) -> the Z-up generation cube (x, y, z)."""
    return np.asarray(v, np.float64) @ GLB_TO_CUBE.T


def cube_to_glb(q):
    return np.asarray(q, np.float64) @ GLB_TO_CUBE


def yaw_similarity(yaw):
    """q = Rz(yaw) p (a structure pinned in our cube turned by yaw) as the similarity p_obj = s R q + t."""
    return 1.0, rot_z(yaw).T, np.zeros(3)


def cube_to_world(g, frame, sim):
    """Gaussians in the generator cube q (save_raw arrays) -> the scene's world frame through p_obj = s R q + t
    (sim = (s, R, t), or a yaw in degrees = yaw_similarity), then the object frame: what trellis_complete.py and
    reconviagen_complete.save_world write in gen_gs.npz."""
    s, R, t = yaw_similarity(sim) if np.isscalar(sim) else sim
    R, Rq2w = np.asarray(R, np.float64), frame.R @ np.asarray(R, np.float64)
    return {"xyz": frame.to_world(s * np.asarray(g["xyz"], np.float64) @ R.T + np.asarray(t, np.float64)).astype(np.float32),
            "scale": (frame.scale * s * np.asarray(g["scale"], np.float64)).astype(np.float32),
            "rotation": quat_mul(mat_to_quat(Rq2w), np.asarray(g["rotation"], np.float64)).astype(np.float32),
            "opacity": np.asarray(g["opacity"], np.float32), "f_dc": np.asarray(g["f_dc"], np.float32)}


def glb_to_raw(mesh, n=200000, seed=0):
    """trimesh mesh as to_glb returns it -> gen_io.save_raw arguments in the Z-up cube (flat surfels, texture colour)."""
    g = gen_io.mesh_to_gaussians(glb_to_cube(mesh.vertices), mesh.faces, gen_io.vertex_colours(mesh), n=n, seed=seed)
    return dict(g, up=[0.0, 0.0, 1.0])


# --------------------------------------------------------------------------------------- structure (CPU)
def voxelize_triangles(vertices, faces, res, lo=-0.5, hi=0.5, max_pairs=2_000_000):
    """Voxels of the res^3 grid over [lo, hi]^3 whose closed box meets a triangle: the exact separating-axis test
    (Akenine-Moller) that open3d's VoxelGrid.create_from_triangle_mesh_within_bounds runs on every voxel x triangle,
    here only on each triangle's bounding-box voxels. -> (N, 3) int32 [x, y, z], sorted by (x, y, z)."""
    V, F = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    occ = np.zeros((res,) * 3, bool)
    if len(F) == 0:
        return np.zeros((0, 3), np.int32)
    tri = (V[F] - lo) / ((hi - lo) / res)  # voxel units: voxel i spans [i, i + 1]
    eps = 1e-9
    i0 = np.clip(np.floor(tri.min(1) - eps).astype(np.int64), 0, res - 1)
    i1 = np.clip(np.floor(tri.max(1) + eps).astype(np.int64), 0, res - 1)
    outside = ((tri.max(1) < -eps) | (tri.min(1) > res + eps)).any(1)
    size = np.where(outside[:, None], 0, i1 - i0 + 1)
    n = size.prod(1)
    start = 0
    while start < len(F):
        stop = start + max(1, int(np.searchsorted(np.cumsum(n[start:]), max_pairs, side="right")))
        nn = n[start:stop]
        tid = np.repeat(np.arange(start, stop), nn)
        off = np.arange(nn.sum()) - np.repeat(np.cumsum(nn) - nn, nn)
        sy, sz = size[tid, 1], size[tid, 2]
        vox = i0[tid] + np.stack([off // (sy * sz), (off // sz) % sy, off % sz], 1)
        v = tri[tid] - (vox[:, None, :] + 0.5)  # triangle relative to the box centre, half size 0.5
        sep = ((v.min(1) > 0.5) | (v.max(1) < -0.5)).any(1)
        e = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]], 1)  # (P, 3 edges, 3)
        normal = np.cross(e[:, 0], e[:, 1])
        sep |= np.abs((normal * v[:, 0]).sum(1)) > 0.5 * np.abs(normal).sum(1)
        for j in range(3):  # axes a_j x e_i
            a, b = (j + 1) % 3, (j + 2) % 3
            for i in range(3):
                p = v[:, :, b] * e[:, i, a, None] - v[:, :, a] * e[:, i, b, None]  # (a_j x e_i) . v_k, (P, 3)
                r = 0.5 * (np.abs(e[:, i, a]) + np.abs(e[:, i, b]))
                sep |= (p.min(1) > r) | (p.max(1) < -r)
        hit = vox[~sep]
        occ[hit[:, 0], hit[:, 1], hit[:, 2]] = True
        start = stop
    return np.argwhere(occ).astype(np.int32)


def pool_coords(coords, res_in, res_out):
    """(N, 3) voxel indices of a res_in^3 grid -> the res_out^3 voxels that hold one (max-pool, as
    TrellisHybridPipeline._run_ss_stage_direct does), sorted."""
    if res_in % res_out:
        raise ValueError(f"structure of {res_in}^3 cannot be pooled to {res_out}^3")
    c = np.asarray(coords, np.int64).reshape(-1, 3)
    if len(c) and (c.min() < 0 or c.max() >= res_in):
        raise ValueError(f"coords outside [0, {res_in})")
    return np.unique(c // (res_in // res_out), axis=0).astype(np.int32)


def structure_from_file(path):
    """gen_gs.npz of a pinned run (trellis_complete.py / the v0.2 arm's rvg_p3: coords64 (N, 3) [x, y, z] in the
    generator cube, yaw with q = Rz(yaw) p) -> (coords64 int32 (N, 3), yaw deg), or None when the file has no
    structure."""
    with np.load(path) as d:
        if "coords64" not in d.files or "yaw" not in d.files:
            return None
        coords, yaw = np.asarray(d["coords64"]), float(d["yaw"])
    coords = coords[:, -3:].astype(np.int32)  # [x, y, z], or [batch, x, y, z]
    if len(coords) == 0 or coords.min() < 0 or coords.max() >= 64:
        raise ValueError(f"{path}: coords64 empty or outside [0, 64)")
    return np.unique(coords, axis=0), yaw


def similarity_from_file(path):
    """gen_gs.npz of a run generated in a cube of its own (the v0.2 arm's two-pass runs, rvg_p3t / rvg_p3it): sim_s,
    sim_R, sim_t with p_obj = s R q + t (q = a point of that cube, p_obj = our object cube) -> (s, R (3, 3), t (3,)).
    A file without them was generated in our cube turned by its yaw: yaw_similarity. None without either."""
    with np.load(path) as d:
        if all(k in d.files for k in ("sim_s", "sim_R", "sim_t")):
            s, R, t = float(d["sim_s"]), np.asarray(d["sim_R"], np.float64), np.asarray(d["sim_t"], np.float64).reshape(3)
        elif "yaw" in d.files:
            return yaw_similarity(float(d["yaw"]))
        else:
            return None
    if R.shape != (3, 3) or s <= 0 or np.abs(R @ R.T - np.eye(3)).max() > 1e-6 or np.linalg.det(R) < 0:
        raise ValueError(f"{path}: sim_s / sim_R is not a proper similarity (s {s}, R {R.tolist()})")
    return s, R, t


def structure_from_grids(grids, frame, gen_world_xyz=None, res=64):
    """The structure built here when no pinned run exists (yaw 0, so q = p): our known voxels (128^3 -> res^3: a
    voxel is on when one of its children is known) united with the voxels of the registered generated points
    (world xyz) that lie in never-observed space (grids 'unknown' at the point). -> (coords (N, 3) int32, counts)."""
    known = grids["known"]
    r = known.shape[0] // res
    occ = known.reshape(res, r, res, r, res, r).any((1, 3, 5))
    n_known, n_gen = int(occ.sum()), 0
    if gen_world_xyz is not None and len(gen_world_xyz):
        p = frame.to_obj(gen_world_xyz)
        p = p[lookup(grids["unknown"], p, outside=False)]
        idx, inside = voxel_index(p, res)
        add = np.zeros_like(occ)
        add[tuple(idx[inside].T)] = True
        n_gen = int((add & ~occ).sum())
        occ |= add
    return np.argwhere(occ).astype(np.int32), {"known_voxels": n_known, "generated_voxels_in_unknown": n_gen}


def drop_small_components(coords, res, min_frac=MIN_COMPONENT):
    """(N, 3) voxel indices -> those in 26-connected components of at least min_frac x the largest one (a few stray
    label-k Gaussians far from the object are 'known' voxels too: each would be generated as a blob). -> (coords
    sorted, number of voxels dropped)."""
    from scipy import ndimage
    occ = np.zeros((res,) * 3, bool)
    occ[tuple(np.asarray(coords, np.int64).reshape(-1, 3).T)] = True
    lab, n = ndimage.label(occ, np.ones((3, 3, 3), bool))
    if n <= 1:
        return np.argwhere(occ).astype(np.int32), 0
    size = np.bincount(lab.ravel())
    size[0] = 0
    keep = (size >= min_frac * size.max())[lab] & occ
    return np.argwhere(keep).astype(np.int32), int(occ.sum() - keep.sum())


def coords_to_points(coords, res):
    """voxel indices -> their centres in the cube."""
    return (np.asarray(coords, np.float64) + 0.5) / res - 0.5


# ---------------------------------------------------------------------------------- model files (CPU)
def t2_pipeline_dir(t2_snapshot, ss_dec_prefix, dinov3_dir, out):
    """A local TRELLIS.2 pipeline dir (as completion/pixal3d_pipeline): TRELLIS.2-4B's pipeline.json with every
    checkpoint a link under <out>/ckpts (the SS decoder, which it names in the TRELLIS-image-large repo, linked from
    ss_dec_prefix + .json / .safetensors) and the image encoder read from dinov3_dir (the public mirror of the gated
    facebook DINOv3). The rembg entry is left alone: BiRefNet's loader is replaced before the pipelines load. -> out"""
    with open(os.path.join(t2_snapshot, "pipeline.json")) as f:
        cfg = json.load(f)
    os.makedirs(os.path.join(out, "ckpts"), exist_ok=True)
    for key, v in cfg["args"]["models"].items():
        name = os.path.basename(v)
        src = os.path.join(t2_snapshot, v) if v.startswith("ckpts/") else ss_dec_prefix
        if not v.startswith("ckpts/") and os.path.basename(ss_dec_prefix) != name:
            raise ValueError(f"model {key}: {v} is not in the TRELLIS.2 snapshot and is not {ss_dec_prefix}")
        for ext in (".json", ".safetensors"):
            if not os.path.exists(src + ext):
                raise FileNotFoundError(src + ext)
            dst = os.path.join(out, "ckpts", name + ext)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.realpath(src + ext), dst)
        cfg["args"]["models"][key] = f"ckpts/{name}"
    if cfg["args"]["image_cond_model"]["args"]["model_name"] != DINOV3_GATED:
        raise ValueError(f"unexpected image encoder {cfg['args']['image_cond_model']}")
    cfg["args"]["image_cond_model"]["args"]["model_name"] = dinov3_dir
    with open(os.path.join(out, "pipeline.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return out


# ------------------------------------------------------------------------------------------ GPU: the pipeline
def load_pipeline(workdir, low_vram=True):
    """app_v05.py's __main__ without gradio -> (TrellisHybridPipeline, o_voxel module)."""
    for k, v in (("SPCONV_ALGO", "native"), ("XFORMERS_DISABLED", "1"), ("OPENCV_IO_ENABLE_OPENEXR", "1"),
                 ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"), ("ATTN_BACKEND", "flash_attn"),
                 ("SPARSE_BACKEND", "spconv")):
        os.environ.setdefault(k, v)
    sys.path[:] = [p for p in sys.path if p != os.path.join(REPO, "TRELLIS")]  # here `trellis` is ReconViaGen v0.5's
    for p in (os.path.join(RVG5_ROOT, "wheels", "vggt"), os.path.join(RVG5_ROOT, "wheels", "TRELLIS.2"), RVG5_ROOT):
        sys.path.insert(1, p)  # after HERE; the clone's root: `trellis`, `wheels.vggt...`
    import gc
    import torch
    import transformers
    from huggingface_hub import hf_hub_download, snapshot_download

    class NoRembg(torch.nn.Module):  # stands in for BiRefNet (v1 pipeline + TRELLIS.2's rembg): never needed
        def forward(self, *a, **k):
            raise RuntimeError("background removal is disabled: every input must be RGBA with real alpha")

    transformers.AutoModelForImageSegmentation.from_pretrained = staticmethod(lambda *a, **k: NoRembg())
    import o_voxel  # with flex_gemm: needs a GPU and a writable TRITON_CACHE_DIR at import
    from trellis.pipelines import TrellisVGGTTo3DPipeline
    from trellis.pipelines.trellis_hybrid_pipeline import TrellisHybridPipeline
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    log("[1/2] ReconViaGen pipeline (structure stage)")
    vp = TrellisVGGTTo3DPipeline.from_pretrained(VGGT_REPO)
    vp.cuda()
    vp.VGGT_model.cuda()
    del vp.models["slat_decoder_gs"]  # as the app: the structure stage decodes a mesh only
    if low_vram:
        vp.VGGT_model.cpu()
        for m in vp.models.values():
            m.cpu()
        gc.collect()
        torch.cuda.empty_cache()

    log("[2/2] TRELLIS.2 pipeline (shape / texture)")
    t2_dir = t2_pipeline_dir(
        snapshot_download(T2_REPO, local_files_only=True),
        hf_hub_download(T1_REPO, "ckpts/ss_dec_conv3d_16l8_fp16.json", local_files_only=True)[: -len(".json")],
        snapshot_download(DINOV3_PUBLIC, local_files_only=True), os.path.join(workdir, "t2_pipeline"))
    hf_hub_download(T1_REPO, "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", local_files_only=True)
    t2 = Trellis2ImageTo3DPipeline.from_pretrained(t2_dir)
    t2.low_vram = low_vram
    t2.cuda()
    gc.collect()
    torch.cuda.empty_cache()
    pipe = TrellisHybridPipeline(vp, t2, low_vram=low_vram)

    def mesh_to_surface_coords(mesh_result, target_res, device, simplify_ratio=0.95, fill_holes_max_hole_size=0.04,
                               fill_holes_max_hole_nbe=55, fill_holes_resolution=256, fill_holes_num_views=200):
        """TrellisHybridPipeline._mesh_to_surface_coords with open3d's voxelisation replaced by voxelize_triangles."""
        from trellis.utils.postprocessing_utils import postprocess_mesh
        v, f = postprocess_mesh(
            mesh_result.vertices.cpu().numpy(), mesh_result.faces.cpu().numpy(), simplify=True,
            simplify_ratio=simplify_ratio, fill_holes=True, fill_holes_max_hole_size=fill_holes_max_hole_size,
            fill_holes_max_hole_nbe=fill_holes_max_hole_nbe, fill_holes_resolution=fill_holes_resolution,
            fill_holes_num_views=fill_holes_num_views)
        idx = voxelize_triangles(np.clip(v.astype(np.float64), -0.5 + 1e-6, 0.5 - 1e-6), f, target_res)
        pipe.last_ss_mesh = {"vertices": int(len(v)), "faces": int(len(f))}
        return to_coords(idx, device)

    pipe._mesh_to_surface_coords = mesh_to_surface_coords
    for name in ("_run_ss_stage", "_run_ss_stage_direct", "_run_ss_stage_trellis2"):  # keep the structure they return
        def wrap(orig):
            def run(*a, **k):
                pipe.last_coords = orig(*a, **k)
                return pipe.last_coords
            return run
        setattr(pipe, name, wrap(getattr(pipe, name)))
    return pipe, o_voxel


def to_coords(idx, device="cuda"):
    """(N, 3) [x, y, z] -> the pipeline's int32 (N, 4) [batch 0, x, y, z]."""
    import torch
    idx = torch.as_tensor(np.asarray(idx), dtype=torch.int32, device=device).reshape(-1, 3)
    return torch.cat([torch.zeros_like(idx[:, :1]), idx], 1)


def generate(pipe, o_voxel, images, args, pipeline_type, coords64=None):
    """images: the preprocessed crops. coords64: a given 64^3 structure ([x, y, z]) instead of the pipeline's own
    structure stage. -> (to_glb mesh, info)."""
    import torch
    t0 = time.time()
    kw = dict(strategy=STRATEGY, seed=args.seed, ss_sampler_params=SS, slat_sampler_params=SLAT,
              shape_slat_sampler_params=SHAPE, tex_slat_sampler_params=TEX, pipeline_type=pipeline_type,
              preprocess_image=False, return_latent=True)
    pipe.last_coords, pipe.last_ss_mesh = None, None
    if coords64 is None:
        meshes, (_, _, res) = pipe.run_multi_image(images, ss_source=args.ss_source, **kw)
    else:
        given = pool_coords(coords64, 64, SS_RES[pipeline_type])
        own = pipe._run_ss_stage_direct

        def direct(images, target_ss_res, ss_sampler_params):
            assert target_ss_res == SS_RES[pipeline_type]
            pipe.last_coords = to_coords(given)
            return pipe.last_coords
        pipe._run_ss_stage_direct = direct
        try:
            meshes, (_, _, res) = pipe.run_multi_image(images, ss_source="direct", **kw)
        finally:
            pipe._run_ss_stage_direct = own
    torch.cuda.synchronize()
    t1 = time.time()
    m = meshes[0]
    raw_faces = int(m.faces.shape[0])
    glb = o_voxel.postprocess.to_glb(
        vertices=m.vertices, faces=m.faces, attr_volume=m.attrs, coords=m.coords, attr_layout=pipe.pbr_attr_layout,
        grid_size=res, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=args.faces,
        texture_size=args.texture, remesh=True, remesh_band=1, remesh_project=0, use_tqdm=False)
    torch.cuda.synchronize()
    t2 = time.time()
    ss = pipe.last_coords[:, 1:].cpu().numpy().astype(np.int32)
    info = {"res": int(res), "structure_res": SS_RES[pipeline_type], "structure_voxels": int(len(ss)),
            "structure_mesh": pipe.last_ss_mesh, "decoded_faces": raw_faces, "glb_vertices": int(len(glb.vertices)),
            "glb_faces": int(len(glb.faces)), "seconds": {"generate": round(t1 - t0, 1), "export": round(t2 - t1, 1)}}
    del meshes, m
    torch.cuda.empty_cache()
    return glb, ss, info


def views_check(raw, prep, frame, sim, path):
    """The frame check of a run that needs no registration: register.py's silhouette IoU / preview at the given
    pose (p_obj = s R q + t, no fit). -> {view name: IoU}."""
    import register as reg
    s, R, t = sim
    views = reg.load_views(prep, frame)
    keep = np.random.default_rng(0).choice(len(raw["xyz"]), min(reg.N_GEN, len(raw["xyz"])), replace=False)
    p = s * np.asarray(raw["xyz"], np.float64)[keep] @ np.asarray(R).T + np.asarray(t)
    iou, _ = reg.view_terms(p, reg.sh0_rgb(raw["f_dc"][keep]), views)
    info = {"scale": float(s), "R": np.asarray(R).tolist(), "t": np.asarray(t).tolist(),
            "iou": {v["name"]: float(x) for v, x in zip(views, iou)}}
    reg.preview(raw, prep, info, path)
    return info["iou"]


def p3_structure(args, frame, mode):
    """-> (coords64 (N, 3), sim = (s, R, t) with p_obj = s R q + t, info) for rvg5_p3 (mode pinned: the v0.2 arm's
    rvg_p3 file, else as union), rvg5_p3u (mode union: known voxels + the registered rvg5_p2) and rvg5_p3it (mode
    p3it: the v0.2 arm's rvg_p3it file, in the model's own cube); small detached components dropped (module docstring)."""
    coords, sim, info = _p3_structure(args, frame, mode)
    coords, dropped = drop_small_components(coords, 64)
    return coords, sim, dict(info, voxels64=int(len(coords)), small_component_voxels_dropped=dropped)


def _p3_structure(args, frame, mode):
    if mode == "p3it":
        src = args.structure_it or os.path.join(args.out, "rvg_p3it", "gen_gs.npz")
        if not os.path.exists(src):
            raise FileNotFoundError(f"rvg5_p3it: {src} is missing (the v0.2 arm's two-pass inversion run, slurm/gw_g7_rvg.sh)")
        got, sim = structure_from_file(src), similarity_from_file(src)
        if got is None:
            raise ValueError(f"{src}: no coords64 / yaw in it")
        return got[0], sim, {"source": os.path.relpath(src, args.out), "yaw": got[1], "sim_scale": sim[0],
                             "cube": "the v0.2 model's own (sim_s, sim_R, sim_t)" if sim[0] != 1.0 or np.any(sim[2]) else "ours"}
    src = args.structure or os.path.join(args.out, "rvg_p3", "gen_gs.npz")
    if mode == "pinned" and os.path.exists(src):
        got = structure_from_file(src)
        if got is not None:
            return got[0], yaw_similarity(got[1]), {"source": os.path.relpath(src, args.out), "yaw": got[1]}
        if args.structure:
            raise ValueError(f"--structure {src}: no coords64 / yaw in it")
    elif mode == "pinned" and args.structure:
        raise FileNotFoundError(src)
    p2 = os.path.join(args.out, "rvg5_p2", "gen_gs.npz")
    raw = os.path.join(args.out, "rvg5_p2", "gen_gs_raw.npz")
    if os.path.exists(raw) and (not os.path.exists(p2) or os.path.getmtime(raw) > os.path.getmtime(p2)):
        import subprocess  # the chain's register stage, run here (numpy / scipy / PIL: fine in this env)
        subprocess.run([sys.executable, os.path.join(HERE, "register.py"), "--prep", args.prep, "--raw", raw,
                        "--out", os.path.dirname(raw), "--mode", args.reg_mode], check=True)
    if not os.path.exists(p2):
        raise FileNotFoundError(f"rvg5_p3: neither {src} (the v0.2 arm's pinned structure) nor {p2} (the registered "
                                f"rvg5_p2: run rvg5_p2 first)")
    with np.load(p2) as d:
        xyz = d["xyz"][d["opacity"] >= 0.1]
    coords, counts = structure_from_grids(load_grids(os.path.join(args.prep, "grids.npz")), frame, xyz)
    return coords, yaw_similarity(0.0), {"source": "known voxels + registered rvg5_p2 in never-observed space",
                                         "yaw": 0.0, **counts}


def run_one(pipe, o_voxel, run, args, frame):
    import torch
    out = os.path.join(args.out, run)
    for f in CHAIN_FILES:  # an older attempt's files, and what the chain derived from them
        p = os.path.join(out, f)
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)
    os.makedirs(os.path.join(out, "inputs"), exist_ok=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    ours = "structure" in RUNS[run]  # generated on a given structure: placed without registration
    pipeline_type = args.p3_pipeline_type if ours and args.p3_pipeline_type else args.pipeline_type
    kept, dropped, kind = select_inputs(args.prep, run, args.max_views)
    if not kept:
        raise ValueError(f"no view with >= {MIN_ALPHA_PX} opaque pixels")
    images = []
    for v in kept:
        rgba = precrop(v["rgba"]) if args.precrop == "on" else v["rgba"]
        im = pipe.preprocess_image(Image.fromarray(np.ascontiguousarray(rgba)))  # (H, W, 4) uint8 = RGBA
        im.save(os.path.join(out, "inputs", f"{v['name']}.png"))
        images.append(im)
    info = {"run": run, "kind": kind, "views": [v["name"] for v in kept],
            "dropped_views": [{"name": v["name"], "opaque_px": v["opaque_px"]} for v in dropped],
            "input_px": [list(im.size) for im in images],
            "settings": {"pipeline_type": pipeline_type, "ss_source": args.ss_source, "strategy": STRATEGY,
                         "seed": args.seed, "ss": SS, "slat": SLAT, "shape_slat": SHAPE, "tex_slat": TEX,
                         "decimation_target": args.faces, "texture_size": args.texture, "low_vram": args.low_vram == "on",
                         "precrop": args.precrop == "on",
                         "gaussians": args.gaussians}}
    coords64 = sim = None
    if ours:
        coords64, sim, info["structure"] = p3_structure(args, frame, RUNS[run]["structure"])
        info["settings"]["ss_source"] = "given"
        log(f"[{run}] structure: {info['structure']}")
    glb, ss, gen = generate(pipe, o_voxel, images, args, pipeline_type, coords64)
    info.update({k: gen[k] for k in gen if k != "seconds"})
    np.savez_compressed(os.path.join(out, "structure.npz"), coords=ss, res=np.int32(gen["structure_res"]))
    glb.export(os.path.join(out, "gen.glb"))
    raw = glb_to_raw(glb, n=args.gaussians, seed=args.seed)
    if sim is None:
        gen_io.save_raw(os.path.join(out, "gen_gs_raw.npz"), **raw)
    else:
        raw = gen_io.save_raw(os.path.join(out, "gen_cube.npz"), **raw)  # validated; the file itself is not kept
        os.remove(os.path.join(out, "gen_cube.npz"))
        np.savez_compressed(os.path.join(out, "gen_gs.npz"), **cube_to_world(raw, frame, sim), coords64=coords64,
                            yaw=np.float64(info["structure"]["yaw"]), sim_s=np.float64(sim[0]),
                            sim_R=np.asarray(sim[1], np.float64), sim_t=np.asarray(sim[2], np.float64))
        info["view_iou"] = views_check(raw, args.prep, frame, sim, os.path.join(out, "views_check.jpg"))
        info["view_iou_mean"] = float(np.mean(list(info["view_iou"].values())))
    info["seconds"] = dict(gen["seconds"], total=round(time.time() - t0, 1))
    info["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    with open(os.path.join(out, "rvg5.json"), "w") as f:
        json.dump(info, f, indent=1)
    log(f"[{run}] {len(images)} views ({kind}), structure {gen['structure_voxels']} voxels at {gen['structure_res']}^3, "
        f"res {gen['res']}, {gen['glb_faces']} faces, generate {gen['seconds']['generate']:.0f} s, export "
        f"{gen['seconds']['export']:.0f} s, peak {info['peak_gb']:.1f} GB"
        + (f", cube scale {sim[0]:.3f} yaw {info['structure']['yaw']:.1f}, view IoU {info['view_iou_mean']:.3f}"
           if sim is not None else "") + f" -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="object dir: output/completion/complete_gen7/<NAME>/k<k>")
    ap.add_argument("--runs", nargs="+", default=["rvg5_p1", "rvg5_p2", "rvg5_p3"], choices=list(RUNS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_views", type=int, default=8)
    ap.add_argument("--pipeline_type", default="1024_cascade", choices=list(SS_RES))
    ap.add_argument("--p3_pipeline_type", default="", choices=[""] + list(SS_RES),
                    help="rvg5_p3* only (default: --pipeline_type); 1024 keeps the given structure at 64^3")
    ap.add_argument("--ss_source", default="mesh", choices=["direct", "mesh", "mvtrellis2"])
    ap.add_argument("--structure", default="", help="rvg5_p3: an npz with coords64 + yaw (default <out>/rvg_p3/gen_gs.npz)")
    ap.add_argument("--structure_it", default="",
                    help="rvg5_p3it: an npz with coords64 + sim_s / sim_R / sim_t (default <out>/rvg_p3it/gen_gs.npz)")
    ap.add_argument("--reg_mode", default="free", choices=["auto", "upright", "free"],
                    help="register.py --mode for rvg5_p2 when rvg5_p3 has to build its own structure from it")
    ap.add_argument("--faces", type=int, default=500000, help="to_glb decimation target")
    ap.add_argument("--texture", type=int, default=2048)
    ap.add_argument("--gaussians", type=int, default=200000, help="surfel Gaussians sampled on the GLB")
    ap.add_argument("--low_vram", default="on", choices=["on", "off"], help="on = the app (models move to the GPU per stage)")
    ap.add_argument("--precrop", default="on", choices=["on", "off"],
                    help="on: every view is cut to its alpha box at full resolution before preprocess_image (precrop)")
    ap.add_argument("--workdir", default=os.environ.get("TMPDIR", "/tmp"), help="writable: the local TRELLIS.2 pipeline dir")
    ap.add_argument("--load_only", action="store_true", help="smoke: import and load the models, then stop")
    args = ap.parse_args()
    t0 = time.time()
    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
    pipe, o_voxel = load_pipeline(args.workdir, args.low_vram == "on")
    import torch
    log(f"[INFO] models loaded in {time.time() - t0:.0f} s, GPU {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB")
    if args.load_only:
        return
    failed = []
    for run in args.runs:
        try:
            run_one(pipe, o_voxel, run, args, frame)
        except Exception as e:  # noqa: BLE001  one run failing must not stop the others
            traceback.print_exc()
            failed.append(run)
            os.makedirs(os.path.join(args.out, run), exist_ok=True)
            with open(os.path.join(args.out, run, "failed.json"), "w") as f:
                json.dump({"run": run, "error": repr(e), "traceback": traceback.format_exc()}, f, indent=1)
            torch.cuda.empty_cache()
    if failed:
        log(f"[ERROR] failed runs: {' '.join(failed)}")
        sys.exit(1)
    log(f"[INFO] rvg5 OK: {' '.join(args.runs)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
