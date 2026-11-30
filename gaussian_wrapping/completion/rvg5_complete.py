"""gen7 study, ReconViaGen v0.5 arms (ReconViaGen's sparse structure + TRELLIS.2 shape / texture): complete an object
from its prep dir. Headless driver of app_v05.py (image_to_3d + extract_glb), run in the g7_rvg5 overlay venv.

    python gaussian_wrapping/completion/rvg5_complete.py --prep <prep dir> --out <.../complete_gen7/NAME/kK> \
        --variants p1 p2 p3 [--seed 0] [--pipeline_type 1024] [--ss_source direct] [--tag _x]
    python gaussian_wrapping/completion/rvg5_complete.py --check gpu|cpu      (import + offline-weights check)

The pipelines are loaded once; every variant writes its own run dir <out>/rvg5_<variant><tag>/ with inputs/*.png (the
images the model saw, after the app's preprocess_image), info.json, mesh.glb (the generator's native output, y up as
o_voxel's to_glb writes it), ss_coords.npy (the stage-1 voxels fed to TRELLIS.2, generator cube) and the Gaussians. A
failing variant writes failed.json, the others still run, and the process exits 1 at the end. p3 without its input
writes skipped.json and is not a failure.

Variants:
  p1  photos cut by the visible mask (cond_views kind photo_vis) -> TrellisHybridPipeline.run_multi_image exactly as
      the app calls it (strategy adaptive_guidance_weight, pipeline_type 1024, ss_source direct, the app's sampler
      defaults) -> to_glb -> gen_gs_raw.npz (generator cube, z up; completion/gen_io.py).
  p2  the same with the pure GW renders (kind gw_render).
  p3  "our 3D inside the generator": stage 1 is replaced by OUR completed sparse structure (the 64^3 voxels of the
      ReconViaGen v0.2 p3 run, --p3_from, default <out>/rvg_p3); TRELLIS.2's shape and texture stages run on those
      voxels, conditioned on the --cond images. Output = world gen_gs.npz (no registration needed).

Frames. Our object cube p (completion/frame.py) and the generator cube q are both [-0.5, 0.5]^3 with z up; they
differ by a yaw: q = Rz(yaw) p (the convention of reconviagen_complete.py / trellis_complete.py). Voxel (i, j, k)
= (x, y, z), centre (idx + 0.5) / res - 0.5; coords fed to TRELLIS.2 are int32 [batch, x, y, z]. to_glb writes
g = (q_x, q_z, -q_y) (o_voxel/postprocess.py: "vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2],
-vertices_np[:, 1]"), so q = (g_x, -g_z, g_y): glb_to_cube.

p3 input, either of (see load_p3_coords):
  <p3_from>/coords64.npy (N, 3) int at 64^3 in OUR cube p [+ yaw.json {"yaw_deg": y}] -> rotated here to q;
  <p3_from>/gen_gs.npz with keys coords64 (already in q, as reconviagen_complete.write_world stores them) and yaw.
"""
import argparse
import importlib.abc
import importlib.machinery
import json
import os
import shutil
import sys
import time
import traceback
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_io  # noqa: E402
from cond_views import CONDS, load_cond_rgba  # noqa: E402
from frame import ObjectFrame, mat_to_quat, quat_mul, rot_z  # noqa: E402

TMP_ROOT = "/leonardo_work/IscrC_EditGS/tmp_amazzucc"
RVG5_ROOT = os.environ.get("RVG5_ROOT", "/leonardo_work/IscrC_EditGS/repos/gen7_ext/ReconViaGen_v05")
# one HF cache for everything: ours, with the colleague's read-only snapshots linked in (hub/models--X--Y symlinks);
# DINOv2 (the v1 stage's image encoder) comes from his torch hub dir
HF_HOME = os.path.join(TMP_ROOT, "hf_cache")
TORCH_HOME = "/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache/torch"
V1_MODEL = "Stable-X/trellis-vggt-v0-2"       # ReconViaGen's sparse-structure stage (+ Stable-X/vggt-object-v0-1)
T2_MODEL = "microsoft/TRELLIS.2-4B"
# the gated facebook/dinov3-vitl16-pretrain-lvd1689m is remapped to this byte-identical ungated mirror (local path)
DINOV3 = os.path.join(HF_HOME, "hub/models--camenduru--dinov3-vitl16-pretrain-lvd1689m/snapshots/"
                                "3c276edd87d6f6e569ff0c4400e086807d0f3881")
# of ReconViaGen's v1 models only these are used with ss_source direct (G7_V1_MODELS, PATCHES.md)
V1_MODELS_DIRECT = ("sparse_structure_decoder", "sparse_structure_flow_model", "sparse_structure_vggt_cond")
# TRELLIS.2 models per pipeline_type (its own sparse-structure flow / decoder are never used here)
T2_MODELS = {"512": ("shape_slat_flow_model_512", "tex_slat_flow_model_512"),
             "1024": ("shape_slat_flow_model_1024", "tex_slat_flow_model_1024"),
             "1024_cascade": ("shape_slat_flow_model_512", "shape_slat_flow_model_1024", "tex_slat_flow_model_1024"),
             "1536_cascade": ("shape_slat_flow_model_512", "shape_slat_flow_model_1024", "tex_slat_flow_model_1024")}
SS_RES = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}  # TrellisHybridPipeline.run_multi_image
# sampler parameters = the UI defaults of app_v05.py (image_to_3d builds these dicts from the sliders)
SS = {"steps": 12, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0], "guidance_rescale": 0.7, "rescale_t": 5.0}
SLAT = {"steps": 12, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0], "guidance_rescale": 0.5, "rescale_t": 3.0}
SHAPE = {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0}
TEX = {"steps": 12, "guidance_strength": 1.0, "guidance_rescale": 0.0, "rescale_t": 3.0}
STRATEGY = "adaptive_guidance_weight"

VARIANTS = {"p1": "photo_vis", "p2": "gw_render", "p3": None}  # variant -> input kind (None = --cond)
ALPHA_ON = 0.8 * 255          # the alpha threshold of TrellisHybridPipeline.preprocess_image
GLB_TO_CUBE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # q = GLB_TO_CUBE @ g


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------- inputs
def azimuth_deg(frame, c2w):
    """azimuth (deg, about the object's up axis) of a camera centre seen from the object cube's centre."""
    p = frame.to_obj(np.asarray(c2w, np.float64)[:3, 3])
    return float(np.degrees(np.arctan2(p[1], p[0])))


def select_views(cams, frame, max_views=8):
    """cams.json entries -> the views to feed, the largest visible_px first (VGGT anchors on view 0). With more than
    max_views: greedy, start from the largest, then repeatedly the view maximising (angular distance in azimuth to the
    nearest chosen view) * sqrt(visible_px / the largest), so the kept views are large and spread around the object."""
    order = sorted(cams, key=lambda c: -c.get("visible_px", 0))
    if len(order) <= max_views:
        return order
    az = {c["name"]: azimuth_deg(frame, c["c2w"]) for c in order}
    top = max(order[0].get("visible_px", 0), 1)
    chosen = [order[0]]
    while len(chosen) < max_views:
        def score(c):
            d = min(abs((az[c["name"]] - az[o["name"]] + 180.0) % 360.0 - 180.0) for o in chosen)
            return d * np.sqrt(max(c.get("visible_px", 0), 0) / top)
        rest = [c for c in order if c not in chosen]
        chosen.append(max(rest, key=score))
    return sorted(chosen, key=lambda c: -c.get("visible_px", 0))


def load_inputs(prep, views, kind, min_px=64):
    """-> (kept, dropped): kept = [{"name", "kind", "rgba" (H, W, 4) uint8, "opaque_px"}]; views with fewer than
    min_px pixels above preprocess_image's alpha threshold are dropped (it could not crop them)."""
    kept, dropped = [], []
    for v in views:
        rgba = load_cond_rgba(prep, v["name"], kind)
        n = int((rgba[..., 3] > ALPHA_ON).sum())
        (kept if n >= min_px else dropped).append({"name": v["name"], "kind": kind, "rgba": rgba, "opaque_px": n})
    return kept, dropped


# ---------------------------------------------------------------------------------------- voxels (p3)
def rotate_coords(coords, yaw_deg, res=64, sub=4):
    """voxel indices (N, 3) of our cube p -> the indices of the same voxels in the cube q = Rz(yaw) p, unique, sorted.
    Multiples of 90 deg are exact (a permutation of the indices). Other yaws: every voxel is sampled at sub x sub
    points of its xy footprint (cell centres of a sub x sub split), the samples are rotated and re-voxelised; samples
    leaving the cube are dropped."""
    c = np.asarray(coords, np.int64).reshape(-1, 3)
    k = float(yaw_deg) / 90.0
    if abs(k - round(k)) < 1e-9:
        off = np.zeros((1, 2))
    else:
        o = (np.arange(sub) + 0.5) / sub - 0.5
        off = np.stack(np.meshgrid(o, o, indexing="ij"), -1).reshape(-1, 2)
    p = np.concatenate([np.repeat(c[:, None, :2] + 0.5, len(off), 1) + off[None],
                        np.repeat(c[:, None, 2:] + 0.5, len(off), 1)], -1).reshape(-1, 3) / res - 0.5
    q = p @ rot_z(yaw_deg).T
    idx = np.floor((q + 0.5) * res + 1e-9).astype(np.int64)
    idx = idx[np.all((idx >= 0) & (idx < res), axis=1)]
    return np.unique(idx, axis=0)


def coords_to_res(coords, res_from, res_to):
    """voxel indices at res_from^3 -> the occupied voxels at the coarser res_to^3 (max pooling), unique, sorted."""
    c = np.asarray(coords, np.int64).reshape(-1, 3)
    if res_to == res_from:
        return np.unique(c, axis=0)
    if res_from % res_to:
        raise ValueError(f"coords_to_res: {res_from} is not a multiple of {res_to}")
    return np.unique(c // (res_from // res_to), axis=0)


def load_p3_coords(run):
    """our completed sparse structure for p3 -> (coords (N, 3) int64 at 64^3 in the GENERATOR cube q, yaw_deg, source)
    or None when the run dir has neither file. See the module docstring for the two accepted layouts."""
    npy, npz = os.path.join(run, "coords64.npy"), os.path.join(run, "gen_gs.npz")
    if os.path.exists(npy):
        yaw = 0.0
        if os.path.exists(os.path.join(run, "yaw.json")):
            with open(os.path.join(run, "yaw.json")) as f:
                yaw = float(json.load(f).get("yaw_deg", 0.0))
        c = np.load(npy)
        _check_coords(c, npy)
        return rotate_coords(c, yaw), yaw, "coords64.npy (our cube, rotated by yaw)"
    if os.path.exists(npz):
        with np.load(npz) as z:
            if "coords64" not in z.files:
                return None
            c, yaw = z["coords64"], float(z["yaw"]) if "yaw" in z.files else 0.0
        _check_coords(c, npz)
        return np.unique(np.asarray(c, np.int64), axis=0), yaw, "gen_gs.npz coords64 (generator cube at yaw)"
    return None


def _check_coords(c, path, res=64):
    c = np.asarray(c)
    if c.ndim != 2 or c.shape[1] != 3 or c.dtype.kind not in "iu" or len(c) == 0:
        raise ValueError(f"{path}: coords must be a non-empty (N, 3) int array, got {c.dtype} {c.shape}")
    if c.min() < 0 or c.max() >= res:
        raise ValueError(f"{path}: voxel indices outside [0, {res})")


# ------------------------------------------------------------------------------------------------ outputs
def glb_to_cube(xyz):
    """to_glb vertex positions g (y up) -> the generator cube q (z up): q = (g_x, -g_z, g_y)."""
    return np.asarray(xyz, np.float64) @ GLB_TO_CUBE.T


def mesh_gaussians(glb, n=200000, seed=0):
    """to_glb's trimesh (y up, PBR texture) -> gen_io.save_raw arguments in the generator cube (z up, up = +z):
    gen_io.mesh_to_gaussians on the re-oriented vertices with the base colour sampled at the vertices (what
    gen_io.from_mesh_file does with the file, plus the axis change, which is a rotation: the winding is kept)."""
    g = gen_io.mesh_to_gaussians(glb_to_cube(glb.vertices), np.asarray(glb.faces), gen_io.vertex_colours(glb), n=n,
                                 seed=seed)
    g["up"] = [0.0, 0.0, 1.0]
    return g


def cube_to_world(g, frame, yaw):
    """Gaussians in the generator cube at yaw (xyz, scale, rotation wxyz, opacity, f_dc | rgb) -> the scene world frame:
    x = centre + scale * R Rz(yaw)^T q (as reconviagen_complete.cube_to_world). -> the five gen_gs.npz arrays."""
    Rq2w = frame.R @ rot_z(yaw).T
    q = np.asarray(g["xyz"], np.float64)
    f_dc = g["f_dc"] if g.get("f_dc") is not None else gen_io.rgb_to_f_dc(g["rgb"])
    return {"xyz": (frame.centre + frame.scale * q @ Rq2w.T).astype(np.float32),
            "scale": (frame.scale * np.asarray(g["scale"], np.float64)).astype(np.float32),
            "rotation": quat_mul(mat_to_quat(Rq2w), np.asarray(g["rotation"], np.float64)).astype(np.float32),
            "opacity": np.asarray(g["opacity"], np.float32).reshape(-1),
            "f_dc": np.asarray(f_dc, np.float32).reshape(-1, 3)}


# ------------------------------------------------------------------------------------------- the generator
def setup_env(root, v1_models=V1_MODELS_DIRECT, dinov3=DINOV3):
    """environment and sys.path of app_v05.py, before torch / trellis / trellis2 are imported."""
    for k, v in {"SPCONV_ALGO": "native", "OPENCV_IO_ENABLE_OPENEXR": "1", "XFORMERS_DISABLED": "1",
                 "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",      # the four lines of app_v05.py
                 "ATTN_BACKEND": "flash_attn", "SPARSE_BACKEND": "spconv",   # v1 fork: sparse convs need spconv
                 "G7_NO_REMBG": "1", "G7_DINOV3": dinov3,                    # PATCHES.md
                 "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}.items():
        os.environ.setdefault(k, v)
    if v1_models:
        os.environ.setdefault("G7_V1_MODELS", ",".join(v1_models))
    # always ours (a login shell's HF_HOME / TORCH_HOME point elsewhere); override with RVG5_HF_HOME / RVG5_TORCH_HOME
    os.environ["HF_HOME"] = os.environ.get("RVG5_HF_HOME", HF_HOME)
    os.environ["TORCH_HOME"] = os.environ.get("RVG5_TORCH_HOME", TORCH_HOME)
    # root: the v1 fork `trellis` and the namespace package `wheels` (trellis_image_to_3d imports wheels.vggt.vggt);
    # wheels/vggt: `vggt` (the fork appends the cwd-relative "wheels/vggt"); wheels/TRELLIS.2: `trellis2`
    for p in (os.path.join(root, "wheels", "TRELLIS.2"), os.path.join(root, "wheels", "vggt"), root):
        if p not in sys.path:
            sys.path.insert(1, p)  # after this file's folder


class _Stub(types.ModuleType):
    """a module whose every attribute is a stub (the CPU import check: flex_gemm / o_voxel need a GPU at import)."""
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub(f"{self.__name__}.{name}")

    def __call__(self, *a, **k):
        raise RuntimeError(f"{self.__name__} is a CPU stub")


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, names):
        self.names = tuple(names)

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.names:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Stub(spec.name)

    def exec_module(self, module):
        pass


def offline_files(pipeline_type="1024", ss_source="direct", dinov3=DINOV3):
    """every weight file the run needs, resolved in the offline caches -> list of (what, path or None)."""
    from huggingface_hub import try_to_load_from_cache

    def hf(repo, name):
        p = try_to_load_from_cache(repo, name)
        return p if isinstance(p, str) and os.path.exists(p) else None

    out = []
    for repo, wanted in ((V1_MODEL, V1_MODELS_DIRECT if ss_source == "direct" else None),
                         (T2_MODEL, T2_MODELS[pipeline_type] + ("shape_slat_decoder", "tex_slat_decoder"))):
        cfg = hf(repo, "pipeline.json")
        out.append((f"{repo}/pipeline.json", cfg))
        if cfg is None:
            continue
        with open(cfg) as f:
            models = json.load(f)["args"]["models"]
        for k, v in models.items():
            if wanted is not None and k not in wanted:
                continue
            r, name = (repo, v) if hf(repo, f"{v}.json") else ("/".join(v.split("/")[:2]), "/".join(v.split("/")[2:]))
            for ext in ("json", "safetensors"):
                out.append((f"{k}: {r}/{name}.{ext}", hf(r, f"{name}.{ext}")))
    for name in ("config.json", "model.safetensors"):
        out.append((f"Stable-X/vggt-object-v0-1/{name}", hf("Stable-X/vggt-object-v0-1", name)))
    for name in ("config.json", "model.safetensors"):
        p = os.path.join(dinov3, name)
        out.append((f"DINOv3 {name}", p if os.path.exists(p) else None))
    hub = os.path.join(os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")), "hub")
    for rel in ("facebookresearch_dinov2_main/hubconf.py", "checkpoints/dinov2_vitl14_reg4_pretrain.pth"):
        p = os.path.join(hub, rel)
        out.append((f"torch hub {rel}", p if os.path.exists(p) else None))
    return out


def check(mode, root, pipeline_type="1024"):
    """--check gpu: the imports of a real run (flex_gemm / o_voxel JIT their kernels: needs a GPU and a writable
    TRITON_CACHE_DIR) + the offline weight files. --check cpu: the same with flex_gemm / o_voxel stubbed."""
    setup_env(root)
    if mode == "cpu":
        sys.meta_path.insert(0, _StubFinder(("flex_gemm", "o_voxel")))
    import torch
    log(f"[check] torch {torch.__version__}, cuda available {torch.cuda.is_available()}")
    import flash_attn
    import spconv.pytorch  # noqa: F401
    import cumesh  # noqa: F401
    import nvdiffrast.torch  # noqa: F401
    import transformers
    log(f"[check] flash_attn {flash_attn.__version__}, spconv {spconv.__version__}, transformers "
        f"{transformers.__version__}, numpy {np.__version__}")
    import o_voxel  # noqa: F401  (before trellis2, as pixal3d_complete.py)
    from trellis2.pipelines import Trellis2ImageTo3DPipeline  # noqa: F401
    from trellis2.modules.sparse import SparseTensor  # noqa: F401
    import trellis
    import trellis2
    from trellis.pipelines import TrellisVGGTTo3DPipeline  # noqa: F401
    from trellis.pipelines.trellis_hybrid_pipeline import TrellisHybridPipeline  # noqa: F401
    from trellis import models as v1_models
    from trellis2 import models as t2_models
    for mod, names in ((v1_models, ("SparseStructureDecoder", "SparseStructureFlowModel", "ModulatedMultiViewCond")),
                       (t2_models, ())):
        for n in names:
            getattr(mod, n)
    assert os.path.realpath(trellis.__file__).startswith(os.path.realpath(root)), trellis.__file__
    assert os.path.realpath(trellis2.__file__).startswith(os.path.realpath(root)), trellis2.__file__
    log(f"[check] trellis  = {trellis.__file__}\n[check] trellis2 = {trellis2.__file__}")
    if mode == "gpu":
        import flex_gemm  # noqa: F401
        log(f"[check] o_voxel = {o_voxel.__file__}, GPU {torch.cuda.get_device_name(0)}")
    missing = 0
    for what, path in offline_files(pipeline_type):
        missing += path is None
        log(f"[check] {'ok     ' if path else 'MISSING'} {what}")
    if missing:
        raise SystemExit(f"[check] {missing} weight files are missing from the offline caches")
    log(f"[check] {mode} import check passed")


class RVG5:
    """the two pipelines of app_v05.py's __main__ + the hybrid; the v1 (VGGT) pipeline only when a variant needs it."""

    def __init__(self, root, pipeline_type="1024", ss_source="direct", low_vram=True, need_ss=True):
        setup_env(root, V1_MODELS_DIRECT if ss_source == "direct" else None)
        import torch
        import o_voxel  # before trellis2 (FlexGEMM autotune cache; pixal3d_complete.py)
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        from trellis2.modules.sparse import SparseTensor
        from trellis.pipelines.trellis_hybrid_pipeline import TrellisHybridPipeline
        self.torch, self.o_voxel, self.SparseTensor = torch, o_voxel, SparseTensor
        self.pipeline_type, self.ss_source, self.low_vram = pipeline_type, ss_source, low_vram
        t = time.time()
        vggt = None
        if need_ss:
            from trellis.pipelines import TrellisVGGTTo3DPipeline
            log(f"[rvg5] loading {V1_MODEL} (models: {os.environ.get('G7_V1_MODELS', 'all')})")
            vggt = TrellisVGGTTo3DPipeline.from_pretrained(V1_MODEL)
            vggt.models.pop("slat_decoder_gs", None)  # as the app
            vggt.cuda()
            vggt.VGGT_model.cuda()
            if low_vram:  # the hybrid moves them to the GPU for stage 1
                vggt.VGGT_model.cpu()
                for m in vggt.models.values():
                    m.cpu()
        if ss_source != "mvtrellis2":  # TRELLIS.2's own sparse-structure flow model and decoder are never run
            Trellis2ImageTo3DPipeline.model_names_to_load = list(T2_MODELS[pipeline_type]) + [
                "shape_slat_decoder", "tex_slat_decoder"]
        log(f"[rvg5] loading {T2_MODEL} (models: {Trellis2ImageTo3DPipeline.model_names_to_load})")
        t2 = Trellis2ImageTo3DPipeline.from_pretrained(T2_MODEL)
        t2.low_vram = bool(low_vram)  # pipeline.json has no low_vram key: from_pretrained defaults to True
        t2.cuda()
        self.pipe = TrellisHybridPipeline(vggt, t2, low_vram=low_vram)
        self.load_seconds = time.time() - t
        log(f"[rvg5] pipelines loaded in {self.load_seconds:.0f} s")

    def preprocess(self, kept):
        """the app's preprocess_image=True step, done here so the exact inputs can be saved."""
        from PIL import Image
        return [self.pipe.preprocess_image(Image.fromarray(np.ascontiguousarray(s["rgba"]))) for s in kept]

    def generate(self, images, seed, coords=None):
        """run_multi_image as app_v05.image_to_3d calls it. coords (N, 3) int at SS_RES[pipeline_type] in the generator
        cube replaces stage 1 (p3). -> (MeshWithVoxel, res, stage-1 coords (N, 3) numpy)."""
        torch, pipe = self.torch, self.pipe
        seen = {}
        stage = "_run_ss_stage_direct" if self.ss_source == "direct" else (
            "_run_ss_stage" if self.ss_source == "mesh" else "_run_ss_stage_trellis2")
        orig = getattr(pipe, stage)

        def ss_stage(*a, **k):
            if coords is None:
                c = orig(*a, **k)
            else:
                c = torch.from_numpy(np.asarray(coords)).int().cuda()
                c = torch.cat([torch.zeros_like(c[:, :1]), c], 1)  # [batch, x, y, z]
            seen["coords"] = c[:, 1:].cpu().numpy()
            return c
        setattr(pipe, stage, ss_stage)  # instance attribute: shadows the method for this call only
        try:
            if len(images) == 1:  # the app's own branch for one image
                meshes, (_, _, res) = pipe.run(
                    images, seed=seed, ss_sampler_params=SS, slat_sampler_params=SLAT, shape_slat_sampler_params=SHAPE,
                    tex_slat_sampler_params=TEX, pipeline_type=self.pipeline_type, preprocess_image=False,
                    return_latent=True, ss_source=self.ss_source)
            else:
                meshes, (_, _, res) = pipe.run_multi_image(
                    images, strategy=STRATEGY, seed=seed, ss_sampler_params=SS, slat_sampler_params=SLAT,
                    shape_slat_sampler_params=SHAPE, tex_slat_sampler_params=TEX, pipeline_type=self.pipeline_type,
                    preprocess_image=False, return_latent=True, ss_source=self.ss_source)
        finally:
            delattr(pipe, stage)
        return meshes[0], int(res), seen["coords"]

    def to_glb(self, mesh, res, faces, texture):
        """app_v05.extract_glb's export (after TRELLIS.2 example.py's simplify to nvdiffrast's face limit)."""
        mesh.simplify(16777216)
        return self.o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
            attr_layout=self.pipe.pbr_attr_layout, grid_size=res, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=faces, texture_size=texture, remesh=True, remesh_band=1, remesh_project=0, use_tqdm=False)


class Skip(Exception):
    pass


def run_variant(rvg, variant, args, frame, cams):
    torch = rvg.torch
    run = os.path.join(args.out, f"rvg5_{variant}{args.tag}")
    os.makedirs(run, exist_ok=True)
    for f in ("gen_gs.npz", "gen_gs_raw.npz", "info.json", "failed.json", "skipped.json", "mesh.glb", "ss_coords.npy"):
        if os.path.exists(os.path.join(run, f)):  # no stale result next to a failure
            os.remove(os.path.join(run, f))
    shutil.rmtree(os.path.join(run, "inputs"), ignore_errors=True)
    os.makedirs(os.path.join(run, "inputs"))
    try:
        coords, yaw, p3 = None, 0.0, {}
        if variant == "p3":
            src = os.path.abspath(args.p3_from or os.path.join(args.out, "rvg_p3"))
            got = load_p3_coords(src)
            if got is None:
                raise Skip(f"p3 needs our completed sparse structure: neither {src}/coords64.npy nor {src}/gen_gs.npz "
                           "(with coords64) exists; run the ReconViaGen v0.2 p3 arm first (slurm/gw_g7_rvg.sh)")
            c64, yaw, source = got
            coords = coords_to_res(c64, 64, SS_RES[args.pipeline_type])
            p3 = {"p3_from": src, "p3_source": source, "yaw": yaw, "voxels_64": int(len(c64))}
            log(f"[p3] {len(c64)} voxels at 64^3 from {source}, yaw {yaw:.1f} -> {len(coords)} at "
                f"{SS_RES[args.pipeline_type]}^3")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        kind = VARIANTS[variant] or args.cond
        kept, dropped = load_inputs(args.prep, select_views(cams, frame, args.max_views), kind)
        for d in dropped:
            log(f"[{variant}] view {d['name']} dropped: {d['opaque_px']} opaque px")
        if not kept:
            raise RuntimeError("no usable input view")
        images = rvg.preprocess(kept)
        for s, im in zip(kept, images):
            im.save(os.path.join(run, "inputs", f"{s['name']}.png"))
        mesh, res, ss_coords = rvg.generate(images, args.seed, coords)
        np.save(os.path.join(run, "ss_coords.npy"), ss_coords.astype(np.int16))
        t_gen = time.time()
        glb = rvg.to_glb(mesh, res, args.faces, args.texture)
        glb.export(os.path.join(run, "mesh.glb"))
        g = mesh_gaussians(glb, args.gaussians, args.seed)
        if variant == "p3":
            np.savez_compressed(os.path.join(run, "gen_gs.npz"), **cube_to_world(g, frame, yaw))
            output = {"output": "gen_gs.npz", "frame": "world"}
        else:
            gen_io.save_raw(os.path.join(run, "gen_gs_raw.npz"), **g)
            output = {"output": "gen_gs_raw.npz", "frame": "generator cube, z up (mesh.glb: y up)"}
        torch.cuda.synchronize()
        info = {"variant": variant, "run": os.path.basename(run),
                "generator": f"ReconViaGen v0.5 ({V1_MODEL} sparse structure + {T2_MODEL})",
                "cond": kind, "views": [s["name"] for s in kept], "views_dropped": [d["name"] for d in dropped],
                "opaque_px": {s["name"]: s["opaque_px"] for s in kept}, "seed": args.seed,
                "pipeline_type": args.pipeline_type, "ss_source": "ours (p3)" if variant == "p3" else args.ss_source,
                "strategy": STRATEGY if len(kept) > 1 else "single image", "low_vram": bool(args.low_vram),
                "ss_sampler": None if variant == "p3" else SS, "shape_slat_sampler": SHAPE, "tex_slat_sampler": TEX,
                "decimation_target": args.faces, "texture_size": args.texture, **p3, **output,
                "voxels": int(len(ss_coords)), "ss_res": SS_RES[args.pipeline_type], "mesh_res": res,
                "vertices": int(len(glb.vertices)), "faces": int(len(glb.faces)), "gaussians": int(len(g["xyz"])),
                "seconds": time.time() - t, "seconds_generate": t_gen - t, "seconds_load": rvg.load_seconds,
                "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "prep": args.prep}
        with open(os.path.join(run, "info.json"), "w") as f:
            json.dump(info, f, indent=1)
        log(f"[{variant}] {len(kept)} views -> {info['voxels']} voxels, {info['faces']} faces, {info['gaussians']} "
            f"Gaussians, {info['seconds']:.0f} s, peak {info['peak_gb']:.1f} GB -> {run}/{info['output']}")
    except Skip as e:
        with open(os.path.join(run, "skipped.json"), "w") as f:
            json.dump({"variant": variant, "reason": str(e)}, f, indent=1)
        raise
    except Exception:
        with open(os.path.join(run, "failed.json"), "w") as f:
            json.dump({"variant": variant, "error": traceback.format_exc()}, f, indent=1)
        raise


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=["gpu", "cpu"], help="import + offline weights check, then exit")
    ap.add_argument("--prep")
    ap.add_argument("--out", help="output/completion/complete_gen7/<name>/k<k>; runs go to rvg5_<variant>")
    ap.add_argument("--variants", "--variant", nargs="+", default=["p1", "p2", "p3"], choices=list(VARIANTS))
    ap.add_argument("--tag", default="", help="appended to the run names")
    ap.add_argument("--cond", default="gw_render", choices=CONDS, help="input views of p3")
    ap.add_argument("--p3_from", default=None, help="run dir with our sparse structure (default <out>/rvg_p3)")
    ap.add_argument("--max_views", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pipeline_type", default="1024", choices=list(T2_MODELS))
    ap.add_argument("--ss_source", default="direct", choices=["direct", "mvtrellis2"],
                    help="stage 1 of p1 / p2 (the app's third choice, mesh, needs packages this env does not have)")
    ap.add_argument("--low_vram", type=int, default=1, help="1 = the app's LOW_VRAM (models moved to the GPU per stage)")
    ap.add_argument("--faces", type=int, default=500000, help="to_glb decimation target (the app's default)")
    ap.add_argument("--texture", type=int, default=2048, help="to_glb texture size (the app's default)")
    ap.add_argument("--gaussians", type=int, default=200000, help="Gaussians sampled on the mesh")
    ap.add_argument("--rvg5_root", default=RVG5_ROOT)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.check:
        check(args.check, args.rvg5_root, args.pipeline_type)
        return
    if not args.prep or not args.out:
        raise SystemExit("--prep and --out are required")
    args.prep, args.out = os.path.abspath(args.prep), os.path.abspath(args.out)
    args.variants = list(dict.fromkeys(args.variants))
    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
    with open(os.path.join(args.prep, "views", "cams.json")) as f:
        cams = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    rvg = RVG5(args.rvg5_root, args.pipeline_type, args.ss_source, bool(args.low_vram),
               need_ss=args.ss_source == "direct" and any(v != "p3" for v in args.variants))
    failed, skipped = [], []
    for variant in args.variants:
        try:
            run_variant(rvg, variant, args, frame, cams)
        except Skip as e:
            log(f"[SKIP] variant {variant}: {e}")
            skipped.append(variant)
        except Exception:
            traceback.print_exc()
            log(f"[ERROR] variant {variant} failed, continuing")
            failed.append(variant)
        rvg.torch.cuda.empty_cache()
    if failed:
        log(f"[ERROR] failed variants: {' '.join(failed)}")
        sys.exit(1)
    log(f"[INFO] done: {' '.join(v for v in args.variants if v not in skipped)}"
        + (f" (skipped: {' '.join(skipped)})" if skipped else ""))


if __name__ == "__main__":
    main()
