"""gen7 study, UniForge3D arm with the two-pass pinned P3 (uniforge overlay venv): a TRELLIS.2-based generator fed
with unposed views; mesh only. (completion/uniforge_complete.py is another agent's implementation of the same arm:
this file, slurm/gw_g7_uniforge2.sh and the run dirs uniforge2_* do not touch its files or outputs.)

    python gaussian_wrapping/completion/uniforge2_complete.py --prep <prep dir> --out <object dir> \
        [--runs uniforge2_p1 uniforge2_p2 uniforge2_p3] [--seed 42] [--n_gaussians 200000]

<object dir> = output/completion/complete_gen7/<NAME>/k<k>; one run dir per --runs entry, the models loaded once:
  uniforge2_p1  the 8 prep views as photos cut by the object's visible mask (cond_views photo_vis)
  uniforge2_p2  the 8 prep views as our GW renders of the object alone (cond_views gw_render)
  uniforge2_p3  two-pass 3D: uniforge2_p2's inputs and seed again, with our observed voxels pinned in the stage-1
                structure sampling. Pass 1 = uniforge2_p2 placed by register.py (run here, --mode free, when its
                register.json is missing): that similarity (full rotation) and uniforge2_p2's 512 -> 1024 re-centring
                give stage-1 cube -> our object cube. The prep grids are resampled through it to the structure's 64^3
                (resample_grids: known -> ON, free | other | outside -> OFF) and at every Euler step the predicted x0
                is decoded to occupancy (ss_dec), the constraints are applied and the result is re-encoded (TRELLIS
                ss_enc_conv3d_16l8) into the 16^3 latent cells that hold a constraint
                (completion/trellis_complete.pinned_ss). Components detached from the known voxels are dropped. The
                later stages (shape 512, shape 1024, texture) run unchanged on that structure.
  uniforge2_p3x (extra, on request) uniforge2_p3 with the observed region kept ours only (exclusive_structure): the
                generator's own copy of the observed surface, which sits 1 - 2 voxels beside our voxels (pass 1 is
                registered to about that) and doubles the structure there in uniforge2_p3, is switched off too.
  uniforge2_p3s (extra, on request) stage 1 skipped: the structure is another generator's completed 64^3 structure
                (default rvg_p3: ReconViaGen with our voxels pinned; its gen_gs.npz coords64 + yaw) resampled into
                UniForge3D's stage-1 cube through the same pass-1 similarity; UniForge3D only makes the surface and
                the texture on it. Placed like p3.
Views: anchor = the prep view with the largest visible area (UniForge3D's frame follows the first image), then the
other views in prep order; inputs/<pos>_view<name>.png sort in that order.
Frames: stage-1 cube q (z up, [-0.5, 0.5]^3, voxel (i, j, k) at (idx + 0.5) / 64 - 0.5); UniForge3D re-centres the
512-stage mesh (AABB centre c, longest side -> 0.9998: factor u) before the 1024 stage, so the output cube is
o = (q - c) * u; prediction.glb stores (x, z, -y) of o. The RAW file is written in o, with up = +z (reported, not
trusted: an object lying on its side in the scene comes out standing).
Per run: inputs/ (the RGBA images fed, anchor first), inputs_grid.jpg (the squares the model sees), prediction.glb,
structure.npz (stage-1 occupancy, packed), uniforge.json (views, anchor, seconds, peak GPU, the re-centring c / u),
and  p1 / p2: gen_gs_raw.npz (generator frame o; completion/register.py places it);
     p3 / p3s: gen_gs.npz (world frame, through the known similarity), register.json + register_preview.jpg (that
         placement scored like register.py does), reregister/ (the same Gaussians as a RAW file placed again by
         register.py: uniforge.json "reregister" says how far the two placements agree).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # frame.py, cond_views.py, gen_io.py, register.py: gaussian_wrapping/ stays off the path
os.environ.setdefault("ATTN_BACKEND", "flash_attn")

from cond_views import load_cond_rgba  # noqa: E402
from frame import ObjectFrame, load_grids, lookup, voxel_centres  # noqa: E402

RUNS = {"uniforge2_p1": {"cond": "photo_vis"},
        "uniforge2_p2": {"cond": "gw_render"},
        "uniforge2_p3": {"cond": "gw_render", "pin_from": "uniforge2_p2"},
        "uniforge2_p3x": {"cond": "gw_render", "pin_from": "uniforge2_p2", "pin_mode": "exclusive"},
        "uniforge2_p3s": {"cond": "gw_render", "pin_from": "uniforge2_p2", "structure_from": "rvg_p3"}}
DEFAULT_RUNS = ("uniforge2_p1", "uniforge2_p2", "uniforge2_p3")
TMP_ROOT = "/leonardo_work/IscrC_EditGS/tmp_amazzucc"
DEFAULT_ROOT = "/leonardo_work/IscrC_EditGS/repos/UniForge3D"
DEFAULT_WEIGHTS = f"{TMP_ROOT}/hf_cache/hub/models--xibushu--UniForge3D/snapshots/a084333f2aae0213e85b9a4541752d1221d618db"
# facebook/dinov3-vitl16-pretrain-lvd1689m is gated: the public mirror (same weights), a local snapshot dir
DEFAULT_DINO = (f"{TMP_ROOT}/hf_cache/hub/models--camenduru--dinov3-vitl16-pretrain-lvd1689m/snapshots/"
                "3c276edd87d6f6e569ff0c4400e086807d0f3881")
DEFAULT_SS_ENC = (f"{TMP_ROOT}/hf_cache/hub/models--microsoft--TRELLIS-image-large/snapshots/"
                  "25e0d31ffbebe4b5a97464dd851910efc3002d96/ckpts/ss_enc_conv3d_16l8_fp16")
STRUCT_RES = 64  # the stage-1 occupancy grid
PIN_SEAM = 2     # exclusive_structure: generator voxels within this many voxels of ours are its copy of our surface


# ---------------------------------------------------------------- views (numpy / PIL)
def view_order(cams):
    """prep views (cams.json entries) -> indices in feeding order: the anchor (largest visible_px, the first one on
    ties) first, then the others in prep order."""
    anchor = max(range(len(cams)), key=lambda i: (cams[i].get("visible_px", 0), -i))
    return [anchor] + [i for i in range(len(cams)) if i != anchor]


def input_name(pos, view_name):
    """file name of the view fed at position pos (UniForge3D's infer.py feeds a folder in sorted name order)."""
    return f"{pos:02d}_view{view_name}.png"


def write_inputs(prep, cams, cond, run_dir):
    """the RGBA images fed, anchor first -> (paths, view names in that order)."""
    d = os.path.join(run_dir, "inputs")
    os.makedirs(d, exist_ok=True)
    for old in os.listdir(d):
        os.remove(os.path.join(d, old))
    paths, names = [], []
    for pos, i in enumerate(view_order(cams)):
        rgba = load_cond_rgba(prep, cams[i]["name"], cond)
        if not (rgba[..., 3] > 0).any():
            raise ValueError(f"view {cams[i]['name']} ({cond}): empty alpha")
        if (rgba[..., 3] == 255).all():
            raise ValueError(f"view {cams[i]['name']} ({cond}): alpha is all 255 (UniForge3D would call its background remover)")
        path = os.path.join(d, input_name(pos, cams[i]["name"]))
        Image.fromarray(np.ascontiguousarray(rgba)).save(path)  # (H, W, 4) uint8 -> RGBA
        paths.append(path)
        names.append(cams[i]["name"])
    return paths, names


def model_square(rgba, side=256):
    """what UniForge3D's preprocess_view makes of an RGBA image: the square around the alpha > 0 box, on black."""
    a = rgba.astype(np.float32) / 255
    ys, xs = np.nonzero(a[..., 3] > 0)
    s = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    x0 = int(np.floor((xs.min() + xs.max() + 1) * 0.5 - s * 0.5))
    y0 = int(np.floor((ys.min() + ys.max() + 1) * 0.5 - s * 0.5))
    rgb = Image.fromarray((a[..., :3] * a[..., 3:] * 255).clip(0, 255).astype(np.uint8))
    return rgb.crop((x0, y0, x0 + s, y0 + s)).resize((side, side), Image.LANCZOS)  # PIL pads the outside with black


def inputs_grid(paths, names, out, side=256):
    """one titled column per fed view: the square UniForge3D sees."""
    from PIL import ImageDraw
    head = 20
    img = Image.new("RGB", (side * len(paths), head + side), "white")
    dr = ImageDraw.Draw(img)
    for c, (p, n) in enumerate(zip(paths, names)):
        dr.text((c * side + 6, 4), f"{'anchor: ' if c == 0 else ''}prep view {n}", fill="black")
        img.paste(model_square(np.asarray(Image.open(p).convert("RGBA")), side), (c * side, head))
    img.save(out, quality=90)


# ---------------------------------------------------------------- frames (numpy)
def glb_to_model(v):
    """prediction.glb vertices (x, y, z) -> the model's z-up cube (x, -z, y) (UniForge3D utils/mesh.display_to_model)."""
    v = np.asarray(v, np.float64)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)


def model_to_glb(v):
    """the model's z-up cube (x, y, z) -> GLB axes (x, z, -y), as UniForge3D's exporters write."""
    v = np.asarray(v, np.float64)
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)


def stage1_to_obj(reg, handoff):
    """(s, R, t) of p_obj = s R q + t for stage-1 cube points q, from a views-only run: its output cube is
    o = (q - c) * u (handoff: center_model c, uniform_scale u) and register.py placed it as p_obj = s_r R_r o + t_r
    (reg = (s_r, R_r, t_r), R_r any rotation)."""
    s_r, R_r, t_r = float(reg[0]), np.asarray(reg[1], np.float64), np.asarray(reg[2], np.float64)
    c, u = np.asarray(handoff["center_model"], np.float64), float(handoff["uniform_scale"])
    s = s_r * u
    return s, R_r, t_r - s * R_r @ c


def output_to_obj(q_sim, handoff):
    """(s, R, t) of p_obj = s R o + t for a run's output-cube points o = (q - c) * u, given stage-1 cube -> object
    q_sim = (s_q, R, t_q)."""
    s_q, R, t_q = float(q_sim[0]), np.asarray(q_sim[1], np.float64), np.asarray(q_sim[2], np.float64)
    c, u = np.asarray(handoff["center_model"], np.float64), float(handoff["uniform_scale"])
    return s_q / u, R, t_q + s_q * R @ c


def invert_similarity(sim):
    """p = s R q + t  ->  (s', R', t') of q = s' R' p + t'."""
    s, R, t = float(sim[0]), np.asarray(sim[1], np.float64), np.asarray(sim[2], np.float64)
    return 1.0 / s, R.T, -(R.T @ t) / s


def compose_similarity(a, b):
    """x -> a(b(x)) for similarities (s, R, t)."""
    sa, Ra, ta = float(a[0]), np.asarray(a[1], np.float64), np.asarray(a[2], np.float64)
    sb, Rb, tb = float(b[0]), np.asarray(b[1], np.float64), np.asarray(b[2], np.float64)
    return sa * sb, Ra @ Rb, sa * Ra @ tb + ta


def sample_voxels(grid, sim, res, n_sub):
    """bool G^3 grid over a cube, read at n_sub^3 points spread over every voxel of a res^3 cube through
    p = s R q + t (sim: res-cube point q -> grid-cube point p; beyond the grid = False) -> (any, all) bool res^3."""
    s, R, t = float(sim[0]), np.asarray(sim[1], np.float64), np.asarray(sim[2], np.float64)
    off = ((np.arange(n_sub) + 0.5) / n_sub - 0.5) / res
    q = voxel_centres(res)
    hit_any, hit_all = np.zeros(len(q), bool), np.ones(len(q), bool)
    for dx in off:
        for dy in off:
            for dz in off:
                hit = lookup(grid, (q + [dx, dy, dz]) @ (s * R).T + t)
                hit_any |= hit
                hit_all &= hit
    return hit_any.reshape((res,) * 3), hit_all.reshape((res,) * 3)


def resample_grids(grids, sim, res=STRUCT_RES, n_sub=None):
    """prep grids (bool G^3 over our object cube) -> (known, forbid) bool res^3 over the generator's cube, through
    p_obj = s R q + t (sim, R any rotation). Every generator voxel is read at n_sub^3 points spread over it (default:
    two per prep voxel edge, 2..6):  known = one of them is in a known prep voxel;  forbid = all of them are in free |
    other | outside prep voxels (proven empty or another object) and none is known. A point beyond our object cube is
    not proven empty."""
    G = grids["known"].shape[0]
    if n_sub is None:
        n_sub = int(np.clip(np.ceil(2.0 * float(sim[0]) * G / res), 2, 6))
    known = sample_voxels(grids["known"], sim, res, n_sub)[0]
    forbid = sample_voxels(grids["free"] | grids["other"] | grids["outside"], sim, res, n_sub)[1]
    return known, forbid & ~known


def load_external_structure(run_dir, res=STRUCT_RES):
    """another generator's final structure (gen_gs.npz of trellis_complete.py / reconviagen_complete.py: coords64 in
    its cube, and sim_s / sim_R / sim_t, or yaw with p_obj = Rz(yaw)^T q) -> (occupancy bool res^3 in that cube,
    (s, R, t) of p_obj = s R q + t)."""
    from frame import rot_z
    with np.load(os.path.join(run_dir, "gen_gs.npz")) as z:
        if "coords64" not in z.files:
            raise KeyError(f"{run_dir}/gen_gs.npz has no coords64 (not a structure-based generator output)")
        coords = np.asarray(z["coords64"], np.int64)
        if "sim_R" in z.files:
            sim = (float(z["sim_s"]), np.asarray(z["sim_R"], np.float64), np.asarray(z["sim_t"], np.float64))
        else:
            sim = (1.0, rot_z(float(z["yaw"])).T, np.zeros(3))
    occ = np.zeros((res,) * 3, bool)
    occ[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return occ, sim


def resample_structure(occ, ext_sim, q_sim, res=STRUCT_RES):
    """an external structure (occ in its cube, ext_sim: that cube -> our object cube) -> bool res^3 in the generator's
    stage-1 cube (q_sim: stage-1 cube -> our object cube): a voxel is on when one of its sample points (one per
    external voxel edge it spans, at least the centre) is in an occupied external voxel."""
    sim = compose_similarity(invert_similarity(ext_sim), q_sim)  # stage-1 cube -> external cube
    n_sub = int(np.clip(np.ceil(sim[0] * occ.shape[0] / res), 1, 6))
    return sample_voxels(occ, sim, res, n_sub)[0]


def violation(occ, known, forbid):
    """occupied voxels in forbid + known voxels missed, per known voxel (trellis_complete.violation)."""
    return float(((occ & forbid).sum() + (known & ~occ).sum()) / max(int(known.sum()), 1))


def exclusive_structure(occ, known, forbid, r=PIN_SEAM):
    """(occ | known) & ~forbid without the generator's own copy of the observed surface (bool numpy grids): generated
    voxels within r voxels of the known ones go, except where the generator's surface runs on from the part farther
    away into that band (r + 1 voxel steps along the occupied voxels: the seam between its surface and ours stays
    closed). Returns (structure, number of voxels removed)."""
    from scipy.ndimage import binary_dilation
    st = np.ones((3, 3, 3), bool)
    occ = (occ | known) & ~forbid
    near = binary_dilation(known, st, iterations=r)
    far, band = occ & ~near, occ & near & ~known
    reach = binary_dilation(far, st, iterations=r + 1, mask=band | far) if far.any() else far
    out = known | far | (band & reach)
    return out, int(occ.sum() - out.sum())


def attached(occ, known):
    """occ (bool numpy) restricted to the 26-connected components that touch the known voxels, plus known; the
    number of voxels dropped (trellis_complete.attached)."""
    from scipy.ndimage import binary_dilation, label
    comp, _ = label(occ, structure=np.ones((3, 3, 3), bool))
    keep = np.unique(comp[binary_dilation(known, np.ones((3, 3, 3), bool)) & occ])
    out = np.isin(comp, keep[keep > 0]) | known
    return out, int(occ.sum() - (out & occ).sum())


def sample_texture(tex, uv):
    """texture (H, W, 3) uint8 read at uv (N, 2) (u right, v up: trimesh's convention), bilinear -> rgb (N, 3) in [0, 1]."""
    tex = np.asarray(tex, np.float64) / 255.0
    h, w = tex.shape[:2]
    x = np.clip(np.asarray(uv, np.float64)[:, 0], 0.0, 1.0) * (w - 1)
    y = (1.0 - np.clip(np.asarray(uv, np.float64)[:, 1], 0.0, 1.0)) * (h - 1)
    x0, y0 = np.minimum(np.floor(x).astype(int), w - 2 if w > 1 else 0), np.minimum(np.floor(y).astype(int), h - 2 if h > 1 else 0)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy) + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy


def mesh_file_to_raw(glb_path, n, seed=0, per_sample=False):
    """prediction.glb -> save_raw arguments in the model's z-up output cube (up = +z) and mesh counts. Colour: the
    texture read at the vertex uv and interpolated over the face (fine for the ~1M-face mesh, finer than the
    Gaussians), or with per_sample (a decimated mesh) the texture read at every surface sample's own uv: gen_io's
    sampler interpolates whatever is given per vertex, here the uv, and a face never spans two charts."""
    import trimesh
    from gen_io import mesh_to_gaussians, vertex_colours
    mesh = trimesh.load(glb_path, force="mesh", process=False)
    v = glb_to_model(mesh.vertices)
    tex = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
    uv = getattr(mesh.visual, "uv", None)
    if per_sample and tex is not None and uv is not None:
        uv3 = np.concatenate([np.clip(np.asarray(uv, np.float64), 0.0, 1.0), np.zeros((len(v), 1))], 1)
        raw = mesh_to_gaussians(v, mesh.faces, uv3, n=n, seed=seed)
        raw["rgb"] = np.clip(sample_texture(np.asarray(tex.convert("RGB")), raw["rgb"][:, :2]), 0.0, 1.0)
        colour = "texture at every sample"
    else:
        raw = mesh_to_gaussians(v, mesh.faces, vertex_colours(mesh), n=n, seed=seed)
        colour = "texture at the vertices"
    raw["up"] = [0.0, 0.0, 1.0]
    return raw, {"vertices": int(len(v)), "faces": int(len(mesh.faces)), "bounds": [v.min(0).tolist(), v.max(0).tolist()],
                 "colour": colour}


# ---------------------------------------------------------------- placement (register.py, numpy / scipy)
def run_register(prep, raw_path, out_dir, mode="free"):
    """completion/register.py in a subprocess (this interpreter) -> its register.json."""
    subprocess.run([sys.executable, os.path.join(HERE, "register.py"), "--prep", prep, "--raw", raw_path,
                    "--out", out_dir, "--mode", mode], check=True)
    with open(os.path.join(out_dir, "register.json")) as f:
        return json.load(f)


def score_placement(raw, prep, sim, seed=0):
    """register.py's score of a given placement p_obj = s R o + t (the same point samples as register.register)."""
    import register as REG
    rng = np.random.default_rng(seed)
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    views = REG.load_views(prep, frame)
    with np.load(os.path.join(prep, "observed.npz")) as d:
        obs_all = frame.to_obj(d["observed"])
    obs = obs_all[rng.choice(len(obs_all), min(REG.N_OBS, len(obs_all)), replace=False)]
    opaque = np.flatnonzero(np.asarray(raw["opacity"]) >= 0.1)
    pick = rng.choice(opaque, min(REG.N_GEN, len(opaque)), replace=False)
    c = REG.Scorer(np.asarray(raw["xyz"], np.float64)[pick], REG.sh0_rgb(raw["f_dc"][pick]), obs, views)(*sim)
    return {"scale": c["s"], "R": np.asarray(c["R"]).tolist(), "t": np.asarray(c["t"]).tolist(),
            "iou": {v["name"]: float(x) for v, x in zip(views, c["iou"])}, "mean_iou": c["mean_iou"],
            "chamfer": c["chamfer"], "colour": c["colour"], "score": c["score"], "world_scale": float(c["s"] * frame.scale)}


# ---------------------------------------------------------------- UniForge3D (torch, GPU)
class GpuPeak(threading.Thread):
    """peak used memory of the device (GB), polled: CuMesh / nvdiffrast allocate outside torch's allocator."""

    def __init__(self, period=0.25):
        super().__init__(daemon=True)
        self.period, self.peak, self._halt = period, 0.0, threading.Event()

    def run(self):
        import torch
        while not self._halt.is_set():
            free, total = torch.cuda.mem_get_info()
            self.peak = max(self.peak, (total - free) / 2 ** 30)
            self._halt.wait(self.period)

    def reset(self):
        self.peak = 0.0

    def stop(self):
        self._halt.set()


def load_ss_encoder(path):
    """TRELLIS' sparse-structure encoder (ss_enc_conv3d_16l8: occupancy 64^3 -> 8 x 16^3 latent mean) from
    <path>.json + <path>.safetensors, built from UniForge3D's VAE blocks (strict load)."""
    import torch
    import torch.nn as nn
    from safetensors.torch import load_model
    from uniforge3d.models.vaes.sparse_structure import ResBlock3d, norm_layer
    from uniforge3d.modules.utils import convert_module_to_f16

    class Down(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv = nn.Conv3d(cin, cout, 2, stride=2)

        def forward(self, x):
            return self.conv(x)

    class SparseStructureEncoder(nn.Module):
        def __init__(self, in_channels, latent_channels, num_res_blocks, channels, num_res_blocks_middle=2,
                     norm_type="layer", use_fp16=False):
            super().__init__()
            self.dtype = torch.float16 if use_fp16 else torch.float32
            self.input_layer = nn.Conv3d(in_channels, channels[0], 3, padding=1)
            self.blocks = nn.ModuleList([])
            for i, ch in enumerate(channels):
                self.blocks.extend([ResBlock3d(ch, ch) for _ in range(num_res_blocks)])
                if i < len(channels) - 1:
                    self.blocks.append(Down(ch, channels[i + 1]))
            self.middle_block = nn.Sequential(*[ResBlock3d(channels[-1], channels[-1]) for _ in range(num_res_blocks_middle)])
            self.out_layer = nn.Sequential(norm_layer(norm_type, channels[-1]), nn.SiLU(),
                                           nn.Conv3d(channels[-1], latent_channels * 2, 3, padding=1))
            if use_fp16:
                self.blocks.apply(convert_module_to_f16)
                self.middle_block.apply(convert_module_to_f16)

        def forward(self, x):
            h = self.input_layer(x).type(self.dtype)
            for block in self.blocks:
                h = block(h)
            h = self.out_layer(self.middle_block(h).type(x.dtype))
            return h.chunk(2, dim=1)[0]  # the posterior mean

    with open(path + ".json") as f:
        cfg = json.load(f)
    assert cfg["name"] == "SparseStructureEncoder", cfg["name"]
    enc = SparseStructureEncoder(**cfg["args"])
    load_model(enc, path + ".safetensors", strict=True, device="cpu")
    return enc.eval().requires_grad_(False)


def build_pipeline(root, weights, dino, ss_enc, low_vram):
    """UniForge3D's pipeline from our clone (left as cloned) with: DINOv3 read from a local dir, no background remover
    (RMBG-2.0 is gated and our inputs carry their alpha), stage timings, the 512 -> 1024 re-centring recorded, and a
    stage-1 structure sampler that can pin voxels (pipe.pin = (known, forbid) bool 64^3 numpy, or None)."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, root)
    from uniforge3d.pipelines import uniforge3d_image_to_3d as U
    from uniforge3d.pipelines.samplers import FlowEulerSampler
    from uniforge3d.pipelines.sparse_structure import decode_sparse_structure, decoded_coordinates, sample_sparse_structure
    from uniforge3d.utils.mesh import display_to_model, normalize_to_cube, surface_voxelize

    class NoBackgroundRemover:
        def __init__(self, *a, **k):
            self.model = None

        def __call__(self, image):
            raise RuntimeError("UniForge3D asked for background removal: the inputs must be RGBA with a real alpha")

    U.BackgroundRemover = NoBackgroundRemover  # uniforge3d_image_to_3d.py:65 builds it unconditionally

    from uniforge3d.models import loaders as L
    load_seconds = {}

    def timed_loader(name):  # where the model load time goes (seconds per loader function, summed over its calls)
        fn = getattr(L, name)

        def wrap(*a, **k):
            t = time.time()
            out = fn(*a, **k)
            load_seconds[name] = round(load_seconds.get(name, 0.0) + time.time() - t, 1)
            return out
        setattr(L, name, wrap)

    for name in ("DinoV3Encoder", "_load_structure_weights", "_load_flow_model", "load_shape_decoder",
                 "load_sparse_structure_decoder", "load_texture_decoder", "StructuredLatentConditioner", "_read_weights"):
        timed_loader(name)

    class Pipeline(U.UniForge3DImageTo3DPipeline):
        pin, pin_mode, ss_encoder, fixed_structure = None, "union", None, None

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.trace = {}

        def _timed(self, name, fn, *a, **k):
            torch.cuda.synchronize()
            t = time.time()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            self.trace.setdefault("seconds", {})[name] = round(time.time() - t, 2)
            return out

        def _encode_dino(self, *a, **k):
            return self._timed("dino", super()._encode_dino, *a, **k)

        def _generate_shape512(self, *a, **k):
            return self._timed("shape512", super()._generate_shape512, *a, **k)

        def _generate_shape1024(self, *a, **k):
            return self._timed("shape1024", super()._generate_shape1024, *a, **k)

        def _generate_texture(self, *a, **k):
            return self._timed("texture", super()._generate_texture, *a, **k)

        def _generate_structure(self, *a, **k):
            return self._timed("structure", self._structure, *a, **k)

        def _shape512_to_coords64(self, mesh):
            """as upstream, with the re-centring (output cube o = (q - center_model) * uniform_scale) recorded."""
            cfg = self.config["structured_latent_handoff"]
            normalized, info = normalize_to_cube(display_to_model(mesh.vertices), cfg["target_max_side"])
            self.trace["handoff"] = {"center_model": info["center_model"], "uniform_scale": info["uniform_scale"],
                                     "source_bounds_model": info["source_bounds_model"]}
            xyz = torch.from_numpy(surface_voxelize(normalized, mesh.faces, cfg["surface_voxel_resolution"]))
            return torch.cat((torch.zeros((len(xyz), 1), dtype=torch.int32), xyz.int()), dim=1)

        def _structure(self, batch, dino_features):
            """upstream _generate_structure (same noise stream); pinned sampling when self.pin is set; the occupancy,
            the VAE round trip of it and the pinning log go to self.trace."""
            cfg = self.config["sparse_structure"]
            sampling, norm = cfg["sampler"], cfg["decoder"].get("normalization")
            dit = self.structure_model.dit
            res = dit.resolution
            noise = torch.randn((1, dit.in_channels, res, res, res), device="cpu").to(self.device)
            extra = [self.ss_encoder] if self.ss_encoder is not None else []
            with self._use_models(self.structure_model, self.structure_decoder, *extra):
                vggt_images, dino = batch.vggt_images.to(self.device), dino_features.to(self.device)
                if self.fixed_structure is not None:  # stage 1 skipped: a given structure
                    occ = torch.from_numpy(self.fixed_structure).to(self.device)
                elif self.pin is None:
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                        latent = sample_sparse_structure(self.structure_model, noise, vggt_images, dino,
                                                         **sampling["args"], **sampling["params"])
                    occ = decode_sparse_structure(self.structure_decoder, latent, norm)[0, 0] > 0
                else:
                    assert norm is None and self.ss_encoder is not None, "pinning works on the raw structure latent"
                    known, forbid = (torch.from_numpy(g).to(self.device) for g in self.pin)
                    occ = self._pinned(noise, vggt_images, dino, known, forbid, sampling)
                if occ.shape[-1] != STRUCT_RES:
                    raise RuntimeError(f"stage-1 occupancy is {tuple(occ.shape)}, expected {STRUCT_RES}^3")
                if self.ss_encoder is not None:  # is ss_enc the inverse of this decoder? occupancy -> latent -> occupancy
                    back = self.structure_decoder(self.ss_encoder(occ[None, None].float()))[0, 0] > 0
                    self.trace["vae_roundtrip_iou"] = float((occ & back).sum() / (occ | back).sum().clamp_min(1))
                    if self.pin is None and self.fixed_structure is None:  # and of the sampled latent: decode -> encode
                        z = self.ss_encoder(occ[None, None].float())
                        self.trace["vae_latent_rel_err"] = float((z - latent.float()).norm() / latent.float().norm())
            occ_np = occ.cpu().numpy()
            if self.pin is not None and self.fixed_structure is None:
                occ_np, dropped = attached(occ_np, self.pin[0])
                self.trace["pin"]["detached_voxels_dropped"] = dropped
                occ = torch.from_numpy(occ_np).to(self.device)
            self.trace["occ"] = occ_np
            coords32, coords64 = decoded_coordinates(occ[None, None].float() * 2 - 1)
            return U.SparseStructure(coords32.cpu(), coords64.cpu())

        def _pinned(self, noise, vggt_images, dino, known, forbid, sampling):
            """FlowEulerSampler.sample with trellis_complete.pinned_ss's projection of the predicted x0 at every step
            -> final occupancy (bool 64^3), constraints applied. With no constraint this is upstream's Euler step:
            x - (t - t') v = (1 - t') x0 + (sigma + (1 - sigma) t') eps."""
            model, dec, enc = self.structure_model, self.structure_decoder, self.ss_encoder
            p, sigma = sampling["params"], float(sampling["args"]["sigma_min"])
            sampler = FlowEulerSampler(sigma_min=sigma)

            def predict(sample, t, conditioned):
                ts = torch.full((sample.shape[0],), t, device=sample.device, dtype=torch.float32)
                return model(sample, ts, vggt_images, dino) if conditioned else model.forward_unconditional(sample, ts)

            times = np.linspace(1, 0, int(p["steps"]) + 1)
            times = float(p["rescale_t"]) * times / (1 + (float(p["rescale_t"]) - 1) * times)
            n_known = max(int(known.sum()), 1)
            if self.pin_mode == "exclusive":  # every latent cell near our voxels is ours to write
                k_np, f_np = known.cpu().numpy(), forbid.cpu().numpy()
                from scipy.ndimage import binary_dilation
                near = torch.from_numpy(binary_dilation(k_np, np.ones((3, 3, 3), bool), iterations=PIN_SEAM)).to(known.device)

                def project(occ):
                    out, removed = exclusive_structure(occ.cpu().numpy(), k_np, f_np)
                    return torch.from_numpy(out).to(occ.device), removed
            else:
                near = known

                def project(occ):
                    return (occ | known) & ~forbid, 0
            cell = F.max_pool3d((near | forbid)[None, None].float(), STRUCT_RES // noise.shape[-1])
            x, steps = noise, []
            for t, t_prev in zip(times[:-1].tolist(), times[1:].tolist()):
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    v = sampler._guided_prediction(predict, x, t, float(p["guidance_strength"]),
                                                   tuple(float(g) for g in p["guidance_interval"]),
                                                   float(p["guidance_rescale"]), True)
                v = v.float()
                x0 = (1 - sigma) * x - (sigma + (1 - sigma) * t) * v
                eps = (1 - t) * v + x
                occ = dec(x0)[0, 0] > 0
                steps.append({"t": round(t, 4), "voxels": int(occ.sum()), "in_forbid": int((occ & forbid).sum()),
                              "known_missed": int((known & ~occ).sum()),
                              "violation": float(((occ & forbid).sum() + (known & ~occ).sum()) / n_known)})
                target, removed = project(occ)
                steps[-1]["copies_removed"] = removed
                z = enc(target[None, None].float())
                x0 = cell * z + (1 - cell) * x0
                x = (1 - t_prev) * x0 + (sigma + (1 - sigma) * t_prev) * eps
            occ = dec(x)[0, 0] > 0
            final, removed = project(occ)
            self.trace["pin"] = {"mode": self.pin_mode, "known": int(known.sum()), "forbid": int(forbid.sum()),
                                 "final_copies_removed": removed,
                                 "latent_cells_constrained": int(cell.sum()), "steps": steps,
                                 "violation_mean": float(np.mean([s["violation"] for s in steps])),
                                 "final_before_projection": {"voxels": int(occ.sum()), "in_forbid": int((occ & forbid).sum()),
                                                             "known_missed": int((known & ~occ).sum())}}
            return final

    with open(os.path.join(weights, "pipeline.json")) as f:
        cfg = json.load(f)
    cfg["external_models"]["dino"] = dino
    with tempfile.TemporaryDirectory() as work:  # from_config reads a file: the released config with our DINOv3 path
        cfg_path = os.path.join(work, "pipeline.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)
        pipe = Pipeline.from_config(cfg_path, weights_root=weights, low_vram=low_vram, local_files_only=True)
    if ss_enc:
        pipe.ss_encoder = load_ss_encoder(ss_enc)
    print(f"[INFO] load seconds per loader (_read_weights is inside the others): {load_seconds}", flush=True)
    return pipe


def similarity_json(sim):
    return {"scale": float(sim[0]), "R": np.asarray(sim[1]).tolist(), "t": np.asarray(sim[2]).tolist()}


def pin_setup(prep, out, base, reg_mode):
    """pass 1 (run `base`, registered) -> (stage-1 cube -> object similarity, (known, forbid), log)."""
    base_dir = os.path.join(out, base)
    with open(os.path.join(base_dir, "uniforge.json")) as f:
        info = json.load(f)
    raw_path, reg_path = os.path.join(base_dir, "gen_gs_raw.npz"), os.path.join(base_dir, "register.json")
    if not os.path.exists(reg_path) or os.path.getmtime(reg_path) < os.path.getmtime(raw_path):
        print(f"[P3] registering {base} (register.py --mode {reg_mode})", flush=True)
        run_register(prep, raw_path, base_dir, reg_mode)
    with open(reg_path) as f:
        reg = json.load(f)
    q_sim = stage1_to_obj((reg["scale"], reg["R"], reg["t"]), info["handoff"])
    grids = load_grids(os.path.join(prep, "grids.npz"))
    known, forbid = resample_grids(grids, q_sim)
    inv = invert_similarity(q_sim)  # known voxels the generator's cube cannot hold (pass 1's object ends before them)
    q_known = voxel_centres(grids["known"].shape[0])[grids["known"].reshape(-1)] @ (inv[0] * inv[1]).T + inv[2]
    log = {"from": base, "seed": info["seed"], "views": info["views"], "cond": info["cond"],
           "known_prep_voxels": int(len(q_known)),
           "known_prep_voxels_outside_the_cube": int((np.abs(q_known) > 0.5).any(1).sum()),
           "pass1_register": {k: reg.get(k) for k in ("mode", "candidate", "yaw", "tilt", "scale", "mean_iou", "chamfer", "margin")},
           "pass1_handoff": info["handoff"], "stage1_to_obj": similarity_json(q_sim),
           "known_voxels": int(known.sum()), "forbid_voxels": int(forbid.sum())}
    occ1_path = os.path.join(base_dir, "structure.npz")
    if os.path.exists(occ1_path):  # how well did the views-only structure already agree with what we observed?
        with np.load(occ1_path) as d:
            occ1 = np.unpackbits(d["occ"])[: STRUCT_RES ** 3].reshape((STRUCT_RES,) * 3).astype(bool)
        log["pass1_structure"] = {"voxels": int(occ1.sum()), "in_forbid": int((occ1 & forbid).sum()),
                                  "known_missed": int((known & ~occ1).sum()), "violation": violation(occ1, known, forbid)}
    return q_sim, (known, forbid), log


def structure_setup(out, src, q_sim, pin):
    """the structure of run `src` in the stage-1 cube (resample_structure) and its log, with how it agrees with our
    voxels there (pin = (known, forbid))."""
    occ_ext, ext_sim = load_external_structure(os.path.join(out, src))
    occ = resample_structure(occ_ext, ext_sim, q_sim)
    if not occ.any():
        raise RuntimeError(f"{src}: its structure does not reach the generator's cube")
    c = voxel_centres(occ_ext.shape[0])[occ_ext.reshape(-1)]
    c = (c @ (ext_sim[0] * ext_sim[1]).T + ext_sim[2])  # its voxel centres in our object cube
    inv = invert_similarity(q_sim)
    outside = (np.abs(c @ (inv[0] * inv[1]).T + inv[2]) > 0.5).any(1)
    return occ, {"structure_from": src, "source_voxels": int(occ_ext.sum()), "source_voxels_outside_the_cube": int(outside.sum()),
                 "voxels": int(occ.sum()), "ext_to_obj": similarity_json(ext_sim), "in_forbid": int((occ & pin[1]).sum()),
                 "known_missed": int((pin[0] & ~occ).sum()), "violation": violation(occ, *pin)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="object dir: output/completion/complete_gen7/<NAME>/k<k>")
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS), choices=list(RUNS))
    ap.add_argument("--seed", type=int, default=None, help="default: the pipeline's default_seed (42); p3 uses pass 1's")
    ap.add_argument("--n_gaussians", type=int, default=200000, help="surfels sampled on the mesh")
    ap.add_argument("--faces", type=int, default=None,
                    help="faces of the exported mesh (default: UniForge3D's 1,000,000). The UV unwrap of 1M faces took "
                         "> 10 min per run on a box (usid_carton: few huge charts); below 500,000 the Gaussians take "
                         "the texture at every sample instead of at the vertices")
    ap.add_argument("--reg_mode", default="free", help="register.py --mode for pass 1 / the p3 check")
    ap.add_argument("--low_vram", action=argparse.BooleanOptionalAction, default=True,
                    help="UniForge3D's default: each stage's models go to the GPU only while they run")
    ap.add_argument("--no_reregister", action="store_true", help="p3: skip the register.py check of the placement")
    ap.add_argument("--root", default=os.environ.get("UNIFORGE_ROOT", DEFAULT_ROOT), help="our UniForge3D clone")
    ap.add_argument("--weights", default=os.environ.get("UNIFORGE_WEIGHTS", DEFAULT_WEIGHTS))
    ap.add_argument("--dino", default=os.environ.get("UNIFORGE_DINO", DEFAULT_DINO))
    ap.add_argument("--ss_enc", default=os.environ.get("UNIFORGE_SS_ENC", DEFAULT_SS_ENC))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.prep, "views", "cams.json")) as f:
        cams = json.load(f)
    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))

    import torch
    from gen_io import save_raw
    t0 = time.time()
    pipe = build_pipeline(args.root, args.weights, args.dino, args.ss_enc, args.low_vram)
    if args.faces:
        pipe.config["texture"]["decimation_target"] = int(args.faces)  # texture.remesh_and_bake_texture -> to_glb
    per_sample = bool(args.faces) and args.faces < 500000
    t_load = time.time() - t0
    print(f"[INFO] UniForge3D loaded in {t_load:.0f} s", flush=True)
    staged = os.environ.get("UNIFORGE_STAGED", "")
    if staged.startswith("/dev/shm/") and os.path.isdir(staged):  # the RAM copy of the checkpoints: the models hold them now
        import gc
        import shutil
        gc.collect()
        shutil.rmtree(staged, ignore_errors=True)
    peak = GpuPeak()
    peak.start()
    failed = []
    for run in args.runs:
        spec, run_dir = RUNS[run], os.path.join(args.out, run)
        os.makedirs(run_dir, exist_ok=True)
        try:
            t1 = time.time()
            seed, pin_log, q_sim = args.seed, None, None
            pipe.pin, pipe.fixed_structure, pipe.trace = None, None, {}
            pipe.pin_mode = spec.get("pin_mode", "union")
            if "pin_from" in spec:
                q_sim, pipe.pin, pin_log = pin_setup(args.prep, args.out, spec["pin_from"], args.reg_mode)
                seed = pin_log["seed"]
                print(f"[P3] {pin_log['known_voxels']} known voxels, {pin_log['forbid_voxels']} forbidden; "
                      f"pass 1: {pin_log.get('pass1_structure')}", flush=True)
            if "structure_from" in spec:
                pipe.fixed_structure, slog = structure_setup(args.out, spec["structure_from"], q_sim, pipe.pin)
                pin_log["given_structure"] = slog
                print(f"[P3s] stage 1 skipped, structure of {spec['structure_from']}: {slog}", flush=True)
            seed = pipe.config["default_seed"] if seed is None else seed
            paths, names = write_inputs(args.prep, cams, spec["cond"], run_dir)
            inputs_grid(paths, names, os.path.join(run_dir, "inputs_grid.jpg"))
            torch.cuda.reset_peak_memory_stats()
            peak.reset()
            t2 = time.time()
            glb = os.path.join(run_dir, "prediction.glb")
            pipe.run(paths, glb, seed=seed, overwrite=True)
            t3 = time.time()
            peak_gb, peak_dev = torch.cuda.max_memory_allocated() / 2 ** 30, peak.peak
            trace = pipe.trace
            occ = trace.pop("occ")
            np.savez_compressed(os.path.join(run_dir, "structure.npz"), occ=np.packbits(occ),
                                **({"known": np.packbits(pipe.pin[0]), "forbid": np.packbits(pipe.pin[1])} if pipe.pin else {}))
            raw, mesh_info = mesh_file_to_raw(glb, args.n_gaussians, per_sample=per_sample)
            info = {"run": run, "cond": spec["cond"], "views": names, "anchor": names[0],
                    "inputs": [os.path.basename(p) for p in paths], "seed": int(seed),
                    "frame": "RAW / GLB-undone frame o = (q - center_model) * uniform_scale of the stage-1 cube q, z up",
                    "handoff": trace["handoff"],
                    "structure": {"voxels64": int(occ.sum()), "vae_roundtrip_iou": trace.get("vae_roundtrip_iou"),
                                  "vae_latent_rel_err": trace.get("vae_latent_rel_err")},
                    "mesh": mesh_info, "gaussians": int(len(raw["xyz"]))}
            if pin_log is None:
                for old in ("gen_gs.npz", "register.json", "register_preview.jpg"):  # of an earlier raw file
                    if os.path.exists(os.path.join(run_dir, old)):
                        os.remove(os.path.join(run_dir, old))
                save_raw(os.path.join(run_dir, "gen_gs_raw.npz"), **raw)
            else:
                import register as REG
                sim = output_to_obj(q_sim, trace["handoff"])
                os.makedirs(os.path.join(run_dir, "reregister"), exist_ok=True)
                raw_path = os.path.join(run_dir, "reregister", "gen_gs_raw.npz")
                saved = save_raw(raw_path, **raw)
                np.savez(os.path.join(run_dir, "gen_gs.npz"), **REG.apply_similarity(saved, frame, *sim))
                place = dict(score_placement(saved, args.prep, sim), mode="pinned_frame", candidate="known_similarity",
                             source=f"{spec['pin_from']}/register.json + the two re-centrings (no fit)")
                REG.preview(saved, args.prep, place, os.path.join(run_dir, "register_preview.jpg"))
                with open(os.path.join(run_dir, "register.json"), "w") as f:
                    json.dump(place, f, indent=1)
                info["pin"] = dict(pin_log, **trace.get("pin", {}), output_to_obj=similarity_json(sim))
                info["placement"] = {k: place[k] for k in ("scale", "mean_iou", "chamfer", "colour", "score")}
                print(f"[P3] known similarity: scale {place['scale']:.3f} IoU {place['mean_iou']:.3f} "
                      f"chamfer {place['chamfer']:.4f}; violation per step "
                      f"{[round(s['violation'], 3) for s in trace.get('pin', {}).get('steps', [])]}", flush=True)
                if not args.no_reregister:
                    re = run_register(args.prep, raw_path, os.path.join(run_dir, "reregister"), args.reg_mode)
                    gap = REG.similarity_gap(sim, (re["scale"], np.asarray(re["R"]), np.asarray(re["t"])))
                    info["reregister"] = dict(gap, scale=re["scale"], mean_iou=re["mean_iou"], chamfer=re["chamfer"],
                                              score=re["score"], candidate=re["candidate"])
                    print(f"[P3] register.py on the same Gaussians: {info['reregister']}", flush=True)
            info["seconds"] = dict(trace.get("seconds", {}), load=round(t_load, 1), prepare=round(t2 - t1, 1),
                                   generate=round(t3 - t2, 1), total=round(time.time() - t1, 1))
            info["peak_gb"], info["peak_device_gb"] = round(peak_gb, 2), round(peak_dev, 2)
            info["uniforge"] = {"root": args.root, "weights": os.environ.get("UNIFORGE_SOURCE") or args.weights,
                                "dino": args.dino, "low_vram": args.low_vram, "staged_in_ram": bool(staged)}
            with open(os.path.join(run_dir, "uniforge.json"), "w") as f:
                json.dump(info, f, indent=1)
            print(f"[INFO] {run}: {mesh_info['faces']} faces -> {info['gaussians']} Gaussians, generate {t3 - t2:.0f} s "
                  f"{trace.get('seconds')}, peak {peak_gb:.1f} GB torch / {peak_dev:.1f} GB device -> {run_dir}", flush=True)
        except Exception as e:  # one run failing does not stop the others
            import traceback
            traceback.print_exc()
            failed.append(run)
            with open(os.path.join(run_dir, "failed.json"), "w") as f:
                json.dump({"run": run, "error": f"{type(e).__name__}: {e}"}, f, indent=1)
            torch.cuda.empty_cache()
        else:
            if os.path.exists(os.path.join(run_dir, "failed.json")):
                os.remove(os.path.join(run_dir, "failed.json"))
    peak.stop()
    if failed:
        print(f"[ERROR] failed runs: {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
