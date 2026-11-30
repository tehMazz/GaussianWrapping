"""gen7 study, ReconViaGen v0.2 arm (TRELLIS overlay env): TRELLIS-VGGT on the prep views, without and with our 3D.

    python gaussian_wrapping/completion/reconviagen_complete.py --prep <prep dir> --out <object dir> \
        [--runs rvg_p1 rvg_p2 rvg_p2o rvg_p3 rvg_p3i rvg_p3r rvg_p3t rvg_p3it rvg_p3rt] [--seed 0] [--t0 0.5]

One model load (TrellisVGGTTo3DPipeline "Stable-X/trellis-vggt-v0-2" from the read-only repo $RECONVIAGEN, plus
TRELLIS' sparse-structure encoder: the checkpoint has none and its decoder is TRELLIS' own file), then one dir
<out>/<run> per run. Samplers = the authors' demo (SS: 30 steps, cfg 7.5 for t in [0.6, 1], guidance rescale 0.7,
rescale_t 5; SLat: 12 steps, cfg 7.5, rescale 0.5, rescale_t 3). Every view goes through their preprocess_image
(alpha bbox x 1.1, square, 518 px). The views-only runs also write the input cameras in the generator's frame into
the raw file (cam_c2w, cam_names: completion/register.py's camera candidate), found as the authors' refinement
starts (app_fine.py): VGGT poses each input view together with 20 renders of the generated object, whose cameras
are known. Runs (RUNS):
  rvg_p1   views only, kind photo_vis (the photo cut by the object's visible mask)       -> gen_gs_raw.npz
  rvg_p2   views only, kind gw_render (the object alone rendered by our GW model; gw
           while views/render_<i>.png are missing)                                       -> gen_gs_raw.npz
  rvg_p2o  rvg_p2 + the orbit renders of our observed Gaussians (views_orbit/obs_<i>.png)
           whose alpha covers >= --orbit_min_cover x the largest one and whose camera is
           within --orbit_max_angle (45 deg) of a prep camera, seen from the object (from
           the far side the observed Gaussians are a shell showing the front from behind) -> gen_gs_raw.npz
  rvg_p3   our 3D pinned (port of trellis_complete.py into ReconViaGen's SS sampling, cond = its VGGT-fused
           get_ss_cond): at every Euler step the predicted x0 is decoded to the 64^3 occupancy, known voxels are
           forced on and free / other / outside off, the result is re-encoded into the constrained latent cells
  rvg_p3i  inversion (the strength map of VoxHammer/adaptation/invert_core.py): our known occupancy is encoded;
           sampling starts from noise, and while t >= --t0 (snapped up to the schedule) the latent cells that hold
           a known voxel are reset to that encoding noised to t (same eps); below, every cell is free
  rvg_p3r  the authors' refinement hook (app_fine.py -> run_refine): SS 'deltav' guidance (5 Adam steps on every
           step's velocity, Dice loss toward the given occupancy) toward our known voxels, then the structured
           latent optimised against the input views (L1 + SSIM + LPIPS + DreamSim) under our cameras mapped into
           the cube. --dice masked (default): the loss counts only the voxels we know (known = 1, free / other /
           outside = 0), the stock one also pulls every unknown voxel to empty. --ss_start_t: the SS is guided for
           t <= it; default 1 (from the first step) here, the authors' 0.5 for rvg_p3rt
Frames. The prep object cube is TRELLIS' cube up to a yaw about z: rvg_p3 / p3i / p3r sample in OUR cube, once per
--yaws; kept = the lowest violation (voxels predicted in free | other | outside plus known voxels missed, per known
voxel: the mean over steps of the predicted x0 for p3 / p3i, the final occupancy for p3r). But the model frames an
object its own way (the pig: its cube is 0.63 x ours, turned 19 deg), and only the pinning forces our frame on it:
on the pig rvg_p3i regrows the model's own, larger object over our voxels and rvg_p3r's guidance hardly moves the
sample (its Dice loss stays at 0.98 - 1.0, 6% of the known voxels end up on). Hence the two-pass runs:
  rvg_p3t / rvg_p3it / rvg_p3rt  = rvg_p3 / p3i / p3r in the cube the MODEL chose. Pass 1 = rvg_p2 of the same seed
           (listed before them, or on disk) and its registration p_obj = s R q + t (register.json of the gen7
           chain; else completion/register.py --mode free is run on it here, as the chain would). Pass 2 = our
           grids resampled into that cube (known -> on; a voxel is off only if all of it is free | other | outside
           and none of it known), the same start noise as rvg_p2, the result written through the same similarity.
           rvg_p3rt is the authors' own sequence: sample, register the observation onto it, refine.
Only components touching the known voxels are kept. rvg_p3* write gen_gs.npz (world frame, no registration;
trellis_complete.py's keys: coords64 = the final 64^3 structure in the generator cube, before un-rotating, and yaw;
plus sim_s, sim_R, sim_t: p_obj = s R q + t for a cube point q = (coords64 + 0.5) / 64 - 0.5, = Rz(yaw)^T q in our
cube), ss_noise.npy (the SS start noise of --seed) and views_check.jpg (the result rendered by ReconViaGen's
renderer from our cameras: the frame check, IoU per view in rvg.json).
Every run writes inputs/<view>.png (the 518 px crops fed) and rvg.json (views, kind, seed, seconds, peak GPU GB, yaw
scores / losses); a run that fails does not stop the others (exit 1 at the end). Files of an older attempt that the
gen7 chain (slurm/gw_g7_merge.sh) derives from the output are removed, so the chain redoes them.
"""
import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RVG = os.environ.get("RECONVIAGEN", "/leonardo_work/IscrC_GH-3DGS/gabri/repos/ReconViaGen")
sys.path.insert(0, HERE)  # frame.py, cond_views.py, gen_io.py only: gaussian_wrapping/ stays off the path
import trellis_complete as tc  # noqa: E402  env-independent helpers: grids_64, attached, violation, t_pairs, split, join

sys.path[:] = [p for p in sys.path if p != os.path.join(REPO, "TRELLIS")]  # here `trellis` is ReconViaGen's package

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from cond_views import load_cond_rgba  # noqa: E402
from frame import ObjectFrame, load_grids, lookup, mat_to_quat, quat_mul, rot_z, voxel_centres, voxel_index  # noqa: E402
from gen_io import from_trellis_gaussian, save_raw  # noqa: E402

SS = {"steps": 30, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0], "guidance_rescale": 0.7, "rescale_t": 5.0}
SLAT = {"steps": 12, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0], "guidance_rescale": 0.5, "rescale_t": 3.0}
RUNS = {"rvg_p1": {"kind": "photo_vis", "mode": "free"}, "rvg_p2": {"kind": "gw_render", "mode": "free"},
        "rvg_p2o": {"kind": "gw_render", "mode": "free", "orbit": True},
        "rvg_p3": {"kind": "gw_render", "mode": "pinned"}, "rvg_p3i": {"kind": "gw_render", "mode": "invert"},
        "rvg_p3r": {"kind": "gw_render", "mode": "refine"}}
RUNS.update({r + "t": {**RUNS[r], "frame": "model"} for r in ("rvg_p3", "rvg_p3i", "rvg_p3r")})  # two-pass
ALPHA_T = 0.8 * 255   # preprocess_image's foreground threshold
MIN_ALPHA_PX = 256    # a view with less foreground is not fed
CHAIN_FILES = ("gen_gs.npz", "gen_gs_raw.npz", "register.json", "register_preview.jpg", "views_check.jpg", "rvg.json",
               "ss_noise.npy", "inputs", "select", "model", "renders_labels")


# ------------------------------------------------------------------------------------------- inputs (CPU)
def orbit_keep(cover, frac):
    """names of the orbit views whose alpha area (px) is >= frac x the largest one."""
    top = max(cover.values(), default=0)
    return [n for n, c in cover.items() if top > 0 and c >= frac * top]


def view_angles(c2ws, ref_c2ws, centre):
    """for every camera of c2ws: the angle (deg), seen from centre, to the nearest camera of ref_c2ws."""
    def dirs(c):
        d = np.asarray(c, np.float64)[:, :3, 3] - np.asarray(centre, np.float64)
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(dirs(c2ws) @ dirs(ref_c2ws).T, -1, 1))).min(1)


def select_inputs(prep, run, max_views=8, orbit_min_cover=0.5, orbit_max_angle=45.0):
    """The views of a run -> (kind fed, [{name, kind, c2w, K, W, H}]): the first max_views prep views in the run's
    kind (gw_render -> gw for the whole object while a views/render_<i>.png is missing); rvg_p2o adds the orbit
    renders views_orbit/obs_<i>.png (names o<i>) that orbit_keep keeps and that lie within orbit_max_angle of a prep
    camera (view_angles about the object sphere's centre)."""
    spec = RUNS[run]
    with open(os.path.join(prep, "views", "cams.json")) as f:
        cams = json.load(f)[:max_views]
    kind = spec["kind"]
    if kind == "gw_render" and not all(os.path.exists(os.path.join(prep, "views", f"render_{c['name']}.png")) for c in cams):
        kind = "gw"
    views = [{**{k: c[k] for k in ("name", "c2w", "K", "W", "H")}, "kind": kind} for c in cams]
    if spec.get("orbit"):
        od = os.path.join(prep, "views_orbit")
        with open(os.path.join(od, "cams.json")) as f:
            ocams = json.load(f)
        cover = {c["name"]: int((np.asarray(Image.open(os.path.join(od, f"obs_{c['name']}.png")).convert("RGBA"))[..., 3]
                                 > ALPHA_T).sum()) for c in ocams}
        keep = set(orbit_keep(cover, orbit_min_cover))
        with open(os.path.join(prep, "object.json")) as f:
            centre = json.load(f)["sphere_centre"]
        with open(os.path.join(prep, "views", "cams.json")) as f:
            ref = [c["c2w"] for c in json.load(f)]
        angle = view_angles([c["c2w"] for c in ocams], ref, centre)
        views += [{**{k: c[k] for k in ("c2w", "K", "W", "H")}, "name": "o" + c["name"], "kind": "orbit",
                   "angle": float(a)} for c, a in zip(ocams, angle) if c["name"] in keep and a <= orbit_max_angle]
    return kind, views


def load_view(prep, view):
    """(H, W, 4) uint8 RGBA of one selected view."""
    if view["kind"] == "orbit":
        return np.asarray(Image.open(os.path.join(prep, "views_orbit", f"obs_{view['name'][1:]}.png")).convert("RGBA"))
    return load_cond_rgba(prep, view["name"], view["kind"])


def crop_window(alpha):
    """The window ReconViaGen's preprocess_image cuts for an alpha map (H, W) uint8: the foreground (alpha > 0.8)
    bbox, a square of 1.1 x its longer side about its centre, cut at the image border, padded back to a square
    (centred). -> (x0, y0, pad_x, pad_y, side): crop pixel = (photo pixel - (x0, y0) + (pad_x, pad_y)) * 518 / side."""
    alpha = np.asarray(alpha)
    ys, xs = np.nonzero(alpha > ALPHA_T)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    size = int(max(x1 - x0, y1 - y0) * 1.1)
    H, W = alpha.shape
    bx0, by0 = max(0, int(cx - size // 2)), max(0, int(cy - size // 2))
    w, h = min(W, int(cx + size // 2)) - bx0, min(H, int(cy + size // 2)) - by0
    return bx0, by0, (h - w) // 2 if h > w else 0, (w - h) // 2 if w > h else 0, max(w, h)


def crop_intrinsics(K, win):
    """Pixel K of the photo -> K of its crop_window, normalised by the crop side (u, v in [0, 1])."""
    x0, y0, px, py, side = win
    K = np.asarray(K, np.float64)
    return np.array([[K[0, 0] / side, 0, (K[0, 2] - x0 + px) / side], [0, K[1, 1] / side, (K[1, 2] - y0 + py) / side],
                     [0, 0, 1]])


def renderer_intrinsics(Kn):
    """Normalised K as TRELLIS' Gaussian renderer must be given it: intrinsics_to_projection maps a row to
    fy * y / z + (1 - cy) (written for a centred principal point, where cy = 1 - cy), so cy is mirrored here."""
    Kn = np.array(Kn, np.float64)
    Kn[..., 1, 2] = 1 - Kn[..., 1, 2]
    return Kn


def yaw_sim(yaw):
    """The generator cube at yaw in our object cube, as a similarity (s, R, t): p_obj = s R q + t = Rz(yaw)^T q."""
    return 1.0, rot_z(yaw).T, np.zeros(3)


def cube_extrinsics(c2w, frame, sim):
    """OpenCV world c2w -> (4, 4) OpenCV world-to-camera of the same camera in the generator cube that sits in the
    prep object cube by sim (p_obj = s R q + t), in cube units: x_cam / (frame.scale s) = E @ (q, 1)."""
    c2w, (s, R, t) = np.asarray(c2w, np.float64), sim
    E = np.eye(4)
    E[:3, :3] = c2w[:3, :3].T @ frame.R @ R
    E[:3, 3] = c2w[:3, :3].T @ (frame.to_world(t) - c2w[:3, 3]) / (frame.scale * s)
    return E


def grids_model_64(grids, sim, res=64, sub=4):
    """Our grids resampled into a generator cube placed by sim (p_obj = s R q + t; rvg_p3t), sub^3 samples per voxel:
    known = a sample falls in a known voxel; forbid = every sample is in free | other | outside and none is known (a
    sample beyond our cube is unknown). -> (known, forbid) bool res^3."""
    s, R, t = sim
    forbid_g, q = tc.forbid_grid(grids), voxel_centres(res)
    d = ((np.arange(sub) + 0.5) / sub - 0.5) / res
    known, forbid = np.zeros(len(q), bool), np.ones(len(q), bool)
    for off in np.stack(np.meshgrid(d, d, d, indexing="ij"), -1).reshape(-1, 3):
        p = s * (q + off) @ np.asarray(R).T + t
        known |= lookup(grids["known"], p)
        forbid &= lookup(forbid_g, p)
    return known.reshape((res,) * 3), (forbid & ~known).reshape((res,) * 3)


def known_64(known, yaw, res=64):
    """Our `known` grid -> TRELLIS res^3 occupancy at yaw, the "interior" rule of invert_core.known_to_n64: a voxel is
    on when one of its 27 sub-samples (centre + {-1/4, 0, 1/4 voxel}^3) falls in a known voxel, or when it holds a
    known voxel's centre. (For a yaw of k x 90 deg this is tc.grids_64's known: any of the 8 children.)"""
    Rz, d = rot_z(yaw), np.linspace(-0.25 / res, 0.25 / res, 3)
    q = voxel_centres(res)
    hit = np.zeros(len(q), bool)
    for off in np.stack(np.meshgrid(d, d, d, indexing="ij"), -1).reshape(-1, 3):
        hit |= lookup(known, (q + off) @ Rz)  # p = Rz^T q
    out = hit.reshape((res,) * 3)
    idx, inside = voxel_index(voxel_centres(known.shape[0])[known.reshape(-1)] @ Rz.T, res)
    out[tuple(idx[inside].T)] = True
    return out


def umeyama(src, dst):
    """closed-form similarity dst ~ s R src + t (least squares, proper rotation) -> (s, R, t)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    U, D, Vt = np.linalg.svd((dst - md).T @ (src - ms) / len(src))
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ S @ Vt
    s = float((D * np.diag(S)).sum() / ((src - ms) ** 2).sum(1).mean())
    return s, R, md - s * R @ ms


def cameras_from_vggt(E_v, E_g):
    """E_v (m, 4, 4): VGGT's world-to-camera (OpenCV) of m frames in its own world and scale; the first n = len(E_g)
    frames are renders whose world-to-camera E_g (n, 4, 4) in the generator's frame is known. The similarity between
    the two worlds is fitted on the n camera centres. -> (c2w (m - n, 4, 4) of the other frames in the generator's
    frame, RMS residual of the fit in generator units)."""
    E_v, E_g = np.asarray(E_v, np.float64), np.asarray(E_g, np.float64)
    n = len(E_g)
    centre = lambda E: -np.einsum("nji,nj->ni", E[:, :3, :3], E[:, :3, 3])  # noqa: E731  C = -R^T t
    Cv, Cg = centre(E_v), centre(E_g)
    s, A, b = umeyama(Cv[:n], Cg)
    rms = float(np.sqrt((((s * Cv[:n] @ A.T + b) - Cg) ** 2).sum(1).mean()))
    c2w = np.tile(np.eye(4), (len(E_v) - n, 1, 1))
    c2w[:, :3, :3] = A @ np.transpose(E_v[n:, :3, :3], (0, 2, 1))
    c2w[:, :3, 3] = s * Cv[n:] @ A.T + b
    return c2w, rms


# ------------------------------------------------------------------------------- sampling with our 3D (CPU-testable)
def masked_dice(prob, target, weight=None):
    """ReconViaGen's Dice loss (flow_euler.sample_ss_once_opt_delta_v) counted only where weight is 1. With weight =
    known | forbid the voxels we know nothing about (the part to complete) get no gradient; None = the stock loss."""
    if weight is not None:
        prob, target = prob * weight, target * weight
    return 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)


def snap_up(t0, pairs):
    """the smallest t of the schedule that is >= t0 (invert_core.snap_up)."""
    return float(min(t for t, _ in pairs if t >= t0 - 1e-12))


def strength_anchor(x0, eps, cell, t_eff):
    """Strength map (invert_core.strength_anchor): sampling starts from eps at t = 1; before every step with
    t >= t_eff the latent cells in `cell` (1 = holds a known voxel) are reset to x0 noised to t with the same eps
    ((1 - t) x0 + (s_min + (1 - s_min) t) eps), so they enter the free steps at strength t_eff."""
    def anchor(x, t):
        return x * (1 - cell) + tc.join(x0, eps, t) * cell if t >= t_eff - 1e-12 else x
    return anchor


@torch.no_grad()
def constrained_ss(vel, dec, enc, x, pairs, known, forbid, pin=True, anchor=None):
    """Euler sampling of the sparse-structure flow from x (noise, t = 1) with our 3D in the loop. vel(x, t) -> the
    guided velocity; dec / enc: the SS VAE; known, forbid: (64, 64, 64) bool. pin (trellis_complete.pinned_ss): the
    predicted x0 is decoded, known forced on and forbid off, re-encoded into the latent cells that hold a constraint,
    and the step continues with the same eps. anchor(x, t) -> x is applied before every step.
    -> (occupancy, mean over steps of the predicted x0's violation, violation of the final occupancy before pinning)."""
    cell = F.max_pool3d((known | forbid)[None, None].float(), known.shape[0] // x.shape[-1])
    n_known = max(int(known.sum()), 1)
    scores = []
    for t, t_prev in pairs:
        if anchor is not None:
            x = anchor(x, t)
        x0, eps = tc.split(x, t, vel(x, t))
        occ = dec(x0)[0, 0] > 0
        scores.append(tc.violation(occ, known, forbid, n_known))
        if pin:
            z = enc(((occ | known) & ~forbid)[None, None].float(), sample_posterior=False).to(x0.dtype)
            x0 = cell * z + (1 - cell) * x0
        x = tc.join(x0, eps, t_prev)  # = x - (t - t_prev) v when x0 is untouched
    occ = dec(x)[0, 0] > 0
    final = tc.violation(occ, known, forbid, n_known)
    return ((occ | known) & ~forbid if pin else occ), float(np.mean(scores)), final


def masked_ss_step(sampler, weight, log, iters=5):
    """FlowEulerSampler.sample_ss_once_opt_delta_v with masked_dice(weight) as its loss (weight None = the stock
    step): `iters` Adam steps on the step's velocity so the decoded x0 matches the occupancy `ss`. The last loss of
    every guided step is appended to log."""
    def once(model, ss_decoder, learning_rate, ss, x_t, t, t_prev, cond=None, **kwargs):
        with torch.no_grad():
            v = sampler._get_model_prediction(model, x_t, t, cond, **kwargs)[2]
        v = torch.nn.Parameter(v.detach().clone())
        opt = torch.optim.Adam([v], betas=(0.5, 0.9), lr=learning_rate)
        with torch.enable_grad():
            for _ in range(iters):
                opt.zero_grad()
                x0, _ = sampler._v_to_xstart_eps(x_t=x_t, t=t, v=v)
                loss = masked_dice(torch.sigmoid(ss_decoder(x0)), ss.float(), weight)
                loss.backward()
                opt.step()
        log.append(float(loss))
        return SimpleNamespace(pred_x_prev=x_t - (t - t_prev) * v.detach(), pred_x_0=x0.detach(), pred_eps=None)
    return once


@contextlib.contextmanager
def patched(obj, name, fn):
    """obj.<name> = fn (an instance attribute over the class method) inside the block."""
    setattr(obj, name, fn)
    try:
        yield
    finally:
        delattr(obj, name)


# ------------------------------------------------------------------------------------------------ model (GPU)
def load_pipeline(rvg, trellis_dir):
    """-> (pipeline with every model on the GPU as the authors' leonardo/gen_object.py, TRELLIS' SS encoder).
    from_pretrained reads DreamSim from the cwd-relative weights/dreamsim: it runs from a scratch dir of ours whose
    `weights` links to the read-only repo's. DreamSim also leaves torch.hub at that dir: set back (LPIPS' VGG).
    BiRefNet (background removal, remote code) is not loaded: every view comes with its alpha."""
    sys.path[:0] = [rvg, os.path.join(rvg, "wheels", "vggt")]
    import transformers
    from trellis import models
    from trellis.pipelines import TrellisVGGTTo3DPipeline
    hub, seg = torch.hub.get_dir(), transformers.AutoModelForImageSegmentation
    work = tempfile.mkdtemp(prefix="rvg_cwd_")
    os.symlink(os.path.join(rvg, "weights"), os.path.join(work, "weights"))
    os.chdir(work)
    with patched(seg, "from_pretrained", lambda *a, **k: torch.nn.Identity()):
        pipe = TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
    torch.hub.set_dir(hub)
    pipe._device, pipe.low_vram = torch.device("cuda"), False
    for m in list(pipe.models.values()) + [pipe.VGGT_model, pipe.dreamsim_model]:
        m.to(pipe._device)
    enc = models.from_pretrained(os.path.join(trellis_dir, "ckpts", "ss_enc_conv3d_16l8_fp16")).cuda().eval()
    return pipe, enc


@torch.no_grad()
def conditions(pipe, crops):
    """ReconViaGen's conditions of the 518 px views, as TrellisVGGTTo3DPipeline.run builds them -> (ss, slat)."""
    with torch.cuda.amp.autocast(dtype=pipe.VGGT_dtype):
        tokens, _ = pipe.vggt_feat(crops)
    b, n = tokens[0].shape[:2]
    image_cond = pipe.encode_image(crops).reshape(b, n, -1, 1024)
    return pipe.get_ss_cond(image_cond[:, :, 5:], tokens, 1), pipe.get_slat_cond(image_cond, tokens, 1)


def velocity(pipe, cond):
    """v(x, t) of the SS flow with the sampler's own guidance (CFG on the interval, guidance rescale)."""
    s, flow = pipe.sparse_structure_sampler, pipe.models["sparse_structure_flow_model"]
    kw = {k: SS[k] for k in ("cfg_strength", "cfg_interval", "guidance_rescale")}
    return lambda x, t: s._inference_model(flow, x, t, cond["cond"], neg_cond=cond["neg_cond"], **kw).to(x.dtype)


def to_coords(occ):
    idx = occ.nonzero()
    return torch.cat([torch.zeros_like(idx[:, :1]), idx], 1).int()


def save_world(path, gs, frame, sim, coords, yaw):
    """Generator cube q -> object cube p = s R q + t (sim; yaw_sim(yaw): Rz(yaw)^T q) -> world: gen_gs.npz with
    trellis_complete.py's keys (coords64 in the generator cube, yaw) + the similarity."""
    g, (s, R, t) = from_trellis_gaussian(gs), sim
    Rq2w = frame.R @ R
    np.savez_compressed(
        path, xyz=frame.to_world(s * g["xyz"] @ np.asarray(R).T + t).astype(np.float32),
        scale=(frame.scale * s * g["scale"]).astype(np.float32),
        rotation=quat_mul(mat_to_quat(Rq2w), g["rotation"]).astype(np.float32), opacity=g["opacity"].astype(np.float32),
        f_dc=g["f_dc"].astype(np.float32), coords64=coords[:, 1:].cpu().numpy(), yaw=np.float64(yaw),
        sim_s=np.float64(s), sim_R=np.asarray(R, np.float64), sim_t=np.asarray(t, np.float64))
    return len(g["xyz"])


def model_similarity(root, prep, seed, kind):
    """Two-pass runs, pass 1 -> ((s, R, t), info): where the model's own cube sits in our object cube (p_obj =
    s R q + t), from rvg_p2 of the same seed and inputs: its register.json; without one, completion/register.py
    --mode free is run on it as the gen7 chain does (gen_gs.npz, register.json, register_preview.jpg in rvg_p2)."""
    p2 = os.path.join(root, "rvg_p2")
    raw, reg = os.path.join(p2, "gen_gs_raw.npz"), os.path.join(p2, "register.json")
    if not os.path.exists(raw):
        raise RuntimeError("a two-pass run needs rvg_p2 (list it first in --runs)")
    with open(os.path.join(p2, "rvg.json")) as f:
        r = json.load(f)
    if r["seed"] != seed or r["kind"] != kind:
        raise RuntimeError(f"two-pass: rvg_p2 was made with seed {r['seed']}, kind {r['kind']} (now {seed}, {kind})")
    ran = not os.path.exists(reg)
    if ran:
        subprocess.run([sys.executable, os.path.join(HERE, "register.py"), "--prep", prep, "--raw", raw, "--out", p2,
                        "--mode", "free"], check=True)
    with open(reg) as f:
        d = json.load(f)
    sim = float(d["scale"]), np.asarray(d["R"], np.float64), np.asarray(d["t"], np.float64)
    return sim, {"source": "rvg_p2/register.json" + (" (register.py --mode free, run here)" if ran else ""),
                 **{k: d.get(k) for k in ("mode", "scale", "yaw", "tilt", "mean_iou", "chamfer", "R", "t")}}


@torch.no_grad()
def views_check(gs, crops, names, extr, intr, path):
    """The frame check of rvg_p3*: the result rendered by ReconViaGen's renderer from our cameras in the cube (extr,
    intr) against the crops fed. -> per-view silhouette IoU (render: blended depth > half the camera distance);
    path: one titled column per view, the input above its render."""
    from trellis.utils import render_utils
    r = render_utils.render_frames(gs, list(extr), list(intr), {"resolution": 518, "bg_color": (0, 0, 0)},
                                   verbose=False, need_depth=True)
    ious, cols = [], []
    for crop, col, dep, e in zip(crops, r["color"], r["depth"], extr):
        a = np.asarray(crop)[..., 3] > ALPHA_T
        m = np.asarray(dep).reshape(-1, 518, 518)[0] > 0.5 * float(e[:3, 3].norm())
        ious.append(float((a & m).sum() / max(int((a | m).sum()), 1)))
        cols.append(Image.fromarray(np.concatenate([np.asarray(crop.convert("RGB")), col], 0)).resize((259, 518)))
    bar = 30
    sheet = Image.new("RGB", (259 * len(cols), 518 + bar), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (c, n, iou) in enumerate(zip(cols, names, ious)):
        sheet.paste(c, (259 * i, bar))
        draw.text((259 * i + 4, 2), f"view {n}: input fed (top)", fill=(0, 0, 0))
        draw.text((259 * i + 4, 15), f"result, same camera (bottom) IoU {iou:.2f}", fill=(0, 0, 0))
    sheet.save(path, quality=90)
    return ious


@torch.no_grad()
def input_cameras(pipe, gs, crops, n_frames=20):
    """The start of the authors' registration (app_fine.py): VGGT (its camera head) poses one input view together
    with n_frames renders of the generated object on the sphere of render_utils.render_multiview, whose cameras are
    known (cameras_from_vggt). -> (c2w (len(crops), 4, 4) of the input views in the generator's frame, mean RMS of
    the fits)."""
    from trellis.utils import render_utils
    from wheels.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri
    res, extr, _ = render_utils.render_multiview(gs, resolution=518, num_frames=n_frames)
    rend = torch.stack([torch.from_numpy(c).permute(2, 0, 1).float() / 255 for c in res["color"]]).cuda()
    E_g = torch.stack(extr).double().cpu().numpy()
    out, rms = [], []
    for crop in crops:
        im = torch.from_numpy(np.asarray(crop.convert("RGB")).copy()).permute(2, 0, 1).float().cuda() / 255
        images = torch.cat([rend, im[None]])[None]
        with torch.cuda.amp.autocast(dtype=pipe.VGGT_dtype):
            tokens, _ = pipe.VGGT_model.aggregator(images)
        E = pose_encoding_to_extri_intri(pipe.VGGT_model.camera_head(tokens)[-1], images.shape[-2:])[0][0]
        E_v = np.tile(np.eye(4), (len(E), 1, 1))
        E_v[:, :3] = E.double().cpu().numpy()
        c2w, r = cameras_from_vggt(E_v, E_g)
        out.append(c2w[0])
        rms.append(r)
    return np.stack(out), float(np.mean(rms))


# ---------------------------------------------------------------------------------------------------- runs
def run_free(pipe, crops, seed):
    """the authors' call (leonardo/gen_object.py) -> Gaussians in TRELLIS' canonical cube."""
    with torch.no_grad():
        out, coords, _ = pipe.run(image=crops, seed=seed, formats=["gaussian"], preprocess_image=False,
                                  sparse_structure_sampler_params=SS, slat_sampler_params=SLAT, mode="multidiffusion")
    return out["gaussian"][0], coords


def run_3d(pipe, enc, mode, crops, wins, views, frame, grids, args, out, model_sim=None):
    """rvg_p3 (pinned) / rvg_p3i (invert) / rvg_p3r (refine), one sample per yaw of --yaws; the two-pass runs: one
    sample ("model") in the cube placed by model_sim. Module docstring. -> info dict; writes gen_gs.npz."""
    ss_start_t = args.ss_start_t if args.ss_start_t is not None else (1.0 if model_sim is None else 0.5)
    ss_cond, slat_cond = conditions(pipe, crops)
    flow, dec = pipe.models["sparse_structure_flow_model"], pipe.models["sparse_structure_decoder"]
    vel, pairs = velocity(pipe, ss_cond), tc.t_pairs(SS["steps"], SS["rescale_t"])
    torch.manual_seed(args.seed)  # the noise TrellisVGGTTo3DPipeline.run draws for this seed
    noise = torch.randn(1, flow.in_channels, flow.resolution, flow.resolution, flow.resolution).cuda()
    np.save(os.path.join(out, "ss_noise.npy"), noise.cpu().numpy())
    info, res = {"runs": {}, "ss_noise": {"file": "ss_noise.npy", "shape": list(noise.shape),
                                          "rule": "torch.manual_seed(seed); torch.randn(shape) on the CPU"}}, {}
    kf = {}
    for yaw in (args.yaws if model_sim is None else ["model"]):
        kf[yaw] = tc.grids_64(grids, yaw) if model_sim is None else \
            tuple(torch.from_numpy(g).cuda() for g in grids_model_64(grids, model_sim))
        known, forbid = kf[yaw]
        row = {"known": int(known.sum()), "forbidden": int(forbid.sum())}
        if mode == "pinned":
            occ, score, row["final_violation"] = constrained_ss(vel, dec, enc, noise, pairs, known, forbid)
        else:
            src = known if model_sim is not None else torch.from_numpy(known_64(grids["known"], yaw)).cuda()
            if mode == "invert":
                with torch.no_grad():
                    x0 = enc(src[None, None].float(), sample_posterior=False).to(noise.dtype)
                    row["ss_roundtrip_iou"] = float(((dec(x0)[0, 0] > 0) & src).sum() / ((dec(x0)[0, 0] > 0) | src).sum())
                info["t0_eff"] = snap_up(args.t0, pairs)
                cell = F.max_pool3d(src[None, None].float(), src.shape[0] // noise.shape[-1])
                occ, score, row["final_violation"] = constrained_ss(
                    vel, dec, enc, noise, pairs, known, forbid, pin=False,
                    anchor=strength_anchor(x0, noise, cell, info["t0_eff"]))
            else:
                weight = (src | forbid).float()[None, None] if args.dice == "masked" else None
                losses, sampler = [], pipe.sparse_structure_sampler
                with patched(sampler, "sample_ss_once_opt_delta_v", masked_ss_step(sampler, weight, losses)):
                    c = pipe.sample_sparse_structure_opt(dict(ss_cond), src[None, None], args.ss_lr, ss_start_t,
                                                         1, SS, noise).long()
                occ = torch.zeros_like(known)
                occ[c[:, 1], c[:, 2], c[:, 3]] = True
                score = tc.violation(occ, known, forbid, max(int(known.sum()), 1))
                row.update({"dice_first": losses[0] if losses else None, "dice_last": losses[-1] if losses else None,
                            "guided_steps": len(losses)})
        row.update({"violation": score, "voxels": int(occ.sum()),
                    "known_kept": float((occ & known).sum() / known.sum().clamp_min(1))})
        info["runs"][str(yaw)], res[yaw] = row, occ
        print(f"[SS] {mode} yaw {yaw}: {row}", flush=True)
    yaw = min(res, key=lambda y: info["runs"][str(y)]["violation"])
    known, sim = kf[yaw][0], yaw_sim(yaw) if model_sim is None else model_sim
    att, n_float = tc.attached(res[yaw], known)
    occ = att if mode == "pinned" else att & res[yaw]  # tc.attached adds known: only the pinned run has all of it
    if int(occ.sum()) < 16:
        occ, n_float, info["note"] = res[yaw], 0, "nothing attached to the known voxels: occupancy kept unfiltered"
    coords = to_coords(occ)
    extr = torch.tensor(np.stack([cube_extrinsics(v["c2w"], frame, sim) for v in views]), dtype=torch.float32).cuda()
    intr = torch.tensor(np.stack([renderer_intrinsics(crop_intrinsics(v["K"], w)) for v, w in zip(views, wins)]),
                        dtype=torch.float32).cuda()
    gs = None
    if mode == "refine" and not args.no_appearance:
        try:  # the authors' entry point; with coords given it runs the appearance optimisation only
            gs = pipe.run_refine(
                image=crops, ss_learning_rate=args.ss_lr, ss_start_t=ss_start_t,
                apperance_learning_rate=args.app_lr, apperance_start_t=args.app_start_t, extrinsics=extr,
                intrinsics=intr, ss_noise=noise, input_points=to_coords(known)[:, 1:].long(), ss_refine_type="deltav",
                coords=coords, seed=args.seed, sparse_structure_sampler_params=SS, slat_sampler_params=SLAT,
                formats=["gaussian"])["gaussian"][0]
            info["appearance"] = "optimised"
        except Exception as e:  # keep the guided structure, plain structured latent
            traceback.print_exc()
            info["appearance"] = f"failed ({type(e).__name__}: {e}): plain structured latent"
            torch.cuda.empty_cache()
    if gs is None:
        torch.manual_seed(args.seed + 1)
        with torch.no_grad():
            gs = pipe.decode_slat(pipe.sample_slat(slat_cond, coords, SLAT), ["gaussian"])["gaussian"][0]
    n = save_world(os.path.join(out, "gen_gs.npz"), gs, frame, sim, coords,
                   yaw if model_sim is None else np.degrees(np.arctan2(sim[1][0, 1], sim[1][0, 0])))  # R ~ Rz(yaw)^T
    ious = views_check(gs, crops, [v["name"] for v in views], extr, intr, os.path.join(out, "views_check.jpg"))
    info.update({"yaw": yaw, "detached_voxels_dropped": n_float, "voxels": int(coords.shape[0]), "gaussians": n,
                 "view_iou": ious, "view_iou_mean": float(np.mean(ious))})
    if mode == "refine":
        info.update({"dice": args.dice, "ss_lr": args.ss_lr, "ss_start_t": ss_start_t, "app_lr": args.app_lr,
                     "app_start_t": args.app_start_t})
    if mode == "invert":
        info["t0"] = args.t0
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="object dir: output/completion/complete_gen7/<name>/k<k>")
    ap.add_argument("--runs", nargs="+", default=["rvg_p1", "rvg_p2", "rvg_p3", "rvg_p3i"], choices=list(RUNS))
    ap.add_argument("--rvg", default=RVG, help="ReconViaGen repo (read-only)")
    ap.add_argument("--trellis", default=os.environ.get("TRELLIS_WEIGHTS", tc.DEFAULT_TRELLIS), help="SS encoder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_views", type=int, default=8)
    ap.add_argument("--orbit_min_cover", type=float, default=0.5, help="rvg_p2o: alpha area >= this x the largest")
    ap.add_argument("--orbit_max_angle", type=float, default=45.0,
                    help="rvg_p2o: orbit views at most this far (deg, seen from the object) from a prep camera")
    ap.add_argument("--yaws", type=float, nargs="+", default=[0, 90, 180, 270], help="rvg_p3 / p3i / p3r: cube yaws")
    ap.add_argument("--t0", type=float, default=0.5, help="rvg_p3i: strength of the cells that hold our voxels")
    ap.add_argument("--dice", choices=["masked", "stock"], default="masked", help="rvg_p3r: SS guidance loss")
    ap.add_argument("--ss_lr", type=float, default=0.1, help="rvg_p3r: SS guidance step (authors: 0.1)")
    ap.add_argument("--ss_start_t", type=float, default=None,
                    help="rvg_p3r: SS guided for t <= this (default: 1 in our cube, the authors' 0.5 for rvg_p3rt)")
    ap.add_argument("--app_lr", type=float, default=0.1, help="rvg_p3r: appearance step (authors: 0.1)")
    ap.add_argument("--app_start_t", type=float, default=0.5, help="rvg_p3r: appearance optimised for t <= this")
    ap.add_argument("--no_appearance", action="store_true", help="rvg_p3r: plain structured latent")
    args = ap.parse_args()
    prep, root = os.path.abspath(args.prep), os.path.abspath(args.out)  # load_pipeline changes the cwd
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    grids = load_grids(os.path.join(prep, "grids.npz"))
    t_load = time.time()
    pipe, enc = load_pipeline(args.rvg, args.trellis)
    print(f"[INFO] models loaded in {time.time() - t_load:.0f} s", flush=True)

    failed = []
    for run in args.runs:
        out, t0 = os.path.join(root, run), time.time()
        try:
            for stale in CHAIN_FILES:
                p = os.path.join(out, stale)
                shutil.rmtree(p) if os.path.isdir(p) else (os.remove(p) if os.path.exists(p) else None)
            os.makedirs(os.path.join(out, "inputs"))
            torch.cuda.reset_peak_memory_stats()
            kind, views = select_inputs(prep, run, args.max_views, args.orbit_min_cover, args.orbit_max_angle)
            rgba = [load_view(prep, v) for v in views]
            ok = [int((a[..., 3] > ALPHA_T).sum()) >= MIN_ALPHA_PX for a in rgba]
            dropped = [v["name"] for v, k in zip(views, ok) if not k]
            views, rgba = [v for v, k in zip(views, ok) if k], [a for a, k in zip(rgba, ok) if k]
            crops = [pipe.preprocess_image(Image.fromarray(a)) for a in rgba]
            for v, c in zip(views, crops):
                c.save(os.path.join(out, "inputs", f"{v['name']}.png"))
            info = {"run": run, "mode": RUNS[run]["mode"], "kind": kind, "kind_requested": RUNS[run]["kind"],
                    "views": [v["name"] for v in views], "dropped_views": dropped, "seed": args.seed}
            if RUNS[run]["mode"] == "free":
                gs, coords = run_free(pipe, crops, args.seed)
                cam, keep = {}, [i for i, v in enumerate(views) if v["kind"] != "orbit"]
                try:  # optional: without it register.py has no camera candidate
                    c2w, info["input_cameras_rms"] = input_cameras(pipe, gs, [crops[i] for i in keep])
                    cam = {"cam_c2w": c2w, "cam_names": [views[i]["name"] for i in keep]}
                except Exception as e:
                    traceback.print_exc()
                    info["input_cameras"] = f"failed ({type(e).__name__}: {e})"
                raw = save_raw(os.path.join(out, "gen_gs_raw.npz"), **from_trellis_gaussian(gs), **cam)
                info.update({"voxels": int(coords.shape[0]), "gaussians": len(raw["xyz"])})
            else:
                sim = None
                if RUNS[run].get("frame") == "model":
                    sim, info["model_cube"] = model_similarity(root, prep, args.seed, kind)
                info.update(run_3d(pipe, enc, RUNS[run]["mode"], crops, [crop_window(a[..., 3]) for a in rgba], views,
                                   frame, grids, args, out, sim))
            info.update({"ss": SS, "slat": SLAT, "seconds": time.time() - t0,
                         "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
            with open(os.path.join(out, "rvg.json"), "w") as f:
                json.dump(info, f, indent=1)
            print(f"[INFO] {run}: {len(views)} {kind} views -> {info['voxels']} voxels, {info['gaussians']} Gaussians"
                  + (f", yaw {info['yaw']}, view IoU {info['view_iou_mean']:.3f}" if "yaw" in info else "")
                  + f", {info['seconds']:.0f} s, peak {info['peak_gb']:.1f} GB -> {out}", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(run)
            print(f"[ERROR] {run} failed", flush=True)
            torch.cuda.empty_cache()
    if failed:
        sys.exit(f"[ERROR] failed runs: {' '.join(failed)}")
    print("[INFO] ReconViaGen OK:", " ".join(args.runs))


if __name__ == "__main__":
    main()
