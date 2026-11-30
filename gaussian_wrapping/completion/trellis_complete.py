"""Gaussian-native completion, generation step (TRELLIS env): TRELLIS-image-large with the observed part pinned.

    python gaussian_wrapping/completion/trellis_complete.py --prep <prep dir> --out <dir> \
        [--trellis <TRELLIS-image-large dir>] [--yaws 0 90 180 270] [--seed 0]

The object cube of completion_prepare.py is TRELLIS' cube up to a yaw about z (both z-up), so the sparse structure
is sampled directly in our frame:
  - conditions: DINOv2 features of every prep view (rgba_<i>.png, cropped as TRELLIS' preprocess_image), averaged
    over views at every step (TRELLIS' "multidiffusion" multi-image mode), CFG on the guidance interval;
  - pinned sparse structure: at every Euler step the predicted x0 is decoded to the 64^3 occupancy, known voxels are
    forced on and free / other voxels off, the result is re-encoded (ss_enc) into the 16^3 latent cells that hold
    a constraint, and the step continues from that x0 with the same noise; the final occupancy is projected too;
  - only the occupied components touching the known voxels are kept (floating generated parts are dropped);
  - yaw: one pinned run per --yaws, kept = the lowest violation (mean over steps of predicted voxels in free/other
    plus known voxels missed, per known voxel) before projection;
  - structured latent on those coords, decoded to Gaussians (32 per voxel, SH0).
Writes <out>/gen_gs.npz (world frame, activated: xyz, scale, rotation wxyz, opacity, f_dc; coords64, yaw) and
<out>/trellis.json (yaw scores, counts, seconds).
--no_empty (arm 2a-noempty, GLOSSARY.md section 8): the proven-empty-space rule is off: only 'other' voxels (other
labelled objects) are forced off and count as violation; free / outside voxels are left to TRELLIS. Known voxels are
still forced on. Writes gen_gs_noempty[_<cond>].npz / trellis_noempty[_<cond>].json.
--yaw_score strict (with --no_empty): the pinning still forces only 'other' off, but the yaw is chosen with the
default arm's score (predicted voxels in free | other | outside, plus known missed), since without it the noempty
score is nearly flat across yaws. With --no_empty or --yaw_score strict, trellis*.json also logs per yaw the score
parts (known missed, spill into free / outside / other, per known voxel, mean over steps).
"""
import argparse
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "TRELLIS"))
sys.path.insert(0, HERE)  # frame.py only: gaussian_wrapping/ (utils, scene, ...) stays off the path
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("ATTN_BACKEND", "flash_attn")
os.environ.setdefault("SPARSE_BACKEND", "spconv")

# TRELLIS' mesh representation imports FlexiCubes, which imports kaolin for an input check only; the Gaussian path
# never builds a mesh, so a stub keeps kaolin out of the env.
if "kaolin" not in sys.modules:
    _k = types.ModuleType("kaolin"); _u = types.ModuleType("kaolin.utils"); _t = types.ModuleType("kaolin.utils.testing")
    _t.check_tensor = lambda *a, **k: True
    _k.utils, _u.testing = _u, _t
    sys.modules.update({"kaolin": _k, "kaolin.utils": _u, "kaolin.utils.testing": _t})

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cond_views import CONDS, load_cond_rgba, suffix
from frame import ObjectFrame, load_grids, lookup, mat_to_quat, quat_mul, rot_z, voxel_centres

DEFAULT_TRELLIS = ("/leonardo_work/IscrC_EditGS/tmp_amazzucc/hf_cache/hub/models--microsoft--TRELLIS-image-large/"
                   "snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96")
SIGMA_MIN = 1e-5


def load_models(path):
    from trellis import models
    with open(os.path.join(path, "pipeline.json")) as f:
        cfg = json.load(f)["args"]
    names = {"ss_flow": cfg["models"]["sparse_structure_flow_model"], "ss_dec": cfg["models"]["sparse_structure_decoder"],
             "ss_enc": "ckpts/ss_enc_conv3d_16l8_fp16", "slat_flow": cfg["models"]["slat_flow_model"],
             "slat_dec_gs": cfg["models"]["slat_decoder_gs"]}
    m = {k: models.from_pretrained(os.path.join(path, v)).cuda().eval() for k, v in names.items()}
    hub = torch.hub.get_dir()
    dino = torch.hub.load(os.path.join(hub, "facebookresearch_dinov2_main"), cfg["image_cond_model"], source="local",
                          pretrained=True).cuda().eval()
    return m, dino, cfg


def crop_518(rgba):
    """TRELLIS preprocess_image on an RGBA array with alpha: bbox x 1.2 square crop, 518 px, premultiplied."""
    img = Image.fromarray(rgba)
    alpha = rgba[..., 3]
    ys, xs = np.nonzero(alpha > 0.8 * 255)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    size = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.2)
    img = img.crop((cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2)).resize((518, 518), Image.LANCZOS)
    a = np.asarray(img).astype(np.float32) / 255
    return a[..., :3] * a[..., 3:4]


@torch.no_grad()
def encode_views(dino, images):
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().cuda()
    x = (x - torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]) / \
        torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    feats = dino(x, is_training=True)["x_prenorm"]
    return F.layer_norm(feats, feats.shape[-1:])


def t_pairs(steps, rescale_t):
    t = np.linspace(1, 0, steps + 1)
    t = rescale_t * t / (1 + (rescale_t - 1) * t)
    return list(zip(t[:-1], t[1:]))


def guided_v(model, x, t, cond, neg, cfg, interval, batch_views):
    """Mean over views of the conditional velocity, CFG inside the interval."""
    tt = torch.full((1,), 1000.0 * t, device="cuda")
    if batch_views:
        n = cond.shape[0]
        v = model(x.expand(n, *x.shape[1:]), tt.expand(n), cond).mean(0, keepdim=True)
    else:
        v = sum(model(x, tt, cond[i:i + 1]) for i in range(cond.shape[0])) / cond.shape[0]
    if interval[0] <= t <= interval[1]:
        v = (1 + cfg) * v - cfg * model(x, tt, neg)
    return v


def split(x_t, t, v):
    a = SIGMA_MIN + (1 - SIGMA_MIN) * t
    x0 = (1 - SIGMA_MIN) * x_t - a * v
    eps = (1 - t) * v + x_t
    return x0, eps


def join(x0, eps, t):
    return (1 - t) * x0 + (SIGMA_MIN + (1 - SIGMA_MIN) * t) * eps


def violation(occ, known, forbid, n_known):
    """predicted voxels in forbid + known voxels missed, per known voxel (bool torch or numpy grids)."""
    return float(((occ & forbid).sum() + (known & ~occ).sum()) / n_known)


def forbid_grid(grids, no_empty=False):
    """our-grid voxels TRELLIS must leave empty: free | other | outside (proven empty or another object); with
    no_empty only other (the proven-empty rule off, other labelled objects stay forbidden)."""
    if no_empty:
        return grids["other"].copy()
    return grids["free"] | grids["other"] | grids["outside"]


@torch.no_grad()
def pinned_ss(m, cond, neg, params, known, forbid, seed, score_forbid=None, parts=None):
    """known, forbid: (64,64,64) bool cuda. -> final occupancy (bool 64^3), violation score. score_forbid: the set
    the score counts (default: forbid, the set that is forced off). parts: {"grids": {name: grid}} -> filled with
    parts["mean"] = mean over steps of |occ & grid| / n_known per name, and known_missed."""
    flow, dec, enc = m["ss_flow"], m["ss_dec"], m["ss_enc"]
    reso = flow.resolution
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(1, flow.in_channels, reso, reso, reso, device="cuda", generator=g)
    cell = F.max_pool3d((known | forbid)[None, None].float(), 64 // reso)  # 16^3 latent cells with a constraint
    n_known = max(int(known.sum()), 1)
    scores = []
    for t, t_prev in t_pairs(params["steps"], params["rescale_t"]):
        v = guided_v(flow, x, t, cond, neg, params["cfg_strength"], params["cfg_interval"], True)
        x0, eps = split(x, t, v)
        occ = dec(x0)[0, 0] > 0
        scores.append(violation(occ, known, forbid if score_forbid is None else score_forbid, n_known))
        if parts is not None:
            sums = parts.setdefault("sums", {})
            for name, gr in parts["grids"].items():
                sums[name] = sums.get(name, 0.0) + float((occ & gr).sum()) / n_known
            sums["known_missed"] = sums.get("known_missed", 0.0) + float((known & ~occ).sum()) / n_known
        target = (occ | known) & ~forbid
        z = enc(target[None, None].float(), sample_posterior=False)
        x0 = cell * z + (1 - cell) * x0
        x = join(x0, eps, t_prev)
    occ = ((dec(x)[0, 0] > 0) | known) & ~forbid
    if parts is not None:
        parts["mean"] = {k: v / len(scores) for k, v in parts.pop("sums", {}).items()}
    return occ, float(np.mean(scores))


def attached(occ, known):
    """occupied voxels in 26-connected components that touch the known voxels (floating generated parts dropped)."""
    from scipy.ndimage import binary_dilation, label
    occ_np, known_np = occ.cpu().numpy(), known.cpu().numpy()
    comp, _ = label(occ_np, structure=np.ones((3, 3, 3), bool))
    keep = np.unique(comp[binary_dilation(known_np, np.ones((3, 3, 3), bool)) & occ_np])
    out = np.isin(comp, keep[keep > 0]) | known_np
    return torch.from_numpy(out).to(occ.device), int(occ_np.sum() - (out & occ_np).sum())


@torch.no_grad()
def sample_slat(m, cond, neg, params, coords, seed, slat_norm):
    import trellis.modules.sparse as sp
    flow = m["slat_flow"]
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = sp.SparseTensor(feats=torch.randn(coords.shape[0], flow.in_channels, device="cuda", generator=g), coords=coords)
    for t, t_prev in t_pairs(params["steps"], params["rescale_t"]):
        v = guided_v(flow, x, t, cond, neg, params["cfg_strength"], params["cfg_interval"], False)
        x = x - (t - t_prev) * v
    std = torch.tensor(slat_norm["std"], device="cuda")[None]
    mean = torch.tensor(slat_norm["mean"], device="cuda")[None]
    return x * std + mean


def grids_64(grids, yaw, res=64, device="cuda", no_empty=False):
    """our grids -> TRELLIS 64^3 at yaw (q = Rz(yaw) p): known = any of 8 sub-samples, forbid (forbid_grid) = the
    centre."""
    q = voxel_centres(res)
    Rt = rot_z(yaw).T
    p = q @ Rt.T
    known = np.zeros(len(q), bool)
    h = 0.25 / res
    for dx in (-h, h):
        for dy in (-h, h):
            for dz in (-h, h):
                known |= lookup(grids["known"], (q + [dx, dy, dz]) @ Rt.T)
    forbid = lookup(forbid_grid(grids, no_empty), p)
    shape = (res,) * 3
    known, forbid = known.reshape(shape), forbid.reshape(shape) & ~known.reshape(shape)
    return torch.from_numpy(known).to(device), torch.from_numpy(forbid).to(device)


def spill_grids_64(grids, yaw, known, res=64, device="cuda"):
    """free / outside / other of our grids on TRELLIS 64^3 at yaw (centre lookup, known voxels excluded), for the
    per-yaw score parts."""
    p = voxel_centres(res) @ rot_z(yaw)
    kn = known.cpu().numpy() if torch.is_tensor(known) else np.asarray(known)
    return {f"spill_{n}": torch.from_numpy(lookup(grids[n], p).reshape((res,) * 3) & ~kn).to(device)
            for n in ("free", "outside", "other")}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trellis", default=os.environ.get("TRELLIS_WEIGHTS", DEFAULT_TRELLIS))
    ap.add_argument("--yaws", type=float, nargs="+", default=[0, 90, 180, 270])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ss_steps", type=int, default=25)
    ap.add_argument("--slat_steps", type=int, default=25)
    ap.add_argument("--max_views", type=int, default=8)
    ap.add_argument("--cond", default="gw", choices=CONDS,
                    help="input views (completion/cond_views.py); baselines write gen_gs[_free]_<cond>.npz")
    ap.add_argument("--free", action="store_true",
                    help="views only: no pinning (no 3D input), no detached-part filter; the yaw is the one whose "
                         "occupancy best overlaps the known voxels (IoU); writes gen_gs_free.npz / trellis_free.json")
    ap.add_argument("--no_empty", action="store_true",
                    help="arm 2a-noempty: pinned, but only 'other' voxels are forced off and count as violation "
                         "(free / outside left to TRELLIS; see --yaw_score); writes gen_gs_noempty.npz / "
                         "trellis_noempty.json")
    ap.add_argument("--yaw_score", choices=["default", "strict"], default="default",
                    help="yaw choice: default = the violation of the forced-off set | strict = with --no_empty, still "
                         "count free / outside spill (the default arm's score) while only 'other' is forced off")
    args = ap.parse_args()
    if args.free and args.no_empty:
        ap.error("--no_empty changes the pinning; --free has none")
    if args.free and args.yaw_score != "default":
        ap.error("--yaw_score scores the pinned runs; --free picks its yaw by IoU")
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
    grids = load_grids(os.path.join(args.prep, "grids.npz"))
    with open(os.path.join(args.prep, "views", "cams.json")) as f:
        views = json.load(f)[: args.max_views]
    tag = ("_free" if args.free else "") + ("_noempty" if args.no_empty else "") + suffix(args.cond)
    images = [crop_518(load_cond_rgba(args.prep, v["name"], args.cond)) for v in views]
    for v, im in zip(views, images):
        Image.fromarray((im * 255).astype(np.uint8)).save(os.path.join(args.out, f"cond{suffix(args.cond)}_{v['name']}.png"))

    m, dino, cfg = load_models(args.trellis)
    cond = encode_views(dino, images)
    neg = torch.zeros_like(cond[:1])
    ss_params = {**cfg["sparse_structure_sampler"]["params"], "steps": args.ss_steps}
    slat_params = {**cfg["slat_sampler"]["params"], "steps": args.slat_steps}

    runs, parts = {}, {}
    breakdown = args.no_empty or args.yaw_score != "default"
    if args.free:  # one unpinned sample; "violation" = 1 - IoU with the known voxels at each yaw
        z = torch.zeros((64,) * 3, dtype=torch.bool, device="cuda")
        occ0, _ = pinned_ss(m, cond, neg, ss_params, z, z, args.seed)
    for yaw in args.yaws:
        known, forbid = grids_64(grids, yaw, no_empty=args.no_empty)
        if args.free:
            occ = occ0
            score = 1 - float((occ & known).sum() / (occ | known).sum().clamp_min(1))
        else:
            score_forbid = grids_64(grids, yaw, no_empty=False)[1] if args.yaw_score == "strict" else None
            plog = {"grids": spill_grids_64(grids, yaw, known)} if breakdown else None
            occ, score = pinned_ss(m, cond, neg, ss_params, known, forbid, args.seed, score_forbid, plog)
            if plog is not None:
                parts[yaw] = plog["mean"]
        runs[yaw] = (occ, score, int(known.sum()), int(forbid.sum()))
        print(f"[SS] yaw {yaw:5.1f}: violation {score:.4f}, {int(occ.sum())} voxels "
              f"({int(known.sum())} known, {int(forbid.sum())} forbidden)"
              + (f" parts {parts[yaw]}" if yaw in parts else ""), flush=True)
    yaw = min(runs, key=lambda y: runs[y][1])
    if args.free:
        occ, n_float = runs[yaw][0], 0
    else:
        occ, n_float = attached(runs[yaw][0], grids_64(grids, yaw, no_empty=args.no_empty)[0])
        print(f"[SS] yaw {yaw}: {n_float} voxels in components detached from the observed part dropped", flush=True)
    coords = torch.cat([torch.zeros_like(occ.nonzero()[:, :1]), occ.nonzero()], 1).int()
    slat = sample_slat(m, cond, neg, slat_params, coords, args.seed, cfg["slat_normalization"])
    with torch.no_grad():
        gs = m["slat_dec_gs"](slat)[0]

    # TRELLIS cube q -> object cube p = Rz(yaw)^T q -> world
    Rq2w = frame.R @ rot_z(yaw).T
    q = gs.get_xyz.detach().double().cpu().numpy()
    xyz = frame.centre + frame.scale * q @ Rq2w.T
    rot = quat_mul(mat_to_quat(Rq2w), gs.get_rotation.detach().double().cpu().numpy())
    np.savez_compressed(
        os.path.join(args.out, f"gen_gs{tag}.npz"), xyz=xyz.astype(np.float32),
        scale=(frame.scale * gs.get_scaling.detach().double().cpu().numpy()).astype(np.float32),
        rotation=rot.astype(np.float32), opacity=gs.get_opacity.detach().float().cpu().numpy().reshape(-1),
        f_dc=gs._features_dc.detach().float().cpu().numpy().reshape(-1, 3), coords64=coords[:, 1:].cpu().numpy(),
        yaw=np.float64(yaw))
    info = {"yaw": yaw, "detached_voxels_dropped": n_float, "runs": {str(y): {"violation": r[1], "voxels": int(r[0].sum()), "known": r[2], "forbidden": r[3]}
                                 for y, r in runs.items()},
            "voxels": int(coords.shape[0]), "gaussians": int(xyz.shape[0]), "views": [v["name"] for v in views], "cond": args.cond,
            "seconds": time.time() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    if args.no_empty:
        info["forbid"] = "other"
    if breakdown:
        info["yaw_score"] = args.yaw_score
        for y, pr in parts.items():
            info["runs"][str(y)]["score_parts"] = pr
    with open(os.path.join(args.out, f"trellis{tag}.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[INFO] yaw {yaw}: {coords.shape[0]} voxels -> {xyz.shape[0]} Gaussians, {info['seconds']:.0f} s, "
          f"peak {info['peak_gb']:.1f} GB -> {args.out}")


if __name__ == "__main__":
    main()
