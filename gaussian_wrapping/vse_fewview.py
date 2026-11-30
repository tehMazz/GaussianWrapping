"""FV study driver (docs/vse/fewview_plan.md sections 2-3): fine-tune the converged kitchen model G0 on the 8-camera
frontal arc V_train with GT targets under one --fv_arm, and leave every other view untouched.

    python gaussian_wrapping/vse_fewview.py -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \
        --fv_arm fv0
    (GPU; slurm/vse_fewview.sh runs one or more arms + fv_eval.py in a debug job)

The split (V_train = --fv_train_n contiguous training cameras centred on the training camera nearest the S3 key K0
by angle, V_near = --fv_near_n adjacent on each side, V_unseen = the rest + the test cameras, binned near/mid/far)
is deterministic and shared by every arm: <fv_out>/split.json (an arm refuses to run on a differing split).
Blend masses of G0 (vis channel 4 = sum alpha*T per Gaussian; c_v = channel 4 / footprint pixels in [0, 1], cmax =
max over views) are accumulated once over V_train and once over all training cameras -> <run>/masses.pt; they feed
the FV2 gate (cmax_train >= --fv_gate_tau), the FV4 oracle freeze (cmax over the non-arc TRAINING cameras >=
--fv_freeze_tau; test cameras deliberately excluded) and the FV6 importance I_i = normalised (w_all - w_train).

Forced for every arm (recorded in args/fv.json): lambda_mv = lambda_keep = vis_gate = 0, densify_every = 10^6
(no densify, no regular prune), final_prune=False, priors=False, p_key=0 - the row count is constant across the fit
(asserted), so fv_before.pt / fv_after.pt (param_snapshot) support the per-row drift table of fv_eval.py.

Progress replay (user requirement): the fit's diag hook renders the --fv_views grid (K0 + the middle V_train camera
+ held-out cameras spread by angle, the vse_video.fit_video_grid format) every --fv_progress_every iterations, plus
one frame of the start state -> <run>/video/fit_fv_<n>views.mp4 (s1.TRACE_EVERY is lowered for the fit and restored;
this is the same live-replay mechanism vse_video.py uses - there are no on-disk progress snapshots).

Each arm's flag bundle (FV_ARMS) fills in only the flags NOT given on the command line: an explicit flag wins, so a
sweep like --fv_gate_tau 0.05 on arm fv2 really runs 0.05 (give each sweep value its own --fv_tag so the runs do
not share a dir). The FORCED flags cannot be overridden (the drift table needs a constant row count): passing one
with a different value is an error.

Outputs (<run> = <fv_out>/<arm>[_<fv_tag>]): split.json (+ the shared copy), masses.pt, gate.pt / frozen.pt / importance.pt
(arm-specific), fv_before.pt, fv_after.pt, state.pt, fit_stats.json, progress.json, args/fv.json,
video/fit_fv_<n>views.mp4 (+ stills). Metrics / grids: gaussian_wrapping/fv_eval.py.
"""
import json
import os
import random
import sys
import time
from argparse import Namespace

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
import torch

import vse_s1 as s1
import vse_s2 as s2
import vse_video as vv
from beags import vse_geom as vg
from beags.vse_anchor import AnchorState  # noqa: F401  (tests / fv_eval import it from here)
from beags.vse_masks import psnr_on
from vse_streak_eval import view_angles

# arm -> flag bundle (applied onto args before anything reads them); every arm = FV0 + exactly one change
FV_ARMS = {
    "fv0":        {},
    "fv1_dc":     {"fv_sh": "dc_render"},
    "fv1_frozen": {"fv_sh": "freeze_rest"},
    "fv2":        {"fv_gate_tau": 1.0, "fv_gate_signal": "w"},
    "fv7":        {"fv_step_scale": 1.0},
    "fv3":        {"trust_xyz_voxels": 0.5, "trust_scale_ratio": 1.5, "trust_opa_delta": 1.0},
    "fv4":        {"fv_freeze_tau": 0.01},
    "fv5":        {"fv_replay_w": 0.2},
    "fv6":        {"fv_anchor_lambda": 1.0},
}
# forced for EVERY arm (recorded in args/fv.json next to the bundle)
FORCED = {"lambda_mv": 0.0, "lambda_keep": 0.0, "vis_gate": 0.0, "densify_every": 10 ** 6}
BIN_EDGES = [25.0, 45.0, 133.0]    # V_unseen (+ V_near) bins: near < 25, mid [25, 45), far >= 45 (S3's far band)


def log(msg):
    print(f"[vse_fewview] {msg}", flush=True)


def add_args(parser):
    s1.add_args(parser)        # every fit / loss / key flag incl. the FV fit flags, --key_path/--key_index, --seed
    parser.add_argument("--fv_arm", choices=list(FV_ARMS), required=True,
                        help="the FV study arm (GLOSSARY.md section 9); every arm = fv0 + one change")
    parser.add_argument("--fv_out", default="output/editing/fv/mip360_kitchen",
                        help="study root; this arm runs in <fv_out>/<fv_arm>[_<fv_tag>], the split is shared at "
                             "<fv_out>/split.json")
    parser.add_argument("--fv_tag", default="",
                        help="run-dir suffix <fv_arm>_<tag>; give each value of a flag sweep its own tag so the "
                             "runs do not overwrite / skip each other")
    parser.add_argument("--fv_iters", type=int, default=3000)
    parser.add_argument("--fv_train_n", type=int, default=8, help="V_train: contiguous training cameras")
    parser.add_argument("--fv_near_n", type=int, default=4, help="V_near: adjacent training cameras per side")
    parser.add_argument("--fv_sh", choices=["free", "freeze_rest", "dc_render"], default="free",
                        help="FV1: freeze_rest = the f_rest group is never stepped (values and moments untouched); "
                             "dc_render = freeze_rest AND active_sh_degree 0 for the fit (restored after)")
    parser.add_argument("--fv_freeze_tau", type=float, default=0.0,
                        help="FV4 oracle: lock rows with cmax >= this over the non-arc training cameras; 0 = off")
    # --fv_step_scale, --fv_gate_signal and --fv_lr_warmup moved to vse_s1.add_args 2026-11-28 (shared with
    # vse_s3 --g2_fv); they still arrive here through the s1.add_args call above
    parser.add_argument("--fv_replay_w", type=float, default=0.0,
                        help="FV5: photometric weight of the G0 replay targets; 0 = off")
    parser.add_argument("--fv_replay_p", type=float, default=0.25, help="FV5: replay share of the non-key draws")
    parser.add_argument("--fv_replay_select", choices=["stride", "overlap"], default="stride",
                        help="overlap: top --fv_replay_k non-arc cameras by gate-row blend mass form a 'ring' "
                             "group taking half the replay share (targets the sibling capture pass; needs the gate)")
    parser.add_argument("--fv_replay_k", type=int, default=32, help="ring size for --fv_replay_select overlap")
    parser.add_argument("--fv_replay_stride", type=int, default=4,
                        help="FV5: every n-th non-arc training camera gets a G0 replay target")
    parser.add_argument("--fv_progress_every", type=int, default=150,
                        help="replay video: one frame every this many iterations (~20 frames over 3000)")
    parser.add_argument("--fv_views", type=int, default=10, help="replay video: views in the grid")
    parser.add_argument("--fv_fps", type=int, default=8)
    parser.add_argument("--fv_time_limit", type=float, default=0.0,
                        help="seconds for fit(); 0 = none (slurm/vse_fewview.sh passes the job's budget)")


# ====================================================================== context
def _gt_image(src, cam):
    """GT of the Scene camera `src` at `cam`'s size (vg.scaled_camera starts every copy with a zero image, so the
    GT is copied over here; resized when --teacher_scale != 1)."""
    gt = src.original_image.detach().float().cpu().clamp(0, 1)
    size = (int(cam.image_height), int(cam.image_width))
    if tuple(gt.shape[-2:]) != size:
        gt = torch.nn.functional.interpolate(gt[None], size=size, mode="bilinear", align_corners=False,
                                             antialias=True)[0].clamp(0, 1)
    return gt


def make_fv_ctx(dataset, pipe, opt, args):
    """vse_s2.make_ctx without the teacher (G0 + cameras only), completed for s1.fit / s1.fresh_model: no teacher,
    no arcs, opt_ft lrs, filter_cams, base_front (all False: priors stay off) and base_prune (the standard rule on
    G0, as vse_s1.base_flags without the teacher). ctx.train / ctx.test carry the GT in original_image."""
    ctx = s2.make_ctx(dataset, pipe, opt, args, teacher=False)
    dev = ctx.g0._xyz.device
    ctx.teacher = None
    ctx.arcs = {}
    ctx.opt_ft = Namespace(**vars(ctx.opt))
    ctx.opt_ft.feature_dc_lr = args.ft_dc_lr
    ctx.opt_ft.feature_rest_lr = args.ft_dc_lr / 20.0
    ctx.filter_cams = list(ctx.train_full)
    n = ctx.g0._xyz.shape[0]
    ctx.base_front = torch.zeros(n, dtype=torch.bool, device=dev)       # only read under priors=True
    ctx.base_prune = (ctx.g0.get_opacity[:, 0] < 0.05) | (ctx.g0.get_scaling.max(1).values > 0.1 * ctx.extent)
    for cam, src in zip(ctx.train, ctx.train_full):
        cam.original_image = _gt_image(src, cam)
    test_full = list(ctx.scene.getTestCameras())
    ctx.test = [vg.scaled_camera(c, args.teacher_scale, name=f"test/{c.image_name}") for c in test_full]
    for cam, src in zip(ctx.test, test_full):
        cam.original_image = _gt_image(src, cam)
    return ctx


# ====================================================================== split
def split_indices(angles, c, n_train=8, n_near=4):
    """Pure (numpy, CPU-testable). angles: (T,) float angle of each training camera to K0 in list order; c: centre
    index (argmin angles). Window lo = clip(c - n_train//2, 0, T - n_train); train = [lo, lo + n_train); near = the
    n_near indices immediately below lo and the n_near immediately above the window, clipped to [0, T) and excluding
    train; unseen = the rest. Returns (train_idx, near_idx, unseen_idx) as sorted python int lists; deterministic."""
    T = len(angles)
    n_train = min(int(n_train), T)
    lo = int(np.clip(int(c) - n_train // 2, 0, T - n_train))
    train = list(range(lo, lo + n_train))
    near = list(range(lo - int(n_near), lo)) + list(range(lo + n_train, lo + n_train + int(n_near)))
    near = sorted(set(i for i in near if 0 <= i < T) - set(train))
    unseen = sorted(set(range(T)) - set(train) - set(near))
    return train, near, unseen


def _angle_fn(ctx):
    """camera -> angle (deg) to K0: vse_streak_eval.view_angles about the pivot at r_med along K0's forward
    (no teacher here, so no pivot_depth - the spread_views fallback)."""
    kv = vg.View.from_camera(ctx.key)
    pivot = (kv.centre + float(ctx.r_med) * kv.forward).numpy()

    def ang(cam):
        v = vg.View.from_camera(cam)
        return float(view_angles(v.forward.numpy()[None], v.centre.numpy()[None], kv.forward.numpy(),
                                 kv.centre.numpy(), pivot)[2][0])
    return ang


def build_split(ctx, args, run):
    """The deterministic view split -> dict, written to <run>/split.json AND <fv_out>/split.json (one shared copy;
    a differing existing shared copy is refused with RuntimeError - all arms must share the split)."""
    a = args
    ang = _angle_fn(ctx)
    names = [c.image_name for c in ctx.train]
    angles = np.array([ang(c) for c in ctx.train], dtype=float)
    c = int(np.argmin(angles))
    tr, nr, un = split_indices(angles, c, n_train=a.fv_train_n, n_near=a.fv_near_n)
    angles_deg = {names[i]: round(float(angles[i]), 3) for i in range(len(names))}
    angles_deg.update({cam.image_name: round(ang(cam), 3) for cam in ctx.test})

    def bin_of(x):
        return "near" if x < BIN_EDGES[0] else ("mid" if x < BIN_EDGES[1] else "far")
    binned = [names[i] for i in nr + un] + [cam.image_name for cam in ctx.test]
    split = {"key": {"path": a.key_path, "index": int(a.key_index)}, "centre_index": c,
             "pivot_depth": float(ctx.r_med),
             "train": [names[i] for i in tr], "near": [names[i] for i in nr],
             "unseen_train": [names[i] for i in un], "test": [cam.image_name for cam in ctx.test],
             "angles_deg": angles_deg, "bins": {nm: bin_of(angles_deg[nm]) for nm in binned},
             "bin_edges_deg": list(BIN_EDGES)}
    split = json.loads(json.dumps(split))         # one JSON round trip: the shared-copy comparison sees equal floats
    shared = os.path.join(a.fv_out, "split.json")
    if os.path.exists(shared):
        old = json.load(open(shared))
        if old != split:
            raise RuntimeError(f"{shared} differs from this run's split (all arms must share one split; delete the "
                               f"shared copy on purpose to rebuild it)")
    else:
        os.makedirs(a.fv_out, exist_ok=True)
        with open(shared, "w") as f:
            json.dump(split, f, indent=1)
    run_copy = run("split.json")
    os.makedirs(os.path.dirname(run_copy), exist_ok=True)
    with open(run_copy, "w") as f:
        json.dump(split, f, indent=1)
    log(f"split: centre {c} ({names[c]}, {angles_deg[names[c]]:.1f} deg), {len(tr)} train, {len(nr)} near, "
        f"{len(un)} unseen training cameras, {len(ctx.test)} test")
    return split


# ====================================================================== masses / importance
@torch.no_grad()
def accumulate_masses(ctx, cams):
    """(w, cmax) of G0 over cams: thin wrapper of the shared vg.accumulate_blend_masses (one implementation for
    the FV study and vse_s3 --g2_fv)."""
    return vg.accumulate_blend_masses(ctx.g0, cams, ctx.pipe)


def non_arc_cams(train_cams, split):
    """The training cameras outside V_train, in list order (the FV4 oracle cameras and the FV5 replay pool)."""
    arc = set(split["train"])
    return [c for c in train_cams if c.image_name not in arc]


def freeze_from_masses(cmax_rest, tau):
    """FV4 oracle freeze threshold (pure, CPU-testable): rows with contribution cmax >= tau."""
    return cmax_rest.float() >= float(tau)


@torch.no_grad()
def fv4_frozen(ctx, cams, tau):
    """FV4 oracle freeze mask: cmax (accumulate_masses) over the NON-ARC TRAINING cameras >= tau (test cameras
    deliberately excluded; main passes exactly non_arc_cams(ctx.train, split)). Returns (mask, cmax)."""
    _, cmax_rest = accumulate_masses(ctx, cams)
    return freeze_from_masses(cmax_rest, tau), cmax_rest


def importance_from_masses(w_all, w_train):
    """FV6 importance I_i in [0, 1]: unseen-support proxy (w_all - w_train).clamp_min(0), normalised by the
    0.95-quantile of its positive values (I.max() fallback when fewer than 100 positives; all-zero -> zeros),
    clamped to [0, 1]. Invariant under scaling both inputs."""
    I = (w_all.float() - w_train.float()).clamp_min(0)
    pos = I[I > 0]
    if pos.numel() == 0:
        return torch.zeros_like(I)
    q = float(torch.quantile(pos, 0.95)) if pos.numel() >= 100 else float(I.max())
    if q <= 0:
        return torch.zeros_like(I)
    return (I / q).clamp(0, 1)


# ====================================================================== targets
def gt_targets(cams):
    """V_train targets from the GT images (make_fv_ctx put them in original_image; NOT overwritten here, unlike
    s1.make_targets)."""
    return [{"cam": cam, "rgb": cam.original_image.half().cpu(), "name": cam.image_name,
             "kind": "train", "group": "arc"} for cam in cams]


@torch.no_grad()
def replay_targets(ctx, cams, w):
    """FV5: G0 renders as low-weight targets on fresh camera copies (so make_targets never clobbers the GT on the
    shared ctx.train cameras); each target gets weight w and group "replay"."""
    copies = [vg.scaled_camera(c, 1.0, name="replay/" + c.image_name) for c in cams]
    targets = s1.make_targets(ctx, ctx.g0, copies, "replay")
    for t in targets:
        t["weight"] = float(w)
        t["group"] = "replay"
    return targets


# ====================================================================== progress replay
def fv_views(ctx, split, n=10):
    """The replay-video views: K0 first, then the middle V_train camera, then n-2 cameras picked from V_near +
    V_unseen-train by even spread over angle (np.linspace over the angle-sorted list, np.unique on the rounded
    indices - the spread_views picking rule). -> [(title, cam, angle_deg)] sorted by angle."""
    by_name = {c.image_name: c for c in ctx.train}
    ad = split["angles_deg"]
    out = [("key K0", ctx.key, 0.0)]
    mid = split["train"][len(split["train"]) // 2]
    out.append((f"V_train {mid}", by_name[mid], float(ad[mid])))
    held = sorted(split["near"] + split["unseen_train"], key=lambda nm: ad[nm])
    k = max(0, int(n) - len(out))
    if k and held:
        idx = np.unique(np.linspace(0, len(held) - 1, k).round().astype(int))
        out += [(f"held-out {held[i]}", by_name[held[i]], float(ad[held[i]])) for i in idx]
    return sorted(out, key=lambda x: x[2])


def make_progress_hook(ctx, run, views, n_iters, every, fps):
    """-> (diag, close). diag is fit()'s diag callable: it carries wants_it = True, so fit() passes the TRUE
    iteration (exact frame labels even on a --fv_time_limit stop); main's one manual call before the fit passes
    nothing and is labeled iteration 0 (the G0 start state). Renders the views as the render-only grid of
    vse_video.fit_video_grid into Writer(<run>/video, fit_fv_<n>views) and returns {"psnr_train_mid": PSNR of the
    middle V_train camera vs its GT, "psnr_far_vs_g0": PSNR of the farthest view vs a cached G0 render, at the SH
    degree the fit renders with (degree 0 under fv_sh=dc_render, so the trace measures drift, not the missing
    view-dependent colour)} so fit() keeps them in stats["trace"]. close() writes the mp4 + stills."""
    a = ctx.args
    titles = [f"{t} ({d:.0f} deg)" for t, _, d in views]
    mid_i = next(i for i, v in enumerate(views) if v[0].startswith("V_train"))
    far_i = int(np.argmax([d for _, _, d in views]))
    mid_gt = views[mid_i][1].original_image.float().cpu()
    sh0 = int(ctx.g0.active_sh_degree)
    if getattr(a, "fv_sh", "free") == "dc_render":
        ctx.g0.active_sh_degree = 0              # the fit renders at degree 0: compare like with like
    try:
        with torch.no_grad():
            far_g0 = s2.render_np(views[far_i][1], ctx.g0, ctx.pipe)[0].float().cpu()
    finally:
        ctx.g0.active_sh_degree = sh0
    w = vv.Writer(run.mk("video"), f"fit_fv_{len(views)}views")
    state = {"calls": 0}

    @torch.no_grad()
    def diag(g, it=None):
        c = state["calls"]
        if it is None:                           # only main's manual pre-fit call; fit() passes the iteration
            it = 0 if c == 0 else (1 if c == 1 else (c - 1) * every)
        state["calls"] += 1
        tiles, renders = [], {}
        for i, (_, cam, _) in enumerate(views):
            r = s2.render_np(cam, g, ctx.pipe)[0]
            if i in (mid_i, far_i):
                renders[i] = r.float().cpu()
            tiles.append(vv.fit_w(vv.to_pil(r), 320))
        res = {"psnr_train_mid": psnr_on(renders[mid_i], mid_gt),
               "psnr_far_vs_g0": psnr_on(renders[far_i], far_g0)}
        rows, ct = vv.grid_rows(tiles, titles)
        w.add(vv.compose(rows, ct, f"FV {a.fv_arm} fit: iteration {min(it, n_iters)}/{n_iters}, rows "
                                   f"{g._xyz.shape[0]}, V_train PSNR {res['psnr_train_mid']:.2f} dB; "
                                   f"{len(views)} views sorted by angle to K0"))
        return res

    def close():
        w.close(fps)
    diag.wants_it = True                         # fit() then calls diag(g, iteration): exact labels on early stops
    return diag, close


# ====================================================================== snapshots
@torch.no_grad()
def param_snapshot(g):
    """Raw per-row parameters for the fv_eval drift table and attribution reverts, all float32 on cpu (fp16 would
    quantise the attribution's reverted rows by ~1 ulp and contaminate recovery_db at the 0.01-0.1 dB scale the
    acceptance bar operates on)."""
    return {"xyz": g._xyz.detach().float().cpu(), "scaling": g._scaling.detach().float().cpu(),
            "opacity": g._opacity.detach().float().cpu(), "f_dc": g._features_dc.detach().float().cpu(),
            "f_rest": g._features_rest.detach().float().cpu(), "rotation": g._rotation.detach().float().cpu()}


# ====================================================================== main
def main():
    from beags.common import parse_args
    dataset, pipe, opt, args = parse_args("FV few-view fit", add_args)
    arm = args.fv_arm
    cli = {a.split("=", 1)[0][2:] for a in sys.argv[1:] if a.startswith("--")}
    overrides = {}
    for k, v in FV_ARMS[arm].items():
        if k in cli:                       # an explicit command-line flag wins over the bundle (tau / box sweeps)
            overrides[k] = getattr(args, k)
            log(f"arm {arm}: --{k} {getattr(args, k)} from the command line overrides the bundle value {v} "
                f"(give each sweep value its own --fv_tag: the run dir and the state.pt skip are per tag)")
        else:
            setattr(args, k, v)
    bad = {k: getattr(args, k) for k in FORCED if k in cli and getattr(args, k) != FORCED[k]}
    if bad:
        raise SystemExit(f"[vse_fewview] {sorted(bad)} are forced to {FORCED} for every arm (constant row count "
                         f"for the drift table); do not pass them")
    for k, v in FORCED.items():
        setattr(args, k, v)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()
    run = s2.Run(os.path.join(args.fv_out, arm + (f"_{args.fv_tag}" if args.fv_tag else "")))
    run.mk()
    log(f"arm {arm} (bundle {FV_ARMS[arm]}, cli overrides {overrides}, forced {FORCED}) -> {run.root}")
    ctx = make_fv_ctx(dataset, pipe, opt, args)
    split = build_split(ctx, args, run)
    by_name = {c.image_name: c for c in ctx.train}
    v_train = [by_name[nm] for nm in split["train"]]
    non_arc = non_arc_cams(ctx.train, split)

    # blend masses of G0 (gate / freeze / importance signals + the fv_eval drift buckets)
    t = time.time()
    w_train, cmax_train = accumulate_masses(ctx, v_train)
    w_all, cmax_all = accumulate_masses(ctx, ctx.train)
    torch.save({"w_train": w_train.cpu(), "cmax_train": cmax_train.cpu(), "w_all": w_all.cpu(),
                "cmax_all": cmax_all.cpu(), "n": int(w_all.shape[0])}, run("masses.pt"))
    log(f"masses.pt: {len(v_train)} + {len(ctx.train)} G0 render passes, {time.time() - t:.1f} s")

    g, anc = s1.fresh_model(ctx, extras=True)

    # mechanism wiring, flag-driven (not arm-name-driven) so EXTRA can combine mechanisms across arms into FV-best,
    # e.g. ARM=fv2 EXTRA="--trust_xyz_voxels 0.5 ... --fv_anchor_lambda 1.0" TAG=best (fv0 / fv3 / fv5 / fv1_*
    # need no wiring beyond the flag bundle; each block still writes its arm-specific file)
    if args.fv_gate_tau > 0:
        gate_sig = w_train if args.fv_gate_signal == "w" else cmax_train
        mask = gate_sig >= args.fv_gate_tau
        anc.set_fv_train(mask)
        torch.save({"mask": mask.cpu(), "tau": float(args.fv_gate_tau), "signal": args.fv_gate_signal,
                    "cmax_train": cmax_train.cpu(), "n_gated_out": int((~mask).sum())}, run("gate.pt"))
        log(f"fv2 gate {args.fv_gate_signal} >= {args.fv_gate_tau}: {int(mask.sum())} trainable rows, "
            f"{int((~mask).sum())} gated out")
    if args.fv_step_scale > 0:
        s = (w_train / args.fv_step_scale).clamp(0.0, 1.0)
        anc.set_fv_step_scale(s)
        torch.save({"s": s.cpu(), "full_step_px": float(args.fv_step_scale)}, run("stepscale.pt"))
        log(f"fv7 step scale: full step at >= {args.fv_step_scale} px arc blend mass, median s {s.median():.4f}, "
            f"zero-step rows {int((s == 0).sum())}")
    if args.fv_freeze_tau > 0:
        frozen, _ = fv4_frozen(ctx, non_arc, args.fv_freeze_tau)   # training-side oracle; test cameras excluded
        anc.lock(frozen, color=True, geom=True)
        torch.save({"mask": frozen.cpu(), "tau": float(args.fv_freeze_tau), "n_frozen": int(frozen.sum())},
                   run("frozen.pt"))
        log(f"fv4 freeze tau {args.fv_freeze_tau}: {int(frozen.sum())} rows locked "
            f"(seen by {len(non_arc)} non-arc training cameras)")
    if args.fv_anchor_lambda > 0:
        imp = importance_from_masses(w_all, w_train)
        anc.set_fv_importance(imp)
        torch.save({"I": imp.cpu()}, run("importance.pt"))
        log(f"fv6 importance: {int((imp > 0).sum())} rows > 0, mean {float(imp.mean()):.4f}")
    sh0 = int(ctx.g0.active_sh_degree)
    if args.fv_sh == "dc_render":
        g.active_sh_degree = 0

    targets = gt_targets(v_train)
    groups = None
    if args.fv_replay_w > 0:
        if args.fv_replay_select == "overlap":
            # ring = the non-arc cameras most supervised-rows-overlapping with the arc (score = sum of G0 blend
            # mass over the gate rows); they get their own draw share so the sibling-pass views train often
            if args.fv_gate_tau <= 0:
                raise ValueError("--fv_replay_select overlap needs the gate (--fv_gate_tau > 0)")
            gate_rows = (w_train if args.fv_gate_signal == "w" else cmax_train) >= args.fv_gate_tau
            scores = []
            for cam in non_arc:
                v = vg.render_geom(cam, ctx.g0, ctx.pipe, vis=True)["pkg"]["vis"]
                scores.append(float(v[:, 4].float()[gate_rows].sum()))
            k = min(int(args.fv_replay_k), len(non_arc))
            top = set(sorted(range(len(non_arc)), key=lambda i: -scores[i])[:k])
            ring_cams = [non_arc[i] for i in sorted(top)]
            rest = [c for i, c in enumerate(non_arc) if i not in top][::max(1, int(args.fv_replay_stride))]
            ring = replay_targets(ctx, ring_cams, args.fv_replay_w)
            for t in ring:
                t["group"] = "ring"
            rep = replay_targets(ctx, rest, args.fv_replay_w)
            targets += ring + rep
            groups = {"arc": 1.0 - args.fv_replay_p, "replay": args.fv_replay_p / 2,
                      "ring": args.fv_replay_p / 2}
            torch.save({"ring": [c.image_name for c in ring_cams],
                        "scores": {c.image_name: s for c, s in zip(non_arc, scores)}}, run("ring.pt"))
            log(f"fv5 overlap replay: ring {len(ring)} cams (top-{k} by gate-row blend mass) + {len(rep)} "
                f"stride-replay targets at weight {args.fv_replay_w}, shares {groups}")
        else:
            rep = replay_targets(ctx, non_arc[::max(1, int(args.fv_replay_stride))], args.fv_replay_w)
            targets += rep
            groups = {"arc": 1.0 - args.fv_replay_p, "replay": args.fv_replay_p}
            log(f"fv5 replay: {len(rep)} G0 targets (every {args.fv_replay_stride}th non-arc camera) at weight "
                f"{args.fv_replay_w}, shares {groups}")

    torch.save(param_snapshot(g), run("fv_before.pt"))
    views = fv_views(ctx, split, n=args.fv_views)
    diag, close = make_progress_hook(ctx, run, views, args.fv_iters, args.fv_progress_every, args.fv_fps)
    diag(g)                                                  # iteration-0 frame (the G0 start state)
    prev_trace = s1.TRACE_EVERY
    s1.TRACE_EVERY = args.fv_progress_every
    try:
        stats = s1.fit(ctx, g, anc, targets, args.fv_iters, priors=False, support=None, xyz_lr0=args.xyz_lr0,
                       xyz_decay=args.xyz_lr_decay, p_key=0.0, time_limit=args.fv_time_limit or None,
                       tag=f"[fv {arm}]", diag=diag, groups=groups, final_prune=False,
                       lr_warmup=args.fv_lr_warmup)
    finally:
        s1.TRACE_EVERY = prev_trace
        close()
    if args.fv_sh == "dc_render":
        g.active_sh_degree = sh0
    torch.save(param_snapshot(g), run("fv_after.pt"))
    if stats["rows_start"] != stats["rows_end"]:
        raise RuntimeError(f"FV fit changed the row count {stats['rows_start']} -> {stats['rows_end']} "
                           f"(densify / prune must stay off; the drift table needs constant rows)")

    s2.save_state(run("state.pt"), g, anc, {"arm": arm, "split": "../split.json", "iters": stats["iterations"],
                                            "fv_sh": args.fv_sh})
    with open(run("fit_stats.json"), "w") as f:
        json.dump(s2._jsonable(stats), f, indent=1)
    with open(run("progress.json"), "w") as f:
        json.dump({"every": int(args.fv_progress_every),
                   "views": [{"title": t_, "angle_deg": round(d, 2)} for t_, _, d in views],
                   "trace": s2._jsonable(stats.get("trace", []))}, f, indent=1)
    rec = {k: s2._jsonable(v) for k, v in vars(args).items() if not k.startswith("_")}
    rec["arm_bundle"] = FV_ARMS[arm]
    rec["cli_overrides"] = {k: s2._jsonable(v) for k, v in overrides.items()}
    rec["forced"] = dict(FORCED)
    os.makedirs(run("args"), exist_ok=True)
    with open(run("args", "fv.json"), "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    log(f"arm {arm} done in {time.time() - t0:.0f} s ({stats['iterations']}/{args.fv_iters} its, "
        f"stop {stats['stop']}) -> {run.root}")


if __name__ == "__main__":
    main()
