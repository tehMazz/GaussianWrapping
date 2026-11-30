"""VSE smoke step S3, sequential variant (docs/vse/VSE_PLAN.md section 6, row S3): key fan + one chained arc from the
S2c key, on Mip-NeRF 360 kitchen. Every arc is rendered, generated and fitted in turn (vse_s3.py is a separate
implementation with one joint fan fit; this file shares no state or run dir with it).

Arcs, processed SEQUENTIALLY (each arc's renders and masks use the model after the previous arc's fit):
  H+  (hp)  az +25, el 0 -> +3.75, radius x1.0625 at frame 80 (= S2's H+; plan table x1.25: 81 frames span 1.25 A)
  H-  (hm)  the mirror: az -25, same elevation and radius
  U   (u)   az +6.25, el 0 -> +20, radius x1.25 at frame 80
  C+  (cp)  chained arc on the H+ side: starts at an accepted H+ frame c (chain start rule below), its frame 0 is the
            FITTED RENDER at c (current model), and it continues the azimuth by another 25 deg (--chain_arc
            "25,0,1": az, el, radius at frame 80, about the H+ pivot; the elevation / radius of frame c are kept)
Fan arc params: --arc_hp / --arc_hm / --arc_u; plan gate "G share at frame 64 must be in [3%, 35%], otherwise A is
halved": a G share above the band at the last kept frame halves (az, el, radius - 1) up to --s3_halvings times
(checked on frames 1 and 64 before the full render; the halvings are recorded in <arc>/arc/stats.json).

K source (warp K as S2c; plan step 3 "K = what is already anchored and fitted", VACE never rewrites it):
  K = pixels whose content an earlier accepted image already determines, through warp_sources (priority order;
  every source warped with the CURRENT model's depth at its camera and at the frame; warp_key's validity already
  requires agreement with the frame's rendered depth, so two valid sources see the same surface):
    1. I_key (the aligned Qwen key);
    2. C+ only: the chain-start fitted render (frame 0);
    3. the earlier arcs' accepted targets (their stored target PNGs, usable on their supervised pixels W > 0): per
       frame the --s3_prior_per_arc nearest accepted frames (camera centre) of every earlier arc, nearest first.
  So a pixel an earlier arc generated (G there) is K in a later arc with that arc's colour: VACE keeps it and the
  later fit does not get a second generation of the same point (--s3_prior_per_arc 0 = the key / chain start
  only). The owner map (<arc>/arc/owner, grid_masks column) and stats.json per_frame "K_by_owner" / "overlap" record
  which source each K pixel came from and how much of the frame each earlier arc covers. VACE's reference image
  stays I_key.
Chain start rule (plan 1b "the last accepted frame whose first latent group has K share >= 0.6", both readings): the
last accepted H+ frame c whose own latent group in H+ (frames c..c+3) has mean K share >= --chain_k_share, AND whose
chained arc's first latent group (C+ frames 1-4, K from both sources) has mean K share >= --chain_k_share
(chain_start; the candidates and their shares are in cp/arc/cams.json "chain").

Fit (plan steps 5-8, as S2 with): every fit REPLAYS all earlier accepted targets (key + earlier arcs; targets are
appended, never rewritten, plan step 7), read back from their files; the key target has weight --key_weight 2 (plan
section 3 "2 L_key"; the S2c value, so the key-drop change below is the only one) and --arc_p_key 0.25 of the
iterations; the other draws go 1 - --s3_p_replay to the current arc and --s3_p_replay to the earlier arcs, sampled
by overlap with the current arc (plan section 3; fit_groups: mean warp-valid share of the current arc's accepted
frames from each earlier arc's targets, + 0.02; the previous arc and, for C+, its parent H+ get >= --s3_replay_floor
of the draws first). The densify cap is 1.3 x the ORIGINAL model's rows for every fit (vse_s1.fit budget_rows; plan
"global cap of 1.3xP"), not 1.3 x the rows at each fit's start. Key-drop fix (evidence from the S2c files,
CPU): the B ring is warp-valid (the key sees those points) but its pasted target is half VACE colour (inward
feather): per H+ target 14% of the pixels, mean |target - warped key| 0.058 (p90 0.16), and 25% of the K0 pixels are
seen as B in ~8 of the 16 targets. S3 gives those pixels L_gen weight --w_b_valid 0 (weight_map), so
their colour comes from the key alone; B pixels without key evidence keep --w_b. S stays S_key (arcs of one key's
fan are one source, plan section 3).

Metrics after every fit (<arc>/arc_fit/metrics.json) and in eval (metrics.json):
  replay PSNR      per target set (key, H+, H-, U, C+): PSNR of the current model on the set's stored targets
                   (files), pooled over its accepted frames, on the supervised pixels (L_gen weight > 0; key: the
                   aligned key's valid pixels); also on all pixels, and per class on the supervised K and G pixels
                   (<arc>/arc/cls: G = the generated pixels, where a later generation can conflict). Replay drop of
                   set X after fit Y = PSNR_X right after X's own fit (key: the S2c key state) - PSNR_X after Y. S3
                   bar: every supervised drop AND every G-pixel drop <= 0.5 dB (--pass_replay_drop; the G drop is
                   not diluted by the stable K pixels). The S2 key drop (key fit -> after the first arc, and -> after the last) is
                   reported too (S2 bar 0.3 dB, not an S3 bar).
  L_fs violation share   share of the teacher free-space pixels a fit violates, pooled over the held-out training
                   cameras + held-out probes: pixels with A0 > 0.5, D0 > 0, D > 0, outside S (the fs_loss front
                   term's support), violated when the rendered median depth D < D0 - tau_add (fs_loss's
                   relu(D0 - tau_add - D) > 0). Bar: excess over the original model <= 1% (--pass_fs_viol).
  probe alpha excess     per held-out probe pixel outside S, the alpha the original model does not have where the
                   teacher says free space: max(relu(A - A0 - 0.05) (vse_geom.alpha_excess, L_far's term: the
                   teacher is more transparent), alpha of the rows whose centre lies in front of D0 - tau_add
                   (vse_s1.front_alpha, the floater metric: mass in front of the teacher surface; teacher-accepted
                   and S rows exempt)); the mean over the held-out probes, minus the original model's. Bar <= 2%
                   (--pass_alpha_excess).
  plus every S2 metric per arc (raw VACE kept PSNR >= 30, seam <= 1.0, G share in band, locked rows bit-identical
  vs the key state, unchanged outliers / floater mass excess at held-out views <= 3% / 1%) and held-out PSNR vs the
  original render (a change measure: there is no edited ground truth) + outliers after each arc.

Steps (GW; comma lists run in this order in one process; each is skipped when its done-file exists, and a step
that runs first deletes the done-files of every later step, CHAIN; flags are recorded per step in <run>/args/):
  prep         copy prep/ + moge_key/ (vse_s2.reuse_prep checks: keyframe pixels, key camera, model K0 render, sigma
               cameras, MoGe outputs) and key/ of --reuse_from (S2c, default output/editing/vse/mip360_kitchen/s2/depth_warp)
               after checking its recorded key flags against these (args/key.json; the loss weights the arc fits
               share, S3_FIT_SHARED, may differ) and that the copied key state renders K0 at the recorded PSNR (within
               --reuse_psnr_tol). Held-out metrics + renders of the original model and of the key state.
  render_<a>   arc a's 81 frames from the current model, K source, K/G/B, latent-group masks, gate, VACE + MoGe
               requests (as vse_s2 arc_render; per arc dir <run>/<a>/arc/)
  fit_<a>      paste-back, D_hat, U, weights, seeds, the fit with replay, locked-row check, replay PSNR, held-out
               metrics, grids (<run>/<a>/arc_fit/)
  eval         S3 pass, per-arc S2 metrics, replay-drop table, fan overview grid, progress grid
VACE (qwenedit env) and MoGe (artifixer env) run between them on the request files, as in S2 (slurm/vse_s3_seq.sh;
VACE through `vace_worker.py` when it runs, one `vace_edit.py pixels` process otherwise):
    python gaussian_wrapping/vse_s3_seq.py prep,render_hp -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000
    python gaussian_wrapping/vace_edit.py pixels --request <run>/hp/arc/vace_request.json ...        (qwenedit)
    python gaussian_wrapping/vse_moge.py --request <run>/hp/arc/moge_request.json                    (artifixer)
    python gaussian_wrapping/vse_s3_seq.py fit_hp,render_hm -m ...
    ... fit_hm,render_u / fit_u,render_cp / fit_cp,eval
    python gaussian_wrapping/vse_s3_seq.py check_args -m ... --run <run> ...
Run dir: --run, default output/editing/vse/mip360_kitchen/s3/seq_<hole>.
Grids: <a>/arc/grid_masks.jpg (per arc: S2 masks grid, the cov column replaced by the K source owner: key, chain
start, or which earlier arc),
<a>/arc_fit/grid_targets.jpg, <a>/arc_fit/grid_arc.jpg (S2 arc grid), <a>/arc_fit/grid_views.jpg (the same held-out
views after every arc), grid_fan.jpg (key + last accepted frame of each arc: VACE input, VACE raw, pasted target,
fitted after that arc's fit, fitted after the last fit), grid_progress.jpg (5 held-out views: original, after key,
H+, H-, U, C+).
Not in this S3: Q0 soft rows becoming hard after 2 agreeing arcs (plan 1.4), maturity (step 9), the replay K-pixel
drop at 0.08 (section 3), S votes from independent generations (one key's fan is one source).
"""
import json
import math
import os
import random
import shutil
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..")))
sys.path.append(os.path.join(os.path.abspath(os.path.join(BASE_DIR, "..")), "submodules"))

import numpy as np
import torch
from PIL import Image

import make_camera_path as mcp
import vse_moge as vmo
import vse_s1 as s1
import vse_s2 as s2
from beags import vse_geom as vg
from beags import vse_masks as vm

ARC_IDS = ("hp", "hm", "u", "cp")
ARC_NAME = {"hp": "H+", "hm": "H-", "u": "U", "cp": "C+"}
ARC_FLAG = {"hp": "arc_hp", "hm": "arc_hm", "u": "arc_u", "cp": "chain_arc"}
CHAIN_PARENT = "hp"
UID0 = 23000
SETS = ("key",) + ARC_IDS
STEPS = ("prep",) + tuple(f"{s}_{x}" for x in ARC_IDS for s in ("render", "fit")) + ("eval",)
DONE = {"prep": "prep/s3_prep.json", "eval": "metrics.json",
        **{f"render_{x}": f"{x}/arc/moge_request.json" for x in ARC_IDS},
        **{f"fit_{x}": f"{x}/arc_fit/metrics.json" for x in ARC_IDS}}
# every done-file in run order (GW steps + VACE / MoGe), and its step name (= slurm/vse_s3_seq.sh CHAIN / NAMES)
CHAIN = ["prep/s3_prep.json"] + [p for x in ARC_IDS for p in (f"{x}/arc/moge_request.json", f"{x}/vace/stats.json",
                                                              f"{x}/moge_arc/done.json", f"{x}/arc_fit/metrics.json")] \
    + ["metrics.json"]
CHAIN_NAMES = ["prep"] + [n for x in ARC_IDS for n in (f"render_{x}", f"vace_{x}", f"moge_{x}", f"fit_{x}")] + ["eval"]
MASK_TITLES = ["GW render (original model)", "current-model render (before this arc's fit)",
               "warped K source (black = invalid)", "warp validity (white = valid)",
               "K source owner (green key, blue chain start, orange H+, magenta H-, cyan U target)",
               "K/G/B (green K, yellow B, red G)", "generate mask after latent grouping (white)",
               "VACE input (K from the K source, hole in the mask)", "D0 (teacher)"]
TARGET_TITLES = ["VACE raw", "VACE input base (K source on valid px, rest current render)",
                 "pasted target (K = K source)", "L_gen weight (G = U, B = w_b / key-visible B = w_b_valid, K = w_k)",
                 "D0 (teacher)", "MoGe(VACE frame), aligned, s M + b", "MoGe(original render), s M + b",
                 "D_hat (magenta = none)", "U (reprojection agreement)"]
ARC_TITLES = ["GW render (original model)", "VACE input base (K source on valid px; frame 0 kept whole)",
              "K evidence (warp validity)", "K/G/B (green K kept, yellow B band, red G generate)", "VACE raw",
              "pasted target (K = K source, rest = colour-matched VACE)", "D0 (teacher)",
              "D_hat (frame 0: none; magenta = none)", "fitted render (after this arc's fit)",
              "fitted depth (after this arc's fit)"]
FAN_TITLES = ["VACE input (K kept, hole content in the generate mask; key row: I_key)", "VACE raw",
              "pasted target (key row: I_key)", "fitted render after this arc's fit (key row: key fit)",
              "fitted render after the last fit"]
VIEW_TITLES = ["Original GW", "fitted render (after this arc's fit)", "D0 (teacher)", "D (after this arc's fit)",
               "|D-D0|/D0 (0-5%)", s1.OUTLIER_TITLE]
GRID_ARC_FRAMES = [0, 13, 29, 45, 61]
# owner codes of the K source (owner PNG value; 0 = no source) and their grid colours
OWNER_CODE = {"key": 1, "chain_start": 2, "hp": 3, "hm": 4, "u": 5}
OWNER_PAL = np.array([[0, 0, 0], [50, 170, 70], [40, 90, 230], [240, 150, 30], [220, 60, 200], [60, 210, 230]],
                     dtype=np.uint8)


def log(msg):
    print(f"[vse_s3_seq] {msg}", flush=True)


def dev():
    return s1.DEV


def add_args(parser):
    s2.add_args(parser)                 # every S2 flag (key, arc, K source, gate, pass bars) + vse_s1's
    # key_weight stays S2c's 2 (plan section 3: 2 L_key); arc_time_s is only a wall-clock cap (S2c: 1500 its in 104 s)
    parser.set_defaults(reuse_from="output/editing/vse/mip360_kitchen/s2/depth_warp", arc_time_s=240.0)
    parser.add_argument("--reuse_psnr_tol", type=float, default=0.05,
                        help="prep: the copied key state must render K0 within this of the recorded key PSNR (dB)")
    parser.add_argument("--arc_hp", default="25,3.75,1.0625", help="H+ arc: az, el (deg), radius scale at frame 80")
    parser.add_argument("--arc_hm", default="-25,3.75,1.0625", help="H- arc (the mirror of H+)")
    parser.add_argument("--arc_u", default="6.25,20,1.25", help="U arc")
    parser.add_argument("--chain_arc", default="25,0,1",
                        help="chained arc C+ from its start frame: az, el, radius scale at frame 80")
    parser.add_argument("--chain_k_share", type=float, default=0.6,
                        help="chain start: min mean K share of the parent latent group and of C+ frames 1-4")
    parser.add_argument("--s3_halvings", type=int, default=1,
                        help="plan 1b: halve an arc (az, el, radius - 1) when its G share at the last kept frame is "
                             "above --g_share_band, up to this many times")
    parser.add_argument("--s3_p_replay", type=float, default=0.4,
                        help="share of the non-key draws that replay earlier arcs (split by overlap with the current "
                             "arc, fit_groups)")
    parser.add_argument("--s3_replay_floor", type=float, default=0.1,
                        help="min share of the non-key draws for the previous arc and (C+) the parent arc")
    parser.add_argument("--s3_prior_per_arc", type=int, default=2,
                        help="K source: the nearest accepted targets of every earlier arc warped in after the key "
                             "(0 = key / chain start only)")
    parser.add_argument("--w_b_valid", type=float, default=0.0,
                        help="L_gen weight of B pixels the K source covers (key / chain start / earlier targets "
                             "see them); B pixels without such evidence keep --w_b")
    parser.add_argument("--pass_replay_drop", type=float, default=0.5)
    parser.add_argument("--pass_fs_viol", type=float, default=0.01)
    parser.add_argument("--pass_alpha_excess", type=float, default=0.02)


# ====================================================================== arcs and cameras
def arc_params(a, x):
    vals = [float(v) for v in str(getattr(a, ARC_FLAG[x])).split(",") if v.strip()]
    if len(vals) != 3:
        raise SystemExit(f"--{ARC_FLAG[x]} needs az,el,radius_scale, got {getattr(a, ARC_FLAG[x])!r}")
    return tuple(vals)


def halve(p):
    az, el, rs = p
    return (az / 2.0, el / 2.0, 1.0 + (rs - 1.0) / 2.0)


def prev_of(x):
    i = ARC_IDS.index(x)
    return None if i == 0 else ARC_IDS[i - 1]


def state_before(x):
    """The model state an arc starts from: the key state for the first arc, else the previous arc's fit."""
    p = prev_of(x)
    return "key/state.pt" if p is None else f"{p}/arc_fit/state.pt"


def last_state(run):
    for x in reversed(ARC_IDS):
        if os.path.exists(run(x, "arc_fit", "state.pt")):
            return f"{x}/arc_fit/state.pt", x
    return "key/state.pt", "key"


def make_arc_cams(ctx, x, w2cs, frame0_cam):
    fovx, fovy, W, H = ctx.key_fov
    cams = [frame0_cam]
    for k in range(1, len(w2cs)):
        cams.append(vg.make_camera(np.asarray(w2cs[k], dtype=np.float64), fovx, fovy, W, H,
                                   f"s3_{ARC_NAME[x]}/{k:02d}", UID0 + 100 * ARC_IDS.index(x) + k))
    return cams


def accepted_frames(ctx):
    return s2.accepted_frames(ctx)


def register_arc(ctx, run, x, fresh=False):
    """Cameras of arc x from <run>/<x>/arc/cams.json -> ctx.s3_cams[x]; teacher entries (D0 / A0 / N0 of the
    original model, + the S mask) for its accepted frames; ctx.arcs (L_mv neighbours) and ctx.filter_cams.
    fresh (step_render, the arc was just rendered): drop this arc's teacher entries and filter cameras first, so a
    re-rendered arc (new poses under the same names) does not keep the old ones."""
    cj = json.load(open(run(x, "arc", "cams.json")))
    w2cs = [np.asarray(f["w2c"], dtype=np.float64) for f in cj["frames"]]
    f0 = ctx.s3_cams[CHAIN_PARENT][int(cj["chain"]["start_frame"])] if x == "cp" else ctx.key
    cams = make_arc_cams(ctx, x, w2cs, f0)
    acc = accepted_frames(ctx)
    if fresh:
        pre = f"s3_{ARC_NAME[x]}/"
        for n in [n for n in ctx.teacher.entries if n.startswith(pre)]:
            for dct in (ctx.teacher.entries, ctx.teacher.views, ctx.teacher.cams):
                dct.pop(n, None)
        ctx.teacher._gpu.clear()
        ctx.filter_cams = [c for c in ctx.filter_cams if not c.image_name.startswith(pre)]
    new = []
    for k in acc:
        cam = cams[k]
        if cam.image_name not in ctx.teacher.entries:
            ctx.teacher.add(cam, ctx.g0, ctx.pipe, "arc")
            new.append(cam.image_name)
    if new and getattr(ctx, "s3_S", None) is not None:
        ctx.teacher.set_support(ctx.s3_S, names=new)
    ctx.s3_cams[x] = cams
    ctx.arcs[f"s3_{ARC_NAME[x]}"] = [cams[0]] + [cams[k] for k in acc]
    known = {c.image_name for c in ctx.filter_cams}
    ctx.filter_cams += [cams[k] for k in acc if cams[k].image_name not in known]
    return cams


def init_s3(ctx, run):
    """After vse_s2.make_ctx: the key support S (prep/key_meta.pt) on every teacher entry, and every arc whose render
    step is done (its done-file, not only cams.json: an invalidated render's old poses are not registered) in chain
    order."""
    ctx.s3_cams, ctx.s3_S, ctx.orig_cache = {}, None, {}
    p = run("prep", "key_meta.pt")
    if os.path.exists(p):
        meta = torch.load(p, map_location="cpu", weights_only=False)
        ctx.s3_meta = meta
        ctx.s3_S = s2.unpack_support(meta["S"])
        if ctx.s3_S is not None:
            ctx.teacher.set_support(ctx.s3_S)
    for x in ARC_IDS:
        if os.path.exists(run(DONE[f"render_{x}"])) and os.path.exists(run(x, "arc", "cams.json")):
            register_arc(ctx, run, x)


# ====================================================================== pure helpers (tested on CPU)
def chain_start(accepted, parent_k, k_share, first_group_share, keep):
    """Chain start rule (module docstring): candidates = accepted parent frames, last first; c qualifies when the
    mean K share of the parent frames c..min(c+3, keep-1) (its latent group) is >= k_share and
    first_group_share(c) (mean K share of the chained arc's frames 1-4) is >= k_share. parent_k: per-frame K share
    list of the parent arc. Returns (c or None, tried: list of dicts)."""
    tried = []
    for c in sorted(accepted, reverse=True):
        grp = list(range(c, min(c + 4, keep)))
        ks = float(np.mean([parent_k[f] for f in grp]))
        rec = {"frame": int(c), "parent_group_frames": grp, "parent_group_k_share": ks}
        if ks < k_share:
            rec["reason"] = f"parent group K share {ks:.3f} < {k_share}"
            tried.append(rec)
            continue
        fg = float(first_group_share(c))
        rec["first_group_k_share"] = fg
        if fg < k_share:
            rec["reason"] = f"chained first group K share {fg:.3f} < {k_share}"
            tried.append(rec)
            continue
        rec["chosen"] = True
        tried.append(rec)
        return int(c), tried
    return None, tried


def warp_sources(sources, D_tgt, A_tgt, tgt_view, **kw):
    """K source from several images (vse_masks.warp_key generalised to any source image + depth + camera): sources =
    [{"rgb" (3, Hs, Ws), "D" (Hs, Ws) the CURRENT model's depth at that camera, "view", optional "valid", "name"}] in
    priority order. Each is warped by warp_key (kw: tol_rel, edge_rel, stretch_px, ...); a target pixel is valid when
    any source is valid there and takes the colour of the FIRST valid source. warp_key's validity already requires the
    warped point to agree with the target's rendered depth D_tgt, so two valid sources see the same visible surface
    (no z-buffer needed between them): the key's own pixels win, the chain-start render adds what only it sees.
    Returns (rgb, valid, owner (Ht, Wt) int64 = index of the source used / -1, info)."""
    Ht, Wt = int(tgt_view.H), int(tgt_view.W)
    dev_ = D_tgt.device
    rgb = torch.zeros(3, Ht, Wt, device=dev_)
    valid = torch.zeros(Ht, Wt, dtype=torch.bool, device=dev_)
    owner = torch.full((Ht, Wt), -1, dtype=torch.int64, device=dev_)
    n = float(Ht * Wt)
    per, grp = {}, {}
    for i, s in enumerate(sources):
        r_i, v_i, inf = vm.warp_key(s["rgb"], s["D"], s["view"], D_tgt, A_tgt, tgt_view, valid_src=s.get("valid"),
                                    **kw)
        new = v_i & ~valid
        rgb = torch.where(new[None], r_i, rgb)
        owner[new] = i
        valid |= v_i
        per[s.get("name", str(i))] = {"valid": inf["valid"], "used": float(new.sum()) / n}
        gname = s.get("group", s.get("name", str(i)))
        grp[gname] = v_i if gname not in grp else (grp[gname] | v_i)
    return rgb, valid, owner, {"valid": float(valid.sum()) / n, "per_source": per,
                               "group_valid": {k: float(v.sum()) / n for k, v in grp.items()}}


def cam_centre(cam):
    """Camera centre (world) of a vse_geom camera (R = c2w rotation, T = w2c translation, as make_camera)."""
    R, T = np.asarray(cam.R, dtype=np.float64), np.asarray(cam.T, dtype=np.float64)
    return -R @ T


def pick_prior(pool, centre, n_per_arc):
    """The n_per_arc pool sources of every arc nearest to `centre` (camera centre distance), all of them ordered
    nearest first (warp priority after the key / chain start). pool: [{"arc", "centre", ...}]."""
    if n_per_arc <= 0 or not pool:
        return []
    by = {}
    for s in pool:
        by.setdefault(s["arc"], []).append((float(np.linalg.norm(np.asarray(s["centre"]) - centre)), s))
    picked = []
    for lst in by.values():
        picked += sorted(lst, key=lambda t: t[0])[:n_per_arc]
    return [s for _, s in sorted(picked, key=lambda t: t[0])]


def weight_map(cls, valid, U=None, D_hat=None, w_b=0.25, w_k=0.25, w_b_valid=None):
    """L_gen weight of an arc target (plan section 3): G = U where a depth estimate D_hat (> 0) exists, 1 elsewhere;
    K = w_k; B = w_b, except (w_b_valid not None) B pixels the K source covers (valid: their point is seen by the key,
    the chain start or an earlier arc's target), which get w_b_valid: the S2c key-drop evidence (module docstring)."""
    G, B, K = cls == vm.G_CLS, cls == vm.B_CLS, cls == vm.K_CLS
    if U is None:
        u = torch.ones(cls.shape, dtype=torch.float32, device=cls.device)
    else:
        u = (torch.where(D_hat > 0, U, torch.ones_like(U)) if D_hat is not None else U).float()
    wb = torch.full(cls.shape, float(w_b), dtype=torch.float32, device=cls.device)
    if w_b_valid is not None and valid is not None:
        wb = torch.where(valid.bool().to(cls.device), torch.full_like(wb, float(w_b_valid)), wb)
    return torch.where(G, u, torch.zeros_like(u)) + wb * B.float() + float(w_k) * K.float()


def replay_drops(psnr, order=SETS):
    """psnr[set][after] = PSNR of target set `set` after the fit `after` ("key" = the key state). Baseline of a set =
    its value right after its own fit (key: after the key fit). Returns ({set: {after: drop dB}} for every later fit,
    the max drop or None when there is no later fit)."""
    out, worst = {}, None
    for i, s in enumerate(order):
        base = psnr.get(s, {}).get(s)
        if base is None:
            continue
        d = {}
        for later in order[i + 1:]:
            v = psnr.get(s, {}).get(later)
            if v is None:
                continue
            d[later] = base - v
            worst = d[later] if worst is None else max(worst, d[later])
        out[s] = d
    return out, worst


def pool_psnr(se, n):
    return 10 * math.log10(1.0 / max(se / n, 1e-12)) if n else None


def fit_groups(x, cur_acc, present, p_replay, overlap=None, floor_arcs=(), floor=0.1, smooth=0.02):
    """vse_s1.fit groups (plan section 3 "replay sampled by overlap with the current arc, the previous arc gets at least
    10%"): the current arc 1 - p_replay; the earlier arcs with targets share p_replay (all of it when the current arc
    has none): every arc in floor_arcs (previous / parent arc) gets `floor` first (min(floor, p_replay / their
    number)), the rest is split in proportion to overlap[b] + smooth (no overlap given: evenly; smooth keeps every
    earlier arc drawn). None without any arc target."""
    if not cur_acc and not present:
        return None
    if not present:
        return {x: 1.0}
    total = p_replay if cur_acc else 1.0
    fl = [b for b in present if b in floor_arcs]
    f = min(floor, total / len(fl)) if fl else 0.0
    rest = total - f * len(fl)
    w = {b: (max(0.0, float(overlap.get(b, 0.0))) + smooth) if overlap is not None else 1.0 for b in present}
    sw = sum(w.values())
    groups = {x: 1.0 - p_replay} if cur_acc else {}
    for b in present:
        groups[b] = (f if b in fl else 0.0) + rest * w[b] / sw
    return groups


# ====================================================================== targets and replay PSNR
def arc_targets_from_files(ctx, run, x, accepted):
    """The stored accepted targets of arc x (fit outputs; never rewritten) as fit target dicts, group x."""
    cams = ctx.s3_cams[x]
    out = []
    W, H = ctx.key_size
    for k in accepted:
        rgb = s2.load_img(run(x, "arc_fit", "targets", f"{k:05d}.png"), (W, H))
        Wm = s2.load_npy(run(x, "arc_fit", "weight", f"{k:05d}.npy"))
        pd, pu, pm = (run(x, "arc_fit", sub, f"{k:05d}.{ext}") for sub, ext in (("dhat", "npy"), ("U", "npy"),
                                                                                ("dmask", "png")))
        D_hat = s2.load_npy(pd) if os.path.exists(pd) else None
        cam = cams[k]
        cam.original_image = rgb.float()
        out.append({"cam": cam, "rgb": rgb.half(), "name": cam.image_name, "kind": "arc", "group": x, "W": Wm,
                    "cls": s2.load_cls(run(x, "arc", "cls", f"{k:05d}.png")),
                    "D_hat": D_hat, "D_mask": s2.load_mask(pm) if (D_hat is not None and os.path.exists(pm)) else None,
                    "U": s2.load_npy(pu) if (D_hat is not None and os.path.exists(pu)) else None})
    return out


def key_target_of(ctx, run, weight):
    W, H = ctx.key_size
    I_key, valid_key, _ = s2.load_key(run, W, H)
    kd = torch.load(run("key", "depth.pt"), map_location="cpu", weights_only=False)
    return s2.key_target(ctx, I_key, kd["D_key"], kd["Cg"], weight=weight, valid=valid_key), valid_key


@torch.no_grad()
def set_psnr(ctx, g, targets):
    """Pooled PSNR of g over target dicts: on the supervised pixels (W > 0; all pixels without W), on all, and (targets
    with "cls") on the supervised K and G pixels apart (G: where later generations can conflict)."""
    d = dev()
    acc = {k: [0.0, 0.0] for k in ("supervised", "all", "K", "G")}
    for t in targets:
        rgb, _, _ = s2.render_np(t["cam"], g, ctx.pipe)
        gt = t["rgb"].to(d).float()
        m = t["W"].to(d) > 0 if t.get("W") is not None else torch.ones(gt.shape[1:], dtype=torch.bool, device=d)
        masks = {"supervised": m, "all": torch.ones_like(m)}
        if t.get("cls") is not None:
            c = t["cls"].to(d)
            masks["K"], masks["G"] = m & (c == vm.K_CLS), m & (c == vm.G_CLS)
        for k, mk in masks.items():
            a_, b_ = vm.sq_err_sum(rgb, gt, mk)
            acc[k][0] += a_
            acc[k][1] += b_
    return {"psnr_supervised": pool_psnr(*acc["supervised"]), "psnr_all": pool_psnr(*acc["all"]),
            "psnr_K": pool_psnr(*acc["K"]), "psnr_G": pool_psnr(*acc["G"]), "px_G": int(acc["G"][1]) // 3,
            "px_supervised": int(acc["supervised"][1]) // 3, "frames": len(targets)}


def replay_sets(ctx, run, accepted):
    """{set: target list}: the key + every arc in `accepted` ({arc: accepted frames}), chain order."""
    sets = {"key": [key_target_of(ctx, run, 1.0)[0]]}
    for x in ARC_IDS:
        if x in accepted:
            sets[x] = arc_targets_from_files(ctx, run, x, accepted[x])
    return sets


# ====================================================================== held-out metrics
def eval_cams(ctx):
    a = ctx.args
    held = ctx.held if len(ctx.held) <= a.max_eval_train else \
        [ctx.held[i] for i in np.linspace(0, len(ctx.held) - 1, a.max_eval_train).round().astype(int)]
    gcams, filler = s2.held_grid_cams(ctx, held)
    return held, list(ctx.probe_held), gcams, filler


@torch.no_grad()
def orig_render(ctx, cam):
    if cam.image_name not in ctx.orig_cache:
        ctx.orig_cache[cam.image_name] = s2.render_np(cam, ctx.g0, ctx.pipe)[0].cpu()
    return ctx.orig_cache[cam.image_name]


@torch.no_grad()
def free_space_metrics(ctx, g, cams, S):
    """L_fs violation share and the probe alpha excess terms (module docstring), pooled over cams."""
    d, a = dev(), ctx.args
    if "vg_base_front" in g.extras:
        exempt = g.extras["vg_base_front"].clone()
    elif g is ctx.g0:
        exempt = ctx.base_front.clone()
    else:
        exempt = torch.zeros(g._xyz.shape[0], dtype=torch.bool, device=d)
    if S is not None:
        exempt |= S.contains(g.get_xyz)
    n_valid = n_viol = 0
    ae_s = fa_s = ex_s = n_out = 0.0
    for cam in cams:
        o = vg.render_geom(cam, g, ctx.pipe)
        t = ctx.teacher.get(cam.image_name, d)
        D, A = o["D"], o["A"]
        D0, A0 = t["D0"], t["A0"]
        out = torch.ones_like(D0, dtype=torch.bool) if t["s_mask"] is None else ~t["s_mask"].bool()
        valid0 = (A0 > vg.A0_MIN) & (D0 > 0) & out
        valid = valid0 & (D > 0)
        viol = valid & (D < D0 - a.tau_add)
        n_valid += int(valid.sum())
        n_viol += int(viol.sum())
        ae = torch.relu(A - A0 - 0.05)
        fa, _ = s1.front_alpha(ctx, g, cam, exempt)
        fa = torch.where(valid0, fa, torch.zeros_like(fa))
        ex = torch.maximum(ae, fa)
        ae_s += float(ae[out].sum())
        fa_s += float(fa[out].sum())
        ex_s += float(ex[out].sum())
        n_out += int(out.sum())
    return {"fs_violation_share": n_viol / n_valid if n_valid else None, "fs_valid_px": n_valid,
            "alpha_excess_relu": ae_s / n_out if n_out else None,
            "alpha_front": fa_s / n_out if n_out else None, "alpha_excess": ex_s / n_out if n_out else None}


@torch.no_grad()
def heldout_eval(ctx, g, S, render_dir=None):
    """Held-out training cameras + held-out probes: vse_s1.evaluate (unchanged outliers, floater mass; PSNR vs the
    original render), free_space_metrics; renders of the grid views saved to render_dir (progress grid).
    Returns (metrics, maps of the grid views)."""
    held, probes, gcams, filler = eval_cams(ctx)
    keep = {c.image_name for c in gcams + filler}
    res, maps = {}, {}
    for tag, cams in (("train", held), ("probe", probes), ("filler", filler)):
        if not cams:
            continue
        refs = {c.image_name: {"rgb": orig_render(ctx, c)} for c in cams}
        e, m = s1.evaluate(ctx, g, cams, refs, support=S, keep_maps=keep)
        maps.update(m)
        if tag == "filler":
            continue
        e = {k: v for k, v in e.items() if k not in ("per_view", "outlier_diag")}
        e.update(free_space_metrics(ctx, g, cams, S))
        res[tag] = e
    if render_dir is not None:
        os.makedirs(render_dir, exist_ok=True)
        for i, c in enumerate(gcams + filler):
            s2.save_png(os.path.join(render_dir, f"{i:02d}.png"), maps[c.image_name]["rgb"])
    res["grid_views"] = [c.image_name for c in gcams + filler]
    return res, maps


def mean2(ev, key):
    v = [ev[s][key] for s in ("train", "probe") if s in ev and ev[s].get(key) is not None]
    return float(np.mean(v)) if v else None


def excesses(ev, ev0):
    """Excess over the original model: unchanged outliers, floater mass (S2 definitions: mean of train and probe),
    L_fs violation share (pooled train + probe by pixels), probe alpha excess (probes)."""
    def ex(key):
        m, o = mean2(ev, key), mean2(ev0, key)
        return None if m is None else m - (o or 0.0)

    def fs(e):
        n = sum(e[s]["fs_valid_px"] for s in ("train", "probe") if s in e)
        v = sum((e[s]["fs_violation_share"] or 0.0) * e[s]["fs_valid_px"] for s in ("train", "probe") if s in e)
        return v / n if n else None
    f1, f0 = fs(ev), fs(ev0)
    pa = (ev.get("probe") or {}).get("alpha_excess")
    pa0 = (ev0.get("probe") or {}).get("alpha_excess")
    return {"unchanged_outliers_excess": ex("outlier_share_5pct_unchanged_tol"),
            "floater_mass_excess": ex("floater_mass"), "fs_violation_share": f1,
            "fs_violation_share_original": f0, "fs_violation_excess": None if f1 is None else f1 - (f0 or 0.0),
            "probe_alpha_excess": None if pa is None else pa - (pa0 or 0.0), "probe_alpha_excess_raw": pa,
            "probe_alpha_excess_original": pa0,
            "heldout_psnr_vs_original_train": (ev.get("train") or {}).get("psnr_mean"),
            "heldout_psnr_vs_original_probe": (ev.get("probe") or {}).get("psnr_mean")}


def dump(path, obj):
    s1.dump(path, obj)


# ====================================================================== step: prep
S3_FIT_SHARED = {"lambda_dn", "lambda_fs", "lambda_far", "lambda_front", "lambda_n0", "lambda_hole", "lambda_free",
                 "lambda_mv", "lambda_rest", "lambda_d", "geom_every", "front_every", "front_cams", "free_every",
                 "mv_every", "front_norm", "tau_add", "s_cap", "densify_every", "densify_from", "densify_until_frac",
                 "densify_top", "budget_frac", "clone_opacity", "newborn_grace", "d_ramp_frac", "s2_xyz_lr0",
                 "s2_xyz_lr_decay", "s2_s_xyz_mult", "q0_soft_weight", "seed_from_depth", "seed_stride", "seed_gap",
                 "seed_noise_k", "seed_opacity", "seed_scale", "dhat_u", "dhat_u_tol", "seed"} | set(s2.GROWTH_DEFAULTS)


def key_flag_diff(src_args, args):
    """Recorded key-step flags of the source (args/key.json) that differ from these, except S3_FIT_SHARED (loss
    weights / schedules the arc fits own) -> ({flag: [source, now]}, {shared flag: [source, now]})."""
    bad, shared = {}, {}
    now = {k: s2._jsonable(v) for k, v in vars(args).items()}
    for k, v in src_args.items():
        if k not in now or now[k] == v:
            continue
        (shared if k in S3_FIT_SHARED else bad)[k] = [v, now[k]]
    return bad, shared


def step_prep(ctx, run):
    a = ctx.args
    src = s2.Run(os.path.abspath(a.reuse_from))
    need = ["key/state.pt", "key/depth.pt", "key/metrics.json", "key/keyframe_aligned.png", "key/align_valid.png",
            "args/key.json"]
    miss = [p for p in need if not os.path.exists(src(p))]
    if miss:
        raise SystemExit(f"prep: {src.root} lacks {miss} (an S2c key run is needed)")
    bad, shared = key_flag_diff(json.load(open(src("args", "key.json"))), a)
    if bad and not a.reuse_unchecked:
        raise SystemExit(f"prep: the source key was made with other key flags {json.dumps(bad)} (--reuse_unchecked "
                         f"accepts it)")
    rinfo = s2.reuse_prep(a, run, ctx)               # prep/ + moge_key/, validated (keyframe, camera, model, sigma)
    if os.path.exists(run("key")):
        shutil.rmtree(run("key"))
    shutil.copytree(src("key"), run("key"))
    km = json.load(open(run("key", "metrics.json")))
    g, anc, st = s2.load_state(ctx, run("key", "state.pt"))
    W, H = ctx.key_size
    I_key, valid_key, _ = s2.load_key(run, W, H)
    rgb, _, _ = s2.render_np(ctx.key, g, ctx.pipe)
    p_key = vm.psnr_on(rgb.cpu(), I_key, valid_key)
    p_rec = km.get("psnr_key_after_key_fit")
    if p_rec is None or p_key is None or abs(p_key - p_rec) > a.reuse_psnr_tol:
        raise SystemExit(f"prep: the copied key state renders K0 at {p_key} dB, its metrics say {p_rec} dB "
                         f"(tolerance {a.reuse_psnr_tol}): not the state that made them")
    torch.save(st["meta"], run("prep", "key_meta.pt"))
    ctx.s3_meta = st["meta"]
    ctx.s3_S = s2.unpack_support(st["meta"]["S"])
    if ctx.s3_S is not None:
        ctx.teacher.set_support(ctx.s3_S)
    s2.save_png(run("prep", "key_render.png"), rgb)
    ev0, _ = heldout_eval(ctx, ctx.g0, ctx.s3_S, run("prep", "heldout_orig"))
    evk, _ = heldout_eval(ctx, g, ctx.s3_S, run("prep", "heldout_key"))
    ks = set_psnr(ctx, g, [key_target_of(ctx, run, 1.0)[0]])
    lock = s2.locked_rows_check(st, g)
    res = {"step": "S3 prep", "source": src.root, "reuse": rinfo, "key_flags_shared_differ": shared,
           "key_flags_differ_accepted": bad, "psnr_key_render": p_key, "psnr_key_recorded": p_rec,
           "replay_key": ks, "rows": int(g._xyz.shape[0]), "locked_rows_check": lock,
           "heldout_original": ev0, "heldout_key": evk, "excess_key": excesses(evk, ev0)}
    dump(run("prep", "heldout.json"), {"original": ev0, "key": evk})
    dump(run("prep", "s3_prep.json"), res)
    return {"psnr_key": p_key, "rows": res["rows"]}


# ====================================================================== step: render_<arc>
@torch.no_grad()
def prior_pool(ctx, run, g, x):
    """K sources from the earlier arcs' accepted targets (module docstring, source 3): every accepted frame of every
    arc before x, its stored target PNG usable on its supervised pixels (W > 0), with the CURRENT model's depth at
    that camera. CPU tensors (moved to the GPU per warp). [] with --s3_prior_per_arc 0."""
    a = ctx.args
    if a.s3_prior_per_arc <= 0:
        return []
    W, H = ctx.key_size
    pool = []
    for b in ARC_IDS[:ARC_IDS.index(x)]:
        acc = json.load(open(run(b, "arc_fit", "metrics.json")))["accepted"]
        for k in acc:
            cam = ctx.s3_cams[b][k]
            _, D, _ = s2.render_np(cam, g, ctx.pipe)
            pool.append({"rgb": s2.load_img(run(b, "arc_fit", "targets", f"{k:05d}.png"), (W, H)),
                         "D": D.cpu(), "valid": s2.load_npy(run(b, "arc_fit", "weight", f"{k:05d}.npy")) > 0,
                         "view": vg.View.from_camera(cam), "name": f"{b}/{k}", "group": b, "arc": b,
                         "code": OWNER_CODE[b], "centre": cam_centre(cam)})
    return pool


def frame_sources(base, pool, cam, n_per_arc):
    """The warp sources of one arc frame: the base sources (key, chain start) then the nearest earlier targets, on
    the GPU."""
    d = dev()
    out = list(base)
    for s in pick_prior(pool, cam_centre(cam), n_per_arc):
        out.append({**s, "rgb": s["rgb"].to(d), "D": s["D"].to(d), "valid": s["valid"].to(d), "view": s["view"].to(d)})
    return out


@torch.no_grad()
def quick_shares(ctx, g, w2cs, sources, frames, pool=()):
    """Class shares of a few arc frames (K source warp + warp_classes): the halving pre-check and the chain rule."""
    a, d = ctx.args, dev()
    fovx, fovy, W, H = ctx.key_fov
    out = {}
    for k in frames:
        cam = vg.make_camera(np.asarray(w2cs[k], dtype=np.float64), fovx, fovy, W, H, f"s3_tmp/{k:02d}", 29000 + k)
        _, D1, A1 = s2.render_np(cam, g, ctx.pipe)
        _, valid, _, _ = warp_sources(frame_sources(sources, pool, cam, a.s3_prior_per_arc), D1, A1,
                                      vg.View.from_camera(cam).to(d), tol_rel=a.warp_tol, edge_rel=a.warp_edge_rel,
                                      stretch_px=a.warp_stretch_px)
        out[k] = vm.class_shares(vm.warp_classes(valid, A1, a.ring_px, a.hole_px, a.k_alpha))
    return out


def choose_chain(ctx, run, g, key_source, pool=()):
    """The chained arc's start frame (chain_start on the parent's stats / accepted frames) -> (info, frame-0 cam,
    its w2c, its pivot depth, fitted render, its depth)."""
    a, d = ctx.args, dev()
    px = CHAIN_PARENT
    st = json.load(open(run(px, "arc", "stats.json")))
    acc = json.load(open(run(px, "arc_fit", "metrics.json")))["accepted"]
    cj = json.load(open(run(px, "arc", "cams.json")))
    pk = [p["K"] for p in st["per_frame"]]
    params = arc_params(a, "cp")
    cache = {}

    def first_group(c):
        cam = ctx.s3_cams[px][c]
        R_c, D_c, _ = s2.render_np(cam, g, ctx.pipe)
        pd = float(cj["pivot_depth"]) * float(cj["frames"][c]["radius_scale"])
        w2cs, _, _ = mcp.arc_frames(np.asarray(cj["frames"][c]["w2c"]), pd, ctx.up, *params, s2.ARC_FRAMES)
        srcs = key_source + [{"rgb": R_c, "D": D_c, "view": vg.View.from_camera(cam).to(d), "name": "chain_start",
                              "group": px, "code": OWNER_CODE["chain_start"]}]
        sh = quick_shares(ctx, g, w2cs, srcs, [1, 2, 3, 4], pool)
        cache[c] = (R_c, D_c, pd)
        return float(np.mean([sh[k]["K"] for k in (1, 2, 3, 4)]))
    c, tried = chain_start(acc, pk, a.chain_k_share, first_group, a.arc_keep)
    log(f"chain start: {json.dumps(tried)}")
    if c is None:
        raise SystemExit(f"[vse_s3_seq] no {ARC_NAME[px]} frame passes the chain start rule (K share >= "
                         f"{a.chain_k_share}): {json.dumps(tried)}")
    R_c, D_c, pd = cache[c]
    info = {"parent": px, "start_frame": c, "tried": tried, "pivot_depth": pd,
            "start_name": ctx.s3_cams[px][c].image_name}
    return info, ctx.s3_cams[px][c], np.asarray(cj["frames"][c]["w2c"]), pd, R_c, D_c


def step_render(ctx, run, x):
    import vace_edit
    a, d = ctx.args, dev()
    t0 = time.time()
    g, anc, _ = s2.load_state(ctx, run(state_before(x)))
    W, H = ctx.key_size
    I_key, _, _ = s2.load_key(run, W, H)
    key_png = run("key", "keyframe_aligned.png")
    I_key = I_key.to(d)
    _, D_key_now, _ = s2.render_np(ctx.key, g, ctx.pipe)
    view_key = vg.View.from_camera(ctx.key).to(d)
    sources = [{"rgb": I_key, "D": D_key_now, "view": view_key, "name": "key", "group": "key",
                "code": OWNER_CODE["key"]}]
    pool = prior_pool(ctx, run, g, x)
    chain = None
    if x == "cp":
        chain, f0_cam, w2c0, pd0, R_c, D_c = choose_chain(ctx, run, g, sources, pool)
        sources.append({"rgb": R_c, "D": D_c, "view": vg.View.from_camera(f0_cam).to(d), "name": "chain_start",
                        "group": CHAIN_PARENT, "code": OWNER_CODE["chain_start"]})
        f0_base = R_c
    else:
        f0_cam, w2c0, pd0, f0_base = ctx.key, ctx.w2c_key, ctx.pivot_depth, I_key
    params, halvings = arc_params(a, x), []
    last = a.arc_keep - 1
    for attempt in range(max(0, a.s3_halvings) + 1):
        w2cs, _, meta = mcp.arc_frames(w2c0, pd0, ctx.up, *params, s2.ARC_FRAMES)
        q = quick_shares(ctx, g, w2cs, sources, [1, last], pool)
        if q[last]["G"] > a.g_share_band[1] and attempt < a.s3_halvings:
            halvings.append({"params": list(params), "g_share_last": q[last]["G"], "k_share_frame1": q[1]["K"]})
            log(f"arc {ARC_NAME[x]} {params}: G share at frame {last} {100 * q[last]['G']:.1f}% > "
                f"{100 * a.g_share_band[1]:.0f}%: halved")
            params = halve(params)
            continue
        break
    cams = make_arc_cams(ctx, x, w2cs, f0_cam)
    subs = ("rgb_orig", "rgb_render", "rgb_anchor", "rgb_warp", "wvalid", "owner", "kev", "cls", "mask", "D0")
    for sub in subs:
        run.mk(x, "arc", sub)
    cls_seq, per, dmin = [], [], []
    key_cls = None
    for k, cam in enumerate(cams):
        r0, D0, _ = s2.render_np(cam, ctx.g0, ctx.pipe)
        r1, D1, A1 = s2.render_np(cam, g, ctx.pipe)
        srcs = frame_sources(sources, pool, cam, a.s3_prior_per_arc)
        rgb_w, valid, owner, winfo = warp_sources(srcs, D1, A1, vg.View.from_camera(cam).to(d),
                                                   tol_rel=a.warp_tol, edge_rel=a.warp_edge_rel,
                                                   stretch_px=a.warp_stretch_px)
        lut = torch.tensor([0] + [s["code"] for s in srcs], dtype=torch.int64, device=owner.device)
        ocode = lut[owner + 1]                          # owner code per pixel (OWNER_CODE; 0 = no source)
        cls = vm.warp_classes(valid, A1, a.ring_px, a.hole_px, a.k_alpha)
        base = torch.where(valid[None], rgb_w, r1)
        if k == 0:                                     # frame 0: kept whole (the key / the chain-start render)
            key_cls = vm.class_shares(cls)
            cls = torch.full(cls.shape, vm.K_CLS, dtype=torch.int8, device=cls.device)
            base = f0_base
        f = f"{k:05d}"
        s2.save_png(run(x, "arc", "rgb_orig", f + ".png"), r0)
        s2.save_png(run(x, "arc", "rgb_render", f + ".png"), r1)
        s2.save_png(run(x, "arc", "rgb_anchor", f + ".png"), base)
        s2.save_png(run(x, "arc", "rgb_warp", f + ".png"), rgb_w)
        s2.save_mask(run(x, "arc", "wvalid", f + ".png"), valid)
        Image.fromarray(ocode.cpu().numpy().astype(np.uint8)).save(run(x, "arc", "owner", f + ".png"))
        np.save(run(x, "arc", "kev", f + ".npy"), valid.half().cpu().numpy())
        np.save(run(x, "arc", "D0", f + ".npy"), D0.half().cpu().numpy())
        s2.save_cls(run(x, "arc", "cls", f + ".png"), cls)
        cls_seq.append(cls)
        Kc = cls == vm.K_CLS
        per.append({"frame": k, **vm.class_shares(cls), "warp": winfo,
                    "K_by_owner": {n: float((Kc & (ocode == c)).float().mean()) for n, c in OWNER_CODE.items()},
                    "overlap": {b: v for b, v in winfo["group_valid"].items() if b in ARC_IDS},
                    "warp_rgb_psnr_vs_render_on_valid": vm.psnr_on(rgb_w, r1, valid)})
        if bool((D0 > 0).any()):
            dmin.append(float(D0[D0 > 0].min()))
    cls_seq = torch.stack(cls_seq)
    M = vm.generate_masks(cls_seq, a.g_dilate)
    cls_seq, M = cls_seq.cpu(), M.cpu()
    for k in range(len(cams)):
        s2.save_mask(run(x, "arc", "mask", f"{k:05d}.png"), M[k])
        per[k]["generate_share"] = float(M[k].float().mean())
    g_last = per[last]["G"]
    lo_b, hi_b = a.g_share_band
    gate_ok, gate = vm.mask_gate(per, last, a.gate_k1, tuple(a.gate_g_band))
    gate["enabled"] = bool(a.gate)
    r = ctx.pivot_depth
    stats = {"arc": ARC_NAME[x], "arc_id": x, "frames": len(cams), "kept": a.arc_keep, "params_frame80": list(params),
             "params_requested": list(arc_params(a, x)), "halvings": halvings, "chain": chain,
             "k_source": "warp of I_key" + (" + chain-start fitted render" if x == "cp" else "") +
                         (f" + the {a.s3_prior_per_arc} nearest accepted targets of each earlier arc "
                          f"({len(pool)} in the pool)" if pool else ""),
             "k_earlier_share_mean_kept": float(np.mean([sum(v for n, v in p["K_by_owner"].items() if n in ARC_IDS)
                                                         for p in per[1:a.arc_keep]])),
             "state_before": state_before(x), "hole": a.hole, "per_frame": per,
             "frame0_classes_from_k_source": key_cls, "k_share_frame1": per[1]["K"],
             "g_share_last_kept": g_last, "g_share_band": [lo_b, hi_b], "g_share_in_band": lo_b <= g_last <= hi_b,
             "min_teacher_depth": min(dmin) if dmin else None, "min_depth_bar": 0.1 * r,
             "min_depth_ok": bool(dmin) and min(dmin) > 0.1 * r,
             "kept_share_mean_kept_frames": float((~M[:a.arc_keep]).float().mean()),
             "latent0_channel_generate_share": per[vm.latent_sample_frames(len(cams))[0]]["generate_share"],
             "latent_sample_frames": vm.latent_sample_frames(len(cams)), "gate": gate, "seconds": time.time() - t0}
    log(f"arc {ARC_NAME[x]} {list(params)}: K share frame 1 {100 * stats['k_share_frame1']:.1f}%, G share at frame "
        f"{last} {100 * g_last:.1f}% (band {lo_b}-{hi_b}), kept share "
        f"{100 * stats['kept_share_mean_kept_frames']:.1f}%, K from earlier arcs' targets "
        f"{100 * stats['k_earlier_share_mean_kept']:.1f}% of the pixels (mean, kept frames)")
    fovx, fovy, _, _ = ctx.key_fov
    dump(run(x, "arc", "cams.json"), {"fovx": fovx, "fovy": fovy, "width": W, "height": H, "params": list(params),
                                      "pivot_depth": pd0, "chain": chain,
                                      "frames": [{"w2c": np.asarray(w).tolist(), "name": c.image_name, **m}
                                                 for w, c, m in zip(w2cs, cams, meta)]})
    dump(run(x, "arc", "stats.json"), stats)
    masks_grid(ctx, run, x, cls_seq, stats, vace_edit)
    if a.gate and not gate_ok:
        raise SystemExit(f"[vse_s3_seq] FAIL-FAST GATE arc {ARC_NAME[x]}: {'; '.join(gate['reasons'])}. VACE not "
                         f"run; see {run(x, 'arc', 'grid_masks.jpg')} (--gate 0 overrides)")
    register_arc(ctx, run, x, fresh=True)
    acc = accepted_frames(ctx)
    vm.write_request(run(x, "arc", "vace_request.json"), "vace", vm.vace_request(
        len(cams), a.arc_keep, W, H, run(x, "arc", "rgb_anchor"), run(x, "arc", "mask"), run(x, "arc", "D0"),
        key_png, a.hole, run(x, "vace"), [0] + acc))
    fov = math.degrees(ctx.key_fov[0])
    items = []
    for k in acc:
        items.append({"image": run(x, "vace", "frames", f"{k:05d}.png"), "out": run(x, "moge_arc", f"e_{k:05d}.npy"),
                      "fov_x_deg": fov})
        items.append({"image": run(x, "arc", "rgb_orig", f"{k:05d}.png"), "out": run(x, "moge_arc", f"o_{k:05d}.npy"),
                      "fov_x_deg": fov})
    vm.write_request(run(x, "arc", "moge_request.json"), "moge",
                     vm.moge_request(items, run(x, "moge_arc", "done.json")))
    return {"g_share_last": g_last, "k_share_frame1": stats["k_share_frame1"], "params": list(params),
            "chain_start": None if chain is None else chain["start_frame"]}


def masks_grid(ctx, run, x, cls_seq, stats, vace_edit):
    a = ctx.args
    pick = np.linspace(0, a.arc_keep - 1, 5).round().astype(int).tolist()
    lohi = vace_edit.disparity_range(run(x, "arc", "D0")) if a.hole == "depth" else None
    pal = OWNER_PAL
    rows = []
    for k in pick:
        f = f"{k:05d}"
        t = s2.load_npy(run(x, "arc", "D0", f + ".npy"))
        lo, hi = s2.depth_range(t)
        rgb_im = vace_edit.load_rgb(run(x, "arc", "rgb_anchor", f + ".png"))
        hole = (vace_edit.depth_image(run(x, "arc", "D0", f + ".npy"), *lohi) if lohi else
                Image.new("RGB", rgb_im.size, (128, 128, 128)))
        mim = Image.open(run(x, "arc", "mask", f + ".png")).convert("L")
        own = np.asarray(Image.open(run(x, "arc", "owner", f + ".png"))).clip(0, len(pal) - 1)
        p = stats["per_frame"][k]
        ke = sum(v for n, v in p["K_by_owner"].items() if n in ARC_IDS)
        rows.append((f"frame {k}: K {100 * p['K']:.0f}% (earlier arcs {100 * ke:.0f}%) G {100 * p['G']:.0f}%",
                     [Image.open(run(x, "arc", "rgb_orig", f + ".png")).convert("RGB"),
                      Image.open(run(x, "arc", "rgb_render", f + ".png")).convert("RGB"),
                      Image.open(run(x, "arc", "rgb_warp", f + ".png")).convert("RGB"),
                      s2.gray_tile(s2.load_mask(run(x, "arc", "wvalid", f + ".png")).float()),
                      Image.fromarray(pal[own]), s2.cls_tile(cls_seq[k]), mim.convert("RGB"),
                      Image.composite(hole, rgb_im, mim), s2.dtile(t, lo, hi)]))
    gate = stats["gate"]
    s1.save_grid(run(x, "arc", "grid_masks.jpg"), rows, MASK_TITLES, a.grid_width,
                 header=f"S3 arc {ARC_NAME[x]} {stats['params_frame80']} (halvings {len(stats['halvings'])}"
                        f"{', chain start ' + str(stats['chain']['start_frame']) if stats['chain'] else ''}) masks, "
                        f"{a.hole} hole: K share frame 1 {100 * stats['k_share_frame1']:.1f}%, G share frame "
                        f"{a.arc_keep - 1} {100 * stats['g_share_last_kept']:.1f}%; gate "
                        f"{'PASS' if gate['pass'] else 'FAIL'}")


# ====================================================================== step: fit_<arc>
def step_fit(ctx, run, x):
    a, d = ctx.args, dev()
    t0 = time.time()
    key_st = torch.load(run("key", "state.pt"), map_location="cpu", weights_only=False)
    S = ctx.s3_S
    sigma = s2.sigma_of_meta(key_st["meta"])
    W, H = ctx.key_size
    cams = ctx.s3_cams[x]
    acc = accepted_frames(ctx)
    g_prev, _, _ = s2.load_state(ctx, run(state_before(x)))
    frames = []
    for k in acc:
        cam = cams[k]
        f = f"{k:05d}"
        vace = s2.load_img(run(x, "vace", "frames", f + ".png"), (W, H)).to(d)
        cls = s2.load_cls(run(x, "arc", "cls", f + ".png")).to(d)
        M = s2.load_mask(run(x, "arc", "mask", f + ".png")).to(d)
        valid = s2.load_mask(run(x, "arc", "wvalid", f + ".png")).to(d)
        _, D_anc, _ = s2.render_np(cam, g_prev, ctx.pipe)
        rgb = s2.load_img(run(x, "arc", "rgb_anchor", f + ".png"), (W, H)).to(d)
        K = cls == vm.K_CLS
        target, pinfo = vm.paste_back(vace, rgb, M, a.ring_px, a.feather_px, blend=M & ~K)
        k_share = float(K.float().mean())
        frames.append({"k": k, "cam": cam, "target": target, "cls": cls, "M": M, "vace": vace, "rgb": rgb,
                       "valid": valid, "D0": ctx.teacher.get(cam.image_name, d)["D0"], "D_anc": D_anc, "K": K,
                       "M_e": s2.load_npy(run(x, "moge_arc", f"e_{f}.npy")).to(d),
                       "M_o": s2.load_npy(run(x, "moge_arc", f"o_{f}.npy")).to(d), "paste": pinfo,
                       "k_share": k_share, "kept_share": float((~M).float().mean()),
                       "accepted": k_share >= a.accept_k_share})
    D_hats, dinfo = vmo.arc_depth(frames, sigma, a.sigma_k, a.cg_min_px, align=a.moge_align == "affine",
                                  near_max=s2.near_max_of(ctx),
                                  detrend_edges=s2.band_edges(ctx) if a.key_detrend else None)
    log(f"arc {ARC_NAME[x]} depth: {json.dumps({k: v for k, v in dinfo.items() if k != 'per_frame'})}")
    views = [vg.View.from_camera(f["cam"]).to(d) for f in frames]
    for i, f in enumerate(frames):
        f["D_hat"], f["U"] = D_hats[i], None
        if D_hats[i] is None:
            continue
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(frames) and D_hats[j] is not None]
        if nb and a.dhat_u == "warp":
            f["U"], _ = vg.reproject_consistency(D_hats[i], views[i], [D_hats[j] for j in nb], [views[j] for j in nb],
                                                 tol_rel=a.dhat_u_tol)
    key_t, _ = key_target_of(ctx, run, a.key_weight)
    targets, per, cur_acc = [key_t], [], []
    for sub in ("targets", "weight", "dhat", "U", "dmask", "heldout"):  # a rerun never replays the last run's files
        shutil.rmtree(run(x, "arc_fit", sub), ignore_errors=True)
        run.mk(x, "arc_fit", sub)
    for f in frames:
        Wm = weight_map(f["cls"], f["valid"], f["U"], f["D_hat"], a.w_b, a.w_k, a.w_b_valid)
        G, B = f["cls"] == vm.G_CLS, f["cls"] == vm.B_CLS
        Dm = (G & (f["D_hat"] > 0)) if f["D_hat"] is not None else None
        f["W"], f["D_mask"] = Wm, Dm
        n = f"{f['k']:05d}"
        s2.save_png(run(x, "arc_fit", "targets", n + ".png"), f["target"])
        np.save(run(x, "arc_fit", "weight", n + ".npy"), Wm.half().cpu().numpy())
        if f["D_hat"] is not None:
            np.save(run(x, "arc_fit", "dhat", n + ".npy"), f["D_hat"].float().cpu().numpy())
            s2.save_mask(run(x, "arc_fit", "dmask", n + ".png"), Dm)
            if f["U"] is not None:
                np.save(run(x, "arc_fit", "U", n + ".npy"), f["U"].half().cpu().numpy())
        per.append({"frame": f["k"], "accepted": f["accepted"], "k_share": f["k_share"], "kept_share": f["kept_share"],
                    "G_share": float(G.float().mean()), "B_share": float(B.float().mean()),
                    "B_key_visible_share": float((B & f["valid"]).float().mean()),
                    "weight_share_K_B_G": [float((Wm * c).sum() / Wm.sum().clamp_min(1e-9))
                                           for c in (f["K"].float(), B.float(), G.float())],
                    "paste": f["paste"], "L_d_px": int(Dm.sum()) if Dm is not None else 0})
        if not f["accepted"]:
            continue
        cur_acc.append(f["k"])
        f["cam"].original_image = f["target"].float().cpu()
        targets.append({"cam": f["cam"], "rgb": f["target"].half().cpu(), "name": f["cam"].image_name, "kind": "arc",
                        "group": x, "W": Wm.cpu(), "D_hat": None if f["D_hat"] is None else f["D_hat"].cpu(),
                        "D_mask": None if Dm is None else Dm.cpu(), "U": None if f["U"] is None else f["U"].cpu()})
    earlier = list(ARC_IDS[:ARC_IDS.index(x)])
    acc_of = {b: json.load(open(run(b, "arc_fit", "metrics.json")))["accepted"] for b in earlier}
    n_rep = 0
    for b in earlier:
        tb = arc_targets_from_files(ctx, run, b, acc_of[b])
        targets += tb
        n_rep += len(tb)
    log(f"arc {ARC_NAME[x]}: {len(cur_acc)}/{len(frames)} frames accepted; replay {n_rep} targets of {earlier}")
    present = [b for b in earlier if acc_of[b]]
    st_x = json.load(open(run(x, "arc", "stats.json")))["per_frame"]
    overlap = {b: float(np.mean([st_x[k].get("overlap", {}).get(b, 0.0) for k in cur_acc])) if cur_acc else 0.0
               for b in present}
    floor_arcs = {prev_of(x)} | ({CHAIN_PARENT} if x == "cp" else set())
    groups = fit_groups(x, cur_acc, present, a.s3_p_replay, overlap, floor_arcs, a.s3_replay_floor)
    log(f"arc {ARC_NAME[x]}: replay overlap {json.dumps(overlap)} -> groups {json.dumps(groups)}")
    seed_ks = {int(v) for v in a.arc_seed_frames.split(",") if v.strip()}
    seeds, seed_info = [], {}
    for f, v in zip(frames, views):
        if f["k"] in seed_ks and f["D_hat"] is not None and f["accepted"]:
            sd, n = s2.seeds_from(v, f["D_hat"], f["D_anc"], f["D_mask"], f["target"], S, a, float(sigma))
            seeds.append(sd)
            seed_info[f["k"]] = n
    seed = s2.cat_seeds(seeds)
    grid_targets(ctx, run, x, frames, dinfo)
    del g_prev, frames
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    g, anc, _ = s2.load_state(ctx, run(state_before(x)), seed=seed)
    stats = s1.fit(ctx, g, anc, targets, a.arc_iters, priors=True, support=S, xyz_lr0=a.s2_xyz_lr0,
                   xyz_decay=a.s2_xyz_lr_decay, p_key=a.arc_p_key, time_limit=a.arc_time_s,
                   tag=f"[S3 arc {ARC_NAME[x]}]", prior_cams=ctx.prior_cams, lambda_d=a.lambda_d,
                   d_ramp_frac=a.d_ramp_frac, s_xyz_mult=a.s2_s_xyz_mult if S is not None else 1.0,
                   anc_extra="s2_q0_soft", anc_extra_weight=a.q0_soft_weight,
                   color_lr=s2.color_lr(a, a.arc_dc_lr, a.arc_rest_lr_mult), prune_until=s2.prune_until(a, a.arc_iters),
                   prune_until_time=s2.prune_until_time(a, a.arc_time_s), groups=groups,
                   budget_rows=int(a.budget_frac * ctx.g0._xyz.shape[0]))
    check = s2.locked_rows_check(key_st, g)
    log(f"locked rows vs key state: {json.dumps(check)}")
    s2.save_state(run(x, "arc_fit", "state.pt"), g, anc, {"S": key_st["meta"]["S"], "sigma": float(sigma),
                                                          "sigma_bands": key_st["meta"].get("sigma_bands")})
    del targets
    # replay PSNR of every target set so far (from the files, never rewritten)
    sets = replay_sets(ctx, run, {**acc_of, x: cur_acc})
    replay = {s: set_psnr(ctx, g, ts) for s, ts in sets.items()}
    log(f"replay PSNR after {ARC_NAME[x]}: " + ", ".join(f"{s} {s1.fmt(v['psnr_supervised'], 2)} (G "
                                                         f"{s1.fmt(v['psnr_G'], 2)})" for s, v in replay.items()))
    ev, maps = heldout_eval(ctx, g, S, run(x, "arc_fit", "heldout"))
    ev0 = json.load(open(run("prep", "heldout.json")))["original"]
    exc = excesses(ev, ev0)
    last_k = cur_acc[-1] if cur_acc else acc[-1]
    with torch.no_grad():
        s2.save_png(run(x, "arc_fit", "fan_last.png"), s2.render_np(cams[last_k], g, ctx.pipe)[0])
    grid_arc(ctx, run, x, g, set(cur_acc))
    views_grid(ctx, run, x, maps, exc)
    res = {"step": f"S3 arc {ARC_NAME[x]} fit", "arc_id": x, "frames": per, "accepted": cur_acc,
           "fan_last_frame": last_k, "arc_depth": dinfo, "seeds": seed_info, "replayed_arcs": earlier,
           "replayed_targets": n_rep, "groups": groups, "replay_overlap": overlap, "key_weight": a.key_weight,
           "w_b_valid": a.w_b_valid, "arc_time_s": a.arc_time_s, "rows_original": int(ctx.g0._xyz.shape[0]),
           "rows_end": int(g._xyz.shape[0]), "rows_over_original": g._xyz.shape[0] / ctx.g0._xyz.shape[0],
           "fit": stats, "locked_rows_check": check, "replay": replay, "heldout": ev, "excess": exc,
           "anchor": anc.summary(), "seconds": time.time() - t0}
    dump(run(x, "arc_fit", "metrics.json"), res)
    return {"accepted": len(cur_acc), "locked_equal": check.get("all_equal"),
            "replay_supervised": {s: v["psnr_supervised"] for s, v in replay.items()}}


def grid_targets(ctx, run, x, frames, dinfo):
    a = ctx.args
    pick = [f for f in frames if f["k"] in (1, 13, 29, 45, 61)] or frames[:5]
    sg, bg = dinfo["s_global"], dinfo["b_global"]
    rows = []
    for f in pick:
        lo, hi = s2.depth_range(f["D0"].cpu())
        Dh = f["D_hat"] if f["D_hat"] is not None else torch.zeros_like(f["D0"])
        u = f["U"] if f["U"] is not None else torch.zeros_like(f["D0"])
        Me = f.get("M_e_al", f["M_e"])
        me = torch.where(Me > 0, sg * Me + bg, torch.zeros_like(Me))
        mo = torch.where(f["M_o"] > 0, sg * f["M_o"] + bg, torch.zeros_like(f["M_o"]))
        rows.append((f"frame {f['k']} (K share {100 * f['k_share']:.0f}%, "
                     f"{'accepted' if f['accepted'] else 'rejected'})",
                     [s1._pil_rgb(f["vace"].cpu()), s1._pil_rgb(f["rgb"].cpu()), s1._pil_rgb(f["target"].cpu()),
                      s2.gray_tile(f["W"], 0, 1), s2.dtile(f["D0"], lo, hi), s2.dtile(me, lo, hi),
                      s2.dtile(mo, lo, hi), s2.dtile(Dh, lo, hi), s2.gray_tile(u, 0, 1)]))
    s1.save_grid(run(x, "arc_fit", "grid_targets.jpg"), rows, TARGET_TITLES, a.grid_width,
                 header=f"S3 arc {ARC_NAME[x]} candidate frames (accepted = K share >= {a.accept_k_share:g}); arc "
                        f"depth {dinfo['mode']}, gate {'pass' if dinfo['gate_pass'] else 'FAIL'}; w_b "
                        f"{a.w_b:g}, key-visible B {a.w_b_valid:g}, K {a.w_k:g}")


@torch.no_grad()
def grid_arc(ctx, run, x, g, acc):
    a = ctx.args
    cams = ctx.s3_cams[x]
    W, H = ctx.key_size
    rows = []
    for k in GRID_ARC_FRAMES:
        if k >= a.arc_keep:
            continue
        cam = cams[k]
        f = f"{k:05d}"
        D0 = s2.load_npy(run(x, "arc", "D0", f + ".npy"))
        lo, hi = s2.depth_range(D0)
        r1, D1, _ = s2.render_np(cam, g, ctx.pipe)
        p = run(x, "arc_fit", "targets", f + ".png")
        tgt = s2.load_img(p) if os.path.exists(p) else s2.load_img(run(x, "arc", "rgb_anchor", f + ".png"))
        p = run(x, "arc_fit", "dhat", f + ".npy")
        Dh = s2.load_npy(p) if os.path.exists(p) else torch.zeros_like(D0)
        label = f"frame {k}" + ("" if k == 0 or k in acc else " (not a target)")
        rows.append((label, [s1._pil_rgb(s2.load_img(run(x, "arc", "rgb_orig", f + ".png"))),
                             s1._pil_rgb(s2.load_img(run(x, "arc", "rgb_anchor", f + ".png"))),
                             s2.gray_tile(s2.load_npy(run(x, "arc", "kev", f + ".npy")), 0, 1, "viridis"),
                             s2.cls_tile(s2.load_cls(run(x, "arc", "cls", f + ".png"))),
                             s1._pil_rgb(s2.load_img(run(x, "vace", "frames", f + ".png"), (W, H))),
                             s1._pil_rgb(tgt), s2.dtile(D0, lo, hi), s2.dtile(Dh, lo, hi), s1._pil_rgb(r1.cpu()),
                             s2.dtile(D1, lo, hi)]))
    s1.save_grid(run(x, "arc_fit", "grid_arc.jpg"), rows, ARC_TITLES, a.grid_width,
                 header=f"S3 arc {ARC_NAME[x]} ({a.hole} hole): frames 0 to 61, {len(acc)} accepted targets")


def views_grid(ctx, run, x, maps, exc):
    a = ctx.args
    _, _, gcams, filler = eval_cams(ctx)
    fill = {c.image_name for c in filler}
    rows = []
    for i, cam in enumerate(gcams + filler):
        n = cam.image_name
        t = ctx.teacher.get(n, "cpu")
        lo, hi = s2.depth_range(t["D0"])
        fm = maps[n]
        p = run("prep", "heldout_orig", f"{i:02d}.png")
        orig = s2.load_img(p) if os.path.exists(p) else orig_render(ctx, cam)
        rows.append((n + (" (prior camera, not held out)" if n in fill else ""),
                     [s1._pil_rgb(orig), s1._pil_rgb(fm["rgb"]), s2.dtile(t["D0"], lo, hi), s2.dtile(fm["D"], lo, hi),
                      s2.gray_tile(fm["rel"].clamp(max=0.05), 0, 0.05, "magma"), s1.outlier_tile(fm["outl"])]))
    s1.save_grid(run(x, "arc_fit", "grid_views.jpg"), rows, VIEW_TITLES, a.grid_width,
                 header=f"S3 held-out views after arc {ARC_NAME[x]}: unchanged outliers excess "
                        f"{s1.fmt(exc['unchanged_outliers_excess'], 2, True)}, floater excess "
                        f"{s1.fmt(exc['floater_mass_excess'], 2, True)}, L_fs violation "
                        f"{s1.fmt(exc['fs_violation_share'], 2, True)}, probe alpha excess "
                        f"{s1.fmt(exc['probe_alpha_excess'], 2, True)}; PSNR vs original (change, not quality) "
                        f"train {s1.fmt(exc['heldout_psnr_vs_original_train'], 1)} / probe "
                        f"{s1.fmt(exc['heldout_psnr_vs_original_probe'], 1)} dB")


# ====================================================================== step: eval
def arc_file_metrics(ctx, run, x):
    """S2 metrics of arc x from its files: raw VACE kept PSNR (frames 1..kept-1 pooled; frame 0 apart), seam ratios
    (accepted targets, frame 0 = the kept base, vs the GW render), raw VACE seam."""
    a = ctx.args
    W, H = ctx.key_size
    fm = json.load(open(run(x, "arc_fit", "metrics.json")))
    st = json.load(open(run(x, "arc", "stats.json")))
    se, cnt, kept0 = 0.0, 0, None
    for k in range(a.arc_keep):
        M = s2.load_mask(run(x, "arc", "mask", f"{k:05d}.png"))
        if not bool((~M).any()):
            continue
        xi = s2.load_img(run(x, "arc", "rgb_anchor", f"{k:05d}.png"))
        yi = s2.load_img(run(x, "vace", "frames", f"{k:05d}.png"), (W, H))
        if k == 0:
            kept0 = vm.psnr_on(xi, yi, ~M)
            continue
        s_, n_ = vm.sq_err_sum(xi, yi, ~M)
        se, cnt = se + s_, cnt + n_
    acc = [0] + fm["accepted"]
    tseq = [s2.load_img(run(x, "arc", "rgb_anchor", "00000.png"))] + \
        [s2.load_img(run(x, "arc_fit", "targets", f"{k:05d}.png")) for k in fm["accepted"]]
    rseq = [s2.load_img(run(x, "arc", "rgb_orig", f"{k:05d}.png")) for k in acc]
    seam = vm.seam_ratios(tseq, rseq)
    vseq = [s2.load_img(run(x, "vace", "frames", f"{k:05d}.png"), (W, H)) for k in range(a.arc_keep)]
    oseq = [s2.load_img(run(x, "arc", "rgb_orig", f"{k:05d}.png")) for k in range(a.arc_keep)]
    seam_raw = vm.seam_ratios(vseq, oseq)
    lo_b, hi_b = st["g_share_band"]
    return {"arc": ARC_NAME[x], "params_frame80": st["params_frame80"], "halvings": len(st["halvings"]),
            "chain": st.get("chain"), "k_share_frame1": st["k_share_frame1"],
            "g_share_last_kept": st["g_share_last_kept"], "g_share_in_band": lo_b <= st["g_share_last_kept"] <= hi_b,
            "vace_kept_psnr_db": pool_psnr(se, cnt), "vace_kept_psnr_frame0_db": kept0,
            "seam_ratio_accepted_mean": float(np.mean(seam)) if seam else None,
            "seam_ratio_raw_vace_mean": float(np.mean(seam_raw)) if seam_raw else None,
            "accepted": len(fm["accepted"]), "arc_depth_mode": fm["arc_depth"]["mode"],
            "arc_depth_gate_pass": fm["arc_depth"]["gate_pass"], "fit_iterations": fm["fit"]["iterations"],
            "fit_seconds": fm["fit"]["seconds"], "rows_over_original": fm.get("rows_over_original"),
            "k_earlier_share_mean_kept": st.get("k_earlier_share_mean_kept"), "replay_groups": fm.get("groups"),
            "locked_rows_bit_identical": bool(fm["locked_rows_check"].get("all_equal")), **fm["excess"]}


def step_eval(ctx, run):
    a = ctx.args
    t0 = time.time()
    prep = json.load(open(run("prep", "s3_prep.json")))
    per_arc = {x: arc_file_metrics(ctx, run, x) for x in ARC_IDS}
    # replay table psnr[set][after]; the key row's own value = the key state
    psnr = {"key": {"key": prep["replay_key"]["psnr_supervised"]}}
    psnr_all = {"key": {"key": prep["replay_key"]["psnr_all"]}}
    psnr_g = {}
    for x in ARC_IDS:
        rep = json.load(open(run(x, "arc_fit", "metrics.json")))["replay"]
        for s, v in rep.items():
            psnr.setdefault(s, {})[x] = v["psnr_supervised"]
            psnr_all.setdefault(s, {})[x] = v["psnr_all"]
            if v.get("psnr_G") is not None:
                psnr_g.setdefault(s, {})[x] = v["psnr_G"]
    drops, worst = replay_drops(psnr)
    drops_all, worst_all = replay_drops(psnr_all)
    drops_g, worst_g = replay_drops(psnr_g)
    worst_bar = max([v for v in (worst, worst_g) if v is not None], default=None)
    fit_hp = json.load(open(run(ARC_IDS[0], "arc_fit", "metrics.json")))
    key_base = psnr["key"]["key"]
    key_after_first = psnr["key"].get(ARC_IDS[0])
    key_after_last = psnr["key"].get(ARC_IDS[-1])
    fs_all = [per_arc[x]["fs_violation_excess"] for x in ARC_IDS if per_arc[x]["fs_violation_excess"] is not None]
    ae_all = [per_arc[x]["probe_alpha_excess"] for x in ARC_IDS if per_arc[x]["probe_alpha_excess"] is not None]

    def all_arcs(key, cond):
        return all(per_arc[x][key] is not None and cond(per_arc[x][key]) for x in ARC_IDS)
    res = {"step": "S3 eval", "hole": a.hole, "arcs": per_arc, "replay_psnr_supervised": psnr,
           "replay_psnr_all": psnr_all, "replay_drop_db": drops, "replay_drop_max_db": worst,
           "replay_drop_all_px_db": drops_all, "replay_drop_all_px_max_db": worst_all,
           "replay_psnr_G": psnr_g, "replay_drop_G_db": drops_g, "replay_drop_G_max_db": worst_g,
           "key_drop_settings": {"key_weight": fit_hp.get("key_weight"), "w_b_valid": fit_hp.get("w_b_valid"),
                                 "arc_time_s": fit_hp.get("arc_time_s"), "arc_p_key": a.arc_p_key,
                                 "s2c": "key_weight 2, w_b_valid n/a (B = w_b 0.25), arc_time_s 420"},
           "s2_key_drop_first_arc_db": None if key_after_first is None else key_base - key_after_first,
           "s2_key_drop_last_arc_db": None if key_after_last is None else key_base - key_after_last,
           "fs_violation_excess_max": max(fs_all) if fs_all else None,
           "probe_alpha_excess_max": max(ae_all) if ae_all else None, "prep_excess_key": prep.get("excess_key")}
    res["pass"] = {
        f"replay_drop_le_{a.pass_replay_drop:g}": worst_bar is not None and worst_bar <= a.pass_replay_drop,
        f"fs_violation_le_{100 * a.pass_fs_viol:g}pct": bool(fs_all) and max(fs_all) <= a.pass_fs_viol,
        f"probe_alpha_excess_le_{100 * a.pass_alpha_excess:g}pct": bool(ae_all) and max(ae_all) <= a.pass_alpha_excess,
        "vace_kept_psnr_ge_30_all_arcs": all_arcs("vace_kept_psnr_db", lambda v: v >= a.pass_vace_k_psnr),
        "seam_le_1.0_all_arcs": all_arcs("seam_ratio_accepted_mean", lambda v: v <= a.pass_seam),
        "g_share_in_band_all_arcs": all(per_arc[x]["g_share_in_band"] for x in ARC_IDS),
        "locked_rows_bit_identical_all_arcs": all(per_arc[x]["locked_rows_bit_identical"] for x in ARC_IDS),
        "unchanged_outliers_excess_le_3pct_all_arcs": all_arcs("unchanged_outliers_excess", lambda v: v <= 0.03),
        "floater_mass_excess_le_1pct_all_arcs": all_arcs("floater_mass_excess", lambda v: v <= 0.01)}
    res["s2_bars_info"] = {"key_drop_le_0.3_after_first_arc": res["s2_key_drop_first_arc_db"] is not None and
                           res["s2_key_drop_first_arc_db"] <= a.pass_key_drop}
    fan_grid(ctx, run)
    progress_grid(ctx, run)
    res["seconds"] = time.time() - t0
    dump(run("metrics.json"), res)
    log(f"S3 pass: {json.dumps(res['pass'])}")
    log(f"replay drops (dB): supervised {json.dumps(drops)}; G pixels {json.dumps(drops_g)}")
    return res["pass"]


@torch.no_grad()
def fan_grid(ctx, run):
    """grid_fan.jpg: K0 + the last accepted frame of each arc x FAN_TITLES."""
    a = ctx.args
    W, H = ctx.key_size
    g_last, _, _ = s2.load_state(ctx, run(last_state(run)[0]))
    I_key, _, _ = s2.load_key(run, W, H)
    rows = [("K0 (key)", [s1._pil_rgb(I_key),
                          s1._pil_rgb(s2.load_img(run(ARC_IDS[0], "vace", "frames", "00000.png"), (W, H))),
                          s1._pil_rgb(I_key), s1._pil_rgb(s2.load_img(run("prep", "key_render.png"))),
                          s1._pil_rgb(s2.render_np(ctx.key, g_last, ctx.pipe)[0].cpu())])]
    for x in ARC_IDS:
        fm = json.load(open(run(x, "arc_fit", "metrics.json")))
        k = fm["fan_last_frame"]
        f = f"{k:05d}"
        pin = run(x, "vace", "input", f + ".png")
        if os.path.exists(pin):
            vin = s2.load_img(pin, (W, H))
        else:                                       # no VACE input saved (dry run): base with a grey hole
            M = s2.load_mask(run(x, "arc", "mask", f + ".png"))
            vin = torch.where(M[None], torch.full((3, H, W), 0.5), s2.load_img(run(x, "arc", "rgb_anchor", f + ".png")))
        p = run(x, "arc_fit", "targets", f + ".png")
        tgt = s2.load_img(p) if os.path.exists(p) else torch.zeros(3, H, W)
        rows.append((f"{ARC_NAME[x]} frame {k}",
                     [s1._pil_rgb(vin), s1._pil_rgb(s2.load_img(run(x, "vace", "frames", f + ".png"), (W, H))),
                      s1._pil_rgb(tgt), s1._pil_rgb(s2.load_img(run(x, "arc_fit", "fan_last.png"))),
                      s1._pil_rgb(s2.render_np(ctx.s3_cams[x][k], g_last, ctx.pipe)[0].cpu())]))
    s1.save_grid(run("grid_fan.jpg"), rows, FAN_TITLES, a.grid_width,
                 header="S3 key fan + chained arc: K0 and the last accepted frame of each arc (H+, H-, U, C+)")


def progress_grid(ctx, run):
    """grid_progress.jpg: the same held-out views (3 training cameras + 2 probes) after every step."""
    a = ctx.args
    _, _, gcams, filler = eval_cams(ctx)
    cols = [("Original GW", run("prep", "heldout_orig")), ("after key fit (S2c key)", run("prep", "heldout_key"))] + \
        [(f"after {ARC_NAME[x]} fit", run(x, "arc_fit", "heldout")) for x in ARC_IDS]
    rows = []
    for i, cam in enumerate(gcams + filler):
        tiles = []
        for _, dd in cols:
            p = os.path.join(dd, f"{i:02d}.png")
            tiles.append(s1._pil_rgb(s2.load_img(p)) if os.path.exists(p) else
                         s1._pil_rgb(torch.zeros(3, cam.image_height, cam.image_width)))
        rows.append((cam.image_name, tiles))
    s1.save_grid(run("grid_progress.jpg"), rows, [c for c, _ in cols], a.grid_width,
                 header="S3 progress: the same held-out views (training cameras held out of the prior, held-out "
                        "probes) after each step; views far from the key are covered only by later arcs / keys")


FUNCS = {"prep": step_prep, "eval": step_eval,
         **{f"render_{x}": (lambda ctx, run, x=x: step_render(ctx, run, x)) for x in ARC_IDS},
         **{f"fit_{x}": (lambda ctx, run, x=x: step_fit(ctx, run, x)) for x in ARC_IDS}}


# ====================================================================== chain bookkeeping (as vse_s2.py, S3 steps)
FP_IGNORE = {"cmd", "force", "run", "reuse_unchecked", "quiet", "grid_width"}
FP_PREP = s2.FP_PREP | {"reuse_from", "reuse_psnr_tol"}
FP_RENDER = s2.FP_ARC_RENDER | {"s3_halvings"}
FP_FIT = s2.FP_ARC_FIT | S3_FIT_SHARED | {"s3_p_replay", "s3_replay_floor", "w_b_valid"}
# max_eval_train picks the held-out cameras of prep's baselines and of every fit's held-out metrics: prep owns it
# (not in FP_EVAL), so a change reruns prep and everything after it
FP_EVAL = (s2.FP_EVAL - {"max_eval_train"}) | {"pass_replay_drop", "pass_fs_viol", "pass_alpha_excess",
                                               "pass_key_drop"}
FP_ARC = {f"render_{x}": {ARC_FLAG[x]} | ({"chain_k_share"} if x == "cp" else set()) |
          ({"s3_prior_per_arc"} if x != ARC_IDS[0] else set()) for x in ARC_IDS}   # the first arc has no earlier one


def step_args(args, c):
    """{flag: value} of the flags step c depends on. prep owns every flag no other set names (the key flags it
    checks against the source); every render step owns FP_RENDER + its own arc flag; every fit step FP_FIT."""
    allv = {k: s2._jsonable(v) for k, v in vars(args).items() if k not in FP_IGNORE and not k.startswith("_")}
    arc_flags = set().union(*FP_ARC.values())
    if c == "prep":
        own = set(allv) - FP_RENDER - FP_FIT - FP_EVAL - arc_flags
    elif c.startswith("render_"):
        own = FP_RENDER | FP_ARC[c]
    elif c.startswith("fit_"):
        own = FP_FIT
    else:
        own = FP_EVAL
    return {k: allv.get(k) for k in sorted(own)}


def write_step_args(run, args, c):
    os.makedirs(run("args"), exist_ok=True)
    with open(run("args", f"{c}.json"), "w") as f:
        json.dump(step_args(args, c), f, indent=1, sort_keys=True)


# new flags whose defaults are the old behaviour, filled into records that lack them (see vse_s2.LEGACY_FLAGS)
LEGACY_FLAGS = {**{f"fit_{x}": s2.GROWTH_DEFAULTS for x in ARC_IDS}}


def stale_step(run, args):
    """First step whose done-file exists but whose recorded flags differ from args (or were never recorded). Only flags
    present in both records are compared, after filling LEGACY_FLAGS into the old one (as vse_s3.stale_step)."""
    for c in STEPS:
        if not os.path.exists(run(DONE[c])):
            continue
        p = run("args", f"{c}.json")
        now = step_args(args, c)
        if not os.path.exists(p):
            return c, {"<no args record>": [None, "rerun"]}
        old = json.load(open(p))
        old = {**{k: v for k, v in LEGACY_FLAGS.get(c, {}).items() if k in now}, **old}
        diff = {k: [old[k], now[k]] for k in sorted(set(old) & set(now)) if old[k] != now[k]}
        if diff:
            return c, diff
    return None, {}


def invalidate_from(run, done_file):
    gone = []
    for p in CHAIN[CHAIN.index(done_file):]:
        if os.path.exists(run(p)):
            os.remove(run(p))
            gone.append(p)
    return gone


def invalidate_stale(run, args):
    c, diff = stale_step(run, args)
    if c is not None:
        log(f"flags of {c} changed since its outputs were made: {json.dumps(diff)}; rerunning from {c}")
        invalidate_from(run, DONE[c])
    return c, diff


def invalidate_after(run, c):
    i = CHAIN.index(DONE[c])
    gone = invalidate_from(run, CHAIN[i + 1]) if i + 1 < len(CHAIN) else []
    if gone:
        log(f"{c} reruns: downstream done-files removed {gone}")
    return gone


def parse_cmds(cmd):
    cmds = [c.strip() for c in cmd.split(",") if c.strip()]
    bad = [c for c in cmds if c not in STEPS]
    if bad or not cmds:
        raise SystemExit(f"unknown / empty steps {bad}; choose from {STEPS}")
    return [c for c in STEPS if c in cmds]


def run_steps(ctx, run, cmds):
    out = {}
    if not ctx.args.force:
        invalidate_stale(run, ctx.args)
    for c in cmds:
        if os.path.exists(run(DONE[c])) and not ctx.args.force:
            log(f"skip {c}: {run(DONE[c])} exists")
            continue
        i = CHAIN.index(DONE[c])
        miss = [p for p in CHAIN[:i] if not os.path.exists(run(p))]
        if miss:
            raise SystemExit(f"{c} needs {miss} in {run.root}")
        invalidate_after(run, c)
        t = time.time()
        out[c] = FUNCS[c](ctx, run)
        write_step_args(run, ctx.args, c)
        s2.update_timing(run, c, time.time() - t)
        log(f"{c} done in {time.time() - t:.0f} s: {out[c]}")
    return out


def main():
    from beags.common import parse_args
    dataset, pipe, opt, args = parse_args("VSE smoke S3 (sequential)", add_args)
    if args.k_source != "warp":
        raise SystemExit("S3 uses the warp K source only (the anchor K source failed its gate in S2c)")
    args.run = args.run or f"output/editing/vse/mip360_kitchen/s3/seq_{args.hole}"
    run = s2.Run(args.run)
    os.makedirs(run.root, exist_ok=True)
    if args.cmd.strip() == "check_args":
        c, diff = invalidate_stale(run, args)
        log(f"check_args: {'all recorded flags match' if c is None else f'{c} and later steps invalidated'}")
        return
    cmds = parse_cmds(args.cmd)
    if not args.force:
        invalidate_stale(run, args)
    todo = [c for c in cmds if args.force or not os.path.exists(run(DONE[c]))]
    if not todo:
        log(f"nothing to do: {cmds} done in {run.root}")
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ctx = s2.make_ctx(dataset, pipe, opt, args, teacher=True)
    init_s3(ctx, run)
    run_steps(ctx, run, cmds)
    if torch.cuda.is_available():
        log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")


if __name__ == "__main__":
    main()
