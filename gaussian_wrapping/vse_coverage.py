"""VSE coverage, rung 0 of docs/vse/global_edit_plan.md (critique change 2): is the far-view glitter of a fitted state
in space an edited image covers (C_E = 1: a warp target can correct it, no generator needed) or in space no edited
image covers (C_E = 0: a generator has to fill it)? GPU (one debug job, slurm/vse_coverage.sh). Nothing in the run
dir is changed; everything goes to --out.

E (edited set) from an S3 run dir:
  - the key K0: the aligned key image (S2 key/keyframe_aligned.png, its alignment-valid pixels) at K0's pose. Source
    depth: D0 of the ORIGINAL GW model at K0, replaced by the key's MoGe differential depth D_key (S2 key/depth.pt)
    where it is > 0 on Cg only (--key_s_depth dkey_cg, default; as vse_s3.key_source under --cov_depth d0: off Cg,
    D_key - D0 is MoGe noise and D0 is the more reliable depth); dkey_s = on the whole teacher S mask at K0 (rays
    through the dilated S envelope that hit surfaces outside S get a noisy depth); d0 = D0 everywhere;
  - every accepted stored arc target (targets/<arc>/rgb + index.json; --arcs, default every arc with stored targets).
    Source depth: D0 of the original model at that camera (--arc_s_depth d0, default; dhat = the stored MoGe D_hat
    on S & D_mask (targets/<arc>/dmask) where > 0, as vse_s3.d0_target's own-depth pixels: the stored D_hat is dense,
    D_mask is where it is the trained depth). Usable pixels: L_gen weight > 0 (targets/<arc>/w); weight-0 pixels hold
    the anchor render, not edited colour (vse_s3 anchor_colour), so they are not edited content (as
    step_chain_render's sources).
  The fitted model's depth is never used (it carries the streaks).

C_E at an evaluation camera: vse_masks.warp_multi of E onto the camera's D0 (original model; teacher D0, which is 0
where A0 < 0.5) with A_tgt = 1, so no rendered-alpha gate beyond D0 > 0. Priority: the key first, then the sources
nearest the camera (vse_s3.source_order; --max_sources cuts to the key + the nearest N). Warp tolerances are vse_s2 /
vse_s3's (--warp_tol, --warp_edge_rel, --warp_stretch_px, --z_tol_rel). A seen-only pixel: some source's backward
test sees its point, but no warp is valid there (stretched, depth edge). It is not covered (C_E = 0), but a rung-2
warp target with vse_s3 --seen_colour edited takes the backward-sampled edited colour there, so it needs no generator
either: seen = covered + seen-only.

Cameras: the held-out training cameras split near (<= --near_deg) / far (>= --far_deg) by angle to K0 exactly as
vse_streak_eval (between: not scored); with --orbit_stride N > 0 also every N-th frame of the orbit path (--key_path,
the VACE orbit; 'orbit/<k>') split the same way (sets orbit_near / orbit_far).

Metrics per camera and set:
  coverage   covered share of the D0-valid pixels (all / outside S), seen-only share, which arc supplies the colour
  per model (--model name=path; default the run's fan_fit and chain_fit; 'original' = the GW model is always scored):
    glitter       vse_streak_eval's rule: |Laplacian(grey render)| > --glitter_ratio x the original GW render's and
                  > --glitter_floor, on the scored pixels (A0 > 0.5, outside S, off D0 discontinuities, --disc_rel)
    split         glitter pixels on covered / seen-only / uncovered pixels; glitter_covered_share = covered / all
                  glitter (strict: the warp alone), glitter_seen_share = (covered + seen-only) / all glitter
                  (fixable without a generator: the DECISION number); glitter rate on covered vs on uncovered pixels
    psnr_covered  render vs the warped edited colour on the covered pixels (all / scored only): how wrong the fit is
                  where an edited image does show the answer
    psnr_keep_uncovered  render vs the ORIGINAL GW render on the KEEP pixels: scored (D0 > 0, A0 > 0.5, outside S,
                  off D0 discontinuities) and neither covered nor seen-only (no edited image says anything there, so
                  the edit must leave them as they were). 'original' scores 120 dB there (psnr_from's 1e-12 MSE
                  floor = identical: a tautology, r0 IS its render; the real control is the fit's start state passed
                  as --ref_model start=...); keep_px = their count
    psnr_keep_uncovered_margin  the same on the keep pixels farther than --keep_margin px (Chebyshev) from every
                  covered, seen-only or S pixel (keep_px_margin). Training's uncovered target (vse_s3
                  uncovered_train_mask, --unc_margin) leaves that band free by design and the S boundary spills into
                  it; plain minus margin = the boundary share of the leak, the margin number = drift far from the edit
    keep_bad_share / keep_bad_share_lo  share of keep pixels whose mean |render - original| over RGB exceeds
                  KEEP_BAD (= 1 / KEEP_GAIN, white in the grid tile) / KEEP_BAD_LO: a localized measure (pooled PSNR
                  dilutes a few thousand glittering pixels among ~1M keep pixels); *_margin = on the margin keep px
    keep_psnr_worst / keep_worst_camera  the lowest per-camera keep PSNR of the set (cameras whose keep pixels are
                  >= WORST_MIN_SHARE of their scored pixels)
K0 self-coverage (E's key onto its own source depth) is a wiring check (expect ~ the aligned key's valid share).

THE GATE before the edit chain (docs/handoff/HANDOFF_VSE.md 3e), metrics.json "gate" and the GATE log line, per model and set:
  clean edit  = psnr_covered (render vs the warped edited colour where an edited image covers)
  keep clean  = psnr_keep_uncovered (render vs the original render where none does), its margin version, the bad
                share (> KEEP_BAD) and the worst camera
  + covered share of D0 pixels and glitter (px, share of scored px). --ref_model name=path (repeatable) adds reference
  models to the scored models and marks them 'reference' in the gate block. Always pass the fit's START state and the
  previous best, e.g. --ref_model start=output/editing/vse/mip360_kitchen/s2/depth_warp/key/state.pt --ref_model
  w1s2=output/editing/vse/mip360_kitchen/s3/r2/r2_w1s2/fan_fit/state.pt: the start state already differs from GW outside S
  (the S2 key fit), so its keep-clean row is what a fan fit inherits; the fit's own drop is the difference. Each GATE
  entry carries its camera count; a set with < MIN_GATE_CAMS cameras prints 'too few cameras' instead of dB.

Edit-camera hull (sets hull_in / hull_out over EVERY held-out camera, near / between / far; far_hull_in /
far_hull_out = the far ones; NOT in the GATE line: far is >= --far_deg from K0 while E spans about +-20 deg, so
far_hull_out mirrors far whenever far_deg > E's span + hull_deg): a camera is OUTSIDE when
  (1) its DIRECTION from the pivot, as (azimuth about up, elevation) in degrees relative to K0 (azimuth 0 = K0),
      lies more than --hull_tol_deg (default 3) outside the 2D convex hull of E's directions (K0 + every accepted arc
      target; a hull of 1 or 2 points is a point / segment), OR
  (2) its angle to the NEAREST camera of E exceeds --hull_deg (default 30; vse_streak_eval.view_angles' angle: the
      max of the viewing-direction angle and the centre angle seen from the pivot).
  The distance from the pivot is NOT part of the rule (a camera farther back in the same direction sees the same
  side): it is reported per camera as radius / radius_ratio (to E's median radius). (A rule on projected camera
  POSITIONS called 30 of the kitchen's 31 held-out cameras outside: E's centres lie in a thin band 3.31-3.47 from
  the pivot, so any camera slightly farther back was outside.) Azimuth wraps at +-180 deg from K0: E must not span
  past that (an arc fan never does).
  Up axis (camera_up, held-out + E): the direction most orthogonal to every camera's x axis (roll-free cameras),
  signed like the mean camera up (-y of the OpenCV camera). Pivot = the point at pivot_depth (r_med) on K0's ray, as
  the near / far split. Per camera (cameras.hull.per_camera): az_deg, el_deg, in_dir_hull, hull_dist_deg (degrees
  outside E's direction hull, 0 inside), radius, radius_ratio, nearest_edit_deg, nearest_edit, outside.
  Few real cameras fall inside (the kitchen: the near-duplicates of K0), so --arc_stride N > 0 adds a synthetic set:
  every N-th NON-target frame of E's arcs (vse_s3.arc_cams; frames between accepted targets lie inside E by
  construction, frames 62-80 extend past E's last target), split by the same rule into arc_in / arc_out (teacher
  entries rendered like the orbit cameras; they never enter near / far / hull_*). Recommended: --arc_stride 4.

Outputs (--out): metrics.json; grid_far.jpg / grid_near.jpg (and grid_orbit.jpg, grid_hull_out.jpg: held-out cameras
outside the edit-camera hull, grid_arc.jpg: the arc cameras from inside to outside) with >= 5 views and titled
columns: Original GW, every model's render, C_E (covered = white), warped edited colour, glitter per model (green:
covered, yellow: seen-only, red: unseen), 'uncovered: |render - original|' per model (x KEEP_GAIN on the keep pixels;
dim blue = not a keep pixel). The second-last log line is the decision: share of far glitter pixels that are covered,
and covered or seen-only (fixable without a generator); the reading is on the second, the strict one on the first.
The last is the GATE line (clean edit / keep clean on the far, hull_in, hull_out, arc_in and arc_out sets per model).

    python gaussian_wrapping/vse_coverage.py coverage -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \\
        --run output/editing/vse/mip360_kitchen/s3/x1/render_x0eval --s2_run output/editing/vse/mip360_kitchen/s2/depth_warp \\
        --hole depth --k_colour render --key_path output/editing/vace/mip360_kitchen/smoke/path.json \\
        --keyframe output/editing/vace/mip360_kitchen/smoke/keyframe.png --out output/editing/vse/mip360_kitchen/s3/coverage
"""
import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
import torch

from beags import vse_geom as vg
from beags import vse_masks as vm
import vse_streak_eval as se

ARC_ORDER = ["H+", "H-", "U", "C1"]       # the S3 arcs in the order they were made; other stored arcs follow sorted
KEY_ARC = "K0"
GREEN, RED, YELLOW = (0.15, 0.95, 0.2), (1.0, 0.15, 0.1), (1.0, 0.85, 0.1)
DECISION_BAR = 0.5
HULL_DEG = 30.0
HULL_TOL_DEG = 3.0                        # degrees outside E's direction hull still counted inside
KEEP_GAIN = 5.0                           # |render - original| amplification of the 'uncovered' grid column
KEEP_BAD = 1.0 / KEEP_GAIN                # a keep pixel changed by more than this (mean |d| over RGB) is 'bad'
KEEP_BAD_LO = 0.05                        # the lower bad threshold
KEEP_MARGIN = 4                           # keep margin (px) when the args have neither --keep_margin >= 0 nor --unc_margin
WORST_MIN_SHARE = 0.01                    # keep_psnr_worst: cameras whose keep px are >= this share of their scored px
MIN_GATE_CAMS = 3                         # a GATE entry with fewer cameras prints 'too few cameras'
NOT_KEEP = (0.12, 0.16, 0.38)             # tint of the pixels that are not keep pixels in that column
HULL_RULE = ("outside = direction from the pivot (azimuth about the camera up axis, elevation; degrees, azimuth "
             "relative to K0) more than hull_tol_deg outside the convex hull of E's directions (K0 + arc targets), "
             "OR angle to the nearest camera of E > hull_deg (vse_streak_eval.view_angles: max of view-direction and "
             "centre-about-pivot angles); the distance from the pivot is not part of the rule")


def log(msg):
    print(f"[vse_coverage] {msg} [{time.strftime('%H:%M:%S')}]", flush=True)


def add_args(p):
    se.add_args(p)              # vse_s3's flags + --model, --near_deg / --far_deg, --glitter_*, --n_grid, --out
    p.add_argument("--arcs", default="", help="comma list of stored arcs in E ('' = every targets/<arc>/index.json)")
    p.add_argument("--key_s_depth", choices=["dkey_cg", "dkey_s", "d0"], default="dkey_cg",
                   help="K0 source depth: D0, replaced by the S2 MoGe differential depth D_key (key/depth.pt) on Cg "
                        "(dkey_cg, as vse_s3.key_source --cov_depth d0) or on the whole S mask at K0 (dkey_s); d0 = D0")
    p.add_argument("--arc_s_depth", choices=["d0", "dhat"], default="d0",
                   help="arc-target source depth: D0, or the stored MoGe D_hat (targets/<arc>/dhat) on S & D_mask "
                        "(targets/<arc>/dmask), as vse_s3.d0_target")
    p.add_argument("--max_sources", type=int, default=0, help="sources per camera: K0 + the N nearest (0 = all of E)")
    p.add_argument("--orbit_stride", type=int, default=0,
                   help="also score every N-th frame of the orbit path (--key_path); 0 = held-out cameras only")
    p.add_argument("--decision_bar", type=float, default=DECISION_BAR,
                   help="far glitter covered share at or above which the decision reads 'mostly covered'")
    p.add_argument("--hull_deg", type=float, default=HULL_DEG,
                   help="hull_in / hull_out split: a held-out camera whose angle to the nearest camera of E exceeds "
                        "this is outside (also outside: direction more than --hull_tol_deg outside E's direction "
                        "hull)")
    p.add_argument("--hull_tol_deg", type=float, default=HULL_TOL_DEG,
                   help="degrees a camera's (azimuth, elevation) about the pivot may lie outside the convex hull of "
                        "E's directions and still count as inside")
    p.add_argument("--arc_stride", type=int, default=0,
                   help="also score every N-th non-target frame of E's arcs as the sets arc_in / arc_out (split by "
                        "the hull rule); 0 = off, 4 recommended")
    p.add_argument("--keep_margin", type=int, default=-1,
                   help="psnr_keep_uncovered_margin: keep pixels farther than this (px) from covered / seen-only / S "
                        f"pixels; -1 = --unc_margin (the training margin; {KEEP_MARGIN} without it)")
    p.add_argument("--ref_model", action="append", default=[],
                   help="name=path of a reference model, repeatable (e.g. start=<the fit's start state> "
                        "w1s2=<previous best>), scored like --model and marked 'reference' in the gate block")


# ====================================================================== pure parts (CPU tests)
def source_depth(D0, D_in=None, region=None):
    """Source depth of an image in E: D0 (original model), replaced on `region` by D_in where it is > 0 (the MoGe
    differential depth; never a fitted depth). region: Cg for the key, S & D_mask for a stored arc target.
    -> (D (H, W), {"region_px", "replaced_px"})."""
    D0 = vg._sq(D0).float()
    if D_in is None or region is None:
        return D0.clone(), {"region_px": 0 if region is None else int(vg._sq(region).bool().sum()), "replaced_px": 0}
    Di = vg._sq(D_in).float().to(D0.device)
    if Di.shape != D0.shape:
        raise ValueError(f"replacement depth {tuple(Di.shape)} != D0 {tuple(D0.shape)}")
    r = vg._sq(region).bool().to(D0.device)
    if r.shape != D0.shape:
        raise ValueError(f"replacement region {tuple(r.shape)} != D0 {tuple(D0.shape)}")
    m = r & (Di > 0)
    return torch.where(m, Di, D0), {"region_px": int(r.sum()), "replaced_px": int(m.sum())}


def key_region(kd, s_mask, mode):
    """(D_in, region, label) of K0's source depth per --key_s_depth: dkey_cg = D_key on Cg (vse_s3.key_source
    --cov_depth d0), dkey_s = D_key on the whole S mask at K0, d0 = none (D0 everywhere)."""
    if kd is None or mode == "d0":
        return None, None, "D0"
    if mode == "dkey_cg":
        return kd["D_key"], kd["Cg"], "D0 + D_key on Cg"
    if mode == "dkey_s":
        return kd["D_key"], s_mask, "D0 + D_key on the S mask"
    raise ValueError(f"--key_s_depth {mode!r}")


def stored_arcs(targets_root, spec=""):
    """Arcs with stored targets (targets/<arc>/index.json) in ARC_ORDER, then the rest sorted; spec = comma list to
    keep (an arc named there without stored targets is an error)."""
    have = [a for a in sorted(os.listdir(targets_root))
            if os.path.exists(os.path.join(targets_root, a, "index.json"))] if os.path.isdir(targets_root) else []
    order = [a for a in ARC_ORDER if a in have] + [a for a in have if a not in ARC_ORDER]
    want = [x.strip() for x in spec.split(",") if x.strip()]
    if not want:
        return order
    miss = [a for a in want if a not in have]
    if miss:
        raise ValueError(f"--arcs {miss} have no stored targets in {targets_root} (stored: {order})")
    return [a for a in order if a in want]


def coverage_counts(C, seen, D0, s_mask=None):
    """Pixel counts of one camera: D0-valid, covered (C_E), seen-only (seen, not covered), and the same outside S."""
    D0 = vg._sq(D0)
    v = D0 > 0
    C, seen = vg._sq(C).bool().to(v.device) & v, vg._sq(seen).bool().to(v.device) & v
    out_s = v if s_mask is None else v & ~vg._sq(s_mask).bool().to(v.device)
    return {"d0_px": int(v.sum()), "covered_px": int(C.sum()), "seen_only_px": int((seen & ~C).sum()),
            "d0_px_out_s": int(out_s.sum()), "covered_px_out_s": int((C & out_s).sum())}


def glitter_mask(L, L_ref, mask, ratio=2.0, floor=0.02):
    """(H, W) bool: scored pixels whose |Laplacian| exceeds ratio x the original's and floor (vse_streak_eval.hf_sums's
    rule, as a map)."""
    m = vg._sq(mask).bool().to(L.device)
    Lr = L_ref.to(L.device)
    return m & (L > ratio * Lr) & (L > floor)


def glitter_split(gl, C, seen, scored):
    """Counts of the glitter map on covered / seen-only / uncovered pixels, and of the scored pixels likewise (for the
    glitter rate per class)."""
    dv = gl.device
    gl, sc = gl.bool(), vg._sq(scored).bool().to(dv)
    C, seen = vg._sq(C).bool().to(dv), vg._sq(seen).bool().to(dv)
    so = seen & ~C
    return {"glitter": int(gl.sum()), "glitter_cov": int((gl & C).sum()), "glitter_seen_only": int((gl & so).sum()),
            "glitter_unc": int((gl & ~C).sum()), "scored": int(sc.sum()), "scored_cov": int((sc & C).sum()),
            "scored_unc": int((sc & ~C).sum())}


def covered_err_sums(rgb, rgb_w, C, scored):
    """Squared-error sums of a render vs the warped edited colour on the covered pixels (all, and scored ones)."""
    C = vg._sq(C).bool().to(rgb.device)
    se_c, n_c = vm.sq_err_sum(rgb, rgb_w.to(rgb.device), C)
    se_s, n_s = vm.sq_err_sum(rgb, rgb_w.to(rgb.device), C & vg._sq(scored).bool().to(rgb.device))
    return {"se_cov": se_c, "n_cov": n_c, "se_cov_scored": se_s, "n_cov_scored": n_s}


def psnr_from(se_sum, n):
    return None if not n else 10 * float(np.log10(1.0 / max(se_sum / n, 1e-12)))


def keep_mask(C, seen, scored):
    """(H, W) bool KEEP pixels: scored (vse_streak_eval.eval_mask: D0 > 0, A0 > 0.5, outside S, off D0
    discontinuities) and neither covered nor seen-only: no edited image says anything there, so the edit must leave
    them as the original renders them."""
    sc = vg._sq(scored).bool()
    C, seen = vg._sq(C).bool().to(sc.device), vg._sq(seen).bool().to(sc.device)
    return sc & ~(C | seen)


def keep_mask_margin(C, seen, scored, s_mask=None, margin=KEEP_MARGIN):
    """(H, W) bool: the keep pixels farther than `margin` px (Chebyshev, vse_geom.within_px) from every covered,
    seen-only or S pixel: the band training's uncovered target leaves free (vse_s3.uncovered_train_mask --unc_margin)
    and the S-boundary spill are removed."""
    k = keep_mask(C, seen, scored)
    d = k.device
    edit = vg._sq(C).bool().to(d) | vg._sq(seen).bool().to(d)
    if s_mask is not None:
        edit = edit | vg._sq(s_mask).bool().to(d)
    return k & ~vg.within_px(edit, max(int(margin), 0))


def resolve_keep_margin(args):
    """--keep_margin when >= 0, else --unc_margin when the args have it, else KEEP_MARGIN."""
    km = getattr(args, "keep_margin", -1)
    if km is not None and int(km) >= 0:
        return int(km)
    um = getattr(args, "unc_margin", None)
    return int(um) if um is not None else KEEP_MARGIN


def keep_err_sums(rgb, r0, C, seen, scored, s_mask=None, margin=None):
    """Sums of a render vs the ORIGINAL GW render on the keep pixels (KEEP CLEAN): squared error (se_keep / n_keep),
    keep_px, the bad pixels (mean |render - original| over RGB > KEEP_BAD / > KEEP_BAD_LO), and the same on the
    margin keep pixels (keep_mask_margin(..., s_mask, margin); margin None = KEEP_MARGIN)."""
    dv = rgb.device
    r0 = r0.to(dv)
    k = keep_mask(C, seen, scored).to(dv)
    km = keep_mask_margin(C, seen, scored, s_mask, KEEP_MARGIN if margin is None else margin).to(dv)
    ad = (rgb.float() - r0.float()).abs().mean(0)
    se_k, n_k = vm.sq_err_sum(rgb, r0, k)
    se_m, n_m = vm.sq_err_sum(rgb, r0, km)
    bad, lo = ad > KEEP_BAD, ad > KEEP_BAD_LO
    return {"se_keep": se_k, "n_keep": n_k, "keep_px": int(k.sum()),
            "keep_bad_px": int((bad & k).sum()), "keep_bad_px_lo": int((lo & k).sum()),
            "se_keep_m": se_m, "n_keep_m": n_m, "keep_px_margin": int(km.sum()),
            "keep_bad_px_margin": int((bad & km).sum()), "keep_bad_px_lo_margin": int((lo & km).sum())}


def keep_worst(per_cam, names, min_share=WORST_MIN_SHARE):
    """(lowest per-camera keep PSNR, its camera) over the cameras whose keep pixels are >= min_share of their scored
    pixels; (None, None) when none qualifies."""
    best = (None, None)
    for n in names:
        p = per_cam[n]
        if not p.get("n_keep") or p.get("keep_px", 0) < min_share * max(p.get("scored", 0), 1):
            continue
        v = psnr_from(p["se_keep"], p["n_keep"])
        if best[0] is None or v < best[0]:
            best = (v, n)
    return best


# V6 (vse_s3 refit_all read-out; output-additive: no existing number changes)
FAR_BANDS = (("45-70", 45.0, 70.0), ("70-100", 70.0, 100.0), ("100-133", 100.0, float("inf")))   # deg from K0
S_ALPHA_MARGIN = 0.05


def s_alpha_sums(A, A0, s_mask, margin=S_ALPHA_MARGIN, a0_min=vg.A0_MIN):
    """In-S alpha deficit of one camera: over the teacher S pixels where the ORIGINAL model is opaque (A0 > a0_min),
    sum and count of relu(A0 - margin - A_model) (vg.alpha_deficit is the OUTSIDE-S version). Says whether a
    see-through edit (the transparent bulldozer) is missing geometry. -> (sum, n)."""
    if s_mask is None:
        return 0.0, 0
    A, A0 = vg._sq(A).float().cpu(), vg._sq(A0).float().cpu()
    m = vg._sq(s_mask).bool().cpu() & (A0 > a0_min)
    n = int(m.sum())
    return (float((A0 - margin - A).clamp(min=0)[m].sum()) if n else 0.0), n


def s_alpha_pool(per, names):
    """Pooled in-S alpha deficit of a camera set (pixel-weighted); None when no camera has S pixels."""
    have = [n for n in names if per.get(n, {}).get("s_alpha_px")]
    if not have:
        return None
    return sum(per[n]["s_alpha_sum"] for n in have) / sum(per[n]["s_alpha_px"] for n in have)


def far_bands_block(per, per_cov, far_names, ang_of, bands=FAR_BANDS):
    """The far cameras pooled into angle bands (FAR_BANDS, deg from K0; the last band is open-ended): cameras,
    covered share of D0, covered PSNR (clean edit), glitter px, in-S alpha deficit."""
    out = {}
    for lab, lo, hi in bands:
        nm = [n for n in far_names if lo <= ang_of[n] < hi and n in per]
        se_, n_ = sum(per[n]["se_cov"] for n in nm), sum(per[n]["n_cov"] for n in nm)
        out[lab] = {"cameras": len(nm), "names": nm,
                    "covered_share": aggregate_coverage(per_cov, nm).get("covered_share") if nm else None,
                    "psnr_covered": psnr_from(se_, n_) if n_ else None,
                    "glitter_px": sum(per[n]["glitter"] for n in nm), "s_alpha_deficit": s_alpha_pool(per, nm)}
    return out


# ---------------------------------------------------------------- edit-camera hull (cameras inside / outside)
def camera_up(Rs):
    """World up axis from camera rotations (R = vse_geom.View.R = c2w; columns = the camera x / y / z axes in the
    world): the direction most orthogonal to every camera's x axis (smallest eigenvector of sum x x^T; upright
    cameras have no roll, so their x axes are horizontal whatever their tilt), signed like the mean camera up (-y of
    the OpenCV camera). When the x axes span only a line (one azimuth), the normalised mean camera up. Rs: iterable
    of (3, 3)."""
    Rs = [np.asarray(R, float) for R in Rs]
    X = np.stack([R[:, 0] for R in Rs])
    U = -np.stack([R[:, 1] for R in Rs]).mean(0)
    w, V = np.linalg.eigh(X.T @ X)                         # ascending eigenvalues
    if w[1] > 1e-6 * max(w[2], 1e-12):
        u = V[:, 0]
        return u if u @ U >= 0 else -u
    n = np.linalg.norm(U)
    if n < 1e-9:
        raise ValueError("camera up vectors cancel out: no common up axis")
    return U / n


def plane_coords(X, origin, up):
    """(N, 3) points -> (N, 2) coordinates in the plane through `origin` orthogonal to `up`."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    a = np.eye(3)[int(np.argmin(np.abs(u)))]
    e1 = a - (a @ u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    Q = np.asarray(X, float).reshape(-1, 3) - np.asarray(origin, float)[None]
    return np.stack([Q @ e1, Q @ e2], -1)


def _cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull_2d(P):
    """Andrew's monotone chain: (M, 2) hull vertices counter-clockwise, collinear points dropped; a degenerate set
    gives its 1 or 2 extreme points."""
    P = np.unique(np.asarray(P, float).reshape(-1, 2), axis=0)
    if len(P) <= 2:
        return P
    pts = [tuple(p) for p in P]                    # np.unique sorts lexicographically

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and _cross2(h[-2], h[-1], p) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(pts[::-1])
    hull = lo[:-1] + up[:-1]
    if len(hull) < 2:                              # all points identical after dedup cannot happen; collinear: ends
        hull = [pts[0], pts[-1]]
    return np.asarray(hull, float)


def _seg_dist(p, a, b):
    ab, ap = b - a, p - a
    L = float(ab @ ab)
    t = 0.0 if L <= 0 else min(max(float(ap @ ab) / L, 0.0), 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def hull_outside_dist(p, hull):
    """Distance of the 2D point p outside the convex polygon `hull` (convex_hull_2d's CCW vertices); 0 inside or on
    the boundary. A 1- or 2-vertex hull is a point / segment (distance to it)."""
    p, H = np.asarray(p, float), np.asarray(hull, float).reshape(-1, 2)
    if len(H) == 0:
        return float("inf")
    if len(H) == 1:
        return float(np.linalg.norm(p - H[0]))
    if len(H) == 2:
        return _seg_dist(p, H[0], H[1])
    edges = [(H[i], H[(i + 1) % len(H)]) for i in range(len(H))]
    if all(_cross2(a, b, p) >= 0 for a, b in edges):
        return 0.0
    return min(_seg_dist(p, a, b) for a, b in edges)


def az_el(X, pivot, up, ref):
    """(N, 3) points -> (N, 2) (azimuth about `up`, elevation) in degrees of X - pivot; azimuth 0 = the horizontal
    direction of ref - pivot (K0's centre), in (-180, 180]. A ref straight above / below the pivot falls back to
    plane_coords' first axis."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    pivot = np.asarray(pivot, float).reshape(3)
    V = np.asarray(X, float).reshape(-1, 3) - pivot[None]
    k = np.asarray(ref, float).reshape(3) - pivot
    k = k - (k @ u) * u
    if np.linalg.norm(k) < 1e-9:
        a = np.eye(3)[int(np.argmin(np.abs(u)))]
        k = a - (a @ u) * u
    k /= np.linalg.norm(k)
    k2 = np.cross(u, k)
    n = np.maximum(np.linalg.norm(V, axis=1), 1e-12)
    el = np.degrees(np.arcsin(np.clip((V @ u) / n, -1.0, 1.0)))
    Hh = V - np.outer(V @ u, u)
    az = np.degrees(np.arctan2(Hh @ k2, Hh @ k))
    return np.stack([az, el], -1)


def hull_split(centres, fwds, e_centres, e_fwds, pivot, up, hull_deg=HULL_DEG, hull_tol_deg=HULL_TOL_DEG):
    """The edit-camera hull rule (module doc, HULL_RULE) for N cameras against the M cameras of E (e_centres[0] =
    K0: the azimuth reference). centres / fwds (N, 3), e_centres / e_fwds (M, 3), pivot / up (3,). -> dict of (N,)
    arrays: az_deg / el_deg, in_dir_hull (bool: within hull_tol_deg of E's direction hull), hull_dist_deg (degrees
    outside that hull, 0 inside), radius (distance to the pivot), radius_ratio (to E's median radius), nearest_deg,
    nearest (index into E), outside (bool); and the hull's vertex count, E's azimuth / elevation / radius ranges."""
    centres = np.asarray(centres, float).reshape(-1, 3)
    fwds = np.asarray(fwds, float).reshape(-1, 3)
    e_centres = np.asarray(e_centres, float).reshape(-1, 3)
    e_fwds = np.asarray(e_fwds, float).reshape(-1, 3)
    if not len(e_centres):
        raise ValueError("hull_split needs at least one camera of E")
    pivot = np.asarray(pivot, float).reshape(3)
    EA = az_el(e_centres, pivot, up, e_centres[0])
    H = convex_hull_2d(EA)
    e_rad = np.linalg.norm(e_centres - pivot[None], axis=1)
    info = {"hull_vertices": len(H), "e_az_range": [float(EA[:, 0].min()), float(EA[:, 0].max())],
            "e_el_range": [float(EA[:, 1].min()), float(EA[:, 1].max())],
            "e_radius_range": [float(e_rad.min()), float(e_rad.max())], "hull_tol_deg": float(hull_tol_deg)}
    N = len(centres)
    if not N:
        z = np.zeros(0)
        return {"az_deg": z, "el_deg": z, "in_dir_hull": z.astype(bool), "hull_dist_deg": z, "radius": z,
                "radius_ratio": z, "nearest_deg": z, "nearest": z.astype(int), "outside": z.astype(bool), **info}
    A = az_el(centres, pivot, up, e_centres[0])
    dist = np.array([hull_outside_dist(p, H) for p in A])
    inside = dist <= hull_tol_deg
    rad = np.linalg.norm(centres - pivot[None], axis=1)
    ang = np.stack([se.view_angles(fwds, centres, e_fwds[j], e_centres[j], pivot)[2] for j in range(len(e_centres))],
                   1)                                                     # (N, M)
    nearest = ang.argmin(1)
    nd = ang[np.arange(N), nearest]
    return {"az_deg": A[:, 0], "el_deg": A[:, 1], "in_dir_hull": inside, "hull_dist_deg": dist, "radius": rad,
            "radius_ratio": rad / max(float(np.median(e_rad)), 1e-12), "nearest_deg": nd, "nearest": nearest,
            "outside": ~inside | (nd > hull_deg), **info}


def chosen_by_arc(src, sources):
    """{arc: covered pixels whose colour comes from that arc's images} from warp_multi's src map."""
    out = {}
    for i, s in enumerate(sources):
        n = int((src == i).sum())
        if n:
            out[s.get("arc", s["name"])] = out.get(s.get("arc", s["name"]), 0) + n
    return out


def aggregate_coverage(per_cam, names):
    """Set-level coverage from per-camera counts."""
    if not names:
        return {"cameras": 0}
    S = lambda k: sum(per_cam[n][k] for n in names)                      # noqa: E731
    arcs = {}
    for n in names:
        for a, c in per_cam[n]["chosen_by_arc"].items():
            arcs[a] = arcs.get(a, 0) + c
    cov = S("covered_px")
    return {"cameras": len(names), "d0_px": S("d0_px"), "covered_share": se.ratio_of(cov, S("d0_px")),
            "covered_share_out_s": se.ratio_of(S("covered_px_out_s"), S("d0_px_out_s")),
            "seen_only_share": se.ratio_of(S("seen_only_px"), S("d0_px")),
            "covered_share_per_camera": {n: se.ratio_of(per_cam[n]["covered_px"], per_cam[n]["d0_px"]) for n in names},
            "colour_source_share": {a: se.ratio_of(c, cov) for a, c in arcs.items()}}


def aggregate_model(per_cam, names):
    """Set-level glitter split, covered PSNR (CLEAN EDIT) and keep PSNR (KEEP CLEAN: vs the original render on the
    keep pixels) of one model from its per-camera sums."""
    if not names:
        return {"cameras": 0}
    S = lambda k: sum(per_cam[n][k] for n in names)                      # noqa: E731
    G = lambda k: sum(per_cam[n].get(k, 0) for n in names)               # noqa: E731
    worst, worst_cam = keep_worst(per_cam, names)
    return {"cameras": len(names), "scored_px": S("scored"), "glitter_px": S("glitter"),
            "glitter_share": se.ratio_of(S("glitter"), S("scored")),
            "glitter_covered_px": S("glitter_cov"), "glitter_uncovered_px": S("glitter_unc"),
            "glitter_seen_only_px": S("glitter_seen_only"),
            "glitter_covered_share": se.ratio_of(S("glitter_cov"), S("glitter")),
            "glitter_seen_only_share": se.ratio_of(S("glitter_seen_only"), S("glitter")),
            "glitter_seen_share": se.ratio_of(S("glitter_cov") + S("glitter_seen_only"), S("glitter")),
            "scored_covered_share": se.ratio_of(S("scored_cov"), S("scored")),
            "glitter_rate_covered": se.ratio_of(S("glitter_cov"), S("scored_cov")),
            "glitter_rate_uncovered": se.ratio_of(S("glitter_unc"), S("scored_unc")),
            "psnr_covered": psnr_from(S("se_cov"), S("n_cov")),
            "psnr_covered_scored": psnr_from(S("se_cov_scored"), S("n_cov_scored")),
            "keep_px": G("keep_px"), "psnr_keep_uncovered": psnr_from(G("se_keep"), G("n_keep")),
            "keep_px_margin": G("keep_px_margin"),
            "psnr_keep_uncovered_margin": psnr_from(G("se_keep_m"), G("n_keep_m")),
            "keep_bad_share": se.ratio_of(G("keep_bad_px"), G("keep_px")),
            "keep_bad_share_lo": se.ratio_of(G("keep_bad_px_lo"), G("keep_px")),
            "keep_bad_share_margin": se.ratio_of(G("keep_bad_px_margin"), G("keep_px_margin")),
            "keep_bad_share_lo_margin": se.ratio_of(G("keep_bad_px_lo_margin"), G("keep_px_margin")),
            "keep_psnr_worst": worst, "keep_worst_camera": worst_cam}


def decision_text(share, bar=DECISION_BAR, seen=False):
    """The rung-0 reading of a far glitter share: the covered share (seen=False: the strict warp alone) or the seen
    share (seen=True: covered + seen-only, what a rung-2 warp target with --seen_colour edited corrects)."""
    if share is None:
        return "undecided (no far glitter pixels)"
    how = "warp targets of E with --seen_colour edited" if seen else "warp targets of E"
    if share >= bar:
        return f"mostly COVERED: {how} (rung 2, no generator) can correct most of it"
    return "mostly UNCOVERED: a generator (RC-ArtiFixer / VACE) is on the critical path"


def coverage_tile(C, D0):
    """(3, H, W): covered = white, D0-valid uncovered = black, no D0 = mid grey."""
    D0 = vg._sq(D0)
    v = (D0 > 0).float()
    c = vg._sq(C).float().to(D0.device)
    g = c * v + 0.5 * (1 - v)
    return g[None].repeat(3, 1, 1).clamp(0, 1)


def glitter_tile(base_rgb, gl, C, seen=None):
    """(3, H, W): the render in dim grey, glitter on covered pixels green, on seen-only pixels yellow (with seen), on
    the other uncovered pixels red."""
    g = se.grey(base_rgb).clamp(0, 1) * 0.45
    out = g[None].repeat(3, 1, 1)
    C = vg._sq(C).bool().to(out.device)
    gl = gl.bool().to(out.device)
    so = torch.zeros_like(C) if seen is None else vg._sq(seen).bool().to(out.device) & ~C
    for col, m in ((GREEN, gl & C), (YELLOW, gl & so), (RED, gl & ~C & ~so)):
        out = torch.where(m[None], torch.tensor(col, dtype=out.dtype, device=out.device)[:, None, None], out)
    return out


def keep_diff_tile(rgb, r0, keep, gain=KEEP_GAIN):
    """(3, H, W) 'uncovered: |render - original|': on the keep pixels the mean |render - original| over RGB x gain
    in grey (black = unchanged, white = changed by >= 1 / gain); elsewhere the original, dimmed and tinted blue (not
    a keep pixel: covered / seen-only / S / D0 edge / no D0)."""
    r0 = r0.float().to(rgb.device)
    k = vg._sq(keep).bool().to(rgb.device)
    dv = ((rgb.float() - r0).abs().mean(0) * gain).clamp(0, 1)
    tint = torch.tensor(NOT_KEEP, dtype=torch.float32, device=rgb.device)[:, None, None]
    off = tint * (0.5 + se.grey(r0).clamp(0, 1))[None]
    return torch.where(k[None], dv[None].repeat(3, 1, 1), off).clamp(0, 1)


GATE_KEYS = (("clean_edit_psnr", "psnr_covered"), ("keep_clean_psnr", "psnr_keep_uncovered"), ("keep_px", "keep_px"),
             ("keep_clean_psnr_margin", "psnr_keep_uncovered_margin"), ("keep_px_margin", "keep_px_margin"),
             ("keep_bad_share", "keep_bad_share"), ("keep_bad_share_lo", "keep_bad_share_lo"),
             ("keep_bad_share_margin", "keep_bad_share_margin"), ("keep_worst_psnr", "keep_psnr_worst"),
             ("keep_worst_camera", "keep_worst_camera"), ("glitter_px", "glitter_px"),
             ("glitter_share", "glitter_share"))
GATE_SETS = ("far", "hull_in", "hull_out", "arc_in", "arc_out")


def ref_names(spec):
    """Names of the --ref_model entries (a list of name=path, or one such string / '' from older callers)."""
    if not spec:
        return []
    if isinstance(spec, str):
        spec = [spec]
    return [s.split("=", 1)[0].strip() for s in spec if s and s.strip()]


def gate_block(res, refs=(), keep_margin=None):
    """The gate numbers per model and camera set: clean edit (render vs warped edit on covered px), keep clean
    (render vs the original render on the keep px: pooled, margin, bad shares, worst camera), covered / seen-only
    share of D0 px, glitter. refs: the reference model names (a str = one name)."""
    refs = {refs} if isinstance(refs, str) else set(refs)
    km = KEEP_MARGIN if keep_margin is None else keep_margin
    out = {"definition": {"clean_edit_psnr": "render vs the warped edited colour on covered pixels (C_E)",
                          "keep_clean_psnr": "render vs the ORIGINAL GW render on keep pixels: D0 > 0, A0 > 0.5, "
                                             "outside S, off D0 discontinuities, not covered, not seen-only; "
                                             "120 dB = identical (MSE floor)",
                          "keep_clean_psnr_margin": f"the same on keep pixels > {km} px from covered / seen-only / S "
                                                    f"pixels (the training margin band and S-boundary spill removed)",
                          "keep_bad_share": f"share of keep px with mean |render - original| over RGB > {KEEP_BAD:g}",
                          "keep_bad_share_lo": f"the same > {KEEP_BAD_LO:g}",
                          "keep_worst_psnr": f"lowest per-camera keep PSNR (cameras with keep px >= "
                                             f"{WORST_MIN_SHARE:g} of their scored px)",
                          "roles": "original = the GW model itself (120 dB by construction: no control); reference = "
                                   "--ref_model (the fit's start state is the real control)",
                          "min_cameras": MIN_GATE_CAMS, "keep_margin": km, "hull": HULL_RULE},
           "models": {}}
    for m, v in res["models"].items():
        role = "original" if m == "original" else ("reference" if m in refs else "model")
        sets = {}
        for k, sv in v["sets"].items():
            cv = res["coverage"].get(k, {})
            sets[k] = {"cameras": sv.get("cameras", 0), **{a: sv.get(b) for a, b in GATE_KEYS},
                       "covered_share": cv.get("covered_share"), "seen_only_share": cv.get("seen_only_share")}
        out["models"][m] = {"role": role, "sets": sets}
    return out


def gate_entry(k, s):
    """One GATE entry: '<set> (<n> cam) <clean edit> / <keep clean> (margin .., bad ..% / ..%, worst ..)'; fewer than
    MIN_GATE_CAMS cameras: 'too few cameras' instead of dB."""
    f = lambda x: "n/a" if x is None else f"{x:.2f}"                     # noqa: E731
    pc = lambda x: "n/a" if x is None else f"{100 * x:.2f}%"             # noqa: E731
    n = s.get("cameras", 0)
    if n < MIN_GATE_CAMS:
        return f"{k} ({n} cam) too few cameras"
    return (f"{k} ({n} cam) {f(s.get('clean_edit_psnr'))} / {f(s.get('keep_clean_psnr'))} (margin "
            f"{f(s.get('keep_clean_psnr_margin'))}, bad {pc(s.get('keep_bad_share'))} / "
            f"{pc(s.get('keep_bad_share_lo'))}, worst {f(s.get('keep_worst_psnr'))})")


def gate_line(res, sets=GATE_SETS):
    """One line: per model, the camera count, clean edit / keep clean PSNR (dB), the margin keep PSNR, the keep bad
    shares and the worst camera's keep PSNR on the far, hull and arc sets present."""
    parts = []
    for m, v in res.get("gate", {}).get("models", {}).items():
        tag = "" if v["role"] == "model" else f" ({v['role']})"
        bits = [gate_entry(k, v["sets"][k]) for k in sets if k in v["sets"]]
        parts.append(f"{m}{tag}: " + (", ".join(bits) if bits else "no cameras"))
    return (f"GATE (clean edit = PSNR vs warped edit on covered px / keep clean = PSNR vs original on uncovered px, "
            f"dB; margin = keep px away from the edit boundary; bad = keep px changed by > {KEEP_BAD:g} / "
            f"> {KEEP_BAD_LO:g}; worst = lowest camera): " + "; ".join(parts))


def default_models(run_root):
    """name=path of the run's fan_fit and chain_fit states that exist."""
    return [f"{n}={os.path.join(run_root, n + '_fit', 'state.pt')}" for n in ("fan", "chain")
            if os.path.exists(os.path.join(run_root, n + "_fit", "state.pt"))]


def azimuth_sector(az_deg):
    """Azimuth bin A..F about the pivot relative to K0 (vse_s3 G3 per-sector warp eval): 60-degree bins, A centred
    on K0 ([-30, 30)), then B [30, 90), C [90, 150), D [150, 210), E [210, 270), F [270, 330) counting on."""
    return "ABCDEF"[int(((float(az_deg) + 30.0) % 360.0) // 60.0)]


# ====================================================================== E and C_E (tensor code; CPU-testable)
def build_E(ctx, s2, targets_root, args, I_key, valid_key, kd, device, roots=None, extra_keys=()):
    """E as warp_multi sources (key first). ctx needs key, teacher (with the S mask set; its cams hold the arc target
    cameras); s2 needs load_img / load_npy. kd: the S2 key/depth.pt dict or None. -> (sources, info).
    G3 (defaults byte-identical): extra_keys = further KEY images, each (name, I, kd, cam) built by the same
    --key_s_depth rule as K0 on its own teacher D0 (vse_s3's K1: every pixel of the composite is usable); roots =
    {arc: targets root dir} when E spans several run dirs (--arcs then names the arcs; an arc missing from its root
    is an error), default every arc under targets_root."""
    t = ctx.teacher.get(ctx.key.image_name, device)
    D_in, region, label = key_region(kd, t["s_mask"], args.key_s_depth)
    Dk, kinfo = source_depth(t["D0"], D_in, region)
    kv = vg.View.from_camera(ctx.key)
    vk = valid_key.bool().to(device) & (Dk > 0)
    sources = [{"rgb": I_key.float().to(device), "D": Dk, "view": kv.to(device), "valid": vk,
                "name": ctx.key.image_name, "arc": KEY_ARC, "centre": kv.centre.numpy()}]
    info = {"key": {"depth": label, "key_s_depth": args.key_s_depth, **kinfo, "usable_px": int(vk.sum())},
            "arc_s_depth": args.arc_s_depth, "arcs": {}}
    for name_e, I_e, kd_e, cam_e in extra_keys:
        te = ctx.teacher.get(cam_e.image_name, device)
        D_in_e, region_e, label_e = key_region(kd_e, te["s_mask"], args.key_s_depth)
        De, einfo = source_depth(te["D0"], D_in_e, region_e)
        ve = vg.View.from_camera(cam_e)
        val_e = De > 0
        sources.append({"rgb": I_e.float().to(device), "D": De, "view": ve.to(device), "valid": val_e,
                        "name": cam_e.image_name, "arc": name_e, "centre": ve.centre.numpy()})
        info.setdefault("extra_keys", {})[name_e] = {"camera": cam_e.image_name, "depth": label_e, **einfo,
                                                     "usable_px": int(val_e.sum())}
    if roots is None:
        arc_list = [(arc, targets_root) for arc in stored_arcs(targets_root, args.arcs)]
    else:
        want = [x.strip() for x in args.arcs.split(",") if x.strip()]
        arc_list = []
        for arc in want:
            r_ = roots.get(arc, targets_root)
            if not os.path.exists(os.path.join(r_, arc, "index.json")):
                raise ValueError(f"arc {arc} has no stored targets in {r_}")
            arc_list.append((arc, r_))
    for arc, arc_root in arc_list:
        root = os.path.join(arc_root, arc)
        idx = json.load(open(os.path.join(root, "index.json")))
        ai = {"frames": [], "usable_px": 0, "replaced_px": 0}
        for it in idx["targets"]:
            k, name = int(it["frame"]), it["name"]
            if name not in ctx.teacher.cams:
                raise SystemExit(f"[vse_coverage] target {name} of {arc} has no teacher camera (the S3 context loads "
                                 f"H+, U, H- and C1 when arcs/C1/cams.json exists)")
            cam = ctx.teacher.cams[name]
            W, H = int(cam.image_width), int(cam.image_height)
            te = ctx.teacher.get(name, device)
            ph = os.path.join(root, "dhat", f"{k:05d}.npy")
            D_hat, region = None, None
            if args.arc_s_depth == "dhat" and os.path.exists(ph):   # as vse_s3.load_targets: dmask comes with dhat
                D_hat = s2.load_npy(ph)
                D_mask = s2.load_mask(os.path.join(root, "dmask", f"{k:05d}.png"))
                region = vg._sq(te["s_mask"]).bool().to(device) & D_mask.bool().to(device)
            D, dinfo = source_depth(te["D0"], D_hat, region)
            w = s2.load_npy(os.path.join(root, "w", f"{k:05d}.npy")).to(device)
            valid = (w > 0) & (D > 0)
            v = vg.View.from_camera(cam)
            sources.append({"rgb": s2.load_img(os.path.join(root, "rgb", f"{k:05d}.png"), (W, H)).to(device),
                            "D": D, "view": v.to(device), "valid": valid, "name": name, "arc": arc,
                            "centre": v.centre.numpy()})
            ai["frames"].append(k)
            ai["usable_px"] += int(valid.sum())
            ai["replaced_px"] += dinfo["replaced_px"]
        info["arcs"][arc] = ai
    info["sources"] = len(sources)
    return sources, info


@torch.no_grad()
def coverage_at(sources, D_tgt, view, key_name, args, seen_colour=False):
    """C_E of one camera: warp_multi of E onto D_tgt (D0 of the original model), no alpha gate (A = 1). -> (rgb_w
    (3, H, W), C (H, W) bool, seen (H, W) bool, src (H, W) int64, info). seen_colour (vse_s3 --warp_seen 1): info
    also holds "seen_rgb" (3, H, W), the backward-sampled edited colour of the first source in priority order that
    sees the pixel (warp_multi(seen_colour=True); 0 where none), and "seen_src"; the other outputs do not change."""
    import vse_s3 as s3
    order = s3.source_order([s["name"] for s in sources], [s["centre"] for s in sources],
                            view.centre.cpu().numpy(), key_name)
    if args.max_sources > 0:
        order = order[:1 + args.max_sources]
    D_tgt = vg._sq(D_tgt).float()
    rgb, C, src, info = vm.warp_multi(sources, D_tgt, torch.ones_like(D_tgt), view, order=order,
                                      z_tol_rel=args.z_tol_rel, tol_rel=args.warp_tol, edge_rel=args.warp_edge_rel,
                                      stretch_px=args.warp_stretch_px, a_min=0.0, seen_colour=seen_colour)
    seen = info.pop("seen_map")
    return rgb, C, seen, src, info


# the thresholds build_E / coverage_at / run_coverage read, with this tool's (and vse_streak_eval's) CLI defaults:
# coverage_args gives another step (vse_s3 --warp_targets / --warp_eval) the same rung-0 rule without this CLI
COVERAGE_DEFAULTS = {"near_deg": 25.0, "far_deg": 45.0, "n_grid": 6, "glitter_ratio": 2.0, "glitter_floor": 0.02,
                     "disc_rel": 0.05, "warp_tol": 0.02, "warp_edge_rel": 0.03, "warp_stretch_px": 2.0,
                     "z_tol_rel": 0.05, "max_sources": 0, "key_s_depth": "dkey_cg", "arc_s_depth": "d0",
                     "orbit_stride": 0, "decision_bar": DECISION_BAR, "grid_width": 360, "run": "", "arcs": "",
                     "hull_deg": HULL_DEG, "hull_tol_deg": HULL_TOL_DEG, "arc_stride": 0, "keep_margin": -1,
                     "ref_model": []}


def coverage_args(a=None, **over):
    """Namespace of the coverage thresholds: COVERAGE_DEFAULTS, then the value of every one of them `a` (another
    step's args, e.g. vse_s3's warp tolerances, disc_rel, grid_width) has, then `over`. keep_margin -1 (= follow the
    training margin) takes a's --unc_margin when a has it."""
    from types import SimpleNamespace
    d = {k: (list(v) if isinstance(v, list) else v) for k, v in COVERAGE_DEFAULTS.items()}
    if a is not None:
        d.update({k: getattr(a, k) for k in COVERAGE_DEFAULTS if hasattr(a, k)})
    d.update(over)
    if d.get("keep_margin", -1) is None or int(d.get("keep_margin", -1)) < 0:
        if a is not None and getattr(a, "unc_margin", None) is not None:
            d["keep_margin"] = int(a.unc_margin)
    return SimpleNamespace(**d)


def angles_to_key(ctx, cams):
    """vse_streak_eval's angle to K0 (max of view direction and centre about the pivot on K0's ray). -> (dir, centre,
    angle (deg) arrays, pivot)."""
    kv = vg.View.from_camera(ctx.key)
    pd = ctx.pivot_depth if hasattr(ctx, "pivot_depth") else ctx.r_med
    pivot = (kv.centre + float(pd) * kv.forward).numpy()
    if not cams:
        return np.zeros(0), np.zeros(0), np.zeros(0), pivot
    views = [vg.View.from_camera(c) for c in cams]
    dd, cd, ang = se.view_angles(np.stack([v.forward.numpy() for v in views]),
                                 np.stack([v.centre.numpy() for v in views]), kv.forward.numpy(), kv.centre.numpy(),
                                 pivot)
    return dd, cd, ang, pivot


@torch.no_grad()
def run_coverage(ctx, s2, args, models, sources, out, save_grid, orbit=(), e_info=None, arc_extra=(), keep_ref=None):
    """Everything after E: camera sets, C_E and the warped colour per camera, the original render as the detail
    reference, every model's glitter split, covered PSNR (clean edit) and keep PSNR vs the original render on the
    uncovered keep pixels (keep clean: pooled, margin, bad shares, worst camera), the edit-camera hull sets (hull_in /
    hull_out / far_hull_*; arc_in / arc_out for the arc_extra cameras), the gate block, the grids -> the metrics dict
    (main adds the time and writes metrics.json). ctx needs key, held, teacher (S mask set; entries for the orbit and
    arc_extra cameras), pipe, g0 and pivot_depth (or r_med); s2 needs render_np and load_state. Split from main so a
    CPU test runs it with a fake renderer. keep_ref (vse_s3 G3 k1_eval): the model whose render is r0, the keep /
    detail (glitter L_ref) reference per camera - the start state, so keep-clean is scored against what this fit
    inherited, not against the pre-edit scene; None (default, byte-identical) = ctx.g0."""
    d = se._dev()
    # ---- cameras: held-out near / far (as vse_streak_eval), orbit near / far
    held, orbit, arcx = list(ctx.held), list(orbit), list(arc_extra)
    dd, cd, ang, pivot = angles_to_key(ctx, held + orbit + arcx)
    ang_h, ang_o = ang[:len(held)], ang[len(held):len(held) + len(orbit)]
    near, far, mid = se.split_by_angle(ang_h, args.near_deg, args.far_deg)
    sets = {"near": [held[i].image_name for i in near], "far": [held[i].image_name for i in far]}
    on, of_, om = se.split_by_angle(ang_o, args.near_deg, args.far_deg)
    if orbit:
        sets["orbit_near"] = [orbit[i].image_name for i in on]
        sets["orbit_far"] = [orbit[i].image_name for i in of_]
    # ---- edit-camera hull: every held-out (and arc_extra) camera inside / outside (module doc, HULL_RULE)
    hull_deg = float(getattr(args, "hull_deg", HULL_DEG))
    hull_tol = float(getattr(args, "hull_tol_deg", HULL_TOL_DEG))
    hcams = held + arcx
    hv = [vg.View.from_camera(c) for c in hcams]
    e_views = [s["view"] for s in sources]
    up = camera_up([v.R.cpu().numpy() for v in hv + e_views])
    hs = hull_split(np.stack([v.centre.numpy() for v in hv]) if hv else np.zeros((0, 3)),
                    np.stack([v.forward.numpy() for v in hv]) if hv else np.zeros((0, 3)),
                    np.stack([np.asarray(s["centre"], float).reshape(3) for s in sources]),
                    np.stack([v.forward.cpu().numpy() for v in e_views]), pivot, up, hull_deg, hull_tol)
    hull_of = {c.image_name: {"az_deg": float(hs["az_deg"][i]), "el_deg": float(hs["el_deg"][i]),
                              "in_dir_hull": bool(hs["in_dir_hull"][i]), "hull_dist_deg": float(hs["hull_dist_deg"][i]),
                              "radius": float(hs["radius"][i]), "radius_ratio": float(hs["radius_ratio"][i]),
                              "nearest_edit_deg": float(hs["nearest_deg"][i]),
                              "nearest_edit": sources[int(hs["nearest"][i])]["name"],
                              "outside": bool(hs["outside"][i])} for i, c in enumerate(hcams)}
    if arcx:
        sets["arc_in"] = [c.image_name for c in arcx if not hull_of[c.image_name]["outside"]]
        sets["arc_out"] = [c.image_name for c in arcx if hull_of[c.image_name]["outside"]]
    base_sets = list(sets)                     # the row tag of a grid view comes from these (near / far / orbit / arc)
    sets["hull_in"] = [c.image_name for c in held if not hull_of[c.image_name]["outside"]]
    sets["hull_out"] = [c.image_name for c in held if hull_of[c.image_name]["outside"]]
    far_set = set(sets["far"])
    sets["far_hull_in"] = [n for n in sets["hull_in"] if n in far_set]
    sets["far_hull_out"] = [n for n in sets["hull_out"] if n in far_set]
    nh = len(held)
    log(f"held-out training cameras {len(held)}: near (<= {args.near_deg} deg) {len(near)}, far (>= {args.far_deg} "
        f"deg) {len(far)}, between {len(mid)} (not scored); orbit cameras {len(orbit)}: near {len(on)}, far "
        f"{len(of_)}")
    log(f"edit-camera hull ({len(sources)} cameras of E, {hs['hull_vertices']} direction-hull vertices, E az "
        f"{hs['e_az_range'][0]:.1f}..{hs['e_az_range'][1]:.1f} el {hs['e_el_range'][0]:.1f}..{hs['e_el_range'][1]:.1f}"
        f" deg, hull_tol {hull_tol:g}, hull_deg {hull_deg:g}): inside {len(sets['hull_in'])} "
        f"({', '.join(n.split('/')[-1] for n in sets['hull_in'][:8])}), outside {len(sets['hull_out'])} of "
        f"{len(held)} held-out cameras; outside the direction hull {int((~hs['in_dir_hull'][:nh]).sum())}, > "
        f"hull_deg from every edit camera {int((hs['nearest_deg'][:nh] > hull_deg).sum())}"
        + (f"; arc cameras {len(arcx)}: inside {len(sets['arc_in'])}, outside {len(sets['arc_out'])}" if arcx else ""))
    scored = ([held[i] for i in near + far + mid] + [orbit[i] for i in on + of_]    # mid: scored for the hull sets
              + arcx)
    order_far = [held[i] for i in sorted(far, key=lambda i: ang_h[i])]
    rest = [held[i] for i in sorted(mid + near, key=lambda i: -ang_h[i])]
    n_grid = max(5, args.n_grid)
    grid = {"far": se.pick_grid(order_far, rest, n_grid),
            "near": se.pick_grid([held[i] for i in sorted(near, key=lambda i: ang_h[i])], [], n_grid)}
    if orbit:
        o_far = [orbit[i] for i in sorted(of_, key=lambda i: ang_o[i])]
        o_rest = [orbit[i] for i in sorted(on + om, key=lambda i: -ang_o[i])]
        grid["orbit"] = se.pick_grid(o_far, o_rest, n_grid)
    if sets["hull_out"]:
        h_out = sorted((c for c in held if hull_of[c.image_name]["outside"]),
                       key=lambda c: hull_of[c.image_name]["nearest_edit_deg"])
        grid["hull_out"] = se.pick_grid(h_out, [], n_grid)
    if arcx:                                   # spread from deepest inside to farthest outside E's direction hull
        a_ord = sorted(arcx, key=lambda c: (hull_of[c.image_name]["outside"], hull_of[c.image_name]["hull_dist_deg"],
                                            hull_of[c.image_name]["nearest_edit_deg"]))
        grid["arc"] = se.pick_grid(a_ord, [], n_grid)
    allc = held + orbit + arcx
    ang_of = {c.image_name: float(ang[i]) for i, c in enumerate(allc)}
    tile_cams = {c.image_name: c for v in grid.values() for c in v}
    need = {c.image_name: c for c in scored}
    need.update(tile_cams)
    scored_names = {c.image_name for c in scored}
    key_name = ctx.key.image_name
    keep_margin = resolve_keep_margin(args)
    # ---- C_E, warped colour and the original render per camera (model independent)
    cov, per_cov, tiles = {}, {}, {}
    t0 = time.time()
    for name, cam in need.items():
        t = ctx.teacher.get(name, d)
        view = vg.View.from_camera(cam).to(d)
        rgb_w, C, seen, src, winfo = coverage_at(sources, t["D0"], view, key_name, args)
        r0 = s2.render_np(cam, ctx.g0 if keep_ref is None else keep_ref, ctx.pipe)[0]
        mask = se.eval_mask(t["D0"], t["A0"], t["s_mask"], args.disc_rel)
        cov[name] = {"C": C.cpu(), "seen": seen.cpu(), "rgb_w": rgb_w.half().cpu(), "L_ref": se.abs_laplacian(r0).cpu(),
                     "mask": mask.cpu(), "r0": r0.float().cpu(),      # r0 full precision: keep clean of 'original' = 0
                     "S": None if t.get("s_mask") is None else vg._sq(t["s_mask"]).bool().cpu(),
                     "A0": None if t.get("s_mask") is None else vg._sq(t["A0"]).half().cpu()}   # V6: in-S alpha
        per_cov[name] = {**coverage_counts(C, seen, t["D0"], t["s_mask"]), "chosen_by_arc": chosen_by_arc(src, sources),
                         "warp_valid_share_per_source": {k: v for k, v in winfo["valid_share_per_source"].items()
                                                         if v > 0}}
        per_cov[name]["covered_share"] = se.ratio_of(per_cov[name]["covered_px"], per_cov[name]["d0_px"])
        if name in tile_cams:
            tiles[("original", name)] = r0.cpu()
            tiles[("C", name)] = coverage_tile(C, t["D0"]).cpu()
            tiles[("rgb_w", name)] = rgb_w.cpu()
    log(f"C_E at {len(need)} cameras from {len(sources)} images of E, {time.time() - t0:.0f} s; " + ", ".join(
        f"{k}: {v:.3f}" for k, v in ((k, aggregate_coverage(per_cov, n).get("covered_share")) for k, n in sets.items())
        if v is not None) + " covered share of D0 pixels")
    res = {"step": "VSE coverage (rung 0)", "run": getattr(args, "run", ""), "out": out, "E": e_info or {},
           "cameras": {"held": len(held), "orbit": len(orbit), "sets": sets,
                       "between": [held[i].image_name for i in mid],
                       "counts": {k: len(v) for k, v in sets.items()},
                       "angles": {c.image_name: {"dir_deg": float(dd[i]), "centre_deg": float(cd[i]),
                                                 "angle_deg": float(ang[i])} for i, c in enumerate(allc)},
                       "pivot": pivot.tolist(), "grid": {k: [c.image_name for c in v] for k, v in grid.items()},
                       "hull": {"rule": HULL_RULE, "hull_deg": hull_deg, "hull_tol_deg": hull_tol, "up": up.tolist(),
                                "edit_cameras": len(sources), "hull_vertices": int(hs["hull_vertices"]),
                                "e_az_range": hs["e_az_range"], "e_el_range": hs["e_el_range"],
                                "e_radius_range": hs["e_radius_range"],
                                "outside_by_dir_hull": int((~hs["in_dir_hull"][:nh]).sum()),
                                "outside_by_angle": int((hs["nearest_deg"][:nh] > hull_deg).sum()),
                                "arc_cameras": [c.image_name for c in arcx], "per_camera": hull_of}},
           "thresholds": {k: getattr(args, k) for k in ("near_deg", "far_deg", "glitter_ratio", "glitter_floor",
                                                        "disc_rel", "warp_tol", "warp_edge_rel", "warp_stretch_px",
                                                        "z_tol_rel", "max_sources", "key_s_depth", "arc_s_depth",
                                                        "orbit_stride", "decision_bar")},
           "keep_margin": keep_margin,
           "coverage": {k: aggregate_coverage(per_cov, v) for k, v in sets.items()},
           "coverage_per_camera": per_cov, "models": {}}
    # ---- every model: glitter split and covered PSNR
    for mname, path in models:
        tm = time.time()
        g, _ = se.load_model(ctx, s2, mname, path)
        per = {}
        for name, cam in need.items():
            c = cov[name]
            rgb, _, A_m = s2.render_np(cam, g, ctx.pipe)
            gl = glitter_mask(se.abs_laplacian(rgb), c["L_ref"], c["mask"], args.glitter_ratio, args.glitter_floor)
            if name in scored_names:
                per[name] = {**glitter_split(gl, c["C"], c["seen"], c["mask"]),
                             **covered_err_sums(rgb, c["rgb_w"].float(), c["C"], c["mask"]),
                             **keep_err_sums(rgb, c["r0"], c["C"], c["seen"], c["mask"], c["S"], keep_margin)}
                per[name]["psnr_covered"] = psnr_from(per[name]["se_cov"], per[name]["n_cov"])
                per[name]["psnr_keep_uncovered"] = psnr_from(per[name]["se_keep"], per[name]["n_keep"])
                per[name]["psnr_keep_uncovered_margin"] = psnr_from(per[name]["se_keep_m"], per[name]["n_keep_m"])
                if c["S"] is not None:         # V6: in-S alpha deficit (additive keys)
                    sa, na = s_alpha_sums(A_m, c["A0"], c["S"])
                    per[name].update(s_alpha_sum=sa, s_alpha_px=na, s_alpha_deficit=sa / na if na else None)
            if name in tile_cams:
                tiles[(mname, name)] = rgb.cpu()
                tiles[("gl", mname, name)] = glitter_tile(rgb, gl, c["C"], c["seen"]).cpu()
                tiles[("keep", mname, name)] = keep_diff_tile(rgb, c["r0"], keep_mask(c["C"], c["seen"], c["mask"])
                                                              ).cpu()
        res["models"][mname] = {"path": path or "ctx.g0 (loaded GW model)",
                                "sets": {k: aggregate_model(per, v) for k, v in sets.items()}, "per_camera": per}
        # V6 (additive keys only): the in-S alpha deficit per non-empty set, the far cameras in angle bands
        for k, v in sets.items():
            sp = s_alpha_pool(per, v) if v else None
            if sp is not None:
                res["models"][mname]["sets"][k]["s_alpha_deficit"] = sp
        if sets["far"]:
            fb = far_bands_block(per, per_cov, sets["far"], ang_of)
            res["models"][mname]["far_bands"] = fb
            res["models"][mname]["sets"]["far"]["far_bands"] = fb
        fs = res["models"][mname]["sets"]["far"]
        log(f"{mname}: {time.time() - tm:.0f} s; far glitter {fs.get('glitter_px')} px, covered share "
            f"{fs.get('glitter_covered_share')}, covered + seen-only share {fs.get('glitter_seen_share')}, PSNR on "
            f"covered {fs.get('psnr_covered')}, PSNR vs original on uncovered {fs.get('psnr_keep_uncovered')} (margin "
            f"{fs.get('psnr_keep_uncovered_margin')}, bad share {fs.get('keep_bad_share')})")
        if mname != "original":
            del g
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # ---- decision
    fc = res["coverage"]["far"]
    dec = {}
    for mname, _ in models[1:]:
        fs = res["models"][mname]["sets"]["far"]
        sh, ss = fs.get("glitter_covered_share"), fs.get("glitter_seen_share")
        dec[mname] = {"far_glitter_covered_share": sh, "far_glitter_seen_share": ss,
                      "far_glitter_px": fs.get("glitter_px"), "far_psnr_covered": fs.get("psnr_covered"),
                      "reading": decision_text(ss, args.decision_bar, seen=True),
                      "reading_strict": decision_text(sh, args.decision_bar)}
    res["decision"] = {"far_covered_share_of_D0": fc.get("covered_share"), "bar": args.decision_bar, "models": dec}
    res["gate"] = gate_block(res, ref_names(getattr(args, "ref_model", [])), keep_margin)
    log(gate_line(res))
    # ---- grids
    edited = [nm for nm, _ in models[1:]]
    titles = (["Original GW"] + [f"{nm} render" for nm in edited] +
              ["C_E (white: covered by E on D0; black: uncovered; grey: no D0)",
               "warped edited colour (black: uncovered)"] +
              [f"glitter {nm} (green: covered, yellow: seen-only, red: unseen; |Lap| > {args.glitter_ratio:g}x "
               f"original)"
               for nm in edited] +
              [f"uncovered: |render - original| {nm} (x{KEEP_GAIN:g} on uncovered px: black = unchanged, white = "
               f"changed; blue: covered / seen-only / S / D0 edge, not scored)" for nm in edited])
    for kind, gc in grid.items():
        if not gc:
            continue
        rows_ = []
        for cam in gc:
            n = cam.image_name
            ims = ([tiles[("original", n)]] + [tiles[(nm, n)] for nm in edited] + [tiles[("C", n)], tiles[("rgb_w", n)]]
                   + [tiles[("gl", nm, n)] for nm in edited] + [tiles[("keep", nm, n)] for nm in edited])
            tag = next((k for k in base_sets if n in sets[k]), "between")
            cs = per_cov[n]["covered_share"]
            hl = ""
            if n in hull_of:
                hl = (f", hull {'out' if hull_of[n]['outside'] else 'in'} ({hull_of[n]['hull_dist_deg']:.1f} deg out "
                      f"of E's directions, nearest edit {hull_of[n]['nearest_edit_deg']:.0f} deg)")
            rows_.append((f"{n.split('/')[-1]} {ang_of[n]:.0f} deg ({tag}) C_E {100 * (cs or 0):.0f}%{hl}",
                          [se._pil(x) for x in ims]))
        hdr = (f"VSE coverage (rung 0), {kind} cameras: C_E = E (K0 + {len(sources) - 1} accepted arc targets) warped "
               f"onto the ORIGINAL model's depth D0 (no fitted depth, no alpha gate); angle to K0 near <= "
               f"{args.near_deg:.0f}, far >= {args.far_deg:.0f} deg; glitter scored outside S, off D0 edges")
        if kind == "hull_out":
            hdr += (f"; these held-out cameras are OUTSIDE the edit-camera hull (direction from the pivot > "
                    f"{hull_tol:g} deg outside E's direction hull, or > {hull_deg:g} deg from the nearest edit camera)")
        if kind == "arc":
            hdr += (f"; non-target frames of E's arcs, from inside to outside E's direction hull (tolerance "
                    f"{hull_tol:g} deg)")
        save_grid(os.path.join(out, f"grid_{kind}.jpg"), rows_, titles, getattr(args, "grid_width", 360), hdr)
    return res


def decision_line(res):
    """One line: per model, the share of far glitter pixels that are covered, seen-only, and both (fixable without a
    generator), and the reading on the fixable share."""
    dec = res["decision"]
    pc = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"                    # noqa: E731
    parts = []
    for nm, v in dec["models"].items():
        sh, ss = v["far_glitter_covered_share"], v.get("far_glitter_seen_share")
        so = None if sh is None or ss is None else ss - sh
        parts.append(f"{nm} covered {pc(sh)} (+ seen-only {pc(so)} = fixable without a generator {pc(ss)}) of "
                     f"{v['far_glitter_px']} px -> {v['reading']}")
    cs = dec["far_covered_share_of_D0"]
    return (f"DECISION (far held-out cameras; C_E covers {pc(cs)} of D0 pixels): far glitter pixels: "
            + ("; ".join(parts) if parts else "no edited model scored"))


# ====================================================================== GPU job
def orbit_cameras(ctx, path, stride):
    """Every stride-th frame of the orbit path as cameras 'orbit/<k>' (the path's size and FoV; frame k's OpenCV
    w2c)."""
    P = json.load(open(path))
    cams = []
    for k in range(0, len(P["frames"]), stride):
        cams.append(vg.make_camera(np.asarray(P["frames"][k]["w2c"], dtype=np.float64), P["fovx"], P["fovy"],
                                   P["width"], P["height"], f"orbit/{k:03d}", 30000 + k))
    return cams


def arc_eval_cameras(e_info, stride, arc_cams_fn):
    """--arc_stride: every stride-th frame k > 0 of each arc of E (e_info["arcs"], build_E's frames = the accepted
    targets) that is NOT one of its targets. arc_cams_fn(arc) -> that arc's 81 cameras (vse_s3.arc_cams). Between
    two targets a frame lies inside E's direction hull by construction; past the last target (62-80) it extends
    beyond E."""
    if stride <= 0:
        return []
    out = []
    for arc, ai in (e_info.get("arcs") or {}).items():
        tg = {int(k) for k in ai.get("frames", [])}
        out += [cam for k, cam in enumerate(arc_cams_fn(arc)) if k > 0 and k % stride == 0 and k not in tg]
    return out


def main():
    from beags.common import parse_args
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_s3 as s3
    dataset, pipe, opt, args = parse_args("VSE coverage (rung 0)", add_args)
    t0 = time.time()
    args.run = args.run or "output/editing/vse/mip360_kitchen/s3/x1/render_x0eval"
    models = [("original", None)] + se.parse_models((args.models or default_models(args.run))
                                                    + list(args.ref_model or []))
    run = s2.Run(args.run)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.run)),
                                   "coverage_" + os.path.basename(os.path.normpath(args.run)))
    os.makedirs(out, exist_ok=True)
    s3.seed_all(args)
    ctx = s3.make_s3_ctx(dataset, pipe, opt, args, run)
    _, S, _, kd, I_key, valid_key, _ = s3.key_meta(ctx, ctx.s2run)    # sets S in the teacher; kd = key/depth.pt
    orbit = []
    if args.orbit_stride > 0:
        orbit = orbit_cameras(ctx, args.key_path, args.orbit_stride)
        for cam in orbit:
            ctx.teacher.add(cam, ctx.g0, ctx.pipe, "orbit")
        ctx.teacher.set_support(S, names=[c.image_name for c in orbit])
    d = se._dev()
    sources, e_info = build_E(ctx, s2, run("targets"), args, I_key, valid_key, kd, d)
    # wiring check: K0 onto its own source depth
    k0 = sources[0]
    _, Ck, _, _, _ = coverage_at([k0], k0["D"], k0["view"], ctx.key.image_name, args)
    e_info["k0_self_coverage"] = se.ratio_of(int((Ck & k0["valid"]).sum()), int(k0["valid"].sum()))
    log(f"E: {e_info['sources']} images (K0 + {json.dumps({a: len(v['frames']) for a, v in e_info['arcs'].items()})});"
        f" K0 self-coverage {e_info['k0_self_coverage']}")
    arcx = arc_eval_cameras(e_info, args.arc_stride, lambda a: s3.arc_cams(ctx, a, run))
    new = [c for c in arcx if c.image_name not in ctx.teacher.entries]
    for cam in new:
        ctx.teacher.add(cam, ctx.g0, ctx.pipe, "arc_eval")
    if new:
        ctx.teacher.set_support(S, names=[c.image_name for c in new])
    if arcx:
        log(f"--arc_stride {args.arc_stride}: {len(arcx)} non-target arc cameras ({len(new)} new teacher entries)")
    res = run_coverage(ctx, s2, args, models, sources, out, s1.save_grid, orbit, e_info, arcx)
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"done in {res['seconds']:.0f} s -> {out}/metrics.json")
    log(decision_line(res))
    log(gate_line(res))


if __name__ == "__main__":
    main()
