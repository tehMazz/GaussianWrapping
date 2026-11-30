"""G3 consolidation analysis tools (analyst reply 33; GLOSSARY.md section 9 "consolidation tools"). Read-only
diagnostics on a FINISHED G3 iteration run dir (g3_loop/it<N>): nothing in the run dir is rewritten, everything new
goes under <run>/consolidate/. vse_s3 is imported read-only (another session owns its edits); every eval quantity is
computed by the SAME vse_s3 functions the k1 eval used (geom_checks' lfs_violations thresholds, eval_cams' held-out
pick, eval_edit_teacher's edit-aware depths, load_targets' stored-target loader, replay_errors' scored-pixel PSNR),
never reimplemented maths.

Subcommands (the positional `cmd`; GPU, slurm/vse_consolidate.sh):
  lfs_maps   reply 10/33 feature 1 (+ reply 35 diag 1 with --orbit 1): per-view L_fs violation MAPS (front = mass in
             front of the edit-aware teacher depth, red; behind = mass behind D0, blue) on the SAME held-out training
             views the k1 eval's geometry pass scored (vse_s3.eval_cams, checked against metrics_k1.json's
             eval_train_cameras), over the run's final state; per-region (bulldozer / table+snow / background,
             composite_metrics yellow/snow classes on the render) front/behind shares to lfs_regions.json; --vs adds
             a second run's rows + a per-region delta. --orbit 1: the same maps on the orbit video's camera path
             (every 8th frame + 120-136 densely; D0 = the ORIGINAL model rendered at those poses) -> grid_lfs_orbit.jpg
             + the per-frame background front share under "orbit" (a region red here but not in the held-out maps is a
             direction-specific floater: content visible only from directions no camera checks).
  arc_audit  reply 33 item 3: per stored target frame of --arc, PSNR of the final state on the scored pixels (W > 0)
             vs the stored target (vse_s3.replay_errors), sorted worst first -> arc_audit_<arc>.json + a titled grid
             of the worst 6 frames; frames > 2 dB below the arc median are flagged "T5 drop candidates" (the
             consolidation fit may drop the worst 10%).
  lfs_split  reply 30 check 3: the eval's free-space aggregate recomputed on (a) the S support projection, (b) the
             S1 \\ S projection (K1's added support, vse_s3.k1_support / support_union) and (c) the eval's own domain
             (outside S1) -> lfs_split.json.
  plume      reply 35 diag 2: one orbit frame (--frame) rendered three ways (as is / SH degree 0 / newborn rows
             removed: state.pt extras vse_born_it >= 0, the prune/split-newborn-only marker, opacity -> 0 on a CLONED
             row set) -> plume_frame<k>.jpg + the decision tree in plume.json (gone at SH0 = view-dependent SH colour;
             gone without newborns = newborn geometry floaters; survives both = moved original rows).
  vtest      reply 36: four cleaned states of the FINAL k1 state, rendered and evaluated, NO fitting, the saved
             state never rewritten. Per row: (a) drift vs the g2f start state (dRGB = C0 max |d f_dc|, dAlpha =
             |d sigmoid|, |dxyz| in S-grid voxels; rows matched by vg_orig_id, start-state newborns by bit-exact
             xyz - the vse_touch_diag rule), (b) K1-side supervision mass (edit_lobe gradient trick over key/K1 +
             the stored K1H+/K1H-/K1U targets on their W > 0 pixels, a FRESH lobe of the FINAL state - never
             <run>/k1/lobe.pt, which caches the START state over E0), (c) the lobe cone half-angle theta_i.
             V0 = as is; V1 = newborns (raw vse_born_it >= 0) with mass < 1 px pruned (opacity -> 0); V2 =
             gate-TRAINABLE originals (vg_orig_id > 0, vse_fv_train) reverted to g2f where they moved
             (dRGB >= 0.10 | dAlpha >= 0.20 | |dxyz| >= 0.5 voxel) AND (mass < 1 px OR theta < 20 deg);
             V3 = V1 + V2. Gate-fixed rows (vse_fv_fix_id > 0) are NEVER reverted: their zero drift is re-asserted
             per row and violations reported. Reply 42 adds V5r / V5p: per-row PLUME mass (the same gradient trick
             on the V0 state at orbit 126-133, masked to front-violation ∧ V0-background pixels) vs EDIT mass
             (K0 + the g2f fan targets' stored W > 0 + the warp targets' covered masks, rebuilt read-only from
             args/k1_fit.json's recorded flags and mirror-checked against the fit's own k1_fit/metrics.json record:
             camera set, per-camera used flags, target count, covered shares - an impossible OR unverifiable rebuild
             (no mirror record) ships NO warp columns and is LOGGED LOUDLY in vtest.json, never silent + the reused
             49 K1-side columns); rows with plume >= 1 px
             and plume/(plume+edit) >= 0.8 are the selection (size / V2 overlap / newborn-original split logged),
             V5r reverts its matched originals to g2f and prunes its newborns, V5p prunes the whole set. The
             decision tree is the ANALYST'S (fixed in advance) - the tool only reports. Outputs under
             <run>/consolidate/vtest/: grid_vtest_orbit.jpg, grid_vtest_zoom.jpg (plume crops + the TRACK-SNOW crop
             of the K1 key), vtest.json (+ its "V5" block), and a printed decision-support summary (plume reduction
             / edit preservation / held-out L_fs).

Flags: the k1 eval's recorded flags (args/k1_eval.json: k_new, g2_run, s2_run, pass_lfs_teacher, x1_seen_tol, S grid,
eval sizes) are ADOPTED over the CLI so the mirrors are exact (logged loudly); a run without that record is refused.

Usage (repo root, GW env):
    python gaussian_wrapping/vse_consolidate.py lfs_maps -m output/recon/gw_beags/mip360_kitchen/train \\
        --iteration 30000 --run output/editing/fv/mip360_kitchen/g3_loop/it1b --hole depth \\
        --key_path output/editing/vace/mip360_kitchen/smoke/path.json \\
        --keyframe output/editing/vace/mip360_kitchen/smoke/keyframe.png [--views 6] [--vs <other run>] [--orbit 1]
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from beags import composite_metrics as cmet
from beags import edit_lobe as el
from beags import vse_geom as vg

ORBIT_STRIDE = 8                 # reply 35 diag 1: every 8th orbit frame ...
ORBIT_DENSE = (120, 136)         # ... plus this frame range densely (the plume sector)
DROP_GAP_DB = 2.0                # reply 33 item 3: > 2 dB below the arc median = T5 drop candidate
SPLIT_STRAY_TOL = 0.02           # lfs_split: S-projection pixels allowed past the S1 projection (the union grid is
                                 # re-origined by vse_s3.support_union, so silhouette edges can disagree ~half a voxel)
WORST_GRID = 6
REGIONS = ("bulldozer", "table_snow", "background")
# flags of the finished k1 eval adopted from args/k1_eval.json (mirror-exactness over CLI convenience)
ADOPT_KEYS = ("k_new", "g2_run", "s2_run", "start_state", "max_eval_train", "lfs_prior_cams", "x1_seen_tol",
              "pass_lfs_teacher", "s_voxel_cm", "s_dilate", "s_max_cells")

# vtest (reply 36): variant thresholds. The drift bars mirror edit_lobe's E-class deltas (EV_DELTA_RGB / _ALPHA),
# the mass floor its MIN_PX; |dxyz| is in S-grid voxels (s_voxel_cm / 100 * units_per_m world units each).
VT_DRGB = el.EV_DELTA_RGB        # 0.10 SH0 RGB units: a "moved colour" row
VT_DALPHA = el.EV_DELTA_ALPHA    # 0.20 activated-opacity units
VT_DXYZ_VOX = 0.5                # voxels: a "moved position" row
VT_MASS_PX = el.MIN_PX           # 1 px blend mass: below it = "no real K1-side supervision"
VT_THETA_DEG = 20.0              # cone half-angle below this = "supervised only from a narrow cone" (reply 36
                                 # risk: the bar is unvalidated against this camera geometry; AND-ed with drift)
BORN_EARLIER = -2                # raw vse_born_it of rows born in a PREVIOUS fit (vse_s2.BORN_EARLIER)
VT_ORBIT_EVAL = tuple(range(120, 137)) + (32, 64, 192)   # evaluated orbit frames (120-136 = the plume sector)
VT_PLUME_FRAMES = (126, 127, 128, 129, 130, 131, 132, 133)   # "plume reduction" = bg front share over these
VT_GRID_FRAMES = (120, 124, 128, 132, 136)               # orbit columns of grid_vtest_orbit.jpg
VT_ZOOM_FRAMES = (126, 128, 130, 133)                    # plume-crop columns of grid_vtest_zoom.jpg
VT_ARC_FRAME = 8                 # K1H+/- grid frame: a PURE render (frame 8 is NOT a stored target frame; the
                                 # accepted/stored frames are 1, 5, ..., 61 - vse_s1.ACCEPTED), via s3.arc_cams
VT_DIFF_PX = 2.0 / 255.0         # a pixel counts as "changed between variants" above this mean |dRGB|
VT_TOUCH_TOL = 1e-6              # touched-row indicator blend mass at or below this = "no touched row contributes"
VT_VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5r", "V5p")
# V5 (analyst reply 42): plume-attribution selection. plume mass = the gradient trick on the V0 (final) state at the
# orbit plume poses, masked to front-violation ∧ V0-background pixels (NOT a box: a box would catch table-edge snow);
# edit mass = the same trick over EVERY edit-target camera (K0 + the g2f fan targets' stored W > 0 + the warp
# targets' covered K + the 49 K1-side cameras, whose columns the existing wsum pass already holds and are REUSED).
V5_RATIO = 0.8                   # reply 42: plume/(plume + edit) >= this = "mostly visible in the defect, barely
                                 # in any edited view"; the >= 1 px floor is VT_MASS_PX. The decision tree is the
                                 # ANALYST'S (fixed in advance) - this tool only reports.
V5_WARP_KEYS = ("warp_targets", "warp_stride", "warp_min_cov", "warp_seen", "w_warp", "warp_uncovered",
                "w_unc", "unc_margin", "unc_exclude_s", "disc_rel", "replay_k_drop")
                                 # the fit's warp flags: NOT in ADOPT_KEYS (args/k1_eval.json never records them), so
                                 # V5 reads args/k1_fit.json itself. disc_rel (reply 42 review fix): unc_config reads
                                 # it when --warp_uncovered is on, and it moves ONLY the uncovered exclusions - which
                                 # can flip a camera's use = trained_px + unc_trained_px > 0 decision WITHOUT touching
                                 # covered_share. It is adopted when the record carries it; older k1_fit records never
                                 # do (vse_s3.step_args never owned it), so the mirror additionally compares the
                                 # per-camera 'used' flags + the target count (v5_warp_mirror_check), which such a
                                 # drift cannot pass
V5_WARP_SHARE_TOL = 1e-3         # rebuilt covered_share may differ from the fit's own record by at most this


def log(msg):
    print(f"[vse_consolidate] {msg}", flush=True)


def add_args(parser):
    import vse_s3 as s3
    s3.add_args(parser)                          # cmd positional, --run, --s2_run, --g2_run, --k_new, eval flags ...
    parser.add_argument("--views", type=int, default=6, help="lfs_maps: held-out views (subset of the eval's)")
    parser.add_argument("--vs", default="", help="lfs_maps: second run dir compared row by row + region deltas")
    parser.add_argument("--orbit", type=int, default=0, help="lfs_maps: 1 = also the orbit-path maps (reply 35)")
    parser.add_argument("--arc", default="K1H-", help="arc_audit: the stored arc to audit")
    parser.add_argument("--frame", type=int, default=128, help="plume: orbit frame index")
    parser.add_argument("--p2_tags", default="p2a,p2b,p2c",
                        help="p2_compare (reply 48): comma list of p2/<tag> arms compared against the start")
    parser.add_argument("--p2cmp_frames", default="126,128,130,133",
                        help="p2_compare: orbit path frames for the fog crops + plume numbers")


# ====================================================================== pure helpers (CPU, tests/test_consolidate.py)
def violation_maps(D, D0, A0, s_mask=None, Dt=None, tau_add=vg.TAU_ADD, tau_rm_rel=vg.TAU_RM_REL, a0_min=vg.A0_MIN):
    """Per-pixel MAP form of vse_s3.lfs_violations (reply 10/33): identical masks and thresholds, as boolean maps.
    front = D < teacher - tau_add where the teacher is the edit-aware depth Dt when given (geom_checks' acc_e: snow an
    edited view shows is not free space), else D0; behind = D > D0 + tau_rm_rel * D0 ALWAYS against D0 (the edit
    teacher is only ever nearer). Returns {"valid", "with_depth", "front", "behind", "hole"} (H, W) bool maps whose
    sums equal the vse_s3.lfs_violations counts (asserted on the GPU path)."""
    D, D0, A0 = vg._sq(D).float(), vg._sq(D0).float().to(vg._sq(D)), vg._sq(A0).float().to(vg._sq(D))
    valid = (A0 > a0_min) & (D0 > 0)
    if s_mask is not None:
        valid &= ~vg._sq(s_mask).bool().to(valid.device)
    has = valid & (D > 0)
    Df = D0 if Dt is None else vg._sq(Dt).float().to(D.device)
    return {"valid": valid, "with_depth": has, "front": has & (D < Df - tau_add),
            "behind": has & (D > D0 + tau_rm_rel * D0), "hole": valid & (D <= 0)}


def check_maps_vs_aggregate(maps, D, D0, A0, s_mask, Dt, tau_add):
    """Loud self-check: the map sums equal vse_s3.lfs_violations run on the same inputs (reuse, not reinvention)."""
    import vse_s3 as s3
    c = s3.lfs_violations(D, D0, A0, s_mask, tau_add)
    ce = c if Dt is None else s3.lfs_violations(D, Dt, A0, s_mask, tau_add)
    want = {"valid": c["valid"], "with_depth": c["with_depth"], "front": ce["front"], "behind": c["behind"],
            "hole": c["hole"]}
    got = {k: int(maps[k].sum()) for k in want}
    if got != want:
        raise SystemExit(f"[vse_consolidate] violation_maps disagrees with vse_s3.lfs_violations: {got} != {want}")


def dilate_mask(m, r):
    """(H, W) bool mask grown by r pixels (square structuring element)."""
    if r <= 0:
        return m.bool()
    return F.max_pool2d(m.float()[None, None], 2 * r + 1, stride=1, padding=r)[0, 0] > 0


def region_masks(rgb, dilate_px=8):
    """(bulldozer, table_snow, background) partition of the frame from the RENDER (reply 33 feature 1):
    bulldozer = composite_metrics yellow-class pixels dilated by `dilate_px`; table_snow = the snow class off the
    bulldozer; background = the rest. The three masks partition the frame (tests assert it)."""
    lab = cmet.rgb_to_lab(rgb.detach().float().cpu())
    bull = dilate_mask(cmet.yellow_mask(lab), dilate_px)
    snow = cmet.snow_mask(lab) & ~bull
    return {"bulldozer": bull, "table_snow": snow, "background": ~(bull | snow)}


def violation_overlay(rgb, front, behind):
    """Violation tile: the render at 40% alpha as context, front violations solid red, behind solid blue."""
    out = rgb.detach().float().cpu().clamp(0, 1) * 0.4
    f, b = front.cpu(), behind.cpu()
    out[:, f] = torch.tensor([1.0, 0.0, 0.0]).view(3, 1)
    out[:, b] = torch.tensor([0.0, 0.3, 1.0]).view(3, 1)
    return out


def region_shares(maps, regions):
    """Per region: front/behind violation counts and shares over the region's teacher-valid depth pixels."""
    out = {}
    for name, m in regions.items():
        m = m.to(maps["with_depth"].device)
        n = int((maps["with_depth"] & m).sum())
        fr, be = int((maps["front"] & m).sum()), int((maps["behind"] & m).sum())
        out[name] = {"with_depth": n, "front": fr, "behind": be,
                     "front_share": fr / max(n, 1), "behind_share": be / max(n, 1)}
    return out


def pool_region_shares(per_view):
    """Pooled region table over views: counts summed, shares recomputed."""
    out = {}
    for r in REGIONS:
        n = sum(v[r]["with_depth"] for v in per_view)
        fr, be = sum(v[r]["front"] for v in per_view), sum(v[r]["behind"] for v in per_view)
        out[r] = {"with_depth": n, "front": fr, "behind": be,
                  "front_share": fr / max(n, 1), "behind_share": be / max(n, 1)}
    return out


def flag_drop_candidates(entries, gap_db=DROP_GAP_DB):
    """arc_audit sorting + flags (reply 33 item 3): entries = [{name, psnr_W, ...}]; returns (sorted worst first,
    median psnr_W, each entry gains t5_drop_candidate = psnr_W < median - gap_db)."""
    vals = [e["psnr_W"] for e in entries if e["psnr_W"] is not None]
    med = float(np.median(vals)) if vals else None
    rows = sorted(entries, key=lambda e: (e["psnr_W"] is None, e["psnr_W"]))
    for e in rows:
        e["t5_drop_candidate"] = bool(med is not None and e["psnr_W"] is not None and e["psnr_W"] < med - gap_db)
    return rows, med


def split_domains(m_s, m_s1, stray_tol=None):
    """lfs_split domains (reply 30 check 3): (S projection clipped to S1, S1 \\ S projection). Disjoint by
    construction and together they cover the S1 projection. vse_s3.support_union rebuilds S1 from voxel CENTRES on a
    grid with a NEW origin (SupportGrid.from_points), so the S projection can poke ~half a voxel past the S1
    projection at silhouette boundaries: up to SPLIT_STRAY_TOL of S's pixels are clipped to S1 (d_s = m_s & m_s1,
    logged); a larger stray share means the union grid genuinely lost S voxels -> loud refusal."""
    stray_tol = SPLIT_STRAY_TOL if stray_tol is None else stray_tol
    m_s, m_s1 = m_s.bool(), m_s1.bool().to(m_s.device)
    stray, n_s = int((m_s & ~m_s1).sum()), int(m_s.sum())
    if stray > stray_tol * max(n_s, 1):
        raise SystemExit(f"[vse_consolidate] {stray}/{n_s} px of the S projection fall outside the S1 projection "
                         f"(> the {stray_tol:.0%} boundary tolerance): S1 = S u S(K1) lost S voxels "
                         f"(vse_s3.support_union) - refusing")
    if stray:
        log(f"split_domains: {stray}/{n_s} px of the S projection clipped to S1 (union-grid re-origin boundary "
            f"offset, within the {stray_tol:.0%} tolerance)")
    d_s = m_s & m_s1
    return d_s, m_s1 & ~d_s


def orbit_frame_ids(n, stride=ORBIT_STRIDE, dense=ORBIT_DENSE):
    """reply 35 diag 1 frame pick: every stride-th of the n orbit frames plus dense[0]..dense[1] densely."""
    ids = set(range(0, n, stride)) | set(range(dense[0], min(dense[1], n - 1) + 1))
    return sorted(ids)


def psnr_db(a, b, mask=None):
    """PSNR of two (3, H, W) images on mask pixels (None = all); None when the mask is empty."""
    d = (a.float() - b.float().to(a.device)) ** 2
    if mask is not None:
        if not bool(mask.any()):
            return None
        d = d[:, mask.to(a.device)]
    mse = float(d.mean())
    return float("inf") if mse == 0 else -10.0 * np.log10(mse)


# ====================================================================== vtest pure helpers (reply 36; CPU tests)
def vtest_match(st_model, st_start):
    """Row correspondence between two RAW state dicts (torch.load of state.pt; reply 36 verified matching rule,
    the one vse_touch_diag implements and tests): (1) rows with vg_orig_id > 0 on both sides match by exact id
    (unique by construction, vse_s1.fresh_model; duplicates or a missing extra refuse loudly); (2) model rows with
    raw vse_born_it == BORN_EARLIER (-2) are the start state's own newborns (vg_orig_id 0) and match by BIT-EXACT
    xyz only (one-to-one; a moved -2 row has NO defined drift and stays unmatched - reported, never guessed);
    (3) raw vse_born_it >= 0 rows were born in the fit that saved st_model and match nothing.
    -> {idx (N,) start row per model row (-1 none), newborn, born_earlier, orig (N,) bool, counts}."""
    import vse_touch_diag as vtd
    for nm, st in (("model", st_model), ("start", st_start)):
        for k in ("vg_orig_id", "vse_born_it"):
            if k not in st.get("extras", {}):
                raise SystemExit(f"[vse_consolidate] vtest: the {nm} state carries no {k} extra - the row match "
                                 f"would be a guess - refusing")
    oid_m = st_model["extras"]["vg_orig_id"].reshape(-1).long()
    oid_s = st_start["extras"]["vg_orig_id"].reshape(-1).long()
    born = st_model["extras"]["vse_born_it"].reshape(-1).long()
    try:
        idx = vtd.match_rows(oid_m, oid_s)
    except ValueError as e:
        raise SystemExit(f"[vse_consolidate] vtest: {e} - refusing")
    newborn = born >= 0
    earlier = born == BORN_EARLIER
    if bool((idx[newborn | earlier] >= 0).any()):
        raise SystemExit("[vse_consolidate] vtest: a newborn / born-earlier row (vg_orig_id should be 0) carries a "
                         "positive vg_orig_id match - the extras are inconsistent - refusing")
    rows_e = torch.nonzero(earlier).squeeze(1)
    cand = torch.nonzero(oid_s == 0).squeeze(1)
    if rows_e.numel() and cand.numel():
        hit = vtd.match_exact_xyz(st_model["tensors"]["_xyz"][rows_e], st_start["tensors"]["_xyz"][cand])
        ok = hit >= 0
        idx[rows_e[ok]] = cand[hit[ok]]
    counts = {"model_rows": int(oid_m.numel()), "start_rows": int(oid_s.numel()),
              "originals_id_matched": int(((oid_m > 0) & (idx >= 0)).sum()),
              "originals_unmatched": int(((oid_m > 0) & (idx < 0)).sum()),
              "born_earlier": int(earlier.sum()),
              "born_earlier_xyz_matched": int((earlier & (idx >= 0)).sum()),
              "born_earlier_unmatched_moved": int((earlier & (idx < 0)).sum()),
              "fit_newborns": int(newborn.sum())}
    return {"idx": idx, "newborn": newborn, "born_earlier": earlier, "orig": oid_m > 0, "counts": counts}


def vtest_drift(mt, st, idx, voxel):
    """Per-row drift of the model tensors vs the matched start rows (reply 36 (a); NaN where idx < 0 = no match):
    drgb = C0 x max channel |d f_dc| (SH0 RGB units, edit_lobe.row_deltas' rule), dalpha = |d sigmoid(opacity)|,
    dxyz_vox = ||d xyz|| / voxel (the S-grid edge in world units). -> {drgb, dalpha, dxyz_vox (N,), defined (N,)}."""
    if not float(voxel) > 0:
        raise ValueError(f"vtest_drift: voxel edge must be > 0, got {voxel}")
    idx = idx.reshape(-1).long()
    n = idx.numel()
    m = idx >= 0
    j = idx[m]
    out = {k: torch.full((n,), float("nan")) for k in ("drgb", "dalpha", "dxyz_vox")}
    if j.numel():
        out["drgb"][m] = el.C0SH * (mt["_features_dc"][m].float()
                                    - st["_features_dc"][j].float()).reshape(int(m.sum()), -1).abs().amax(1)
        out["dalpha"][m] = (torch.sigmoid(mt["_opacity"][m].float())
                            - torch.sigmoid(st["_opacity"][j].float())).abs().reshape(-1)
        out["dxyz_vox"][m] = (mt["_xyz"][m].float() - st["_xyz"][j].float()).norm(dim=1) / float(voxel)
    out["defined"] = m
    return out


def vtest_v2_mask(trainable_orig, drift, wsum, theta, drgb=VT_DRGB, dalpha=VT_DALPHA, dxyz_vox=VT_DXYZ_VOX,
                  mass_px=VT_MASS_PX, theta_deg=VT_THETA_DEG):
    """V2's revert predicate (reply 36): gate-TRAINABLE ORIGINAL rows (vg_orig_id > 0 AND vse_fv_train - the FINAL
    state's own extras, so gate-fixed rows are excluded by construction and NEVER reverted), with defined drift,
    that moved (drgb | dalpha | dxyz over the bars) AND lack real supervision (K1-side mass < mass_px) OR are
    supervised only from a narrow cone (theta < theta_deg). -> (N,) bool."""
    nz = lambda x: torch.nan_to_num(x.float(), nan=-1.0)                  # noqa: E731
    moved = (nz(drift["drgb"]) >= float(drgb)) | (nz(drift["dalpha"]) >= float(dalpha)) \
        | (nz(drift["dxyz_vox"]) >= float(dxyz_vox))
    narrow = (wsum.reshape(-1).float() < float(mass_px)) | (theta.reshape(-1).float() < math.radians(theta_deg))
    return trainable_orig.reshape(-1).bool() & drift["defined"] & moved & narrow


def v5_plume_mask(front, background):
    """reply 42 V5 step 1: the plume pixels of ONE orbit frame = the front-violation pixels ∧ the BACKGROUND region
    of that frame's V0 render (NOT a box - a box would catch table-edge snow, which region_masks puts in table_snow,
    never in background). -> (H, W) bool on the CPU."""
    return vg._sq(front).bool().cpu() & vg._sq(background).bool().cpu()


def vtest_v5_mask(plume_mass, edit_mass, min_px=VT_MASS_PX, ratio=V5_RATIO):
    """reply 42 V5 step 4, the ANALYST'S selection predicate (fixed in advance - this tool only reports): rows with
    plume_mass >= min_px (at least 1 px really visible in the defect) AND plume_mass / (plume_mass + edit_mass) >=
    ratio ("mostly visible in the defect, barely in any edited view"). Both masses are blend masses from the same
    gradient trick, so their units agree. -> (N,) bool."""
    p = plume_mass.reshape(-1).float()
    e = edit_mass.reshape(-1).float()
    if p.shape != e.shape:
        raise ValueError(f"vtest_v5_mask: plume mass has {p.shape[0]} rows, edit mass {e.shape[0]}")
    if bool((p < 0).any()) or bool((e < 0).any()):
        raise ValueError("vtest_v5_mask: blend masses are sums of alpha*T and can never be negative - a negative "
                         "value means the inputs are not masses")
    return (p >= float(min_px)) & (p / (p + e).clamp_min(1e-12) >= float(ratio))


def vtest_v5_split(sel, idx):
    """reply 42 V5 step 5 split (review correction): V5r reverts the selected rows WITH a matched start row
    (idx >= 0 - a matched born-earlier row HAS a start row and counts as an original here, not raw vse_born_it
    alone) and prunes the rest of the set (fit newborns and unmatched moved born-earlier rows have no start
    parameters, so vtest_variant could not revert them). -> (revert (N,) bool, prune (N,) bool), disjoint and
    together exactly the selection."""
    sel = sel.reshape(-1).bool()
    idx = idx.reshape(-1).long()
    if sel.shape != idx.shape:
        raise ValueError(f"vtest_v5_split: selection has {sel.shape[0]} rows, the match idx {idx.shape[0]}")
    return sel & (idx >= 0), sel & (idx < 0)


def v5_warp_mirror_check(rec_w, winfo, src, share_tol=None):
    """reply 42 review fix: the rebuilt warp targets must mirror the fit's own record (rec_w = k1_fit/metrics.json's
    warp_targets block at `src`, which is the fit's build_warp_targets info verbatim; winfo = the rebuild's) in
    (1) the camera NAME SET, (2) every per-camera 'used' flag - covered_share alone cannot catch a flag drift that
    flips use = trained_px + unc_trained_px > 0 without moving coverage (--disc_rel moves only the uncovered
    exclusions and is absent from older args/k1_fit.json records) - (3) the shipped TARGET COUNT and (4) each
    covered_share within share_tol (default V5_WARP_SHARE_TOL). Loud refusal on any mismatch; on success returns
    max |covered_share - recorded|."""
    share_tol = V5_WARP_SHARE_TOL if share_tol is None else share_tol
    pr, pn = rec_w["per_camera"], winfo["per_camera"]
    if sorted(pr) != sorted(pn):
        raise SystemExit(f"[vse_consolidate] vtest V5: rebuilt warp cameras ({len(pn)}) differ from the fit's "
                         f"own record in {src} ({len(pr)}); only rebuilt: {sorted(set(pn) - set(pr))[:3]}, only "
                         f"recorded: {sorted(set(pr) - set(pn))[:3]} (heldout_every / warp_stride mismatch?) - "
                         f"the covered masks would not mirror the fit's - refusing")
    bad_used = [n for n in sorted(pr) if bool(pr[n].get("used")) != bool(pn[n]["used"])]
    if bad_used:
        raise SystemExit(f"[vse_consolidate] vtest V5: {len(bad_used)} rebuilt warp 'used' flag(s) differ from the "
                         f"fit's record in {src} ({bad_used[:4]}): an unrecorded flag drift (--disc_rel is not in "
                         f"older args/k1_fit.json records) flipped which cameras ship targets - the edit-mass "
                         f"columns would not mirror the fit's - refusing")
    if rec_w.get("targets") is not None and int(rec_w["targets"]) != int(winfo["targets"]):
        raise SystemExit(f"[vse_consolidate] vtest V5: the rebuild ships {winfo['targets']} warp targets but the "
                         f"fit's record in {src} shipped {rec_w['targets']} - the covered masks would not mirror "
                         f"the fit's - refusing")
    dmax = max((abs(pr[n]["covered_share"] - pn[n]["covered_share"]) for n in pr), default=0.0)
    if dmax > share_tol:
        raise SystemExit(f"[vse_consolidate] vtest V5: rebuilt covered shares differ from the fit's record by "
                         f"up to {dmax:.5f} (> {share_tol}): E / the drop masks do not mirror the fit's - refusing")
    return dmax


def vtest_variant(mt, mf, prune=None, revert=None, st=None, sf=None, idx=None, inv_opacity=None):
    """A variant's row tensors, CLONED where mutated (reply 36: the inputs - and so the saved state - are never
    written). revert rows take EVERY attribute st carries + the 3D filter of their matched start row (idx >= 0
    required, loud otherwise); prune rows get opacity -> inv_opacity(1e-6). -> (tensors, filter, touched (N,))."""
    n = mt["_xyz"].shape[0]
    d = mt["_xyz"].device
    touched = torch.zeros(n, dtype=torch.bool, device=d)
    out, filt = dict(mt), mf
    if revert is not None and bool(revert.any()):
        if st is None or sf is None or idx is None:
            raise ValueError("vtest_variant: revert needs the start tensors, start filter and the row match idx")
        rv = revert.reshape(-1).bool()
        j = idx.reshape(-1).long()[rv.cpu()]
        if bool((j < 0).any()):
            raise ValueError(f"vtest_variant: {int((j < 0).sum())} revert rows have no matched start row (idx < 0): "
                             f"their start parameters are undefined")
        out = {k: v.clone() for k, v in mt.items()}
        filt = mf.clone()
        rvd = rv.to(d)
        for k in out:
            if k in st:
                out[k][rvd] = st[k][j].to(out[k].dtype).to(d)
        filt[rvd] = sf[j].to(filt.dtype).to(d)
        touched |= rvd
    if prune is not None and bool(prune.any()):
        if inv_opacity is None:
            raise ValueError("vtest_variant: prune needs the model's inverse opacity activation")
        p = prune.reshape(-1).bool().to(d)
        if out["_opacity"] is mt["_opacity"]:
            out["_opacity"] = mt["_opacity"].clone()
        out["_opacity"][p] = inv_opacity(torch.full_like(out["_opacity"][p], 1e-6))
        touched |= p
    return out, filt, touched


def vtest_gate_fixed_check(mt, st, fixed, idx):
    """Per-row re-assert of the gate-fixed identity (reply 36): rows the FV gate fixed (vse_fv_fix_id > 0) took no
    optimizer step (vse_anchor routes vse_fv_train to optimizer_step), so each matched one must equal its start row
    BIT-EXACTLY over every shared attribute - the per-row form of the recorded g2_fix_identity block (changed_rows
    0). Violations are REPORTED, those rows are never reverted. -> {fixed_rows, checked, unmatched, changed_rows,
    max_abs_d}."""
    fixed = fixed.reshape(-1).bool().cpu()
    idx = idx.reshape(-1).long().cpu()
    m = fixed & (idx >= 0)
    res = {"fixed_rows": int(fixed.sum()), "checked": int(m.sum()), "unmatched": int((fixed & (idx < 0)).sum()),
           "changed_rows": 0, "max_abs_d": 0.0}
    if bool(m.any()):
        j = idx[m]
        ch = torch.zeros(int(m.sum()), dtype=torch.bool)
        for k in mt:
            if k in st:
                dd = (mt[k][m].float() - st[k][j].float()).reshape(int(m.sum()), -1).abs()
                res["max_abs_d"] = max(res["max_abs_d"], float(dd.max()) if dd.numel() else 0.0)
                ch |= dd.gt(0).any(1)
        res["changed_rows"] = int(ch.sum())
    return res


def crop_bbox(mask, pad=12, min_side=64):
    """(y0, y1, x0, x1) bounding box of the True pixels, padded by pad and grown to min_side a side, clamped to the
    frame; the full frame when the mask is empty."""
    H, W = mask.shape[-2], mask.shape[-1]
    nz = torch.nonzero(mask.reshape(H, W))
    if not nz.numel():
        return 0, H, 0, W
    y0, x0 = (int(v) for v in nz.min(0).values)
    y1, x1 = (int(v) + 1 for v in nz.max(0).values)
    y0, y1, x0, x1 = max(y0 - pad, 0), min(y1 + pad, H), max(x0 - pad, 0), min(x1 + pad, W)
    for lo, hi, n in ((0, 1, H), (2, 3, W)):
        box = [y0, y1, x0, x1]
        grow = min_side - (box[hi] - box[lo])
        if grow > 0:
            a = max(box[lo] - grow // 2, 0)
            b = min(a + max(box[hi] - box[lo], min_side), n)
            if lo == 0:
                y0, y1 = a, b
            else:
                x0, x1 = a, b
    return y0, y1, x0, x1


def track_snow_bbox(rgb, pad=12):
    """TRACK-SNOW crop of the K1 key render (reply 36 risk: NO code or analyst definition of 'track-snow' exists -
    this is a DOCUMENTED CHOICE, logged loudly by cmd_vtest): the bounding box of composite_metrics snow-class
    pixels in the LOWER HALF of the frame (the bulldozer-track / table snow area as K1 sees it), padded; the
    lower-centre quarter of the frame when no snow pixel is found."""
    lab = cmet.rgb_to_lab(rgb.detach().float().cpu())
    snow = cmet.snow_mask(lab)
    H, W = snow.shape
    snow[: H // 2] = False
    if not bool(snow.any()):
        return H // 2, H, W // 4, 3 * W // 4
    return crop_bbox(snow, pad)


def crop_tile(rgb, box):
    """(3, h, w) crop of a (3, H, W) render by a crop_bbox box."""
    y0, y1, x0, x1 = box
    return rgb[:, y0:y1, x0:x1]


# ====================================================================== shared GPU setup
def setup(ctx, run):
    """The k1 eval's exact context (mirrors vse_s3._evaluate_k1's prologue): S from the S2 key state, kd1 + S1 =
    S u S(K1) set in the teacher, the fitted state, the start state, cam_k1 and the g2 run. kd / I_key / valid_key
    (the S2 key's depth dict, aligned image and valid mask) are kept too: V5's edit mass (reply 42) needs them for
    the K0 key target and the warp-target rebuild - the old setup computed and discarded them."""
    import vse_s2 as s2
    import vse_s3 as s3
    from types import SimpleNamespace
    key_st, S, sigma, kd, I_key, valid_key, _ = s3.key_meta(ctx, ctx.s2run)
    cam_k1, g2run, sp = s3.check_k1_keep_inputs(ctx, run)
    kd1 = s3.k1_depth(ctx, run, cam_k1, sigma)
    S1 = s3.k1_support(ctx, S, kd1, cam_k1)
    ctx.teacher.set_support(S1)                   # the eval's scoring support (s_mask = the S1 projection)
    g_cur, _, _ = s2.load_state(ctx, run("k1_fit", "state.pt"))
    g_start, _, _ = s2.load_state(ctx, sp)
    out = os.path.join(run.root, "consolidate")
    os.makedirs(out, exist_ok=True)
    return SimpleNamespace(S=S, S1=S1, kd1=kd1, cam_k1=cam_k1, g2run=g2run, start_path=sp, g_cur=g_cur,
                           g_start=g_start, out=out, kd=kd, I_key=I_key, valid_key=valid_key)


def adopt_eval_args(args, run_root):
    """Adopt the finished k1 eval's recorded flags (args/k1_eval.json) so every mirror is exact; refused loudly when
    the record is missing (a half-finished run has no eval to consolidate)."""
    p = os.path.join(run_root, "args", "k1_eval.json")
    if not os.path.exists(p):
        raise SystemExit(f"[vse_consolidate] {p} missing: the run has no finished k1 eval record to mirror - refusing")
    rec = json.load(open(p))
    for k in ADOPT_KEYS:
        if k in rec and getattr(args, k, None) != rec[k]:
            log(f"adopting the eval's recorded --{k} = {rec[k]!r} (CLI had {getattr(args, k, None)!r})")
            setattr(args, k, rec[k])


def check_vs_eval_args(args, vs_root):
    """lfs_maps --vs scores the comparison run with the PRIMARY run's eval context (co.g_start / co.g2run / co.cam_k1
    come from --run's adopted flags). That is only sound when the --vs run's own k1 eval recorded the SAME flags;
    otherwise its violation maps would be silently scored against the WRONG edit-aware teacher. Loud refusal on any
    ADOPT_KEYS mismatch, mirroring adopt_eval_args."""
    p = os.path.join(vs_root, "args", "k1_eval.json")
    if not os.path.exists(p):
        raise SystemExit(f"[vse_consolidate] --vs {vs_root}: {p} missing - the comparison run has no finished k1 "
                         f"eval record, so it cannot share this run's eval context - refusing")
    rec = json.load(open(p))
    bad = {k: {"adopted": getattr(args, k, None), "vs": rec[k]}
           for k in ADOPT_KEYS if k in rec and getattr(args, k, None) != rec[k]}
    if bad:
        raise SystemExit(f"[vse_consolidate] --vs {vs_root}: its k1 eval recorded different flags than the adopted "
                         f"ones: {json.dumps(bad)} - the two runs would be scored against different edit-aware "
                         f"teachers - refusing")


def verify_eval_cams(run, eval_train):
    """The rebuilt held-out eval cameras must BE the ones metrics_k1.json's geometry block scored (loud, not assumed)."""
    p = run("metrics_k1.json")
    if not os.path.exists(p):
        log(f"WARNING: {p} missing, eval-camera mirror unchecked")
        return
    rec = json.load(open(p)).get("eval_train_cameras")
    names = [c.image_name for c in eval_train]
    if rec and rec != names:
        raise SystemExit(f"[vse_consolidate] rebuilt eval_train ({len(names)}: {names[:3]}...) differs from "
                         f"metrics_k1.json's eval_train_cameras ({len(rec)}: {rec[:3]}...): the heldout mirror is "
                         f"broken (heldout_every / max_eval_train changed?) - refusing")


def pick_views(eval_train, n):
    """Deterministic n-view subset of the eval's held-out cameras: the same evenly-spread linspace rule
    vse_s3.eval_cams itself uses to subsample ctx.held."""
    if n >= len(eval_train):
        return list(eval_train)
    idx = np.linspace(0, len(eval_train) - 1, n).round().astype(int)
    return [eval_train[i] for i in dict.fromkeys(idx.tolist())]


def edit_teachers_for(ctx, run, co, cams):
    """The eval's edit-aware teacher depths at cams (vse_s3.eval_edit_teacher, stage k1: anchored on the START state
    over E0 u E1, the identical teacher to metrics_k1.json's geometry block)."""
    import vse_s3 as s3
    Dts, info = s3.eval_edit_teacher(ctx, run, "k1", co.g_start, cams, g2run=co.g2run, cam_k1=co.cam_k1,
                                     k1_arc_names=s3.k1_arcs(ctx.args))
    return Dts, info


@torch.no_grad()
def view_maps(ctx, g, cam, Dts, tau_add):
    """(render, maps, teacher entry) of one camera for the fitted model g (the eval's classification, as maps)."""
    import vse_s3 as s3
    d = s3.dev()
    t = ctx.teacher.get(cam.image_name, d)
    o = vg.render_geom(cam, g, ctx.pipe)
    Dt = Dts.get(cam.image_name)
    Dt = None if Dt is None else Dt.to(d)
    maps = violation_maps(o["D"], t["D0"], t["A0"], t["s_mask"], Dt, tau_add)
    check_maps_vs_aggregate(maps, o["D"], t["D0"], t["A0"], t["s_mask"], Dt, tau_add)
    return o["rgb"].clamp(0, 1), maps, t


def depth_tile(D0):
    import vse_s1 as s1
    v = D0[D0 > 0].float().cpu()
    lo, hi = (float(torch.quantile(v, 0.02)), float(torch.quantile(v, 0.98))) if v.numel() else (0.0, 1.0)
    return s1._pil_cmap(D0.float().cpu(), lo, hi, (D0 > 0).cpu())


# ====================================================================== feature 1 + 5: lfs_maps
LFS_COLS = ["render (final k1 state)",
            "L_fs violations on the eval's scored pixels: front (vs edit-aware teacher) = red, behind (vs D0) = blue, "
            "render at 40% under",
            "teacher depth D0 (original model; magenta = no depth)"]


@torch.no_grad()
def lfs_rows(ctx, run, co, g, cams, tag):
    """Grid rows + per-view region tables of model g at cams (one eval mirror pass)."""
    import vse_s1 as s1
    a = ctx.args
    Dts, et = edit_teachers_for(ctx, run, co, cams)
    rows, views = [], {}
    for cam in cams:
        rgb, maps, t = view_maps(ctx, g, cam, Dts, a.tau_add)
        regions = region_masks(rgb)
        sh = region_shares(maps, regions)
        views[cam.image_name] = sh
        rows.append((f"{cam.image_name} | {tag}",
                     [s1._pil_rgb(rgb.cpu()), s1._pil_rgb(violation_overlay(rgb, maps["front"], maps["behind"])),
                      depth_tile(t["D0"])]))
    return rows, views, et


@torch.no_grad()
def orbit_cams_and_teachers(ctx, co, frame_ids):
    """reply 35 diag 1: the orbit video's cameras rebuilt deterministically from --key_path (the same construction as
    vse_s3.k1_orbit_video: make_camera on path.json's w2c frames, uid 23000+k), their D0/A0 = the ORIGINAL model
    rendered at those poses (TeacherCache.add on ctx.g0), the S1 mask set on them."""
    a = ctx.args
    p = json.load(open(a.key_path))
    n = len(p["frames"])
    cams = []
    for k in frame_ids:
        if k >= n:
            raise SystemExit(f"[vse_consolidate] orbit frame {k} outside the {n}-frame path {a.key_path}")
        f = p["frames"][k]
        cams.append(vg.make_camera(np.asarray(f["w2c"]), p["fovx"], p["fovy"], int(p["width"]), int(p["height"]),
                                   f"orbit/{k:03d}", 23000 + k))
    fresh = [c for c in cams if c.image_name not in ctx.teacher.entries]
    for c in fresh:
        ctx.teacher.add(c, ctx.g0, ctx.pipe, "orbit")            # D0 = the ORIGINAL model at the orbit pose
    if fresh:   # an empty names list is falsy to set_support, which would re-march EVERY cached view's support rays
        ctx.teacher.set_support(co.S1, names=[c.image_name for c in fresh])
    return cams


@torch.no_grad()
def cmd_lfs_maps(ctx, run, co):
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_s3 as s3
    a = ctx.args
    eval_train, _ = s3.eval_cams(ctx)
    verify_eval_cams(run, eval_train)
    cams = pick_views(eval_train, max(1, a.views))
    out_dir = os.path.join(co.out, "lfs_maps")
    os.makedirs(out_dir, exist_ok=True)
    rows, views, et = lfs_rows(ctx, run, co, co.g_cur, cams, os.path.basename(os.path.normpath(run.root)))
    res = {"eval_train_cameras": [c.image_name for c in eval_train], "views_scored": [c.image_name for c in cams],
           "regions": {"per_view": views, "pooled": pool_region_shares(list(views.values()))},
           "edit_teacher": et, "tau_add": a.tau_add, "pass_lfs_teacher": a.pass_lfs_teacher}
    if a.vs:
        run2 = s2.Run(a.vs)
        if not os.path.exists(run2("k1_fit", "state.pt")):
            raise SystemExit(f"[vse_consolidate] --vs {a.vs}: no k1_fit/state.pt there - refusing")
        check_vs_eval_args(a, a.vs)              # the --vs run must have recorded the same eval flags (see helper)
        g2, _, _ = s2.load_state(ctx, run2("k1_fit", "state.pt"))
        rows2, views2, _ = lfs_rows(ctx, run2, co, g2, cams, os.path.basename(os.path.normpath(run2.root)))
        order = []                                   # this run's row, then the other run's, per view
        for r1, r2 in zip(rows, rows2):
            order += [r1, r2]
        rows = order
        pooled2 = pool_region_shares(list(views2.values()))
        delta = {r: {"front_share_delta": res["regions"]["pooled"][r]["front_share"] - pooled2[r]["front_share"],
                     "behind_share_delta": res["regions"]["pooled"][r]["behind_share"] - pooled2[r]["behind_share"]}
                 for r in REGIONS}
        grew = [r for r in REGIONS if delta[r]["front_share_delta"] > 0 or delta[r]["behind_share_delta"] > 0]
        res["vs"] = {"run": a.vs, "regions_pooled": pooled2, "delta_this_minus_vs": delta, "regions_grown": grew}
        del g2
    s1.save_grid(os.path.join(out_dir, "grid_lfs.jpg"), rows, LFS_COLS, a.grid_width,
                 header=f"G3 consolidation (reply 10/33): edit-aware L_fs violation maps on the k1 eval's held-out "
                        f"training views, {run.root}" + (f" vs {a.vs}" if a.vs else ""))
    if a.orbit:
        p = json.load(open(a.key_path))
        ids = orbit_frame_ids(len(p["frames"]))
        ocams = orbit_cams_and_teachers(ctx, co, ids)
        orows, oviews, _ = lfs_rows(ctx, run, co, co.g_cur, ocams, "orbit")
        s1.save_grid(os.path.join(out_dir, "grid_lfs_orbit.jpg"), orows, LFS_COLS, a.grid_width,
                     header=f"reply 35 diag 1: the same L_fs maps on the ORBIT path (every {ORBIT_STRIDE}th frame + "
                            f"{ORBIT_DENSE[0]}-{ORBIT_DENSE[1]} densely); D0 = the original model at those poses. "
                            f"Red only here = direction-specific floater")
        res["orbit"] = {"frames": {c.image_name: oviews[c.image_name] for c in ocams},
                        "background_front_share_per_frame": {c.image_name: oviews[c.image_name]["background"]
                                                             ["front_share"] for c in ocams},
                        "pooled": pool_region_shares(list(oviews.values()))}
    s2.dump(os.path.join(out_dir, "lfs_regions.json"), res)
    log(f"lfs_maps -> {out_dir} (pooled: " +
        json.dumps({r: round(res['regions']['pooled'][r]['front_share'], 5) for r in REGIONS}) + " front)")


# ====================================================================== feature 2: arc_audit
AUDIT_COLS = ["stored target (what the fit trained on)", "render of the final k1 state",
              "|target - render| mean over RGB (0-0.25)", "W map (scored pixels, W > 0 white)"]


@torch.no_grad()
def cmd_arc_audit(ctx, run, co):
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_s3 as s3
    a = ctx.args
    arc = a.arc
    if not os.path.exists(run("targets", arc, "index.json")):
        have = sorted(os.listdir(run("targets"))) if os.path.isdir(run("targets")) else []
        raise SystemExit(f"[vse_consolidate] arc {arc!r}: no stored targets at {run('targets', arc)} "
                         f"(stored arcs here: {have}) - refusing")
    targets = s3.load_targets(ctx, run, arc)
    now = s3.replay_errors(ctx, co.g_cur, targets, own_fit="k1 fit")     # scored on W > 0, the eval's convention
    entries = [{"name": t["name"], "frame": int(t["name"].split("/")[-1]), "psnr_W": now[t["name"]]["psnr_W"],
                "psnr_all": now[t["name"]]["psnr_all"], "scored_px": now[t["name"]]["n_W"]} for t in targets]
    rows_sorted, med = flag_drop_candidates(entries)
    med_s = "n/a" if med is None else f"{med:.1f}"
    res = {"arc": arc, "targets": len(entries), "scored_on": "W>0 of the stored target (vse_s3.replay_errors)",
           "median_psnr_W": med, "drop_gap_db": DROP_GAP_DB,
           "t5_drop_candidates": [e["name"] for e in rows_sorted if e["t5_drop_candidate"]],
           "per_frame_worst_first": rows_sorted}
    s2.dump(os.path.join(co.out, f"arc_audit_{arc}.json"), res)
    by_name = {t["name"]: t for t in targets}
    grid = []
    for e in rows_sorted[:WORST_GRID]:
        t = by_name[e["name"]]
        rgb = s2.render_np(t["cam"], co.g_cur, ctx.pipe)[0].cpu()
        tg = t["rgb"].float()
        diff = (rgb - tg).abs().mean(0)
        wmap = (t.get("W_stored", t["W"]) > 0).float()
        flag = "  T5 DROP CANDIDATE" if e["t5_drop_candidate"] else ""
        db = "no scored px" if e["psnr_W"] is None else f"{e['psnr_W']:.1f} dB"
        grid.append((f"{e['name']}  {db}{flag}",
                     [s1._pil_rgb(tg), s1._pil_rgb(rgb), s2.gray_tile(diff, 0, 0.25, "magma"),
                      s2.gray_tile(wmap, 0, 1)]))
    s1.save_grid(os.path.join(co.out, f"grid_arc_audit_{arc}.jpg"), grid, AUDIT_COLS, a.grid_width,
                 header=f"reply 33 item 3: {arc} per-frame audit, worst {len(grid)} of {len(entries)} stored targets "
                        f"(median {med_s} dB on W>0; < median - {DROP_GAP_DB} dB = T5 drop candidate)")
    log(f"arc_audit {arc}: median {med_s} dB, {len(res['t5_drop_candidates'])} drop candidate(s) "
        f"{res['t5_drop_candidates']}")


# ====================================================================== feature 3: lfs_split
@torch.no_grad()
def cmd_lfs_split(ctx, run, co):
    import vse_s2 as s2
    import vse_s3 as s3
    a = ctx.args
    d = s3.dev()
    eval_train, _ = s3.eval_cams(ctx)
    verify_eval_cams(run, eval_train)
    Dts, _ = edit_teachers_for(ctx, run, co, eval_train)
    doms = ("S", "S1_minus_S", "total")
    acc = {k: {"valid": 0, "with_depth": 0, "front": 0, "behind": 0, "hole": 0} for k in doms}
    acc_e = {k: dict(acc[k]) for k in doms}
    for cam in eval_train:
        t = ctx.teacher.get(cam.image_name, d)
        D = vg.render_geom(cam, co.g_cur, ctx.pipe)["D"]
        view = ctx.teacher.views[cam.image_name].to(d)
        m_s, _ = co.S.ray_mask(view, t["D0"])            # the S projection, exactly as TeacherCache.set_support
        d_s, d_rest = split_domains(m_s, t["s_mask"])    # t["s_mask"] IS the S1 projection (setup set S1)
        Dt = Dts.get(cam.image_name)
        Dt = None if Dt is None else Dt.to(d)
        # restriction TO a domain = everything else excluded (reuse of lfs_violations, s_mask = the complement);
        # "total" = the eval's own domain (outside S1, geom_checks' aggregate)
        for key, excl in (("S", ~d_s), ("S1_minus_S", ~d_rest), ("total", t["s_mask"])):
            c = s3.lfs_violations(D, t["D0"], t["A0"], excl, a.tau_add)
            for k in c:
                acc[key][k] += c[k]
            if Dt is not None:
                ce = s3.lfs_violations(D, Dt, t["A0"], excl, a.tau_add)
                ce["behind"] = c["behind"]               # behind stays vs D0 (geom_checks' edit-aware rule)
                for k in ce:
                    acc_e[key][k] += ce[k]
    res = {"views": [c.image_name for c in eval_train], "tau_add": a.tau_add,
           "domains": "S / S1\\S pixel domains = support-grid ray projections (vse_s3.k1_support, SupportGrid."
                      "ray_mask); total = outside S1 (the eval's own aggregate domain)"}
    for key in doms:
        n = max(acc[key]["with_depth"], 1)
        res[key] = {**acc[key], "front_share": acc[key]["front"] / n, "behind_share": acc[key]["behind"] / n,
                    "front_share_edit": acc_e[key]["front"] / max(acc_e[key]["with_depth"], 1)}
    s2.dump(os.path.join(co.out, "lfs_split.json"), res)
    log("lfs_split: " + json.dumps({k: {"front": round(res[k]["front_share"], 5),
                                        "behind": round(res[k]["behind_share"], 5)} for k in doms}))


# ====================================================================== feature 6: plume
PLUME_COLS = ["original model (GW)", "final k1 state, as is", "SH capped to degree 0 (base colour only)",
              "newborn rows removed (vse_born_it >= 0, opacity -> 0 on a cloned row set)",
              "|as is - SH0| mean RGB (0-0.3)", "|as is - no newborns| mean RGB (0-0.3)"]
PLUME_GONE = 0.3                                        # variant diff < 30% of the as-is diff = "gone"


@torch.no_grad()
def plume_renders(ctx, run, co, cam):
    """(as-is, SH0, newborns-removed) renders of the fitted state at cam; (b) caps active_sh_degree on the in-memory
    model inside try/finally (a render-time cap, the saved state untouched); (c) rebuilds a CLONED row set from
    state.pt with opacity forced ~0 on the newborn rows (extras vse_born_it >= 0: rows born in the k1 fit, the
    marker --g2_prune_newborn_only / --g2_split_newborn_only read; vse_s2.load_state remaps them to -2, so the RAW
    state extras are read here)."""
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_s3 as s3
    d = s3.dev()
    r_a = s2.render_np(cam, co.g_cur, ctx.pipe)[0]
    deg = co.g_cur.active_sh_degree
    try:
        co.g_cur.active_sh_degree = 0
        r_b = s2.render_np(cam, co.g_cur, ctx.pipe)[0]
    finally:
        co.g_cur.active_sh_degree = deg
    st = torch.load(run("k1_fit", "state.pt"), map_location="cpu", weights_only=False)
    born = st["extras"].get("vse_born_it")
    if born is None:
        raise SystemExit("[vse_consolidate] plume: state.pt carries no vse_born_it extra (no newborn marker) - "
                         "refusing")
    newborn = born.reshape(-1) >= 0
    tens = {k: v.to(d) for k, v in st["tensors"].items()}
    tens["_opacity"] = tens["_opacity"].clone()
    tens["_opacity"][newborn] = co.g_cur.inverse_opacity_activation(
        torch.full_like(tens["_opacity"][newborn], 1e-6))
    g_c = s1._new_model(ctx.g0, tens, st["filter_3D"].to(d))
    g_c.active_sh_degree = st["active_sh_degree"]
    r_c = s2.render_np(cam, g_c, ctx.pipe)[0]
    del g_c
    return r_a, r_b, r_c, int(newborn.sum())


@torch.no_grad()
def cmd_plume(ctx, run, co):
    import vse_s1 as s1
    import vse_s2 as s2
    a = ctx.args
    k = int(a.frame)
    cam = orbit_cams_and_teachers(ctx, co, [k])[0]
    r_a, r_b, r_c, n_new = plume_renders(ctx, run, co, cam)
    r0 = s2.render_np(cam, ctx.g0, ctx.pipe)[0]
    # the plume = where the fitted state visibly differs from the original at this pose, off the edit support
    t = ctx.teacher.get(cam.image_name, r_a.device)
    diff_a = (r_a - r0).abs().mean(0)
    plume = (diff_a > 0.10) & ~t["s_mask"].bool()
    if not bool(plume.any()):
        log(f"plume: frame {k} shows no visible off-support difference to the original (> 0.10); using the whole "
            f"off-support frame")
        plume = ~t["s_mask"].bool()
    m_a = float(diff_a[plume].mean())
    m_b = float((r_b - r0).abs().mean(0)[plume].mean())
    m_c = float((r_c - r0).abs().mean(0)[plume].mean())
    gone_b, gone_c = m_b < PLUME_GONE * m_a, m_c < PLUME_GONE * m_a
    if gone_b:
        verdict = ("view-dependent SH colour: the plume disappears at SH degree 0 - lever: freeze / cap newborn SH "
                   "(reply 35 diag 2)")
    elif gone_c:
        verdict = ("newborn geometry floaters: the plume disappears only without the fit's newborn rows - lever: "
                   "prune newborns with total supervision mass < 1 px (the ledger's first operational use)")
    else:
        verdict = ("moved original rows: the plume survives both SH0 and newborn removal - the region L_fs split "
                   "(lfs_maps / lfs_split) and the at-risk map decide the lever")
    res = {"frame": k, "camera": cam.image_name, "newborn_rows": n_new, "plume_px": int(plume.sum()),
           "mean_abs_diff_vs_original": {"as_is": m_a, "sh_degree_0": m_b, "newborns_removed": m_c},
           "gone_threshold": PLUME_GONE, "gone_at_sh0": gone_b, "gone_without_newborns": gone_c, "verdict": verdict}
    s2.dump(os.path.join(co.out, "plume.json"), res)
    row = (f"orbit frame {k}", [s1._pil_rgb(x.cpu()) for x in (r0, r_a, r_b, r_c)] +
           [s2.gray_tile((r_a - r_b).abs().mean(0), 0, 0.3, "magma"),
            s2.gray_tile((r_a - r_c).abs().mean(0), 0, 0.3, "magma")])
    s1.save_grid(os.path.join(co.out, f"plume_frame{k}.jpg"), [row], PLUME_COLS, a.grid_width,
                 header=f"reply 35 diag 2: plume attribution at orbit frame {k} ({n_new} newborn rows). "
                        f"Decision: {verdict}")
    log(f"plume frame {k}: as-is {m_a:.4f} / SH0 {m_b:.4f} / no-newborns {m_c:.4f} -> {verdict}")


# ====================================================================== reply 36: vtest
VT_DESC = {"V0": "as is (the final k1 state)",
           "V1": "newborns with K1-side mass < 1 px pruned (opacity -> 0)",
           "V2": "moved gate-trainable originals without real / wide-cone K1 supervision -> g2f start",
           "V3": "V1 + V2",
           "V4": "V2 restricted to rows OUTSIDE the edit support S1 (reply 36's pre-stated fallback: V2's full "
                 "revert stripped table snow - the plume is background, S1 is the edit)",
           "V5r": "reply 42 plume-attributed rows (plume mass >= 1 px AND plume/(plume+edit) >= 0.8): rows with a "
                  "matched g2f start row reverted, the rest of the set (no start row: newborns) pruned",
           "V5p": "reply 42 plume-attributed rows (same selection as V5r): the WHOLE set pruned (opacity -> 0)"}
# reply 36 review fix: vse_s3.edit_teacher_maps builds an edit-aware entry for EVERY requested camera name, and
# orbit_cams_and_teachers caches the orbit poses (D0/views) before edit_teachers_for runs - so view_maps' D0 fallback
# never triggers at orbit poses and the held-out and orbit L_fs front numbers share ONE teacher (the old vtest.json
# label claimed a D0 fallback and DIFFERENT teachers; that was false).
VT_ORBIT_TEACHER_NOTE = ("edit-aware (vse_s3.edit_teacher_maps builds an entry for every requested camera, orbit "
                         "poses included, once their D0/views are cached; held-out and orbit L_fs front numbers use "
                         "the SAME front teacher and are comparable - reply 36 review fix, the old 'D0 fallback' "
                         "label was false)")


def _vt_pool(per_view):
    """L_fs aggregate of one camera set: pooled per-region table + the overall front/behind share."""
    pooled = pool_region_shares(list(per_view.values()))
    n = sum(pooled[r]["with_depth"] for r in REGIONS)
    fr, be = sum(pooled[r]["front"] for r in REGIONS), sum(pooled[r]["behind"] for r in REGIONS)
    return {"regions_pooled": pooled, "with_depth": n, "front": fr, "behind": be,
            "front_share": fr / max(n, 1), "behind_share": be / max(n, 1)}


def _vt_quant(x):
    import vse_touch_diag as vtd
    return vtd.quantiles(x)


def vtest_warp_targets(ctx, run, co, I_k1, fan_targets):
    """reply 42 V5: the k1 fit's warp targets rebuilt READ-ONLY so V5's edit mass can count their COVERED pixels
    (edit_lobe.edit_mask of a warp target = t['K'] = C_E). k1_fit stored NO warp masks, but vse_s3.build_warp_targets
    is @torch.no_grad and writes nothing, so the fit's own prologue (step_k1_fit) is mirrored here: E = K0 + K1 + the
    stored fan / K1-arc targets minus the replay K-drop pixels (rebuilt exactly as the fit built them, renders of the
    START state at the fan cameras), targets at warp_cams. The fit's warp flags are NOT in args/k1_eval.json
    (ADOPT_KEYS), so they are read from args/k1_fit.json and set on ctx.args only for this call (restored in a
    finally, every differing value logged; a V5_WARP_KEY an older record never carried - disc_rel - keeps its CLI
    value, logged, and the used-flag mirror guards any resulting drift). The rebuild must mirror the fit's own record
    (k1_fit/metrics.json warp_targets.per_camera: camera set, per-camera 'used' flags, target count, covered shares -
    v5_warp_mirror_check, loud refusal on any mismatch, like the e_cameras check); WITHOUT that record the rebuild is
    UNVERIFIABLE and is not even attempted (reply 42 review fix: unverified warp columns could silently inflate edit
    mass and suppress the V5 selection), so no warp columns ship.
    fan_targets: the FRESH-loaded g2run fan targets cmd_vtest already holds (the drop rule reads their K / rgb; they
    are not mutated). -> (targets, info); (None, info with 'reason') when the fit ran without warp targets, its flags
    are unrecorded or the mirror record is missing - the caller logs the omission LOUDLY and vtest.json records it
    under V5.edit_mass.warp (reply 42: never silently; included=True always means mirror-VERIFIED, info['mirror'])."""
    import vse_s2 as s2
    import vse_s3 as s3
    a = ctx.args
    p = os.path.join(run.root, "args", "k1_fit.json")
    if not os.path.exists(p):
        return None, {"included": False, "reason": f"{p} missing: the fit's warp flags are unrecorded, the covered "
                                                   f"masks cannot be rebuilt"}
    rec = json.load(open(p))
    if not rec.get("warp_targets"):
        return None, {"included": False, "reason": "the k1 fit recorded no/empty --warp_targets: no warp targets "
                                                   "ever existed, K0 + fan + K1 IS the full edit-camera set"}
    # reply 42 review fix: the mirror record is required BEFORE the rebuild - without it the rebuilt covered masks
    # could never be verified against the fit's own, and shipping them unverified could silently inflate edit mass
    # (suppressing the V5 selection); mirror_checked False below is the JSON's explicit "no verified rebuild" marker
    mp = run("k1_fit", "metrics.json")
    rec_w = json.load(open(mp)).get("warp_targets") if os.path.exists(mp) else None
    if not rec_w or "per_camera" not in rec_w:
        return None, {"included": False, "mirror_checked": False,
                      "reason": f"{mp} carries no warp_targets.per_camera record: a rebuild could never be verified "
                                f"against the fit's own (reply 42 review fix: unverified warp columns could silently "
                                f"inflate edit mass), so none is attempted and no warp column ships"}
    old, unrecorded = {}, []
    for k in V5_WARP_KEYS:
        if k in rec:
            old[k] = getattr(a, k)
            if old[k] != rec[k]:
                log(f"V5 warp rebuild: adopting the fit's recorded --{k} = {rec[k]!r} (CLI had {old[k]!r})")
            setattr(a, k, rec[k])
        else:
            unrecorded.append(k)
    if unrecorded:
        log(f"V5 warp rebuild: {unrecorded} not in {p} (an older record never carried them): the CLI values stand "
            f"in; the per-camera used-flag + target-count mirror below catches any behavioural drift (reply 42 "
            f"review fix)")
    try:
        drop = {}
        if float(getattr(a, "replay_k_drop", 0)) > 0:  # step_k1_fit's replay K-drop rule vs the START state: the
            with torch.no_grad():                      # dropped K pixels are no warp colour source either
                for t in fan_targets:
                    rgb = s2.render_np(t["cam"], co.g_start, ctx.pipe)[0].cpu()
                    drop[t["cam"].image_name] = t["K"] & ((t["rgb"].float() - rgb).abs().mean(0) > a.replay_k_drop)
        roots = {n: co.g2run("targets") for n in s3.FAN}
        roots.update({n: run("targets") for n in s3.k1_arcs(a)})
        tg, winfo = s3.fit_warp_targets(ctx, run, s3.FAN + s3.k1_arcs(a), co.g_start, co.I_key, co.valid_key,
                                        co.kd, drop=drop, roots=roots,
                                        extra_keys=[("K1", I_k1, co.kd1, co.cam_k1)],
                                        unc_base=co.g_start if a.warp_uncovered == "start" else None)
    finally:
        for k, v in old.items():
            setattr(a, k, v)
    dmax = v5_warp_mirror_check(rec_w, winfo, mp)         # loud refusal on any mismatch (reply 42 review fix:
    log(f"V5 warp rebuild mirror OK: {len(winfo['per_camera'])} cameras "  # names + used flags + count + shares)
        f"({winfo['targets']} targets, = the fit's record incl. every per-camera used flag), "
        f"max |covered_share - recorded| = {dmax:.2e}")
    return tg, {"included": True, "cameras": winfo["cameras"], "targets": winfo["targets"],
                "flags_adopted_from": p, "flags": {k: rec[k] for k in V5_WARP_KEYS if k in rec},
                "flags_not_recorded_cli_used": unrecorded,
                "mirror_checked": True,
                "mirror": {"record": mp, "cameras_compared": len(winfo["per_camera"]),
                           "used_flags_compared": True, "targets_recorded": rec_w.get("targets"),
                           "max_covered_share_delta": dmax, "share_tol": V5_WARP_SHARE_TOL},
                "seconds": winfo.get("seconds")}


def cmd_vtest(ctx, run, co):
    """reply 36: V0-V4 cleaned states of the final k1 state, rendered + evaluated; NO fitting, the saved state is
    never rewritten (every mutated tensor is a clone). Reply 42 adds the V5 attribution variants: rows whose blend
    mass is mostly in the plume (front ∧ V0-background pixels of orbit 126-133) and barely in ANY edit-target camera
    (K0 + fan W>0 + warp covered + the K1 side) are selected (plume >= 1 px, plume/(plume+edit) >= 0.8) and treated
    two ways - V5r (revert matched originals, prune the newborns of the set) and V5p (prune the whole set)."""
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_s3 as s3
    a = ctx.args
    d = s3.dev()
    out_dir = os.path.join(co.out, "vtest")
    os.makedirs(out_dir, exist_ok=True)

    # ---- raw states: per-row masks MUST come from the raw files (s2.load_state remaps saved born_it >= 0 to
    # BORN_EARLIER on the in-memory model - reply 36; the same read cmd_plume does)
    st_m = torch.load(run("k1_fit", "state.pt"), map_location="cpu", weights_only=False)
    st_s = torch.load(co.start_path, map_location="cpu", weights_only=False)
    match = vtest_match(st_m, st_s)
    idx = match["idx"]
    log("vtest row matching (reply 36, the vse_touch_diag rule): originals by vg_orig_id (> 0, unique both sides), "
        "start-state newborns (raw vse_born_it == -2, vg_orig_id 0) by bit-exact xyz against the start's "
        "vg_orig_id-0 rows (only rows the fit did not move - drift is undefined for a moved -2 row), this fit's "
        f"newborns (raw vse_born_it >= 0) unmatched by construction: {json.dumps(match['counts'])}")

    # ---- (a) drift vs g2f; the voxel edge needs units_per_m, which is NOT in args/k1_eval.json (CLI default)
    voxel = a.s_voxel_cm / 100.0 * a.units_per_m        # vse_s3.k1_support's edge
    log(f"vtest voxel edge: {a.s_voxel_cm} cm x {a.units_per_m} units/m = {voxel:.4f} world units "
        f"(0.5 voxel = {0.5 * voxel:.4f})")
    drift = vtest_drift(st_m["tensors"], st_s["tensors"], idx, voxel)

    # ---- (b)+(c) FRESH edit lobe of the FINAL state over the 49 K1-side cameras (key/K1 + the 3x16 stored arc
    # targets). NOT <run>/k1/lobe.pt: that cache is the START state over the 156 E0 cameras (reply 36).
    W1, H1 = int(co.cam_k1.image_width), int(co.cam_k1.image_height)
    I_k1 = s2.load_img(run("k1", "keyframe.png"), (W1, H1))
    kt1 = s3.k1_key_target(ctx, co.cam_k1, I_k1, co.kd1)   # NO W map (valid = ones): its edit mask is all pixels (K)
    targets = [kt1]
    for name in s3.k1_arcs(a):
        targets += s3.load_targets(ctx, run, name)
    entries = [{"cam": t["cam"], "mask": el.edit_mask(t), "target": None,     # target None: mass only, no residual
                "name": t.get("name", t["cam"].image_name)} for t in targets]
    fvp = run("k1_fit", "g2_fv.pt")
    if os.path.exists(fvp):
        rec = torch.load(fvp, map_location="cpu", weights_only=False).get("e_cameras")
        want = [e["cam"].image_name for e in entries]
        if rec and list(rec) != want:
            raise SystemExit(f"[vse_consolidate] vtest: rebuilt K1-side cameras ({len(want)}: {want[:3]}...) differ "
                             f"from the fit's own gate cameras in {fvp} ({len(rec)}: {list(rec)[:3]}...) - the "
                             f"masses would not mirror the fit's gate - refusing")
    else:
        log(f"WARNING: {fvp} missing, the K1-side camera mirror is unchecked")
    t0 = time.time()
    acc = el.accumulate_edit_masses(co.g_cur, entries, ctx.pipe)           # the gradient trick, per camera
    lob = el.lobe_stats(acc["W"], co.g_cur._xyz.detach().cpu(), acc["centres"])
    wsum, theta = lob["wsum"], lob["theta"]
    log(f"vtest lobe: {len(entries)} K1-side cameras on the final state in {time.time() - t0:.0f} s "
        f"(mass < {VT_MASS_PX} px: {int((wsum < VT_MASS_PX).sum())} rows; theta < {VT_THETA_DEG} deg among "
        f"seen rows: {int(((theta < math.radians(VT_THETA_DEG)) & (wsum >= VT_MASS_PX)).sum())})")

    # ---- V5 edit mass (reply 42 step 3): the gradient trick over ALL edit-target cameras. The 49 K1-side columns
    # already live in wsum (key/K1 + K1 arcs, the pass above) and are REUSED, never recomputed; the NEW columns are
    # K0 (its edit mask = the aligned key's valid pixels), the g2f fan targets (their STORED W > 0 - load_targets
    # returns the stored W; step_k1_fit's replay_k_drop zeroing was in-memory only) and the fit's warp targets
    # (covered masks K = C_E, rebuilt read-only and mirror-VERIFIED against the fit's own record; if the rebuild is
    # impossible or unverifiable - no mirror record - the omission is LOGGED LOUDLY, never silent, reply 42 review).
    # Summing the new columns and adding wsum = concatenating the mass columns.
    v5_targets = [s3.key_target(ctx, co.I_key, co.kd, co.valid_key)]        # K0: kind key, edit mask = valid px
    fan_targets = []
    for name in s3.FAN:                                                      # the g2f fan targets, enumerated as
        fan_targets += s3.load_targets(ctx, co.g2run, name)                  # step_k1_fit's replay loop does
    v5_targets += fan_targets
    warp_tg, v5_warp = vtest_warp_targets(ctx, run, co, I_k1, fan_targets)
    if warp_tg is None:
        log(f"LOUD OMISSION (reply 42): V5's edit mass has NO warp-target columns - {v5_warp['reason']}. Edit mass "
            f"= K0 + fan + K1 only; recorded in vtest.json under V5.edit_mass.warp")
    else:
        v5_targets += warp_tg
    v5_entries = [{"cam": t["cam"], "mask": el.edit_mask(t), "target": None,     # mass only, no residual
                   "name": t.get("name", t["cam"].image_name)} for t in v5_targets]
    t0 = time.time()
    acc5 = el.accumulate_edit_masses(co.g_cur, v5_entries, ctx.pipe)
    edit_mass = wsum + acc5["W"].sum(1)        # reply 42: + the reused K1-side columns = the full edit-camera set
    v5_edit_info = {"k1_side_cameras_reused": len(entries), "new_cameras": len(v5_entries),
                    "new_cameras_split": {"K0": 1, "fan": len(fan_targets),
                                          "warp": 0 if warp_tg is None else len(warp_tg)},
                    "warp": v5_warp, "seconds": round(time.time() - t0, 1)}
    log(f"vtest V5 edit mass: {len(v5_entries)} new K0/fan/warp cameras in {v5_edit_info['seconds']} s "
        f"+ the {len(entries)} reused K1-side columns (wsum)")
    del v5_targets, v5_entries, fan_targets, warp_tg, acc5
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- gate masks from the FINAL state's OWN extras (the k1 fit recomputed the gate at fit start from the start
    # state over E1, so g2f's vse_fv_train differs - reply 36)
    for k in ("vse_fv_train", "vse_fv_fix_id"):
        if k not in st_m["extras"]:
            raise SystemExit(f"[vse_consolidate] vtest: the final state carries no {k} extra (the k1 fit did not "
                             f"run with the FV gate?) - the gate-trainable set would be a guess - refusing")
    fv_train = st_m["extras"]["vse_fv_train"].reshape(-1).bool()
    fix = st_m["extras"]["vse_fv_fix_id"].reshape(-1) > 0
    gf = vtest_gate_fixed_check(st_m["tensors"], st_s["tensors"], fix, idx)
    if gf["changed_rows"] or gf["unmatched"]:
        log(f"WARNING: gate-fixed rows must match the start bit-exactly (the fit's g2_fix_identity recorded 0 "
            f"changed rows) but this re-check finds {json.dumps(gf)} - reported, never reverted (reply 36)")
    else:
        log(f"gate-fixed per-row zero-drift re-assert OK: {json.dumps(gf)}")

    # ---- variant row sets
    v1_prune = match["newborn"] & (wsum < VT_MASS_PX)
    trainable_orig = match["orig"] & fv_train
    v2_revert = vtest_v2_mask(trainable_orig, drift, wsum, theta)
    if bool((v2_revert & fix).any()):                     # cannot happen (trainable excludes fixed); belt-and-braces
        raise SystemExit("[vse_consolidate] vtest: a gate-fixed row entered V2's revert set - refusing")
    log(f"vtest row sets: V1 prunes {int(v1_prune.sum())} of {int(match['newborn'].sum())} newborns; V2 reverts "
        f"{int(v2_revert.sum())} of {int(trainable_orig.sum())} gate-trainable originals "
        f"(gate-fixed: {int(fix.sum())}, never reverted)")

    # ---- cameras + the shared edit-aware teachers (computed once, identical for every variant)
    eval_train, _ = s3.eval_cams(ctx)
    verify_eval_cams(run, eval_train)
    held_grid, _ = s2.held_grid_cams(ctx, eval_train)     # 3 spread held-train + 2 held probes = 5 here (reply 36:
    ocams = orbit_cams_and_teachers(ctx, co, list(VT_ORBIT_EVAL))         # not 6; len() taken at runtime)
    Dts_h, et_h = edit_teachers_for(ctx, run, co, eval_train)
    # edit_teacher_maps builds an entry for EVERY requested name, and orbit_cams_and_teachers cached the orbit poses
    # (D0/views) above - so the orbit front is scored against the SAME edit-aware teacher as the held-out views; the
    # D0 fallback in view_maps never triggers here (reply 36 review fix: the old "falls back to D0" claim was false)
    Dts_o, _ = edit_teachers_for(ctx, run, co, ocams)
    arc_cams8 = {n: s3.arc_cams(ctx, n, run)[VT_ARC_FRAME] for n in ("K1H+", "K1H-")}
    key_arc = {"K1_key": co.cam_k1, "K1H+/08": arc_cams8["K1H+"], "K1H-/08": arc_cams8["K1H-"]}
    oc_by_frame = {int(c.image_name.split("/")[-1]): c for c in ocams}
    keep_frames = sorted(set(VT_GRID_FRAMES) | set(VT_ZOOM_FRAMES))

    inv_op = co.g_cur.inverse_opacity_activation
    mt = {k: v.to(d) for k, v in st_m["tensors"].items()}
    mf = st_m["filter_3D"].to(d)
    # V4 (reply 36's pre-stated fallback, triggered by V2's zoom evidence - the full revert stripped the table
    # snow): V2 restricted to rows whose centre lies OUTSIDE the edit support S1 (SupportGrid.contains)
    in_s1 = co.S1.contains(st_m["tensors"]["_xyz"].to(co.S1.origin.device if hasattr(co.S1.origin, "device")
                                                      else "cpu")).cpu()
    v4_revert = v2_revert & ~in_s1
    log(f"vtest V4: {int(v4_revert.sum())} of V2's {int(v2_revert.sum())} revert rows lie outside S1 "
        f"(background); the {int((v2_revert & in_s1).sum())} inside-S1 rows (the stripped table snow) are spared")
    variants = {"V0": (None, None), "V1": (v1_prune, None), "V2": (None, v2_revert), "V3": (v1_prune, v2_revert),
                "V4": (None, v4_revert),
                "V5r": None, "V5p": None}                 # reply 42: filled right after the V0 iteration - their
                                                          # selection needs V0's plume masks (captured below)
    res_v, rgbs = {}, {}
    r0 = {}                                               # V0 renders for the edit-preservation diffs
    plume_masks, v5_sel_info = {}, None                   # reply 42 V5: per-plume-frame masks from the V0 pass
    for vn in VT_VARIANTS:
        if variants[vn] is None:
            raise SystemExit(f"[vse_consolidate] vtest: variant {vn} reached before V0 filled its row sets "
                             f"(VT_VARIANTS must start with V0) - refusing")
        prune, revert = variants[vn]
        tens, filt, touched = vtest_variant(mt, mf, prune=prune, revert=revert, st=st_s["tensors"],
                                            sf=st_s["filter_3D"], idx=idx, inv_opacity=inv_op)
        g_v = s1._new_model(ctx.g0, tens, filt)
        g_v.active_sh_degree = st_m["active_sh_degree"]
        rv = {"rows_touched": int(touched.sum()), "pruned": int(prune.sum()) if prune is not None else 0,
              "reverted": int(revert.sum()) if revert is not None else 0}
        tiles = {}
        with torch.no_grad():
            per_h = {}
            for cam in eval_train:                        # held-out L_fs (edit-aware front teacher, as the eval)
                rgb, maps, _ = view_maps(ctx, g_v, cam, Dts_h, a.tau_add)
                per_h[cam.image_name] = region_shares(maps, region_masks(rgb))
            rv["lfs_heldout"] = _vt_pool(per_h)
            per_o = {}
            for cam in ocams:                             # orbit L_fs (same edit-aware front teacher as held-out)
                rgb, maps, _ = view_maps(ctx, g_v, cam, Dts_o, a.tau_add)
                regions = region_masks(rgb)
                per_o[cam.image_name] = region_shares(maps, regions)
                k = int(cam.image_name.split("/")[-1])
                if vn == "V0" and k in VT_PLUME_FRAMES:   # reply 42 V5 step 1: plume mask = front-violation px ∧
                    plume_masks[k] = v5_plume_mask(maps["front"], regions["background"])   # V0-background (no box)
                if k in keep_frames:
                    tiles[f"orbit/{k:03d}"] = rgb.cpu()
            rv["lfs_orbit"] = _vt_pool(per_o)
            rv["orbit_background_front_share"] = {int(c.image_name.split("/")[-1]):
                                                  per_o[c.image_name]["background"]["front_share"]
                                                  for c in ocams if 120 <= int(c.image_name.split("/")[-1]) <= 136}
            for cam in held_grid:                         # the grid_views_k1 held views (5 here)
                tiles[f"held/{cam.image_name}"] = s2.render_np(cam, g_v, ctx.pipe)[0].cpu()
            for nm, cam in key_arc.items():               # K1 key + K1H+/- frame 8 (pure renders, reply 36)
                tiles[nm] = s2.render_np(cam, g_v, ctx.pipe)[0].cpu()
            if vn == "V0":
                r0 = dict(tiles)
            else:
                # edit preservation + the touched-rows-contribute assert (reply 36): a pixel may only change where
                # touched rows carry blend mass in V0 OR in this variant (a reverted row can MOVE to new pixels)
                ind = touched.float()[:, None].repeat(1, 3)
                prs, chk = {}, {}
                for nm in list(key_arc) + [f"held/{c.image_name}" for c in held_grid]:
                    dmean = float((tiles[nm] - r0[nm]).abs().mean())
                    p = psnr_db(tiles[nm], r0[nm])
                    prs[nm] = {"mean_abs_diff": dmean,                     # inf (bit-identical) -> None for JSON
                               "psnr_vs_V0": None if p == float("inf") else p}
                    if nm in key_arc:
                        cam = key_arc[nm]
                        m_v = vg.render_geom(cam, g_v, ctx.pipe, colors=ind, require_depth=False)["rgb"][0]
                        m_0 = vg.render_geom(cam, co.g_cur, ctx.pipe, colors=ind, require_depth=False)["rgb"][0]
                        mass = torch.maximum(m_v, m_0).cpu()
                        diffpx = (tiles[nm] - r0[nm]).abs().mean(0) > VT_DIFF_PX
                        bad = int((diffpx & (mass <= VT_TOUCH_TOL)).sum())
                        chk[nm] = {"changed_px": int(diffpx.sum()), "untouched_changed_px": bad}
                        if bad:
                            log(f"WARNING vtest {vn} @ {nm}: {bad}/{int(diffpx.sum())} changed px where NO touched "
                                f"row contributes (indicator mass <= {VT_TOUCH_TOL}) - the variant is not the only "
                                f"difference there")
                rv["edit_preservation"] = prs
                rv["touched_contribution"] = chk
        res_v[vn] = rv
        rgbs[vn] = tiles
        del g_v, tens, filt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"vtest {vn}: touched {rv['rows_touched']} rows; held front {rv['lfs_heldout']['front_share']:.5f}, "
            f"orbit front {rv['lfs_orbit']['front_share']:.5f}")
        if vn == "V0":
            # ---- V5 plume mass + selection (reply 42 steps 2+4): the gradient trick on the V0 (FINAL) state at the
            # orbit plume poses - co.g_cur IS V0, and accumulate_edit_masses already takes arbitrary {cam, mask,
            # target None} entries, so no new maths. Needs grad: outside the loop's no_grad block (here).
            missing = [k for k in VT_PLUME_FRAMES if k not in plume_masks]
            if missing:
                raise SystemExit(f"[vse_consolidate] vtest V5: plume frames {missing} were not in the V0 orbit pass "
                                 f"(VT_ORBIT_EVAL no longer covers VT_PLUME_FRAMES?) - refusing")
            p_entries = [{"cam": oc_by_frame[k], "mask": plume_masks[k], "target": None, "name": f"plume/{k:03d}"}
                         for k in VT_PLUME_FRAMES]
            t5 = time.time()
            acc_p = el.accumulate_edit_masses(co.g_cur, p_entries, ctx.pipe)
            plume_mass = acc_p["W"].sum(1)
            v5_sel = vtest_v5_mask(plume_mass, edit_mass)      # the ANALYST'S predicate (reply 42), only reported
            v5r_revert, v5r_prune = vtest_v5_split(v5_sel, idx)
            variants["V5r"] = (v5r_prune, v5r_revert)
            variants["V5p"] = (v5_sel, None)
            v5_sel_info = {"size": int(v5_sel.sum()), "overlap_v2": int((v5_sel & v2_revert).sum()),
                           "originals": int(v5r_revert.sum()), "newborns": int(v5r_prune.sum()),
                           "split_rule": "originals = matched start row (idx >= 0, matched born-earlier rows "
                                         "included); newborns = no start row (fit newborns + unmatched moved "
                                         "born-earlier rows) - V5r reverts the originals and prunes the newborns",
                           "raw_fit_newborns_in_set": int((v5_sel & match["newborn"]).sum()),
                           "moved_born_earlier_in_set": int((v5_sel & match["born_earlier"] & (idx < 0)).sum()),
                           "gate_fixed_in_set": int((v5_sel & fix).sum()),
                           "ratio_threshold": V5_RATIO, "min_px": VT_MASS_PX,
                           "plume_frames": list(VT_PLUME_FRAMES),
                           "plume_mask_px": {k: int(plume_masks[k].sum()) for k in VT_PLUME_FRAMES},
                           "plume_mask_rule": "front-violation px ∧ the V0 render's background region, per frame "
                                              "(reply 42: NOT a box - a box would catch table-edge snow)",
                           "rows_plume_ge_min_px": int((plume_mass >= VT_MASS_PX).sum()),
                           "seconds": round(time.time() - t5, 1)}
            log(f"vtest V5 selection (reply 42, the analyst's tree - reported, not decided here): "
                f"{v5_sel_info['size']} rows (plume >= {VT_MASS_PX} px and plume/(plume+edit) >= {V5_RATIO}); "
                f"overlap with V2's revert set {v5_sel_info['overlap_v2']}; split {v5_sel_info['originals']} "
                f"originals (reverted in V5r) / {v5_sel_info['newborns']} newborns (pruned); gate-fixed in set "
                f"{v5_sel_info['gate_fixed_in_set']} (zero drift re-asserted above, their revert is the identity)")
            del acc_p, p_entries

    # ---- crops (computed once from V0)
    cam128 = oc_by_frame[128]
    with torch.no_grad():
        r0_128 = s2.render_np(cam128, ctx.g0, ctx.pipe)[0].cpu()
    t128 = ctx.teacher.get(cam128.image_name, d)
    plume_m = ((rgbs["V0"]["orbit/128"] - r0_128).abs().mean(0) > 0.10) & ~t128["s_mask"].cpu().bool()
    plume_box = crop_bbox(plume_m, pad=16, min_side=96)
    snow_box = track_snow_bbox(rgbs["V0"]["K1_key"])
    log(f"vtest crops: plume box {plume_box} (|V0 - original| > 0.10 off-support at orbit 128"
        + (", EMPTY -> full frame" if not bool(plume_m.any()) else "")
        + f"); TRACK-SNOW box {snow_box} - reply 36 risk: no analyst definition of 'track-snow' exists, this is "
          f"the DOCUMENTED CHOICE snow-class pixels in the lower half of the K1 key render")

    # ---- grids (titled columns, project rule)
    held0 = held_grid[0]
    ocols = [f"orbit/{k:03d}" for k in VT_GRID_FRAMES]
    titles = [f"orbit {k} (plume sector 120-136)" if 120 <= k <= 136 else f"orbit {k}" for k in VT_GRID_FRAMES] + \
             [f"held-out {held0.image_name}", f"K1 key render ({co.cam_k1.image_name})",
              f"K1H- frame {VT_ARC_FRAME} render (NOT a stored target frame; stored = 1, 5, ..., 61)"]
    rows = []
    for vn in VT_VARIANTS:
        lbl = f"{vn}: {VT_DESC[vn]} ({res_v[vn]['rows_touched']} rows)"
        tl = [s1._pil_rgb(rgbs[vn][c]) for c in ocols] + \
             [s1._pil_rgb(rgbs[vn][f"held/{held0.image_name}"]), s1._pil_rgb(rgbs[vn]["K1_key"]),
              s1._pil_rgb(rgbs[vn]["K1H-/08"])]
        rows.append((lbl, tl))
    s1.save_grid(os.path.join(out_dir, "grid_vtest_orbit.jpg"), rows, titles, a.grid_width,
                 header=f"reply 36 vtest: V0-V5 cleaned states of {run.root} (start = g2f), render-only. "
                        f"V1 prunes {res_v['V1']['pruned']} low-mass newborns, V2 reverts "
                        f"{res_v['V2']['reverted']} moved gate-trainable originals without real / wide-cone "
                        f"K1-side supervision, V3 both; V5 (reply 42) = the {v5_sel_info['size']} plume-attributed "
                        f"rows (plume/(plume+edit) mass >= {V5_RATIO}), V5r revert-originals/prune-newborns, "
                        f"V5p prune-all")
    ztitles = [f"orbit {k} plume crop (box {plume_box} from |V0 - original| > 0.10 off-support at 128)"
               for k in VT_ZOOM_FRAMES] + \
              [f"K1 key TRACK-SNOW crop (box {snow_box}: snow-class px, lower half - documented choice, "
               f"no analyst definition exists)"]
    zrows = []
    for vn in VT_VARIANTS:
        tl = [s1._pil_rgb(crop_tile(rgbs[vn][f"orbit/{k:03d}"], plume_box)) for k in VT_ZOOM_FRAMES] + \
             [s1._pil_rgb(crop_tile(rgbs[vn]["K1_key"], snow_box))]
        zrows.append((f"{vn} ({res_v[vn]['rows_touched']} rows)", tl))
    s1.save_grid(os.path.join(out_dir, "grid_vtest_zoom.jpg"), zrows, ztitles, a.grid_width,
                 header="reply 36 vtest: the plume region per variant (no-plume criterion) + the K1 key track-snow "
                        "crop (the analyst's no-edit-loss criterion: it must NOT change where no rows were touched)")

    # ---- decision-support summary + JSON
    def plume_mean(vn):
        sh = res_v[vn]["orbit_background_front_share"]
        vals = [sh[k] for k in VT_PLUME_FRAMES if k in sh]
        return float(np.mean(vals)) if vals else None

    summary = []
    p0 = plume_mean("V0")
    for vn in VT_VARIANTS:
        pm = plume_mean(vn)
        line = (f"{vn}: plume (bg front share, orbit {VT_PLUME_FRAMES[0]}-{VT_PLUME_FRAMES[-1]}) "
                f"{p0:.5f} -> {pm:.5f} ({(pm - p0) / max(p0, 1e-12) * 100:+.0f}%), held-out L_fs front "
                f"{res_v['V0']['lfs_heldout']['front_share']:.5f} -> "
                f"{res_v[vn]['lfs_heldout']['front_share']:.5f}, rows touched {res_v[vn]['rows_touched']}")
        if vn != "V0":
            ep = res_v[vn]["edit_preservation"]
            worst = min((v["psnr_vs_V0"] for v in ep.values() if v["psnr_vs_V0"] is not None), default=None)
            bad = sum(v["untouched_changed_px"] for v in res_v[vn]["touched_contribution"].values())
            wtxt = "bit-identical everywhere" if worst is None else f"{worst:.1f} dB"   # None = every PSNR was inf
            line += (f"; edit preservation: worst key/arc/held PSNR vs V0 {wtxt}, untouched-but-changed px "
                     f"{bad} ({'touched-rows-contribute assert OK' if bad == 0 else 'ASSERT VIOLATED - see log'})")
        summary.append(line)
    res = {"reply": 36, "run": run.root, "start_state": os.path.abspath(co.start_path),
           "matching_rule": "vg_orig_id > 0 exact id (unique both sides, vse_touch_diag.match_rows); raw "
                            "vse_born_it == -2 rows by bit-exact xyz vs the start's vg_orig_id-0 rows "
                            "(match_exact_xyz, one-to-one, finds only unmoved rows); raw vse_born_it >= 0 = this "
                            "fit's newborns, unmatched",
           "matching": match["counts"], "voxel_world_units": voxel,
           "thresholds": {"drgb": VT_DRGB, "dalpha": VT_DALPHA, "dxyz_vox": VT_DXYZ_VOX, "mass_px": VT_MASS_PX,
                          "theta_deg": VT_THETA_DEG, "diff_px": VT_DIFF_PX, "touch_tol": VT_TOUCH_TOL},
           "drift_quantiles_matched": {k: _vt_quant(drift[k]) for k in ("drgb", "dalpha", "dxyz_vox")},
           "lobe": {"cameras": len(entries), "rho_low_share": lob["rho_low_share"],
                    "mass_lt_1px_rows": int((wsum < VT_MASS_PX).sum()),
                    "theta_lt_bar_seen_rows": int(((theta < math.radians(VT_THETA_DEG))
                                                   & (wsum >= VT_MASS_PX)).sum())},
           "gate_fixed_recheck": gf, "gate": {"fixed_rows": int(fix.sum()), "trainable_rows": int(fv_train.sum()),
                                              "trainable_originals": int(trainable_orig.sum())},
           "row_sets": {"newborns": int(match["newborn"].sum()), "v1_prune": int(v1_prune.sum()),
                        "v2_revert": int(v2_revert.sum()), "v5_selected": v5_sel_info["size"]},
           "V5": {"selection": v5_sel_info, "edit_mass": v5_edit_info,
                  "V5r": res_v["V5r"], "V5p": res_v["V5p"],
                  "note": "reply 42: the selection predicate and both treatments are the ANALYST'S decision tree, "
                          "fixed in advance - this tool only reports; treatment rows also under variants like "
                          "the others"},
           "edit_teacher_heldout": et_h,
           "orbit_front_teacher": VT_ORBIT_TEACHER_NOTE,
           "held_grid_views": [c.image_name for c in held_grid],
           "crops": {"plume_box_y0y1x0x1": list(plume_box), "plume_box_rule": "|V0 - original| > 0.10 off-support "
                     "at orbit 128, padded 16 px", "track_snow_box_y0y1x0x1": list(snow_box),
                     "track_snow_rule": "DOCUMENTED CHOICE (reply 36 risk: term undefined): snow-class pixels in "
                                        "the lower half of the K1 key render, padded 12 px"},
           "variants": res_v, "summary": summary}
    s2.dump(os.path.join(out_dir, "vtest.json"), res)
    log("vtest decision support:")
    for line in summary:
        log("  " + line)
    log(f"vtest -> {out_dir}")


# ====================================================================== main
# ====================================================================== reply 48: p2_compare
P2CMP_FOG = (0.52, 0.0, 1.0, 0.50)      # the chair-back / shelf region (fog), relative x0,y0,x1,y1
P2CMP_OBJ = (0.25, 0.25, 0.78, 0.82)    # the bulldozer region (cab / K1H- crops)


@torch.no_grad()
def cmd_p2_compare(ctx, run, co):
    """Reply 48's two judging additions in one pass: (1) apples-to-apples plume numbers - the background front
    share computed with THIS tool's region machinery (the definition that measured V0 = 0.0898) on the start
    state and every finished P2 arm, same orbit frames; (2) native-resolution crop grids: fog (chair-back /
    shelf box) at the orbit frames, the 112-deg cab view (train 0894) and a stored K1H- frame, columns =
    start | arms, 2x zoom, all titled. Arms with no finished p2_fit/state.pt are skipped loudly."""
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_s3 as s3
    a = ctx.args
    t0 = time.time()
    states = {"start": run("k1_fit", "state.pt")}
    for tg in [x.strip() for x in (a.p2_tags or "").split(",") if x.strip()]:
        pth = run("p2", tg, "p2_fit", "state.pt")
        if os.path.exists(pth):
            states[tg] = pth
        else:
            log(f"p2_compare: {pth} missing - column {tg} skipped")
    frames = [int(x) for x in a.p2cmp_frames.split(",") if x.strip()]
    ocams = orbit_cams_and_teachers(ctx, co, frames)
    cab = next((c for c in ctx.train if "0894" in c.image_name), None)
    k1hm = s3.arc_cams(ctx, "K1H-", run)[9]                     # stored frame 9 (accepted; reply-48 arc crop)
    extra = ([cab] if cab is not None else []) + [k1hm]
    fresh = [c for c in extra if c.image_name not in ctx.teacher.entries]
    for c in fresh:
        ctx.teacher.add(c, ctx.g0, ctx.pipe, "p2cmp")
    if fresh:
        ctx.teacher.set_support(co.S1, names=[c.image_name for c in fresh])
    cams = ocams + extra
    Dts, _ = edit_teachers_for(ctx, run, co, cams)
    shares, tiles = {}, {}
    for tag, pth in states.items():
        g, _, _ = s2.load_state(ctx, pth)
        shares[tag] = {}
        for cam in cams:
            rgb, maps, _ = view_maps(ctx, g, cam, Dts, a.tau_add)
            sh = region_shares(maps, region_masks(rgb))
            shares[tag][cam.image_name] = sh["background"]["front_share"]
            tiles[(tag, cam.image_name)] = rgb.cpu()
        del g
        torch.cuda.empty_cache()
    tags = list(states)
    W, H = int(cams[0].image_width), int(cams[0].image_height)

    def rel_box(b, W_, H_):
        x0, y0, x1, y1 = b
        return (int(x0 * W_), int(y0 * H_), int(x1 * W_), int(y1 * H_))

    def crop_rows(cam_list, box):
        rows = []
        for cam in cam_list:
            tr = []
            for tg in tags:
                im = s1._pil_rgb(tiles[(tg, cam.image_name)])
                bx = rel_box(box, im.width, im.height)
                c = im.crop(bx)
                tr.append(c.resize((c.width * 2, c.height * 2)))
            rows.append((cam.image_name, tr))
        return rows
    out = run.mk("p2", "compare")
    titles = [f"{tg} (bg front {np.mean([shares[tg][c.image_name] for c in ocams]):.4f} over the orbit frames)"
              for tg in tags]
    s1.save_grid(os.path.join(out, "grid_fog.jpg"), crop_rows(ocams, P2CMP_FOG), titles, a.grid_width,
                 header=f"reply 48: fog crops (chair-back/shelf box {P2CMP_FOG}), orbit frames "
                        f"{a.p2cmp_frames}; columns = start | P2 arms; numbers = THIS tool's background "
                        f"front share (the vtest-comparable definition)")
    s1.save_grid(os.path.join(out, "grid_cab_arc.jpg"), crop_rows(extra, P2CMP_OBJ), titles, a.grid_width,
                 header="reply 48: the 112-deg cab view (train 0894) + stored K1H- frame 9, bulldozer box, "
                        "columns = start | P2 arms, 2x zoom")
    s2.dump(os.path.join(out, "p2_compare.json"),
            {"states": {k: os.path.relpath(v, run.root) for k, v in states.items()},
             "bg_front_share": shares, "frames": frames,
             "note": "background front share per view, computed with vse_consolidate's region machinery - "
                     "the SAME definition as vtest (V0 orbit-126-133 = 0.0898); p2_eval's own region "
                     "definition is NOT comparable", "seconds": round(time.time() - t0, 1)})
    log(f"p2_compare -> {out} ({', '.join(tags)}; orbit means: "
        + ", ".join(f"{tg} {np.mean([shares[tg][c.image_name] for c in ocams]):.4f}" for tg in tags) + ")")


CMDS = {"lfs_maps": cmd_lfs_maps, "arc_audit": cmd_arc_audit, "lfs_split": cmd_lfs_split, "plume": cmd_plume,
        "vtest": cmd_vtest, "p2_compare": cmd_p2_compare}


def main():
    from beags.common import parse_args
    import vse_s2 as s2
    import vse_s3 as s3
    dataset, pipe, opt, args = parse_args("G3 consolidation analysis (reply 33)", add_args)
    cmds = [c.strip() for c in args.cmd.split(",") if c.strip()]
    bad = [c for c in cmds if c not in CMDS]
    if bad:
        raise SystemExit(f"[vse_consolidate] unknown subcommand(s) {bad}: pick from {sorted(CMDS)}")
    if not args.run:
        raise SystemExit("[vse_consolidate] --run <g3_loop it dir> is required")
    adopt_eval_args(args, args.run)
    run = s2.Run(args.run)
    for f in ("k1_fit/state.pt", "metrics_k1.json"):
        if not os.path.exists(run(f)):
            raise SystemExit(f"[vse_consolidate] {run(f)} missing: consolidate runs on a FINISHED iteration - "
                             f"refusing")
    s3.seed_all(args)
    t0 = time.time()
    ctx = s3.make_s3_ctx(dataset, pipe, opt, args, run)
    co = setup(ctx, run)
    for c in cmds:
        CMDS[c](ctx, run, co)
    log(f"done ({', '.join(cmds)}) in {time.time() - t0:.0f} s -> {co.out}")
    if torch.cuda.is_available():
        log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")


if __name__ == "__main__":
    main()
