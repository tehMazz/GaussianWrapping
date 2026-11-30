"""VSE smoke step S3 (docs/vse/VSE_PLAN.md section 6, row S3): the key fan + one chained arc on Mip-NeRF 360 kitchen,
built on the S2 depth_warp run dir (its key state is reused, the key fit is NOT rerun). Two resumable jobs
(slurm/vse_s3.sh STAGE=fan | chain), every step reads / writes files in one run dir (--run, default
output/editing/vse/mip360_kitchen/s3/<k_colour>) and is skipped when its done-file exists; a step that runs deletes the
done-files of every step that depends on it (DEPS), flags are recorded per step (<run>/args/<step>.json, as S2c).

    python gaussian_wrapping/vse_s3.py fan_render -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000
    python gaussian_wrapping/vace_edit.py pixels --request <run>/arcs/H-/vace_request.json \
        <run>/arcs/U/vace_request.json ...                                           (qwenedit; one load, 2 windows)
    python gaussian_wrapping/vse_moge.py --request <run>/moge/fan_request.json     (artifixer)
    python gaussian_wrapping/vse_s3.py fan_fit,fan_eval,diag -m ...   (diag arms skip themselves near --stop_at)
    -- job B --
    python gaussian_wrapping/vse_s3.py chain_render -m ...
    python gaussian_wrapping/vace_edit.py pixels --request <run>/arcs/C1/vace_request.json ...
    python gaussian_wrapping/vse_moge.py --request <run>/moge/chain_request.json
    python gaussian_wrapping/vse_s3.py diag -m ...       (when the fan job had no time left for it)
    python gaussian_wrapping/vse_s3.py chain_fit,chain_eval -m ...

Key drop of S2 (38.5 -> 37.0 dB after the H+ arc fit), diagnosis from the S2 files (CPU, before this change):
  1. K pixels (the warped key): they agree with the key-fit render at the same camera at 38.9 dB (frame 1) down to
     32.0 dB (frame 61); the warp is softer (Laplacian energy 0.69-0.81 x the render's; a 0.25 px blur of the RENDER
     raises the agreement by +0.3..+1.3 dB) with no global shift and median patch shift 0-0.5 px. Real, but small.
  2. Attribution: every K0 pixel (teacher depth) reprojected into the 16 accepted H+ targets, visible there when the
     target frame's D0 agrees within 2%, and its class / L_gen weight / target colour read there. Weighted pull
     sum_w |target - key-fit render at K0|: K pairs 4.51 M (w 0.25, mean |T - I_key| 0.005) = 23%; B pairs 0.84 M
     (w 0.25, 0.061) = 44%; G pairs 0.10 M (w 0.88, 0.109) = 34%. 25% of K0's pixels are B in >= 1 target, 13% in
     >= 8. So 77% of the pull on what the key sees comes from VACE colours on pixels the key ALREADY sees: the B ring
     (paste-back blends VACE there) and G pixels the strict forward warp rejected (stretch, depth slack) although
     the backward test sees them in the key.
  Fix (S3 defaults): --w_seen 0: B and G pixels whose point an earlier image sees (warp_key "seen" map: the backward
  reprojection lands on a source surface of the same depth; the chain: OR over all sources) get L_gen weight 0 and no
  L_d (vse_masks.gen_weight_map), and their stored target colour is the anchor render (not VACE's), so L_mv (NCC on
  cam.gray_image, not masked by W) and the replay metric do not see VACE there either. --k_colour render: K pixels
  take the anchor model's render (fan: S2 key state; chain: fan state), classification still from warp validity.
  Correction (review, CPU, S2 files + the fan job's seen maps): attribution 1-2 above used the ORIGINAL depth D0; the
  seen map covers 99% of the B pull and 100% of the K pull but only ~15% of the G pull (G_seen 5% of the total,
  G_unseen 29%; with D_key: 5% / 14%). So w_seen 0 + render K removes ~70% of the photometric pull, not 100%; the
  rest sits on G pixels within 3 px of K / B (silhouettes). Dilating the seen map 3 px into G would cover it but takes
  a third of all G pixels away from VACE (measured), so it is NOT done.
  GPU evidence (fan job 65319251): diag key drops s2 1.95, warp_seen0 1.03, render_seen0 1.10 dB (fan fit 0.83);
  the key PSNR is already 35.6-36.0 dB after ITERATION 1 in every arm, and resetting the S2 arc state's matched
  original rows to the key state makes the drop WORSE (2.45-2.74 dB, 10420 key rows pruned, 21107 arc-born rows):
  the drop sits in rows added / removed by the arc fit and in the first steps, not in the colour drift of the matched
  rows. Seeds: 284-456 rows (not thousands); CPU projection of the seed candidates into K0 (D0 as D_ref) puts ~40%
  of them (H+: ~50%) 0.4-2 units IN FRONT of the key-state surface, i.e. in space the key shows empty.
  Free-space guard (S3 default since the review; diag arm suffix +old turns it off): the anchor model's view(s) are
  free-space teachers (fan: K0 at the key state; chain: K0 + every accepted fan target at the fan state): (1) seeds
  whose centre lies in front of a teacher surface (5x5 min-pooled depth - tau_add, teacher alpha > 0.5) are dropped;
  (2) rows born in the fit (seeds, densify children) that move there are vetoed at every prune (vse_s1.fit
  prune_hook); (3) rows from before the fit that sit on the K0 surface are kept out of the standard (opacity / size)
  prune. The `diag` step measures it on the GPU: H+-only arc fits from the key state (--diag_arms: arm grammar in
  diag_arm), key PSNR right after seeding (trace it 0) and per 100 its, the arc cost on a common yardstick, and the
  S2 arc state with the matched original rows' colours / geometry reset to the key state.
  Extent veto X1 (S3 default since fan job 65321391: key drop 0.37 dB, every bar passed but L_fs violations 1.44%,
  front 1.39%): CPU diagnosis (ray-Gaussian splat of the original / key / fan states at 8 of the 31 held-out training
  cameras; front share 1.45% there, matching the GPU 1.39%): the violating pixels are rows in front of D0 outside S
  whose CENTRE sits on or behind the surface (centre in front: 10% of the front pixels' top rows; centre or a
  2-sigma point on the two largest axes: 62%), so neither L_front nor the centre veto sees them. Top row per front
  pixel: rows born in the fan fit 61%, rows born in the S2 key fit and still free 13%, free original rows 7.5%, locked
  rows 19% (13% are 1455 rows born in the S2 key fit and geometry-locked as Q0 outside S_key at the key step: no S3 fit
  may touch them). Born rows that inherited vg_base_front from a teacher-accepted parent were exempt from the veto.
  X1 (FreeSpaceGuard train / extent_*, flags --extent_veto_sigma 2 / --extent_veto_views 2 / --extent_veto_final 1):
  free rows outside S (teacher-accepted ORIGINAL rows exempt, not their children) whose centre or centre +- 2 s_j e_j
  on the two largest axes lies in front of D0min - tau_add outside the S mask in >= 2 of the fit's training views
  are pruned at every prune and once more after the repair iterations (fan and chain fits; the diag arms keep the
  old guard). CPU estimate of the 8-view front + behind share (1.50% before): 0.65% when each view also flags its
  own rows (optimistic: the graded held-out cameras are not among the fit's views), 0.79% cross-validated (flags
  from the other 7 held-out views, >= 2); with flags from real prior training views (>= 2, the rule as coded) the
  two worst views go 2.86% -> 1.69% (DSCF0657, 11 views) and 2.64% -> 1.06% (DSCF0693, 16 views). Expected: a
  PASS of the 1% bar is likely but marginal (~0.7-0.9%, margin ~0.1-0.3 points), before any needles the fit
  regrows between prunes; ~40-55% of the remaining front alpha is locked rows (above), which only the S2 key step
  can remove.
Target semantics (docs/vse/global_edit_plan.md, critique change 1: what needs editing is decided by GEOMETRY, never by
  rendered alpha or a fitted model's depth; both flags owned by fan_render AND chain_render, defaults = the targets
  before 2026-11-27): --cov_depth d0 warps on reliable depth: every warp target frame is tested against the ORIGINAL
  model's D0 / A0 (render_arc renders them anyway) instead of the anchor model's D1 / A1, and the sources' depths are
  D0 at their cameras instead of the anchor model's. Inside S, D0 is wrong for the edit, so: the key source takes its
  MoGe differential depth D_key on Cg (key/depth.pt; S_key was built from these pixels, off Cg D_key - D0 is MoGe noise
  below k sigma); a target frame takes, inside its S ray mask, the sources' edited surface (key: Cg) where it lies
  nearer than D0 or where D0 is empty (alpha 1; vse_masks.edit_target_depth: the key's non-fitted edit depth carried
  to the frame DENSELY, forward_depth_dense rasterizes the same-surface cells of the edited pixels, so a frame that
  magnifies the edit has no pixel left at the original surface hidden behind it; S pixels covered only beyond the
  raster's cap get D = 0: G; an edit depth behind D0 keeps D0, so removed material is generated, not warped); a fan
  target as a chain source takes the same, plus its own MoGe D_hat on its D_mask inside S. H+ stays S2's arc (classes,
  VACE frames, warp K colour from S2's fitted-depth warp); only its seen maps / seen colours follow the flags; as a
  chain source its pixels inside S still at D0 are no colour source (target_source). --seen_colour edited:
  B / G pixels an earlier edited image sees (seen map) but the strict warp rejected (stretched pixels, the B ring) take
  the colour that image shows there (vse_masks.backward_sample via warp_multi(seen_colour=True): the first source in
  warp priority that sees the point) at weight --w_k, instead of the anchor render at --w_seen (VACE colour trains no
  seen pixel either way). The render steps store them in arcs/<arc>/seen_rgb/ (+ info.json, which the fits read:
  ArcFiles.seen_colour); --k_colour warp works with either depth (the warp K colour is the d0 warp's).
Warp targets (docs/vse/global_edit_plan.md rung 2, no generator; docs/handoff/HANDOFF_VSE.md 3c: at the far held-out cameras E
  covers 60.6% of the D0 pixels and 67% of the far glitter, where the fitted fan matches the warped edited colour at
  19.6 dB only: a supervision gap). --warp_targets train (owned by fan_fit; the chain fit reads the same flags):
  every --warp_stride-th prior training camera (ctx.prior_cams, never ctx.held) gets ONE target built exactly as
  vse_coverage.py builds C_E: E (fan: K0 + the fitted fan arcs' stored targets; chain: + the C1 targets; K0 at D0
  with its MoGe D_key on Cg, arc targets at D0, only their stored W > 0 pixels) warped onto the ORIGINAL model's D0.
  rgb = the warped edited colour on C_E, the anchor model's render elsewhere (fan: S2 key state; chain: fan state);
  W = 1 on C_E, 0 elsewhere (--warp_seen 1: also the seen-only pixels, backward-sampled edited colour), target weight
  --w_warp on the whole photometric loss (L1 and D-SSIM); no D_hat / L_d, no seeds; group 'warp' drawn with share
  --p_warp of the non-key draws; cameras covered below --warp_min_cov get none. They are never a replay entry nor a
  warp source. The chain fit leaves out of E the fan replay K pixels its K-drop rule (--replay_k_drop) zeroes, so
  the warp does not bring them back from other views. fit metrics 'warp_targets': per-camera covered share, the
  number of targets. fan_eval / chain_eval 'warp_eval' (info, no bar; also --warp_eval 1):
  vse_coverage.run_coverage for the current model at the held-out near / far cameras (grids in warp_eval_<stage>/).
  Defaults (off) reproduce the outputs before the flags: no new file, key or record entry.
  Uncovered pixels (--warp_uncovered orig, user idea 2026-11-27: the glitter behind the bulldozer sits on Gaussians no
  edited image sees, which drift on stray updates): the same depth reprojection also tells which pixels of a
  warp-target camera NO image of E sees (D0 > 0, not covered, not in the seen map, so not seen-only either: a seen-only
  pixel shows the edit). They are trained with the PRE-EDIT look, the ORIGINAL GW model's render (ctx.g0; not the
  anchor render: the key fit already put streaks into far views, it would preserve them) at W = --w_unc inside the W
  map (covered: 1; --w_warp still scales the whole target; W weights L1, D-SSIM only masks W > 0), so those Gaussians
  are held in place; when a later generator step covers them they become edited targets (E grows, the pixel turns
  covered). Kept at W = 0 (uncovered_train_mask, counted in this order): pixels inside S (--unc_exclude_s 1: the edit
  may change geometry there), on a D0 depth discontinuity (--disc_rel), within --unc_margin px of an edit-trained pixel
  (covered; + seen-only with --warp_seen 1: a Gaussian straddling the boundary must not be pulled both ways).
  --warp_min_cov then drops no camera (a camera with no coverage is a pure pre-edit anchor; only a camera with no
  trained pixel gets none). Stored image (cam.original_image = rgb): the edited warp on the edit-trained pixels and
  the ORIGINAL render on every other pixel, weight-0 ones included (one consistent image, no anchor-render streaks;
  L_mv never pairs a warp target, its neighbours are arc cameras, and no metric reads weight-0 pixels, so this only
  fixes what the image shows). The anchor model is not rendered then. Fit metrics 'warp_targets': per camera also
  uncovered_share / uncovered_trained_share (of its D0 px) and the excluded counts; totals in 'uncovered';
  'skipped_no_trained'. Off (default ''): no change; recorded only with --warp_targets on, w_unc / unc_margin /
  unc_exclude_s only with it on (LEGACY_FLAGS: a warp-target record made before the flag means '').

Steps
  fan_render   (plan steps 2-3, the fan) H- (az -25, el 3.75, radius x1.0625 at frame 80, the mirror of H+) and U
               (vse_s1.ARCS) from K0, both anchored to the key only: renders from the S2 key state, K from the warp
               of the aligned key (warp validity: K, the rest G, B ring), K colour per --k_colour, latent-group masks,
               the "seen" map (arcs/<arc>/seen/: the key sees the pixel's point), the fail-fast gate per arc; VACE
               requests (vace/<arc>/), ONE MoGe request for both arcs (moge/fan_request.json). H+ is S2's arc (its
               VACE frames, masks and MoGe are reused); its 16 accepted frames are re-rendered from the key state for
               their seen maps (arcs/H+/seen/), and their K/G/B classes are compared with S2's files.
               V3 seqK (--fan_sources seq --fan_seq U, docs/vse/vse_v2_plan.md section 5; needs --cov_depth d0
               --k_colour warp; default k0 = the above, byte-identical): after the H+ seen maps, H+'s targets are
               built with fan_fit's own call and stored (targets/H+/), and U warps [K0] + those 16 targets
               (target_source, as chain_render), so snow H+ generated becomes U's K (copied); H- stays K0-only.
               arcs/U/stats.json per_frame K_by_owner (K0 / H+ / none) + k_by_owner_mean_kept; fan_render.json
               'seq' (sources, H+ target digest). fan_fit rebuilds H+'s targets without storing them, compares
               them with the stored ones U used (seq_sources_check; metrics arcs.H+.seq_sources_check), refuses to
               fit when they are not consistent or targets/H+/ changed, and fits the STORED ones.
  fan_fit      targets of H+ (from the S2 files; with --k_colour render the K pixels are S2's key-fit render
               arc/rgb_render) + H- + U (paste-back), D_hat per arc (one (s, b) per arc), U, L_gen weights, seeds
               (frames --arc_seed_frames of each arc, inside S_key; --w_seen on seen B / G pixels); ONE joint fit from the S2 key state over K0 (x
               --key_weight, --arc_p_key of the iterations) + the 48 arc targets, lockout + priors + L_d + soft Q0
               L_anc as S2 (--fan_iters, --fan_time_s); key PSNR traced every 100 its. Then the locked-row check vs the
               key state and the replay reference: PSNR of every target right after its own fit (K0: the key fit; the
               fan arcs: this fit). -> fan_fit/state.pt, targets/<arc>/, fan_fit/replay_ref.json, metrics.json
               LOAO (--hold_arc A, default off): A's targets are built and stored as always, but A's targets and seeds
               are left out of the fit (metrics.json: hold_arc, fit_arcs, arcs.<arc>.held_out / seed_rows_used);
               replay_ref.json then has no entry for A (this fit never trained it: no own-fit PSNR exists). The 3D
               filter keeps A's cameras (camera poses only, as the held-out probes); L_mv neighbours are drawn from
               the fit targets, so A's images reach nothing. The chain stage refuses such a fan: run it in a copy of
               the run dir (refuse_loao_overwrite: a dir with chain work or a fan fit under another hold_arc is refused)
  fan_eval     replay table (every earlier target, pooled per arc, all + K pixels), L_fs violations, probe alpha
               excess, S2 checks (locked rows, unchanged outliers / floaters excess, VACE kept PSNR, seam, G share band
               per arc). -> metrics_fan.json, replay_fan.{json,jpg}, grid_arc_<arc>.jpg, grid_fan.jpg,
               grid_views_fan.jpg. A LOAO fan (hold_arc of fan_fit/metrics.json): the held arc is not in the replay
               table; metrics_fan.json 'loao' scores the fan state and the S2 key state (the fit's start) at its stored
               frames: PSNR / SSIM vs the stored target on G pixels (W > 0, not K: K leaks the warped key), median
               |D - D_hat| / D_hat on D_mask, per frame and pooled (no bar: compare arms); its arc checks still run
  diag         key-drop diagnostic (GPU): key PSNR of the S2 arc state with the matched original rows' colours /
               geometry / both reset to the key state; A/B H+-only arc fits (--diag_arms). Arms that would pass
               --stop_at are left for the next diag run: diag/partial.json holds what ran, diag/metrics.json (the
               done-file) is written only when every arm ran. -> diag/metrics.json, diag/grid_keydrop.jpg
  chain_render the chained arc C1 continuing H+ (plan 1b): start = the last accepted H+ frame whose chained first
               latent group (frames 1-4) has a K share >= --chain_k_min (0.6) under the multi-source warp; frame 0
               is the fan-fitted render there. Same motion as H+ about H+'s pivot point. K = multi-source warp
               validity from every accepted target so far (K0 + 48 fan targets; beags/vse_masks.warp_multi:
               z-buffer, then K0 first, then the source nearest the frame); K colour per --k_colour (render: the
               fan-fitted render). Gate, VACE request (reference = the aligned key), MoGe request.
  chain_fit    C1 targets as fan_fit (anchor model = the fan state); fit from the fan state over K0 + C1 (current,
               --chain_p_cur) + every fan target (replay, --chain_p_replay); replay K pixels whose stored target
               differs from the fan render at the fit start by more than --replay_k_drop (0.08, plan section 3) get
               weight 0. Locked-row check vs the key state.
  chain_eval   replay table over K0 + H+ + H- + U + C1, metrics as fan_eval for the chain model. -> metrics_chain.json,
               replay.{json,jpg}, grid_arc_C1.jpg, grid_views.jpg ("Original GW | after S2 | after fan | after chain |
               depth | outliers")
Pass per S3 row: per-arc replay drop <= 0.5 dB (pooled PSNR over the arc's targets on the pixels the target trains,
W > 0; K0: its valid pixels, counted as its own group; all-pixel and K-pixel drops are reported beside it), L_fs violations <= 1% (held-out training cameras, pixels with A0 >
0.5 outside S where the rendered depth is in front of the edit-aware teacher - tau_add (vse_geom.edit_aware_depth: D0,
nearer where the key / an accepted target sees the anchor's surface: snow the edit shows is not free space) or behind
D0 + 1% D0; --pass_lfs_teacher d0: both hinges against D0, the bar before 2026-11-27 that counted ~60% snow pixels
of the pre-X1 fan as violations), probe alpha excess <= 2% (held-out
probes: mean relu(A - A0 - 0.05) outside S, vse_geom.alpha_excess), + the S2 checks.
Not in S3: maturity snapshots / Q-locks for accepted arcs (plan step 9 / 1.4; the S3 pass needs neither, and the
fits restart from saved states with every earlier target replayed instead).

G3 multi-key loop (night analyst reply 10; GLOSSARY.md section 9; ALL defaults off, the module is byte-identical
without the new flags): one iteration adds a SECOND Qwen key K1 (--k_new, an edited TRAIN camera; a warp-eval
held-out camera is refused) on top of a finished G2 fan run (--g2_run; --start_state defaults to its
fan_fit/state.pt), in its own run dir output/editing/fv/mip360_kitchen/g3_loop/it<N> (--k_it). Steps (STAGES["k1"];
slurm/vse_s3.sh STAGE=k1 runs the env nodes qwen_k1 / vace_k1 / moge_k1*):
  k1_keep    multi-source warp of E0 = K0 + the accepted fan targets (sources ON the start state) into K1 ->
             K/G/B; keep_rgb = the warped sources on every valid pixel, the start-state render elsewhere (the KEEP
             RULE: every K pixel is final, forced to the warped sources even under --k_colour render); writes the
             Qwen request (K1's ORIGINAL photo + --k_new_ref, default K0's edited key, as reference)
  k1_edit    align the Qwen edit to keep_rgb (vm.align_key), paste it over keep_rgb on G only (vm.paste_back: ring
             colour match with the gain clamped to --k1_paste_a_range + inward feather; K pixels bit-identical,
             hard-checked) -> k1/keyframe.png ("all K");
             MoGe request for kd1 (K1's key/depth.pt analogue, built at the start of k1_render)
  k1_render  arcs --k_new_arcs (H+,H-,U -> K1H+/K1H-/K1U, UID 21400/21500/21600) about K1's own pivot from the
             start state; sources = E0 + the composited K1; frame 0 = the composite, all K; VACE masks KEEP every
             K pixel (render_arc keep_k=True: VACE generates only G); support S1 = S u S(K1)
  k1_fit     from the start state (theta0 of the trust box = that state; it must be unlocked); FV gate from a fresh
             mass pass of the START STATE over E1 = K1 + the accepted K1-arc cameras only (apply_g2_fv base=);
             targets: current = K1 + K1 arcs (--chain_p_cur), replay = K0 + fan targets (--chain_p_replay,
             --replay_k_drop vs the start state); warp targets over E0 u E1 (--warp_uncovered start = uncovered
             pixels trained with the START-STATE render, never ctx.g0); free-space teachers = E0 u E1 at the start
             state; flags = G2-best, passed by slurm/vse_s3.sh
  k1_eval    forgetting table (K0 + fan vs the start state, drop <= 0.5 dB per arc), L_fs vs the edit-aware teacher
             of E0 u E1, warp eval with per-sector (azimuth bins A..F) coverage and the start state as the keep
             reference, grids + replay / orbit videos -> metrics_k1.json

Items 3-8 (night analyst reply 19; ALL defaults off, byte-identical; GLOSSARY.md section 9): --k_source gains the
directional modes pole_a / pole_b / hybrid (the KSource hook: k1_keep and the K1 arcs' render_arc re-decide K from
the edit lobe's s/e/r maps, demoted/filled ledger per frame); the E1 soft band --k1_band_px / --w_band (hard
K = erode(K, band), ramped generator on the band, in the Qwen key paste AND the VACE arc paste-back); the E3
repaint --k1_repaint (low-strength Qwen over the whole composite, K interior re-hardened bit-identically); the
k1_compose step (--k1_variants C1..C6: composite variants from one edit.png into k1/variants/, scored by
beags/composite_metrics + the titled composite grid and the E2 mask grid; outside the invalidation graph, checks
its own inputs); and T5 --k1_drop_worst_q (k1_eval reports + flags the worst targets by residual, no refit).
"""
import json
import math
import os
import random
import re
import shutil
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..")))
sys.path.append(os.path.join(os.path.abspath(os.path.join(BASE_DIR, "..")), "submodules"))

import numpy as np
import torch
from PIL import Image, ImageDraw

import make_camera_path as mcp
import vse_moge as vmo
import vse_s1 as s1
import vse_s2 as s2
from beags import composite_metrics as cmet
from beags import vse_geom as vg
from beags import vse_masks as vm

ARC_PARAMS = {"H+": s1.ARCS["H+"], "H-": (-s1.ARCS["H+"][0],) + tuple(s1.ARCS["H+"][1:]), "U": s1.ARCS["U"]}
FAN = ["H+", "H-", "U"]
FAN_NEW = ["H-", "U"]
CHAIN, PARENT = "C1", "H+"
UID = {"H-": 21200, "C1": 21300, "K1H+": 21400, "K1H-": 21500, "K1U": 21600}
K1_DEFAULT_ARCS = "H+,H-,U"      # --k_new_arcs default; step_k1_render refuses other values (DONE["vace_k1"] is static)
K1_FIRST_UID = 21390             # uid of a derived key-size frame-0 camera at K1's pose (sizes differ)
K1_RECORD_INCLUDE = ("0885", "0913", "0922", "0931", "0894")   # sector A held-out cameras forced into --record_views
# k1_edit same-view gate (after G3 it1 attempt 1, where Qwen regenerated K0's view): (a) edge corr(aligned Qwen
# edit, K1's photo) >= RATIO x the K0 reference corr; (b) an applied alignment's phase-correlation peak must clearly
# exceed the identity peak (x PEAK_RATIO) unless the refined scale is identity to within SCALE_EPS (a pure shift:
# the identity-scale correlation IS the alignment's, so exceeding it is impossible and the check is moot)
K1_GATE_CORR_RATIO = 0.5
K1_GATE_PEAK_RATIO = 1.1
K1_GATE_SCALE_EPS = 2e-3
ARC_FRAMES = 81
GRID_FRAMES = [0, 13, 29, 45, 61]
# diag A/B arms, most important first (the S3 default; the fan fit before the review; no seeds; lr warm-up over 200
# its; no L_mv; S2's fit; S2's fit with another random seed = run-to-run noise)
DIAG_ARMS = "render_seen0,render_seen0+old,render_seen0+noseed,render_seen0+warm200,render_seen0+mv0,s2,s2+seed1"
FS_MINPOOL = 5           # free-space teachers: k x k min-pooled depth (as the teacher mirror's D0min)
FS_SURFACE_REL = 0.02    # K0-surface rows (kept out of the standard prune): z <= D (1 + this) + tau_add
# items 3-8 (night analyst reply 19): the --k_source modes and the k1_compose arm codes (GLOSSARY.md section 9).
# --k_source itself is the EXISTING S2 flag (vse_s2.add_args); item 3 extends its choices with the directional
# modes, which only the k1 steps read (S2's own arc render refuses them; 'anchor' stays S2's).
K_SOURCES = ("warp", "pole_a", "pole_b", "hybrid")
DIR_K_SOURCES = ("pole_a", "pole_b", "hybrid")
K1_VARIANTS = ("C1", "C1s2", "C2", "C2b", "C3", "C4", "C5", "C6", "C6r", "C6k")


def vbase(name):
    """'C6r-t' -> 'C6r': a -t suffix = the class-wise Lab transfer (reply 24, cmet.class_lab_transfer) applied on
    top of the base variant. Not available on C3 / C1s2 (their pending machinery keys exact names)."""
    return name[:-2] if name.endswith("-t") else name
# directional compose variant -> --k_source mode. C6r (reply 24) = pole_b at the CALIBRATED thresholds (the ambient
# --ev_hi/--ev_lo/--ev_s_band: pass --ev_hi 0.35 --ev_lo 0.10) + the 16 px band; the pole itself is the same hook.
C_DIR_MODE = {"C4": "pole_a", "C5": "hybrid", "C6": "pole_b", "C6r": "pole_b", "C6k": "pole_b"}
# C6k (reply 27) = C6r + the arc trust rule (--ev_trust_new_key_deg): same pole_b machinery, and at the KEY frame
# K1 is never a warp source for its own view, so C6k's key composite equals C6r's bit for bit.
KS_CELL = 8              # the 8x8 cell grid of the k_source morphology (beags/composite_metrics.CELL)

# ---------------------------------------------------------------- steps, done-files, dependencies
K1_STEPS = ("k1_keep", "k1_edit", "k1_render", "k1_fit", "k1_eval")
# k1_compose (item 6) is a STEP but NOT part of the k1 stage: it is run explicitly (--k1_variants + cmd k1_compose)
STEPS = ("fan_render", "fan_fit", "fan_eval", "diag", "chain_render", "chain_fit", "chain_eval") + K1_STEPS \
    + ("k1_compose",)
STAGES = {"fan": ["fan_render", "fan_fit", "fan_eval", "diag"],
          "chain": ["chain_render", "chain_fit", "chain_eval", "diag"],   # diag: wherever there is time left
          "k1": list(K1_STEPS)}                                           # G3: the fresh it-dir, no fan/chain edge
# every node of the job graph (GW steps + the VACE / MoGe steps of slurm/vse_s3.sh) -> its done-file(s)
DONE = {"fan_render": ["moge/fan_request.json"], "vace_fan": ["vace/H-/stats.json", "vace/U/stats.json"],
        "moge_fan": ["moge/fan_done.json"], "fan_fit": ["fan_fit/metrics.json"], "fan_eval": ["metrics_fan.json"],
        "diag": ["diag/metrics.json"], "chain_render": ["moge/chain_request.json"],
        "vace_chain": ["vace/C1/stats.json"], "moge_chain": ["moge/chain_done.json"],
        "chain_fit": ["chain_fit/metrics.json"], "chain_eval": ["metrics_chain.json"],
        # G3 (static for the pinned --k_new_arcs default; step_k1_render refuses other values for now)
        "k1_keep": ["qwen/k1_request.json"], "qwen_k1": ["qwen/k1/stats.json"],
        "k1_edit": ["moge/k1_request.json"], "moge_k1": ["moge/k1_done.json"],
        "k1_render": ["moge/k1_arcs_request.json"],
        "vace_k1": ["vace/K1H+/stats.json", "vace/K1H-/stats.json", "vace/K1U/stats.json"],
        "moge_k1_arcs": ["moge/k1_arcs_done.json"],
        "k1_fit": ["k1_fit/metrics.json"], "k1_eval": ["metrics_k1.json"],
        "k1_compose": ["k1/variants/metrics.json"]}
PARTIAL = {"diag": ["diag/partial.json"],      # partial results, deleted together with the done-file
           # kd1 (k1_depth's build-once cache) derives from moge_k1's outputs: whenever k1_render is invalidated
           # (a Qwen / MoGe rerun upstream, FROM=..., a flag change) the cache must go too, or k1_render / k1_fit /
           # k1_eval would silently reuse the previous composite's depth
           "k1_render": ["k1/depth.pt"],
           "k1_compose": ["k1/variants/pending.json"]}     # waiting on a second-seed / repaint qwen output
DEPS = {"fan_render": [], "vace_fan": ["fan_render"], "moge_fan": ["vace_fan"], "fan_fit": ["moge_fan"],
        "fan_eval": ["fan_fit"], "diag": ["fan_render"], "chain_render": ["fan_fit"], "vace_chain": ["chain_render"],
        "moge_chain": ["vace_chain"], "chain_fit": ["moge_chain"], "chain_eval": ["chain_fit"],
        "k1_keep": [], "qwen_k1": ["k1_keep"], "k1_edit": ["qwen_k1"], "moge_k1": ["k1_edit"],
        "k1_render": ["moge_k1"], "vace_k1": ["k1_render"], "moge_k1_arcs": ["vace_k1"],
        "k1_fit": ["moge_k1_arcs"], "k1_eval": ["k1_fit"],
        # k1_compose reads k1_keep's files and qwen_k1's edit.png but sits OUTSIDE the invalidation graph on
        # purpose (DEPS []): registering it must never give a finished k1 run a new dependent to invalidate, and
        # dependents("k1_keep") stays exactly the five-step chain. It checks its own inputs at runtime; delete
        # k1/variants/ (or rerun with other flags: its args record makes it stale) to rebuild.
        "k1_compose": []}
NODE_ORDER = ["fan_render", "vace_fan", "moge_fan", "fan_fit", "fan_eval", "diag", "chain_render", "vace_chain",
              "moge_chain", "chain_fit", "chain_eval",
              "k1_keep", "qwen_k1", "k1_edit", "moge_k1", "k1_render", "vace_k1", "moge_k1_arcs", "k1_fit", "k1_eval",
              "k1_compose"]


def dependents(node):
    """Every node that (transitively) depends on `node`, in NODE_ORDER."""
    out = set()
    frontier = [node]
    while frontier:
        n = frontier.pop()
        for m, deps in DEPS.items():
            if n in deps and m not in out:
                out.add(m)
                frontier.append(m)
    return [n for n in NODE_ORDER if n in out]


def is_done(run, node):
    return all(os.path.exists(run(p)) for p in DONE[node])


def invalidate_after(run, node):
    """Delete the done-files of every dependent of `node`; returns the deleted paths."""
    gone = []
    for m in dependents(node):
        for p in DONE[m] + PARTIAL.get(m, []):
            if os.path.exists(run(p)):
                os.remove(run(p))
                gone.append(p)
    if gone:
        log(f"{node} reruns: dependent done-files removed {gone}")
    return gone + invalidate_chain_arcs(run, node)    # V6: the other chain windows' / refit_all's files


def log(msg):
    print(f"[vse_s3] {msg}", flush=True)


def dev():
    return s1.DEV


# ---------------------------------------------------------------- arguments
def add_args(parser):
    s2.add_args(parser)            # S1 / S2 flags (loss weights, prior, masks, warp, gate, pass bars, ...)
    parser.add_argument("--s2_run", default="output/editing/vse/mip360_kitchen/s2/depth_warp",
                        help="S2 run dir: key state, aligned key, H+ arc files (read only)")
    parser.add_argument("--k_colour", choices=["render", "warp"], default="render",
                        help="colour of K pixels: the anchor model's render at the frame (render) or the warped "
                             "source(s) (warp, the S2 behaviour); classification from warp validity either way")
    parser.add_argument("--cov_depth", choices=["fitted", "d0"], default="fitted",
                        help="depth of the arc warps (what K / B / G and the seen map are decided on): fitted = the "
                             "anchor model's depth at the frame and at every source (today: fan = S2 key state, chain "
                             "= fan state); d0 = geometry only (docs/vse/global_edit_plan.md critique, change 1): the "
                             "ORIGINAL model's D0 / A0, inside S the non-fitted edit depth (the key: MoGe differential "
                             "D_key on Cg; a frame: the edited source points splatted there when nearer than D0; a "
                             "fan target as a chain source: also its MoGe D_hat on its D_mask); owned by fan_render / "
                             "chain_render")
    parser.add_argument("--seen_colour", choices=["anchor", "edited"], default="anchor",
                        help="target of B / G pixels an earlier edited image sees (seen map) that the strict warp "
                             "rejected (stretch, B ring): anchor = the anchor render at weight --w_seen (today); "
                             "edited = the colour the seeing source image shows there (vse_masks.backward_sample, the "
                             "first source in warp priority) at weight --w_k (VACE colour never trains a seen pixel "
                             "either way); stored by fan_render / chain_render in arcs/<arc>/seen_rgb/")
    parser.add_argument("--fan_sources", choices=["k0", "seq"], default="k0",
                        help="warp sources of the new fan arcs (docs/vse/vse_v2_plan.md V3 'seqK', DATENeRF Alg. 1): "
                             "k0 = the aligned key K0 only (today); seq = the arcs of --fan_seq also warp H+'s 16 "
                             "accepted targets, so content H+ generated becomes K there (copied, not generated "
                             "again). fan_render then builds H+'s targets from the S2 files with fan_fit's own call "
                             "(build_arc_targets, stored in targets/H+/; fan_fit rebuilds them for a check, refuses "
                             "to fit when they differ, and fits the stored ones), sources = [K0] + one target_source "
                             "per stored H+ target "
                             "(vse_masks.warp_multi: z-buffer, then K0 first, then the target nearest the frame); "
                             "H- stays K0-only. Needs --cov_depth d0 and --k_colour warp (fan_seq_arcs); owned by "
                             "fan_render, recorded only with seq (LEGACY_FLAGS: a record without it = k0)")
    parser.add_argument("--fan_seq", default="U",
                        help="--fan_sources seq: comma list of the fan arcs whose K also comes from earlier arcs' "
                             "accepted targets. Only 'U' is implemented (the smoke scope: U after H+, which exists "
                             "from S2 before the fan). TODO: 'U,H-' (H- from K0 + H+ + U) needs U's VACE + MoGe "
                             "before H- is rendered, i.e. new DAG nodes fan_render2 / vace_fan2 / moge_fan2; refused")
    parser.add_argument("--fan_iters", type=int, default=2500, help="joint fan fit iterations (key + 3 arcs)")
    parser.add_argument("--fan_time_s", type=float, default=480.0)
    parser.add_argument("--fan_start", choices=["key", "orig"], default="key",
                        help="state the fan fit starts from: key = the S2 key state (today: S2 key fit first, then the "
                             "fan); orig = the ORIGINAL GW model + the key's seed rows (vse_s2.key_seeds) + the fan "
                             "seeds, the key fit's lockout (vse_s2.key_lockout), no Q0 lock, the key fit's colour lr "
                             "(--key_dc_lr / --key_rest_lr_mult), --fan_iters_orig / --fan_time_s_orig: ONE fit does "
                             "the key's and the fan's work. The key state is still read as a depth teacher (X1 edit "
                             "teacher, E warp depth) and as the key-drop reference (38.49 dB)")
    parser.add_argument("--fan_iters_orig", type=int, default=5500,
                        help="--fan_start orig: iterations (default = the key fit's 3000 + the fan fit's 2500)")
    parser.add_argument("--fan_time_s_orig", type=float, default=900.0, help="--fan_start orig: time limit")
    parser.add_argument("--record_views", type=int, default=0,
                        help="fan_fit: record the fit itself as a video of this many views (vse_video.spread_views: "
                             "K0, H+ / U targets, held-out cameras spread by angle) in <run>/video/: 3 frames of the "
                             "original GW, then one frame every --record_every iterations; 0 = off")
    parser.add_argument("--record_every", type=int, default=20, help="--record_views: iterations per frame")
    parser.add_argument("--chain_iters", type=int, default=1500)
    parser.add_argument("--chain_time_s", type=float, default=420.0)
    parser.add_argument("--chain_p_cur", type=float, default=0.6,
                        help="chain fit: share of the non-key draws on the chained arc (the rest: replay)")
    parser.add_argument("--chain_p_replay", type=float, default=0.4)
    parser.add_argument("--replay_k_drop", type=float, default=0.08,
                        help="chain fit: replay K pixels whose target differs from the fan render by more than this "
                             "(mean over channels) get weight 0 (plan section 3); 0 = off")
    parser.add_argument("--chain_k_min", type=float, default=0.6,
                        help="chained-arc start: K share of its first latent group (frames 1-4) >= this")
    parser.add_argument("--chain_max_sources", type=int, default=0,
                        help="multi-source warp: K0 + this many nearest accepted targets (0 = all)")
    parser.add_argument("--z_tol_rel", type=float, default=0.05,
                        help="multi-source warp: splats within this of the nearest valid one count as the same "
                             "surface (priority decides there); >= the validity tolerance (--warp_tol 2%% + 1-px "
                             "slack), else two valid splats of one surface would occlude each other")
    # V6 (docs/vse/vse_v2_plan.md V6; far chain windows + refit_all): every default = today's behaviour / records
    parser.add_argument("--chain_arc", default="C1",
                        help="V6: the chained arc chain_render / chain_targets build. C1..C9 continue H+ (az +), "
                             "C1m..C9m continue H- (az -); C<k> continues C<k-1>, C<k>m continues C<k-1>m "
                             "(chain_parent_of). C1 = the legacy arc (done-files / records unchanged); any other arc "
                             "has its own done-files and args/<step>_<arc>.json records")
    parser.add_argument("--chain_parent", default="",
                        help="'' = the derived parent (C1: H+, C1m: H-, C2: C1, ...); a value must equal it "
                             "(validation only, never recorded)")
    parser.add_argument("--chain_frame0", choices=["fit", "target"], default="fit",
                        help="frame 0 of the chained arc (all K): fit = the fan-fitted render at the start camera "
                             "(today); target = the parent's STORED accepted target at the start frame "
                             "(targets/<parent>/rgb/<start>.png, 8-bit as stored)")
    parser.add_argument("--chain_sources", default="all",
                        help="chain arcs whose stored targets join K0 + the 48 fan targets as warp sources: all = "
                             "every chain arc EARLIER in CHAIN_ORDER (C1, C1m, C2, C2m, ...) whose chain_targets is "
                             "done; ancestors = this arc's chain ancestors; fan = none; or a comma list (each must "
                             "be earlier and done). C1 gets fan sources only under every value")
    parser.add_argument("--chain_motion", default="",
                        help="'' = registry (C1: H+'s (25, 3.75, 1.0625); every other chain arc sideways "
                             "(+-25, 0, 1.0)); 'parent' = the parent's motion; or 'az,el,rs' at frame 80")
    parser.add_argument("--chain_priority", choices=["nearest", "hop"], default="nearest",
                        help="warp_multi order on one surface after K0 (chain_render only): nearest = the source "
                             "camera nearest the frame (today); hop = fewest VACE generations first (fan arcs 1, "
                             "C1/C1m 2, C2/C2m 3, ...), then nearest. For C1 (fan sources only) both are identical")
    parser.add_argument("--refit_arcs", default="",
                        help="refit_all: the chain arcs fitted with K0 + the fan ('' = every chain arc whose "
                             "chain_targets is done, in CHAIN_ORDER; each needs its ancestors and recorded sources)")
    parser.add_argument("--refit_iters_orig", type=int, default=0,
                        help="refit_all iterations (0 = --fan_iters_orig)")
    parser.add_argument("--refit_time_s_orig", type=float, default=0.0,
                        help="refit_all time limit (0 = --fan_time_s_orig)")
    parser.add_argument("--refit_chain_seeds", type=int, choices=[0, 1], default=1,
                        help="refit_all: also seed from the chain arcs' D_hat (--arc_seed_frames, inside S, "
                             "free-space filtered as chain_fit does); 0 = fan seeds only (control)")
    parser.add_argument("--pass_replay_drop", type=float, default=0.5)
    parser.add_argument("--pass_lfs", type=float, default=0.01)
    parser.add_argument("--pass_lfs_teacher", choices=["edit", "d0"], default="edit",
                        help="L_fs pass bar: edit = front hinge against the edit-aware teacher (vse_geom."
                             "edit_aware_depth: snow the key / targets show is not a violation) + behind hinge against "
                             "D0 (default since 2026-11-27); d0 = both hinges against D0 (the bar before)")
    parser.add_argument("--pass_probe_alpha", type=float, default=0.02)
    parser.add_argument("--lfs_prior_cams", type=int, default=16,
                        help="L_fs violations are also reported on this many prior cameras (0 = off)")
    parser.add_argument("--w_seen", type=float, default=0.0,
                        help="L_gen weight of B / G pixels whose point an earlier image already sees (their colour "
                             "is VACE's; the S2 key drop came from them); < 0 = off (the S2 weights)")
    parser.add_argument("--diag_arms", default=DIAG_ARMS,
                        help="diag A/B H+-only fits, in priority order (arms left out for time run in the next diag "
                             "run): s2 (S2's fit: warp K colour, S2 weights, no free-space guard) | "
                             "<warp|render>[_seen<w>] (the S3 fit; no _seen = S2 weights) + modifiers: +old (no "
                             "free-space guard, VACE colour kept on weight-0 pixels: the fan fit before the review), "
                             "+noseed (no seed rows), +mv0 (lambda_mv 0), +warm<N> (lr warm-up over N its), "
                             "+seed<N> (another random seed); '' = none")
    parser.add_argument("--extent_veto_sigma", type=float, default=0.0,
                        help="fan / chain fit extent veto (X1, FreeSpaceGuard): prune free rows outside S whose centre "
                             "or centre +- this x s_j e_j on the 2 largest axes lies in front of D0min - tau_add in >= "
                             "--extent_veto_views training views; 0 = off (default since 2026-11-27: every X1 variant "
                             "cost the key 1.5-9 dB, docs/handoff/HANDOFF_VSE.md section 3; 2 = the X1 runs)")
    parser.add_argument("--extent_veto_views", type=int, default=2)
    parser.add_argument("--extent_veto_final", type=int, choices=[0, 1], default=1,
                        help="1: the extent veto once more after the fit's repair iterations (no grace)")
    parser.add_argument("--x1_teacher", choices=["d0", "edit"], default="edit",
                        help="X1's free-space teacher per training view: d0 = the original depth D0 (fan job "
                             "65325128: it pruned the snow the key shows, key drop 9.4 dB); edit = D0, replaced by "
                             "min(D0, anchor depth) where an edited view (fan: K0; chain: K0 + the accepted fan "
                             "targets) sees the anchor's surface point (vse_geom.edit_aware_depth; anchor = the key "
                             "state / the fan state)")
    parser.add_argument("--x1_key_mass", type=float, default=0.0,
                        help="X1 exempts rows whose blend mass at K0 (sum of alpha T over the key's pixels, "
                             "render_ours vis) is >= this (pixels; the key needs them: 245 such rows pruned after "
                             "the fan fit of job 65348970 cost 3.5 dB); 0 = off")
    parser.add_argument("--x1_seen_tol", type=float, default=0.02,
                        help="--x1_teacher edit: relative depth agreement for 'an edited view sees the point'")
    parser.add_argument("--hold_arc", choices=["", "H+", "H-", "U"], default="",
                        help="leave-one-arc-out (LOAO, docs/vse/constrained_fit_proposal.md 3.1): the fan fit drops "
                             "this arc's targets and seeds (they are still built and stored), fan_eval scores the fan "
                             "state at its stored frames on G pixels ('loao' block) and leaves it out of the replay; "
                             "the chain stage refuses such a fan. Use a copy of the run dir (refused on a dir with "
                             "chain work or a fan fit under another hold_arc). '' = off (default)")
    parser.add_argument("--warp_targets", choices=["", "train"], default="",
                        help="warp targets (docs/vse/global_edit_plan.md rung 2, no generator; rung 0 found the far-view "
                             "glitter a supervision gap): train = every --warp_stride-th prior training camera (never "
                             "a held-out one) gets a target from the edit set E (fan: K0 + the fan targets; chain: + "
                             "the C1 targets) warped onto the ORIGINAL model's D0 as vse_coverage.py: the warped "
                             "edited colour on its covered pixels C_E (weight --w_warp), the anchor render elsewhere "
                             "(weight 0); no D_hat / L_d, no replay entry, never a warp source; owned by fan_fit, the "
                             "chain fit reads the same flags. '' = off (default)")
    parser.add_argument("--warp_stride", type=int, default=4,
                        help="--warp_targets train: every N-th camera of the prior training cameras")
    parser.add_argument("--w_warp", type=float, default=0.25, help="--warp_targets: weight of a warp target's whole photometric loss (L1 and "
                             "D-SSIM, as an arc target's weight); its W map is the 0 / 1 mask of the trained pixels")
    parser.add_argument("--p_warp", type=float, default=0.2,
                        help="--warp_targets: share of the non-key fit draws from the warp-target group (vse_s1.fit "
                             "groups=; the other groups share the rest in their usual proportions)")
    parser.add_argument("--warp_min_cov", type=float, default=0.05,
                        help="--warp_targets: cameras whose covered share of the D0 pixels is below this get no target")
    parser.add_argument("--warp_seen", type=int, choices=[0, 1], default=0,
                        help="--warp_targets: 1 = also the seen-only pixels (an image of E sees the point, the strict "
                             "warp rejected it) take the backward-sampled edited colour at --w_warp")
    parser.add_argument("--warp_uncovered", choices=["", "orig", "start"], default="",
                        help="--warp_targets: the UNCOVERED pixels of every warp-target camera (D0 > 0 and no image "
                             "of E sees their surface point: neither covered nor seen-only) are trained too: orig = "
                             "with the ORIGINAL GW model's render (the pre-edit look, ctx.g0; not the anchor render, "
                             "the key fit already put streaks into far views) at W = --w_unc inside the target's W map "
                             "(covered pixels keep W = 1, --w_warp still scales the whole target), so the Gaussians "
                             "no edited image sees are held in place instead of drifting on stray updates; the "
                             "target's other weight-0 pixels show the original render too; --warp_min_cov then drops "
                             "no camera (a camera with no coverage is a pure pre-edit anchor); start (G3 k1_fit "
                             "only, refused elsewhere) = the same with the START-STATE render (--start_state, never "
                             "the original GW: it already carries the K0 edit). '' = off (default: uncovered pixels "
                             "W = 0, the anchor render)")
    parser.add_argument("--w_unc", type=float, default=0.5,
                        help="--warp_uncovered orig: W of the trained uncovered pixels (relative: covered pixels have "
                             "W = 1; W weights L1, D-SSIM only masks W > 0, as every target's W map)")
    parser.add_argument("--unc_margin", type=int, default=4,
                        help="--warp_uncovered orig: uncovered pixels within this many px (Chebyshev) of an edit-"
                             "trained pixel (covered; + seen-only with --warp_seen 1) keep W = 0 (a Gaussian straddling "
                             "the boundary is not pulled both ways); so do pixels on a D0 depth discontinuity "
                             "(vse_geom.depth_discontinuity, --disc_rel)")
    parser.add_argument("--unc_exclude_s", type=int, choices=[0, 1], default=1,
                        help="--warp_uncovered orig: 1 = uncovered pixels inside the edit support S (teacher s_mask) "
                             "keep W = 0 (the edit may legitimately change the geometry there)")
    parser.add_argument("--warp_eval", type=int, choices=[0, 1], default=0,
                        help="fan_eval / chain_eval 'warp_eval' block (info, no bar): vse_coverage's held-out near / "
                             "far numbers for the current model (covered share, render-vs-warp PSNR on covered "
                             "pixels, glitter on covered / uncovered pixels) + grids in warp_eval_<stage>/; always on "
                             "with --warp_targets; 0 = off (default)")
    parser.add_argument("--stop_at", type=float, default=0.0,
                        help="epoch seconds the job must end by (slurm): diag skips arms that would pass it")
    parser.add_argument("--g2_fv", type=int, choices=[0, 1], default=0,
                        help="G2 (docs/vse/fewview_plan.md section 4.1): the fan fit replaces the key lockout with "
                             "the FV gate / step scale (FV-best): G0 blend masses over the edit set E = K0 + the "
                             "fitted fan targets feed --fv_gate_tau / --fv_step_scale (vse_s1 flags), computed once "
                             "at fit start; the trust-box flags and --fv_lr_warmup pass through to the fit as they "
                             "are. Needs --fan_start orig and at least one of the two FV flags; lockout and gate "
                             "never run together; run dir under output/editing/fv/<scene>/g2_edit/ (an s3 dir is "
                             "refused). 0 = off: the existing fit, byte-identical")
    parser.add_argument("--g2_fv_struct", type=int, choices=[0, 1], default=0,
                        help="--g2_fv: 1 = gate-fixed rows (fv_train False) are untouchable by structure changes "
                             "too: densify never selects them (never cloned, never split away) and prune never "
                             "removes them - the same invariant the locked rows have. Needs an FV gate "
                             "(--fv_gate_tau > 0): without one it is refused loudly, never silently inert. "
                             "0 = off (default, byte-identical)")
    parser.add_argument("--g2_prune_newborn_only", type=int, choices=[0, 1], default=0,
                        help="--g2_fv: 1 = no row that existed at fit start (born_it < 0) is ever pruned; only rows "
                             "born during this fit (seeds, densify children) may be pruned. Composable with "
                             "--g2_fv_struct. 0 = off (default, byte-identical)")
    parser.add_argument("--g2_split_newborn_only", type=int, choices=[0, 1], default=0,
                        help="--g2_fv: 1 = densify SPLIT candidates are limited to rows born during this fit "
                             "(born_it >= 0: seeds, densify children) - a split never deletes a row that existed at "
                             "fit start. CLONES of original rows stay allowed (a clone never deletes its parent, and "
                             "the edit needs the capacity). Composable with --g2_fv_struct / "
                             "--g2_prune_newborn_only. 0 = off (default, byte-identical)")
    # ---- G3 multi-key loop (K1): all defaults off; with them the module is byte-identical (GLOSSARY.md section 9)
    parser.add_argument("--k_new", default="",
                        help="G3: image_name of the TRAIN camera that becomes the second Qwen key K1 (exact match, "
                             "suffix fallback, ambiguity refused); a warp-eval held-out camera (ctx.held) is refused. "
                             "'' = G3 off (default)")
    parser.add_argument("--k_new_ref", default="",
                        help="G3: reference image for K1's Qwen edit; '' = K0's edited key, "
                             "<s2_run>/key/keyframe_aligned.png (default)")
    parser.add_argument("--start_state", default="",
                        help="G3: state.pt the iteration starts from; '' = <g2_run>/fan_fit/state.pt")
    parser.add_argument("--g2_run", default="",
                        help="G3: the finished G2 fan run dir the iteration builds on (read only; required by every "
                             "k1 step). Its targets/<arc>/ are E0, its fan_fit/state.pt the default start state")
    parser.add_argument("--k_it", type=int, default=1,
                        help="G3: iteration number N; without --run the k1 steps write to "
                             "output/editing/fv/mip360_kitchen/g3_loop/it<N> (selects the dir, not behaviour)")
    parser.add_argument("--k_new_arcs", default=K1_DEFAULT_ARCS,
                        help="G3: ARC_PARAMS arcs swung around K1, names prefixed K1 (K1H+/K1H-/K1U); only the "
                             "default is accepted for now (DONE['vace_k1'] is static)")
    parser.add_argument("--k1_paste_a_range", default="0.8,1.25",
                        help="G3 k1_edit: 'lo,hi' clamp range of the per-channel colour gain a in the paste-back "
                             "ring colour match (vm.paste_back a_range); after the clamp the offset is refit with "
                             "a fixed (b = ring_mean(keep) - a * ring_mean(qwen)), and a too-small ring falls back "
                             "to offset-only (a=1, b = ring mean difference) as before. Guards against regression "
                             "dilution on a near-uniform (e.g. near-white snow) ring shrinking a and washing out "
                             "the composite. Only the k1 paste reads it; every other paste_back caller keeps the "
                             "helper default (1/3, 3)")
    # ---- edit lobe (night analyst reply 19, items 1-2; beags/edit_lobe.py). NO step reads these yet (--k_source,
    # items 3+, will): they only shape the k1_lobe build/cache helper, so no step record carries them and every
    # existing record stays as it is (LOBE_FLAGS keeps fan_fit's catch-all from absorbing them).
    parser.add_argument("--lobe_margin_deg", type=float, default=15.0,
                        help="edit lobe: soft falloff band past the cone half-angle theta_i, in degrees (the "
                             "directional confidence c_i(d) ramps from 1 at theta_i to 0 at theta_i + margin)")
    parser.add_argument("--lobe_q", type=float, default=0.9,
                        help="edit lobe: theta_i = this W-weighted percentile of the angles between the edit-mass "
                             "directions d_iv and the mean direction mu_i")
    parser.add_argument("--lobe_rho_min", type=float, default=0.5,
                        help="edit lobe: rows whose resultant length rho_i (|sum W d| / sum W) is below this get "
                             "confidence 0 everywhere (their evidence directions cancel; the share of such rows is "
                             "reported as the trigger for a future SH confidence field)")
    parser.add_argument("--ev_hi", type=float, default=0.7,
                        help="evidence maps: s(p) >= this = K (confidently edited) in the directional k_source "
                             "classifications (items 3+; registered with the lobe so the set ships together)")
    parser.add_argument("--ev_lo", type=float, default=0.3,
                        help="evidence maps: s(p) < this = G (no confident edit evidence); between ev_lo and "
                             "ev_hi = B")
    parser.add_argument("--ev_delta_rgb", type=float, default=0.10,
                        help="edit lobe row classes: a gate-trainable original row is E (edited) when its base "
                             "colour moved vs G0 by at least this (C0 x max channel |d f_dc|, SH0 RGB units)")
    parser.add_argument("--ev_delta_alpha", type=float, default=0.20,
                        help="edit lobe row classes: ... or its activated opacity moved vs G0 by at least this")
    # ---- items 3-8 (night analyst reply 19): the k_source hook, the E1 band, E3 repaint, k1_compose, T5.
    # ALL defaults off: with them, every step is byte-identical to before the flags.
    # --k_source is the EXISTING S2 flag (s2.add_args, default warp): item 3 extends its choices with pole_a /
    # pole_b / hybrid, the directional class hook of k1_keep / render_arc (K1 only; vse_s3.directional_k spells the
    # modes out; warp = today, byte-identical; the demoted / filled ledger is recorded per frame).
    parser.add_argument("--ev_s_band", type=float, default=0.15,
                        help="--k_source: pole_b asks s >= ev_hi + this; hybrid demotes warp-K pixels whose "
                             "s < ev_hi - this (reply 23 item 4: the lobe already encodes direction, no "
                             "source-angle term in either)")
    parser.add_argument("--ev_demote_src_deg", type=float, default=60.0,
                        help="the grazing-source bar in degrees (angle at the pixel's surface point between the "
                             "direction to the warp source camera and to the target camera). Reply 23 item 4 "
                             "removed it from pole_b and from the hybrid's demotion; it only labels the "
                             "grazing-source signature in k1_compose's brown-line attribution (item 6)")
    parser.add_argument("--ev_b_as_g", type=int, default=0,
                        help="reply 31 alignment 2 (directional --k_source only; 0 = off, byte-identical): fit "
                             "weights count B pixels as G - under a directional keep rule B is the demoted, "
                             "GENERATED region, not a blend ring; without this the fit never learns the generated "
                             "content there and replay/warp supervision rebuilds the demoted smears in 3D. The E1 "
                             "band keeps --w_band")
    parser.add_argument("--ev_erode_cells", type=int, default=2,
                        help="--k_source pole_b: erode the K cell mask by this many 8x8 cells")
    parser.add_argument("--ev_min_island", type=int, default=64,
                        help="--k_source pole_b / hybrid: K-cell islands smaller than this many cells are dropped")
    parser.add_argument("--ev_cell_keep", type=float, default=0.75,
                        help="--k_source hybrid: a cell is solid (its fill pixels stay K) when its K occupancy is "
                             "at least this")
    parser.add_argument("--ev_fill_cells", type=int, default=16,
                        help="--k_source hybrid: holes in the K cell mask up to this many cells are filled when "
                             "evidence-gated (the hole cells' mean s >= ev_hi)")
    parser.add_argument("--ev_trust_new_key_deg", type=float, default=0.0,
                        help="reply 27 (the C6k / K1-arc trust rule; 0 = off, byte-identical): in ARC-FRAME class "
                             "decisions a warp-valid pixel whose WINNING warp source is the CURRENT KEY (K1) at "
                             "source angle <= this many degrees is K regardless of s - the edit lobe is built on "
                             "E0 supervision only, so K1's own reprojection scores low s and pole_b wrongly "
                             "demotes the very pixels that ARE the edit from that direction. E0-sourced pixels "
                             "(K0 + fan targets) keep the pole gating, so grazing K0 warps stay demoted and the "
                             "brown line cannot return. The KEY-frame mask never changes (K1 is not a warp "
                             "source for its own view)")
    parser.add_argument("--k1_band_px", type=int, default=0,
                        help="E1 (item 4) soft band in px (0 = off, byte-identical; the study arms use 8 / 16): "
                             "hard K = erode(K, band); band pixels take the generator output after the clamped ring "
                             "match (--k1_paste_a_range), linearly ramped from the K interior (0 at the hard-K "
                             "boundary to 1 at the band's outer edge); in the fit the band is a subset of B at "
                             "weight --w_band. Applies in BOTH the Qwen key paste (k1_edit) and the VACE arc "
                             "paste-back (k1_fit's build_arc_targets); the keep rule's bit-identical check then "
                             "covers the hard K only")
    parser.add_argument("--w_band", type=float, default=0.0,
                        help="--k1_band_px: the band pixels' fit weight (W map; 0 = the band trains nothing, the "
                             "default while the band is on)")
    parser.add_argument("--k1_repaint", type=float, default=0.0,
                        help="E3 (item 5): strength of a low-strength Qwen pass over the WHOLE composite (0 = off, "
                             "byte-identical; the study uses 0.25). k1_edit writes qwen/k1_repaint_request.json "
                             "(the request carries 'strength' + the pre-image sha256; the qwen handler refuses a "
                             "strength the pipeline cannot honour instead of silently editing at full strength) "
                             "and stops; the rerun after the qwen node re-hardens the K interior with the "
                             "bit-identical check")
    parser.add_argument("--k1_variants", default="",
                        help="item 6, the k1_compose step ('' = off): comma list of composite variants to build "
                             "from the existing qwen/k1/edit.png into k1/variants/<name>/, scored by "
                             "beags/composite_metrics.py. Arm codes (GLOSSARY 9): C1 = the baseline paste, C1s2 = "
                             "the same from a second Qwen seed (its own edit png, requested via the qwen path when "
                             "missing), C2 / C2b = C1 + the E1 band at 8 / 16 px, C3 = C1 + the E3 repaint "
                             "re-hardened, C4 / C5 / C6 = the composite under --k_source pole_a / hybrid / pole_b, "
                             "C6r = pole_b at the CALIBRATED thresholds + the 16 px band (reply 24; pass "
                             "--ev_hi 0.35 --ev_lo 0.10), C6k = C6r + the reply-27 arc trust rule "
                             "(--ev_trust_new_key_deg: K1-sourced arc pixels trusted as K; the key composite is "
                             "identical to C6r's), a -t suffix (C2b-t, C6r-t) = + the class-wise Lab "
                             "transfer (cmet.class_lab_transfer)")
    parser.add_argument("--k1_compose_qwen", default="",
                        help="reply 27 feature 2 ('' = off; must be set together with --k1_compose_tag): "
                             "k1_compose reads the Qwen edit from this png instead of qwen/k1/edit.png (same "
                             "check_live_image guard and align_key alignment) - the lever-1 Q-probe scores "
                             "alternative Qwen outputs (Q1 role prompt, Q2 cropped reference) through the real "
                             "compose machinery")
    parser.add_argument("--k1_compose_tag", default="",
                        help="reply 27 feature 2 ('' = off; must be set together with --k1_compose_qwen): ALL "
                             "k1_compose outputs go under k1/variants_<TAG>/ instead of k1/variants/ "
                             "(composites, metrics.json, pending.json, grids, calibration.json, brownline.jpg); "
                             "the done-file and the args record follow (args/k1_compose_<TAG>.json), so the "
                             "default run's finished outputs are never touched; C1s2 / C3 are refused in tag "
                             "mode (their pending/qwen-request machinery is keyed to the default paths)")
    parser.add_argument("--k1_class_transfer", default="", choices=("", "lab"),
                        help="reply 24 (the it1b pipeline switch; the -t compose variants use it regardless): "
                             "class-wise Lab colour transfer on the key composite's generated + band pixels - "
                             "bulldozer-class pixels (yellow in the UNEDITED K1 photo, minus composite snow) "
                             "matched in Lab mean/covariance to K0's edited key. Fixes generator style drift "
                             "(pale object); snow-class pixels untouched, hard K never in the region")
    parser.add_argument("--k1_drop_worst_q", type=float, default=0.0,
                        help="T5 (item 8), k1_eval: REPORT AND FLAG the worst q-share of the targets by residual "
                             "(lowest PSNR now on their scored pixels) in metrics_k1.json 'drop_worst' - nothing "
                             "is refit and no weight changes; 0 = off (the study uses 0.1)")
    # ---- reply 23 (corrections after Job A), k1_compose display / report knobs
    parser.add_argument("--e2_cams", default="0922,0849",
                        help="k1_compose's E2 mask grid (reply 23 item 5): comma list of image-name substrings of "
                             "the comparison cameras shown next to K1; names not found fall back to the two "
                             "out-of-hull held cameras")
    parser.add_argument("--zoom_obj", default="0.28,0.22,0.75,0.75",
                        help="k1_compose (reply 23 item 8): the object (bulldozer) zoom crop of grid_variants.jpg, "
                             "relative x0,y0,x1,y1 (aspect-matched to the frame)")
    parser.add_argument("--zoom_table", default="0.18,0.20,0.62,0.45",
                        help="k1_compose (reply 23 items 6 + 8): the upper-table-seam zoom crop (grid_variants.jpg "
                             "zoom row + the brown-line attribution crop), relative x0,y0,x1,y1")


FP_IGNORE = s2.FP_IGNORE | {"stop_at", "s1_iters", "s1b_iters", "steps", "out", "deadline_min", "record_views",
                            "record_every", "k_it"}      # k_it selects the run dir, it is not behaviour
FP_OWN = {
    "fan_render": s2.FP_PREP | s2.FP_ARC_RENDER | {"s2_run", "k_colour", "cov_depth", "seen_colour", "fan_sources",
                                                    "fan_seq"},
    "fan_fit": s2.FP_ARC_FIT | {"fan_iters", "fan_time_s", "extent_veto_sigma", "extent_veto_views",
                                "extent_veto_final", "x1_teacher", "x1_key_mass", "x1_seen_tol", "hold_arc",
                                "warp_targets", "warp_stride", "w_warp", "p_warp", "warp_min_cov", "warp_seen",
                                "warp_uncovered", "w_unc", "unc_margin", "unc_exclude_s"},
    "fan_eval": s2.FP_EVAL | {"pass_replay_drop", "pass_lfs", "pass_probe_alpha", "lfs_prior_cams", "pass_lfs_teacher",
                              "x1_seen_tol", "warp_eval"},
    "diag": {"diag_arms"},
    "chain_render": {"chain_k_min", "chain_max_sources", "z_tol_rel", "cov_depth", "seen_colour"},
    "chain_fit": {"chain_iters", "chain_time_s", "chain_p_cur", "chain_p_replay", "replay_k_drop"},
    "chain_eval": s2.FP_EVAL | {"pass_replay_drop", "pass_lfs", "pass_probe_alpha", "lfs_prior_cams", "pass_lfs_teacher",
                                "x1_seen_tol", "warp_eval"},
}
# --warp_targets (fan_fit owns them; the chain fit reads the same ones, and depends on fan_fit through DEPS). Off: none
# of them is recorded (the records of a default run stay as they were); on: all are, and LEGACY_FLAGS fills
# warp_targets '' into a record made before them, so turning it on is a change
WARP_FLAGS = ("warp_targets", "warp_stride", "w_warp", "p_warp", "warp_min_cov", "warp_seen")
# --warp_uncovered (a warp-target sub-flag, fan_fit's): recorded only while --warp_targets is on; its own sub-flags
# only while it is on too (off they change nothing). LEGACY_FLAGS fills warp_uncovered '' into a warp-target record
# made before it (r2_w1s2: not stale under the default; --warp_uncovered orig over it is a change)
UNC_FLAGS = ("warp_uncovered", "w_unc", "unc_margin", "unc_exclude_s")
UNC_SUBFLAGS = UNC_FLAGS[1:]
# X1 sub-flags: recorded only while X1 is on (extent_veto_sigma > 0, always recorded, is the switch)
X1_SUBFLAGS = ("extent_veto_views", "extent_veto_final", "x1_teacher", "x1_key_mass", "x1_seen_tol")
# --fan_start orig's own budget: recorded only with --fan_start orig
ORIG_SUBFLAGS = ("fan_iters_orig", "fan_time_s_orig")
# G3: the genuinely NEW flags (k1 steps' own; named here so fan_fit's "owns every unnamed flag" rule never folds
# them into fan_fit's record, and existing fan / chain records never go stale), and the k1 steps' records. A k1
# step also records the shared flags it reads (fan_fit keeps owning them for its own record, through the named-set
# computation in step_args, which leaves the k1 steps out).
K1_NEW_FLAGS = ("k_new", "k_new_ref", "start_state", "g2_run", "k_new_arcs", "k1_paste_a_range")
# Edit-lobe flags (reply 19 items 1-2): the lobe.pt cache they shape guards itself (k1_lobe: start-state sha +
# build flags saved inside, a mismatch rebuilds), and no step consumes the maps yet, so NO step records them -
# they are only named here so fan_fit's "owns every unnamed flag" rule never folds them into fan_fit's record.
# Items 3+ (--k_source) move them into the owning k1 steps' FP_OWN when the maps start steering outputs.
LOBE_BUILD_FLAGS = ("lobe_margin_deg", "lobe_q", "lobe_rho_min", "ev_delta_rgb", "ev_delta_alpha")
LOBE_FLAGS = LOBE_BUILD_FLAGS + ("ev_hi", "ev_lo")
# --k_source (item 3): the switch is always recorded by the steps that read it (k1_keep / k1_render / k1_compose;
# LEGACY_FLAGS fills 'warp' into records made before it, so turning a directional mode on is a change); the
# sub-flags, and the lobe flags the maps are built with, only while a directional mode is on (off they change
# nothing). This is the "items 3+ move the lobe flags into the owning k1 steps" promised in the lobe build.
KSRC_FLAGS = ("k_source", "ev_s_band", "ev_demote_src_deg", "ev_erode_cells", "ev_min_island", "ev_cell_keep",
              "ev_fill_cells", "ev_trust_new_key_deg")   # reply 27: appended AFTER index 0 (sub-flag strip rule)
KSRC_SUBFLAGS = KSRC_FLAGS[1:]
# E1 band (item 4): k1_band_px is the switch (k1_fit records it always, k1_edit only while on to keep its record
# minimal; LEGACY_FLAGS covers both directions), w_band a sub-flag recorded only while the band is on.
BAND_FLAGS = ("k1_band_px", "w_band")
# E3 / k1_compose / T5 switches (items 5, 6, 8), each recorded only while on (LEGACY_FLAGS makes on <-> off a change)
# + the reply-27 Q-probe pair (k1_compose only; named here so fan_fit's catch-all never sweeps them in)
COMPOSE_FLAGS = ("k1_variants", "k1_repaint", "k1_drop_worst_q", "k1_compose_qwen", "k1_compose_tag")
# Reply 23 display / report knobs of k1_compose (E2 cameras, zoom crops): owned by k1_compose alone; named in
# fan_fit's union so the catch-all never sweeps them into existing fan records
COMPOSE_VIEW_FLAGS = ("e2_cams", "zoom_obj", "zoom_table")
# V3 seqK (--fan_sources seq, docs/vse/vse_v2_plan.md section 5): fan_render records the switch and --fan_seq only
# with seq (a default record stays exactly as before; LEGACY_FLAGS fills k0 / U into a record without them), plus,
# only with seq, the fan_fit flags that shape H+'s targets as U's warp sources (rgb by paste-back, W > 0, D_hat /
# D_mask, the accepted frames): with seq a change of one of them must rerun from fan_render (U's K changes), not
# from fan_fit alone. fan_fit keeps owning them for its own record (they are added in step_args, not in FP_OWN).
# dhat_u / dhat_u_tol: U = the D_hat reprojection consistency, which enters W on G pixels (gen_weight_map; fp16 W
# rounds exp(-r) below ~6e-8 to 0), so they move W > 0 = target_source's valid pixels, and the stored U the fit reads
FAN_SEQ_FLAGS = ("fan_sources", "fan_seq")
SEQ_SOURCE_FLAGS = ("feather_px", "accept_k_share", "w_b", "w_k", "w_seen", "sigma_k", "cg_min_px", "moge_align",
                    "key_detrend", "depth_bands", "sigma_near_mult", "dhat_u", "dhat_u_tol")
# ... and the multi-source warp's own knobs (chain_render's; with K0 alone they change nothing, with seq they pick
# which of the 17 sources wins per pixel: --chain_max_sources caps the H+ sources by camera distance, --z_tol_rel
# decides where priority instead of the z-buffer chooses)
SEQ_WARP_FLAGS = ("chain_max_sources", "z_tol_rel")
FAN_SEQ_IMPLEMENTED = ("U",)   # --fan_seq values with nodes behind them; 'U,H-' needs fan_render2 etc. (TODO)
# Flags never reverse-filled from an old record into args (sub-flags: while their switch is off they mean nothing,
# and the switch itself already makes the step stale)
NO_REVERSE_FILL = X1_SUBFLAGS + UNC_FLAGS + KSRC_SUBFLAGS + LOBE_FLAGS + ("w_band", "fan_seq")
K1_FV_FLAGS = ("g2_fv", "fv_gate_tau", "fv_gate_signal", "fv_step_scale", "fv_lr_warmup", "g2_fv_struct",
               "g2_prune_newborn_only", "g2_split_newborn_only", "trust_xyz_voxels", "trust_scale_ratio",
               "trust_opa_delta", "trust_scale_shrink")
# Shared flags the k1 steps read while running in the it-dir, where NO fan step exists to record them (in a fan dir
# fan_render / fan_fit own them): the warp / class machinery behind k1_keep's composite and the K1-arc targets, and
# the kd1 / S1 build (k1_depth / k1_support). fan_fit keeps owning them for its own record (step_args leaves the k1
# steps out of the named set), so existing fan / chain records never change.
K1_WARP_SHARED = ("warp_tol", "warp_edge_rel", "warp_stretch_px", "ring_px", "hole_px", "k_alpha")
K1_DEPTH_SHARED = ("sigma_k", "cg_min_px", "moge_align", "key_detrend", "s_voxel_cm", "s_dilate", "s_max_cells")
FP_OWN.update({
    # k_new_ref: baked into the Qwen request THIS step writes (the done-file), so a changed reference reruns
    # k1_keep and, through DEPS, qwen_k1 - never k1_edit alone (which would silently re-align the OLD edit)
    "k1_keep": s2.FP_PREP | set(K1_WARP_SHARED) | set(KSRC_FLAGS) | set(LOBE_FLAGS) |
    {"k_new", "k_new_ref", "g2_run", "start_state", "s2_run", "k_colour", "cov_depth", "seen_colour",
     "chain_max_sources", "z_tol_rel"},
    # align + paste-back only (+ the E1 band / E3 repaint switches while they are on; step_args strips them off)
    "k1_edit": {"k_new", "ring_px", "feather_px", "k1_paste_a_range", "k1_band_px", "w_band", "k1_repaint",
                "k1_class_transfer"},
    "k1_render": s2.FP_PREP | s2.FP_ARC_RENDER | set(K1_DEPTH_SHARED) | set(KSRC_FLAGS) | set(LOBE_FLAGS) |
    {"k_new", "g2_run", "start_state", "s2_run", "k_new_arcs", "k_colour", "cov_depth", "seen_colour",
     "chain_max_sources", "z_tol_rel"},
    "k1_fit": s2.FP_ARC_FIT | set(K1_DEPTH_SHARED) | set(BAND_FLAGS) |
    {"k_new", "g2_run", "start_state", "s2_run", "fan_iters", "fan_time_s", "chain_p_cur",
     "chain_p_replay", "replay_k_drop", "extent_veto_sigma", "k1_paste_a_range", "ev_b_as_g"}
    | set(X1_SUBFLAGS) | set(WARP_FLAGS) | set(UNC_FLAGS) | set(K1_FV_FLAGS),
    "k1_eval": s2.FP_EVAL | set(K1_DEPTH_SHARED) |
    {"pass_replay_drop", "pass_lfs", "pass_probe_alpha", "lfs_prior_cams",
     "pass_lfs_teacher", "x1_seen_tol", "warp_eval", "k_new", "g2_run", "start_state", "s2_run",
     "k1_drop_worst_q"},
    # item 6: k1_compose's own record (the step only runs when --k1_variants is set, so a record always exists for
    # its outputs; the directional sub-flags / lobe flags are stripped while no directional mode or variant is on)
    "k1_compose": set(K1_WARP_SHARED) | set(KSRC_FLAGS) | set(LOBE_FLAGS) | set(COMPOSE_VIEW_FLAGS) |
    {"k_new", "g2_run", "start_state", "s2_run", "k_colour", "cov_depth", "seen_colour", "chain_max_sources",
     "z_tol_rel", "k1_variants", "k1_paste_a_range", "ring_px", "feather_px", "k1_band_px", "w_band", "k1_repaint",
     "k1_compose_qwen", "k1_compose_tag"},   # reply 27 feature 2 (stripped while the tag is off)
})


def step_args(args, c):
    """{flag: value} of the flags step c owns; fan_fit also owns every flag no set names (loss weights etc.: a change
    reruns the fan fit and, through DEPS, everything after it). The k1 steps (G3) never widen that named set beyond
    the genuinely new flags, so fan_fit's record keeps the shared flags (fv / g2 / chain draws) it owned before."""
    allv = {k: s2._jsonable(v) for k, v in vars(args).items() if k not in FP_IGNORE and not k.startswith("_")}
    if c == "refit_all_fit":                  # V6: the fan recipe over a grown E = fan_fit's record + its own flags
        return {**step_args(args, "fan_fit"), **{k: allv.get(k) for k in REFIT_NEW_FLAGS}}
    own = set(FP_OWN[c])
    if c == "fan_fit":
        # k1_compose is excluded from the union exactly like the K1_STEPS: its FP_OWN also names shared flags
        # (warp tolerances etc.) that fan_fit must keep owning for its own record
        named = set().union(*(v for k, v in FP_OWN.items() if k not in K1_STEPS and k != "k1_compose")) \
            | set(K1_NEW_FLAGS) | set(LOBE_FLAGS) | set(KSRC_FLAGS) | set(BAND_FLAGS) | set(COMPOSE_FLAGS) \
            | set(COMPOSE_VIEW_FLAGS) | {"ev_b_as_g"}   # reply 31's k1_fit flag: never in fan_fit's catch-all
        own |= set(allv) - named
        if getattr(args, "fan_start", "key") != "orig":  # key start: the orig-start budget changes nothing
            own -= set(ORIG_SUBFLAGS)
    if c in ("fan_fit", "k1_fit"):
        if not (args.extent_veto_sigma > 0):   # X1 off: its sub-flags change nothing (not recorded, not compared)
            own -= set(X1_SUBFLAGS)
        if not getattr(args, "warp_targets", ""):   # warp targets off: none of their flags is recorded
            own -= set(WARP_FLAGS) | set(UNC_FLAGS)
        elif not getattr(args, "warp_uncovered", ""):   # uncovered pixels untrained: w_unc etc. change nothing
            own -= set(UNC_SUBFLAGS)
    if c == "fan_render":                     # V3 seqK: recorded only with seq (+ the H+ source-shaping flags)
        if getattr(args, "fan_sources", "k0") == "seq":
            own |= set(SEQ_SOURCE_FLAGS) | set(SEQ_WARP_FLAGS)
        else:
            own -= set(FAN_SEQ_FLAGS)
    weval = bool(getattr(args, "warp_eval", 0) or getattr(args, "warp_targets", ""))
    if c == "chain_render" and not chain_v6_on(args):   # V6 flags at their defaults: the legacy record exactly
        own -= set(CHAIN_V6_FLAGS)
    if c in ("fan_eval", "chain_eval", "k1_eval", "refit_all_eval") and not weval:
        own.discard("warp_eval")              # off: not recorded (a default record stays as before)
    # ---- items 3-8: directional / band / repaint / T5 flags only while their switch is on (off = byte-identical,
    # the records of a default run stay exactly as they were; LEGACY_FLAGS makes every on <-> off switch a change)
    if c in ("k1_keep", "k1_render", "k1_compose"):
        dir_on = getattr(args, "k_source", "warp") in DIR_K_SOURCES or \
            (c == "k1_compose" and set(C_DIR_MODE) & {vbase(v) for v in parse_variants(
                getattr(args, "k1_variants", ""), allow_empty=True)})
        if not dir_on:
            own -= set(KSRC_SUBFLAGS) | set(LOBE_FLAGS)
    if c == "k1_keep":
        # reply 27: the key-frame mask never sees the trust rule (K1 is not a warp source for its own view), so a
        # --ev_trust_new_key_deg change must not invalidate k1_keep (and through DEPS rerun the Qwen edit)
        own.discard("ev_trust_new_key_deg")
    if c == "k1_compose" and not getattr(args, "k1_compose_tag", ""):
        own -= {"k1_compose_qwen", "k1_compose_tag"}   # off: not recorded (default records stay byte-identical)
    if c == "k1_edit" and not getattr(args, "k1_class_transfer", ""):
        own.discard("k1_class_transfer")      # off: not recorded (older records stay byte-identical)
    if c == "k1_fit" and not int(getattr(args, "ev_b_as_g", 0) or 0):
        own.discard("ev_b_as_g")              # off: not recorded (reply 31; older records stay byte-identical)
    band_on = int(getattr(args, "k1_band_px", 0) or 0) > 0
    if c in ("k1_edit", "k1_fit", "k1_compose") and not band_on:
        own.discard("w_band")
        if c == "k1_edit":
            own.discard("k1_band_px")
        if c == "k1_fit":
            own -= {"k1_band_px", "k1_paste_a_range"}   # the fit reads the paste range only through the band
    if c == "k1_edit" and not (getattr(args, "k1_repaint", 0.0) or 0.0) > 0:
        own.discard("k1_repaint")
    if c == "k1_compose" and not (getattr(args, "k1_repaint", 0.0) or 0.0) > 0 and \
            "C3" not in parse_variants(getattr(args, "k1_variants", ""), allow_empty=True):
        own.discard("k1_repaint")              # compose reads the repaint strength only through C3
    if c == "k1_eval" and not (getattr(args, "k1_drop_worst_q", 0.0) or 0.0) > 0:
        own.discard("k1_drop_worst_q")
    rec = {k: allv.get(k) for k in sorted(own)}
    if "warp_eval" in rec:                    # its effective value: --warp_targets runs the block whatever it says
        rec["warp_eval"] = 1
    return rec


def record_name(args, c):
    """args/<record>.json name of step c: k1_compose under --k1_compose_tag keeps a per-tag record
    (k1_compose_<TAG>.json) - a tag run overwriting the default record would make the NEXT default launch see a
    flag diff and DELETE the finished default k1/variants outputs (reply 27 feature 2)."""
    arc = getattr(args, "chain_arc", "C1") or "C1"   # V6: a non-C1 chain window keeps per-arc records
    if c in CHAIN_STEPS and arc != "C1":
        return f"{c}_{arc}"
    tag = getattr(args, "k1_compose_tag", "") or ""
    return f"{c}_{tag}" if c == "k1_compose" and tag else c


def write_step_args(run, args, c):
    os.makedirs(run("args"), exist_ok=True)
    with open(run("args", f"{record_name(args, c)}.json"), "w") as f:
        json.dump(step_args(args, c), f, indent=1, sort_keys=True)


# Flags added with a default that CHANGES the step's behaviour: {step: {flag: the value a record without it means}}.
# stale_step fills them into older records, so the new default counts as a change (X1: a fan_fit made before the
# extent veto is stale under the X1 default, and the chain job stops instead of fitting X1 on top of it). hold_arc:
# its default '' is today's fit, so it is filled in only so that --hold_arc U on a record made before the flag (= all
# arcs fitted) counts as a change instead of being skipped as "flag added since". cov_depth / seen_colour (the target
# semantics, owned by BOTH render steps: the targets of every arc follow them, so a change reruns from fan_render):
# their defaults are today's targets, filled in for the same reason as hold_arc. warp_targets / warp_eval: the same
# (off = the outputs before them; their records exist only when on). warp_uncovered: the same, inside a warp-target
# record (a record made with --warp_targets train before the flag, e.g. r2_w1s2, = '').
TARGET_FLAGS = {"cov_depth": "fitted", "seen_colour": "anchor"}
# k1_paste_a_range: before the flag the k1 paste used the helper default (1/3, 3); its new default (0.8, 1.25)
# changes the composite, so a k1_edit record without the flag is stale under the default and the step reruns.
K1_PASTE_A_RANGE_LEGACY = f"{1 / 3},{3.0}"
# fan_sources / fan_seq (V3 seqK): a fan_render record without them means K0-only arcs (k0), so --fan_sources seq over
# it is a change from fan_render on, and k0 over a seq record is one too (fan_sources is reverse-filled, fan_seq not)
LEGACY_FLAGS = {"fan_render": {**TARGET_FLAGS, "fan_sources": "k0", "fan_seq": "U"},
                "chain_render": dict(TARGET_FLAGS),
                "k1_edit": {"k1_paste_a_range": K1_PASTE_A_RANGE_LEGACY, "k1_band_px": 0, "k1_repaint": 0.0},
                "fan_fit": {"extent_veto_sigma": 0.0, "x1_teacher": "d0", "hold_arc": "", "warp_targets": "",
                            "warp_uncovered": "", "fan_start": "key", **s2.GROWTH_DEFAULTS},
                "fan_eval": {"pass_lfs_teacher": "d0", "warp_eval": 0},
                "chain_eval": {"pass_lfs_teacher": "d0", "warp_eval": 0},
                # items 3-8: a record made before the flags means the off default; turning any switch on (or off
                # again) is a change, so the step reruns instead of silently reusing the other mode's outputs
                # ev_trust_new_key_deg (reply 27): a directional k1_render record from before the flag means the
                # rule off, so turning the trust bar on reruns k1_render (the VACE masks change) instead of
                # silently reusing the old arcs
                "k1_keep": {"k_source": "warp"},
                "k1_render": {"k_source": "warp", "ev_trust_new_key_deg": 0.0},
                "k1_fit": {"k1_band_px": 0}, "k1_eval": {"k1_drop_worst_q": 0.0},
                # p2 daylight fix (reply 55 list): p2_p_polish / p2_k0_hold were added between P2 rounds with
                # behaviour-changing defaults (own polish group at 0.25; K0 hold group at 0.05), so a p2_fit
                # record from before them (rounds 1-2 assembly: no polish group, no K0 hold) must count as a
                # change instead of resuming on stale outputs (round 3 needed a manual FROM=p2_fit)
                "p2_fit": {"p2_p_polish": 0.0, "p2_k0_hold": 0.0}}


def stale_step(run, args, steps=None):
    """First done step whose recorded flags differ from args -> (step, {flag: [old, new]}), else (None, {}). Only flags
    present in BOTH records are compared: a flag added to (or removed from) the code after the outputs were made says
    nothing about them (its default is meant to keep the old behaviour; a code change that does not is rerun on
    purpose with FROM=<step>), so adding a flag to a shared parser never discards finished GPU work. Exception:
    LEGACY_FLAGS (new defaults that change the step) are filled into records that lack them, on BOTH sides: into
    the old record when args has the flag (a record made before it), and into args when the old record has it but
    args does not (a switch that is not recorded while off: --warp_targets '' over a fan_fit made with 'train', or
    --warp_eval 0 over an eval made with 1, is a change, so the fan job reruns and the chain job stops). X1's
    sub-flags are not filled into args: while X1 is off they mean nothing, and the switch extent_veto_sigma (always
    recorded) already makes the step stale; nor is warp_uncovered (UNC_FLAGS): args lack it only while
    --warp_targets is off, and the switch warp_targets then already differs. steps (V6, stale_scope): the steps this
    job compares (None = every step)."""
    for c in (STEPS if steps is None else steps):
        if c == "k1_compose" and not parse_variants(getattr(args, "k1_variants", ""), allow_empty=True):
            # k1_compose only runs explicitly (--k1_variants, outside the invalidation graph): a later run WITHOUT
            # the flag says nothing about its outputs and must not discard its metrics.json / pending.json
            continue
        if not is_done(run, c):
            continue
        p = run("args", f"{record_name(args, c)}.json")   # reply 27: a tag run compares its OWN record
        if not os.path.exists(p):
            return c, {"<no args record>": [None, "rerun"]}
        old, now = json.load(open(p)), step_args(args, c)
        leg = LEGACY_FLAGS.get(c, {})
        old, now = ({**{k: v for k, v in leg.items() if k in now}, **old},
                    {**{k: v for k, v in leg.items() if k in old and k not in NO_REVERSE_FILL}, **now})
        diff = {k: [old[k], now[k]] for k in sorted(set(old) & set(now)) if old[k] != now[k]}
        if diff:
            return c, diff
    return None, {}


FAN_NODES = ("fan_render", "fan_fit", "fan_eval")


def invalidate_stale(run, args, keep=(), steps=None):
    """Delete the outputs of the first stale step and its dependents. keep: steps whose outputs must not be deleted
    here (the chain job keeps the fan outputs): a stale step among them stops the job with the diff instead. steps:
    as stale_step (V6 stale_scope)."""
    c, diff = stale_step(run, args, steps)
    if c is not None and c in keep:
        raise SystemExit(f"[vse_s3] flags of {c} differ from its recorded ones: {json.dumps(diff)}; this job does not "
                         f"discard them (rerun STAGE=fan with FROM={c}, or pass the recorded values)")
    if c is not None:
        log(f"flags of {c} changed since its outputs were made: {json.dumps(diff)}; rerunning from {c}")
        remove_done(run, c)
        invalidate_after(run, c)
    return c, diff


# ---------------------------------------------------------------- pure helpers (tested on CPU)
def chain_start(candidates, k_share_of, k_min=0.6):
    """Plan 1b: the chained arc starts at the LAST accepted frame whose chained first latent group has K share >=
    k_min. candidates: accepted frame indices of the parent arc; k_share_of(k) -> mean K share of frames 1-4 of a
    chained arc starting at k. Tried from the last frame backwards (it stops at the first pass). Returns (start or
    None, {k: share} of the frames tried)."""
    tried = {}
    for k in sorted(candidates, reverse=True):
        tried[k] = float(k_share_of(k))
        if tried[k] >= k_min:
            return k, tried
    return None, tried


def psnr_from(se, n):
    return None if not n else 10 * math.log10(1.0 / max(se / n, 1e-12))


def replay_table(ref, now, bar=0.5):
    """Replay drop. ref / now: {target name: {"arc", "se_all", "n_all", "se_K", "n_K"[, "se_W", "n_W"]}} (squared-error
    sums over all channels of the target's pixels: right after the target's own fit / with the current model; W: the
    pixels the target trains, weight > 0). Per target and per arc (pooled PSNR: summed errors over the arc's targets):
    PSNR then, now, drop = then - now on the SCORED pixels (W > 0 when both records have them, else all pixels:
    weight-0 pixels are trained by nothing, their error would only dilute or fake a drop), plus the all-pixel and
    K-pixel drops. pass = every arc's pooled scored drop <= bar (targets missing in `now` are reported, not scored)."""
    per, groups = {}, {}
    for name, r in ref.items():
        if name not in now:
            continue
        c = now[name]
        use_w = "se_W" in r and "se_W" in c
        sk_ = ("se_W", "n_W") if use_w else ("se_all", "n_all")
        p0, p1 = psnr_from(r[sk_[0]], r[sk_[1]]), psnr_from(c[sk_[0]], c[sk_[1]])
        a0, a1 = psnr_from(r["se_all"], r["n_all"]), psnr_from(c["se_all"], c["n_all"])
        k0, k1 = psnr_from(r["se_K"], r["n_K"]), psnr_from(c["se_K"], c["n_K"])
        per[name] = {"arc": r["arc"], "own_fit": r.get("own_fit"), "scored_on": "W>0" if use_w else "all",
                     "psnr_ref": p0, "psnr_now": p1, "drop_db": None if p0 is None or p1 is None else p0 - p1,
                     "psnr_all_ref": a0, "psnr_all_now": a1,
                     "drop_all_db": None if a0 is None or a1 is None else a0 - a1, "psnr_K_ref": k0, "psnr_K_now": k1,
                     "drop_K_db": None if k0 is None or k1 is None else k0 - k1}
        gr = groups.setdefault(r["arc"], {"se0": 0.0, "n0": 0, "se1": 0.0, "n1": 0, "sa0": 0.0, "na0": 0, "sa1": 0.0,
                                          "na1": 0, "sk0": 0.0, "nk0": 0, "sk1": 0.0, "nk1": 0, "targets": 0,
                                          "drops": [], "own_fit": r.get("own_fit"), "scored_on": set()})
        gr["se0"] += r[sk_[0]]
        gr["n0"] += r[sk_[1]]
        gr["se1"] += c[sk_[0]]
        gr["n1"] += c[sk_[1]]
        gr["sa0"] += r["se_all"]
        gr["na0"] += r["n_all"]
        gr["sa1"] += c["se_all"]
        gr["na1"] += c["n_all"]
        gr["sk0"] += r["se_K"]
        gr["nk0"] += r["n_K"]
        gr["sk1"] += c["se_K"]
        gr["nk1"] += c["n_K"]
        gr["targets"] += 1
        gr["scored_on"].add(per[name]["scored_on"])
        if per[name]["drop_db"] is not None:
            gr["drops"].append(per[name]["drop_db"])
    out = {}
    for a, gr in groups.items():
        p0, p1 = psnr_from(gr["se0"], gr["n0"]), psnr_from(gr["se1"], gr["n1"])
        a0, a1 = psnr_from(gr["sa0"], gr["na0"]), psnr_from(gr["sa1"], gr["na1"])
        k0, k1 = psnr_from(gr["sk0"], gr["nk0"]), psnr_from(gr["sk1"], gr["nk1"])
        out[a] = {"targets": gr["targets"], "own_fit": gr["own_fit"], "scored_on": "+".join(sorted(gr["scored_on"])),
                  "psnr_ref": p0, "psnr_now": p1, "drop_db": p0 - p1, "psnr_all_ref": a0, "psnr_all_now": a1,
                  "drop_all_db": None if a0 is None or a1 is None else a0 - a1, "psnr_K_ref": k0, "psnr_K_now": k1,
                  "drop_K_db": None if k0 is None or k1 is None else k0 - k1,
                  "max_target_drop_db": max(gr["drops"]) if gr["drops"] else None}
    worst = max((g_["drop_db"] for g_ in out.values()), default=None)
    return {"per_target": per, "per_arc": out, "max_arc_drop_db": worst, "bar_db": bar,
            "missing": sorted(set(ref) - set(now)),
            "pass": bool(out) and all(g_["drop_db"] <= bar for g_ in out.values())}


def lfs_violations(D, D0, A0, s_mask=None, tau_add=vg.TAU_ADD, tau_rm_rel=vg.TAU_RM_REL, a0_min=vg.A0_MIN):
    """Pixel counts of the two L_fs hinges (vse_geom.fs_loss, outside S) on teacher-valid pixels (A0 > a0_min,
    D0 > 0, outside S): front = D < D0 - tau_add, behind = D > D0 + tau_rm_rel D0 (both on D > 0, where fs_loss acts),
    hole = D = 0 (no depth: fs_loss skips it, reported apart). Returns dict of ints."""
    D, D0, A0 = vg._sq(D).float(), vg._sq(D0).float().to(D), vg._sq(A0).float().to(D)
    valid = (A0 > a0_min) & (D0 > 0)
    if s_mask is not None:
        valid &= ~vg._sq(s_mask).bool().to(valid.device)
    has = valid & (D > 0)
    front = has & (D < D0 - tau_add)
    behind = has & (D > D0 + tau_rm_rel * D0)
    return {"valid": int(valid.sum()), "with_depth": int(has.sum()), "front": int(front.sum()),
            "behind": int(behind.sum()), "hole": int((valid & (D <= 0)).sum())}


def probe_alpha_stats(A, A0, s_mask=None, margin=0.05):
    """Held-out probe alpha excess: (mean relu(A - A0 - margin) outside S as vse_geom.alpha_excess, share of those
    pixels with A > A0 + margin)."""
    ae = float(vg.alpha_excess(A, A0, s_mask, margin))
    A, A0 = vg._sq(A).float(), vg._sq(A0).float().to(vg._sq(A).device)
    keep = torch.ones_like(A, dtype=torch.bool) if s_mask is None else ~vg._sq(s_mask).bool().to(A.device)
    share = float(((A > A0 + margin) & keep).sum()) / max(int(keep.sum()), 1)
    return ae, share


def ssim_map(x, y, win=11, sigma=1.5):
    """(H, W) SSIM map of two (3, H, W) images in [0, 1], mean over channels: the Gaussian window and constants of
    utils/loss_utils.ssim (zero padding), in plain torch (loss_utils imports the CUDA rasterizer at load time)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    g1 = torch.exp(-((torch.arange(win, dtype=torch.float32) - win // 2) ** 2) / (2 * sigma ** 2))
    g1 = g1 / g1.sum()
    w = (g1[:, None] @ g1[None, :]).expand(3, 1, win, win).contiguous().to(x.device)
    x, y = x.float()[None], y.float().to(x.device)[None]

    def conv(z):
        return torch.nn.functional.conv2d(z, w, padding=win // 2, groups=3)
    mx, my = conv(x), conv(y)
    sxx, syy, sxy = conv(x * x) - mx * mx, conv(y * y) - my * my, conv(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return m[0].mean(0)


def loao_frame_scores(rgb, D, t):
    """Leave-one-arc-out scores of one held-out target t (load_targets dict) against a render (rgb (3, H, W), D (H, W)
    with 0 where A < 0.5, s2.render_np). Colour on G pixels only (stored W > 0 and not K): K pixels hold the warped key
    / anchor render, which the other arcs and K0 already fit, so they would score the key, not the unseen arc; weight-0
    pixels are not VACE's (anchor colour). SSIM: the full-image SSIM map averaged over the G pixels (its 11 px window
    also sees the K pixels next to them). Depth: |D - D_hat| / D_hat on the target's D_mask (G pixels with D_hat > 0
    nothing earlier sees); a hole (D = 0, no surface) counts as error 1 and is also reported as a share.
    Returns the frame's numbers + "_err" (the relative depth errors, for the pooled median; dropped before dumping)."""
    rgb, D, tg = rgb.float().cpu(), D.float().cpu(), t["rgb"].float()
    G = (t["W"] > 0) & ~t["K"].bool()
    se, n = vm.sq_err_sum(rgb, tg, G)
    ng = int(G.sum())
    ss = float(ssim_map(rgb, tg)[G].sum()) if ng else 0.0
    if t.get("D_hat") is not None and t.get("D_mask") is not None:
        dm = t["D_mask"].bool() & (t["D_hat"] > 0)
        Dh = t["D_hat"].float()
        err = ((D - Dh).abs() / Dh.clamp_min(1e-12))[dm]
        err = torch.where(D[dm] > 0, err, torch.ones_like(err))
        holes = int((D[dm] <= 0).sum())
    else:
        err, holes = torch.zeros(0), 0
    return {"frame": int(t["name"].split("/")[-1]), "G_px": ng, "G_share": ng / max(G.numel(), 1),
            "se_G": se, "n_G": n, "psnr_G": psnr_from(se, n), "ssim_G": ss / ng if ng else None, "ssim_sum_G": ss,
            "D_px": int(err.numel()), "depth_rel_err_median": float(err.median()) if err.numel() else None,
            "depth_hole_share": holes / max(int(err.numel()), 1), "_err": err}


def loao_pool(frames):
    """Pooled LOAO numbers over the held arc's frames (loao_frame_scores): PSNR from the summed squared errors, SSIM
    weighted by G pixels, the median relative depth error over every D_mask pixel of the arc; per-frame list without
    the raw errors."""
    se, n = sum(f["se_G"] for f in frames), sum(f["n_G"] for f in frames)
    ng, ss = sum(f["G_px"] for f in frames), sum(f["ssim_sum_G"] for f in frames)
    err = torch.cat([f["_err"] for f in frames]) if frames else torch.zeros(0)
    holes = sum(f["depth_hole_share"] * f["D_px"] for f in frames)
    return {"psnr_G": psnr_from(se, n), "ssim_G": ss / ng if ng else None, "G_px": ng,
            "depth_rel_err_median": float(err.median()) if err.numel() else None, "D_px": int(err.numel()),
            "depth_hole_share": holes / max(int(err.numel()), 1),
            "per_frame": [{k: v for k, v in f.items() if not k.startswith("_")} for f in frames]}


def pivot_on_ray(w2c, point):
    """Depth of a world point along a camera's centre ray (its camera z) and its off-axis distance (should be ~0)."""
    p = np.asarray(w2c, dtype=np.float64)[:3, :3] @ np.asarray(point, dtype=np.float64) + np.asarray(w2c)[:3, 3]
    return float(p[2]), float(np.hypot(p[0], p[1]))


def source_order(names, centres, target_centre, key_name):
    """Priority order of warp sources for one target frame: the key first, then by camera-centre distance."""
    d = [float(np.linalg.norm(np.asarray(c, dtype=np.float64) - np.asarray(target_centre))) for c in centres]
    rest = sorted([i for i, n in enumerate(names) if n != key_name], key=lambda i: d[i])
    if SOURCE_RANK is not None:                       # V6 --chain_priority hop; stable: nearest within a hop
        rest = sorted(rest, key=lambda i: SOURCE_RANK(names[i]))
    return [i for i, n in enumerate(names) if n == key_name] + rest


# ---------------------------------------------------------------- files
class ArcFiles:
    """Where an arc's files live: S2's H+ (arc/, vace/frames, moge_arc/) or an S3 arc (arcs/<A>/, vace/<A>/frames,
    moge/<A>/)."""

    def __init__(self, run, s2run, name):
        self.name = name
        self.seen_dir = run("arcs", name, "seen")
        self.seen_rgb_dir = run("arcs", name, "seen_rgb")
        if name == "H+":
            self.arc, self.vace, self.moge = s2run("arc"), s2run("vace", "frames"), s2run("moge_arc")
            self.from_s2 = True
        else:
            self.arc, self.vace, self.moge = run("arcs", name), run("vace", name, "frames"), run("moge", name)
            self.from_s2 = False

    def f(self, sub, k, ext="png"):
        return os.path.join(self.arc, sub, f"{k:05d}.{ext}")

    def seen(self, k):
        """The seen map (S3, every arc incl. H+): arcs/<A>/seen/%05d.png in the S3 run dir."""
        return os.path.join(self.seen_dir, f"{k:05d}.png")

    def seen_rgb(self, k):
        """The edited colour of the seen pixels (--seen_colour edited, every arc incl. H+): arcs/<A>/seen_rgb/."""
        return os.path.join(self.seen_rgb_dir, f"{k:05d}.png")

    def seen_colour(self):
        """What the render step stored for the seen pixels: 'edited' when arcs/<A>/seen_rgb/info.json says so (written
        by fan_render / chain_render under --seen_colour edited, removed under anchor), else 'anchor' (today; every
        run dir made before the flag)."""
        p = os.path.join(self.seen_rgb_dir, "info.json")
        return json.load(open(p)).get("seen_colour", "anchor") if os.path.exists(p) else "anchor"

    def vace_frame(self, k):
        return os.path.join(self.vace, f"{k:05d}.png")

    def moge_e(self, k):
        return os.path.join(self.moge, f"e_{k:05d}.npy")

    def moge_o(self, k):
        return os.path.join(self.moge, f"o_{k:05d}.npy")


# ---------------------------------------------------------------- context
def arc_w2cs(ctx, name, run=None):
    """81 w2c of arc `name`: the fan arcs from K0 about the S2 pivot; C1 and the K1 arcs (G3) from their stored
    arcs/<name>/cams.json."""
    if is_chain(name) or name.startswith("K1"):       # V6: every chain arc from its stored cams.json
        cj = json.load(open(run("arcs", name, "cams.json")))
        return [np.asarray(f["w2c"]) for f in cj["frames"]]
    az, el, rs = ARC_PARAMS[name]
    frames, _, _ = mcp.arc_frames(ctx.w2c_key, ctx.pivot_depth, ctx.up, az, el, rs, ARC_FRAMES)
    return frames


def add_arc(ctx, name, w2cs, uid0, first_cam=None):
    """Accepted frames of an S3 arc into ctx.arcs (frame 0 first, as vse_s1.build_arcs), the teacher and the 3D-filter
    cameras. C1's frame 0 is not K0 but its start camera (not a target); a K1 arc (G3) passes first_cam = the K1
    camera (frame 0 = K1, a target-less anchor exactly like C1's frame 0 / K0 for the fan)."""
    fovx, fovy, W, H = ctx.key_fov
    first = first_cam if first_cam is not None else \
        (ctx.key if not is_chain(name) else vg.make_camera(w2cs[0], fovx, fovy, W, H, f"arc_{name}/00", uid0))
    cams = [first]
    for k in s1.ACCEPTED[1:]:
        cam = vg.make_camera(w2cs[k], fovx, fovy, W, H, f"arc_{name}/{k:02d}", uid0 + k)
        if cam.image_name not in ctx.teacher.entries:
            ctx.teacher.add(cam, ctx.g0, ctx.pipe, "arc")
        cams.append(cam)
    ctx.arcs[name] = cams
    ctx.filter_cams = ctx.filter_cams + cams[1:]


def drop_arc(ctx, name):
    """Forget an arc loaded from older files (a rerun of chain_render builds C1 anew): its cameras leave ctx.arcs,
    the 3D-filter cameras and the teacher (so add_arc renders the new cameras' teacher entries)."""
    cams = ctx.arcs.pop(name, None)
    if not cams:
        return
    names = {c.image_name for c in cams[1:]}
    ctx.filter_cams = [c for c in ctx.filter_cams if c.image_name not in names]
    T = ctx.teacher
    for n in names:
        for store in (T.entries, T.views, T.cams):
            store.pop(n, None)
    T._gpu.clear()


def init_s3(ctx, run):
    add_arc(ctx, "H-", arc_w2cs(ctx, "H-"), UID["H-"])
    for x in CHAIN_ORDER:     # V6: C1 by its cams.json (legacy); another window only while its chain_render is done
        if os.path.exists(run(chain_done(x)["chain_render"][0] if x != "C1" else "arcs/C1/cams.json")):
            add_arc(ctx, x, arc_w2cs(ctx, x, run), UID[x])
    if getattr(ctx.args, "k_new", ""):         # G3: re-add the stored K1 arcs (fresh renders rebuild them anew)
        first = None
        names = sorted(os.listdir(run("arcs"))) if os.path.isdir(run("arcs")) else []
        for name in names:
            if not name.startswith("K1") or not os.path.exists(run("arcs", name, "cams.json")):
                continue
            if first is None:
                first = k1_first_cam(ctx, run, name)
            add_arc(ctx, name, arc_w2cs(ctx, name, run), UID.get(name, 21900), first_cam=first)
    log(f"S3 arcs in the teacher: {sorted(ctx.arcs)}")


def k1_first_cam(ctx, run, name):
    """Frame-0 camera of a stored K1 arc: the K1 training camera itself when the arc was rendered at its size, else
    the derived key-size camera at K1's pose recorded in arcs/<name>/cams.json (step_k1_render built it the same
    way, so the resumed steps see the identical camera)."""
    cam_k1 = resolve_k_new(ctx)
    cj = json.load(open(run("arcs", name, "cams.json")))
    f0 = cj["frames"][0]
    if f0["name"] == cam_k1.image_name:
        return cam_k1
    return vg.make_camera(np.asarray(f0["w2c"], dtype=np.float64), cj["fovx"], cj["fovy"], int(cj["width"]),
                          int(cj["height"]), f0["name"], K1_FIRST_UID)


def arc_cams(ctx, name, run=None, w2cs=None):
    """All 81 cameras of an arc (accepted ones are the teacher cameras of ctx.arcs). A K1 arc's frame 0 is its
    stored first camera (ctx.arcs[name][0] = K1, added by add_arc first_cam), never K0."""
    fovx, fovy, W, H = ctx.key_fov
    w2cs = arc_w2cs(ctx, name, run) if w2cs is None else w2cs
    acc = {c.image_name: c for c in ctx.arcs.get(name, [])}
    first = (ctx.arcs.get(name) or [None])[0]
    cams = []
    for k, w2c in enumerate(w2cs):
        if k == 0 and name.startswith("K1") and first is not None:
            nm = first.image_name
        else:
            nm = ctx.key.image_name if (k == 0 and not is_chain(name) and not name.startswith("K1")) \
                else f"arc_{name}/{k:02d}"
        cams.append(acc.get(nm) or vg.make_camera(w2c, fovx, fovy, W, H, nm, UID.get(name, 21900) + k))
    return cams


def key_meta(ctx, s2run):
    """S2 key state, support S (set in the teacher), sigma, key depth, aligned key + its valid mask."""
    key_st = torch.load(s2run("key", "state.pt"), map_location="cpu", weights_only=False)
    S = s2.unpack_support(key_st["meta"]["S"])
    ctx.teacher.set_support(S)
    sigma = s2.sigma_of_meta(key_st["meta"])
    kd = torch.load(s2run("key", "depth.pt"), map_location="cpu", weights_only=False)
    W, H = ctx.key_size
    I_key, valid_key, key_path = s2.load_key(s2run, W, H)
    return key_st, S, sigma, kd, I_key, valid_key, key_path


def key_psnr_fn(ctx, I_key, valid_key):
    def f(g):
        return {"key_psnr": vm.psnr_on(s2.render_np(ctx.key, g, ctx.pipe)[0].cpu(), I_key, valid_key)}
    return f


def check_stop(ctx, need_s):
    a = ctx.args
    return not a.stop_at or time.time() + need_s < a.stop_at


# ---------------------------------------------------------------- free-space teachers (pure parts tested on CPU)
def teacher_of(view, D, A, name=""):
    """Free-space teacher of one view: its depth D (0 where alpha <= 0.5), the k x k min-pooled depth and alpha."""
    return {"name": name, "view": view, "D": D, "Dmin": vg.minpool_depth(D, FS_MINPOOL), "A": A}


@torch.no_grad()
def fs_teachers(ctx, g, cams):
    """The anchor model g rendered at cams (fan: K0; chain: K0 + every accepted fan target) as free-space teachers."""
    out = []
    for cam in cams:
        _, D, A = s2.render_np(cam, g, ctx.pipe)
        out.append(teacher_of(vg.View.from_camera(cam).to(dev()), D, A, cam.image_name))
    return out


@torch.no_grad()
def front_of_teachers(xyz, teachers, tau_add):
    """(N,) int: in how many teacher views the point lies in front of the teacher surface (min-pooled depth -
    tau_add) at a pixel with teacher alpha > 0.5, i.e. in space that view shows empty (vse_geom.front_counts)."""
    if not teachers or xyz.shape[0] == 0:
        return torch.zeros(xyz.shape[0], dtype=torch.int32, device=xyz.device)
    return vg.front_counts(xyz, [t["view"] for t in teachers], [t["Dmin"] for t in teachers],
                           [t["A"] for t in teachers], tau_add=tau_add)


@torch.no_grad()
def on_teacher_surface(xyz, t, tau_add, rel=FS_SURFACE_REL):
    """(N,) bool: the point projects into the teacher view at a covered pixel (alpha > 0.5, D > 0) and lies on its
    visible surface: min-pooled depth - tau_add <= z <= D (1 + rel) + tau_add (the rows that carry what it shows)."""
    col, row, z, inside = vg.project(t["view"], xyz)
    v = t["view"]
    idx = row.clamp(0, v.H - 1) * v.W + col.clamp(0, v.W - 1)
    D = t["D"].reshape(-1).to(xyz)[idx]
    Dm = t["Dmin"].reshape(-1).to(xyz)[idx]
    A = t["A"].reshape(-1).to(xyz)[idx]
    return inside & (A > vg.A0_MIN) & (D > 0) & (z >= Dm - tau_add) & (z <= D * (1 + rel) + tau_add)


def filter_seeds(sd, teachers, tau_add):
    """Seed rows whose centre lies in front of a teacher surface are dropped (a seed there would occlude what the
    teacher view shows). Returns (seed dict or None, number dropped)."""
    if sd is None or not teachers or sd["xyz"].shape[0] == 0:
        return sd, 0
    keep = front_of_teachers(sd["xyz"], teachers, tau_add) == 0
    return {k: v[keep] for k, v in sd.items()}, int((~keep).sum())


class FreeSpaceGuard:
    """vse_s1.fit prune_hook (S3 default; diag +old = off). teachers: free-space teachers (fan: K0 at the key state;
    chain: K0 + every accepted fan target at the fan state); protect: the teachers whose surface rows are kept.
    extra_veto: rows born in this fit (seeds, densify children: born_it >= 0, not geometry-locked) whose centre lies in
    front of a teacher surface in >= 1 view (newborn grace as the veto). filter_standard: rows from before this fit
    (born_it < 0) on a protect teacher's surface leave the standard (opacity / size) prune: arc targets cannot delete
    what the key shows (S2's arc fit pruned 10420 key rows). counts: candidates per rule (before the grace).
    Extent veto (X1, S3 default since the fan job 65321391; off when train is None or extent_sigma <= 0): train =
    (views, D0min, A0, S masks) of the fit's training cameras (ctx.teacher.mirror, as vse_s1.prune_step's veto); every
    row that is not geometry-locked, not a teacher-accepted ORIGINAL row (vg_base_front on vg_orig_id > 0: densify
    children inherit the flag, they do not inherit the exemption) and whose centre lies outside S is vetoed when its
    centre or a point centre +- extent_sigma s_j e_j on its two largest axes lies in front of D0min - tau_add (A0 >
    0.5, pixel outside the S mask) in >= extent_views training views (vse_geom.extent_front_counts). The plan's veto
    with the Gaussian's extent instead of its centre: the fan fit's L_fs violations were rows whose centre sits on
    the surface and whose body reaches into free space (centre test: 10% of the violating pixels, 2-sigma: ~62%).
    final_mask: the same rule once more after the fit's repair iterations (run_fit, extent_final).
    counts (ROW counts only where named so): *_candidates are SUMS over the fit's prunes (~20-25 per fan fit) of the
    rows each rule flagged, before the newborn grace, so a row flagged at several prunes counts several times (X1 only
    ever looks at the free rows outside S: ~97k of the fan's ~926k, the rest are geometry-locked); guard_veto_pruned
    = rows the guard's veto (centre newborn veto + X1) actually removed during the fit (vse_s1.prune_step ->
    note_veto_pruned); extent_final_pruned = rows the post-fit X1 prune removed."""

    def __init__(self, teachers, protect, tau_add, train=None, support=None, extent_sigma=0.0, extent_views=2,
                 extent_final=False, train_ref=None, train_info=None, key_mass=None, key_mass_min=0.0):
        self.teachers, self.protect, self.tau_add = list(teachers), list(protect), float(tau_add)
        self.train, self.support, self.train_ref = train, support, train_ref
        self.key_mass, self.key_mass_min = key_mass, float(key_mass_min)   # key_mass: g -> (N,) K0 blend mass or None
        self.extent_sigma, self.extent_views, self.extent_final = float(extent_sigma), int(extent_views), extent_final
        self.counts = {"prunes": 0, "std_prune_protected": 0, "newborn_veto_candidates": 0}
        if self.extent_on:
            self.counts.update({"extent_veto_candidates": 0, "guard_veto_pruned": 0, "extent_final_pruned": 0})
            if train_ref is not None:          # --x1_teacher edit: what the D0 teacher would have flagged (diag)
                self.counts["extent_veto_candidates_d0_teacher"] = 0
            if train_info:
                self.counts["x1_teacher"] = dict(train_info)
            if key_mass is not None and self.key_mass_min > 0:
                self.counts.update({"x1_key_mass_exempt": 0, "x1_key_mass_unavailable": 0})

    @property
    def extent_on(self):
        return self.train is not None and self.extent_sigma > 0 and len(self.train[0]) > 0

    @torch.no_grad()
    def extent_mask(self, g, anc, train=None):
        """(N,) bool: the extent veto's rows (see the class docstring); None when it is off. train: another teacher
        (views, D0min, A0, S masks) in place of self.train (the D0 reference count of --x1_teacher edit)."""
        if not self.extent_on:
            return None
        train = self.train if train is None else train
        xyz = g._xyz.detach()
        ex = getattr(g, "extras", {}) or {}
        free = ~anc.locked_geom.bool()
        if "vg_base_front" in ex:
            bf = ex["vg_base_front"].bool()
            if "vg_orig_id" in ex:
                bf = bf & (ex["vg_orig_id"] > 0)
            free = free & ~bf
        if self.support is not None:
            free = free & ~self.support.contains(xyz)
        out = torch.zeros_like(free)
        km = None
        if self.key_mass is not None and self.key_mass_min > 0 and bool(free.any()):
            m = self.key_mass(g)
            if m is None:
                self.counts["x1_key_mass_unavailable"] += 1
            else:
                km = m.to(free.device) >= self.key_mass_min
        if not bool(free.any()):
            return out
        idx = torch.nonzero(free).squeeze(1)
        views, d0m, a0, sm = train
        cnt = vg.extent_front_counts(xyz[idx], g.get_scaling.detach()[idx], g._rotation.detach()[idx], views, d0m,
                                     a0, sm, k=self.extent_sigma, tau_add=self.tau_add)
        out[idx[cnt >= self.extent_views]] = True
        if km is not None:
            if train is self.train:            # the D0 reference count (train_ref) does not count it twice
                self.counts["x1_key_mass_exempt"] += int((out & km).sum())
            out &= ~km
        return out

    def note_veto_pruned(self, n):
        """vse_s1.prune_step: rows extra_veto's mask removed (after the grace); counted when X1 is on."""
        if "guard_veto_pruned" in self.counts:
            self.counts["guard_veto_pruned"] += int(n)

    @torch.no_grad()
    def final_mask(self, g, anc):
        """The extent veto after the fit (no grace); None when it or extent_final is off."""
        return self.extent_mask(g, anc) if self.extent_final else None

    @torch.no_grad()
    def filter_standard(self, g, anc, mask):
        self.counts["prunes"] += 1
        cand = mask.bool() & (anc.born_it < 0)
        if not self.protect or not bool(cand.any()):
            return mask
        idx = torch.nonzero(cand).squeeze(1)
        xyz = g._xyz.detach()[idx]
        on = torch.zeros(idx.numel(), dtype=torch.bool, device=idx.device)
        for t in self.protect:
            on |= on_teacher_surface(xyz, t, self.tau_add)
        keep = torch.zeros_like(cand)
        keep[idx[on]] = True
        self.counts["std_prune_protected"] += int(on.sum())
        return mask.bool() & ~keep

    @torch.no_grad()
    def extra_veto(self, g, anc):
        new = (anc.born_it >= 0) & ~anc.locked_geom
        veto = None
        if self.teachers and bool(new.any()):
            idx = torch.nonzero(new).squeeze(1)
            fr = front_of_teachers(g._xyz.detach()[idx], self.teachers, self.tau_add) > 0
            veto = torch.zeros_like(new)
            veto[idx[fr]] = True
            self.counts["newborn_veto_candidates"] += int(fr.sum())
        ext = self.extent_mask(g, anc)
        if ext is not None:
            self.counts["extent_veto_candidates"] += int(ext.sum())
            if self.train_ref is not None:
                self.counts["extent_veto_candidates_d0_teacher"] += int(self.extent_mask(g, anc, self.train_ref).sum())
            veto = ext if veto is None else (veto | ext)
        return veto


@torch.no_grad()
def edit_teacher_maps(ctx, anchor, teachers, names, tol_rel):
    """--x1_teacher edit: per camera in names, the edit-aware teacher depth (vse_geom.edit_aware_depth: D0, replaced
    by min(D0, anchor depth) where an edited view in `teachers` sees the anchor's surface point) -> ({name: D_teach on
    the CPU}, info: pixel share replaced / lowered and their mean depth change, over pixels with D0 > 0)."""
    ve, de = [t["view"] for t in teachers], [t["D"] for t in teachers]
    out, n_valid, n_seen, n_low, dz = {}, 0, 0, 0, 0.0
    for n in names:
        cam = ctx.teacher.cams[n]
        e = ctx.teacher.get(n, dev())
        _, Da, _ = s2.render_np(cam, anchor, ctx.pipe)
        view = ctx.teacher.views[n].to(dev())
        Dt, seen = vg.edit_aware_depth(view, e["D0"], Da, ve, de, tol_rel)
        low = seen & (Dt < e["D0"])
        n_valid += int((e["D0"] > 0).sum())
        n_seen += int(seen.sum())
        n_low += int(low.sum())
        dz += float((e["D0"] - Dt)[low].sum())
        out[n] = Dt.float().cpu()
    return out, {"views": len(names), "edited_views": len(teachers), "seen_share": n_seen / max(n_valid, 1),
                 "lowered_share": n_low / max(n_valid, 1), "lowered_mean_dz": dz / max(n_low, 1),
                 "seen_tol_rel": float(tol_rel)}


def edit_mirror(ctx, base, Dts, names, k=FS_MINPOOL):
    """The teacher mirror `base` (views, D0min, A0, S masks over names) with D0min from the edit-aware depths."""
    views, _, a0, sm = base
    return views, [vg.minpool_depth(Dts[n].to(dev()), k).half() for n in names], a0, sm


def fit_guard(ctx, teachers, protect, S, anchor=None):
    """The fan / chain fits' FreeSpaceGuard: free-space teachers + the extent veto (X1) over the fit's training cameras
    (ctx.prior_cams: the GPU mirror vse_s1.fit builds for its own veto, same names, so it is cached once). X1's
    teacher per --x1_teacher: d0 = that mirror; edit = the same with D0 lowered where an edited view (teachers) sees
    the anchor's surface (edit_teacher_maps; the D0 mirror stays as train_ref for the comparison count). Built
    while the anchor model is still loaded."""
    a = ctx.args
    train, ref, info = None, None, None
    if a.extent_veto_sigma > 0:
        cams = ctx.prior_cams if getattr(ctx, "prior_cams", None) is not None else ctx.train
        names = [c.image_name for c in cams]
        train = ctx.teacher.mirror(names, device=dev())
        if a.x1_teacher == "edit":
            if anchor is None or not teachers:
                raise ValueError("--x1_teacher edit needs the anchor model and the edited teacher views")
            t0 = time.time()
            Dts, info = edit_teacher_maps(ctx, anchor, teachers, names, a.x1_seen_tol)
            ref, train = train, edit_mirror(ctx, train, Dts, names)
            info["seconds"] = time.time() - t0
            log(f"X1 edit-aware teacher: {json.dumps(info)}")
    km = key_mass_fn(ctx) if a.extent_veto_sigma > 0 and a.x1_key_mass > 0 else None
    return FreeSpaceGuard(teachers, protect, a.tau_add, train=train, support=S, extent_sigma=a.extent_veto_sigma,
                          extent_views=a.extent_veto_views, extent_final=bool(a.extent_veto_final), train_ref=ref,
                          train_info=info, key_mass=km, key_mass_min=a.x1_key_mass)


def key_mass_fn(ctx):
    """g -> (N,) blend mass of every row at K0 (sum of alpha T over the key's pixels, vse_s2.vis_stats column 4), or
    None when the vis rasterizer is not there (X1 then exempts nothing; counted as x1_key_mass_unavailable)."""
    def f(g):
        v = s2.vis_stats(ctx.key, g, ctx.pipe)
        return None if v is None else v[:, 4].float()
    return f


# ---------------------------------------------------------------- arc rendering (fan and chain)
@torch.no_grad()
def depth_of(ctx, cam, g):
    _, D, _ = s2.render_np(cam, g, ctx.pipe)
    return D


def target_flags(a):
    """The target-semantics flags when they differ from today's (recorded in the render steps' stats), else {}."""
    now = {k: getattr(a, k) for k in TARGET_FLAGS}
    return {} if now == TARGET_FLAGS else now


def mark_seen_colour(run, name, a, extra=None):
    """arcs/<name>/seen_rgb/info.json: what build_arc_targets puts on the seen B / G pixels of this arc (ArcFiles.
    seen_colour). Written under --seen_colour edited, removed under anchor (a render step that reruns with the
    default must not leave an older edited run's marker behind)."""
    p = run("arcs", name, "seen_rgb", "info.json")
    if a.seen_colour == "edited":
        s2.dump(p, {"seen_colour": "edited", "cov_depth": a.cov_depth, **(extra or {})})
    elif os.path.exists(p):
        os.remove(p)


@torch.no_grad()
def key_source(ctx, I_key, kd, g, cam=None):
    """K0 as a warp source. Depth per --cov_depth: fitted = the anchor model g's depth at K0 (today); d0 = the ORIGINAL
    model's D0 at K0, replaced on Cg by the key's MoGe differential depth D_key (key/depth.pt): the only non-fitted
    edit depth the key has, the pixels S_key was built from and the key fit's own L_d target; off Cg, D_key - D0 is
    below k sigma (MoGe noise), so D0 is the more reliable depth there. "edit" (d0) = those Cg pixels: the edited
    points d0_target splats into the arc frames. cam (G3): another key camera (K1) with its own image and depth dict
    kd (k1/depth.pt holds the same keys as key/depth.pt); default ctx.key = byte-identical to before the parameter."""
    d = dev()
    a = ctx.args
    cam = ctx.key if cam is None else cam
    view = vg.View.from_camera(cam)
    src = {"rgb": I_key.to(d), "view": view.to(d), "name": cam.image_name, "centre": view.centre.numpy()}
    if a.cov_depth == "d0":
        D0 = depth_of(ctx, cam, ctx.g0)
        Dk = kd["D_key"].to(D0.device).float()
        edit = kd["Cg"].to(D0.device).bool() & (Dk > 0)
        src.update(D=torch.where(edit, Dk, D0), edit=edit)
    else:
        src["D"] = depth_of(ctx, cam, g)
    return src


def edits_of(sources):
    """(D, view, edit mask) of the sources that carry a non-fitted edit depth (--cov_depth d0)."""
    return [(s["D"], s["view"], s["edit"]) for s in sources if s.get("edit") is not None]


@torch.no_grad()
def d0_target(ctx, cam, D0, A0, sources, S, D_hat=None, D_mask=None, with_mask=False):
    """--cov_depth d0: (D, A, used) a warp tests the frame against, from geometry only: the ORIGINAL model's D0 / A0;
    inside the frame's S mask (S.ray_mask: rays meeting S before the D0 surface) the sources' edited surface where it
    lies nearer than D0 (vse_masks.edit_target_depth: dense, the same-surface cells of the edited source pixels
    rasterized; S pixels the edited surface covers only beyond the raster's magnification cap get D = 0, A = 0, so no
    warp places a colour on the original surface hidden behind added material), and with D_hat / D_mask (a stored fan
    target used as a chain source) its own MoGe depth on D_mask inside S. used = pixels whose depth is not D0 (nor 0).
    with_mask: also the S mask (None without S) as a 4th value."""
    d = dev()
    view = vg.View.from_camera(cam).to(d)
    sm = None
    if S is not None:
        sm = S.ray_mask(view.to(S.occ.device), D0.to(S.occ.device))[0].to(D0.device)
    D, A, used = vm.edit_target_depth(D0, A0, sm, edits_of(sources), view, edge_rel=ctx.args.warp_edge_rel)
    if sm is not None and D_hat is not None and D_mask is not None:
        Dh = D_hat.to(D.device).float()
        own = sm & D_mask.bool().to(D.device) & (Dh > 0)
        D, A, used = torch.where(own, Dh, D), torch.where(own, torch.ones_like(A), A), used | own
    return (D, A, used, sm) if with_mask else (D, A, used)


@torch.no_grad()
def warp_target(ctx, cam, g, sources, S):
    """(D, A, used or None) a warp into cam is tested against, per --cov_depth: fitted = the anchor model g's render
    (today); d0 = d0_target on the original model's render."""
    if ctx.args.cov_depth == "d0":
        _, D0, A0 = s2.render_np(cam, ctx.g0, ctx.pipe)
        return d0_target(ctx, cam, D0, A0, sources, S)
    _, D1, A1 = s2.render_np(cam, g, ctx.pipe)
    return D1, A1, None


@torch.no_grad()
def target_source(ctx, t, g, key_src, S, edit_srcs=None):
    """A stored (accepted) fan target as a chain warp source: rgb = the stored target, valid = its trained pixels
    (W > 0). Depth per --cov_depth: fitted = the anchor model g's depth at its camera (today); d0 = d0_target with the
    key as the edit source (the depth its K / seen pixels were decided on) plus its own MoGe D_hat on D_mask inside S
    (G pixels nothing earlier saw: the non-fitted depth of what VACE generated there); "edit" = pixels not at D0.
    d0, H+ (S2's arc: its K / B / G were decided on S2's fitted depth, which holds the edit beyond the key's Cg, not
    on this depth): its pixels inside the S mask that stay at D0 are no colour source (valid &= ~(S & ~edit)): their
    stored colour shows the edit, which lifted at the original surface behind it would land beside the edit's
    silhouette in the chain frames. H- / U were classified on this very depth (the key is their only source), so
    their pixels at D0 inside S are K / seen ON D0 and stay sources. edit_srcs (V6 chain windows, default None =
    [key_src], byte-identical): the edit set the window was classified on (render_arc's d0_target: K0 + the targets
    it was warped from, chain_source_list), so its K pixels on a fan target's edit surface keep that depth instead
    of being lifted at D0 behind the edit; its pixels still at D0 inside S were then K / seen on D0 and stay
    sources, as H- / U."""
    d = dev()
    v = vg.View.from_camera(t["cam"])
    src = {"rgb": t["rgb"].float().to(d), "view": v.to(d), "valid": (t["W"] > 0).to(d), "name": t["name"],
           "centre": v.centre.numpy()}
    if ctx.args.cov_depth == "d0":
        _, D0, A0 = s2.render_np(t["cam"], ctx.g0, ctx.pipe)
        D, _, used, sm = d0_target(ctx, t["cam"], D0, A0, [key_src] if edit_srcs is None else edit_srcs, S,
                                   t.get("D_hat"), t.get("D_mask"), with_mask=True)
        src.update(D=D, edit=used)
        if t.get("arc") == "H+" and sm is not None:      # S2's arc only; H- / U / V6 chain arcs: classed on d0
            src["valid"] = src["valid"] & ~(sm & ~used).to(d)
    else:
        src["D"] = depth_of(ctx, t["cam"], g)
    return src


@torch.no_grad()
def render_arc(ctx, run, name, cams, g, sources, frame0, k_colour, S=None, keep_k=False, ksrc=None,
               new_key_idx=None):
    """Per frame: original render (rgb_orig, D0), the anchor model's render (rgb_render), the multi-source warp
    (rgb_warp, wvalid, src), K/G/B from warp validity, the VACE input base (rgb_anchor: K colour per k_colour, the
    rest the render; frame 0 = frame0, all K), latent-group masks. The warp's target depth per --cov_depth
    (warp_target: the anchor render, or d0_target with S); --seen_colour edited also stores the backward-sampled
    edited colour of the seen pixels (seen_rgb/). keep_k (G3 keep rule, default False = byte-identical): the saved
    VACE masks keep every K pixel (M &= ~K per frame after the latent grouping, so the --g_dilate dilation never
    eats into K and VACE generates only G). ksrc (item 3, default None = warp validity alone, byte-identical): a
    KSource hook that re-decides each frame's classes from the edit lobe's s/e/r maps; its per-frame demoted /
    filled ledger rides in the stats ('k_source'). new_key_idx (reply 27, default None = byte-identical): the
    CURRENT KEY's index in `sources`, set explicitly by the caller that built the list (step_k1_render: K1 is
    last) for the --ev_trust_new_key_deg rule in ksrc.classes. Returns (per-frame stats, cls_seq, M)."""
    a, d = ctx.args, dev()
    subs = ("rgb_orig", "rgb_render", "rgb_anchor", "rgb_warp", "wvalid", "seen", "kev", "src", "cls", "mask", "D0")
    for sub in subs:
        run.mk("arcs", name, sub)
    d0, edited = a.cov_depth == "d0", a.seen_colour == "edited"
    names = [s["name"] for s in sources]
    centres = [s["centre"] for s in sources]
    cls_seq, per = [], []
    for k, cam in enumerate(cams):
        r0, D0, A0 = s2.render_np(cam, ctx.g0, ctx.pipe)
        r1, D1, A1 = s2.render_np(cam, g, ctx.pipe)
        Dt, At, used = d0_target(ctx, cam, D0, A0, sources, S) if d0 else (D1, A1, None)
        view = vg.View.from_camera(cam).to(d)
        ks_led = None                          # item 3: the frame's --k_source ledger (frame 0 is all K: none)
        if k == 0:
            rgb_w, valid = frame0.to(d), torch.ones_like(D1, dtype=torch.bool)
            src = torch.zeros_like(D1, dtype=torch.int64)
            winfo = {"frame0": True}
            seen = torch.ones_like(D1, dtype=torch.bool)
            seen_rgb = frame0.to(d)
            cls = torch.full(D1.shape, vm.K_CLS, dtype=torch.int8, device=d)
            base = frame0.to(d)
        else:
            order = source_order(names, centres, view.centre.cpu().numpy(), ctx.key.image_name)
            if a.chain_max_sources > 0:
                order = order[:1 + a.chain_max_sources]
            rgb_w, valid, src, winfo = vm.warp_multi(sources, Dt, At, view, order=order, z_tol_rel=a.z_tol_rel,
                                                     tol_rel=a.warp_tol, edge_rel=a.warp_edge_rel,
                                                     stretch_px=a.warp_stretch_px, seen_colour=edited)
            seen = winfo.pop("seen_map")
            if edited:
                seen_rgb = winfo.pop("seen_rgb")
                winfo.pop("seen_src")
            cls = vm.warp_classes(valid, At, a.ring_px, a.hole_px, a.k_alpha)
            if ksrc is not None:               # item 3: directional classes in place of warp validity alone
                cls, _, ks_led, _ = ksrc.classes(cam, valid, At, D=Dt, src=src, centres=centres,
                                                 new_key_idx=new_key_idx)   # reply 27: the K1 trust rule
            base = torch.where(valid[None], rgb_w, r1) if k_colour == "warp" else r1
        if edited:
            s2.save_png(run("arcs", name, "seen_rgb", f"{k:05d}.png"), seen_rgb)
        s2.save_png(run("arcs", name, "rgb_orig", f"{k:05d}.png"), r0)
        s2.save_png(run("arcs", name, "rgb_render", f"{k:05d}.png"), r1)
        s2.save_png(run("arcs", name, "rgb_anchor", f"{k:05d}.png"), base)
        s2.save_png(run("arcs", name, "rgb_warp", f"{k:05d}.png"), rgb_w)
        s2.save_mask(run("arcs", name, "wvalid", f"{k:05d}.png"), valid)
        s2.save_mask(run("arcs", name, "seen", f"{k:05d}.png"), seen)
        np.save(run("arcs", name, "kev", f"{k:05d}.npy"), valid.half().cpu().numpy())
        Image.fromarray((src.clamp(-1, 254) + 1).to(torch.uint8).cpu().numpy()).save(
            run("arcs", name, "src", f"{k:05d}.png"))
        np.save(run("arcs", name, "D0", f"{k:05d}.npy"), D0.half().cpu().numpy())
        s2.save_cls(run("arcs", name, "cls", f"{k:05d}.png"), cls)
        cls_seq.append(cls)
        K = cls == vm.K_CLS
        G_B = (cls == vm.G_CLS) | (cls == vm.B_CLS)
        per.append({"frame": k, **vm.class_shares(cls), "warp": winfo,
                    "seen_share_of_G_B": float((seen & G_B).sum()) / max(int(G_B.sum()), 1),
                    "k_colour_psnr_render_vs_warp_on_K": None if k == 0 else vm.psnr_on(rgb_w, r1, K & valid)})
        if ks_led is not None:                 # item 3: the demoted / filled ledger, recorded per frame
            per[-1]["k_source"] = ks_led
        if d0:     # share of the frame whose warp depth is an edit depth, not D0 (only with --cov_depth d0), and of
            # the S pixels the edit raster could not cover (D = 0: G, edit_target_depth's hole rule)
            per[-1]["cov_depth_edit_share"] = float(used.float().mean())
            per[-1]["cov_depth_hole_share"] = float(((Dt <= 0) & (D0 > 0)).float().mean())
    cls_seq = torch.stack(cls_seq)
    M = vm.generate_masks(cls_seq, a.g_dilate)
    if keep_k:                                 # G3 keep rule: the VACE mask keeps every K pixel (VACE fills only G)
        M = M & ~(cls_seq == vm.K_CLS)
        if ksrc is not None:                   # reply 31 alignment 1 (fail fast, before VACE): under a directional
            # k_source the VACE mask must be 1 EXACTLY on ~K, B included - demoted content is generated, never
            # kept and never fed as context (the masked input is hole-filled by the pixels job)
            Km = cls_seq == vm.K_CLS
            Km[0] = True                       # frame 0 is the composite: all K by construction, mask all-keep
            if bool((M & Km).any()) or not bool((M | Km).all()):
                raise RuntimeError(f"[vse_s3] render_arc {name}: directional VACE mask is not exactly ~K "
                                   f"(overlap {int((M & Km).sum())} px, uncovered "
                                   f"{int((~(M | Km)).sum())} px) - reply 31 alignment 1")
    cls_seq, M = cls_seq.cpu(), M.cpu()
    for k in range(len(cams)):
        s2.save_mask(run("arcs", name, "mask", f"{k:05d}.png"), M[k])
        per[k]["generate_share"] = float(M[k].float().mean())
    mark_seen_colour(run, name, a, {"sources": len(sources)})
    return per, cls_seq, M


def arc_stats_and_gate(ctx, run, name, cams, per, params, extra=None):
    a = ctx.args
    last = a.arc_keep - 1
    g_last = per[last]["G"]
    lo_b, hi_b = a.g_share_band
    ok, gate = vm.mask_gate(per, last, a.gate_k1, tuple(a.gate_g_band))
    gate["enabled"] = bool(a.gate)
    stats = {"arc": name, "frames": len(cams), "kept": a.arc_keep, "arc_params_frame80": list(params),
             "k_colour": a.k_colour, "hole": a.hole, "per_frame": per, "k_share_frame1": per[1]["K"],
             "g_share_last_kept": g_last, "g_share_band": [lo_b, hi_b], "g_share_in_band": lo_b <= g_last <= hi_b,
             "gate": gate, "latent_sample_frames": vm.latent_sample_frames(len(cams)), **(extra or {})}
    s2.dump(run("arcs", name, "stats.json"), stats)
    W, H = ctx.key_size
    s2.dump(run("arcs", name, "cams.json"), {"fovx": ctx.key_fov[0], "fovy": ctx.key_fov[1], "width": W, "height": H,
                                             "frames": [{"w2c": np.asarray(s2.vg_w2c(c)).tolist(),
                                                         "name": c.image_name} for c in cams]})
    log(f"arc {name} ({a.k_colour} K colour): K share frame 1 {100 * per[1]['K']:.1f}%, G share frame {last} "
        f"{100 * g_last:.1f}%, gate {'pass' if ok else 'FAIL'}")
    return ok, stats


MASK_TITLES = ["GW render (original model)", "anchor-model render (fan: S2 key state; C1: fan state)",
               "warped source(s) (black = invalid)", "warp validity = K evidence (white)",
               "seen by an earlier image (white; L_gen --w_seen on its B / G pixels)",
               "K source used (K0 = white, other targets = grey levels, black = none)",
               "K/G/B (green K, yellow B, red G)", "generate mask after latent grouping (white)",
               "VACE input (K colour per --k_colour, hole in the mask)", "D0 (teacher)"]


def masks_grid(ctx, run, name, stats, vace_edit):
    a = ctx.args
    pick = np.linspace(0, a.arc_keep - 1, 5).round().astype(int).tolist()
    lohi = vace_edit.disparity_range(run("arcs", name, "D0")) if a.hole == "depth" else None
    rows = []
    for k in pick:
        t = s2.load_npy(run("arcs", name, "D0", f"{k:05d}.npy"))
        lo, hi = s2.depth_range(t)
        rgb_im = vace_edit.load_rgb(run("arcs", name, "rgb_anchor", f"{k:05d}.png"))
        hole = (vace_edit.depth_image(run("arcs", name, "D0", f"{k:05d}.npy"), *lohi) if lohi else
                Image.new("RGB", rgb_im.size, (128, 128, 128)))
        mim = Image.open(run("arcs", name, "mask", f"{k:05d}.png")).convert("L")
        src = np.asarray(Image.open(run("arcs", name, "src", f"{k:05d}.png"))).astype(np.int32) - 1
        srcv = np.where(src < 0, 0, np.where(src == 0, 255, 60 + (src * 37) % 150)).astype(np.uint8)
        p = stats["per_frame"][k]
        rows.append((f"frame {k}: K {100 * p['K']:.0f}% G {100 * p['G']:.0f}%",
                     [Image.open(run("arcs", name, "rgb_orig", f"{k:05d}.png")).convert("RGB"),
                      Image.open(run("arcs", name, "rgb_render", f"{k:05d}.png")).convert("RGB"),
                      Image.open(run("arcs", name, "rgb_warp", f"{k:05d}.png")).convert("RGB"),
                      s2.gray_tile(s2.load_mask(run("arcs", name, "wvalid", f"{k:05d}.png")).float()),
                      s2.gray_tile(s2.load_mask(run("arcs", name, "seen", f"{k:05d}.png")).float()),
                      Image.fromarray(np.stack([srcv] * 3, -1)),
                      s2.cls_tile(s2.load_cls(run("arcs", name, "cls", f"{k:05d}.png"))), mim.convert("RGB"),
                      Image.composite(hole, rgb_im, mim), s2.dtile(t, lo, hi)]))
    gate = stats["gate"]
    s1.save_grid(run("arcs", name, "grid_masks.jpg"), rows, MASK_TITLES, a.grid_width,
                 header=f"S3 arc {name} masks ({a.k_colour} K colour, {a.hole} hole): K share frame 1 "
                        f"{100 * stats['k_share_frame1']:.1f}%, G share frame {a.arc_keep - 1} "
                        f"{100 * stats['g_share_last_kept']:.1f}%; gate {'PASS' if gate['pass'] else 'FAIL'}")


def write_requests(ctx, run, names, key_path, moge_req, moge_done):
    a = ctx.args
    W, H = ctx.key_size
    acc = s2.accepted_frames(ctx)
    fov = math.degrees(ctx.key_fov[0])
    items = []
    for name in names:
        vm.write_request(run("arcs", name, "vace_request.json"), "vace", vm.vace_request(
            ARC_FRAMES, a.arc_keep, W, H, run("arcs", name, "rgb_anchor"), run("arcs", name, "mask"),
            run("arcs", name, "D0"), key_path, a.hole, run("vace", name), [0] + acc))
        for k in acc:
            items.append({"image": run("vace", name, "frames", f"{k:05d}.png"),
                          "out": run("moge", name, f"e_{k:05d}.npy"), "fov_x_deg": fov})
            items.append({"image": run("arcs", name, "rgb_orig", f"{k:05d}.png"),
                          "out": run("moge", name, f"o_{k:05d}.npy"), "fov_x_deg": fov})
    vm.write_request(moge_req, "moge", vm.moge_request(items, moge_done))


# ---------------------------------------------------------------- targets
def w_seen_of(a):
    return None if a.w_seen < 0 else float(a.w_seen)


def b_as_g_cls(cls, a):
    """Reply 31 alignment 2 (--ev_b_as_g 1, directional --k_source only): under a directional keep rule B is the
    DEMOTED region - a large generated area (Qwen at the key, VACE in the arcs), not an uncertain blend ring - so
    for the fit weights it counts as G; without this the generated content there is never learned and replay/warp
    supervision rebuilds the pale grazing smears in 3D. The E1 band (a subset of old B) is overridden to --w_band
    AFTER this mapping, so it keeps its own weight. Off, or warp mode: byte-identical passthrough."""
    if not int(getattr(a, "ev_b_as_g", 0)) or getattr(a, "k_source", "warp") not in DIR_K_SOURCES:
        return cls
    return torch.where(cls == vm.B_CLS, torch.tensor(vm.G_CLS, dtype=cls.dtype, device=cls.device), cls)


def build_arc_targets(ctx, run, files, name, cams, g_anchor, S, sigma, k_colour, s2run=None, save=True,
                      w_seen="args", teachers=None, anchor_colour=True, seen_colour="files",
                      band_px=0, w_band=0.0, band_a_range=None):
    """Paste-back targets of one arc's accepted frames (as vse_s2 step_arc_fit), D_hat (one (s, b) per arc), U,
    L_gen weights, seeds. The base (K colour) is the arc's VACE input base, except for H+ (S2 files) with k_colour
    render: S2's key-fit render arc/rgb_render. L_gen weights: vse_masks.gen_weight_map with the arc's seen maps
    (w_seen: "args" = --w_seen, None = the S2 weights); L_d only on G pixels nothing earlier sees (with w_seen).
    anchor_colour (with w_seen): weight-0 pixels of the target take the base colour (the anchor render there) instead
    of VACE's, so L_mv (cam.gray_image) and the replay metric see no VACE colour the fit does not train. teachers:
    free-space teachers (fs_teachers); seeds in front of their surface are dropped. Seed info per frame: candidate
    seed-mask pixels (stride grid) on seen / unseen pixels, seeds, dropped by the teachers.
    seen_colour: "files" = what the arc's render step stored (ArcFiles.seen_colour; the flag --seen_colour belongs to
    fan_render / chain_render, the fits only read their files), or "anchor" / "edited". edited: the seen B / G pixels
    take the backward-sampled edited colour (seen_rgb/) at weight w_k (vse_masks.gen_weight_map) instead of VACE's /
    the anchor's.
    Returns (targets, per-frame info, arc-depth info, seed dict, seed info, frames)."""
    a, d = ctx.args, dev()
    w_seen = w_seen_of(a) if w_seen == "args" else w_seen
    sc = files.seen_colour() if seen_colour == "files" else seen_colour
    W, H = ctx.key_size
    frames = []
    for k in s2.accepted_frames(ctx):
        cam = cams[k]
        vace = s2.load_img(files.vace_frame(k), (W, H)).to(d)
        cls = s2.load_cls(files.f("cls", k)).to(d)
        M = s2.load_mask(files.f("mask", k)).to(d)
        _, D_anc, _ = s2.render_np(cam, g_anchor, ctx.pipe)
        sub = "rgb_render" if (files.from_s2 and k_colour == "render") else "rgb_anchor"
        rgb = s2.load_img(files.f(sub, k), (W, H)).to(d)
        K = cls == vm.K_CLS
        target, pinfo = vm.paste_back(vace, rgb, M, a.ring_px, a.feather_px, blend=M & ~K)
        band_m = None
        if int(band_px) > 0:                   # E1 band (item 4), the VACE arc paste-back side: the generator
            blend = M & ~K                     # output after the clamped ring match, ramped from the K interior
            ring = vm.dilate(blend, a.ring_px) & ~blend
            aa, bb = vm.ring_colour_match(vace, rgb, ring, a_range=band_a_range or (1.0 / 3.0, 3.0))
            v_m = (aa[:, None, None] * vace.float() + bb[:, None, None]).clamp(0, 1)
            target, _, band_m, _ = band_blend(v_m, target, rgb, K, int(band_px))
        k_share = float(K.float().mean())
        seen = s2.load_mask(files.seen(k)).to(d) if (w_seen is not None or sc == "edited") else None
        srgb = s2.load_img(files.seen_rgb(k), (W, H)).to(d) if sc == "edited" else None
        frames.append({"k": k, "cam": cam, "target": target, "cls": cls, "M": M, "vace": vace, "rgb": rgb, "seen": seen,
                       "seen_rgb": srgb, "band": band_m,
                       "D0": ctx.teacher.get(cam.image_name, d)["D0"], "D_anc": D_anc, "K": K,
                       "M_e": s2.load_npy(files.moge_e(k)).to(d), "M_o": s2.load_npy(files.moge_o(k)).to(d),
                       "paste": pinfo, "k_share": k_share, "accepted": k_share >= a.accept_k_share})
    D_hats, dinfo = vmo.arc_depth(frames, sigma, a.sigma_k, a.cg_min_px, align=a.moge_align == "affine",
                                  near_max=s2.near_max_of(ctx),
                                  detrend_edges=s2.band_edges(ctx) if a.key_detrend else None)
    views = [vg.View.from_camera(f["cam"]).to(d) for f in frames]
    for i, f in enumerate(frames):
        f["D_hat"], f["U"] = D_hats[i], None
        if D_hats[i] is None:
            continue
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(frames) and D_hats[j] is not None]
        if nb and a.dhat_u == "warp":
            f["U"], _ = vg.reproject_consistency(D_hats[i], views[i], [D_hats[j] for j in nb],
                                                 [views[j] for j in nb], tol_rel=a.dhat_u_tol)
    targets, per, seeds, seed_info = [], [], [], {}
    seed_ks = {int(x) for x in a.arc_seed_frames.split(",") if x.strip()}
    for f, v in zip(frames, views):
        G, B, K = f["cls"] == vm.G_CLS, f["cls"] == vm.B_CLS, f["cls"] == vm.K_CLS
        # fp16 as stored (save_targets): the fit reads the stored W, so "weight 0" must mean the same here
        cls_w = b_as_g_cls(f["cls"], ctx.args)  # reply 31 alignment 2: directional B = generated, weighted as G
        Wm = vm.gen_weight_map(cls_w, f["seen"], f["U"], f["D_hat"], a.w_b, a.w_k, w_seen,
                               seen_colour=sc).half().float()
        if f.get("band") is not None:          # E1 (item 4): the band is a subset of B in the fit, at --w_band
            Wm = torch.where(f["band"], torch.full_like(Wm, float(w_band)), Wm)
        Dm = (G & (f["D_hat"] > 0)) if f["D_hat"] is not None else None
        if Dm is not None and f["seen"] is not None:
            Dm = Dm & ~f["seen"]
        f["W"], f["D_mask"] = Wm, Dm
        if sc == "edited":                     # seen B / G: the colour the seeing edited image shows there
            f["target"] = torch.where((f["seen"] & (G | B))[None], f["seen_rgb"], f["target"])
        if anchor_colour and w_seen is not None:
            # E1 band pixels are exempt from the weight-0 revert: their target is the ramped generator blend that
            # band_blend just computed, which must reach the stored targets / replay / eval even at --w_band 0
            # (the default) - otherwise the arc side of the band arm would reduce to zeroing the band's fit weight
            keep_c = Wm > 0
            if f.get("band") is not None:
                keep_c = keep_c | f["band"]
            f["target"] = torch.where(keep_c[None], f["target"], f["rgb"])
        sg = f["seen"] & (G | B) if f["seen"] is not None else torch.zeros_like(G)
        per.append({"frame": f["k"], "accepted": f["accepted"], "k_share": f["k_share"],
                    "G_share": float(G.float().mean()), "paste": f["paste"],
                    "L_d_px": int(Dm.sum()) if Dm is not None else 0, "w_seen": w_seen,
                    "seen_G_B_share": float(sg.float().mean()),
                    "target_vs_anchor_render_psnr_on_K": vm.psnr_on(f["target"], s2.render_np(
                        f["cam"], g_anchor, ctx.pipe)[0], K)})
        if sc == "edited":
            per[-1].update(seen_colour=sc, seen_edited_vs_anchor_psnr=vm.psnr_on(f["seen_rgb"], f["rgb"], sg))
        if f["k"] in seed_ks and f["D_hat"] is not None and f["accepted"]:
            sd, n = s2.seeds_from(v, f["D_hat"], f["D_anc"], Dm, f["target"], S, a, float(sigma))
            sd, dropped = filter_seeds(sd, teachers, a.tau_add)
            seeds.append(sd)
            sm = Dm[::a.seed_stride, ::a.seed_stride] if Dm is not None else None
            sn = f["seen"][::a.seed_stride, ::a.seed_stride] if f["seen"] is not None else None
            seen_s = s2.load_mask(files.seen(f["k"])).to(d)[::a.seed_stride, ::a.seed_stride] \
                if sn is None and os.path.exists(files.seen(f["k"])) else sn
            seed_info[f["k"]] = {"seeds_in_S": n, "dropped_free_space": dropped, "seeds": n - dropped,
                                 "seed_mask_px_seen": None if sm is None or seen_s is None else int((sm & seen_s).sum()),
                                 "seed_mask_px_unseen": None if sm is None or seen_s is None else
                                 int((sm & ~seen_s).sum())}
        if not f["accepted"]:
            continue
        targets.append(make_target(f["cam"], f["target"], Wm, f["D_hat"], Dm, f["U"], K, name))
    if save:
        save_targets(run, name, targets)
    return targets, per, dinfo, s2.cat_seeds(seeds), seed_info, frames


def make_target(cam, rgb, W, D_hat, D_mask, U, K, name):
    cam.original_image = rgb.float().cpu()
    return {"cam": cam, "rgb": rgb.half().cpu(), "name": cam.image_name, "kind": "arc", "arc": name,
            "W": W.float().cpu(), "D_hat": None if D_hat is None else D_hat.float().cpu(),
            "D_mask": None if D_mask is None else D_mask.cpu(), "U": None if U is None else U.float().cpu(),
            "K": K.cpu()}


def save_targets(run, name, targets):
    root = run.mk("targets", name)
    index = []
    for t in targets:
        k = int(t["name"].split("/")[-1])
        s2.save_png(os.path.join(root, "rgb", f"{k:05d}.png"), t["rgb"].float())
        os.makedirs(os.path.join(root, "w"), exist_ok=True)
        np.save(os.path.join(root, "w", f"{k:05d}.npy"), t["W"].half().numpy())
        s2.save_mask(os.path.join(root, "K", f"{k:05d}.png"), t["K"])
        if t["D_hat"] is not None:
            os.makedirs(os.path.join(root, "dhat"), exist_ok=True)
            np.save(os.path.join(root, "dhat", f"{k:05d}.npy"), t["D_hat"].numpy())
            s2.save_mask(os.path.join(root, "dmask", f"{k:05d}.png"), t["D_mask"])
        if t["U"] is not None:
            os.makedirs(os.path.join(root, "U"), exist_ok=True)
            np.save(os.path.join(root, "U", f"{k:05d}.npy"), t["U"].half().numpy())
        index.append({"frame": k, "name": t["name"]})
    s2.dump(os.path.join(root, "index.json"), {"arc": name, "targets": index})


def stored_frames(run, name):
    """Frame indices of the stored (accepted) targets of an arc (targets/<arc>/index.json)."""
    return [int(it["frame"]) for it in json.load(open(run("targets", name, "index.json")))["targets"]]


def load_targets(ctx, run, name):
    """Targets saved by save_targets (the stored targets are never rewritten: plan step 7)."""
    root = run("targets", name)
    idx = json.load(open(os.path.join(root, "index.json")))
    cams = {c.image_name: c for c in ctx.arcs[name]}
    out = []
    for it in idx["targets"]:
        k = it["frame"]
        rgb = s2.load_img(os.path.join(root, "rgb", f"{k:05d}.png"))
        p = os.path.join(root, "dhat", f"{k:05d}.npy")
        D_hat = s2.load_npy(p) if os.path.exists(p) else None
        D_mask = s2.load_mask(os.path.join(root, "dmask", f"{k:05d}.png")) if D_hat is not None else None
        pu = os.path.join(root, "U", f"{k:05d}.npy")
        U = s2.load_npy(pu) if os.path.exists(pu) else None
        out.append(make_target(cams[it["name"]], rgb, s2.load_npy(os.path.join(root, "w", f"{k:05d}.npy")), D_hat,
                               D_mask, U, s2.load_mask(os.path.join(root, "K", f"{k:05d}.png")), name))
    return out


def key_target(ctx, I_key, kd, valid_key):
    t = s2.key_target(ctx, I_key, kd["D_key"], kd["Cg"], weight=ctx.args.key_weight, valid=valid_key)
    t["arc"] = "K0"
    t["K"] = valid_key.cpu()
    return t


@torch.no_grad()
def replay_errors(ctx, g, targets, own_fit=None):
    """{name: {arc, se_all, n_all, se_K, n_K, se_W, n_W, own_fit}} of g on targets (key: its valid pixels for all and
    W; arcs: all pixels, W = the pixels with L_gen weight > 0 of the STORED target, i.e. what the fit trains)."""
    out = {}
    for t in targets:
        rgb = s2.render_np(t["cam"], g, ctx.pipe)[0].cpu()
        tg = t["rgb"].float()
        allm = t["K"] if t["kind"] == "key" else torch.ones(tg.shape[1:], dtype=torch.bool)
        wm = allm if t["kind"] == "key" or t.get("W") is None else (t.get("W_stored", t["W"]) > 0)
        se, n = vm.sq_err_sum(rgb, tg, allm)
        sk, nk = vm.sq_err_sum(rgb, tg, t["K"])
        sw, nw = vm.sq_err_sum(rgb, tg, wm)
        out[t["name"]] = {"arc": t["arc"], "se_all": se, "n_all": n, "se_K": sk, "n_K": nk, "se_W": sw, "n_W": nw,
                          "psnr_all": psnr_from(se, n), "psnr_K": psnr_from(sk, nk), "psnr_W": psnr_from(sw, nw),
                          "own_fit": own_fit}
    return out


# ---------------------------------------------------------------- warp targets (--warp_targets; rung 2, no generator)
WARP_GROUP = "warp"


def warp_cams(ctx, stride):
    """--warp_targets train: every stride-th camera of the prior training cameras (ctx.prior_cams: the training
    cameras that feed the prior), never a held-out evaluation camera (ctx.held; checked, not assumed)."""
    if int(stride) < 1:
        raise ValueError(f"--warp_stride must be >= 1, got {stride}")
    pool = ctx.prior_cams if getattr(ctx, "prior_cams", None) is not None else ctx.train
    held = {c.image_name for c in getattr(ctx, "held", [])}
    cams = list(pool)[::int(stride)]
    bad = [c.image_name for c in cams if c.image_name in held]
    if bad:
        raise ValueError(f"warp-target cameras {bad} are held-out evaluation cameras (ctx.held)")
    return cams


def warp_e_args(a, arcs):
    """vse_coverage's thresholds for E (build_E) and C_E (coverage_at) with this run's warp tolerances; E's arcs =
    `arcs` (the fan: H+ H- U, minus a held arc; the chain: + C1): never every stored arc (a fan rerun must not read an
    older C1)."""
    import vse_coverage as vc
    if not arcs:
        raise ValueError("warp targets / warp eval need at least one stored arc in E")
    return vc.coverage_args(a, arcs=",".join(arcs), key_s_depth="dkey_cg", arc_s_depth="d0", max_sources=0)


def uncovered_train_mask(D0, C, seen_any, edit_train, margin, disc_rel, s_mask=None):
    """--warp_uncovered orig: the uncovered pixels a warp target trains with the pre-edit look. Uncovered = D0 > 0 and
    no image of E sees the pixel's surface point: neither covered (C) nor in the seen map (seen_any, warp_multi's OR of
    the backward tests; a seen-only pixel shows the EDIT, so the pre-edit look would fight it, even with --warp_seen
    0). Then removed, in this order (each count is of what the earlier rules left): the pixels inside S (s_mask given:
    --unc_exclude_s 1; the edit may change geometry there), on a D0 depth discontinuity (vse_geom.depth_discontinuity
    (D0, disc_rel, 3): silhouettes, where one Gaussian covers both surfaces), within `margin` px (Chebyshev) of an
    edit-trained pixel (edit_train: C, + the seen-only pixels with --warp_seen 1: a Gaussian straddling the boundary
    must not be pulled to both looks). -> (mask (H, W) bool, {uncovered_px, unc_s_px, unc_disc_px, unc_margin_px,
    unc_trained_px})."""
    D0 = vg._sq(D0).float()
    d = D0.device
    unc = (D0 > 0) & ~vg._sq(C).bool().to(d) & ~vg._sq(seen_any).bool().to(d)
    m = unc
    n_s = 0
    if s_mask is not None:
        s = vg._sq(s_mask).bool().to(d)
        n_s = int((m & s).sum())
        m = m & ~s
    disc = vg.depth_discontinuity(D0, disc_rel, 3)
    n_d = int((m & disc).sum())
    m = m & ~disc
    near = vg.within_px(vg._sq(edit_train).bool().to(d), max(int(margin), 0))
    n_m = int((m & near).sum())
    m = m & ~near
    return m, {"uncovered_px": int(unc.sum()), "unc_s_px": n_s, "unc_disc_px": n_d, "unc_margin_px": n_m,
               "unc_trained_px": int(m.sum())}


@torch.no_grad()
def warp_target_maps(sources, D0, view, key_name, cov_args, base_rgb, seen=False, unc=None):
    """One warp target from E (vse_coverage.coverage_at: warp_multi of E onto the ORIGINAL model's D0, no alpha gate):
    rgb = the warped edited colour on the covered pixels C_E (D0 > 0), base_rgb elsewhere (the anchor render, or with
    unc the ORIGINAL model's render: so L_mv / cam.gray_image and any metric see no fake colour on weight-0 pixels);
    W = 1 on C_E, 0 elsewhere (a MASK: --w_warp is the target's "weight", which scales the whole photometric loss, L1
    and D-SSIM; weighted_photo_loss uses W as a weight in L1 but only as a mask in D-SSIM). seen (--warp_seen 1): the
    seen-only pixels (an image of E sees the point, the strict warp rejected it) take the backward-sampled edited
    colour, W = 1 there too. unc (--warp_uncovered orig; {"w", "margin", "disc_rel", "s_mask" (None: S not excluded)}):
    base_rgb must be the original render; the uncovered pixels uncovered_train_mask keeps get W = unc["w"] (their
    colour is base_rgb already). -> (rgb (3, H, W), W (H, W), C (H, W) bool, seen_only (H, W) bool, counts {d0_px,
    covered_px, seen_only_px, trained_px (W = 1: the edit-trained pixels)}, with unc + uncovered_train_mask's)."""
    import vse_coverage as vc
    D0 = vg._sq(D0).float()
    rgb_w, C, seen_m, _, info = vc.coverage_at(sources, D0, view, key_name, cov_args, seen_colour=seen)
    d = D0.device
    v = D0 > 0
    C = C.bool().to(d) & v
    so = seen_m.bool().to(d) & v & ~C
    base_rgb = base_rgb.float().to(d)
    rgb = torch.where(C[None], rgb_w.float().to(d), base_rgb)
    train = C
    if seen:
        rgb = torch.where(so[None], info["seen_rgb"].float().to(d), rgb)
        train = C | so
    W = train.float()
    cnt = {"d0_px": int(v.sum()), "covered_px": int(C.sum()), "seen_only_px": int(so.sum()),
           "trained_px": int(train.sum())}
    if unc is not None:
        um, ucnt = uncovered_train_mask(D0, C, seen_m, train, unc["margin"], unc["disc_rel"], unc.get("s_mask"))
        W = torch.where(um, torch.full_like(W, float(unc["w"])), W)
        cnt.update(ucnt)
    return rgb, W, C, so, cnt


@torch.no_grad()
def build_warp_targets(ctx, sources, cams, base_render, key_name, cov_args, w_warp, min_cov, seen=False, unc=None):
    """Warp targets at `cams` (warp_cams) from E (`sources`, vse_coverage.build_E) on each camera's teacher D0
    (ctx.teacher: the original model's depth, 0 where A0 < 0.5), base_render(cam) -> (3, H, W) the render behind the
    edited pixels: the anchor model's render (fan: the S2 key state; chain: the fan state), or with unc the ORIGINAL
    model's (--warp_uncovered orig). A camera whose covered share of its D0 pixels is below min_cov gets none; with unc
    min_cov drops none (a camera with no coverage is a pure pre-edit anchor), only a camera with no trained pixel at
    all. unc: {"w": --w_unc, "margin": --unc_margin, "exclude_s": --unc_exclude_s, "disc_rel"} or None (off); with
    exclude_s the camera's teacher S mask is required. Every target is a fit target dict (kind / group 'warp', W =
    the trained pixels' map (1 edited, w_unc pre-edit, 0 untrained), "weight" = w_warp on the whole photometric loss,
    no D_hat / D_mask / U: no L_d, K = C_E) on a shallow COPY of the camera whose original_image is the target (the
    shared training camera keeps its own); targets stay on the CPU. They are no replay entry and never a warp source
    (E is built before them, from the stored edited images only). -> (targets, info: per-camera covered / seen-only
    share and used flag, counts; with unc also per camera the uncovered / uncovered-trained share of the D0 pixels and
    the excluded counts, and the totals in info["uncovered"])."""
    import copy
    d = dev()
    out, per, utot = [], {}, {}
    for cam in cams:
        name = cam.image_name
        te = ctx.teacher.get(name, d)
        D0 = te["D0"]
        view = vg.View.from_camera(cam).to(d)
        uc = None
        if unc is not None:
            if unc["exclude_s"] and te["s_mask"] is None:
                raise ValueError(f"--unc_exclude_s 1 needs the teacher S mask at {name} (set_support not run)")
            uc = {"w": float(unc["w"]), "margin": int(unc["margin"]), "disc_rel": float(unc["disc_rel"]),
                  "s_mask": te["s_mask"] if unc["exclude_s"] else None}
        rgb, W, C, so, cnt = warp_target_maps(sources, D0, view, key_name, cov_args, base_render(cam), seen=seen,
                                              unc=uc)
        share = cnt["covered_px"] / cnt["d0_px"] if cnt["d0_px"] else 0.0
        if uc is None:
            use = cnt["d0_px"] > 0 and share >= float(min_cov)
        else:
            use = cnt["trained_px"] + cnt["unc_trained_px"] > 0
        per[name] = {"covered_share": share, "seen_only_share": cnt["seen_only_px"] / max(cnt["d0_px"], 1),
                     "trained_share": cnt["trained_px"] / max(int(W.numel()), 1), "used": bool(use)}
        if uc is not None:
            n0 = max(cnt["d0_px"], 1)
            per[name].update({"uncovered_share": cnt["uncovered_px"] / n0,
                              "uncovered_trained_share": cnt["unc_trained_px"] / n0,
                              "unc_excluded_px": {"s": cnt["unc_s_px"], "disc": cnt["unc_disc_px"],
                                                  "margin": cnt["unc_margin_px"]},
                              "below_min_cov": bool(share < float(min_cov))})
            if use:
                for k in ("d0_px", "covered_px", "trained_px", "uncovered_px", "unc_s_px", "unc_disc_px",
                          "unc_margin_px", "unc_trained_px"):
                    utot[k] = utot.get(k, 0) + cnt[k]
        if not use:
            continue
        rgb_h = rgb.half().cpu()
        tc = copy.copy(cam)
        tc.original_image = rgb_h.float()          # = what the photometric loss trains (fp16 as the arc targets)
        out.append({"cam": tc, "rgb": rgb_h, "name": f"{WARP_GROUP}/{name}", "kind": WARP_GROUP,
                    "arc": WARP_GROUP, "group": WARP_GROUP, "W": W.float().cpu(), "D_hat": None, "D_mask": None,
                    "U": None, "K": C.cpu(), "weight": float(w_warp)})
    used = [n for n, v in per.items() if v["used"]]
    info = {"cameras": len(cams), "targets": len(out),
            "skipped_low_coverage": [] if unc is not None else [n for n in per if n not in used],
            "covered_share_mean_used": float(np.mean([per[n]["covered_share"] for n in used])) if used else None,
            "per_camera": per}
    if unc is not None:
        n0 = max(utot.get("d0_px", 0), 1)
        info["skipped_no_trained"] = [n for n in per if n not in used]
        info["uncovered"] = {
            "mode": unc.get("mode", "orig"), "w_unc": float(unc["w"]), "margin_px": int(unc["margin"]),
            "exclude_s": int(bool(unc["exclude_s"])), "disc_rel": float(unc["disc_rel"]),
            "uncovered_share": utot.get("uncovered_px", 0) / n0,
            "uncovered_trained_share": utot.get("unc_trained_px", 0) / n0,
            "covered_share": utot.get("covered_px", 0) / n0, "totals_px": utot,
            "below_min_cov_used": [n for n in used if per[n]["below_min_cov"]],
            "shares_of": "the D0 pixels of the used cameras"}
    return out, info


def exclude_dropped(sources, drop):
    """Sources of E (vse_coverage.build_E) lose the pixels drop[name] marks as colour sources (valid &= ~mask), in
    place. drop None / {}: nothing. -> number of source pixels excluded (valid before, not after)."""
    n = 0
    for s in sources:
        m = (drop or {}).get(s["name"])
        if m is None:
            continue
        m = m.bool().to(s["valid"].device)
        n += int((s["valid"] & m).sum())
        s["valid"] = s["valid"] & ~m
    return n


def warp_groups(a, base):
    """vse_s1.fit groups= with the warp group: the groups of `base` ({name: share}) keep their proportions and share
    1 - p_warp of the non-key draws, the warp group gets p_warp."""
    p = float(a.p_warp)
    if not 0.0 < p < 1.0:
        raise ValueError(f"--p_warp must be in (0, 1), got {p}")
    tot = sum(base.values())
    return {**{k: (1.0 - p) * v / tot for k, v in base.items()}, WARP_GROUP: p}


def unc_config(a, start_ok=False):
    """--warp_uncovered orig / start -> build_warp_targets' unc dict ({"mode", "w", "margin", "exclude_s",
    "disc_rel"}); '' -> None. Checks the values (w_unc > 0, unc_margin >= 0). start (G3: the uncovered-pixel target
    is the START-STATE render, never the original GW) is refused loudly unless the caller resolved a start state
    (start_ok: k1_fit passes an unc_base; the fan / chain fits never do)."""
    if not getattr(a, "warp_uncovered", ""):
        return None
    if a.warp_uncovered not in ("orig", "start"):
        raise ValueError(f"--warp_uncovered must be '', 'orig' or 'start', got {a.warp_uncovered!r}")
    if a.warp_uncovered == "start" and not start_ok:
        raise SystemExit("[vse_s3] --warp_uncovered start needs a start state (G3 k1_fit only; a fan / chain fit "
                         "has no --start_state and must use '' or 'orig')")
    if not a.w_unc > 0:
        raise ValueError(f"--w_unc must be > 0, got {a.w_unc}")
    if int(a.unc_margin) < 0:
        raise ValueError(f"--unc_margin must be >= 0, got {a.unc_margin}")
    return {"mode": a.warp_uncovered, "w": float(a.w_unc), "margin": int(a.unc_margin),
            "exclude_s": bool(a.unc_exclude_s), "disc_rel": float(a.disc_rel)}


def fit_warp_targets(ctx, run, arcs, anchor, I_key, valid_key, kd, drop=None, roots=None, extra_keys=(),
                     unc_base=None):
    """--warp_targets train for a fit: E = K0 + the stored targets of `arcs` (vse_coverage.build_E: K0 at D0 with the
    key's D_key on Cg, arc targets at D0, only their W > 0 pixels), the targets at warp_cams, the anchor model's
    render elsewhere (--warp_uncovered orig: the ORIGINAL model's render ctx.g0 elsewhere, the trained uncovered pixels
    at --w_unc; the anchor is not rendered). Built once at fit start (E is freed before the fit). drop ({source name:
    (H, W) bool}, the chain fit's replay K-drop masks): those pixels are no colour source either (the fit dropped them
    from its replay, the warp must not bring them back from other views); None (the fan) = E as vse_coverage builds
    it. G3 (defaults byte-identical): roots = {arc name: targets root dir} when E spans two run dirs (fan arcs in
    --g2_run, K1 arcs here; default run("targets") for every arc); extra_keys = further key images for build_E, each
    (name, I, kd, cam), built by the same dkey_cg rule as K0 (K1); unc_base = the model behind the uncovered pixels
    (--warp_uncovered start: the start state; default None = ctx.g0 for 'orig'). -> (targets, info)."""
    import vse_coverage as vc
    a = ctx.args
    if not a.w_warp > 0:
        raise ValueError(f"--w_warp must be > 0, got {a.w_warp}")
    unc = unc_config(a, start_ok=unc_base is not None)
    t0 = time.time()
    ca = warp_e_args(a, arcs)
    sources, e_info = vc.build_E(ctx, s2, run("targets"), ca, I_key, valid_key, kd, dev(), roots=roots,
                                 extra_keys=extra_keys)
    n_drop = exclude_dropped(sources, drop)
    cams = warp_cams(ctx, a.warp_stride)
    base = anchor if unc is None else (unc_base if unc_base is not None else ctx.g0)
    tg, info = build_warp_targets(ctx, sources, cams, lambda c: s2.render_np(c, base, ctx.pipe)[0],
                                  ctx.key.image_name, ca, a.w_warp, a.warp_min_cov, seen=bool(a.warp_seen), unc=unc)
    del sources
    info = {"mode": a.warp_targets, "stride": int(a.warp_stride), "w_warp": float(a.w_warp),
            "w_warp_scales": "target weight x (L1 + D-SSIM), W = 0/1 mask" if unc is None else
            "target weight x (L1 + D-SSIM); W = 1 edited / w_unc pre-edit / 0 (weights L1, masks D-SSIM)",
            "p_warp": float(a.p_warp), "min_cov": float(a.warp_min_cov), "seen": int(a.warp_seen),
            "E": {"sources": e_info["sources"], "arcs": {k: len(v["frames"]) for k, v in e_info["arcs"].items()},
                  "key": e_info["key"]}, **info, "seconds": time.time() - t0}
    if drop is not None:
        info["E"]["replay_k_dropped_px"] = n_drop
    if unc is None:
        log(f"warp targets: {info['targets']} of {info['cameras']} prior cameras (every {a.warp_stride}th; covered "
            f"share < {a.warp_min_cov} skipped: {len(info['skipped_low_coverage'])}), E = K0 + {info['E']['arcs']}, "
            f"mean covered share {info['covered_share_mean_used']}, {info['seconds']:.0f} s")
    else:
        u = info["uncovered"]
        log(f"warp targets + uncovered pre-edit pixels (w_unc {u['w_unc']}, margin {u['margin_px']} px, S excluded "
            f"{u['exclude_s']}): {info['targets']} of {info['cameras']} prior cameras (every {a.warp_stride}th; none "
            f"dropped for coverage, {len(u['below_min_cov_used'])} below {a.warp_min_cov} kept as pre-edit anchors; "
            f"no trained px: {len(info['skipped_no_trained'])}), E = K0 + {info['E']['arcs']}, covered share "
            f"{u['covered_share']:.3f}, uncovered {u['uncovered_share']:.3f}, uncovered trained "
            f"{u['uncovered_trained_share']:.3f} of the D0 px, {info['seconds']:.0f} s")
    return tg, info


def per_sector_block(cov, mnames):
    """G3 k1_eval: run_coverage's per-camera coverage / covered-PSNR / glitter numbers pooled into azimuth sectors
    A..F about the pivot relative to K0 (vse_coverage.azimuth_sector; sector A holds the cameras nearest K0,
    e.g. kitchen's 0885/0913/0922/0931/0894). Output-additive: read from the metrics run_coverage already emits."""
    import vse_coverage as vc
    hull = cov["cameras"]["hull"]["per_camera"]
    per_cov = cov["coverage_per_camera"]
    sec = {}
    for n, h in hull.items():
        if n in per_cov:
            sec.setdefault(vc.azimuth_sector(h["az_deg"]), []).append(n)
    out = {}
    for s_, names in sorted(sec.items()):
        d0 = sum(per_cov[n]["d0_px"] for n in names)
        entry = {"cameras": len(names), "names": sorted(names),
                 "covered_share": sum(per_cov[n]["covered_px"] for n in names) / max(d0, 1),
                 "seen_only_share": sum(per_cov[n]["seen_only_px"] for n in names) / max(d0, 1)}
        for m in mnames:
            per = cov["models"][m]["per_camera"]
            have = [n for n in names if n in per and "se_cov" in per[n]]
            se, cnt = sum(per[n]["se_cov"] for n in have), sum(per[n]["n_cov"] for n in have)
            entry[m] = {"cameras_scored": len(have), "psnr_covered": psnr_from(se, cnt) if cnt else None,
                        "glitter_px": sum(per[n].get("glitter", 0) for n in have),
                        "glitter_covered_px": sum(per[n].get("glitter_cov", 0) for n in have),
                        "glitter_uncovered_px": sum(per[n].get("glitter_unc", 0) for n in have)}
        out[s_] = entry
    return out


def warp_eval_block(ctx, run, stage, g_cur, arcs, I_key, valid_key, kd, roots=None, extra_keys=(), base_model=None,
                    tag=None, extra_models=None):
    """fan_eval / chain_eval 'warp_eval' (info, no bar): vse_coverage.run_coverage at the held-out cameras for the
    current model (E = K0 + the stored targets of `arcs`, warped onto D0): near / far covered share, render-vs-warp
    PSNR on covered pixels, glitter on covered / seen-only / uncovered pixels (vs the original model). Grids and the
    full metrics in warp_eval_<stage>/. G3 (defaults byte-identical): roots / extra_keys as fit_warp_targets;
    base_model = the keep reference model scored INSTEAD of the original GW (the k1 eval passes the start state, so
    its keep-clean row is what this fit inherits), plus the per-sector block (azimuth bins A..F about the pivot,
    pooled from run_coverage's per-camera numbers). V6 (defaults byte-identical): tag = the output dir / block name
    warp_eval_<tag> (default the stage; refit_all's E_old block), extra_models = {name: model} scored after the
    original by the same evaluator (model path __<name>__; refit_all: the fan model)."""
    import types
    import vse_coverage as vc
    t0 = time.time()
    ca = warp_e_args(ctx.args, arcs)
    ca.run = run.root
    sources, e_info = vc.build_E(ctx, s2, run("targets"), ca, I_key, valid_key, kd, dev(), roots=roots,
                                 extra_keys=extra_keys)
    out = run.mk(f"warp_eval_{tag or stage}")
    if base_model is None:
        xm = dict(extra_models or {})
        s2c = types.SimpleNamespace(render_np=s2.render_np, load_state=lambda ctx_, p: (
            xm.get(p[2:-2], g_cur) if p.startswith("__") else g_cur, None, {"extras": {}}))
        models = [("original", None)] + [(n, f"__{n}__") for n in xm] + [(stage, f"{stage}_fit/state.pt")]
    else:                                      # keep reference = the start state, not the original GW
        s2c = types.SimpleNamespace(render_np=s2.render_np,
                                    load_state=lambda ctx_, p: ((base_model if p == "__start__" else g_cur), None,
                                                                {"extras": {}}))
        models = [("start", "__start__"), (stage, f"{stage}_fit/state.pt")]
    mnames = [m for m, _ in models]
    # base_model also becomes run_coverage's keep / glitter reference r0 (keep clean of 'start' = 0), so the keep
    # numbers really are measured against the inherited start-state look, not the pre-edit ctx.g0
    cov = vc.run_coverage(ctx, s2c, ca, models, sources, out, s1.save_grid, (), e_info, keep_ref=base_model)
    del sources
    cov["seconds"] = time.time() - t0
    s2.dump(os.path.join(out, "metrics.json"), cov)
    keep = ("cameras", "glitter_px", "glitter_share", "glitter_covered_px", "glitter_seen_only_px",
            "glitter_uncovered_px", "glitter_covered_share", "glitter_seen_share", "psnr_covered",
            "psnr_covered_scored", "far_bands", "s_alpha_deficit")      # V6: vse_coverage's far bands / in-S alpha
    blk = {"dir": f"warp_eval_{tag or stage}", "E": {"sources": e_info["sources"],
                                               "arcs": {k: len(v["frames"]) for k, v in e_info["arcs"].items()}},
           "coverage": {k: {kk: v.get(kk) for kk in ("cameras", "covered_share", "covered_share_out_s",
                                                       "seen_only_share")}
                        for k, v in cov["coverage"].items()},
           "models": {m: {k: {kk: v.get(kk) for kk in keep} for k, v in cov["models"][m]["sets"].items()}
                      for m in mnames},
           "seconds": cov["seconds"]}
    if base_model is not None:                 # per-sector pooling (azimuth bins A..F; vse_coverage.azimuth_sector)
        blk["per_sector"] = per_sector_block(cov, mnames)
    fs = blk["models"][stage].get("far", {})
    log(f"warp_eval ({stage}): far covered share {blk['coverage'].get('far', {}).get('covered_share')}, far PSNR on "
        f"covered {fs.get('psnr_covered')}, far glitter {fs.get('glitter_px')} px (covered "
        f"{fs.get('glitter_covered_px')}, uncovered {fs.get('glitter_uncovered_px')})")
    return blk


def run_fit(ctx, g, anc, targets, iters, time_s, tag, S, diag=None, groups=None, prune_hook=None, lr_warmup=0,
            color_lr=None):
    """s1.fit with S2's arc-fit settings. diag is also evaluated before the first step (trace "it" 0: right after
    the seed rows were added, before any optimizer step); prune_hook: FreeSpaceGuard (its counts -> stats);
    color_lr: s2.color_lr tuple instead of the arc fit's (--fan_start orig: the key fit's)."""
    a = ctx.args
    tr0 = diag(g) if diag is not None else None
    if tr0 is not None:
        log(f"{tag} it 0 (seeded, before the first step) rows {g._xyz.shape[0]} {json.dumps(tr0)}")
    st = _fit(ctx, g, anc, targets, iters, time_s, tag, S, diag, groups, prune_hook, lr_warmup, color_lr)
    if tr0 is not None:
        st["trace"] = [{"it": 0, **tr0}] + st.get("trace", [])
    fm = prune_hook.final_mask(g, anc) if prune_hook is not None and hasattr(prune_hook, "final_mask") else None
    if fm is not None:                     # the extent veto after the repair iterations (no grace, locked rows never)
        n = anc.prune(fm, None)
        prune_hook.counts["extent_final_pruned"] += n
        st["rows_end"] = int(g._xyz.shape[0])
        anc.assert_locked_intact()
        # nothing repairs this prune: the trace's last entry is the saved state (key PSNR after it), next to the
        # fit's own "final" entry (before it), so its cost is visible before fan_eval
        tr = diag(g) if diag is not None and n else None
        if tr is not None:
            st.setdefault("trace", []).append({"it": st.get("iterations", 0), "after_extent_final": True,
                                               "extent_final_pruned": n, **tr})
        log(f"{tag} extent veto after the fit: {n} rows pruned, rows {g._xyz.shape[0]}"
            + (f" {json.dumps(tr)}" if tr is not None else ""))
    if prune_hook is not None:
        st["free_space_guard"] = dict(prune_hook.counts)
    return st


def _fit(ctx, g, anc, targets, iters, time_s, tag, S, diag, groups, prune_hook, lr_warmup=0, color_lr=None):
    a = ctx.args
    return s1.fit(ctx, g, anc, targets, iters, priors=True, support=S, xyz_lr0=a.s2_xyz_lr0,
                  xyz_decay=a.s2_xyz_lr_decay, p_key=a.arc_p_key, time_limit=time_s, tag=tag,
                  prior_cams=ctx.prior_cams, lambda_d=a.lambda_d, d_ramp_frac=a.d_ramp_frac,
                  s_xyz_mult=a.s2_s_xyz_mult if S is not None else 1.0, anc_extra="s2_q0_soft",
                  anc_extra_weight=a.q0_soft_weight,
                  color_lr=color_lr or s2.color_lr(a, a.arc_dc_lr, a.arc_rest_lr_mult),
                  prune_until=s2.prune_until(a, iters), prune_until_time=s2.prune_until_time(a, time_s), diag=diag,
                  groups=groups, prune_hook=prune_hook, lr_warmup=lr_warmup)


def seed_all(a):
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)


def lock_ref(run, key_st, stage="fan_fit"):
    """The locked-rows reference of the run's fan fit: fan_fit/lock_ref.pt (--fan_start orig: the start state after
    the lockout) when it exists, else the S2 key state (key start). stage (V6): refit_all_fit's own lock_ref.pt."""
    p = run(stage, "lock_ref.pt")
    return torch.load(p, map_location="cpu", weights_only=False) if os.path.exists(p) else key_st


def orig_start(ctx, run, kd, I_key, S, sigma, fan_seeds, lockout=True, ref_path=None):
    """--fan_start orig: the ORIGINAL GW model + the key fit's seed rows (vse_s2.key_seeds on the S2 key depth D_key /
    Cg) + the fan seeds, the key fit's lockout (geometry of original rows outside S), no Q0 lock. The locked rows get
    s2_lock_id as at the key step, and the start state is saved as fan_fit/lock_ref.pt (locked_rows_check reference
    for fan_fit / fan_eval / chain_fit). lockout=False (--g2_fv): s2.key_lockout is NOT applied (the FV gate replaces
    it; apply_g2_fv refuses a model with locked rows), s2_lock_id stays all zero and lock_ref.pt records the unlocked
    start state. -> (g, anc, info)."""
    d = dev()
    view = vg.View.from_camera(ctx.key).to(d)
    kseed, n_kseed = s2.key_seeds(ctx, view, kd["D_key"].to(d), kd["D0"].to(d), kd["Cg"].to(d), I_key.to(d), S, sigma)
    g, anc = s1.fresh_model(ctx, seed=s2.cat_seeds([kseed] + list(fan_seeds)))
    lk = s2.key_lockout(ctx, g, anc, S) if lockout else \
        torch.zeros(g._xyz.shape[0], dtype=torch.bool, device=d)
    with torch.no_grad():
        ids = torch.zeros(g._xyz.shape[0], dtype=torch.int64, device=d)
        lck = anc.locked_any
        ids[lck] = torch.arange(1, int(lck.sum()) + 1, device=d)
        g.register_extra("s2_lock_id", ids, "zero")
    # ref_path (V6 refit_all): its own lock reference; None = fan_fit/lock_ref.pt (today)
    s2.save_state(ref_path or run("fan_fit", "lock_ref.pt"), g, anc, {"S": s2.pack_support(S), "fan_start": "orig"})
    info = {"fan_start": "orig", "key_seed_rows": int(n_kseed), "rows": int(g._xyz.shape[0]),
            "lockout_rows": int(lk.sum()), "q0_lock": False}
    if not lockout:
        info["lockout"] = False
    log(f"fan start = ORIGINAL GW: {json.dumps(info)}")
    return g, anc, info


# ------------------------------------------------------- G2: FV gate / step scale in place of the lockout (--g2_fv)
def start_state_of(a):
    """G3: the state.pt the k1 iteration starts from: --start_state, else <g2_run>/fan_fit/state.pt, else ''."""
    return getattr(a, "start_state", "") or (os.path.join(a.g2_run, "fan_fit", "state.pt")
                                             if getattr(a, "g2_run", "") else "")


def g2_fv_mode(a, stage="fan"):
    """--g2_fv validation (pure; CPU-tested): "fv" = the G2 FV gate / step scale replaces the key lockout
    (docs/vse/fewview_plan.md section 4.1), "lockout" = the existing fit (the default; with every FV flag at its
    off default the fit is byte-identical to before the flag). The two mechanisms are mutually exclusive;
    apply_g2_fv re-checks that on the built model. stage "k1" (G3): the fan_start check is replaced by "a start
    state is resolvable" (the k1 fit starts from --start_state / --g2_run, which is unlocked; --fan_start is the
    fan's business); everything else identical, and the chain fit keeps its own refusal."""
    on = {k: float(getattr(a, k, 0.0) or 0.0) for k in ("fv_gate_tau", "fv_step_scale")}
    on = {k: v for k, v in on.items() if v > 0}
    if not int(getattr(a, "g2_fv", 0) or 0):
        off = sorted(on) + [k for k in ("fv_lr_warmup", "g2_fv_struct", "g2_prune_newborn_only",
                                        "g2_split_newborn_only")
                            if int(getattr(a, k, 0) or 0)]
        if off:
            raise SystemExit(f"[vse_s3] {off} need --g2_fv 1: the FV flags change the lockout fit, they never "
                             f"run beside it")
        return "lockout"
    if stage == "k1":
        if not start_state_of(a):
            raise SystemExit("[vse_s3] --g2_fv 1 with a k1 step needs a resolvable start state: --start_state, or "
                             "--g2_run whose fan_fit/state.pt is the default")
    elif getattr(a, "fan_start", "key") != "orig":
        raise SystemExit("[vse_s3] --g2_fv 1 needs --fan_start orig: the key start loads the S2 key state, which "
                         "carries the key fit's lockout, and lockout and FV gate are mutually exclusive")
    if not on:
        raise SystemExit("[vse_s3] --g2_fv 1 needs --fv_gate_tau > 0 and/or --fv_step_scale > 0 (with neither, the "
                         "fit would run without lockout OR gate)")
    if int(getattr(a, "g2_fv_struct", 0) or 0) and "fv_gate_tau" not in on:
        raise SystemExit("[vse_s3] --g2_fv_struct 1 needs --fv_gate_tau > 0: the protection fixes rows with "
                         "fv_train False, and on a step-scale-only arm no gate is ever set, so nothing would be "
                         "protected while the log and metrics said 'struct on'")
    return "fv"


def fan_seq_arcs(a):
    """--fan_sources / --fan_seq validation (pure; CPU-tested; main calls it before any step) -> the fan arcs whose
    warp sources are K0 + H+'s accepted targets (V3 seqK), [] = k0 (today, byte-identical). seq needs:
      --cov_depth d0: under fitted, target_source / warp_target take every depth from the anchor model, which for
        the fan is the S2 key state: it never saw H+'s generated content, so H+'s copied pixels would be placed and
        depth-tested on the pre-H+ surface;
      --k_colour warp: under render the K colour is the key state's render, which never saw that content either
        (U's K pixels would be K by class but show the key state's colour, not H+'s);
    and refuses --hold_arc H+ (H+'s content would reach the leave-H+-out fit through U's K). Only --fan_seq U is
    implemented; 'U,H-' (TODO) needs U's VACE + MoGe before H- is rendered = new DAG nodes. A non-default --fan_seq
    without seq is refused too (it would change nothing)."""
    seq = [x.strip() for x in str(getattr(a, "fan_seq", "U")).split(",") if x.strip()]
    if getattr(a, "fan_sources", "k0") != "seq":
        if seq != ["U"]:
            raise SystemExit(f"[vse_s3] --fan_seq {getattr(a, 'fan_seq', '')!r} needs --fan_sources seq (with k0 "
                             f"every new fan arc warps K0 only)")
        return []
    if seq != list(FAN_SEQ_IMPLEMENTED):
        raise SystemExit(f"[vse_s3] --fan_seq {getattr(a, 'fan_seq', '')!r}: only {','.join(FAN_SEQ_IMPLEMENTED)!r} "
                         f"is implemented (U's K from K0 + H+'s 16 accepted targets; H+ exists from S2 before the "
                         f"fan). 'U,H-' needs U's VACE + MoGe before H- is rendered, i.e. new DAG nodes "
                         f"fan_render2 / vace_fan2 / moge_fan2 (docs/vse/vse_v2_plan.md V3, full version): TODO")
    if getattr(a, "cov_depth", "fitted") != "d0":
        raise SystemExit("[vse_s3] --fan_sources seq needs --cov_depth d0: under 'fitted' the warp depths of U's "
                         "frames and of H+'s targets as sources come from the S2 key state, which never saw H+'s "
                         "generated content")
    if getattr(a, "k_colour", "render") != "warp":
        raise SystemExit("[vse_s3] --fan_sources seq needs --k_colour warp: under 'render' U's K colour would be the "
                         "S2 key state's render, which never saw the H+ content the warp copies")
    if getattr(a, "hold_arc", "") == "H+":
        raise SystemExit("[vse_s3] --fan_sources seq with --hold_arc H+: H+'s content would reach the leave-H+-out "
                         "fit through U's K pixels")
    return seq


def g2_e_cams(targets):
    """--g2_fv: E = the cameras of the fit's EDIT targets only (K0 + the fitted fan targets; a held arc is excluded
    by construction, it is never in `targets`). A warp target (group/kind 'warp') is refused loudly: warp-target
    cameras (prior training cameras) and held-out / test cameras must never feed the gate signal."""
    bad = [t.get("name") for t in targets if WARP_GROUP in (t.get("group"), t.get("kind"))]
    if bad:
        raise ValueError(f"--g2_fv: warp targets {bad} in E (the gate is computed from the edit set only; pass the "
                         f"edit targets, not targets + warp)")
    return [t["cam"] for t in targets]


def g2_fv_rows(w, cmax, tau, signal, step_scale_px, n_rows):
    """Pure (CPU-tested): the G2 gate mask and per-row step scale from the base model's blend masses over E
    (vg.accumulate_blend_masses: w = blend mass in pixels, cmax = max mean alpha*T per footprint pixel; base = G0,
    or the k1 start state), extended to the fit model's n_rows. w / cmax cover the base rows, which come FIRST in
    the fit model (s1.fresh_model / s2.load_state append the
    seed rows last); the appended seed rows are NOT gated (True) and take full steps (scale 1): they must fit the new
    content, and they are boxed from their birth state instead (the trust refs taken at fit start; densify children
    likewise via end_growth, which also gives newborns step scale 1). -> (gate or None, scale or None), each
    None when its flag is 0."""
    n0, pad = int(w.shape[0]), int(n_rows) - int(w.shape[0])
    if pad < 0:
        raise ValueError(f"fit model has {n_rows} rows < the {n0} G0 rows the masses were computed on")
    gate = scale = None
    if float(tau) > 0:
        sig = w if signal == "w" else cmax
        gate = torch.cat([sig >= float(tau), torch.ones(pad, dtype=torch.bool, device=w.device)])
    if float(step_scale_px) > 0:
        scale = torch.cat([(w.float() / float(step_scale_px)).clamp(0.0, 1.0),
                           torch.ones(pad, dtype=torch.float32, device=w.device)])
    return gate, scale


# The per-row parameters of the gate-fixed identity check: the earlier row-level check covered xyz / opacity /
# base colour only; scale, rotation and SH (f_rest) are covered here too (G2 round 2 ask).
G2_FIX_ATTRS = {"xyz": "_xyz", "scale": "_scaling", "rotation": "_rotation", "opacity": "_opacity",
                "f_dc": "_features_dc", "f_rest": "_features_rest"}
_G2_FIX_ID = "vse_fv_fix_id"


@torch.no_grad()
def g2_fix_ref(g, gate):
    """--g2_fv identity check, fit-start half (apply_g2_fv): register vse_fv_fix_id (gate-fixed rows get 1..K in
    row order, "zero" inheritance so densify children and seeds never count as original gate-fixed rows) and
    return the fixed rows' parameter values (cpu) as the reference g2_fix_identity compares against at fit end."""
    fixed = ~gate.bool()
    ids = torch.zeros(fixed.shape[0], dtype=torch.int64, device=g._xyz.device)
    ids[fixed] = torch.arange(1, int(fixed.sum()) + 1, device=g._xyz.device)
    g.register_extra(_G2_FIX_ID, ids, "zero")
    return {name: getattr(g, attr).detach()[fixed].cpu().clone() for name, attr in G2_FIX_ATTRS.items()}


@torch.no_grad()
def g2_fix_identity(g, ref):
    """--g2_fv identity check, fit-end half (step_fan, CPU-tested): the surviving gate-fixed rows
    (vse_fv_fix_id > 0, matched to the reference by id so prune / densify reordering cannot misalign them) vs
    their fit-start values, over ALL per-row parameters: xyz, scale, rotation, opacity, f_dc and f_rest (SH).
    Returns {fixed_rows, survived, changed_rows, max_abs_d} so the metrics package shows "0 changed rows"
    explicitly (gate + --g2_fv_struct: every gate-fixed row must survive bit-identical)."""
    ids = g.extras[_G2_FIX_ID].detach().cpu()
    rows = torch.nonzero(ids > 0).squeeze(1)
    j = ids[rows] - 1
    out = {"fixed_rows": int(ref["xyz"].shape[0]), "survived": int(rows.numel())}
    changed = torch.zeros(rows.numel(), dtype=torch.bool)
    maxd = {name: 0.0 for name in G2_FIX_ATTRS}
    if rows.numel():
        for name, attr in G2_FIX_ATTRS.items():
            d = (getattr(g, attr).detach().cpu()[rows].float()
                 - ref[name][j].float()).reshape(rows.numel(), -1).abs()
            maxd[name] = float(d.max())
            changed |= d.gt(0).any(1)
    out["changed_rows"] = int(changed.sum())
    out["max_abs_d"] = maxd
    return out


def apply_g2_fv(ctx, run, g, anc, e_cams, stage, base=None):
    """--g2_fv: register the FV gate / step scale on anc, computed ONCE at fit start from the base model's blend
    masses over the edit set E (exactly e_cams = g2_e_cams(targets): K0 + the fitted fan targets' cameras; one shared
    mass implementation with vse_fewview: vg.accumulate_blend_masses). base (G3 k1_fit): the model the masses are
    rendered from; default None = ctx.g0 (byte-identical: the fan). s1.fit picks them up through --fv_gate_tau
    (anc.fv_train -> optimizer_step gate) and --fv_step_scale (fv_step_pre / fv_step_scale_apply). Mutually
    exclusive with the lockout: a model with locked rows is refused. Writes <stage>/g2_fv.pt; returns the info
    block for metrics.json."""
    a = ctx.args
    n_locked = int(anc.locked_any.sum())
    if n_locked:
        raise RuntimeError(f"--g2_fv: {n_locked} locked rows in the anchor state - the key lockout and the FV gate "
                           f"are mutually exclusive (the gate replaces it; start the fit without the lockout)")
    t0 = time.time()
    w, cmax = vg.accumulate_blend_masses(base if base is not None else ctx.g0, e_cams, ctx.pipe)
    gate, scale = g2_fv_rows(w, cmax, a.fv_gate_tau, a.fv_gate_signal, a.fv_step_scale, g._xyz.shape[0])
    info = {"mode": "fv_gate", "e_cameras": [c.image_name for c in e_cams], "gate_tau": float(a.fv_gate_tau),
            "gate_signal": a.fv_gate_signal, "step_scale_px": float(a.fv_step_scale),
            "lr_warmup": int(a.fv_lr_warmup), "g0_rows": int(w.shape[0]),
            "seed_rows_ungated": int(g._xyz.shape[0]) - int(w.shape[0]),
            "base": "g0" if base is None else "start_state"}
    if gate is not None:
        anc.set_fv_train(gate)
        info["gated_out"] = int((~gate).sum())
        anc.g2_fix_start = g2_fix_ref(g, gate)   # fit-end identity check reference (step_fan: g2_fix_identity)
    if scale is not None:
        anc.set_fv_step_scale(scale)
        info.update(step_scale_median=float(scale.median()), zero_step_rows=int((scale == 0).sum()))
    # --g2_fv_struct / --g2_prune_newborn_only / --g2_split_newborn_only: structure protection flags on the
    # anchor state (defaults off)
    anc.fv_struct = bool(int(getattr(a, "g2_fv_struct", 0) or 0))
    anc.prune_newborn_only = bool(int(getattr(a, "g2_prune_newborn_only", 0) or 0))
    anc.split_newborn_only = bool(int(getattr(a, "g2_split_newborn_only", 0) or 0))
    info["fv_struct"] = int(anc.fv_struct)
    info["prune_newborn_only"] = int(anc.prune_newborn_only)
    info["split_newborn_only"] = int(anc.split_newborn_only)
    info["seconds"] = round(time.time() - t0, 1)
    os.makedirs(run(stage), exist_ok=True)
    torch.save({"w": w.cpu(), "cmax": cmax.cpu(), "gate": None if gate is None else gate.cpu(),
                "scale": None if scale is None else scale.cpu(),
                **{k: info[k] for k in ("e_cameras", "gate_tau", "gate_signal", "step_scale_px", "g0_rows",
                                        "seed_rows_ungated")}}, run(stage, "g2_fv.pt"))
    log(f"G2 FV mode (key lockout replaced): E = {len(e_cams)} edit cameras, "
        + (f"gate {a.fv_gate_signal} >= {a.fv_gate_tau}: {info['gated_out']} of {info['g0_rows']} G0 rows gated "
           f"out, " if gate is not None else "no gate, ")
        + (f"step scale full at >= {a.fv_step_scale} px (median {info['step_scale_median']:.4f}, zero-step "
           f"{info['zero_step_rows']}), " if scale is not None else "no step scale, ")
        + f"{info['seed_rows_ungated']} seed rows ungated at full step, struct "
        + f"{'on' if anc.fv_struct else 'off'}, newborn-only prune {'on' if anc.prune_newborn_only else 'off'}, "
        + f"newborn-only split {'on' if anc.split_newborn_only else 'off'}, "
        + f"{info['seconds']} s")
    return info


class Recorder:
    """--record_views: the fan fit recorded as a 2 x 5 grid video of vse_video.spread_views (K0, H+ / U targets,
    held-out cameras by angle) in <run>/video/fit_fan_<N>views.mp4: 3 frames of the original GW, then one frame per
    diag call (it 0 = the start, then every --record_every iterations via vse_s1.TRACE_EVERY). G3 (defaults
    byte-identical): tag names the stage (video fit_<tag>_<N>views.mp4, frame label), arcs the arcs whose middle
    targets join the views, include the held-out cameras forced into the spread (k1: the sector A cameras)."""

    def __init__(self, ctx, run, iters, start, tag="fan", arcs=("H+", "U"), include=()):
        import vse_video as vv
        self.vv, self.ctx, self.iters, self.start, self.tag = vv, ctx, iters, start, tag
        a = ctx.args
        self.views = vv.spread_views(ctx, run, a.record_views, list(arcs), include=include)
        self.titles = [f"{t} ({dg:.0f} deg)" for t, _, dg in self.views]
        self.w = vv.Writer(run.mk("video"), f"fit_{tag}_{len(self.views)}views")
        self.every, self.calls = a.record_every, 0
        self.trace0 = s1.TRACE_EVERY
        s1.TRACE_EVERY = self.every
        base = key_psnr_fn(ctx, *s2.load_key(ctx.s2run, *ctx.key_size)[:2])
        for _ in range(3):
            self.frame(ctx.g0, "ORIGINAL GW kitchen (before any edit)", base(ctx.g0)["key_psnr"])

    @torch.no_grad()
    def frame(self, g, label, kp):
        tiles = [self.vv.fit_w(self.vv.to_pil(s2.render_np(cam, g, self.ctx.pipe)[0]), 320) for _, cam, _ in self.views]
        rows, ct = self.vv.grid_rows(tiles, self.titles)
        self.w.add(self.vv.compose(rows, ct, f"{label}, rows {g._xyz.shape[0]}, key PSNR {kp:.2f} dB; "
                                             f"{len(self.views)} views sorted by angle to K0"))

    def wrap(self, diag):
        def f(g):
            res = diag(g)
            c = self.calls
            it = 0 if c == 0 else (1 if c == 1 else (c - 1) * self.every)
            self.calls += 1
            self.frame(g, f"{self.tag.upper()} fit (start: {self.start}) iteration {min(it, self.iters)}/{self.iters}",
                       res["key_psnr"])
            return res
        return f

    def close(self):
        s1.TRACE_EVERY = self.trace0
        if self.w.n:
            self.w.close(getattr(self.ctx.args, "fit_fps", 8))


# ------------------------------------------------- V3 seqK (--fan_sources seq): U's K from K0 + H+'s accepted targets
def dir_digest(root):
    """sha256 over every file under root (relative path + content hash, sorted) and the file count."""
    import hashlib
    paths = sorted(os.path.relpath(os.path.join(dp, f), root) for dp, _, fs in os.walk(root) for f in fs)
    h = hashlib.sha256()
    for p in paths:
        h.update(p.encode())
        h.update(_sha256(os.path.join(root, p)).encode())
    return {"sha256": h.hexdigest(), "files": len(paths)}


def hplus_targets(ctx, run, g_key, S, sigma):
    """H+'s accepted targets exactly as step_fan_fit builds them (the same build_arc_targets call: S2's arc files,
    the S2 key state as anchor, --k_colour, the K0 free-space teacher for the seeds; the arc's seen maps
    arcs/H+/seen/ must already be written), stored in targets/H+/ (save_targets), then read back as stored (8-bit):
    what fan_fit fits and what a warp source reads are the same files."""
    teachers = fs_teachers(ctx, g_key, [ctx.key])
    files = ArcFiles(run, ctx.s2run, "H+")
    build_arc_targets(ctx, run, files, "H+", arc_cams(ctx, "H+"), g_key, S, sigma, ctx.args.k_colour,
                      teachers=teachers)
    return load_targets(ctx, run, "H+")


def seq_sources(ctx, key_src, targets, g, S):
    """[K0] + one target_source per stored target, in acceptance order (targets/<arc>/index.json): the construction
    step_chain_render uses. warp_multi picks per pixel by z-buffer first; on the same surface (--z_tol_rel) the
    priority is render_arc's source_order: K0 first, then the target whose camera is nearest the frame (there is no
    'acceptance order' priority option; within one arc all 16 frames come from one VACE window anyway)."""
    return [key_src] + [target_source(ctx, t, g, key_src, S) for t in targets]


def k_by_owner(run, name, per, owners):
    """Per frame of arc `name`: the share of the frame that is K with its colour from each owner (owners[i] = label of
    source i: 'K0' / 'H+'; 'none' = K by hole filling, no source), from arcs/<name>/src (index + 1, 0 = none) and
    cls as render_arc stored them; sets per[k]['K_by_owner'] and returns the mean over the kept frames 1..arc_keep-1
    of those shares."""
    labels = list(dict.fromkeys(owners)) + ["none"]
    lut = np.array([labels.index(o) for o in owners] + [labels.index("none")], dtype=np.int64)
    for p in per:
        k = p["frame"]
        src = np.asarray(Image.open(run("arcs", name, "src", f"{k:05d}.png"))).astype(np.int64) - 1
        own = lut[np.where((src >= 0) & (src < len(owners)), src, len(owners))]
        K = s2.load_cls(run("arcs", name, "cls", f"{k:05d}.png")).numpy() == vm.K_CLS
        p["K_by_owner"] = {lb: float((K & (own == i)).mean()) for i, lb in enumerate(labels)}
    return labels


def k_owner_mean(per, labels, last):
    """Mean K share per owner over frames 1..last (the kept frames after frame 0 = the key)."""
    sel = [p for p in per if 1 <= p["frame"] <= last]
    return {lb: float(np.mean([p["K_by_owner"][lb] for p in sel])) if sel else None for lb in labels}


def fan_render_seq(run):
    """The 'seq' block fan_render wrote into arcs/fan_render.json under --fan_sources seq, else None (k0, today)."""
    p = run("arcs", "fan_render.json")
    return json.load(open(p)).get("seq") if os.path.exists(p) else None


def as_stored(t):
    """A built target as save_targets / load_targets would return it (8-bit rgb, fp16 W and U, fp32 D_hat, bool masks),
    without writing it: fan_fit (--fan_sources seq) compares its rebuilt H+ targets with the stored ones this way, so
    the files U's K was warped from are never rewritten."""
    q = dict(t)
    q["rgb"] = ((t["rgb"].float().clamp(0, 1) * 255).round() / 255.0).half()   # save_png, load_img, make_target
    q["W"] = t["W"].half().float()
    q["U"] = None if t.get("U") is None else t["U"].half().float()
    q["K"] = t["K"].bool()
    q["D_hat"] = None if t["D_hat"] is None else t["D_hat"].float()
    q["D_mask"] = None if t["D_mask"] is None else t["D_mask"].bool()
    return q


def seq_sources_check(prev, now, dhat_tol=1e-4, rgb_tol=2.0 / 255 + 1e-6, px_tol=1e-3, dhat_tol_loose=1e-3,
                      w_tol_loose=2e-2):
    """fan_fit vs fan_render (--fan_sources seq): are the H+ targets fan_fit just rebuilt (as_stored) the ones U's K was
    warped from (the stored ones)? Compared on what target_source reads: the frames, rgb (8-bit), W > 0, D_hat (max
    abs diff, scene units) and D_mask; K too; and on what the fit reads besides: the W values and U (fp16, max abs
    diff; U present on the same frames). -> info dict with
      'identical': rgb, W and U exact, no mask pixel differs, D_hat within dhat_tol (the expected outcome: same
        inputs, same code, no randomness in build_arc_targets);
      'consistent': the same frames and D_hat / U presence, rgb within rgb_tol (GPU float noise flipping an 8-bit
        rounding), mismatching mask pixels <= px_tol of all pixels, D_hat within dhat_tol_loose, W and U within
        w_tol_loose. fan_fit refuses to fit only when this fails (a flag that shapes the targets changed, or other
        inputs); it fits the STORED targets either way, so what the fit trains is always what U copied."""
    pn, nn = [t["name"] for t in prev], [t["name"] for t in now]
    out = {"frames_fan_render": pn, "frames_fan_fit": nn, "rgb_max_abs_diff": 0.0, "rgb_mismatch_px": 0,
           "w_pos_mismatch_px": 0, "w_max_abs_diff": 0.0, "u_max_abs_diff": 0.0, "u_presence_mismatch": 0,
           "k_mismatch_px": 0, "dhat_max_abs_diff": 0.0, "dmask_mismatch_px": 0, "dhat_presence_mismatch": 0,
           "pixels": 0}
    if pn != nn:
        out["identical"] = out["consistent"] = False
        return out
    for a, b in zip(prev, now):
        dr = (a["rgb"].float() - b["rgb"].float()).abs()
        out["rgb_max_abs_diff"] = max(out["rgb_max_abs_diff"], float(dr.max()))
        out["rgb_mismatch_px"] += int((dr.amax(0) > 0).sum())
        out["pixels"] += int(a["W"].numel())
        out["w_pos_mismatch_px"] += int(((a["W"] > 0) != (b["W"] > 0)).sum())
        out["w_max_abs_diff"] = max(out["w_max_abs_diff"], float((a["W"].float() - b["W"].float()).abs().max()))
        ua, ub = a.get("U"), b.get("U")
        if (ua is None) != (ub is None):
            out["u_presence_mismatch"] += 1
        elif ua is not None:
            out["u_max_abs_diff"] = max(out["u_max_abs_diff"], float((ua.float() - ub.float()).abs().max()))
        out["k_mismatch_px"] += int((a["K"].bool() != b["K"].bool()).sum())
        if (a["D_hat"] is None) != (b["D_hat"] is None):
            out["dhat_presence_mismatch"] += 1
        elif a["D_hat"] is not None:
            out["dhat_max_abs_diff"] = max(out["dhat_max_abs_diff"], float((a["D_hat"] - b["D_hat"]).abs().max()))
            out["dmask_mismatch_px"] += int((a["D_mask"].bool() != b["D_mask"].bool()).sum())
    masks = out["w_pos_mismatch_px"] + out["k_mismatch_px"] + out["dmask_mismatch_px"]
    pres = out["dhat_presence_mismatch"] + out["u_presence_mismatch"]
    out["identical"] = (out["rgb_max_abs_diff"] == 0.0 and masks == 0 and pres == 0
                        and out["dhat_max_abs_diff"] <= dhat_tol and out["w_max_abs_diff"] == 0.0
                        and out["u_max_abs_diff"] == 0.0)
    out["consistent"] = (pres == 0 and out["rgb_max_abs_diff"] <= rgb_tol
                         and masks <= px_tol * max(out["pixels"], 1) and out["dhat_max_abs_diff"] <= dhat_tol_loose
                         and out["w_max_abs_diff"] <= w_tol_loose and out["u_max_abs_diff"] <= w_tol_loose)
    return out


# ====================================================================== steps
def step_fan_render(ctx, run):
    import vace_edit
    a, d = ctx.args, dev()
    s2run = ctx.s2run
    t0 = time.time()
    key_st, S, sigma, kd, I_key, valid_key, key_path = key_meta(ctx, s2run)
    g, anc, _ = s2.load_state(ctx, s2run("key", "state.pt"))
    src = [key_source(ctx, I_key, kd, g)]          # depth per --cov_depth (fitted: the key state's, as before)
    out, all_ok = {}, True
    edited = a.seen_colour == "edited"
    # H+ (S2's arc): the seen maps of its accepted frames (the key sees the pixel's point) through the same code
    # path, and the reproducibility of S2's K/G/B classes from the same key state. H+'s classes, VACE frames and warp
    # K colour stay S2's (fitted depth) under --cov_depth d0 too: only its seen maps (and --seen_colour edited's
    # colours) follow the flags; h_plus_cls_repro then measures how far the d0 classes are from S2's
    hp = arc_cams(ctx, "H+")
    repro, seen_sh = {}, {}
    run.mk("arcs", "H+", "seen")
    for k in s2.accepted_frames(ctx):
        D1, A1, _ = warp_target(ctx, hp[k], g, src, S)
        view = vg.View.from_camera(hp[k]).to(d)
        _, valid, _, winfo = vm.warp_multi(src, D1, A1, view, tol_rel=a.warp_tol, edge_rel=a.warp_edge_rel,
                                           stretch_px=a.warp_stretch_px, seen_colour=edited)
        seen = winfo.pop("seen_map")
        s2.save_mask(run("arcs", "H+", "seen", f"{k:05d}.png"), seen)
        if edited:
            s2.save_png(run("arcs", "H+", "seen_rgb", f"{k:05d}.png"), winfo.pop("seen_rgb"))
        cls = vm.warp_classes(valid, A1, a.ring_px, a.hole_px, a.k_alpha).cpu()
        cls_s2 = s2.load_cls(s2run("arc", "cls", f"{k:05d}.png"))
        repro[k] = float((cls == cls_s2).float().mean())
        G_B = (cls_s2 == vm.G_CLS) | (cls_s2 == vm.B_CLS)
        seen_sh[k] = float((seen.cpu() & G_B).sum()) / max(int(G_B.sum()), 1)
    mark_seen_colour(run, "H+", a, {"sources": 1})
    log(f"H+ K/G/B classes reproduced vs S2 files (share of equal pixels): {repro}; seen share of G+B: {seen_sh}")
    # V3 seqK (--fan_sources seq; [] = k0, today): H+'s targets (fan_fit's own build, after the seen maps above) are
    # warp sources of the arcs in --fan_seq, after K0; H- stays K0-only
    seq_arcs, src_seq, seq = fan_seq_arcs(a), None, None
    if seq_arcs:
        ts = time.time()
        hp_t = hplus_targets(ctx, run, g, S, sigma)
        src_seq = seq_sources(ctx, src[0], hp_t, g, S)
        seq = {"arcs": seq_arcs, "h_plus_targets": [t["name"] for t in hp_t], "sources": len(src_seq),
               "h_plus_targets_digest": dir_digest(run("targets", "H+")), "priority": "z-buffer, then K0, then the "
               "H+ target whose camera is nearest the frame (render_arc source_order)", "k_by_owner_mean_kept": {},
               "build_seconds": time.time() - ts}
        log(f"seqK: arcs {seq_arcs} warp K0 + {len(hp_t)} stored H+ targets ({len(src_seq)} sources; H+ targets "
            f"built and stored in {time.time() - ts:.0f} s, digest {seq['h_plus_targets_digest']})")
    for name in FAN_NEW:
        cams = arc_cams(ctx, name)
        in_seq = name in seq_arcs
        per, _, _ = render_arc(ctx, run, name, cams, g, src_seq if in_seq else src, I_key, a.k_colour, S=S)
        extra = {"sources": "K0 only", **target_flags(a)}
        if in_seq:                             # K share per owner (K0 / H+ / none) per frame and its kept-frame mean
            labels = k_by_owner(run, name, per, ["K0"] + ["H+"] * (len(src_seq) - 1))
            km = k_owner_mean(per, labels, a.arc_keep - 1)
            seq["k_by_owner_mean_kept"][name] = km
            extra = {"sources": f"K0 + {len(src_seq) - 1} H+ targets (--fan_sources seq)", "fan_sources": "seq",
                     "source_names": [s["name"] for s in src_seq], "k_by_owner_mean_kept": km, **target_flags(a)}
            log(f"seqK arc {name}: K share by owner, mean over frames 1-{a.arc_keep - 1}: {json.dumps(km)}")
        ok, st = arc_stats_and_gate(ctx, run, name, cams, per, ARC_PARAMS[name], extra)
        masks_grid(ctx, run, name, st, vace_edit)
        out[name] = {"k1": st["k_share_frame1"], "g_last": st["g_share_last_kept"], "gate": st["gate"]["pass"]}
        if in_seq:
            out[name]["k_from_h_plus_mean_kept"] = seq["k_by_owner_mean_kept"][name]["H+"]
        all_ok &= ok
    s2.dump(run("arcs", "fan_render.json"), {"arcs": out, "h_plus_cls_repro": repro,
                                             "h_plus_seen_share_of_G_B": seen_sh, "s2_run": s2run.root,
                                             "seconds": time.time() - t0, **target_flags(a),
                                             **({"fan_sources": "seq", "seq": seq} if seq is not None else {})})
    if a.gate and not all_ok:
        raise SystemExit(f"[vse_s3] FAIL-FAST GATE (fan): {json.dumps(out)}; VACE not run (--gate 0 overrides)")
    write_requests(ctx, run, FAN_NEW, key_path, run("moge", "fan_request.json"), run("moge", "fan_done.json"))
    return out


def step_fan_fit(ctx, run):
    a, d = ctx.args, dev()
    s2run = ctx.s2run
    t0 = time.time()
    mode = g2_fv_mode(a)         # "fv" (--g2_fv: FV gate / step scale in place of the lockout) or "lockout"; fail fast
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, s2run)
    g_key, _, _ = s2.load_state(ctx, s2run("key", "state.pt"))
    kt = key_target(ctx, I_key, kd, valid_key)
    teachers = fs_teachers(ctx, g_key, [ctx.key])           # the key-state K0 view: free-space teacher
    targets, info, seeds = [kt], {}, []
    hold = a.hold_arc
    # V3 seqK: fan_render built H+'s targets as warp sources of the --fan_seq arcs; keep them to check that the ones
    # this fit rebuilds (and trains) are the same (None = k0 render, today: nothing read, nothing checked)
    seq = fan_render_seq(run)
    prev_hp, seq_chk = None, None
    if seq is not None:
        if not os.path.exists(run("targets", "H+", "index.json")):
            raise SystemExit(f"[vse_s3] fan_render ran with --fan_sources seq but {run('targets', 'H+')} is missing: "
                             f"rerun FROM=fan_render")
        prev_hp = load_targets(ctx, run, "H+")
    for name in FAN:
        files = ArcFiles(run, s2run, name)
        seq_hp = name == "H+" and prev_hp is not None   # seq: rebuild H+ for the check only, keep the stored files
        tg, per, dinfo, sd, sinfo, _ = build_arc_targets(ctx, run, files, name, arc_cams(ctx, name), g_key, S, sigma,
                                                         a.k_colour, teachers=teachers, save=not seq_hp)
        if seq_hp:
            chk = seq_sources_check(prev_hp, [as_stored(t) for t in tg])
            chk["digest_fan_render"] = seq.get("h_plus_targets_digest")
            chk["digest_fan_fit"] = dir_digest(run("targets", "H+"))
            chk["files_unchanged"] = chk["digest_fan_fit"] == chk["digest_fan_render"]
            log(f"seqK: H+ targets rebuilt by this fit vs the stored ones U's K was warped from: "
                f"{json.dumps(chk)[:700]}")
            if not (chk["consistent"] and chk["files_unchanged"]):
                raise SystemExit(f"[vse_s3] --fan_sources seq: the H+ targets fan_fit rebuilt differ from the stored "
                                 f"ones fan_render warped into {seq.get('arcs')}, or targets/H+/ changed since "
                                 f"fan_render ({json.dumps(chk)[:700]}); a flag that shapes them changed after "
                                 f"fan_render (SEQ_SOURCE_FLAGS) or its inputs did: rerun FROM=fan_render")
            if not chk["identical"]:
                log("seqK: WARNING rebuilt H+ targets are consistent but not bit-identical (GPU float noise); the "
                    "fit trains the stored ones U copied")
            seq_chk, prev_hp = chk, None
        tg = load_targets(ctx, run, name)      # the stored (8-bit) targets: fit, replay reference and eval agree
        if name != hold:                       # LOAO: the held arc's targets are stored (fan_eval scores them), not fit
            targets += tg
            seeds.append(sd)
        info[name] = {"accepted": [int(t["name"].split("/")[-1]) for t in tg], "frames": per, "arc_depth": dinfo,
                      "seeds": sinfo}
        if name == "H+" and seq_chk is not None:
            info[name]["seq_sources_check"] = seq_chk
        if hold:
            info[name]["held_out"] = name == hold
            info[name]["seed_rows_used"] = 0 if name == hold else (0 if sd is None else int(sd["xyz"].shape[0]))
        if name == "H+":                                   # the depth targets are S2's (same inputs): check it
            dev_ = []
            for t in tg:
                p = s2run("arc_fit", "dhat", f"{int(t['name'].split('/')[-1]):05d}.npy")
                if os.path.exists(p) and t["D_hat"] is not None:
                    dev_.append(float((s2.load_npy(p) - t["D_hat"]).abs().max()))
            info[name]["dhat_max_abs_diff_vs_s2"] = max(dev_) if dev_ else None
        log(f"arc {name}: {len(tg)} targets, arc depth {dinfo['mode']} gate {dinfo['gate_pass']}, seeds {sinfo}")
    if hold:
        log(f"LOAO: arc {hold} held out of the fan fit ({len(info[hold]['accepted'])} stored targets and its seeds "
            f"not used); fit targets {len(targets)} (K0 + {[n for n in FAN if n != hold]})")
    ref_key = replay_errors(ctx, g_key, [kt], own_fit="key fit (S2)")
    guard = fit_guard(ctx, teachers, teachers, S, anchor=g_key)     # X1 edit teacher: K0 sees the key state
    # --warp_targets: E = K0 + the fitted arcs' stored targets (a held arc is no source), anchor = the key state; the
    # warp targets join the fit only (not `targets`: no replay reference, no replay entry)
    warp, winfo = [], None
    if a.warp_targets:
        warp, winfo = fit_warp_targets(ctx, run, [n for n in FAN if n != hold], g_key, I_key, valid_key, kd)
    del g_key
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    seed_all(a)
    orig = a.fan_start == "orig"
    start_info = {"fan_start": a.fan_start}
    if orig:
        g, anc, start_info = orig_start(ctx, run, kd, I_key, S, sigma, seeds, lockout=(mode == "lockout"))
        iters, time_s, clr = a.fan_iters_orig, a.fan_time_s_orig, s2.color_lr(a, a.key_dc_lr, a.key_rest_lr_mult)
    else:
        g, anc, _ = s2.load_state(ctx, s2run("key", "state.pt"), seed=s2.cat_seeds(seeds))
        iters, time_s, clr = a.fan_iters, a.fan_time_s, None
        if os.path.exists(run("fan_fit", "lock_ref.pt")):      # an earlier orig-start fit in this dir
            os.remove(run("fan_fit", "lock_ref.pt"))
    if mode == "fv":             # E = the edit targets' cameras only; warp (added below) and held cameras never
        start_info["g2_fv"] = apply_g2_fv(ctx, run, g, anc, g2_e_cams(targets), "fan_fit")
    else:
        log(f"fit mode: key lockout (--g2_fv 0), {int(anc.locked_any.sum())} locked rows")
    diag = key_psnr_fn(ctx, I_key, valid_key)
    rec = Recorder(ctx, run, iters, a.fan_start) if a.record_views > 0 else None
    if rec is not None:
        diag = rec.wrap(diag)
    try:
        stats = run_fit(ctx, g, anc, targets + warp, iters, time_s, "[S3 fan]", S, diag=diag, prune_hook=guard,
                        groups=warp_groups(a, {"rest": 1.0}) if warp else None, color_lr=clr,
                        lr_warmup=a.fv_lr_warmup)
    finally:
        if rec is not None:
            rec.close()
    stats["start"] = start_info
    if mode == "fv":
        # densify-split stats for the whole fit: split PARENTS by birth status (a split deletes its parent);
        # with --g2_split_newborn_only on, split_originals must read 0 explicitly
        start_info["g2_fv"]["densify_split"] = {k: int(v) for k, v in anc.densify_split.items()}
        log(f"G2 FV densify splits (whole fit): {json.dumps(start_info['g2_fv']['densify_split'])}")
        if getattr(anc, "g2_fix_start", None) is not None:
            # identity-check stats at fit end: n gate-fixed rows, n survived, max |d| over every per-row parameter;
            # with --g2_fv_struct on the package must show 0 changed rows explicitly
            start_info["g2_fv"]["identity"] = g2_fix_identity(g, anc.g2_fix_start)
            log(f"G2 FV identity (gate-fixed rows at fit end): {json.dumps(start_info['g2_fv']['identity'])}")
    check = s2.locked_rows_check(lock_ref(run, key_st), g)
    log(f"locked rows vs key state: {json.dumps({k: v for k, v in check.items() if k != 'equal'})}")
    s2.save_state(run("fan_fit", "state.pt"), g, anc, {"S": key_st["meta"]["S"], "sigma": float(sigma),
                                                       "sigma_bands": key_st["meta"].get("sigma_bands")})
    # replay_ref.json: K0 after the S2 key fit + every FITTED arc target after this fit; a held arc (--hold_arc) has
    # no entry: this fit never trained it, so there is no "right after its own fit" PSNR, and a reference rendered
    # from this fit would only make its replay drop read 0 (fan_eval scores it in the 'loao' block instead)
    ref = {**ref_key, **replay_errors(ctx, g, targets[1:], own_fit="fan fit")}
    now_key = replay_errors(ctx, g, [kt])
    s2.dump(run("fan_fit", "replay_ref.json"), ref)
    rt = replay_table(ref, {**ref, **now_key}, a.pass_replay_drop)
    res = {"step": "S3 fan fit", "k_colour": a.k_colour, "arcs": info, "targets": len(targets), "fit": stats,
           "locked_rows_check": check, "anchor": anc.summary(), "key_drop_db": rt["per_arc"]["K0"]["drop_db"],
           "hold_arc": hold, "fit_arcs": [n for n in FAN if n != hold], "fan_start": a.fan_start,
           "seconds": time.time() - t0}
    if winfo is not None:
        res["warp_targets"] = winfo
    if seq is not None:                       # V3 seqK: which arcs copied H+ and whether its targets matched
        res["fan_sources"] = "seq"
        res["seq"] = {"arcs": seq.get("arcs"), "h_plus_targets_identical": bool(seq_chk and seq_chk["identical"]),
                      "h_plus_targets_consistent": bool(seq_chk and seq_chk["consistent"]),
                      "k_by_owner_mean_kept": seq.get("k_by_owner_mean_kept")}
    s2.dump(run("fan_fit", "metrics.json"), res)
    return {"key_drop_db": res["key_drop_db"], "locked_equal": check.get("all_equal")}


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def geom_checks(ctx, g, eval_train, prior_sample, Dts=None):
    """L_fs violations against D0 and, with Dts ({name: edit-aware teacher depth}, eval_edit_teacher), <tag>_edit: the
    front hinge against the edit-aware teacher (snow an edited image shows is not free space) + the behind hinge
    against D0 (the pass bar with --pass_lfs_teacher edit); probe alpha excess."""
    a = ctx.args
    out = {}
    for tag, cams in (("heldout_train", eval_train), ("prior_sample", prior_sample)):
        acc = {"valid": 0, "with_depth": 0, "front": 0, "behind": 0, "hole": 0}
        acc_disc = {"front": 0, "behind": 0}
        acc_e = {"valid": 0, "with_depth": 0, "front": 0, "behind": 0, "hole": 0}
        for cam in cams:
            t = ctx.teacher.get(cam.image_name, dev())
            D = vg.render_geom(cam, g, ctx.pipe)["D"]
            c = lfs_violations(D, t["D0"], t["A0"], t["s_mask"], a.tau_add)
            for k in acc:
                acc[k] += c[k]
            if Dts is not None and cam.image_name in Dts:
                ce = lfs_violations(D, Dts[cam.image_name].to(D.device), t["A0"], t["s_mask"], a.tau_add)
                ce["behind"] = c["behind"]             # behind stays against D0 (the edit teacher is only nearer)
                for k in acc_e:
                    acc_e[k] += ce[k]
            disc = vg.depth_discontinuity(t["D0"], a.disc_rel, 3)
            c2 = lfs_violations(D, t["D0"], t["A0"], disc if t["s_mask"] is None else (t["s_mask"].bool() | disc),
                                a.tau_add)
            acc_disc["front"] += c2["front"]
            acc_disc["behind"] += c2["behind"]
        n = max(acc["with_depth"], 1)
        out[tag] = {**acc, "views": len(cams), "share": (acc["front"] + acc["behind"]) / n,
                    "front_share": acc["front"] / n, "behind_share": acc["behind"] / n,
                    "hole_share": acc["hole"] / max(acc["valid"], 1),
                    "share_off_D0_discontinuities": (acc_disc["front"] + acc_disc["behind"]) / n}
        if Dts is not None and cams:
            ne = max(acc_e["with_depth"], 1)
            out[f"{tag}_edit"] = {**acc_e, "share": (acc_e["front"] + acc_e["behind"]) / ne,
                                  "front_share": acc_e["front"] / ne, "behind_share": acc_e["behind"] / ne}
    ae, sh = [], []
    for cam in ctx.probe_held:
        t = ctx.teacher.get(cam.image_name, dev())
        A = vg.render_geom(cam, g, ctx.pipe)["A"]
        x, y = probe_alpha_stats(A, t["A0"], t["s_mask"])
        ae.append(x)
        sh.append(y)
        out.setdefault("probe_A0_mean", []).append(float(t["A0"].mean()))
    out["probe_alpha_excess"] = float(np.mean(ae)) if ae else None
    out["probe_alpha_excess_px_share"] = float(np.mean(sh)) if sh else None
    out["probe_A0_mean"] = float(np.mean(out.get("probe_A0_mean", [0.0])))
    out["probe_note"] = ("alpha excess can only appear where A0 < 0.95; on kitchen the held-out probes are fully "
                         "covered (probe_A0_mean), so this bar is nearly vacuous there")
    return out


def arc_checks(ctx, run, files, name, targets, frame0_rgb):
    """S2 checks per arc from the files: raw VACE kept PSNR (frames 1..64, ~M), seam ratio of the consecutive
    accepted targets (frame 0 = frame0_rgb) vs the original render, G share band."""
    a = ctx.args
    W, H = ctx.key_size
    se, cnt = 0.0, 0
    for k in range(1, a.arc_keep):
        M = s2.load_mask(files.f("mask", k))
        if not bool((~M).any()):
            continue
        s_, n_ = vm.sq_err_sum(s2.load_img(files.f("rgb_anchor", k)), s2.load_img(files.vace_frame(k), (W, H)), ~M)
        se, cnt = se + s_, cnt + n_
    acc = [0] + [int(t["name"].split("/")[-1]) for t in targets]
    tseq = [frame0_rgb.cpu()] + [t["rgb"].float() for t in targets]
    rseq = [s2.load_img(files.f("rgb_orig", k)) for k in acc]
    seam = vm.seam_ratios(tseq, rseq)
    st = json.load(open(os.path.join(files.arc, "stats.json")))
    g_last = st["g_share_last_kept"]
    lo_b, hi_b = st["g_share_band"]
    return {"vace_kept_psnr_db": psnr_from(se, cnt), "seam_ratio_mean": float(np.mean(seam)) if seam else None,
            "g_share_last_kept": g_last, "g_share_in_band": lo_b <= g_last <= hi_b,
            "pass": {"vace_kept_psnr_ge_30": cnt > 0 and psnr_from(se, cnt) >= a.pass_vace_k_psnr,
                     "seam_le_1.0": bool(seam) and float(np.mean(seam)) <= a.pass_seam,
                     "g_share_in_band": lo_b <= g_last <= hi_b}}


def eval_cams(ctx):
    a = ctx.args
    eval_train = ctx.held if len(ctx.held) <= a.max_eval_train else \
        [ctx.held[i] for i in np.linspace(0, len(ctx.held) - 1, a.max_eval_train).round().astype(int)]
    prior_sample = s1.spread_pick(ctx.prior_cams, a.lfs_prior_cams) if a.lfs_prior_cams > 0 else []
    return eval_train, prior_sample


def unchanged_metrics(ctx, models, eval_train, S, keep):
    ev, maps = {}, {}
    for tag, g in models.items():
        e_tr, m_tr = s1.evaluate(ctx, g, eval_train, {}, support=S, keep_maps=keep)
        e_pr, m_pr = s1.evaluate(ctx, g, ctx.probe_held, {}, support=S, keep_maps=keep)
        ev[tag] = {"train": {k: v for k, v in e_tr.items() if k not in ("per_view", "outlier_diag")},
                   "probe": {k: v for k, v in e_pr.items() if k not in ("per_view", "outlier_diag")}}
        maps[tag] = {**m_tr, **m_pr}

    def mean2(tag, key):
        v = [ev[tag][s][key] for s in ("train", "probe") if ev[tag][s].get(key) is not None]
        return float(np.mean(v)) if v else None

    exc = {}
    for tag in models:
        if tag == "original":
            continue
        out_, fl_ = mean2(tag, "outlier_share_5pct_unchanged_tol"), mean2(tag, "floater_mass")
        exc[tag] = {"unchanged_outliers_excess": None if out_ is None else out_ - (mean2("original",
                                                       "outlier_share_5pct_unchanged_tol") or 0.0),
                    "floater_mass_excess": None if fl_ is None else fl_ - (mean2("original", "floater_mass") or 0.0)}
    return ev, maps, exc


def lfs_key(a):
    """geometry entry the L_fs pass bar reads (--pass_lfs_teacher)."""
    return "heldout_train_edit" if a.pass_lfs_teacher == "edit" else "heldout_train"


def eval_edit_teacher(ctx, run, stage, g_fan, cams, g2run=None, cam_k1=None, k1_arc_names=()):
    """The edit-aware teacher depths of the eval cameras (the X1 teacher of the stage's fit, edit_teacher_maps): fan:
    K0 at the key state; chain: K0 + the accepted fan targets at the fan state; k1 (G3): g_fan = the START state,
    edited views = E0 u E1 (K0 + the accepted fan targets of --g2_run + K1 + the accepted K1-arc frames) - the
    identical teacher to the k1 fit's X1 / edit-aware teacher. -> (Dts, info)."""
    a = ctx.args
    names = list(dict.fromkeys(c.image_name for c in cams))
    if stage in ("fan", "refit_all"):          # V6 refit_all: one fit from the original, as the fan (K0 at key state)
        anchor, _, _ = s2.load_state(ctx, ctx.s2run("key", "state.pt"))
        ecams = [ctx.key]
    elif stage == "k1":
        anchor = g_fan                         # the start state
        acc = {n: set(stored_frames(g2run, n)) for n in FAN}
        ecams = [ctx.key] + [c for n in FAN for c in ctx.arcs[n][1:] if int(c.image_name.split("/")[-1]) in acc[n]]
        ecams += [cam_k1]
        acc1 = {n: set(stored_frames(run, n)) for n in k1_arc_names}
        ecams += [c for n in k1_arc_names for c in ctx.arcs[n][1:] if int(c.image_name.split("/")[-1]) in acc1[n]]
    else:
        anchor = g_fan
        acc = {n: set(stored_frames(run, n)) for n in FAN}
        ecams = [ctx.key] + [c for n in FAN for c in ctx.arcs[n][1:] if int(c.image_name.split("/")[-1]) in acc[n]]
    Dts, info = edit_teacher_maps(ctx, anchor, fs_teachers(ctx, anchor, ecams), names, a.x1_seen_tol)
    if stage in ("fan", "refit_all"):
        del anchor
    return Dts, info


def fan_hold_arc(run):
    """The arc the saved fan fit left out (fan_fit/metrics.json 'hold_arc'; '' for a fit made before --hold_arc or
    without it). Read from the fit, not from args: fan_eval scores what the saved state was trained on."""
    p = run("fan_fit", "metrics.json")
    return json.load(open(p)).get("hold_arc", "") if os.path.exists(p) else ""


def refuse_held_fan(run, step):
    """The chain stage builds on the fan state and replays every fan arc as already fitted: a LOAO fan (one arc never
    trained, no replay reference) is an evaluation arm, not a base for the chain."""
    h = fan_hold_arc(run)
    if h:
        raise SystemExit(f"[vse_s3] {step}: the fan fit in {run.root} held arc {h} out (--hold_arc, LOAO); the chain "
                         f"needs a fan fit over every arc (another run dir, or rerun the fan without --hold_arc)")


def refuse_loao_overwrite(run, args):
    """--hold_arc reruns the fan fit IN PLACE: it overwrites fan_fit/state.pt and replay_ref.json, and (stale_step,
    invalidate:fan_fit, DEPS) deletes the done-files of fan_eval and the whole chain stage. Run on a dir with chain
    work or with a fan fit made under another hold_arc (the default fan included), e.g. the final S3 run with a
    forgotten copy step, that loses finished GPU work (a full fan + chain rerun). So a LOAO fan runs only in a dir
    prepared for it: a copy whose fan_fit and chain done-files are removed (the message prints the commands); a fan
    fit made under the same hold_arc may be rerun (a resubmitted LOAO job). Checked before anything is deleted
    (main: invalidate:, check_args, the steps; run_steps)."""
    hold = getattr(args, "hold_arc", "")
    if not hold:
        return
    chain = [n for n in dependents("fan_fit") if n != "fan_eval" and is_done(run, n)]
    fan = fan_hold_arc(run) if is_done(run, "fan_fit") else hold
    if not chain and fan == hold:
        return
    why = (([f"chain work done ({', '.join(chain)})"] if chain else [])
           + ([f"a fan fit with hold_arc '{fan}' (fan_fit/metrics.json)"] if fan != hold else []))
    copy = f"{run.root.rstrip(os.sep)}_loao_{hold.replace('+', 'p').replace('-', 'm')}"
    rm = [p for n in ["fan_fit"] + dependents("fan_fit") for p in DONE[n] + PARTIAL.get(n, [])
          if os.path.exists(run(p))]
    raise SystemExit(f"[vse_s3] --hold_arc {hold} would overwrite {run.root}: it holds {' and '.join(why)}, which "
                     f"the LOAO fan fit deletes or replaces. Run it in a copy: cp -r {run.root} {copy} && "
                     f"(cd {copy} && rm -f {' '.join(rm)}), then --run {copy} (it needs fan_render, VACE, MoGe and "
                     f"the targets only)")


@torch.no_grad()
def loao_block(ctx, name, targets, models):
    """fan_eval's leave-one-arc-out block for the held arc `name`: loao_frame_scores at its stored accepted frames
    for each model in `models` ({tag: GaussianModel}: 'fan' = the LOAO fan state, 'key_state' = the S2 key state the
    fit started from, i.e. what the held arc would see without the fan fit). No bar: a VACE frame is one sample, not
    ground truth, so arms are compared with each other (proposal 3.1)."""
    out = {"arc": name, "frames": [int(t["name"].split("/")[-1]) for t in targets],
           "scored_on": "G pixels (stored W > 0, not K); depth on D_mask; holes (D = 0) count as error 1"}
    for tag, g in models.items():
        fr = []
        for t in targets:
            rgb, D, _ = s2.render_np(t["cam"], g, ctx.pipe)
            fr.append(loao_frame_scores(rgb, D, t))
        out[tag] = loao_pool(fr)
    f, k = out.get("fan", {}), out.get("key_state", {})
    log(f"LOAO arc {name}: G PSNR fan {fmt(f.get('psnr_G'))} (key state {fmt(k.get('psnr_G'))}) dB, SSIM "
        f"{fmt(f.get('ssim_G'), 4)} ({fmt(k.get('ssim_G'), 4)}), depth rel err median "
        f"{fmt(f.get('depth_rel_err_median'), 4)} ({fmt(k.get('depth_rel_err_median'), 4)})")
    return out


def evaluate_stage(ctx, run, stage):
    """fan_eval / chain_eval: replay, geometry checks, S2 checks, grids. A LOAO fan (fan_fit 'hold_arc'): the held
    arc is left out of the replay (it has no own-fit reference), its arc checks and grid still run, and its stored
    frames are scored in res['loao'] (loao_block). Stage "k1" (G3) takes its own path (_evaluate_k1), sharing
    replay_errors / replay_table / geom_checks / warp_eval_block / the grid helpers."""
    if stage == "k1":
        return _evaluate_k1(ctx, run)
    a = ctx.args
    s2run = ctx.s2run
    t0 = time.time()
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, s2run)
    cur = {"fan": "fan_fit", "chain": "chain_fit", "refit_all": "refit_all_fit"}[stage]
    g_cur, _, _ = s2.load_state(ctx, run(cur, "state.pt"))
    kt = key_target(ctx, I_key, kd, valid_key)
    arcs = FAN + ([CHAIN] if stage == "chain" else
                  json.load(open(run(cur, "metrics.json")))["chain_arcs"] if stage == "refit_all" else [])
    tg = {name: load_targets(ctx, run, name) for name in arcs}
    ref = json.load(open(run(cur if stage == "refit_all" else "fan_fit", "replay_ref.json")))
    hold = fan_hold_arc(run)
    if hold and stage in ("chain", "refit_all"):
        refuse_held_fan(run, f"{stage}_eval")
    all_t = [kt] + [t for n in arcs if n != hold for t in tg[n]]
    g_fan = None
    if stage == "chain":
        ref.update(json.load(open(run("chain_fit", "replay_ref.json"))))
        g_fan, _, _ = s2.load_state(ctx, run("fan_fit", "state.pt"))
        ref = complete_ref(ctx, ref, g_fan, [t for n in FAN for t in tg[n]])
    elif stage == "refit_all":                             # V6: the fan model, for the tables / grids / warp eval
        g_fan, _, _ = s2.load_state(ctx, run("fan_fit", "state.pt"))
    now = replay_errors(ctx, g_cur, all_t)
    rt = replay_table(ref, now, a.pass_replay_drop)
    extra = {}
    if stage in ("chain", "refit_all"):                    # the fan model on the same targets (for the table)
        extra["fan"] = replay_table(ref, replay_errors(ctx, g_fan, all_t), a.pass_replay_drop)
    g_s2, _, _ = s2.load_state(ctx, s2run("arc_fit", "state.pt"))
    extra["s2_arc_model"] = replay_table(ref, replay_errors(ctx, g_s2, [kt] + (tg["H+"] if hold != "H+" else [])),
                                         a.pass_replay_drop)
    # geometry + S2 checks
    eval_train, prior_sample = eval_cams(ctx)
    Dts, et_info = eval_edit_teacher(ctx, run, stage, g_fan, eval_train + prior_sample)
    geo = {"original": geom_checks(ctx, ctx.g0, eval_train, [], Dts),
           "now": geom_checks(ctx, g_cur, eval_train, prior_sample, Dts), "edit_teacher": et_info}
    gcams, filler = s2.held_grid_cams(ctx, eval_train)
    keep = {c.image_name for c in gcams + filler}
    models = {"original": ctx.g0, "s2": g_s2}
    if stage in ("chain", "refit_all"):
        models["fan"] = g_fan
    models["now"] = g_cur
    ev, maps, exc = unchanged_metrics(ctx, models, eval_train + filler, S, keep)
    lock = s2.locked_rows_check(lock_ref(run, key_st, cur if stage == "refit_all" else "fan_fit"), g_cur)
    checks = {}
    for name in arcs:
        f0 = I_key if not is_chain(name) else s2.load_img(run("arcs", name, "rgb_anchor", "00000.png"))
        checks[name] = arc_checks(ctx, run, ArcFiles(run, s2run, name), name, tg[name], f0)
    now_g = geo["now"]
    passd = {"replay_drop_le_0.5_per_arc": rt["pass"],
             "lfs_violations_le_1pct": now_g[lfs_key(a)]["share"] <= a.pass_lfs,
             "probe_alpha_excess_le_2pct": now_g["probe_alpha_excess"] is not None and
             now_g["probe_alpha_excess"] <= a.pass_probe_alpha,
             "key_drop_le_0.3 (S2 bar)": rt["per_arc"].get("K0", {}).get("drop_db") is not None and
             rt["per_arc"]["K0"]["drop_db"] <= a.pass_key_drop,
             "locked_rows_bit_identical": bool(lock.get("all_equal")),
             "unchanged_outliers_excess_le_3pct": exc["now"]["unchanged_outliers_excess"] is not None and
             exc["now"]["unchanged_outliers_excess"] <= 0.03,
             "floater_mass_excess_le_1pct": exc["now"]["floater_mass_excess"] is not None and
             exc["now"]["floater_mass_excess"] <= 0.01}
    for name in arcs:
        for k, v in checks[name]["pass"].items():
            passd[f"{name}_{k}"] = v
    res = {"step": f"S3 {stage} eval", "k_colour": a.k_colour, "replay": rt, "replay_other_models": extra,
           "geometry": geo, "unchanged": ev, "excess": exc, "locked_rows_check": lock, "arc_checks": checks,
           "pass": passd, "eval_train_cameras": [c.image_name for c in eval_train],
           "eval_probes": [c.image_name for c in ctx.probe_held]}
    if a.warp_eval or a.warp_targets:          # info, no bar: vse_coverage's held-out numbers for this model
        xm = {"fan": g_fan} if stage == "refit_all" else None    # V6: the fan model scored by the same evaluator
        res["warp_eval"] = warp_eval_block(ctx, run, stage, g_cur, [n for n in arcs if n != hold], I_key, valid_key,
                                           kd, extra_models=xm)
        if stage == "refit_all":               # V6: the same models on the OLD edited set E_old = K0 + the fan
            res["warp_eval_Eold"] = warp_eval_block(ctx, run, stage, g_cur, list(FAN), I_key, valid_key, kd,
                                                    tag=f"{stage}_Eold", extra_models=xm)
    if hold:                                   # LOAO: not a pass check (no bar), the held arc's own score
        g_key, _, _ = s2.load_state(ctx, s2run("key", "state.pt"))
        res["loao"] = loao_block(ctx, hold, tg[hold], {"fan": g_cur, "key_state": g_key})
        del g_key
    # grids
    rname = {"fan": "replay_fan", "chain": "replay", "refit_all": "replay_refit_all"}[stage]
    s2.dump(run(f"{rname}.json"), {"now": rt, **extra})
    replay_image(run(f"{rname}.jpg"), rt, extra, stage)
    for name in arcs:                          # refit_all: own suffix, the fan's grid_arc_<arc>.jpg stay
        grid_arc(ctx, run, name, g_cur, tg[name], kd, I_key, stage, held=name == hold,
                 suffix="_refit_all" if stage == "refit_all" else "")
    if stage == "fan":
        grid_fan(ctx, run, I_key, g_cur, g_s2, tg, hold=hold)
    grid_views(ctx, run, stage, gcams, filler, maps)
    res["seconds"] = time.time() - t0
    s2.dump(run({"fan": "metrics_fan.json", "chain": "metrics_chain.json",
                 "refit_all": "metrics_refit_all.json"}[stage]), res)
    log(f"S3 {stage} pass: {json.dumps(passd)}")
    return passd


def step_fan_eval(ctx, run):
    return evaluate_stage(ctx, run, "fan")


def step_chain_eval(ctx, run):
    if CHAIN != "C1":
        raise SystemExit(f"[vse_s3] chain_eval: {CHAIN} is a V6 window with no own fit (STAGE=refit_all)")
    nearest_priority()
    return evaluate_stage(ctx, run, "chain")


# ---------------------------------------------------------------- figures
def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def complete_ref(ctx, ref, g_fan, fan_targets):
    """A replay reference written before the W > 0 scoring (no se_W): K0's W pixels are its valid pixels (= all);
    the fan targets' reference is recomputed from the fan state (the fan fit is their own fit)."""
    ref = {k: dict(v) for k, v in ref.items()}
    for k, v in ref.items():
        if "se_W" not in v and v["arc"] == "K0":
            v["se_W"], v["n_W"] = v["se_all"], v["n_all"]
    redo = [t for t in fan_targets if t["name"] in ref and "se_W" not in ref[t["name"]]]
    if redo:
        log(f"replay reference without W scores: recomputed for {len(redo)} fan targets from the fan state")
        ref.update(replay_errors(ctx, g_fan, redo, own_fit="fan fit"))
    return ref


def replay_image(path, rt, extra, stage):
    """The replay table as an image: one row per arc (K0 first)."""
    cols = ["arc", "targets", "own fit", "scored px", "PSNR after own fit (dB)", "PSNR now (dB)", "drop (dB, scored)",
            "max target drop", "drop (dB, all px)", "K px: after own fit", "K px: now", "K px drop",
            "S2 arc model (dB)", "fan model (dB)" if stage in ("chain", "refit_all") else "pass (<= bar)"]
    known = ["K0"] + FAN + CHAIN_ORDER
    order = [a_ for a_ in known if a_ in rt["per_arc"]] + sorted(set(rt["per_arc"]) - set(known))   # + K1 rows (G3)
    rows = []
    for a_ in order:
        r = rt["per_arc"][a_]
        s2m = extra.get("s2_arc_model", {}).get("per_arc", {}).get(a_, {})
        last = (fmt(extra["fan"]["per_arc"].get(a_, {}).get("psnr_now")) if stage in ("chain", "refit_all")
                else ("yes" if r["drop_db"] <= rt["bar_db"] else "NO"))
        rows.append([a_, str(r["targets"]), str(r["own_fit"]), str(r.get("scored_on", "all")), fmt(r["psnr_ref"]),
                     fmt(r["psnr_now"]), fmt(r["drop_db"]), fmt(r["max_target_drop_db"]), fmt(r.get("drop_all_db")),
                     fmt(r["psnr_K_ref"]), fmt(r["psnr_K_now"]), fmt(r["drop_K_db"]), fmt(s2m.get("psnr_now")), last])
    table_image(path, f"S3 replay after the {stage} fit (pooled PSNR per arc; bar {rt['bar_db']} dB): "
                      f"{'PASS' if rt['pass'] else 'FAIL'}", cols, rows)


def table_image(path, header, cols, rows):
    f, fh = s1._font(15), s1._font(17)
    cw = [max(len(c), *(len(r[i]) for r in rows)) * 9 + 16 for i, c in enumerate(cols)] if rows else \
        [len(c) * 9 + 16 for c in cols]
    W, rh = sum(cw), 26
    im = Image.new("RGB", (max(W, len(header) * 9 + 20), 40 + rh * (len(rows) + 1)), "white")
    dr = ImageDraw.Draw(im)
    dr.text((8, 8), header, fill="black", font=fh)
    x = 0
    for i, c in enumerate(cols):
        dr.rectangle([x, 40, x + cw[i], 40 + rh], fill=(225, 225, 225), outline="grey")
        dr.text((x + 6, 44), c, fill="black", font=f)
        for j, r in enumerate(rows):
            y = 40 + rh * (j + 1)
            dr.rectangle([x, y, x + cw[i], y + rh], outline="grey")
            dr.text((x + 6, y + 4), r[i], fill="black", font=f)
        x += cw[i]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    im.save(path, quality=92)


GRID_ARC_TITLES = ["GW render (original model)", "VACE input base (K colour per --k_colour; frame 0 = key / start "
                   "render)", "warp validity = K evidence",
                   "seen by an earlier image (white: B / G get --w_seen there)", "K/G/B (green K, yellow B, red G)",
                   "VACE raw",
                   "pasted target (K = K colour, rest = colour-matched VACE)", "D0 (teacher)",
                   "D_hat (frame 0: D_key / none; magenta = none)", "fitted render (current stage)",
                   "fitted depth (current stage)"]


@torch.no_grad()
def grid_arc(ctx, run, name, g, targets, kd, I_key, stage, held=False, suffix=""):
    a = ctx.args
    files = ArcFiles(run, ctx.s2run, name)
    cams = arc_cams(ctx, name, run)
    W, H = ctx.key_size
    tmap = {int(t["name"].split("/")[-1]): t for t in targets}
    rows = []
    for k in GRID_FRAMES:
        cam = cams[k]
        D0 = s2.load_npy(files.f("D0", k, "npy"))
        lo, hi = s2.depth_range(D0)
        r1, D1, _ = s2.render_np(cam, g, ctx.pipe)
        if k == 0:
            anchored = is_chain(name) or name.startswith("K1")      # frame 0 = start camera / K1, not K0
            tgt = s2.load_img(files.f("rgb_anchor", 0)) if anchored else I_key
            Dh = torch.zeros_like(D0) if anchored else kd["D_key"]
        else:
            t = tmap.get(k)
            tgt = t["rgb"].float() if t is not None else torch.zeros(3, H, W)
            Dh = t["D_hat"] if t is not None and t["D_hat"] is not None else torch.zeros_like(D0)
        label = f"{name} frame {k}" + ("" if k == 0 or k in tmap else " (not a target)")
        rows.append((label, [s1._pil_rgb(s2.load_img(files.f("rgb_orig", k))),
                             s1._pil_rgb(s2.load_img(files.f("rgb_render" if (files.from_s2 and a.k_colour == "render"
                                                                              and k > 0) else "rgb_anchor", k))),
                             s2.gray_tile(s2.load_npy(files.f("kev", k, "npy")), 0, 1, "viridis"),
                             s2.gray_tile(s2.load_mask(files.seen(k)).float() if k > 0 and os.path.exists(files.seen(k))
                                          else torch.ones_like(D0)),
                             s2.cls_tile(s2.load_cls(files.f("cls", k))),
                             s1._pil_rgb(s2.load_img(files.vace_frame(k), (W, H))), s1._pil_rgb(tgt.cpu()),
                             s2.dtile(D0, lo, hi), s2.dtile(Dh, lo, hi), s1._pil_rgb(r1.cpu()), s2.dtile(D1, lo, hi)]))
    s1.save_grid(run(f"grid_arc_{name}{suffix}.jpg"), rows, GRID_ARC_TITLES, a.grid_width,
                 header=f"S3 arc {name} after the {stage} fit ({a.k_colour} K colour, {a.hole} hole): frames 0-61, "
                        f"{len(targets)} accepted targets"
                        + (" - HELD OUT of the fit (LOAO): the fitted columns never saw these targets" if held else ""))


@torch.no_grad()
def grid_fan(ctx, run, I_key, g_fan, g_s2, tg, hold=""):
    """hold: the arc a LOAO fan left out (fan_hold_arc): the fan-fit column title names the fitted arcs only and the
    held arc's frame-33 row says its target was stored, never fitted ('' = every arc fitted, today's titles)."""
    a = ctx.args
    s2run = ctx.s2run
    g_key, _, _ = s2.load_state(ctx, s2run("key", "state.pt"))
    W, H = ctx.key_size
    rows = []
    entries = [("K0 (the key)", ctx.key, I_key, None)]
    for name in FAN:
        files = ArcFiles(run, s2run, name)
        cams = arc_cams(ctx, name)
        tmap = {int(t["name"].split("/")[-1]): t for t in tg[name]}
        entries.append((f"{name} frame 33 " + ("(stored target, HELD OUT of the fit)" if name == hold else "(target)"),
                        cams[33], tmap[33]["rgb"].float() if 33 in tmap else torch.zeros(3, H, W), None))
        entries.append((f"{name} frame 64 (last kept, VACE raw: not a target)", cams[a.arc_keep - 1],
                        s2.load_img(files.vace_frame(a.arc_keep - 1), (W, H)), None))
    for label, cam, tgt, _ in entries:
        r0, _, _ = s2.render_np(cam, ctx.g0, ctx.pipe)
        rk, _, _ = s2.render_np(cam, g_key, ctx.pipe)
        rs, _, _ = s2.render_np(cam, g_s2, ctx.pipe)
        rf, Df, _ = s2.render_np(cam, g_fan, ctx.pipe)
        D0 = ctx.teacher.get(cam.image_name, "cpu")["D0"] if cam.image_name in ctx.teacher.entries else Df.cpu()
        lo, hi = s2.depth_range(D0)
        rows.append((label, [s1._pil_rgb(r0.cpu()), s1._pil_rgb(tgt.cpu()), s1._pil_rgb(rk.cpu()),
                             s1._pil_rgb(rs.cpu()), s1._pil_rgb(rf.cpu()), s2.dtile(Df, lo, hi)]))
    s1.save_grid(run("grid_fan.jpg"), rows,
                 ["GW render (original model)", "target (K0: aligned Qwen key; 33: pasted target; 64: VACE raw)",
                  "before: key-fit render (S2 key state)", "after S2 arc fit (H+ only)",
                  f"after fan fit (key + {' '.join(n for n in FAN if n != hold)})"
                  + (f"; {hold} HELD OUT" if hold else ""), "fan-fit depth"], a.grid_width,
                 header=f"S3 key fan before / after ({a.k_colour} K colour)"
                        + (f" - LOAO: arc {hold} HELD OUT of the fan fit, its rows show the stored targets the fit "
                           f"never saw" if hold else ""))
    del g_key


def grid_views(ctx, run, stage, gcams, filler, maps):
    a = ctx.args
    fill = {c.image_name for c in filler}
    two = stage in ("chain", "refit_all")     # V6 refit_all: as chain (the fan column from maps["fan"])
    titles = ["Original GW", "after S2 (H+ arc fit)", "after fan fit"] + ([f"after {stage} fit"] if two
                                                                          else []) + \
        [f"D (after {stage} fit)", f"|D-D0|/D0 (0-5%, after {stage} fit)", s1.OUTLIER_TITLE]
    rows = []
    for cam in gcams + filler:
        n = cam.image_name
        t = ctx.teacher.get(n, "cpu")
        lo, hi = s2.depth_range(t["D0"])
        fm = maps["now"][n]
        tiles = [s1._pil_rgb(maps["original"][n]["rgb"]), s1._pil_rgb(maps["s2"][n]["rgb"]),
                 s1._pil_rgb((maps["fan"] if two else maps["now"])[n]["rgb"])]
        if two:
            tiles.append(s1._pil_rgb(fm["rgb"]))
        tiles += [s2.dtile(fm["D"], lo, hi), s2.gray_tile(fm["rel"].clamp(max=0.05), 0, 0.05, "magma"),
                  s1.outlier_tile(fm["outl"])]
        rows.append((n + (" (prior camera, not held out)" if n in fill else ""), tiles))
    gname = {"fan": "grid_views_fan.jpg", "refit_all": "grid_views_refit_all.jpg"}.get(stage, "grid_views.jpg")
    s1.save_grid(run(gname), rows, titles, a.grid_width,
                 header=f"S3 held-out training cameras + held-out probes after the {stage} fit ({a.k_colour} K "
                        f"colour)")


# ---------------------------------------------------------------- key-drop diagnostic (GPU)
@torch.no_grad()
def hybrid_psnrs(ctx, s2run, I_key, valid_key):
    """Key PSNR of the S2 arc state with the matched ORIGINAL rows (vg_orig_id) reset to the key state: colour,
    geometry, both. What is left after 'both' comes from unmatched rows (seeds, densify children, pruned rows)."""
    key_st = torch.load(s2run("key", "state.pt"), map_location="cpu", weights_only=False)
    kid = key_st["extras"]["vg_orig_id"]
    lut = torch.full((int(kid.max()) + 2,), -1, dtype=torch.int64)
    lut[kid[kid > 0]] = torch.nonzero(kid > 0).squeeze(1)
    col = ("_features_dc", "_features_rest")
    geo = ("_xyz", "_opacity", "_scaling", "_rotation")
    out = {}
    for tag, attrs in (("s2_arc", ()), ("colour_reset", col), ("geometry_reset", geo), ("both_reset", col + geo)):
        g, _, _ = s2.load_state(ctx, s2run("arc_fit", "state.pt"))
        aid = g.extras["vg_orig_id"].cpu()
        ok = (aid > 0) & (aid < lut.numel())
        j = torch.where(ok, lut[aid.clamp(0, lut.numel() - 1)], torch.full_like(aid, -1))
        m = j >= 0
        for at in attrs:
            p = getattr(g, at)
            p.data[m.to(p.device)] = key_st["tensors"][at][j[m]].to(p.device, p.dtype)
        if "_xyz" in attrs:
            g.filter_3D[m.to(g.filter_3D.device)] = key_st["filter_3D"][j[m]].to(g.filter_3D.device)
        rgb = s2.render_np(ctx.key, g, ctx.pipe)[0].cpu()
        out[tag] = {"key_psnr": vm.psnr_on(rgb, I_key, valid_key), "matched_rows": int(m.sum()),
                    "unmatched_rows": int((~m).sum()), "rows": int(m.numel())}
        out[tag]["_rgb"] = rgb
        del g
    out["key_rows_missing_in_arc_state"] = int((kid > 0).sum()) - out["s2_arc"]["matched_rows"]
    return out


def diag_arm(arm):
    """diag arm name -> settings {k_colour, w_seen, guard, anchor_colour, seeds, mv0, seed}. Base: s2 = S2's fit (warp
    K colour, S2 weights, no free-space guard, VACE colour everywhere); <warp|render>[_seen<w>] = the S3 fit with that
    K colour and seen weight (no _seen: S2 weights). Modifiers: +old (no free-space guard and VACE colour kept on
    weight-0 pixels: the fan fit before the review), +noseed (no seed rows), +mv0 (lambda_mv 0), +warm<N> (every
    lr ramped in linearly over the first N iterations: tests the restart shock), +seed<N> (random seed N instead of
    --seed)."""
    base, *mods = arm.split("+")
    if base == "s2":
        out = {"k_colour": "warp", "w_seen": None, "guard": False, "anchor_colour": False}
    else:
        col, sep, rest = base.partition("_seen")
        if col not in ("warp", "render") or (sep and rest == ""):
            raise ValueError(f"diag arm {arm!r}: s2 | warp | render | <warp|render>_seen<weight>, + modifiers")
        out = {"k_colour": col, "w_seen": float(rest) if sep else None, "guard": True, "anchor_colour": True}
    out.update({"seeds": True, "mv0": False, "seed": None, "warmup": 0})
    for m in mods:
        if m == "old":
            out["guard"], out["anchor_colour"] = False, False
        elif m == "noseed":
            out["seeds"] = False
        elif m == "mv0":
            out["mv0"] = True
        elif m.startswith("seed") and m[4:].isdigit():
            out["seed"] = int(m[4:])
        elif m.startswith("warm") and m[4:].isdigit() and int(m[4:]) > 0:
            out["warmup"] = int(m[4:])
        else:
            raise ValueError(f"diag arm {arm!r}: unknown modifier {m!r} (old | noseed | mv0 | warm<N> | seed<N>)")
    return out


@torch.no_grad()
def arc_cost(ctx, g, yard):
    """PSNR of g on the yardstick H+ targets (S3 default targets: render K colour, w_seen 0): on their W > 0 pixels,
    on the unseen G pixels (VACE content nothing earlier saw: what the arc fit is for) and on K."""
    acc = {"W": [0.0, 0], "G_unseen": [0.0, 0], "K": [0.0, 0]}
    for t in yard:
        rgb = s2.render_np(t["cam"], g, ctx.pipe)[0].cpu()
        tg = t["rgb"].float()
        for k, m in (("W", t["W"] > 0), ("G_unseen", t["G_unseen"]), ("K", t["K"])):
            se, n = vm.sq_err_sum(rgb, tg, m)
            acc[k][0] += se
            acc[k][1] += n
    return {f"psnr_{k}": psnr_from(*v) for k, v in acc.items()}


def remove_done(run, node):
    """Delete a node's done-file(s) and its partial results."""
    for p in DONE[node] + PARTIAL.get(node, []):
        if os.path.exists(run(p)):
            os.remove(run(p))


def step_diag(ctx, run):
    """Key-drop diagnostic. Resumable per arm: diag/partial.json keeps the hybrids and every arm that ran (or failed);
    arms that would pass --stop_at are left for the next diag run, and diag/metrics.json (the done-file) is written
    only when no arm is left. A failing arm is recorded with its error, never fails the job."""
    a, d = ctx.args, dev()
    s2run = ctx.s2run
    t0 = time.time()
    run.mk("diag")
    arms = [x.strip() for x in a.diag_arms.split(",") if x.strip()]
    for arm in arms:
        diag_arm(arm)                                              # bad names fail before any GPU work
    pp = run("diag", "partial.json")
    res = json.load(open(pp)) if os.path.exists(pp) else {}
    res.update({"step": "S3 diag (key drop)", "arms_requested": arms})
    res.setdefault("ab", {})
    res["ab"] = {k: v for k, v in res["ab"].items() if k in arms and "skipped" not in v}
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, s2run)
    g_key, _, _ = s2.load_state(ctx, s2run("key", "state.pt"))
    rgb_key = s2.render_np(ctx.key, g_key, ctx.pipe)[0].cpu()
    p_key = vm.psnr_on(rgb_key, I_key, valid_key)
    res["psnr_key_after_key_fit"] = p_key
    s2m = s2run("metrics.json")
    res["s2_reported_key_drop_db"] = json.load(open(s2m)).get("key_drop_db") if os.path.exists(s2m) else None
    hyb = hybrid_psnrs(ctx, s2run, I_key, valid_key)
    res["hybrids"] = {k: ({kk: vv for kk, vv in v.items() if kk != "_rgb"} if isinstance(v, dict) else v)
                      for k, v in hyb.items()}
    for k, v in res["hybrids"].items():
        if isinstance(v, dict):
            v["key_drop_db"] = p_key - v["key_psnr"]
    log(f"hybrids: {json.dumps(res['hybrids'])}")
    cams = arc_cams(ctx, "H+")
    files = ArcFiles(run, s2run, "H+")
    teachers = fs_teachers(ctx, g_key, [ctx.key])
    # the yardstick of the arc cost: the S3 default H+ targets (render K colour, w_seen 0, anchor colour)
    ytg, _, _, _, _, yfr = build_arc_targets(ctx, run, files, "H+", cams, g_key, S, sigma, "render", save=False,
                                             w_seen=0.0)
    ymap = {f["cam"].image_name: f for f in yfr}
    yard = [{"cam": t["cam"], "rgb": t["rgb"], "W": t["W"], "K": t["K"],
             "G_unseen": ((ymap[t["name"]]["cls"] == vm.G_CLS) & ~ymap[t["name"]]["seen"]).cpu()} for t in ytg]
    res["arc_cost_key_state"] = arc_cost(ctx, g_key, yard)
    ab_rgb, last_s = {}, None
    for arm in arms:
        if arm in res["ab"]:
            log(f"diag arm {arm}: measured in an earlier run ({res['ab'][arm].get('key_drop_db')})")
            continue
        need = last_s if last_s else a.arc_iters / 12.0 + 60
        if not check_stop(ctx, need + 30):
            res["ab"][arm] = {"skipped": f"not enough time before --stop_at ({need:.0f} s needed): next diag run"}
            log(f"diag arm {arm} left for the next diag run: time")
            continue
        ta = time.time()
        st_arm = diag_arm(arm)
        mv0 = a.lambda_mv
        try:
            tg, per, dinfo, sd, sinfo, _ = build_arc_targets(
                ctx, run, files, "H+", cams, g_key, S, sigma, st_arm["k_colour"], save=False, w_seen=st_arm["w_seen"],
                teachers=teachers if st_arm["guard"] else None, anchor_colour=st_arm["anchor_colour"],
                seen_colour="files" if st_arm["anchor_colour"] else "anchor")   # s2 / +old arms: S2's targets
            kt = key_target(ctx, I_key, kd, valid_key)
            seed0 = a.seed
            if st_arm["seed"] is not None:
                a.seed = st_arm["seed"]
            seed_all(a)
            if st_arm["mv0"]:
                a.lambda_mv = 0.0
            g, anc, _ = s2.load_state(ctx, s2run("key", "state.pt"), seed=sd if st_arm["seeds"] else None)
            tl = a.arc_time_s if not a.stop_at else max(30.0, min(a.arc_time_s, a.stop_at - time.time() - 90))
            guard = FreeSpaceGuard(teachers, teachers, a.tau_add) if st_arm["guard"] else None
            try:
                st = run_fit(ctx, g, anc, [kt] + tg, a.arc_iters, tl, f"[S3 diag {arm}]", S,
                             diag=key_psnr_fn(ctx, I_key, valid_key), prune_hook=guard, lr_warmup=st_arm["warmup"])
            finally:
                a.seed, a.lambda_mv = seed0, mv0
            rgb = s2.render_np(ctx.key, g, ctx.pipe)[0].cpu()
            pk = vm.psnr_on(rgb, I_key, valid_key)
            k_agree = [p["target_vs_anchor_render_psnr_on_K"] for p in per]
            trace = [(t_["it"], t_.get("key_psnr")) for t_ in st.get("trace", [])]
            res["ab"][arm] = {**st_arm, "key_psnr": pk, "key_drop_db": p_key - pk,
                              "key_psnr_it0_seeded": trace[0][1] if trace and trace[0][0] == 0 else None,
                              "seeds": sinfo if st_arm["seeds"] else "none",
                              "fit": {k: st.get(k) for k in ("iterations", "it_per_s", "rows_start", "rows_end",
                                                             "densify_new", "pruned", "vetoed", "stop",
                                                             "free_space_guard")},
                              "key_psnr_trace": trace, "arc_cost": arc_cost(ctx, g, yard),
                              "target_K_vs_key_fit_render_psnr_db": {
                                  "first": k_agree[0], "last": k_agree[-1],
                                  "mean": float(np.mean([x for x in k_agree if x is not None]))},
                              "seconds": time.time() - ta}
            ab_rgb[arm] = rgb
            last_s = time.time() - ta
            log(f"diag arm {arm}: key drop {p_key - pk:.3f} dB (it 0 after seeding: "
                f"{res['ab'][arm]['key_psnr_it0_seeded']})")
            del g, anc
        except Exception:
            import traceback
            a.lambda_mv = mv0
            res["ab"][arm] = {"error": traceback.format_exc()[-2000:]}
            log(f"diag arm {arm} FAILED (recorded, the job goes on):\n{res['ab'][arm]['error']}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        s2.dump(pp, res)                                           # after every arm: a later kill keeps it
    for v in res["ab"].values():
        if "key_drop_db" in v and res["s2_reported_key_drop_db"] is not None and v.get("k_colour") == "warp" and \
                v.get("w_seen") is None and not v.get("guard"):
            v["minus_s2_reported_db"] = v["key_drop_db"] - res["s2_reported_key_drop_db"]
    # grid: K0 and 4 zoomed quadrants (arms measured in THIS run; earlier ones are in partial.json / metrics.json)
    cols = [("aligned Qwen key (target)", I_key), ("key-fit render (S2 key state)", rgb_key),
            ("S2 arc fit (warp K colour)", hyb["s2_arc"]["_rgb"]),
            ("S2 arc fit, colours of matched rows reset", hyb["colour_reset"]["_rgb"]),
            ("S2 arc fit, geometry of matched rows reset", hyb["geometry_reset"]["_rgb"])]
    for arm, rgb in ab_rgb.items():
        cols.append((f"A/B H+-only fit, arm {arm}", rgb))
    for arm, rgb in ab_rgb.items():
        cols.append((f"|render - key| x4, arm {arm}", ((rgb - I_key).abs() * 4).clamp(0, 1)))
    H, W = I_key.shape[1:]
    crops = [("K0", None), ("top-left x2", (0, 0)), ("top-right x2", (0, W // 2)), ("bottom-left x2", (H // 2, 0)),
             ("bottom-right x2", (H // 2, W // 2))]
    rows = []
    for label, c in crops:
        tiles = []
        for _, im in cols:
            x = im if c is None else torch.nn.functional.interpolate(
                im[None, :, c[0]:c[0] + H // 2, c[1]:c[1] + W // 2], size=(H, W), mode="nearest")[0]
            tiles.append(s1._pil_rgb(x.cpu()))
        rows.append((label, tiles))
    n_meas = len([x for x in res["ab"].values() if "key_drop_db" in x])
    # every measured arm in this run -> grid_keydrop.jpg; a resumed run adds its own grid; no arm now -> none
    gname = "grid_keydrop.jpg" if len(ab_rgb) == n_meas else (
        "grid_keydrop_" + "_".join(sorted(ab_rgb)).replace("+", "p").replace(".", "")[:80] + ".jpg" if ab_rgb else None)
    if gname is not None:
        s1.save_grid(run("diag", gname), rows, [t for t, _ in cols], a.grid_width,
                     header=f"S3 key-drop diagnostic: key fit {p_key:.2f} dB; " + ", ".join(
                         f"{k} {v['key_psnr']:.2f}" for k, v in res["hybrids"].items() if isinstance(v, dict)) + "; " +
                     ", ".join(f"A/B {k} drop {v['key_drop_db']:.2f} dB (it0 {v.get('key_psnr_it0_seeded') or 0:.2f})"
                               for k, v in res["ab"].items() if k in ab_rgb))
    res["seconds"] = time.time() - t0
    s2.dump(pp, res)
    left = [k for k, v in res["ab"].items() if "skipped" in v]
    if left:
        log(f"diag: arms {left} left for the next diag run (diag/partial.json); diag not done")
    else:
        s2.dump(run("diag", "metrics.json"), res)
    return {k: v.get("key_drop_db", "skipped" if "skipped" in v else "error") for k, v in res["ab"].items()}


# ---------------------------------------------------------------- chain
@torch.no_grad()
def step_chain_render(ctx, run):
    import vace_edit
    refuse_held_fan(run, "chain_render")
    a, d = ctx.args, dev()
    s2run = ctx.s2run
    t0 = time.time()
    v6 = chain_v6_on(a)
    if is_chain(PARENT) and not os.path.exists(run(chain_done(PARENT)["chain_targets"][0])):
        raise SystemExit(f"[vse_s3] {CHAIN} continues {PARENT}, whose targets are not stored: run CHAIN_ARC={PARENT} "
                         f"STOP_AFTER=chain_targets first")
    # V6 sources: K0 + the fan + the chain arcs EARLIER in CHAIN_ORDER (--chain_sources; C1: the fan only, as today);
    # every chain source must still hold the targets its own window was warped from
    src_arcs = FAN + chain_sources_of(run, CHAIN, a.chain_sources)
    check_chain_sources(run, [x for x in src_arcs if is_chain(x)])
    n_src = 1 + sum(len(stored_frames(run, x)) for x in src_arcs)
    if n_src > SRC_MAX:                        # arcs/<arc>/src/*.png holds the source index + 1 in uint8
        raise SystemExit(f"[vse_s3] {CHAIN}: {n_src} warp sources (K0 + {src_arcs}) > {SRC_MAX} (src/*.png stores the "
                         f"index in uint8): cut them with --chain_sources <list> (--chain_max_sources only truncates "
                         f"the order)")
    key_st, S, sigma, kd, I_key, valid_key, key_path = key_meta(ctx, s2run)
    g, _, _ = s2.load_state(ctx, run("fan_fit", "state.pt"))
    # sources: K0 + every accepted fan target, depth per --cov_depth (fitted: from the fan model, as before)
    # (a chain window source at the depth it was classified on: chain_source_list; fan arcs exactly as before)
    sources, owners = chain_source_list(ctx, run, src_arcs, g, key_source(ctx, I_key, kd, g), S)
    if src_arcs == FAN:
        log(f"multi-source warp: {len(sources)} sources (K0 + {len(sources) - 1} accepted fan targets)")
    else:
        log(f"multi-source warp: {len(sources)} sources (K0 + {len(sources) - 1} accepted targets of {src_arcs})")
    drop_arc(ctx, CHAIN)          # a C1 loaded from an older cams.json (init_s3) must not lend its cameras here
    # start rule: the parent's accepted frames, last first
    fovx, fovy, W, H = ctx.key_fov
    parent = arc_w2cs(ctx, PARENT, run)        # H+ / H-: ARC_PARAMS about K0; a chain parent: its cams.json
    motion = tuple(CHAIN_MOTION or ARC_PARAMS[PARENT])     # legacy C1: ARC_PARAMS["H+"] (apply_chain_arc)
    az, el, rs = motion
    pivot = ctx.w2c_key[:3, :3].T @ (np.array([0.0, 0.0, ctx.pivot_depth]) - ctx.w2c_key[:3, 3])

    def chained(k):
        pd, off = pivot_on_ray(parent[k], pivot)
        fr, _, _ = mcp.arc_frames(parent[k], pd, ctx.up, az, el, rs, ARC_FRAMES)
        return fr, pd, off

    def k_share_of(k):
        fr, _, _ = chained(k)
        sh = []
        for j in range(1, 5):
            cam = vg.make_camera(fr[j], fovx, fovy, W, H, f"chain_try/{k}_{j}", 29000 + j)
            D1, A1, _ = warp_target(ctx, cam, g, sources, S)
            view = vg.View.from_camera(cam).to(d)
            order = source_order([s["name"] for s in sources], [s["centre"] for s in sources],
                                 view.centre.cpu().numpy(), ctx.key.image_name)
            if a.chain_max_sources > 0:
                order = order[:1 + a.chain_max_sources]
            _, valid, _, _ = vm.warp_multi(sources, D1, A1, view, order=order, z_tol_rel=a.z_tol_rel,
                                           tol_rel=a.warp_tol, edge_rel=a.warp_edge_rel, stretch_px=a.warp_stretch_px)
            sh.append(vm.class_shares(vm.warp_classes(valid, A1, a.ring_px, a.hole_px, a.k_alpha))["K"])
        return float(np.mean(sh))
    start, tried = chain_start(stored_frames(run, PARENT), k_share_of, a.chain_k_min)   # plan 1b: ACCEPTED frames
    log(f"chained arc start rule (K share of frames 1-4 >= {a.chain_k_min}): tried {tried} -> start {start}")
    if start is None:
        s2.dump(chain_start_path(run, CHAIN), {"tried": tried, "start": None})
        raise SystemExit(f"[vse_s3] no accepted {PARENT} frame gives a chained first latent group with K share >= "
                         f"{a.chain_k_min}: {tried}")
    w2cs, pd, off = chained(start)
    cams = arc_cams(ctx, CHAIN, w2cs=w2cs)
    if a.chain_frame0 == "target":            # V6: the parent's STORED accepted target there (8-bit, as stored)
        frame0 = s2.load_img(run("targets", PARENT, "rgb", f"{start:05d}.png"), ctx.key_size).to(d)
    else:
        frame0, _, _ = s2.render_np(cams[0], g, ctx.pipe)
    per, _, _ = render_arc(ctx, run, CHAIN, cams, g, sources, frame0, a.k_colour, S=S)
    extra = {"parent": PARENT, "start_frame": start, "start_rule_tried": tried, "pivot_depth": pd,
             "pivot_off_axis": off, "sources": len(sources), **target_flags(a)}
    if v6:                                     # V6 only: a default C1 stats.json stays exactly as before
        labels = k_by_owner(run, CHAIN, per, owners)
        km = k_owner_mean(per, labels, a.arc_keep - 1)
        hop = {lb: (None if lb == "none" else chain_hop(lb)) for lb in labels}
        k_tot = sum(v for lb, v in km.items() if lb != "none" and v is not None) or 1.0
        extra.update(chain_arc=CHAIN, frame0=a.chain_frame0, motion=list(motion), priority=a.chain_priority,
                     source_arcs=src_arcs, source_digests={x: dir_digest(run("targets", x)) for x in src_arcs
                                                           if is_chain(x)},
                     source_names=[s["name"] for s in sources], source_owners=owners, k_by_owner_mean_kept=km,
                     k_hop_mean_kept=sum(km[lb] * hop[lb] for lb in labels
                                         if hop[lb] is not None and km[lb] is not None) / k_tot,
                     g_far_share_kept=g_far_share(run, CHAIN, per, a.arc_keep - 1, pd))
        log(f"V6 window {CHAIN} (parent {PARENT}, motion {motion}, frame 0 {a.chain_frame0}, priority "
            f"{a.chain_priority}): K by owner {json.dumps(km)}, hop mean {extra['k_hop_mean_kept']:.3f}, far-D0 G "
            f"share {extra['g_far_share_kept']}")
    ok, st = arc_stats_and_gate(ctx, run, CHAIN, cams, per, motion, extra)
    s2.dump(chain_start_path(run, CHAIN), {"tried": tried, "start": start, "pivot_depth": pd})
    masks_grid(ctx, run, CHAIN, st, vace_edit)
    add_arc(ctx, CHAIN, w2cs, UID[CHAIN])
    if a.gate and not ok:
        raise SystemExit(f"[vse_s3] FAIL-FAST GATE ({CHAIN}): {'; '.join(st['gate']['reasons'])}; VACE not run")
    write_requests(ctx, run, [CHAIN], key_path, run(DONE["chain_render"][0]), run(DONE["moge_chain"][0]))
    return {"start": start, "k1": st["k_share_frame1"], "g_last": st["g_share_last_kept"],
            "seconds": time.time() - t0}


def step_chain_fit(ctx, run):
    if g2_fv_mode(ctx.args) == "fv":
        raise SystemExit("[vse_s3] --g2_fv: the chain fit is not wired for the FV gate (G2 runs the fan stage only; "
                         "the gate would need E = K0 + fan + C1 and a fresh mass pass, which is not implemented)")
    if CHAIN != "C1":
        raise SystemExit(f"[vse_s3] chain_fit: {CHAIN} is a V6 window with no own fit (STAGE=refit_all fits every "
                         f"window)")
    nearest_priority()                         # V6: --chain_priority hop is chain_render's; warp targets stay nearest
    refuse_held_fan(run, "chain_fit")
    a, d = ctx.args, dev()
    s2run = ctx.s2run
    t0 = time.time()
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, s2run)
    if CHAIN not in ctx.arcs:
        add_arc(ctx, CHAIN, arc_w2cs(ctx, CHAIN, run), UID[CHAIN])
        ctx.teacher.set_support(S)
    g_fan, _, _ = s2.load_state(ctx, run("fan_fit", "state.pt"))
    files = ArcFiles(run, s2run, CHAIN)
    # free-space teachers: K0 + every accepted fan target, at the fan state (what the chain must not cover up)
    acc = {n: set(stored_frames(run, n)) for n in FAN}
    teachers = fs_teachers(ctx, g_fan, [ctx.key] + [c for n in FAN for c in ctx.arcs[n][1:]
                                                    if int(c.image_name.split("/")[-1]) in acc[n]])
    tc, per, dinfo, sd, sinfo, _ = build_arc_targets(ctx, run, files, CHAIN, arc_cams(ctx, CHAIN, run), g_fan, S,
                                                     sigma, a.k_colour, teachers=teachers,
                                                     save=not is_done(run, "chain_targets"))   # V6: never rewritten
    tc = load_targets(ctx, run, CHAIN)         # the stored targets (as the fan)
    for t in tc:
        t["group"] = "current"
    kt = key_target(ctx, I_key, kd, valid_key)
    replay, drop_info, drop = [], {}, {}
    for name in FAN:
        tg = load_targets(ctx, run, name)
        nd, nk = 0, 0
        if a.replay_k_drop > 0:
            for t in tg:
                rgb = s2.render_np(t["cam"], g_fan, ctx.pipe)[0].cpu()
                bad = t["K"] & ((t["rgb"].float() - rgb).abs().mean(0) > a.replay_k_drop)
                drop[t["cam"].image_name] = bad          # no warp source either (--warp_targets: E below)
                t["W_stored"] = t["W"]
                t["W"] = torch.where(bad, torch.zeros_like(t["W"]), t["W"])
                # L_mv reads cam.gray_image: the dropped pixels show the fan render there, not the old target
                t["cam"].original_image = torch.where(bad[None], rgb, t["rgb"].float())
                nd += int(bad.sum())
                nk += int(t["K"].sum())
        for t in tg:
            t["group"] = "replay"
        drop_info[name] = {"K_px_dropped_share": nd / max(nk, 1)}
        replay += tg
    log(f"replay K-drop rule (> {a.replay_k_drop}): {drop_info}")
    guard = fit_guard(ctx, teachers, teachers[:1], S, anchor=g_fan)   # X1 edit teacher: K0 + fan targets, fan state
    # --warp_targets (fan_fit's flags): E = K0 + the fan targets + the C1 targets (stored), anchor = the fan state;
    # the replay K pixels dropped above are no source of E (the warp would bring them back at the prior cameras)
    warp, winfo = [], None
    if a.warp_targets:
        warp, winfo = fit_warp_targets(ctx, run, FAN + [CHAIN], g_fan, I_key, valid_key, kd, drop=drop)
    del g_fan
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    seed_all(a)
    g, anc, _ = s2.load_state(ctx, run("fan_fit", "state.pt"), seed=sd)
    groups = {"current": a.chain_p_cur, "replay": a.chain_p_replay}
    stats = run_fit(ctx, g, anc, [kt] + tc + replay + warp, a.chain_iters, a.chain_time_s, f"[S3 chain {CHAIN}]", S,
                    diag=key_psnr_fn(ctx, I_key, valid_key),
                    groups=warp_groups(a, groups) if warp else groups, prune_hook=guard)
    check = s2.locked_rows_check(lock_ref(run, key_st), g)
    s2.save_state(run("chain_fit", "state.pt"), g, anc, {"S": key_st["meta"]["S"], "sigma": float(sigma),
                                                         "sigma_bands": key_st["meta"].get("sigma_bands")})
    s2.dump(run("chain_fit", "replay_ref.json"), replay_errors(ctx, g, tc, own_fit="chain fit"))
    res = {"step": f"S3 chain {CHAIN} fit", "k_colour": a.k_colour, "frames": per, "arc_depth": dinfo,
           "seeds": sinfo, "accepted": [int(t["name"].split("/")[-1]) for t in tc], "replay_k_drop": drop_info,
           "fit": stats, "locked_rows_check": check, "anchor": anc.summary(), "seconds": time.time() - t0}
    if winfo is not None:
        res["warp_targets"] = winfo
    s2.dump(run("chain_fit", "metrics.json"), res)
    return {"accepted": len(tc), "locked_equal": check.get("all_equal")}


# ====================================================================== G3: the multi-key loop (K1)
def k1_arcs(a):
    """The K1 arc names of --k_new_arcs (default K1H+, K1H-, K1U)."""
    return ["K1" + x.strip() for x in a.k_new_arcs.split(",") if x.strip()]


def g2_run_of(ctx):
    a = ctx.args
    if not getattr(a, "g2_run", ""):
        raise SystemExit("[vse_s3] the k1 steps need --g2_run <finished G2 fan run dir> (its targets are E0, its "
                         "fan_fit/state.pt the default --start_state)")
    return s2.Run(os.path.abspath(a.g2_run))


def resolve_k_new(ctx, name=None):
    """--k_new -> the TRAIN camera that becomes K1: exact image_name match, suffix fallback ('0885' matches
    'DSCF0885'), 2+ matches refused as ambiguous, and a warp-eval held-out camera (ctx.held) refused."""
    name = ctx.args.k_new if name is None else name
    if not name:
        raise SystemExit("[vse_s3] --k_new <training camera image_name> is required for the k1 steps (G3)")
    m = [c for c in ctx.train if c.image_name == name] or \
        [c for c in ctx.train if c.image_name.endswith(name)]
    if len(m) > 1:
        raise SystemExit(f"[vse_s3] --k_new {name!r} is ambiguous: {sorted(c.image_name for c in m)}")
    if not m:
        raise SystemExit(f"[vse_s3] --k_new {name!r}: no training camera matches (exact or suffix)")
    cam = m[0]
    if cam.image_name in {c.image_name for c in getattr(ctx, "held", [])}:
        raise SystemExit(f"[vse_s3] --k_new {cam.image_name} is a warp-eval held-out camera (ctx.held): the held "
                         f"set grades the edit, it must never become a key")
    return cam


def _sha256(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def support_union(A, B, voxel):
    """SupportGrid union ON A's LATTICE: the union grid's origin is snapped to A's origin modulo the voxel size,
    so every A voxel maps bit-exactly (only B is re-quantized, +- half a voxel at its boundary). The earlier
    from_points union re-originated the lattice at min(points) - pad, losing half-voxel slivers of A's coverage -
    the consolidation lfs_split found the S projection falling outside S1 by up to 2.1% of a view's S pixels
    (2026-11-28; 'S1 = S u S(K1) lost S voxels'). Both inputs are already dilated, so dilate=0. None = empty set."""
    if A is None or B is None:
        return A if B is None else B
    if abs(float(A.voxel) - float(voxel)) > 1e-9 or abs(float(B.voxel) - float(voxel)) > 1e-9:
        raise SystemExit(f"[vse_s3] support_union: voxel sizes differ (A {A.voxel}, B {B.voxel}, asked {voxel}); "
                         f"a union across lattices would silently re-quantize the support")
    def centres(S):
        ijk = torch.nonzero(S.occ)
        return S.origin.to(torch.float32).to(ijk.device) + (ijk.float() + 0.5) * S.voxel
    ca = centres(A)
    pts = torch.cat([ca, centres(B).to(ca.device)])
    a0 = A.origin.to(torch.float32).to(pts.device)
    lo = pts.min(0).values - voxel
    lo = a0 + torch.floor((lo - a0) / voxel) * voxel      # snap onto A's lattice
    hi = pts.max(0).values + voxel
    dims = torch.ceil((hi - lo) / voxel).long().clamp_min(1)
    occ = torch.zeros(*dims.tolist(), dtype=torch.bool, device=pts.device)
    ijk = torch.floor((pts - lo) / voxel).long()
    ijk = torch.minimum(ijk.clamp_min(0), dims - 1)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return vg.SupportGrid(occ, lo, float(voxel))


def k1_depth(ctx, run, cam, sigma):
    """kd1, K1's key/depth.pt analogue ({D_key, Cg, D0, M_key, M_orig}, the same keys as the S2 key/depth.pt so
    key_source reads it unchanged), cached in k1/depth.pt; built from moge_k1's outputs exactly as the S2 key step
    (vse_s2.step_key / vmo.key_depth). D0 is the ORIGINAL model's depth at K1 (matching K0's file), although the
    start state already carries the K0 edit there - spec-silent decision, flagged in the plan."""
    p = run("k1", "depth.pt")
    if not os.path.exists(p):
        a, d = ctx.args, dev()
        Mk1 = s2.load_npy(run("moge", "k1", "e.npy")).to(d)
        Mo1 = s2.load_npy(run("moge", "k1", "o.npy")).to(d)
        D0 = depth_of(ctx, cam, ctx.g0)
        Dk, Cg, kinfo = vmo.key_depth(Mk1, Mo1, D0, sigma, a.sigma_k, a.cg_min_px, align=a.moge_align == "affine",
                                      near_max=s2.near_max_of(ctx),
                                      detrend_edges=s2.band_edges(ctx) if a.key_detrend else None)
        log(f"K1 key depth: {json.dumps(kinfo)}")
        torch.save({"D_key": Dk.cpu(), "Cg": Cg.cpu(), "D0": D0.cpu(), "M_key": Mk1.cpu(), "M_orig": Mo1.cpu()}, p)
    return torch.load(p, map_location="cpu", weights_only=False)


def k1_lobe(ctx, run, g_start, sp, targets, gate=None):
    """Build-once edit lobe of the START state over the edit targets (reply 19 item 1; beags/edit_lobe.py), cached
    in <run>/k1/lobe.pt keyed by the start-state sha256 + the build flags (LOBE_BUILD_FLAGS): a changed state or
    flag rebuilds, exactly like a stale AVF cache. targets: the edit-target dicts whose supervised pixels feed the
    masses (K0 + the stored fan targets on W > 0 + warp targets on their covered pixels only;
    edit_lobe.edit_mask). gate: the update gate for the U class (default: the start state's vse_fv_train extra).
    No step calls this yet (--k_source, items 3+, will), so every existing output is byte-identical."""
    from beags import edit_lobe as el
    a = ctx.args
    expect = {"start_state_sha256": _sha256(sp), "n_targets": len(targets), "cls_rule": el.CLS_RULE,
              **{k: float(getattr(a, k)) for k in LOBE_BUILD_FLAGS}}
    p = run("k1", "lobe.pt")
    # the lobe lives on the CPU: conf / render_maps move the rows they use to the model's device themselves
    lb = el.load_lobe(p, **expect)
    if lb is not None:
        log(f"k1 lobe: cache hit ({p}; {lb['counts']})")
        return lb
    t0 = time.time()
    lb = el.build_lobe(g_start, ctx.g0, targets, ctx.pipe, margin_deg=a.lobe_margin_deg, q=a.lobe_q,
                       rho_min=a.lobe_rho_min, delta_rgb=a.ev_delta_rgb, delta_alpha=a.ev_delta_alpha, gate=gate)
    run.mk("k1")
    el.save_lobe(p, lb, **expect)
    log(f"k1 lobe: {len(lb['e_cameras'])} edit cameras, classes {json.dumps(lb['counts'])}, rho < "
        f"{a.lobe_rho_min} share {lb['rho_low_share']:.4f} (SH-field trigger), {time.time() - t0:.0f} s -> {p}")
    return lb


# ====================================================================== items 3-8 (reply 19): k_source / band /
# repaint / compose / T5. ALL pure helpers first (CPU-tested in tests/test_compose.py), then the step wiring.
def k1_lobe_targets(ctx, g2run, I_key, kd, valid_key, extra=()):
    """The edit-target dicts the k1 lobe is built over (the caller-assembled ~170-camera list of reply 19): K0 (its
    valid pixels) + the stored fan targets of the g2 run (their W > 0 pixels), plus `extra` (the warp targets when
    the caller built them: k1_ksource adds them under --warp_targets)."""
    tg = [key_target(ctx, I_key, kd, valid_key)]
    for name in FAN:
        tg += load_targets(ctx, g2run, name)
    return tg + list(extra)


@torch.no_grad()
def source_angle_map(view, D, src, centres):
    """(H, W) degrees at each pixel's surface point between the direction to its warp SOURCE camera and the
    direction to the TARGET camera (item 3's 'source angle': 0 = the source saw the point from this very direction,
    large = a grazing / opposite view whose colour is unreliable here). From the warp's src index map (warp_multi:
    -1 = no source) and the warp target depth D; 180 where there is no source or no depth (fails every <= bar)."""
    dmap, o = vg.pixel_rays(view, D.device)
    P = o[None, None, :] + dmap * D[..., None].float()
    C = torch.as_tensor(np.stack([np.asarray(c, dtype=np.float64) for c in centres]), dtype=torch.float32,
                        device=D.device)
    sc = C[src.clamp_min(0)]

    def norm(v):
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cosang = (norm(o[None, None, :] - P) * norm(sc - P)).sum(-1).clamp(-1.0, 1.0)
    ang = torch.rad2deg(torch.acos(cosang))
    return torch.where((src >= 0) & (D > 0), ang, torch.full_like(ang, 180.0))


def directional_k(mode, valid, alpha, s, e, r, ev_hi=0.7, ev_lo=0.3, s_band=0.15, erode_cells=2,
                  min_island=64, cell_keep=0.75, fill_cells=16, cell=KS_CELL, trust=None):
    """The K evidence mask of one frame under --k_source `mode` (item 3; the add_args help spells the modes out).
    valid: the warp-valid mask; s / e / r: the edit lobe's per-pixel maps at this camera (edit_lobe.render_maps).
    Reply 23 item 4: NO source-angle term anywhere - pole_b = warp-valid INTERSECT s >= ev_hi + s_band, then the
    cell erosion, then islands < min_island dropped; hybrid demotes on weak evidence (s < ev_hi - s_band) alone
    (the lobe already encodes direction). trust (reply 27, --ev_trust_new_key_deg; None = off, byte-identical):
    a bool mask of warp-valid pixels whose winning warp source is the CURRENT KEY at a small source angle -
    promoted to K regardless of s AFTER the mode's own machinery (so erosion / island rules cannot drop them),
    intersected with valid here so pole_b's K-subset-of-valid invariant holds. Invariants the tests pin: pole_a /
    hybrid never fill a shell pixel (the fill needs e >= 0.8); pole_a demotes nothing (valid is a subset of K);
    pole_b fills nothing (K is a subset of valid); and the ledger's demoted_px / filled_px are exactly
    |valid & ~K| / |K & ~valid|.
    -> (K (H, W) bool, ledger dict)."""
    from beags import composite_metrics as cmet
    valid = vg._sq(valid).bool()
    d_ = valid.device
    alpha = vg._sq(alpha).float().to(d_)
    s = vg._sq(s).float().to(d_)
    e = vg._sq(e).float().to(d_)
    r = vg._sq(r).float().to(d_)
    led = {"mode": mode, "warp_valid_px": int(valid.sum())}
    if mode == "warp":
        K = valid.clone()
        led.update(k_px=int(K.sum()), demoted_px=0, filled_px=0)
        return K, led
    # the residual bar of the directional fill: the q90 of r over the warp-K pixels (inf without any warp K)
    r_bar = float(torch.quantile(r[valid].float(), 0.9)) if bool(valid.any()) else float("inf")
    dir_ok = (s >= ev_hi) & (e >= 0.8) & (alpha >= 0.3) & (r <= r_bar)
    led["r_bar_q90_warp_k"] = None if math.isinf(r_bar) else r_bar
    led["dir_candidate_px"] = int(dir_ok.sum())
    if mode == "pole_a":
        K = valid | dir_ok
    elif mode == "pole_b":
        K0m = valid & (s >= ev_hi + s_band)
        ck = cmet.cell_occupancy(K0m, cell) > 0
        ck = vm.erode(ck, int(erode_cells))
        ck = vm.remove_small(ck, int(min_island))
        led["kept_cells"] = int(ck.sum())
        K = K0m & cmet.expand_cells(ck, *K0m.shape, cell).to(d_)
    elif mode == "hybrid":
        # directional demotion (reply 23 item 4): weak evidence alone, s < ev_hi - s_band (no source-angle term:
        # the lobe already encodes direction)
        dem = valid & (s < ev_hi - s_band)
        keepK = valid & ~dem
        fill0 = dir_ok & ~keepK
        ck = cmet.cell_occupancy(keepK | fill0, cell) >= cell_keep
        ck_solid = vm.remove_small(ck, int(min_island))
        holes = vm.fill_small_holes(ck_solid, int(fill_cells)) & ~ck_solid
        gated = holes & (cmet.cell_mean(s, cell).to(d_) >= ev_hi)      # evidence-gated hole fill
        led["dropped_sparse_or_island_cells"] = int((cmet.cell_occupancy(fill0 | keepK, cell) > 0).sum()
                                                    - ck_solid.sum())
        led["gated_hole_cells"] = int(gated.sum())
        H, W = valid.shape
        cells_px = cmet.expand_cells(ck_solid | gated, H, W, cell).to(d_)
        fill = (fill0 | (cmet.expand_cells(gated, H, W, cell).to(d_) & (s >= ev_hi) & (alpha >= 0.3))) & cells_px
        K = keepK | fill
    else:
        raise ValueError(f"--k_source {mode!r}: choose from {K_SOURCES}")
    if trust is not None:
        # reply 27 (--ev_trust_new_key_deg): the edit lobe is built on E0 supervision only, so the CURRENT KEY's
        # own reprojection scores low s and pole_b would demote the very pixels that ARE the edit from that
        # direction. The ledger count makes a silently-inert rule visible (e.g. chain_max_sources dropped K1).
        t = vg._sq(trust).bool().to(d_) & valid
        led["trust_promoted_px"] = int((t & ~K).sum())
        K = K | t
    led.update(k_px=int(K.sum()), demoted_px=int((valid & ~K).sum()), filled_px=int((K & ~valid).sum()))
    return K, led


def ksource_classes(K, alpha, s, ev_lo, ring_px, hole_px, k_alpha):
    """Frame classes from a directional K mask (replies 17/19): K through the same speck / ring handling as the
    warp classes (vm.kgb_classes on the 0/1 evidence), then, for the directional parts, the remaining G pixels with
    s >= ev_lo become B (some evidence, not enough for K) and s < ev_lo stay G."""
    cls = vm.kgb_classes(K.float(), vg._sq(alpha).float().to(K.device), 0.9, k_alpha, 0.1, ring_px, hole_px).clone()
    cls[(cls == vm.G_CLS) & (vg._sq(s).float().to(K.device) >= ev_lo)] = vm.B_CLS
    return cls


class KSource:
    """--k_source hook (item 3): ONE class hook used by k1_keep and render_arc. Holds the start state's edit lobe;
    per frame it renders the s/e/r maps through the existing render path (edit_lobe.render_maps), computes the
    source angles from the warp's src map, and classifies with directional_k + ksource_classes. Mode 'warp' never
    builds one (k1_ksource returns None: the default pipeline is byte-identical). render: a render_geom stand-in
    for the CPU tests."""

    def __init__(self, args, lobe, g, pipe, render=None):
        self.args, self.lobe, self.g, self.pipe, self.render = args, lobe, g, pipe, render

    def maps(self, cam):
        from beags import edit_lobe as el
        return el.render_maps(cam, self.g, self.pipe, self.lobe, render=self.render)

    def classes(self, cam, valid, alpha, D=None, src=None, centres=None, mode=None, new_key_idx=None):
        """-> (cls (H, W) int8, K (H, W) bool, ledger, maps). mode: override --k_source (k1_compose's C4/C5/C6).
        D / src / centres fed the removed source-angle term (reply 23 item 4) and are read again ONLY by the
        reply-27 trust rule: with new_key_idx (the CURRENT KEY's index in the warp source list; None / -1 = off -
        the key-frame callers, where K1 is never a source) and --ev_trust_new_key_deg > 0, warp-valid pixels whose
        winning source is the new key at source angle <= the bar are promoted to K regardless of s (K1's composite
        IS the edit from that direction); E0-sourced pixels keep the pole gating."""
        a = self.args
        m = self.maps(cam)
        trust = None
        deg = float(getattr(a, "ev_trust_new_key_deg", 0.0) or 0.0)
        if new_key_idx is not None and int(new_key_idx) >= 0 and deg > 0 and D is not None and src is not None:
            D_ = vg._sq(D).float()
            ang = source_angle_map(vg.View.from_camera(cam).to(D_.device), D_, src.to(D_.device), centres)
            trust = vg._sq(valid).bool().to(D_.device) & (src.to(D_.device) == int(new_key_idx)) & (ang <= deg)
        K, led = directional_k(mode or a.k_source, valid, alpha, m["s"], m["e"], m["r"], ev_hi=a.ev_hi,
                               ev_lo=a.ev_lo, s_band=a.ev_s_band,
                               erode_cells=a.ev_erode_cells, min_island=a.ev_min_island, cell_keep=a.ev_cell_keep,
                               fill_cells=a.ev_fill_cells, trust=trust)
        return ksource_classes(K, alpha, m["s"], a.ev_lo, a.ring_px, a.hole_px, a.k_alpha), K, led, m


def k1_lobe_start(ctx, run, sp, g_start, g2run, I_key, kd, valid_key):
    """The START state's edit lobe over the FULL target list: K0 + the stored fan targets, plus the warp targets
    built exactly as the fit builds them when --warp_targets is on (the full ~170-camera list). k1_ksource AND
    k1_compose's directional variants both build the lobe here, so their K decisions come from the same evidence
    and the single k1/lobe.pt cache (keyed by n_targets) never thrashes between two target counts."""
    a = ctx.args
    extra = []
    if a.warp_targets:
        extra, _ = fit_warp_targets(ctx, run, FAN, g_start, I_key, valid_key, kd,
                                    roots={n: g2run("targets") for n in FAN},
                                    unc_base=g_start if a.warp_uncovered == "start" else None)
    return k1_lobe(ctx, run, g_start, sp, k1_lobe_targets(ctx, g2run, I_key, kd, valid_key, extra=extra))


def k1_ksource(ctx, run, sp, g_start, g2run, I_key, kd, valid_key):
    """The k1 steps' KSource under --k_source != 'warp' (None under the default: byte-identical). The lobe comes
    from the k1_lobe cache on the START state (k1_lobe_start: the full target list)."""
    a = ctx.args
    if a.k_source not in DIR_K_SOURCES:        # warp (and S2's anchor): no hook, byte-identical
        return None
    lobe = k1_lobe_start(ctx, run, sp, g_start, g2run, I_key, kd, valid_key)
    return KSource(a, lobe, g_start, ctx.pipe)


@torch.no_grad()
def lobe_coverage(cam, g, pipe, lobe, render=None, alpha_min=1e-4):
    """(H, W) blend-weighted share of lobe-ok rows at each pixel (the E2 grid's 'lobe coverage' column): rows with
    a usable cone (lobe['ok']) rendered as a constant feature, divided by alpha."""
    render = vg.render_geom if render is None else render
    ok = lobe["ok"].to(g._xyz.device).float()
    out = render(cam, g, pipe, colors=torch.stack([ok, ok, ok], dim=1), require_depth=False)
    A = out["A"]
    return torch.where(A > alpha_min, (out["rgb"][0] / A.clamp_min(alpha_min)).clamp(0, 1), torch.zeros_like(A))


# ---------------------------------------------------------------- E1 band (item 4) + E3 repaint (item 5)
def band_weight(hard, band, band_px):
    """(H, W) float generator weight on the band: 1/band_px next to the hard K, rising linearly to 1 at band_px
    away (Chebyshev rings of the hard K); 1 on band pixels the hard K cannot reach (a K island the erosion removed
    entirely); 0 outside the band."""
    w = torch.ones(band.shape, dtype=torch.float32, device=band.device)
    if bool(hard.any()):
        reach = hard
        for d_ in range(1, int(band_px) + 1):
            nxt = vm.dilate(hard, d_)
            w[nxt & ~reach] = d_ / float(band_px)
            reach = nxt
    return torch.where(band, w, torch.zeros_like(w))


def band_blend(v, comp, keep, K, band_px):
    """E1: hard K = erode(K, band_px), band = K & ~hard. Band pixels become (1 - w) keep + w v (v = the generator
    output after the clamped ring match; w = band_weight, the linear ramp from the K interior); hard-K pixels stay
    `keep` bit for bit; everything outside K keeps `comp` (the ordinary paste). -> (comp', hard, band, w)."""
    K = K.bool()
    hard = vm.erode(K, int(band_px))
    band = K & ~hard
    w = band_weight(hard, band, band_px)
    out = torch.where(band[None], (1 - w[None]) * keep.float() + w[None] * v.float(), comp.float())
    out = torch.where(hard[None], keep.float(), out)
    return out, hard, band, w


def reharden(repaint, comp, K):
    """E3: the repainted image with the K interior forced back to `comp` (whose K pixels are the keep image
    already), then the bit-identical check. -> (out, info)."""
    K = K.bool()
    out = torch.where(K[None], comp.float(), repaint.float())
    if not torch.equal(out[:, K], comp[:, K]):
        raise RuntimeError("[vse_s3] E3 repaint: K interior not bit-identical after re-hardening")
    return out, {"changed_px": int(((out - comp.float()).abs().amax(0) > 0).sum()), "k_px": int(K.sum())}


def k1_repaint_pass(ctx, run, comp, hardK, W1, H1):
    """E3 (--k1_repaint > 0): a low-strength Qwen pass over the WHOLE composite, then K-interior re-hardening with
    the bit-identical check. Resumable: the step saves k1/keyframe_pre.png and writes qwen/k1_repaint_request.json
    (it carries 'strength' and the pre-image's sha256; the qwen handler refuses a strength it cannot honour instead
    of silently editing at full strength) and stops with instructions; the rerun after the qwen node picks the
    output up. Identity guard: an edit.png whose request records ANOTHER pre-image sha (other band flags, or a
    repaint that landed for a different composite) is discarded and re-requested, never silently re-hardened."""
    a = ctx.args
    rp = run("qwen", "k1_repaint", "edit.png")
    rq = run("qwen", "k1_repaint_request.json")
    s2.save_png(run("k1", "keyframe_pre.png"), comp)
    sha = _sha256(run("k1", "keyframe_pre.png"))
    fresh = os.path.exists(rp) and os.path.exists(rq) and \
        vm.read_request(rq, "qwen").get("image_sha256") == sha
    if not fresh:
        for p in (rp, run("qwen", "k1_repaint", "stats.json")):
            if os.path.exists(p):
                os.remove(p)                   # stale: generated from another pre-image
        run.mk("qwen", "k1_repaint")
        vm.write_request(rq, "qwen", {
            "image": os.path.realpath(run("k1", "keyframe_pre.png")), "reference": "",
            "strength": float(a.k1_repaint), "image_sha256": sha,
            "out": os.path.join(os.path.realpath(run("qwen", "k1_repaint")), "edit.png"),
            "done": os.path.join(os.path.realpath(run("qwen", "k1_repaint")), "stats.json"),
            "width": int(W1), "height": int(H1)})
        raise SystemExit(f"[vse_s3] k1_edit E3 repaint (--k1_repaint {a.k1_repaint}): "
                         f"{run('qwen', 'k1_repaint_request.json')} written; run the qwen node on it, then rerun "
                         f"k1_edit (its done-file was not written)")
    rpi = s2.load_img(rp, (int(W1), int(H1))).to(comp.device)
    vm.check_live_image(rpi, rp)
    out, rinfo = reharden(rpi, comp, hardK)
    rinfo["strength"] = float(a.k1_repaint)
    return out, rinfo


# ---------------------------------------------------------------- T5 (item 8) + the k1_compose helpers (item 6)
def worst_targets(per_target, q):
    """T5: the worst ceil(q * n) targets by residual (lowest PSNR now on their scored pixels), worst first -
    REPORTED AND FLAGGED only, nothing is refit and no weight changes."""
    rows = [(k, v) for k, v in per_target.items() if v.get("psnr_now") is not None]
    rows.sort(key=lambda kv: kv[1]["psnr_now"])
    n = math.ceil(float(q) * len(rows))
    return [{"name": k, "arc": v.get("arc"), "psnr_now": v["psnr_now"], "drop_db": v.get("drop_db")}
            for k, v in rows[:n]]


def parse_variants(s, allow_empty=False):
    """--k1_variants 'C1,C1s2,...' -> the ordered unique variant names; unknown codes refused; empty refused unless
    allow_empty (step_args probes the directional condition with it)."""
    names = list(dict.fromkeys(v.strip() for v in (s or "").split(",") if v.strip()))
    if not names:
        if allow_empty:
            return []
        raise SystemExit(f"[vse_s3] k1_compose needs --k1_variants (e.g. C1,C1s2,C2,C2b,C3,C4,C5); the arm codes "
                         f"{K1_VARIANTS} are in GLOSSARY.md section 9")
    bad = [v for v in names if vbase(v) not in K1_VARIANTS or (v.endswith("-t") and vbase(v) in ("C3", "C1s2"))]
    if bad:
        raise SystemExit(f"[vse_s3] --k1_variants: unknown {bad}; choose from {K1_VARIANTS} (+ a -t suffix for "
                         f"the class-wise Lab transfer, reply 24; not on C3 / C1s2)")
    return names


def compose_tag_of(args):
    """Reply 27 feature 2 (--k1_compose_qwen PATH + --k1_compose_tag TAG: the lever-1 Q-probe through the real
    compose machinery) -> (qwen_path, tag), ('', '') = off, after validating: both must be set together, the tag
    must be path-safe, and C1s2 / C3 are refused in tag mode (their pending / qwen-request machinery is keyed to
    the default qwen/k1_s2 / qwen/k1_c3 paths and would collide with the default run's)."""
    q = getattr(args, "k1_compose_qwen", "") or ""
    tag = getattr(args, "k1_compose_tag", "") or ""
    if bool(q) != bool(tag):
        raise SystemExit("[vse_s3] --k1_compose_qwen and --k1_compose_tag must be set together: the alternative "
                         "edit needs its own output dir k1/variants_<TAG>/ (reply 27 feature 2), or the default "
                         "run's outputs would be overwritten")
    if tag:
        if not all(ch.isalnum() or ch in "_-" for ch in tag):
            raise SystemExit(f"[vse_s3] --k1_compose_tag {tag!r}: letters / digits / _ / - only (it names "
                             f"k1/variants_<TAG>/ and args/k1_compose_<TAG>.json)")
        bad = sorted({"C1s2", "C3"} & {vbase(v) for v in parse_variants(getattr(args, "k1_variants", ""),
                                                                        allow_empty=True)})
        if bad:
            raise SystemExit(f"[vse_s3] --k1_compose_tag: variants {bad} are refused in tag mode (their pending / "
                             f"qwen-request machinery is keyed to the default qwen/k1_s2 / qwen/k1_c3 paths)")
    return q, tag


def apply_compose_tag(args):
    """Reply 27 feature 2, called once from main(): in tag mode point k1_compose's done-file and PARTIAL entry at
    k1/variants_<TAG>/ - with the static entries, is_done would SKIP the tag run whenever the default metrics.json
    exists, and the stale machinery could invalidate (DELETE) the default outputs over the tag run's flags."""
    _, tag = compose_tag_of(args)
    if tag:
        DONE["k1_compose"] = [f"k1/variants_{tag}/metrics.json"]
        PARTIAL["k1_compose"] = [f"k1/variants_{tag}/pending.json"]


def out_of_hull_cams(ctx, n=2):
    """The n held-out cameras with the largest angle to K0 about the pivot (the E2 grid's 'two out-of-hull views':
    the far held set sits outside the edit cameras' hull on kitchen; the held cameras are never targets)."""
    piv = ctx.w2c_key[:3, :3].T @ (np.array([0.0, 0.0, float(ctx.pivot_depth)]) - ctx.w2c_key[:3, 3])
    k0 = vg.View.from_camera(ctx.key).centre.numpy() - piv

    def ang(cam):
        v = vg.View.from_camera(cam).centre.numpy() - piv
        c = float(np.dot(k0, v) / max(np.linalg.norm(k0) * np.linalg.norm(v), 1e-9))
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))
    return sorted(ctx.held, key=ang, reverse=True)[:n]


def arc_g_share(run):
    """Mean generate-mask share over the stored K1 arcs' frames (the 'arc masks' part of item 7's G share); None
    when no K1 arc is rendered yet."""
    vals = []
    root = run("arcs")
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            mdir = run("arcs", name, "mask")
            if not name.startswith("K1") or not os.path.isdir(mdir):
                continue
            for f_ in sorted(os.listdir(mdir)):
                vals.append(float(s2.load_mask(os.path.join(mdir, f_)).float().mean()))
    return float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------- reply 23 (corrections after Job A)
K1_ARC_RECLS_UID = 23900       # uid base of the cameras rebuilt from a stored K1 arc's cams.json


def arc_frame_cams(run, name):
    """Every stored frame camera of K1 arc `name`, rebuilt from arcs/<name>/cams.json (as k1_first_cam builds
    frame 0, so the recomputed classes see the identical cameras)."""
    cj = json.load(open(run("arcs", name, "cams.json")))
    return [vg.make_camera(np.asarray(f["w2c"], dtype=np.float64), cj["fovx"], cj["fovy"], int(cj["width"]),
                           int(cj["height"]), f["name"], K1_ARC_RECLS_UID + i)
            for i, f in enumerate(cj["frames"])]


def variant_arc_masks(ctx, run, names, dird, grid_path=None):
    """Reply 23 item 2: recompute every stored K1-arc frame's K/B/G classes under EACH variant's K rule (warp for
    C1/C1s2/C2/C2b/C3, the C_DIR_MODE pole for C4/C5/C6) from the stored warp-validity masks and the per-frame
    s/e/r maps (re-rendered through the lobe at the stored cameras; alpha = the start state's render alpha there).
    Reply 27 (C6k): a C6k name needs the "trust" context in dird (step_k1_compose builds it: the E0+K1 source list
    and the warp both on S1 = S u K1-support, as step_k1_render builds the stored arcs - the E0-only S would,
    under --cov_depth d0, fail depth agreement on exactly K1's added geometry - plus new_key_idx, centres, the
    --ev_trust_new_key_deg bar) - the warp is then RE-RUN per stored camera (k1_warp, once per frame, reused
    across variants) only to get srcm / Dt for the trust mask, while the VALID mask stays the stored wvalid, so
    the C6r-vs-C6k difference shows the trust rule and never warp drift. grid_path (reply
    27): with both a C6r and a C6k name, the per-arc K-diff grid of 6 evenly-spaced frames is written there.
    -> {variant: {"g_share_arcs" (mean G-class share), "raggedness" (per-frame metrics averaged),
    "k_temporal_iou" (mean IoU of K between consecutive frames), "frames" (+ for C6k: trust_promoted_px_mean,
    trust_zero_frames)}}; None without stored K1 arcs or without the directional context (dird)."""
    a = ctx.args
    root = run("arcs")
    arcs = [n for n in (sorted(os.listdir(root)) if os.path.isdir(root) else [])
            if n.startswith("K1") and os.path.exists(run("arcs", n, "cams.json"))]
    if not arcs or dird is None or not names:
        return None
    modes = {n: C_DIR_MODE.get(vbase(n), "warp") for n in names}
    tr = dird.get("trust")
    c6k_names = [n for n in names if vbase(n) == "C6k"]
    c6r_names = [n for n in names if vbase(n) == "C6r"]
    if c6k_names and (tr is None or tr.get("S1") is None):
        # loud, never silent (house rule): without kd1 the trust mask cannot be built and C6k's numbers would
        # silently equal C6r's; without S1 the warp would run on the E0 support and miss K1's added geometry
        raise SystemExit("[vse_s3] k1_compose C6k: no trust context (kd1 / the E0+K1 source list on S1) in dird - "
                         "run moge_k1 first (step_k1_compose refuses earlier; this guards direct callers)")
    acc = {n: {"g": [], "rag": [], "iou": [], "frames": 0, "tpx": []} for n in names}
    grid_rows = []
    for arc in arcs:
        cams = arc_frame_cams(run, arc)
        nfr = 0                                # frames with a stored wvalid (the loop below breaks there too)
        while nfr < len(cams) and os.path.exists(run("arcs", arc, "wvalid", f"{nfr:05d}.png")):
            nfr += 1
        sel = sorted({int(round(x)) for x in np.linspace(0, nfr - 1, min(6, nfr))}) if nfr else []
        tiles, tlabels = [], []
        prev = {n: None for n in names}
        for k, cam in enumerate(cams):
            vp = run("arcs", arc, "wvalid", f"{k:05d}.png")
            if not os.path.exists(vp):
                break
            m = dird["ksrc"].maps(cam)
            alpha = m["alpha"]
            valid = s2.load_mask(vp).bool().to(alpha.device)
            trust_px = None
            if c6k_names:                      # reply 27: srcm / Dt recomputed WITH the K1 source (dird["src"] is
                # E0-only), once per frame and shared by every C6k variant; valid stays the STORED wvalid.
                # Defect fix: the warp runs on tr["S1"] (S u K1-support), NEVER dird["S"] - the stored arcs and
                # step_k1_render use S1, and under --cov_depth d0 the E0-only S would fail depth agreement on
                # exactly K1's added geometry, hiding the trust rule's own pixels from the preview.
                _, _, srcm_f, _, _, Dt_f, _ = k1_warp(ctx, cam, dird["g_start"], tr["src"], tr["S1"])
                Dt_f = vg._sq(Dt_f).float()
                ang_f = source_angle_map(vg.View.from_camera(cam).to(Dt_f.device), Dt_f,
                                         srcm_f.to(Dt_f.device), tr["centres"])
                trust_px = (valid & (srcm_f.to(valid.device) == int(tr["new_key_idx"]))
                            & (ang_f.to(valid.device) <= float(tr["deg"])))
            frame_k = {}
            for n in names:
                if modes[n] == "warp":
                    K = valid
                    cls = vm.warp_classes(valid, alpha, a.ring_px, a.hole_px, a.k_alpha)
                    led = None
                else:
                    K, led = directional_k(modes[n], valid, alpha, m["s"], m["e"], m["r"], ev_hi=a.ev_hi,
                                           ev_lo=a.ev_lo, s_band=a.ev_s_band, erode_cells=a.ev_erode_cells,
                                           min_island=a.ev_min_island, cell_keep=a.ev_cell_keep,
                                           fill_cells=a.ev_fill_cells,
                                           trust=trust_px if vbase(n) == "C6k" else None)
                    cls = ksource_classes(K, alpha, m["s"], a.ev_lo, a.ring_px, a.hole_px, a.k_alpha)
                st = acc[n]
                st["g"].append(float((cls == vm.G_CLS).float().mean()))
                st["rag"].append(cmet.raggedness(K.cpu()))
                if vbase(n) == "C6k" and led is not None:
                    st["tpx"].append(int(led.get("trust_promoted_px", 0)))
                if prev[n] is not None:
                    u = int((K | prev[n]).sum())
                    if u:
                        st["iou"].append(float((K & prev[n]).sum()) / u)
                prev[n] = K
                st["frames"] += 1
                frame_k[n] = K
            if grid_path and c6r_names and c6k_names and k in sel:
                Kr = frame_k[c6r_names[0]].cpu().bool()
                Kk = frame_k[c6k_names[0]].cpu().bool()
                diff = np.zeros((*Kr.shape, 3), dtype=np.uint8)
                diff[(Kr & Kk).numpy()] = (190, 190, 190)
                diff[(Kk & ~Kr).numpy()] = (60, 200, 60)       # trust-promoted (the point of the grid)
                diff[(Kr & ~Kk).numpy()] = (220, 50, 50)       # must stay empty: the rule only adds (drift check)
                tiles.append(Image.fromarray(diff))
                tlabels.append(k)
        if tiles:
            grid_rows.append((f"{arc} (frames {tlabels})", tiles))
    if grid_path and grid_rows:
        os.makedirs(os.path.dirname(grid_path), exist_ok=True)
        ncol = max(len(t) for _, t in grid_rows)
        s1.save_grid(grid_path, grid_rows,
                     [f"frame {i + 1} of {ncol} (evenly spaced; per-arc indices in the row label): K diff"
                      for i in range(ncol)], a.grid_width,
                     header=f"C6r vs C6k arc K masks (reply 27, --ev_trust_new_key_deg "
                            f"{getattr(a, 'ev_trust_new_key_deg', 0.0)}): grey = K in both, green = C6k only "
                            f"(trust-promoted K1-sourced pixels), red = C6r only (should be empty - the rule only "
                            f"adds). valid held to the stored wvalid; srcm/Dt recomputed with the K1 source on S1 "
                            f"(S u K1-support, the stored arcs' own grid)")

    def pool_rag(rs):
        keys = ("k_cells", "components", "perimeter_cells", "compactness", "k_adjacent_to_g_share")
        return {k: (float(np.mean([r[k] for r in rs if r[k] is not None]))
                    if any(r[k] is not None for r in rs) else None) for k in keys}
    return {n: {"g_share_arcs": float(np.mean(v["g"])) if v["g"] else None,
                "raggedness": pool_rag(v["rag"]),
                "k_temporal_iou": float(np.mean(v["iou"])) if v["iou"] else None,
                "frames": v["frames"],
                # reply 27: a zero on every frame flags a silently-inert rule (deg 0, or chain_max_sources
                # dropped the K1 source from the warp order)
                **({"trust_promoted_px_mean": float(np.mean(v["tpx"])) if v["tpx"] else None,
                    "trust_zero_frames": int(sum(1 for t in v["tpx"] if t == 0))}
                   if vbase(n) == "C6k" else {})} for n, v in acc.items()}


def _zoom_box(spec, W, H):
    """'x0,y0,x1,y1' (relative) -> an int pixel crop box matched to the frame aspect (the grid resizes every tile
    to one size, so an off-aspect crop would distort): the shorter side grows about the box centre, clamped into
    the image."""
    x0, y0, x1, y1 = (float(v) for v in spec.split(","))
    bx0, by0, bx1, by1 = x0 * W, y0 * H, x1 * W, y1 * H
    bw, bh = max(bx1 - bx0, 1.0), max(by1 - by0, 1.0)
    if bw / bh > W / H:
        grow = bw * H / W - bh
        by0, by1 = by0 - grow / 2, by1 + grow / 2
    else:
        grow = bh * W / H - bw
        bx0, bx1 = bx0 - grow / 2, bx1 + grow / 2
    bw, bh = bx1 - bx0, by1 - by0
    bx0 = min(max(bx0, 0.0), W - bw) if bw <= W else 0.0
    by0 = min(max(by0, 0.0), H - bh) if bh <= H else 0.0
    return (int(round(bx0)), int(round(by0)), int(round(min(bx0 + bw, W))), int(round(min(by0 + bh, H))))


def e2_view_cams(ctx):
    """The E2 grid's comparison cameras (reply 23 item 5): --e2_cams image-name substrings resolved against the
    shared train cameras; names not found fall back to the out-of-hull pick, so other scenes still get a grid."""
    want = [w.strip() for w in (getattr(ctx.args, "e2_cams", "") or "").split(",") if w.strip()]
    out = []
    for w in want:
        hit = next((c for c in ctx.train if w in c.image_name), None)
        if hit is not None and hit not in out:
            out.append(hit)
    if len(out) < max(len(want), 2):
        for c in out_of_hull_cams(ctx, 2):
            if len(out) >= max(len(want), 2):
                break
            if c not in out:
                out.append(c)
    return out


def brown_line_attribution(ctx, run, cam_k1, dird, comp_c1, box, vdir="variants"):
    """Reply 23 item 6: where the brown line's K colour comes from - a zoomed crop of the upper-table region of C1
    with the per-pixel warp source map (srcm) and the warp-depth residual vs D0 there, written to
    k1/<vdir>/brownline.jpg (vdir, reply 27 feature 2: a tagged compose run writes variants_<TAG>/ - its C1 is
    built from the ALTERNATIVE Qwen edit and must not overwrite the default run's brownline.jpg); plus the
    frame-wide count of K pixels sharing the grazing-source signature (warp
    source angle > --ev_demote_src_deg, or a depth-residual spike |Dt - D0| / D0 > --warp_tol - both quantities
    the warp machinery already computes). K here = the stored keep rule's K (k1/cls.png)."""
    a = ctx.args
    Dt = vg._sq(dird["Dt"]).float()
    d_ = Dt.device
    D0 = vg._sq(s2.render_np(cam_k1, ctx.g0, ctx.pipe)[1]).float().to(d_)
    srcm = dird["srcm"].to(d_)
    valid = vg._sq(dird["valid"]).bool().to(d_)
    res_rel = torch.where(D0 > 0, (Dt - D0).abs() / D0.clamp_min(1e-6), torch.zeros_like(D0))
    ang = source_angle_map(vg.View.from_camera(cam_k1).to(d_), Dt, srcm, dird["centres"])
    K = (s2.load_cls(run("k1", "cls.png")) == vm.K_CLS).to(d_)
    graze = (ang > a.ev_demote_src_deg) & valid
    spike = (res_rel > a.warp_tol) & valid & (Dt > 0) & (D0 > 0)
    counts = {"k_px": int(K.sum()), "k_warp_px": int((K & valid).sum()),
              "grazing_src_deg": float(a.ev_demote_src_deg), "depth_spike_rel": float(a.warp_tol),
              "k_grazing_src_px": int((K & graze).sum()), "k_depth_spike_px": int((K & spike).sum()),
              "k_signature_px": int((K & (graze | spike)).sum())}
    # the crop row: C1 composite | source map | depth residual | signature mask, all on the upper-table box
    src_np = srcm.cpu().numpy()
    srcv = np.where(src_np < 0, 0, np.where(src_np == 0, 255, 60 + (src_np * 37) % 150)).astype(np.uint8)
    src_im = Image.fromarray(np.stack([srcv] * 3, -1))
    res_im = Image.fromarray((res_rel.clamp(0, 4 * a.warp_tol).cpu().numpy()
                              / (4 * a.warp_tol) * 255).astype(np.uint8)).convert("RGB")
    sig = torch.zeros((*K.shape, 3), dtype=torch.uint8)
    sig[(K & graze).cpu()] = torch.tensor([220, 120, 40], dtype=torch.uint8)
    sig[(K & spike).cpu()] = torch.tensor([60, 120, 220], dtype=torch.uint8)
    sig[(K & graze & spike).cpu()] = torch.tensor([220, 40, 220], dtype=torch.uint8)
    sig_im = Image.fromarray(sig.numpy())
    comp_im = Image.fromarray((comp_c1.detach().float().cpu().clamp(0, 1).numpy()
                               * 255).astype(np.uint8).transpose(1, 2, 0))
    tiles = [im.crop(box) for im in (comp_im, src_im, res_im, sig_im)]
    run.mk("k1", vdir)
    s1.save_grid(run("k1", vdir, "brownline.jpg"), [("upper-table zoom", tiles)],
                 ["C1 composite (zoom)", "warp source map (white = K0, grey = other targets, black = none)",
                  f"|warp depth - D0| / D0 (0..{4 * a.warp_tol:.2f})",
                  "grazing-source signature on K (orange = angle, blue = depth spike, magenta = both)"],
                 ctx.args.grid_width,
                 header=f"brown-line attribution at {cam_k1.image_name} (reply 23 item 6): "
                        f"{counts['k_signature_px']} of {counts['k_warp_px']} warp-K px carry the signature "
                        f"(angle > {a.ev_demote_src_deg:.0f} deg or depth residual > {a.warp_tol:.2f} rel)")
    return counts


def k1_calibration(ctx, run, dird, shell, cam_k1, vdir="variants"):
    """Reply 23 item 7: the calibration outputs re-emitted under the new class rule (edit_lobe.CLS_RULE) into
    k1/<vdir>/calibration.json (vdir, reply 27 feature 2: a tagged compose run writes variants_<TAG>/ so the
    default run's calibration.json is never overwritten) - histograms of the s/e/r maps at K1, the per-row change
    (drgb / dalpha vs G0),
    the lobe's rho / theta (rows with >= min_px mass), the rho < rho_min share, and the shell-label coverage curve
    (share of shell pixels whose s lies below the hi threshold, as a function of that threshold)."""
    from beags import edit_lobe as el
    a = ctx.args
    lobe = dird["ksrc"].lobe
    m = dird["ksrc"].maps(cam_k1)

    def hist(x, lo, hi, bins=32):
        x = np.asarray(x.detach().float().cpu() if torch.is_tensor(x) else x, dtype=np.float64).ravel()
        h, _ = np.histogram(x, bins=bins, range=(lo, hi))
        return {"counts": h.tolist(), "lo": float(lo), "hi": float(hi), "bins": int(bins), "n": int(x.size)}
    drgb, dalpha, orig = el.row_deltas(dird["g_start"], ctx.g0)
    seen = lobe["wsum"].to(lobe["rho"].device) >= float(lobe.get("min_px", el.MIN_PX))
    thr = [round(float(t), 4) for t in np.linspace(0.05, 0.95, 19)]
    sh = m["s"][shell.bool().to(m["s"].device)]
    curve = [(float((sh < t).float().mean()) if sh.numel() else None) for t in thr]
    r_hi = max(float(m["r"].max()), 1e-6)
    drgb_hi = max(float(drgb[orig].max()) if bool(orig.any()) else 0.0, 1e-6)
    out = {"cls_rule": el.CLS_RULE, "k_new": cam_k1.image_name, "counts": lobe.get("counts"),
           "rho_low_share": lobe.get("rho_low_share"), "rho_min": float(a.lobe_rho_min),
           "maps_hist": {"s": hist(m["s"], 0, 1), "e": hist(m["e"], 0, 1), "r": hist(m["r"], 0, r_hi)},
           "row_change_hist": {"d_rgb_sh0": hist(drgb[orig], 0, drgb_hi), "d_alpha": hist(dalpha[orig], 0, 1),
                               "original_rows": int(orig.sum()), "newborn_rows": int((~orig).sum())},
           "lobe_hist": {"rho": hist(lobe["rho"][seen.cpu()], 0, 1),
                         "theta_deg": hist(torch.rad2deg(lobe["theta"][seen.cpu()].float()), 0, 180),
                         "rows_with_mass": int(seen.sum())},
           "shell_px": int(shell.sum()),
           "shell_curve": {"s_hi_thresholds": thr, "shell_share_below_s": curve}}
    run.mk("k1", vdir)
    s2.dump(run("k1", vdir, "calibration.json"), out)
    return out


def compose_variant(ctx, name, qwen, qwen2, repaint, keep_rgb, cls0, a_range, dird, cam_k1):
    """One k1_compose variant (item 6; arm codes in --k1_variants' help / GLOSSARY 9) -> (composite, cls, K (the
    keep-rule mask: the hard K for the band variants), gen (the pixels that carry generator content: the new seam
    score's generate mask), fill (render-K pixels: K the warp did not provide), ledger).
    C1/C1s2/C2/C2b/C3 build on the stored keep_rgb / cls; C4/C5/C6 re-decide K with the directional hook on the
    start state's warp (`dird`), composite FROM THEIR OWN MASK (reply 23 item 4: the paste blends Qwen into
    everything outside the variant's K, so a variant's paste state always derives from its own K - in Job A the
    paste used the shared G class and C6's composite equalled C5's although its K was empty) and hard-check their
    keep rule."""
    a = ctx.args
    name = vbase(name)                         # -t (the Lab transfer) is applied by the caller on the result
    K0m, G0 = cls0 == vm.K_CLS, cls0 == vm.G_CLS
    zero = torch.zeros_like(K0m)
    if name in ("C1", "C1s2"):
        q = qwen if name == "C1" else qwen2
        comp, pinfo = vm.paste_back(q, keep_rgb, G0, a.ring_px, a.feather_px, a_range=a_range)
        return comp, cls0, K0m, G0, zero, {"mode": name, "paste": pinfo}
    if name in ("C2", "C2b"):
        band_px = 8 if name == "C2" else 16
        comp, pinfo = vm.paste_back(qwen, keep_rgb, G0, a.ring_px, a.feather_px, a_range=a_range)
        ring = vm.dilate(G0, a.ring_px) & ~G0
        aa, bb = vm.ring_colour_match(qwen, keep_rgb, ring, a_range=a_range)
        v = (aa[:, None, None] * qwen.float() + bb[:, None, None]).clamp(0, 1)
        comp, hard, bandm, _ = band_blend(v, comp, keep_rgb, K0m, band_px)
        return comp, cls0, hard, G0 | bandm, zero, {"mode": name, "band_px": band_px, "hard_k_px": int(hard.sum()),
                                                    "band_px_count": int(bandm.sum()), "paste": pinfo}
    if name == "C3":
        comp, pinfo = vm.paste_back(qwen, keep_rgb, G0, a.ring_px, a.feather_px, a_range=a_range)
        comp, rinfo = reharden(repaint, comp, K0m)
        return comp, cls0, K0m, ~K0m, zero, {"mode": name, "repaint": rinfo, "paste": pinfo}
    mode = C_DIR_MODE[name]
    d_ = dird
    cls_v, K_v, led, _ = d_["ksrc"].classes(cam_k1, d_["valid"], d_["At"], D=d_["Dt"], src=d_["srcm"],
                                            centres=d_["centres"], mode=mode)
    fill = K_v & ~d_["valid"]
    # the keep image: warp colour on every warp-valid pixel bit for bit, the START render elsewhere - so the
    # directional fill pixels carry RENDER colour ("render colour on filled holes") and warp pixels keep the warp
    keep_v = torch.where(d_["valid"][None].to(d_["rgb_w"].device), d_["rgb_w"],
                         d_["r_start"].to(d_["rgb_w"].device))
    gen = ~K_v                                 # the variant's OWN mask decides the paste (reply 23 item 4)
    comp, pinfo = vm.paste_back(qwen.to(keep_v.device), keep_v, gen, a.ring_px, a.feather_px,
                                a_range=a_range)
    if not torch.equal(comp[:, K_v], keep_v[:, K_v]):
        raise RuntimeError(f"[vse_s3] k1_compose {name}: K pixels of the composite differ from the keep image")
    if name in ("C6r", "C6k"):                 # reply 24: calibrated pole_b + the 16 px band (by VALUE - the
        # C2 / C2b band sizes have swapped names twice; --k1_band_px > 0 overrides the 16). C6k (reply 27) shares
        # the branch: at the KEY frame K1 is never a warp source for its own view (dird["src"] is E0-only and no
        # new_key_idx is passed above), so C6k's key composite MUST equal C6r's bit for bit - only its arc masks
        # differ (variant_arc_masks applies the trust rule there)
        bpx = int(a.k1_band_px) if int(getattr(a, "k1_band_px", 0) or 0) > 0 else 16
        ring = vm.dilate(gen, a.ring_px) & ~gen
        aa, bb = vm.ring_colour_match(qwen.to(keep_v.device), keep_v, ring, a_range=a_range)
        v = (aa[:, None, None] * qwen.to(keep_v.device).float() + bb[:, None, None]).clamp(0, 1)
        comp, hard, bandm, _ = band_blend(v, comp, keep_v, K_v, bpx)
        if not torch.equal(comp[:, hard], keep_v[:, hard]):
            raise RuntimeError(f"[vse_s3] k1_compose {name}: hard-K pixels differ from the keep image after "
                               f"the band")
        return comp, cls_v, hard, gen | bandm, fill & hard, \
            {"mode": name, "k_source": led, "paste": pinfo, "band_px": bpx, "hard_k_px": int(hard.sum()),
             "band_px_count": int(bandm.sum())}
    return comp, cls_v, K_v, gen, fill, {"mode": name, "k_source": led, "paste": pinfo}


def k1_support(ctx, S, kd1, cam):
    """S1 = S u support_from_cg(K1): the edit support EXTENDED by K1's own Cg points for the k1 fit / eval (without
    it, K1's seeds, L_d and S-ray masks would miss snow outside S_key); S (the E0 semantics, the g2 dir) untouched.
    Cell count checked against --s_max_cells."""
    a = ctx.args
    d = dev()
    voxel = a.s_voxel_cm / 100 * a.units_per_m
    view = vg.View.from_camera(cam).to(d)
    S_new = s2.support_from_cg(view, kd1["D_key"].to(d), kd1["D0"].to(d), kd1["Cg"].to(d).bool(), voxel, a.s_dilate)
    S1 = support_union(S, S_new, voxel)
    cells = int(S1.occ.numel()) if S1 is not None else 0
    if cells > a.s_max_cells:
        raise SystemExit(f"[vse_s3] S1 = S u S(K1) grid {cells / 1e6:.1f} M cells > --s_max_cells "
                         f"{a.s_max_cells / 1e6:.1f} M; check K1's Cg / sigma")
    log(f"S1 = S u S(K1): {int(S1.occ.sum()) if S1 is not None else 0} voxels "
        f"(S: {int(S.occ.sum()) if S is not None else 0}, K1 adds "
        f"{int(S_new.occ.sum()) if S_new is not None else 0} before the union), {cells / 1e6:.2f} M cells")
    return S1


def k1_sources(ctx, g2run, g_start, I_key, kd, S):
    """E0 as warp sources ON the start state, exactly as step_chain_render builds them: K0 (key_source) + every
    accepted fan target of the g2 run (target_source)."""
    src = [key_source(ctx, I_key, kd, g_start)]
    for name in FAN:
        for t in load_targets(ctx, g2run, name):
            src.append(target_source(ctx, t, g_start, src[0], S))
    return src


def k1_photo(ctx, cam):
    """K1's REAL training photo at cam's size, via vse_fewview's GT-image path (_gt_image on the matching
    ctx.train_full Scene camera: vg.scaled_camera starts every ctx.train copy with a ZERO original_image, which in
    G3 it1 attempt 1 reached Qwen as 'K1's photo' and the edit regenerated K0's view). Guarded: a black / constant
    image is refused loudly (vm.check_live_image)."""
    from vse_fewview import _gt_image
    for c, src in zip(ctx.train, ctx.train_full):
        if c is cam:
            img = _gt_image(src, cam)
            vm.check_live_image(img, f"training photo of {src.image_name} (the Scene camera's original_image)")
            return img
    raise SystemExit(f"[vse_s3] k1: {cam.image_name!r} is not one of the shared train cameras (ctx.train); the K1 "
                     f"photo must come from its Scene camera")


def edge_corr(a, b):
    """Pearson correlation of the Sobel edge maps of two images (vm.edge_map returns mean-0 / std-1 maps, so the
    mean of their product IS the correlation)."""
    return float((vm.edge_map(a.detach().float().cpu()) * vm.edge_map(b.detach().float().cpu())).mean())


def k0_edge_corr(ctx):
    """The same-view reference of the k1_edit gate, computed once per run from the s2 run dir: edge correlation of
    K0's own Qwen edit (key/keyframe_aligned.png; prep/keyframe.png before the key step) vs K0's photo
    (prep/key_orig.png). -> (corr, path of the edit used)."""
    W, H = ctx.key_size
    edit, _, p = s2.load_key(ctx.s2run, W, H)
    orig_p = ctx.s2run("prep", "key_orig.png")
    orig = s2.load_img(orig_p, (W, H))
    vm.check_live_image(orig, orig_p)
    return edge_corr(edit, orig), p


def k1_same_view_gate(qwen_aligned, photo, ainfo, ref):
    """Does the (aligned) Qwen output show K1's view? -> (ok, info). (a) edge_corr(aligned, K1's photo) >=
    K1_GATE_CORR_RATIO x ref (the K0 reference from k0_edge_corr); (b) when the alignment was applied at a real
    scale change (|s - 1| > K1_GATE_SCALE_EPS), its phase-correlation peak must clearly exceed the identity peak
    (x K1_GATE_PEAK_RATIO; align.json's `peak` / `peak_identity`): a wrong-view output gains nothing from rescaling,
    so its best peak stays at the identity noise level. Either failing -> the caller stops with a reason file."""
    corr = edge_corr(qwen_aligned, photo)
    reasons = []
    if not corr >= K1_GATE_CORR_RATIO * ref:
        reasons.append(f"edge corr vs K1's photo {corr:.3f} < {K1_GATE_CORR_RATIO} x K0 reference {ref:.3f}")
    peak, pid = float(ainfo.get("peak") or 0.0), float(ainfo.get("peak_identity") or 0.0)
    scale_dev = abs(float(ainfo.get("s", 1.0)) - 1.0)
    if ainfo.get("applied") and scale_dev > K1_GATE_SCALE_EPS and not peak >= K1_GATE_PEAK_RATIO * pid:
        reasons.append(f"alignment peak {peak:.5f} does not clearly exceed the identity peak {pid:.5f} "
                       f"(x{K1_GATE_PEAK_RATIO}, scale {ainfo.get('s')}): the found alignment is no better than "
                       f"none - likely not K1's view")
    info = {"edge_corr": corr, "ref_corr_k0": ref, "corr_ratio": K1_GATE_CORR_RATIO, "peak": peak,
            "peak_identity": pid, "peak_ratio": K1_GATE_PEAK_RATIO, "scale_dev": scale_dev,
            "align_applied": bool(ainfo.get("applied")), "pass": not reasons, "reasons": reasons}
    return not reasons, info


def write_k1_moge_request(run, fov):
    """The kd1 MoGe request, k1_edit's done-file: keyframe.png (the composite) and orig.png (K1's photo), each
    guarded against a black / constant image (vm.check_live_image: it must never reach MoGe)."""
    items = [{"image": run("k1", "keyframe.png"), "out": run("moge", "k1", "e.npy"), "fov_x_deg": fov},
             {"image": run("k1", "orig.png"), "out": run("moge", "k1", "o.npy"), "fov_x_deg": fov}]
    for it in items:
        vm.check_live_image(s2.load_img(it["image"]), it["image"])
    run.mk("moge", "k1")
    vm.write_request(run("moge", "k1_request.json"), "moge", vm.moge_request(items, run("moge", "k1_done.json")))


@torch.no_grad()
def pivot_depth_at(ctx, cam, g):
    """The arc pivot rule of vse_s1.build_arcs applied to model g's render at cam: the median depth of the central
    9x9 window, fallback ctx.r_med."""
    _, D, _ = s2.render_np(cam, g, ctx.pipe)
    h, w = D.shape
    win = D[h // 2 - 4:h // 2 + 5, w // 2 - 4:w // 2 + 5]
    return float(win[win > 0].median()) if bool((win > 0).any()) else float(ctx.r_med)


def k1_key_target(ctx, cam, I_k1, kd1):
    """K1 as a key target (s2.key_target on a COPY of the train camera, so the shared camera's original_image stays
    the photo): arc 'K1', K = all pixels (the composite is 'all K'), group 'current'."""
    import copy
    a = ctx.args
    W1, H1 = int(cam.image_width), int(cam.image_height)
    ones = torch.ones(H1, W1, dtype=torch.bool)
    t = s2.key_target(ctx, I_k1, kd1["D_key"], kd1["Cg"], weight=a.key_weight, valid=ones, cam=copy.copy(cam))
    t["arc"], t["K"], t["group"] = "K1", ones, "current"
    return t


def k1_diag_fn(ctx, I_key, valid_key, cam_k1, I_k1):
    """key_psnr (K0, as every fit) + k1_psnr (K1 vs the composite) per diag call."""
    base = key_psnr_fn(ctx, I_key, valid_key)
    I_k1 = I_k1.cpu()

    def f(g):
        out = base(g)
        out["k1_psnr"] = vm.psnr_on(s2.render_np(cam_k1, g, ctx.pipe)[0].cpu(), I_k1)
        return out
    return f


def check_k1_keep_inputs(ctx, run, verify_start=True):
    """Shared k1 validation: --k_new resolvable and not held out, the g2 run complete (no LOAO fan, fan_fit metrics
    there), the start state on disk and (verify_start, every step AFTER k1_keep) UNCHANGED since k1_keep recorded
    its sha256 in k1/keep.json - a rerun G2 fan fit at the same path would otherwise silently mix a new start state
    under a composite warped from the old one. -> (cam_k1, g2run, start-state path)."""
    a = ctx.args
    cam_k1 = resolve_k_new(ctx)
    g2run = g2_run_of(ctx)
    refuse_held_fan(g2run, "k1")
    if not os.path.exists(g2run("fan_fit", "metrics.json")):
        raise SystemExit(f"[vse_s3] k1: {g2run('fan_fit', 'metrics.json')} missing (finish the G2 fan first)")
    sp = start_state_of(a)
    if not sp or not os.path.exists(sp):
        raise SystemExit(f"[vse_s3] k1: start state {sp!r} missing (--start_state, default "
                         f"<g2_run>/fan_fit/state.pt)")
    kj = run("k1", "keep.json")
    if verify_start and os.path.exists(kj):
        rec = json.load(open(kj))
        sha = rec.get("start_state_sha256")
        if sha and os.path.getmtime(sp) != rec.get("start_state_mtime") and _sha256(sp) != sha:
            raise SystemExit(f"[vse_s3] k1: the start state {sp} CHANGED since k1_keep recorded it (sha256 differs; "
                             f"e.g. the G2 fan fit was resubmitted): K1's composite and keep_rgb were warped from "
                             f"the old state - rerun the iteration from k1_keep (FROM=k1_keep)")
    fm = json.load(open(g2run("fan_fit", "metrics.json")))
    if not (fm.get("fit", {}).get("start") or fm.get("start") or {}).get("g2_fv"):
        log("k1: the g2 fan fit's record carries no g2_fv block - any complete fan fit is accepted (logged)")
    return cam_k1, g2run, sp


@torch.no_grad()
def k1_warp(ctx, cam_k1, g_start, src, S):
    """The E0 -> K1 multi-source warp of step_k1_keep, in one place (k1_compose's directional variants re-run it):
    -> (rgb_w, valid, src map, warp info, seen map, Dt, At)."""
    a, d = ctx.args, dev()
    Dt, At, _ = warp_target(ctx, cam_k1, g_start, src, S)
    view = vg.View.from_camera(cam_k1).to(d)
    order = source_order([s_["name"] for s_ in src], [s_["centre"] for s_ in src], view.centre.cpu().numpy(),
                         ctx.key.image_name)
    if a.chain_max_sources > 0:
        order = order[:1 + a.chain_max_sources]
    rgb_w, valid, srcm, winfo = vm.warp_multi(src, Dt, At, view, order=order, z_tol_rel=a.z_tol_rel,
                                              tol_rel=a.warp_tol, edge_rel=a.warp_edge_rel,
                                              stretch_px=a.warp_stretch_px, seen_colour=(a.seen_colour == "edited"))
    seen = winfo.pop("seen_map")
    winfo.pop("seen_rgb", None)
    winfo.pop("seen_src", None)
    return rgb_w, valid, srcm, winfo, seen, Dt, At


@torch.no_grad()
def step_k1_keep(ctx, run):
    """G3 step 1 (CPU + renders): E0 warped into the K1 view on the start state -> K/G/B and keep_rgb (KEEP RULE:
    every valid pixel takes the WARPED sources, never anchored coverage and never the render, whatever --k_colour
    says - --k_colour still governs the K1-arc VACE bases in k1_render); the Qwen request on K1's ORIGINAL photo
    with --k_new_ref (default K0's edited key) as reference is written last (the done-file)."""
    a, d = ctx.args, dev()
    t0 = time.time()
    cam_k1, g2run, sp = check_k1_keep_inputs(ctx, run, verify_start=False)   # a k1_keep rerun ADOPTS the new state
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, ctx.s2run)
    g_start, _, _ = s2.load_state(ctx, sp)
    src = k1_sources(ctx, g2run, g_start, I_key, kd, S)
    rgb_w, valid, srcm, winfo, seen, Dt, At = k1_warp(ctx, cam_k1, g_start, src, S)
    cls = vm.warp_classes(valid, At, a.ring_px, a.hole_px, a.k_alpha)
    ks_led, K_dir = None, None
    ksrc = k1_ksource(ctx, run, sp, g_start, g2run, I_key, kd, valid_key)
    if ksrc is not None:                       # item 3: directional classes in place of warp validity alone
        cls, K_dir, ks_led, _ = ksrc.classes(cam_k1, valid, At, D=Dt, src=srcm,
                                             centres=[s_["centre"] for s_ in src])
    r_start = s2.render_np(cam_k1, g_start, ctx.pipe)[0]
    keep_rgb = torch.where(valid[None].to(r_start.device), rgb_w.to(r_start.device), r_start)
    run.mk("k1")
    if K_dir is not None:                      # reply 31: the RAW directional K - k1_edit composes from it (the
        # cls K is ring-closed and larger), exactly as the approved compose_variant preview does
        s2.save_mask(run("k1", "K_dir.png"), K_dir)
    s2.save_png(run("k1", "keep_rgb.png"), keep_rgb)
    s2.save_png(run("k1", "warp.png"), rgb_w)
    s2.save_png(run("k1", "start_render.png"), r_start)
    s2.save_cls(run("k1", "cls.png"), cls)
    s2.save_mask(run("k1", "K.png"), cls == vm.K_CLS)
    s2.save_mask(run("k1", "seen.png"), seen)
    # K1's REAL training photo (k1_photo: the Scene camera's GT, guarded non-constant) - NEVER cam_k1.original_image,
    # which is the zero image vg.scaled_camera starts every shared train copy with (G3 it1 attempt 1: Qwen got a
    # black "photo" and regenerated K0's view, K0 forgetting -21 dB)
    s2.save_png(run("k1", "orig.png"), k1_photo(ctx, cam_k1))
    shares = vm.class_shares(cls)
    s2.dump(run("k1", "keep.json"), {"k_new": cam_k1.image_name, "sources": len(src), "classes": shares,
                                     **({"k_source": ks_led} if ks_led is not None else {}),
                                     "warp": winfo, "g2_run": g2run.root, "start_state": os.path.abspath(sp),
                                     "start_state_mtime": os.path.getmtime(sp), "start_state_sha256": _sha256(sp),
                                     "keep_rule": "K pixels = the warped sources, final; Qwen/VACE fill G only",
                                     "seconds": time.time() - t0})
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    run.mk("qwen", "k1")
    vm.write_request(run("qwen", "k1_request.json"), "qwen", {
        "image": os.path.realpath(run("k1", "orig.png")),
        "reference": os.path.realpath(a.k_new_ref or ctx.s2run("key", "keyframe_aligned.png")),
        "out": os.path.join(os.path.realpath(run("qwen", "k1")), "edit.png"),
        "done": os.path.join(os.path.realpath(run("qwen", "k1")), "stats.json"), "width": W1, "height": H1})
    log(f"k1_keep ({cam_k1.image_name}): classes {json.dumps(shares)}, {len(src)} sources")
    return {"k_shares": shares, "sources": len(src)}


def parse_a_range(s):
    """--k1_paste_a_range 'lo,hi' -> (lo, hi); refused unless 0 < lo <= hi (a gain clamp must be positive)."""
    try:
        lo, hi = (float(v) for v in s.split(","))
    except ValueError:
        raise SystemExit(f"[vse_s3] --k1_paste_a_range {s!r}: expected two comma-separated floats 'lo,hi'")
    if not (0 < lo <= hi):
        raise SystemExit(f"[vse_s3] --k1_paste_a_range {s!r}: needs 0 < lo <= hi")
    return lo, hi


def step_k1_edit(ctx, run):
    """G3 step 2 (CPU assemble after qwen_k1): align the Qwen edit to keep_rgb, SAME-VIEW GATE (the aligned edit
    must show K1's view: edge corr vs K1's photo against the K0 reference + the alignment-peak check; a failure
    stops with k1/same_view_fail.json before anything is written), paste it over keep_rgb on G only (ring colour
    match + inward feather); K pixels are untouched by construction and hard-checked bit for bit -> k1/keyframe.png
    (the composited K1, every pixel final = 'all K'); the guarded MoGe request for kd1 is written last."""
    a, d = ctx.args, dev()
    t0 = time.time()
    cam_k1 = resolve_k_new(ctx)
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    keep_rgb = s2.load_img(run("k1", "keep_rgb.png")).to(d)
    cls = s2.load_cls(run("k1", "cls.png")).to(d)
    qp = run("qwen", "k1", "edit.png")
    qwen_out = s2.load_img(qp, (W1, H1)).to(d)
    vm.check_live_image(qwen_out, qp)
    # align_key -> (aligned, valid, info); the uncovered strip is border-filled and only G pixels are pasted,
    # so the valid mask is not needed here (the keep rule keeps every K pixel from keep_rgb regardless)
    qwen_aligned, _, ainfo = vm.align_key(keep_rgb, qwen_out)
    # SAME-VIEW GATE (before anything downstream is written): does the aligned Qwen output show K1's view?
    photo = s2.load_img(run("k1", "orig.png"), (W1, H1)).to(d)       # K1's real photo (k1_keep wrote it, guarded)
    ref, ref_path = k0_edge_corr(ctx)
    ok, ginfo = k1_same_view_gate(qwen_aligned, photo, ainfo, ref)
    fp = run("k1", "same_view_fail.json")
    if not ok:
        s2.dump(fp, {"gate": ginfo, "align": ainfo, "qwen_out": os.path.realpath(qp),
                     "photo": os.path.realpath(run("k1", "orig.png")), "k0_reference_edit": ref_path})
        raise SystemExit(f"[vse_s3] k1_edit SAME-VIEW GATE: {'; '.join(ginfo['reasons'])}; the Qwen output does not "
                         f"show K1's view (K0 regenerated?) - no MoGe / VACE request written, reason file {fp}; "
                         f"rerun the edit (FROM=qwen_k1, e.g. another seed) or pick another --k_new")
    if os.path.exists(fp):
        os.remove(fp)                                                # a stale reason file from a refused attempt
    K, G = cls == vm.K_CLS, cls == vm.G_CLS
    # ring_colour_match clamps a into a_range, refits b with the clamped a (b = ring_mean(keep) - a *
    # ring_mean(qwen)), and falls back to offset-only (a=1, b = ring mean difference) on a too-small ring
    lo, hi = parse_a_range(a.k1_paste_a_range)
    band_m = None
    if getattr(a, "k_source", "warp") in DIR_K_SOURCES:
        # reply 31: under a directional k_source B is DEMOTED content (0.10 <= s < pole bar), NOT a thin blend
        # ring - keeping warp/render colour there contradicts the rule that demoted it (it1b attempt 1's ghosted
        # smears). Compose EXACTLY as compose_variant's directional branch, so the key composite is the one the
        # analyst approved and byte equality with the k1_compose preview is a standing regression check:
        # Qwen into ~K_dir (G u B), the band from the RAW directional K (k1/K_dir.png, saved by k1_keep).
        kdp = run("k1", "K_dir.png")
        if not os.path.exists(kdp):
            raise SystemExit(f"[vse_s3] k1_edit (--k_source {a.k_source}): {kdp} missing - k1_keep predates the "
                             f"reply-31 directional compose; rerun it (FROM=k1_keep) to save the raw directional K")
        K_dir = s2.load_mask(kdp).bool().to(d)
        gen = ~K_dir
        comp, pinfo = vm.paste_back(qwen_aligned, keep_rgb, gen, a.ring_px, a.feather_px, a_range=(lo, hi))
        if not torch.equal(comp[:, K_dir], keep_rgb[:, K_dir]):
            raise RuntimeError("[vse_s3] k1_edit directional: K_dir pixels differ from keep_rgb after the paste")
        bpx = int(a.k1_band_px) if int(a.k1_band_px) > 0 else 16   # reply 24: the band is policy at 16 px
        ring = vm.dilate(gen, a.ring_px) & ~gen
        aa, bb = vm.ring_colour_match(qwen_aligned, keep_rgb, ring, a_range=(lo, hi))
        v_m = (aa[:, None, None] * qwen_aligned.float() + bb[:, None, None]).clamp(0, 1)
        comp, hardK, band_m, _ = band_blend(v_m, comp, keep_rgb, K_dir, bpx)
        s2.save_mask(run("k1", "band.png"), band_m)
        binfo = {"band_px": bpx, "w_band": float(a.w_band), "hard_k_px": int(hardK.sum()),
                 "band_px_count": int(band_m.sum()), "directional": True, "k_dir_px": int(K_dir.sum())}
        lo32, hi32 = float(np.float32(lo)), float(np.float32(hi))
        pinfo["a_range"] = [lo, hi]
        pinfo["clamped"] = bool(any(g_ <= lo32 or g_ >= hi32 for g_ in pinfo["a"]))
    else:
        comp, pinfo = vm.paste_back(qwen_aligned, keep_rgb, G, a.ring_px, a.feather_px, a_range=(lo, hi))
        lo32, hi32 = float(np.float32(lo)), float(np.float32(hi))   # the clamp ran in float32: compare at the bounds
        pinfo["a_range"] = [lo, hi]
        pinfo["clamped"] = bool(any(g <= lo32 or g >= hi32 for g in pinfo["a"]))
        hardK, binfo = K, None
        if int(a.k1_band_px) > 0:              # E1 band (item 4), the Qwen key paste side
            ring = vm.dilate(G, a.ring_px) & ~G
            aa, bb = vm.ring_colour_match(qwen_aligned, keep_rgb, ring, a_range=(lo, hi))
            v_m = (aa[:, None, None] * qwen_aligned.float() + bb[:, None, None]).clamp(0, 1)
            comp, hardK, band_m, _ = band_blend(v_m, comp, keep_rgb, K, int(a.k1_band_px))
            s2.save_mask(run("k1", "band.png"), band_m)
            binfo = {"band_px": int(a.k1_band_px), "w_band": float(a.w_band), "hard_k_px": int(hardK.sum()),
                     "band_px_count": int(band_m.sum())}
    tinfo = None
    if getattr(a, "k1_class_transfer", "") == "lab":   # reply 24: class-wise Lab transfer on G u band - the
        # generator's style drift (pale bulldozer) pulled back to K0's edited key; snow-class pixels untouched,
        # hard-K pixels never in the region (keep rule intact). Directional: the generated region is ~hardK.
        reg = ~hardK if getattr(a, "k_source", "warp") in DIR_K_SOURCES else \
            G | (band_m if band_m is not None else torch.zeros_like(G))
        comp, tinfo = cmet.class_lab_transfer(comp.float(),
                                              s2.load_img(run("k1", "orig.png"), (W1, H1)).to(comp.device),
                                              s2.load_key(ctx.s2run, *ctx.key_size)[0].to(comp.device), reg)
    rinfo = None
    if a.k1_repaint > 0:                       # E3 (item 5): low-strength repaint, then K-interior re-hardening
        comp, rinfo = k1_repaint_pass(ctx, run, comp, hardK, W1, H1)
    # the keep rule's bit-identical check: the whole K, or the hard K when the band is on (band pixels are blends)
    if not torch.equal(comp[:, hardK], keep_rgb[:, hardK]):
        raise RuntimeError("[vse_s3] k1_edit KEEP RULE violated: K pixels of the composite differ from keep_rgb")
    s2.save_png(run("k1", "keyframe.png"), comp)
    s2.dump(run("k1", "align.json"), {"align": ainfo, "paste": pinfo, "same_view_gate": ginfo,
                                      **({"band": binfo} if binfo is not None else {}),
                                      **({"lab_transfer": tinfo} if tinfo is not None else {}),
                                      **({"repaint": rinfo} if rinfo is not None else {})})
    rows = [(f"K1 = {cam_k1.image_name}",
             [s1._pil_rgb(s2.load_img(run("k1", "orig.png"))), s1._pil_rgb(s2.load_img(run("k1", "start_render.png"))),
              s1._pil_rgb(s2.load_img(run("k1", "warp.png"))), s2.cls_tile(cls.cpu()),
              s1._pil_rgb(qwen_aligned.cpu()), s1._pil_rgb(comp.cpu())])]
    s1.save_grid(run("k1", "grid_keep.jpg"), rows,
                 ["original photo (K1)", "start-state render (G2 fan fit)", "warped sources (black = invalid)",
                  "K/G/B (green K, yellow B, red G)", "Qwen edit (aligned to keep_rgb)",
                  "composite (keep rule: K bit-identical, Qwen fills G)"], a.grid_width,
                 header=f"G3 k1_edit: K1 composite at {cam_k1.image_name} (align {json.dumps(ainfo)[:120]})")
    write_k1_moge_request(run, math.degrees(float(cam_k1.FoVx)))
    return {"align_applied": bool(ainfo.get("applied")), "same_view_gate": ginfo, "seconds": time.time() - t0}


@torch.no_grad()
def step_k1_render(ctx, run):
    """G3 step 3: kd1 from moge_k1, then the --k_new_arcs arcs about K1's own pivot (pivot_depth_at on the start
    state), sources = E0 + the composited K1 (key_source cam=K1), frame 0 = the composite (all K), VACE masks keep
    every K pixel (render_arc keep_k=True), gate, masks grid, VACE + MoGe requests. Only the default --k_new_arcs
    is accepted for now (DONE['vace_k1'] is static; a dynamic-arc resume mechanism is deferred until needed)."""
    import vace_edit
    a, d = ctx.args, dev()
    t0 = time.time()
    if a.k_new_arcs != K1_DEFAULT_ARCS:
        raise SystemExit(f"[vse_s3] --k_new_arcs {a.k_new_arcs!r}: only the default {K1_DEFAULT_ARCS!r} is wired "
                         f"(DONE['vace_k1'] lists its three stats files; a dynamic set needs a resume-machinery "
                         f"change)")
    cam_k1, g2run, sp = check_k1_keep_inputs(ctx, run)
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, ctx.s2run)
    kd1 = k1_depth(ctx, run, cam_k1, sigma)
    S1 = k1_support(ctx, S, kd1, cam_k1)
    ctx.teacher.set_support(S1)
    g_start, _, _ = s2.load_state(ctx, sp)
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    I_k1 = s2.load_img(run("k1", "keyframe.png"), (W1, H1))
    sources = k1_sources(ctx, g2run, g_start, I_key, kd, S1) + \
        [key_source(ctx, I_k1, kd1, g_start, cam=cam_k1)]
    ksrc = k1_ksource(ctx, run, sp, g_start, g2run, I_key, kd, valid_key)   # item 3; None under --k_source warp
    # frame 0 = K1; when K1's size differs from the key size (VACE needs one uniform, 16-multiple size per window),
    # a derived camera at K1's pose with the key fov / size anchors the arcs and frame 0 shows the resized composite
    fovx, fovy, W, H = ctx.key_fov
    if (W1, H1) == tuple(ctx.key_size):
        first, frame0 = cam_k1, I_k1
    else:
        first = vg.make_camera(np.asarray(s2.vg_w2c(cam_k1), dtype=np.float64), fovx, fovy, W, H,
                               f"K1/{cam_k1.image_name}", K1_FIRST_UID)
        frame0 = s2.load_img(run("k1", "keyframe.png"), ctx.key_size)
        log(f"k1_render: K1 size {W1}x{H1} != key size {W}x{H}: frame 0 uses a derived key-size camera at K1's pose")
    w2c_k1 = np.asarray(s2.vg_w2c(cam_k1), dtype=np.float64)
    pd_k1 = pivot_depth_at(ctx, cam_k1, g_start)
    out, all_ok = {}, True
    for name in k1_arcs(a):
        az, el, rs = ARC_PARAMS[name[2:]]
        w2cs, _, _ = mcp.arc_frames(w2c_k1, pd_k1, ctx.up, az, el, rs, ARC_FRAMES)
        drop_arc(ctx, name)                    # a rerun builds the arc anew (as chain_render does for C1)
        add_arc(ctx, name, w2cs, UID[name], first_cam=first)
        cams = arc_cams(ctx, name, run, w2cs=w2cs)
        # reply 27: the composited K1 is the LAST source (built two lines above); its index is passed explicitly,
        # never assumed, so the --ev_trust_new_key_deg rule (inert at the 0 default) trusts the right source
        per, _, _ = render_arc(ctx, run, name, cams, g_start, sources, frame0, a.k_colour, S=S1, keep_k=True,
                               ksrc=ksrc, new_key_idx=len(sources) - 1)
        ok, st = arc_stats_and_gate(ctx, run, name, cams, per, ARC_PARAMS[name[2:]],
                                    {"around": "K1", "k_new": cam_k1.image_name, "pivot_depth": pd_k1,
                                     "sources": len(sources), **target_flags(a)})
        masks_grid(ctx, run, name, st, vace_edit)
        out[name] = {"k1": st["k_share_frame1"], "g_last": st["g_share_last_kept"], "gate": st["gate"]["pass"]}
        all_ok &= ok
    s2.dump(run("arcs", "k1_render.json"), {"arcs": out, "k_new": cam_k1.image_name, "pivot_depth": pd_k1,
                                            "sources": len(sources), "seconds": time.time() - t0, **target_flags(a)})
    if a.gate and not all_ok:
        raise SystemExit(f"[vse_s3] FAIL-FAST GATE (k1): {json.dumps(out)}; VACE not run (--gate 0 overrides)")
    write_requests(ctx, run, k1_arcs(a), os.path.realpath(run("k1", "keyframe.png")),
                   run("moge", "k1_arcs_request.json"), run("moge", "k1_arcs_done.json"))
    return out


def step_k1_fit(ctx, run):
    """G3 step 4: ONE fit from the start state (theta0 of the trust box = that state: begin_trust / begin_fv_ref run
    on the just-loaded parameters at fit start) over group 'current' = K1 + the K1-arc targets and group 'replay' =
    K0 + the fan targets (K1 takes the p_key key draw; K0 rides the replay group stack, vse_s1.fit's multi-key rule;
    --replay_k_drop vs the start state); FV gate from a fresh mass pass of the START STATE over
    E1 = K1 + the accepted K1-arc cameras ONLY (apply_g2_fv base=g_start; warp / replay / held cameras never);
    warp targets over E0 u E1 (roots span the g2 dir and this one, K1 as an extra key; --warp_uncovered start trains
    the uncovered pixels with the start-state render); free-space teachers = E0 u E1 at the start state. Flags =
    G2-best, passed by slurm/vse_s3.sh."""
    a, d = ctx.args, dev()
    t0 = time.time()
    mode = g2_fv_mode(a, stage="k1")
    if mode != "fv":
        raise SystemExit("[vse_s3] k1_fit needs --g2_fv 1 with --fv_gate_tau / --fv_step_scale (the G2-best flags): "
                         "the start state is unlocked and the FV gate replaces the lockout")
    if a.warp_targets and a.warp_uncovered == "orig":
        raise SystemExit("[vse_s3] k1_fit: --warp_uncovered orig would train every warp camera's uncovered pixels "
                         "toward the PRE-EDIT original GW (ctx.g0) and wash the K0 edit out of them; use 'start' "
                         "(the start-state render) or ''")
    cam_k1, g2run, sp = check_k1_keep_inputs(ctx, run)
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, ctx.s2run)
    kd1 = k1_depth(ctx, run, cam_k1, sigma)
    S1 = k1_support(ctx, S, kd1, cam_k1)
    ctx.teacher.set_support(S1)
    g_start, anc_s, _ = s2.load_state(ctx, sp)
    if int(anc_s.locked_any.sum()):
        raise SystemExit("[vse_s3] k1_fit: the start state carries locked rows; the G2 orig-start fan state is "
                         "unlocked (lockout and FV gate are mutually exclusive)")
    del anc_s
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    I_k1 = s2.load_img(run("k1", "keyframe.png"), (W1, H1))
    # free-space teachers: E0 u {K1} for the seed filter; + the accepted K1-arc frames once their targets exist
    acc = {n: set(stored_frames(g2run, n)) for n in FAN}
    fan_cams = [c for n in FAN for c in ctx.arcs[n][1:] if int(c.image_name.split("/")[-1]) in acc[n]]
    teachers = fs_teachers(ctx, g_start, [ctx.key] + fan_cams + [cam_k1])
    protect = [teachers[0], teachers[-1]]      # the keys K0 + K1 only (as step_chain_fit protects K0 alone): the
    info, seeds, k1_targets = {}, [], []       # standard prune must stay free on every other target's surface
    band_kw = {} if int(a.k1_band_px) <= 0 else dict(band_px=int(a.k1_band_px), w_band=float(a.w_band),
                                                     band_a_range=parse_a_range(a.k1_paste_a_range))
    for name in k1_arcs(a):
        files = ArcFiles(run, ctx.s2run, name)
        tg, per, dinfo, sd, sinfo, _ = build_arc_targets(ctx, run, files, name, arc_cams(ctx, name, run), g_start,
                                                         S1, sigma, a.k_colour, teachers=teachers, **band_kw)
        tg = load_targets(ctx, run, name)      # the stored (8-bit) targets: fit, replay reference and eval agree
        for t in tg:
            t["group"] = "current"
        k1_targets += tg
        seeds.append(sd)
        info[name] = {"accepted": [int(t["name"].split("/")[-1]) for t in tg], "frames": per, "arc_depth": dinfo,
                      "seeds": sinfo}
        log(f"arc {name}: {len(tg)} targets, arc depth {dinfo['mode']} gate {dinfo['gate_pass']}, seeds {sinfo}")
    teachers = teachers + fs_teachers(ctx, g_start, [t["cam"] for t in k1_targets])   # E0 u E1 at the start state
    kt1 = k1_key_target(ctx, cam_k1, I_k1, kd1)
    kt0 = key_target(ctx, I_key, kd, valid_key)
    kt0["group"] = "replay"
    # replay = K0 + the fan targets; replay K pixels that moved vs the START state get weight 0 (the chain's rule)
    replay, drop_info, drop = [], {}, {}
    for name in FAN:
        tg = load_targets(ctx, g2run, name)
        nd, nk = 0, 0
        if a.replay_k_drop > 0:
            for t in tg:
                rgb = s2.render_np(t["cam"], g_start, ctx.pipe)[0].cpu()
                bad = t["K"] & ((t["rgb"].float() - rgb).abs().mean(0) > a.replay_k_drop)
                drop[t["cam"].image_name] = bad          # no warp source either (E below)
                t["W_stored"] = t["W"]
                t["W"] = torch.where(bad, torch.zeros_like(t["W"]), t["W"])
                t["cam"].original_image = torch.where(bad[None], rgb, t["rgb"].float())
                nd += int(bad.sum())
                nk += int(t["K"].sum())
        for t in tg:
            t["group"] = "replay"
        drop_info[name] = {"K_px_dropped_share": nd / max(nk, 1)}
        replay += tg
    log(f"replay K-drop rule (> {a.replay_k_drop}, vs the start state): {drop_info}")
    guard = fit_guard(ctx, teachers, protect, S1, anchor=g_start)
    warp, winfo = [], None
    if a.warp_targets:
        roots = {n: g2run("targets") for n in FAN}
        roots.update({n: run("targets") for n in k1_arcs(a)})
        warp, winfo = fit_warp_targets(ctx, run, FAN + k1_arcs(a), g_start, I_key, valid_key, kd, drop=drop,
                                       roots=roots, extra_keys=[("K1", I_k1, kd1, cam_k1)],
                                       unc_base=g_start if a.warp_uncovered == "start" else None)
    # the forgetting reference: K0 + the fan targets ON THE START STATE, before the fit (risk 7: this iteration's
    # damage, not cumulative drift; read g2run's replay_ref instead for cumulative)
    ref_before = replay_errors(ctx, g_start, [kt0] + replay, own_fit="start state (G2 fan fit)")
    seed_all(a)
    g, anc, _ = s2.load_state(ctx, sp, seed=s2.cat_seeds(seeds))
    assert int(anc.locked_any.sum()) == 0
    log("k1_fit: theta0 (trust box / FV refs) = the loaded start state; seed rows appended after its rows")
    start_info = {"start_state": os.path.abspath(sp), "k_new": cam_k1.image_name}
    start_info["g2_fv"] = apply_g2_fv(ctx, run, g, anc, g2_e_cams([kt1] + k1_targets), "k1_fit", base=g_start)
    del g_start
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    diag = k1_diag_fn(ctx, I_key, valid_key, kt1["cam"], I_k1)
    rec = None
    if a.record_views > 0:
        names = k1_arcs(a)
        rec = Recorder(ctx, run, a.fan_iters, "start state", tag="k1", arcs=[names[0], names[-1]],
                       include=K1_RECORD_INCLUDE)
        diag = rec.wrap(diag)
    groups = {"current": a.chain_p_cur, "replay": a.chain_p_replay}
    try:
        stats = run_fit(ctx, g, anc, [kt1] + k1_targets + [kt0] + replay + warp, a.fan_iters, a.fan_time_s,
                        "[G3 k1]", S1, diag=diag, prune_hook=guard,
                        groups=warp_groups(a, groups) if warp else groups, lr_warmup=a.fv_lr_warmup)
    finally:
        if rec is not None:
            rec.close()
    stats["start"] = start_info
    start_info["g2_fv"]["densify_split"] = {k: int(v) for k, v in anc.densify_split.items()}
    if getattr(anc, "g2_fix_start", None) is not None:
        start_info["g2_fv"]["identity"] = g2_fix_identity(g, anc.g2_fix_start)
        log(f"G2 FV identity (gate-fixed rows at fit end): {json.dumps(start_info['g2_fv']['identity'])}")
    s2.save_state(run("k1_fit", "state.pt"), g, anc, {"S": s2.pack_support(S1), "sigma": float(sigma),
                                                      "sigma_bands": key_st["meta"].get("sigma_bands")})
    ref = {**ref_before, **replay_errors(ctx, g, [kt1] + k1_targets, own_fit="k1 fit")}
    s2.dump(run("k1_fit", "replay_ref.json"), ref)
    rt = replay_table(ref_before, replay_errors(ctx, g, [kt0] + replay), a.pass_replay_drop)
    res = {"step": "G3 k1 fit", "k_colour": a.k_colour, "k_new": cam_k1.image_name, "arcs": info,
           "targets": {"current": 1 + len(k1_targets), "replay": 1 + len(replay), "warp": len(warp)},
           "replay_k_drop": drop_info, "fit": stats, "anchor": anc.summary(), "locked_rows": 0,
           "key_drop_db": rt["per_arc"].get("K0", {}).get("drop_db"), "forgetting_vs_start_state": rt["per_arc"],
           "seconds": time.time() - t0}
    if winfo is not None:
        res["warp_targets"] = winfo
    s2.dump(run("k1_fit", "metrics.json"), res)
    return {"key_drop_db": res["key_drop_db"], "rows": int(g._xyz.shape[0])}


@torch.no_grad()
def grid_views_k1(ctx, run, g_start, g_cur, eval_train):
    a = ctx.args
    gcams, filler = s2.held_grid_cams(ctx, eval_train)
    rows = []
    for cam in gcams + filler:
        n = cam.image_name
        t = ctx.teacher.get(n, "cpu")
        lo, hi = s2.depth_range(t["D0"])
        rs = s2.render_np(cam, g_start, ctx.pipe)[0]
        rc, Dc, _ = s2.render_np(cam, g_cur, ctx.pipe)
        rel = (Dc.cpu() - t["D0"]).abs() / t["D0"].float().clamp_min(1e-6)
        rel = torch.where(t["D0"] > 0, rel, torch.zeros_like(rel))
        rows.append((n, [s1._pil_rgb(rs.cpu()), s1._pil_rgb(rc.cpu()), s2.dtile(Dc, lo, hi),
                         s2.gray_tile(rel.clamp(max=0.05), 0, 0.05, "magma")]))
    s1.save_grid(run("grid_views_k1.jpg"), rows,
                 ["start state (G2 fan fit)", "after the k1 fit", "depth (after k1)",
                  "|D-D0|/D0 (0-5%: depth drift / outliers)"], a.grid_width,
                 header="G3 k1: held-out training cameras + held-out probes, before / after the k1 fit")


@torch.no_grad()
def k1_orbit_video(ctx, run, g_start, g_cur):
    """Orbit video of the k1 state next to the start state on the S2 orbit path (every version gets its replay and
    orbit videos)."""
    import vse_video as vv
    a = ctx.args
    p = json.load(open(a.key_path))
    stride = int(getattr(a, "orbit_stride", 0) or 4)
    cams = [vg.make_camera(np.asarray(f["w2c"]), p["fovx"], p["fovy"], int(p["width"]), int(p["height"]),
                           f"orbit/{k:03d}", 23000 + k) for k, f in enumerate(p["frames"])][::stride]
    w = vv.Writer(run.mk("video"), "orbit_k1")
    n = len(p["frames"])
    for i, cam in enumerate(cams):
        tiles = [vv.fit_w(vv.to_pil(s2.render_np(cam, g, ctx.pipe)[0])) for g in (g_start, g_cur)]
        w.add(vv.compose([tiles], ["start state (G2 fan fit)", "after the k1 fit"],
                         f"G3 k1 orbit, frame {i * stride}/{n}"))
    w.close(getattr(a, "fps", 16))


def _evaluate_k1(ctx, run):
    """G3 step 5 (k1_eval): forgetting table (K0 + the fan targets vs the START state, pooled drop <= 0.5 dB per
    arc; the K1 rows ride in the same table with own_fit 'k1 fit'), L_fs <= 1% against the edit-aware teacher of
    E0 u E1, warp eval with per-sector coverage (keep reference = the start state), K1 arc checks, grids, the
    replay video (from k1_fit's Recorder) and an orbit video. -> metrics_k1.json."""
    a = ctx.args
    s2run = ctx.s2run
    t0 = time.time()
    cam_k1, g2run, sp = check_k1_keep_inputs(ctx, run)
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, s2run)
    kd1 = k1_depth(ctx, run, cam_k1, sigma)
    S1 = k1_support(ctx, S, kd1, cam_k1)
    ctx.teacher.set_support(S1)
    g_cur, _, _ = s2.load_state(ctx, run("k1_fit", "state.pt"))
    g_start, _, _ = s2.load_state(ctx, sp)
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    I_k1 = s2.load_img(run("k1", "keyframe.png"), (W1, H1))
    kt0 = key_target(ctx, I_key, kd, valid_key)
    kt1 = k1_key_target(ctx, cam_k1, I_k1, kd1)
    tg_fan = {n: load_targets(ctx, g2run, n) for n in FAN}
    tg_k1 = {n: load_targets(ctx, run, n) for n in k1_arcs(a)}
    all_t = [kt0] + [t for n in FAN for t in tg_fan[n]] + [kt1] + [t for n in k1_arcs(a) for t in tg_k1[n]]
    ref = json.load(open(run("k1_fit", "replay_ref.json")))
    now = replay_errors(ctx, g_cur, all_t)
    rt = replay_table(ref, now, a.pass_replay_drop)
    forg = {k: v for k, v in rt["per_arc"].items() if k in ["K0"] + FAN}    # the forgetting bar: K0 + fan only
    forget_pass = bool(forg) and all(v["drop_db"] is not None and v["drop_db"] <= a.pass_replay_drop
                                     for v in forg.values())
    eval_train, prior_sample = eval_cams(ctx)
    Dts, et_info = eval_edit_teacher(ctx, run, "k1", g_start, eval_train + prior_sample, g2run=g2run,
                                     cam_k1=cam_k1, k1_arc_names=k1_arcs(a))
    geo = {"original": geom_checks(ctx, ctx.g0, eval_train, [], Dts),
           "start": geom_checks(ctx, g_start, eval_train, [], Dts),
           "now": geom_checks(ctx, g_cur, eval_train, prior_sample, Dts), "edit_teacher": et_info}
    checks = {}
    for name in k1_arcs(a):
        f0 = s2.load_img(run("arcs", name, "rgb_anchor", "00000.png"))
        checks[name] = arc_checks(ctx, run, ArcFiles(run, s2run, name), name, tg_k1[name], f0)
    now_g = geo["now"]
    passd = {"replay_drop_le_0.5_per_arc": forget_pass,
             "lfs_violations_le_1pct": now_g[lfs_key(a)]["share"] <= a.pass_lfs,
             "probe_alpha_excess_le_2pct": now_g["probe_alpha_excess"] is not None and
             now_g["probe_alpha_excess"] <= a.pass_probe_alpha,
             "key_drop_le_0.3 (S2 bar)": rt["per_arc"].get("K0", {}).get("drop_db") is not None and
             rt["per_arc"]["K0"]["drop_db"] <= a.pass_key_drop,
             "locked_rows": "n/a (the start state is unlocked; the FV gate replaces the lockout)"}
    for name in k1_arcs(a):
        for k, v in checks[name]["pass"].items():
            passd[f"{name}_{k}"] = v
    res = {"step": "G3 k1 eval", "k_colour": a.k_colour, "k_new": cam_k1.image_name,
           "forgetting": {"reference": "the start state (this iteration's damage, not cumulative)",
                          "per_arc": rt["per_arc"], "bar_db": a.pass_replay_drop, "pass": forget_pass},
           "replay": rt, "geometry": geo, "arc_checks": checks, "pass": passd,
           "eval_train_cameras": [c.image_name for c in eval_train],
           "eval_probes": [c.image_name for c in ctx.probe_held]}
    if a.k1_drop_worst_q > 0:                  # T5 (item 8): the worst targets by residual, reported + flagged ONLY
        res["drop_worst"] = {"q": float(a.k1_drop_worst_q), "note": "T5: reported and flagged only - no refit, no "
                             "weight change", "targets": worst_targets(rt["per_target"], a.k1_drop_worst_q)}
        log(f"T5 drop-worst (q {a.k1_drop_worst_q}): "
            f"{json.dumps([t['name'] for t in res['drop_worst']['targets']])}")
    if a.warp_eval or a.warp_targets:
        roots = {n: g2run("targets") for n in FAN}
        roots.update({n: run("targets") for n in k1_arcs(a)})
        res["warp_eval"] = warp_eval_block(ctx, run, "k1", g_cur, FAN + k1_arcs(a), I_key, valid_key, kd,
                                           roots=roots, extra_keys=[("K1", I_k1, kd1, cam_k1)], base_model=g_start)
    s2.dump(run("replay_k1.json"), {"now": rt})
    replay_image(run("replay_k1.jpg"), rt, {}, "k1")
    for name in k1_arcs(a):
        grid_arc(ctx, run, name, g_cur, tg_k1[name], kd, I_key, "k1")
    grid_views_k1(ctx, run, g_start, g_cur, eval_train)
    k1_orbit_video(ctx, run, g_start, g_cur)
    res["seconds"] = time.time() - t0
    s2.dump(run("metrics_k1.json"), res)
    log(f"G3 k1 pass: {json.dumps(passd)}")
    return passd


def step_k1_eval(ctx, run):
    return evaluate_stage(ctx, run, "k1")


@torch.no_grad()
def step_k1_compose(ctx, run):
    """Item 6: build the --k1_variants composite variants from ONE existing Qwen edit (qwen/k1/edit.png) into
    k1/variants/<name>/ (composite.png, cls.png, K.png, ledger.json), score each with beags/composite_metrics
    (G share, raggedness, the KEEP/GENERATED seam + the old K-edge score as seam_kb_edge, K0 Lab consistency,
    shell leakage, the demoted/filled ledger, and - reply 23 item 2 - the variant's OWN recomputed arc masks:
    g_share_arcs, arc raggedness, temporal IoU of K) and write the titled composite grid (with the zoom crop rows,
    item 8) + the E2 mask-comparison grid (item 5: pure directional K at K1 + --e2_cams), the brown-line
    attribution (item 6: brownline.jpg + the brown_line counts) and the calibration outputs under the new class
    rule (item 7: calibration.json). No VACE. Run explicitly (cmd k1_compose); it sits outside the invalidation
    graph (DEPS []) and checks its own inputs. C1s2 / C3 need their own qwen outputs: when missing the step writes
    the request through the existing qwen path, records k1/variants/pending.json and leaves the done-file
    (metrics.json) unwritten, so the rerun after the qwen node completes it."""
    a, d = ctx.args, dev()
    t0 = time.time()
    names = parse_variants(a.k1_variants)
    # reply 27 feature 2: validate the Q-probe pair (set-together, C1s2/C3-in-tag-mode refusals) BEFORE anything
    # is read or written; in tag mode every output goes under k1/variants_<TAG>/ and the edit comes from the flag
    qtag, tag = compose_tag_of(a)
    vroot = f"variants_{tag}" if tag else "variants"
    need = [os.path.join("k1", "keep_rgb.png"), os.path.join("k1", "cls.png"), os.path.join("k1", "orig.png")] \
        + ([] if tag else [os.path.join("qwen", "k1", "edit.png")])
    miss = [p for p in need if not os.path.exists(run(p))]
    if miss:
        raise SystemExit(f"[vse_s3] k1_compose needs {miss} in {run.root}: run k1_keep and the qwen node first "
                         f"(k1_compose is outside the step graph and checks its own inputs)")
    if tag and not os.path.exists(qtag):
        raise SystemExit(f"[vse_s3] k1_compose --k1_compose_qwen {qtag!r}: file missing (the Q-probe edit png "
                         f"must already exist; a tag run never writes qwen requests)")
    cam_k1, g2run, sp = check_k1_keep_inputs(ctx, run)
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    keep_rgb = s2.load_img(run("k1", "keep_rgb.png"), (W1, H1)).to(d)
    cls0 = s2.load_cls(run("k1", "cls.png")).to(d)
    photo = s2.load_img(run("k1", "orig.png"), (W1, H1))
    # tag mode reads the ALTERNATIVE edit; same check_live_image guard + align_key alignment as the default path
    qp = qtag if tag else run("qwen", "k1", "edit.png")
    qwen_out = s2.load_img(qp, (W1, H1)).to(d)
    vm.check_live_image(qwen_out, qp)
    qwen_aligned, _, ainfo = vm.align_key(keep_rgb, qwen_out)
    lo, hi = parse_a_range(a.k1_paste_a_range)
    I_key0 = s2.load_key(ctx.s2run, *ctx.key_size)[0]          # K0's edited key: the Lab-consistency reference
    pending, q2, rp_img, a2info = {}, None, None, None
    if "C1s2" in names:                        # the second Qwen seed needs its own edit png (the existing path)
        p2 = run("qwen", "k1_s2", "edit.png")
        if os.path.exists(p2):
            q2_raw = s2.load_img(p2, (W1, H1)).to(d)
            vm.check_live_image(q2_raw, p2)
            # the SAME align_key as seed 1: without it the C1 vs C1s2 comparison would be confounded by
            # registration (a slight Qwen scale/shift), not seed variance
            q2, _, a2info = vm.align_key(keep_rgb, q2_raw)
        else:
            base_req = vm.read_request(run("qwen", "k1_request.json"), "qwen")
            run.mk("qwen", "k1_s2")
            vm.write_request(run("qwen", "k1_s2_request.json"), "qwen", {
                **base_req, "seed": 2,
                "out": os.path.join(os.path.realpath(run("qwen", "k1_s2")), "edit.png"),
                "done": os.path.join(os.path.realpath(run("qwen", "k1_s2")), "stats.json")})
            pending["C1s2"] = "waiting for qwen/k1_s2/edit.png (qwen/k1_s2_request.json written: the second seed)"
    if "C3" in names:                          # the E3 repaint over the C1 paste. Its OWN qwen slot (qwen/k1_c3):
        # k1_edit's k1_repaint slot repaints a DIFFERENT pre-image (the band composite), and sharing it would
        # silently re-harden the other feature's repaint. The pre-image sha in the request is the identity guard.
        pre, _ = vm.paste_back(qwen_aligned, keep_rgb, cls0 == vm.G_CLS, a.ring_px, a.feather_px,
                               a_range=(lo, hi))
        run.mk("k1", vroot, "C3")              # vroot == "variants" here (C3 is refused in tag mode)
        s2.save_png(run("k1", vroot, "C3", "pre.png"), pre)
        sha3 = _sha256(run("k1", vroot, "C3", "pre.png"))
        p3 = run("qwen", "k1_c3", "edit.png")
        rq3 = run("qwen", "k1_c3_request.json")
        fresh3 = os.path.exists(p3) and os.path.exists(rq3) and \
            vm.read_request(rq3, "qwen").get("image_sha256") == sha3
        if fresh3:
            rp_img = s2.load_img(p3, (W1, H1)).to(d)
            vm.check_live_image(rp_img, p3)
        else:
            for pth in (p3, run("qwen", "k1_c3", "stats.json")):
                if os.path.exists(pth):
                    os.remove(pth)             # stale: generated from another pre-image
            run.mk("qwen", "k1_c3")
            vm.write_request(rq3, "qwen", {
                "image": os.path.realpath(run("k1", vroot, "C3", "pre.png")), "reference": "",
                "strength": float(a.k1_repaint) if a.k1_repaint > 0 else 0.25, "image_sha256": sha3,
                "out": os.path.join(os.path.realpath(run("qwen", "k1_c3")), "edit.png"),
                "done": os.path.join(os.path.realpath(run("qwen", "k1_c3")), "stats.json"),
                "width": W1, "height": H1})
            pending["C3"] = "waiting for qwen/k1_c3/edit.png (low-strength request qwen/k1_c3_request.json " \
                            "written; the qwen handler refuses a strength the pipeline cannot honour)"
    dird = None
    if set(C_DIR_MODE) & {vbase(n) for n in names}:   # the directional variants: the start state's warp + the edit lobe
        key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, ctx.s2run)
        g_start, _, _ = s2.load_state(ctx, sp)
        src = k1_sources(ctx, g2run, g_start, I_key, kd, S)
        rgb_w, valid, srcm, winfo, seen, Dt, At = k1_warp(ctx, cam_k1, g_start, src, S)
        # the SAME lobe as the pipeline's --k_source decisions (k1_lobe_start: + warp targets when --warp_targets
        # is on), so the variants preview the pipeline's K and the single lobe.pt cache never thrashes
        lobe = k1_lobe_start(ctx, run, sp, g_start, g2run, I_key, kd, valid_key)
        dird = {"valid": valid, "rgb_w": rgb_w, "srcm": srcm, "Dt": Dt, "At": At,
                "r_start": s2.render_np(cam_k1, g_start, ctx.pipe)[0],
                "centres": [s_["centre"] for s_ in src], "ksrc": KSource(a, lobe, g_start, ctx.pipe),
                "g_start": g_start, "S": S, "src": src}
        if any(vbase(n) == "C6k" for n in names):
            # reply 27 C6k: the arc preview needs the warp WITH K1 as a source (dird["src"] is E0-only, as the key
            # frame wants it). kd1 comes from moge_k1's outputs; k1_depth would die with a raw FileNotFoundError
            # on a run that never ran moge_k1, so refuse loudly first.
            if not (os.path.exists(run("k1", "depth.pt")) or
                    (os.path.exists(run("moge", "k1", "e.npy")) and os.path.exists(run("moge", "k1", "o.npy")))):
                raise SystemExit(f"[vse_s3] k1_compose C6k needs kd1 (k1/depth.pt, or moge/k1/e.npy + o.npy from "
                                 f"the moge_k1 node) in {run.root}: run k1_edit + moge_k1 first")
            kd1 = k1_depth(ctx, run, cam_k1, sigma)
            # reply 27 defect fix: the stored K1 arcs were built on S1 = S u K1-support - step_k1_render builds
            # BOTH its source list and its warps on S1 - so the trust context must too. Under --cov_depth d0,
            # the support grid gates where edited depth is placed (d0_target's S.ray_mask): the E0-only S misses
            # exactly K1's added geometry (kd1's Cg region), so an S-based preview warp would fail depth
            # agreement on K1's new content and understate what --ev_trust_new_key_deg promotes - on the very
            # pixels the rule exists for. dird["src"]/dird["S"] stay on S: the KEY-frame preview mirrors
            # step_k1_keep, which runs on S.
            S1 = k1_support(ctx, S, kd1, cam_k1)
            # the K1 source's rgb is only the warp COLOUR - key_source's masks (valid/srcm/Dt) never read it - so
            # any stand-in at K1's size gives identical masks; deterministic fallback order, logged:
            cand = [run("k1", "keyframe.png"), run("k1", vroot, "C6r", "composite.png"),
                    run("k1", vroot, "C1", "composite.png"), run("k1", "keep_rgb.png")]
            ip = next(p for p in cand if os.path.exists(p))    # keep_rgb is a checked input: always there
            src_k1 = k1_sources(ctx, g2run, g_start, I_key, kd, S1) + \
                [key_source(ctx, s2.load_img(ip, (W1, H1)), kd1, g_start, cam=cam_k1)]
            dird["trust"] = {"src": src_k1, "new_key_idx": len(src_k1) - 1, "S1": S1,
                             "centres": [s_["centre"] for s_ in src_k1], "deg": float(a.ev_trust_new_key_deg)}
            log(f"C6k trust context: K1 stand-in image {ip} (colour irrelevant for the masks), new_key_idx "
                f"{len(src_k1) - 1} of {len(src_k1)} sources on S1 (the stored arcs' grid), "
                f"--ev_trust_new_key_deg {a.ev_trust_new_key_deg}")
            if not a.ev_trust_new_key_deg > 0:
                log("C6k with --ev_trust_new_key_deg 0: the trust rule is inert and C6k reproduces C6r exactly "
                    "(pass a positive bar to see the difference)")
    variants, mets = {}, {}
    shell = None
    if dird is not None:                       # shell labels: pixels the e map says unedited rows carry (e < ev_lo)
        shell = (dird["ksrc"].maps(cam_k1)["e"] < a.ev_lo).cpu()
    arcs_g = arc_g_share(run)
    # reply 23 item 2: each variant's OWN arc masks (recomputed under its K rule), not one copied number;
    # reply 27: with both C6r and C6k requested the per-arc K-diff grid shows what the trust rule promoted
    vb = {vbase(n) for n in names if n not in pending}
    arcm = variant_arc_masks(ctx, run, [n for n in names if n not in pending], dird,
                             grid_path=(run("k1", vroot, "grid_arcmasks_c6k.jpg")
                                        if {"C6r", "C6k"} <= vb else None))
    if "C6k" in vb and "C6r" not in vb:
        log("C6k without C6r in --k1_variants: no grid_arcmasks_c6k.jpg (the diff grid needs both arms)")
    graze = None
    if dird is not None:                       # reply 24: grazing-signature pixels still kept (the brown-line count,
        # per variant) - warp source angle > --ev_demote_src_deg on warp-valid pixels
        Dt_ = vg._sq(dird["Dt"]).float()
        ang_ = source_angle_map(vg.View.from_camera(cam_k1).to(Dt_.device), Dt_, dird["srcm"].to(Dt_.device),
                                dird["centres"])
        graze = ((ang_ > a.ev_demote_src_deg) & vg._sq(dird["valid"]).bool().to(Dt_.device)).cpu()
    for name in names:
        if name in pending:
            continue
        comp, cls_v, K_v, gen_v, fill, led = compose_variant(ctx, name, qwen_aligned, q2, rp_img, keep_rgb, cls0,
                                                             (lo, hi), dird, cam_k1)
        if name.endswith("-t"):                # reply 24: class-wise Lab transfer on the generated + band pixels
            comp, tinfo = cmet.class_lab_transfer(comp.float(), photo, I_key0, gen_v)
            led = {**led, "lab_transfer": tinfo}
        vdir = run.mk("k1", vroot, name)
        s2.save_png(os.path.join(vdir, "composite.png"), comp)
        s2.save_cls(os.path.join(vdir, "cls.png"), cls_v.cpu())
        s2.save_mask(os.path.join(vdir, "K.png"), K_v)
        s2.dump(os.path.join(vdir, "ledger.json"), led)
        variants[name] = {"comp": comp.cpu(), "cls": cls_v.cpu(), "K": K_v.cpu(), "gen": gen_v.cpu(),
                          "fill": fill.cpu(), "led": led}
        va = (arcm or {}).get(name)
        mets[name] = {"ledger": led, "g_share_key": cmet.g_share(cls_v.cpu()),
                      "g_share_arcs": va["g_share_arcs"] if va else arcs_g,
                      "arcs": va,
                      "raggedness": cmet.raggedness(variants[name]["K"]),
                      # reply 23 item 1: the seam on the KEEP/GENERATED boundary; the old K-edge score rides as
                      # the secondary field seam_kb_edge
                      "seam": cmet.seam_score(variants[name]["comp"], photo, variants[name]["gen"]),
                      "seam_kb_edge": cmet.seam_kb_edge(variants[name]["comp"], photo, variants[name]["K"]),
                      "k0_lab": cmet.k0_consistency(variants[name]["comp"], I_key0),
                      "shell_leakage": cmet.shell_leakage(variants[name]["fill"], shell),
                      # reply 24: grazing-signature pixels the variant still KEEPS (0 = the brown line cannot
                      # enter the composite through K)
                      "k_grazing_src_px": None if graze is None else int((variants[name]["K"] & graze).sum()),
                      "k_grazing_share": None if graze is None else
                      float((variants[name]["K"] & graze).sum()) / max(float(variants[name]["K"].sum()), 1.0)}
    W1H1 = (int(cam_k1.image_width), int(cam_k1.image_height))
    if variants:
        zooms = [("bulldozer", _zoom_box(a.zoom_obj, *W1H1)),
                 ("upper-table seam", _zoom_box(a.zoom_table, *W1H1))]
        cmet.composite_grid(run("k1", vroot, "grid_variants.jpg"), s1.save_grid, photo, qwen_aligned.cpu(),
                            variants, a.grid_width,
                            header=f"k1_compose variants at {cam_k1.image_name} (--k1_variants {a.k1_variants}, "
                                   f"--k_source {a.k_source}); codes in GLOSSARY.md section 9",
                            zooms=zooms, ref_key=I_key0.cpu())
    brown = calib = None
    if dird is not None:                       # the E2 mask-comparison grid (reply 23 item 5): K1 + --e2_cams,
        # warp K vs the PURE directional K (s >= ev_hi AND e >= 0.8, no warp / alpha term), so demotions show
        rows_e2 = []
        for cam in [cam_k1] + e2_view_cams(ctx):
            if cam is cam_k1:
                valid_c = dird["valid"]
            else:
                _, valid_c, _, _, _, _, _ = k1_warp(ctx, cam, dird["g_start"], dird["src"], dird["S"])
            m_c = dird["ksrc"].maps(cam)
            dk = (m_c["s"] >= a.ev_hi) & (m_c["e"] >= 0.8)
            cov = lobe_coverage(cam, dird["g_start"], ctx.pipe, dird["ksrc"].lobe)
            rows_e2.append((cam.image_name, valid_c.cpu(), dk.cpu(), m_c["s"].cpu(), m_c["e"].cpu(), cov.cpu()))
        cmet.e2_mask_grid(run("k1", vroot, "grid_masks_e2.jpg"), s1.save_grid, rows_e2, a.grid_width,
                          header=f"E2 mask comparison (--k_source {a.k_source}): warp K vs the PURE directional K "
                                 f"(s >= {a.ev_hi} AND e >= 0.8) at {cam_k1.image_name} + "
                                 f"{', '.join(r[0] for r in rows_e2[1:])}")
        calib = k1_calibration(ctx, run, dird, shell, cam_k1, vdir=vroot)   # item 7: under the new class rule
        if "C1" in variants:                   # item 6: brown-line attribution on C1's upper-table crop
            brown = brown_line_attribution(ctx, run, cam_k1, dird, variants["C1"]["comp"],
                                           _zoom_box(a.zoom_table, *W1H1), vdir=vroot)
    res = {"step": "k1_compose", "k_new": cam_k1.image_name, "requested": names, "variants": mets,
           "pending": pending, "align": ainfo, "align_s2": a2info, "arcs_g_share": arcs_g,
           "brown_line": brown, "calibration": None if calib is None else f"k1/{vroot}/calibration.json",
           **({"compose_tag": tag, "compose_qwen": os.path.realpath(qp)} if tag else {}),
           "seconds": time.time() - t0}
    pp = run("k1", vroot, "pending.json")
    if pending:
        run.mk("k1", vroot)
        s2.dump(pp, res)
        log(f"k1_compose PENDING {json.dumps(pending)}: metrics.json not written; run the qwen node(s), then rerun")
    else:
        if os.path.exists(pp):
            os.remove(pp)
        s2.dump(run("k1", vroot, "metrics.json"), res)
    return {"variants": sorted(variants), "pending": sorted(pending)}


FUNCS = {"fan_render": step_fan_render, "fan_fit": step_fan_fit, "fan_eval": step_fan_eval, "diag": step_diag,
         "chain_render": step_chain_render, "chain_fit": step_chain_fit, "chain_eval": step_chain_eval,
         "k1_keep": step_k1_keep, "k1_edit": step_k1_edit, "k1_render": step_k1_render, "k1_fit": step_k1_fit,
         "k1_eval": step_k1_eval, "k1_compose": step_k1_compose}


# ====================================================================== V6: far chain windows + refit_all
# docs/vse/vse_v2_plan.md V6. Chain windows C1..C9 (continue H+, az +) and C1m..C9m (continue H-, az -) each warp
# K0 + the fan + the EARLIER windows' stored targets, VACE fills the rest, chain_targets stores the accepted targets
# (no fit per window); refit_all is ONE fit from the original GW (the fan_fit --fan_start orig recipe) over K0 + the
# fan + every window. This block is placed after FUNCS on purpose: it REBINDS the registry tables (STEPS, DONE, DEPS,
# NODE_ORDER, FUNCS, FP_OWN, LEGACY_FLAGS, UID; every reader looks them up at call time), so the k1 / k1_compose
# lines of those tables are never edited. Defaults = today: C1 keeps its done-files / records byte for byte.
CHAIN_RE = re.compile(r"^C([1-9])(m?)$")
CHAIN_ORDER = [f"C{k}{m}" for k in range(1, 10) for m in ("", "m")]     # C1, C1m, C2, C2m, ...: source / refit order
CHAIN_SIDEWAYS = (25.0, 0.0, 1.0)      # registry motion of every chain arc but C1 (az sign = the side)
CHAIN_MOTION = None                    # (az, el, rs) of the configured arc (apply_chain_arc); None = ARC_PARAMS[PARENT]
SOURCE_RANK = None                     # --chain_priority hop: name -> hops (source_order); None = nearest (today)
SRC_MAX = 255                          # render_arc stores clamp(src, -1, 254) + 1 in uint8: indices 0..254
CHAIN_NODES = ("chain_render", "vace_chain", "moge_chain", "chain_targets", "chain_fit", "chain_eval")
CHAIN_TARGET_NODES = ("chain_render", "vace_chain", "moge_chain", "chain_targets")   # change a window's stored targets
CHAIN_STEPS = ("chain_render", "chain_targets", "chain_fit", "chain_eval")
REFIT_STEPS = ("refit_all_fit", "refit_all_eval")
REFIT_NEW_FLAGS = ("refit_arcs", "refit_iters_orig", "refit_time_s_orig", "refit_chain_seeds")
CHAIN_V6_FLAGS = ("chain_arc", "chain_frame0", "chain_sources", "chain_motion", "chain_priority")
CHAIN_V6_DEFAULTS = {"chain_arc": "C1", "chain_frame0": "fit", "chain_sources": "all", "chain_motion": "",
                     "chain_priority": "nearest"}


def is_chain(name):
    return bool(CHAIN_RE.match(str(name)))


def chain_parent_of(name):
    """C1 -> H+, C1m -> H-, C<k> -> C<k-1>, C<k>m -> C<k-1>m (pure)."""
    m = CHAIN_RE.match(str(name))
    if not m:
        raise SystemExit(f"[vse_s3] --chain_arc {name!r}: must be C1..C9 or C1m..C9m")
    k, side = int(m.group(1)), m.group(2)
    return ("H-" if side else "H+") if k == 1 else f"C{k - 1}{side}"


def chain_ancestors(name):
    """Chain ancestors nearest the fan first: C3 -> [C1, C2] (the fan arc H+ / H- is not a chain arc)."""
    out, p = [], chain_parent_of(name)
    while is_chain(p):
        out.append(p)
        p = chain_parent_of(p)
    return out[::-1]


def chain_descendants(name):
    return [x for x in CHAIN_ORDER if name in chain_ancestors(x)]


def chain_uid(name):
    """uid base of a chain arc's 81 cameras (uid0 + k). C1 keeps 21300; right C<k> (k >= 2) 22000 + 100 (k - 2)
    (22000-22780); left C<k>m 24000 + 100 (k - 1) (24000-24880). Free of every other uid base (vse_s1/s2 21000-21180,
    H- 21200, K1 21390-21680, the 21900 fallback, orbits 23000-23259, the K1 rebuild 23900, chain_try 29000,
    coverage orbits 30000+)."""
    m = CHAIN_RE.match(name)
    k, side = int(m.group(1)), m.group(2)
    if name == "C1":
        return 21300
    return 24000 + 100 * (k - 1) if side else 22000 + 100 * (k - 2)


def chain_hop(name):
    """VACE generations behind an arc's generated pixels: K0 0, a fan arc 1, C<k> / C<k>m k + 1."""
    if name == "K0":
        return 0
    m = CHAIN_RE.match(str(name))
    return int(m.group(1)) + 1 if m else 1


def chain_motion_of(name, spec=""):
    """(az, el, rs) at frame 80 of chain arc `name`: '' -> the registry (C1: ARC_PARAMS['H+'], every other arc
    CHAIN_SIDEWAYS with the side's sign); 'parent' -> the parent's motion (H+ / H-: ARC_PARAMS; a chain parent: its
    registry motion); 'az,el,rs'."""
    side = -1.0 if name.endswith("m") else 1.0
    if not spec:
        return tuple(ARC_PARAMS["H+"]) if name == "C1" else (side * CHAIN_SIDEWAYS[0],) + tuple(CHAIN_SIDEWAYS[1:])
    if spec == "parent":
        p = chain_parent_of(name)
        return tuple(ARC_PARAMS[p]) if p in ARC_PARAMS else chain_motion_of(p, "")
    try:
        v = [float(x) for x in spec.split(",")]
    except ValueError:
        v = []
    if len(v) != 3 or v[2] <= 0:
        raise SystemExit(f"[vse_s3] --chain_motion {spec!r}: '', 'parent' or 'az,el,rs' (rs > 0)")
    return tuple(v)


def chain_done(arc):
    """{node: done-files} of chain arc `arc`; C1 = today's names exactly (+ chain_targets/C1.json)."""
    if arc == "C1":
        return {"chain_render": ["moge/chain_request.json"], "vace_chain": ["vace/C1/stats.json"],
                "moge_chain": ["moge/chain_done.json"], "chain_targets": ["chain_targets/C1.json"],
                "chain_fit": ["chain_fit/metrics.json"], "chain_eval": ["metrics_chain.json"]}
    return {"chain_render": [f"moge/chain_{arc}_request.json"], "vace_chain": [f"vace/{arc}/stats.json"],
            "moge_chain": [f"moge/chain_{arc}_done.json"], "chain_targets": [f"chain_targets/{arc}.json"],
            "chain_fit": [f"chain_fit_{arc}/metrics.json"], "chain_eval": [f"metrics_chain_{arc}.json"]}


def chain_partial(arc):
    """The stored targets go with chain_targets' done-file: a rerun window never verifies against stale targets."""
    return {"chain_targets": [f"targets/{arc}/index.json"]}


def chain_start_path(run, arc):
    return run("arcs", "chain_start.json") if arc == "C1" else run("arcs", arc, "chain_start.json")


def chain_v6_on(a):
    return any(getattr(a, k, v) != v for k, v in CHAIN_V6_DEFAULTS.items())


def chain_config(a):
    """Pure validation (main calls it through apply_chain_arc before anything): -> {arc, parent, motion, uid0, v6}.
    Refuses a bad name, a --chain_parent that is not the derived one, V6 without --cov_depth d0 + --k_colour warp
    (the K colour / warp depth must come from E, never from a fitted state that never saw chain content), and V6
    with --hold_arc (the windows need a fan fit over every arc)."""
    arc = getattr(a, "chain_arc", "C1") or "C1"
    parent = chain_parent_of(arc)
    cp = getattr(a, "chain_parent", "") or ""
    if cp and cp != parent:
        raise SystemExit(f"[vse_s3] --chain_parent {cp} != {parent}, the parent of {arc}")
    v6 = chain_v6_on(a)
    if v6 and (getattr(a, "cov_depth", "fitted") != "d0" or getattr(a, "k_colour", "render") != "warp"):
        raise SystemExit("[vse_s3] V6 chain flags (--chain_arc / --chain_frame0 / --chain_sources / --chain_motion / "
                         "--chain_priority off their defaults) need --cov_depth d0 and --k_colour warp (KCOL=warp)")
    if v6 and getattr(a, "hold_arc", ""):
        raise SystemExit("[vse_s3] V6 chain windows need a fan fit over every arc (--hold_arc '')")
    return {"arc": arc, "parent": parent, "motion": chain_motion_of(arc, getattr(a, "chain_motion", "") or ""),
            "uid0": chain_uid(arc), "v6": v6}


def apply_chain_arc(a):
    """Called once from main() right after apply_compose_tag: sets CHAIN / PARENT / CHAIN_MOTION / SOURCE_RANK and
    points the chain nodes' DONE / PARTIAL entries at the configured arc (C1: today's entries). a None: reset to C1
    (tests). -> chain_config's dict."""
    global CHAIN, PARENT, CHAIN_MOTION, SOURCE_RANK
    cfg = chain_config(a) if a is not None else {"arc": "C1", "parent": "H+", "motion": tuple(ARC_PARAMS["H+"]),
                                                 "uid0": 21300, "v6": False}
    CHAIN, PARENT, CHAIN_MOTION = cfg["arc"], cfg["parent"], cfg["motion"]
    DONE.update(chain_done(CHAIN))
    for n in CHAIN_NODES:
        PARTIAL.pop(n, None)
    PARTIAL.update(chain_partial(CHAIN))
    SOURCE_RANK = (lambda nm: chain_hop("K0" if not nm.startswith("arc_") else nm.split("/")[0][4:])) \
        if a is not None and getattr(a, "chain_priority", "nearest") == "hop" else None
    return cfg


def nearest_priority():
    """--chain_priority hop orders chain_render's warp only: a fit / eval step (warp targets, warp eval through
    vse_coverage.coverage_at -> source_order) keeps today's nearest order, exactly as the fan fit."""
    global SOURCE_RANK
    SOURCE_RANK = None


def chain_sources_of(run, arc, spec):
    """--chain_sources -> the chain arcs whose stored targets join the sources, in CHAIN_ORDER. A window takes
    sources only from arcs EARLIER in CHAIN_ORDER (no cycles: C1 = fan only, C1m = + C1, C2 = + C1, C1m, ...)."""
    done = [x for x in CHAIN_ORDER if os.path.exists(run(chain_done(x)["chain_targets"][0]))]
    earlier = CHAIN_ORDER[:CHAIN_ORDER.index(arc)]
    if spec == "fan":
        return []
    if spec == "all":
        return [x for x in earlier if x in done]
    want = chain_ancestors(arc) if spec == "ancestors" else [x.strip() for x in spec.split(",") if x.strip()]
    bad = [x for x in want if x not in done or x not in earlier]
    if bad:
        raise SystemExit(f"[vse_s3] --chain_sources {spec!r}: {bad} not done or not earlier than {arc} in CHAIN_ORDER")
    return [x for x in earlier if x in want]


def chain_class_arcs(run, x):
    """The arcs whose targets window x was warped from and classified on (render_arc's d0_target edit set beyond
    K0): its recorded source_arcs (arcs/<x>/stats.json, V6), the fan for a record without them (legacy C1)."""
    p = run("arcs", x, "stats.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    return list(st.get("source_arcs") or FAN)


def chain_source_list(ctx, run, src_arcs, g, key_src, S):
    """step_chain_render's warp sources: [K0] + one target_source per stored target of src_arcs, in that order.
    A fan arc's targets exactly as before (edit set = the key); a chain window's at the depth its own frames were
    classified on: edit_srcs = K0 + the targets of chain_class_arcs(window), built the same way (recursively,
    once each; arcs it used that src_arcs leaves out are built only as that edit set). -> (sources, owners)."""
    built = {}

    def arc_srcs(name):
        if name not in built:
            esrc = None
            if is_chain(name):
                esrc = [key_src] + [s for x in chain_class_arcs(run, name) for s in arc_srcs(x)]
            built[name] = [target_source(ctx, t, g, key_src, S, edit_srcs=esrc)
                           for t in load_targets(ctx, run, name)]
        return built[name]
    sources, owners = [key_src], ["K0"]
    for name in src_arcs:
        got = arc_srcs(name)
        sources += got
        owners += [name] * len(got)
    return sources, owners


def chain_users(run, x):
    """Windows that used arc x: its chain descendants (cameras, frame 0 and the start rule come from the parent) and
    every window whose recorded source_arcs (arcs/<y>/stats.json) names it, transitively; in CHAIN_ORDER."""
    out, frontier = [], [x]
    while frontier:
        n = frontier.pop()
        for y in CHAIN_ORDER:
            if y == x or y in out:
                continue
            p = run("arcs", y, "stats.json")
            src = json.load(open(p)).get("source_arcs", []) if os.path.exists(p) else []
            if chain_parent_of(y) == n or n in src:
                out.append(y)
                frontier.append(y)
    return [y for y in CHAIN_ORDER if y in out]


def check_chain_sources(run, arcs):
    """Refuse when a window was warped from targets that changed since (a source window rerun)."""
    bad = {}
    for y in arcs:
        p = run("arcs", y, "stats.json")
        st = json.load(open(p)) if os.path.exists(p) else {}
        for s, dg in (st.get("source_digests") or {}).items():
            if dir_digest(run("targets", s)) != dg:
                bad.setdefault(y, []).append(s)
    if bad:
        raise SystemExit(f"[vse_s3] chain windows {bad} were warped from older targets of those sources: rerun them "
                         f"(CHAIN_ARC=<arc> FROM=chain_render) in CHAIN_ORDER")


def refit_recorded_arcs(run):
    p = run("refit_all_fit", "metrics.json")
    return json.load(open(p)).get("chain_arcs", []) if os.path.exists(p) else []


def invalidate_chain_arcs(run, node):
    """V6, called at the end of invalidate_after: done-files that DONE (the configured arc only) cannot see. A node
    that changes CHAIN's stored targets reruns -> every user of CHAIN (chain_users) loses its chain done-files, and
    refit_all its own when it fitted CHAIN or a user; a fan node upstream of chain_render reruns -> every OTHER window
    (E changed under all of them; CHAIN's own and refit_all's go through DEPS). Fit / eval / diag / refit / k1 nodes
    never touch other windows. -> removed paths."""
    if node in CHAIN_TARGET_NODES:
        if node == "chain_targets" and os.path.exists(run("targets", CHAIN, "index.json")):
            return []        # verify mode (a legacy chain_fit stored them): no target changes
        victims = chain_users(run, CHAIN)
        extra = ["chain_fit/metrics.json", "metrics_chain.json"] if (CHAIN == "C1" and node == "chain_targets") \
            else []          # C1's fit has no DEPS edge to chain_targets
        hit_refit = bool(set(victims + [CHAIN]) & set(refit_recorded_arcs(run)))
    elif "chain_render" in dependents(node):          # a fan node: E changed under every window
        victims, extra, hit_refit = [x for x in CHAIN_ORDER if x != CHAIN], [], False   # refit: DEPS (fan_fit)
    else:
        return []
    gone = [p for x in victims for n in CHAIN_NODES for p in chain_done(x).get(n, []) + chain_partial(x).get(n, [])]
    gone += extra + ([p for n in REFIT_STEPS for p in DONE[n] + PARTIAL.get(n, [])] if hit_refit else [])
    gone = [p for p in dict.fromkeys(gone) if os.path.exists(run(p))]
    for p in gone:
        os.remove(run(p))
    if gone:
        log(f"{node} ({CHAIN}) reruns: chain windows / refit done-files removed {gone}")
    return gone


def stale_scope(args, cmds):
    """Steps a job's stale check compares: refit_all = fan + diag + refit steps (the windows' records belong to their
    own jobs; their targets are digest-checked by the refit); a V6 window job (chain_arc != C1) = fan + diag + chain
    steps (its own per-arc records); every other job (C1 / fan / k1) = every step but the refit's (a refit made with
    other refit flags is never stale, so never deleted, from another job)."""
    if set(cmds) & set(REFIT_STEPS):
        return FAN_NODES + ("diag",) + REFIT_STEPS
    if (getattr(args, "chain_arc", "C1") or "C1") != "C1":
        return FAN_NODES + ("diag",) + CHAIN_STEPS
    return tuple(c for c in STEPS if c not in REFIT_STEPS)


def check_args_job(run, args):
    """main's check_args[:<stage>] (the slurm job's first GW call): the chain and refit_all jobs keep the fan outputs
    (a stale fan step stops them with the diff); each job compares its stale_scope; a finished refit_all_fit whose
    recorded windows / target digests differ from what this job would fit is refused (never silently deleted: FROM=
    refit_all_fit runs invalidate: first, which passes). -> the stale step invalidated, or None."""
    ca_cmd = args.cmd.strip()
    keep = FAN_NODES if ca_cmd in ("check_args:chain", "check_args:refit_all") else ()
    scope = stale_scope(args, list(REFIT_STEPS) if ca_cmd == "check_args:refit_all" else
                        list(CHAIN_STEPS) if ca_cmd == "check_args:chain" else [])
    if ca_cmd == "check_args:refit_all" and is_done(run, "refit_all_fit"):
        d = refit_inputs_changed(run, args)
        if d:
            raise SystemExit(f"[vse_s3] refit_all_fit was fitted on other windows {json.dumps(d)[:400]}: resubmit "
                             f"with FROM=refit_all_fit to replace it (copy the run dir first to keep it)")
    c, _ = invalidate_stale(run, args, keep, steps=scope)
    log(f"check_args: {'all recorded flags match' if c is None else f'{c} and its dependents invalidated'}")
    return c


def g_far_share(run, name, per, last, pd):
    """Mean over frames 1..last of the share of a window's G pixels whose D0 (arcs/<name>/D0) is beyond 2 x the
    start pivot depth: the 'VACE invents the outdoors' watch (G far away, where the depth hole has no disparity)."""
    sh = []
    for p in per:
        k = p["frame"]
        if not 1 <= k <= last:
            continue
        G = s2.load_cls(run("arcs", name, "cls", f"{k:05d}.png")).numpy() == vm.G_CLS
        n = int(G.sum())
        if n == 0:
            continue
        D0 = np.load(run("arcs", name, "D0", f"{k:05d}.npy")).astype(np.float32)
        sh.append(float((G & (D0 > 2.0 * float(pd))).sum()) / n)
    return float(np.mean(sh)) if sh else 0.0


GRID_WINDOW_FRAMES = [1, 17, 33, 49, 61]
GRID_WINDOW_TITLES = ["GW render (original model)", "fan-fit render (anchor)",
                      "VACE input (K = warped E, hole = generate)", "K/G/B (green K, yellow B, red G)",
                      "K owner (K0 white, fan grey, chain arcs coloured)", "VACE output", "stored target (paste-back)",
                      "D_hat (MoGe differential)"]
_OWNER_FAN_GREY = {"H+": 190, "H-": 140, "U": 95}


def owner_colour(label):
    """K-owner tile colour: K0 white, the fan arcs grey levels, chain arcs a fixed colour per CHAIN_ORDER index."""
    if label == "K0":
        return (255, 255, 255)
    if label in _OWNER_FAN_GREY:
        return (_OWNER_FAN_GREY[label],) * 3
    if is_chain(label):
        pal = [(230, 60, 60), (60, 120, 230), (240, 170, 40), (60, 190, 90), (190, 70, 200), (40, 200, 200),
               (250, 110, 170), (150, 110, 60), (120, 200, 40)]
        return pal[CHAIN_ORDER.index(label) % len(pal)]
    return (60, 60, 60)


@torch.no_grad()
def grid_window(ctx, run, name, g_fan, targets):
    """grid_window_<name>.jpg: one V6 window, rows = frames 1, 17, 33, 49, 61, every column titled (the
    keep-every-intermediate-step rule). The K-owner column reads arcs/<name>/stats.json source_owners (a legacy C1
    stats.json: K0 + the fan targets). g_fan: the anchor (its renders are the stored rgb_render files)."""
    import vace_edit
    a = ctx.args
    W, H = ctx.key_size
    files = ArcFiles(run, ctx.s2run, name)
    st = json.load(open(run("arcs", name, "stats.json")))
    owners = st.get("source_owners") or (["K0"] + [n for n in FAN for _ in stored_frames(run, n)])
    lut = np.array([owner_colour(o) for o in owners] + [(0, 0, 0)], dtype=np.uint8)
    lohi = vace_edit.disparity_range(run("arcs", name, "D0")) if a.hole == "depth" else None
    tmap = {int(t["name"].split("/")[-1]): t for t in targets}
    rows = []
    for k in GRID_WINDOW_FRAMES:
        if not os.path.exists(files.f("rgb_orig", k)):
            continue
        D0 = s2.load_npy(files.f("D0", k, "npy"))
        lo, hi = s2.depth_range(D0)
        rgb_im = vace_edit.load_rgb(files.f("rgb_anchor", k))
        hole = (vace_edit.depth_image(files.f("D0", k, "npy"), *lohi) if lohi else
                Image.new("RGB", rgb_im.size, (128, 128, 128)))
        mim = Image.open(files.f("mask", k)).convert("L")
        cls = s2.load_cls(files.f("cls", k))
        src = np.asarray(Image.open(files.f("src", k))).astype(np.int64) - 1
        own = lut[np.where((src >= 0) & (src < len(owners)), src, len(owners))]
        own = np.where((cls.numpy() == vm.K_CLS)[..., None], own, 0).astype(np.uint8)
        t = tmap.get(k)
        tgt = t["rgb"].float() if t is not None else torch.zeros(3, H, W)
        Dh = t["D_hat"] if t is not None and t["D_hat"] is not None else torch.zeros_like(D0)
        p = st["per_frame"][k]
        rows.append((f"{name} frame {k}: K {100 * p['K']:.0f}% G {100 * p['G']:.0f}%"
                     + ("" if t is not None else " (not a target)"),
                     [Image.open(files.f("rgb_orig", k)).convert("RGB"),
                      Image.open(files.f("rgb_render", k)).convert("RGB"), Image.composite(hole, rgb_im, mim),
                      s2.cls_tile(cls), Image.fromarray(own), s1._pil_rgb(s2.load_img(files.vace_frame(k), (W, H))),
                      s1._pil_rgb(tgt.cpu()), s2.dtile(Dh, lo, hi)]))
    s1.save_grid(run(f"grid_window_{name}.jpg"), rows, GRID_WINDOW_TITLES, a.grid_width,
                 header=f"V6 window {name} (parent {chain_parent_of(name)}; {len(owners)} warp sources: "
                        f"{', '.join(dict.fromkeys(owners))}): {len(targets)} stored targets, frames 1-61")


def step_chain_targets(ctx, run):
    """V6: the configured chain arc's accepted targets, built exactly as step_chain_fit builds them (anchor = the fan
    state; free-space teachers = K0 + the accepted fan targets at the fan state) and stored in targets/<arc>/ for the
    later windows (warp sources) and refit_all. No fit. A dir whose chain_fit already stored them (legacy C1,
    targets/C1/index.json there): rebuilt without saving and compared (seq_sources_check), the check is recorded,
    never refused and the files never rewritten. -> done-file chain_targets/<arc>.json + grid_window_<arc>.jpg."""
    refuse_held_fan(run, "chain_targets")
    a = ctx.args
    t0 = time.time()
    check_chain_sources(run, [CHAIN])
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, ctx.s2run)
    if CHAIN not in ctx.arcs:
        add_arc(ctx, CHAIN, arc_w2cs(ctx, CHAIN, run), UID[CHAIN])
        ctx.teacher.set_support(S)
    g_fan, _, _ = s2.load_state(ctx, run("fan_fit", "state.pt"))
    acc = {n: set(stored_frames(run, n)) for n in FAN}
    teachers = fs_teachers(ctx, g_fan, [ctx.key] + [c for n in FAN for c in ctx.arcs[n][1:]
                                                    if int(c.image_name.split("/")[-1]) in acc[n]])
    have = os.path.exists(run("targets", CHAIN, "index.json"))
    prev = load_targets(ctx, run, CHAIN) if have else None
    if not have and os.path.isdir(run("targets", CHAIN)):
        shutil.rmtree(run("targets", CHAIN))   # orphan frames of an older accept set would enter dir_digest
    tc, per, dinfo, sd, sinfo, _ = build_arc_targets(ctx, run, ArcFiles(run, ctx.s2run, CHAIN), CHAIN,
                                                     arc_cams(ctx, CHAIN, run), g_fan, S, sigma, a.k_colour,
                                                     teachers=teachers, save=not have)
    chk = seq_sources_check(prev, [as_stored(t) for t in tc]) if have else None
    if chk is not None:
        log(f"chain_targets {CHAIN}: stored by chain_fit, rebuilt and compared (recorded, not refused): "
            f"identical {chk['identical']}, consistent {chk['consistent']}")
    stored = load_targets(ctx, run, CHAIN)
    grid_window(ctx, run, CHAIN, g_fan, stored)
    res = {"arc": CHAIN, "parent": PARENT, "accepted": stored_frames(run, CHAIN), "frames": per, "arc_depth": dinfo,
           "seeds": sinfo, "seed_rows": 0 if sd is None else int(sd["xyz"].shape[0]),
           "stored_by": "chain_fit (checked)" if have else "chain_targets", "check": chk,
           "digest": dir_digest(run("targets", CHAIN)), "seconds": time.time() - t0}
    s2.dump(run(DONE["chain_targets"][0]), res)
    log(f"chain_targets {CHAIN}: {len(res['accepted'])} stored targets, arc depth {dinfo.get('mode')} gate "
        f"{dinfo.get('gate_pass')}, seed rows {res['seed_rows']}")
    return {"accepted": len(res["accepted"]), "arc_depth_gate": dinfo.get("gate_pass"), "seed_rows": res["seed_rows"]}


def refit_chain_arcs(run, a):
    """--refit_arcs -> the chain arcs refit_all fits, in CHAIN_ORDER ('' = every window with chain_targets done).
    Every window needs its chain ancestors AND its recorded source arcs inside the set (else E would hold pixels
    copied from a window that is not fitted), and must still match the targets it was warped from."""
    done = [x for x in CHAIN_ORDER if os.path.exists(run(chain_done(x)["chain_targets"][0]))]
    want = [x.strip() for x in (getattr(a, "refit_arcs", "") or "").split(",") if x.strip()] or done
    miss = [x for x in want if x not in done]
    if miss or not want:
        raise SystemExit(f"[vse_s3] refit_all: chain arcs {miss or '(none)'} have no chain_targets done (run the "
                         f"windows with STAGE=chain CHAIN_ARC=<arc> STOP_AFTER=chain_targets first)")

    def need(x):
        p = run("arcs", x, "stats.json")
        src = json.load(open(p)).get("source_arcs", []) if os.path.exists(p) else []
        return chain_ancestors(x) + [s for s in src if is_chain(s)]
    gaps = {x: sorted(set(p for p in need(x) if p not in want)) for x in want}
    gaps = {x: v for x, v in gaps.items() if v}
    if gaps:
        raise SystemExit(f"[vse_s3] refit_all: windows {gaps} need those ancestors / source windows in --refit_arcs")
    chain = [x for x in CHAIN_ORDER if x in want]
    check_chain_sources(run, chain)
    return chain


def refit_inputs_changed(run, a):
    """refit_all_fit is done but its recorded windows / target digests differ from what this job would fit (a new
    window, a rerun window): -> the diff, else {}. Flag records cannot see this ('' resolves to the done windows)."""
    p = run("refit_all_fit", "metrics.json")
    if not os.path.exists(p):
        return {}
    m = json.load(open(p))
    try:
        chain = refit_chain_arcs(run, a)
    except SystemExit as e:
        return {"windows": str(e)}
    out = {}
    if m.get("chain_arcs") != chain:
        out["chain_arcs"] = [m.get("chain_arcs"), chain]
    rec = m.get("arcs", {})
    ch = [n for n in FAN + chain if n in rec and rec[n].get("digest") != dir_digest(run("targets", n))]
    if ch:
        out["targets_changed"] = ch
    return out


def unc_moved(fan_w, refit_w, ctx):
    """Prior (warp-target) cameras: uncovered_trained_share (pixels held at the ORIGINAL render, --warp_uncovered
    orig) of the fan fit minus the refit's = the share that turned 'edited' because the windows now cover it. Mean
    over all cameras and over the ones >= the far angle (45 deg) from K0 (vse_coverage.angles_to_key)."""
    import vse_coverage as vc
    pf, pr = (fan_w or {}).get("per_camera", {}), (refit_w or {}).get("per_camera", {})
    names = [n for n in pr if n in pf and "uncovered_trained_share" in pf[n] and "uncovered_trained_share" in pr[n]]
    far_deg = float(vc.coverage_args(ctx.args).far_deg)
    out = {"all": None, "far_prior": None, "cameras": len(names), "cameras_far": 0, "far_deg": far_deg,
           "rule": "fan uncovered_trained_share - refit_all's, per prior camera, mean"}
    if not names:
        return out
    cams = {c.image_name: c for c in ctx.prior_cams}
    cl = [cams[n] for n in names if n in cams]
    _, _, ang, _ = vc.angles_to_key(ctx, cl)
    far = [c.image_name for c, g in zip(cl, ang) if float(g) >= far_deg]
    dl = {n: float(pf[n]["uncovered_trained_share"]) - float(pr[n]["uncovered_trained_share"]) for n in names}
    out.update({"all": float(np.mean(list(dl.values()))), "cameras_far": len(far),
                "far_prior": float(np.mean([dl[n] for n in far])) if far else None})
    return out


def step_refit_all_fit(ctx, run):
    """V6 refit_all: ONE fit from the ORIGINAL GW with step_fan_fit's --fan_start orig recipe (the same run_fit
    call, guard, warp groups, colour lr, warm-up, Recorder views) over K0 + the 48 stored fan targets + every
    window's stored targets (refit_chain_arcs) + warp targets from E_new = K0 + fan + windows. Every arc is rebuilt
    (fan: anchor the key state / teacher K0; windows: the fan state / K0 + fan targets) for its seeds and a check
    (refused only when not consistent); the STORED targets are fitted. Its own lock reference refit_all_fit/
    lock_ref.pt; the fan's files are never written."""
    a, s2run = ctx.args, ctx.s2run
    nearest_priority()
    if a.fan_start != "orig":
        raise SystemExit("[vse_s3] refit_all is one fit from the ORIGINAL GW: pass the run's --fan_start orig recipe")
    if g2_fv_mode(a) == "fv":
        raise SystemExit("[vse_s3] refit_all: --g2_fv is not wired (fan stage only)")
    refuse_held_fan(run, "refit_all_fit")
    t0 = time.time()
    chain = refit_chain_arcs(run, a)
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, s2run)
    added = [x for x in chain if x not in ctx.arcs]
    for x in added:
        add_arc(ctx, x, arc_w2cs(ctx, x, run), UID[x])
    if added:
        ctx.teacher.set_support(S)
    g_key, _, _ = s2.load_state(ctx, s2run("key", "state.pt"))
    g_fan, _, _ = s2.load_state(ctx, run("fan_fit", "state.pt"))
    kt = key_target(ctx, I_key, kd, valid_key)
    t_key = fs_teachers(ctx, g_key, [ctx.key])
    acc = {n: set(stored_frames(run, n)) for n in FAN}
    t_fan = fs_teachers(ctx, g_fan, [ctx.key] + [c for n in FAN for c in ctx.arcs[n][1:]
                                                 if int(c.image_name.split("/")[-1]) in acc[n]])
    targets, seeds, info = [kt], [], {}
    for name in FAN + chain:                   # rebuild (seeds + a check), fit the STORED targets
        anchor, teach = (g_key, t_key) if name in FAN else (g_fan, t_fan)
        prev = load_targets(ctx, run, name)
        tg, per, dinfo, sd, sinfo, _ = build_arc_targets(ctx, run, ArcFiles(run, s2run, name), name,
                                                         arc_cams(ctx, name, run), anchor, S, sigma, a.k_colour,
                                                         teachers=teach, save=False)
        chk = seq_sources_check(prev, [as_stored(t) for t in tg])
        if not chk["consistent"]:
            raise SystemExit(f"[vse_s3] refit_all: {name}'s rebuilt targets differ from the stored ones "
                             f"({json.dumps(chk)[:400]}); a flag that shapes them changed after they were stored")
        targets += prev
        if name in FAN or a.refit_chain_seeds:
            seeds.append(sd)
        info[name] = {"accepted": [int(t["name"].split("/")[-1]) for t in prev], "arc_depth": dinfo, "seeds": sinfo,
                      "seed_rows": 0 if sd is None else int(sd["xyz"].shape[0]), "identical": chk["identical"],
                      "consistent": chk["consistent"], "digest": dir_digest(run("targets", name))}
        log(f"refit_all arc {name}: {len(prev)} stored targets (rebuilt: identical {chk['identical']}), seeds "
            f"{info[name]['seed_rows']}{'' if (name in FAN or a.refit_chain_seeds) else ' (not used)'}")
    ref_key = replay_errors(ctx, g_key, [kt], own_fit="key fit (S2)")
    guard = fit_guard(ctx, t_key, t_key, S, anchor=g_key)            # as fan_fit: X1 edit teacher K0 at key state
    warp, winfo = [], None
    if a.warp_targets:                         # E_new = K0 + fan + windows (uncovered pixels: --warp_uncovered)
        warp, winfo = fit_warp_targets(ctx, run, FAN + chain, g_key, I_key, valid_key, kd)
    del g_key, g_fan, t_fan
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    seed_all(a)
    run.mk("refit_all_fit")
    g, anc, start_info = orig_start(ctx, run, kd, I_key, S, sigma, seeds, lockout=True,
                                    ref_path=run("refit_all_fit", "lock_ref.pt"))
    iters = int(a.refit_iters_orig) or int(a.fan_iters_orig)
    time_s = float(a.refit_time_s_orig) or float(a.fan_time_s_orig)
    clr = s2.color_lr(a, a.key_dc_lr, a.key_rest_lr_mult)
    diag = key_psnr_fn(ctx, I_key, valid_key)
    rec = Recorder(ctx, run, iters, "orig", tag="refit_all") if a.record_views > 0 else None   # the fan's views
    if rec is not None:
        diag = rec.wrap(diag)
    try:
        stats = run_fit(ctx, g, anc, targets + warp, iters, time_s, "[S3 refit_all]", S, diag=diag, prune_hook=guard,
                        groups=warp_groups(a, {"rest": 1.0}) if warp else None, color_lr=clr,
                        lr_warmup=a.fv_lr_warmup)
    finally:
        if rec is not None:
            rec.close()
    stats["start"] = start_info
    check = s2.locked_rows_check(lock_ref(run, key_st, "refit_all_fit"), g)
    log(f"refit_all locked rows vs its start: {json.dumps({k: v for k, v in check.items() if k != 'equal'})}")
    s2.save_state(run("refit_all_fit", "state.pt"), g, anc, {"S": key_st["meta"]["S"], "sigma": float(sigma),
                                                             "sigma_bands": key_st["meta"].get("sigma_bands")})
    ref = {**ref_key, **replay_errors(ctx, g, targets[1:], own_fit="refit_all fit")}
    s2.dump(run("refit_all_fit", "replay_ref.json"), ref)
    rt = replay_table(ref, {**ref, **replay_errors(ctx, g, [kt])}, a.pass_replay_drop)
    res = {"step": "S3 refit_all fit", "k_colour": a.k_colour, "chain_arcs": chain, "arcs": info,
           "targets": len(targets), "fit": stats, "locked_rows_check": check, "anchor": anc.summary(),
           "key_drop_db": rt["per_arc"]["K0"]["drop_db"], "fan_start": "orig", "iters": iters, "time_s": time_s,
           "refit_chain_seeds": int(a.refit_chain_seeds), "seconds": time.time() - t0}
    if winfo is not None:
        res["warp_targets"] = winfo
        fp = run("fan_fit", "metrics.json")
        res["uncovered_vs_fan"] = unc_moved(json.load(open(fp)).get("warp_targets") if os.path.exists(fp) else None,
                                            winfo, ctx)
    s2.dump(run("refit_all_fit", "metrics.json"), res)
    return {"key_drop_db": res["key_drop_db"], "chain_arcs": chain, "locked_equal": check.get("all_equal")}


def step_refit_all_eval(ctx, run):
    nearest_priority()
    refuse_held_fan(run, "refit_all_eval")
    return evaluate_stage(ctx, run, "refit_all")


# ---- the registry, rebound (appended entries; the k1 / k1_compose entries above are untouched)
STEPS = STEPS + ("chain_targets",) + REFIT_STEPS          # appended: stale_step order only
STAGES["refit_all"] = list(REFIT_STEPS)                   # STAGES["chain"] unchanged (test_parse_cmds_order)
DONE.update({"chain_targets": ["chain_targets/C1.json"], "refit_all_fit": ["refit_all_fit/metrics.json"],
             "refit_all_eval": ["metrics_refit_all.json"]})
PARTIAL["chain_targets"] = ["targets/C1/index.json"]
DEPS.update({"chain_targets": ["moge_chain"], "refit_all_fit": ["fan_fit"], "refit_all_eval": ["refit_all_fit"]})
NODE_ORDER.insert(NODE_ORDER.index("moge_chain") + 1, "chain_targets")
NODE_ORDER[NODE_ORDER.index("chain_eval") + 1:NODE_ORDER.index("chain_eval") + 1] = list(REFIT_STEPS)
FUNCS.update({"chain_targets": step_chain_targets, "refit_all_fit": step_refit_all_fit,
              "refit_all_eval": step_refit_all_eval})
FP_IGNORE = FP_IGNORE | {"chain_parent"}
FP_OWN["chain_render"] = FP_OWN["chain_render"] | set(CHAIN_V6_FLAGS)   # named: never in fan_fit's catch-all
FP_OWN.update({"chain_targets": set(), "refit_all_fit": set(REFIT_NEW_FLAGS),
               "refit_all_eval": set(FP_OWN["fan_eval"])})
LEGACY_FLAGS["chain_render"] = {**LEGACY_FLAGS["chain_render"], **CHAIN_V6_DEFAULTS}   # NOT in NO_REVERSE_FILL
UID.update({n: chain_uid(n) for n in CHAIN_ORDER})       # C1 stays 21300; C2..C9 22000..22780; C1m..C9m 24000..24880


# ====================================================================== G3-P2: the V8 polish round (STAGE=p2)
# User-directed phase, analyst replies 38/39/43/44 (GLOSSARY "G3-P2"): a BOUNDED polish pass on the G3 state (the
# vse_v2 plan's item 12 run on <run> = the G3 it-dir). Render the fitted scene along three paths through the
# residual zones (orbit frames 100-160, the K1H- arc, a K0 -> K1 bridge), re-noise with VACE at partial strength
# (--init_sigma = --p2_sigma, the V5-era SDEdit hook), x0-pin the well-seen edited content (warp-valid K pixels at
# directional confidence s >= --p2_pin_s under the K0-union-K1 lobe; NEVER fit-render pixels), add the generated
# frames as PHOTOMETRIC-ONLY targets (reply 39: no L_d / MoGe on generated pixels - the peer's V6 trap), warm refit
# from --p2_start (default the G3 run's k1_fit/state.pt) under the FV-best bundle. Parametrised on start state and
# path set so the peer's refit_all pipeline can reuse it.
# This block sits AFTER the V6 rebind block ON PURPOSE (shared-file ordering: the V6 block rebinds the registry
# tables; the P2 rebinds below must come after it or V6 would clobber them). Like V6, it only APPENDS and REBINDS:
# the fan / chain / k1 lines above are never edited, every reader looks the tables and the wrapped functions up at
# call time, and with every --p2_* flag at its default every existing step is byte-identical (records included).
P2_STEPS = ("p2_render", "p2_fit", "p2_eval")
P2_NODES = P2_STEPS + ("vace_p2",)
P2_PATHS = ("orbit", "k1hm", "bridge")
P2_FRAMES = {"orbit": 61, "k1hm": ARC_FRAMES, "bridge": 41}    # each 4k+1 (VACE window rule); 61 and 41 OK
P2_ORBIT_LO, P2_ORBIT_HI = 100, 160                            # orbit window: one 61-frame VACE window
P2_UID = {"orbit": 25100, "k1hm": 25200, "bridge": 25300}      # fresh uid bases (21-24xxx are taken above)
P2_EVAL_ORBIT = tuple(range(120, 137))                         # residual stills (mirrors vse_consolidate
P2_PLUME_FRAMES = (126, 127, 128, 129, 130, 131, 132, 133)     # VT_ORBIT_EVAL's dense part / VT_PLUME_FRAMES)
P2_ARC_EVAL_FRAME = 8            # K1H+/- eval still: a PURE render frame (vse_consolidate VT_ARC_FRAME)
P2_DEPTH_FWD_REL = 0.05          # reply 39: a pixel counts as pulled forward at > 5% depth decrease
P2_DEPTH_FWD_SHARE = 0.05        # reply 52 daylight fix: the FLAG fires on the share of pulled bulldozer
#                                  pixels (> 5%), not on any single pixel (rounds 1-3 flagged at shares of
#                                  0.1-0.6%, which the analyst ruled passes "whatever the inverted flag says")
P2_PIN_PSNR_DB = 28.0            # recon correction: pixel bit-exactness after the VAE decode does not hold - the
#                                  pinned-cell check is latent-level in tests/test_p2.py and a PSNR-style bound here
P2_NOISE_PSNR_DB = 1.0           # reply 44 noise bands: PSNR gates carry +-1-2 dB (the tighter end as the bar)
P2_NOISE_LFS = 0.0005            # reply 44: L_fs gates carry +-0.05 pp
# The genuinely NEW flags (the k1 pattern: named so fan_fit's owns-every-unnamed-flag rule never folds them into
# fan_fit's record and every existing fan / chain / k1 record stays byte-identical; the step_args rebind below
# strips them from the catch-all). p2_tag joins FP_IGNORE instead: like k_it it selects directories, not behaviour.
P2_NEW_FLAGS = ("p2_sigma", "p2_iters", "p2_control", "p2_pin_source", "p2_start", "p2_pin_s", "p2_paths",
                "p2_w", "p2_stride", "p2_gate_cover", "p2_k0_floor", "p2_p_polish", "p2_k0_hold")
FP_IGNORE = FP_IGNORE | {"p2_tag"}


def add_p2_args(parser):
    parser.add_argument("--p2_tag", default="r1",
                        help="G3-P2: the round's subdir <run>/p2/<tag> (arms: P2a / P2b / P2c each in their own "
                             "tag; records args/p2_<step>_<tag>.json, so arms never clobber each other)")
    parser.add_argument("--p2_sigma", type=float, default=0.70,
                        help="G3-P2: VACE --init_sigma of the polish windows (P2a 0.70, P2b 0.62; recorded in the "
                             "requests and checked against the vace stats in p2_eval)")
    parser.add_argument("--p2_iters", type=int, default=2000,
                        help="G3-P2: warm-refit iterations (1500-2500 per the spec)")
    parser.add_argument("--p2_p_polish", type=float, default=0.25,
                        help="G3-P2 (reply 49 fix b): the polish targets' OWN group probability mass; current / "
                             "replay keep it1b's masses renormalised by (1 - this), so it1b's internal ratios "
                             "are preserved and the polish only ADDS draws. 0.25 = a documented choice (the "
                             "analyst set no number); the realised target_draws are read against the expected "
                             "shares (+-20%) in the package")
    parser.add_argument("--p2_k0_hold", type=float, default=0.05,
                        help="reply 50: K0's HOLD group's post-key absolute draw share, taken from replay's "
                             "share (it1b's ~0.4% erodes K0 ~2 dB/500 its; the accidental key slot over-healed "
                             "it). Gate intent: hold at it1b's level +-1.5 dB; below the floor in the CONTROL "
                             "too -> rerun at 0.08. General G3 rule: every earlier key gets ~0.05, normalised")
    parser.add_argument("--p2_control", type=int, default=0, choices=[0, 1],
                        help="G3-P2 P2c control arm: p2_fit with NO new targets (p2_render / vace_p2 skipped, same "
                             "iters / replay) - polish gains separable from just fitting longer")
    parser.add_argument("--p2_pin_source", default="ewarp", choices=["ewarp", "gsi"],
                        help="G3-P2 pin source: ewarp = E-warped K pixels (everything wired); gsi REFUSES LOUDLY "
                             "(interface reservation: the peer's snap_gsi patch lands first)")
    parser.add_argument("--p2_start", default="",
                        help="G3-P2: the state the polish renders from and the refit starts from; '' = the G3 "
                             "run's k1_fit/state.pt (parametrised for the peer's refit_all pipeline)")
    parser.add_argument("--p2_pin_s", type=float, default=0.35,
                        help="G3-P2 pin bar on the K0-union-K1 lobe's s map (recon correction: a NEW bar applied "
                             "to warp-valid K pixels, NOT a reuse of KSource's --ev_hi rule)")
    parser.add_argument("--p2_paths", default=",".join(P2_PATHS),
                        help="G3-P2: comma list of polish paths (subset of orbit,k1hm,bridge, canonical order; "
                             "DONE['vace_p2'] is rebound from it at main() time - the apply_compose_tag pattern)")
    parser.add_argument("--p2_w", type=float, default=0.5,
                        help="G3-P2: photometric fit weight of the generated polish pixels (pinned-cell pixels "
                             "get --w_k, as K pixels always do)")
    parser.add_argument("--p2_stride", type=int, default=4,
                        help="G3-P2: every n-th polish frame becomes a target (frame 0 EXCLUDED: it is the kept "
                             "lead-in frame, see p2_masks - defect fix 2026-11-28)")
    parser.add_argument("--p2_gate_cover", type=float, default=0.90,
                        help="G3-P2 gate-coverage bar (reply 43): share of the V5-selected and V2 high-plume rows "
                             "that must be TRAINABLE under the P2 gate; 0 = check off (escape hatch, logged)")
    parser.add_argument("--p2_k0_floor", type=float, default=0.0,
                        help="G3-P2 K0 PSNR floor (the run metric, e.g. 38.19); 0 = the start state's own K0 PSNR "
                             "(p2_eval measures it); the reply-44 +-1 dB noise band applies either way")


_add_args_pre_p2 = add_args


def add_args(parser):                          # rebind (the V6 pattern): main() and the tests look the name up
    _add_args_pre_p2(parser)
    add_p2_args(parser)


def p2_tag_of(a):
    tag = str(getattr(a, "p2_tag", "r1") or "r1")
    if not all(ch.isalnum() or ch in "_-" for ch in tag):
        raise SystemExit(f"[vse_s3] --p2_tag {tag!r}: letters / digits / _ / - only (it names p2/<tag>/ and "
                         f"args/p2_<step>_<tag>.json)")
    return tag


def p2_paths_of(a):
    """--p2_paths parsed and validated: a non-empty subset of P2_PATHS, returned in canonical order."""
    want = [x.strip() for x in str(getattr(a, "p2_paths", ",".join(P2_PATHS)) or "").split(",") if x.strip()]
    bad = [x for x in want if x not in P2_PATHS]
    if bad or not want:
        raise SystemExit(f"[vse_s3] --p2_paths {getattr(a, 'p2_paths', '')!r}: choose a non-empty subset of "
                         f"{P2_PATHS}")
    return tuple(n for n in P2_PATHS if n in want)


def validate_p2(a):
    """Fail-fast P2 flag validation (loud refusals, run by every p2 step and CPU-tested)."""
    if getattr(a, "p2_pin_source", "ewarp") == "gsi":
        raise SystemExit("[vse_s3] --p2_pin_source gsi: GSI not yet ported; the peer's snap_gsi patch lands first "
                         "(interface reservation only - use ewarp)")
    if not 0.0 < float(a.p2_sigma) <= 1.0:
        raise SystemExit(f"[vse_s3] --p2_sigma {a.p2_sigma}: must be in (0, 1] (1.0 = the V5 full-schedule "
                         f"regression case; note vace_probe installs the SDEdit hook only for init_sigma < 1.0)")
    if not 0.0 <= float(a.p2_pin_s) <= 1.0:
        raise SystemExit(f"[vse_s3] --p2_pin_s {a.p2_pin_s}: s is a confidence in [0, 1]")
    if int(a.p2_stride) < 1:
        raise SystemExit(f"[vse_s3] --p2_stride {a.p2_stride}: must be >= 1")
    p2_tag_of(a)
    p2_paths_of(a)


def p2_active(args):
    """Is this invocation a p2 one? (cmd tokens, the main() k1_cmd pattern: 'p2', 'p2_*' or 'vace_p2', also inside
    check_args: / invalidate:). The stale_scope rebind keys on it, so a p2 job never compares (or deletes) fan /
    chain / k1 records and outputs, and a non-p2 job never touches the p2 ones."""
    toks = [t.strip() for part in str(getattr(args, "cmd", "")).split(":") for t in part.split(",")]
    return any(t == "p2" or t.startswith("p2_") or t == "vace_p2" for t in toks)


def p2_scope(args):
    """The p2 job's stale scope: its own steps only (control: the render has no record to compare)."""
    return ("p2_fit", "p2_eval") if int(getattr(args, "p2_control", 0) or 0) else P2_STEPS


def p2_run(run, a):
    """The round's sub-Run <run>/p2/<tag>/ (requests, vace outputs, targets, fit, metrics all live under it)."""
    return s2.Run(run("p2", p2_tag_of(a)))


def p2_start_path(a, run):
    return getattr(a, "p2_start", "") or run("k1_fit", "state.pt")


def p2_done_map(tag, paths):
    """The p2 nodes' done-files for one tag / path set. DONE strings are static, so apply_p2_tag rebinds them at
    main() time (the apply_compose_tag pattern); the path-set parametrisation rebinds DONE['vace_p2'] the same way
    (recon risk: static DONE vs --p2_paths)."""
    return {"p2_render": [f"p2/{tag}/render.json"],
            "vace_p2": [f"p2/{tag}/vace/{n}/stats.json" for n in paths],
            "p2_fit": [f"p2/{tag}/p2_fit/metrics.json"],
            "p2_eval": [f"p2/{tag}/metrics_p2.json"]}


def apply_p2_tag(args):
    """Called once per invocation (through the apply_chain_arc rebind below, right after apply_compose_tag): point
    the p2 done-files at p2/<tag>/ for this tag / --p2_paths, and give the P2c control arm its DEPS (p2_fit runs
    without p2_render / vace_p2; it checks its own inputs at runtime, the k1_compose pattern)."""
    tag, paths = p2_tag_of(args), p2_paths_of(args)
    DONE.update(p2_done_map(tag, paths))
    DEPS["p2_fit"] = [] if int(getattr(args, "p2_control", 0) or 0) else ["vace_p2"]


_apply_chain_arc_pre_p2 = apply_chain_arc


def apply_chain_arc(args):                     # rebind: main() calls this name at call time; P2 rides along so the
    cfg = _apply_chain_arc_pre_p2(args)        # tag-dependent DONE paths are bound without editing main(); the V6
    apply_p2_tag(args)                         # cfg return value is passed through untouched (tests read it)
    return cfg


# ---- registry (appended entries; the fan / chain / k1 / V6 lines above are untouched). DEPS edges stay INSIDE the
# p2 set: dependents() only walks DEPS, so no old node gains a dependent (the k1_compose precedent for the edge
# INTO the k1 chain: p2_render has DEPS [] and checks its inputs at runtime).
STEPS = STEPS + P2_STEPS
STAGES["p2"] = list(P2_STEPS)
DONE.update(p2_done_map("r1", P2_PATHS))
DEPS.update({"p2_render": [], "vace_p2": ["p2_render"], "p2_fit": ["vace_p2"], "p2_eval": ["p2_fit"]})
NODE_ORDER.extend(["p2_render", "vace_p2", "p2_fit", "p2_eval"])

P2_FP_OWN = {
    "p2_render": s2.FP_PREP | set(K1_WARP_SHARED) |
    {"s2_run", "cov_depth", "chain_max_sources", "z_tol_rel", "ev_trust_new_key_deg", "g_dilate", "hole",
     "p2_sigma", "p2_pin_s", "p2_paths", "p2_start", "p2_pin_source"},
    "p2_fit": s2.FP_ARC_FIT | set(K1_FV_FLAGS) | set(X1_SUBFLAGS) | set(WARP_FLAGS) | set(UNC_FLAGS) |
    set(K1_DEPTH_SHARED) |
    {"s2_run", "chain_p_cur", "chain_p_replay", "replay_k_drop", "extent_veto_sigma", "ledger",
     "p2_iters", "p2_w", "p2_control", "p2_start", "p2_stride", "p2_paths", "p2_gate_cover", "p2_p_polish",
     "p2_k0_hold"},
    "p2_eval": s2.FP_EVAL | set(K1_DEPTH_SHARED) |
    {"pass_replay_drop", "pass_lfs", "pass_probe_alpha", "lfs_prior_cams", "pass_lfs_teacher", "x1_seen_tol",
     "warp_eval", "s2_run", "p2_start", "p2_k0_floor", "p2_control", "p2_paths", "p2_stride", "p2_sigma"},
}

_step_args_pre_p2 = step_args


def step_args(args, c):                        # rebind: p2 steps keep their own records; the new --p2_* flags are
    # stripped from fan_fit's owns-every-unnamed-flag catch-all (and from refit_all_fit's copy of it), so a record
    # written by the new code is byte-identical to one written before this block (defaults-off byte-identity).
    # The K1 identifiers (k_new / g2_run / start_state / k_new_ref) and the lobe flags the pin reads are recorded
    # under p2-NAMED composite keys: test_g3's standing invariant says K1_NEW_FLAGS / LOBE_FLAGS appear in NO step
    # record outside the k1 steps, and a changed value still differs the record (stale_step compares values).
    if c in P2_STEPS:
        allv = {k: s2._jsonable(v) for k, v in vars(args).items() if k not in FP_IGNORE and not k.startswith("_")}
        own = set(P2_FP_OWN[c])
        if not float(getattr(args, "ev_trust_new_key_deg", 0.0) or 0.0) > 0:
            own.discard("ev_trust_new_key_deg")   # the KSRC sub-flag rule: off = not recorded (byte-identical)
        if c == "p2_fit":
            if not (args.extent_veto_sigma > 0):
                own -= set(X1_SUBFLAGS)
            if not getattr(args, "warp_targets", ""):
                own -= set(WARP_FLAGS) | set(UNC_FLAGS)
            elif not getattr(args, "warp_uncovered", ""):
                own -= set(UNC_SUBFLAGS)
        if c == "p2_eval" and not (getattr(args, "warp_eval", 0) or getattr(args, "warp_targets", "")):
            own.discard("warp_eval")           # the fan_eval rule: off = not recorded (byte-identical)
        rec = {k: allv.get(k) for k in sorted(own)}
        if "warp_eval" in rec:
            rec["warp_eval"] = 1
        rec["p2_k1_ctx"] = {k: s2._jsonable(getattr(args, k, "")) for k in ("k_new", "k_new_ref", "g2_run",
                                                                            "start_state")}
        if c == "p2_render":                   # the pin reads the K0-union-K1 lobe (the cache also self-guards)
            rec["p2_lobe"] = {k: s2._jsonable(getattr(args, k)) for k in LOBE_FLAGS}
        return rec
    rec = _step_args_pre_p2(args, c)
    if c in ("fan_fit", "refit_all_fit"):
        for k in P2_NEW_FLAGS:
            rec.pop(k, None)
    return rec


_record_name_pre_p2 = record_name


def record_name(args, c):                      # rebind: per-tag p2 records (the k1_compose tag rationale: an arm's
    if c in P2_STEPS:                          # record must never make another arm's finished outputs stale)
        return f"{c}_{p2_tag_of(args)}"
    return _record_name_pre_p2(args, c)


_g2_fv_mode_pre_p2 = g2_fv_mode


def g2_fv_mode(a, stage="fan"):                # rebind (recon correction 12): main()'s k1_cmd detection does not
    # match p2_* step names, so it validates the FV flags with stage 'fan' - which would refuse the p2 job's
    # --g2_fv 1 over --fan_start key. A p2 invocation resolves its start state exactly as k1 does (--start_state /
    # --g2_run; --p2_start rides on top inside the steps), so it takes the k1 validation path.
    if stage == "fan" and p2_active(a):
        stage = "k1"
    return _g2_fv_mode_pre_p2(a, stage)


_stale_scope_pre_p2 = stale_scope


def stale_scope(args, cmds):                   # rebind: p2 jobs compare (and may invalidate) ONLY the p2 steps;
    # every other job's scope loses them (STEPS now carries them, and the default scope is "all of STEPS") - the
    # k1_compose stale_step guard pattern, done at scope level because this block never edits stale_step
    if set(cmds) & set(P2_NODES) or p2_active(args):
        return p2_scope(args)
    return tuple(c for c in _stale_scope_pre_p2(args, cmds) if c not in P2_STEPS)


# ---------------------------------------------------------------- pure helpers (CPU-tested in tests/test_p2.py)
def p2_weights(cls, w_gen, w_k):
    """Photometric-only fit weights of one polish frame (reply 39): pinned (K) pixels at w_k - the weight K pixels
    always carry - and everything else (the generated content) at --p2_w. No U, no D_hat term: the polish targets
    never carry depth supervision (D_mask is None by construction, so L_d is off on them)."""
    K = cls == vm.K_CLS
    return torch.where(K, torch.full(cls.shape, float(w_k), dtype=torch.float32, device=cls.device),
                       torch.full(cls.shape, float(w_gen), dtype=torch.float32, device=cls.device))


def p2_masks(cls_seq, g_dilate):
    """The P2 VACE masks + the reply-31 fail-fast in its FRAME-0 LEAD-IN form (defect fix 2026-11-28). The pixels
    job (vace_probe.run_arm --mask_mode group) rebuilds its used mask through vace_hooks.generate_masks_group with
    frame0_keep=True HARDWIRED (read-only peer code), so frame 0 of EVERY window - composite key or not - comes
    back all-keep there. A P2 window has no composite key frame (no render_arc frame-0 carve-out precondition), so
    frame 0 is declared a kept LEAD-IN frame instead: the request mask keeps it too (vm.generate_masks' own
    frame0_keep=True default - bit-for-bit what the pixels job rebuilds on that frame), VACE reproduces its guide
    there (fit-render fill on the unpinned cells), and p2_target_frames / p2_accepted EXCLUDE it, so nothing ever
    trains on that fill (the 'never pin/train on fit-render pixels' rule, reply 39). Frames 1+ keep the strict
    reply-31 invariant: generate EXACTLY everywhere but the pin set (cls == K). RuntimeError otherwise."""
    Km = cls_seq == vm.K_CLS
    M = vm.generate_masks(cls_seq, g_dilate) & ~Km
    if bool(M[0].any()):                       # generate_masks' frame0_keep already zeroes it; belt-and-braces
        raise RuntimeError(f"[vse_s3] p2 masks: frame 0 must be the all-keep lead-in frame, {int(M[0].sum())} px "
                           f"marked generate")
    cover = M | Km
    cover[0] = True                            # the lead-in carve-out: the ONLY frame allowed off the invariant
    if bool((M & Km).any()) or not bool(cover.all()):
        raise RuntimeError(f"[vse_s3] p2 masks: frames 1+ are not exactly ~K (overlap {int((M & Km).sum())} px, "
                           f"uncovered {int((~(M | Km))[1:].sum())} px) - reply 31 mirror, lead-in form")
    return M


def p2_target_frames(n, stride):
    """The polish target frame indices of one n-frame path: every --p2_stride-th frame EXCEPT frame 0 (the kept
    lead-in frame, p2_masks - defect fix 2026-11-28: VACE keeps ALL of frame 0, so its unpinned cells are the
    guide's fit-render fill and must never be trained on at --p2_w; the poses lost with it are covered elsewhere -
    bridge frame 0 = K0 and k1hm frame 0 = the K1 arc start are replay poses, the orbit merely starts its polish
    coverage one stride later)."""
    return list(range(int(stride), int(n), int(stride)))


def p2_accepted(n):
    """The request's accepted list: every frame but the kept lead-in frame 0 (metrics-side twin of
    p2_target_frames; run_arm reads it for the ring colour stats only)."""
    return list(range(1, int(n)))


def p2_bridge_w2cs(w2c_k0, pivot_depth, up, w2c_k1, frames=41):
    """The K0 -> K1 bridge path (reply 38), built with the arcs' own mcp.arc_frames machinery about THE SHARED
    PIVOT = the point at pivot_depth on K0's centre ray (recon correction: K0's and K1's pivots are generally
    DIFFERENT world points; K0's is chosen and documented here - they coincide only when both cameras look at the
    same point, as the K1 arcs built about K1's own pivot do not guarantee). az / el / radius_scale are derived
    from K1's centre about that pivot, and BOTH endpoints are exact: frame 0 = w2c_k0 via exact_key, frame -1 =
    w2c_k1 forced explicitly (mcp.arc_frames' exact_key covers frame 0 only). The arc invariant (pivot on every
    frame's centre ray) holds for the generated frames; whether it holds at the forced K1 endpoint is MEASURED
    (pivot_on_ray) and reported, never assumed. -> (list of 4x4 w2c, pivot (3,), info)."""
    w2c_k0 = np.asarray(w2c_k0, dtype=np.float64)
    w2c_k1 = np.asarray(w2c_k1, dtype=np.float64)
    R0 = w2c_k0[:3, :3].T
    C0 = -R0 @ w2c_k0[:3, 3]
    R1 = w2c_k1[:3, :3].T
    C1 = -R1 @ w2c_k1[:3, 3]
    u = np.asarray(up, dtype=np.float64)
    u = u / np.linalg.norm(u)
    pivot = C0 + float(pivot_depth) * R0[:, 2]
    v0, v1 = C0 - pivot, C1 - pivot
    h0, h1 = v0 - np.dot(v0, u) * u, v1 - np.dot(v1, u) * u
    if min(np.linalg.norm(h0), np.linalg.norm(h1)) < 1e-9 * max(np.linalg.norm(v0), 1e-12):
        raise SystemExit("[vse_s3] p2 bridge: an endpoint looks along the up axis, the azimuth is undefined")
    az = math.degrees(math.atan2(float(np.dot(np.cross(h0, h1), u)), float(np.dot(h0, h1))))
    el0 = math.degrees(math.asin(float(np.clip(np.dot(v0, u) / max(np.linalg.norm(v0), 1e-12), -1.0, 1.0))))
    el1 = math.degrees(math.asin(float(np.clip(np.dot(v1, u) / max(np.linalg.norm(v1), 1e-12), -1.0, 1.0))))
    rs = float(np.linalg.norm(v1) / max(np.linalg.norm(v0), 1e-12))
    out, piv, _ = mcp.arc_frames(w2c_k0, float(pivot_depth), u, az, el1 - el0, rs, int(frames), exact_key=True)
    R_end = out[-1][:3, :3].T
    C_end = -R_end @ out[-1][:3, 3]
    end_err = float(np.linalg.norm(C_end - C1))
    out[-1] = w2c_k1.copy()                    # the far endpoint exact (exact_key covers frame 0 only)
    z_k1, off_k1 = pivot_on_ray(w2c_k1, pivot)
    info = {"az_deg": az, "el_deg": el1 - el0, "radius_scale": rs, "end_centre_err": end_err,
            "pivot": [float(x) for x in pivot], "pivot_on_k1_ray_depth": z_k1, "pivot_off_axis_k1": off_k1,
            "shared_pivot": "K0's (pivot_depth on K0's centre ray; recon correction - documented choice)"}
    return out, piv, info


# ---------------------------------------------------------------- p2 path cameras (deterministic, render-free)
def p2_orbit_cams(ctx, a):
    """The orbit window's cameras: --key_path poses P2_ORBIT_LO..P2_ORBIT_HI rebuilt EXACTLY as k1_orbit_video /
    vse_consolidate.orbit_cams_and_teachers build them (make_camera on path.json w2c), under p2 names / uids. The
    path length is checked loudly (recon risk 1: the 161-frame assumption was unverified)."""
    p = json.load(open(a.key_path))
    n = len(p["frames"])
    if n <= P2_ORBIT_HI:
        raise SystemExit(f"[vse_s3] p2 orbit: {a.key_path} has {n} frames, the window needs "
                         f"{P2_ORBIT_LO}..{P2_ORBIT_HI} - shorten the window or regenerate the path")
    cams = []
    for i, k in enumerate(range(P2_ORBIT_LO, P2_ORBIT_HI + 1)):
        f = p["frames"][k]
        cams.append(vg.make_camera(np.asarray(f["w2c"]), p["fovx"], p["fovy"], int(p["width"]), int(p["height"]),
                                   f"p2_orbit/{k:03d}", P2_UID["orbit"] + i))
    return cams


def p2_k1hm_cams(ctx, run):
    """The K1H- arc's 81 poses from its stored cams.json (the identical construction to arc_frame_cams), under p2
    names / uids so the polish targets never share camera objects (or names) with the k1 replay targets."""
    pth = run("arcs", "K1H-", "cams.json")
    if not os.path.exists(pth):
        raise SystemExit(f"[vse_s3] p2 k1hm: {pth} missing (finish the G3 k1_render first)")
    cj = json.load(open(pth))
    return [vg.make_camera(np.asarray(f["w2c"], dtype=np.float64), cj["fovx"], cj["fovy"], int(cj["width"]),
                           int(cj["height"]), f"p2_k1hm/{i:02d}", P2_UID["k1hm"] + i)
            for i, f in enumerate(cj["frames"])]


def p2_bridge_cams(ctx, cam_k1):
    """The bridge path's cameras at the key fov / size (K1's own size may differ; the k1_render frame-0 note)."""
    fovx, fovy, W, H = ctx.key_fov
    w2c_k1 = np.asarray(s2.vg_w2c(cam_k1), dtype=np.float64)
    w2cs, pivot, info = p2_bridge_w2cs(ctx.w2c_key, ctx.pivot_depth, ctx.up, w2c_k1, P2_FRAMES["bridge"])
    cams = [vg.make_camera(w2c, fovx, fovy, W, H, f"p2_bridge/{k:02d}", P2_UID["bridge"] + k)
            for k, w2c in enumerate(w2cs)]
    return cams, info


def p2_path_cams(ctx, run, a, name, cam_k1):
    """-> (cams, info) of one polish path; deterministic and render-free, so the P2c control arm can build the
    gate's E cameras without p2_render outputs."""
    if name == "orbit":
        return p2_orbit_cams(ctx, a), {}
    if name == "k1hm":
        return p2_k1hm_cams(ctx, run), {}
    if name == "bridge":
        return p2_bridge_cams(ctx, cam_k1)
    raise SystemExit(f"[vse_s3] p2 path {name!r}: choose from {P2_PATHS}")


# ---------------------------------------------------------------- pin rule + render
class P2KSource:
    """The P2 pin rule as a render-loop class hook (replies 38/43): a frame's K class = its warp-valid K pixels
    (the standard warp classification, with the --ev_trust_new_key_deg promotion when it is on - the same rule the
    K1 arcs use) whose directional confidence s under the K0-union-K1 lobe is >= --p2_pin_s; everything else is G.
    Because pin cells come from cls == K (--pin_cells group, --mask_mode group: recon correction - run_arm rebuilds
    masks and pins from the cls/ maps, the stored mask PNGs are advisory), cls K IS the pin set, and K being a
    subset of warp-valid pixels enforces the 'never pin fit-render pixels' rule by construction. The s >= bar is a
    NEW --p2 predicate on the lobe's s map (recon correction: NOT a reuse of KSource's --ev_hi / e / alpha / r
    rule). render: a render_geom stand-in for the CPU tests."""

    def __init__(self, args, lobe, g, pipe, render=None):
        self.args, self.lobe, self.g, self.pipe, self.render = args, lobe, g, pipe, render

    def maps(self, cam):
        from beags import edit_lobe as el
        return el.render_maps(cam, self.g, self.pipe, self.lobe, render=self.render)

    def classes(self, cam, valid, alpha, D=None, src=None, centres=None, mode=None, new_key_idx=None):
        a = self.args
        m = self.maps(cam)
        valid_ = vg._sq(valid).bool()
        d_ = valid_.device
        cls_w = vm.warp_classes(valid_, vg._sq(alpha).float().to(d_), a.ring_px, a.hole_px, a.k_alpha)
        K_warp = (cls_w == vm.K_CLS) & valid_          # ring-closed K clipped to warp-valid (never render fill)
        deg = float(getattr(a, "ev_trust_new_key_deg", 0.0) or 0.0)
        trust_px = 0
        if new_key_idx is not None and int(new_key_idx) >= 0 and deg > 0 and D is not None and src is not None:
            D_ = vg._sq(D).float()
            ang = source_angle_map(vg.View.from_camera(cam).to(D_.device), D_, src.to(D_.device), centres)
            t = valid_.to(D_.device) & (src.to(D_.device) == int(new_key_idx)) & (ang <= deg)
            trust_px = int((t & ~K_warp.to(D_.device)).sum())
            K_warp = K_warp | t.to(d_)
        s = vg._sq(m["s"]).float().to(d_)
        K_pin = K_warp & (s >= float(a.p2_pin_s))
        cls = torch.full(valid_.shape, vm.G_CLS, dtype=torch.int8, device=d_)
        cls[K_pin] = vm.K_CLS
        led = {"mode": "p2_pin", "warp_valid_px": int(valid_.sum()), "warp_k_px": int(K_warp.sum()),
               "trust_promoted_px": trust_px, "pin_bar_s": float(a.p2_pin_s), "k_px": int(K_pin.sum()),
               "demoted_low_s_px": int((K_warp & ~K_pin).sum())}
        return cls, K_pin, led, m


def p2_lobe(ctx, run, prun, a, g, sp, g2run, I_key, kd, valid_key, cam_k1, I_k1, kd1):
    """The K0-union-K1 lobe on the P2 start state (recon correction 7: <run>/k1/lobe.pt is the START state over E0
    only - P2 needs a FRESH build whose target list includes K1 + the K1-arc targets, cached under p2/<tag>/).
    k1_lobe self-guards by state sha + build flags, so passing prun stores the cache at p2/<tag>/k1/lobe.pt."""
    tg = k1_lobe_targets(ctx, g2run, I_key, kd, valid_key)
    tg = tg + [k1_key_target(ctx, cam_k1, I_k1, kd1)]
    for name in k1_arcs(a):
        tg += load_targets(ctx, run, name)
    return k1_lobe(ctx, prun, g, sp, tg)


@torch.no_grad()
def p2_render_path(ctx, run, prun, name, cams, g_fit, sources, ksrc, new_key_idx, S):
    """One polish path: per frame the guide = the FIT render with E-warped pixels composited on warp-valid pixels
    (exactly render_arc's k_colour='warp' base with g = the fitted state, reply 38), classes from P2KSource (cls K
    = the pin set), masks from p2_masks: exactly ~K on frames 1+, frame 0 = the kept LEAD-IN frame (defect fix
    2026-11-28: the pixels job hardwires frame0_keep=True, see p2_masks; frame 0 is excluded from targets and
    accepted, so render_arc's frame-0 composite carve-out is replaced by the lead-in one, not copied without its
    precondition). DEPTH RULE (reply 39): the warp target depth is E's OWN depths only - d0_target (D0 + the edit
    keys' depths) under --cov_depth d0, the fit render's depth otherwise - NEVER MoGe of generated pixels (the
    peer's V6 trap; p2 runs no MoGe at all). There is NO all-K key frame, and p2 writes its OWN stats (recon
    correction 9: arc_stats_and_gate indexes frame arc_keep-1 and would IndexError on a 41/61 window)."""
    a, d = ctx.args, dev()
    subs = ("rgb_render", "rgb_warp", "wvalid", "cls", "mask", "rgb_anchor", "D0", "src")
    for sub in subs:
        prun.mk("arcs", name, sub)
    d0 = a.cov_depth == "d0"
    names = [s_["name"] for s_ in sources]
    centres = [s_["centre"] for s_ in sources]
    cls_seq, per = [], []
    for k, cam in enumerate(cams):
        _, D0, A0 = s2.render_np(cam, ctx.g0, ctx.pipe)
        r1, D1, A1 = s2.render_np(cam, g_fit, ctx.pipe)
        Dt, At, used = d0_target(ctx, cam, D0, A0, sources, S) if d0 else (D1, A1, None)
        view = vg.View.from_camera(cam).to(d)
        order = source_order(names, centres, view.centre.cpu().numpy(), ctx.key.image_name)
        if a.chain_max_sources > 0:
            order = order[:1 + a.chain_max_sources]
        rgb_w, valid, src, winfo = vm.warp_multi(sources, Dt, At, view, order=order, z_tol_rel=a.z_tol_rel,
                                                 tol_rel=a.warp_tol, edge_rel=a.warp_edge_rel,
                                                 stretch_px=a.warp_stretch_px, seen_colour=False)
        winfo.pop("seen_map", None)
        cls, K_pin, led, _ = ksrc.classes(cam, valid, At, D=Dt, src=src, centres=centres, new_key_idx=new_key_idx)
        guide = torch.where(valid[None], rgb_w, r1)
        s2.save_png(prun("arcs", name, "rgb_render", f"{k:05d}.png"), r1)
        s2.save_png(prun("arcs", name, "rgb_warp", f"{k:05d}.png"), rgb_w)
        s2.save_png(prun("arcs", name, "rgb_anchor", f"{k:05d}.png"), guide)
        s2.save_mask(prun("arcs", name, "wvalid", f"{k:05d}.png"), valid)
        Image.fromarray((src.clamp(-1, 254) + 1).to(torch.uint8).cpu().numpy()).save(
            prun("arcs", name, "src", f"{k:05d}.png"))
        np.save(prun("arcs", name, "D0", f"{k:05d}.npy"), D0.half().cpu().numpy())
        s2.save_cls(prun("arcs", name, "cls", f"{k:05d}.png"), cls)
        cls_seq.append(cls)
        per.append({"frame": k, **vm.class_shares(cls), "warp": winfo, "p2_pin": led,
                    "pin_share": float((cls == vm.K_CLS).float().mean())})
        if d0:
            per[-1]["cov_depth_edit_share"] = float(used.float().mean())
    cls_seq = torch.stack(cls_seq)
    # DEFECT FIX (2026-11-28; replies 31/39): the old check here demanded ~K on frame 0 too and died on every P2
    # window (vm.generate_masks AND the pixels job's rebuilt mask both hardwire frame0_keep=True). Frame 0 is now
    # the kept lead-in frame - see p2_masks for the full rule and tests/test_p2.py for the CPU reproduction.
    M = p2_masks(cls_seq, a.g_dilate)
    cls_seq, M = cls_seq.cpu(), M.cpu()
    for k in range(len(cams)):
        s2.save_mask(prun("arcs", name, "mask", f"{k:05d}.png"), M[k])
        per[k]["generate_share"] = float(M[k].float().mean())
    W_, H_ = int(cams[0].image_width), int(cams[0].image_height)
    s2.dump(prun("arcs", name, "cams.json"),
            {"fovx": float(cams[0].FoVx), "fovy": float(cams[0].FoVy), "width": W_, "height": H_,
             "frames": [{"w2c": np.asarray(s2.vg_w2c(c)).tolist(), "name": c.image_name} for c in cams]})
    stats = {"path": name, "frames": len(cams), "per_frame": per, "p2_sigma": float(a.p2_sigma),
             "frame0_lead_in": True,           # kept by VACE, excluded from targets/accepted (p2_masks, defect fix)
             "pin_bar_s": float(a.p2_pin_s), "pin_source": a.p2_pin_source,
             "pin_share_mean": float(np.mean([p["pin_share"] for p in per])),
             "generate_share_mean": float(np.mean([p["generate_share"] for p in per])),
             "latent_sample_frames": vm.latent_sample_frames(len(cams)), **target_flags(a)}
    s2.dump(prun("arcs", name, "stats.json"), stats)
    pick = np.linspace(0, len(cams) - 1, 5).round().astype(int).tolist()
    rows = []
    for k in pick:
        t = s2.load_npy(prun("arcs", name, "D0", f"{k:05d}.npy"))
        lo, hi = s2.depth_range(t)
        rows.append((f"frame {k}: pin {100 * per[k]['pin_share']:.0f}% gen {100 * per[k]['generate_share']:.0f}%",
                     [Image.open(prun("arcs", name, "rgb_render", f"{k:05d}.png")).convert("RGB"),
                      Image.open(prun("arcs", name, "rgb_warp", f"{k:05d}.png")).convert("RGB"),
                      s2.gray_tile(s2.load_mask(prun("arcs", name, "wvalid", f"{k:05d}.png")).float()),
                      s2.cls_tile(s2.load_cls(prun("arcs", name, "cls", f"{k:05d}.png"))),
                      Image.open(prun("arcs", name, "mask", f"{k:05d}.png")).convert("RGB"),
                      Image.open(prun("arcs", name, "rgb_anchor", f"{k:05d}.png")).convert("RGB"),
                      s2.dtile(t, lo, hi)]))
    s1.save_grid(prun("arcs", name, "grid_masks.jpg"), rows,
                 ["fit render (P2 start state)", "warped E sources (black = invalid)",
                  "warp validity (white)", "pin set / classes (green K = pinned, red G = generate)",
                  "VACE generate mask (frames 1+: exactly ~pin; frame 0: all-keep lead-in)",
                  "VACE guide (warp on valid, fit render elsewhere)",
                  "D0 (depth hole source)"], a.grid_width,
                 header=f"G3-P2 path {name} (sigma {a.p2_sigma}, pin s >= {a.p2_pin_s}): mean pin share "
                        f"{100 * stats['pin_share_mean']:.1f}%, mean generate share "
                        f"{100 * stats['generate_share_mean']:.1f}%")
    return stats


@torch.no_grad()
def step_p2_render(ctx, run):
    """P2 step 1: for each polish path render the START-state guides, the pin classes and the masks, and write the
    VACE requests under p2/<tag>/arcs/<path>/ mirroring the arc request layout so the pixels job consumes them
    unchanged. Reference image = K0's edited key (keyframe_aligned.png - recon correction 14: the k1 arcs' own
    requests use run/k1/keyframe.png; p2 passes the KREF explicitly). The pin set and masks are expressed in the
    per-frame CLS maps next to rgb_dir (recon correction 3: --mask_mode group rebuilds masks from cls/ and
    --pin_cells group pins from cls == K; the G-dilation marking pinned-cell tokens 'generate' in the mask channel
    is reported by run_arm as pin_channel_conflict, not an error)."""
    a, d = ctx.args, dev()
    t0 = time.time()
    validate_p2(a)
    if int(a.p2_control):
        raise SystemExit("[vse_s3] p2_render never runs in the P2c control arm (--p2_control 1: p2_fit refits on "
                         "the replay targets alone)")
    cam_k1, g2run, sp = check_k1_keep_inputs(ctx, run)
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, ctx.s2run)
    kd1 = k1_depth(ctx, run, cam_k1, sigma)
    S1 = k1_support(ctx, S, kd1, cam_k1)
    ctx.teacher.set_support(S1)
    p2sp = p2_start_path(a, run)
    if not os.path.exists(p2sp):
        raise SystemExit(f"[vse_s3] p2_render: start state {p2sp} missing (--p2_start, default the G3 run's "
                         f"k1_fit/state.pt)")
    prun = p2_run(run, a)
    g_fit, _, _ = s2.load_state(ctx, p2sp)
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    I_k1 = s2.load_img(run("k1", "keyframe.png"), (W1, H1))
    # warp sources = E0 + the K1 composite key source, K1 LAST (its index is passed explicitly for the
    # --ev_trust_new_key_deg rule, exactly as step_k1_render does)
    sources = k1_sources(ctx, g2run, g_fit, I_key, kd, S1) + [key_source(ctx, I_k1, kd1, g_fit, cam=cam_k1)]
    lobe = p2_lobe(ctx, run, prun, a, g_fit, p2sp, g2run, I_key, kd, valid_key, cam_k1, I_k1, kd1)
    ksrc = P2KSource(a, lobe, g_fit, ctx.pipe)
    kref = os.path.realpath(a.k_new_ref or ctx.s2run("key", "keyframe_aligned.png"))
    out = {}
    for name in p2_paths_of(a):
        cams, pinfo = p2_path_cams(ctx, run, a, name, cam_k1)
        st = p2_render_path(ctx, run, prun, name, cams, g_fit, sources, ksrc, len(sources) - 1, S1)
        W_, H_ = int(cams[0].image_width), int(cams[0].image_height)
        vm.write_request(prun("arcs", name, "vace_request.json"), "vace", vm.vace_request(
            len(cams), len(cams), W_, H_, prun("arcs", name, "rgb_anchor"), prun("arcs", name, "mask"),
            prun("arcs", name, "D0"), kref, a.hole, prun("vace", name), p2_accepted(len(cams))))
        out[name] = {"frames": st["frames"], "pin_share_mean": st["pin_share_mean"],
                     "generate_share_mean": st["generate_share_mean"], **({"bridge": pinfo} if pinfo else {})}
    s2.dump(prun("render.json"), {"step": "G3-P2 render", "paths": out, "p2_sigma": float(a.p2_sigma),
                                  "pin_bar_s": float(a.p2_pin_s), "pin_source": a.p2_pin_source,
                                  "start_state": os.path.abspath(p2sp), "keyframe_reference": kref,
                                  "seconds": time.time() - t0})
    return out


# ---------------------------------------------------------------- p2 targets (photometric-only; reply 39)
def p2_rebuilt_cams(prun, name):
    """The polish path's cameras rebuilt deterministically from its stored cams.json (as arc_frame_cams does for
    the K1 arcs, so resumed steps see identical cameras)."""
    cj = json.load(open(prun("arcs", name, "cams.json")))
    return [vg.make_camera(np.asarray(f["w2c"], dtype=np.float64), cj["fovx"], cj["fovy"], int(cj["width"]),
                           int(cj["height"]), f["name"], P2_UID[name] + i) for i, f in enumerate(cj["frames"])]


@torch.no_grad()
def p2_build_targets(ctx, prun, a, name):
    """The polish frames of one path as PHOTOMETRIC-ONLY targets (reply 39): every --p2_stride-th frame EXCEPT
    frame 0 (the kept lead-in frame - VACE reproduces its guide, fit-render fill included, so training on it at
    --p2_w would launder render fill into supervision; p2_target_frames, defect fix 2026-11-28), target =
    the VACE output pasted back onto the guide (the same clamped ring match as build_arc_targets), W = --p2_w on
    the generated pixels and --w_k on the pinned (K) pixels, and D_hat / D_mask / U = None BY CONSTRUCTION, so no
    L_d ever reaches generated pixels (the gen_weight_map / Dm machinery of build_arc_targets is bypassed, not
    flagged off: p2 runs no MoGe at all). Saved under p2/<tag>/targets/<path>/ (save_targets' layout)."""
    d = dev()
    cams = p2_rebuilt_cams(prun, name)
    W_, H_ = int(cams[0].image_width), int(cams[0].image_height)
    targets, per = [], []
    for k in p2_target_frames(len(cams), a.p2_stride):
        cam = cams[k]
        vace = s2.load_img(os.path.join(prun("vace", name, "frames"), f"{k:05d}.png"), (W_, H_)).to(d)
        guide = s2.load_img(prun("arcs", name, "rgb_anchor", f"{k:05d}.png"), (W_, H_)).to(d)
        cls = s2.load_cls(prun("arcs", name, "cls", f"{k:05d}.png")).to(d)
        M = s2.load_mask(prun("arcs", name, "mask", f"{k:05d}.png")).to(d)
        K = cls == vm.K_CLS
        target, pinfo = vm.paste_back(vace, guide, M, a.ring_px, a.feather_px, blend=M & ~K)
        Wm = p2_weights(cls, a.p2_w, a.w_k)
        targets.append(make_target(cam, target, Wm, None, None, None, K, name))
        per.append({"frame": k, "pin_share": float(K.float().mean()), "paste": pinfo, "L_d_px": 0})
    save_targets(prun, name, targets)
    return targets, per


def p2_stored_targets(ctx, prun, name, group="current"):
    """The STORED (8-bit) polish targets of one path, so fit, replay reference and eval agree (the load_targets
    rule); cameras rebuilt from the path's cams.json, with fresh teacher entries (D0 = the original model) exactly
    as add_arc gives every arc target one."""
    cams = {c.image_name: c for c in p2_rebuilt_cams(prun, name)}
    root = prun("targets", name)
    idx = json.load(open(os.path.join(root, "index.json")))
    out = []
    fresh = []
    for it in idx["targets"]:
        k = it["frame"]
        cam = cams[it["name"]]
        if cam.image_name not in ctx.teacher.entries:
            ctx.teacher.add(cam, ctx.g0, ctx.pipe, "arc")
            fresh.append(cam.image_name)
        rgb = s2.load_img(os.path.join(root, "rgb", f"{k:05d}.png"))
        t = make_target(cam, rgb, s2.load_npy(os.path.join(root, "w", f"{k:05d}.npy")), None, None, None,
                        s2.load_mask(os.path.join(root, "K", f"{k:05d}.png")), name)
        t["group"] = group
        out.append(t)
    return out, fresh


# ---------------------------------------------------------------- gate coverage (reply 43; recon corrections 1-2)
def p2_gate_coverage(ctx, run, prun, a, g_start, cam_k1, g2run, sp_k1_start, p2sp, I_key, kd, valid_key, kd1,
                     I_k1, S1=None):
    """FAIL FAST right after apply_g2_fv, the only place the P2 gate exists (recon correction 2: no FV gate exists
    before p2_fit): >= --p2_gate_cover of the V5-selected rows AND of the V2 high-plume rows must be TRAINABLE
    under the P2 gate. vtest.json persists COUNTS only (row_sets, recon correction 1), so the memberships are
    RECOMPUTED here, mirroring vse_consolidate READ-ONLY (its helper functions are called, its main() path never
    imported - recon risk note): vtest_match + vtest_drift + the lobe mass pass over the K1-side cameras ->
    vtest_v2_mask; the plume masks of the start state at the plume orbit frames + the edit-mass pass ->
    vtest_v5_mask. The warp-target edit-mass columns are OMITTED LOUDLY (vse_consolidate's own sanctioned fallback
    when the mirror is unverifiable), which biases v5 towards MORE selected rows - conservative for a coverage
    bar. Sizes are cross-checked against vtest.json's row_sets when a consolidate run exists (counts only)."""
    import glob as _glob
    import vse_consolidate as vc
    from beags import edit_lobe as el
    cover = float(a.p2_gate_cover)
    if cover <= 0:
        log("P2 gate coverage: --p2_gate_cover 0, check OFF (escape hatch; reply 43 asks for 0.90)")
        return {"checked": False}
    t0 = time.time()
    fv = torch.load(prun("p2_fit", "g2_fv.pt"), map_location="cpu", weights_only=False)
    gate = fv.get("gate")
    if gate is None:
        raise SystemExit("[vse_s3] P2 GATE COVERAGE: the p2 fit ran without an FV gate (--fv_gate_tau 0); the "
                         "coverage assertion is undefined - pass the FV-best bundle")
    st_m = torch.load(p2sp, map_location="cpu", weights_only=False)        # the P2 start (default: k1_fit state)
    st_s = torch.load(sp_k1_start, map_location="cpu", weights_only=False)  # the k1 fit's own start state
    match = vc.vtest_match(st_m, st_s)
    voxel = a.s_voxel_cm / 100.0 * a.units_per_m
    drift = vc.vtest_drift(st_m["tensors"], st_s["tensors"], match["idx"], voxel)
    if "vse_fv_train" not in st_m.get("extras", {}):
        raise SystemExit("[vse_s3] P2 GATE COVERAGE: the start state carries no vse_fv_train extra (not an FV-gate "
                         "fit?) - the gate-trainable set would be a guess - refusing")
    fv_train = st_m["extras"]["vse_fv_train"].reshape(-1).bool()
    trainable_orig = match["orig"] & fv_train
    # lobe mass pass over the K1-side cameras ON the start state (mirrors vse_consolidate cmd_vtest's fresh pass)
    kt1 = k1_key_target(ctx, cam_k1, I_k1, kd1)
    tg_k1 = [kt1]
    for name in k1_arcs(a):
        tg_k1 += load_targets(ctx, run, name)
    entries = [{"cam": t["cam"], "mask": el.edit_mask(t), "target": None,
                "name": t.get("name", t["cam"].image_name)} for t in tg_k1]
    acc = el.accumulate_edit_masses(g_start, entries, ctx.pipe)
    lob = el.lobe_stats(acc["W"], g_start._xyz.detach().cpu(), acc["centres"])
    wsum, theta = lob["wsum"], lob["theta"]
    v2 = vc.vtest_v2_mask(trainable_orig, drift, wsum, theta)
    # V5: plume masks of the START state at the plume orbit frames (the start state IS vtest's V0 when --p2_start
    # is the default k1_fit/state.pt), scored against the SAME edit-aware teacher as the eval
    p = json.load(open(a.key_path))
    ocams = []
    for k in P2_PLUME_FRAMES:
        if k >= len(p["frames"]):
            raise SystemExit(f"[vse_s3] P2 GATE COVERAGE: plume orbit frame {k} outside the "
                             f"{len(p['frames'])}-frame path {a.key_path}")
        f = p["frames"][k]
        ocams.append(vg.make_camera(np.asarray(f["w2c"]), p["fovx"], p["fovy"], int(p["width"]), int(p["height"]),
                                    f"orbit/{k:03d}", 23000 + k))       # the k1_orbit_video / consolidate naming
    fresh = [c for c in ocams if c.image_name not in ctx.teacher.entries]
    for c in fresh:
        ctx.teacher.add(c, ctx.g0, ctx.pipe, "orbit")   # D0 = the ORIGINAL model at the orbit pose (the
    if fresh:                                           # orbit_cams_and_teachers rule, mirrored read-only)
        ctx.teacher.set_support(S1, names=[c.image_name for c in fresh])
    Dts, _ = eval_edit_teacher(ctx, run, "k1", g_start, ocams, g2run=g2run, cam_k1=cam_k1,
                               k1_arc_names=k1_arcs(a))
    plume_masks = {}
    with torch.no_grad():
        for cam in ocams:
            t = ctx.teacher.get(cam.image_name, dev())
            o = vg.render_geom(cam, g_start, ctx.pipe)
            Dt = Dts.get(cam.image_name)
            maps = vc.violation_maps(o["D"], t["D0"], t["A0"], t["s_mask"],
                                     None if Dt is None else Dt.to(o["D"].device), a.tau_add)
            regions = vc.region_masks(o["rgb"].clamp(0, 1))
            plume_masks[int(cam.image_name.split("/")[-1])] = vc.v5_plume_mask(maps["front"],
                                                                               regions["background"])
    p_entries = [{"cam": c, "mask": plume_masks[int(c.image_name.split("/")[-1])], "target": None,
                  "name": f"plume/{c.image_name.split('/')[-1]}"} for c in ocams]
    acc_p = el.accumulate_edit_masses(g_start, p_entries, ctx.pipe)
    plume_mass = acc_p["W"].sum(1)
    v5_targets = [key_target(ctx, I_key, kd, valid_key)]
    for name in FAN:
        v5_targets += load_targets(ctx, g2run, name)
    v5_entries = [{"cam": t["cam"], "mask": el.edit_mask(t), "target": None,
                   "name": t.get("name", t["cam"].image_name)} for t in v5_targets]
    acc5 = el.accumulate_edit_masses(g_start, v5_entries, ctx.pipe)
    edit_mass = wsum + acc5["W"].sum(1)
    log("P2 GATE COVERAGE / LOUD OMISSION: the V5 edit mass here carries NO warp-target columns (the "
        "vse_consolidate mirror record is not rebuilt in p2_fit) - this only ENLARGES the recomputed V5 set, "
        "which makes the coverage bar stricter, never looser")
    v5 = vc.vtest_v5_mask(plume_mass, edit_mass)
    # cross-check SIZES against the consolidate run's vtest.json (counts only - recon correction 1)
    sizes = {"v2_revert": int(v2.sum()), "v5_selected": int(v5.sum())}
    rec = None
    hits = sorted(_glob.glob(run("consolidate*", "vtest", "vtest.json")))
    if hits:
        rec = json.load(open(hits[-1])).get("row_sets")
        for k in sizes:
            if rec and rec.get(k) is not None and rec[k] != sizes[k]:
                log(f"P2 GATE COVERAGE: recomputed {k} has {sizes[k]} rows, {hits[-1]} recorded {rec[k]} "
                    f"(expected for v5_selected: the warp columns are omitted here) - sizes cross-checked, "
                    f"memberships are the recomputed ones")
    else:
        log("P2 GATE COVERAGE: no consolidate*/vtest/vtest.json in the run - sizes not cross-checked "
            "(memberships are recomputed either way)")
    n0 = int(st_m["tensors"]["_xyz"].shape[0])
    if int(gate.shape[0]) < n0:
        raise SystemExit(f"[vse_s3] P2 GATE COVERAGE: the gate covers {int(gate.shape[0])} rows < the start "
                         f"state's {n0} - the gate was not computed on this start state")
    g0 = gate[:n0].bool()
    out = {"checked": True, "bar": cover, "sizes": sizes, "vtest_row_sets": rec,
           "gate_rows": int(gate.shape[0]), "start_rows": n0, "seconds": round(time.time() - t0, 1)}
    # reply 43 AS WORDED: the bar applies to "the V2 rows with HIGH PLUME MASS", not the full revert set -
    # the full set includes the stripped table snow (not plume carriers), legitimately outside the polish
    # paths' gate (first P2a run: full-set coverage 83.6% tripped the bar). The high-plume subset is exactly
    # the set P2 must be able to move; the full-set share stays recorded as information.
    v2_hp = v2.bool().cpu() & (plume_mass >= 1.0).cpu()
    for nm, mask, gating in (("v2_revert_full", v2, False), ("v2_high_plume", v2_hp, True),
                             ("v5_selected", v5, True)):
        rows = int(mask.sum())
        share = float(g0.cpu()[mask.bool().cpu()].float().mean()) if rows else 1.0
        out[f"{nm}_trainable_share"] = share
        out[f"{nm}_rows"] = rows
        if gating and rows and share < cover:
            raise SystemExit(f"[vse_s3] P2 GATE COVERAGE ({nm}): only {share:.1%} of its {rows} rows are "
                             f"trainable under the P2 gate (bar {cover:.0%}) - the gate is computed over the "
                             f"wrong cameras; P2 cannot touch the plume")
    log(f"P2 gate coverage OK: {json.dumps({k: v for k, v in out.items() if k != 'vtest_row_sets'})}")
    return out


# ---------------------------------------------------------------- p2 fit
def p2_assembly_check(a, kt1, kt0, p2_targets, k1_arc_targets, replay, warp, groups, control, start_info):
    """Reply 49's standing assembly-regression guard, BEFORE the fit: P2 must inherit it1b's target assembly
    exactly - K1 = key_t[0] (the sole p_key slot holder; vse_s1.fit's multi-key rule), K0 group 'replay', the
    K1 arcs group 'current', fan targets 'replay', polish targets (if any) their own group. The expected draw
    shares (p_key for K1; group masses renormalised over non-key draws) are logged into the package so the
    realised target_draws can be read against them (bar: +-20%, read post hoc - the first P2 round's imbalance
    was caught exactly this way). Structural violation = loud refusal."""
    bad = []
    if kt1.get("kind") != "key" or kt0.get("kind") != "key":
        bad.append("kt1/kt0 are not key-kind targets")
    if kt0.get("group") != "k0":
        bad.append(f"K0's group is {kt0.get('group')!r}, not 'k0' (the reply-50 hold group)")
    for t in k1_arc_targets:
        if t.get("group") != "current":
            bad.append(f"K1-arc target {t.get('name', '?')} group {t.get('group')!r} != 'current'")
            break
    for t in replay:
        if t.get("group") != "replay":
            bad.append(f"replay target {t.get('name', '?')} group {t.get('group')!r} != 'replay'")
            break
    if not control:
        for t in p2_targets:
            if t.get("group") != "polish":
                bad.append(f"polish target {t.get('name', '?')} group {t.get('group')!r} != 'polish'")
                break
    if bad:
        raise SystemExit("[vse_s3] P2 ASSEMBLY (reply 49): " + "; ".join(bad) +
                         " - P2 must inherit it1b's assembly exactly (fix b)")
    gs = sum(groups.values())
    pk = float(a.p_key)
    exp = {"key_slot_K1": pk}
    for gname, gm in groups.items():
        exp[f"group_{gname}"] = (1 - pk) * gm / max(gs, 1e-9)
    start_info["assembly"] = {"rule": "reply 49 fix (b): inherit it1b; polish is its own group",
                              "expected_draw_shares": exp, "share_bar": 0.2,
                              "counts": {"key": 2, "polish": len(p2_targets), "current_k1_arcs": len(k1_arc_targets),
                                         "replay": len(replay) + 1, "warp": len(warp)}}
    log(f"P2 assembly OK (reply 49): expected shares {json.dumps(exp)}")


def step_p2_fit(ctx, run):
    """P2 step 3: warm refit FROM --p2_start (default the G3 run's k1_fit/state.pt) under the FV-best bundle
    (slurm K1_FLAGS; trust-box theta0 = the start state: begin_trust / begin_fv_ref run on the just-loaded
    parameters at fit start, exactly as k1_fit). Targets: the polish frames as photometric-only group 'current'
    (reply 39: W --p2_w on generated, --w_k on pinned, NO L_d), PLUS all existing targets (K0, fan, K1 key + arcs)
    as group 'replay' at their normal weights (the k1_fit replay recipe, --replay_k_drop vs the start state on the
    fan), plus the warp targets over E0 u E1. FV gate from a fresh mass pass of the START state over the POLISH
    cameras; the reply-43 gate-coverage assertion runs right after apply_g2_fv. --p2_control 1 (P2c): the same fit
    with NO new targets. --ledger 1 records live (reply 34, record-only); the ledger dir is cleared first."""
    import shutil
    a, d = ctx.args, dev()
    t0 = time.time()
    validate_p2(a)
    control = bool(int(a.p2_control))
    if g2_fv_mode(a, stage="k1") != "fv":
        raise SystemExit("[vse_s3] p2_fit needs --g2_fv 1 with --fv_gate_tau / --fv_step_scale (the FV-best "
                         "bundle): the start state is unlocked and the FV gate replaces the lockout")
    if a.warp_targets and a.warp_uncovered == "orig":
        raise SystemExit("[vse_s3] p2_fit: --warp_uncovered orig would train uncovered pixels toward the PRE-EDIT "
                         "original GW and wash the edit out; use 'start' or ''")
    cam_k1, g2run, sp = check_k1_keep_inputs(ctx, run)
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, ctx.s2run)
    kd1 = k1_depth(ctx, run, cam_k1, sigma)
    S1 = k1_support(ctx, S, kd1, cam_k1)
    ctx.teacher.set_support(S1)
    p2sp = p2_start_path(a, run)
    if not os.path.exists(p2sp):
        raise SystemExit(f"[vse_s3] p2_fit: start state {p2sp} missing (--p2_start)")
    prun = p2_run(run, a)
    tag = p2_tag_of(a)
    if not control:                            # runtime input check (DEPS carry the edge, this is belt-and-braces)
        miss = [p for p in DONE["vace_p2"] if not os.path.exists(run(p))]
        if miss:
            raise SystemExit(f"[vse_s3] p2_fit: VACE outputs missing {miss} (run p2_render + vace_p2 first, or "
                             f"--p2_control 1 for the P2c arm)")
    if int(getattr(a, "ledger", 0) or 0):      # "the ledger is cleared for live use"
        lo = str(getattr(a, "ledger_out", "") or "")
        if lo and os.path.isdir(lo):
            shutil.rmtree(lo)
            log(f"p2_fit: ledger dir {lo} cleared for live use (reply 34 machinery, record-only)")
    g_start, anc_s, _ = s2.load_state(ctx, p2sp)
    if int(anc_s.locked_any.sum()):
        raise SystemExit("[vse_s3] p2_fit: the start state carries locked rows (lockout and FV gate are mutually "
                         "exclusive)")
    del anc_s
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    I_k1 = s2.load_img(run("k1", "keyframe.png"), (W1, H1))
    # ---- current = the polish targets (photometric-only); none in the control arm
    p2_targets, info = [], {}
    if not control:
        for name in p2_paths_of(a):
            _, per = p2_build_targets(ctx, prun, a, name)
            tg, fresh = p2_stored_targets(ctx, prun, name, group="current")
            if fresh:
                ctx.teacher.set_support(S1, names=fresh)
            p2_targets += tg
            info[name] = {"targets": len(tg), "frames": per}
    # ---- reply 49 fix (b): P2 INHERITS it1b's assembly exactly - K1 stays THE key (key_t[0], the p_key slot;
    # vse_s1.fit's multi-key rule gives the slot to the FIRST key target, and the first P2 round accidentally
    # handed it to K0: K0 486/2000 draws, K1 4-11, K1 key -13 dB in every arm incl. the control), K0 returns to
    # group replay, the K1 arcs keep their it1b group 'current'. Polish targets ride their OWN group at
    # --p2_p_polish, with current/replay renormalised by (1 - p) so it1b's internal ratios are preserved.
    kt1 = k1_key_target(ctx, cam_k1, I_k1, kd1)   # group 'current' as built; irrelevant for the p_key slot
    kt0 = key_target(ctx, I_key, kd, valid_key)
    kt0["group"] = "k0"                        # reply 50: K0's own HOLD group (share --p2_k0_hold, taken from
    # replay) - it1b's assembly serves K0 at ~0.4% of draws, which ERODES it ~2 dB/500 its (50.6 -> 40.2 over
    # it1b, -> ~32 after 2000 more); round 1's accidental key slot over-healed it (+9.6). "Hold" lies between.
    # General G3 rule: every earlier key gets a hold group (~0.05, normalised when there are many).
    acc = {n: set(stored_frames(g2run, n)) for n in FAN}
    fan_cams = [c for n in FAN for c in ctx.arcs[n][1:] if int(c.image_name.split("/")[-1]) in acc[n]]
    replay, drop_info, drop = [], {}, {}
    for name in FAN:
        tg = load_targets(ctx, g2run, name)
        nd, nk = 0, 0
        if a.replay_k_drop > 0:
            for t in tg:
                rgb = s2.render_np(t["cam"], g_start, ctx.pipe)[0].cpu()
                bad = t["K"] & ((t["rgb"].float() - rgb).abs().mean(0) > a.replay_k_drop)
                drop[t["cam"].image_name] = bad
                t["W_stored"] = t["W"]
                t["W"] = torch.where(bad, torch.zeros_like(t["W"]), t["W"])
                t["cam"].original_image = torch.where(bad[None], rgb, t["rgb"].float())
                nd += int(bad.sum())
                nk += int(t["K"].sum())
        for t in tg:
            t["group"] = "replay"
        drop_info[name] = {"K_px_dropped_share": nd / max(nk, 1)}
        replay += tg
    k1_arc_targets = []
    for name in k1_arcs(a):
        tg = load_targets(ctx, run, name)
        for t in tg:
            t["group"] = "current"             # reply 49: the K1 arcs keep their it1b group
        k1_arc_targets += tg
    # ---- free-space teachers E0 u E1 at the start state; protect = the keys K0 + K1 only (k1_fit's rule)
    teachers = fs_teachers(ctx, g_start, [ctx.key] + fan_cams + [cam_k1])
    protect = [teachers[0], teachers[-1]]
    teachers = teachers + fs_teachers(ctx, g_start, [t["cam"] for t in k1_arc_targets])
    guard = fit_guard(ctx, teachers, protect, S1, anchor=g_start)
    warp, winfo = [], None
    if a.warp_targets:
        roots = {n: g2run("targets") for n in FAN}
        roots.update({n: run("targets") for n in k1_arcs(a)})
        warp, winfo = fit_warp_targets(ctx, run, FAN + k1_arcs(a), g_start, I_key, valid_key, kd, drop=drop,
                                       roots=roots, extra_keys=[("K1", I_k1, kd1, cam_k1)],
                                       unc_base=g_start if a.warp_uncovered == "start" else None)
    ref_before = replay_errors(ctx, g_start, [kt1, kt0] + k1_arc_targets + replay, own_fit="P2 start state")
    seed_all(a)
    g, anc, _ = s2.load_state(ctx, p2sp)       # theta0 (trust box / FV refs) = the loaded start state; NO seeds
    assert int(anc.locked_any.sum()) == 0
    # ---- the FV gate over THE POLISH CAMERAS, masses from the start state (reply 43: "the gate over the polish
    # cameras"); control arm: the same cameras rebuilt deterministically at the stride (no render outputs needed)
    if control:
        e_cams = []
        for name in p2_paths_of(a):
            cams, _ = p2_path_cams(ctx, run, a, name, cam_k1)
            e_cams += [cams[i] for i in p2_target_frames(len(cams), a.p2_stride)]   # the real arms' target frames
            # (frame 0 = the kept lead-in, excluded there too - the gate camera sets stay comparable across arms)
    else:
        e_cams = g2_e_cams(p2_targets)
    start_info = {"start_state": os.path.abspath(p2sp), "p2_tag": tag, "p2_sigma": float(a.p2_sigma),
                  "control": int(control)}
    start_info["g2_fv"] = apply_g2_fv(ctx, run, g, anc, e_cams, os.path.join("p2", tag, "p2_fit"), base=g_start)
    # ---- reply 43 fail-fast, right after apply_g2_fv (the gate now exists; recon correction 2)
    start_info["gate_coverage"] = p2_gate_coverage(ctx, run, prun, a, g_start, cam_k1, g2run, sp, p2sp,
                                                   I_key, kd, valid_key, kd1, I_k1, S1=S1)
    del g_start
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    diag = k1_diag_fn(ctx, I_key, valid_key, kt1["cam"], I_k1)
    rec = None
    if a.record_views > 0:
        names = k1_arcs(a)
        rec = Recorder(ctx, run, a.p2_iters, "P2 start state", tag=f"p2_{tag}", arcs=[names[0], names[-1]],
                       include=K1_RECORD_INCLUDE)
        diag = rec.wrap(diag)
    # reply 49/50: inherit it1b's groups, polish as its OWN group at --p2_p_polish (current/replay renormalised
    # by 1-p), and K0 in a HOLD group whose post-key absolute share is --p2_k0_hold, taken from replay's share.
    pk = float(a.p_key)
    tot = 1.0 - pk                             # the non-key draw mass
    cpn = a.chain_p_cur / max(a.chain_p_cur + a.chain_p_replay, 1e-9)
    pp = 0.0 if (control or not p2_targets) else float(a.p2_p_polish)
    h = float(a.p2_k0_hold)
    rep = tot * (1 - pp) * (1 - cpn) - h
    if rep <= 0:
        raise SystemExit(f"[vse_s3] p2_fit: --p2_k0_hold {h} eats the whole replay share ({rep:.3f} left)")
    groups = {"current": tot * (1 - pp) * cpn, "replay": rep, "k0": h}
    if pp > 0:
        for t in p2_targets:
            t["group"] = "polish"
        groups["polish"] = tot * pp
    p2_assembly_check(a, kt1, kt0, p2_targets, k1_arc_targets, replay, warp, groups, control, start_info)
    try:
        stats = run_fit(ctx, g, anc, [kt1] + p2_targets + k1_arc_targets + [kt0] + replay + warp, a.p2_iters,
                        a.fan_time_s, "[G3 p2]", S1, diag=diag, prune_hook=guard,
                        groups=warp_groups(a, groups) if warp else groups, lr_warmup=a.fv_lr_warmup)
    finally:
        if rec is not None:
            rec.close()
    stats["start"] = start_info
    start_info["g2_fv"]["densify_split"] = {k: int(v) for k, v in anc.densify_split.items()}
    if getattr(anc, "g2_fix_start", None) is not None:
        start_info["g2_fv"]["identity"] = g2_fix_identity(g, anc.g2_fix_start)
        log(f"P2 FV identity (gate-fixed rows at fit end): {json.dumps(start_info['g2_fv']['identity'])}")
    s2.save_state(prun("p2_fit", "state.pt"), g, anc, {"S": s2.pack_support(S1), "sigma": float(sigma),
                                                       "sigma_bands": key_st["meta"].get("sigma_bands")})
    ref = {**ref_before, **replay_errors(ctx, g, p2_targets, own_fit="p2 fit")}
    s2.dump(prun("p2_fit", "replay_ref.json"), ref)
    rt = replay_table(ref_before, replay_errors(ctx, g, [kt0, kt1] + replay), a.pass_replay_drop)
    res = {"step": "G3-P2 fit", "p2_tag": tag, "p2_sigma": float(a.p2_sigma), "control": int(control),
           "k_new": cam_k1.image_name, "paths": info,
           "targets": {"current": len(p2_targets), "replay": 2 + len(replay), "warp": len(warp)},
           "replay_k_drop": drop_info, "fit": stats, "anchor": anc.summary(), "locked_rows": 0,
           "key_drop_db": rt["per_arc"].get("K0", {}).get("drop_db"), "forgetting_vs_start_state": rt["per_arc"],
           "ledger": {"on": int(getattr(a, "ledger", 0) or 0), "out": str(getattr(a, "ledger_out", "") or "")},
           "seconds": time.time() - t0}
    if winfo is not None:
        res["warp_targets"] = winfo
    s2.dump(prun("p2_fit", "metrics.json"), res)
    return {"key_drop_db": res["key_drop_db"], "rows": int(g._xyz.shape[0]), "control": int(control)}


# ---------------------------------------------------------------- p2 eval
@torch.no_grad()
def p2_orbit_video(ctx, prun, g_start, g_cur):
    """Orbit video start-vs-P2 on the S2 orbit path (the every-version replay/orbit video rule)."""
    import vse_video as vv
    a = ctx.args
    p = json.load(open(a.key_path))
    stride = int(getattr(a, "orbit_stride", 0) or 4)
    cams = [vg.make_camera(np.asarray(f["w2c"]), p["fovx"], p["fovy"], int(p["width"]), int(p["height"]),
                           f"orbit/{k:03d}", 23000 + k) for k, f in enumerate(p["frames"])][::stride]
    w = vv.Writer(prun.mk("video"), "orbit_p2")
    n = len(p["frames"])
    for i, cam in enumerate(cams):
        tiles = [vv.fit_w(vv.to_pil(s2.render_np(cam, g, ctx.pipe)[0])) for g in (g_start, g_cur)]
        w.add(vv.compose([tiles], ["P2 start state", "after the P2 fit"], f"G3-P2 orbit, frame {i * stride}/{n}"))
    w.close(getattr(a, "fps", 16))


def p2_pin_check(prun, a, paths):
    """The pinned-cell check of p2_eval (recon correction 4: pixel bit-exactness after the VAE decode does NOT
    hold; the latent-level max|d| = 0 property is proven by tests/test_p2.py on the real schedule, and here the
    run's own vace stats are audited: the hooks ran as requested, the pin fired on EVERY remaining step with no
    sigma release, init_sigma_actual matches --p2_sigma's nearest schedule sigma, and the kept-pixel PSNR (run_arm's
    kept metrics, a PSNR-style bound) clears P2_PIN_PSNR_DB."""
    out, ok = {}, True
    for name in paths:
        p = prun("vace", name, "stats.json")
        if not os.path.exists(p):
            out[name] = {"error": f"{p} missing"}
            ok = False
            continue
        st = json.load(open(p))
        h = st.get("hooks", {})
        pin_log = (st.get("hook_log") or {}).get("pin") or []
        fired = [bool(e[2]) for e in pin_log]
        kept = st.get("kept_psnr_db_pooled")
        e = {"pin": h.get("pin"), "pin_cells": h.get("pin_cells"), "mask_mode": h.get("mask_mode"),
             "init_sigma": h.get("init_sigma"), "init_sigma_actual": h.get("init_sigma_actual"),
             "pin_release_sigma": h.get("pin_release_sigma"), "pinned_cells": st.get("pinned_cells"),
             "pin_channel_conflict": st.get("pin_channel_conflict"), "kept_psnr_db_pooled": kept,
             "kept_psnr_Kclass_raw": st.get("kept_psnr_Kclass_raw"),
             "pin_steps": len(fired), "pin_fired_every_step": bool(fired) and all(fired)}
        e["pass"] = (h.get("pin") == "x0" and h.get("pin_cells") == "group" and h.get("mask_mode") == "group"
                     and float(h.get("pin_release_sigma", -1)) == 0.0
                     and abs(float(h.get("init_sigma", -1)) - float(a.p2_sigma)) < 1e-6
                     and e["pin_fired_every_step"]
                     and (kept is not None and kept >= P2_PIN_PSNR_DB))
        ok = ok and e["pass"]
        out[name] = e
    return out, ok


@torch.no_grad()
def step_p2_eval(ctx, run):
    """P2 step 4 (the package, reply 38's gate list with the reply-44 noise bands): residual stills (orbit 120-136
    + the 0894 cab view + K0 + two K1-arc frames, start vs P2), the plume background front share on orbit 126-133
    (vse_consolidate's teacher / front machinery mirrored READ-ONLY through its helper functions), the depth-drift
    map vs the start state on the bulldozer at 3 polish-path frames (> 5% forward pull flagged - reply 39), K0
    PSNR vs the floor (+-1 dB band), forgetting vs the start state (<= 0.5 dB per arc), L_fs held-out + orbit
    (+-0.05 pp band), the pinned-cell check (latent-level in tests, PSNR-style bound here) and the per-sector warp
    coverage. Grids titled; -> p2/<tag>/metrics_p2.json."""
    import vse_consolidate as vc
    a, d = ctx.args, dev()
    t0 = time.time()
    validate_p2(a)
    control = bool(int(a.p2_control))
    cam_k1, g2run, sp = check_k1_keep_inputs(ctx, run)
    key_st, S, sigma, kd, I_key, valid_key, _ = key_meta(ctx, ctx.s2run)
    kd1 = k1_depth(ctx, run, cam_k1, sigma)
    S1 = k1_support(ctx, S, kd1, cam_k1)
    ctx.teacher.set_support(S1)
    prun = p2_run(run, a)
    p2sp = p2_start_path(a, run)
    g_cur, _, _ = s2.load_state(ctx, prun("p2_fit", "state.pt"))
    g_start, _, _ = s2.load_state(ctx, p2sp)
    W1, H1 = int(cam_k1.image_width), int(cam_k1.image_height)
    I_k1 = s2.load_img(run("k1", "keyframe.png"), (W1, H1))
    kt0 = key_target(ctx, I_key, kd, valid_key)
    kt1 = k1_key_target(ctx, cam_k1, I_k1, kd1)
    tg_fan = {n: load_targets(ctx, g2run, n) for n in FAN}
    tg_k1 = {n: load_targets(ctx, run, n) for n in k1_arcs(a)}
    all_t = [kt0, kt1] + [t for n in FAN for t in tg_fan[n]] + [t for n in k1_arcs(a) for t in tg_k1[n]]
    ref = json.load(open(prun("p2_fit", "replay_ref.json")))
    rt = replay_table(ref, replay_errors(ctx, g_cur, all_t), a.pass_replay_drop)
    forg = {k: v for k, v in rt["per_arc"].items() if k in ["K0", "K1"] + FAN + list(k1_arcs(a))}
    forget_pass = bool(forg) and all(v["drop_db"] is not None and v["drop_db"] <= a.pass_replay_drop
                                     for v in forg.values())
    # ---- K0 PSNR vs the floor (reply 44: +-1 dB band); floor 0 = the start state's own K0 PSNR
    k0_start = vm.psnr_on(s2.render_np(ctx.key, g_start, ctx.pipe)[0].cpu(), I_key, valid_key)
    k0_now = vm.psnr_on(s2.render_np(ctx.key, g_cur, ctx.pipe)[0].cpu(), I_key, valid_key)
    k0_floor = float(a.p2_k0_floor) or k0_start
    k0_pass = k0_now is not None and k0_now >= k0_floor - P2_NOISE_PSNR_DB
    # ---- L_fs held-out (edit-aware teacher of E0 u E1, the k1 eval's) + orbit, both states
    eval_train, prior_sample = eval_cams(ctx)
    Dts, et_info = eval_edit_teacher(ctx, run, "k1", g_start, eval_train + prior_sample, g2run=g2run,
                                     cam_k1=cam_k1, k1_arc_names=k1_arcs(a))
    geo = {"start": geom_checks(ctx, g_start, eval_train, [], Dts),
           "now": geom_checks(ctx, g_cur, eval_train, prior_sample, Dts), "edit_teacher": et_info}
    lk = lfs_key(a)
    lfs_up = geo["now"][lk]["share"] - geo["start"][lk]["share"]
    # ---- orbit: residual stills + the plume background front share (vse_consolidate helpers, read-only mirror)
    p = json.load(open(a.key_path))
    ocams = []
    for k in P2_EVAL_ORBIT:
        if k >= len(p["frames"]):
            raise SystemExit(f"[vse_s3] p2_eval: orbit frame {k} outside the {len(p['frames'])}-frame path")
        f = p["frames"][k]
        ocams.append(vg.make_camera(np.asarray(f["w2c"]), p["fovx"], p["fovy"], int(p["width"]), int(p["height"]),
                                    f"orbit/{k:03d}", 23000 + k))
    fresh = [c for c in ocams if c.image_name not in ctx.teacher.entries]
    for c in fresh:
        ctx.teacher.add(c, ctx.g0, ctx.pipe, "orbit")
    if fresh:
        ctx.teacher.set_support(S1, names=[c.image_name for c in fresh])
    Dts_o, _ = eval_edit_teacher(ctx, run, "k1", g_start, ocams, g2run=g2run, cam_k1=cam_k1,
                                 k1_arc_names=k1_arcs(a))
    plume = {"start": {}, "now": {}}
    orbit_share = {"start": {}, "now": {}}
    rmask_fixed = {}   # regions from the START render only (vtest-comparable): per-state regions made the
    # start/now shares (and the cross-arm comparison — every arm shares --p2_start) incomparable
    for tag_, g in (("start", g_start), ("now", g_cur)):
        for cam in ocams:
            t = ctx.teacher.get(cam.image_name, d)
            o = vg.render_geom(cam, g, ctx.pipe)
            Dt = Dts_o.get(cam.image_name)
            maps = vc.violation_maps(o["D"], t["D0"], t["A0"], t["s_mask"],
                                     None if Dt is None else Dt.to(o["D"].device), a.tau_add)
            if cam.image_name not in rmask_fixed:   # first pass is ("start", g_start)
                rmask_fixed[cam.image_name] = vc.region_masks(o["rgb"].clamp(0, 1))
            sh = vc.region_shares(maps, rmask_fixed[cam.image_name])
            k = int(cam.image_name.split("/")[-1])
            orbit_share[tag_][k] = sh["background"]["front_share"]
            if k in P2_PLUME_FRAMES:
                plume[tag_][k] = sh["background"]["front_share"]
    plume_start = float(np.mean(list(plume["start"].values())))
    plume_now = float(np.mean(list(plume["now"].values())))
    plume_pass = plume_now <= plume_start + P2_NOISE_LFS
    # ---- residual stills grid: orbit 120-136 + 0894 + K0 + two K1-arc frames, start vs P2 vs |d|
    cab = next((c for c in list(ctx.held) + list(eval_train) if "0894" in c.image_name), None)
    stills = [(c.image_name, c) for c in ocams]
    if cab is not None:
        stills.append((f"cab view {cab.image_name}", cab))
    stills.append(("K0", ctx.key))
    for n in ("K1H+", "K1H-"):
        stills.append((f"{n}/{P2_ARC_EVAL_FRAME:02d}", arc_cams(ctx, n, run)[P2_ARC_EVAL_FRAME]))
    rows = []
    for nm, cam in stills:
        rs = s2.render_np(cam, g_start, ctx.pipe)[0].cpu()
        rc = s2.render_np(cam, g_cur, ctx.pipe)[0].cpu()
        rows.append((nm, [s1._pil_rgb(rs), s1._pil_rgb(rc),
                          s2.gray_tile((rs - rc).abs().mean(0).clamp(max=0.25), 0, 0.25, "magma")]))
    s1.save_grid(prun("grid_residual_p2.jpg"), rows,
                 ["P2 start state", "after the P2 fit", "|d| mean RGB (0-0.25)"], a.grid_width,
                 header=f"G3-P2 residual list (reply 38): orbit {P2_EVAL_ORBIT[0]}-{P2_EVAL_ORBIT[-1]}, cab view, "
                        f"K0, two K1-arc frames; tag {p2_tag_of(a)}, sigma {a.p2_sigma}, control {int(control)}")
    # ---- depth drift on the bulldozer at 3 polish-path frames (reply 39: > 5% forward pull flagged)
    ddrift, drows = {}, []
    paths = p2_paths_of(a)
    for name in paths:
        cj_p = prun("arcs", name, "cams.json")
        if control or not os.path.exists(cj_p):
            cams, _ = p2_path_cams(ctx, run, a, name, cam_k1)
        else:
            cams = p2_rebuilt_cams(prun, name)
        cam = cams[len(cams) // 2]
        rs, Ds, _ = s2.render_np(cam, g_start, ctx.pipe)
        rc, Dc, _ = s2.render_np(cam, g_cur, ctx.pipe)
        bull = vc.region_masks(rc.clamp(0, 1))["bulldozer"].to(Dc.device)
        valid = bull & (Ds > 0) & (Dc > 0)
        fwd = valid & (Dc < Ds * (1.0 - P2_DEPTH_FWD_REL))
        share = float(fwd.sum()) / max(int(valid.sum()), 1)
        ddrift[name] = {"frame": cam.image_name, "bulldozer_px": int(valid.sum()),
                        "forward_pull_share": share, "flagged": share > P2_DEPTH_FWD_SHARE}
        rel = torch.where(valid, (Ds - Dc) / Ds.clamp_min(1e-6), torch.zeros_like(Ds))
        drows.append((f"{name} @ {cam.image_name}: fwd {100 * share:.2f}%",
                      [s1._pil_rgb(rc.cpu()), s2.gray_tile(rel.clamp(0, 0.1).cpu(), 0, 0.1, "magma"),
                       s2.gray_tile(bull.float().cpu())]))
    s1.save_grid(prun("grid_depth_drift_p2.jpg"), drows,
                 ["after the P2 fit", "forward depth pull vs the start (0-10%, bulldozer px)",
                  "bulldozer region"], a.grid_width,
                 header=f"G3-P2 depth drift (reply 39): > {100 * P2_DEPTH_FWD_REL:.0f}% forward pull on the "
                        f"bulldozer is flagged")
    depth_flag = any(v["flagged"] for v in ddrift.values())
    # ---- pinned-cell check (not in the control arm: no VACE ran)
    pin, pin_ok = ({}, True) if control else p2_pin_check(prun, a, paths)
    # ---- sector coverage (the k1 eval's warp_eval machinery; info + per-sector block)
    res_we = None
    if a.warp_eval or a.warp_targets:
        roots = {n: g2run("targets") for n in FAN}
        roots.update({n: run("targets") for n in k1_arcs(a)})
        res_we = warp_eval_block(ctx, prun, "p2", g_cur, FAN + k1_arcs(a), I_key, valid_key, kd,
                                 roots=roots, extra_keys=[("K1", I_k1, kd1, cam_k1)], base_model=g_start)
    passd = {"forgetting_le_bar_per_arc": forget_pass,
             f"k0_psnr_ge_floor_minus_{P2_NOISE_PSNR_DB}dB": bool(k0_pass),
             "lfs_heldout_not_up (+-0.05pp)": bool(lfs_up <= P2_NOISE_LFS),
             "plume_front_share_not_up (orbit 126-133, +-0.05pp)": bool(plume_pass),
             "bulldozer_forward_pull_share_le_5pct": not depth_flag,
             "pinned_cells_ok": bool(pin_ok)}
    res = {"step": "G3-P2 eval", "p2_tag": p2_tag_of(a), "p2_sigma": float(a.p2_sigma), "control": int(control),
           "pass": passd,
           "forgetting": {"reference": "the P2 start state", "per_arc": forg, "bar_db": a.pass_replay_drop,
                          "pass": forget_pass},
           "replay": rt, "geometry": geo,
           "k0": {"psnr": k0_now, "psnr_start": k0_start, "floor": k0_floor,
                  "noise_band_db": P2_NOISE_PSNR_DB, "pass": bool(k0_pass)},
           "plume": {"frames": sorted(plume["now"]), "start": plume["start"], "now": plume["now"],
                     "start_mean": plume_start, "now_mean": plume_now, "noise_band": P2_NOISE_LFS,
                     "pass": bool(plume_pass)},
           "orbit_background_front_share": orbit_share, "depth_drift": ddrift, "pinned_cells": pin,
           "eval_train_cameras": [c.image_name for c in eval_train],
           "noise_rule": "reply 44: L_fs +-0.05 pp, PSNR +-1-2 dB on every numeric gate"}
    if res_we is not None:
        res["warp_eval"] = res_we
    p2_orbit_video(ctx, prun, g_start, g_cur)
    res["seconds"] = time.time() - t0
    s2.dump(prun("metrics_p2.json"), res)
    log(f"G3-P2 pass: {json.dumps(passd)}")
    return passd


FUNCS.update({"p2_render": step_p2_render, "p2_fit": step_p2_fit, "p2_eval": step_p2_eval})


def parse_cmds(cmd):
    cmds = [c.strip() for c in cmd.split(",") if c.strip()]
    for c in list(cmds):
        if c in STAGES:
            cmds.remove(c)
            cmds += STAGES[c]
    bad = [c for c in cmds if c not in STEPS]
    if bad or not cmds:
        raise SystemExit(f"unknown / empty steps {bad}; choose from {STEPS} or a stage {list(STAGES)}")
    order = list(dict.fromkeys(cmds))                # as given (the chain stage runs diag last), duplicates dropped
    for c in order:                                  # a step never runs before a step of this call it depends on
        later = [d for d in DEPS[c] if d in order and order.index(d) > order.index(c)]
        if later:
            raise SystemExit(f"step {c} is listed before {later}, which it needs")
    return order


def keep_nodes(cmds):
    """Steps a call must not invalidate for a flag change: the fan outputs, unless the call runs a fan step."""
    return () if any(c in FAN_NODES for c in cmds) else FAN_NODES


def run_steps(ctx, run, cmds):
    out = {}
    refuse_loao_overwrite(run, ctx.args)             # before anything below deletes a done-file
    if not ctx.args.force:
        invalidate_stale(run, ctx.args, keep_nodes(cmds), steps=stale_scope(ctx.args, cmds))
    for c in cmds:
        if is_done(run, c) and not ctx.args.force:
            log(f"skip {c}: {DONE[c]} exist")
            continue
        miss = [p for dep in DEPS[c] for p in DONE[dep] if not os.path.exists(run(p))]
        if miss:
            raise SystemExit(f"{c} needs {miss} in {run.root}")
        invalidate_after(run, c)
        t = time.time()
        out[c] = FUNCS[c](ctx, run)
        write_step_args(run, ctx.args, c)
        s2.update_timing(run, c, time.time() - t)
        log(f"{c} done in {time.time() - t:.0f} s: {out[c]}")
    return out


def make_s3_ctx(dataset, pipe, opt, args, run):
    ctx = s2.make_ctx(dataset, pipe, opt, args, teacher=True)
    ctx.s2run = s2.Run(os.path.abspath(args.s2_run))
    init_s3(ctx, run)
    return ctx


def check_s2_run(s2run):
    need = ["key/state.pt", "key/depth.pt", "key/keyframe_aligned.png", "arc/stats.json", "arc_fit/metrics.json",
            "arc_fit/state.pt", "vace/stats.json", "moge_arc/done.json"]
    miss = [p for p in need if not os.path.exists(s2run(p))]
    if miss:
        raise SystemExit(f"S2 run {s2run.root} lacks {miss}")


def main():
    from beags.common import parse_args
    dataset, pipe, opt, args = parse_args("VSE smoke S3", add_args)
    apply_compose_tag(args)        # reply 27 feature 2: tag mode gets its own done-file / pending / args record
    apply_chain_arc(args)          # V6: the configured chain window's done-files / parent / motion (C1 = today)
    toks = [t.strip() for part in args.cmd.split(":") for t in part.split(",")]   # also check_args:k1 / invalidate:
    k1_cmd = any(t == "k1" or t.startswith("k1_") or t in ("qwen_k1", "vace_k1", "moge_k1", "moge_k1_arcs")
                 for t in toks)
    g2_fv_mode(args, "k1" if k1_cmd else "fan")             # fail fast on a bad FV / --g2_fv flag combination
    fan_seq_arcs(args)                                      # ... and on a bad --fan_sources / --fan_seq one (V3)
    if k1_cmd:                                              # G3: the per-iteration run dir (also under fv/)
        args.run = args.run or f"output/editing/fv/mip360_kitchen/g3_loop/it{int(args.k_it)}"
    if int(getattr(args, "g2_fv", 0) or 0) or k1_cmd:
        args.run = args.run or f"output/editing/fv/mip360_kitchen/g2_edit/{args.k_colour}"
        fv_root = os.path.abspath(os.path.join("output", "editing", "fv")) + os.sep
        if not (os.path.abspath(args.run) + os.sep).startswith(fv_root):
            raise SystemExit(f"[vse_s3] --g2_fv 1 / the k1 steps write under output/editing/fv/ (run dir "
                             f"{args.run!r}): never into an s3 / s3_orig dir (the g2_fv flag change would "
                             f"invalidate and delete its outputs)")
    else:
        args.run = args.run or f"output/editing/vse/mip360_kitchen/s3/x1/{args.k_colour}"
    run = s2.Run(args.run)
    os.makedirs(run.root, exist_ok=True)
    refuse_loao_overwrite(run, args)                        # before invalidate: / check_args / the steps delete
    if args.cmd.strip().split(":")[0] == "check_args":     # check_args[:chain]: the chain job keeps the fan outputs
        check_args_job(run, args)
        return
    if args.cmd.strip().startswith("invalidate:"):          # slurm FROM=<node>: that node and its dependents
        node = args.cmd.strip().split(":", 1)[1]
        remove_done(run, node)
        invalidate_after(run, node)
        return
    check_s2_run(s2.Run(os.path.abspath(args.s2_run)))
    cmds = parse_cmds(args.cmd)
    if int(getattr(args, "g2_fv", 0) or 0):
        bad = [c for c in cmds if c.startswith("chain_") or c in REFIT_STEPS]
        if bad:                        # fail at stage granularity, before any render / VACE / invalidate runs
            raise SystemExit(f"[vse_s3] --g2_fv: {bad} are not wired for the FV gate (G2 runs the fan stage only; "
                             f"see step_chain_fit)")
    if not args.force:
        invalidate_stale(run, args, keep_nodes(cmds), steps=stale_scope(args, cmds))
    todo =[c for c in cmds if args.force or not is_done(run, c)]
    if not todo:
        log(f"nothing to do: {cmds} done in {run.root}")
        return
    seed_all(args)
    ctx = make_s3_ctx(dataset, pipe, opt, args, run)
    run_steps(ctx, run, cmds)
    if torch.cuda.is_available():
        log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")


if __name__ == "__main__":
    main()
