# HANDOFF: VSE (global scene editing with a video model), state 2026-11-27 17:17

Goal: whole-scene text edits of a Gaussian Wrapping (GW) scene with a video diffusion model. Test case: Mip-NeRF 360
kitchen, "snowy winter". Method name: **VSE** ("VidSplat for editing"). Full plan: `docs/vse/VSE_PLAN.md`. Every short code
used here (K/G/B, Q0, S, S_key, Cg, H+/H-/U, C1, X1, ...) is explained in `GLOSSARY.md`.

## 1. The method in 6 lines
1. **Key K0.** Qwen-Image-Edit edits one GW render (orbit frame 0). Then all parameters are fitted to it. Lockout applies: the geometry of original Gaussians outside the edit support S is locked. The colour of Q0 (Gaussians seen mainly by the key) is locked.
2. **Arcs.** Short dense camera arcs start at the key: 81 frames, 25°, frames 0-64 kept. The key image is **warped** into each arc frame with the key-fit depth.
   - Warp-valid pixels = **K** (kept).
   - The rest = **G** (generated).
   - A ring between them = **B**.
3. **VACE.** Wan2.1-VACE-1.3B generates only the G pixels. Its masks are aligned to VACE's 4-frame latent groups. G holes are filled with GW disparity (the "depth hole"). The key is the reference image.
4. **Depth.** MoGe-2 gives a differential depth `D_hat = D0 + s·(MoGe(edit) − MoGe(orig))`, with sigma measured per depth band and detrended.
5. **Fit.** A full GW fit over the key plus the accepted arc frames, with:
   - lockout;
   - free-space priors (L_fs/L_far/L_front/veto) from the original model's depth D0;
   - the depth term L_d;
   - seeding.
   - Pixels an earlier image already sees get weight 0 (`--w_seen 0`).
6. **Grow.** Key fan (H+, H-, U), then chained arcs, then a second key (S4) where coverage falls to 0.5.

## 2. Smoke ladder status
| Step | State | Where |
|---|---|---|
| S1 / S1b (GW only, synthetic edit) | closed; lockout is the default | `output/editing/vse/mip360_kitchen/s1{,b}`, `vse_s1.py` |
| S2 (key + one H+ arc) | works, 6/7 checks; key drop 1.5 dB | `output/editing/vse/mip360_kitchen/s2/depth_warp` (job 65317673), `vse_s2.py`, `slurm/vse_s2.sh` |
| S3 (fan H+/H-/U + chained arc C1) | **closed 2026-11-27**: X1 off + edit-aware L_fs bar; fan 15/16 (only the extra S2 key bar 0.3: 0.37 dB), chain 19/19 (key −0.49 dB, L_fs 0.42%) | `output/editing/vse/mip360_kitchen/s3/x1/render_x0eval` (final; jobs 65352049/65352050), other `render_*` = arms of section 3, `vse_s3.py`, `slurm/vse_s3.sh` |
| S4 (second key + meeting arc) | on hold: the user wants the fit itself improved first (streaks in uncovered views) | `docs/vse/constrained_fit_proposal.md` (diagnosis, ranked fixes, critique), `constrained_fit_literature.md`; overall direction: `docs/vse/global_edit_plan.md` (coverage from geometry, ArtiFixer for uncovered pixels, constrained fit); batch 1 running (jobs 65362125-8, `s3/b1/b1_*`) |

### S3 results (debug jobs, about 17 + 11 min)
| Check | Pre-X1 fan (65321391) | Pre-X1 chain (65321392) | X1 fan (65325128) | X1 chain (65325129) | Bar |
|---|---|---|---|---|---|
| Key replay drop | 0.37 dB ✅ | −0.46 dB ✅ | **9.42 dB ❌** | **7.47 dB ❌** | ≤ 0.5 |
| Free-space (L_fs) violations | 1.44% ❌ | 1.47% ❌ | 0.75% ✅ | 0.58% ✅ | ≤ 1% |
| VACE kept PSNR / seam / G share (every arc) | ✅ | ✅ (C1 33.6 dB) | ✅ | ✅ | |
| Locked rows bit-identical / outliers / floaters / probe α | ✅ | ✅ | ✅ | ✅ | |

## 3. X1 follow-up (2026-11-27 midday): X1 is not worth it; the L_fs bar counted snow (DECIDED: X1 off + edit-aware bar)
Fan runs, all FROM=fan_fit on the same VACE/MoGe inputs (run dirs under `output/editing/vse/mip360_kitchen/s3/`):
| Arm | Job | Key drop | L_fs vs D0 (bar 1%) | front vs D0 | front vs edit-aware teacher | behind D0 | Dir |
|---|---|---|---|---|---|---|---|
| pre-X1 (`--extent_veto_sigma 0`) | 65321391 (+eval 65349941) | **0.37** | 1.44% | 1.39% | **0.59%** | 0.04% | `render_x0`, `render_x0eval` |
| X1, D0 teacher | 65325128 | 9.42 | 0.75% | 0.68% | — | 0.06% | `render_x1` |
| X1-edit (`--x1_teacher edit`) | 65348970 | 8.14 | 0.87% | 0.82% | 0.26% | 0.05% | `render_x1e` (also `render`) |
| X1-edit + `--x1_key_mass 1.0` | 65349439 | 2.28 | 1.43% | 1.38% | 0.54% | 0.06% | `render_km1` |
| X1-edit + `--x1_key_mass 0.25` | 65349442 | 1.47 | 1.32% | 1.28% | 0.48% | 0.05% | `render_km025` |

- **Why X1 fails:** the rows that make the D0 front violations ARE rows the key needs. X1-edit only halves X1's candidates. The final X1 prune of 245 rows still costs 3.5 dB. The K0-mass exemption gives the rows back, and L_fs returns to the pre-X1 level.
- **About 60% of the D0 "front" pixels are snow the key shows:** in front of D0, but not in front of the edit-aware teacher (min(D0, key-state depth) where K0 sees the key state's surface).
- **User decision 2026-11-27 12:05, now the code defaults (`--extent_veto_sigma 0`, `--pass_lfs_teacher edit`):**
  - X1 off (`--extent_veto_sigma 0`).
  - Score S3 L_fs as front vs the edit-aware teacher + behind vs D0. Pre-X1 = 0.63% passes. Every other S3 check of pre-X1 passed already.
  - Then rerun the chain on the pre-X1 fan and move to S4.
  - Run dir for that: `output/editing/vse/mip360_kitchen/s3/x1/render_x0eval` (pre-X1 `fan_fit` + the fan inputs; its
    `args/fan_fit.json` was rewritten to the X1-off flags, the km025 copy is kept beside it). Jobs 65352049 (fan_eval)
    and 65352050 (chain).
- **New code** (`vse_s3.py`):
  - `--x1_teacher {edit,d0}` (default edit; LEGACY d0) and `--x1_seen_tol`;
  - `--x1_key_mass` (default 0);
  - `vse_geom.edit_aware_depth`;
  - eval `heldout_train_edit`: its behind share is not meaningful, because the original model scores 11% there;
  - tests in `test_vse_s3.py` (21 pass).
- **Final S3 (run dir `render_x0eval`):**
  - fan: key drop 0.37 dB, L_fs (bar) 0.63%, all bars but the extra S2 key bar 0.3;
  - chain (C1): 19/19; replay drops K0 −0.49, H+ −0.02, H- −0.24, U 0.30 dB; L_fs 0.42% (0.36% front, 0.06% behind);
  - K-pixel drops of the fan arcs after the chain are 1.5-2.2 dB (the old chain: 1.5-2.7). They are reported, not a bar.
- The old needle anatomy (section 3 of the 11:00 handoff) still holds. 61% of the remaining needles come from fan-born rows.

## 3b. Batch 1 (constrained-fit arms, 2026-11-27 15:05): needles are not what makes far views look bad
Fan fit from the same inputs (`s3/b1/b1_*`, jobs 65362125-8), streak eval `s3/b1/b1_eval` (job 65362673; 22 far held-out
cameras 45-133 deg from K0, 4 near):
| Arm | Key drop | Far needle mass (born) | Far detail ratio | Far glitter share |
|---|---|---|---|---|
| base seed 0 / seed 1 | 0.33 / 0.05 dB | 0.205 (0.111) / 0.192 (0.096) | 0.407 / 0.404 | 5.78% / 5.81% |
| needle cap at birth 5 + re-split grace 300 | **2.42 dB** | 0.187 (0.092) | 0.415 | 5.54% |
| L_aniso 1 + aniso prune | 1.42 dB | **0.116 (0.027)** | 0.392 | 5.53% |
- **Noise:** key drop varies 0.05-0.33 dB between seeds.
- **Needle cap at birth:** costs 2.4 dB of key and removes almost nothing. Rejected.
- **L_aniso:**
  - removes 75% of the born-needle mass at far cameras;
  - but the renders look the same, and the detail and glitter numbers do not move;
  - costs 1.4 dB of key.
  - Kept as an option, off by default.
- **Conclusion:** the glitter in far views is not mainly needle geometry. It is appearance in views that no edited
  image covers.
- **Next:** the coverage plan (`docs/vse/global_edit_plan.md`):
  1. fix the target semantics (critique's three changes);
  2. rung 0: the covered/uncovered split of the far-view glitter;
  3. RC-ArtiFixer.

## 3c. Rung 0 (2026-11-27 16:08, job 65365984, `s3/x1/coverage_x0eval`): far-view glitter is a supervision gap
- **Setup:** E = K0 + 64 accepted arc targets, warped onto the ORIGINAL model's depth.
- **Coverage of the far held-out cameras (45-133 deg from K0):** 60.6% of pixels.
- **Far glitter:** 67% of its pixels are covered; 79% counting "seen but the warp rejected".
- **Fit vs warp:** on covered far pixels the fitted fan matches the warped edited colour at only 19.6 dB. The warp
  itself already looks like a clean snowy table (`grid_far.jpg`).
- **Uncovered:** mainly the regions hidden behind the bulldozer and the far background. That is ArtiFixer's part.
- **Next:** rung 2, warp-only targets at every 4th training camera (never the held-out ones). Code is being written
  (`--warp_targets train`); arms follow.

## 3d. Rung 2 (2026-11-27 ~17:00): warp targets fix the covered part of the far views
Setup:
- fan fit from the S3 inputs plus `--warp_targets train`: edit set E (K0 + 48 fan targets) warped onto the ORIGINAL
  depth at every 4th (or 2nd) prior training camera;
- the held-out cameras are never targets;
- jobs 65369631/634/952, 65370169; side-by-side eval `s3/r2/r2_eval` (job 65370996).

| Arm | Key drop | Far PSNR vs warped edit (covered px) | Far glitter px (covered) | Far detail ratio / glitter share |
|---|---|---|---|---|
| base (no warp targets) | 0.33 dB | 19.59 dB | 306k (195k) | 0.407 / 5.78% |
| w_warp 0.25, p 0.2, stride 4 | -0.26 dB | 24.82 dB | 201k (96k) | 0.266 / 3.79% |
| **w_warp 1, p 0.3, stride 4** | **-0.29 dB** | **27.01 dB** | **176k (66k)** | **0.224 / 3.31%** |
| w_warp 1, p 0.3, stride 2, warp_seen 1 | -0.36 dB | 27.12 dB | 167k (67k) | 0.218 / 3.15% |
- **Result:** +7.4 dB on covered far pixels, and covered glitter down 66%.
- **Key:** improves slightly (a negative drop is better). L_fs is unchanged.
- **Default:** `w1` (`--warp_targets train --w_warp 1 --p_warp 0.3`). Stride 2 adds little.
- **What is left:** the regions hidden behind the bulldozer and its back faces (uncovered, ~110k px). That is rung 3:
  RC-ArtiFixer.
- **User (2026-11-27 evening):** w1s2 (stride 2, warp_seen 1) looks best; use it as the base. User hypothesis for the
  remaining glitter: Gaussians that should not be touched (behind the bulldozer, unseen by every edited view) get
  changed by a few tiny gradients (Adam takes ~full steps on them); proposed fixes: train only the base colour (no SH)
  and do not update rows with no real evidence (GS-Atoms blend-mass gating). Workflow wf_6e4e1c26-66e: CPU diagnosis,
  a no-refit GPU test (`vse_touch_diag.py`: reset the low-evidence-but-changed rows / reset or zero SH and re-render
  the far views) and training flags (`--sh_mode`, `--evidence_gate`).
- **User request (deliverable for every diffusion fine-tune step, rung 3+):** a video of 10 views showing how the
  model changes. `vse_video.py` now has:
  - `FIT_VIEWS=10 VIDEOS=fit_fan`: the fit replayed as a 2 x 5 render grid (K0, the middle H+ and U targets, 7
    held-out training cameras spread by angle up to ~130 deg);
  - `VIDEOS=views MODELS="before=... after=..."`: the same 10 views, one frame per model.

## 3e. Uncovered pixels + keep-loss / VisibleAdam (2026-11-27 evening)
**Uncovered pixels anchored to the original render** (`--warp_uncovered orig`, user idea): uncovered pixels of the
warp-target training cameras get the ORIGINAL GW render as target. Runs on top of w1s2: jobs 65376919/20, run dirs
`s3/r3/r3_unc05`, `s3/r3/r3_unc1`.

| Arm | Key drop | Far glitter px total (covered / seen-only / uncovered) | Far PSNR covered |
|---|---|---|---|
| w1s2 | -0.36 | 167k (67k / 25k / 100k) | 27.12 |
| + w_unc 0.5 | -0.49 | 150k (69k / 25k / 81k) | 27.04 |
| + w_unc 1 | -0.03 | 150k (70k / 26k / 80k) | 27.04 |
- Uncovered glitter is down 19%.
- The region behind the bulldozer now renders as the original placemat (clean, not yet edited). That is ArtiFixer's
  input later.
- Only 14% of the D0 pixels are trained as uncovered (29% are uncovered). The margin, discontinuities and S remove
  the rest.

**User ideas: keep-loss and VisibleAdam.** Both are new flags in `vse_s1.fit` / `beags/vse_anchor.py`:
- **`--lambda_keep` (`--keep_norm l1`):** pulls every row present at the fit start back to its start state:
  position in own-sigma units, log-scale, rotation, opacity logit, DC and SH. Adam normalises each row's TOTAL
  gradient, so weakly touched rows stay and only the rows the edit needs move.
- **`--vis_gate 0.1`:** VisibleAdam. A row is stepped only if it is in the view AND its mean transmittance there
  (`beags.visibility.phi_t`) is >= 0.1. Today's SparseGaussianAdam mask is radii > 0 OR any grad, which includes rows
  hidden behind the bulldozer. ViewAdam (GS-Atoms) was not used: -3..4 dB in their arms, and it would replace the
  lock-aware optimizer.
- **Arms on w1s2:** `s3/r4/r4_keep1`, `r4_keep10`, `r4_gate01`, `r4_keep1_gate01`. Then a streak eval over all of
  them: `s3/r4/r4_eval`.

**r4 results (jobs 65377160/169/182/316, streak eval `s3/r4/r4_eval` job 65377574; all on w1s2, WITHOUT --warp_uncovered):**

| Arm | Key drop | L_fs (bar 1%) | Far PSNR covered | Far glitter px (cov / seen / unc) | Rows | Born mass share |
|---|---|---|---|---|---|---|
| w1s2 | -0.36 | 0.5% | 27.12 | 167k (67k / 25k / 100k) | 925k | 0.52 |
| unc05 | -0.49 | 0.51% | 27.04 | 150k (69k / 25k / 81k) | 926k | 0.50 |
| keep1 | -0.58 | **1.16%** | **24.18** | 132k (58k / 20k / 74k) | 939k | 0.64 |
| keep10 | -0.51 | **1.40%** | **23.71** | 126k (57k / 19k / 69k) | 939k | 0.65 |
| gate 0.1 | 0.50 | **1.37%** | 26.52 | 139k (63k / 23k / 76k) | 933k | 0.55 |
| keep1 + gate | **2.03** | **2.03%** | 24.60 | 119k (55k / 19k / 64k) | 940k | 0.64 |
- **The keep-loss cuts glitter** (-21..-25%).
- **But it makes the edit worse** where edited images cover (-3 to -3.4 dB vs the warped edit), and it breaks L_fs.
- **Why:** existing rows are held, so the fit grows NEW rows to carry the edit:
  - +14k rows;
  - born mass share 0.52 -> 0.64;
  - more rows in front of the surface.
  So the penalty moves the edit onto newborn Gaussians instead of stopping wrong changes.
- **The transmittance gate alone:** little gain, +0.5 dB key drop, L_fs over the bar.
- **Next ideas** (not run):
  - keep weighted by (1 - evidence), so only rows the fit's views barely see are held;
  - keep together with densification limited to S;
  - keep on top of `--warp_uncovered orig`.

**User verdict (2026-11-27 ~19:45, on `r3_unc05/warp_eval_fan/grid_far.jpg`):** "way better", right direction.
- **What remains broken:** views outside the convex hull of the edit cameras.
- **Gate before the edit chain** (more keys / ArtiFixer / S4) starts: (1) a CLEAN edit where edited images cover,
  and (2) everything else kept clean, i.e. unchanged vs the original.
- **Measured as:** far PSNR vs the warped edit on covered pixels, and far PSNR vs the original render on uncovered
  pixels, also split inside / outside the edit cameras' hull.

## 3f. Fan-only round `s3_orig` (2026-11-27 night): no separate key fit
- **User decision:** the separate single-image key fit (S2) was a mistake. Every fan-fit arm above is rerun with
  `--fan_start orig`: ONE fit from the original GW (+ key seeds + fan seeds, key lockout, no Q0 lock, key colour lr
  0.01 with f_rest frozen, 5500 iterations = key 3000 + fan 2500).
- **One folder per arm:** `output/editing/vse/mip360_kitchen/s3_orig/<arm>/`. It holds `ARM.txt` (flags), `fan_fit/`,
  `metrics_fan.json`, `warp_eval_fan/` and `video/fit_fan_10views.mp4` (the fit itself recorded with `--record_views 10`,
  from the original kitchen to the end). Launcher: `slurm/launch_vse_orig.sh` (frozen code in `tmp_amazzucc/snap_orig`,
  feeder for the 4-job debug limit, job ids in `s3_orig/jobs.txt`).
- **Still from S2 (inputs, not the start):**
  - the VACE arcs, which were conditioned on K0 warped with the key-fit depth;
  - the X1 edit teacher and the E warp depth (key state);
  - the key-drop reference of 38.49 dB.
  Regenerating the arcs without S2 is a separate later arm.

**Results (2026-11-28 ~00:30; 26 arms, jobs in `s3_orig/jobs.txt`).** Key PSNR and L_fs are in-run. Clean, keep and
glitter come from ONE `vse_coverage` run over every from-original state (o_*) and every old key-start state (k_*), in
`s3_orig/_gate_all/metrics.json` (`_gate_all_v1` = the same without the last 2 arms). Far = 22 held-out cameras at
45-133 deg; the far columns are o (k).

| Arm | Key PSNR | L_fs | Far clean edit | Far keep clean | Far glitter |
|---|---|---|---|---|---|
| base | 33.8 | 0.63% | 20.3 (19.6) | 18.3 (19.1) | 398k (299k) |
| w1s2 | 34.6 | 0.49% | 23.9 (23.4) | 15.5 (17.7) | 257k (167k) |
| unc05 | 34.3 | 0.37% | 22.6 (22.4) | 24.5 (23.6) | 152k (150k) |
| unc1 | 35.2 | 0.31% | 22.5 (22.4) | 24.6 (23.7) | 153k (150k) |
| c_unc2 (w_unc 2) | 34.4 | 0.35% | 22.5 | 24.8 | 150k |
| c_unc1_pkey05_it8k | 36.7 | 0.39% | 22.6 | 24.6 | 161k |
| **c_unc2_pkey05_it8k** | **36.5** | **0.33%** | 22.5 | **24.9** | 158k |
| c_unc1_pkey05_it8k_kw4 | **38.35** | 0.46% | 22.5 | 24.5 | 181k |
| c_unc2_pkey05_it8k_kw4 | **38.46** | 0.45% | 22.4 | 24.7 | 179k |
| keep1 / keep10 | 28.2 / 25.9 | 1.6 / 2.2% | 22.2 / 22.1 | 16.0 / 16.6 | 79k / 69k |
| X1 (4 arms) / needle cap / aniso / seed1 / pkey05 alone | 27-35 | ≤0.6% | 19.7-20.4 | 18.4-19.1 | 400-470k |

- **The one-fit pipeline works** when uncovered pixels are anchored (`--warp_uncovered orig`). With that it is a little
  better than key-then-fan: keep clean +0.9 dB, clean edit +0.2 dB, same glitter. Without it, it is worse.
- **Supervision is everything:** the warp targets (clean edit 20 -> 22.5-24) plus uncovered anchoring (keep clean
  15-18 -> 24.5-24.8). The Gaussian constraints (X1, needle cap, aniso) add nothing; keep-loss and VisibleAdam hurt.
- **Key from the original:** 34-35 dB with the default `--arc_p_key 0.25`; 36.5-36.8 with 0.5; 38.35 with 0.5 +
  `--key_weight 4`, the old key fit's level, at -0.5 dB far clean edit and +15% glitter.
- **Recommended recipe (new default candidate):** `--fan_start orig --warp_targets train --w_warp 1 --p_warp 0.3
  --warp_stride 2 --warp_seen 1 --warp_uncovered orig --w_unc 2 --arc_p_key 0.5 --fan_iters_orig 8000`
  (`c_unc2_pkey05_it8k`); add `--key_weight 4` when the key must match exactly.
- **Still broken (visual):** far views show the bulldozer partly transparent and smeared, and the placemat behind it
  stays unedited (on purpose, uncovered). That is the RC-ArtiFixer step.
- **Results page:** the VSE artifact (section "one fit from the original kitchen"), with every arm's 10-view video.

## 3g. VSE v2 job 1: VACE sampler hooks on the stored U window (2026-11-28, jobs 65408765 + 65408766)
Plan: `docs/vse/vse_v2_plan.md` (DATENeRF-style loop on VACE, user's choice: VACE windows, not Qwen per view). Code
(new): `beags/vace_hooks.py`, `vace_probe.py` (one load, many arms), `vse_v2_probe.py` (build / score), `vse_xarc.py`,
`tests/test_vace_hooks.py` (25 pass, qwenedit env as a plain script), `slurm/vse_v2_probe.sh` (refuses the live repo).
`vace_edit.py pixels` got the hook flags (`docs/vse/vace_edit_hooks.patch`, applied; defaults byte-identical).
Output `output/editing/vse/mip360_kitchen/s3_orig/_v2_probe/U/` (`probe_table.md`, `grid_kept.jpg`, `grid_gen.jpg`).

| arm | kept (req mask) | all K (Kclass) | ring | pinned cells (k_drift) | XA vs H+ (low-pass) | g_edit |
|---|---|---|---|---|---|---|
| base0 (repro 99 dB = identical) | 34.07 | 29.32 | 23.39 | 37.03 | 18.34 (20.93) | 0.92 |
| base1 (seed 1) | 34.11 | 28.88 | 22.69 | 37.21 | 17.54 (19.70) | 0.91 |
| ceiling (VAE round trip) | 39.62 | 38.48 | 35.59 | 41.54 | - | - |
| V1 (x0-pin to the end) | 35.47 | 29.67 | 23.40 | 41.00 | 18.36 (20.97) | 0.93 |
| V1dn (DATENeRF release at σ 0.775) | 34.66 | 29.48 | 23.40 | 38.48 | 18.35 (20.96) | 0.93 |
| V2 (V1 + group masks) | **37.26** | **30.35** | 23.59 | 41.44 | 18.29 (20.79) | 0.92 |
| V4 (H+ frames as context) | 35.43 | 29.70 | 23.42 | 40.67 | 18.86 (21.88) | 0.95 |
| V5 (start σ 0.923 from the composite) | 35.73 | 30.40 | 24.27 | 41.02 | 14.70 (15.95) | **0.62** |

- **The pin works but buys little:** pinned cells reach the VAE limit (41.0 vs 41.5 dB); kept +1.4 dB (V1), +3.2 dB
  with group masks (V2). Seams (ring) do not move: the ring cells are never pinned. Paste-back already makes K exact
  in the targets, so the fit-level gain is expected to be small.
- **DATENeRF's release (V1dn) adds nothing at the VACE level** (between base0 and V1 on every number).
- **Cross-arc disagreement is sampling variance:** two seeds of the same arc agree on G at 17.0 dB (low-pass 19.8),
  H+ vs U at 18.3 dB. V4's +0.9 dB low-pass XA is inside the seed spread (bar 2.5 dB) and shows ghost shapes in the
  grid. So generated content can only be made consistent by COPYING it (V3: arcs one after another, DATENeRF Alg. 1).
- **V5 is rejected:** G stays half unedited (g_edit 0.62: brown wood, ghost bulldozer in the grid).
- **Next:** V2 = the VACE default for later windows; V3 (sequential fan) needs `vse_s3.py` / `vse_s3.sh` edits, held by
  session -37 until it pings "corrections landed".

## 3h. V3 sequential fan smoke (2026-11-28, jobs 65412242/3 render+VACE+MoGe, 65412633/62 fit; snapshot snap_v3)
`--fan_sources seq --fan_seq U` (U's K from K0 + H+'s 16 stored targets) vs `v3_ctrl` (K0 only); both `--cov_depth d0
--k_colour warp`, V2 VACE hooks, recipe c_unc2_pkey05_it8k. Dirs `output/editing/vse/mip360_kitchen/s3_orig/v3_{seq,ctrl}`
(10-view videos in `video/`, grid `v3_seq/grid_seq_vs_ctrl_U.jpg`).

| | key PSNR | U replay | H+ replay | far covered | far clean edit | far glitter | L_fs |
|---|---|---|---|---|---|---|---|
| v3_ctrl | 36.29 | 27.36 | 26.39 | 0.573 | 26.10 | 150.3k | 0.31% |
| v3_seq | 36.68 | 28.10 | 26.67 | 0.575 | 25.94 | 150.9k | 0.29% |

- **Copying works but covers little:** only 5.6% of U's pixels come from H+ (table edges); the holes behind the
  bulldozer stay generated because U (up) and H+ (sideways) disocclude different regions. U replay +0.7 dB, key +0.4,
  far numbers unchanged (inside the 0.2-0.5 dB fit noise). The far failure (transparent bulldozer back, grey
  placemat) is unchanged in the video: it needs windows that reach the far sector (V6).

## 3i. V6 far chain windows smoke (2026-11-28 14:05, snapshot snap_v6; RUNNING)
Spec: scratchpad `v6/V6_SPEC_final.md` (copy of the key facts here). Run dir
`output/editing/vse/mip360_kitchen/s3_orig/v6_ctrl` (fan = v3_ctrl). Each window is an 81-frame VACE arc whose K pixels
come from every edited image so far (K0 + fan + earlier windows), frame 0 = the parent's stored target
(`--chain_frame0 target`), cell priority = fewest hops from K0 (`--chain_priority hop`), V2 hooks
(`VACE_EXTRA="--pin x0 --pin_erode 1 --pin_cells group --mask_mode group"`).
- Geometry: each 25° window advances about 19° of accepted cameras; far cameras sit lower (el 10.8-42.8°); 1 of 22 far
  cameras is within 30° of an edited image today; all 22 need about 6 windows right + 7 left.
- Smoke: j1 C1 (65419491) → j2 C1m (65419492) → j3 C2 → j4 `STAGE=refit_all` (one fit from the original over K0 +
  fan + chain targets) → 2 coverage jobs (E_new, E_old `--arcs H+,H-,U`). Expected far covered 0.61 → 0.65-0.68.
- Full 13-14 window run needs the user's yes (normal QoS).
- **C1 result (job 65419491, 13:39 min): the bulldozer is a G hole from frame 1 on** (`grid_window_C1.jpg`), although
  frame 1 is ~0.3° from H+ frame 61, whose stored target is a source. Group masks turn the fragmented G into one blob,
  VACE paints a snow mound, paste-back gives the pale ghost bulldozer. Depth hole share is only 0.4-1.2%. Leading
  suspect: `target_source`'s H+ rule drops H+ pixels inside S at D0, so only K0 (~50° away) can supply the bulldozer.
  C2 (65420795) cancelled; C1m (65419492) left running as a control. Diagnosis workflow wf_2c821ec7-30b (GPU per-source
  validity, `_v6_diag/`).
- **C1m control (job 65419492, 17 min, parent H-, 65 sources incl. C1):** the bulldozer is again mostly G (K owner
  black), although the H+ rule does not apply to H- targets, so that rule cannot be the whole cause. VACE kept a yellow,
  snow-topped bulldozer here (better than C1), but the paste-back is still partly pale. K share 0.81 → 0.62.
- **Cause (diagnosis job 65421141 + CPU replication, `_v6_diag/diag.json`):** the frame's target depth Dt takes the
  nearest edit surface over all 49 sources, including each fan target's own MoGe D_hat on its VACE-generated pixels
  (77% of the extra edit-depth pixels on the body; mostly H- and U snow). It sits 8-10% in front of the body, so every
  source fails the z test there. Dt = D0 makes 81-91% of the hole valid; the H+ rule off only 2-3%. Body G frames 1/64:
  0.214/0.426 as run, 0.102/0.239 with own D_hat dropped (CPU). Then 8 px B ring + g_dilate + group OR still put 80-96%
  of the body in the VACE mask, hence `--chain_keep_k`. Fix built in `tmp_amazzucc/snap_v6b` (d1 owns the live file),
  arms v6_dtown (drop) and v6_dtkk (drop + keep_k), chain_render-only first.
- V6b built + reviewed (patch `tmp_amazzucc/snap_v6b/v6b.patch`; keep = byte-identical on real C1 data). Finding: under
  `--mask_mode group` VACE rebuilt masks from cls and ignored render_arc's keep_k; fixed in vace_probe.group_masks. With
  keep_k, body share in the generate mask (today's cls) f1 0.711 → 0.494, f64 0.957 → 0.784. Arm B C1 full window =
  job 65426029 (16:05).
- **V6b arm B result (job 65426029, 13:17 min, run dir v6_dtkk):** the ghost bulldozer is gone. Stored targets keep a
  solid yellow, snow-dusted bulldozer in frames 1-33; pale streaks remain on the back of the cab in frames 49-61
  (`v6_dtkk/compare_C1_before_after.jpg`, `grid_window_C1.jpg`). K share per frame 1/21/41/61: 0.866/0.743/0.676/0.624
  (v6_ctrl 0.826/0.706/0.636/0.579); G 0.040/0.115/0.172/0.218 (v6_ctrl 0.065/0.149/0.214/0.269). The body core is
  still G (VACE now fills it coherently because K context stays visible).
- **V6b C1m (job 65427388, 16 min):** K 0.89/0.77/0.72/0.68 at frames 1/21/41/61 (v6_ctrl 0.81/0.70/0.66/0.62), G
  0.035 → 0.182 (v6_ctrl 0.084 → 0.239). Bulldozer solid and more detailed (`compare_C1m_before_after.jpg`). New small
  artifacts: dark specks at the cab top, brown/orange patches on the bulldozer's left side (frames 33-61) and an
  original-placemat-coloured patch at the bottom-right edge of frame 61 (unedited colour leaking; check in the refit).
  C2 = 65427390, refit_all = 65428331 (afterok chain).
- **V6b C2 (job 65427390, parent C1):** K 0.81/0.68/0.62/0.58, G 0.094 → 0.255. The bulldozer's rear half is pale
  again (`v6_dtkk/grid_C2_targets.jpg`), but now the pale content arrives AS K: it is warped from earlier targets whose
  rear was already pale, so keep_k preserves it. A 2D warp cannot tell a ghost from content; GSI's alpha-deficit /
  see-through gates are meant for exactly this. Also: VACE turned the green toy at the top left into a brown snowy object.
- **V6b refit_all (job 65428331, 15:53 min; `v6_dtkk/compare_far_before_after.jpg`, `video/fit_refit_all_10views.mp4`):**
  - Renders, far cameras: the grey placemat holes mostly turn to snow at 79-110°; the bulldozer is still glassy at
    79-98°; NEW orange-brown streaks (wood colour) at 48°, 79°, 110°, 117°, and in held-out DSCF0766/0849.
  - Numbers (context only): far covered share 0.573 → 0.679 (E_new, above the 0.65-0.68 forecast); far glitter
    150k → 179k px (worse); K0 replay drop 2.47 dB (key bar 0.3 fails); C1 / C2 VACE kept PSNR < 30 (keep_k lowers
    this report-only number, see V6b fixer note).
  - Verdict: DATENeRF windows add coverage and remove some holes, but copy ghosts forward (C2) and do not make the
    bulldozer opaque. Next = GSI (state-gated K), same windows.

## 3j. User direction 2026-11-28 ~15:45: PSNR is not the metric; GSI (Gaussian-state inpainting)
Plan `docs/vse/gsi_plan.md` (sweep `docs/vse/gsi_sweep.json`, 65 papers). The fit's per-Gaussian edit state (the edit lobe)
is rendered into each new frame → K / SK / G; render replaces the 2D warp; VACE pins K to the end, SK until σ 0.775;
metrics M1-M4 (no PSNR in decisions). Closest SOTA: FreeFix 2601.20857, GaussVideoDreamer 2504.10001, VidSplat
2605.11424, GEN3C 2503.03751. Honest limit: far views have no edited evidence, so GSI makes stepping outward safer and
cheaper but does not fix them alone. Phase 1 built in `tmp_amazzucc/snap_gsi` (workflow wf_4793c24c-e6d; port with
`gsi_only.patch`; launcher `slurm/vse_gsi.sh` STAGE=gsi0|j2).
- **J1 = GSI-0 (job 65431090, 5:38 min; `s3_orig/gsi0/grid_gsi0_{C1,C1m,eval}.jpg`, `gsi0.json`):** lobe on the
  v6_ctrl fan fit over K0 + 48 fan + 107 warp targets: build 6 s, classification 0.09 s/frame (7 s per window vs
  ~375 s for the warp). C1: the bulldozer the warp left as G is now K or SK (99.9% of the warp's non-K pixels in the
  crop); K share frames 1-20 GSI 0.739 vs warp 0.758. rho_low 0.006, shell leakage 0. v-bar K 0.94 / SK 0.59.
  **Weak spot:** the see-through gate fires as often on the ORIGINAL model (1.48%) as on the fit (1.42%), so it is
  noise; the glassy bulldozer in far eval views (82-133°) is SK, not G: its Gaussians are opaque but washed-out in
  colour, so neither alpha nor depth gate sees it. SK lets VACE repaint it after σ 0.775 (J2 tests whether it does).
- **J2 (job 65431091, 16 min; `s3_orig/gsi_c1/j2/m3_frames/grid_frames.jpg`, `j2_table.md`):** C1, same seed as v6_ctrl.
  All three GSI arms give a solid, detailed, snow-covered bulldozer in every frame; the warp window (v6_ctrl) gives
  the washed-out mound. M3 (1 - DINO cosine across frames, lower = more consistent): GSI-R 0.062, GSI-3 0.068, GSI-3r
  0.069, v6_ctrl 0.075. SK held to σ 0.775 (GSI-3) keeps VACE close to the render on SK ("SK off render" 0.19 vs 0.54
  for GSI-R) with no visible gain. **GSI-3/3r defect:** the `render_depth` hole paints image borders with no fit
  geometry (D1 = 0) black and VACE keeps them black; GSI-R (hole = depth) fills them. **Winner: GSI-R.**
- **GSI chain (2026-11-28 18:31, run dir `s3_orig/gsi_chain`, a copy of v6_ctrl's fan):** C1 → C1m → C2 → refit_all
  with `--window_k_source render` (each window's lobe = K0 + fan + warp targets + earlier windows' targets, classified
  on the fan fit) and GSI-R VACE (`--pin x0 --pin_erode 1 --pin_cells group --mask_mode group --g_dilate 0`, hole depth).
  Start rule / acceptance count K only (SK is regenerated under GSI-R). Jobs C1 65434810, C1m 65434811; C2 and refit via
  `tmp_amazzucc/gsi_chain_submit.sh {C2|refit} <afterok-id>`. Round 2 option: `--gsi_state refit_all` for C2m, C3, ...
  User authorised autonomous work until 2026-11-29 03:00; 01:00-03:00 = videos of the most promising approaches.
- **GSI windows done:** C1 65434810 (9:36), C1m 65434811 (9:39), C2 65435481 (7:39), about 40% faster than the warp
  windows. K share frames 1/61: C1 0.763/0.658, C1m 0.751/0.619, C2 0.676/0.621; G stays low (≤ 0.15) because SK
  takes the unsettled part. Visual (`gsi_chain/compare_{C1m,C2}_warp_vs_gsi.jpg`): the bulldozer is solid in every
  window; in C2 the warp's pale rear is gone. refit_all = 65436674 (submitted 18:59 after a session restart).
- **GSI round-1 refit (65436674, 16:17 min; backed up in `gsi_chain/round1/`, `compare_far_4way.jpg`):** vs the V6b
  warp-chain refit: fewer orange-brown streaks, K0 replay drop 1.13 dB (V6b 2.47), far glitter 165k px (V6b 179k,
  fan 150k), far covered share 0.697 (V6b 0.679). Still glassy bulldozer at 79-133° in every fit: windows reach only
  ~50° from K0. **Round 2** in `gsi_chain_r2` (a copy): C2m, C3, C3m with `--gsi_state refit_all`, then refit_all;
  helper `tmp_amazzucc/gsi_r2_submit.sh`.
- **Round 2 windows:** C2m 65438357 (10:02; K 0.755 → 0.635, G ≤ 0.08), C3 65438358 (K 0.752 → 0.701, G ≤ 0.09),
  C3m 65439806; refit queued afterok C3m. Low G because the round-1 refit already settles most of each window.
- **Fit comparison M1-M4 (job 65439553, `s3_orig/compare/metrics/{compare_table.md, per_angle.png,
  grid_far_labels.jpg}`; original / fan / v6b_refit / gsi_refit r1):** the metrics do NOT separate the fits. M2 ≈ 0.997
  for all (the glassy bulldozer is opaque); M3 far 0.206 (original floor) / 0.234 / 0.238 / 0.246; M4 far 0.119 / 0.113
  / 0.117. M1 far K = 0 for all (no warp targets in E; gsi_refit fell back to shared E because the round1/ backup has
  no targets dir) - M1 is not usable as run. **Label renders** show the far bulldozer silvery / metallic with blue,
  green, purple floaters in every edited fit: hypothesis = higher SH bands fitted to white snow from front views
  extrapolate as silver from behind. Render-only DC-vs-full-SH test being built (workflow wf_de9914ec-596).
- **SH diagnosis (job 65440498, `s3_orig/compare/sh_diag/{sh_diag.md, grid_sh_label1.jpg}`): hypothesis REFUTED.**
  DC-only renders look the same as full; |full − DC| on the bulldozer is 0.022-0.031 at every angle, the same as the
  original model (0.03); the fits never changed SH bands 1-3 (d_view vs G0 = 0.000; feature_rest lr is 1/20 of DC).
  The silver look is the base colour (DC) + geometry: bulldozer DC went from yellow (0.48, 0.40, 0.17) to pale
  (0.55, 0.53, 0.40), whitened by front-view snow; the edit lobe of label-1 edit-supervised rows covers 0.00 of every
  far camera (coverage gap, not view-dependence). Also visible: blue-white haze of label-1 Gaussians around the
  bulldozer in every edited fit. => only edited supervision from the far side (round 2+ windows) can fix it.
- **GSI round-2 refit (65440374, 17:28 min, needs `FROM=refit_all_fit` because refit_all refuses to replace a fit
  made on other windows; `gsi_chain_r2/compare_far_5way.jpg`):** 6 windows. Far covered share 0.765 (r1 0.697, V6b
  0.679); the grey placemat holes at 79-133° are gone; the bulldozer is more yellow and solid at 110-133°. Left:
  brown-orange smears at the bulldozer base (uncovered original wood), far glitter 194k px (r1 165k), E_old far keeps
  dropping vs fan (22.7 vs 26.1 dB: expected, those pixels are now edited by new windows). Round 3 = `gsi_chain_r3`
  (copy of r2): C4, C4m, C5, C5m on the r2 refit, helper `tmp_amazzucc/gsi_r3_submit.sh`.
- **Rounds compare (job 65444861, `compare/metrics_rounds/compare_table.md`, own E per fit):** M1 settled share grows
  outward with each GSI round: 45-70° 0.019 (r1) → 0.412 (r2), far 0.003 → 0.075; fan / v6b stay 0 (their E has no
  far-side window). M3 far (lower = consistent; original 0.206): fan 0.234, v6b 0.238, r1 0.246, r2 0.252 — each round
  adds a little cross-view inconsistency (the glitter count agrees). M2, M4 flat. Round 3 = C4, C4m, C5, C5m
  (65442063/64, 65442779, 65443566; K at frame 1 ≈ 0.79, G ≤ 0.09), refit 65444284.
- **GSI round-3 refit (65444284, 18:58 min; `gsi_chain_r3/compare_far_rounds.jpg`):** 10 windows, far covered 0.853,
  far glitter 214k px. The far side of the bulldozer is yellower and more solid at 98-133°. NEW: brown/rust patches
  under the bulldozer grow each round, purple/green glow blobs in the far background. Cause seen in
  `gsi_chain_r3/grid_window_C5.jpg`: the glassy body and the brown patch are K (settled) in the round-3 windows, so
  wrong-but-settled content is pinned and copied forward (error lock-in). v-bar (agreement) is low exactly there.
  Fix in progress: `--gsi_v_min` agreement gate on K (workflow wf_b7d5e67b-d30), round 3b in `gsi_chain_r3b`.
- **Agreement gate (`--gsi_v_min 0.5 --gsi_v_cov_min 0.5`, snap_gsi vse_s3.gsi_classes, chain windows only, recorded in
  chain_render only while on; calibration `gsi_chain_r3/vgate_calib/`):** on stored round-3 maps it flips to SK ~87% of
  the brown patch's K, ~47-70% of the glassy body's K, 2-8% of clean-snow K. Limit: content the targets agree on
  (v-bar high) stays pinned even if wrong. C5m start K drops to ~0.60 (fallback to an earlier parent frame), C4m / C5m
  lose 3 late frames to acceptance. Round 3b (`gsi_chain_r3b`, copy of r2): C4 65448585, then
  `tmp_amazzucc/r3b_driver.sh` submits C4m, C5, C5m, refit one at a time (d1 holds 3 debug jobs; 4 per user).
  r3b C4 (done 22:15): K 0.663 → 0.607 (r3 0.785 → 0.707), v_gate ~35k px per frame, all 16 frames accepted;
  `gsi_chain_r3b/compare_C4_gate.jpg`: the bulldozer body is yellow and structured in frames 33-61 where r3 pinned
  white mush; the bucket stays pale.
- **Round-3b refit (65451156, done 23:05; `gsi_chain_r3b/compare_far_gate.jpg`): BEST SO FAR.** vs round 3: the brown
  patches under the bulldozer at 98-133° are mostly gone, the purple / green background glow mostly gone, the
  bulldozer as yellow. Numbers: far covered 0.850, far glitter 237k px (r3 214k: the glitter count does not track the
  visible cleanup), E_old far 22.09 dB. Round 4 (`gsi_chain_r4`, copy of r3b): C6 65453177, C6m, C7m, refit with the
  gate via `tmp_amazzucc/r4_driver.sh`.
- **Video page (00:30): https://claude.ai/artifact/EcCyz1kCkPkfWJSfqDAUJR** (private): main orbit original / fan /
  V6b / GSI r3b, GSI rounds orbit, label renders, C1 / C2 / C4 window videos, far stills, numbers table. Page source
  scratchpad `vse_page/index.html`; assets copied in `s3_orig/compare/videos/page_assets/`. Haze-guard workflow
  wf_114ddcb5-280 (diagnosis + guard code in snap_gsi; round 4b prepared in `gsi_chain_r4b` but NOT run: 01:00 switch
  to videos). Version 3 of the page (01:10) adds the 10-view replay of v3_ctrl / V6b / r3b / r4
  (`compare/videos/replay/replay_4fits.mp4`) and a 480-frame far orbit (`compare/videos/far_orbit_row_hq.mp4`).
  Written index of every video: `s3_orig/compare/videos/INDEX.md`. Session bea-gs-gwrap-16 (= d1 after a restart) took
  and released a vse_s3.py window tonight for p2_* fixes only (p2_eval depth-drift share, start-render region masks,
  LEGACY_FLAGS p2_fit entry): rebase the V6b / GSI port on that.
- **CORRECTION 00:25: round 4 is NOT the best — round 3b is.** Round 4's 10-view replay
  (`gsi_chain_r4/video/still_fit_refit_all_10views_00405.jpg`) shows a white haze floater that washes out held-out
  DSCF0666 (31°) entirely, white haze bands across the U / H+ views and a faded K0 bulldozer: K0 replay 25.38 dB
  (drop 13.1 dB). r3b's replay is clean at all 10 views, K0 36.22 dB (drop 2.3). Round 3 (no gate) had a 7.4 dB K0
  drop: its replay shows the same failure (pink haze washing out DSCF0666 at 31°, coloured glow in the U / H+ views,
  K0 31.08 dB). **Haze diagnosis (workflow wf_114ddcb5-280, `gsi_chain_r4/haze_diag/`; supersedes my earlier
  guesses "the gate removed it" and "generated background at MoGe depth"):** a runaway densify lineage in refit_all.
  Repeated splits of ONE original Gaussian (lineage 377476) become flat white sheets (smallest scale ~0.002, longest
  0.4-2.2, opacity 0.3-0.6) 0.4-0.55 units in front of train cameras DSCF0666-0673, born at iterations 3200-5300 and
  turning opaque at 7000-7500, after the last prune (final_prune_at 6400), so nothing removes them. K0 trace: r4
  36.0 dB at 6800 → 25 dB by 7460. Seeds (0 in the cluster), D_hat (r4 windows have FEWER near D_hat pixels than r3b)
  and the window cameras are ruled out. The same lineage runs away in r3 and r4 but not in r3b with the same seed:
  r3b being clean is partly luck, not the gate. Guard built (snap_gsi vse_s1/s2/s3 + tests/test_growth_cap.py,
  `--growth_cap 15`: prune newborn rows grown > 15× their birth scale, every densify step incl. the repair
  iterations; r3b final state loses 4 rows, r4 the 5 main DSCF0666 coverers). Round 4b prepared, NOT run:
  `cd tmp_amazzucc; bash gsi_r4b_submit.sh C6` then `bash r4b_driver.sh <id>`. Better first test (cheaper): rerun
  only round 4's refit with `--growth_cap 15` (needs a copy of gsi_chain_r4 + FROM=refit_all_fit). Session
  bea-gs-gwrap-16 checked its own G3 states (it1b k1_fit, P2c-r3 p2_fit): 0 newborn rows beyond 10× birth scale,
  because its FV bundle runs a trust box + scale-shrink cap + newborn-only prune/split; its fog curtain is a different
  thing. Alternative to the growth cap: reuse that FV bundle in refit_all. Lesson: the far-camera grid alone hides near-camera floaters: always read
  the 10-view replay and the K0 drop before calling a fit best.
- **Round-4 refit (65455770, done 2026-11-29 00:11; `gsi_chain_r4/compare_far_r4.jpg`): far views best, but REJECTED (above).** 13 windows (right
  C1-C6, left C1m-C7m = the spec's full far coverage). Far covered 0.880, far glitter 231k px, E_old far 21.3 dB
  (falls each round: those pixels are now edited). At 110° the bulldozer is solid yellow with snow on top for the
  first time; 117-133° as good as r3b; brown smear left only at 110°; light streaks in the 110° background.
  Final orbit videos: 65457020 (original / fan / v6b_refit / gsi_r4 + labels, tag final_main4), 65457023 (gsi_r1 /
  r2 / r3b / r4, tag final_gsi_rounds).
- **Videos (01:00 deliverable, started early on idle GPU, frozen copy `tmp_amazzucc/snap_vid`):** orbit jobs 65446263
  (original / fan / v6b_refit / gsi_r3, + label renders) and 65446264 (original / gsi_r1 / gsi_r2 / gsi_r3) →
  `s3_orig/compare/videos/`. Window videos C1, C1m, C2 (warp vs GSI) already there.
- First compare attempt 65439334 failed: `_own_targets` put `None` in frame 0 of a window camera list; fixed in
  snap_gsi `vse_gsi_metrics.py` (frame 0 is a real camera), test updated, 45 pass.

## 4. Lessons (cost GPU runs to learn)
- **K pixels come from the WARPED key** (`k_source warp`), not from coverage of anchored Gaussians.
  - Q0 is the lock set, not the keep set.
  - Coverage-K gave 0-27% K, and VACE then generated everything.
- **Key fit colour learning rate:**
  - It needs colour lr about 0.01, 3000 iterations, f_rest frozen, and the last prune at 80% of the fit with repair after it.
  - The default lr 0.0013 gave 17.7 dB; this setting gives 38.5 dB.
- **Depth hole vs grey hole:** the depth hole keeps VACE on the arc pose; the grey hole drifts and zooms.
- **MoGe sigma:** measure it per depth band on near pixels and detrend. Otherwise the far background inflates it 7×.
- **Key drop sources:**
  - VACE colour on pixels the key already sees (B ring, seen G). This affects both the photo loss and L_mv (NCC on `original_image`), so weight-0 pixels must hold the anchor colour.
  - Pruning key Gaussians.
  - Too few key draws: an H+-only fit drops 1-2 dB, while the joint fan fit with more key draws drops 0.37.
  - Run-to-run noise is about 0.2 dB. Seeds, L_mv and lr warm-up are NOT the cause (diag arms in `s3/x1/render/diag/`).
- **Scene loading race:** every Scene load rewrites `points3D.ply`, so two jobs that start together can crash. VSE loaders use `beags/vse_io.robust_colmap_io`.
- **Run GPU jobs from a frozen code copy** (rsync `gaussian_wrapping`+`slurm` to `/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_*`, symlink `output` and `logs`). Then edits made during the run cannot reach the job.

## 5. Code map
- **VACE harness:**
  - `vace_edit.py`: `keyframe`, `window`, `orbit`, `pixels` with several `--request`, one model load.
  - `vace_worker.py`: used only by the seq implementation.
  - `slurm/vace_{smoke,run}.sh`.
  - Weights: `/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-{1.3B,14B}-diffusers`. 1.3B: 25 GB GPU, 150 s load, 175 s per 81-frame window.
- **Core GW code:**
  - `vse_s1.py`: `fit`, `evaluate`, `prune_step` with `prune_hook`, `groups=`, `budget_rows`.
  - `beags/vse_anchor.py`: locks, masked optimizer.
  - `beags/vse_geom.py`: teacher, L_fs/L_far/L_front, veto, SupportGrid, `extent_points`.
  - `beags/vse_masks.py`: warp_key, warp_multi, K/G/B, latent masks, paste_back, align_key, gen_weight_map.
  - `vse_moge.py`: MoGe in the artifixer env.
- **Steps:**
  - `vse_s2.py` + `slurm/vse_s2.sh` (`HOLE`, `KSRC`, `REUSE`, `FROM`).
  - `vse_s3.py` + `slurm/vse_s3.sh` (`STAGE=fan|chain`, `KCOL`, `FROM`, `EXTRA`).
  - Flag records in `<run>/args/` with `check_args`; changing a flag reruns from the step that owns it.
  - `LEGACY_FLAGS` in `vse_s3.py`.
- **Videos:** `vse_video.py` + `slurm/vse_video.sh` (`RUN`, `VIDEOS`, `PROGRESS`): orbit, per-arc and fit-replay mp4s
  in `<run>/../video_<run name>/` (S3 final: `s3/videos/video_render_x0eval`, job 65355257, about 10 min). Page:
  https://claude.ai/artifact/RLNo6mzxHVEMVSY74sG8Tv
- **A second, independent S3 implementation:** `vse_s3_seq.py`, `slurm/vse_s3_seq.sh`, `tests/test_vse_s3_seq.py`.
  - It was made by a duplicate workflow.
  - Sequential fits per arc; its key-drop fix is `--w_b_valid 0` only.
  - Reviewed and fixed, never run on the GPU. Backup only; it can be deleted if unused.
- **Tests:** `tests/test_vse.py`, `test_vse_s2.py`, `test_vse_s3.py`, `test_vse_s3_seq.py`. Run them one file at a time (login node: 600 s CPU limit):
  `source slurm/common.sh && PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH timeout 550 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/<file>.py`.
  - Last state: 39/1skip, 25/2skip, 19, 11 passed.
- **Notes:** `docs/vse/s3_notes_parallel_impl.md` has the diagnoses and all review rounds.
- **Envs:**
  - GW: `slurm/common.sh` `$PY`.
  - qwenedit: `/leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python` with `PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1`.
  - artifixer (MoGe): `/leonardo_scratch/fast/IscrC_EditGS/envs/artifixer/bin/python`.

## 6. Commands
Rerun the S3 fan from the fit, plus the chain (VACE/MoGe/render reused), from a fresh snapshot:
```
REPO=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap
SNAP=/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_s3_next; rm -rf $SNAP; mkdir -p $SNAP
rsync -a --exclude __pycache__ $REPO/gaussian_wrapping $REPO/slurm $SNAP/ && ln -s $REPO/output $SNAP/output && ln -s $REPO/logs $SNAP/logs
cd $SNAP && jid=$(sbatch --parsable -A IscrC_P2R-GS --export=ALL,STAGE=fan,FROM=fan_fit,EXTRA="--extent_veto_final 0" slurm/vse_s3.sh)
sbatch -A IscrC_P2R-GS --dependency=afterok:$jid --export=ALL,STAGE=chain slurm/vse_s3.sh
```
- `sbatch --export` splits on commas; join several EXTRA flags with spaces inside the quotes.
- Debug QoS: 30 min, at most 4 queued jobs.
- `--extent_veto_sigma 0` turns X1 off, which gives the pre-X1 behaviour.

## 7. Rules that apply
- **Every version / arm gets the 10-camera fit replay video** (user, 2026-11-27): `slurm/vse_video.sh` VIDEOS=fit_fan
  FIT_VIEWS=10 RUN=<arm> EXTRA=<arm flags> OUT=<s3>/video_<arm>, same code snapshot as the arm.
- Ask the user before a full 360° run or a 14B run.
- Smoke runs on the debug QoS are OK.
- SLURM account `IscrC_P2R-GS`.
- `--data_device cpu`.
- Grids: at least 5 views with a title on every column, and keep renders of every intermediate step.
- New codes go into `GLOSSARY.md`.
- Commit only when asked. All VSE files are uncommitted.
