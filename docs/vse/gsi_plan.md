# Gaussian-state inpainting for VSE (GSI): plan

Date 2026-11-28. Scene: mip360 kitchen, edit "make it snowy". Builds on the live repo (read-only check of
`beags/edit_lobe.py`, `beags/vace_hooks.py`, `vse_s3.py:render_arc`). New codes are listed at the end and must go into
`GLOSSARY.md` before they are shown to the user.

## Summary

1. After each fit, every Gaussian already carries an "edit state" in our code (the edit lobe): how much trusted edited
   supervision it got, from which directions, and how well it fits the targets. VSE windows have never used it.
2. We render that state into each new window and split every pixel into three classes: **K** (settled: keep the fit's
   render), **SK** (covered but not settled: show VACE the render, hold it only early in sampling) and **G** (empty: generate).
3. The fit's own render replaces the brittle multi-source 2D warp. Occlusion is resolved once by the rasteriser, so one
   target's generated snow can no longer block the bulldozer, and window setup goes from about 6 min to about 30 s.
4. PSNR is not used for any keep or accept decision. Acceptance uses edit strength (CLIP gain), transparency (alpha density)
   and cross-view feature consistency through our own depth, always read together with renders.
5. Honest limit: far views (100-133 deg) have no edited evidence, so the state marks them G. This method does not fix them
   alone; it makes each step outward cheaper and safer, and far views are reached by stepping out from settled content.

## Judgement of the two designs

Scores 1-5 (5 = best; for risk and cost, 5 = low risk / low cost).

| Criterion | Design A (minimal, "RK") | Design B (strong, "GSI") |
|---|---|---|
| Fidelity to the user idea | 3.5. State decides keep, render conditions SK. "Agreement" is only r_i, a fit-vs-target RGB residual: close to the PSNR-style signal the user rejects | 4.5. Adds target-vs-target colour agreement v_i, per-pixel trust tau, geometry certainty g_i and settledness-weighted stiffness: all from 3D state |
| Literature support | 4. FreeFix (rendered per-Gaussian certainty as x0 mask), GaussVideoDreamer and VidSplat (graded release), GEN3C (render beats warp fusion, 24.08 vs 21.81 dB) | 4. Same, plus VISTA/PRIMU agreement, GaussianEditor HGS. The extra pieces are less tested on video models |
| Risk | 4. Mostly wiring of measured parts | 2.5. v_i may mark all VACE content as disagreed (XA equals the seed floor); its mesh-depth gate rejects added snow (see below); stiffness arm repeats a family that lost every time so far |
| Cost | 5. About 8-10 h | 2. About 36 h |
| Training-free VACE compatibility | 4. Nested `install_x0_pin`; needs a reverse-undo check | 4. Release map with UniPC restarts per level; same check |

Problems found in the designs (skeptical pass):

- **Both** leave the main complaint (far-view ghosting) to ordering. That is correct and has to be said to the user up front.
- **B's mesh-depth gate** `|D - D_mesh|/D <= 0.05` uses the ORIGINAL GW mesh. Added snow sits in front of that mesh, so the
  gate would reject exactly the edited geometry. Fix: one-sided test. Reject only when the render depth lies BEHIND the
  original surface, `D > D_mesh * (1 + 0.05)`: that is what a see-through bulldozer looks like. Snow in front passes.
- **B's agreement term**: plain colour variance across targets is never zero for VACE content, because windows differ by
  sampling noise (the measured XA = seed floor). Calibrating v0 at the median would fail half the rows by construction.
  Fix: subtract the measured seed-floor variance, `v_i = exp(-max(0, Var_i - Var_floor) / v0)`, and use it as a diagnostic
  in GSI-0 before it is allowed to gate K.
- **A's residual bar** r <= q90 on frame 0 is a per-window reference; fine as a gate, but it is an RGB fit residual. Keep
  it, aggregated per Gaussian, and add v_i only if it separates.
- **Single-cone lobe** (both): rho ~ sin(phi)/phi, 0.64 at +-90 deg, 0.31 at +-133 deg. As windows wrap around, well
  covered rows lose confidence and flip to G: the method degrades as it succeeds. Log `rho_low_share` every build; the
  fallback is an edit-mass-weighted direction field in SH degree 2 (PRIMU* style, mass-weighted mean, not GAVIS's union,
  which saturated).
- **Trust weights tau** (B): in `build_lobe` the mass enters c_i(d) only through mu/rho and the `min_px` cut (`render_maps`
  renders c*eN / alpha). So tau = 0.5 for generated pixels mostly matters near `min_px` and in the cone direction. Worth
  having (cheap), but it is not a strong "needs two windows to settle" rule.
- **Render pinning vs clean pinning**: V1 > V1dn (35.47 vs 34.66 dB) was measured with clean warped K. Rendered K carries
  floaters and blur; VidSplat (pin to the end: FVD 241 vs 114 with a late release) and ViewExtrapolator predict a late
  release is needed. Must be an arm, not a default.
- **Optimizer-side protection** (A's arm F, B's GSI-F) lost every time it was tried (G1: gates -4.6 dB vs replay +0.07 dB;
  s3_orig keep and VisibleAdam about -3 dB edit). Defer it until supervision alone is shown to forget.

**Verdict:** build Design A's core now, with four pieces taken from B: per-pixel trust tau in the lobe, the one-sided
depth gate, the seed-floor-corrected agreement v_i as a logged diagnostic, and MoGe scale/shift alignment to the render
depth. Defer B's g_i, f_i, stiffness arm, NVS-Solver veto and VLM metric to phase 2. The name is GSI (Design B's family),
because the method is Gaussian-state inpainting; the classes are K / SK / G.

## What the SOTA does

"Verified" = arXiv abstract or HTML page fetched by the sweep agents. Nobody publishes VACE + a Gaussian-state settled mask;
that combination is ours and unproven.

| Paper | arXiv | Verified | Mechanism (short) | What we take |
|---|---|---|---|---|
| FreeFix | 2601.20857 | yes | Per-Gaussian Fisher certainty C = exp(-gamma * grad^T grad), rendered times alpha, as a soft x0 mask; lenient early, strict late | Rendered per-Gaussian state as the pin mask; release by level. Certainty mask beat opacity mask (19.03 vs 17.86 dB, SVD) |
| GaussVideoDreamer | 2504.10001 | yes | 3-level change map (settled / generated-consistent / inconsistent); per-pixel release at (1-w)T on a re-noised 3DGS render | K / SK / G with per-class release times |
| VidSplat | 2605.11424 | yes | Wan2.1 training-free; start from noised render; pin known pixels, decay, then free; mesh-based known mask (alpha unreliable) | Render as known content; late free phase arm; mesh/depth for transparency check |
| GEN3C | 2503.03751 | yes | 3D cache rendered per view; ablation: explicit fusion of many depth warps 21.81 vs 24.08 dB | Evidence to drop multi-source warp; MoGe scale/shift alignment to cache depth |
| VcEdit | 2403.11868 | yes | 2D attention lifted to Gaussians by alpha*T average, rendered back; ECM fits a 3DGS copy mid-sampling | alpha*T lift formula (= our lobe); ECM as a later idea |
| GaussianEditor | 2311.14521 | yes | Semantic tracing w = sum o T M; HGS anchor loss, stiffer older generations | Stiffness by settledness (phase 2 only) |
| VidEdit3D | 2610.35756 | yes | Wan2.1-I2V, per-Gaussian mask support with depth test; CLIP >= 0.74x anchor clip acceptance; order ablation CLIP-D 0.1275 vs 0.0405 shuffled | Semantic (not PSNR) acceptance; outward ordering; CLIP-D, DINO, MEt3R metric set |
| TRACE | 2604.01207 | yes | Wan2.1 masked video inpainting with 3D core / context / preserved; AR tail frames (DINO 0.906 vs 0.852 without) | Overlap frames of a window as hard-kept renders |
| CL-Splats | 2506.21117 | yes | DINOv2 cosine <= 0.5 change test, lifted to Gaussians by vote | DINO cosine for the "settled hold" metric |
| VISTA | 2504.17815 | yes | Colour variance of a 3D point across views as uncertainty | v_i agreement (seed-floor corrected) |
| PRIMU | 2508.02443 | yes | Per-Gaussian coverage and error accumulators, rendered; direction-dependent SH variant | Agreement accumulator; SH fallback for the single cone |
| GAVIS | 2605.30342 | yes | Anisotropic visibility field, SH degree 2 | Not used: saturated (v = 1) on our +-25 deg edit set |
| AuraFusion360 | 2502.05176 | yes | Multi-view vote (theta 0.6) for unseen; SDEdit from inverted render (s 0.85) | Vote idea; render-start for V8 |
| 3DGIC | 2502.11801 | yes | Render is the target outside the mask | K target = render (self-anchor) |
| WorldForge | 2509.15130 | yes | Wan2.1 training-free; clean-x0 fusion only in first 35-45% of steps | Release timing for SK |
| ViewExtrapolator | 2411.14208 | yes | Render guidance only first 15/25 steps; guiding to the end worse than none | Supports a K late-release arm |
| NVS-Solver | 2405.15364 | yes (code) | Keep only lowest-discrepancy fraction of warped pixels per step | Optional veto, phase 2 |
| MEt3R | 2501.06336 | yes (code) | DINO+FeatUp features reprojected between views; 1 - mean cosine | M3, with our depth instead of DUSt3R |
| Can these views be one scene | 2605.18754 | yes | Learned backbones hallucinate support; density x consistency (GPC) | Use our depth; M2 density |
| EditBench3D | 2609.14899 | yes | Fidelity (paired-prompt CLIP gain) nearly uncorrelated with consistency (Spearman 0.05) | M4; report a profile, not one number |
| EditCast3D | 2510.13652 | yes | Keeps views by render residual L2+SSIM+LPIPS | The PSNR-style baseline the user objects to |
| PuzzleSim | 2411.17489 | yes | Patch max-cosine vs references as an artifact map | Phase-2 metric |
| EditSplat | 2412.11520 | yes in one sweep, snippets only in another | Multi-view fused image as an extra CFG condition | SK render as soft condition (VACE reactive stream) |

## Method

### 1. State (per Gaussian, rebuilt after every fit)

- Built by `el.build_lobe(g, g0, E, pipe)` on the CURRENT fit g. E = K0 + fan targets + every accepted window target (on
  their W > 0 pixels) + warp targets on covered pixels. Including window targets is the point: once a window is fitted,
  its Gaussians carry edit mass and the next window keeps them.
- Stored per row: wsum, cone mu/rho/theta (giving c_i(d)), residual r_i, class U/R/E/N. Existing code.
- New, small: per-pixel trust tau in `entry_of`/`edit_mask`: K0 and Qwen keys 1; window pixels VACE pinned (K) 1; window
  pixels VACE generated (SK/G) 0.5.
- New, diagnostic only in phase 1: agreement v_i = exp(-max(0, Var_i - Var_floor)/v0), Var_i the blend-weighted Lab
  variance of the targets seen by row i (one extra gradient pass), Var_floor the seed-floor variance measured by
  `vse_xarc`. v0 = median of max(0, Var - Var_floor) over E rows.
- Rebuilt from scratch after every refit (refit_all restarts from the original model, so no lineage bookkeeping). Cache
  path keyed by state sha + target list (fix the hard-coded `run("k1","lobe.pt")` at `vse_s3.py:4122`).
- Cost: 25-40 s per build (measured), plus about 25 s for the agreement pass. W is not kept.

### 2. Render (per frame of a new window, no warping)

- r1, D1, A1 = render of the current fit; r0, D0, A0 = original GW render; D_mesh = original GW mesh depth.
- s, e, r = `el.render_maps(cam, g, pipe, lobe)`; v-bar = agreement rendered the same way (one more colors_precomp pass).
- No `d0_target`, no `warp_multi`. About 0.2-0.3 s per frame, about 20-30 s per 81-frame window (today 375-583 s).

### 3. Keep rule (per pixel, then 8 px cells)

- **K (settled, kept)**: all of
  - s >= 0.50 (ev_hi 0.35 + band 0.15) and e >= 0.8 and A1 >= 0.3;
  - no alpha deficit: A1 >= A0 - 0.05 where A0 > A0_MIN (the `vse_coverage.s_alpha_sums` rule, margin 0.05);
  - not see-through: D1 <= D_mesh * 1.05 where the mesh is hit (one-sided; added snow in front passes);
  - r <= r_bar, r_bar = q90 of r over frame 0 pixels with s >= ev_hi;
  - pole_b cell rule (erode, drop small islands), then `composite_metrics.shell_leakage` must be 0.
- **SK (covered, not settled)**: not K, A1 >= 0.3, no alpha deficit, not see-through, and (s >= 0.10, or every K test
  passed except r <= r_bar).
- **G**: everything else (no evidence, empty, alpha deficit, or see-through). Ghosted pixels go to G, not SK, so VACE
  never sees the ghost as content.
- Frame 0 keeps `--chain_frame0 target` (all K).
- Threshold sources: 0.35 / 0.10 are our C6r calibration on an E0-only lobe, 0.8 / 0.3 the existing `directional_k`
  rule, 0.05 the existing s_alpha margin. None are literature values; GSI-0 recalibrates them visually once window
  targets are in E (the user ruled metrics misleading for this choice).

### 4. Conditioning (training-free VACE)

- VACE mask M = SK u G (exactly ~K, the existing `keep_k` invariant).
- Context video `M*hole + (1-M)*rgb` with a per-pixel hole: the render r1 on SK, the disparity image of the fit's D1 on
  G. Diffusers WanVACE encodes both `inactive = video*(1-M)` and `reactive = video*M`, so VACE sees the render under SK:
  that is the inpainting-style condition.
- Latent pins with `install_x0_pin` (x0 replacement in UniPC):

  | Class | Pinned to | Release sigma | Arm |
  |---|---|---|---|
  | K | encoded render | 0 (to the end) | GSI-3 |
  | K | encoded render | 0.25 (last 4-5 steps free) | GSI-3r |
  | SK | encoded render | 0.775 (V1dn / DATENeRF value) | GSI-3, GSI-3r |
  | SK | nothing (treated as G) | - | GSI-R (control) |
  | G | nothing | - | all |

- Implementation: two nested `install_x0_pin` calls (K, then SK cells; SK cells = cells all in K u SK minus K cells, eroded
  1). Each restarts UniPC multistep at its own release. Undo must run in reverse order across hooks; test this.
- Depth for G pixels: MoGe depth aligned to D1 by least-squares scale/shift on K u SK pixels (GEN3C). MoGe depth never
  enters the depth target where it would occlude model depth (the V6 `--chain_dt_own drop` rule; in render-only mode there
  is no Dt, so the rule reduces to "D_hat on G only").
- V8 refine round: same classes, plus `install_sdedit` at 0.62-0.70 on the whole clip, only after the sdedit + pin CPU test
  exists. Start state and camera path are parameters (agreed with d1).

### 5. Fit protection (supervision, not freezing)

- `build_arc_targets`: K pixels get target = render at w_k 0.25 (self-anchor, 3DGIC). SK and G get VACE colour; SK is
  weighted as G (`b_as_g_cls`). D_hat on G only.
- refit_all replays every earlier target, so settled regions keep their supervision and new windows do not contradict them
  on K.
- Phase 2 only, if replay drop on old targets stays above 1 dB: per-row step scale `set_fv_step_scale(1 - 0.8*sigma_i)`,
  floor 0.2, geometry included (constrain, never freeze), sigma_i = c_i(own mu) * [E u N] * v_i. Kill it if the newborn
  share of edit mass rises by more than 10 points.

## Metrics (replacing PSNR)

All run on a 10-camera eval orbit (near + far, up to 133 deg from K0) of the fitted model, always next to renders (>= 5
views, label 0 and label 1 alone, titled grid columns). No metric alone decides; read the profile.

| Code | Measures | How | Cost |
|---|---|---|---|
| M1 | Settled share and settled hold | Share: K / SK / G share of opaque pixels per camera vs angle, before and after each window. Hold: DINOv2 (vitl14_reg4, already used in `completion/gensfm2_complete.py`) patch cosine between start-state and new-fit renders on K cells and near held-out cameras; mean and share below 0.5 (CL-Splats threshold) | Maps: 0.3 s/frame. DINO: about 1 s/view |
| M2 | Transparency (density) | Share of A0-opaque in-S pixels with A >= A0 - 0.05 and D <= D_mesh*1.05; plus existing s_alpha deficit | One render per view |
| M3 | Cross-view consistency, ghosting | MEt3R-style: DINO features of view j warped into view i with our fit depth (forward-backward check, relative 0.05), 1 - mean cosine on the overlap; adjacent orbit pairs and far view vs nearest settled view. Not DUSt3R (2605.18754: learned backbones hallucinate support) | About 2 s per pair |
| M4 | Edit strength | Paired-prompt CLIP gain: cos(I, snowy caption) - cos(I, original caption), minus the same on the original render of that camera; plus CLIP-D (IN2N); vs angle. Fallback if CLIP weights are not cached offline: existing `g_edit_strength` | About 0.2 s/view |
| keep | Existing | s_alpha, glitter, g_edit_strength, g_layout, k_drift, shell_leakage, replay drop | Existing |

Phase 2: VLM yes/no attribute probe (MVGBench protocol; check first whether the Qwen-Image-Edit checkpoint's Qwen2.5-VL
encoder is usable), PuzzleSim artifact area, split-fit self-consistency. Not free-form 0-10 VLM scores (VIEScore).
Unverified: CLIP / DINO / FeatUp weights are not in `~/.cache/huggingface/hub` (checked); download on the login node.

## Smoke plan (mip360 kitchen, debug QoS, 4 jobs of 30 min or less)

Start: v6_ctrl refit_all state and targets (`output/editing/vse/mip360_kitchen/s3_orig/v6_ctrl`), window C1 then C2.
Compare against v6_ctrl / v6_dtown C1. Ask the user before launching (GPU budget rule) and confirm the account: CLAUDE.md
says IscrC_ESGS, user memory says `sbatch -A IscrC_P2R-GS`.

**J1, GSI-0: state and maps only, no VACE (about 10 min).**
- Build the lobe (with tau and v_i) on refit_all over all stored targets; render K/SK/G grids for C1 and C2 frames and the
  10 eval cameras; overlay v6_ctrl warp classes; bulldozer crop; histograms of s, r, v-bar; M1 share, M2 baselines.
- Expect: build <= 90 s; render-only classification <= 30 s for 81 frames; K share in frames 1-20 >= warp K share, with
  bulldozer pixels the warp rejected now K or SK; far frames >= 90% G.
- Kill / adjust: shell_leakage > 0 or any K pixel visibly transparent (tighten gates, else render only to SK); K share in
  frames 1-20 < 0.5x the warp's (recalibrate ev_hi on these grids); `rho_low_share` > 10% (single cone failing); v-bar
  not separating (keep it diagnostic only).

**J2, GSI-R / GSI-3 / GSI-3r on C1, same seed as v6_ctrl (about 15 min: 150 s load + 3 x 175 s + 3 x 30 s setup).**
- Score: `vse_v2_probe score` (k_drift, g_edit_strength, g_layout, ring PSNR as a seam diagnostic only), M3 between
  adjacent output frames, titled grid vs v6_ctrl. Log the UniPC step index at sigma 0.775 and 0.25.
- Expect: no warp-trap hole on the bulldozer in all arms; GSI-3 has fewer K/SK seams than GSI-R; GSI-3r removes render
  floaters on K with k_drift rising <= 1 dB; g_edit_strength >= 0.62 on SK.
- Kill: SK copies render floaters or ghosting (visual); visible seams at the SK release; g_edit_strength on SK < 0.6
  (weak edit, the V5 failure).

**J3, targets + refit_all + eval for the best J2 arm (about 25 min; split at the fit if needed).**
- chain_targets (MoGe aligned), refit_all with the c_unc2_pkey05_it8k recipe, lobe rebuild, M1-M4 vs the v6_ctrl fit,
  renders of >= 5 views with label 0 / label 1.
- Expect: M1 hold mean DINO cosine >= 0.8 on settled cells; M2 density at C1 cameras higher than v6_ctrl; M4 per-angle
  curve not lower than v6_ctrl.
- Kill: hold < 0.8; M2 no better than v6_ctrl; M4 drops.

**J4, the loop: C2 from J3's fit with the J2 winner (about 15 min).**
- Expect: C2 near frames get more K than C2 under the warp; C1 content stays settled (M1 hold).
- Kill: K share does not grow window to window (lobe not absorbing windows: single cone or thresholds).

Stop overall if J2-J3 show no visible bulldozer or seam gain over v6_dtown: keep only the render-only speed-up and go back
to ordering and V8 for far views.

## Code changes

Build in `tmp_amazzucc/snap_v6b` (d1 owns live `vse_s3.py`; `chain_dt_own` exists only there), port with d1's
consolidation. Phase 1 (needed for J1-J4):

| File: function | Change | Hours |
|---|---|---|
| `gaussian_wrapping/beags/edit_lobe.py`: `entry_of` / `edit_mask`, `accumulate_edit_masses`, `build_lobe`, `render_maps` | per-pixel trust tau by target kind and class; second gradient pass for Lab mean/variance; v_i with seed-floor; render v-bar; save/load fields | 3 + 1 tests |
| `gaussian_wrapping/vse_s3.py`: `render_arc` (1727), new `gsi_classes`, `k1_lobe` (4109/4122), chain call (3914), fan call (2964), `k_by_owner` / `source_angle_map` (4149) | `--window_k_source render` (default off, byte-identical); skip `d0_target` / `warp_multi`; K colour r1; K/SK/G rule with alpha-deficit and one-sided mesh-depth gates; lobe cache path; sources optional; write a `cls` dir and composed hole dir | 3 + 1 tests |
| `gaussian_wrapping/vse_s3.py`: `build_arc_targets` (1918) | K target = render at w_k; SK as G; MoGe scale/shift alignment to D1 | 1 |
| `gaussian_wrapping/beags/vse_masks.py`: `vace_request` (930) and `gaussian_wrapping/vace_edit.py`: `pixel_inputs` (374), `gaussian_wrapping/vace_probe.py`: `probe_inputs` (190) | hole mode `render_depth` (render on SK, disparity on G) | 1 |
| `gaussian_wrapping/beags/vace_hooks.py`: `pin_cells` (95), `gaussian_wrapping/vace_probe.py`: `run_arm` (368, 406-411) | `pin_cells` mode for SK cells; `--pin_sk_release_sigma` installs a second `install_x0_pin`; `--pin_k_release_sigma`; reverse-order undo; nested-hook test on a fake UniPC scheduler in `tests/test_vace_hooks.py` | 2 + 1 tests |
| new `gaussian_wrapping/vse_gsi_metrics.py` | M1-M4, per-angle plots, titled grids | 3 |
| `slurm/vse_gsi.sh` | J1-J4 stages, account per user answer | 0.5 |

Phase 1 total about 16-17 h with tests (J1 needs rows 1-2 only, about 8 h). CPU tests per file on the login node (600 s
CPU limit). Phase 2: geometry certainty g_i, first-settler f_i, SH direction field, per-row step scale, NVS-Solver veto,
VLM / PuzzleSim / split-fit metrics: about 2 more days.

## Open risks

1. Far views (100-133 deg) are G by construction; the state gives no help there until windows reach them. Ordering
   (outward steps <= 25 deg from settled content, VidEdit3D / Difix3D+) still carries far views.
2. Pinned renders may copy floaters and blur; V1 > V1dn may not transfer (GSI-3r tests it).
3. VACE may copy ghosting from the SK render (untested reactive-stream use).
4. Nested per-class releases with UniPC restarts are untested on Wan-VACE 1.3B; the gains in FreeFix / GaussVideoDreamer
   were on SD / Flux / SVD / AnimateDiff.
5. The single-cone lobe collapses (rho < 0.5) once evidence wraps past about +-110 deg; SH fallback needed then.
6. The agreement term may still mark all VACE content as disagreed; then only Qwen keys settle. Kept diagnostic until J1
   shows it separates.
7. Thresholds are ours (C6r on an E0-only lobe) and shift once window targets enter E.
8. Metric blind spots: M3 (DINO) is lighting-robust and blind to a weak snow edit; M4 (CLIP) is global and blind to
   local ghosting; read together, with renders.
9. Not read in the papers: VidSplat T0/T1/T2/rho, FreeFix gamma-per-stage mapping, GaussVideoDreamer thresholds; the UniPC
   step for sigma 0.775 under Wan's shifted schedule.
10. Ownership: d1 owns live `vse_s3.py`; porting conflicts with the V6b fix and d1's V8 work.

## New codes (add to GLOSSARY.md)

- **GSI**: Gaussian-state inpainting. VSE windows conditioned on the current fit: the per-Gaussian edit state is rendered
  into each new frame and splits it into K, SK and G, replacing multi-source 2D warping.
- **K / SK / G (GSI classes)**: K = settled, pinned to the fit's render; SK = covered but not settled, the render is shown
  to VACE and held only early; G = generated from scratch with the depth hole.
- **GSI-0**: state and class maps only, no VACE (calibration job).
- **GSI-R**: render-only K with the V1 pin to the end; SK treated as G (control).
- **GSI-3**: three classes; K held to the end, SK held until sigma 0.775.
- **GSI-3r**: GSI-3 with K released at sigma 0.25 so the last steps can clean render artifacts.
- **GSI-F**: phase-2 fit arm with per-Gaussian step scale from the settled score.
- **tau (GSI trust)**: per-pixel weight of a target's edit evidence in the lobe (Qwen keys and VACE-pinned pixels 1,
  VACE-generated pixels 0.5).
- **v_i (GSI agreement)**: per-Gaussian agreement of the targets' colours, after subtracting the sampling-noise floor.
- **M1-M4 (GSI metrics)**: M1 settled share and hold, M2 transparency density, M3 depth-reprojected feature
  consistency, M4 CLIP edit strength.
