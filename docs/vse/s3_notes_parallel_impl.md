# S3: notes from the second (parallel) implementer

Written 2026-11-26 ~23:10 by the S3 subagent that the coordinator stood down. No jobs submitted, nothing committed.

## 0. URGENT: `gaussian_wrapping/vse_s3.py` on disk is MINE, not the other agent's

- At 23:06:22 my `Write` overwrote `gaussian_wrapping/vse_s3.py`. The tool reported "updated", not "created". A `ls`
  a few minutes earlier had not found the file, so the other agent created it in between and I destroyed its
  version. I found no copy of it anywhere under `/scratch_local/claude-132904/`.
- The file on disk now (77847 bytes, 1432 lines) is my STAGE=fan|chain design:
  - steps `fan_render, fan_fit, fan_eval, diag, chain_render, chain_fit, chain_eval`;
  - flags `--s2_run --k_colour`.
- The other agent's `slurm/vse_s3.sh` (23:05:42) expects a different CLI:
  - `PART=A|B`;
  - steps `prep, render_<a>, vace_<a>, moge_<a>, fit_<a>, eval`, with arcs `hp hm u cp`;
  - `--reuse_from "$KEY"`, and `vse_s3.py CHAIN`.
- So **`slurm/vse_s3.sh` and `vse_s3.py` do not match right now**. Do not submit until the other agent rewrites its
  `vse_s3.py`, or someone decides which version to keep.
- My copy is saved at
  `/scratch_local/claude-132904/-leonardo-work-IscrC-EditGS-repos-CVPR2027-InpaintingPaper-BEA-GS-GWrap/2255b3c5-ac6a-40db-8fdf-e12b6280192c/scratchpad/mine/vse_s3.py`.
  The other agent's script is saved next to it as `other_vse_s3.sh`.
- My `vse_s3.py` was never run, not even imported in a test.

## 1. Repo files and functions I wrote or changed

| File | What | Lines (now) | Used by the other agent's code? |
|---|---|---|---|
| `gaussian_wrapping/beags/vse_io.py` (new) | `robust_colmap_io()`: a context manager that patches `scene.dataset_readers` while it is active. `storePly` is skipped when the PLY on disk already holds the same xyz and rgb (`ply_matches`); otherwise it writes a temp file and does `os.replace`. `fetchPly` retries a failed read. The Colmap loader retries on its catch-all `ValueError`. Also `store_ply_safe`, `with_retry`. The originals are restored on exit, so train.py and the other pipelines are unchanged. | whole file (~90 lines) | **Yes**: `vse_s1.py:2089-2090` (their edit) and `vse_s2.py:421-424` (mine) both call it. No test for it yet. |
| `gaussian_wrapping/vse_s2.py` | `make_ctx`: `load_model` now runs inside `robust_colmap_io()` | 421-424 | yes, through `make_ctx` (S2 and any S3 that reuses it) |
| `gaussian_wrapping/beags/vse_masks.py` `warp_key` | new keyword `return_z=False` (docstring at 473). When true, it also returns the crack-filled splat z-buffer, inf where nothing landed. The default return is unchanged. | 451-557 (flag 452, return 554-556) | only my `warp_multi` uses it |
| same file, `combine_sources` (new) | Several warped sources, given in priority order. Per pixel, only the sources whose splat depth is within `z_tol_rel` of the nearest valid splat take part (z-buffer). Among those, the first in priority order wins. | 560-579 | no (unless the other agent picked it up) |
| same file, `warp_multi` (new) | Multi-source K: warps every source with `warp_key(return_z=True)`, then `combine_sources`. Returns (rgb, valid, src index, info). With one source it equals `warp_key`. | 582-607 | no (as above) |
| `gaussian_wrapping/vse_s3.py` | my whole S3 implementation, which overwrote theirs (section 0) | whole file | the script does not match it |

- Not mine: `gen_weight_map` (`vse_masks.py:704`), any "seen map", `vse_s1.fit(groups=...)`, and `vace_edit.py`
  `serve` / `run_pixels`. Those were written by the other agent.
- No tests were written for my code. `tests/test_vse_s3.py` does not exist.
- Before my edits, `test_vse_s2.py` gave 25 passed, 2 skipped (GW env). I did not rerun it after the
  `warp_key` / `make_ctx` edits.

## 2. Key-drop evidence (S2 run `output/editing/vse/mip360_kitchen/s2/depth_warp`, CPU, from files)

**Scripts** (GW env, CPU, under 1 min each):
- `.../2255b3c5-.../scratchpad/diag/d1b.py` is the final analysis.
- `d1.py` is the first version. Its comparisons used `arc/rgb_warp`, which is black on invalid pixels, so its
  numbers are polluted; ignore them.
- `d2.py` checks that the target equals the VACE input base on K pixels.

The arc fit starts from the key state, so |target − `arc/rgb_render`| (the key-fit render at the arc camera) is the
arc loss at iteration 0. Measured per accepted frame:

| frame | K share | share of the initial weighted L1: K / B / G | PSNR(target, key-fit render) on K | on G∪B |
|---|---|---|---|---|
| 1 | 0.91 | **0.38 / 0.32 / 0.31** | 38.9 dB | 21.7 dB |
| 5 | 0.82 | 0.14 / 0.31 / 0.55 | 38.9 | 18.0 |
| 13 | 0.78 | 0.08 / 0.17 / 0.74 | 37.4 | 15.5 |
| 29 | 0.71 | 0.06 / 0.09 / **0.85** | 35.4 | 14.3 |
| 45 | 0.66 | 0.05 / 0.06 / 0.89 | 33.9 | 13.5 |
| 61 | 0.62 | 0.05 / 0.06 / **0.90** | 32.0 | 13.3 |

- The weighted L1 uses the saved `arc_fit/weight` maps: G = U, B = 0.25, K = 0.25.
- DSSIM is not included. DSSIM is unweighted on every pixel with w > 0, so K and B pixels count fully there.
- Target and VACE input base are bit-identical on K (120 dB). 0.15-0.37% of K pixels are warp-invalid holes filled
  by `kgb_classes`.

**Nature of the K disagreement**, measured on K and warp-valid pixels:
- **The warp is softer than the render.** The warp has 0.65-0.81× the render's Laplacian energy. Blurring the
  *render* by a 0.25-px 3-tap kernel raises the agreement (+1.2 dB at frame 1, +0.3-0.6 dB later). Blurring the
  warp lowers it.
- **The misregistration grows with the arc.** The best global shift is 0 px up to frame 13 and 0.25 px from frame
  29. The best patch-wise shift (48 px patches, ±2 px search) has a median of 0 px at frames 1-13 and 0.5 px at
  29-61, with 8-20% of patches at ≥ 1 px.
- **Colour gain is negligible.** The per-channel gain is 0.99-1.0 plus an offset of ~0.005-0.012, worth ≤ 0.14 dB.
- Even after the best shift and gain, frame 61 stays at ~32 dB against 38.9 dB at frame 1. That remainder is local:
  view-dependent shading from the original f_rest, depth error at edges, or the key-fit model itself.

**Q0 is tiny:**
- 21,107 rows are colour-locked, against 92,976 rows seen at K0 (alphaT mass ≥ 0.5) and 529,349 with any alphaT
  (`key/metrics.json` q0, `arc/stats.json`).
- So about 77% of the key-visible rows are free in colour (arc f_dc lr 0.005).
- Their geometry is also free inside S_key: 705,927 of 929k rows are geometry-locked, all outside S.

**Why a fix must cover G pixels, not only K or B (`w_b_valid`):**
- From frame 9 on, ≥ 74% of the initial arc loss comes from G pixels: VACE content where the key-fit render is
  13-18 dB away. The only thing that bounds how much of that reaches key-visible rows is which rows render those G
  pixels.
- G pixels sit at disocclusions and the key-frustum border. They are drawn by silhouette and grazing Gaussians that
  K0 also sees in part, and by low-opacity rows behind visible surfaces.
- Setting the B weight to 0 on warp-valid pixels removes at most the B column of the table (5-32%).
- `--k_colour render` removes the K column at iteration 0 by construction, but leaves G.
- The other agent's `gen_weight_map` docstring says "the S2c key drop came from those pixels (B…)". My numbers do
  not show that B dominates. It is plausible for frames 1-5 only.
- Not verified on GPU, because nothing was run. The test that separates the causes is the one my `diag` step was
  built for:
  - (a) Key PSNR of the S2 arc state with the matched original rows' (`vg_orig_id`) colours, geometry, or both reset
    to the key state. Rendering only, seconds.
  - (b) H+-only arc fits with S2 settings, in A/B arms: K colour warp vs render, B weight 0 on valid pixels, G
    weight 0 on rows / pixels whose rendering rows are seen at K0.
  - Then read which arm brings the drop under 0.5 dB.
- Candidate G-side fixes:
  - colour-lock, or strongly L_anc, every row with alphaT mass at K0 ≥ 0.5, not only Q0;
  - zero the G weight where the G pixel's alpha comes mostly from rows seen at K0 (a "seen-at-key" coverage render
    with `colors_precomp`, as the S2 anchor arm already computes);
  - replay K0 at a higher share or weight.

## 3. Defects / risks seen in the other agent's code (read only, nothing run)

- **`vse_s1.fit(groups=...)`, `vse_s1.py:573-700`.** It looks correct.
  - `counts_g` is only defined when `groups` is set, and is only used then.
  - A target without a `"group"` key falls into `"rest"`. If `groups` has no `"rest"` share, those targets are
    silently never drawn: only a `ValueError` when *no* group has a share. Worth a log line listing the dropped
    group names.
  - The default path (`groups=None`) keeps the old RNG stream.
- **`vace_edit.py serve` / `serve_loop`.**
  - A queue entry is taken with `shutil.move` as soon as `*.json` matches. A writer that does not write to a dot-file
    and rename it (the docstring asks for that) can be read half-written; the `except` then sends it to `failed/`
    instead of retrying. The shell must write `.<name>.json` and then `mv`.
  - `idle_s` starts counting after the ~150 s model load. With the default 1800 s, a job whose GW step dies keeps a
    25 GB worker on the GPU until the STOP trap. That is fine only if the trap fires on every exit, including `set -e`
    failures; `trap ... EXIT` does cover those.
  - `run_pixels` has no resume check: it always regenerates. The shell's skip-if-done must guard it.
- **`slurm/vse_s3.sh`.** It calls `vse_s3.py ... --reuse_from "$KEY"` and PART steps, which **do not exist in the
  vse_s3.py now on disk** (section 0). It runs the VACE worker next to GW fits on one A100: 15-26 GB + ~5 GB +
  ~3 GB is stated, but not measured together.
- **The other agent's `vse_s3.py`:** destroyed by me, not reviewed.

## 4. What I did not do

- Wrote no tests; ran no CPU dry run of S3.
- Wrote no glossary entries. My codes would have been `C1` (chained arc), multi-source warp K, L_fs violation share,
  probe alpha excess, and `diag`. None were added.
- Submitted nothing.

## Review after fan job 65319251 (2026-11-27)

GPU result: fan fit key drop 0.83 dB (bar 0.5 / S2 0.3), L_fs violations 1.37% (almost all "front"), the rest passes.
Diag key drops: s2 1.95, warp_seen0 1.03, render_seen0 1.10 dB. Key PSNR is 35.6-36.0 dB after iteration 1 in every
arm (38.49 before); resetting the S2 arc state's matched original rows to the key state makes the drop worse
(2.45-2.74 dB), with 10420 key rows pruned and 21107 arc-born rows: the drop is in added / removed rows and in the
first steps, not in the colour drift of matched rows.

CPU checks (scratchpad rev_s3/seeds_k0.py, guard_cpu.py, d4b.py; K0 depth proxy = D_key on Cg, D0 elsewhere):
- Seeds are few: 284 (H+ arms) / 456 (fan), not thousands (key state 929286 rows). ~42% of the reconstructed S3 seed
  candidates (H+ ~50%) lie 0.4-2.3 units in front of the key-state surface, i.e. in space the key shows empty. Under
  S2 weights ~15% of the seed candidates sit on seen pixels; under w_seen 0 none.
- Of the 10420 key rows the S2 arc fit pruned, 4913 sit on the K0 surface (fan fit: 5778 of 13737). Rows born in the
  fit in front of the K0 surface: S2 2759 of 8262, fan 2132 of 11125.
- Seen-map coverage of the attributed pull: B 99%, G 15%. Dilating seen 3 px into G would leave 1-3% of the pull
  uncovered but takes 33.5% of all G pixels away from VACE (4.2% before): not done.
- The ms SparseGaussianAdam applies Adam's bias correction per group, so a restarted fit has no 3x first-step
  surge; it still moves every visible row by ~lr per step from step 1 (tested by the +warm200 arm).

Changes: free-space guard (seed filter, newborn veto, K0-surface rows kept out of the standard prune), weight-0
pixels store the anchor colour (L_mv and replay see no VACE there), replay scored on W > 0, diag resumable
(partial.json), it-0 trace, arms render_seen0 / +old / +noseed / +warm200 / +mv0 / s2 / s2+seed1 with arc cost,
staleness ignores flags new since a record and the chain job never deletes fan outputs, chain start from stored
targets, stale C1 dropped before chain_render, realpath in requests, host-unique PLY temp names.

## Review after fan job 65321391 / chain job 65321392 (2026-11-27): L_fs "front" needles, extent veto X1

GPU: fan key drop 0.37 dB, every bar passes except L_fs violations 1.44% (front 1.39%); chain the same (1.47%).

CPU diagnosis (scratchpad `needles/`: `splat.py` is a ray-Gaussian splat with the 3D filter, median depth at T = 0.5;
`view.py`, `agg.py`, `rule.py`, `fp.py`, `remove*.py`). Original / S2 key / fan states rendered at 8 of the 31
held-out training cameras (0657 0693 0730 0766 0803 0849 0876 0913). Fan front share there 1.45% (GPU 1.39%).
- The S2 key state already had the same failure: 0849 0.85% (fan 0.80%), 0766 0.52% (fan 0.48%).
- Top row per front pixel (fan, 30750 px): born in the fan fit 61%, born in the S2 key fit and free 13%, free
  original 7.5%, locked 19% (12.8% = 1455 rows born in the S2 key fit and geometry-locked as Q0 outside S_key).
  Centre in S: 0.3%. Top row weight median 0.25: several rows share each pixel's front alpha.
- Centre in front of D0min - tau_add in that view: 10% of the top rows. Centre or a point at 2 sigma on the two largest
  axes: 62%. So L_front and the centre veto cannot see most of them.
- Not extreme needles by shape: born-in-fit offenders max scale median 0.05 (original rows 0.015), max/mid 3.5.
- 214 offender rows (top rows) carry vg_base_front inherited from a teacher-accepted parent (extras default "parent"):
  exempt from the old veto although they are not original rows.
- False positives of the 2-sigma rule on the ORIGINAL model (0 violations): 303 of 768k rows outside S in >= 2 of the
  8 views (k = 3: 1737), op median 0.11.
- Removal estimate: rows flagged at k = 2 dropped, view re-rendered: own-view flags 1.50% -> 0.65% (8 views); flags
  from the other 7 views only (3 worst views) 2.44% -> 1.40% (own 1.14%; k = 3 similar). Remaining front alpha
  40-55% locked rows.

Change (`vse_s3.py` FreeSpaceGuard / `fit_guard`, `vse_geom.extent_points` / `extent_front_counts`): extent veto X1,
flags `--extent_veto_sigma 2 --extent_veto_views 2 --extent_veto_final 1` (FP_OWN fan_fit), fan and chain fits only.
Rerun from fan_fit (VACE / MoGe / fan_render / diag kept); the chain stage must rerun after it. If the fan still fails
the 1% bar, the rest is mostly the 1455 key-born locked rows: that needs the S2 key step with the same veto.

Review of X1 (2026-11-27, CPU):
- The 0.65% estimate is optimistic: there each held-out view also flags its own rows, which cannot happen in the
  fit (the graded held-out cameras are excluded from the fit's views, vse_s2 prior_cams). Cross-validated (flags
  from the other 7 held-out views, >= 2; scratchpad `needles/remove2.py` arm bf): 0730 0.38 -> 0.32, 0766 0.48 ->
  0.14, 0849 1.02 -> 0.41, 0876 0.75 -> 0.19, 0913 0.70 -> 0.18, with 0657 1.72, 0693 1.23, 0803 1.24 from before:
  16638 / 2118816 = 0.79% over the 8 views. With D0 of real prior training views next to the two worst views (the
  rule as coded, >= 2; scratchpad `review/cv.py`, `review/d0.py`): DSCF0657 2.86 -> 1.69% (11 views), DSCF0693
  2.64 -> 1.06% (16 views). Expectation: ~0.7-0.9%, a likely but marginal PASS (margin ~0.1-0.3 points), before any
  needles regrown between prunes. A miss would come mostly from the key-born locked rows (S2 key step).
- The post-fit X1 prune (`--extent_veto_final 1`) gets no repair iterations; its cost now shows in the fit trace (an
  entry `after_extent_final` with the key PSNR of the saved state, after the fit's own `final` entry) and in the log.
  If it is large on the GPU, rerun with `--extent_veto_final 0` (the grace-0 prune at prune_until already runs X1
  before the repair window). For reference the chain fit of job 65321392 dropped the key from 38.1 to 32.5 dB at its
  grace-0 prune (it 1200) and repaired it to 38.9 dB in 300 iterations.
- Counters: `extent_veto_candidates` is a sum over the fit's prunes (before the grace), not a row count; X1 only sees
  the ~97k free rows outside S. New `guard_veto_pruned` = rows the guard's veto (centre + X1) actually removed during
  the fit (vse_s1.prune_step -> note_veto_pruned); `extent_final_pruned` = rows the post-fit prune removed.
- `stale_step` fills `LEGACY_FLAGS` (fan_fit: extent_veto_sigma 0.0) into records that lack them, so a fan_fit made
  before X1 is stale under the X1 default: STAGE=chain on such a run dir stops with the diff instead of fitting X1 on
  top of a non-X1 fan state.
