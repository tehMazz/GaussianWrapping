# Plan: freeze loop (video, then fit, then freeze), G1NDiff style

I checked these again before writing (read-only):
- **The two environments are separate.** The `qwenedit` env has no GW rasterizer or `fused_ssim`. The `gaussian_wrapping` env has no `diffusers`.
- **Signatures:**
  - `photometric_loss(image, gt, compensated=None, lambda_dssim=0.2, …, ignore_mask=None)` returns `(loss, logs)` (`robust/losses.py:68-69`).
  - `votes` needs `gaussian_labels` (`gaussian_renderer/ours.py:48`).
- **UniPC corrector:** it rebuilds the sample from `last_sample` (`scheduling_unipc_multistep.py:1188-1216`), and `disable_corrector` exists (`:214`).
- **The `ref` orbit run has finished.** Seam ratio at 259 is 1.03 (plain run: 1.14). Seam 210 got worse: 1.09. The minimum kept PSNR still falls: 32.0 → 26.6 → 26.1 → 22.9 dB. So the reference image alone does not stop drift.

## 1. Idea

- **Anchor in 3D, not in the video.**
  - Today each window copies the previous window's VACE frames, and errors add up.
  - Instead, the source of truth is the Gaussians.
- **Per window:**
  1. Render the Gaussians already fitted and frozen.
  2. Give their pixels to VACE as "keep", per pixel.
  3. VACE generates only the pixels no frozen Gaussian covers. This is G1NDiff's reprojection plus filling the unseen regions, with a video model.
  4. Fit only the free Gaussians to the result (colour only: geometry, opacity and mesh stay fixed).
  5. Freeze the free Gaussians that are seen well and that pass the checks.
- **Why drift cannot add up:** kept pixels come from frozen Gaussians, which never change. Frozen rows are bit-identical by assert.
- **What can still go wrong:** a hallucination generated the first time it is seen. If we freeze it, it becomes permanent. So the plan adds three things, taken from G1NDiff Stage I:
  - a short step between windows, so each new window is still well anchored;
  - a check on meaning before freezing anything;
  - a second keyframe on the far side.
- **The IN2N part:** later rounds re-edit only the Gaussians still free.

## 2. The loop

**Two processes, one GPU** (required; the environments cannot be merged):
- **(a) VACE server** in `qwenedit`.
  - Loads the pipeline once: 84 s for 1.3B (measured); about 16 min for 14B with `--offload` (log of job 65299620).
  - Watches `<run>/w<k>/request.json` and the conditioning PNGs, and writes the output frames.
- **(b) GW driver** in `gaussian_wrapping`: renders, fits, freezes, writes the requests.

**Step 0. Setup**
- Load with `parse_args` / `load_model` (`beags/common.py:19-42`), `-m output/recon/gw_beags/mip360_kitchen/train --iteration 30000`.
- Build the 260 path cameras (`render_path_gw.py:39-47`).
- Set `_features_rest` to 0. Fit DC only, so colour does not depend on the view.
- State in `state.pt`:
  - `frozen` (bool, P = 929,282);
  - `win_id`;
  - `dc_frozen`, a snapshot written for each Gaussian **when it is frozen**, not at setup.

**Step 1. Window −1: anchor the keyframe in 3D**
- Fit DC to the Qwen keyframe on path frame 0 only:
  - initialise by back-projection (alpha·T-weighted mean target colour, from the `colors_precomp` gradient);
  - then 200 Adam iterations.
- Freeze Gaussians with alpha·T share ≥ 0.8 of their frame-0 mass and `w_gen` ≥ 5 px.
- Result: window 0 is no special case, and the frame-0 / latent-0 mask offset goes away.

**Step 2. Per window, render without gradients, for every frame**
- `rgb`: the full current model.
- `alpha_tot`: the `alpha` output.
- `cov`: frozen coverage, `render_ours(colors_precomp=[frozen, win_id/n·frozen, 0])` channel 0, rendering all Gaussians so non-frozen ones still occlude (`ours.py:24,103`).
- GW disparity image (`vace_edit.py:51-68`). Use log-disparity normalised per window, so the far field keeps its structure.

**Step 3. Pixel classes (normalised by total alpha)**
- `share = cov / alpha_tot`.
- K (keep): `share ≥ 0.9` and `alpha_tot ≥ 0.5`.
- G (generate): `share ≤ 0.1`.
- B (band): everything else, plus an 8 px ring around G.
- Pixels with `alpha_tot < 0.5` are "don't care" (B).
- Remove holes smaller than 4 latent cells (8×8 px each).
- **Mask builder that follows VACE's latent groups.** Latent k reads the mask of frame `floor((k+0.5)·81/21)` = [1, 5, 9, …, 79].
  1. For each latent group, keep a pixel K only if it is K in every frame of the group **and** in the frame VACE samples for that group.
  2. Write each pixel frame's mask as the union of G over its own group and over every group that samples it.
  3. Dilate G by 16 px.
- Unit-test this against diffusers' own `interpolate` on CPU.

**Step 4. VACE input**
- Video: `video = M·depth + (1−M)·rgb`, with `M = G ∪ B` (white).
- `reference_images = [keyframe]`.
- Prompt and negative:
  - add indoor anchors to the prompt ("indoor kitchen, walls, cabinets, snow indoors");
  - remove "messy background" from `NEG` (`vace_edit.py:42-43`).
- Sampler: 30 steps, CFG 5, `cond_scale` 1.
- Optional latent blend on K (flag, off by default):
  - use `FlowMatchEulerDiscreteScheduler(shift=3)` or UniPC with `disable_corrector=all`, because the UniPC corrector undoes a blend done in a callback;
  - use one fixed noise sample;
  - pad `M_lat` by one slot for the reference latent (P:937).

**Step 5. Paste back**
- Estimate per-channel `a·x+b` (a in [1/3, 3]) from VACE output vs `rgb` on a ring just **inside** K, and apply it to G.
- `target = Mf·vace + (1−Mf)·rgb`, where `Mf` is M feathered over 8 px. Kept pixels never come from VACE.

**Step 6. Fit**
- Trainable rows: `~frozen` and `Σ vis[:,4] > 1` over the window.
- Initialise their DC by back-projection, then run Adam:
  - `_features_dc` only, lr 0.0025, with 0.01 tested in S0;
  - a fresh optimizer every window;
  - 10 passes over the window;
  - 20% replay of earlier windows' stored targets, on their old K ∪ G pixels.
- Loss: `loss, _ = photometric_loss(img, target, lambda_dssim=0.2, ignore_mask=halo8 | dontcare)`.
  - B pixels get weight 0.25. This needs a weighted L1 added on top; the stock function only excludes pixels.
- Add an L2 prior pulling toward the back-projected init.
- Row mask: a gradient hook as in `completion_gs.py:167-170`, closing over a tensor that is updated in place.
- After every step:
  - `dc[frozen] = dc_frozen[frozen]`;
  - clamp DC so RGB stays in [0, 1].
- At the end, assert that `_xyz`, `_scaling`, `_rotation`, `_opacity`, `filter_3D` and frozen DC are bit-identical (as `completion_gs.py:186-187`).

**Step 7. Freeze rule**
- One forward pass with `gaussian_labels=zeros(P)`, `num_labels=1`, `pixel_labels=where(G & ~B, 0, −1)`, `vis=True`.
- A Gaussian is frozen only if all of these hold:
  - `w_gen` (votes) ≥ 20 px-equivalents;
  - `w_gen / vis[:,4]` ≥ 0.5;
  - seen in ≥ 8 frames with `phi_t ≥ 0.5` (`beags/visibility.py:46-50`);
  - its votes come only from frames whose K share is ≥ 0.3 (the tail of the window stays free);
  - target colour standard deviation across frames ≤ 0.08;
  - activated opacity ≥ 0.1;
  - footprint area `vis[:,2]` ≤ 4× covered pixels `vis[:,1]` (no huge blobs).
- **Window-level check on meaning,** applied before any freeze:
  - DINO similarity of the G region to the keyframe, divided by the same measure for the GW render;
  - plus edge SSIM of the VACE output vs the GW render on G;
  - a window that fails is re-run once with a new seed, then left unfrozen.
- On freeze: write `dc_frozen[new] = dc[new]` and `win_id[new] = w`.

**Step 8. Next window**
- Go in one direction (forward), so the last fill closes against the faithful window 0.
- The next start is the latest frame whose first latent group still has K share ≥ 0.6. Expect a step of about 35-45 frames, so 6-8 windows.
- **Loop closure:** the last window wraps into frames 0..k, which are frozen. VACE fills the gap between two frozen ends (G1NDiff Stage II).
- **Then the fill pass:** while some frame has K share < 0.9, pick the window that holds the most such frames. Hard cap: 10 windows.
- **Second keyframe** (in the base plan, behind a flag):
  - before the window that reaches frame ~130, Qwen-edit the frame-130 render with the first keyframe as a second input image (whether Qwen-2511 accepts two images is unverified);
  - anchor it like window −1, using only G pixels.
- Bidirectional sweep is an ablation only.

**Step 9. Final stage** (G1NDiff Stage III plus the 1000-iteration finetune)
- Optional SDEdit pass (VACE):
  - frozen render as inactive content, mask only on seams and low-confidence pixels;
  - start at σ ≈ 0.35 (step about 24 of 30), using a wrapper around `set_timesteps`;
  - blend overlapping windows linearly.
- Then 2000 iterations on all frames:
  - free DC rows trainable;
  - frozen DC with a strong L2 pull (λ = 100);
  - `f_rest` at lr 0.0025/20 with an L2 pull toward 0.
- Accept this stage only if the metrics improve.
- Mesh colours: `evaluate_mesh_colors_all_vertices` (`regularization/sdf/depth_fusion.py:656`) on path cameras with the final renders.

## 3. Code to write (new files only)

- **`gaussian_wrapping/beags/freeze_fit.py`** (GW env), adapted from `completion_gs.py:160-187`:
  - `coverage`, `pixel_classes`, `latent_masks`, `paste_back`, `ring_colour_match`
  - `backproject_dc`, `fit_dc`, `gen_weights`, `freeze_rule`, `window_id_map`
- **`gaussian_wrapping/vace_freeze.py`**: the GW driver, with `--stage {anchor,loop,fill,final}` and resume from `state.pt`.
- **`gaussian_wrapping/vace_server.py`** (qwenedit env):
  - reuses `load_pipe` (`vace_edit.py:110-120`) and `titled_grid` (`:71`);
  - `run_window_px` is a copy of `run_window` (`:136-180`) with per-pixel masks in place of `:142-149`;
  - schedulers for latent blending and SDEdit.
- **`gaussian_wrapping/tests/test_freeze_fit.py`**: CPU tests; run per file (600 s limit).
- **`slurm/vace_freeze_smoke.sh`**:
  - starts the server in the background with `$VPY` and the driver with `$PY` (`common.sh:4-5`);
  - header copied from `vace_smoke.sh:2-11`.
  - The account conflicts: CLAUDE.md says `IscrC_ESGS`, but the scripts and memory say `IscrC_P2R-GS`. Ask the user which one.

## 4. Smoke ladder (debug QoS, 30 min each; go to the next only on a pass)

| # | Test | Pass | Images (titled columns) |
|---|---|---|---|
| S0 | CPU: mask builder vs diffusers `interpolate`; S0b on GPU, fit only: anchor keyframe, fit `orbit_1.3B/w0/frames`, coverage on frames 81-259 | Tests pass. Fit PSNR ≥ 27 dB on pixels with alpha > 0.9. Asserts hold. Frozen DC ≠ original. K share falls smoothly after frame 80. Free DC outside [0, 1] < 1% | "GW render / VACE target / fitted GS / frozen share / K-G-B" at 6 frames; 6 train views "GW / fitted GS" |
| S1 | One per-pixel window (frames 40-120). A/B on hole content (depth / gray / desaturated GW) and on blending (none / Euler blend) | Raw VACE PSNR on K ≥ 30 dB. No seam after paste. Holes are snowy and follow the depth, nothing wooden or outdoor | "mask / VACE input / VACE raw / pasted / GW" |
| S2 | Anchor + 2 windows, end to end | Hand-over seam ratio ≤ 1.0. No conifer near frame 80 | seams grid |
| S3 | Full loop + fill, 1.3B (resumable, may take 2 debug jobs) | Section 5 metrics; no forest or furniture at 150-259 | orbit grid at 0/43/86/130/173/216: "GW / orbit_1.3B / orbit_1.3B_ref / freeze loop"; window-id map |
| S4 | S3 + second keyframe; then the final stage | Far-side DINO ratio improves; metrics do not get worse | before/after |

Ask the user before 14B or anything on the production queue.

## 5. Metrics (baseline in brackets)

- **Window-boundary jump:** colour gradient of the GS render across `win_id` boundaries vs inside regions. Ratio ≤ 1.3.
- **Seam ratio on raw VACE composites** ≤ 1.0 at every seam [plain 1.14, ref 1.09].
- **Hallucination share:** pixels first generated with K share < 0.3. Report it.
- **DINO / CLIP similarity to the keyframe vs azimuth,** normalised by the GW render's own curve: spread ≤ 0.05.
- **CLIP direction** on the llff test cameras ≥ the baseline. Whether CLIP weights are present is unverified.
- **Held-out:** llff test cameras plus a lower orbit (not every 8th frame).
- **Unedited alpha·T mass on train views** ≤ 10%.
- **Raw kept PSNR** is a diagnostic only. It should not decay [32.0 → 22.9].

## 6. Runtime, risks, unverified points

**Runtime (estimates):**
- 1.3B: about 175 s VACE + about 40 s render, fit and freeze per window.
- 8-10 windows ≈ 35-45 min, plus 84 s load. So S3 spans 2 debug jobs.
- 14B: 16 min load + about 11 min per window ≈ 2 h on the production queue.
- GPU memory: about 25 GB (VACE) + 3-5 GB (GW).

**Risks and mitigations:**

| Risk | Mitigation |
|---|---|
| Depth inside a hole is out of distribution for VACE | S1 A/B on the hole content |
| A hallucination gets frozen | Short steps; freeze only from well-anchored frames; check on meaning; second keyframe; resumable per-window snapshots |
| Soft coverage (median opacity 0.22) | Share normalised by total alpha; "don't care" class |
| Free Gaussians overshoot in mixed pixels | Clamp; prior toward the init; B weighted low |
| Off-orbit views stay kitchen-coloured | Measure; add a lower second orbit in the fill pass |
| Colour-only cannot add snow volume | Say so to the user: this is a texture edit |

**Unverified:**
- VACE training on spatial inpainting with depth in the hole;
- that latent blending helps;
- that Qwen accepts two input images;
- that back-projection gradients equal the alpha·T weights exactly;
- all thresholds;
- 14B memory with GW resident.

## 7. If VACE per-pixel keep fails (ranked)

1. **EX-4D** (Wan2.1-I2V-14B + LoRA trained on render holes; Apache-2.0; 48 GB). Inputs `color_video` + `mask_video`; the first frame is frozen.
2. **GEN3C-Cosmos-7B** (NVIDIA Open Model License; about 43 GB with offload; 121 frames). Takes several render buffers, but it changes visible pixels.
3. **TrajectoryCrafter** (academic licence only; 49 frames at 384×672; 28 GB).
4. **RGB-only VACE inpaint**, with depth in a second weak pass.

Do not use Voyager: its licence excludes the EU.

## GLOSSARY.md entries to add (I am read-only)

- **freeze loop**: this method.
- **K / G / B**: keep / generate / band pixels.
- **window −1**: the keyframe anchor step.
- **S0-S4**: the smoke tests above.
- **fill pass**: the G1NDiff Stage II style windows after the main loop.

## First 3 actions

1. Write `latent_masks` and `test_freeze_fit.py`, and check them on CPU against diffusers' `prepare_masks` sampling (indices [1, 5, …, 79]). No GPU needed.
2. Write `freeze_fit.py` and the S0b driver. Run the anchor + fit of `orbit_1.3B/w0/frames` on debug (GW env only). Inspect the coverage and fit grids.
3. Write `vace_server.py` and the two-process SLURM script. Run S1: one per-pixel window with the hole A/B.

**Files:**
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/gaussian_wrapping/vace_edit.py
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/gaussian_wrapping/completion_gs.py
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/gaussian_wrapping/robust/losses.py
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/slurm/vace_smoke.sh
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/output/editing/vace/mip360_kitchen/orbit_1.3B_ref/orbit_stats.json