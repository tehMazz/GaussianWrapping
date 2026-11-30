# WanVACEPipeline mechanics for the Video, Fit, Freeze, Video loop

Checked against the installed code: diffusers 0.39.0 (`diffusers/__init__.py:1`).
- **P** = `/leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/lib/python3.11/site-packages/diffusers/pipelines/wan/pipeline_wan_vace.py`
- **T** = `.../diffusers/models/transformers/transformer_wan_vace.py`
- **S** = `.../diffusers/schedulers/scheduling_unipc_multistep.py`
- Model configs come from `/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-{1.3B,14B}-diffusers/*/config.json`.

## 0. Data flow in one call (what matters for the loop)

1. `video` and `mask` are converted to tensors (`preprocess_conditions`, P:414-512).
   - The video is normalized to [-1, 1] (`image_processor.py:219`).
   - The mask becomes `(m+1)/2` in [0, 1] (P:454-455). With no mask, it is all ones (P:457).
2. `prepare_video_latents` (P:554-565) builds the context latents:
   - The mask is thresholded at 0.5: `mask = where(mask>0.5,1,0)` (P:558).
   - `inactive = video*(1-mask)` and `reactive = video*mask` (P:559-560).
   - **Each is VAE-encoded separately** (P:561-562), normalized (P:563-564), then concatenated, giving 32 channels (P:565).
3. `prepare_masks` (P:581-631) gives 64 more channels. The full context is 16+16+64 = 96 channels, which matches `vace_in_channels=96` in the config (T:204). It is concatenated at P:924.
4. In the transformer, the context goes through its own `vace_patch_embedding`, a Conv3d with kernel = stride = (1,2,2) (T:219, T:328-333).
   - The first VACE block adds the patch-embedded noisy latent to it: `proj_in(control)+hidden_states` (T:103-104).
   - Each VACE block's output is **added as a hint** to the main stream at the `vace_layers`: `hidden_states + control_hint*scale` (T:360-362, T:375-377).
   - `vace_layers` is every 2nd layer of 30 (15 hints) for 1.3B, and every 5th of 40 (8 hints) for 14B (both configs).
5. **The noisy latent itself never contains the kept content.** It is pure noise or the user's `latents` (P:633-663). There is no inpainting-style replacement of known latents anywhere in the loop (P:959-1002).
   - "Keep" (mask 0) is therefore a soft condition: the model regenerates the kept pixels.

## 1. Masks: per pixel spatially, sampled per 4-frame group in time

The core of `prepare_masks` (P:614-625):
```python
new_num_frames = (num_frames + self.vae_scale_factor_temporal - 1) // self.vae_scale_factor_temporal   # 615
new_height = height // (self.vae_scale_factor_spatial * transformer_patch_size) * transformer_patch_size  # 616
new_width  = width  // (self.vae_scale_factor_spatial * transformer_patch_size) * transformer_patch_size  # 617
mask_ = mask_[0, :, :, :]                                                                                # 618
mask_ = mask_.view(num_frames, new_height, self.vae_scale_factor_spatial, new_width, self.vae_scale_factor_spatial)  # 619-621
mask_ = mask_.permute(2, 4, 0, 1, 3).flatten(0, 1)  # [8x8, num_frames, new_height, new_width]         # 622
mask_ = torch.nn.functional.interpolate(mask_.unsqueeze(0), size=(new_num_frames, new_height, new_width), mode="nearest-exact").squeeze(0)  # 623-625
```
The factors are temporal 4 = `2**sum([F,T,T])` and spatial 8 = `2**3` (P:199-200, VAE config `temperal_downsample=[False,True,True]`). Patch size is (1,2,2).

**Spatial: no information is lost.**
- The mask is rearranged with space-to-depth: each 8x8 pixel block becomes 64 channels on the H/8 x W/8 latent grid (P:619-622). The interpolate does not change H or W.
- The patch-embed conv then sees 2x2 latent cells x 64 = 256 mask values per token (T:219).
- So the network gets the exact per-pixel mask (on one frame per group), at token granularity 16x16 px.
- The inactive/reactive split (P:558-560) is also pixel-exact, frame by frame, before the VAE.
- The *generated content*, however, lives at latent resolution, 8x8 px x 4 frames. The VAE receptive field blurs across mask borders.
- H and W must be divisible by 16, otherwise `.view` fails (P:619). `check_inputs` raises on this (P:342-351).

**Temporal: one pixel frame is sampled per latent frame (`nearest-exact`).**
- I ran the same interpolate on CPU. For 81 frames, latent frame k reads the mask of pixel frame `floor((k+0.5)*81/21)`:
  `[1, 5, 9, 13, 17, 21, 25, 28, 32, 36, 40, 44, 48, 52, 55, 59, 63, 67, 71, 75, 79]`.
- For 33 frames: `[1,5,9,12,16,20,23,27,31]`. For 17 frames: `[1,5,8,11,15]`.
- The causal VAE groups frames as latent 0 = frame 0 alone, and latent k>=1 = frames 4k-3..4k.
- So the mask channel is **shifted by up to one group**:
  - Latent 0 (frame 0) reads frame 1's mask.
  - Latents 1-6 read the first frame of the *next* group (5, 9, ..., 25).
  - From latent 7 on it is roughly aligned (28 ∈ 25-28, ..., 79 ∈ 77-80).
- The masks of the other three frames in each group are ignored by the mask channel. They only act through the pixel-exact inactive/reactive split.
- From memory, the original ali-vilab VACE `vace_encode_masks` does the same reshape plus `nearest-exact`. If so, the model was trained with this offset. **Unverified**: I did not open the VACE repo.

**This shows in our data.** In `orbit_1.3B/orbit_stats.json`, w1 keeps local frames 0-15 (global 65-80):
- Latent 4 (local 13-16) gets frame 17's mask, which is white, so for the mask channel those kept frames 13-15 count as "generate".
- Their kept PSNR drops: 28.5 / 27.5 / 26.6 dB, against 30-33.8 dB for the rest.
- Same in w2 (frames 143-145: 24.5 / 23.8 / 23.7) and w3 (frames 208-210: 24.7 / 23.9 / 23.6).
- There is also a period-4 pattern: the last frame of each group is about 2 dB lower (w1: 69 → 30.5, 73 → 30.1, 77 → 30.3).

**Rule for the loop:** put keep/generate boundaries on latent-group edges. Take frame 0 as its own group. For per-frame coverage masks that change inside a group, keep a pixel "kept" only if it is covered in all 4 frames of the group (intersection), and also in the frame the mask channel samples.

## 2. Kept RGB (mask 0) and depth control (mask 1) in the same frame

**Mechanically: yes.**
- Build each conditioning frame as `F = M*depth + (1-M)*frozen_render`, with the matching per-pixel mask M.
- Then inactive = render with the holes at 0 (= mid-gray in [-1,1], not black) and reactive = depth in the holes, gray elsewhere (P:559-560).
- Both are encoded, and the 64-channel mask tells the model which is which.
- Soft (feathered) mask values pass into the 64 mask channels unchanged, because `prepare_masks` receives the un-thresholded mask (P:923). Only the video split is thresholded (P:558).

**Was it trained this way?**
- Known from the VACE paper (Jiang et al. 2025, "VACE: All-in-One Video Creation and Editing", from memory): inputs are a Video Condition Unit (text, frames, mask), with "concept decoupling" into reactive F·M and inactive F·(1−M). Tasks are T2V, R2V, V2V controls (depth, pose, flow, scribble, gray, layout), MV2V (inpaint, outpaint, extension) and composite "Anything" tasks (Move / Swap / Reference / Expand / Animate-Anything).
- What we already run is the *temporal* composition: some frames kept, some frames depth-controlled. That is "extension + control", and it works empirically (our runs).
- **Unverified**: whether the training set contains *spatial* inpainting where the hole carries depth (inpaint with structure guidance in the hole), and whether that is a trained composition or only an inference-time combination.
- **Unverified**: in VACE's own inpainting preprocessing, the hole may carry gray or source pixels in the reactive stream. If so, depth inside a hole is out of distribution.
- **Recommendation**: a 1-window smoke test with a synthetic half-frame mask before building the loop on it.
- **Fallback if it is poor**: put the frozen render into *all* pixels of the frame as the reactive stream with mask 1. That is plain V2V restyle, so drift returns.

## 3. Kept pixels are not reproduced exactly; paste them back

- Kept content is reproduced only approximately, for two reasons:
  - It passes through VAE encode/decode.
  - **More importantly, it is regenerated**: kept pixels only act as additive hints (T:360-362). The noisy latent is never clamped to them.
- Measured: 32.0 dB for the keyframe slot in w0 (`orbit_1.3B/w0/stats.json`), 30-34 dB in w1, 26-30 dB in w2/w3 (the content is harder, plus the group-offset effect from section 1). So it is model deviation on top of the VAE ceiling, not only the VAE.

**Recommended practice for "frozen" semantics:**
1. **Latent blending during denoising** (RePaint / Blended-latent style). Use `callback_on_step_end` (P:1004-1011; `"latents"` is an allowed tensor input, P:175, default P:714). After each step, set:
   `latents = M_lat*latents + (1-M_lat)*((1-σ)*z_keep + σ*ε)`, where
   - `σ = pipe.scheduler.sigmas[pipe.scheduler.step_index]` (flow: `alpha=1-σ`, S:629-631),
   - `z_keep` = the normalized VAE latent of the frozen render (normalization as P:547-556),
   - `M_lat` = the kept mask at latent granularity (8x8 px, 4-frame groups; erode by one latent cell).
   - Caveat: UniPC is multistep and keeps `model_outputs` / `last_sample` (S:470-474), so editing latents between steps breaks its corrector history a bit. **Unverified** how much this hurts. Alternatives: blend only for the first ~70% of steps, or switch to a first-order Euler flow scheduler (also unverified at 30 steps).
2. **Pixel paste-back after decoding**: `out = Mf*gen + (1-Mf)*frozen_render`, where `Mf` is the generate-mask dilated by about 8-16 px and Gaussian-feathered. This is needed because even with blending the decoder is not exact.
   - Seams come from colour/brightness mismatch at the border (we already see brightness drift, mean 198 → 177).
   - Use a feather band at least as wide as one latent cell (8 px). Optionally match colour statistics or blend in the gradient domain (Poisson) inside the band.
3. **Better for the fit**: do not rely on pasting. Supervise the *new* Gaussians only on generate pixels, with a border band excluded or down-weighted.
   - The frozen Gaussians cannot move: freeze params plus grad hooks, as in `gaussian_wrapping/completion_gs.py` around lines 160-184 (cited by the caller, not re-read here).
   - Then the paste-back only matters for visualization, and border inconsistencies cannot corrupt the frozen set.
   - Keep the training bilateral grid off (`beags_finetune.py:149-151`, per the caller's context, not re-checked).

## 4. SDEdit / partial-noise refinement (analog of G1NDiff Stage III)

- There is **no `strength` argument**.
- `latents` is returned as-is when given (P:645-646). It is used directly as x_T (UniPC `init_noise_sigma` is 1 for flow; not otherwise checked).
- Timesteps are always the full schedule: `self.scheduler.set_timesteps(num_inference_steps, device=device)` (P:905-906), called *inside* `__call__`. So pre-setting the scheduler is overwritten.
- `set_timesteps` accepts `sigmas=` (S:318-324), but the pipeline does not forward it.

Recipe (wrap the scheduler):
```python
s = pipe.scheduler; orig = s.set_timesteps
def sdedit_set(n, device=None, **kw):
    orig(n, device=device, **kw); k = K          # K = first step index to run
    s.timesteps = s.timesteps[k:]; s.sigmas = s.sigmas[k:]; s.num_inference_steps = len(s.timesteps)
s.set_timesteps = sdedit_set
z0 = ((vae.encode(render_video).latent_dist.mode() - mean) / std)   # same normalization as P:547-556
sig = s_sigmas_after_shift[K]; latents = (1 - sig) * z0 + sig * randn_like(z0)
```
- The step index then starts at 0 of the sliced list: `_init_step_index` uses `index_for_timestep` when `begin_index` is None (S:1137-1151).
- `num_warmup_steps` (P:950) only affects the progress bar.
- **With reference images**, `latents` must include the `num_ref` prepended latent frames: the shape is `num_frames + 4*num_ref` pixel frames (P:937). Otherwise the frame-count warning at P:944-947 fires. Prepend the (noised) reference latent.
- **Choose by σ, not by step fraction.** Flow sigmas are shifted: `σ = 3σ'/(1+2σ')` (S:428-434, flow_shift=3).
  - With 30 steps, skipping 15 steps still leaves σ ≈ 0.75 (heavy re-noising).
  - For a light refinement at σ ≈ 0.3-0.4, start at about step 24-25 of 30 (base σ' = σ/(3−2σ) ≈ 0.15-0.18).
- For the refinement pass, still pass `video`/`mask`: the depth control as reactive, or the frozen render as inactive for regions that must stay.

## 5. Frame count, resolution, reference images, conditioning_scale

- **Frames**: must be 4k+1. Otherwise it is silently rounded *down* with a warning (P:839-843). Wan was trained up to 81 frames; longer is **unverified**.
- **Resolution**:
  - H and W must be multiples of 16 (P:350-351).
  - If the video area is larger than `height*width`, the video is downscaled. Non-multiples of 16 are floored with a warning (P:433-444).
  - 768x512 is fine (393k px, under 832x480 = 399k).
  - 1.3B was trained at 480p; the 14B was trained at 480p and 720p (from memory, unverified).
- **reference_images**:
  - Each image is resized to fit, centred on a **white** canvas (`torch.ones`, P:498-509), and encoded as **one extra latent frame** prepended to the context (P:568-578).
  - Its reactive half is zeros (P:576) and its mask channel is zeros, i.e. "keep" (P:626-629).
  - The noise latents get `+num_ref` latent frames (P:937, P:648). These are stripped before decoding (P:1024), so the output has exactly `num_frames` frames. The `out[-len(idx):]` in `vace_edit.py:156` is harmless but redundant.
  - Only `batch=1` is supported (P:600-604).
  - VACE's R2V was trained for subject/"anything" references, usually on a clean background. A whole scene keyframe as reference is out of the intended use: **unverified** whether it anchors the style (that is what job 65301223 tests; its `w0` exists, not analyzed here).
- **conditioning_scale**: a float, or a list/tensor of length `len(vace_layers)` (15 for 1.3B, 8 for 14B) (P:873-886).
  - It scales each hint added to the main stream (T:362/377).
  - It is global over space and time: there is **no per-frame or per-pixel strength**.
  - It is the same in the CFG unconditional pass, which also receives the control (P:989-999).

## 6. Where and how the 1.3B orbit drifts

Settings: 4 windows, stride 65, overlap 16, 30 steps, CFG 5, cond_scale 1 (`orbit_1.3B/w*/stats.json`).
- Frame owners: w0 = 0-80, w1 = 81-145, w2 = 146-210, w3 = 211-259. Seams at 80, 145, 210 and 259.
- Grid frames:
  - orbit `grid.jpg`: 0, 43, 86, 130, 173, 216
  - w0 `grid.jpg`: 0, 20, 40, 60, 80
  - w1 `grid.jpg`: 65, 85, 105, 125, 145
  - w2 `grid.jpg`: 130, 150, 170, 190, 210
  - w3 `grid.jpg`: 195, 215, 235, 255, 15

What the images show:
- **Frames 0-~85: faithful.** Snow-covered table, placemat outlines kept as grooves in the snow, snowy red glove, plants and chairs in the background. Matches the keyframe and `smoke/w0_keep/grid.jpg` (33 frames, also faithful; there the glove turns red/black with snow and the chair backs turn white and frosted).
  - The first invention is already at the w0 end: frame 80/81 (seams.jpg row 1) shows a **snowy conifer at the top-left**, where GW has a houseplant.
- **About 105-145 (w1): background and materials start to change.**
  - The chair turns bright orange-wood.
  - **The bulldozer tracks get a red/brown underside** (GW: black rubber) from about frame 105.
  - At 125 snowy conifers appear behind the chair. **At 145 the background is an outdoor snowy pine forest** (seams.jpg row 2).
  - The placemat grooves fade by about 125-150.
- **150-210 (w2): scene identity is lost.**
  - From 170: small wooden chairs and a white/wood cabinet appear where GW has a bowl, bottles and glasses on the far table.
  - The bulldozer seen from behind gets yellow wheel discs with a diagonal bar (GW: grey hubs) and brown/orange plank-like "wooden" bodywork, which is the cartoonish look.
  - The image is more saturated blue-white and CG-like.
  - In the GW disparity control these far regions are dark and low-contrast (`disparity_range` 2-98% global percentile, `vace_edit.py:51-68`), so the control barely constrains them.
- **211-259 (w3): same invented outdoor furniture and forest.** At about 255 it snaps back to the keyframe look (grooves, glove), because the loop-closure frames 0-15 are kept. That makes the visible 259 → 0 seam.

Numbers (`orbit_stats.json`):
- **Consecutive-frame difference / GW difference:**

| Frames | Mean ratio |
|---|---|
| 0-189 | 0.39-0.57 |
| 190-259 | 0.70-0.85 (max 1.14 at seam 259) |

  Flicker and texture boiling roughly double in the last third.
- **Seam differences:**

| Seam | Edit diff | GW diff |
|---|---|---|
| 80 | 11.2 | 16.8 |
| 145 | 12.6 | 18.2 |
| 210 | 16.0 | 17.0 |
| 259 | 18.6 | 16.4 |

- **Kept PSNR:** w1 30-33.8 dB, w2 23.7-29.9 dB, w3 23.6-30.8 dB (overlap). Loop frames 0-15 in w3: 26.3-32.6 dB, lowest at frames 0-1 next to the generated frame 259.

Likely contributors to the drift:
1. Content never seen in the keyframe (back side, far table) is free under weak far-field depth.
2. Each window conditions only on 16 frames of the *previous viewpoint*, so errors compound.
3. The kept frames are re-generated, not clamped (section 3).
4. The prompt says "snow on the chairs and the floor ... orbits", and `NEG` contains "messy background" (`vace_edit.py:42-43`), which plausibly pushes away from the cluttered kitchen counter. **Unverified** as a cause.

**For the frozen-Gaussian loop:** the drift starts exactly where new, unseen content enters (about frame 80+). Reprojecting the frozen Gaussians as per-pixel inactive content with latent blending plus a masked fit (sections 1-4) attacks causes 2 and 3 directly. Cause 1 still needs either more keyframes (G1NDiff Stage I coverage logic) or stronger far-field control.
