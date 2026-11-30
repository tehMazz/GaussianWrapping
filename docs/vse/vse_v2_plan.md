# VSE v2 plan: DATENeRF-style propagation and training-free VACE conditioning on old pixels

Scene: Mip-NeRF 360 kitchen, prompt "snowy winter". Date: 2026-11-28.
This plan edits no files and launches no jobs.
"Measured" means read from stored outputs or logs. "Guess" means unknown until the smoke runs.

**In one paragraph.** DATENeRF's core rule: copy every pixel that an already-edited view shows into the next view. The diffusion model fills only the rest. Repeat view after view until every view is edited, then refit and polish. VSE already does this for the key K0. It does not do it for the content the arcs generate, and it does not reach the far views. VSE v2 adds that loop. It also adds three training-free changes inside VACE so that old pixels really condition the new frames:
1. Hold copied pixels exactly during sampling.
2. Stop VACE from regenerating pixels we keep anyway.
3. Show VACE earlier frames as kept context.

GAVIS helps choose where the next window or key goes. We test in two steps. Step 1 is one VACE-only debug job on the stored U window. Step 2 is one fit with the best VACE arm.

---

## 1. What arXiv 2404.04526 does, and which parts we take

**DATENeRF** ("Depth-Aware Text-based Editing of NeRFs", Rojas et al., KAUST + Adobe, ECCV 2024). The code was never released.

1. It edits views with Stable Diffusion plus a depth ControlNet on NeRF disparity (scale 0.5, CFG 7.5, 20 DDIM steps).
2. It edits views one at a time. The next view is the one that receives the most reprojected edited pixels (greedy order).
3. It warps edited pixels into the next view with NeRF depth and a depth test. Only pixels no edited view sees get inpainted. The paper calls this "projection inpainting".
4. "Hybrid" schedule: the warped pixels are held for the first 5 of 20 steps, then the model redoes the whole region. Holding all 20 steps drifts and stretches. Holding none is inconsistent between views.
5. It fits the original NeRF on all edited views (1000 iterations). Then it runs an Instruct-NeRF2NeRF-style update: re-edit a view at noise strength 0.5-0.8 every 30 iterations, 4000 iterations in total.
6. The evidence is thin: CLIP metrics only, 24 prompts, 3 scenes. Projection inpainting raised CLIP direction consistency from 0.688 to 0.707.
7. One point is unclear. Eq. 2 warps from the reference view, but Alg. 1 and the figures chain from the previous view.

**Noise levels in our terms.** We use flow noise level σ: 1 = pure noise, 0 = clean. Our VACE schedule is UniPC, 30 steps, shift 3. Measured from the installed scheduler: step 6 = 0.923, step 11 = 0.838, step 14 = 0.775, step 19 = 0.635, step 22 = 0.523.
- DATENeRF's release point (DDIM t ≈ 701-751) is σ ≈ 0.77-0.81, which is step 13-14 of our 30.
- Its 0.5-0.8 refine strength is σ ≈ 0.62-0.84, which means starting at step 11-19.

This mapping is ours, not the paper's, and assumes the SD1.5 schedule.

| DATENeRF part | Taken? | Where in VSE v2 |
|---|---|---|
| Warp all edited views in, generate only the rest | Yes | V3 (sequential K), V6 (far windows) |
| Greedy order by overlap | Yes | Fan order H+ → U → H- (U overlaps H+ most); V7 ranks far windows |
| Edit every view, not only near ones | Yes | V6, which targets failure (a) |
| Re-noise renders of the fit and refit | Yes, after at least one far window | V8 |
| Depth conditioning | Already have it | The "depth hole" |
| Release held pixels after 5/20 steps | **No, not as is** | We paste K back exactly after decoding. A release lets VACE move K pixels that we then overwrite, which can only add seams. We hold K to the end (V1). Release without paste-back is an open question (Section 7). |
| Grounded-SAM 3D masks | No | Our edit is global |
| View-dependent prompts ("seen from behind") | Fallback only | If far windows invent outdoor content |

---

## 2. The training-free toolbox

How old pixels condition new frames in VSE v2:
- **Copy them as kept pixels** (V3, V6).
- **Hold them exactly inside the sampler** (V1, V2).
- **Put whole old frames in the window as context** (V4).
- **Start from a noised composite** (V5, V8).
- **Feed them to the image editor for a new key** (V9).

### Techniques we use (verified arXiv ids)

| Technique | arXiv | What it does, in one line | Where it hooks in our code |
|---|---|---|---|
| DATENeRF projection inpainting + greedy order | 2404.04526 | Warp everything already edited into the next view; generate only uncovered pixels; next view = most overlap | `vse_s3.py` `step_fan_render` / `render_arc` sources (V3); chain windows (V6) |
| DATENeRF dataset update (with Instruct-NeRF2NeRF) | 2404.04526 §3.4; 2303.12789 | Re-noise renders of the fitted model at strength 0.5-0.8, regenerate, refit | New refine step in `vse_s3.py` (V8) |
| x0 (Tweedie) replacement, DDNM form | 2212.00490 (same idea in ViewExtrapolator 2411.14208 and WorldForge 2509.15130) | At every step, set the model's clean-image guess to the known latent on kept cells | Wrap UniPC `convert_model_output`; new `beags/vace_hooks.py` (V1) |
| RePaint / Blended Latent Diffusion | 2201.09865 / 2206.02779 | Overwrite kept latents with the noised known latent after each step | Reference only: when held to the end it gives the same result as V1 |
| VACE extension task (kept context frames) | 2503.07598 | Frames with mask 0 are kept, and every token attends to them in full 3D attention | New request builder in `beags/vse_masks.py` (V4) |
| SDEdit / CamTrol | 2108.01073 / 2406.10126 | Start sampling from a noised guide video instead of pure noise | `set_timesteps` slice plus `latents=` in `vace_edit.py` (V5, V8) |
| Text2Room / LucidDreamer / ViCA-NeRF | 2303.11989 / 2311.13384 / 2402.00864 | Keep a 3D memory of generated content; earlier edits win where sources overlap | Sequential warp sources, source priority "key first, then acceptance order" (V3) |
| GAVIS directional visibility | 2605.30342 | How well each part of the scene was seen, and from which direction | Ranking the next window or key (V7); Section 3 |
| Differential Diffusion | 2306.00950 | Per-pixel strength: each pixel is released at its own step | Only in the optional soft-trust arm (Section 3, use 3) |
| GeM-NR multi-image refine | 2606.05142 | Edit a new view with [render, warped edited content] as two inputs | `vace_edit.py qwen` request (V9). The mechanism is from the full text; the editor details are unverified. |
| CamTrol++ chunk rule | 2609.03639 | At most about 15-25° of new rotation per generated chunk | Far window size (V6) |

**Evidence base.** arXiv 2602.14157 (ICLR 2026 workshop) tested training-free guidance on Wan2.1 text-to-video. Context PSNR on kept pixels:

| Method | Context PSNR |
|---|---|
| DDNM-style projection | 30.0 dB (best training-free) |
| Blended | 27.0 dB |
| FlowChef | 25.2 dB |
| Trained Wan2.1-VACE | 32.7 dB |

VACE plus guidance was never tested, so the table does not predict a gain on top of VACE.

### Techniques we reject

| Technique | arXiv | Why not |
|---|---|---|
| Gradient-guided samplers: DPS, MCG, PSLD, STSL, CoPaint, OT-ODE, D-Flow, Flow-Priors | 2209.14687, 2206.00941, 2307.00619, 2312.00852, 2304.03322, 2310.04432, 2402.14017, 2405.18816 | Need backprop through the 1.3B DiT over 81 frames: 3-5x the time and tens of GB. On Wan2.1, projection is as good or better (2602.14157). |
| FlowChef | 2412.00100 | Worst training-free method on Wan2.1 video (cPSNR 25.2) |
| Pixel consistency through the VAE decoder: ReSample, FlowDPS | 2307.08123, 2503.08136 | About 27 GB of decoder activations per latent frame at 768x512 (estimate scaled from a CPU test). Maybe later, on seam crops only. |
| Go-with-the-Flow, Reangle-A-Video | 2501.08331, 2503.09151 | Need fine-tuning or a LoRA (forbidden) |
| Warped-noise priors | 2504.03072, 2411.01212 | Models without fine-tuning degrade with correlated noise (Go-with-the-Flow appendix) |
| FIFO-Diffusion | 2405.11473 | Needs a timestep per frame; the WanVACE transformer takes one per clip |
| NVS-Solver posterior variant | 2405.15364 | About 1 h per 25 views. We keep only its idea that trust should drop with pose distance. |
| Key K/V injection: RefDrop, ContextFlow | 2405.17661, 2509.17818 | Mostly redundant: K0 is already a reference slot that every token attends to. The extra K/V share its RoPE positions (rotary position codes) and push toward copy-pasting the key layout. Out of distribution. Last priority. |
| Lockstep 3D sync of arcs: SyncTweedies, VcEdit; one joint 161-frame call | 2403.14370, 2403.11868 | Strongest cross-arc consistency, but needs decode, fit and encode inside the sampling loop, or more than 81 frames (outside Wan's training range, +55% time). Only if V3 and V4 fail. |
| Correspondence-gradient guidance | 2511.22228 | Needs decoder backprop. Its 3DGS-level evidence is ambiguous: render MEt3R is about 0.21 for almost every method. |
| KV-Lock | 2603.09657 | Its own table shows no kept-pixel gain over VACE |
| ViP3DE, SyncNoise | 2511.23172, 2406.17396 | Training-free status not confirmed |
| SceneScape decoder fine-tune | 2302.01133 | Per-frame test-time training; paste-back already makes K exact |
| DATENeRF early release with paste-back kept | 2404.04526 | Incoherent (Section 1) |
| `beags/visibility.py` field as a pixel mask | 2605.30342 | Saturates for our edited set (Section 3) |
| Upward chain (U2) | (ours) | Cannot reach the far cameras (V6) |

---

## 3. GAVIS in VSE: exactly how we use it

**What GAVIS is.** Xue et al., CVPR 2026. Note: `beags/visibility.py` line 1 says "Xu et al."; the first author is Shangjie Xue, and Danfei Xu is the last author. For every Gaussian it stores how visible the Gaussian was from each camera direction. Visibility = transmittance in front of the Gaussian times a direction kernel exp(κ(d·d_cam − 1)). It was designed for 10-80 views.

**Why our current code cannot be used as is.** Our edited set E is K0 plus 48 accepted arc frames, all within 25° of K0. A CPU check of `beags/visibility.py` (SH degree 2, κ = 1, AM-GM bound, N = 49) found three problems:
- It gives v = 1.000 at every query angle from 0 to 180° for any Gaussian E sees.
- It reads 0.99 for a Gaussian that is only 10% unoccluded.
- Raising κ to 5-10 creates a false "seen" lobe at 180° (v ≈ 0.99).

So the field says "seen by someone" and nothing else.

A working version stores one value per edited camera and Gaussian: a table of 920,848 x 49 entries in fp16, about 90 MB. It reads the table exactly, with no SH, takes the max over cameras and uses κ ≈ 8. Its readings are v = 1.0 up to 25°, 0.55 at 45°, 0.16 at 60° and 0.003 at 90°.

**Use 1 (main): choose the next far window and the second key.**
1. Build visibility from the edited cameras only: K0 plus the accepted frames, after every new window.
2. Compare two builds in one diagnostic:
   - (a) `beags/edit_lobe.py`, which already exists. It builds a per-Gaussian cone of edit-supervised evidence from the edit-target cameras, with direction confidence c_i(d) and the s/e/r pixel maps. It does not saturate.
   - (b) The exact per-camera table above, as a new `beags/edit_visibility.py`.
3. For each candidate camera, score **unseen mass**: the sum over pixels of (1 − seen score), counting only pixels with original alpha > 0.5.
4. Rules for a next key: seen share in [0.15, 0.6], at least 20° from every E camera, never a held-out evaluation camera.
5. Check the top 3 with the exact pixel coverage map C_E (`vse_coverage.coverage_at`) before choosing.

**Use 2: diagnosis.** For each far camera, report the covered share and the angle to the nearest edited camera that covers it. This tells us whether a window or a second key is the cheaper next step.

**Use 3 (optional, needs your decision): soft trust for pixels seen only at a grazing angle.**
- It works per pixel, not per Gaussian: seen_conf = max over edited images of [depth test passes] x exp(κ(cos θ − 1)). θ is the angle at the surface point between the source ray and this frame's ray.
- It is the same idea as the existing `--ev_demote_src_deg`. Pixels with low seen_conf would move from K to a Text2Tex-style "update" class that VACE may regenerate.
- This conflicts with the keep rule ("warp-K pixels are never demoted"), so it runs only if you agree.

**What GAVIS must not do:**
- Decide keep vs generate from rendered alpha. The rule is that geometry decides.
- Act as a pixel mask built from the per-Gaussian field. Each Gaussian's footprint blurs the field over about 10-25 px at table depth (estimate).

---

## 4. The VSE v2 pipeline, step by step

New parts are marked **[new]**.

1. **Key K0** (unchanged). Qwen-Image-Edit-2511 edits one GW render. The edited set E starts as {K0}.
2. **Fan order [new].** H+ first (it exists, from S2), then U, then H-. Today 53-56% of U's generated pixels are also generated by H+ (measured), so U goes second.
3. **Window inputs [new: sources].**
   - K/B/G for each arc frame come from `warp_multi` over ALL of E: z-buffer, depth agreement, stretch check, backward test. Priority: key first, then acceptance order ("first edit wins").
   - Depth: original depth D0, with MoGe D_hat on generated pixels (`--cov_depth d0`). Never the fitted model's depth.
   - K colour: the warped stored colour of the winning edited image (`--k_colour warp`). The colour must not come from a render of a model that never saw that content.
4. **VACE window [new hooks].**
   - x0-pin (V1): kept latent cells are held exactly to the end.
   - Group masks (V2): VACE's mask stops calling kept pixels "generate".
   - Optional context frames (V4): old accepted frames from the earlier arc sit in the same 81-frame window as kept frames.
   - Optional layout start (V5): sampling starts at σ 0.92 from the noised composite.
   - Inputs otherwise as today: depth hole, K0 as reference, 30 steps, CFG 5, seed 0.
5. **Paste-back** (unchanged): K exact, ring colour match, 8 px inward feather.
6. **Depth for G** (unchanged): MoGe-2 differential D_hat = D0 + s·(MoGe(edit) − MoGe(orig)).
7. **Accept and grow [new].** Frames 1, 5, ..., 61 become targets and join E. They are K sources for every later window.
8. **One fan fit from the original GW** with recipe c_unc2_pkey05_it8k. Geometry stays free.
9. **Far windows [new] (V6).**
   - Continue H+ and H- sideways only, at most 25° per window. K comes from E, frame 0 is the parent's stored target (not a fit render), and the x0-pin is on.
   - Windows are ranked by V7.
   - Each window adds about +0.04 far covered share (measured on C1: 0.566 → 0.606). Reaching ±175° needs about 5-6 windows per side.
10. **Second key [new] (V9)** where the chain stalls (first frames < 60% K). The camera comes from V7. Qwen gets [render, warp of E] as two images.
11. **One refit from the original over all targets [new]** (`STAGE=refit_all`).
12. **Refine round [new] (V8).** Render the fit along 1-2 far paths. Re-noise to σ 0.62-0.84, pin only E-warped K, add the generated pixels as targets, warm refit with geometry free.
13. **Evaluate** every step on two edited sets, E_old and E_new (Section 6). Show grids of at least 5 views with a title on every column, and the 10-view fit replay video for every fitted arm.

---

## 5. Arms, ranked

Codes V0-V9 are new; they avoid the existing T5, E1, E3 and DN names.

All new flags default to today's behaviour, so old runs stay byte-identical. Register every new `vse_s3.py` flag in `FP_OWN` with a `LEGACY_FLAGS` default, so `check_args` does not invalidate copied arms.

`vse_s3.py` is being edited right now (4787 lines at 08:15 today, 4174 lines an hour earlier). This section names functions, not line numbers. Rebase before freezing the code.

### V0: calibration (not an arm, runs first)

- **What:** three measurements on the stored U request.
  - base0: same seed 0, with the hook installed at weight 0. This checks reproducibility against the stored frames.
  - base1: seed 1. This shows how much two samples of the same arc differ (the seed floor).
  - VAE ceiling C: encode then decode the U input, then PSNR on K pixels. No latent method can keep K better than this.
- **Why:** every bar below is relative to these numbers. If C is close to today's 34 dB, pinning only buys seam quality.
- **Code:** the `probe` subcommand (V1) plus the `ceiling` arm.
- **Cost:** 2 x 175 s + about 30 s (the encode/decode time has not been measured).

### V1: x0-pin (hold kept cells exactly to the end)

- **What:** at every step, UniPC turns the model output into a clean-image guess x0. We overwrite that guess on kept latent cells with z, the encoded K content. A latent cell is 8x8 pixels x 4 frames; latent 0 is frame 0 alone. The predictor, the corrector and the solver history all read this guess, so kept cells follow (1 − σ)·z + σ·noise exactly and end at z.
  - CPU test with the real Wan scheduler config: maximum deviation 6e-6, final 2e-7.
  - A blend in `callback_on_step_end` also ends at z when held to the end. At any release or soft weight, though, it jumps by up to about 1.15 latent std at σ 0.775. So we use the clean-estimate hook.
  - Cells pinned: those whose 8x8 pixels are "keep" in the request mask in all frames of their group, eroded by 1 cell. Reference slots are never pinned. Paste-back stays.
- **Code changes:**
  - New file `gaussian_wrapping/beags/vace_hooks.py` (pure torch, CPU-testable):
    - `pin_cells(masks, n_ref, erode=1, mode="mask", cls=None)` returns a tensor of shape (1, 1, n_ref+21, H/8, W/8).
    - `encode_norm(pipe, frames, H, W)` = `vae.encode(v).latent_dist.mode()`, then `(z − config.latents_mean) / config.latents_std`. Divide: the pipeline's own variable `latents_std` is 1/std.
    - `install_x0_pin(sched, z, cells)` wraps `sched.convert_model_output` and returns `undo()`.
  - `gaussian_wrapping/vace_edit.py`:
    - `load_pipe`: `--scheduler {unipc,euler}`, default `unipc` (`euler` = FlowMatchEulerDiscreteScheduler with shift 3, a fallback only).
    - `run_pixels`: install before `pipe(...)`, undo in `finally`. `cmd_pixels` reuses the pipe across requests.
    - `pixels` flags: `--pin {off,x0}` default `off`, `--pin_erode 1`, `--pin_cells {mask,group}` default `mask`.
    - New stats: `kept_psnr_Kclass_raw` (all cls == K pixels, frames 1-64), `ring_psnr_db`, and the pin config.
    - New subcommand `probe --request R --arms A:B:... --arm_cfg cfg.json --out_root D`. It loads once, applies per-arm overrides (seed, pin, pin_cells, mask_mode, init_sigma, request), writes `D/<arm>/` and skips arms whose `stats.json` exists. `cmd_pixels` would apply one flag set to every request, so it cannot do this.
  - `tests/test_vace_hooks.py` (CPU, real UniPC from `/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers/scheduler/scheduler_config.json`):
    - pinned cells end at z within 1e-4;
    - `--pin off` equals no hook exactly;
    - reference slots are untouched;
    - `pin_cells` matches a hand count on a toy mask.
  - `slurm/vse_v2_probe.sh`: qwenedit env, debug QoS, `-A IscrC_P2R-GS`.
- **Cost:** 0 extra model evaluations; one 81-frame VAE encode (estimated 10-30 s).
- **Expected:**
  - Raw kept PSNR on mask-keep pixels (U today 34.07 dB, measured) rises toward C − 1 dB.
  - Ring PSNR +1-2 dB (guess).
  - At fit level the change is within noise (≤ 0.3 dB), because paste-back already makes K exact in the targets. The value of V1 is that copied old pixels (V3, V4, V6) cannot drift inside VACE.
- **Risk:**
  - Blocky 8-px cell borders, softened by the 1-cell erosion and the paste-back feather.
  - K enters twice: in the noisy latent and in VACE's context. They agree, but this is untested.

### V2: group masks (stop VACE from regenerating kept pixels)

- **What:** VACE's 64-channel mask reads one pixel frame per latent ("nearest-exact"), which can belong to the next 4-frame group. To stay safe, `vse_masks.group_generate` marks latents 1-6 as "generate" wherever any LATER group has G. This is the mask chain.
  - Measured on U: frames 1-28 are 44.7% "generate" although frame 1 is 88% K.
  - VACE regenerates those K pixels, and we then paste them back.
  - V2 replaces the nearest-exact read with a max over each latent's own 4 frames, so the chain is no longer needed.
  - Measured: latent 2 keeps 0.708 of its cells instead of 0.521.
  - It also removes a conflict: 3.6-9.8% of eroded K cells at latents 2/4/6 are "generate" in the mask channel today.
- **Code changes:**
  - `beags/vace_hooks.py`: `patch_group_masks(pipe)` overrides `pipe.prepare_masks`. Latent 0 = frame 0; latent k = max over frames 4k−3..4k.
  - `beags/vse_masks.py`: new `chain=True` parameter on `group_generate` and `generate_masks`. `chain=False` means each latent marks only its own group's G.
  - `vace_edit.py pixels`: `--mask_mode {chain,group}`, default `chain`. With `group` it:
    - rebuilds the masks from cls (`req["cls_dir"]` or `<rgb_dir>/../cls`, with g_dilate 16);
    - saves them to `<out_dir>/mask_used/`;
    - patches `prepare_masks`;
    - forces `--pin_cells group`.
  - Paste-back is unchanged. Both masks mark every non-K pixel of a frame; they differ only on K pixels, which paste-back keeps exact anyway.
  - Test: add cases to the existing vse_masks tests (chain=False equals the OR over the own group; the patched `prepare_masks` equals the group max).
- **Cost:** as V1.
- **Expected:** `kept_psnr_Kclass_raw` rises more than with V1, because the chain-regenerated K pixels are now kept. The generate share of frames 1-28 drops to the true G+B share.
- **Risk:** mildly out of distribution, because Wan's own VACE uses nearest-exact.

### V3: sequential K, "seqK" (DATENeRF Alg. 1)

- **What:** U is rendered after H+. Its K comes from K0 plus H+'s 16 accepted targets, so snow that H+ generated becomes kept, pinned pixels in U. The full version then renders H- from K0 + H+ + U.
- **Code changes (`vse_s3.py`):**
  - Flags: `--fan_sources {k0,seq}` default `k0`; `--fan_seq U` (smoke) or `U,H-` (full).
  - `step_fan_render` with `seq`:
    - build H+'s targets first (`build_arc_targets` from the S2 files, as `step_fan_fit` does today);
    - sources = `[key_source(...)] + [target_source(ctx, t, g, src0, S) for t in load_targets(ctx, run, "H+")]`, the construction `step_chain_render` already uses.
  - Refuse `seq` with `--cov_depth fitted`. Under `fitted`, `target_source` takes depth from the S2 key state, which never saw H+'s generated content. Require `--cov_depth d0` and `--k_colour warp`.
  - Full version: DAG nodes `fan_render2`, `vace_fan2`, `moge_fan2` in `DONE`, `DEPS` and the node order.
  - `slurm/vse_s3.sh`: make `STOP_AFTER` work for `STAGE=fan` too (today it is a k1-only knob), so render+VACE+MoGe and the fit can be separate debug jobs.
  - Port the owner map, the `K_by_owner` stats and the tests from `vse_s3_seq.py` and `tests/test_vse_s3_seq.py`. They were written but never run on GPU.
  - **Control arm:** same code snapshot with `--fan_sources k0 --cov_depth d0 --k_colour warp`. It is needed because d0 changes the H-/U classes compared with the legacy `fitted` arcs of c_unc2.
- **Cost:** same VACE time. Per arm, two debug jobs: about 12-13 min (render + VACE + MoGe) plus about 14 min (fit + eval). Arm + control = 4 jobs + 1 coverage job.
- **Expected (guess):**
  - U's G share at frame 64: 0.269 → 0.12-0.20.
  - U arc replay (fit vs targets, W>0 pixels, today 28.2 dB): +0.5-1.5 dB.
  - Held-out near and far: small gains.
  - Judge on held-out metrics on both E's, key PSNR and L_fs. Do not judge on XA: copied pixels leave the XA set.
- **Risk:**
  - H+'s VACE and MoGe errors become hard K in U.
  - Blocky copied regions.
  - Smaller than hoped, if the fit's averaging of two snows is not the real problem (job 2b tests this).

### V4: context frames (VACE sees old frames with real temporal positions)

- **What:** one 81-frame window holds:
  - positions 0-15: H+ accepted targets 61, 57, ..., 1 (the camera walks back to K0);
  - position 16: K0;
  - positions 17-80: U frames 1-64.
  The first 17 frames are fully kept, so U's generated pixels are made with H+'s content in full 3D attention. Copying (V3) can only reach pixels the warp covers. V4 also works where it does not.
- **Code changes:**
  - `beags/vse_masks.py`: `context_request(arc_dir, ctx_targets, key, out_dir, n_ctx=16)` builds the stack, with zero generate maps for frames 0-16, group masks recomputed on the new stack, the depth hole for U's G, and `"offset": 17` in the request.
  - `vace_edit.run_pixels`: honour `offset`, so frames and kept PSNR map back to U's frame numbers.
  - Later fit-level use: `vse_s3.py --ctx_frames 0` (default off) and `--ctx_arc H+`. V1 pins the context frames too.
- **Cost:** one window (about 175 s). U frames 65-80 are no longer generated; they are never accepted anyway.
- **Expected (guess):** XA between U and H+ on pixels both arcs generate goes up by more than the seed floor: +1-3 dB on the low-pass version.
- **Risk:**
  - The camera speed jumps (H+ at 4x) and the path turns at K0, which is out of distribution.
  - VACE may paste H+ layout in the wrong place.
  - The convention "frame 0 = key" changes.

### V5: layout start (SDEdit / CamTrol)

- **What:** start at σ 0.923 (step 6; 24 steps run), on top of V1, from latents = (1 − s0)·enc(composite) + s0·noise. The composite is the warped edit on K and the key-state render on G (the original layout). G then starts from the real scene instead of pure noise.
- **Code changes:**
  - `beags/vace_hooks.py`: `install_sdedit(sched, sigma_start)` wraps `set_timesteps` (called inside `pipe.__call__`). It slices timesteps and sigmas at the first σ ≤ sigma_start and returns s0 and `undo()`.
  - `vace_edit.py`: `--init_sigma 1.0` (= off).
  - Noise: the same `randn_tensor((1,16,22,64,96), generator=torch.Generator().manual_seed(seed))` call the pipeline makes, so the A/B noise is identical. The reference latent is prepended as `prepare_video_latents` does.
- **Cost:** −6 steps (about 140 s per window).
- **Expected:** g_layout (fewer invented objects) up; g_edit_strength must stay ≥ 0.8x base0.
- **Risk:** G stays unedited (no snow on unseen chairs or floor). Sweep {0.92, 0.97} if g_edit_strength drops.

### V6: far windows (the only arm that can fix failure a)

- **What:**
  1. Re-render C1 from c_unc2's fan fit (a matched baseline). The old C1 targets in `s3/x1/render_x0eval` came from a different fan fit.
  2. Then grow sideways: C2 continues C1 by +25°; C1m continues H- by −25°.
  Settings for each window:
  - K from E with `--k_colour warp`. Under `render`, the chain's input is the smeared fit render on every pixel, and the pin would freeze that smear.
  - Frame 0 = the parent's stored accepted target.
  - x0-pin on.

  No upward chain. Measured: the 22 far cameras sit at elevation 10.8-43° and azimuth +63..+175 / −52..−173, while E already spans 30-45° elevation.
- **Code changes (`vse_s3.py`):**
  - `--chain_frame0 {fit,target}`, default `fit`.
  - Replace the hard-coded `CHAIN, PARENT = "C1", "H+"` with `--chain_arc` (default `C1`) and `--chain_parent` (default `H+`), plus UID entries.
  - New `STAGE=refit_all`: one fit from the original over K0 + fan + chain targets with the c_unc2 recipe (`fit_warp_targets` with the chain arcs appended).
  - `vse_coverage.py`: per-camera clean edit by angle band (45-70 / 70-100 / 100-133°), the new S alpha deficit, and the count of far training pixels that move from "held at original" (`--warp_uncovered orig --w_unc 2`) to "edited".
- **Cost:** about 15-19 min per window (one debug job). Matched C1 + C2 + C1m = 3 jobs. Both sides to ±175° = 10-12 windows. **Ask before that run.**
- **Expected:** far covered share +0.04 per window (C1 measured). Far clean edit on E_new ≥ control. Far glitter and S alpha deficit down. Far keep clean on E_old drops by design where far pixels become edited.
- **Risk:**
  - Chain drift (our orbit chaining went 32 → 26.6 → 23.7 dB). Mitigated because sources are E, never the previous decoded window, and the pin keeps them exact.
  - VACE invents outdoor content where far disparity is weak.
  - MoGe D_hat error grows far from K0.

### V7: next-window and next-key ranking (GAVIS use 1)

- **What:** Section 3, use 1.
- **Code changes:**
  - New `gaussian_wrapping/vse_next_view.py`: `score_cameras`, `pick_next_arc`, `pick_next_key`, `verify_top` (via `vse_coverage.coverage_at`).
  - New `beags/edit_visibility.py`: the exact table, κ = 8, max aggregation.
  - Diagnostic CLI `vse_gavis_diag.py` + `slurm/vse_gavis_diag.sh`: AUROC of each signal against C_E ∪ seen-only on the 22 far + 4 near cameras, and seen score against angle. Compare `edit_lobe` with the exact table.
  - Flag `vse_s3.py --grow_pick {kshare,gavis}`, default `kshare` (today's chain-start rule).
- **Cost:** one 10-min debug diagnostic, then seconds per ranking.
- **Expected:** no metric change by itself; more far coverage gained per VACE window.
- **Go bar:** AUROC ≥ 0.85 and the seen score falls monotonically with angle.
- **Risk:** with E only ±25° wide, everything far reads "unseen" at first. The seen-share band and the C_E check do the real selection.

### V8: refine round (DATENeRF dataset update)

- **What:** after at least one far window:
  1. Render the fit along 1-2 far paths.
  2. Start VACE at σ ∈ {0.838 (step 11), 0.775 (14), 0.635 (19)} from enc(K warp + fit render elsewhere).
  3. Pin only E-warped K, never fit-render K.
  4. Run MoGe and add the generated pixels as targets.
  5. Warm refit for 2000-4000 iterations with geometry free.
- **Code changes:**
  - `vse_s3.py` new `step_refine_render` (`STAGE=refine`).
  - New `--fan_start warm --start_state <path>`. Today only `key` and `orig` exist.
  - Reuses V1 and V5's `install_sdedit`.
- **Cost:** about 3 min per path + about 4 min of refit.
- **Control:** a warm refit with the same iterations and no new targets.
- **Expected (guess):** far clean edit +0.5-2 dB; S alpha deficit down.
- **Risk:** at high σ VACE restyles away from K0; at low σ it keeps the smear, or "repairs" toward the unedited look.

### V9: second key, GeM-NR style

- **What:** the camera comes from V7. Qwen-Image-Edit-2511 gets [GW render at K1, warp of E into K1] plus "The suggested appearance is in the second image." K1 joins E, and its arcs use V1-V3.
- **Code changes:**
  - The `vace_edit.py qwen` request gains `images: [render, warp]` and the instruction suffix (QwenImageEditPlusPipeline already takes several images).
  - Reuse `STAGE=k1` (`resolve_k_new` already refuses held-out cameras).
- **Cost:** Qwen about 266 s and 42 GB (measured), plus 3 K1 windows.
- **Risk:** Qwen regenerates the whole view (the G3 attempt-1 failure); K1's snow style differs from K0's.

### Combinations

- **VC1 = best of V1/V2 + V3 (+ V4 if it passed):** a pinned sequential fan, with old pixels copied and held exactly. About 5 debug jobs.
- **VC2 = full VSE v2:** VC1 + V6 on both sides ranked by V7 + V9 where the chain stalls + `refit_all` + 1-2 V8 rounds.
  - Cost: about 2-2.5 GPU-h on normal QoS. **Ask before launching.**
  - Targets (guesses): far covered share ≥ 0.85; far clean edit on E_new ≥ 23.5 dB; far glitter ≤ 100k px; key PSNR ≥ 36.0 dB; L_fs ≤ 1%; an opaque, snowy bulldozer and placemat at the 22 far cameras.

---

## 6. Smoke plan

### Before any GPU job (login node, CPU)

1. Rebase onto the current `vse_s3.py`. Write V1, V2, V4 and V5 code plus `gaussian_wrapping/vse_v2_probe.py` (`build`, `score`, `replay_split`).
2. Run each test file alone with `timeout 550` (the login node kills processes after 600 s of CPU): `tests/test_vace_hooks.py`, the vse_masks tests, `tests/test_vse_s3.py`.
3. Freeze the code: rsync `gaussian_wrapping/` and `slurm/` to `/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_v2`, and symlink `output/` and `logs/`.
4. `vse_v2_probe.py build`: copy the U request with a unique `out_dir` per arm. Build V2's group masks from cls and V4's context request. Everything goes under `output/editing/vse/mip360_kitchen/s3_orig/_v2_probe/U/`. Probe inputs are frozen: never read from `v2_*` arm dirs, which later jobs rewrite.
5. XA calibration on stored targets (CPU, about 3 s per pair): with D_hat depth vs D0-only depth, on raw PSNR, low-pass PSNR (Gaussian blur σ 4 px) and mean Lab ΔE.
   - Measured so far: H+→U overlap 56%, 18.9 dB, but a mean colour offset of only 0.0148 (about 4/255).
   - So the low PSNR may be texture or registration, not "different snow". The seed floor in job 1 decides.
   - Prototype: `/scratch_local/claude-132904/-leonardo-work-IscrC-EditGS-repos-CVPR2027-InpaintingPaper-BEA-GS-GWrap/d83c0177-8e5f-4e04-801a-1b7bcc50fb46/scratchpad/xarc2.py`. Copy it into the repo as `gaussian_wrapping/vse_xarc.py`; the scratchpad can be cleared.

### Job 1: VACE-only arms on the stored U request (one debug job, one VACE load)

Command (ARMS uses ":" because `--export` splits on commas):
```
cd /leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_v2
sbatch -A IscrC_P2R-GS --export=ALL,PROBE=output/editing/vse/mip360_kitchen/s3_orig/_v2_probe/U,ARMS=base0:base1:ceiling:V1:V2:V4:V5 slurm/vse_v2_probe.sh
```
Arms run in priority order. A resubmit skips arms whose `stats.json` exists.

| Arm | Settings | Time |
|---|---|---|
| (load) | VACE-1.3B | 150 s |
| base0 | seed 0, hook at weight 0 | 175 s |
| base1 | seed 1 | 175 s |
| ceiling | encode + decode only | ~30 s (unmeasured) |
| V1 | `--pin x0 --pin_erode 1` | ~190 s |
| V2 | V1 + `--mask_mode group --pin_cells group` | ~190 s |
| V4 | V1 + context request (H+ frames kept in the window) | ~190 s |
| V5 | V1 + `--init_sigma 0.923` | ~155 s |
| **Total** | | **~21-23 min** |

After the job, on CPU: `vse_v2_probe.py score --probe .../_v2_probe/U --baseline output/editing/vse/mip360_kitchen/s3/x1/render/vace/U`. It writes `probe_metrics.json` and two grids.

**Metrics:**
- **Kept PSNR on K**, two versions:
  - raw VACE vs input on mask-keep pixels, frames 1-64, pooled (existing; stored U = 34.07 dB);
  - `kept_psnr_Kclass_raw`: the same on ALL cls == K pixels. The pixel set is identical for every arm, so V2 is comparable.
- **VAE ceiling C**, **ring PSNR** (raw VACE vs input on the 8-px ring just outside the paste-back region), and the paste-back colour gains a and b.
- **XA (cross-arc agreement)** on pixels both arcs see and both had to generate. Warp H+'s 16 targets into U's accepted frames (`warp_multi`, z-test, H+ D_hat on dmask, D0 elsewhere). Score U's raw output against them where U generated AND the winning H+ pixel was generated in H+ (W>0 and not K). Report:
  - PSNR, low-pass PSNR and mean Lab ΔE, with pixel count and overlap share;
  - the K-on-K warp control (measured 33.2 dB at 99%);
  - the **seed floor**: base0 vs base1 on U's G pixels (how different two samples of the same arc are).
- **g_edit_strength**: mean |VACE − original| on G divided by mean |input − original| on K. About 1 means G is as edited as K.
- **g_layout**: edge correlation (`vse_s3.edge_corr`) of VACE vs the original render on G.
- **Grids** at frames 1, 17, 33, 49, 61, with a title on every column:
  - `grid_kept.jpg`: VACE input | mask | K/B/G | stored baseline | V1 | V2 | V5 | V1 error on K x4;
  - `grid_gen.jpg`: base0 | base1 | V1 | V4 | H+ warped into U, on the overlap.

**Pass bars:**
- base0 vs the stored frames ≥ 40 dB mean PSNR. If lower, record the GPU nondeterminism and compare against base0, not the stored frames.
- V1: mask-keep kept PSNR ≥ min(C − 1, base0 + 1). Ring PSNR ≥ base0 + 1 dB. g_edit_strength within 0.85-1.15x base0. No visible 8-px blocks in the grid. Time ≤ 1.1x base0.
- V2: `kept_psnr_Kclass_raw` ≥ V1 + 1 dB, or ≥ C − 1.5. The other V1 bars also hold.
- V4: low-pass XA(V4) − XA(base0) ≥ max(1 dB, 2 x |XA(base1) − XA(base0)|). U kept PSNR ≥ base0 − 0.5. No H+ layout pasted in the wrong place (grid).
- V5: g_layout > base0 and g_edit_strength ≥ 0.8x base0.
- Peak GPU ≤ 30 GB (baseline 25.4 GB, measured).

**Decision:**
- The best of V1/V2 goes to job 2.
- If the seed floor is about as low as XA (≈ 19 dB), cross-arc disagreement is ordinary sampling variance. Only copying (V3) or context (V4) can fix it.
- If C ≤ base0 + 1 dB, pinning buys only seams, and V3 moves up in priority.

### Job 2: fit with the best VACE arm (recipe c_unc2_pkey05_it8k)

Prep (login node): copy the base arm into a new dir, `ARM` = `V1` or `V2`:
```
rsync -a --exclude fan_fit --exclude 'metrics_*.json' --exclude 'warp_eval_*' --exclude 'video*' \
  --exclude 'grid_*' --exclude 'replay*' --exclude 'timing*' --exclude 'gpu_mem_*' \
  output/editing/vse/mip360_kitchen/s3_orig/c_unc2_pkey05_it8k/ output/editing/vse/mip360_kitchen/s3_orig/v2_<ARM>/
```
Also write `ARM.txt`. The arcs stay as they are, so the only change against c_unc2 is the VACE sampler.

**Job 2a** (debug, about 25 min: VACE 528 s + MoGe 25 s + fit 720 s + eval 54 s + one diag arm ≈ 36 s + loads, from measured logs):
```
sbatch -A IscrC_P2R-GS --export=ALL,STAGE=fan,FROM=vace_fan,RUN=output/editing/vse/mip360_kitchen/s3_orig/v2_<ARM>,VACE_EXTRA="--pin x0 --pin_erode 1",EXTRA="--fan_start orig --record_views 10 --warp_eval 1 --warp_targets train --w_warp 1 --p_warp 0.3 --warp_stride 2 --warp_seen 1 --warp_uncovered orig --w_unc 2 --arc_p_key 0.5 --fan_iters_orig 8000 --fan_time_s_orig 1300 --diag_arms render_seen0" slurm/vse_s3.sh
```
- For V2, `VACE_EXTRA="--pin x0 --pin_erode 1 --pin_cells group --mask_mode group"`.
- Check EXTRA against `c_unc2_pkey05_it8k/args/fan_fit.json`.
- If the job times out inside the fit, resubmit. The done-files skip VACE and MoGe.

**Job 2b** (debug, about 13 min, `--dependency=afterok:<2a>`):
- `vse_coverage.sh` twice, each with `MODELS="arm=.../v2_<ARM>/fan_fit/state.pt base=.../c_unc2_pkey05_it8k/fan_fit/state.pt"`:
  - (i) `RUN=output/editing/vse/mip360_kitchen/s3_orig/v2_<ARM>`: E = K0 + fan, the same E as `warp_eval_fan`;
  - (ii) `RUN=output/editing/vse/mip360_kitchen/s3/x1/render_x0eval`: E includes C1, the same E as `_gate_all`.
  - Each run re-scores both models, so no number is copied from older runs.
- `vse_v2_probe.py replay_split` on both fits: arc replay PSNR split into "H+/U overlap generated pixels" vs "other generated pixels" at the same frames.
  - This tests whether the fit really averages two different snows.
  - Today replay falls with frame index (H+ frame 1: 36.3 dB → frame 13: 27.3 dB) and overlap is highest early, so the two effects are mixed.

**Job 2c** (debug, about 10 min, after 2a): `sbatch -A IscrC_P2R-GS --export=ALL,RUN=output/editing/vse/mip360_kitchen/s3_orig/v2_<ARM>,VIDEOS=fit_fan,FIT_VIEWS=10 slurm/vse_video.sh`. This is the required 10-view fit replay video.

**Pass bars (arm vs base, both scored in the same job).** Fit-to-fit noise is about 0.2-0.5 dB, so "pass" means no regression.

| Check | Bar | Base value |
|---|---|---|
| VACE gates | kept ≥ 30 dB and G share band | |
| Key replay PSNR | ≥ 36.0 dB | 36.54 |
| L_fs | ≤ 1% | 0.33% |
| Arc replay, W>0 | ≥ base − 0.3 dB per arc | H- 27.1, U 28.2 |
| E (i) far clean edit | ≥ base − 0.2 | 27.60 dB (measured) |
| E (i) far keep clean | ≥ base − 0.3 | 23.47 dB (measured) |
| E (i) far glitter | ≤ 1.05x base | 158,396 px (74.7k of them uncovered) |
| E (ii) far clean edit | ≥ base − 0.2 | 22.48 dB |
| E (ii) far keep clean | ≥ base − 0.3 | 24.90 dB |
| E (ii) far covered share | (reported) | 0.606 |
| Near cameras | no drop > 0.3 dB | |
| S alpha deficit | ≤ base | |
| Visual | the 10-view video and `grid_views_fan.jpg` (≥ 5 views, titled columns) show no new blocks or seams | |

The table's 22.48 / 24.90 / 0.606 come from `_gate_all`, whose E includes C1. They are not the fan-only baseline.

**Decision:**
- If job 2 passes, V1 (or V2) becomes the VACE default for every later window.
- If `replay_split` shows overlap pixels much worse than other generated pixels, V3 is the cure: run job 3 (V3 arm + its d0 control, 4 debug jobs + coverage).
- Then job 4: V6 matched C1 + C2 (2 jobs).
- Then the V7 diagnostic.
- Ask before VC2.

### Existing inputs reused

All paths are relative to `output/editing/vse/mip360_kitchen/`.

| Input | Path |
|---|---|
| U request and inputs (frozen) | `s3/x1/render/arcs/U/` (`vace_request.json`, `rgb_anchor`, `mask`, `D0`, `cls`, `wvalid`, `src`, `seen`, `rgb_orig`, `cams.json`). The request's dirs point to `tmp_amazzucc/snap_s3_fan/...` through the symlinked output; they are byte-identical to `s3_orig/c_unc2_pkey05_it8k/arcs/U/`. |
| Stored U VACE baseline | `s3/x1/render/vace/U/` (kept 34.07 dB, 172 s, 25.4 GB). Same as `s3_orig/c_unc2_pkey05_it8k/vace/U/`. |
| H- request (job 2) | `s3/x1/render/arcs/H-/` |
| Key image | `s2/depth_warp/key/keyframe_aligned.png` |
| Key state | `s2/depth_warp/key/state.pt` |
| H+ arc | `s2/depth_warp/arc/` (cams, D0, cls); VACE `s2/depth_warp/vace/`; MoGe `s2/depth_warp/moge_arc/` |
| H+ accepted targets | `s3_orig/c_unc2_pkey05_it8k/targets/H+/` (16 frames: `rgb`, `w`, `K`, `U`, `dhat`, `dmask`, `index.json`) |
| Fit baseline | `s3_orig/c_unc2_pkey05_it8k/` (`fan_fit/state.pt`, `metrics_fan.json`, `replay_fan.json`, `warp_eval_fan/metrics.json`, `video/`) |
| Gate baseline with C1 in E | `s3_orig/_gate_all/metrics.json` (model `o_c_unc2_pkey05_it8k`); E from `s3/x1/render_x0eval` |
| Old C1 request (later, V6) | `s3/x1/render/arcs/C1/` (49 sources, start 61, kept 33.6 dB) |

User rules in every job:
- `sbatch -A IscrC_P2R-GS` on `boost_qos_dbg`, from the frozen snapshot;
- `--data_device cpu`;
- grids with ≥ 5 views and a title on every column;
- the 10-view replay video for each fitted arm;
- ask before any multi-window far run.

---

## 7. Open questions and what could go wrong

1. **VAE ceiling.** If encode-then-decode PSNR on K is about 35 dB, V1 and V2 cannot raise kept PSNR much; their value is seams only. Job 1 measures it first.
2. **Is cross-arc disagreement real or noise?** The XA of 18.9-19.6 dB comes with a mean colour offset of only 4/255. If the seed floor is just as low, two samples simply differ in texture, and only copying (V3) or context (V4) helps.
3. **Pin to the end vs DATENeRF release.** With paste-back, a release only adds seams. A real DATENeRF variant (release at σ ≈ 0.77 and use VACE's own K, no paste-back) is untested. It may fix warp stretching but loses exact K.
4. **Out of distribution.** VACE has never seen exact K in its noisy latent, group-max masks (V2), or context frames that jump in speed (V4). Each is training-free but may produce artefacts. The grids decide.
5. **UniPC with pinning.** Hard pin to the end through `convert_model_output` is exact on CPU. Ramps or soft weights are untested on GPU; the fallback is Euler at 30 steps, whose quality is unmeasured.
6. **Error freezing in V3/V6.** Copied H+ or chain content carries VACE and MoGe errors, and the pin makes them exact. The z-test, the stretch check and "first edit wins" limit this. Far windows still risk drift.
7. **The placemat is unedited by design.** The recipe holds uncovered far pixels at the original render (`--warp_uncovered orig --w_unc 2`) and leaves S untrained there (`--unc_exclude_s 1`). Only new coverage (V6, V9) moves those pixels to "edited". Report the count per arm.
8. **The transparent bulldozer may be geometry, not colour.** Every arm adds colour targets. The S alpha deficit tells whether opacity in S recovers. If it does not, a geometry fix is needed (outside this plan).
9. **Model capacity.** A VACE-14B probe on the same U window (712 s with offload, 42.5 GB, measured) would show whether invented far content and kept fidelity are model limits. It needs its own debug job.
10. **GAVIS sharpness.** Will `edit_lobe` or the exact table separate the 45-133° views well enough with E only ±25° wide? The V7 AUROC bar decides. Use 3 (soft trust) needs your call on the keep rule.
11. **Cost of the full loop.** VC2 is about 2-2.5 GPU-h over many windows. Each window adds only about +0.04 far covered share, so a second key may be cheaper behind the bulldozer (about 120-180°).
12. **Concurrent code edits.** `vse_s3.py` changed twice this morning. Rebase all hooks and rerun `tests/test_vse_s3.py` before freezing `snap_v2`.

---

## Codes

New codes (add each to `GLOSSARY.md` in the same turn it reaches the user):

| Code | Meaning |
|---|---|
| VSE v2 | This plan's pipeline: DATENeRF-style propagation plus the VACE hooks below |
| V0 | Calibration runs: base0, base1 and the VAE ceiling |
| base0 / base1 | VACE on the stored U request with seed 0 (hook at weight 0) / seed 1 |
| V1 (x0-pin) | Overwrite the sampler's clean-image guess with the encoded K on kept latent cells, to the end |
| V2 (group masks) | VACE's mask is read per 4-frame group, so the mask chain and K regeneration go away |
| V3 (seqK) | Arcs one after another; each arc's K = K0 + all accepted frames of earlier arcs |
| V4 (context frames) | Earlier arcs' accepted frames placed as kept frames inside the same 81-frame window |
| V5 (layout start) | Sampling starts at σ 0.923 from the noised composite (edit on K, original layout on G) |
| V6 (far windows) | Sideways 25° chain windows (C2, C1m) with K from E, frame 0 = stored target, x0-pin |
| V7 | Ranking the next window or key by unseen mass (GAVIS-style, from edited cameras only) |
| V8 (refine round) | Re-noise fit renders at σ 0.62-0.84, regenerate with E-K pinned, warm refit |
| V9 | Second key edited by Qwen with [render, warp of E] (GeM-NR style) |
| VC1 / VC2 | Combinations: pinned sequential fan / full VSE v2 |
| latent cell | One Wan latent position = 8x8 pixels x 4 frames (latent 0 = frame 0 alone) |
| mask chain | Today's latent-mask rule: latents 1-6 marked "generate" wherever any later group has G |
| σ (sigma), step k | Flow noise level (1 = noise, 0 = clean); step k of 30 UniPC steps with shift 3 |
| VAE ceiling (C) | PSNR on K after VAE encode then decode: the best any latent method can reach |
| kept_psnr_Kclass_raw | Raw VACE vs input on all cls == K pixels, frames 1-64 |
| ring PSNR | Raw VACE vs input on the 8-px ring outside the paste-back region (seam quality) |
| XA | Cross-arc agreement: PSNR / low-pass / Lab between two arcs on pixels both see and both generate |
| seed floor | XA-style agreement between seed 0 and seed 1 of the same arc |
| g_edit_strength | How edited G is relative to K (about 1 = equally edited) |
| g_layout | Edge correlation of G with the original render (higher = fewer invented objects) |
| S alpha deficit | Mean max(0, A0 − A) on S pixels at far cameras: the "transparent bulldozer" number |
| E_old / E_new | The edited set before / after new windows; score on both |
| unseen mass | Sum over a candidate camera's pixels of (1 − seen score), alpha > 0.5 only |
| edit-visibility table | Exact per-camera, per-Gaussian visibility from edited cameras, max over cameras, κ = 8 |
| seen_conf | Per-pixel trust = depth test passes x exp(κ(cos θ − 1)) over the edited sources |
| C2 / C1m | New chain arcs: C1 continued by +25° / H- continued by −25° |
| refit_all | New stage: one fit from the original over K0 + fan + chain targets |
| probe | New `vace_edit.py` subcommand: one load, many hook arms on one request |
| _v2_probe / v2_<ARM> / snap_v2 | Job 1 output dir / job 2 arm dirs / frozen code snapshot |

Existing codes used here (already in GLOSSARY.md): K0, H+ / H- / U, C1, K / G / B pixels, E, C_E, S, D0, D_hat, MoGe-2, paste-back, kept PSNR, L_fs, c_unc2_pkey05_it8k, _gate_all, edit lobe, GAVIS, VACE, VSE, GW, VACE worker, `--k_colour`, `--cov_depth`, LEGACY_FLAGS, `STOP_AFTER`.