# Notes behind the global edit plan (2026-11-27)

## ArtiFixer code read

ArtiFixer deep read for VSE global editing (kitchen, "snowy winter"). Paths are relative to /leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer (AF) unless marked BG (= .../BEA-GS_GWrap) or AGS (= BG/submodules/artifixer_gs). No repo edits and no GPU jobs.

## Short answer to the user's principle
- **What the opacity channel really is.** It is not a separate conditioning image. It is a per-pixel mix weight that decides where the diffusion starts.
  - `prepare_latents`: `latents = render_latent * op + randn * (1 - op)`. The opacity is first max-pooled over each 4x8x8 latent cell (pipeline_base.py:102-116).
  - Training uses exactly the same mix as its "noise" source. The flow target is `source - GT` (trainer.py:44, 59-66; flow_match.py:106-112, 127-129).
  - At inference, every re-noise step mixes again with the render latent, not only with fresh noise (kv_cache_pipeline.py:267, 305-315).
- **High opacity is a deterministic render-to-GT bridge.** No stochasticity enters; the model learns "correct this render toward the references".
  - Training renders come from a sparse 3DGRUT trained on one half of the cameras (data_processing/sparse_recon/half_covisibility_sampling.md). Opaque-but-wrong pixels (floaters, needles, blur) are corrected, not kept.
  - Clips ping-pong over trained and held-out views (model_training/data/dl3dv_base.py:196-210). So where render ≈ GT, the model learns near-identity.
- **Low opacity means generate from scratch** (Gaussian noise), using neighbours, text and earlier frames. This is well trained, three ways:
  - Truly empty pixels, rendered black: 3DGRUT background is black (thirdparty/3DGRUT-ArtiFixer/configs/base_gs.yaml:75-77).
  - The last k frames are zeroed with op=0, which teaches extrapolation (model_training/trainers/trainer_base.py:194-206).
  - 10% of clips drop the render entirely (trainer_base.py:191-193).
- **The opacity also enters as features.** Every block gets a zero-initialised Linear of the 1024-value pixel-opacity patch, added to the self-attention input (net/transformer.py:231-237, 312-323, 632-641, 767-768). So the model knows pixel by pixel where it is generating.
- **How the training opacity is made.** It is 3DGRUT accumulated alpha `pred_opacity*255` (thirdparty/3DGRUT-ArtiFixer/threedgrut/render.py:217-227, 385-393). It is stored as an h264 video in the HDF5 (sparse_recon/convert_hdf5.py:73-107) and read back at dl3dv_base.py:236, 270-271.
- **Implication for streaks.** In training, the render and the references always show the same scene, so they agree in appearance. In our case they don't:
  - The render shows unedited or streaky but opaque content.
  - The references are snowy.
  - The model would start from the streaky latent and only "clean" it; adopting snow there is out of distribution.
  - This confirms the user's point: opacity must not decide what gets edited.
- **The geometry coverage map can replace opacity.** Semantically this stays in distribution:
  - Covered: op=1 and RGB = reprojected edited colour. This plays the role of "a reconstruction that probably shows the true pixel".
  - Not covered: op=0 and RGB = black. This is exactly the training encoding of "no information".
  - The model never sees depth or the mask provenance, only `(rgb, op)`.
- **Distribution risks, with fixes:**
  - (a) **Max-pool leakage.** Any covered pixel in a 4x8x8 cell makes the whole latent cell start from the render. Fix: shrink coverage by ≥8 px (16 px is safer), drop components under one 16x16 patch, and keep coverage stable over 4 consecutive frames.
  - (b) **Black borders seep through the VAE.** Same fix: shrink coverage, and treat warp cracks as uncovered.
  - (c) **Mask shape.** Training op=0 regions are large blobs or whole frames. Ours can be thin slivers at depth edges, so clean them with vse_masks `fill_small_holes` / `remove_small`.
  - (d) **Soft opacity.** Values between 0 and 1 are allowed (partial SDEdit-style mix) but were only seen at silhouettes. Large soft areas, for example the unedited GW render at op 0.2-0.3 as a layout hint, are out of distribution. Run that only as a test arm.
- **Recommended feed per target view:**
  - Run `vse_masks.warp_multi` (BG gaussian_wrapping/beags/vse_masks.py:588-618) with sources K0, accepted VACE frames and later fixed frames.
  - Use D_tgt from the original 244-view GW depth.
  - `renders/i.png` = rgb where valid, black elsewhere. `opacity/i.png` = 255 * valid, shrunk as above.
  - Optionally use the warp_key `seen` map (vse_masks.py:451-559) instead of `valid`: seen-but-stretched pixels become op 0, so ArtiFixer regenerates them sharp.
- **No ArtiFixer change is needed.** These are plain PNG inputs. The AGS removal split already does the same thing with a 2D hole: `opacity = 0 in hole` (AGS/artifixer_gs/removal.py:511).

## (1) Inputs per frame / per clip; split.json; custom anchors
- **Per target frame:**
  - Rendered RGB at 480x832 (resized at model_eval/datasets/reconstructed_colmap_eval.py:41-52, 357-358).
  - Grayscale opacity (:376-378).
  - Per-frame intrinsics `fl_x, fl_y, cx, cy, k1, k2, p1, p2` (model_training/data/utils.py:435-464).
  - Pose. Poses are made relative to the first target frame (utils.py:574-575) and averaged in groups of 4 for the VAE (:577-596).
  - From these: 6-channel Plücker rays per latent frame (utils.py:492-520), added as a per-block embedding (transformer.py:325-346). Also w2cs and Ks for PRoPE.
- **Per clip:** an encoded prompt, and a fixed set of neighbours shared by the whole clip (the cross-attention cache is built once, transformer.py:877-886).
- **Neighbours are pixels.** Each one is VAE-encoded as a single frame (pipeline_base.py:146-174), patch-embedded (transformer.py:364-365) and read through an extra K/V cross-attention with PRoPE camera encoding (transformer.py:348-363, 874-923). Its output is added to the text cross-attention (:938-939).
  - No neighbour depth or opacity is used.
- **How many neighbours.**
  - Training samples 1-12 at random from the reconstruction's own training views (dl3dv_train.py:25, 57-61; dl3dv_base.py:247-254).
  - Eval default is 12 for reconstructed_colmap (reconstructed_colmap_eval.py:41, 321-332).
  - AGS run.sh uses `NUM_VIEWS=6` (AGS/scripts/run.sh:88).
  - Keep it at 12 or fewer.
- **How neighbours are selected** (`--neighbor_selection_mode`, run_inference.py:910-914; default evenly_spaced):
  - consecutive, evenly_spaced, or covisibility.
  - "Covisibility" is only a pose distance: rotation angle plus normalised translation (utils.py:69-80, 149-174), not true visibility.
- **split.json format.** It is keyed by `test -> {scene_id: {...}}` (reconstructed_colmap_eval.py:4-17, 194-217). Fields:
  - `transforms_path`: frames with `transform_matrix` (OpenGL c2w), `file_path`, optional per-frame intrinsics.
  - `image_root`, `render_dir` and `opacity_dir`: files named `{i:05d}.png`.
  - `selected_indices_path`: the anchors.
  - Optional `target_indices_path`: used by `--render_trajectory trajectory`; targets may not overlap anchors (:295).
  - `prompt_path`, `camera_scale`, and `has_gt` (false for us).
- **Any image + pose can be an anchor.** Neighbour pixels are read from `image_root/transforms.frames[i].file_path` (:371-374), so any image at any pose works. Only target renders and opacity are loaded (:357, 377).
  - AGS already does this: removal `--refs` (AGS/artifixer_gs/removal.py:514-518), and propagate.py builds per-round mini splits whose anchors are composited generated frames (AGS/artifixer_gs/propagate.py:87-102, 205-226).
- **To force exact anchors**, build a mini split whose `selected` set contains only the chosen anchors (12 or fewer), with `num_views = len(selected)`.
  - Choose anchors ourselves by geometric coverage of the clip, not AF's pose distance.
  - K0 and VACE frames sit at GW camera poses, so they fit directly.
  - `camera_scale` is the MoGe metric scale. It can be reused through `beags_artifixer.py --artifixer_root` (BG gaussian_wrapping/beags_artifixer.py:371).
- **Aspect ratio.** The kitchen (779x520, ratio 1.5) is squeezed to 832x480 (ratio 1.73). Intrinsics are normalised so the rays stay consistent, but the content is about 15% narrower than training (DL3DV 16:9). Consider a 16:9 crop as a test arm.
- **Trick to use, in distribution:** make the clip's first target frame the key (or the nearest accepted frame) with render = that edited image and op = 1. Training clips contain trained views where render ≈ GT. This frame then becomes the KV sink (first block, sink_size 7) and anchors the whole rollout temporally.

## (2) What high and low opacity teach; text conditioning
- High and low opacity: see the short answer above. High = start from the render and correct it toward GT using neighbours. Low = generate.
- **Text** is standard Wan UMT5 cross-attention (transformer.py:176-178), up to 512 tokens x 4096 (constants.py; utils.py:283-322 pads them).
  - Training captions are dense 80-100-word descriptions by Qwen3-VL-30B-A3B (data_processing/captioning/generate_captions.py:32-62; prepare_colmap_artifixer_inputs.py:54).
  - Prompt dropout is 10% (trainer_base.py:214-216).
  - Eval loads no text encoder (model_training/utils/train_utils.py:344-345, 362-363). A string prompt would fail in `get_t5_prompt_embeds` (pipeline_base.py:176-178), so the prompt must be precomputed into `caption.h5`. AGS `--caption TEXT` / `artifixer_gs.caption` does that with the Wan text encoder.
  - The 4-step distilled KV pipeline has no CFG (kv_cache_pipeline.py:101-114), so text is a weak signal. It matters mostly in op=0 regions far from the anchors.
- **Recommendation for the prompt:** an 80-100-word Qwen3-VL-style caption of the edited K0 ("a kitchen covered in snow..."), not just "snowy winter".
- **Measure text influence with `--render_diagnostics`.** It writes three extra videos: no_rendered_rgb, text_only and no_text (run_inference.py:631-671).

## (3) Auto-regressive inference, memory, time
- **Defaults:** `--frames_per_block 7` latent frames (= 28 RGB frames; the first block is 25), `--local_attn_size 21` latent frames (about 84 RGB frames), `--sink_size 7` (the first block stays forever), 4 denoising steps (run_inference.py:857-860).
- **Block loop:** kv_cache_pipeline.py:240-327. The cache is sized to local_attn_size (:233) and rolling eviction keeps the sink (transformer.py:1019-1140).
- **Clip padding:** each clip is padded to 1+4n frames and to whole blocks by repeating the last frame (run_inference.py:125-132, 497-517). A 7-frame chunk therefore costs one full 25-frame block.
- **Trajectory length** is unlimited (rolling window). AF and AGS still prefer short rollouts that start next to clean anchors to avoid drift (propagate.py docstring, step 7).
- **Size per latent frame:** 30x52 = 1560 tokens. A block is 10,920 tokens. 1.3B config: 30 layers, dim 1536, 12 heads.
- **Memory estimate:** KV cache about 6 GB; 12-neighbour cross-attention cache about 3.5 GB; weights 3.4 GB in bf16; plus VAE decode.
- **Measured on A100-40GB** (AF/REPORT_2.txt), with NUM_VIEWS=6 and `--max_neighbors_per_encode 1`:
  - infer: 4m24s-5m53s including model load, peak 12.8-13.3 GB (lines 72, 84, 175).
  - propagate: 2m43s (line 177).
  - ArtiFixer3D+ pass: 7m11s (line 181).
- **On our A100-64GB with 12 neighbours:** about 15 GB peak. Compute estimate is about 1 s per forward per block, so about 5 s per 28 frames plus VAE: roughly 30-60 s for an 81-frame clip after about 1-2 min of loading. A debug-QoS smoke (30 min) is enough.

## (4) ArtiFixer3D / 3D+ and what our GW fit replaces
- **ArtiFixer3D** is a fresh 3DGRUT MCMC fit from the COLMAP points, 30k iterations (data_processing/run_artifixer3d.py:86-93; artifixer3d.py:572-632). A resume from a base checkpoint with a rescaled schedule is optional (:607-627).
  - Anchors are the selected indices and keep their real image. Every other frame uses the ArtiFixer prediction (artifixer3d.py:236-246, 477-536).
- **Weighting:**
  - Anchors: default 0.8 L1 + 0.2 SSIM.
  - Generated frames: 0.1 LPIPS only, because `lambda_reconlosses_override: 0.0` (configs/apps/colmap_3dgut_sparse_mcmc_lpips.yaml; threedgrut/trainer.py:459-475). `is_override` is true for non-anchors (threedgrut/datasets/dataset_colmap.py:486-488).
  - Our bridge already copies this: GW `train.py --lpips_images`.
- **ArtiFixer3D+** renders the AF3D model on the same path, writes `split_artifixer3d_plus.json` (same anchors, new renders and opacity; artifixer3d.py:708-745) and runs ArtiFixer once more.
- **Replace AF3D with our constrained joint GW fit.**
  - Anchors (K0 and accepted frames) keep full pixel loss.
  - ArtiFixer frames get a pixel loss only on their op=0 (generated) pixels plus LPIPS. Their covered pixels are already supervised by the source they were reprojected from, so they would be counted twice.
  - Keep lockout, free-space priors and constrained-not-frozen geometry.
- **AF3D+ becomes clean-up (G1NDiff Stage III):** render the fitted GW, recompute coverage against all accepted images, and re-run ArtiFixer only where coverage < 1 or the residual is high.
- **G1NDiff Stages I/II map onto propagate.py's frontier growth** (AGS/artifixer_gs/propagate.py:69-84, 156-240):
  - Seeds = K0 (+ arc).
  - Each round fills 7-frame chunks next to done frames, composites them and adds them as anchors.

## (5) Bridge status (AGS, beags_artifixer.py, slurm/gw_artifixer.sh)
- **Already there:**
  - GW renders and opacity through `RENDER_CMD` → `render_ply_frames.py` (BG docs/handoff/HANDOFF.md 5c; AGS/artifixer_gs/render.py). Matches GW natively at 115.6 dB, alpha MAE 0, on black as AF expects.
  - Removal split with arbitrary opacity and refs (removal.py:438-559).
  - Progressive propagation with model loaded once (propagate.py).
  - Novel-path prepare (`--trajectory_path`, prepare.py:484-523).
  - Caption writer, metric-scale reuse, `--lpips_images` distillation through GW train.py, and run.sh with stage caching.
- **Status:** never run on GW output beyond prepare/removal/split (BG docs/handoff/HANDOFF.md 7.3). `output/recon/artifixer/mip360_kitchen/normal` has no `artifixer/` predictions.
- **Missing for "GW orbit + custom edited anchors + geometry coverage":**
  1. **Coverage-split builder (about 200 lines).** For each orbit frame:
     - D_tgt from the 244-view GW depth.
     - `warp_multi` over the edited sources.
     - Write renders/opacity with shrink and cleaning.
     - Write transforms.json with anchors (file_path → edited PNG, GW pose) plus targets, then selected/target indices and split.json.
     - Reuses vse_geom/vse_io/vse_masks.
  2. **Propagate variant (about 150 lines changed).** Recompute renders/opacity each round from the growing anchor set; today they are static symlinks from `removal_dir` (propagate.py:211-214). Composite = reprojected where covered, generated elsewhere (replaces `hole`/`photo`). Pick anchors by coverage, not pose distance. Optionally the key as clip frame 0 with op=1.
  3. **caption.h5** of the edited K0 (existing tool).
  4. **Debug-QoS slurm script** in the artifixer env (`/leonardo_scratch/fast/IscrC_EditGS/envs/artifixer` exists). Check the account: gw_artifixer.sh uses IscrC_ESGS, but the user's memory says IscrC_P2R-GS.
  5. **GW-fit loss mask:** the generated-pixel pixel loss from step (4) above.
- **Effort:** about 1-1.5 days of code plus CPU tests, then about 3 debug smokes (30 min each):
  - (i) Plain ArtiFixer on a GW orbit clip with raw opacity, as a baseline that shows the streaks survive.
  - (ii) Geometry coverage + reprojected colours + K0/arc anchors.
  - (iii) (ii) plus the key as clip frame 0, and a soft-floor test arm.
  - Each shows ≥5 views with renders, per project rules.
- **No new short codes introduced.**

## VSE decomposition

VSE DECOMPOSITION: what each stage is for, how it fails, and what an opacity-aware fixer with edited anchors (ArtiFixer) can and cannot take over. Read-only: no repo edits, no jobs.

User direction applied throughout: GEOMETRY, not rendered alpha/opacity, decides what still needs editing. This follows G1NDiff: reproject the edited pixels with the scene depth, and generate only what no edited image sees.

## 0. Bottom line
1. **ArtiFixer's opacity input is the keep-or-generate switch.** In `ArtiFixer/model_training/pipeline/pipeline_base.py:102-116` it is the latent init weight: `latents = render_latent*maxpool_{4x8x8}(opacity) + noise*(1-opacity)`. It is also added per pixel as a learned embedding (`model_training/net/transformer.py:767-768`). The rendered RGB enters the model only through this mix.
2. **On the kitchen, rendered alpha says nothing about what to edit.** The scene is complete and enclosed: held-out probe A0 mean is 0.9995 (`output/editing/vse/mip360_kitchen/s3/x1/render_x0eval/metrics_fan.json`, "probe_alpha_excess ... nearly vacuous").
   - With alpha ≈ 1, ArtiFixer starts from the unedited render everywhere and only "fixes" it. The edit cannot spread.
   - The glitter and streaks of the fitted model also render with alpha ≈ 1, so they would be "kept".
   - We already measured this failure: coverage-K (alpha-based) gave 0-27% K pixels (HANDOFF_VSE §4). Per-Gaussian alpha is also soft (median opacity 0.22, geometry_priors_and_vidsplat.md:46).
3. **So the opacity channel must be fed a geometric edit mask.** Mask = 1 where a pixel's surface point is z-buffer visible in an edited anchor; 0 elsewhere.
   - This mask already exists: `beags/vse_masks.warp_key` / `warp_multi` (`gaussian_wrapping/beags/vse_masks.py:451,588`). They do a forward z-buffered splat, a depth agreement test, a stretch test and a backward reprojection check. That is G1NDiff's reprojection.
   - ArtiFixer's custom-scene dataset reads opacity from a PNG directory (`ArtiFixer/model_eval/datasets/reconstructed_colmap_eval.py:376-378`). It reads anchors from `selected_indices.json` (up to 12, covisibility selection). So no ArtiFixer code change is needed.
   - There is precedent in our bridge: `artifixer_gs/removal.py:511` `--opacity hole0` writes a geometric (mesh) hole into the opacity channel.
4. **Best role for ArtiFixer: the multi-view filler and the artefact fixer, driven by that mask.**
   - It replaces VACE arcs, chaining, the meeting arc and the fill pass, because it has posed multi-anchor cross-attention and an auto-regressive KV cache.
   - It does not replace Qwen keys (edit semantics), MoGe depth (geometry) or the constrained GW fit (3D fusion). ArtiFixer3D (a fresh 3DGRUT) must not be used.
5. **The streaks are a fit problem, not a target problem.** Most of the constrained-fit proposal stays necessary in any combination (section 4).

## 1. The geometry-driven "what to edit" decision, stage by stage (replacing alpha)
- **Pixels sent to the video model:** E = `warp_multi` valid over all edited anchors (K0, accepted arc frames, later keys).
  - E feeds the opacity channel (1 = keep, 0 = generate). RGB on E is the warped anchor colour.
  - Use depth from the original GW mesh/median depth, or the edit-aware depth `vse_geom.edit_aware_depth` = min(D0, key state), rather than the fitted model's depth. The fitted model carries the streaks. VidSplat and G4Splat both use ray-traced or voxel visibility, not alpha.
  - Keep alpha only as the secondary gate `A_tgt >= 0.5`, which already exists.
- **Latent alignment caveat (new for ArtiFixer):** `max_pool3d` over 4 frames × 8×8 px means a latent cell counts as "kept" if ANY pixel in it is 1.
  - So write opacity = K intersected per latent cell (all 4 frames of the group), upsampled, with G dilated. This is the same rule as `vace_mask_mechanics.md:66` and `vse_masks.generate_masks(g_dilate=16)`.
  - B (the ring between kept and generated pixels) can take fractional opacity as a soft blend.
- **Which Gaussians the edit "owns" (Q0):** today Q0 is an αT ratio ≥ 0.8 (`vse_s2.py:508-543`).
  - Geometric alternative (an arm, not yet a decision): centre z-visible in the key, |z − D_key(u)| < τ, with a footprint ≥ 4 px (VidEdit3D depth test).
  - αT contribution mass is still the right weight for "how strongly the data constrains a row" (trust region). That is a different question from what to edit.
- **Coverage, next key, fill-pass selection:** use the geometric coverage share (`warp_multi` valid share). Do not use "anchored mean coverage" (alpha), which VSE_PLAN §1b/step 10 still uses.
  - G1NDiff stages: next key at coverage 0.5, fill to 0.9, then a final pass. S4 is not built yet, so this is a free choice.
- **Edit support S:** already geometric (Cg from differential depth plus voxel votes). Keep it, but grow it from multi-source geometric agreement. Today S is only S_key, 1.6% of K0.

## 2. Stage table

| Stage | What it is FOR | Known failures / numbers | Can an opacity-aware fixer with edited anchors take it over? |
|---|---|---|---|
| **Key edit** (Qwen on K0, 266 s, 42 GB) | Edit semantics: the only text-to-edit source | One view, so ambiguous geometry; MoGe noise is about the snow thickness | **No.** ArtiFixer is trained on real-scene reconstruction artefacts, not instruction edits. Its text input is a scene caption, and the KV-cache pipeline ignores CFG (`kv_cache_pipeline.py:103-113`), so text pull is weak. Keep Qwen. |
| **Key fit** (3000 its, colour lr ~0.01, Q0 colour lock, lockout outside S) | Put the edit into 3D at the key; define the anchored set | Key-born needles 34% (unchanged through fan and chain); 1,455 key-born rows geometry-locked at key end, 43% of them needles; key 38.5 dB | **No.** This is the GW fit. Needs R1/R2/R4 (section 4) and the geometric Q0 arm. |
| **VACE arcs + K/G/B + depth hole** (1.3B: 150 s load, 163-175 s per 81-frame window, 25 GB) | Multi-view consistency and parallax near the key (for L_mv); coverage of disocclusions | Single unposed reference image; G invents content far from the key (snowy conifers, outdoor forest: `vace_mask_mechanics.md:163-174`); kept pixels not exact (needs paste-back); VACE colour on seen B/G pixels caused key drop. S3: kept PSNR 34.0-35.3 dB, seam 0.51-0.58, G share at frame 64 = 24-27%; fit PSNR at arc frame 25 is only ~26.6 dB overall vs 46.5 dB on K | **Yes, most plausibly.** Opacity = geometric K; RGB = warped anchors; posed anchors via PRoPE cross-attention (several edited views, not one image); auto-regressive over long paths. **Lost:** VACE's depth-hole conditioning. ArtiFixer has no depth input, so with opacity 0 the layout in G is free, and only L_fs / MoGe / L_mv keep it in place. Optional arm: fractional opacity in G over the original render (SDEdit-like), with the risk that it "repairs" back to the unedited look. |
| **MoGe-2 differential depth** (~60 ms/img, artifixer env) | Geometry of generated content (snow thickness), Cg | Noise about the size of the snow layer; far background inflates sigma 7× unless banded and detrended (fixed) | **No.** ArtiFixer outputs RGB only. Keep. ArtiFixer's own prep also uses MoGe, for metric scale only. |
| **Fan fit** (H+/H-/U joint, lockout, L_fs/L_far/L_front, seeds, `--w_seen 0`; S3 fan job ~17 min, eval 52 s) | Fuse into one 3D-consistent GW model; triangulate geometry | Streaks/glitter in uncovered views. Needles: 3,210 big needles in the fan, 79% from children (split lineages). Born rows inside S grown by 2: 52%/42%/39% (key/fan/chain). 76% of rows geometry-locked, i.e. colour-only. X1 cost 1.5-9 dB. Final: key drop 0.37 dB, L_fs 0.63% | **No for the fit itself.** ArtiFixer3D is a fresh 3DGRUT MCMC fit (73 min measured, BakerH) that discards GW geometry, the mesh, the free-space teacher and the locks. **Yes as a target cleaner:** render the fitted GW at uncovered views, run the fixer with the geometric mask and edited anchors, and add the outputs as targets. Streaks and glitter are close to its training artefacts. |
| **Chain** (C1 from the last frame with K share ≥ 0.6; ~11 min) | Extend coverage along a branch | Fan-arc K-pixel drops of 1.5-2.2 dB after the chain; each fit adds ~30% needle children; drift accumulates | **Yes.** One long auto-regressive trajectory with all edited anchors replaces stepwise chaining. Fewer fits means fewer needle generations. |
| **S4 keys** (second Qwen key with K0 as reference, K pasted, meeting arc) | Edit semantics far from K0; loop closure | Not run (on hold until the streak fix) | **Key: no**, because ArtiFixer cannot invent the edit far from anchors (where no anchor sees, it fills in a plausible real-looking scene). **Meeting arc: yes**, with anchors at both ends, which it handles natively. Place keys where geometric coverage ≤ 0.5. |
| **Fill pass** (views with coverage < 0.98 get an arc; cap 12) | Coverage of held-out and probe views | Not built | **Yes. This is ArtiFixer3D+'s exact role**, but distilled through the constrained GW fit and selected by geometric coverage. |

## 3. What the fixer cannot do (and why)
- **Cannot be the edit source.** It was trained to reproduce real scenes from real anchors, and its caption has no CFG in the 4-step distilled pipeline. Far from edited anchors it will not keep "snowy winter" reliably (VidEdit3D E.2 fading; our own VACE drift). Qwen keys stay, at G1NDiff coverage stages.
- **Edited anchors are out of distribution.** In training, anchors were real photos of one consistent scene. Qwen keys and generated frames are only roughly consistent with each other (K0 snow vs S4 snow). How it reconciles them is untested.
- **No geometry output, no depth input.** MoGe and the free-space teacher stay.
- **Kept pixels are not exact.** The latent round-trip happens even at opacity 1, so paste-back on K is still needed. The weight-0 seen pixels must hold the anchor colour (lesson in HANDOFF_VSE §4).
- **Cannot decide what to edit on a complete scene.** Its alpha input is saturated; the geometric mask is required (section 1).
- **Cannot stop the fit from making streaks.** It changes targets only.

## 4. Constrained-fit parts that stay necessary in any combination (`docs/vse/constrained_fit_proposal.md`)
- **R0** birth log (3-axis birth scale plus birth type; the critique says this is required) and streak metrics.
  - Needle-mass share, plus shape-independent metrics: high-frequency energy ratio vs the original, depth-order agreement, alpha excess.
  - LOAO (leave-one-arc-out evaluation, `--hold_arc`), scored on G pixels only.
  - Needed to judge every arm, ArtiFixer arms included.
- **R1** shape-aware growth (birth clamp, no re-split of fresh children), or MCMC relocation (critique, missing idea 2). Streaks come from split lineages, which better targets do not remove. More covered views means more fits, so more needle generations unless this is fixed.
- **R2** anisotropy and pixel-size caps (relative to the start ratio for original free rows).
- **R4** no needle locking at key end, plus a consolidation phase with replay targets only.
- **R3** containment of born rows, with S grown from geometric multi-source agreement. Otherwise it starves arc-only snow.
- **Graded unlock / Fisher trust region replacing binary lockout** (R7 plus critique missing idea 1). This is mandatory under the "never freeze geometry" rule: today 705,927 rows (76%) are colour-only. It matters more with the fixer, because more views carry edited targets, so far rows must be allowed to move.
  - Use αT contribution mass per row here, which is legitimate as a data weight.
  - Use a cumulative own-frame bound, not R5's per-step clip (the critique shows the clip binds only the normal axis).
- **Free-space teacher** (edit-aware L_fs, L_front, veto; X1 stays off). This is the main guard against the fixer's free layout in G.
- **Surfel seeds on the GW mesh** (critique, missing idea 3): consistent with the geometry-first rule.
- **Drop:** X1; the per-step R5 clip; any alpha-based coverage gate.

## 5. Costs (measured unless marked)

| Item | Cost |
|---|---|
| Qwen key | 266 s, 42 GB |
| VACE-1.3B | 150 s load (84 s in an earlier measure), 163-175 s / 81-frame window, 25 GB; 14B 42.5 GB, 11+16 min |
| MoGe-2 | ~60 ms/img, about 5 s per 81 frames |
| GW fits | Key 3000 its; S3 fan debug job ~17 min, chain ~11 min (including renders and eval); estimate for a 1500-it fit 2.5-4 min; eval 52 s |
| ArtiFixer-1.3B inference | 4 min 41 s - 5 min 53 s per clip, including load, on an A100-40GB, peak 12.8 GB, 6 anchors (`ArtiFixer/REPORT_2.txt:70-88`; clip length not recorded); 4 DMD steps, 7 latent frames per block; prep 1.5-2 min |
| ArtiFixer3D | 73 min. Do not use; distil into GW instead |
| ArtiFixer3D+ | ~4.5-5.7 min |

The 1.3B fixer (12.8 GB) fits next to GW on one A100, which VACE (25 GB) only just did.

## 6. Code: exists vs missing
**Exists:**
- `beags/vse_masks.py`: warp_key, warp_multi, K/G/B classes, latent-group masks, paste_back, ring colour match.
- `beags/vse_geom.py`: teacher, L_fs/L_front, SupportGrid, edit_aware_depth.
- `vse_moge.py`; `vse_s2.py` / `vse_s3.py` drivers and arc paths; `vace_edit.py`.
- `gaussian_wrapping/render_ply_frames.py`: GW renders for ArtiFixer through RENDER_CMD.
- `submodules/artifixer_gs`:
  - `caption.py` writes any caption to h5, e.g. "a snowy winter kitchen";
  - `removal.py --opacity hole0` is the geometric-opacity precedent;
  - `hole_mesh.py`, `prepare.py`, `distill.py`, `propagate.py`.
- `beags_artifixer.py`, including `frame_ratio` / metric-scale reuse.
- On the ArtiFixer side: `reconstructed_colmap` dataset (opacity PNG dir, selected anchors). Checkpoint at `/leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer/checkpoints/artifixer/artifixer-1.3b.pt`, plus the Wan2.1-T2V-1.3B base and moge-2. The artifixer env exists.
- Batch-1 constrained-fit flags (hold_arc, birth, aniso) are appearing in `vse_s1.py`, `vse_s3.py` and `beags/vse_anchor.py` from the parallel workflow. I did not review them.

**Missing:**
1. An "edit" adapter that writes an ArtiFixer `split.json`:
   - target frames = arc, held-out or probe cameras, with RGB = warped-anchor composite and opacity = geometric K at latent-cell intersection;
   - selected/anchor frames = edited images (K0, accepted frames, keys) with their GW poses;
   - metric scale; caption h5.
2. Ingestion of ArtiFixer frames as VSE targets: paste-back K, MoGe differential depth, accept gate. Mostly reuses the `vse_s3` arc path.
3. A mesh- or edit-aware-depth source for warp_multi in place of the fitted model's depth.
4. A geometric-coverage selector for the next key and the fill pass.
5. A geometric Q0 arm.
6. The diffusion stage has never run on GW output (docs/handoff/HANDOFF.md §7.3), so a debug-QoS smoke run on one arc comes first.

## 7. Questions the smoke tests must answer
- Does ArtiFixer carry the edit from posed edited anchors into G as well as or better than VACE? Compare on the same H+ arc: G-pixel LOAO PSNR/LPIPS, seam, DINO similarity to K0 vs angle.
- How much layout drift appears in G without depth conditioning? Measure MoGe-vs-D0 depth disagreement in G and L_fs after the fit.
- Fill pass on uncovered views (fitted render + geometric mask + anchors): does refitting with the constrained fit lower the needle mass and high-frequency energy at far cameras, without key drop above 0.5 dB?

Glossary note: "geometric edit mask" (the `warp_multi` valid mask used as ArtiFixer's opacity) is a new plain-word term. It should be added to `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/GLOSSARY.md` if the plan adopts it. I made no edits.

Files read:
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/docs/handoff/HANDOFF_VSE.md`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/docs/vse/VSE_PLAN.md`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/docs/vse/constrained_fit_proposal.md`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/docs/vse/geometry_priors_and_vidsplat.md`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/gaussian_wrapping/beags/vse_masks.py`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/output/editing/vse/mip360_kitchen/s3/x1/render_x0eval/metrics_fan.json`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer/model_training/pipeline/pipeline_base.py`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer/model_training/pipeline/kv_cache_pipeline.py`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer/model_training/net/transformer.py`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer/model_eval/datasets/reconstructed_colmap_eval.py`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer/REPORT_2.txt`
- `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/submodules/artifixer_gs/artifixer_gs/removal.py`

## Literature

## Literature report: global 3D editing with generate-then-distill loops, and a geometry-driven edit map (G1NDiff style) for VSE

I made no repo edits and ran no GPU jobs. Downloads are in `/scratch_local/claude-132904/-leonardo-work-IscrC-EditGS-repos-CVPR2027-InpaintingPaper-BEA-GS-GWrap/d83c0177-8e5f-4e04-801a-1b7bcc50fb46/scratchpad/g1n/`: the G1NDiff project page, the supplement PDF, its extracted text `supp.txt`, and figures `gr1.jpg` and `gr4.jpg`. This report extends `docs/vse/geometry_priors_and_vidsplat.md` and does not repeat it.

### 0. The user's direction: "gindiff" is G1NDiff
- **Paper:** "G1NDiff: Fast 3D scene editing with reprojection-conditioned GAN-diffusion training on 2D datasets". Ojeda-Martin, Bustos-Sanchez, Mazzucchelli, Alfonso-Arsuaga, Peñate-Sánchez. Computers & Graphics 138 (2026), 104630, doi 10.1016/j.cag.2026.104630, CEIG 2026.
  - The user is a co-author, so they know the details better than this summary.
  - The main text is paywalled (ScienceDirect returned 403), and there is no arXiv copy. I read the abstract on the project page, the supplement, and the figures.
- **Mechanism (abstract):**
  - A one-step GAN-diffusion editor built on a pretrained latent diffusion model, trained on 2D data only.
  - It is "conditioned on reprojections from the target 3D scene", using "on-the-fly occlusion-aware reprojection, depth-based conditioning, and a multistage dataset update strategy".
  - Pixels reprojected from regions already edited are kept. The rest is generated. Passes cover more views at each stage. Edited views then update the 3DGS/NeRF.
  - Compared against EditSplat, GaussCtrl and DATE2DGS on IN2N-style scenes: bear, face, garden table, person.
- **Supplement facts that transfer:**
  1. **Two lowest-resolution skips only.** Zero-conv skip connections at every decoder level gave "excessive reprojection conditioning", and the model under-used the UNet. They kept only the 2 lowest-resolution skips.
  2. **Higher GAN-loss weight.** The GAN loss had to be weighted up against the L2 on reprojected regions, so that the model generates instead of only reconstructing.
  3. **Fine detail is lost.** Reprojected regions are "mostly preserved", but fine detail such as text is lost.
  4. CLIP metrics are unreliable for 3D edits.
- **Principle for VSE:** **geometry, not alpha, decides edit-vs-keep.**
  - Each target pixel's surface point (reliable depth) is reprojected into the edited images with an occlusion test.
  - Seen: keep the reprojected edited colour. Not seen: generate.
  - Opaque streaks that no edited image sees must be regenerated, not kept.

### 1. Why ArtiFixer's opacity input does the wrong thing for editing (checked in code)
- **The mixing line.** `ArtiFixer/model_training/pipeline/pipeline_base.py:102-116`: `opacity_for_mixing = max_pool3d(opacity, (4, 8, 8))`, then `latents = condition*opacity + randn*(1-opacity)`.
  - The paper also adds a token embedding `f_o(PixelUnshuffle(O))` and Plücker rays, plus 0-12 clean reference views (6 in the Difix3D+ protocol) by cross-attention with PRoPE.
  - The causal student is DMD-distilled to 4 steps with a rolling KV cache.
- **Effect.** The render is the flow starting point wherever any pixel in an 8×8 patch of any frame of the 4-frame latent group is opaque. With 4 steps, little moves away from that start.
- **Consequence for us, twice over:**
  - (a) GW streaks are opaque, so they are mostly kept.
  - (b) Uncovered but opaque areas carry the **unedited** appearance, so ArtiFixer restores the original look instead of snow.
  - ArtiFixer's own limitation, Appendix E: "subtle color shifts when the rendering condition is absent or highly degraded".
- **ArtiFixer3D defaults** (`data_processing/run_artifixer3d.py`):
  - a fresh 3DGRUT at 30k steps (`--base_checkpoint` can resume instead), config `colmap_3dgut_sparse_mcmc_lpips`;
  - anchors and generated frames have no explicit weighting;
  - the paper generates all views in one pass and explicitly avoids progressive alternation.
  - ArtiFixer3D+ is a post-render re-fix and does not change the 3D model.
- **Fix, G1NDiff style (zero-shot):**
  - Pass ArtiFixer `rendered RGB := depth-tested warp of the edited set E`, zero where not covered.
  - Pass `rendered opacity := C_E` (edited-coverage map), not GW alpha.
  - Use the edited images (Qwen keys plus accepted frames) as references.
  - In training, transparent regions are empty renders. So "uncovered = black RGB + O = 0" is in-distribution for its generate mode, which it learned through the last-K-frame RGB+opacity dropout. Plücker rays keep the pose.
  - Because of the max-pool, **erode C_E by about 8-16 px before passing it**. Otherwise one covered pixel keeps a whole latent cell.
- **If zero-shot is weak:** a LoRA on DL3DV with O replaced by the depth-tested coverage of the anchors. This is G1NDiff's "simulate reprojection, train on generic data" route. It is costly, so it comes second.

### 2. Mechanisms of 2025-26 loops (verified in primary sources today unless marked)

| Work | What is generated, when | Step away from covered views | Drift control | Generated vs anchor weight | 360 / global |
|---|---|---|---|---|---|
| **IN2N** (2303.12789) | Iterative dataset update: one image per 10 NeRF steps, random fixed order, 20 denoise steps, t∈U[0.02,0.98] | Edits the current render in place, so there is no outward step | **Conditions on the unedited original**; s_I=1.5, s_T=7.5; stops at 3-4k (small) or 7-8k (large) iterations; "no single convergence point" | Uniform | Not 360-specific |
| **Difix3D+** (2503.01774) | Every 1.5k iterations, nearest training pose perturbed by Δpose toward the target, render, Difix with the closest training view as reference, add to the training set | Small, unstated Δpose; "gradually approaching" | Progression itself: adding all pseudo-views at once is worse (ablation) | Unweighted | +3D+ post-render: 76 ms/frame A100; Nerfbusters FID 63.8→49.4 |
| **GenFusion** (2503.21219) | RGB-D video diffusion (DynamiCrafter + LDM3D VAE); 1k warm-up, then every 1k iterations; interpolation and spiral trajectories ("most critical component") | Unstated | Real-view loss always on; frozen diffusion model | `L = L_recon + λ(k)·L_gen`, **λ(k)=sin(π(k−K_s)/(K_e−K_s))**, rises and returns to 0; new Gaussians only where `T<τ_T` or `\|D−D̂\|>τ_D` | Notes blur from inconsistent fragments in large unseen areas |
| **3DGS-Enhancer** (2410.16266) | SVD between two real views (first and last frame = refs) | Interpolation only | Real views always in the fit | Image confidence grows with distance to refs; pixel confidence = rendered scale map, `L = I_c·(P_c⊙L1 + SSIM)`; real images add +2.7 dB, the confidences add a further 0.3 dB | — |
| **ArtiFixer / 3D / 3D+** (2603.00492) | One-pass AR over arbitrarily long paths, then fresh distillation, then re-fix | n/a | References plus render; "mitigated when revisiting explored areas" | None explicit | Mip360 3-view 1.3B: 16.60 dB; 14B: 17.51 |
| **ViP3DE** (2511.23172) | SVD-XT, one pass; key cameras plus Slerp; video split at the condition frame and run both directions | — | **Every frame tied to one anchor**: rendered-depth correspondence with occlusion test \|D̂₁−D₁\|<0.5; last-layer UNet features replaced by anchor features (conditional branch only); noise blend η=0.15 | 750 iterations, L1+LPIPS, SAM masks | Mip360 subset, van Gogh global, qualitative only; 3 min |
| **V2Edit** (2503.10634) | Up to 6 sub-edits; each sub-edit is a 72-frame video edit, then reconstruct and re-render | Edit strength, not camera | Original-video DDPM latents reused for steps 900→500 plus attention swap; without progression CTIDS 0.095→0.057 | — | IN2N/nerfstudio, no 360; 1-2 h |
| **EditCast3D** (2510.13652) | One edited frame propagated by a video model; masks from SAM2 | — | **View selection after reconstruction**: score = λ1·MSE + λ2·(1−SSIM) + λ3·LPIPS (render vs edited); keep ≤τ, else the best K | Kept or dropped | Mip360 outdoor; mask-local edits |
| **VidEdit3D** (2610.35756) | Farthest-point keyframes (4 or 7), bidirectional branches from the anchor; the last frame of one clip conditions the next | Clip = keyframe to keyframe | CLIP stop: ≥0.15 and ≥0.74× anchor score, branch stops at its first failure | 3k iterations, uniform | **E.2: large style edits "fade toward the source"**; no fix offered |
| **Tinker** (2508.14811) | Depth-conditioned any-view-to-video (Wan2.1); references share the positional embedding of their target frame | One-shot: generated views reused as later references | Depth beats ray maps (DINO 0.978 vs 0.931) | Fit in NeRFStudio | Mip360+IN2N; global style qualitative only; 15 min on 24 GB |
| **DisCo3D** (2508.01684) | Distils NVS consistency into the editor; 49 views (1 shared reference + 2×25) | — | Reference-view regulariser α=100; order-shuffle insensitive | — | T&T 360: CLIP-dc 0.807 vs DGE 0.782 |
| **AniGS** (2607.18539) | Queue of 4 farthest-point locations × 3 headings; dataset refresh every 2.5k steps per direction | "Sufficient overlap" | Static pixels frozen by SAM2; canonical regulariser | Unstated | — |
| **ViewCrafter** (2409.02048) | Next-best view: K=5 candidates; utility `F = m if m<Θ else 1−m` with m = hole share, **Θ=0.6**; N=3 steps; point cloud grown from generated frames | Utility-chosen | Hole band | 3DGS 2k iterations, no densification | — |
| **G4Splat** (2510.12099) | 3 loops; **voxel visibility from depth replaces alpha masks**: `V(u)=∏ v_q` along the rendered-depth ray, because alpha gives errors in visible regions; view score `R(c)+\|cos θ\|−D(c)` | Utility-chosen | **One main colour view per region** | — | — |
| **FixAnything** (2608.23549) | Frame-level trust flag only (Wan-I2V-14B LoRA) | — | Without the flag: −1.3 dB | — | Shows that frame-level trust is too coarse; pixel-level is needed |

### 3. Cross-cutting answers
- **Scheduling.** Three families:
  1. In-place refresh (IN2N, AniGS);
  2. Outward expansion from covered views in small steps (Difix3D+, ViewCrafter, G1NDiff multistage, VidEdit3D branches);
  3. One pass over everything (ArtiFixer3D, ViP3DE, Tinker, EditCast3D).
  - The ablations favour progression whenever content must be invented: Difix3D+, V2Edit −40% CTIDS without it.
  - One-pass methods work only when every frame is tied directly to anchors: ViP3DE through correspondences, Tinker through depth and references.
- **Step size.** Nobody publishes an angular step. The working rule is a **hole-share band**: ViewCrafter Θ=0.6; VidSplat area band; our G-share band of 3-40%. Also generate +25% and discard the tail (VidSplat).
- **Drift stoppers that work:**
  - Condition every step on the **fixed anchors**, not on the last generated frame (IN2N, ViP3DE, ArtiFixer references). Chaining the last frame fades (VidEdit3D E.2).
  - Pixel-level keep from depth-tested correspondence (ViP3DE τ, G1NDiff, VidSplat, G4Splat).
  - Accept or reject generated views by refit consistency (EditCast3D) or by a CLIP ratio (VidEdit3D).
- **Weighting.** Anchors are always in at full weight. Generated views are down-weighted by distance (3DGS-Enhancer), ramped and annealed (GenFusion sin λ), or given one owner per region (G4Splat, which is our `--w_seen 0`).
- **360 global edits.** **No paper reports a quantitative full-360 global appearance edit.** ViP3DE, Tinker and G1NDiff show global style qualitatively on Mip360 or IN2N subsets. VidEdit3D documents fading for large-area edits. This is an open gap, and a claim we could make.

### 4. What to borrow: one loop, few parts (proposal; not tested)
1. **Edited-coverage map C_E (geometry decides).**
   - For a target camera, take the reliable depth: D0 / mesh outside the support S, which covers 76% of rows that are geometry-locked; edit-aware depth inside S.
   - Run the existing `beags/vse_masks.py: warp_multi` from all edited images E (Qwen keys plus accepted frames) with its depth tests.
   - Remove the alpha gates (`k_alpha` in `kgb_classes`/`warp_classes`). Treat mesh-depth hits as the surface, as the earlier report already ranked for K/G.
2. **Generator = ArtiFixer-1.3B, reprojection-conditioned (one part replaces VACE arcs):**
   - RGB = warp composite of E (0 where uncovered);
   - opacity = eroded C_E;
   - references = covisible members of E (`NeighborSelectionMode.COVISIBILITY`, up to 6-12);
   - Plücker rays from the GW cameras.
   - This replaces VACE's depth-hole and K/G/B masking machinery, which ArtiFixer gets natively through rays and references. It also gives long AR paths instead of 81-frame windows.
3. **Accept or reject** each frame by: kept-pixel PSNR on C_E; seam; a post-fit EditCast3D-style render-vs-generated score; and an edit-strength ratio against the anchors (VidEdit3D's 0.74 rule). The last one catches fading toward the source.
4. **Distil with the existing constrained GW fit, not a fresh 3DGRUT:**
   - lockout, L_fs, seeds;
   - anchors at weight 1;
   - generated pixels owned by their first seer (`--w_seen 0`), Laplacian/LPIPS loss on generated content, weight ramped as in GenFusion;
   - new rows only where the generated frame disagrees with D0 beyond tolerance.
5. **Expand** (G1NDiff multistage, Difix3D+ style): pick the next path by uncovered share in [3%, 40%] (ViewCrafter Θ band), generate +25% and discard the tail, refit, recompute C_E, repeat.
   - Streak regions are uncovered by construction, so they get regenerated instead of kept.
6. **What ArtiFixer cannot replace:**
   - The Qwen keys. Its text prompt gives only "a small benefit" and it does not edit.
   - Expect the S4 far-side key(s) to stay as anchors once coverage falls (fading risk). Use 2-3 keys spread around the 360.
   - ArtiFixer3D+ post-render is an evaluation or display arm only, since it does not make the 3D model consistent.
7. **Open, unverified:**
   - Whether zero-shot ArtiFixer respects "black RGB + O=0 inside an otherwise covered frame" at 4 steps.
   - 1.3B memory on our A100 (the paper gives FPS, not memory).
   - G1NDiff main-paper specifics: how the reprojection depth is obtained, stage sizes, and occlusion tolerance.

### Glossary entries to add (I am read-only)
- **G1NDiff:** the user's C&G 2026 editor; geometry reprojection decides keep vs generate.
- **C_E (edited-coverage map):** per-pixel 1 where the depth-tested surface point is seen by an edited image, else 0. It replaces alpha.
- **RC-ArtiFixer:** ArtiFixer run with RGB = warp of the edited set, opacity = eroded C_E, and the edited images as references.

### Sources
- https://www.sciencedirect.com/science/article/pii/S0097849326001019
- https://marloquemegusta.github.io/index_g1ndiff.html (and its supplement `imgs/g1ndiff/1-s2.0-S0097849326001019-mmc7.pdf`)
- https://arxiv.org/html/2603.00492
- https://arxiv.org/html/2303.12789v2
- https://arxiv.org/html/2503.01774
- https://arxiv.org/html/2503.21219
- https://arxiv.org/html/2410.16266
- https://arxiv.org/html/2511.23172
- https://arxiv.org/html/2503.10634
- https://arxiv.org/html/2510.13652v1
- https://arxiv.org/html/2610.35756
- https://arxiv.org/html/2508.14811v1
- https://arxiv.org/html/2508.01684
- https://arxiv.org/html/2607.18539
- https://arxiv.org/html/2409.02048
- https://arxiv.org/html/2510.12099v1
- https://arxiv.org/html/2608.23549v1
- https://arxiv.org/abs/2506.10507
- Local code: `ArtiFixer/model_training/pipeline/pipeline_base.py:102-116`, `ArtiFixer/data_processing/run_artifixer3d.py:64-95`, `ArtiFixer/model_training/data/utils.py:41-46`