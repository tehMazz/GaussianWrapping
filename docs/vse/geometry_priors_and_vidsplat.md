# Report: VidSplat, and keeping a full-parameter video-driven GW edit geometrically correct

I made no repo changes, ran no GPU work and submitted no jobs. Raw downloads (papers, licence files) are in `/scratch_local/claude-132904/-leonardo-work-IscrC-EditGS-repos-CVPR2027-InpaintingPaper-BEA-GS-GWrap/2255b3c5-ac6a-40db-8fdf-e12b6280192c/scratchpad/papers/` and `.../scratchpad/lic/`.

- **Code citations:** `file:line` refers to this repo unless the path starts with `GE:` (buaacyw/GaussianEditor, master, downloaded today) or `DA3:` (ByteDance-Seed/Depth-Anything-3, main).
- **"Unverified"** means I did not read it in a primary source today.

---

## 0. TASK 0: what "VIDSplat" is

**Exactly one paper matches: VidSplat** (no other spelling exists; "VideoSplat" and "Video-Splat" return nothing).

- **Paper:** "VidSplat: Gaussian Splatting Reconstruction with Geometry-Guided Video Diffusion Priors", Tsinghua + Kuaishou, SIGGRAPH 2026, arXiv 2605.11424 (paper CC BY 4.0).
- **Links:** https://arxiv.org/abs/2605.11424 · https://tangjm24.github.io/VidSplat/ · https://github.com/tangjm24/VidSplat
- **Code status:** the repo is Apache-2.0, but the README says "Code coming soon!", so **no code is released**.
- **Weights:** none needed. It is training-free on Wan2.1-I2V (Apache-2.0).

**Pipeline, at most 15 lines (the task is sparse-view reconstruction, not editing):**
1. DUSt3R point cloud from sparse inputs, then 2DGS / MAtCha: 15k iterations, with video generation at iterations 7k and 11k (2 cycles).
2. **Short orbits.** For an input view, find where its centre ray hits the surface. Build several camera paths that **orbit that point on a sphere**, 16 viewpoints each.
3. A path is kept only if `S_low < area(unseen mask) < S_high` and `min depth > d0`, i.e. not too much unseen content and no near-plane collision (Eq. 5; thresholds not published).
4. **Generate 25% longer, then throw the tail away**, because "the tail frames often exhibit hallucinations caused by error accumulation". Keep only 4 sharp, wide-baseline frames per clip.
5. **Geometry-guided denoising** (Eqs. 6-9):
   - invert the render: `x_T0 = (1-T0)·x_ref + T0·ε`;
   - each flow step, blend `x_{t-1} = M(t)·x_ref,t-1 + (1-M(t))·x'_{t-1}`;
   - `M = M_ref` (strict) for `T1<t≤T0`, then `((T1-t)/(T1-T2))^ρ · M_ref` (relaxing), then 0 (free) for `t≤T2`;
   - values of T0, T1, T2 and ρ are not given.
6. Ablation (Table 3): without guidance there is content drift. With strict guidance all the way, artefacts and holes are not repaired. Without the mask, the result is just as bad.
7. **The visible mask comes from ray tracing the periodically extracted mesh, not from Gaussian alpha.**
8. **Losses** (Eqs. 10-11):
   - generated views: `U ⊙ (L_laplacian + λ1·L_reg(2DGS/MAtCha) + λ2·(1 − Nᵀ N̂_Metric3D))`. U is a per-pixel confidence from VGGT fusion. L1 is replaced by a Laplacian loss "to mitigate generated artifacts in high-frequency details". λ values are not given.
   - real views: `L_c + λ1·L_reg + λ2·L_n`.
9. Generated views are back-projected with monocular depth to add Gaussians. Each cycle re-renders from the improved model and generates again.

**Philosophy in one line:** the video model is a constrained completion device. The 3D render pins every visible pixel during the early, layout-setting steps. Only truly unseen pixels and late-step details are free, and only short, well-anchored camera arcs are used.

**What transfers to editing:**

| VidSplat idea | Transfers? | How, for us |
|---|---|---|
| Short orbit around the key view's **ray-surface point** (16 views) | **Yes, core idea** | New `arc` mode: pivot = key-view centre-ray hit on the GW surface (median depth at the image centre), not the global `focus_point` (`make_camera_path.py:40-49,101-115`). |
| Generate +25%, discard the tail | **Yes, free** | Generate 81 frames over 1.25·A and keep frames 0-64 (65 = 4·16+1, still latent-aligned). |
| Validity test (unseen-area band, near-plane test) | **Yes** | Reject an arc if its G share (see glossary) is > 40% or < 3% at the last kept frame, or if min GW depth < 0.1·r anywhere. |
| Latent blending with a 3-stage schedule | **Yes, as an option on top of VACE inactive frames** | Strict on K for steps 1-12 of 30, relaxed (ρ=1) for 13-21, free for 22-30. This needs Euler or UniPC with the corrector off (see vfv_final §4). It is VidSplat's answer to "VACE does not keep kept pixels exactly". |
| Mesh ray-traced visibility masks | **Yes, and GW has the mesh** | Build K/G from mesh depth via `nvdiff_rasterization` (`scene/mesh.py:24`), and use Gaussian alpha only as a secondary check. This fixes the soft-alpha problem (median opacity 0.22). |
| Confidence-weighted, Laplacian-pyramid loss on generated frames + normal prior | **Yes** | See §3, L_gen. |
| Few keyframes per clip | **Partly** | Photometric loss on every 4th frame. Dense frames are kept for multi-view NCC (§3). |
| Iterative cycles (generate, fit, re-render, generate) | **Yes** | This is the freeze loop. |
| Anchor = real input photos | **Must change** | In editing the anchors are (1) the Qwen key view plus the Gaussians fitted to it, and (2) the **original GW geometry** as a geometry-only teacher for everything the edit does not need to move (§3, L_fs and L_far). |

Closest editing analogue, found today: **VidEdit3D** (arXiv 2610.35756, Oct 2026, Westlake; code not seen).
- Wan2.1-I2V-14B, 61-frame clips between farthest-point-sampled keyframes (N=4 small scenes, N=7 large).
- Keyframe distance `d = ||c_i − c_j|| + arccos(f_iᵀ f_j)`, joined by Kochanek-Bartels splines.
- **Bidirectional propagation from one edited anchor.** Each branch stops at its first clip rejected by a CLIP check. The last edited frame of one clip conditions the next.
- 3DGS fit: 3,000 iterations, `0.8·L1 + 0.2·(1−SSIM)`, gradients gated to Gaussians selected by depth-tested mask projection `|z − D| < τ`.
- **Their limitation E.2 hits us directly:** large-area appearance edits "drift or fade toward the source appearance in later views" (their Fig. 11). "Snowy winter" is exactly such an edit.

---

## 1. How editors keep geometry correct when Gaussians may move or densify (ranked by usefulness to us)

1. **GaussianEditor, Chen et al. CVPR'24: Hierarchical GS + anchor loss** (code read today; repo licence "NOASSERTION", i.e. custom).
   - **Loss:** `L = L_edit + Σ_{P∈{x,s,q,α,c}} λ_P · mean_i[ a_{g(i)} · (P_i − P̂_i)² ]` (paper Eqs. 7-8; `GE: gaussian_model.py:152-182`). It is MSE in raw parameter space (log-scale, logit-opacity, both SH dc and rest), over the editable mask only.
   - **Default weights** (`GE: configs/edit-n2n.yaml`): λ_color = 5, λ_geo = 50 (xyz and rotation), λ_opacity = 50, λ_scale = 50; L1 weight 10, perceptual 10.
   - **Per-generation weight a_g** (`GE: GassuianEditor.py:63-65`; `gaussian_model.py:38,136-149`):
     - generation 0 (original) starts at 1.0;
     - at every densification, all existing generations are ×2, capped at `MAX_ANCHOR_WEIGHT = 10`;
     - the previous newest generation gets 0.1;
     - the newborn generation gets 0.
   - **Key detail:** the anchor snapshot P̂ is **re-taken at every densification** (`update_anchor()` at `GE: gaussian_model.py:806`). So it limits movement since the last densification. It does not pull back to the original.
   - **Densification limit** (`GE: gaussian_model.py:768-796`; `GassuianEditor.py:42`):
     - every 100 steps, densify only Gaussians whose gradient is in the **top 1%** (`max_densify_percent = 0.01`) among masked ones;
     - prune when opacity < 0.005 or the Gaussian is too big, **only inside the edit mask**;
     - children inherit the parent's semantic label.
   - Their ablation (Fig. 7): without HGS, the Gaussians "spread and densify across the entire scene", giving blur.
2. **ProEdit** (NeurIPS'24, arXiv 2411.05006).
   - Splits a geometry-changing edit into progressive sub-edits.
   - "Adaptive Gaussian creation": at the start of each sub-task, **set every Gaussian's opacity to the prune threshold and train some iterations without densification**. Gaussians that belong on the surface regain opacity; wrong ones fade and are culled.
   - Creation is limited by a scheduled number of new Gaussians, based on the current count and the number culled. The schedule formula is in Appendix D, which I could not read (unverified).
   - Code: not checked.
3. **VidEdit3D** (above).
   - Depth-tested selection `|z_iv − D_v(u)| < τ_depth` and support `w_i = mean_v M_v(u_iv) > τ_w` gate the gradients of position, appearance, scale, rotation and opacity.
   - New Gaussians inherit their parent's selection.
4. **EditSplat** (CVPR'25; repo licence NOASSERTION).
   - Multi-view Fusion Guidance: reproject edited views into the target view with 3DGS depth and blend by depth. Top 5 adjacent views.
   - Attention-Guided Trimming: **prune the Gaussians with high attention, then re-optimise only those**. This is the cleanest "let the edit region regrow its geometry" precedent.
5. **DATENeRF** (ECCV'24).
   - Depth ControlNet plus reprojection of edited pixels with NeRF depth.
   - Inpaints **only disocclusions** first, then refines the whole masked region.
   - Naive chained reprojection accumulates errors, which matches our orbit drift.
6. **GaussCtrl** (ECCV'24, BSD-3).
   - Depth-conditioned ControlNet edits all views at once, with attention-based latent alignment to reference views; the 3DGS is updated once.
   - Geometry is kept because the depth condition is the original depth, so it **cannot** add volume.
   - Useful for us only as the "D0 as condition" idea.
7. **DGE** (ECCV'24; no licence file).
   - Views treated as an orbital video; spatio-temporal attention plus **epipolar constraints**; fit directly; about 4 min per edit.
   - Geometry comes only from multi-view consistent images.
8. **ViCA-NeRF** (NeurIPS'23; no licence file).
   - Depth-based projection of keyframe edits plus learned blending. Details are from memory (unverified).
   - **ConsistDreamer** (2406.09404): surrounding views as context, 3D-consistent structured noise, self-supervised consistency training.
   - **Instruct-GS2GS** (nerfstudio): IN2N dataset update on splatfacto, no explicit geometry prior (from memory, unverified).
   - **3DitScene** (ICLR'25): single image to language-disentangled GS; not for whole-scene edits.
9. **2025-2026 geometry-changing work** (none uses a free-space prior):
   - **V2Edit** (2503.10634): progressive sub-edits with CogVideoX.
   - **TRACE** (2604.01207): mesh anchors aligned with monocular point clouds via Chamfer + SDF, then contextual video masking; object insertion only.
   - **ViP3DE**, **EditCast3D**, **Tinker**, **View Matters** (keyframes never overwritten).
   - **G4Splat** (2510.12099): voxel visibility from depth replaces alpha masks; plane-aware depth plus Depth-Anything-V2 rescaled by least squares to plane depth; each region supervised mainly by **one** view to avoid conflicts; 3 generative loops.
   - **Gap:** I found no editor that uses the original capture's depth as a free-space carving constraint on the edited model. That is our opening.

---

## 2. Depth/geometry priors for the EDITED video frames (ranked)

"EU-usable" here means no territorial exclusion, unlike Voyager/Hunyuan. None below has one. CC BY-NC is fine for non-commercial academic research. None runs in the GW env; each needs its own env.

| # | Model | Licence (weights) | Size | Known K / poses in? | A100 fit, speed for 81 frames | Use |
|---|---|---|---|---|---|---|
| 1 | **Depth Anything 3** (DA3), pose-conditioned | DA3-BASE / SMALL / METRIC-LARGE / MONO-LARGE: Apache-2.0. DA3-LARGE-1.1: **conflict** (HF tag apache-2.0, README table CC BY-NC 4.0). GIANT and NESTED: CC BY-NC 4.0 | 0.08-1.4 B | **Yes:** `inference(image, extrinsics (N,4,4), intrinsics (N,3,3), align_to_input_ext_scale=True, process_res=504)` (`DA3: api.py:133-218`) | Fits; DA3-Streaming < 12 GB for long videos; speed unverified | **Multi-view consistent depth of the edit in GW's scale**, plus `conf` as VidSplat's U |
| 2 | **MapAnything** (Meta) | `map-anything-apache`: Apache-2.0; `map-anything`: CC BY-NC 4.0 | not stated | **Yes:** `intrinsics`, `camera_poses` (cam2world), optional `depth_z`, `is_metric_scale` | Up to 2000 views on 140 GB (memory-efficient mode); speed is only in plots | Same role as DA3. `depth_z` might take GW depth on K pixels; partial depth with a mask is unverified |
| 3 | **Video Depth Anything** | Small: Apache-2.0; Base/Large: CC BY-NC 4.0 (HF tags agree) | 28 M / 113 M / 382 M | No (relative; metric variants exist) | Large: 23.6 GB FP16; "14 ms" latency at 1×32×518² (per frame vs per window is unclear), so 81 frames ≈ seconds | Cheapest temporally consistent prior. Align per window in disparity space to GW depth on K |
| 4 | **MoGe-2** (`moge-2-vitl-normal`) | MIT (HF tag) | ViT-L | Takes known FoV (`--fov_x`) | 60 ms per image, so ~5 s for 81 frames | **Best normal prior.** Metric depth per frame, align per frame |
| 5 | **Pi3X** | Code BSD-3; weights CC BY-NC 4.0 (README; the Pi3 HF tag says bsd-2, conflict) | ~1 B (unverified) | **Yes:** poses, intrinsics, depth conditioning (`example_mm.py`) | Unverified | Alternative to 1 |
| 6 | **VGGT-1B** | CC BY-NC 4.0; `-Commercial` variant gated (manual form); code licence excludes military use | 1 B | **No** pose input; Sim(3)-align its cameras to GW's | 100 frames ≈ 3.1 s / 21 GB (paper table, from memory, unverified) | Confidence or cross-check only |
| 7 | **Depth Anything V2** | Small: Apache; Large: CC BY-NC | | No | Fast | Already wired in GW for depth order (`regularization/regularizer/depth_order.py:7-57`) |
| 8 | **DUSt3R / MASt3R** | CC BY-NC-SA 4.0 | 0.6 B | Global aligner can fix poses and focals (from memory, unverified) | O(N²) pairs, slow for 81 frames | Not recommended |
| 9 | **DepthCrafter** | **Academic / research only** (custom) | SVD-based | No | ~26 GB at 1024×576, 110-frame windows; diffusion, so slow | Not recommended |
| 10 | **Depth Any Video** (Apache, HF tag) · **ChronoDepth** (MIT code; weights unverified) | | SVD-based | No | Unverified | Fallback for 3 |

**Recommended default: DA3 with GW cameras and a GW-depth sanity gate.**
1. Run `DA3-BASE` (Apache) for a licence-clean path, or `DA3-GIANT-1.1` for research quality, on the 65 kept frames plus the key view. Pass the GW path w2c and K.
2. Robust-align once per window: `s, b = argmin Σ_{u∈K} ρ(s·D_da3(u) + b − D_gw(u))`, with Huber ρ and δ = 1% of the median depth.
3. Accept the window only if the median `|s·D_da3 + b − D_gw| / D_gw` on K is ≤ 2%. Otherwise fall back to VDA-L aligned in disparity.
4. Confidence: `U = conf_da3 · exp(−|res_K| / σ)`.
5. Normals always come from MoGe-2.

---

## 3. Recommended fit objective: all parameters, densify/prune, no drift, correct from unseen views (ranked)

Notation:
- F: free plus newborn Gaussians.
- A: anchored (fitted in an earlier window or in the key step). Each Gaussian i has a window id w_i and an anchor snapshot P̂_i taken **when it was anchored, and never refreshed**. This differs from GE.
- D0, A0: depth and alpha of the **original** GW model (iteration 30000), rendered on the fly with a frozen copy (no gradient), or cached per training camera on the CPU.
- S: "edit-support" pixels, where the edit is allowed to put geometry in front of D0 (defined in item 3).

**Per-window loss:**
```
L = L_gen + λ_key·L_key + λ_rep·L_replay                      (render-space anchor)
  + λ_d·L_depth + λ_n·L_normal + λ_dn·L_dn + λ_mv·L_mv          (geometry of the edit)
  + λ_fs·L_fs + λ_far·L_far                                     (no floaters off-orbit)
  + Σ_P λ_P·L_anchor^P + λ_o·L_opac                             (parameter-space anchor)
```

1. **Render-space anchor first (most important; it allows re-parametrisation).**
   - `L_key = 0.8·L1 + 0.2·(1−SSIM)` on the Qwen key view. It is in **every** batch (or every 2nd step), with λ_key = 1.
   - `L_replay`: same loss on stored targets of earlier windows, restricted to their K ∪ G pixels; λ_rep = 0.2 (20% of batches).
   - Moving, splitting or re-colouring anchored content is then allowed **only if the renders stay the same**. That is exactly "already-edited regions stay consistent" without bit-freezing.
2. **Generated-frame loss** (VidSplat Eq. 11 style):
   - `L_gen = mean_u U(u)·w_cls(u)·[L1 on G+B pixels (or a Laplacian-pyramid L1, 5 levels) + 0.2·D-SSIM]`;
   - `w_cls`: K = 0, since K targets are the anchored renders and are already covered by `L_replay` (B = 0.25, G = 1);
   - use every 4th frame (1, 5, …, the frames VACE samples).
3. **Depth and normals of the edit:**
   - `L_depth = mean_{u∈G} U·|D_r − D̂| / D̂`, with D̂ the aligned DA3 (or VDA) depth. Same form as `mono_prior.py:139-145`. λ_d = 0.2, ramped in over the first 30% of the window's iterations (`configs/mono_prior/normal_depth.yaml` uses 0.2).
   - On K pixels the depth target is the anchored render (inside `L_replay`).
   - `L_normal = mean_G (1 − n_r·n̂_MoGe)` (`mono_prior.py:131-137`), λ_n = 0.05.
   - `L_dn`: GW's own depth-normal consistency (`train.py:467-511`; default λ = 0.05, `train.py:1056`).
   - `L_mv`: GW's multi-view NCC + geometric term between the dense arc frames (`regularization/regularizer/multiview.py:64`, `regularization/multiview.py:185` lncc). A short dense arc gives exactly the small-baseline neighbours it expects (`configs/multiview/smoke.yaml`: max angle 30°, 8 neighbours, ncc 0.6, geo 0.02). Use λ_mv at 0.5× those weights, masked by U.
   - **This is the main reason dense arcs help geometry:** VACE frames carry parallax, so snow thickness can be triangulated.
4. **Free-space carving with the ORIGINAL capture (stops floaters that only satisfy the orbit).**
   - Real training cameras saw empty space in front of D0, so nothing new may appear there, except a thin edit layer or multi-view-supported additions.
   - Differentiable, on a random batch of 4 Mip-NeRF training cameras per step:
     `L_fs = mean_{u∉S} [ relu(D0 − δ_add − D_r)/D0 ]·1[A0>0.5] + 0.25·mean_u [ relu(D_r − D0 − δ_hole)/D0 ]·1[A0>0.5]`.
   - Hard version at every densification: **prune any F Gaussian whose centre lies in front of `D0(u) − δ_add` in ≥ 2 training views** where `A0(u) > 0.5` and `u ∉ S`. This is VidEdit3D's depth test reversed. GW's `evaluate_cull_sdf_values` (`regularization/sdf/integration.py:26`) is the batched point-versus-views machinery to reuse.
   - **Defaults:** δ_add = 1% of `scene.cameras_extent` (snow layer; raise to 3% for "thick snow"), δ_hole = 0.5%, λ_fs = 0.5.
   - **S (allowed added geometry):** pixels where aligned edited depth from **≥ 2 different arcs or key views**, projected into that training view, agrees within 1% and lies in front of D0 by more than δ_add. That is multi-view consensus: a single-view hallucination cannot open free space.
5. **Random far/high views vs the original as geometry teacher.**
   - Every 4th step, sample a camera: a random training camera with radius ×U(1.0, 1.5), elevation +U(0, 25°), looking at the pivot.
   - `L_far = mean_{u∉S} relu(D0 − δ_add − D_r)/D0 + 0.5·mean_u relu(A_r − A0 − 0.05) + 0.1·L_order(D_r, D0)`.
   - `L_order` is GW's `compute_depth_order_loss` (`regularization/depth/depth_order.py:35`): relative-order agreement, tolerant of thickness, penalising order flips.
   - λ_far = 0.1. The alpha term stops new opaque mass in regions that were empty, such as the black background (`white_background=False`).
6. **Parameter-space anchor (HGS, adapted).**
   - `L_anchor^P = mean_{i∈A} a_i·(P_i − P̂_i)²`, with λ_P = (color 5, geo 50, opacity 50, scale 50) from GE `edit-n2n.yaml`.
   - `a_i = min(10, 0.1·2^{(w_now − w_i)})` for edited Gaussians (GE's schedule `GE: gaussian_model.py:136-149`, but per window).
   - Original Gaussians never touched by any edit get **geometry-only** anchoring with a = 1 → 10 (xyz, scale, opacity) and **no colour anchor** (a global edit must recolour them).
   - Key-view Gaussians get a = 10 from the start. This is the second requirement: VACE passes cannot rewrite what the key view defined.
7. **Densification limits:**
   - GW `densify_and_prune_radegs` (`train.py:715-737`) with a gradient mask on F;
   - **top 1% gradient per 100 steps** (GE) and GW's `budget` capped at +10% of the Gaussian count per window;
   - children inherit `w_i` and free status;
   - prune only inside F (GE's fix, `GE: gaussian_model.py:794`);
   - recompute `filter_3D` after each densification (`train.py:734-736`).
   - **ProEdit trick, restricted to newborns:** set their opacity to the prune threshold (0.05, `train.py:728`), train 100 steps without densification, then prune.
   - `L_opac = mean_{i∈F} σ(o_i)`, λ_o = 0.01 (3DGS-MCMC-style; unverified for GW).
   - Scale cap: prune F Gaussians with max scale > 0.1·extent (GE `big_points_ws`).
8. **Drift test after every window** (replaces the colour-only bit-identity assert):
   - PSNR(render, key) ≥ 30 dB;
   - replay PSNR on earlier K pixels drops by ≤ 0.5 dB;
   - L_fs violation share on training views ≤ 1%;
   - far-view alpha excess ≤ 2%.
   - Thresholds are suggestions (unverified).

---

## 4. Camera paths: short dense arcs around the key view (spec for a new `--mode arc`; nothing implemented)

The current `orbit` mode (`make_camera_path.py:101-115`) loops 360° around the least-squares `focus_point` at the median radius with ±6° elevation. At 260 frames per 360° that is **1.38°/frame**, the setting that drifted.

**Proposed `arc` mode.** Args:
- `--key <train image name | path frame>`, `--pivot surface|focus` (surface = key centre ray ∩ GW median depth, VidSplat-style);
- `--arc_deg A`, `--dir +1|-1`, `--elev_end Δe`, `--radius_end s`, `--frames 81`, `--extend 0.25`.
- Frame 0 = the key camera exactly, so latent 0 is the Qwen edit.
- Generate over 1.25·A and keep frames 0-64.
- Interpolate azimuth, elevation and radius with smoothstep; look at the pivot.

**"Key fan" (KF) per key view, each arc 81 frames:**

| Arc | Azimuth | Elevation | Radius | Purpose |
|---|---|---|---|---|
| H+ / H− | ±30° generated (24° kept), 0.37°/frame, **3.7× denser** than orbit_1.3B | 0 → +4° | 1.0 | Horizontal multi-view consistency |
| U (up) | +8° | 0 → +25° | 1.0 → 1.3 | **Higher / farther views**, what L_far needs |
| O (out) | 0 | +5° | 1.0 → 1.5 | Dolly out: periphery appears, VACE fills the borders |

**Coverage:**
- Bidirectional from the Qwen key (VidEdit3D two-branch).
- The next arc starts at the last frame whose first latent group still has K share ≥ 0.6. Expected step about 12-15°, which is about 0.5 overlap (G1NDiff Stage I).
- Both branches meet near 180°, where a **second Qwen key** (vfv_final step 8) closes the loop.

**Budget:**
- 1 key + H± + U + O ≈ 4 windows ≈ 15 min (1.3B: 163 s VACE + ~60 s fit per window). That is the smoke test.
- Full 360° ≈ 2×12 H arcs + 6 U arcs ≈ 30 windows ≈ 1.8 h (1.3B), about 6 h (14B).

**First, measure A:** sweep A ∈ {12, 20, 30, 45}° on one branch and record K share at frame 64, seam ratio and replay PSNR. The 0.6 threshold and 30° default are guesses (unverified).

**Key-anchor step (replaces window −1 of vfv_final):**
1. Estimate the Qwen key's edited depth with MoGe-2, aligned to D0 on pixels where |ΔRGB| is small.
2. Forward-warp the key view's RGB-D (z-buffered) into the first ±8° of H+/H−. These are the VACE inactive frames for arc 0, so added volume (snow piles) is reprojected with its **edited** geometry, not painted onto old geometry.
3. Fit with all §3 losses.
4. Anchor the Gaussians with alpha·T share ≥ 0.8 in the key view (a = 10).

---

## 5. Recommended defaults, in order of implementation priority

1. Free-space carving (§3.4) + far views (§3.5) against the original GW. Cheap, no new model, and it directly answers "geometrically correct from other / farther views".
2. Render-space anchor (key + replay) + HGS parameter anchor + top-1% densification.
3. `arc` mode with +25% extension; H± at 30° and U/O arcs.
4. Mesh ray-traced K/G masks.
5. DA3 pose-conditioned depth + MoGe-2 normals on G pixels, with the K-alignment gate.
6. VidSplat 3-stage latent blending as an A/B on top of VACE.

## 6. Unverified / open points

- VidSplat's T0, T1, T2, ρ, S_low, S_high, d0 and λ values (not published); code unreleased.
- ProEdit Appendix D schedule.
- DA3 and MapAnything speed and memory for 81 frames at 480p; whether MapAnything accepts partial `depth_z`.
- Licence conflicts: DA3-LARGE-1.1 and Pi3 (HF tag vs README); treat as CC BY-NC.
- VGGT timings (from memory).
- Instruct-GS2GS and ViCA-NeRF details (from memory).
- All thresholds in §3-4 (δ_add, the 0.6 K share, a_i schedule per window, λ values) are starting points, not measured.
- VidEdit3D E.2: whole-scene appearance edits fade along trajectories. Expect it for "snowy winter", and keep the per-window reference image and the second key.
- 14B + GW + teacher copy on one A100: memory untested.

## Glossary entries to add (I am read-only)

- **arc mode:** short camera path starting at a key view.
- **KF (key fan):** the H±/U/O arcs around one key view.
- **H± / U / O arcs:** horizontal / up / out arcs.
- **L_fs:** free-space carving loss against the original GW depth.
- **L_far:** random far-view depth/alpha teacher loss.
- **S (edit-support):** pixels where multi-view consensus allows new geometry.
- **HGS anchor:** GaussianEditor's per-generation parameter pull.
- **δ_add:** allowed thickness of added geometry.
- **K / G / B:** keep / generate / band pixels (vfv_final §2 step 3). "G share" is the fraction of an arc frame's pixels in G, the part VACE must generate.

## Sources

- https://arxiv.org/html/2605.11424 · https://github.com/tangjm24/VidSplat
- https://arxiv.org/html/2311.14521v4 · https://github.com/buaacyw/GaussianEditor (`configs/edit-n2n.yaml`, `gaussiansplatting/scene/gaussian_model.py`, `threestudio/systems/GassuianEditor.py`)
- https://arxiv.org/html/2411.05006v1 · https://arxiv.org/html/2610.35756 · https://arxiv.org/abs/2412.11520 · https://arxiv.org/abs/2404.04526 · https://arxiv.org/abs/2403.08733 · https://arxiv.org/abs/2404.18929 · https://arxiv.org/abs/2406.09404 · https://arxiv.org/abs/2405.18424 · https://arxiv.org/html/2510.12099 · https://arxiv.org/html/2604.01207v1 · https://arxiv.org/abs/2607.19777
- https://github.com/ByteDance-Seed/Depth-Anything-3 (README, `src/depth_anything_3/api.py`) · https://github.com/facebookresearch/map-anything · https://github.com/DepthAnything/Video-Depth-Anything · https://github.com/microsoft/MoGe · https://github.com/yyfz/Pi3 · https://github.com/facebookresearch/vggt · https://github.com/Tencent/DepthCrafter · https://github.com/naver/dust3r
- HF model API licence tags for: moge-2, DA3, VGGT-1B, Pi3, Pi3X, VDA, map-anything-apache, depth-any-video.