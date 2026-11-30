# Final plan: key-anchored short arcs ("VidSplat for editing", VSE)

I worked read-only: no jobs, no repo edits, and I did not overwrite vfv_final.md. The caller can save this text over it. Every threshold is an untested starting value unless it is marked measured.

I re-checked these claims today:
- `ours.py:164-165`: expected depth is the median depth.
- `render_backward.cu:850,884`: the depth gradient goes only to Gaussians near the T=0.5 crossing.
- `gaussian_model.py:191,787`: `spatial_lr_scale` is 0 after `load_ply`.
- `gaussian_model.py:2106-2116,2153-2154`: split selection runs on all padded rows, and the parent is deleted.
- `make_camera_path.py:54`: the only modes are forward and orbit.
- `vace_edit.py:3,142-149`: the keyframe is a path render, and the masks are per frame.

## 0. VidSplat

- **What it is:** VidSplat, arXiv 2605.11424, SIGGRAPH'26 (https://arxiv.org/abs/2605.11424). No code has been released.
- **Task:** sparse-view 2DGS reconstruction, using Wan2.1-I2V without training.
- **Paths:** short orbits (16 views) around the point where an input view's centre ray hits the surface. Each clip is generated 25% longer and the tail is dropped.
- **Guidance:** the render pins visible pixels during the early denoising steps. Only unseen pixels and late-step detail are free.
- **Training set:** generated views are added and never rewritten. Their loss is weighted by confidence (Laplacian loss plus a normal prior).

**What we take:**
- The video model is a completion and consistency device, not a content generator.
- Short arcs start at an anchored view and pivot on its surface hit.
- The tail is dropped, and a validity gate is applied.
- The dataset only grows.

**What we add for editing:**
- The anchor is the Qwen key view, not real photos.
- The original GW geometry acts as a free-space teacher at the real training cameras. Sparse-view methods have no such evidence.

## 1. Idea

- The Qwen-edited key view K0 defines the edit. Its Gaussians are fitted first, with all parameters, and their colour is then locked.
- Each VACE pass is a short, dense arc (20°, 0.31°/frame) that starts exactly at a key. Most pixels are renders of anchored Gaussians (K) and are pasted back verbatim. VACE fills only disocclusions and the periphery (G).
- This is G1NDiff (reproject, then fill the unseen part) plus IN2N (the dataset updates and the model refits), with a video model for consistency.
- The fit moves, densifies and prunes Gaussians freely. Three things hold it in place:
  - **Image-space anchor:** stored views never change, so Gaussians may move or split only if old renders stay the same.
  - **Geometry teacher:** the original model's depth D0 at the 244 training cameras and at gated far probes. Mass may appear in front of D0 only inside an edit-support set S.
  - **Triangulation:** multi-view NCC on the dense arc frames, so snow thickness is triangulated, not taken from mono depth.
- 360° coverage comes from several keys at about 0.5 overlap. Keys after K0 are Qwen fills of the current render, so they agree with what is already fitted.

## 1b. Camera paths (new `--mode arc|probe`)

- **Pivot:** the GW median depth at the key's centre pixel (`render_depth_alpha`, `beags_api.py:14-20`), placed along the key ray.
- **Motion:** a rigid rotation of the key camera about the pivot. Frame 0 is exactly the key camera, with the same K and roll.
  - Azimuth, elevation and radius change linearly. Not smoothstep: smoothstep makes the first latent groups near-copies of the key and runs the middle at 1.5× speed.
- **Frames:** 81 generated over 1.25·A. Frames 0-64 are kept.
  - Accepted training frames are the latent-sampled frames 1, 5, …, 61, plus frame 0. All 65 kept frames feed `L_mv`.
- **Resolution:** 768×512. That is the same 3:2 aspect as the 1558×1039 training images, so a training-camera key keeps its FoV.

| Arc | Azimuth kept | Elevation | Radius | Purpose |
|---|---|---|---|---|
| H+ / H− | ±20° (0.31°/frame, 4.4× denser than orbit_1.3B) | 0→+3° | 1→1.05 | horizontal consistency, parallax |
| U | +5° | 0→+16° | 1→1.2 | higher and farther views |
| O (ablation) | 0 | +4° | 1→1.4 | periphery |

- **Gate:** G share at frame 64 must be in [3%, 35%], and the minimum teacher depth must be above 0.1·r. Otherwise A is halved.
- **Sweep first:** A ∈ {12, 20, 30}°.

**Keys and chaining:**
- K0 is path frame 0. It reuses `output/editing/vace/mip360_kitchen/smoke/keyframe.png`, which is an edit of the GW render, not the photo.
- From each key: H+, H− and U, then one chained H arc per side. A chained arc starts at the last accepted frame whose first latent group has K share ≥ 0.6, and its frame 0 is the fitted render there.
- **Next key:** the first orbit position (2° steps, alternating sides) where the anchored mean coverage is ≤ 0.5. Expect 45-60° spacing, so 6-8 keys (unverified).
- **Making key n>1:**
  1. Render the current model at that camera.
  2. Run Qwen with K0 as the reference.
  3. Paste back the K pixels and colour-match G on a ring.
  4. Anchor it softly, not locked.
- **Loop closure:** the branches meet near 180°. The last arc has K-anchored first and last latent groups.

## 2. The loop

**Processes:**
- VACE server in the qwenedit env. It loads once: 84 s for 1.3B (measured).
- GW driver in the GW env.
- MoGe server in the artifixer env, kept resident.
- They hand over through files (`request.json`), as in vfv_final §2.
- Qwen keys run in separate, earlier jobs (42 GB, 266 s, measured).

**Step 0. Setup** (once, written to disk)
1. `load_model` (`beags/common.py:29-42`). Set `g.spatial_lr_scale = scene.cameras_extent` (about 4.95) before `training_setup`. Otherwise the xyz lr is 0 (`gaussian_model.py:1054`).
2. Keep a frozen teacher copy (about 0.3 GB).
3. Cache D0, N0 and A0 at half resolution:
   - for the 244 training cameras (the 35 llff test cameras are kept for metrics only);
   - for 32 probes (radius ×U(1.2, 1.5), elevation +10..30°), 16 used and 16 held out.
   - About 1.1 GB of host RAM.
4. **Probe gate:** reject a probe if its minimum D0 is below 0.1·r or its A0 coverage is outside [0.5, 1.0]. Weight each probe by how well its D0 agrees with the nearest training cameras.
   - Measured (job 65308116): the first upper bound 0.98 rejected all 32 kitchen probes, which have coverage 1.00 (an enclosed 360° scene). The bound is now 1.0 (`--probe_cov_max`). Their min D0 is about 0.77·r.
5. Build the free grid once from the teacher with `march_free_space` (`hollow/free_space.py:141-175`), with `bounds=` around the edit, voxel about 1.5 cm and `margin_voxels=2`.
6. Measure σ_MoGe: run MoGe on 20 teacher renders, align it, and take the residual distribution.

**Step 1. Key fit (K0)**
1. **Depth of the edit, by differential depth:**
   - ΔD = s·(MoGe(I_key) − MoGe(R_orig)), same model and FoV, with s fitted on all pixels against D0.
   - D_key = D0 + ΔD.
   - Cg = {−ΔD/D0 > 3σ}, connected components larger than 400 px. This is the geometry-change mask.
   - C (colour change) is kept separate and is used only for the metrics.
2. Set S_key = Cg. The key is trusted for geometry inside its own frustum.
3. Fit 800 iterations with all parameters, on I_key (weight 4) plus 8 z-buffered forward warps at ±2..8°. In Cg, add a two-sided depth loss to D_key.
4. **Lock rule (Q0):**
   - Q0 = Gaussians with ΣαT(key) / ΣαT(all training cameras + key) ≥ 0.8, view angle < 60°, footprint ≥ 4 px, opacity ≥ 0.1. αT comes from the `vis` buffer (`ours.py:38-43`).
   - Q0 colour (dc, f_rest) is hard-locked for the whole run. This is the "VACE never rewrites the key" rule.
   - Q0 geometry outside Cg is hard-locked; it is original, multi-view-valid geometry.
   - Q0 geometry inside Cg is soft (a=10). Only `L_mv` from the arcs and `L_key` act on it. It becomes hard-locked after 2 arcs agree on its depth within 2σ.

**Step 2. Render** at each frame, with no gradient:
- rgb, α_tot;
- coverage cov = anchored αT / α_tot, rendered with `colors_precomp`;
- teacher D0 at the arc cameras.

**Step 3. Masks** (from vfv_final §2.3):
- K: cov ≥ 0.9 and α ≥ 0.5. G: cov ≤ 0.1. B: everything else, plus an 8 px ring.
- Frame 0 is K=1, set to I_key verbatim.
- The latent-group mask builder samples frames [1, 5, …, 79]. G is dilated by 16 px.

**Step 4. VACE**
- `reference_images` = [K0, nearest key]. 30 steps, CFG 5.
- Hole-content A/B:
  - (a) grey hole with a white mask (default);
  - (b) teacher D0 disparity in G (the original scene is complete there);
  - (c) the warped edited D_key, for geometry-adding edits.
- Optional VidSplat 3-stage latent blend: Euler, or UniPC with `disable_corrector`.

**Step 5. Paste-back.** Ring colour match with `a·x+b`, then `target = Mf·vace + (1−Mf)·render`. K never comes from VACE.

**Step 6. Depth targets**
- D̂ = D0_arc + s·(MoGe(frame) − MoGe(render_orig)), with one (s, b) per arc fitted on K pixels of all frames.
- Changes below 3σ count as appearance-only.
- U_G = exp(−|D_i − warp(D_j)| / (0.01·D)), computed between neighbouring frames.
- MoGe normals on G.

**Step 7. Accept frames:** the latent-sampled kept frames with K share ≥ 0.5 that pass the DINO gate (vfv_final step 7). They are appended and never rewritten.

**Step 8. Fit:** 1500 iterations (§3).

**Step 9. Maturity** (snapshot taken once):
- a free row becomes mature when its confidence ΣαT on accepted pixels / ΣαT overall is ≥ 0.5 in ≥ 2 windows;
- and its opacity is ≥ 0.1;
- and it passes the veto.

**Step 10. Next arc or key**, as in §1b. Then the fill pass (vfv_final Stage II): any held-out probe or orbit view with cov < 0.98 gets an arc from its nearest view with cov ≥ 0.9. Cap: 12 arcs.

**Step 11. Final joint fit**
1. 4000 iterations on all stored targets, with the keys ×4.
2. Q0 geometry is released with a=10 and the colour stays locked.
3. Add the GW normal-field regulariser (`regularization/regularizer/normal_field.py`).
4. Re-extract the 2-pivot mesh (GPU). `depth_fusion.py:656` only recolours an old mesh, which is wrong after a geometry edit.

## 3. Losses, densification, anchors

```
L = 2·L_key + L_gen + 0.2·L_d + 0.05·L_n + 0.05·L_dn + L_mv
  + 0.5·L_fs + 0.1·L_far + 0.5·L_front + 1e-3·L_free + L_anc
```

**Losses:**
- **L_key:** 0.8·L1 + 0.2·DSSIM on K0 (other keys at 0.5).
- **L_gen:** pixel weights w = U_G on G, 0.25 on B, 0.25 on K.
  - At replay, K pixels whose stored target differs from the current anchored render by more than 0.08 are dropped.
  - Uses `photometric_loss` (`robust/losses.py:68`) plus a weight map.
- **L_d:** mean over G of U·|D − D̂|/D̂ (`mono_prior.py:139-145` form), ramped in over the first 30% of iterations. The mean is U-weighted (divided by ΣU, not the pixel count), so U moves weight between pixels but the total stays λ_d; a uniformly low U (noisy D̂ against a 1% tolerance) no longer weakens L_d. New Gaussians are seeded at the D̂ points that lie in front of the current surface (`anchor_semantics.md`: mono depth seeds new centres); densify alone cannot lift mass off a surface plane (S1b review: the cube needs 0.2-1 unit travel along K0 rays).
- **L_n:** 1 − n·n̂ on G. Outside Cg ∪ S, the target is teacher N0.
- **L_dn:** `train.py:466-511`.
- **L_mv:** NCC 0.3 + geo 0.01 over the 8 nearest arc frames, every 3rd iteration. Neighbours come from `compute_nearest_cameras(arc_cams)` (`multiview_gggs.py:19-84`), with viewpoint_idx = 10000+i (`multiview.py:104-105`).
- **L_fs** (4 training cameras, A0 > 0.5):
  - outside S: relu(D0 − τ_add − D)/D0 + 0.25·relu(D − D0 − τ_rm)/D0, with τ_add = 0.08 units (≈ 2 cm, at the 4.03 units/m MoGe scale) and τ_rm = 0.01·D0;
  - inside S: two-sided |D − D_S|/D_S with tolerance 2σ;
  - inside S where there is no depth estimate: one-sided, capped at 0.4 units.
- **L_far** (gated probes, confidence-weighted): the L_fs form + 0.5·relu(A − A0 − 0.05) + 0.1·L_order (`depth_order.py:35`).
- **L_front:** this catches the low-opacity fog that median depth cannot see.
  - L_front = mean over free rows i of σ(o_i)·relu(D0(u_i) − τ_add − z_i)/D0, where u_i is the projection of centre i.
  - Computed over 8 training cameras, only where A0 > 0.5 and u_i ∉ S.
  - It is a batched projection against cached D0.
- **L_free:** only the λ_free·density·contains term of `FreeSpacePrior` (`free_space.py:218-237`), on free rows. The global own-density and AABB terms are dropped.
- **L_anc** (mature rows, and Q0 geometry inside Cg):
  - 0.1·a_i·[‖Δx‖²/s_snap² + Δlogit_o² + ‖Δdc‖²], averaged over the visible rows;
  - a_i = min(10, 0.1·2^(w − w_i));
  - calibrate in S1 so that the anchor gradient norm is about 0.2× the photometric gradient norm.
  - There is no parameter anchor on original rows; L_fs and L_front cover them.

**Batch per iteration:**
- 15% K0, 10% other keys, 35% current arc, 25% replay sampled by overlap with the current arc (the previous arc gets at least 10%), 15% warped key views.
- Every 2nd iteration, one extra geometry render: 75% training camera, 25% probe.

**Optimizer:**
- vis = ((radii > 0) | rows with nonzero grad) & ~locked, with the AND applied last.
- `beags_finetune.py:216-224` ORs in extra rows before the step, so the AND must come after that.
- f_rest trains at lr/20, with an L2 pull to 0.
- xyz lr goes from 0.25·1.6e-4·extent to 0.01× of that over each window.

**Densify** (every 100 iterations, from 100 to 1000):
- Statistics come only from photometric key and arc renders at 768×512.
- Candidates are free and mature rows that have αT > 0 in the current accepted frames. Take the top 1% by abs-grad.
- **Wrapper around `densify_and_{clone,split}_radegs` (`:2157`, `:2091`):**
  - set padded grads of locked rows to −inf, so a zero threshold cannot select them and split cannot delete locked parents;
  - assert that `locked.sum()` and the locked rows are bit-identical afterwards.
- Global cap of 1.3×P via `_trim_to_budget` (`:92-108`).
- **Children:**
  - `mature`, `win` and `locked=0` are inherited with "parent" via `register_extra` (`:992-1019`);
  - after each densify, overwrite the snapshots of rows ≥ old P with their own birth values, and set `born_it` = the current iteration;
  - clone children start at opacity 0.05; split children keep the parent's opacity.
- **Prune** (free rows only; newborns only after 200 iterations):
  - opacity < 0.05;
  - max scale > 0.1·extent;
  - **veto:** the centre lies in front of D0 − τ_add in ≥ 2 training views with A0 > 0.5 and u ∉ S.
  - The veto runs every 100 iterations until the window ends, and once after the fit.
- Never call `reset_opacity`.
- After `compute_3D_filter(train ∪ arc ∪ probe)` (`:721-777`), restore `filter_3D[locked]`.

**S (edit support):**
- S_key, plus voxels where ≥ 2 *independent* generations place geometry in front of D0 and agree within 2σ.
- Independent means different Qwen keys, or arcs whose VACE input did not contain each other's G pixels. Arcs of one key's fan count as one source.
- Until a voxel passes, it is provisional and stays under the tight τ_add.
- S is splatted into the training and probe views.

## 4. Depth prior

| Source | Use | Status |
|---|---|---|
| Teacher D0/N0/A0 | L_fs, L_far, L_front, veto, free grid | exact |
| MoGe-2 (MIT), differential, per-arc (s, b) | D_key, D̂ on G, normals | already wired (`mono_prior_prepare.py`, artifixer env) |
| DA3-BASE (Apache), pose-conditioned with GW w2c and K | upgrade for D̂ and U | env unverified |
| L_mv on dense arcs | thickness by triangulation | GW code |

Gate: drop an arc's depth if the median K residual is above 3σ.

## 5. Code to write (new files only)

| File | Env | Contents | Hooks |
|---|---|---|---|
| `beags/vse_anchor.py` | GW | extras, lr fix, densify/prune wrapper, filter restore, optimizer mask | `gaussian_model.py:92,191,721,992,1176,2091,2157,2219`; `beags_finetune.py:216-224` |
| `beags/vse_geom.py` | GW | D0 cache, probe gate, L_fs, L_far, L_front, veto, S votes, free grid | `ours.py:15-176` (`mask=` `:104-109`); `free_space.py:141-237`; `depth_order.py:35` |
| `beags/vse_masks.py` | GW | cov, K/G/B, `latent_masks`, `paste_back`, ring match (from vfv_final §3) | `completion_gs.py:160-187` |
| `make_camera_path.py` arc and probe modes | GW | new mode in choices (`:54`), new branch | `look_at_w2c` `:26`; `focus_point` `:40`; JSON read by `render_path_gw.py:39-47` |
| `vse_driver.py` | GW | stages `setup`, `key`, `arc`, `fill`, `final`; resume from `state.pt` | `train.py:466-511`; `multiview.py:17-161`; `mono_prior.py:63` |
| `vace_server.py` | qwenedit | `run_window_px` with per-pixel masks replacing `vace_edit.py:142-149` | `load_pipe` `:110`; `titled_grid` `:71` |
| `moge_server.py` | artifixer | batched MoGe per arc, differential depth | |
| `tests/test_vse.py` | GW, CPU, run per file | see S0 | |
| `slurm/vse_smoke.sh` | | runs the three processes | |

SLURM account: IscrC_P2R-GS (user instruction for editing jobs).

## 6. Smoke ladder (debug QoS, 30 min, 1.3B)

All grids show ≥ 6 views (3 training, 2 probes, 1 arc frame), a title on every column, and renders of every intermediate step. Columns: "Original GW | Target | VSE render | D0 | D | |D−D0|/D0 | αT in front of D0 | anchored cov".

| # | Test | Pass |
|---|---|---|
| S0 | CPU tests: arc frame 0 equals the key (1e-9); linear angle step; latent masks match diffusers `interpolate`; split of a mature row gives mature children with their own snapshot; locked rows survive a zero threshold; L_anc moves a non-visible mature row | all pass |
| S1 | GW only: identity edit; a depth-only loss moves xyz; measure it/s with all losses; measure σ_MoGe | PSNR ≥ 35 dB; median \|D−D0\|/D0 ≤ 0.5%; xyz shift > 0 |
| S1b | Synthetic geometry edit: table-top Gaussians +3 cm along normals, plus a 10 cm cluster; targets only at key and arc cameras; fit from the original; priors on and off | edited-region median depth error ≤ 1 cm at held-out cameras and probes; unchanged-region outliers (>5%) ≤ 3%; floater mass ≤ 1%; clearly worse with priors off |
| S1c | Conflict test on `orbit_1.3B/w0-w2` | replay drop ≤ 0.5 dB |
| S2 | K0 fit + one H+ arc; hole A/B, one job per arm | raw VACE PSNR on K ≥ 30 dB; key drop ≤ 0.3 dB; locked rows bit-identical; seam ≤ 1.0; G share in band |
| S3 | Key fan + 1 chained arc (resumable, 2 jobs) | per-arc replay drop ≤ 0.5 dB; L_fs violations ≤ 1%; probe α excess ≤ 2% |
| S4 | Key 2 (Qwen fill) + meeting arc | K-pixel PSNR of key 2 ≥ 28 dB; seam ≤ 1.1 |

Ask the user before a full 360° run or 14B.

## 7. Metrics

| Metric | Where | Pass |
|---|---|---|
| Unchanged-region depth: median \|D−D0\|/D0 and share > 5%, outside Cg ∪ S | 244 training + 35 test cameras | ≤ 1% median, ≤ 3% outliers |
| Floaters: αT in front of D0 − τ_add; Σ opacity inside the free grid | 35 test cameras + 16 held-out probes | ≤ 1% |
| α excess and depth-order flip rate | held-out probes | ≤ 2% α excess |
| Seams: GS gradient ratio across `win` boundaries | | ≤ 1.3 |
| Seams: raw VACE | | ≤ 1.0 [plain 1.14, ref 1.09] |
| Drift: key PSNR and per-arc replay PSNR | | |
| DINO similarity to K0 vs azimuth | | spread ≤ 0.05 |
| CLIP direction | test cameras | CLIP weights unverified |
| Gaussian growth | | ≤ 1.3× |

## 8. Runtime and memory

| Item | Value |
|---|---|
| VACE-1.3B | 163 s / 25 GB per window (measured) |
| VACE-14B | 42.5 GB GPU, 70 GB host RAM, 11 + 16 min (measured) |
| Fit, 1500 iterations | 2.5-4 min at 6-10 it/s (estimate; GW measured 7-16 it/s with similar terms) |
| Setup | 3-6 min, once (estimate) |
| Per arc | about 6 min (estimate) |
| Full 360° (about 6 keys × 5 arcs + fill) | about 4 h on 1.3B, about 9 h on 14B (estimates) |
| GPU memory | 25 GB VACE + 10-20 GB GW + 3 GB MoGe fits on 64 GB (GW part estimated); 14B plus GW is untested and needs `--offload` |

## 9. Risks and unverified points

**Risks:**
- Hallucinated volume: S needs independent sources, plus the veto and L_front.
- Fading of a global edit along arcs (VidEdit3D E.2): K0 as reference, keys that fill only G, the DINO gate.
- MoGe noise is about the size of the snow layer: differential depth, 3σ thresholds, L_mv.
- Wrong single-view key geometry: Q0 geometry inside Cg stays soft until 2 arcs agree.

**Unverified:**
- the CUDA `adamUpdate` skipping masked rows;
- depth or grey hole fill for VACE;
- Qwen with two input images;
- DA3 env, speed and memory;
- every threshold, λ and the key spacing;
- whether the probe teacher is reliable at ×1.5 radius.

## 10. First 3 actions

1. Write `vse_anchor.py` (lr fix, densify wrapper, extras, optimizer mask), the arc mode and `tests/test_vse.py`. Run S0 on CPU.
2. Write `vse_geom.py`. Run S1 + S1b + S1c in the GW env (one debug job), plus σ_MoGe in the artifixer env.
3. Write `vace_server.py`, `moge_server.py` and the driver. Run S2 with the hole A/B.

**GLOSSARY codes:** VSE, arc mode, KF (key fan), H±/U/O, Q0 (locked key set), mature, cov, K/G/B, C/Cg, S, S_key, teacher, probe, L_fs, L_far, L_front, L_free, L_anc, veto, τ_add/τ_rm, σ_MoGe, S0-S4, S1b, S1c, fill pass.