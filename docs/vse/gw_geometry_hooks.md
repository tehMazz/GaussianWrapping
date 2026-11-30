# Code map: full GW finetune (all parameters, densification, depth priors) from a trained model

This step covered only the code map (tasks 1-5). The VIDSplat search belongs to another workflow step and is not covered here. Everything below was read-only. I submitted no jobs.

## 0. Problems that will break a naive full finetune

1. **xyz learning rate is 0 after loading a model.**
   - `load_model` (`beags/common.py:29-42`) goes through `Scene(load_iteration=…)`, which calls `load_ply` (`scene/__init__.py:77-81`). It never calls `create_from_pcd`, the only place that sets `spatial_lr_scale` (`gaussian_model.py:786-787`). So it stays 0 (`:191`).
   - `training_setup` then gives `xyz` lr = `position_lr_init * 0` (`:1054`), and the scheduler does the same (`:1090-1093`).
   - So `beags_finetune.py` never moves the means today.
   - Fix: set `gaussians.spatial_lr_scale = scene.cameras_extent` before `training_setup`. The kitchen training log gives xyz lr 0.000793 = 0.00016 × 4.95, so the extent is about 4.95.
2. **Densify and prune touch every row.**
   - `densify_and_prune_radegs` (`gaussian_model.py:2219-2263`) selects rows from all rows. Its split step deletes the parent (`:2153-2154`). Its prune runs on all rows: opacity below `min_opacity`, plus `big_points_ws` (`:2254-2260`).
   - `reset_opacity` (`:1176-1203`) clamps every row to ≤ 0.01.
   - All of these would destroy an anchor. Frozen rows must be masked out of selection and pruning, and the train.py opacity reset must be off (section 1.3).
3. **Recomputing `compute_3D_filter` changes frozen Gaussians too.**
   - The filter feeds the effective scale and opacity of every row (`get_scaling_n_opacity_with_3D_filter`, `:410-421`; used by `render_ours`, `ours.py:96`).
   - Snapshot `filter_3D[frozen]` and write it back after each recompute.
4. **The `ours` rasterizer has no separate expected depth.**
   - `expected_depth` and `median_depth` are the same tensor (`gaussian_renderer/ours.py:164-165`). Every "depth_ratio" blend in train.py is therefore a no-op.
   - The backward takes `grad_mdepth` (`submodules/diff-gaussian-rasterization_ours_beags/.../__init__.py:167`, passed to C++ at about `:216`). I did not read the CUDA kernel. GW's own DN, mono-depth and multiview geo losses depend on that gradient.
5. **The kitchen model has no bilateral grid file.**
   - `output/recon/gw_beags/mip360_kitchen/train/` holds no `bilagrid30000.pth`, although `gs_stats.json` says `"appearance": "bilagrid"`.
   - So raw renders ≠ photo colours, and `load_trained_grid` (`robust/bilagrid.py:240-265`) returns None.
   - Use training cameras for geometry (and, optionally, for distillation against the original render), not for a photometric loss against the photos.

## 1. Densification, pruning and per-Gaussian extras

### 1.1 Code path used by GW training
- **Stats.** Per step: `max_radii2D` and `add_densification_stats_radegs(viewspace_points, visibility_filter)` (`train.py:718-721`; `gaussian_model.py:2265-2272`).
  - `grad[:, :2]` is the normal gradient and `grad[:, 2:]` the abs-grad (RaDe-GS/GOF style).
- **Densify.** Every `densification_interval` (100), from `densify_from_iter` (500) to `densify_until_iter` (15000) (`arguments/__init__.py:96-100`): `densify_and_prune_radegs(grad_thr=2e-4, min_opacity=0.05, extent, size_threshold, use_abs_grad, budget=current_budget(...))` (`train.py:723-733`).
  - Abs-grad threshold: `Q = quantile(grads_abs, 1-ratio)` (`gaussian_model.py:2232-2233`).
  - Clone: `densify_and_clone_radegs` (`:2157-2216`). It samples a new mean inside the parent's covariance, because GOF does that.
  - Split: `densify_and_split_radegs` (`:2091-2154`). N=2, scale / 1.6, and the parent is pruned (`:2153-2154`).
  - Prune: opacity < 0.05, or `max_radii2D > size_threshold`, or scale > 0.1·extent (`:2252-2261`).
  - `size_threshold` is None unless `--use_max_size_threshold` (`train.py:724-726`, default False at `:1051`).
- **Hard Gaussian cap.** `--budget_cap` uses `current_budget` (sqrt ramp, `gaussian_model.py:111-119`) and `_trim_to_budget` (top-k by grad, `:92-108`), applied as a headroom in both passes (`:2235-2243`). This is the "max Gaussians" knob; 0 means off (`arguments:113`).
- **Opacity reset.** `reset_opacity()` when `opt.opacity_reset` and `it % 3000 == 0` (`train.py:742-746`). It is mip-filter aware (`gaussian_model.py:1176-1203`).
  - Turn it off with `opt.opacity_reset=False` (`arguments:105`).
  - The alternative is gated decay `--opa_decay`, which edits `_opacity.data` in place on gated rows (`train.py:754-759`). It would hit frozen rows unless masked.
- **Other prunes in train.py, all on every row:**
  - EpochPrune (`train.py:765-796`);
  - non-maximal pruning (`:799-811`);
  - normal-field densify (`:817-860`; `regularization/regularizer/normal_field.py:305-410`, via `densify_and_clone_from_mask`);
  - hollow prune and carve (`train.py:898-902`; `hollow/schedule.py:89-136`).
- **Sparse optimizer.** `SparseGaussianAdam.step(visibility, N)` (`submodules/diff-gaussian-rasterization_ms/.../__init__.py:497-540`) updates only the rows in `visibility`. It is called at `train.py:932` and `beags_finetune.py:221-224`.
  - Taking frozen rows out of `visible` is an exact freeze for parameters and Adam moments.
  - I did not read the kernel itself; the "rows not in the mask are not touched" behaviour is what `hollow/free_space.py:196-197` relies on.

### 1.2 How extra per-Gaussian tensors follow densify and prune (BEA-GS labels mechanism)
- `register_extra(name, tensor, default_for_new="parent"|"zero")` (`gaussian_model.py:992-1007`) stores a detached tensor in `self.extras`, aligned to rows.
- On prune, `prune_points` calls `_prune_extras(valid)` (`:1404`, `:1009-1011`).
- On densify, `densification_postfix(..., parent_idx)` calls `_extend_extras` (`:1507`, `:1013-1019`). `"parent"` copies the parent's value; `"zero"` fills zeros.
  - The postfix raises if `parent_idx` is missing while some extra uses "parent" (`:1458-1459`).
  - Every densifier passes `parent_idx`: clone (`:1622`), split (`:1666`), the radegs pair (`:2139`, `:2202`), `densify_and_clone_from_mask` (`:1585`, used by normal-field densify), and `clone` (`:2012`).
  - `reinitial_pts` sets extras to 0 (`:1797-1799`).
- `filter_3D` follows the same path: it is sliced in `prune_points` (`:1408-1409`) and children copy the parent's value (`:1485-1486`).
- Extras are saved in `capture()` / `restore()` (`:249-279`, `:314-324`). `save_ply` writes only `labels.pt` (`:1172-1174`), so other extras need their own `torch.save(gaussians.extras)`.
- `load_ply` clears extras (`:1305-1306`) and loads `labels.pt` if it sits next to the PLY (`:1307-1310`).
  - The kitchen `train/point_cloud/iteration_30000/labels.pt` exists, so `labels` (default "parent") is loaded automatically. That is harmless.
- Labels in beags_finetune: `load_model(..., with_labels=True)` (`beags_finetune.py:112`; `beags/common.py:36-39`), then `prune_points(never_hit)` (`:117`). That script does no densification.

**Sketch: anchor state that follows every densify and prune for free.**
```python
g.register_extra("frozen",     torch.zeros(P, dtype=torch.bool, device="cuda"), "zero")    # children are free
g.register_extra("anchor_xyz", g.get_xyz.detach().clone(), "parent")                       # snapshots
g.register_extra("anchor_opa", g.get_opacity_with_3D_filter.detach().clone(), "parent")
g.register_extra("anchor_scl", g.get_scaling_with_3D_filter.detach().clone(), "parent")
g.register_extra("anchor_dc",  g._features_dc.detach().clone(), "parent")
g.register_extra("anchor_f3d", g.filter_3D.clone(), "parent")
g.register_extra("born_win",   torch.full((P,), -1, dtype=torch.int32, device="cuda"), "zero")
# Freeze at window k: g.extras["frozen"] |= sel; overwrite the anchor_* rows of sel with the current values.
```

### 1.3 Masking frozen rows out of densify and prune
This is a wrapper of about 30 lines. It reuses the radegs functions without changing them.
```python
fz = g.extras["frozen"]
g.xyz_gradient_accum[fz] = 0; g.xyz_gradient_accum_abs[fz] = 0       # never selected for clone/split
before = g._xyz.shape[0]
g.densify_and_clone_radegs(grads, thr, grads_abs, Q, extent, budget_headroom=h)
g.densify_and_split_radegs(grads, thr, grads_abs, Q, extent, budget_headroom=h2)  # padded grads: children are 0
fz = g.extras["frozen"]                                                # re-read: rows changed
prune = ((g.get_opacity < 0.05).squeeze() | (g.get_scaling.max(1).values > 0.1*extent)) & ~fz
g.prune_points(prune)
f_old = g.extras["anchor_f3d"]
g.compute_3D_filter(train_cams + path_cams)
g.filter_3D[fz] = f_old[fz]
```
- Compute Q (`gaussian_model.py:2229-2233`) after zeroing, or from the free rows only. Otherwise the share of free rows selected changes.
- Optimizer step: `visible = (radii > 0) & ~fz` (plus rows touched by 3D losses).
- Per step, `assert torch.equal(g._xyz[fz], g.extras["anchor_xyz"][fz])` (and the same for the other params) is cheap.

### 1.4 How `filter_3D` is recomputed
- `compute_3D_filter(cameras)` (`gaussian_model.py:721-777`): per Gaussian, the smallest camera-space z over all cameras where it projects inside 1.15× the frame, divided by the largest focal length, times √0.2.
- Gaussians that no camera sees get the maximum value (`:771`).
- It runs at init (`train.py:208-209`), after each densify (`:734-740`), after prunes (`:791-795`, `:808-811`, `:851-854`), and every `update_mip_filter_every` = 100 after `densify_until` (`:906-915`).
- It accepts any `Camera` list (it uses R, T, FoV, width and height). Path cameras from `render_path_gw.path_cameras` (`render_path_gw.py:39-47`) work.
- Pass train ∪ path ∪ probe cameras. With path cameras only, background Gaussians get the "unseen" maximum and blur.
- `beags/common.load_model` builds the model without `use_mip_filter`, but `load_ply` turns it on when the PLY has `filter_3D` (`gaussian_model.py:1213-1219`). The kitchen PLY has it.

### 1.5 Other state the kitchen PLY brings
- PLY properties: xyz, normals, f_dc, 45 f_rest, opacity, 3 scales, 4 rotations, `filter_3D`, `gaussian_features_0..3`. It has no `base_occupancy`, so no MILo, and no confidence.
- So `use_gaussian_features=True` (`:1252-1263`). `training_setup` adds a `gaussian_features` group (lr 0.025, `arguments:120`; `gaussian_model.py:1080-1082`), and all densifiers carry it.
- These features are the GW normal field. Mesh extraction reads them through `convert_features_to_normals` (`extraction/pivots.py:78,351,499`).
- So moved or new Gaussians need the normal-field regulariser for a usable re-extracted mesh. Alternatively, call `reset_normal_features` (`gaussian_model.py:671`) and run some normal-field alignment at the end.
- `init_culling` makes `_culling` (P × n_views bool, about 227 MB) and `factor_culling`. Both are needed by prune and densify (`gaussian_model.py:1419-1420`, `:1591-1594`). `load_model` already calls it (`beags/common.py:34`).

## 2. Depth and geometry regularisers

| Term | Code | Inputs | Any camera? |
|---|---|---|---|
| Depth-normal consistency (PGSR/GW) | `train.py:466-511`: `depth_to_normal_with_mask(cam, depth)` vs `render_pkg["normal"]`, λ=0.05 (`:1056`); `--mask_depth_normal` is forced with `ours` (log) | the render only; optional image-gradient weight from `gt_image` (`:503-507`) | **Yes**: self-supervised, needs only the camera |
| Mono prior (MoGe-2) | `regularization/regularizer/mono_prior.py:62-145`. Normal: 1−⟨n_render, n_prior⟩. Depth: \|d_med − s·d_prior\| / (s·d_prior) (`:139-144`) | `<dir>/depth/<img>.npy` (fp16 HxW), `normal/<img>.npy`, `stats.json` per-image scale; made by `mono_prior_prepare.py` (artifixer env, GPU) | Lookup is by `cam.image_name` (`:89-97`, `:119`), so only training names. But `MonoPrior(cfg, depth, normal, scale)` (`:63`) accepts any dict, so path or probe cameras can be added by name. Gate "auto" turns it off on kitchen (13.7°, `:9-11,76-82`); force with `--mono_prior_gate on` or build directly |
| Kitchen MoGe priors | `output/recon/mono_prior/mip360_kitchen/moge2/{depth,normal}` exist for all 279 images | median relative error 1.5%; scale median 4.03 COLMAP units per metre, scale CV 0.156 | n/a |
| Depth order (DAv2, ordinal) | `regularization/regularizer/depth_order.py:5-55` builds priors on train images; `:58-126` loss via `regularization/depth/depth_order.py` | DAv2 weights in `submodules/Depth-Anything-V2/checkpoints/` (the dir listing came back empty: unverified that the weights exist); config `configs/depth_order/default.yaml` | Priors are a list indexed by `viewpoint_idx` (`:100`), but `compute_depth_order_loss(depth, prior_depth, ...)` is generic. Off on kitchen |
| Multiview (fast PatchMatch: geometric reprojection + NCC) | `regularization/regularizer/multiview.py:17-161`; `PatchMatchFast` `regularization/multiview_gggs.py:310-456`; config `configs/multiview/fast.yaml` (ncc 0.6, geo 0.02, start 7000) | neighbours from `compute_nearest_cameras(train_cameras)` (`multiview_gggs.py:19-84`) indexed by `viewpoint_idx` (`multiview.py:104-105`); NCC on `cam.gray_image` (`cameras.py:72-78`), i.e. `original_image` | **Yes, for any list of `Camera` objects that carry target images.** Build `compute_nearest_cameras(path_cams)` and set `cam.original_image` = VACE or key frame. This is the multiview-consistency term over the dense arc |
| Normal field (GW) | `regularization/regularizer/normal_field.py` (`viewpoint_idx` is not used for camera lookup) | the render package | Yes |
| Free-space prior (hollow H2) | `hollow/free_space.py:188-237` `FreeSpacePrior`; grid from `march_free_space(cameras, depths, lo, hi, voxel, min_views, margin_voxels)` (`:141-175`) | any cameras plus depth maps | **Yes, and the depths can be the cached ORIGINAL depths.** See section 4 |
| BEA-GS occupancy (H-band) | `beags/occupancy.py:123-175` `occupancy_loss` + `LabeledVoxels` (`:47-120`) | point set + voxel size | Camera-free (3D). See section 4 |
| SDF / depth fusion | `regularization/sdf/depth_fusion.py` (`AdaptiveTSDF` `:230-404`); `integration.py:12-22` (GOF) | depth maps + cameras, or a GaussianModel | Yes. See section 4 |

How train.py calls them each iteration:
- One render at `train.py:393-398` with `require_depth` when any regulariser is on (`:383-390`).
- Then, in order: DN (`:466`), scale loss (`:514`), depth order (`:526-545`), mono (`:548-552`), multiview (`:555-582`), normal field (`:585-616`), MILo (`:618-640`).
- Then `loss.backward()` (`:642`).

## 3. Depth and normals at training cameras and arbitrary far cameras

- `render_ours(cam, g, pipe, bg, require_depth=True)` returns `render`, `median_depth` (1,H,W, camera z), `normal` (3,H,W camera space; flip to face the camera as in `render_path_gw.facing_normal`, `:50-53`), `alpha`, `radii` and `viewspace_points`, all in **one pass** (`ours.py:15-176`).
  - `vis=True` adds a (P,5) per-Gaussian buffer: ΣT, pixel count, footprint, max αT, Σ αT (`ours.py:38-43`). Use it for the key-view anchor (Σ αT over the key frame) and for per-window coverage.
  - `mask=` renders a subset (`:104-109`). `colors_precomp=` gives id or coverage renders.
- Wrapper: `beags_api.render_depth_alpha(cam, g, pipe)` returns depth (0 where α<0.5) and α, with no grad (`gaussian_renderer/beags_api.py:14-20`).
- Arbitrary cameras: `Camera(colmap_id, R=w2c[:3,:3].T, T=w2c[:3,3], FoVx, FoVy, image=…, gt_alpha_mask=None, image_name, uid, data_device="cpu", zfar=1e4)`, as in `render_path_gw.py:39-47`. Any size works; FoV comes from the path JSON.
  - Far or high "probe" cameras need a new sampler: `make_camera_path.py` only has `forward|orbit` (`:51-62`). Something like a radius ×1.2-1.5 and elevation +15..30° look-at around `focus_point` (`:40-48`).
- **Cache of the original geometry.** Do this once, before any update, with no grad:
  ```python
  orig = {}
  for cam in train_cams + probe_cams:
      p = render_ours(cam, g, pipe, bg0, require_depth=True)
      orig[cam.image_name] = (p["median_depth"].half().cpu(), facing(p["normal"]).half().cpu(), p["alpha"].half().cpu())
  ```
  - Size: 244 training views at 1558×1039 in fp16 come to about 3.2 MB depth + 9.7 MB normal + 3.2 MB α each, about 3.9 GB host RAM in total. A half-resolution cache (779×520) is about 1 GB.
  - Probe cameras at 768×512 are about 3 MB each.
  - Alternatively, keep a frozen copy of the original `GaussianModel` on the GPU (about 0.3 GB of parameters, no optimizer) and re-render on demand.
- Banded depth loss sketch:
  - outside the edit: two-sided;
  - inside: one-sided with a growth band `h` along the view ray.
  ```python
  d, d0 = p["median_depth"][0], orig_d.cuda().float()
  v = (d0 > 0) & (p["alpha"][0] > 0.5)
  grow = (d0 - d).clamp_min(0) / d0          # surface came towards the camera
  sink = (d - d0).clamp_min(0) / d0          # surface eroded
  L = (w_out * (grow + sink) + w_in * ((d0 - d - h_rel*d0).clamp_min(0) + sink))[v].mean()
  # + normal term 1 - <n, n0> outside the edit mask
  ```
- Scale for the band: COLMAP units ≈ 4.03 × metres (MoGe stats), so 1 unit ≈ 0.25 m and 2 cm of snow ≈ 0.08 units (approximate, CV 0.156).

## 4. Distance to the ORIGINAL surface for a per-Gaussian band

Options, from most to least ready:

**A. TSDF from the cached original depths.** This is the best fit: signed, metric and cheap.
- `AdaptiveTSDF(points, trunc_margin)`, then `.integrate(img, depth, camera)` per view, then `.return_field_values()["tsdf"]` (`regularization/sdf/depth_fusion.py:230-404`).
- `sdf = clamp_max((d_pix − z_point) / trunc, 1)` (`:366`). Positive means free space in front of the original surface. Samples with sdf < −1 (occluded) are skipped (`:369`).
- Feed it the cached original `median_depth` (or the `evaluate_sdf_values` wrapper, `:478-513`, with a frozen original model).
- Set `trunc_margin` to about the allowed band (for example 0.1 units). Each query is a projection plus `grid_sample`, so one pass over 244 views for about 1M points takes seconds (estimate).
- Use it:
  - per Gaussian centre, or on the ±3σ samples as in `occupancy_loss`;
  - rule: forbid sdf·trunc > d_max (floaters in front) and sdf < −ε (inside the original solid);
  - allow 0 < sdf·trunc ≤ d_max (snow on top).
- Run it every N iterations on the free rows only.

**B. Band of voxels around the original points.**
- `LabeledVoxels.build(points, labels=zeros, size)` (`beags/occupancy.py:57-86`). Then `occupancy_loss(g, labels, voxels, include_background=True)` (`:123-175`) penalises opacity·G mass sampled outside the 27-neighbourhood.
- So the band is about 1-2 voxel edges. `.distance()` gives a coarse ring distance (`:107-120`).
- Points: `labeled_point_cloud(g, train_cams, pipe, labels, label_ids=[0])` back-projects the original median depth of every view (`beags/labels.py:39-53`), as `beags_finetune.py:136-140` does.
- To allow new geometry, rebuild the voxels from original points ∪ frozen (anchored) Gaussian centres after each window.
- Measured speed: kitchen BEA-GS finetune with occ+piv on 200k Gaussians × 20 samples ran 17-22 it/s at full resolution (`logs/gw_mip360_kitchen_62590809.out`, `_65298959.out`).

**C. Free-space grid from the original depths (anti-floater, view-consistent).**
- `march_free_space(cams, depths, lo, hi, voxel, min_views=2, margin_voxels=2)` marks voxels at least 2 views see through, more than `margin` in front of the surface (`hollow/free_space.py:141-175`).
- `FreeSpacePrior.loss` adds `lambda_free · density·[x ∈ free]` (`:218-237`).
- Build it **once** from the original model, train ∪ probe cameras. Do not use `HollowSchedule`, which rebuilds it from the current model every `free_grid_every` (`hollow/schedule.py:114-115`, `:138-139`).
- The default voxel is AABB/256, which is 0.2585 units ≈ 6.4 cm on kitchen (log). Pass `bounds=` around the edit region for a finer grid.
- Here `margin_voxels × voxel` is the allowed growth.

**D. GOF occupancy from the original Gaussians.**
- `integrate_ours(points, cam, g_orig, pipe, 0)` (`gaussian_renderer/ours.py:178-238`).
- With `integration.evaluate_sdf_values`: sdf = 0.5 − min over views of α (`regularization/sdf/integration.py:12-22`).
- Unsigned in practice and no metric distance. It needs the original model kept on the GPU.

**E. Mesh.**
- `output/recon/gw_beags/mip360_kitchen/beags/mesh_ours_2pivots.ply` (2.42M vertices, 4.77M faces) belongs to the BEA-GS-finetuned model (`beags/`, iteration 33000), **not** `train@30000`.
- `output/recon/gw_today/mip360_kitchen/train/mesh_ours_2pivots.ply` is another run.
- `tets.npz` for `MeshField` (`beags/mesh_field.py`) exists only under `gw_beags_v2/mip360_kitchen/mesh/`.
- So a mesh-based distance needs either a new extraction (GPU) or a different model. I would use A + C instead.

## 5. Cost, memory, appearance switches

**Measured** (kitchen GW training, A100, 1558×1039, about 0.9-1.15M Gaussians; `logs/gw_mip360_kitchen_62590809.out`):

| Regime | Speed |
|---|---|
| photometric only (it 3000-7000) | about 50 it/s (about 20 ms/it) |
| + DN + fast multiview (it 7000-20000) | 15-16 it/s (about 65 ms) |
| + normal field + hollow (it 20000-30000) | 7-7.5 it/s (about 135 ms) |
| total | 2400 s for 30k iterations; host RSS 18.5 GB (sacct) |
| BEA-GS finetune (photometric + label render + occ + piv) | 17-22 it/s |
| normal-field densify | about 6 s each |
| hollow prune / carve | about 1-5 s each |

**Estimated** (not run): 768×512 is 0.24× the pixels. Per iteration:
- one path-frame photometric + DN render;
- one train or probe geometry render against the cache (half resolution);
- occupancy-band samples;
- multiview on the arc every 2-4 iterations.

That comes to about 40-70 ms per iteration, i.e. 15-25 it/s. One window of about 1-2k iterations takes 1-2 min. That is the same order as VACE-1.3B's 163 s per window.

GPU memory was not logged. My estimate is 10-20 GB at about 1M Gaussians, which fits easily next to nothing else. It will not share one 64 GB GPU with VACE-14B (42.5 GB) unless VACE is offloaded.

**Appearance switches:**
- `load_model` builds no exposure and no appearance network (`beags/common.py:29-33`). So a custom finetune is raw-render by default; the optimizer is then SparseGaussianAdam (`gaussian_model.py:1084-1087`).
- In train.py the switches are `--appearance none` (`train.py:75-94`, `:1092-1094`), or `--no-exposure_compensation` plus no `--decoupled_appearance`.
- The bilateral grid is only created when `appearance` starts with "bilagrid" (`:167-181`).
- The kitchen grid file is missing anyway (see 0.5).

**Learning-rate schedule:**
- `update_learning_rate(it)` only drives xyz (`gaussian_model.py:1096-1102`).
- beags_finetune feeds the schedule tail (`beags_finetune.py:157`). Near it 30000 that is about 1.6e-6 × 4.95 ≈ 8e-6, too low to grow snow.
- Use a fresh short schedule instead, for example `position_lr_init × 0.1-0.3 → final` over the window.

## 6. Minimal full-finetune loop (GW env, no train.py changes)

```python
scene, g = load_model(dataset, 30000, with_labels=False)        # beags/common.py:29
g.spatial_lr_scale = scene.cameras_extent                       # fixes the xyz lr = 0 problem
opt.position_lr_init, opt.position_lr_max_steps = 1.6e-5, n_iters
g.training_setup(opt); g.epoch_prune = None
# cache: original depth/normal at train and probe cams; TSDF or free grid from it; anchor extras (1.2)
for it in range(n_iters):
    cam = sample(path_cams_window ∪ key_cam (weight up) ∪ replay)    # targets in cam.original_image
    p = render_ours(cam, g, pipe, bg, require_depth=True)
    L = photometric_loss(p["render"], tgt, ignore_mask=...)[0] + λdn*DN(p, cam)
    if it % k == 0: L += mv(p, cam, nearest_in_arc)                  # multiview.py with path cams
    q = render_ours(random(train_cams ∪ probe_cams), g, pipe, bg, require_depth=True)
    L += λd * banded_depth(q, orig[q_cam]) + λn * normal(q, orig)
    L += λocc * occupancy_loss(g, zeros, band_voxels, True) + λfs * free_prior.loss(g)
    L.backward()
    stats on free rows; vis = ((p["radii"] > 0) | (q["radii"] > 0) | touched) & ~g.extras["frozen"]
    g.optimizer.step(vis, vis.shape[0]); g.optimizer.zero_grad(set_to_none=True)
    every 100: masked densify/prune (1.3); restore filter_3D[frozen]; assert anchors are bit-identical
```

## 7. Not verified
- The CUDA `adamUpdate` really skips masked rows. I read the Python side only, plus the comment it relies on.
- The median-depth backward gives useful xyz gradients in the `ours` kernel. I did not read the kernel.
- Whether the DAv2 checkpoints exist.
- GPU peak memory.
- The it/s at 768×512.
- How the densify gradient threshold carries over to 768×512 path frames. Pixel-space gradient scales with resolution, so calibrate it or use the quantile/budget form.
- Whether `labels.pt` auto-loading interferes. It should not, since every densifier passes `parent_idx`.
