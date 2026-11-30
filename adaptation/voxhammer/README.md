# VoxHammer (official code) on Leonardo

The [VoxHammer](https://github.com/Nelipot-Lee/VoxHammer) repo (arXiv 2508.19247, commit `f33cd96`,
"Add text-condition pipeline"). It edits 3D assets without training, in TRELLIS's native 3D latent space:

1. Blender renders the input GLB (150 views) and the views are voxelised.
2. DINOv2 features of the views are lifted to the voxels and encoded to a TRELLIS SLat.
3. A mask GLB marks the editable voxels.
4. Both TRELLIS stages (sparse structure, SLat) are inverted under the source condition.
5. They are re-sampled under the target condition (a 2D-edited view, or a text prompt). The K/V
   features and latents of the preserved region are replaced by the cached inversion ones.

Runs on one A100 64GB. Upstream code is untouched except for one bug fix in `voxhammer/edit_pipeline.py`
(below).

## Run

```bash
cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer
sbatch adaptation/smoke.sbatch                              # image condition, assets/example -> ../output/voxhammer/example/smoke_image/
sbatch --export=ALL,TARGET=text adaptation/smoke.sbatch     # text: "A boy." -> "A dog."  -> ../output/voxhammer/example/smoke_text/
sbatch --export=ALL,TARGET=qwen adaptation/smoke.sbatch     # 2D edit with Qwen (FLUX stand-in) -> ../output/voxhammer/example/smoke_qwen/
```

The job runs on the debug QoS (30 min) under account `IscrC_P2R-GS`, with 1 GPU, 8 CPUs and 480G.

- `CYCLES_DEVICE=cuda|optix|upstream` picks the Blender device. The default is `cuda`.
- `TARGET=text` copies `example/render` once it is complete, so Blender is skipped.

Outputs in `../output/voxhammer/example/smoke_<target>/` (BEA-GS_GWrap output/<method>/<scene>/<mode>):

| file | what |
|---|---|
| `output.glb` | upstream result (textured mesh) |
| `output_gaussians.ply` | the decoded TRELLIS Gaussians (ours) |
| `preview_gs.png` | 6 views of those Gaussians (ours) |
| `render/` | upstream intermediates: 150 views + `transforms.json`, `mesh.ply`, `voxels.ply`, `features.npz`, `mesh_delete.ply`, `voxels_delete.ply` |
| `stats.json` | wall time and torch peak GPU memory per step |
| `gpu_mem.csv` | `nvidia-smi` every 1 s |
| `time_v.txt` | `/usr/bin/time -v` (peak host RSS) |

Job logs go to `output/logs/`.

A run with your own asset:

```bash
source adaptation/runtime_env.sh
python adaptation/run_edit.py --input_model my.glb --mask_glb my_mask.glb --image_dir my_images --output_dir output/my
```

`my_images` must hold `2d_render.png`, `2d_mask.png` and `2d_edit.png`. To make them, use
`utils/render_rgb_and_mask.py`, then `adaptation/inpaint_qwen.py`.

## What is ours

**`run_edit.py`** runs upstream `inference.run_complete_pipeline`, the code path the README's
`python inference.py ...` takes. All changes are monkeypatches; no upstream file is edited for them.

- **Weights.** They load from `/leonardo_work/IscrC_EditGS/weights/TRELLIS-{image,text}-large`.
  `inference.py` hard-codes the hub ids `microsoft/TRELLIS-*-large`. `Pipeline.from_pretrained` accepts a
  directory that holds `pipeline.json`.
- **DINOv2 offline.** `torch.hub.load("facebookresearch/dinov2", ...)` loads with `source="local"` from
  `$TORCH_HOME/hub/facebookresearch_dinov2_main`. Two places call it: TRELLIS's image cond model and
  `extract_features`. Without the patch, torch.hub first opens `https://github.com/facebookresearch/dinov2/tree/main/`
  to resolve the default branch.
  - With a refused connection it falls back to the cache.
  - On a node that drops packets, `urlopen` has no timeout and can hang.
  - The weights are read from `$TORCH_HOME/hub/checkpoints/` without any network call.
- **Sparse attention.** `SPARSE_ATTN_BACKEND` is set to `xformers` (see Environment).
- **Gaussian export.** The decoded Gaussians are captured on their way into `postprocessing_utils.to_glb`
  and saved as `output_gaussians.ply` (`Gaussian.save_ply` default transform: `(x, -z, y)` of the TRELLIS frame, i.e. Y points *down*; `output.glb` is the proper glTF Y-up `(x, z, -y)`). They are also
  rendered to `preview_gs.png`. Upstream only writes the GLB.
- **Cycles device.** Upstream sets `cycles.device="GPU"` and calls `get_devices()` before it sets
  `compute_device_type="CUDA"`, and it never enables a device. That runs in a bare try/except, so Cycles
  may quietly render the 150 views on the CPU. `--cycles_device cuda` (the default) enables the CUDA
  devices after upstream's settings; the render parameters are unchanged.
  - The bpy 4.0.0 wheel ships no `sm_80` cubin (it has sm_30–75, 86 and 89, plus `compute_75.ptx`).
  - So on an A100 the driver JIT-compiles the PTX on the first run. `CUDA_CACHE_PATH` keeps the result
    for later jobs.
  - `--cycles_device upstream` keeps upstream's settings.
- **`--is_text`.** In run_edit.py it is a real switch. Upstream uses `type=bool`, so `--is_text False` also
  means text mode. With upstream `inference.py`, pass the flag only for text mode.
- **Timing.** Per-step wall time and torch peak memory are written to `stats.json`.

**`inpaint_qwen.py`** replaces `utils/inpaint.py`. `black-forest-labs/FLUX.1-Fill-dev` is gated (HTTP 403
for our token). It runs with the existing Qwen env `/leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit` and
Qwen-Image-Edit-2511 from `/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub`, offline.
`utils/inpaint.py` is untouched, so anyone with FLUX access can still use it.

- **Same contract.** It takes `--image_path` (2d_render), `--mask_path` (2d_mask), `--prompt` and
  `--output_dir`. It writes `2d_edit.png` and copies the inputs there as `2d_render.png` and `2d_mask.png`.
- **The mask.** Qwen is an instruction editor, not a masked inpainter. It sees the render with the dilated
  mask filled flat grey (`--mask_hint gray`). It also gets an instruction:
  "Fill the flat grey area with {prompt}, matching the style, lighting, materials and viewpoint of the
  rest of the image. Keep everything outside the grey area exactly unchanged."
- **Settings.** 40 steps, true CFG 4, seed 0, model CPU offload, the same as Omni3DEdit's `reference.py`.
- **Compositing.** The output is resized to the input size. It is pasted over the white-background render
  inside the mask, dilated 8 px with a 4 px feather. FLUX's output was always 1024², whatever the input
  size.
- **Extra outputs.** `raw_2d_edit.png` (the raw Qwen output) and `qwen_input.png` (what Qwen saw).
- The example's shipped `2d_edit.png` was made with FLUX. The image smoke uses it as is.

**`tests/test_isin_fix.py`** is a CPU test of the bug fix. It runs the statements read from
`edit_pipeline.py` itself.

**`kaolin_shim/`** stands in for kaolin (see Environment).

**Scripts.** `smoke.sbatch` runs the smoke test. `runtime_env.sh` sets up a job: caches, offline flags,
attention backends and modules. `env.sh` rebuilds the env and weights from scratch. `third_party/` holds
the git deps, cloned so a compute node can rebuild them offline.

## Kitchen adapter (BEA-GS label 1 -> VoxHammer, round trip)

`scene_object.py` exports the kitchen bulldozer (label 1 of `output/gw_beags/mip360_kitchen`) into VoxHammer's
frame and data layout, and maps TRELLIS outputs back into the COLMAP scene. `kitchen_roundtrip.sbatch` runs the
no-edit round trip. Everything is ours; no upstream file changes.

```bash
cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer
sbatch adaptation/kitchen_roundtrip.sbatch                          # STEPS=prep,roundtrip,metrics,splice
sbatch --export=ALL,STEPS=identity adaptation/kitchen_roundtrip.sbatch   # later: full VoxHammer, identity edit
python adaptation/tests/test_scene_object.py                         # CPU tests (login node, ~75 s)
```

Outputs go to `../output/voxhammer/kitchen/roundtrip/`.

**Frames.** C is the COLMAP world of the GW model. N is VoxHammer/TRELLIS's frame (Blender world, Z up, object in
[-0.5, 0.5]^3). `transform.json` stores `p_N = s R p_C + o` (both 4x4 matrices, plus how they were estimated).

- **Up (`R[2]`).** The table normal: a RANSAC plane through the opaque label-0 Gaussians around the object's base.
  On kitchen it is `[0.0037, -0.7845, -0.6201]`, 4.7 deg from the mean camera up (`--up cameras` uses the
  camera mean instead).
- **Yaw.** The main horizontal principal axis (area-weighted PCA of the mesh faces) is mapped to Y. Its sign is
  deterministic: front = the long-tail end (sign of the skewness), and front maps to -Y_N, which is glTF's
  front (+Z_gltf). On kitchen the front is the bucket (yellow, low end). `--front_hint x,y,z` and
  `--flip_front` override the sign.
- **Scale and centre.** `bpy_render.normalize_scene`'s rule on the rotated mesh: s = 1/max bbox extent, bbox
  centred. Kitchen: s = 0.5324, normalized bbox `[-0.228, -0.5, -0.301]` to `[0.228, 0.5, 0.301]`, table at
  z_N = -0.251.
  - `model.glb` is already normalized, so upstream re-normalization is the identity (scale 1.0, offset 0,
    recorded in `transform.json`).

**`prep`.** It writes `render/` exactly as `bpy_render.render_object` would:
- 150 Hammersley views. The offset is seeded with `--cam_seed`; upstream leaves it unseeded.
- r = 2, FoV 40 deg, 512 px.
- The same `transforms.json` schema and `NNN.png` names.
- `mesh.ply` in N, and `voxels.ply` from the same open3d ops as `extract_feature.voxelize_mesh` (14,891
  voxels on kitchen).

The 150 RGBA images are renders of **our label-1 Gaussians**, not of Blender meshes:
- The renderer is the env's mip-splatting rasterizer with kernel 0 and SH 3. It renders in C with the cameras
  mapped from N, so view-dependent colour stays correct.
- Alpha comes from a second pass with white colours. Colour is stored straight (un-premultiplied), as Blender's
  `film_transparent` writes it.
- Upstream's 288 s Blender step is skipped (`run_3d_rendering` returns early).

`prep` also writes these files:
- `model.glb`: the normalized mesh in glTF Y-up, with vertex colours from the nearest Gaussian.
- `images/2d_render.png`: RGBA at upstream's conditioning camera (r 1.8, elevation 15 deg, 35 mm / 32 mm,
  1024 px). The default azimuth is -45, the front three-quarter view.
- `images/2d_edit.png`: a copy of the render (identity edit).
- `images/2d_mask.png`: empty; the `mask` step fills it.
- `prep_preview.jpg`.

With `--no_render` it runs only the CPU part, about 60 s on the login node.

**`roundtrip`.** Upstream `extract_features` runs on our `render/`. Then TRELLIS-image-large:
- SS encoder -> decoder. The occupancy IoU, precision and recall go to `roundtrip_stats.json`, the voxels to
  `ss_rec_voxels_N.ply`.
- SLat encoder -> `decode_slat(['gaussian', 'mesh'])` on the source coords.

It writes `decoded_gs_N.ply` (raw TRELLIS frame, our Inria writer, SH0, 3D filter baked) and
`decoded_gs_colmap.ply` (mapped with T^-1: `xyz`, `log_scale - log s`, `q_{R^T} (x) q`). It also writes
`decoded_mesh_{N,colmap}.ply`.

**`metrics`** writes `metrics.json`, `roundtrip_grid.jpg` and `canonical_grid.jpg`:
- **(a) The 150 canonical views.** Our label 1 (kernel 0) against the decoded GS (kernel 0.1, TRELLIS's
  intended value; kernel 0 is also reported). Metrics: PSNR, SSIM and LPIPS in `max(alpha) > 0.05`, LPIPS on
  the full image, and alpha IoU at 0.5.
- **(b) 6 GW test views (llffhold 8).** label_0 + original label_1 against label_0 + decoded label_1, all at
  kernel 0 on a white background.
  - PSNR, SSIM and LPIPS on the full image and in the 15 px-dilated object mask, plus both composites against
    the GT photo.
  - Grid columns: GT | orig composite | decoded composite | label 0 alone | label 1 orig alone | label 1
    decoded alone.
- **(c) Mesh against `mesh/label_1.ply`, in C.** Chamfer-L1 = 0.5 (accuracy + completeness), with 200k
  area-weighted samples per mesh. F-score at 0.5 / 1 / 2 % of the object's longest side (1/s in C). The
  sampling floor is a Chamfer of 0.2 % of that length (same mesh vs itself).
- **(d) Bboxes** (min/max and p1/p99) of the original and decoded data, in C, with their IoUs.

LPIPS is v0.1 alex, rebuilt offline from `$TORCH_HOME/hub/checkpoints/{alexnet-owt-7be5be79,alex}.pth`. The
`lpips` package is not in the env.

`--decoded X --decoded_format voxhammer --decoded_mesh Y.glb --decoded_mesh_format glb --tag T` scores a
`run_edit.py` output instead.

**`splice`.** Inputs: an edited TRELLIS GS (`--gs_format N`, `voxhammer` for `output_gaussians.ply`, or
`colmap`) and a box (`--box`, JSON in C or N: 8 corners, centre/axes/half-extents, or lo/hi).
- Original label-1 Gaussians outside the box are kept; the TRELLIS Gaussians inside it are taken.
- Label-0 Gaussians inside the box are dropped (the old teeth/smear residue); `--keep_label0_in_box` keeps
  them.
- Outputs: `splice/label_1_edited.ply` (C, SH padded to 3), `scene_edited.ply` (label 0 first),
  `scene_edited_labels.npy` and `splice_info.json`.
- `boxes/kitchen_bucket.json` is the front bucket. It holds 29,035 label-1 Gaussians and 1,058 label-0 ones.

**`mask`.** Box -> outputs:
- `mask.glb`: the closed convex hull in N, written in glTF Y-up. Blender imports it straight into N, and
  upstream applies no normalization to the mask.
- `voxels_delete_preview.ply`: the exact vectorized `util_voxel_filtering` volume rule (27 samples, ratio
  >= 0.1).
- `2d_mask.png`: the box silhouette at the conditioning camera, with no occlusion test.
- `mask_preview.png`.

`--tiny` makes a box of about 3 voxels at the object's top, for identity runs. `--write_voxels_delete` puts the
voxels straight into `render/` (only useful if `run_voxel_masking` is bypassed). On kitchen the bucket box
covers 2,127 of the 14,891 source voxels.

**`STEPS=identity`.** It runs `run_edit.py` (the full upstream pipeline) on our `render/` with the tiny mask and
`2d_edit = 2d_render`, compares upstream's `voxels_delete.ply` with ours, and scores the output as
`metrics_identity.json`. Upstream overwrites `render/features.npz`, `mesh_delete.ply` and `voxels_delete.ply`.

**Checked on CPU** (`tests/test_scene_object.py`, 17 tests; the 4 edit tests are listed under Kitchen edit):
- T and T^-1 on points and Gaussians: covariance `s^2 A Sigma A^T`, back and forth.
- The `output_gaussians.ply` inverse.
- The Inria PLY layout and round trip, and SH padding.
- `sphere_hammersley_sequence` against upstream's own function (read with ast; that module imports bpy).
- **All 150 cameras of the real Blender `example/smoke_image/render/transforms.json`, regenerated to 3e-7**
  once its random offset is recovered.
- glTF axes, the `normalize_scene` no-op, and the volume rule against upstream's loop and SPEC formula.
- Table-plane / PCA on synthetic data.

A CPU dry run with a fake rasterizer exercised `prep` and `metrics` end to end. Not yet run on a GPU: the
rasterizer calls, `roundtrip` and the real metrics.

**Caveats:**
- The mip-splatting rasterizer is not GW's: compare composites with each other, not with GW renders.
- TRELLIS Gaussians are meant for kernel 0.1, but the composite uses 0 (GW's). Look for thin or aliased splats.
- Features are averaged over all 150 views with no visibility test, and about 25 % of the views look up from
  below, at the unobserved underside.
- Mesh floaters (605 components) are kept, as upstream would keep them; `--min_component_faces N` drops them.

## Kitchen edit (local shape edit of the bucket)

`kitchen_edit.sbatch` runs a real VoxHammer edit of the bulldozer's front bucket on top of a finished round trip
(it reads `roundtrip/{render,transform.json,model.glb,images}`, never writes there). The 150 views are not
re-rendered.

```bash
cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer
sbatch adaptation/kitchen_edit.sbatch                                   # EDIT=plow, FLUX, all steps (~15 min)
sbatch --export=ALL,EDIT=claw adaptation/kitchen_edit.sbatch
sbatch --export=ALL,EDIT=plow,INPAINTER=qwen adaptation/kitchen_edit.sbatch   # -> edit_plow_qwen/
sbatch --export=ALL,EDIT=plow,STEPS=splice+render adaptation/kitchen_edit.sbatch   # '+': sbatch splits --export at commas
sbatch --export=ALL,EDIT=plow,INPAINTER=qwen,EDIT2D_SEEDS=0+1 adaptation/kitchen_edit.sbatch   # Qwen seed retry (fit2d gate)
```

**Presets** (`edits/kitchen.json`, `EDIT=<name>`): box (`boxes/kitchen_bucket.json` for both), FLUX prompt
(`plow`: "a wide flat snow plow blade", `claw`: "a large mechanical claw grabber"), CLIP texts, 2D-mask mode and
dilation, `take_new_outside`, seed. `python adaptation/scene_object.py preset --edit claw` prints them.

**Output** `../output/voxhammer/kitchen/edit_<EDIT>/` (FLUX) or `edit_<EDIT>_qwen/` (`INPAINTER=qwen`):
- `render/`: the edit's own render dir. The 150 PNGs are symlinks to the round trip. `transforms.json`, `mesh.ply`
  and `voxels.ply` are copies. VoxHammer writes `features.npz`, `mesh_delete.ply` and `voxels_delete.ply` here.
- `mask` step: `mask/mask.glb` (N), `mask/voxels_delete_preview.ply`, `images/2d_mask.png` and
  `mask/mask2d_overlay.png`. The 2D mask is the box silhouette (`--mask2d box`, 8 px dilation). `voxels` (the
  silhouettes of the source voxels in the box) hugs the bucket and leaves FLUX no room for a new shape. On
  kitchen: 2,127 of 14,891 source voxels in the box, mask = 7.9 % of the 1024² image, 37 % of the object pixels.
- `edit2d` step: `INPAINTER=flux` runs upstream `utils/inpaint.py` unchanged, as its own process (~36 GB, freed
  on exit). `qwen` runs `inpaint_qwen.py` in the qwenedit env. Output: `edit2d_<inpainter>/`,
  `images/2d_edit.png`, `edit2d_sheet.jpg` (2d_render | 2d_mask | 2d_edit, full and cropped).
- `fit2d` step: the gate below -> `fit2d.json`, `fit2d.png`. On fail the job stops before VoxHammer (exit 3).
- `voxhammer` step: `run_edit.py --render_dir render/` (Blender skipped, as in the identity run) -> `edit/`
  (`output.glb`, `output_gaussians.ply`, `output_mesh_N.ply` (raw decoded mesh), `preview_gs.png`, `stats.json`).
  It refuses to run if `2d_edit.png` is byte-identical to `2d_render.png`.
- `splice` step -> `splice/`: original label-1 Gaussians outside the box + edited Gaussians inside it (C).
  - Label-0 Gaussians in the box are dropped.
  - `mesh_edited.ply`: our `mesh/label_1.ply` faces whose centroid is outside the box + raw edited-mesh faces
    whose centroid is inside it. `mesh_edited_full_colmap.ply`: the whole edited mesh, mapped to C.
  - VoxHammer's editable set is "source voxels not preserved", so it can add voxels anywhere outside the
    preserved ones, not only in the box. `splice_info.json` counts the edited Gaussians outside the box in
    voxels at least 2 away from any source voxel (`edited_new_outside_box`). `take_new_outside: true` (or
    `--take_new_outside`) splices them in as well.
- `render` step (`scene_object.py edit_metrics`):
  - `edit_grid.jpg`: the 6 GW test views of `metrics.json` as rows. Columns: GT | orig composite | edited
    composite | label 0 alone | label 1 orig alone | label 1 edited alone.
  - `edit_regions.jpg`: the metric regions.
  - `canonical_edited_150.jpg`: all 150 canonical views of the edited object.
  - `canonical_compare.jpg`: original vs edited, every 15th view.
  - `metrics.json`. Edited vs original composite: PSNR / LPIPS / SSIM outside the dilated (15 px) union of
    the old and new bulldozer masks; inside the original bulldozer but outside the projected edit box (dilated
    15 px; preservation); and in the edit region. It also has the same preservation PSNR over the 150 canonical
    views; CLIP ViT-L/14 similarities (upper-hemisphere canonical views, original and edited) to the prompt, to
    the object text and to "a yellow LEGO bulldozer", plus CLIP directional similarity; and the splice / mask /
    VoxHammer stats and per-step timings (`steps.tsv`: wall, peak GPU from nvidia-smi, peak RSS).
  - LPIPS outside the region is not exactly 0 for identical pixels there: the LPIPS map has a receptive field.
- **Budget:** mask 20 s + FLUX 3.7 min + VoxHammer ~8 min (identity run: 484 s, 19 GB GPU, 88 GB RSS) + splice
  15 s + render ~2 min, about 15 min, so it fits one 30-min debug job. If it runs over, split it:
  `STEPS=mask+edit2d+fit2d` then `STEPS=voxhammer+splice+render`.
- **Checked on the login node:** the `mask` step on real data; `splice` on real data (`identity/output_gaussians.ply`
  plus `output.glb`, and the round-trip PLYs with `--take_new_outside`; the identity edit gives 0 new Gaussians
  outside the box). `sheet2d` was checked with a fake 2D edit. `edit_metrics` had an end-to-end CPU dry run with
  a z-buffer point-splat rasterizer and real CPU LPIPS / CLIP. On the identity splice: outside the bulldozer
  120 dB (identical), bulldozer outside the box 104 dB, only the edit region changes. 4 new CPU tests.

**fit2d gate** (`fit2d.py`, numpy + scipy + rembg, about 10 s on CPU). VoxHammer is conditioned on the whole
edited view, cut out with rembg (u2net), but edits only inside the box. So the new part must fit inside the box
and rembg must keep it. `fit2d.py` compares `2d_edit.png` with `2d_render.png` and `2d_mask.png` (a 1024 FLUX
output is resized to the render size). The box is the mask eroded back by `mask2d_dilate_px` (8). "New part" =
edit foreground (rembg OR the not-near-white colour rule) where the render was empty background. Pixel values
are for 1024 px images. Checks:
- `obj_chg_out`: share of object pixels more than 16 px outside the mask that the inpainter changed, at the best
  shift within +-2 px. Fail above 0.01. FLUX redraws the whole image (0.04 on kitchen); Qwen pastes back (0).
- `seg_kept`: share of the edited content inside the box that rembg keeps. Fail below 0.7. The FLUX plow blade
  is light grey on white and rembg drops it (0.05): VoxHammer was conditioned on a bulldozer with no bucket.
- `out_px`: new-part pixels more than 32 px outside the box (only an un-pasted edit can have them). Fail above 200.
- `cut_len`: length in px of the mask border where the new part runs into it over empty background (borders
  where the part attaches to the object do not count). Warning above 24; fail with `--strict`.
- `over_px`: new-part pixels more than 4 px past the box, in the edit or in Qwen's raw output (raw: only pieces
  that touch the box). Warning above 150; fail with `--strict`.
- `shape_iou`: silhouette IoU inside the mask; with `--keep_shape` (preset `"keep_shape": true`) fail below 0.9.

Exit code 0 on pass or warn, 3 on fail. `FIT2D_FORCE=1` runs VoxHammer anyway and records `"forced": true`;
`FIT2D_ARGS="--strict"` passes extra flags. The voxhammer step refuses a run with no `fit2d.json` (or a failed
one) unless `FIT2D_FORCE=1`; the mask step deletes an old `fit2d.json`. `fit2d.png`: render | edit | Qwen raw,
blue = mask, green = box, red = cut by the border, orange = past the box, purple = far outside, cyan = dropped
by rembg, magenta = object changed outside the box. On kitchen: FLUX plow fails (`obj_chg_out`, `seg_kept`),
FLUX claw fails (`obj_chg_out`); Qwen plow warns (cut 349 px, 26761 px past the box), roof warns (plate cut at
both side walls: 75 px, 727 px past the box), red bucket fails (`shape_iou` 0.67 with keep_shape). With
`--strict` all three Qwen edits fail. `--fg colour` skips rembg (and `seg_kept`); it cannot see white or
light-grey parts. A recolour to white on a white background looks like a removal to both rules.

Qwen seed retry: `EDIT2D_SEEDS=0+1` (Qwen only) writes one edit per seed to `edit2d_qwen_s<seed>/` and stops
at the first that passes with no warning, else takes the best (`fit2d_select.json`, `images/edit2d_src.txt`).
One Qwen edit is 4-7 min (424 s in the last runs), so more than 2 seeds needs a split job (`STEPS=mask+edit2d+fit2d`, then
`STEPS=voxhammer+splice+render`). After `splice` the log prints the fit2d verdict next to
`edited_new_outside_box`; both are added to `metrics.json`.

Asking Qwen for a margin: a preset may set `"qwen_template"` (passed to `inpaint_qwen.py --template`; env
`QWEN_TEMPLATE` overrides it). Existing presets keep the default template. Recommended, used by the
`plow_margin` preset (not run yet):
> Fill the flat grey area with {prompt}, matching the style, lighting, materials and viewpoint of the rest of
> the image. Make the new part clearly smaller than the grey area: keep all of it well inside the grey area,
> with a margin of plain white background between the part and every edge of the grey area, and paint the
> rest of the grey area as plain white background. Keep everything outside the grey area exactly unchanged.

## Bug fix (the only upstream edit)

`voxhammer/edit_pipeline.py:543` (`run_edit`), upstream issues
[#8](https://github.com/Nelipot-Lee/VoxHammer/issues/8) and #15:

```python
coords_preserve = coords_src[~torch.isin(coords_src, coords_delete).all(dim=1)]
```

`torch.isin` checks each value separately against the set of all values in `coords_delete`, so it does
not match rows. A source voxel counts as deleted when its x, y and z each appear in *some* deleted voxel.
The preserved set shrinks and the editable region inflates. Replacement (original kept as a comment;
diff in `patches/isin_rowmatch.patch`):

```python
_vox_key = lambda c: (c[:, 0].long() * 64 + c[:, 1].long()) * 64 + c[:, 2].long()  # coords in [0, 64)
coords_preserve = coords_src[~torch.isin(_vox_key(coords_src), _vox_key(coords_delete))]
```

This is the same row match as #8's broadcast `(a[:,None]==b[None]).all(2).any(1)`, without its N×M
memory. On the toy example from #15 the old line keeps 2 of 5 voxels and the fix keeps 5 of 5. On 3959
random voxels with 350 deleted, the old line keeps **0** and the fix keeps 3658, matching brute force.
Run the test:

```bash
python adaptation/tests/test_isin_fix.py
```

To reproduce upstream behaviour exactly:

```bash
git apply -R adaptation/patches/isin_rowmatch.patch
```

## Environment

The env is `/leonardo_work/IscrC_EditGS/envs_inpaint/voxhammer` (uv, Python 3.10), built by `env.sh`.

- `/leonardo_work/IscrC_EditGS/envs/` belongs to another user and is not writable.
- `/leonardo_scratch` is full.

Differences from `requirements.txt` (which is inconsistent: cu118 torch, but a kaolin wheel for
torch 2.8/cu129):

- **torch.** torch 2.4.0 / torchvision 0.19.0 / xformers 0.0.27.post2 from the **cu121** index, not cu118.
  The CUDA modules are 12.x; the extensions are built with `cuda/12.6` + `gcc/12.2.0`, sm_80 only.
- **No flash-attn.**
  - `edit_pipeline.py` sets `ATTN_BACKEND=sdpa` at import. Its own dense attention forwards call
    `F.scaled_dot_product_attention` directly.
  - `trellis.modules.sparse` (SLat encoder and decoders) only accepts `xformers` or `flash_attn`. It reads
    `SPARSE_ATTN_BACKEND`, falls back to `ATTN_BACKEND`, and with `sdpa` it stays on its default
    `flash_attn` and fails to import.
  - So `SPARSE_ATTN_BACKEND=xformers` is required. `run_edit.py` and `runtime_env.sh` set it.
  - Verified: `[SPARSE] Backend: spconv, Attention: xformers`.
- **spconv.** `spconv-cu120` 2.3.6, not `spconv-cu118`.
- **kaolin: a shim.** Every NVIDIA kaolin wheel for torch 2.4/cu121 (0.16.0, 0.17.0, 0.18.0) links
  `kaolin/_C.so` against `GLIBC_2.29`, and RHEL8 has glibc 2.28. With 0.18.0 installed:
  `ImportError: /lib64/libm.so.6: version 'GLIBC_2.29' not found`.
  - TRELLIS imports only `kaolin.utils.testing.check_tensor` (`flexicubes.py`).
  - `kaolin_shim/` installs a `kaolin` package with that one function, copied verbatim (Apache-2.0).
    Its version is `0.0.1+voxhammer-shim`.
- **bpy.** `bpy==4.0.0` from download.blender.org works on RHEL8 (glibc 2.28): `import bpy` gives
  4.0.0. Its WHEEL tag says `cp39`, so `uv pip check` reports "built for a different platform"; this is
  harmless.
  - The bundled `mathutils` is used. Standalone `mathutils` from PyPI is dropped: its sdist fails to
    build with no Eigen headers.
- **Other changes.**
  - `opencv-python-headless` replaces `opencv-python`.
  - `numpy<2` (1.26.4).
  - `transformers==4.46.3`, pinned so it works with torch 2.4.
  - Dropped: `gradio`, `jupyter-client`, `ipykernel`, PyPI `nvdiffrast` (unused, or replaced by the git
    build).
- **Git deps.** They are cloned in `third_party/` and installed from there:

  | dep | commit | build |
  |---|---|---|
  | bpy-renderer | `3ebb94d` | |
  | nvdiffrast | `253ac4f` (v0.4.0) | built on the login node, 311 s CPU |
  | utils3d | `9a4eb15` (the pin) | |
  | mip-splatting `submodules/diff-gaussian-rasterization` | `dda02ab` | built on the login node, 127 s CPU |

  Both CUDA builds use `--no-build-isolation`, and neither hit the login node's 600 s CPU limit.

**Runtime notes.** The README asks for ≥ 40 GB of GPU memory. Host RAM can pass 50 GB during inversion,
because every K/V tensor of every step is cached on the CPU. `smoke.sbatch` requests 480G, the most a
boost node can give one job (514000M minus MemSpecLimit 20000M).

`extract_features` wraps its whole body in a bare `except: print("Error happened during processing.")`.
A real error there only shows up later, as `FileNotFoundError: ... features.npz`.

## Weights and caches (all on /leonardo_work)

- **`/leonardo_work/IscrC_EditGS/weights/TRELLIS-image-large`** (`hf download --local-dir`). README
  Step 1 is applied to its `pipeline.json`: `sparse_structure_encoder` and `slat_encoder` are added.
  The original is kept as `pipeline.json.orig`.
- **`/leonardo_work/IscrC_EditGS/weights/TRELLIS-text-large`.** Its `pipeline.json` gets the 6 entries
  from Step 1, as absolute paths into TRELLIS-image-large/ckpts. The original
  (`JeffreyXiang/TRELLIS-image-large/...` hub paths) is kept as `pipeline.json.orig`.
- **`openai/clip-vit-large-patch14`** (the text pipeline's `text_cond_model`) is in
  `/leonardo_work/IscrC_EditGS/.cache_inpaint/huggingface/hub`.
- **DINOv2 `dinov2_vitl14_reg`.**
  - `TORCH_HOME=/leonardo_work/IscrC_EditGS/.cache_inpaint/torch`
  - The repo is in `hub/facebookresearch_dinov2_main`.
  - The weights are `hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth`.
- **rembg `u2net.onnx`** is in `U2NET_HOME=/leonardo_work/IscrC_EditGS/.cache_inpaint/u2net`.
- **Offline check.** DINOv2 (through the patch), rembg and CLIP all load on the login node with
  `HF_HUB_OFFLINE=1` and every proxy variable set to `http://127.0.0.1:9`, so connections are refused.
