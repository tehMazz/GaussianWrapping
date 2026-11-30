# Handoff: VoxHammer for object editing (BEA-GS_GWrap)

State on 2026-11-25. Read `CLAUDE.md` and `HANDOFF.md` first; this file covers only VoxHammer.
Nothing here is committed. VoxHammer is a staged submodule (`VoxHammer/`); our code is untracked in
`VoxHammer/adaptation/` (its `README.md` has every detail, this file is the entry point).

**Where this stands:** VoxHammer works for **local shape edits of a labelled object inside a real scene**
(Mip-NeRF 360 kitchen, LEGO bulldozer, bucket -> plow blade). Every step runs on Leonardo, offline, in
debug-QoS jobs of 6-15 min. It has only been tried on one scene and one object.

## 1. Decisions (taken with the user, 2026-11-25)
| decision | why |
|---|---|
| **VoxHammer is the object-editing method** | Edits happen in 3D (TRELLIS latent), so the edit is multi-view consistent by construction. With our splice, everything outside the edit box stays bit-exact. |
| **Omni-3DEdit is dropped** | It edits 2D views in chunks of 10. Chunks disagree with each other (same view, different colours, ~14 dB), and global edits never propagate. Results stay in `output/editing/omni3dedit/kitchen/` as a record. |
| Scene-level (global) editing is still open | EditSplat (CVPR 2025) is being tested for it (`EditSplat/`, job `ES_edit_object`); DGE is the backup. |
| **Stay on TRELLIS v1 + VoxHammer (150 renders + DINO)** | Object editing is a showcase only. The mesh already gives the geometry; renders only carry appearance and cost ~1 min. Surveyed mesh-native alternatives (TRELLIS.2 texturing, VS3D, EditFlow3D [no code], VecSet-Edit, LATTICE [no public weights]); not worth the switch. |
| Qwen-Image-Edit for the 2D edit, not FLUX | See section 5. FLUX.1-Fill-dev works and is cached, but on kitchen it drew edits larger than the box and VoxHammer then built the wrong shape. |

## 2. What VoxHammer does, and what we added
VoxHammer (arXiv 2508.19247, training-free) edits one object in TRELLIS's 3D latent space:
1. the object is encoded into TRELLIS latents (a 64^3 sparse voxel structure + per-voxel features);
2. both TRELLIS flow stages are **inverted** to noise, caching latents and attention keys/values;
3. it denoises again conditioned on **one edited 2D view**, but inside a **3D mask** only: outside the mask
   the cached latents and keys/values are copied back at every step, so that region is preserved;
4. the result is decoded as Gaussians (SH degree 0) and a mesh.

What we built around it (`VoxHammer/adaptation/`):
- **Adapter** (`scene_object.py prep`): maps our label-k object from the COLMAP frame into TRELLIS's unit
  cube (up = table normal, fixed front), and renders the 150 feature views from **our label-k Gaussians**
  instead of upstream's Blender render. Our extracted meshes have no colours, so Blender would see a grey
  object.
- **Splice** (`scene_object.py splice`): keeps our original Gaussians outside the edit box and takes
  TRELLIS's Gaussians inside it, mapped back to COLMAP. Same for the mesh. This matters because TRELLIS
  re-encoding loses detail (section 4).
- **Renders and metrics** (`scene_object.py metrics` / `edit_metrics`): >= 6 GW eval views with label 0
  and label 1 each shown alone, background / rest-of-object preservation, CLIP similarity to the prompt.
- **Mask bug fix** in upstream `voxhammer/edit_pipeline.py:543` (`torch.isin` matched values, not voxel
  rows, so the editable region grew towards a box). Patch + test in `adaptation/patches`, `adaptation/tests`.
  For a faithful baseline row of the paper's behaviour: `git -C VoxHammer apply -R adaptation/patches/isin_rowmatch.patch`.

## 3. Environment (all checked on Leonardo)
- Env: `/leonardo_work/IscrC_EditGS/envs_inpaint/voxhammer` (py3.10, torch 2.4.0+cu121, xformers, spconv,
  a kaolin shim because every kaolin wheel needs a newer glibc than RHEL8). Exports and module loads:
  `source VoxHammer/adaptation/runtime_env.sh`. Rebuild from scratch: `VoxHammer/adaptation/env.sh`.
- Weights: `/leonardo_work/IscrC_EditGS/weights/TRELLIS-{image,text}-large` (local `pipeline.json` edited
  as upstream asks); DINOv2, CLIP, u2net, alexnet in `/leonardo_work/IscrC_EditGS/.cache_inpaint`;
  FLUX.1-Fill-dev in `.cache_inpaint/huggingface`; Qwen-Image-Edit-2511 in the scratch HF hub, run with the
  env `/leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit`. Everything loads with `HF_HUB_OFFLINE=1`.
- SLURM: account **`IscrC_P2R-GS`**, `boost_qos_dbg` (30 min). The debug QoS allows **4 queued jobs per
  user across all your sessions**; extra `sbatch` calls are rejected (`QOSMaxSubmitJobPerUserLimit`).
- `sbatch --export` splits on commas: write `STEPS=splice+render`, not `STEPS=splice,render`.
- Peak use: round trip 15 GB GPU / 6 min; full edit 19 GB GPU, ~88 GB host RAM, 12-15 min. Jobs ask 160G.

## 4. Results on kitchen (bulldozer = label 1)
| run | rest of object | background | edited region | CLIP direction | verdict |
|---|---|---|---|---|---|
| round trip, no edit | decoded 20.2 dB vs GT (ours 27.8) | - | - | - | shape right (mesh F@1% 0.91, bbox IoU 0.99), fine detail lost |
| identity run (full VoxHammer, unedited view) | same as round trip | - | - | - | inversion adds no extra loss |
| **plow, Qwen 2D edit** | **120 dB (bit-exact)** | **120 dB** | 15.1 dB vs orig | **+0.121** | **good**: solid flat blade in all 6 views |
| plow, FLUX 2D edit | 120 dB | 113 dB | 13.8 dB | -0.055 | wrong shape: rembg dropped the light-grey blade, VoxHammer never saw it (lesson 1) |
| plow, FLUX, outside-box geometry kept | 27.4 dB | 120 dB | 13.5 dB | -0.019 | wrong shape: a second cab |
| claw, FLUX | 120 dB | 120 dB | 14.6 dB | -0.003 | barely changed |

Figures: `output/editing/voxhammer/kitchen/roundtrip/roundtrip_grid.jpg`,
`output/editing/voxhammer/kitchen/edit_plow_qwen/{edit2d_sheet.jpg,edit_grid.jpg,canonical_compare.jpg}`,
failure case `output/editing/voxhammer/kitchen/edit_plow_newout/edit_grid.jpg`.
Visual recap of all three methods (private page): https://claude.ai/artifact/NXcKn2wUTqMLP3meSM3kQo

## 5. Lessons (read before your first edit)
1. **Make the 2D edit fit the 3D box, and check that rembg keeps it; the `fit2d` gate checks both**
   (`adaptation/fit2d.py`, step `fit2d` of `kitchen_edit.sbatch`, writes `fit2d.json` and `fit2d.png` in the
   run dir; checks in `adaptation/README.md`). What the kitchen runs show:
   - **FLUX plow: VoxHammer never saw the blade.** VoxHammer cuts the edited view out with rembg (u2net) before
     conditioning (`edit_pipeline.py preprocess_image`). Re-running that exact code on CPU: rembg drops the
     light-grey FLUX blade (95% of it, `seg_kept` 0.05), so VoxHammer was conditioned on a bulldozer with no
     bucket. The blade itself fits inside the box. This explains the failure better than any fit measure.
   - FLUX also changes about 4% of the object pixels outside the box (`obj_chg_out`; not a pixel shift: the
     best +-2 px shift gives the same value). Qwen pastes back inside the mask only (0).
   - Qwen plow (the best result) is cut off by the box on three sides (its raw output continues past the box).
     The roof plate is cut at both side walls and did not appear in 3D (the beacon did). The red bucket is
     cut off too and ignored "same shape". So a cut-off part sometimes works (plow) and sometimes is lost
     (roof plate): the gate warns, and `FIT2D_ARGS=--strict` makes it fail.
   - Gate verdicts: FLUX plow fail (`obj_chg_out`, `seg_kept`), FLUX claw fail (`obj_chg_out`), Qwen plow warn,
     roof warn, red bucket fail (`shape_iou` 0.67, keep_shape). With `--strict` all three Qwen edits fail.
     Thresholds were set on these runs (7 runs, 5 distinct 2D edits); still look at `fit2d.png`.
   - For a new edit: ask for a part clearly smaller than the box (margin template, preset `plow_margin`), avoid
     white or light-grey parts on the white background, and try `EDIT2D_SEEDS=0+1` when the gate warns.
2. **Keep the default splice (box only).** `splice_info.json -> edited_new_outside_box` counts Gaussians
   VoxHammer added outside the box (FLUX plow 83k, FLUX claw 21k, Qwen plow 14k, red bucket 22k, roof 99k).
   Taking them (`NEWOUT=1`) damaged the rest of the object. The number does not track whether the 2D edit
   fits: the roof edit fits and has the largest count, and its spliced beacon looks right.
3. **Re-encoding loss is large** (about 7.6 dB on the object). Never use TRELLIS's whole decoded object;
   always splice.
4. **25% of the 150 feature views look from below the horizon**, where a real capture has no data. Not yet
   a problem on kitchen; if the round trip is poor on another object, drop those views first.
5. The extracted mesh has small floating components (605 on kitchen). `--min_component_faces` filters them;
   off by default.
6. The dark smear in every "label 0 alone" render is the un-inpainted removal hole, not VoxHammer.

## 6. How to run
From `VoxHammer/` (the repo root of the submodule):
```bash
# kitchen, as tested
sbatch adaptation/kitchen_roundtrip.sbatch                                          # prep + round trip + metrics + splice test
sbatch --export=ALL,STEPS=identity adaptation/kitchen_roundtrip.sbatch              # optional: full pipeline, no edit
sbatch --export=ALL,EDIT=plow,INPAINTER=qwen adaptation/kitchen_edit.sbatch         # -> output/editing/voxhammer/kitchen/edit_plow_qwen
sbatch --export=ALL,EDIT=plow,INPAINTER=qwen,STEPS=splice+render adaptation/kitchen_edit.sbatch   # redo the tail only
```
Edit steps: `mask` (box -> mask.glb + 2D mask at the conditioning view), `edit2d` (Qwen or FLUX), `fit2d`
(gate, lesson 1), `voxhammer`, `splice`, `render`. Presets (box, prompt, CLIP texts, 2D-mask mode, optional
`keep_shape` and `qwen_template`) live in `adaptation/edits/kitchen.json`.

fit2d gate (CPU, about 10 s; the job stops with exit 3 before VoxHammer when it fails; the voxhammer step also
refuses a run with no `fit2d.json` unless `FIT2D_FORCE=1`):
```bash
python adaptation/fit2d.py --images ../output/editing/voxhammer/kitchen/edit_plow_qwen/images   # check any run by hand
sbatch --export=ALL,EDIT=plow,INPAINTER=qwen,FIT2D_FORCE=1 adaptation/kitchen_edit.sbatch       # run VoxHammer anyway (recorded as forced)
sbatch --export=ALL,EDIT=plow,INPAINTER=qwen,FIT2D_ARGS=--strict adaptation/kitchen_edit.sbatch  # cut-off parts fail too
sbatch --export=ALL,EDIT=plow,INPAINTER=qwen,EDIT2D_SEEDS=0+1 adaptation/kitchen_edit.sbatch     # Qwen seed retry
sbatch --export=ALL,EDIT=plow_margin,INPAINTER=qwen adaptation/kitchen_edit.sbatch             # Qwen asked for a margin
```
Seed retry keeps the first seed that passes with no warning, else the best one (`fit2d_select.json`,
`images/edit2d_src.txt`). One Qwen edit takes 4-7 min, so more than 2 seeds will not fit the 30-min debug job:
split it, `STEPS=mask+edit2d+fit2d` first, then `STEPS=voxhammer+splice+render` with `--dependency=afterok`.
After `splice` the log prints the fit2d verdict next to `edited_new_outside_box`; both go into `metrics.json`.

### Another scene or object
Inputs, all in the same COLMAP frame as the trained GW/BEA-GS model:
- `MESH` = the object's label mesh (`output/<run>/<scene>/mesh/label_<k>.ply`);
- `GS1` = the object's Gaussians, `GS0` = everything else (`export_beags/label_<k>.ply`, `label_0.ply`,
  from `export_3dgs_ply.py --split_labels`; the 3D filter is baked, render with kernel 0);
- `CAMS` = `opencv_cameras.json` (`{"frames": [{"file_path", "fx", "fy", "cx", "cy", "w", "h", "w2c"}]}`).
  Every Mip-NeRF 360 scene has one in `/leonardo_work/IscrC_EditGS/datasets/mip360/<scene>/`. Other datasets
  do not: write one from COLMAP `sparse/0` at the training resolution;
- `BOX` = the edit region as JSON in the COLMAP frame: `{"frame": "colmap", "corners": 8x3}` or
  `{"frame": "colmap", "lo": 3, "hi": 3}` or center/axes/half_extents (see `BOX_HELP` in `scene_object.py`).
  Example: `adaptation/boxes/kitchen_bucket.json`.

```bash
cd VoxHammer
O=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/output
E="MESH=$O/gw_beags/mip360_garden/mesh/label_1.ply,GS1=$O/gw_beags/mip360_garden/export_beags/label_1.ply"
E="$E,GS0=$O/gw_beags/mip360_garden/export_beags/label_0.ply,CAMS=/leonardo_work/IscrC_EditGS/datasets/mip360/garden/opencv_cameras.json"
RT=$O/voxhammer/garden/roundtrip
J=$(sbatch --parsable --export=ALL,$E,OUT=$RT adaptation/kitchen_roundtrip.sbatch)
# add a preset to a new adaptation/edits/<scene>.json (copy edits/kitchen.json; box, prompt, clip_text, source_text)
sbatch --dependency=afterok:$J --export=ALL,$E,RT=$RT,EDITS_JSON=$PWD/adaptation/edits/garden.json,EDIT=<name>,INPAINTER=qwen,OUT=$O/voxhammer/garden/edit_<name> adaptation/kitchen_edit.sbatch
```
Prep options differ per object: `PREP_ARGS="--up cameras"` when the object does not sit on a flat
support (the default fits a plane to the background), `--front_hint x,y,z` (COLMAP) to fix the object's
front, `--min_component_faces N` to drop mesh floaters. Pass them as `PREP_ARGS=...` in `--export`
(no commas inside).
The `MESH/GS1/GS0/CAMS/BOX/PREP_ARGS` overrides were added on 2026-11-25 and are syntax-checked only:
no job has used them yet. The kitchen defaults are unchanged.

**Check after prep, before spending an edit:** `prep_preview.jpg` (object upright, inside the cube),
`roundtrip_grid.jpg` and `metrics.json` (round trip close to kitchen's numbers), then after `mask`:
`mask/mask2d_overlay.png` (the box covers the part to edit and nothing else).

## 7. Open items
- One scene, one object, one good edit so far. Next useful tests: another object (garden, room, counter),
  an edit that adds a part, an appearance-only edit in the box.
- The spliced mesh (`splice/mesh_edited.ply`) is written but not yet checked against the GS
  (mesh-vs-GS agreement), and not re-extracted with our multi-label mesher.
- Seams at the box border (original and TRELLIS Gaussians side by side) are not measured yet.
- Lighting: TRELLIS Gaussians are SH0 and studio-lit; on kitchen the plow blade looks flatter than the
  captured parts. Harmonisation (e.g. DOT3D) is not set up.
