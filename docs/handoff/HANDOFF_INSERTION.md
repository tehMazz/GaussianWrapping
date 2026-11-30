# HANDOFF - object insertion into a 3DGS scene (automatic placement + harmonization)

Written 2026-11-29 ~20:00 CET for a fresh chat with no memory of today. Starts now, works until 2026-11-30 06:00 CET.
Repo `R=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap` (branch `beags`), outputs `O=$R/output`.
This file is self-contained: it needs no other chat and no memory. First action (2 minutes): `cd $R`, run
`squeue -u $USER` and `saldo -b | grep P2R`, `mkdir -p docs/insertion`, then start the reading list of section 3.

## 1. Mission

The user wants to insert a 3DGS object we already have into another 3DGS scene. Two problems to solve:
- PLACEMENT: decide where the object goes, ideally with no human interaction (position, scale, orientation,
  contact with the support, no collision).
- HARMONIZATION (the SoTA name for blending): the object's lighting and colours differ from the target scene, so
  it must be adapted, with a contact shadow on the scene, and it must look the same from every view.

User's instruction: read the SoTA, pick the top 3 approaches, try them. No new method is required tonight.

## 2. Deadline and authorization

- Work autonomously until 06:00 CET. Do not stop to wait for answers; raise the open decisions (section 9) once
  and carry on with the stated default.
- Allowed without asking: debug-QoS jobs (`boost_qos_dbg`), smoke test first, on at most 2-3 asset+scene pairs.
- Ask first: any normal-QoS / full run, and any large new model download if disk is tight. Facts (`cindata`,
  `saldo -b`, 2026-11-29 evening): `/leonardo_work/IscrC_EditGS` holds 9.6 of 10 TB (about 0.4 TB free);
  `/leonardo_scratch/fast/IscrC_EditGS`, where the Python envs and the HF hub live, is at 98 % of 1 TB (put nothing
  new there); account `IscrC_P2R-GS` has about 3k hours left of this month's 8695 share (71k left overall; what
  happens past the monthly share is UNVERIFIED). `IscrC_EditGS` is exhausted: never submit on it.
- Debug QoS limits are per user: 30 min wall, **2 running and 4 submitted jobs in total**, a 5th submit is
  rejected. A second chat runs tonight in parallel on the same account (scene inpainting after object removal),
  so these slots are shared: keep at most 1 running + 1 queued when you can, chain with `--dependency=afterany`.
- That parallel chat owns its own files. Use separate output dirs, separate snapshot dirs, and never edit files
  you did not create tonight (see Rules).

## 3. Read first (in this order)

1. `CLAUDE.md`, then `HANDOFF.md` sections 2-4 and 7.2 (house rules, base model, why "label 0 alone" has a dark hole).
2. `GLOSSARY.md`: every short code. Any new code you introduce goes there in the same turn.
3. `HANDOFF_VOXHAMMER.md` (lessons 3 and 6, section 7): object round trips, splice, "harmonisation is not set up".
4. `HANDOFF_INPAINT.md` sections 1, 6, 7b, 7c, 8: the G5 probe (inpainting after removal on kitchen), the launch
   pattern with a frozen snapshot, Qwen gates, plane seeding.
5. `HANDOFF_VSE.md` (VSE = global scene editing with a video model): only the Qwen -> VACE -> fit loop and its
   launch rules; you reuse the tools, not the snow edit.
6. `output/README.md` (output grouping) and `$O/editing/final_edit_pick/judgments.json` + `sheets/<scene>.jpg`
   (key `scenes`: 27 entries with `name`, `flat_support`, `sides_seen`, `labels`, `risks`, `score`).
7. Code to skim before writing anything: `VoxHammer/adaptation/scene_object.py`, `gaussian_wrapping/completion/`
   (`gw_utils.py`, `frame.py`, `union.py`, `register.py`, `colour_transfer.py`), `gaussian_wrapping/completion_gs.py`,
   `gaussian_wrapping/vse_g5_probe.py`, `gaussian_wrapping/beags/composite_metrics.py`.

## 4. What is already known (checked on disk 2026-11-29 unless marked)

Nothing exists for insertion: no placement, harmonization, shadow or relighting code, no script named insert /
harmon / relight, and no relighting / light-estimation / intrinsic model on disk (no IC-Light, DiffusionLight,
FLUX Kontext, DiffusionRenderer; the Marigold on disk is the depth model). Compute nodes have no internet; the
login node has (download there first; `uv` is at `~/.local/bin/uv`, no conda / pip on PATH).

**Assets (objects we already have)**
- Base model for 44 scenes: `$O/recon/gw_beags_final/<scene>/beags`, iteration 33000. Already split per label:
  `.../<scene>/export_beags/{label_0.ply, label_<k>.ply, export_info.json}`, standard 3DGS PLY, SH degree 3,
  3D filter baked in (render with kernel 0). Raw objects have no unseen side and carry grey closure Gaussians.
- Completed objects (unseen side filled), object-only PLY in the source scene's COLMAP frame:
  `$O/completion/complete_voxhammer/<name>/k<k>/splice/object_vh.ply`. Good candidates:
  - LEGO bulldozer: `mip360_kitchen_final/k1` (292,709 Gaussians, 73 MB);
  - orange carton box: `usid_carton/k1` (38,098, 9.4 MB; bottom left open);
  - traffic cone: `usid_cone/k1` (239,903; mostly generated, check renders first);
  - vase with sunflowers: `usid_sunflower/k1` (78,943; lacy flowers); also `mip360_bonsai/k1` (174,802).
  Whether these files have the old pale / grainy merge problem is UNVERIFIED: render each one before using it.
- gen7 (the 7-generator completion comparison) merges are whole-scene models, e.g. the round pig plush:
  `$O/completion/complete_gen7/3dovs_blue_sofa/k2/genia_p3pm/model` (label 2). Get the object alone with
  `python gaussian_wrapping/export_3dgs_ply.py -m <model> --iteration 33000 --split_labels`.
- Object frame of each completed object: `$O/completion/complete/<name>/k<k>/prep/object.json` (`centre`, `R` with
  `R[:,2]` = up, `scale`, `sphere_radius`; `x_world = centre + scale * R @ p`,
  p in the cube [-0.5, 0.5]^3, see `completion/frame.py`).
  The PLYs carry SH degree 3 fields; the generated Gaussians are SH0 only (rest = 0).

**Target scenes**
- "Removal states" (`export_beags/label_0.ply`, 44 scenes) are NOT clean: the hole is not inpainted.
- The only partly filled hole: kitchen, `$O/editing/fv/mip360_kitchen/g5_probe/smoke/fit/state.pt` (clean at 0-52
  deg, residue at 131-133 deg; `slurm/g5_probe.sh` defaults to the base model above). Kitchen table plane already
  fitted: `$O/editing/fv/mip360_kitchen/g5_probe/smoke/seeds.pt` (`plane_n`, `plane_d`).
- Simplest clean target: a free area of an untouched scene with `"flat_support": true` in `judgments.json`.
  Full-360 flat-support scenes scored 4-5: mip360_kitchen, mip360_bonsai, usid_carton, usid_cone, usid_cookie,
  usid_sunflower. Source images of any scene: `source_path` in `<model>/cfg_args` (Mip-NeRF 360:
  `/leonardo_work/IscrC_EditGS/datasets/mip360/<scene>`, images in `images_4`).

**Reusable code**
- Move an object: `scene_object.gs_apply_similarity(g, A, s, t, drop_sh_rest=False)` and class `Similarity`. It
  **raises on non-zero SH rest** unless `drop_sh_rest=True`: SH rotation is not implemented anywhere in the repo.
  Frame helpers and `estimate_up` (gravity from the cameras) are in `completion/frame.py`.
- Merge into a scene: PLY level with `scene_object.{read_gs_ply, write_gs_ply, gs_subset, gs_concat, gs_pad_rest}`;
  model level with `completion_gs.append_generated()` and `completion/gw_utils.py` (`append_rows`, `save_model`).
- Support plane: `vse_g5_probe.fit_plane / plane_ray_depth / plane_seeds`, `scene_object.estimate_table_plane`.
- Free-space / collision test: the veto logic in `completion/union.py` (free space seen in >= 2 views, other
  objects, below floor). Pose search scored on renders: pattern in `completion/register.py`.
- Colour: `completion/colour_transfer.py` (affine / per_channel / moment / palette maps; needs corresponding
  surfaces, so only its fitting and check machinery is reusable) and `beags/composite_metrics.py`
  (`class_lab_transfer` image-space Lab matching, `seam_score`). Do not use `completion_gs.colour_match`.
- Meshes for shadows / physics: `$O/recon/gw_beags_final/<scene>/mesh/label_<k>.ply` (uncoloured; mip360_garden
  failed), `multilabel_mesh_extraction.py` via `slurm/gw_mesh.sh`, nvdiffrast renderers (`render_mesh_views.py`),
  Blender 4.5.3 at `/leonardo_work/IscrC_EditGS/repos/blender/blender-4.5.3-linux-x64` (no shadow script yet).
- Render / video: `beags_render_labels.py` (house render), `render_ply_frames.py --ply ... --trajectory ...
  --kernel_size 0`, `make_camera_path.py` + `render_path_gw.py`, `compose_videos.py`,
  `VoxHammer/adaptation/orbit_video.py --transform <json> --panel "title=<ply>" --out <mp4>`;
  cameras in `$O/editing/final_edit_pick/cams/<scene>.json`.
- Models wired in: Qwen-Image-Edit (`gaussian_wrapping/vace_edit.py qwen --request <json>`, `slurm/qwen_probe.sh`,
  4-7 min per edit), VACE video model (`vace_edit.py pixels`, `slurm/vace_run.sh`; 1.3B and 14B weights in
  `/leonardo_work/IscrC_EditGS/weights/`; 14B needs 42.5 GB GPU, 11 + 16 min measured), MoGe-2 depth + normals
  (`gaussian_wrapping/vse_moge.py`, `artifixer` env). Exact interpreter lines: copy them from `slurm/qwen_probe.sh`
  and `slurm/vse_s3.sh` (the `VPY=` and `MPY=` lines). Also on disk: SAM2, SAM3, TRELLIS, FLUX.1-Fill-dev;
  GroundingDINO weights were not found in the HF caches (UNVERIFIED).
- Relighting-related code nearby, untested: `../3DGIC/relighting.py`
  (env `/leonardo_work/IscrC_EditGS/envs_inpaint/3dgic`).

## 5. Plan (clock times, CET)

**Phase 0 - SoTA reading, 20:00-21:30.** Seed list below (arXiv ids come from a quick search and none was
re-checked: open each before citing; items marked ? are the least sure and may not exist under that name).
Write `docs/insertion/sota_note.md` with one table: method | placement mechanism |
harmonization mechanism | code / weights | feasibility on our stack. Check code and weight availability for each.
- 3DGS insertion: D3DR (2503.06740), MV-CoLight (2505.21483), ComGS (2510.07729), LightHarmony3D (2603.29209),
  GraftRay (2610.37036 ?), DOT3D (2606.22481 ?), TranSplat (2503.22676), LightBridge (2609.02543 ?),
  FreeInsert (2505.01322), ElasticFit (NeurIPS 2026 poster ?), GaussianEditor add (2311.14521), TIP-Editor
  (2401.14828), MVInpainter (2408.08000), InseRF (2401.05335), DiPIR (2408.09702), TRACE (2604.01207 ?).
- Placement blocks: LayoutVLM (2412.02193), Holodeck (2312.09067), Add-it (2411.07232), physics drop of the
  asset's convex hull on the scene mesh (PyBullet / trimesh).
- Harmonization blocks: DiffusionLight (2312.09168), Relightable 3D Gaussians (2311.16043), GS-IR (2311.16473),
  IC-Light, DiffusionRenderer (2501.18590 ?), Neural Gaffer (2406.07520), ZeroComp (2410.08168 ?), SpotLight
  (2411.18665), AnyDoor (2307.09481), Insert Anything (2504.15009), FLUX.1 Kontext (2506.15742), Qwen-Image-Edit.

**Phase 1 - choose the top 3 and the test bed, 21:30-22:00.** Selection criteria, state them in the note:
open code, or implementable in a few hours with models already on disk; no human interaction; works on 3DGS
assets; handles lighting / colour and a contact shadow. Starting ranking from the quick search (revise it):
1. render the naive composite -> Qwen harmonizes it and adds the contact shadow -> constrained fit back;
2. same, but one harmonized key view + the VACE video pass over a trajectory for view consistency, then fit;
3. physically based: light estimate at the insertion point -> relight the asset -> shadow-catcher on the scene mesh;
4. D3DR / DiPIR-style score distillation (code availability unconfirmed, slow);
5. statistical floor: TranSplat-style SH / colour statistics transfer + a blob shadow.
Approaches 1, 2 and 5 need no new model; 3 needs a download. Test bed: 2-3 pairs with a clean target, e.g.
carton box -> free area of the kitchen table; sunflower vase or cone -> mip360_bonsai table or a 360-USID floor;
bulldozer -> a 360-USID floor. COLMAP units differ per scene, so scale must be decided by the placement step.

**Phase 2 - shared baseline, 22:00-23:30.** Naive paste: rigid placement on the fitted support plane + merge, no
harmonization. Every arm is compared to it and starts from its placement. Decide the SH question here (drop to
SH0, bake view-averaged colour, or write the SH rotation). Placement front-end shared by all arms: support plane
from the fitted geometry / mesh; candidate spot from free-space test, or a VLM proposal on rendered views lifted
to 3D by rendered depth; scale; up axis from `object.json` aligned to the plane normal; contact by plane snap or
physics settle; collision check. Smoke one pair first.

**Phase 3 - the 3 arms, 23:30-04:30.** One arm = one own output dir, smoke on one pair before the others. Keep
every intermediate step (composite renders, harmonized images, masks, fit states). If an arm is blocked for
more than about 60 min (missing weights, env), write why and move to the next ranked approach.

**Phase 4 - compare and recap, 04:30-06:00.** By 05:00: per pair, a grid with titled columns (target scene |
naive paste | arm 1 | arm 2 | arm 3) over >= 5 views, plus an orbit video. 05:00-06:00: recap, recommendation,
results page republished, this file updated.

## 6. Rules

- Submit with `sbatch -A IscrC_P2R-GS` always (some script headers still say `IscrC_ESGS`; the flag overrides).
  `--export` splits on commas: export variables in the shell and pass `--export=ALL`.
- Frozen code snapshot for every GPU job, with a fresh tag of your own (none of the 43 existing `snap_*` dirs):
  `S=/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_<tag>; mkdir -p $S; rsync -a --delete gaussian_wrapping slurm $S/
  && ln -sfn $PWD/output $S/output && ln -sfn $PWD/logs $S/logs; cd $S && sbatch ...`.
- Login node: no GPU, processes over 600 s CPU are killed. TMPDIR and caches go in
  `/leonardo_work/IscrC_EditGS/tmp_amazzucc`, not scratch.
- Write new files only (new scripts in `gaussian_wrapping/`, `slurm/`, `docs/insertion/`); do not edit files of
  other sessions (`vse_s3.py`, `vse_g5_probe.py`, `completion_*`, existing slurm scripts): import or copy.
  Two sessions editing the live tree corrupted it once. Nothing is committed: the live tree is the only copy.
- Outputs under `$O/editing/<your method>/<scene>/<arm>`, never inside a model dir, never in the folders of the
  inpainting chat or of older runs. Two jobs loading the same scene at once can crash (each Scene load rewrites
  `points3D.ply`); stagger them or use `beags/vse_io.robust_colmap_io`.
- Images on CPU: `--data_device cpu`, never `cuda`.
- Merge rule: thin inserted Gaussians lose 25-46 % opacity under the scene's 3D filter; with `completion_gs.py`
  always pass `--filter_cap 0.25 --refit_iters 0 --no_colour_match`. Exported PLYs have the filter baked: either
  stay at PLY level (kernel 0) or un-bake as `append_generated` does.
- Training / fitting uses the stock rasterizer: `RASTER_PATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/stock_raster`.
  Rendering, depth and meshing use the installed build. Depth / mesh work needs `--camera_zfar 10000`
  (`gw_utils.minicam` defaults to 100).
- No colour-only fits: geometry stays optimizable but constrained (trust regions, anchors). Do not trust MoGe
  depth on generated pixels; use the fitted plane depth for new content on a support.
- Qwen, not FLUX, for 2D edits; one reference image only with an explicitly stated role; never use a whole
  TRELLIS decode as the asset (about 7.6 dB loss).
- Show results as renders: >= 5 views, every grid column titled, object alone and scene alone included; every
  fit gets the 10-view replay video (pattern: `gaussian_wrapping/vse_video.py`, `FIT_VIEWS=10` with
  `slurm/vse_video.sh`). Judge visually first; metrics only advise, PSNR is not the decision metric.
- One scene per dataset, smoke first. Commit or push only when asked.

## 7. Deliverables (what the user must see at 06:00)

1. `docs/insertion/sota_note.md` with the table and the reasons for the top 3.
2. Baseline + 3 arms on the test pairs under `$O/editing/<method>/...`, with grids and orbit videos.
3. A results page as a claude.ai Artifact, republished at each milestone, ending with a "Final recap" section
   (what was tried, what worked, what failed, pictures). Give the user the link.
4. A recommendation: which placement and which harmonization approach to carry forward, and what it still lacks.
5. This file updated with results, paths, commands that worked, and open problems; new codes in `GLOSSARY.md`.

## 8. Known gaps to fill (nothing exists for these)

SH rotation for degree-3 assets; automatic placement (support detection, collision, scale); harmonization
without corresponding surfaces; light estimate / relighting model; shadows and contact; a clean target scene.

## 9. Open decisions (raise once, keep working with the default)

- Harmonization by a fit that changes only the asset's colour conflicts with the "no colour-only fits" rule.
  Default: asset geometry stays trainable under a tight trust region, plus a thin band of scene Gaussians under it.
- SH: default is to drop the asset to SH0 for tonight (generated parts already are SH0); say so on the page.
- New model downloads for the physically based arm (e.g. DiffusionLight, IC-Light): state size and target dir
  (`/leonardo_work`, not scratch) and ask if it is more than a few tens of GB.
- Target scene: default is the free area of an untouched scene; switch to a clean removed-object scene only if
  the user points to one.
- VACE 14B or any normal-QoS run: ask first.

## 10. Results of the night (2026-11-29, written ~22:10 CET, final grids rendered after)

Results page (private): https://claude.ai/artifact/KYw8AKcenBBrsodUvB4DwW . SoTA note: `docs/insertion/sota_note.md`
(+ `sota_rows.json`, 42 verified works). Codes: `GLOSSARY.md` section 11. Code: `gaussian_wrapping/insertion/`
(new package, nothing else edited). Step files: `slurm/steps/ins_*.sh`, run by `slurm/ins_run.sh` (GW env `$PY`,
qwenedit `$VPY`, artifixer `$MPY`); launch = snapshot + `RUNFILE=slurm/steps/<x>.sh sbatch -A IscrC_P2R-GS --export=ALL
slurm/ins_run.sh`. Outputs: `output/editing/insertion/<target>/<asset>/<arm>`.

### 10.1 Pairs
| pair | asset (source) | target | size | spot |
|---|---|---|---|---|
| A | sunflower vase (`usid_sunflower`) | `mip360_kitchen` table | 0.38 m tall | on the runner beside the bulldozer |
| B | LEGO bulldozer (`mip360_kitchen`) | `usid_carton` plaza | 0.27 m tall | beside the real carton |
| C | sunflower vase | `lerf_teatime` table | 0.38 m | table edge (needs `--margin 0.05`) |
Refused (correctly): carton box (1.0 m long by metric scale) into `mip360_bonsai`: only the floor is free and the
bonsai cameras barely see it.

### 10.2 What works
- **Placement** (`place.py`, CPU, ~10 s): gravity = dominant flat-Gaussian normal (the camera-mean up was 11-29 deg
  off); support planes by 1-point RANSAC on flat Gaussians (the USID meshes have large spurious surfaces 2-4 units
  under the ground: do not use them); free/support grid; collision test of the footprint at 8 yaws; score =
  unoccluded + framed visibility in training cameras x focus prior x clearance; metric scale from MoGe-2 vs GW depth
  (`metric_scale.py`; m/unit kitchen 0.277, plaza 0.963, bonsai 0.157, sunflower 0.436, teatime 0.200). Zero
  collisions on all pairs. VP (`place_vlm.py`): Qwen "add the object" proposals are plausible per view but each view
  picks a different spot; used as a soft prior.
- **QL** (`fit_harmonize.py --colour_model light`): best shadows. Qwen edits each view; we fit ONE 3D light (sun dir +
  k_sun + k_amb, shadows ray-marched through the object's opacity grid) + a smooth SH2 gain over object normals. The
  shadow has the object's shape and is identical in every view (orbit videos). Pair B: elevation 26 deg, az 203.
- **VF** (Qwen key -> VACE 1.3B 81-frame orbit, hole `mixed` -> same light fit): compact, consistent shadow, object
  stays crisp. Needed: occlusion-aware masks, colour-matched key, shadow band 1.4 footprint radii.
- **PB** (`relight_pb.py`): training-free, consistent; relight by probe irradiance ratio is plausible, shadow (AO
  from the probe) is faint. Probes must scale the scene x10 around the probe (rasterizer culls z < 0.2) and fill
  unseen directions.

### 10.3 What failed (and why)
- QF (free per-Gaussian colour fit to per-view Qwen edits): speckles with one view; with the low-dim colour model it
  is clean but its shadow is a shapeless average, because Qwen invents a different light direction in every view.
- Qwen re-tones the whole image (16-19 dB outside the edit region): colour-match the output to the render outside E
  (per-channel affine) before using it; gate on blurred PSNR (22 dB).
- Geometry in the fit: with opacity +-1 / scale x1.25 the object blurred and faded; 10x lower geometry lr fixed it.
  The bulldozer asset has 1234 Gaussians with +inf opacity logits -> NaN in the trust clamp; clip logits to +-15.
- VACE 1.3B with an RGB hole re-renders but draws no shadow; masks that ignore occlusion make it redraw occluders.
- PB-S v1 (light from the scene's own shadow): uniform-albedo assumption fails on patterned ground.
- Different arms estimate different lights (pair B: QL az 203 deg, VF az 16 deg): the generators invent the light; no
  arm is anchored to the scene's real light yet (PB-S v2 is the attempt).

### 10.4 Commands that worked
```bash
python gaussian_wrapping/insertion/place.py --target usid_carton --asset bulldozer \
    --scale_json output/editing/insertion/_scale/scale.json --out <D>/place          # login node, OMP_NUM_THREADS=2
# GPU steps, see slurm/steps/: ins_pb1 (renders_base --aux, PB), ins_qwen1 (Qwen views), ins_q4 (QL/QF/PB+QL fits),
# ins_vace3 (VACE), ins_vf4 (VF fit + final renders), ins_pb4 + ins_final2 (final 7-column renders)
```

### 10.5 Final state (23:00 CET, v6) and recommendation
Final grids (8 titled columns: target | naive | PB | QF | QL | QL-P | PB+QL | VF, 6 views, crops + full frames) and
orbit videos: `output/editing/insertion/<target>/<asset>/renders_final6/{grid_crop.jpg, grid.jpg, orbit.mp4,
orbit_5col.mp4}` (VF on all 3 pairs). Fit replay videos: `<arm>/fit*/fit_replay.mp4`. Final arm folders (v6): PB `pb8`, QF `qf/fit6`, QL
`ql/fit5`, QL-P `qlp/fit2`, PB+QL `pbql/fit5`, VF `vf/fit5` (VACE frames `vf/vace3`), PB-S `pbs2`. Late fixes: PB
scales the whole SH radiance uniformly (`recolour`), faint object rows get the median ratio, band shadows fade over the
outer 30 % of the band radius.
- Placement: carry forward `place.py` + VP as a soft prior. Lacks: a VLM judge of the final pick, physics settle for
  non-flat bottoms / soft supports, shadows on non-planar receivers.
- Harmonization: carry forward the 3D light model fitted to generator edits (`fit_harmonize.py --colour_model
  light`), with the light DIRECTION anchored to scene evidence (QL-P / PB-S) and the edits only setting strengths and
  object tone. QL alone invents hard sun on diffusely lit scenes (plaza). VF targets keep the object crispest.
- Convergence: QL refitted on 6 OTHER Qwen-edited views of pair B (`ql/fit_orbit6`): el 59 / az 172 vs el 17-26 /
  az 203-205 on the training views; VF el 59 / az 16. Edit-derived light is loosely constrained.
- PB limitation: under a broad bright window (teatime) the probe shadow dims a wide disk and the lit side in front of
  the object reads as a light patch.
- Light study: probe directionality 0.13-0.17 on all three scenes (nearly uniform light), PB-S finds no measurable
  real shadow on the plaza and a weak one in the kitchen, so soft contact shadows are the physically safer default.

### 10.6 Open problems / next steps (ranked)
1. Light estimation that the generator cannot override: HDR-ish probe from the capture (sky is unseen), or PB-S
   with a better albedo model (segment the receiver material first).
2. PB AO is too wide for tall objects (teatime: undarkened light patch inside a darkened disk): restrict AO to near
   contact or weight by distance.
3. (done) VF on pair C; convergence test above. Next: fit QL on training + orbit edits jointly (12 views).
4. Placement: render the VP spot with its own views (the current crops follow the geometric spot); add a VLM judge.
5. SH: assets are SH0 tonight; write the SH rotation for degree-3 assets.

### 10.7 Second half of the night (2026-11-30 01:20-, "keep going alone")
- **SH rotation** (`common.sh_rotate_rest`, `apply_similarity_sh`): exact per-band rotation from the repo's SH basis.
  GPU test (`objects.py sh_test`, `output/editing/insertion/_sh_test/`): moved object vs original 82-103 dB; SH0 29-37
  dB. `place.py` keeps SH by default now (`--keep_sh 0` = night-1 behaviour); `resh.py` rebuilt the 3 placements into
  `place_sh/` (pose bit-identical). All arms re-run on them = **v7**: `pb_sh`, `qf/fit_sh`, `ql/fit_sh`, `qlp/fit_sh`,
  `pbql/fit_sh`, `vf/fit_sh`, renders `renders_final7/` (+ `judge.json`, `orbit_5col.mp4`). Lights unchanged vs v6.
- **VLM judge** (`vlm_judge.py`): Qwen2.5-VL-7B = the text encoder inside Qwen-Image-Edit-2511 (has vision tower +
  lm_head; load `text_encoder/` + `processor/` with transformers, qwenedit env). Realism 0-9 from digit-token
  probabilities. v7 means: plaza PB 4.76 > PB+QL 4.57 > QL-P 4.54 > VF 4.49 > QL 4.41 > naive 4.17 > QF 3.81;
  teatime PB 5.76 top, naive 5.43 last; kitchen flat (5.69-5.92, naive = QL). Advisory: small margins, blind to
  multi-view consistency.
- **Placement check**: `place.py --rank k` = k-th best distinct spot (>= 2 footprint radii apart). `--mode place` of
  the judge rates each spot's own naive renders ("natural place"). Kitchen: geometric best r0 is also the VLM's best;
  plaza: VLM prefers r1 slightly (3.34 vs 3.01). Folders `<pair>/spots/r*/`, sheet `spots/spots_sheet.jpg`.
- **Joint QL** on 12 Qwen edits (pair B): el 60 / az 171 = the orbit set's answer (close views dominate the loss).
  Edit-derived light does not settle with more views.
- **End-to-end pipeline** (no tuning): `slurm/steps/ins_pipe1.sh` (scale if missing, place, renders, PB, Qwen) +
  `ins_pipe2.sh` (QL, QL-P, PB+QL, final renders, judge); env TARGET, ASSET, SURFACE [, PLACE_ARGS]:
  `export TARGET=usid_cone ASSET=carton SURFACE="paved sidewalk"; RUNFILE=slurm/steps/ins_pipe1.sh sbatch ...`
  First run: pair D = carton -> `usid_cone` street.
  Result (02:23): scale 0.62 m/unit measured on the fly, 2 distinct spots, zero collisions, box next to the real cone;
  judge PB+QL 4.68 > QL-P 4.63 > QL 4.57 > PB 4.54 > naive 4.40. `output/editing/insertion/usid_cone/carton/`.

### 10.8 State at hand-back (02:30) and what to decide next
Queue empty. Page version 6. Decision for the user: which light policy to carry forward when the scene is diffusely lit
(QL-P soft contact shadow, physically safer) versus Qwen's crisp cast shadows (QL / PB+QL, preferred by the VLM judge
on 2 of 4 pairs, but invented). Untried and would need approval: VACE 14B for VF; DOT3D (~24 GB download) as a
purpose-built per-view harmonizer instead of Qwen.
