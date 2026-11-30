# Handoff: start 3D object editing on the final base model (state 2026-11-27 11:00)

Read in this order: `CLAUDE.md`, `HANDOFF_VOXHAMMER.md` (how VoxHammer works here + lessons),
`HANDOFF_FINAL_BASE_EDITING.md` (the 15 scenes, labels, inputs). This file adds only **what is ready now and
what to do next**. Nothing from these sessions is committed (commit only when asked).

## 1. Status of the 15 editing scenes
All 15 BEA-GS 33k models (`output/recon/gw_beags_final/<s>/beags`, iteration 33000) and their split Gaussians
(`export_beags/label_<k>.ply`) exist. Mesh jobs: `logs/mesh_final_ids.txt` (scene -> job id).

| scene | k | mesh `mesh/label_<k>.ply` | mesh / Gaussian extent (x, y, z) |
|---|---|---|---|
| mip360_kitchen | 1 | ok | 1.21 1.16 1.19 |
| mip360_bonsai | 1 | ok | 1.28 1.40 1.28 |
| **mip360_garden** | 1 | **FAILED** (see section 2) | - |
| usid_carton | 1 | ok | 1.03 1.12 1.13 |
| usid_cone | 1 | ok | 1.30 1.03 1.16 |
| usid_cookie | 1 | ok | 1.07 1.15 1.17 |
| usid_sunflower | 1 | ok | 1.11 1.18 1.13 |
| usid_skateboard | 1 | ok | 1.16 1.29 1.22 |
| lerf_figurines | 1 | ok | 1.12 1.22 1.27 |
| lerf_teatime | 1 | ok | 1.17 1.37 1.32 |
| 3dovs_bench | 3 | ok | 1.21 1.29 1.69 |
| 3dovs_blue_sofa | 2 | ok | 1.24 1.24 1.47 |
| 3dovs_covered_desk | 4 | ok | 1.32 1.15 1.31 |
| 3dovs_table | 3 | ok (322k faces for 10k Gaussians: check it is only the mug) | 1.09 1.14 1.48 |
| 3dovs_bed | 3 | ok | 1.15 1.09 1.48 |

Extent ratio = mesh p1-p99 extent / label-k Gaussian p5-p95 extent. 1.0-1.7 is normal (kitchen, the reference,
is 1.2). A ratio far below 1 means a fragment: that was the SPIn-NeRF zfar bug (section 4).

## 2. mip360_garden mesh: open bug, not fixed
`logs/mesh_mip360_garden_65318670.out`: `RuntimeError: number of categories cannot exceed 2^24` in
`gaussian_wrapping/utils/primal_adaptive_meshing_utils.py:373`
(`torch.multinomial(face_probs, ...)` in `sample_mesh_proportional_to_camera`). Garden's pivot mesh
(`beags/mesh_ours_2pivots.ply`, 2.4M Gaussians) has more than 16.7M faces after the crop, and torch.multinomial
accepts at most 2^24 categories.
Suggested fix (small, untested): when `face_probs.numel() > 2**24`, sample by inverse CDF instead:
`cdf = torch.cumsum(face_probs.double(), 0); idx = torch.searchsorted(cdf, torch.rand(n, dtype=torch.float64, device=cdf.device) * cdf[-1])`
(clamp to numel-1). Then rerun only the mesh step (the pivot mesh exists and is reused):
`sbatch -A IscrC_P2R-GS -J mesh_mip360_garden slurm/gw_mesh.sh output/recon/gw_beags_final/mip360_garden/beags 33000 --remove 1`.
Garden scored 3/5 for editing, so it can also wait.

## 3. Next steps (in order; ask the user before each GPU batch beyond one scene)
1. Look at `output/recon/gw_beags_final/<s>/compare_labels_30000_33000.jpg` and `renders_labels_33000/label_<k>` for
   the scene you start with (handoff FINAL_BASE section 5).
2. Pick the first new scene. Suggested: `usid_carton` (k=1, full 360, score 4, edit "open the top flaps") or
   `3dovs_covered_desk` (k=4 Pooh, forward arc, "small hat"). Kitchen is the reference; its plow edit works.
3. VoxHammer round trip (`HANDOFF_VOXHAMMER.md` section 6, "Another scene or object"), with
   `MESH=$O/gw_beags_final/<s>/mesh/label_<k>.ply`, `GS1=.../export_beags/label_<k>.ply`,
   `GS0=.../export_beags/label_0.ply` (**for k != 1 merge the other labels into GS0**, or the edited scene loses
   them), `CAMS` = mip360 dataset json or `output/editing/final_edit_pick/cams/<s>.json`. Check `prep_preview.jpg`
   (object upright and inside the cube) and the round-trip metrics before any edit.
4. Write a box (`adaptation/boxes/<s>_<edit>.json`, COLMAP frame) and an edits preset
   (`adaptation/edits/<s>.json`, copy `edits/kitchen.json`), run `kitchen_edit.sbatch` with
   `INPAINTER=qwen`. **The 2D edit must fit the 3D box, and rembg must keep it** (the user marked this rule as
   important; the `fit2d` gate checks it). Keep edited parts saturated in colour, not light grey.
5. Show renders (>= 6 views, label 0 alone and label k alone), with a title on every grid column.

## 4. Things learned in the previous session that apply here
- **Far scenes:** `camera_zfar` defaults to 100 in every cfg_args. The multi-label mesher dropped faces beyond it,
  so the SPIn-NeRF 7 mesh was a fragment and the SPIn-NeRF 9 mesh was empty. `slurm/gw_mesh.sh` now passes
  `--camera_zfar ${ZFAR:-10000}`. The 15 scenes above were meshed with it.
- **If a VoxHammer prep looks zoomed into a corner:** the mesh is a fragment. VoxHammer frames its cube on the
  mesh bbox. Workaround: `gaussian_wrapping/completion/known_mesh.py` builds a mesh from the observed voxels, then
  run with `MESH=<that ply>`.
- **Rasterizer:** the full-bracket build is installed (median depth fixed on far scenes). The final models were
  trained on the stock build (`RASTER_PATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/stock_raster`). Render and
  mesh with the installed default (no `RASTER_PATH`); colour renders are identical.
- **COLMAP -> cameras json:** `gaussian_wrapping/colmap_to_opencv_json.py -s <scene> --images <dir> --out <json>`
  (GW's resolution rule; it reproduces kitchen's file exactly). The 15 scenes already have theirs.
- SLURM: always `-A IscrC_P2R-GS`. The debug QoS allows 4 queued jobs per user. `sbatch --export` splits on
  commas: use `+` inside values (`STEPS=splice+render`).
- Login node: 600 s CPU per process. Run pytest one file at a time with
  `PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw` (pytest is not in the GW env) and
  OMP/OPENBLAS/MKL threads = 1.

## 5. On hold (user's decision): object completion on SPIn-NeRF
Completion arms (TRELLIS views-only, TRELLIS + 3D, TRELLIS + 3D (VoxHammer), Pixal3D, LSRM, and the new
**Union (ours + TRELLIS)**, `gaussian_wrapping/completion/union.py`, `STAGES=union` in `slurm/gw_complete.sh`) wait
until the user's SPIn-NeRF base reruns are done. When resuming: re-prep on the new models (the depth fix makes the
empty-space grid right), then rerun the arms. Open item: fit the fill's scale on all axes. Visual recap (private):
https://claude.ai/artifact/6C9WPMPe3ByUqMhMCER3gD

## 6. Files changed in the previous session (uncommitted)
`slurm/gw_mesh.sh` (zfar), `gaussian_wrapping/scene/mesh.py` (empty-raster crash), `gaussian_wrapping/colmap_to_opencv_json.py`,
`gaussian_wrapping/completion/{known_mesh.py,union.py,frame.py}`, `gaussian_wrapping/completion_gs.py` (`--select`),
`gaussian_wrapping/completion_compare.py`, `slurm/gw_complete.sh` (union stage),
`gaussian_wrapping/tests/test_completion_union.py` (7 pass), `GLOSSARY.md` (Union). One older test,
`test_completion.py::test_trellis_grid_mapping_follows_the_yaw`, fails with `KeyError: 'outside'` (its test grid
lacks the `outside` grid; not caused by these changes).
