# Handoff: 15 scenes of the final base model for 3D object editing (VoxHammer)

From the base-model session, 2026-11-26 22:50. Read `HANDOFF_VOXHAMMER.md` first. This file only says
**which scenes and labels to use, where their inputs are, and what is still missing.**
Picked scenes, judgments and camera files: `output/editing/final_edit_pick/`.

## 1. The base model (`gw_beags_final`, GLOSSARY)
- Same recipe on all 44 removal scenes: GW 30k (bilateral grid, hollowing), then BEA-GS finetune to 33k with B10.
  `slurm/launch_final.sh`. The MoGe normal prior is on for 9 forward-facing scenes (SPIn-NeRF, LLFF), **none of
  the 15 below**.
- Trained on the **stock rasterizer** (`RASTER_PATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/stock_raster`).
  Training on the installed full-bracket build costs about 3.4 dB at 30k. **Do not delete that folder while the
  jobs run.** For rendering and meshing, use the installed default (no `RASTER_PATH`). Colour renders are
  identical; median depth is only filled where stock left holes.
- **State at 22:50: all 44 jobs are RUNNING (submitted about 22:00), about 1-1.5 h each.** Nothing is finished yet.
- **Use the 33k BEA-GS model:** `output/recon/gw_beags_final/<scene>/beags` at iteration 33000. Its labels are in
  `point_cloud/iteration_33000/labels.pt`.

## 2. The 15 scenes
These 27 scenes were judged: all mip360, 360-USID, 3DOVS and LERF. SPIn-NeRF and LLFF were excluded because they
are forward-facing and the object's back is never seen. Each scene got a contact sheet (photo + every labelled
object tinted, `output/editing/final_edit_pick/sheets/<scene>.jpg`) and was scored 1-5 for editing (single solid object,
flat support, wide camera arc, not cut off or occluded, clean mask, not thin or lacy, not light grey). Full
judgments, every label's object and the risks are in `output/editing/final_edit_pick/judgments.json`.

**Multi-object scenes:** 3DOVS has 4-5 labelled objects per scene and LERF 6-10. Any label k can be edited, not
only 1. The finetune's object-alpha term (B10) was applied to label 1 only, so other labels have slightly softer
borders. Check `renders_labels_33000/label_<k>` before choosing.

| # | scene | label k | object | views around it | score | first edit idea (from the judge) |
|---|---|---|---|---|---|---|
| 1 | `mip360_kitchen` | 1 | LEGO bulldozer | full 360 | 5 | reference: plow edit already works |
| 2 | `mip360_bonsai` | 1 | bonsai in pot | full 360 | 4 | blue glazed pot (foliage is lacy; edit the pot) |
| 3 | `usid_carton` | 1 | orange carton box | full 360 | 4 | open the top flaps of the box |
| 4 | `usid_cone` | 1 | traffic cone | full 360 | 4 | white reflective band around the middle |
| 5 | `usid_cookie` | 1 | cookie bag | ~360 | 4 | change the printed label on the bag |
| 6 | `usid_sunflower` | 1 | vase with flowers | ~360 | 4 | striped ceramic vase (flowers are lacy) |
| 7 | `3dovs_bench` | 3 | lying cat toy | ~90° forward | 4 | party hat on the cat's head |
| 8 | `3dovs_blue_sofa` | 2 | round pig plush | ~90-120° | 4 | bunny ears instead of the small ears |
| 9 | `3dovs_covered_desk` | 4 | Winnie-the-Pooh plush | ~60-90° | 4 | small hat on Pooh's head |
| 10 | `mip360_garden` | 1 | round garden table | full 360 | 3 | cast-iron pedestal instead of the X base |
| 11 | `usid_skateboard` | 1 | upside-down skateboard | one side | 3 | bigger coloured wheels |
| 12 | `lerf_figurines` | 1 | orange apple toy | near 360 | 3 | leaf-and-stem sprig (small object) |
| 13 | `3dovs_table` | 3 | mug | ~120-150° | 3 | twisted handle (mug may be light) |
| 14 | `3dovs_bed` | 3 | quilted handbag | ~60-90° | 3 | round buckle instead of the clasp (light, thin chain) |
| 15 | `lerf_teatime` | 1 | red apple | ~150-180° | 3 | leaf + stem. Alternative: k=7 plush sheep (bigger, sits on a chair, needs `PREP_ARGS="--up cameras"`) |

Rejected (score 1-2): `mip360_bicycle` (IoU 0.58, thin), `mip360_counter` and `mip360_room` (object barely
visible), `mip360_stump`, `lerf_ramen`. `usid_newcone` was skipped as a near-duplicate of `usid_cone`.

## 3. Inputs per scene (`HANDOFF_VOXHAMMER.md` section 6, "Another scene or object")
With `O=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/output`, `<s>` = scene and
`<k>` = label:
- `GS1=$O/gw_beags_final/<s>/export_beags/label_<k>.ply`, `GS0=$O/gw_beags_final/<s>/export_beags/label_0.ply`.
  The 3D filter is baked in; render with kernel 0. **Careful:** `label_0.ply` holds only the background. With
  k ≠ 1, the other labelled objects are in their own `label_<j>.ply` files. Merge them into GS0, or the edited
  scene loses them.
- `CAMS`: mip360 uses `/leonardo_work/IscrC_EditGS/datasets/mip360/<name>/opencv_cameras.json`. All others use
  `$O/final_edit_pick/cams/<s>.json`, already written from COLMAP at the training resolution (3DOVS 1600x1200,
  LERF ~988x730, 360-USID 960x540).
- `MESH=$O/gw_beags_final/<s>/mesh/label_<k>.ply`: **missing, see section 4.**
- `BOX`: yours to write per edit, in the COLMAP frame (see `adaptation/boxes/kitchen_bucket.json`).

## 4. Missing: the meshes (the final run used MESH=0)
VoxHammer prep needs `mesh/label_<k>.ply`. Run the multi-label mesh on the 33k model. It takes about 11 min on
kitchen; the job limit is 3 h on normal QoS. It writes `label_<k>.ply` for every label:
```bash
# from the repo root; the script header says IscrC_ESGS, so always pass -A
sbatch -A IscrC_P2R-GS -J mesh_<s> slurm/gw_mesh.sh output/recon/gw_beags_final/<s>/beags 33000 --remove 1
```
To queue all 15 now, each waiting for its training job (IDs from `logs/launch_final_*.txt`):
```bash
while read s j; do sbatch -A IscrC_P2R-GS -J mesh_$s --dependency=afterok:$j slurm/gw_mesh.sh output/recon/gw_beags_final/$s/beags 33000 --remove 1; done <<'EOF'
mip360_kitchen 65316213
mip360_bonsai 65316210
mip360_garden 65316212
usid_carton 65316233
usid_cone 65316234
usid_cookie 65316235
usid_sunflower 65316239
usid_skateboard 65316238
lerf_figurines 65316196
lerf_teatime 65316198
3dovs_bench 65316186
3dovs_blue_sofa 65316187
3dovs_covered_desk 65316188
3dovs_table 65316195
3dovs_bed 65316182
EOF
```
`gw_mesh.sh` already passes `--camera_zfar 10000`, so far objects are not clipped. Do not set `RASTER_PATH`.

## 5. Is a scene ready?
```bash
for s in mip360_kitchen mip360_bonsai mip360_garden usid_carton usid_cone usid_cookie usid_sunflower usid_skateboard \
         lerf_figurines lerf_teatime 3dovs_bench 3dovs_blue_sofa 3dovs_covered_desk 3dovs_table 3dovs_bed; do
  d=output/recon/gw_beags_final/$s
  echo "$s model=$([ -f $d/beags/results.json ] && echo ok || echo -) gs=$([ -f $d/export_beags/label_0.ply ] && echo ok || echo -) mesh=$([ -f $d/mesh/label_1.ply ] && echo ok || echo -)"
done
```
Look at `output/recon/gw_beags_final/<s>/compare_labels_30000_33000.jpg` (full / object / without object, 8 views)
before spending an edit.

## 6. Notes
- Forward-arc scenes (all 3DOVS, LERF partly) never see the object's back, so TRELLIS has to invent it. Expect a
  weaker round trip than kitchen. If it is poor, drop the below-horizon feature views first
  (`HANDOFF_VOXHAMMER.md` lesson 4).
- Light objects (bench cat, sofa pig, mug, handbag): run the fit2d gate and keep edits saturated in colour
  (lesson 1, rembg).
- Objects not on a flat support (teatime sheep, lawn stapler): `PREP_ARGS="--up cameras"`.
- SLURM account `IscrC_P2R-GS`. The debug QoS allows 4 queued jobs per user across all sessions.
