# Omni-3DEdit (official code) on the ArtiFixer removal scenes

The unmodified [Omni-3DEdit](https://github.com/mt-cly/Omni3DEdit) repo (CVPR'26 Highlight,
arXiv 2603.17841, commit `13da5f2`) run on the object-removal experiments of the ArtiFixer
comparison. Omni-3DEdit fine-tunes SEVA (Stable Virtual Camera, a multi-view video diffusion
model) into a feed-forward editor: 10 source views + 1 edited reference view in, 10 edited views
out, poses from VGGT, no masks. It is the best released video/multi-view-prior removal method
on 360-USID in our survey (PSNR 17.72 / LPIPS 0.395 vs AuraFusion360 17.66 / 0.388, per its paper).
Nothing outside `adaptation/` is edited.

| scene | removed | reference view |
|---|---|---|
| kitchen | lego bulldozer | `DSCF0687` |
| garden | table + the vase on it | `DSC08131` |

## Run

```bash
cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/Omni3DEdit
sbatch --job-name=O3E_kitchen --export=ALL,SCENE=kitchen adaptation/run.sbatch
# a subset: STEPS=infer+compose  (sbatch --export splits on commas)
```

Steps: `prep` (prepare_scene.py) → `ref` (reference.py, Qwen-Image-Edit) → `infer` (the README
"Object Removal" command, one GPU) → `compose` → `train` + `render` (graphdeco 3DGS).

Outputs in `output/mip360/<scene>/`:
- `results/remove/<scene>_iter_*/<stem>.png`: their raw 576² output, saved as [source | edited]
- `edited/<stem>.png`: the full-resolution frame, with their output pasted inside the object mask
- `3dgs/train/ours_30000/renders`: the 3DGS refit, rendered at every original view

Logs are in `output/logs/`.

## What is ours

- **`prepare_scene.py`** writes `data/mip360/<scene>/`.
  - Images: the ArtiFixer reconstruction input, mip360 at 1/4 resolution.
  - Per-view object mask: SAM2 mask ∪ projected FlashSplat opacity > 0.05, dilated 12 px. This is ArtiFixer's own removal footprint. Garden uses `garden_vase`, so the vase goes with the table.
  - Their loader's layout: one JSON listing the reference first, then every view in trajectory order. Their loader chunks it by 9, padding the last chunk cyclically.
  - The masks are used only by `compose.py`. Omni-3DEdit itself never sees them.
- **`reference.py`** makes the edited cond view.
  - The repo expects it from "image editing models (e.g. QwenImage, GPT-4o)". We run Qwen-Image-Edit-2511 with a removal instruction (40 steps, true CFG 4, seed 0).
  - Qwen's pixels are kept only inside the dilated mask (4 px feather), so the cond view is pixel-aligned with the photo elsewhere. Qwen slightly re-renders the whole frame.
  - MVInpainter (`../MVInpainter/adaptation`) gets the same image.
- **`compose.py` + the refit.** The repo stops at 2D views and suggests AnySplat. For the comparison, every method's views go through the same 3DGS refit:
  - The 576² output is mapped back through their centred crop (`transform_img_and_K`) and pasted into the photo inside the mask.
  - Views where more than 1% of the mask falls outside that crop cannot be cleaned; they are left out of training (listed in `compose.json`) but still rendered.
  - Upstream graphdeco 3DGS (`/leonardo_scratch/fast/IscrC_EditGS/opt/gaussian-splatting_official`, commit `54c035f`, env `$ENVS/gaussian-splatting`) is trained for 30k iterations on the kept views with the reconstruction's COLMAP poses.
- **The cond view as input only.** Their test loader also loads `edited_path` for the non-reference views into the target slots. Only input frames are encoded (`SevaConditioner.forward`), so those point at the source photos.

## Environment

`$ENVS/omni3dedit_official`, built by `adaptation/env.sh`, which also fetches the weights. Differences from `requirements.txt`:

- torch 2.5.1 + xformers 0.0.28.post3 wheels, instead of torch 2.5.0 + an xformers git build;
- basicsr's `torchvision.transforms.functional_tensor` import is patched to `.functional` in site-packages. It is removed in torchvision ≥ 0.17, and their own pin (0.20) fails the same way.

Weights:

- **`stabilityai/stable-virtual-camera` is gated.** `test_step` loads it as the zero-shot SEVA branch of `mixed_denoise_zeroshot`. Request access on huggingface.co for the account whose token is in `~/.cache/huggingface/token`, then rerun the last line of `env.sh`.
- **`stabilityai/stable-diffusion-2-1-base`** (the SEVA VAE) is no longer on HF. The byte-identical files from `sd2-community/stable-diffusion-2-1-base` (same LFS sha256) are in `sd21base/` and linked into the HF cache under the original id.

`env_qwenedit.sh` builds `$ENVS/qwenedit` for `reference.py`.

## Benchmark 2026-09 (InpaintingPaper: 360-USID + SPIn-NeRF test views)

The repo now lives at `CVPR2027/InpaintingPaper/Omni3DEdit` (old path is a symlink). Contract:
`../benchmark/CONTRACT.md`. Nothing outside `adaptation/` is edited; the Qwen reference path above is
not used here.

```bash
cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/Omni3DEdit
sbatch --job-name=O3E_usid_carton --export=ALL,DATASET=360-USID,SCENE=carton adaptation/bench_run.sbatch
sbatch --job-name=O3E_spin_1      --export=ALL,DATASET=SPIn-NeRF,SCENE=1     adaptation/bench_run.sbatch
bash adaptation/collect.sh     # -> ../benchmark/results/<dataset>/<scene>/omni3dedit/{renders,meta.json}
```

Files: `bench_prepare.py` (layout: `recon` and `json`), `bench_run.sbatch`, `bench_compose.py`,
`bench_collect.py` / `collect.sh`. Data in `data/bench/<dataset>/<scene>/`, outputs in
`output/<dataset>/<scene>/` (`src3dgs/`, `results/remove/<scene>_iter_*/`, `final/<stem>.png`).

### Protocol: the authors' own 360-USID protocol
Omni-3DEdit only edits the views it is given, at their poses (10 source views + 1 edited reference →
10 edited views; poses from VGGT). The benchmark needs the GT test views, whose cameras differ from the
training views. The first author describes their 360-USID evaluation in GitHub issue #2 (2026-08-26):
"We first reconstruct 3D using full training views and render from test camera poses to obtain unedited
test views as source views for Omni3DEdit. Then, with the given 10 source views, we select one closed GT
view as reference view." They also tuned the CFG on failures and aligned the mean pixel value before
computing metrics. We follow the first part and not the rest:
1. **3D reconstruction (ours, as the authors describe but do not specify):** upstream graphdeco 3DGS
   (`/leonardo_scratch/fast/IscrC_EditGS/opt/gaussian-splatting_official` @ 54c035f, default 30k) on the
   training views **with the object**, rendered at the GT test cameras → the source views. The test
   images are in `recon_test/images` only because the graphdeco loader opens them; nothing trains on them.
2. **Reference (deviation from the authors):** never a GT view. 360-USID: the dataset `reference/`
   image (a training view; its with-object photo is source view 0). SPIn-NeRF: the shared big-lama
   reference `$IP/data/SPIn-NeRF_ref/<scene>` (the repo names no 2D editor, only "image editing models").
   One reference for the whole scene: one JSON `[reference, test views in name order]`, which their
   loader chunks as reference + 9 views (last chunk padded cyclically; padded views are overwritten by
   the later chunk's output).
3. **Inference:** the README "Object Removal" command on one GPU, `seva_edit_mmdit_remove.yaml`
   defaults (cfg 3.0, 50 steps, seed 23), `checkpoints/omni3dedit_remove.ckpt`. No per-scene CFG tuning.
4. **Output (ours):** the model sees the centred square crop (`transform_img_and_K`) at 576²;
   `bench_compose.py` resizes the edited crop back onto its box and pastes it over the source render.
   The side bands (960×540: x < 210 and x ≥ 750) are never seen by the model and stay the with-object 3DGS
   render. No mask is used, no colour alignment. Output at GT size.
- The primary entry `omni3dedit` follows the authors' protocol above: they state the model lost SEVA's
  novel-view ability and needs source and target views at the same poses, and their 360-USID numbers come
  from it.
- **Secondary variant `omni3dedit_refit` (ours; `VARIANT=refit`, `bench_refit.py`):** the earlier "edit every
  training view → compose → 3DGS refit" route. The JSON is `[reference, all training views]` (reference + 9
  per chunk); each 576² output is pasted into its photo inside the dataset train mask (360-USID
  `object_masks` > 127, SPIn-NeRF `label` > 0) dilated 10 px with a 4 px feather; views whose mask leaves
  the centred crop by > 1 % are dropped (`refit/compose.json`); the reference view is the reference image
  itself; graphdeco 3DGS (30k) on the result, rendered at the GT test cameras. Outputs in
  `output/<dataset>/<scene>/refit/`, exported as `omni3dedit_refit`.
- **SPIn-NeRF point colours (deviation, data converter):** the dataset's `sparse/0/points3D.bin` stores rgb = 0
  for every point. graphdeco 3DGS initialised black on a black background gets no gradient (SH colours clamp
  at 0, alpha gradients vanish): the first submission (jobs 58679375–58679395) trained nothing and gave black
  source views, so its outputs were discarded. `bench_prepare.py` now writes `points3D.ply` with each point's
  mean colour over the training images it projects into (a normal COLMAP export would carry those colours).
- **SPIn-NeRF cameras:** COLMAP SIMPLE_RADIAL 4032×2268 → PINHOLE 1008×567 (k1 dropped) for the 3DGS;
  train = last 60 `images_4` PNGs, test = first 40 (dictionary order; graphdeco sorts by file name, so
  the `x(0)` names of scenes 9/10/12 keep that order).
- **Environment:** as above (existing envs, run only). Scratch is full: `TMPDIR` on `/scratch_local`
  (or `.cache_inpaint/tmp`), caches in `/leonardo_work/IscrC_EditGS/.cache_inpaint`, HF hub (SEVA,
  VGGT-1B, CLIP ViT-H, SD2.1-base VAE) read offline via `HF_HUB_CACHE`. stable-virtual-camera is now in
  that cache (the gating note above is resolved).

## Editing (appearance/add, scene-level test)

The repo now lives at `BEA-GS_GWrap/Omni3DEdit` (a submodule; `InpaintingPaper/Omni3DEdit` is a symlink to it).
Editing outputs go to `BEA-GS_GWrap/output/omni3dedit/<scene>/<mode>` and SLURM logs to `BEA-GS_GWrap/logs/`
(profiles in `BEA-GS_GWrap/logs/omni3dedit/`). Run the sbatch commands below from this repo's root.

Weights: `checkpoints/omni3dedit_add.ckpt` and `checkpoints/omni3dedit_apperance.ckpt` (upstream spelling)
from `mutou0308/Omni3DEdit`, 19 937 239 514 B each, sha256 equal to the HF LFS ids (`7ce174a8…`, `a2bd302e…`).
All jobs: account `IscrC_P2R-GS`, debug QoS (30 min), 1 A100, 120G; shared env/caches/profiler in
`edit_common.sh` (bench_run.sbatch exports, TMPDIR on `/scratch_local`, offline HF). Each profiled step
writes `BEA-GS_GWrap/logs/omni3dedit/<tag>_<job>.time` (`/usr/bin/time -v`), `.gpu` (nvidia-smi every 1 s) and one line in
`BEA-GS_GWrap/logs/omni3dedit/edit_profile.tsv` (date, job, tag, rc, wall s, peak RSS kB, peak GPU MiB).

**Demo smoke** (`edit_smoke.sbatch`, `TASK=add|appearance|remove`, default appearance): the README command
for that task on the shipped demo JSON; each config's test filter picks its file out of `demo/jsons`
(`demo_add_teddy_bear`, `demo_color_bear_black`, `demo_remove_book`). Output `BEA-GS_GWrap/output/omni3dedit/demo/smoke_<task>/results/`.

```bash
sbatch --job-name=O3E_smoke_app --export=ALL,TASK=appearance adaptation/edit_smoke.sbatch
sbatch --job-name=O3E_smoke_add --export=ALL,TASK=add        adaptation/edit_smoke.sbatch
```

Loader facts for our own add/appearance JSONs (`seva/seva_test_dataset_edit.py`):
- The file name must be `<dataset>_<type>_*.json` with dataset `demo` and type `add` / `color` (the
  appearance config allows `color`, `color_change`). The `editing_type` field picks the VGGT input:
  `add` → the `edited_path` images, `remove` / `color` / `color_change` → the source photos.
- The shipped demos carry an edited image for every view, but only frames 0–10 (sources + anchor) are
  encoded. So for our own `add` the non-anchor `edited_path` can point at the source photo: VGGT then gets
  the photos plus the edited anchor, all at the same cameras.
- Outputs are named by the `original_path` stem, cut at the first `__` (test_step). Duplicates therefore use `-dupB`.

**Scene-level test** (`scene_global.sbatch`, Mip-NeRF 360 kitchen, appearance checkpoint): does one edit
stay consistent across chunks?
- `scene_global_prep.py` (CPU) writes `data/mip360/kitchen/edit_<mode>/`. Anchor `DSCF0687`; 24 distinct
  views around it (stride 2, `DSCF0663..DSCF0711`). Their loader splits the JSON into 3 chunks of anchor + 9
  with no padding. Chunk B starts with the last 3 views of chunk A (`DSCF0675/77/79`), listed again as
  `<stem>-dupB` symlinks (`--dup_mode far` puts them in chunk C instead).
- `reference_edit.py` (qwenedit env) makes the anchor with Qwen-Image-Edit-2511 (40 steps, true CFG 4, seed 0).
  `MODE=global` keeps the whole frame: "Turn this photo into a snowy winter scene, keep the same layout and objects".
  `MODE=object` keeps Qwen only inside the dilated mask (reference.py compositing): "Make the LEGO bulldozer chrome silver metal".
- `chunk_consistency.py` writes `BEA-GS_GWrap/output/omni3dedit/kitchen/edit_<mode>/metrics.json` and `contact_sheet.png`:
  - per duplicated view: PSNR / SSIM / LPIPS(alex, offline) between its two edited versions;
  - every view vs its source (object mode: outside and inside the mask);
  - the anchor slot output vs the Qwen cond view.
  The contact sheet shows the anchor, then for each duplicated view: source | chunk A | chunk B | 4×|A−B|.

```bash
sbatch --job-name=O3E_glob --export=ALL,MODE=global adaptation/scene_global.sbatch   # prep,ref,infer,metrics
sbatch --job-name=O3E_obj  --export=ALL,MODE=object adaptation/scene_global.sbatch
# if one job runs out of 30 min: split the ref and infer steps across two jobs
J=$(sbatch --parsable --job-name=O3E_glob_ref --export=ALL,MODE=global,STEPS=prep+ref adaptation/scene_global.sbatch)
sbatch --dependency=afterok:$J --job-name=O3E_glob_inf --export=ALL,MODE=global,STEPS=infer+metrics adaptation/scene_global.sbatch
```

**Variants of the scene-level test** (`scene_global.sbatch`; the default above is unchanged when `VARIANT` and
`CFG` are unset). Output dirs `BEA-GS_GWrap/output/omni3dedit/kitchen/edit_<mode>[_perchunk][_cfg<CFG>]`:
- `VARIANT=perchunk`: the authors' 360-USID protocol (GitHub issue #2, "one close view as reference" per set
  of source views). `scene_global_prep.py --perchunk` writes `data/mip360/kitchen/edit_<mode>_perchunk/`:
  - same 24 views, same 3 chunks and same 3 duplicated views as the default;
  - each chunk gets its own anchor: the frame closest to the mean trajectory index of the chunk's 9 views
    that is not one of the 24 measured views (the measured views are every 2nd frame, so this is the frame
    next to the chunk's middle view): `DSCF0670` (A), `DSCF0684` (B), `DSCF0702` (C). Each sample is still
    anchor + the same 9 views as the default, so only the anchor changes;
  - one JSON per chunk (`jsons/demo_color_kitchen-<mode>-pc{A,B,C}.json`, one sample each) with its own
    scene name `kitchen_<mode>_pc{A,B,C}`, so every chunk writes to its own
    `results/color_change/kitchen_<mode>_pc<X>_iter_*` and no output is overwritten;
  - `reference_edit.py` takes several `--image` (and, in object mode, as many `--mask`) and edits all 3
    anchors in one process (Qwen loaded once, same prompt, same seed);
  - `chunk_consistency.py` reads `anchors` / `scene_names` from views.json and merges the 3 result dirs.
- `CFG=<x>` (and `CFG_MIN`, default `CFG`): sets `VERSION_DICT.options.cfg` / `cfg_min` through main.py's
  OmegaConf dotlist (yaml: 3.0 / 3.0; `5` is passed as `5.0`). The sampler only uses it for the first 80% of
  the steps; the last 20% (vanilla SEVA, `sampling.py mixed_denoise_zeroshot`) keeps its fixed (1.2, 2.0).
  Of the two, `cfg_min` is the scale that `MultiviewScaleRule` gives every frame whose camera matches an input
  frame (rotation < 10 deg, translation < 1e-5, same K). Here the target cameras are VGGT copies of the source
  cameras, so probably every frame uses `cfg_min`. Keep `CFG_MIN` = `CFG` (the default): `CFG=7.5 CFG_MIN=3`
  would probably change nothing.
  CFG variants reuse the anchor(s) already in `edit_<mode>[_perchunk]/reference`: `STEPS` defaults to
  `infer,metrics`, and `prep` / `ref` are refused. Combines with `VARIANT=perchunk` (`edit_object_perchunk_cfg5`,
  after the perchunk run has made its anchors).
- `compare_variants.py --mode <mode>` prints one row per `edit_<mode>*/metrics.json` (A/B PSNR, A/B PSNR inside
  the mask, A/B LPIPS, PSNR vs source over all views and over the non-anchor views, outside-mask PSNR) and
  writes `output/omni3dedit/kitchen/compare_<mode>/{table.md,table.json,side_by_side.png}`. The image shows
  one view per chunk (`DSCF0669`, `DSCF0689`, `DSCF0703`): source | default | each variant, cropped around
  the bulldozer in object mode.

```bash
cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/Omni3DEdit
sbatch --job-name=O3E_obj_pc     --export=ALL,MODE=object,VARIANT=perchunk adaptation/scene_global.sbatch  # prep,ref,infer,metrics
sbatch --job-name=O3E_obj_cfg5   --export=ALL,MODE=object,CFG=5            adaptation/scene_global.sbatch  # infer,metrics
sbatch --job-name=O3E_obj_cfg7.5 --export=ALL,MODE=object,CFG=7.5          adaptation/scene_global.sbatch
sbatch --job-name=O3E_glob_pc    --export=ALL,MODE=global,VARIANT=perchunk adaptation/scene_global.sbatch
sbatch --job-name=O3E_glob_cfg7.5 --export=ALL,MODE=global,CFG=7.5         adaptation/scene_global.sbatch
# perchunk does 3 Qwen edits + 3 samples; if it hits the 30 min limit, split it:
J=$(sbatch --parsable --job-name=O3E_obj_pc_ref --export=ALL,MODE=object,VARIANT=perchunk,STEPS=prep+ref adaptation/scene_global.sbatch)
sbatch --dependency=afterok:$J --job-name=O3E_obj_pc_inf --export=ALL,MODE=object,VARIANT=perchunk,STEPS=infer+metrics adaptation/scene_global.sbatch
# afterwards (login node, CPU):
$ENVS/omni3dedit_official/bin/python adaptation/compare_variants.py --mode object
$ENVS/omni3dedit_official/bin/python adaptation/compare_variants.py --mode global
```
