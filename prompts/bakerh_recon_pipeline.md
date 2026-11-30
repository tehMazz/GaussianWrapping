# Prompt: set up and run the BEA-GS recon pipeline on the BakerH VM

Copy everything below the line into the coding agent running on the BakerH VM. It gets the code, works out what
is missing, reports back, and only then runs the pipeline.

Keep the two phases separate: the agent must **stop and report** before it starts training, because training is
hours per scene and most failures are a missing dataset or a missing MoGe env, which are cheap to fix first.

---

You are working on the BakerH VM. Your job is to get this repository ready and then run the reconstruction +
removal + extraction pipeline on the BakerH scenes. Work in two phases and **stop at the end of Phase A** to
report back before starting anything long.

## The repository

```
https://github.com/tehMazz/GaussianWrapping    branch: beags
```

Work in `/workspace/amazzucchelli/fbk-3dworld/BEA-GS_GWrap` (this path is the default for the `FBK` knob the
scripts use; if you put it elsewhere, export `FBK=<parent dir>`).

## Phase A — get it ready, then report (no long jobs)

### A1. Get the code

If the directory does not exist yet:

```bash
cd /workspace/amazzucchelli/fbk-3dworld
git clone --recursive -b beags https://github.com/tehMazz/GaussianWrapping BEA-GS_GWrap
cd BEA-GS_GWrap
```

If it exists already:

```bash
cd /workspace/amazzucchelli/fbk-3dworld/BEA-GS_GWrap
git status --short                  # report anything local before you touch it; do not discard someone's work
git pull --ff-only origin beags
git submodule update --init --recursive
```

`--recursive` matters: `TRELLIS` has a nested submodule (`flexicubes`) and a flat
`git submodule update --init` leaves it empty.

### A2. Re-create the adaptation symlinks

```bash
bash scripts/bakerh/link_adaptation.sh
```

Our wrappers for object completion, object editing and the baselines live in this repo under
`adaptation/{voxhammer,omni3dedit,editsplat}/`, and the submodules reach them through a symlink
(`VoxHammer/adaptation -> ../adaptation/voxhammer`). Those symlinks sit inside the submodules, so git cannot
carry them and a fresh clone has none. The script creates them and applies the VoxHammer `torch.isin` patch.
It is idempotent and never overwrites a real directory. `--check` reports without changing anything.

This is **not** needed for the recon pipeline below, but run it now so the repo is consistent.

### A3. Build the environment

```bash
bash scripts/bakerh/setup.sh
tail -5 output/bakerh_logs/setup/SETUP_REPORT.txt
```

It builds `.venv` (Python 3.9, torch 2.3.1+cu121), compiles the CUDA extensions from `submodules/`, and
downloads the two LPIPS weight files. The last line of `SETUP_REPORT.txt` is `SETUP OK` or
`SETUP FAIL: <steps>`. Steps 5, 3c, 7, 8 and 9 are warnings, not failures — read the report and say which.

### A4. Work out what is missing — this is the part to report

Check each of these and record what you find. Do not try to download datasets or model weights yourself
unless I have told you where they are; just say what is absent.

**Data.** Per scene, `BakerH_undis/<scene>/{images_1600,sparse}`. The scripts look in
`./datasets/BakerH_undis`, then `../BEA-GS_FSplat/datasets/BakerH_undis`, then
`$FBK/BEA-GS_FSplat/datasets/BakerH_undis`; override with `DATA=<dir>`.

Scenes: `TA_BLUE_MOTOR PCV TA_TURBINE Compressor G35 COGEN1 COGEN2`

```bash
source scripts/bakerh/common.sh
echo "DATA = $DATA"
for s in $SCENES; do
  printf '%-16s images=%-5s sparse=%-4s photos=%s\n' "$s" \
    "$([ -d "$DATA/$s/$IMAGES" ] && echo yes || echo NO)" \
    "$([ -d "$DATA/$s/sparse" ] && echo yes || echo NO)" "$(n_photos "$s")"
done
```

**SAM3 masks** (the segmentation input). Needed for BEA-GS, i.e. for Phase B2 — **not** for the
reconstruction-only run in B1, which sets `NEED_MASKS=0`. So if the masks are missing, say so but do not treat
it as a blocker for B1. Expected at `$SAM_MASKS/<scene>/{full,0_400,400_800}/masks_npy`, default
`$FBK/FlashSplat/sam3_single_object_anchor_tracking`; override with `SAM_MASKS=<dir>`.

```bash
for s in $SCENES; do printf '%-16s %s\n' "$s" "$(mask_src "$s" || echo 'NO masks_npy found')"; done
```

**MoGe-2, for the monocular depth + normal prior.** Two things are needed and the repo venv has neither:

- a Python with the `moge` package → export `MOGE_PY=<that python>`
- the checkpoint `Ruicheng/moge-2-vitl-normal` (`model.pt`, 1.3 GB) → export `MOGE_CKPT=<path to model.pt>`

```bash
echo "MOGE_PY   = ${MOGE_PY:-<unset>}"
echo "MOGE_CKPT = ${MOGE_CKPT:-<unset>}"
[ -n "${MOGE_PY:-}" ] && "$MOGE_PY" -c 'import moge; print("moge ok", moge.__file__)' || echo "no moge python"
```

If MoGe is not available, say so. The run will still work — the `mono_prior` phase is soft, so it records the
problem and the scene trains without the prior — but the result then does **not** match the intended recipe, so
I want to know before, not after.

**GPU and disk.**

```bash
nvidia-smi
df -h .
```

One GPU is used (`GPU=1` by default — check that index exists on this machine and tell me if it does not).
Budget roughly 3–5 GB per scene of output, plus the venv and the CUDA builds.

**What is NOT needed for this pipeline** — do not download these: Qwen-Image-Edit, Wan2.1-VACE, TRELLIS,
SAM 3, the ArtiFixer checkpoints. They belong to the other edit types. Apart from MoGe, the only weights this
pipeline needs are the two LPIPS files `setup.sh` already fetched (≈553 MB).

### A5. Report back and stop

Send me, in this shape:

```
repo:        <commit of HEAD, and whether anything was local>
link_adaptation: OK | what failed
setup:       SETUP OK | SETUP FAIL: <steps>  + which warnings
scenes ready:   <list>              (images + sparse + masks all present)
scenes blocked: <list + what each is missing>
MoGe:        ready (MOGE_PY=..., MOGE_CKPT=...) | missing: <what>
GPU:         <name, free memory>     disk: <free>
I plan to run: SCENES="<one scene>" bash scripts/bakerh/stages/stage1a_recon.sh
```

Then wait for me to say go. Do not start training in Phase A.

## Phase B — run it (only after I say go)

### B1. Reconstruction first, on its own

```bash
SCENES="TA_BLUE_MOTOR" bash scripts/bakerh/stages/stage1a_recon.sh      # detached; --fg to stay in the terminal
```

This is the step to run first and the one I will usually ask for. It does `check, mono_prior, train, export,
metrics` — the GW 30k model with the full recipe and **nothing of BEA-GS**: no masks, no labels, no finetune,
no extraction. It sets `NEED_MASKS=0`, so missing SAM3 masks do not stop it.

Run one scene, send me the report, and wait. What I want to see:

- `output/bakerh_logs/latest/REPORT.txt` — the `test views train 30000` PSNR / SSIM / LPIPS line
- the test renders, `output/<METHOD>/<scene>/train/test/ours_30000/renders/` next to `gt/`
- `output/<METHOD>/<scene>/train/train_views.json` if the 100-view cap applied — include its
  `coverage_in_scene_radii`
- whether `REPORT.txt` says **"WITHOUT the MoGe prior"**. If it does, the run did not follow the recipe; tell me
  before going further.

Then the remaining scenes: `bash scripts/bakerh/stages/stage1a_recon.sh` (no `SCENES`) does all of them.

### B2. BEA-GS and extraction — only when I ask, and only with the masks present

```bash
bash scripts/bakerh/stages/stage13_pipeline.sh          # detached, survives logout
```

Per scene: masks → MoGe prior (if wanted) → GW 30k → export → BEA-GS labels → 33k finetune → label metrics →
per-label PLYs → label renders → showcase grid → test metrics → hollow metrics. It **reuses** the training from
B1 rather than redoing it, because a finished phase is skipped. One scene only:
`SCENES="TA_BLUE_MOTOR" bash .../stage13_pipeline.sh`.

The recipe, which you must not change without asking me:

- GW 30k, `ours` rasterizer, hollowing, bilateral grid **with `--bilagrid_identity_weight 10`** (each view's grid
  is pulled toward "no correction", so the raw render used by eval, export and the finetune does not drift)
- **training views capped at 100** (`MAX_TRAIN_VIEWS=100`), chosen by farthest-point sampling over the camera
  poses so they cover the capture rather than being 100 in a row. Scenes with ≤ 100 photos use all of them.
  The chosen list is written to `<model>/train_views.json` — include its `coverage_in_scene_radii` in your report.
- **MoGe-2 prior** on every scene whose training-view count after the cap is ≤ 100 (`MOGE=auto`,
  `MOGE_MAX_VIEWS=100`), i.e. in practice all of them
- BEA-GS finetune 30k → 33k, dilation weight 0.1
- images always on the CPU (`--data_device cpu`). Never pass `--data_device cuda`: Compressor has 923 photos at
  1600 px and they do not fit on the GPU next to the model.

### B3. Check both models landed

```bash
python scripts/bakerh/collect_models.py
```

It lists every expected artifact of both iterations per scene, writes `output/<METHOD>/MODELS.txt` and
`MODELS.json`, and exits non-zero if a required one is missing:

- iteration **30000** — `train/point_cloud/iteration_30000/{point_cloud.ply,labels.pt}` and `export/point_cloud.ply`
- iteration **33000** — `beags/point_cloud/iteration_33000/{point_cloud.ply,labels.pt}` and
  `export_beags/{point_cloud,label_0,label_1}.ply`, where `label_0` is the scene after removal and `label_1`
  the extracted object

To hand them over:

```bash
python scripts/bakerh/collect_models.py --copy /workspace/deliver --hardlink
```

### B4. What to send me

After **every** run, B1 included:

1. `output/bakerh_logs/latest/REPORT.txt` — the whole file. It has the per-phase status, durations, peak GPU
   memory, the test-view PSNR/SSIM/LPIPS, and the tail of any failed phase. After B2 it also has the IoU/BIoU
   against the SAM3 masks, Gaussians per label and the hollow metrics.
2. `<model>/train_views.json` for any scene where the 100-view cap applied.
3. Whether `REPORT.txt` contains **"WITHOUT the MoGe prior"**.

After B1 (reconstruction only), additionally:

4. the test renders, `output/<METHOD>/<scene>/train/test/ours_30000/renders/` next to `gt/` — a few views are
   enough; I want to see the reconstruction, not only its PSNR.

After B2 and B3, additionally:

5. `output/<METHOD>/showcase/<scene>_grid_all.jpg` for each scene — **the renders are the result**, not the
   PLYs: photo | full render | label 0 alone (the scene after removal) | label 1 alone (the object).
6. `output/<METHOD>/MODELS.txt` from B3.

## Rules

- **Do not change the recipe** to get past a failure. If a phase fails, send me `REPORT.txt` and stop.
- One GPU, one run at a time. `run_all.sh` refuses a second concurrent run; do not force it.
- **Do not commit and do not push.** If you had to change a file to make something work, tell me which and why,
  and leave it uncommitted.
- Do not delete anything under `output/` or `datasets/` without asking.
- Background reading, in this order: `docs/handoff/HANDOFF_BAKERH.md` (this VM), `GWBEAGS.md` (scripts and
  flags), `docs/handoff/HANDOFF.md` (project state). `GLOSSARY.md` explains the short codes.
