# Handoff: relighting insertion scenes with a video model (RL)

Started 2026-12-08. Codes are in `GLOSSARY.md` section 16. Model survey: `docs/insertion/relight_models.md`.
The insertion pipeline this builds on: `HANDOFF_INSERTION.md`.

## 1. Goal

Take an existing insertion scene (object pasted into another scene), let a diffusion model make relit frames,
and re-optimise the 3D Gaussians on those frames. Two goals:

- **RL-A**: the inserted object is matched to the scene's light. The scene must not change.
- **RL-B**: the lighting of the whole scene is changed.

## 2. Decisions

1. RL-B starts from the naive composite (`place_sh/composite.ply`). This also shows whether relighting
   everything matches the object for free.
2. Geometry stays trainable inside a tight trust region (house rule: no colour-only fits). One exception, by the
   user on 2026-12-09: the final object match with DOT3D (RL-A1c, section 9) trains colour only.
3. A relight counts as working only if it beats BOTH controls on held-out frames: the null clip (video model
   with no relight) and the tone-only baseline (one global colour change, no video model).
4. PSNR is not the verdict. Renders first, then the numbers of section 5.
5. Wave 1 and wave 2 are approved. Wave 3 (60-72 GB downloads, new software stacks) needs a new go.

## 3. Test scenes

`O = output/editing/insertion` (inputs, read only). `R = output/relighting/insertion` (every RL result).
Layout of a pair's results folder `R/<target>/<asset>/`: `clip_<path>/` (clip folder with `req/`, `gen/`, `tone/`),
`keys/`, one folder per fit (`a0/`, `b_null/`, `b_sd_<look>_raw/`, ...), `compare_<look>/`.

| Pair | Folder | Camera path | Use |
|---|---|---|---|
| Sunflower vase in the kitchen | `O/mip360_kitchen/sunflower` | closed orbit, 80 cameras, 4.6 units away: sees the table and the room | RL-A and RL-B (wave 1) |
| Bulldozer on the stone plaza | `O/usid_carton/bulldozer` | normal orbit is 1.0 unit away and sees almost no ground; RL-B uses the spiral path (4.4 to 1.5 units) | RL-A (orbit), RL-B (spiral, wave 2) |

Inputs per pair: `place_sh/composite.ply` (object = the last `n_object` rows, see `placement.json`),
`renders_base/{cameras.json,aux}`, `vf/vace3/frames` (the old VF arm's 81 VACE frames),
`renders_final7/` (the last comparison of all older arms).

## 4. Code

All new files; no existing script was changed during the study. The final recipe (section 9) added
`scripts/dot3d_match.sh`, `scripts/bakerh/dot3d_setup.sh`, `scripts/bakerh/dot3d_match.sh`,
`slurm/steps/rl_dot3d.sh` and `slurm/dot3d_upload.sh`, and made four small additions to the insertion code
(ffmpeg lookup in `common.py`; a scene or an object given as a JSON file in `metric_scale.py`, `objects.py`,
`place.py`).

| File | What it does |
|---|---|
| `gaussian_wrapping/insertion/rl_prep.py clip` | Renders the composite along a camera path into a clip folder (`rgb/`, `depth/`, `src/`, `aux/`, `cameras.json`, `clip.json`, `clip_grid.jpg`). `--path spiral --r0 4.4 --r1 1.5` for the plaza |
| `gaussian_wrapping/insertion/rl_prep.py request` | Writes the `vace_edit.py pixels` request for one clip: frame 0 = the key (kept), all other frames generated. `--init tone` also writes the tone-matched start frames (SDEdit start and tone-only baseline targets) |
| `gaussian_wrapping/insertion/rl_key.py` | Relit key frames that stay on the geometry: `qwen` runs several Qwen edits with one model load, `post` processes existing keys. Each candidate is aligned to the start render and gets a light-only version; the best-aligned one per look is kept |
| `gaussian_wrapping/insertion/rl_fit.py` | The direct fit. `--mode A` (object + shadow band) or `--mode B` (every Gaussian seen by at least 3 fitted frames). Writes `composite_fit.ply`, `fit.json`, `targets.jpg`, `heldout.jpg`, `views.jpg`, `fit_replay.mp4` (10 cameras), `fit_orbit.mp4` (start, generated, fit) |
| `gaussian_wrapping/insertion/rl_eval.py weights` | Agreement between generated frames (depth-warped neighbours) as loss weights and as one number |
| `gaussian_wrapping/insertion/rl_eval.py table` | Numbers table and side-by-side sheets of several fits |
| `gaussian_wrapping/insertion/rl_tclight.py` | RL-B3: `prep` copies the clip's start renders and writes TC-Light's config, `collect` brings its frames back to the clip's size and layout |
| `gaussian_wrapping/tests/test_rl.py` | 18 CPU tests of the pure helpers |
| `slurm/steps/rl_s1.sh` ... `rl_s4.sh` | The jobs, run through `slurm/ins_run.sh` (debug queue). `rl_s2.sh` to `rl_s4.sh` take `PAIR=kitchen|plaza`; the per-pair paths and prompts are in `slurm/steps/rl_pair.sh` |
| `gaussian_wrapping/insertion/rl_dot3d.py`, `slurm/steps/rl_w2a.sh` | RL-A1: our DOT3D wrapper (bf16, local FLUX parts, fixed seed) and its job (`STAGE=smoke` or `STAGE=full PAIR=kitchen|plaza`). Weights in `/leonardo_work/IscrC_EditGS/weights/dot3d` (23.8 GB, Inria research-only licence) |

Fit settings (defaults of `rl_fit.py`): colour lr 0.01 (base) and 0.0005 (view-dependent part), rotation frozen,
no densify, no prune. Loss 0.8 L1 + 0.2 (1 - SSIM) + 0.1 LPIPS. Mode A: object may move 0.004 x its height, shadow
band half of that and its colour may only darken; target = generated frame inside the object + shadow region,
start render outside; a frame is dropped when its background differs too much from the start (22 dB gate).
Every position step is the Gaussian's own limit / 300, so optimiser noise alone stays far from the limit.
Mode B: each Gaussian may move 0.25 x its own size; target = raw or light-only; empty pixels are left out; every
8th frame is held out; six flicker numbers per frame with zero mean.

### How to run

```bash
# tests (login node)
PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw \
  /leonardo_scratch/fast/IscrC_EditGS/envs/gaussian_wrapping/bin/python -B -m pytest \
  gaussian_wrapping/tests/test_rl.py -q -p no:cacheprovider

# a GPU job, always from a frozen copy of the code
S=/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_rl1; mkdir -p $S
rsync -a --delete gaussian_wrapping slurm $S/ && ln -sfn $PWD/output $S/output && ln -sfn $PWD/logs $S/logs \
  && ln -sfn $PWD/VoxHammer $S/VoxHammer      # insertion/common.py imports scene_object through this link
cd $S && RUNFILE=slurm/steps/rl_s1.sh sbatch -A IscrC_P2R-GS --export=ALL slurm/ins_run.sh
```

| Job | Env | Content | Switches |
|---|---|---|---|
| `rl_s1.sh` | GW | clip folders, no-edit sanity fit, RL-A0 on both pairs, plaza spiral check | - |
| `rl_s2.sh` | qwenedit | `rl_key.py qwen`: Qwen relights the key (2 looks x 2 guidance values x 2 seeds), aligns every candidate and writes `keys/<look>.png` (aligned) and `keys/<look>_lo.png` (light-only), sheet `keys/keys_v2.jpg` | `PAIR` |
| `rl_s3.sh` | qwenedit | VACE clips into `<clip>/gen/<name>/frames` | `PAIR`, `LOOKS="sun_lo evening_b"` (key names), `ARMS="null sd depth depth14"` (`depth14` = VACE 14B, normal queue only), `A3=1` (RL-A3 clip, kitchen) |
| `rl_s4.sh` | GW | agreement weights, RL-B fits, table | `PAIR`, `LOOK`, `FITS="null sd_raw sd_light sd_nocode tone tone_lum depth depth_lum depth14 depth14_lum tcl_raw tcl_light tcl_lum tone_noopa table"`, `IT=3000`, `START_PLY` + `TAG` (start from another scene, e.g. `a1/`). At most 4 fits per debug job |
| `rl_a23.sh` | GW + qwenedit | RL-A2 (DOT3D key, VACE 1.3B, fit `a2/`), RL-A3 fit (`a3/`), grid of all RL-A arms `compare_a/` | `PAIR`, `PARTS="a2 a3 compare"` |
| `rl_next.sh` | qwenedit + GW | Prepared, not run: the two VACE 14B tests proposed at the recap (plaza sun, `a2_14`). Normal queue | - |
| `rl_chain.sh` | GW | The chain for the showcase: whole-scene fits started from the DOT3D-matched scene (`_on_a1`), then grid + orbit video of the stages in `chain/` | `PAIR` |
| `rl_tcl.sh` | GW + tc_light | RL-B3: `rl_tclight.py prep`, TC-Light, `rl_tclight.py collect` into `<clip>/gen/tcl_<look>/` | `PAIR`, `LOOK` |
| `rl_w2a.sh` | si_inp + GW | DOT3D on every frame, mode-A fit `a1/`, grid `compare_a1/` | `STAGE=smoke|full`, `PAIR` |

## 5. What is shown and measured

Renders: `targets.jpg`, `heldout.jpg`, `views.jpg`, `fit_replay.mp4`, `fit_orbit.mp4` per fit;
`compare_<look>/{orbit_compare.jpg,views_compare.jpg,table.md}` and `compare_<look>/renders/` across fits.
All paths are inside the pair's results folder `R/<target>/<asset>/`.

Numbers (in `fit.json` and `table.md`):

- Agreement of the generated frames (0-255, lower = more consistent), next to the floor of the start renders.
  The loss weights use only what is above that floor, and never a held-out frame as neighbour.
- Tone-transfer share on held-out frames (how much of the relight reached frames that were never fitted).
- LPIPS to the target, start vs fit, on fitted and on held-out frames.
- Edge match between fit and start render (did the fit keep the scene's structure?).
- Depth drift and share of Gaussians at the position limit (did geometry stay?). Read them next to the same
  numbers of the `sanity/` fit (targets = the start renders): that fit is the noise floor, it is not exactly zero.
- Local light (0-255) in the generated frames and in the fit target, and the share of it the fit reproduces.
  This is the number that tells a real relight from a global colour change.
- RL-A: change outside the object + shadow region (should be about 0). RL-B: unrelit share.

## 6. Evidence before any run

- `output/editing/vace/mip360_kitchen/window_14B/grid.jpg` (an older "snow" edit with depth control only): the
  look is carried consistently over the clip and the table and bulldozer keep their shape, but everything the
  depth map does not pin down is repainted (chairs and plants in the background change). That is why depth-only
  is a control here and the main arm starts from the renders (SDEdit 0.85).
- The old VF arm (`HANDOFF_INSERTION.md`): VACE 1.3B draws no shadow through an RGB hole, and the single fitted
  3D light does not settle. RL-A0 keeps the same frames and replaces only the fit.

## 7. State and results

| Step | State |
|---|---|
| Step 1: code, tests (15 pass), docs | done 2026-12-08 |
| Wave 1 (kitchen, no downloads, debug queue) | see the log below |
| Wave 2 (DOT3D, VACE 14B, plaza RL-B, TC-Light) | done 2026-12-09: RL-A1, RL-A2, RL-A3, RL-B on the plaza, VACE 14B and TC-Light, plus the chain for the showcase |
| Wave 3 (DiffusionRenderer / GR3EN / LTX) | needs a new go |

### Run log

Kitchen pair, results in `output/relighting/insertion/mip360_kitchen/sunflower/` unless stated.

**2026-12-08, S1 (job 66719057, 7 min).** Fit speed 20-25 iterations per second (3000 iterations = 2 minutes).
- Sanity fit (`sanity/`): 0 Gaussians at any limit, edge match 0.9997, colour error about 1/255. This is the
  noise floor.
- RL-A0 (`a0/`, grid `compare_a0/grid_crop.jpg`): the direct fit draws a clear soft shadow under the vase, clearer
  than the old VF arm on the same frames; change outside the object + shadow region 0.0003 / 255 (plaza 0.011).
- Plaza spiral clip (`usid_carton/bulldozer/clip_spiral/`): 0.2 % empty pixels, ground visible in every frame,
  object 52 to 178 px tall. RL-B on the plaza is possible.

**S2 (job 66719060): first Qwen keys moved the picture.** With "Relight this photo: ... lamp hanging above the
table" Qwen zoomed out by 19 % to show the lamp and redrew the bulldozer (edge match with the start render 0.22
evening, 0.32 sun; `keys/keys_v1.jpg`). A key off the geometry cannot be frame 0 of a depth-guided clip.
Fix: `rl_key.py` (aligned key + light-only key). Second prompt (S2b, job 66720252, `keys/keys_v2.jpg`): "Change
only the lighting of this photo ... Keep every object, the layout and the camera view exactly the same", guidance
2.5 instead of 4: zoom 1.00, edge match 0.74 (evening_b) and 0.40 (sun_b). Lower guidance kept the layout better
in every pair of candidates.

**S3 + S4, look `sun_lo`, SDEdit 0.85 (jobs 66719926, 66720253, 66720254; `compare_sun_lo/`).**

| arm | held-out LPIPS to target (start -> fit) | tone-transfer share | edge match with start | Gaussians at position limit |
|---|---|---|---|---|
| null clip (no relight) | 0.412 -> 0.256 | 1.00 | 0.58 | 0.198 |
| tone only (no video model) | 0.236 -> 0.055 | 0.96 | 0.95 | 0.033 |
| SDEdit 0.85, raw target | 0.542 -> 0.269 | 0.97 | 0.51 | 0.160 |
| SDEdit 0.85, light-only target | 0.194 -> 0.050 | 0.96 | 0.94 | 0.017 |

Agreement of the generated frames (0-255): start renders 7.8 (floor), null clip 17.6, SDEdit sun_lo 10.2.

Reading:
1. The chain works end to end: the whole scene takes the new tone in 3D, also on held-out frames (share 0.96).
2. **It does not beat the tone-only control.** After the first few frames the VACE clip shows a flat warm tone and
   no shadows: the key's cast shadows are not carried around the orbit. Cause: SDEdit keeps the low frequencies
   of its start frames, and lighting IS low frequency. The start frames are the tone-matched renders, so the clip
   returns the tone grade. SDEdit protects the wrong band for relighting.
3. The null clip shows that VACE 1.3B at 0.85 repaints texture even with no relight (edge match 0.58, the
   bulldozer is blurred). So a raw target is not usable; the light-only target is (edge match 0.94).
4. Depth drift is 1.7 % in every RL-B fit, the tone-only one included (sanity: 0.04 %). Not yet explained;
   suspect: opacity changes used to darken against the black background.

Consequence: the next arm is depth-only generation (every frame from noise, so the model must take the light from
the key) with the light-only target, which throws away the re-invented texture. A new number, local light
(GLOSSARY), separates real relighting from a global colour change.

**Depth-only arm, look `sun_lo` (jobs 66721624, 66721633, 66725395; `compare_sun_lo/orbit_compare.jpg`).**
Held-out frames:

| arm | local light in the generated frames (0-255) | share reached by the fit | edge match with start |
|---|---|---|---|
| tone only | 0.0 | - | 0.95 |
| null clip | 10.5 | 0.75 | 0.58 |
| SDEdit 0.85, light-only target | 7.0 | 0.80 | 0.94 |
| light-only, no frame code | 7.0 | 0.81 | 0.94 |
| depth-only, light-only target | 39.6 | 0.71 | 0.84 |
| depth-only, brightness-only target (first version) | 39.6 | 0.71 | 0.66 |

1. **Depth-only generation + light-only target is the first real whole-scene relight**: warm directional light and
   cast shadows of the vase and bulldozer on the table, also on held-out frames (`b_depth_sun_lo_light/`).
2. Its cost: VACE 1.3B invents content (the red cloth becomes a yellow block, a lawn appears behind the table), the
   structure gate drops 36 of 80 frames (edge correlation with the start below 0.2), the fit is blotchy, and the
   clip is brighter than the key asked for. Agreement of the generated frames 21.2 (floor 7.8).
3. SDEdit 0.85 has less local light (7.0) than the null clip makes with no relight at all (10.5): it is tone-only.
4. The frame code makes no difference (held-out LPIPS 0.050 with, 0.048 without). Its gain range (0.88 to 1.17)
   is not a flicker measure: on dark frames gain and offset cancel.
5. The first brightness-only target made objects hazy (edge match 0.66): its least-squares colour fit flattens
   contrast against invented texture. It now uses one gain per channel; not re-run yet.
6. Job 66721633 hit the 30-minute limit in the final comparison renders (fits and table were done). The
   local-light statistic was slow; it now runs at quarter resolution.

**DOT3D smoke (job 66725655, `dot3d_smoke/sheet.jpg`).** Our wrapper `rl_dot3d.py` works: 8 kitchen frames, the
object is relit and a shadow is drawn at the vase's base, the rest of the frame is kept. Load 131 s, 1.1 s per
frame, peak 34.7 GB. It runs in the `si_inp` env (`/leonardo_work/IscrC_EditGS/si_envs/si_inp`): the qwenedit env
has no protobuf for the T5 tokenizer (first attempt, job 66725535, failed on that). The VAE, CLIP and T5 come from
the on-disk FLUX.1-Fill-dev. They are not byte-identical to FLUX.1-schnell's (same sizes for the text encoders,
other hashes; the VAE is fp32 there and fp16 in schnell), and schnell's files cannot be read without accepting its
gate, so the smoke pictures are the only check. They look right.

**RL-A1, DOT3D on every frame + direct fit (jobs 66725811 kitchen, 66725812 plaza; `<pair>/a1/`, grids
`<pair>/compare_a1/grid_crop.jpg`).** 80 frames per pair, none dropped by the 22 dB gate.

| pair | edge match with start | depth drift | Gaussians at position limit | local light in the frames (0-255) | share reached |
|---|---|---|---|---|---|
| kitchen, sunflower | 0.977 | 0.0003 | 0.022 | 3.0 | 0.93 |
| plaza, bulldozer | 0.906 | 0.0004 | 0.016 | 4.9 | 0.96 |

1. **Cleanest object match of all arms, on both pairs.** Plaza: the yellow is toned down to the overcast light, the
   wheels are dark, a soft contact shadow sits under the toy, and the yellowish halo of RL-A0 is gone. Kitchen: the
   object colour is harmonised; the contact shadow is weaker than RL-A0's.
2. DOT3D is a per-frame model, yet no frame was dropped and the fit follows it almost fully (share 0.93 / 0.96):
   its frames agree well enough for a direct 3D fit.
3. Its change is small by design (local light 3.0 and 4.9): it harmonises, it does not invent a strong shadow.

**Look `evening_b` (jobs 66725394, 66725396; `compare_evening_b/`).** Held-out frames:

| arm | local light in the generated frames (0-255) | share reached by the fit | tone-transfer share | edge match with start | frames dropped |
|---|---|---|---|---|---|
| tone only | 0.3 | - | 0.94 | 0.92 | 0 |
| SDEdit 0.85, light-only target | 7.6 | 0.82 | 0.95 | 0.91 | 0 |
| depth-only, light-only target | 28.9 | 0.81 | 0.89 | 0.78 | 12 |
| depth-only, brightness-only target (first version) | 28.9 | 0.82 | 0.87 | 0.53 | 12 |
| tone only, opacity fixed | 0.3 | - | 0.94 | 0.92 | 0 |

1. The depth-only result repeats on a second look: real local light (28.9 against 7.6 for SDEdit and 0.3 for tone
   only), 81 % of it reaches held-out frames. Fewer frames are dropped than for `sun_lo` (12 against 36) because
   the aligned key `evening_b` is closer to the scene than the light-only key.
2. Still blotchy, and the edge match falls to 0.78: invented content leaks through the light-only target.
3. Opacity is not the cause of the depth drift: with the opacity fixed the tone-only fit still drifts 1.5 %
   (1.97 % with opacity free). The drift is open.

**Second half of wave 2, submitted 2026-12-08 19:30 from `snap_rl8`.** Job 66726456 (normal queue, the one
approved 14B job): VACE 14B depth-only clips for `evening_b` and `sun_lo`, then the RL-A3 clip. Job 66726469: Qwen
keys for the plaza (`dusk_b`, `sun_b`). Job 66726474: the fixed brightness-only target on `sun_lo`.

**Fixed brightness-only target, look `sun_lo` (job 66726474, `b_depth_sun_lo_lum/`, `compare_sun_lo/`).** With one
gain per colour channel instead of the least-squares colour fit: edge match 0.85 (first version 0.66, light-only
target 0.84), local light in the target 32.2 of the clip's 39.6, share reached 0.71, depth drift 0.0147.
In the pictures it is the better target: the red cloth stays red (the light-only target turns it orange-yellow,
the colour VACE invented) and the cast shadows of the vase and the bulldozer stay. **Use `--target_kind lum` as
the default RL-B target for depth-only clips.**

**RL-A2, DOT3D key + VACE 1.3B + direct fit (jobs 66726590 plaza, 66726591 kitchen; `<pair>/a2/`, grid of all
RL-A arms `<pair>/compare_a/grid_crop.jpg`).**

| pair | arm | local light in the frames (0-255) | share reached by the fit | Gaussians at position limit | change outside region (0-255) |
|---|---|---|---|---|---|
| kitchen | RL-A1 (DOT3D every frame) | 3.0 | 0.93 | 0.022 | 0.0001 |
| kitchen | RL-A2 (DOT3D key + VACE) | 4.0 | 0.51 | 0.147 | 0.0003 |
| plaza | RL-A1 | 4.9 | 0.96 | 0.016 | 0.003 |
| plaza | RL-A2 | 6.5 | 0.57 | - | 0.011 |

RL-A2 is worse than RL-A1 on both pairs. VACE does not carry DOT3D's look around the orbit: on the plaza the toy
stays as bright yellow as the naive paste, only a small contact shadow is added. Its frames also agree less with
each other, so only half of their light change reaches the fit and 15 % of the Gaussians end at their position
limit (2 % for RL-A1). **Verdict for RL-A: DOT3D on every frame + direct fit.** No video model is needed for the
object match; DOT3D's frames are consistent enough.

**Plaza keys (job 66726469, `usid_carton/bulldozer/keys/keys_v2.jpg`).** Both looks stay on the geometry (zoom
1.00): `dusk_b` edge match 0.84 (cool blue dusk), `sun_b` 0.59 (low warm sun, long shadows of the toy and the box).
The aligned keys are used as they are. Guidance 2.5 won again for both looks.

**RL-A3, VACE 14B on the old VF inputs + direct fit (clip in job 66726456, fit 66778267; `a3/`, kitchen only;
`compare_a/grid_crop.jpg`).** Local light in the frames 3.8, share reached 0.76, 15 % of the Gaussians at the
position limit, change outside the region 0.0003. It draws the clearest shadow of the bouquet on the mat of all
RL-A arms (the key's hard shadow is carried around the orbit, which the 1.3B model did not do). Its colour match
is weaker than DOT3D's. So on the kitchen: RL-A1 for the cleanest colour match, RL-A3 for the shadow. A3 needs a
normal-queue job (20 minutes to load the model, 11.5 minutes per clip).

**TC-Light install (2026-12-08, login node).** `/leonardo_work/IscrC_EditGS/si_envs/tc_light/`: `src/` (GitHub
`Linketic/TC-Light`, commit 176f355), `venv/` (uv, Python 3.10, torch 2.4.1+cu121, 5.9 GB), `models/` (IC-Light
`iclight_sd15_fc.safetensors` 1.7 GB, MemFlow 25 MB), `hf/` (realistic-vision-v51, safetensors parts only, 2.0 GB),
`install.sh` (the recipe). One fix was needed after the install: mediapipe 1.3.0 has no `mp.solutions`, which
`controlnet_aux` imports; pinned `mediapipe<0.10.22` (gives 0.10.21 and protobuf 4.25). gradio is left out.
The MemFlow `.pth` loads with `weights_only=True` (tensors only). Runs offline (`HF_HUB_OFFLINE=1`).
First GPU run (job 66726903) passed the relighting stage (81 frames at 1040x600) and stopped in the optical-flow
stage on a second missing package, `yacs` (not in TC-Light's requirements file). Installed, the flow model was
built on the login node as a check, job resubmitted (66727804). This is two small fixes beyond the "one attempt"
limit of the plan; the cost was 11 GPU minutes.

**RL-B with better generators, kitchen, look `evening_b` (jobs 66726456 14B clip, 66727804 TC-Light clip, 66728482
fits; `compare_evening_b/`).** Held-out frames, brightness-only target unless stated:

| arm | frames fitted / dropped | local light: clip / fit target (0-255) | share reached | tone-transfer share | edge match with start | Gaussians at position limit |
|---|---|---|---|---|---|---|
| tone only | 70 / 0 | 0.3 / 0.3 | - | 0.94 | 0.92 | 0.036 |
| depth-only VACE 1.3B, light-only target | 61 / 12 | 28.9 / 25.6 | 0.81 | 0.89 | 0.78 | 0.085 |
| depth-only VACE 14B | 66 / 5 | 24.5 / 18.3 | 0.90 | 0.96 | 0.81 | 0.043 |
| TC-Light, raw target | 70 / 0 | 17.3 / 17.3 | 0.93 | 0.93 | 0.87 | 0.168 |
| TC-Light | 70 / 0 | 17.3 / 14.0 | 0.92 | 0.94 | 0.96 | 0.021 |

1. **TC-Light + brightness-only target is the cleanest whole-scene relight.** No frame is dropped, the fit loses
   the least structure against its own target (edge match fit vs target 0.99; tone-only 0.97, VACE 14B 0.94,
   recomputed by the review), 92 % of the target's local light reaches held-out frames (12.9 of the clip's 17.3),
   and only 2 % of the Gaussians reach their position limit. In the pictures: a bright warm lamp look with light
   and shade on the table and the objects, sharp, no blotches, the scene's own colours.
2. **VACE 14B + brightness-only target is second and gives the stronger mood**: a darker evening with a pool of
   light on the table. 5 frames dropped, edge match 0.81. The raw 14B clip invents objects (a second bulldozer, a
   yellow cloth); the brightness-only target keeps them out of the fit.
3. TC-Light's raw frames recolour surfaces (the red cloth turns orange, the pink mat cream) and are over-bright:
   the raw target is not usable (17 % of the Gaussians at the limit), the brightness-only target is.
4. TC-Light: 81 frames at 1040x600 in 11 minutes on the debug queue, no key frame, no depth. Its look comes from
   the text prompt only, so it does not follow a Qwen key. VACE 14B: 20 minutes to load plus 11.5 minutes per clip.
5. VACE 1.3B with the fixed brightness-only target (job 66729881): local light in the target 22.6, share 0.80,
   edge match 0.78, 12 frames dropped. The 14B model is better on every column.

**VACE 14B, kitchen, look `sun_lo` (job 66729880; `compare_sun_lo/`).** Brightness-only target, held-out frames:

| arm | frames fitted / dropped | local light: clip / fit target (0-255) | share reached | edge match with start | Gaussians at position limit |
|---|---|---|---|---|---|
| tone only | 70 / 0 | 0.0 / 0.0 | - | 0.95 | 0.033 |
| depth-only VACE 1.3B | 39 / 36 | 39.6 / 32.2 | 0.71 (0.87 on the 5 accepted held-out frames) | 0.85 | 0.073 |
| depth-only VACE 14B | 65 / 5 | 41.6 / 35.0 | 0.85 | 0.85 | 0.055 |

**The strongest directional relight of the study.** Patches of low sun across the table with the soft shadows of
the vase and the bulldozer, on held-out frames too; far less blotchy than the 1.3B fit because 65 frames are fitted
instead of 39. Where the 1.3B model's frame is accepted its fit is as good (share 0.87 against 0.85): the big
model's gain is that its frames stay on the scene, not a better fit per frame. So for a look with cast shadows the recipe is: Qwen key (light-only version) ->
VACE 14B with depth control -> direct fit with the brightness-only target.

**RL-B on the plaza, look `dusk_b` (jobs 66727298 clips, 66728263 fits; `usid_carton/bulldozer/compare_dusk_b/`).**

| arm | frames fitted / dropped | local light in the clip (0-255) | share reached | tone-transfer share | edge match with start | Gaussians left unrelit |
|---|---|---|---|---|---|---|
| null clip | 71 / 0 | 6.9 | 0.82 | 0.95 | 0.41 | 0.014 |
| tone only | 71 / 0 | 0.0 | - | 1.00 | 0.91 | 0.014 |
| depth-only VACE 1.3B, brightness-only target | 24 / 54 | 8.3 | 0.22 | 0.74 | 0.88 | 0.270 |

For an overcast look the tone-only grade wins: it is clean and uniform, and such a look has no shadows to add
(local light of the clip 8.3, about what the null clip makes by itself). The depth-only clip repaints the pavement,
so the gate rejects 54 of 81 frames; 27 % of the Gaussians stay unrelit and the render shows a hard border between
the relit and the bright part of the plaza. The spiral path works (1.4 % unrelit with all frames).

**RL-B on the plaza, look `sun_b` (jobs 66728264 VACE fits, 66729069 TC-Light clip, 66729070 fit;
`usid_carton/bulldozer/compare_sun_b/`).** Brightness-only target, held-out frames:

| arm | frames fitted / dropped | local light: clip / fit target (0-255) | share reached | tone-transfer share | edge match with start | Gaussians left unrelit |
|---|---|---|---|---|---|---|
| tone only | 71 / 0 | 0.1 / 0.1 | - | 1.00 | 0.93 | 0.014 |
| depth-only VACE 1.3B | 7 / 74 | 26.5 / 23.6 | 0.23 | 0.48 | 0.77 | 0.518 |
| TC-Light | 71 / 0 | 7.5 / 6.7 | 0.96 | 1.01 | 0.97 | 0.014 |

1. Depth-only VACE 1.3B fails on the plaza: it draws the long shadows of the key but repaints the pavement (the
   tile pattern is gone) and lets the light fade to near dark along the path. 74 of 81 frames are rejected, half
   of the Gaussians stay unrelit.
2. TC-Light is clean (nothing rejected, edge match 0.97) but mild: a consistent warm tone, a warmer box, no cast
   shadows. Its local light (7.5) is about what the null clip makes with no relight (6.9). Its authors say it
   cannot do hard shadows; this confirms it.
3. **Open after wave 2: a hard, directional relight (long cast shadows) on the plaza.** The Qwen key shows it
   (`keys/sun_b.png`), nothing carries it around the path with the scene intact. This is the case for wave 3.

**Chain for the showcase (jobs 66778571 kitchen, 66778572 plaza; `<pair>/chain/`).** The whole-scene fits were
repeated from the DOT3D-matched scene (`a1/composite_fit.ply`) instead of the naive paste: kitchen low sun (VACE
14B clip) and evening lamp (TC-Light clip), plaza dusk (colour grade as a brightness-only target, `tone_lum`) and
warm sun (TC-Light clip). The brightness-only target is built from renders of the start scene, so the object keeps
its matched look. `chain/grid.jpg` and `chain/orbit.mp4` show the stages: target scene, object inserted, object
matched, two relit looks. Both chains are clean; the plaza one is the cleanest. One artefact: a dark patch on the
mat in a few kitchen low-sun frames.

**Review of 2026-12-09 (workflow wf_4830e80a-111, 3 reviewers, each finding checked by a second agent).** Confirmed
and fixed:
1. Held-out columns average all 10 held-out frames, also those whose generated frame the structure check rejected,
   and "dropped" counted those frames too (so fitted + held out + dropped could exceed the clip length). The table
   now prints "held out (of these rejected)" and the share on accepted held-out frames next to the end-to-end one
   (`rl_eval.accepted_held_out`; `rl_fit.py` stores `gate_ok` and a `held_out_accepted` block). Effect: the 1.3B
   shares 0.71 (kitchen sun), 0.22 (plaza dusk) are 0.87 and 0.59 on accepted frames; plaza sun has no accepted
   held-out frame. No verdict changes: the verdicts rest on frames fitted, Gaussians left unrelit and the pictures.
2. "Edge match with start" cannot exceed the target's own edge match, so a strong relight lowers it without any
   loss of structure. `rl_fit.py` now also stores fit vs target; the table prints both ("-" for older fits).
   Recomputed by the review for the evening look: fit vs target 0.99 TC-Light, 0.97 tone-only, 0.94 VACE 14B,
   0.92 VACE 1.3B; plaza sun: TC-Light 0.989, tone-only 0.991 (a tie).
3. The share of the local light is relative to the arm's own fit target, not to the generated clip (now said under
   the table).
4. Stale-file guards: the tone frames and the floor are rebuilt when the key or the clip is newer
   (`rl_s4.sh`). Nothing on disk was stale.
The four tables were rebuilt on the login node (`FITS=table NO_RENDER=1`). TC-Light frames were checked to line up
with the clip's cameras (target vs start edge match 0.96).

## 8. Open problems and next steps

- The plaza's light direction from the old probe points up from below the ground (unreliable). Do not reuse it.
- DOT3D runs with the T5 / CLIP / VAE of the on-disk FLUX.1-Fill-dev, not byte-identical to FLUX.1-schnell's
  (gated). The pictures are sane; a byte-exact check needs the schnell gate accepted once on Hugging Face.
- Waves 1 and 2 are done (2026-12-09), 6.5 GPU hours against 5.5 planned. Recipes that work:
  RL-A = DOT3D on every frame + direct fit; RL-B = Qwen key -> VACE 14B with depth -> brightness-only fit for looks
  with cast shadows, TC-Light -> brightness-only fit for soft looks, tone-only for overcast looks.
- Open: (1) hard cast shadows on the plaza (VACE 14B not tried there: needs a normal-queue job); (2) the 1.5-2 %
  depth drift of every RL-B fit (not caused by opacity); (3) DOT3D's weak shadow on the kitchen, where VACE 14B
  (RL-A3) draws it; (4) a controllable light direction (wave 3, DiffusionRenderer with an environment map).
- Wave 3 and any further normal-queue job need a new go from the user.
- Recap page of 2026-12-09: `output/relighting/report/index.html`, published privately at
  https://claude.ai/artifact/QzgXiMiu3H27sCKqz5Zesa (media made by `gaussian_wrapping/insertion/rl_report.py`).
  Draft reels (1920x1080, one orbit per stage with cross-fades, enlarged from 832x480 renders):
  `output/relighting/report/reel/reel_{kitchen,plaza}.mp4`.
- Prepared, not run (needs a go): `slurm/steps/rl_next.sh` = VACE 14B on the plaza sun look + DOT3D key carried by
  VACE 14B on the kitchen (`a2_14`), one normal-queue job of about 65 minutes.

## 9. Final recipe for the object match: DOT3D + colour-only fit (RL-A1c)

Decided by the user on 2026-12-09: the object match is final as "DOT3D on every frame, then a fit that trains only
colour", and it is the version to test on the BakerH scenes.

### What it does

1. Render 80 orbit frames of the scene with the object pasted in, plus the object's mask per frame.
2. DOT3D relights the object in every frame (same seed, empty prompt, 4 steps).
3. Fit the 3D scene to those frames. Only the colour of the object's Gaussians and of a shadow band on the ground
   is trained (the band may only darken). Position, size and opacity are not touched: `rl_fit.py --colour_only 1`
   stops with an error if any of them changed.
4. Render the comparison: target scene, naive paste, matched object (6 training views + orbit video).

### One command

```bash
PLACE=<placement folder> OUT=<results folder> bash scripts/dot3d_match.sh
```

It writes `OUT/clip_orbit/`, `OUT/dot3d/`, `OUT/a1c/`, `OUT/compare_a1c/` and `OUT/DOT3D_MATCH_REPORT.txt`.

- Stages: `check clip dot3d fit renders` (+ `report`, always written). A stage is skipped when its result is newer
  than what it was made from (placement -> clip -> DOT3D frames -> fit -> comparison). When a stage runs, the later
  ones run too, so a changed placement redoes everything. `FORCE=1` redoes every requested stage.
- Last line of the report: `DOT3D MATCH OK` (fit and comparison done and current), `DOT3D SMOKE OK`,
  `DOT3D MATCH PARTIAL: ...`, `DOT3D MATCH FAIL: <stage>`, or `DOT3D MATCH RUNNING` while it is going.
- `check` also encodes a four-frame test video, so a missing H.264 encoder stops the run before any GPU work.
- `LIMIT=8` is the smoke (DOT3D on 8 frames, no fit). `COLOUR_ONLY=0` gives the study's RL-A1 (`a1/`).

Leonardo: `RUNFILE=slurm/steps/rl_dot3d.sh PAIR=kitchen|plaza` (or `PLACE=... OUT=...`) through
`slurm/ins_run.sh`, from a snapshot that also holds `scripts/`.

### Colour-only against geometry-trainable (jobs 66792111 kitchen, 66792112 plaza; `<pair>/a1c/`, `compare_a1c/`)

Same DOT3D frames, same 1500 iterations. No frame rejected in any run.

| pair | fit | share of DOT3D's light change reached | LPIPS to the DOT3D frames (start -> fit) | depth drift | Gaussians at position limit | change outside the object + shadow (0-255) |
|---|---|---|---|---|---|---|
| kitchen, sunflower | RL-A1 (geometry trainable) | 0.93 | 0.039 -> 0.023 | 0.0003 | 0.022 | 0.0001 |
| kitchen, sunflower | **RL-A1c (colour only)** | **0.94** | 0.039 -> 0.025 | 0 | 0 | 0.0001 |
| plaza, bulldozer | RL-A1 (geometry trainable) | 0.96 | 0.081 -> 0.042 | 0.0004 | 0.016 | 0.0028 |
| plaza, bulldozer | **RL-A1c (colour only)** | **0.95** | 0.081 -> 0.048 | 0 | 0 | 0.0005 |

1. The two fits look the same in the grids (`compare_a1c/grid_crop.jpg`, last two columns) and reach the same
   share of the light change. The colour-only fit is a little farther from the DOT3D frames (LPIPS 0.025 against
   0.023, 0.048 against 0.042): the small detail DOT3D redraws inside the object is what the geometry used to follow.
2. Geometry change is exactly 0 (`fit.json` -> `geometry_max_change`), so the object's shape, the depth and every
   later edit that relies on the Gaussians' positions stay valid.
3. The fit takes about one minute for 1500 iterations; the whole run with existing DOT3D frames about 3 minutes.

### Weights

One folder, 32 GB, the same layout everywhere:
`pipeline_dot3d.py`, `LICENSE`, `README.md`, `image-mask/transformer/` (23.8 GB), `flux_parts/` (VAE, CLIP, T5 and
tokenizers from FLUX.1-Fill-dev, 9.5 GB, with `SOURCE.md`), `CHECKSUMS.sha256`.

- Leonardo: `/leonardo_work/IscrC_EditGS/weights/dot3d` (`flux_parts/` are links into the Hugging Face cache).
- OneDrive: `leonardo_ckpts/weights/dot3d`, uploaded and verified by `slurm/dot3d_upload.sh` (serial partition,
  no GPU; job 66791468). The link and the file list are in `docs/ONEDRIVE_CHECKPOINTS.md`.
- Licence: research use only (Inria licence in the folder; `flux_parts/` under the FLUX.1 [dev] non-commercial
  licence). Do not share the folder outside the project.

### BakerH VM: first run

1. `git pull` on branch `beags`, then `bash scripts/bakerh/link_adaptation.sh` if the `adaptation` links are missing.
   The push changes two files the VM has edited locally (`GLOSSARY.md`, `GWBEAGS.md`; both only get lines added at
   their end). If the pull refuses because of them:
   `git stash push GLOSSARY.md GWBEAGS.md && git pull && git stash pop`. Checked on Leonardo against the VM edits
   recorded on 2026-12-04 (`docs/WORKTREE_PATCH.diff`): the pop merges cleanly and keeps both sides.
2. Copy OneDrive `leonardo_ckpts/weights/dot3d` (with its sub-folders) to `<repo>/checkpoints/dot3d`. The link is in
   `docs/ONEDRIVE_CHECKPOINTS.md`.
3. `bash scripts/bakerh/dot3d_setup.sh` (add `VERIFY=1` once, to check the download). It builds `.venv-dot3d`
   (Python 3.11, torch 2.5.1 with CUDA 12.1, diffusers 0.39.0, transformers 4.57.6, and `imageio-ffmpeg`, whose
   ffmpeg has H.264: the VM has no system ffmpeg) and must end with `SETUP OK`. GPU memory:
   DOT3D peaks at 25.0 GB (832x480 frames; 34.7 GB with `TEXT_ONCE=0`), so the GPU needs more than 25 GB free.
4. Make a placement folder (CPU, numpy only):
   ```bash
   PY=.venv-bakerh/bin/python
   # cameras of the scene the object goes into, and of the scene the object was cut from
   $PY gaussian_wrapping/colmap_to_opencv_json.py -s <scene dir> --images images_1600 --out <work>/cams_target.json
   # scene JSON: {"name": "PCV", "ply": "<full-scene Gaussian PLY>", "cams": "<work>/cams_target.json"}
   # object JSON, written from the object-only PLY (for example the extraction's foreground PLY)
   $PY gaussian_wrapping/insertion/objects.py frame --ply <object-only.ply> --cams <cams of its own scene> \
       --out <work>/object.json --name blue_motor --src_scene TA_TURBINE --noun "blue motor"
   $PY gaussian_wrapping/insertion/place.py --target <work>/scene.json --asset <work>/object.json --scale 1.0 \
       --out <work>/place
   ```
   `--scale` is the size ratio between the two scenes' units: 1.0 when the object stays in its own scene, otherwise
   (metres per unit of the object's scene) / (metres per unit of the target scene), from the LiDAR metric reports.
   Look at `<work>/place/plane_maps.jpg` before going on.
5. Smoke, then the full run:
   ```bash
   PLACE=<work>/place LIMIT=8 bash scripts/bakerh/dot3d_match.sh     # look at <OUT>/dot3d_smoke/sheet.jpg
   PLACE=<work>/place bash scripts/bakerh/dot3d_match.sh             # report: <OUT>/DOT3D_MATCH_REPORT.txt
   ```
   `OUT` defaults to `output/relighting/insertion/<target>/<object name>` (the `--name` above). `GPU=<n>` picks
   the GPU (default 1). One run at a time: start the full run after the smoke has finished.

### What was checked on Leonardo, and what was not

- `place.py` with JSON files gives the same placement, byte for byte, as with the registry names (bulldozer on the
  plaza: `composite.ply` and `object_placed.ply` identical).
- `objects.py frame` against a stored object frame (bulldozer): up direction 4.0 degrees apart, centre 1.2 % of the
  object's size apart. `place.py` finds the support plane itself, so this is enough.
- `scripts/bakerh/dot3d_setup.sh` steps 1 to 3 ran on the login node and built the env with the versions above.
- That env on a Leonardo GPU (A100, 64 GB): the whole driver from an empty folder, bulldozer on the plaza, ended
  `DOT3D MATCH OK` in 8 min (job 66793676): 80 frames at 1.0 s each, peak GPU memory 25.0 GB, 0 frames rejected,
  share 0.95, change outside the object 0.0005, geometry change 0. Results in
  `output/smoke_tests/dot3d_match/usid_carton_bulldozer/`. DOT3D frames from this env differ from the Leonardo
  env's by 0.35 / 255 on average (largest single pixel 44): different torch version, same picture by eye.
- An independent review of everything in the push (4 reviewers, each finding checked by a second one) found 6 real
  defects, all fixed before the push: no video encoder on the VM (the fit would have crashed after the optimisation
  and before saving the PLY), the checksum list held its own temporary file, the default results folder was the
  same for every object JSON named `object.json`, finished stages were skipped even after the placement changed,
  the low-memory mode did not lower the peak, and the shared doc files would have carried other sessions' text.
- NOT checked: anything on real BakerH data. The scenes there are larger and were never used with `place.py`
  (placement search, orbit radius, object size in pixels). Expect to tune `place.py` flags on the first scene.

