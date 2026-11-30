# Handoff — GS-Atoms port + alpha supervision, ready for Tier C and the 10-scene run

Branch `beags`. Everything described as DONE is committed in `cdd2164` (2026-11-24 15:18, committed by
the user, not by this session). Read `CLAUDE.md` and `HANDOFF.md` first; this file only covers the
GS-Atoms / alpha work.

**Where this stands:** Tier A and Tier B are implemented and compile. Tier C (config + schedule) is
NOT started. Nothing has been trained with the new code. No GPU time has been spent on it.

---

## 1. Why this work exists

Three adversarially-checked investigations ran on 2026-11-19/20. They overturned several assumptions
that are still written in older notes, so trust this section over anything older.

**Refuted — do not repeat these claims:**

| claim | reality |
|---|---|
| "Gaussians are semi-transparent, median opacity 0.13–0.29" | That is `get_opacity_with_3D_filter`. **Raw stored opacity median is 0.97–1.00**, 64–91% above 0.9. The deficit is the mip filter coefficient `sqrt(prod(s²)/prod(s²+f²))`. |
| "Densification stops at 15000, nothing re-densifies" | A normal-field densifier runs at 22k/23k/24k/25k/26k on **44/44 scenes**, +5% each. The real gap is 26000→30000: pure pruning, −17% to −29%. |
| "3D-OVS is subpar because of resolution / view count" | 3D-OVS never trains at 4032px; it is clamped to 1600, same as LLFF. See the bilagrid bug below. |
| "AbsGS needs a CUDA port, half a day" | Already implemented and already on. `render_backward.cu:1054` writes `fabsf(.x)+fabsf(.y)`, `train.py:1060/1064` force `use_abs_grad_for_densification = True`. Every run so far used it. |
| "The smear is ours / Gaussian Wrapping's fault" | It is **3DGIC's**. Chroma ratio inside the hole vs surrounding pavement: 3DGIC 2.11, ours 0.92. Our hole is *less* colourful than the real pavement. |
| "Transmittance pruning or ≥85% space carving would clean up leftovers" | Both measured. The ≥85% carving rule over all 186 carton views deleted **26 of 1,934,817** Gaussians. `hollow/ledger.py:24 prune_unseen` already removed 1,776,518 on that scene; what remains below threshold has `unseen_mass_share 1.03e-05`. |

**The single biggest open problem, not yet fixed — the bilateral-grid colour bug.**

Training computes the photometric loss on the grid-graded render (`robust/losses.py:119-122`), while
eval, PLY export and the BEA-GS finetune all use the **raw** render. The three anti-drift regularisers
default to 0.0 and `slurm/common.sh` passes none of them (`robust/bilagrid.py:152` says so in its own
docstring).

Mean test PSNR at 30k and after fitting one scalar gain per image:

| dataset | raw | gain-corrected | Δ |
|---|---|---|---|
| 3D-OVS | 14.18 | 24.58 | **+10.40** |
| SPIn-NeRF | 14.70 | 23.61 | **+8.91** |
| LLFF | 21.60 | 25.36 | +3.76 |
| LERF | 23.10 | 24.20 | +1.10 |
| 360-USID | 25.29 | 26.24 | +0.96 |
| Mip-NeRF 360 | 27.52 | 28.21 | +0.69 |

`corr(identity_rms, 30k PSNR) = −0.948` over 43 scenes. **22 of 44 scenes affected**: all 10 3D-OVS,
all 10 SPIn-NeRF, plus `llff_horns` and `llff_trex`. The drift is a shared tone curve, not per-view
exposure (across-view gain std 0.005–0.022 against a 0.15 offset), so `--bilagrid_identity_weight` is
the term that catches it, not `--bilagrid_mean_weight`.

ArtiFixer consumes the **30k** export, which carries the drifted colours; the 33k finetune has been
accidentally repairing them (3D-OVS 13.99 → 26.29).

**Open problem 2 — the finetune erodes the object.** `occ` (weight 10), `sag` and `piv` all push object
opacity down and nothing pushes back. Measured on `spinnerf_7`, 30k → 33k: label-1 goes 17,740 Gaussians
at mean opacity 0.992 → 11,748 at 0.743, test IoU 0.837 → 0.086. `usid_carton` is untouched
(28,292 @ 0.959 → 26,397 @ 0.955). B10 below is the counter-force.

---

## 2. What is implemented (Tier A + B, all in `cdd2164`)

Defaults reproduce today's behaviour exactly: `optimizer_type=sparse_adam`, `opa_decay=1.0`,
`prune_contrib=False`, `opacity_reset=True`, `budget_cap=0`, `lambda_alpha=0.0`, `lambda_alpha_obj=0.0`.
A run that passes no new flag behaves as before.

| id | file | change |
|---|---|---|
| A2 | `utils/camera_utils.py:39` | `global_down = max(1.0, orig_w / args.resolution)` — `-r` is a cap, never upscales |
| A3 | `slurm/common.sh:9-10` | `GSATOMS` + `export PYTHONPATH=$GSATOMS` (was wiped empty) |
| B1 | `scene/gaussian_model.py` | `_row_state_{index,cat,replace,reset}` route per-row optimizer state through `atoms.host_state` at all three surgery sites; `_cat_parent_idx` lets newborns inherit `near_lr` |
| B2 | rasterizer | `vis` buffer `[P,4] → [P,5]`; channel 4 = `sum(alpha*T)` over **every** pixel (blend mass). Rebuilt 2026-11-24 14:00 |
| B3 | `train.py` | `render(..., vis=need_vis)`; gate = `vis[:,0] > 0`, cover = `atoms.cover_signal(vis[:,4], _opacity)`, read **once** and reused |
| B4 | `scene/gaussian_model.py` | `_build_sparse_optimizer`: `sparse_adam` \| `row_adam` \| `view_adam`. ViewAdam built **directly** (`make_view_adam` hardcodes `norm="geo"`), `norm="max"`, `view_groups={xyz,scaling,rotation}` |
| B5 | `train.py`, `beags_finetune.py` | step dispatches on optimizer type; `hollow.touched` union kept in every branch |
| B6 | `train.py` | `--opacity_reset` gate + `decay_opacity_` on gated rows while densifying |
| B7 | `train.py`, `gaussian_model.py` | `EpochPrune`; `keep` in `prune_points`, `grow` in `densification_postfix`; prune after densification + 3D-filter refresh |
| B8 | `scene/gaussian_model.py` | `current_budget` sqrt ramp + `_trim_to_budget` in **both radegs** densify paths, headroom recomputed between clone and split |
| B9 | `train.py` | `λ_alpha · (w·(1−α)).sum()/w.sum()`, `w = α > alpha_floor`, inserted before `hollow.loss` |
| B10 | `beags_finetune.py` | second pass `render_labels(..., mask=labels==k)`, `L1(alpha_obj, mask)` on masked views, object radii OR'd into the step mask |

### Guards added beyond the plan (keep them)

- **`--rasterizer ours` enforced** when any atom flag is on. `train.py` defaults to `radegs`, which has
  no `vis` buffer and no `"alpha"` key — this would otherwise be a `KeyError` deep in the loop.
- **Missing gs-atoms is fatal**, never a silent fallback to `SparseGaussianAdam`.
- **`--opa_decay` refuses `--use_unbounded_opacity`** — `decay_opacity_` assumes a sigmoid activation.
- **EpochPrune window floored at 250.** Train views span 17 (`llff_fern`) to 169 (`mip360_bicycle`);
  unfloored, fern would prune ~10× more often than bicycle.
- **The finetune sets `gaussians.epoch_prune = None`** — it inherits `training_setup`'s optimizer whether
  or not you wanted the atoms there.

### A bug that was made and fixed — re-check if you touch B8

The `_trim_to_budget` calls first landed in `densify_and_clone` / `densify_and_split` (the **stock**
non-radegs paths) because the anchor text appears in both variants. They are now in
`densify_and_split_radegs` and `densify_and_clone_radegs`. Verify with:

```bash
for ln in $(grep -n "_trim_to_budget(selected_pts_mask" gaussian_wrapping/scene/gaussian_model.py | cut -d: -f1); do
  awk -v L=$ln 'NR<=L && /^    def /{d=$0;n=NR} NR==L{print L" -> "n": "d}' gaussian_wrapping/scene/gaussian_model.py
done
```

Both hits must be inside `*_radegs`. The split path must score the **padded** abs-grad tensor, the clone
path the unpadded per-row norm.

---

## 3. What is left — Tier C

### C1. Two new YAML configs (the silent one)

`configs/normal_field/default_regular_densification.yaml` is on by default and **every iteration knob is
above 15000**: `start_iter 20_001`, `start_iter_densification 22_000`, `end_iter_densification 26_000`,
`start_iter_pruning 22_500`, `end_iter_pruning 22_505`. A 15K run prints `[INFO] Using Normal Field.`
and nothing ever fires. This costs more than PSNR — the normal field produces the **pivots the
multi-label PAM mesh extraction consumes**.

Create `default_regular_densification_15k.yaml` with the iteration knobs halved
(10_001 / 11_000 / 13_000 / `densify_every_n_iterations` 500 / 11_250 / 11_255), everything unitless
unchanged. Select with `--normal_field_config default_regular_densification_15k`.

Same for multiview: `configs/multiview/fast.yaml` has `start_multiview: 7000`; add `fast_15k.yaml` at
3500 and pass `--multiview_config fast_15k`.

### C2. Hollowing, rescaled

Verified in code: `schedule.py` `_active` is `iteration >= hollow_from`, and both `loss()` and
`after_step()` return immediately when inactive — **including the `finalize()` branch**, which sits
inside `after_step` after the guard. At `ITER=15000` with the 20000 default, `--hollow` is 100% inert.

```
15K: HOLLOW_ARGS="--hollow --hollow_from 10000 --entropy_from 12500 \
                  --prune_unseen_every 1000 --carve_every 2500 --free_grid_every 2500"
30K: HOLLOW_ARGS="--hollow --lambda_fs 0"
```

`lambda_fs 0` on the 30K arm: the free-space prior pushes density down over the AABB while B9 pushes
alpha up — opposed from iteration 20000 on. Zeroing it keeps the unseen/carve prunes and `finalize()`.
Do **not** set `hollow_from 30000`; that hits the `last_iteration` branch before any prune runs.
Leave hollow's own `--opacity_decay` at 0.0 — two decays compounding is a silent over-prune.

### C3. The silent LR trap

`position_lr_max_steps` defaults to `30_000` independently of `iterations`. A 15K run that omits
`--position_lr_max_steps 15000` stops the xyz LR decay halfway down the exponential (~1.6e-5 instead of
1.6e-6).

### C4. Remaining 15K horizon

`--densify_from_iter 250 --densify_until_iter 7500 --densification_interval 50` (halving the interval
keeps the event count at 145 either way), `--regularization_from_iter 3500`, `--warn_until_iter 1500`,
`FT_ITER=18000`.

### C5. The bilagrid fix — recommend doing this first

Add `--bilagrid_identity_weight` (non-zero) to `ROBUST_ARGS`. It is a flag, not code, and it is worth
more than every other change here on 2 of the 5 families in the run matrix. Value not yet chosen;
nothing in this work has measured one.

---

## 4. Run matrix (not yet launched)

`METHOD=gw_gsa` is **mandatory**. `gw_scene.sh:48` guards training with `has_iter "$T" "$ITER"`, and all
ten scenes already have `iteration_30000` under `gw_beags` — the four 30K scenes would skip `train.py`
entirely, run the new stages on the OLD model, and report success.

| scene | iters | `-r` | source → trained | train views | N at 30k | 2M cap bites |
|---|---|---|---|---|---|---|
| spinnerf_7 | 15K | 900 | 1008 → 900 | 52 | 0.83M | no |
| spinnerf_2 | 15K | 900 | 1008 → 900 | 52 | 1.16M | no |
| 3dovs_office_desk | 15K | 900 | 4032 → 900 | 23 | 0.83M | no |
| 3dovs_blue_sofa | 15K | 900 | 4032 → 900 | 26 | 1.03M | no |
| llff_fern | 15K | 900 | 4032 → 900 | 17 | 1.03M | no |
| llff_trex | 15K | 900 | 4032 → 900 | 48 | 0.54M | no |
| mip360_bicycle | 30K | 900 | 1237 → 900 | 169 | 4.65M | **−57%** |
| mip360_stump | 30K | 900 | 1245 → 900 | 109 | 3.81M | **−48%** |
| usid_sunflower | 30K | 900 | 960 → 900 | 163 | 1.14M | no |
| usid_plant | 30K | 900 | 960 → 900 | 161 | 3.14M | **−36%** |

Mip-NeRF 360 is **not** 779px — only `kitchen` is. `bicycle` 1237, `stump` 1245, `garden` 1297.

Estimated **6–9 GPU-h** end to end, worst single job ~1.2 h against a 14 h wall limit. Not included:
ViewAdam is pure PyTorch replacing a fused CUDA kernel — could add 10–20% on a 2M-row scene. The smoke
run settles it.

### Launch blocks

`GW_TRAIN_ARGS` uses `${VAR-"default"}`, so an override **replaces** the whole recipe string. Restated
in full. `REMOVE=1`, `OCC_SOURCE=points`, `MASK_SOURCE=provided` stay at their defaults.

```bash
# A) 15K families, 6 scenes
export METHOD=gw_gsa MESH=0 ITER=15000 FT_ITER=18000
export GW_TRAIN_ARGS="--rasterizer ours --feature_dc_lr 0.0013 --feature_rest_lr 0.00011 --data_device cpu -r 900 \
  --N_max_gaussians 6000000 --budget_cap 2000000 --position_lr_max_steps 15000 --densify_from_iter 250 \
  --densify_until_iter 7500 --densification_interval 50 --no-opacity_reset --opa_decay 0.998 \
  --prune_contrib --contrib_min 0.01 --prune_untouched --epoch_prune_until_iter 7500 \
  --optimizer_type view_adam --view_norm max --gate_threshold 0 --lambda_alpha 0.01 --alpha_floor 0.05 \
  --regularization_from_iter 3500 --warn_until_iter 1500 \
  --normal_field_config default_regular_densification_15k --multiview_config fast_15k"
export ROBUST_ARGS="--no-exposure_compensation --appearance bilagrid"
export HOLLOW_ARGS="--hollow --hollow_from 10000 --entropy_from 12500 --prune_unseen_every 1000 \
  --carve_every 2500 --free_grid_every 2500"
export FT_ARGS="--lambda_alpha_obj 2.5"
SUBMIT=1 bash slurm/launch_all_scenes.sh spinnerf_7 spinnerf_2 3dovs_office_desk 3dovs_blue_sofa llff_fern llff_trex

# B) 30K families, 4 scenes
export METHOD=gw_gsa MESH=0 ITER=30000 FT_ITER=33000
export GW_TRAIN_ARGS="--rasterizer ours --feature_dc_lr 0.0013 --feature_rest_lr 0.00011 --data_device cpu -r 900 \
  --N_max_gaussians 6000000 --budget_cap 2000000 --no-opacity_reset --opa_decay 0.999 \
  --prune_contrib --contrib_min 0.01 --prune_untouched --epoch_prune_until_iter 15000 \
  --optimizer_type view_adam --view_norm max --gate_threshold 0 --lambda_alpha 0.01 --alpha_floor 0.05"
export ROBUST_ARGS="--no-exposure_compensation --appearance bilagrid"
export HOLLOW_ARGS="--hollow --lambda_fs 0"
export FT_ARGS="--lambda_alpha_obj 2.5"
SUBMIT=1 bash slurm/launch_all_scenes.sh mip360_bicycle mip360_stump usid_sunflower usid_plant
```

Drop `SUBMIT=1` for a dry run. **Two flags in these blocks are unverified**: `--no-opacity_reset` depends
on how `ParamGroup` renders a bool (check whether it emits `--no-X` or needs `--opacity_reset False`),
and `FT_ARGS` is only useful if `gw_scene.sh` forwards it to `beags_finetune.py` — confirm at
`gw_scene.sh:120`.

---

## 5. Do this before the batch

1. **`test_visibility.py` on a GPU.** The rasterizer was rebuilt but the test has **not** been run.
   Channel 4 is compiled and unverified. Confirm `vis` is `(N,5)`, channel 4 > 0 where a Gaussian
   blends, and channels 0–3 unchanged against the old values.
2. **Smoke two scenes** on the debug QoS (`slurm/gw_smoke.sh`): `llff_fern` (15K, cheapest, heaviest
   object share) and `mip360_bicycle` (30K, where the cap and the untouched prune both bind).
3. **Time ViewAdam** against `sparse_adam` on one scene — pure PyTorch vs a fused kernel.

### What to check in the output, given the three renders must all be good

| signal | where | what is wrong if it moves |
|---|---|---|
| `n_gaussians`, `opacity_median` | `Stats:` line in the train log | three count-reducing changes (B6/B7/B8) land at once |
| `[epoch-prune] window N steps: K of M rows` | train log | K large on `bicycle` = the `untouched` rule sweeping too hard |
| test PSNR | `beags/results.json` | the bilagrid bug still dominates unless C5 is applied |
| label IoU, 30k vs 33k | `beags/beags/metrics_33000.json` | B10 should stop the `spinnerf_7`-style collapse |
| `hole_alpha` | `hollow_metrics_33000.json` | **should stay LOW** — low hole alpha *is* the clean removal. If B9 raises it, the alpha prior is filling the hole we need to inpaint |
| sky on `bicycle`/`stump` | label_0 renders | B9 without the `alpha_floor` guard grows sky sheets |

### Known risk the checkers flagged

B6 (decay), B7 (untouched prune) and B8 (2M cap) are three independent count-reducing changes in one
round; a regression will not be attributable. The cap binds on only 3 of 10 scenes, so it is also the
least measured. Staging B8 as its own arm costs one extra pass over `bicycle`, `stump`, `plant` and
makes the result readable. **This was offered to the user and not yet decided.**

---

## 6. Standing project rules that apply here

- GPU budget: smoke first, **ask before launching full runs**.
- Outputs flat: `output/<method>/<scene>/<mode>`. A dataset-grouped **symlink view** exists at
  `output/recon/by_dataset/<Dataset>/<scene>` — symlinks only; the real directories were not moved, because
  every `cfg_args` stores `model_path='output/recon/gw_beags/<scene>/<mode>'` and a move needs those rewritten
  across 44 models plus `index.json` and the launcher. The user asked for a real move; it is still
  pending and should be done when nothing is reading the tree.
- Show results as renders (≥5 views, label 0 and label 1 alone), not only PLYs.
- Images always `--data_device cpu`.
- Commit or push only when asked.

---

## 7. Results 2026-11-26 (30k, spinnerf_7 + kitchen, on top of `gw_beags_v2`)

Fixes needed before anything ran: the rasterizer's vis check said (P,4) while the kernels write 5 per Gaussian
(`rasterize_points.cu:118`); `ParamGroup` had no `--no-X` for True-default bools (`--no-opacity_reset` did not
parse); B6/B7 used a stale gate after densification. B7 also needs `--epoch_prune_from_iter 500
--epoch_prune_max_frac 0.1`: in the first ~500 its a few large blobs occlude ~all rows and the bare rule pruned 99.9 %.

| arm (spinnerf_7) | PSNR GW 30k | PSNR after BEA-GS | LPIPS after | IoU after |
|---|---|---|---|---|
| v2 | 23.37 | 25.73 | 0.162 | 0.989 |
| no reset, nothing instead | 21.61 | 25.82 | 0.153 | 0.989 |
| B6 (no reset + decay 0.999) | **20.30** | 25.56 | 0.173 | 0.989 |
| B7 (guarded) | 21.79 | 25.72 | 0.162 | 0.989 |
| B9 | 23.60 | 25.66 | 0.166 | 0.989 |
| B6+B7+B8+B9 | 20.38 | 25.53 | 0.199 | 0.989 |

kitchen: v2 29.63 / 29.39 (IoU 0.976); no reset 28.73 / 29.13 with **IoU 0.877** (252k object Gaussians vs 193k,
smoky floaters after BEA-GS); B6 29.25 / 28.82; B6+B7+B8+B9 29.82 / 29.15.
B4 ViewAdam (2000-it arms only): -3..4 dB, opacity rises so fast that densification stalls at ~30k Gaussians.

Verdict: B6 is the spinnerf_7 -3 dB; removing the reset without a replacement costs kitchen's object IoU; B7 costs
1.6 dB at GW; B9 is neutral. Keep the stock opacity reset; none of B4/B6/B7/B8 enters the pipeline.
