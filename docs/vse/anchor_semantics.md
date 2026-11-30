# How to anchor already-edited Gaussians when they can move and densify

I read the code only: no jobs were submitted and no repo files were changed. Thresholds and weights not otherwise marked are starting points that have not been tested.

## VIDSplat in brief (the base for the recommended option)

VidSplat ([arXiv 2605.11424](https://arxiv.org/html/2605.11424)) is a training-free method for sparse-view reconstruction. It uses 2DGS with Wan2.1-I2V. Each round:
- It renders RGB and a hole mask from the current model, inpaints the holes with the video model, and **adds** the generated views to the training set. Views are added as `V^{t+1}=V^t ∪ V_gen` and are never rewritten.
- It keeps a trajectory only if its unseen-mask area lies in `[S_low, S_high]`.
- It generates 25% more frames than needed and drops that tail, because it hallucinates.
- It keeps 4 of every 16 frames.
- Generated views get a per-pixel confidence U, a Laplacian loss instead of photometric, and a normal prior. Monocular depth seeds new Gaussian centres.

What carries over to editing: the video only inpaints what the current 3D model cannot explain, and the 3D model is fit to a dataset that only grows. That is option A3 below. The paper does not give the arc lengths or the threshold values.

## Two facts from the code that shape the options

1. **Densify and prune recreate every `nn.Parameter`** (`scene/gaussian_model.py:1375,1380,1438,1443`).
   - The row-mask hooks registered in the `completion_gs.py:170` style are therefore lost at the first densify.
   - Row masks must zero `.grad` before every `step()` instead.
   - A split also deletes its parent (`gaussian_model.py:2152-2154`, `prune_filter`). A hard freeze must remove frozen rows from the densify selection and from every prune mask.
2. **There is a per-Gaussian side table that survives densification.** `register_extra(name, t, default_for_new="parent"|zeros)` (`gaussian_model.py:992-1019`) is pruned and extended together with the rows. Anchor confidence and age can live there.

## Comparison

| | A1 hard freeze | A2 soft L2 to a snapshot | A3 image-space anchor (dataset only grows) | A4 hybrid: A3 + mild A2 + geometry priors |
|---|---|---|---|---|
| Drift between windows | 0 on anchored parameters. **But new Gaussians placed in front still change the image.** Nothing penalises that occlusion. | Bounded only if the snapshot is never retaken. The same occlusion loophole applies. | Replayed targets catch occluders and recolouring in every stored view. Leftover drift shows up as blur where targets conflict. | Same as A3. A2 also damps drift seen from views between arcs. |
| Geometry change at window borders | No. The fix becomes a "skin" of new Gaussians over the old surface, which leaves seam ridges. | Yes, but the weight balance is fragile. | Yes. Everything is free and only the evidence decides. | Yes. A2 acts only on well-seen Gaussians. |
| Densify / prune | Both need special handling (frozen rows out of selection and out of prune masks). | Children must inherit confidence and age, but take **their own** birth position as the snapshot. Pulling them to the parent's centre would undo the split. | Standard GW densification, nothing changes. | Like A2, through `register_extra`. |
| What VACE gets as "keep" | Rendered coverage of frozen Gaussians. Simple. | The anchor confidence, rendered. | Per-pixel confidence derived from the replayed targets. | Like A3. |
| Loop closure | Two frozen ends that do not match, and only a thin free band to reconcile them. | Can relax. | The last arc's keep pixels already fit the first arc's targets, so VACE only fills the gap. | Like A3. |
| Main failure mode | Hallucinations and geometry fitted from a single view are frozen for good. A small arc gives a narrow baseline, so the frozen depth is weak. | Blur where views conflict. Weights depend on the scene. Occluders get through. | Conflicting targets give blur or ghosting. Floaters that only satisfy the orbit cameras. Training cost grows with the dataset. | Floaters, unless geometry priors are added (they are). |

## Recommendation: A4

**Dataset (the anchor)**
- The dataset holds the Qwen key view plus the frames accepted from each arc. Nothing in it is ever rewritten.
- Target pixels: K (keep) pixels are the model render pasted back. G (generate) pixels come from VACE. B (band) pixels get weight 0.25.
- K pixels therefore agree with the model when they enter the dataset. Conflicts can only come from G pixels.

**Which frames are accepted**
- Every 4th frame of the first 75% of each arc.
- Only frames with K share ≥ 0.5 that pass the semantic gate of the earlier plan.
- The tail of each arc is used for video consistency only, never for training.

**Arcs**
- 49 frames (VACE needs a frame count of the form 4n+1) over 20° of azimuth, which is 0.4° per frame.
- They start at a key view and reach 0.5 overlap with the neighbouring arc, in the G1NDiff style.
- Add ±5° of elevation and ±10% of radius as a sine over the arc, so the depth gets some baseline.

**Fit per window**
- 1500 iterations, all parameters.
- Sampling: 40% current arc, 50% uniform over older accepted frames, 10% the key view (key view loss ×4).
- Densify every 100 iterations from iteration 100 to 1000 with grad threshold 2e-4 (`arguments/__init__.py:100`), only for Gaussians visible in the current arc.
- Prune at opacity < 0.05.
- Set `f_rest` to 0, so colour does not change with view direction.

**Soft anchor (A2 part)**
- A Gaussian becomes "mature" when its confidence `c_g ≥ 0.5` in accepted frames from at least 2 windows.
- At that moment it gets a snapshot. The snapshot is never retaken.
- Loss: `0.1·c_g·[‖Δx‖²/s_snap² + (Δ opacity logit)² + ‖Δdc‖²]`, as a mean over mature Gaussians.
- Children inherit `c_g`. Their snapshot is their own birth values.

**Geometry priors** (these are what keep views off the orbit correct)
1. **Original-depth hinge** on one of the 279 train cameras every 4 iterations, with `D0` the original GW median depth:
   - `L = mean(relu(D0−D−τ_add)/D0) + mean(relu(D−D0−τ_rm)/D0)`
   - `τ_add = 0.03·D0` (about 9 cm at 3 m, enough for a snow layer), `τ_rm = 0.01·D0`, weight 0.05.
   - Only on pixels where the original alpha is > 0.9.
   - Inside the "change region", set `τ_add = 0.15·D0`. The change region is the voxels where MoGe depth of the key view, scale-aligned on K pixels, disagrees with `D0` by more than 5%.
2. **Free-space grid from the original model**: `build_free_grid` (`hollow/free_space.py:178`) with `margin_voxels=3`, minus the change region. Use `FreeSpacePrior` with `λ_fs = 1e-3` and `λ_free = 1` (the `hollow/schedule.py:31-32` defaults). This removes floaters seen from far views.
3. **MoGe normal loss** on accepted frames, weight 0.05 (the `mono_prior.py:113` machinery), plus GW's own depth-normal term (`train.py:467-511`).

**Keep mask for the next VACE pass**
- Per-Gaussian confidence `c_g` = votes on accepted pixels / `vis[:,4]`, from one pass per accepted frame (`ours.py:36-46`).
- Render `c_g` through `colors_precomp` and divide by alpha to get a per-pixel confidence C.
- Classes: K where C ≥ 0.7 and alpha ≥ 0.5; G where C ≤ 0.2; B otherwise.
- Remove from K any Gaussian whose alpha·T-weighted target residual is > 0.08. These are known conflicts.

**Final pass**
- 3000 iterations on all accepted frames with the same losses.
- Then compute the mesh colours (`depth_fusion.py:656`).

## Smoke test that can disprove this (GW env only, no VACE, one debug job)

**Conflict test:** use the existing `output/editing/vace/mip360_kitchen/orbit_1.3B/{w0,w1,w2}/frames` (each window is about 112° of the orbit). They drift down to 23 dB, so they are deliberately conflicting data.

**Procedure**
- Fit w0, then w1, then w2, for each arm A1-A4: 1500 iterations per window, about 2 min at the 79 ms/iteration of GW training. That is about 25 min for all four arms.

**Measurements**
1. Δ = drop in PSNR on w0's accepted frames between the end of the w0 fit and the end of w2.
2. On the 35 held-out cameras (every 8th): share of pixels with `|D−D0|/D0 > 5%` outside the change region.
3. Alpha mass inside the free grid.
4. Ratio of the colour gradient across the w0/w1 border to the gradient inside a window.

**Predictions**

| Arm | Δ | Held-out depth outliers | Seam ratio |
|---|---|---|---|
| A4 | ≤ 0.5 dB | ≤ 3% | ≤ 1.3 |
| A3 | ≤ 1 dB | more than A4 (floaters) | |
| A1 | = 0 | | ≥ 1.3 |

**A4 is disproved if** Δ > 1 dB, or held-out depth outliers are > 5%, or free-space mass is > 1%. In that case, hard-freeze only the key-view Gaussians (A1 restricted to the key view).

**Limitation:** snow barely changes geometry, so a geometry-adding edit (for example a new object) needs a second test.

## GLOSSARY.md entries to add (I am read-only)

- **A1-A4**: the anchor options above.
- **conflict test**: the smoke test above.
- **mature Gaussian**: a Gaussian that has a snapshot.
- **change region**: the voxels where the key-view depth disagrees with the original depth.

Sources: [VidSplat arXiv HTML](https://arxiv.org/html/2605.11424), [VidSplat PDF](https://arxiv.org/pdf/2605.11424)