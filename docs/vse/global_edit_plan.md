# Global 3D edit plan: geometry decides, the fit fuses, a generator fills only what nobody saw (2026-11-27)

Workflow wf_879dca46-6d6: ArtiFixer code read, VSE decomposition, literature, three designs (minimal / fixer-centric / geometry-first), judge, critique. User principles: no colour-only fits; what needs editing is decided by GEOMETRY (G1NDiff-style reprojection), not by rendered alpha. Part 1 = the judged plan; Part 2 = the critique, which corrects it (read both; the critique's "three highest-value changes" are the agreed next steps). Part 3 = the three designs.

---

# Part 1. Plan

| Design | Elegance | Clean 360 | Geometric correctness | Cost / feasibility | Risk (10 = safe) | Code reuse | Total |
|---|---|---|---|---|---|---|---|
| Minimal (VACE stays, ArtiFixer only fills) | 5 | 6 | 8 | 8 | 7 | 9 | 43 |
| Fixer-centric (ArtiFixer replaces VACE) | 9 | 6 | 7 | 7 | 4 | 6 | 39 |
| Geometry-first (fit is the only 3D; target sources interchangeable) | 7 | 7 | 9 | 7 | 7 | 8 | 45 |

The geometry-first design is the backbone. I grafted on the one-generator end state from the fixer-centric design, but only after a head-to-head test. From the minimal design I took the cheapest-first ladder, the raw-alpha baseline arm and the "never clean renders" rule. I also added three fixes. I found the need for them in `vse_s3.py`, and none of the three designs covers them (section 6, items a-c).

# Global edit plan: geometry decides, the fit fuses, a generator fills only what nobody saw

## 1. The idea in 6 lines
1. The state of the edit is one set E: every accepted edited image (Qwen keys and accepted frames), each with its pose and a reliable depth.
2. For any camera, C_E (edited-coverage map) = 1 where the pixel's surface point, taken from the reliable geometry, is seen by some image in E after a depth test. Rendered alpha never decides anything.
3. Where C_E = 1, the target is the reprojected edited colour. This needs no generator. It also corrects streaks, because a streak cannot survive a target that shows snow there.
4. Where C_E = 0, a generator fills the pixels. That is RC-ArtiFixer: RGB = the warp of E, opacity = eroded C_E, references = images from E. VACE stays only until a head-to-head test decides.
5. The constrained GW fit is the only place that builds 3D. Geometry is constrained, never frozen: trust region, shape-aware growth, free-space teacher.
6. Repeat in G1NDiff stages: extend coverage to 0.5, then fill to 0.9, then clean up residuals. Add a Qwen key only where a sector stalls below 0.5.

## 2. What each part does
- **Qwen-Image-Edit** decides what the edit is. It is the only source of edit meaning. It runs at K0 now, and later at 1-2 more keys where C_E stays at or below 0.5.
- **Reliable geometry** decides what still needs editing:
  - D0 = depth of the original 244-view GW (`--camera_zfar 1e4`);
  - inside S, use `vse_geom.edit_aware_depth`;
  - the fitted model's depth is never used here, because it carries the streaks.
- **`vse_masks.warp_multi`** builds C_E and the warped colour. It does the z-buffer, depth agreement, stretch and backward checks, which is G1NDiff's reprojection. A pixel that is seen but stretched counts as uncovered, so it gets regenerated sharp.
- **RC-ArtiFixer-1.3B** fills C_E = 0 pixels:
  - posed edited references through PRoPE;
  - auto-regressive over long paths;
  - about 13-15 GB, so it fits next to GW.
  - It does not decide what to edit, does not invent the edit, and has no depth output.
- **VACE-1.3B** is the fallback generator. Its masks come from the same C_E. It is kept until rung 4 decides between the two generators. Its only advantage is depth-hole conditioning.
- **MoGe-2** gives the geometry of generated pixels (differential depth), and it gates layout drift.
- **The constrained GW fit** is the only 3D fusion. It replaces ArtiFixer3D, which would be a fresh 3DGRUT that throws away GW geometry, the mesh, the teacher and the trust structure.
- **The free-space teacher** (L_fs, L_front, veto, edit-aware bar) guards against layout drift in generated pixels, because ArtiFixer has no depth input.

### Is the opacity substitution in distribution? (checked in the ArtiFixer code)
- **What the opacity really is.** It is not an image condition. It is the latent start weight: `latent = render*maxpool_{4x8x8}(op) + noise*(1-op)` (`pipeline_base.py:102-116`). It is also added as a per-pixel feature (`transformer.py:767-768`).
- **What the model learned:**
  - op = 1: correct this render toward the references (deterministic bridge);
  - op = 0 with black RGB: generate. This mode is well trained: empty black 3DGRUT background, zeroed last-k frames, and 10% of clips with the render dropped.
- **Our feed matches those two modes:**
  - covered: warped edited colour, op = 1;
  - uncovered: black, op = 0.
  - Raw GW alpha would be wrong. The kitchen is enclosed (probe alpha 0.9995), so the model would start from the unedited, streaky render and only "clean" it.
- **Remaining risks:**
  - the max-pool lets one covered pixel keep a whole cell. Fix: erode C_E by 16 px, intersect per 4-frame × 8×8 latent cell, and remove pieces smaller than one 16×16 patch;
  - black can seep through the VAE;
  - thin slivers of uncovered pixels were never seen in training;
  - edited references are less mutually consistent than real photos.
- No ArtiFixer code change is needed. These are PNG inputs to the `reconstructed_colmap` split. `artifixer_gs/removal.py:511` is the precedent.

## 3. Pipeline stages
**Stage 0 — reliable geometry (once).**
- Cache D0 at the orbit cameras, the held-out cameras and the probes.
- Inside S, use edit-aware depth.
- Each image in E stores the depth it is warped with: D0 outside S, edit-aware depth inside S. MoGe differential depth is used only inside Cg/S.

**Stage 1 — key.**
- K0 already exists.
- Key fit with the batch-1 shape rules.
- No needle locking at the end of the key fit (R4).

**Stage 2 — C_E and warp targets (no generator).**
- For every camera, run `warp_multi` from E onto D_tgt from stage 0.
- Turn off the fitted-alpha gate: `a_min=0`, with D0 validity (finite, inside the far plane) as the only surface test.
- Outputs: C_E, the warped colour, the coverage share, and the seen map.

**Stage 3 — generate where C_E = 0 (RC-ArtiFixer; VACE until rung 4).**
- Paths are chosen by uncovered share in [3%, 40%]. Generate 25% extra and drop the tail.
- Each path starts next to covered frames: propagate.py frontier, 7-frame chunks.
- Inputs for each chunk:
  - RGB, opacity and references are recomputed from the growing E in every round;
  - references: at most 12 images from E, ranked by how much of the chunk's C_E they supply;
  - clip frame 0 = the nearest image in E, with op = 1 (it becomes the KV sink);
  - caption.h5 = an 80-100-word caption of the edited K0.
- After generation: paste back on C_E, then MoGe differential depth.

**Stage 4 — accept gate (per frame).**
- Kept-pixel PSNR before paste ≥ 33 dB.
- Seam ≤ 0.6.
- Edit strength (DINO to K0) ≥ 0.74× the anchor's. This catches fading toward the original look.
- MoGe-vs-D0 disagreement outside S below the sigma band, which catches layout drift.
- A frame joins E only after it passes, and only if the refit agrees with it (EditCast3D-style render-vs-target score).

**Stage 5 — constrained GW fit.**
- **Anchors** (Qwen keys): full L1 + SSIM.
- **Generated pixels:** L1 + LPIPS. The weight ramps up and back down GenFusion-style, scaled by confidence (depth agreement × stretch).
- **Covered pixels of every camera with a target:** the warped colour at a small weight `w_k` (`gen_weight_map(w_k=0.25)` exists). This is change (a) below. It is what removes view-dependent streaks.
- **Geometry is constrained, never frozen:**
  - a trust region replaces binary lockout: each row gets a cumulative displacement and rotation budget that shrinks with its αT mass, so no row is colour-only;
  - shape-aware growth: birth clamp, no re-split of fresh children, anisotropy and pixel-size caps;
  - new rows only in S, or where target depth disagrees with D0; seeded as surfels on the mesh;
  - edit-aware L_fs / L_front / veto;
  - a final consolidation phase on replay targets.
- X1 stays off.

**Stage 6 — repeat (G1NDiff).**
- Stage I: grow coverage to 0.5. Add a Qwen key, with K0 as reference, in any sector that stalls.
- Stage II: fill to 0.9.
- Stage III: render the fit everywhere. Where C_E = 1 and render-vs-warp residual is high, add a warp target (no generator). Where C_E = 0, re-target with RC-ArtiFixer. Then a short refit.
- ArtiFixer3D+ is used only as a display arm, never as a 3D step.

## 4. Smoke ladder from where we are now
S3 has passed. Batch-1 (birth log, birth ratio clamp, resplit grace, anisotropy hinge + prune, leave-one-arc-out, streak metrics) is being implemented. Every rung shows at least 5 views as renders with titled grid columns. All GPU rungs run on debug QoS.

| Rung | Test | Pass bar | Cost | Decision it unlocks |
|---|---|---|---|---|
| 0 | C_E from K0 + S3 accepted frames on D0 / edit-aware depth, at the fan, held-out and probe cameras; overlay on the S3 fan renders | K0 self-coverage ≥ 0.98; C_E falls smoothly with angle; ≥ 80% of S3 streak pixels (streak metric) fall in C_E = 0 **or** in C_E = 1 with a high render-vs-warp residual; latent-aligned, no slivers | 1 debug job, about 10 min (renders D0 at the orbit cameras); rest on CPU | Whether streaks are a supervision gap (covered) or uncovered territory. Fixes the erosion and cell rules. |
| 1 | Batch-1 fan-fit arms + eval (already queued by the other workflow) | key drop ≤ 0.5 dB; needle mass ≤ 50% of the S3 fan; held-out high-frequency ratio ≤ 1.2× original; L_fs edit bar not worse than S3 | 4 arms + eval, about 1-1.5 debug jobs | Which shape rules become the default before any new targets are added |
| 2 | Warp-only targets (no generator): best rung-1 arm + covered pixels of held-out cameras and probes as targets. Arms: `w_k` 0 / 0.25, and K colour = warp / render | streak score in covered pixels at far cameras down ≥ 50%; key drop ≤ 0.5 dB; L_fs ≤ bar; no visible warp blur on K0 | 1 debug job, about 20 min | The `w_k` value and the K colour source. How much of the streak problem is solved without any generator. |
| 3 | First ArtiFixer run on GW output: one H+ arc + 2 uncovered segments, model loaded once. Arms: raw GW render + alpha / RC / RC + key as frame 0 / (spare time) 16:9 crop and `--render_diagnostics` | raw arm keeps streaks and the unedited look (confirms the mechanism); RC: kept PSNR ≥ 33 dB before paste, black seep < 0.5% of pixels, seam ≤ 0.6, edit-strength ratio ≥ 0.74, no outdoor or forest content | 1 debug job: about 2 min load + about 1 min per clip; peak about 15 GB | Whether ArtiFixer works zero-shot as a generator. If it fails, keep VACE and consider a coverage-as-opacity LoRA. |
| 4 | RC-ArtiFixer vs VACE on the same H+ arc, each followed by the same fit, scored with leave-one-arc-out on G pixels | ArtiFixer G-pixel PSNR / LPIPS ≥ VACE's; MoGe-vs-D0 disagreement in G ≤ VACE's; DINO-vs-angle not worse | 1-2 debug jobs | Single generator (drop VACE, chaining and the meeting arc) or VACE kept near the keys |
| 5 | One full round on the uncovered held-out cameras: generate, gate, refit | streak score at uncovered probes down ≥ 50%; key drop ≤ 0.5 dB; L_fs ≤ bar; no fading below 0.74; needle mass not growing over the round | 1 debug job, about 25 min | Whether the loop converges; the number of keys needed |
| 6 | Full-360 G1NDiff stages (2-3 keys about 120° apart) | coverage ≥ 0.9 on the orbit and the probes; all the bars above | about 5-6 debug jobs, about 2.5 GPU-h (estimate) | **Ask the user first.** Also ask before any 14B arm. |

SLURM account: `gw_artifixer.sh` and CLAUDE.md use IscrC_ESGS, but the user's memory says IscrC_P2R-GS. Confirm before the first sbatch.

**Code needed before rung 3** (about 1-1.5 days, with CPU tests):
1. A C_E builder: D0 / edit-aware depth source, alpha gate off, erosion and latent-cell rules. It wraps `vse_masks`.
2. A coverage-split writer for ArtiFixer: renders, opacity, transforms with the anchors at GW poses, selected indices, caption.h5. It reuses `artifixer_gs`.
3. A propagate variant that recomputes inputs and references from E in every round.
4. Ingestion of the generated frames into the `vse_s3` target path, with the accept gate.
5. A debug slurm script in the artifixer env.

The trust region is a separate fit change. It is needed before rung 5.

## 5. Open questions only a GPU test can answer
- Does zero-shot ArtiFixer respect black + op = 0 inside a mostly covered frame at 4 steps, or does it leak the covered content or the black?
- Does the snow survive far from the anchors, without CFG and with a weak caption? Or does it fade toward the original look, as VidEdit3D reports?
- How much does the layout drift in G without depth conditioning, and do L_fs + the MoGe gate hold it?
- How does ArtiFixer reconcile Qwen-edited references that only roughly agree (K0 snow vs a second key's snow)?
- Does a warp target at `w_k` > 0 remove view-dependent streaks without blurring the key or dropping it by more than 0.5 dB?
- Does the trust region re-trigger the X1-style key drop? Start with tight budgets.
- Does the 1.5 → 1.73 aspect squeeze hurt? (16:9 crop arm.)
- Peak memory of ArtiFixer and GW in one job on an A100-64GB.
- How many Qwen keys does a full 360 need?

## 6. What we drop from the current VSE plan, and why
- **(a) `--w_seen 0` as the default for covered pixels of generated frames.** I found this in `vse_s3.py`. Streaks are view-dependent: a needle can look right from K0 and wrong from frame F. If F's covered pixels get weight 0, nothing ever corrects the needle from F's direction. It becomes an arm in rung 2, against `w_k` = 0.25.
- **(b) Fitted-model depth and alpha as warp inputs.** I found this in `vse_s3.py`. Today `vse_s3.py:920-937` warps onto `D1, A1` rendered from the current fitted model `g`, and the key source depth is `depth_of(ctx, ctx.key, g)` (:1266, :2062). That is the streaky geometry deciding coverage. It is replaced by D0 / edit-aware depth.
- **(c) `--k_colour render` as the default kept colour.** I found this in `vse_s3.py`. Today it is the default (`vse_s3.py:226`): K targets are the model's own render, so a streak in K supervises itself. The warp becomes the default K colour, unless rung 2 shows a key drop; `render` stays as an arm.
- **Every alpha-based "what to edit" gate:**
  - alpha `cov` for next-key and fill selection (VSE_PLAN §1b, step 10);
  - `a_min=0.5` on the target alpha (`vse_masks.py:548`);
  - `k_alpha` in `kgb_classes` / `warp_classes`.
  - Reason: the kitchen is opaque everywhere, so alpha cannot tell edited from unedited. Streaks are opaque too.
- **The αT ratio as "the Gaussians the edit owns" (Q0).** A geometric Q0 replaces it: centre z-visible in the key, depth agreement, footprint ≥ 4 px. It starts as an arm. αT mass stays only as a data weight for the trust region.
- **Binary lockout (76% of rows colour-only).** Replaced by the trust region, because the user's rule is to constrain geometry, never freeze it.
- **X1 and the per-step R5 clip.** X1 cost 1.5-9 dB. The per-step clip binds only the normal axis.
- **VACE chaining (C1), the meeting arc and the VACE fill pass, if rung 4 passes.** One auto-regressive rollout with posed fixed references replaces them. Fewer fits also means fewer needle generations.
- **S4 as a fixed second-key step.** Keys are now added only where C_E stalls at or below 0.5.
- **ArtiFixer3D, and ArtiFixer3D+ as a 3D step.** ArtiFixer3D is a fresh 3DGRUT that discards GW geometry and the locks. ArtiFixer3D+ does not change the 3D model.
- **Running ArtiFixer to "clean renders" on raw alpha.** It would keep exactly the streaks we want removed.

### Glossary entries to add to /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/GLOSSARY.md (I made no edits)
- **E (edited set):** all accepted edited images (Qwen keys and accepted generated frames), each with its pose and reliable depth.
- **C_E (edited-coverage map):** per pixel, 1 where the surface point from reliable depth (D0, or edit-aware depth inside S) is seen by an image in E after a depth test (`warp_multi` valid); 0 elsewhere. It replaces alpha in every "what to edit" decision.
- **RC-ArtiFixer:** ArtiFixer fed with RGB = warp of E (black where uncovered), opacity = eroded C_E, and references from E.
- **Warp-only targets:** covered pixels of extra cameras supervised with the reprojected edited colour at weight `w_k`, with no generator involved.
- **Trust region (graded unlock):** a per-row cumulative geometry budget that shrinks with αT mass. It replaces binary lockout.
- **Rung 0-6 (global-edit smoke ladder):** the steps in section 4. Kept in plain words to avoid a clash with the constrained-fit proposal's R0-R7 and with VSE's S0-S4.

Files checked for this plan: `gaussian_wrapping/beags/vse_masks.py` (warp_key :451/:548, warp_multi :588, warp_classes :622, gen_weight_map :717) and `gaussian_wrapping/vse_s3.py` (:226, :920-937, :1266, :2062). No repo edits and no jobs.

---

# Part 2. Critique

CRITIQUE OF THE GLOBAL-EDIT PLAN (read-only; no edits, no jobs)

## Checked and correct
- Mixing step: `pipeline_base.py:102-116`. On the first chunk, frame 0's opacity is repeated 3x (`:103-105`). Re-noising uses the same mix (`kv_cache_pipeline.py:305-315`). Opacity is added as a feature (`transformer.py:767-768`).
- Training dropout: the whole frame is zeroed with op=0, or the last k frames get black RGB with op=0 (`trainer_base.py:191-206`). The 3DGRUT background is black (`base_gs.yaml:75-77`).
- The dataset reads opacity from a PNG folder (`reconstructed_colmap_eval.py:376-378`). Anchor images can come from any `file_path` (`:371-374`).
- `vse_s3.py:226` (`k_colour` default `render`) and `:920-937` (warp onto D1/A1 of the fitted model g) are as stated. So is `:2062` (source depth comes from the fan model).
- The SLURM account mismatch is real: `gw_artifixer.sh:3` uses IscrC_ESGS, but memory says IscrC_P2R-GS.

## Errors, with corrections
1. **Item 6(a) misreads `--w_seen 0`.**
   - `gen_weight_map` (`vse_masks.py:717-733`) gives K (warp-valid) pixels `w_k=0.25` already. `w_seen` only zeroes B and G pixels that are seen but carry VACE colour. Their stored target is then the anchor render.
   - It was the measured fix for the key drop: s2 1.95 dB → warp_seen0 1.03 / render_seen0 1.10 dB (`vse_s3.py:30-41`, job 65319251). It also follows G1NDiff: a pixel an edited image sees must never take generated colour.
   - So "covered pixels get weight 0, nothing corrects the needle from F" is wrong for K pixels. Rung 2's "`w_k` 0 / 0.25" arm is moot, because 0.25 is already the default.
   - **The real gap:** seen-but-not-valid pixels (stretched pixels and the B ring) target the anchor render, not the edited colour. Correction: give these pixels the edited colour, backward-sampled from E, at weight `w_k`. Keep `w_seen 0` for generated colour.
2. **Item 6(c) needs no new arm.**
   - The same job already measured warp K colour: drop 1.03 dB vs 1.10 for render. Flip the default to `warp` now and keep `render` as a regression check.
3. **"The fitted model's depth is never used" contradicts the inside-S depth.**
   - `vse_geom.edit_aware_depth` (`vse_geom.py:508-521`) is `min(D0, D_anc)`, and D_anc is the fitted anchor model's depth. Key-born needles (34%) inside S therefore enter C_E.
   - Correction: inside S use the key's MoGe differential depth D_hat, which is not a fitted depth. If that is not possible, state the exception and min-pool D_anc first.
4. **"Alpha gate off (`a_min=0`)" is close to a no-op.**
   - The TeacherCache D0 is already 0 where A0 < 0.5 (`vse_geom.py:17`), and `agree` requires `D_tgt > 0` (`vse_masks.py:519`). The gate on the original model's alpha stays implicitly, which is harmless.
   - The actual code change is one line: pass the D0/A0 that `render_arc` already renders from g0 (`vse_s3.py:921`, `r0, D0`) instead of D1/A1 from g. Also change the source depths at `:1266` and `:2062`.
5. **Key as clip frame 0.**
   - `reconstructed_colmap_eval.py:295` asserts that targets and anchors are disjoint. The key must be added as a duplicate transforms frame at the same pose: render = edited PNG, op = 255.
6. **Latent-cell rule.**
   - "Intersect per 4-frame cell" means a min-pool on the Wan grouping {0}, {1-4}, {5-8}, …, not {0-3}. The first frame is alone (`pipeline_base.py:103-108`). This is an easy off-by-one in the C_E builder.
7. **Black seep has a different cause.**
   - At op=0 the condition latent contributes nothing to the start latent or to the re-noise mix, and `hidden_states` is the only latent input. Black can only leak through the VAE's spatial receptive field at cell borders. The erosion fix is right; the stated cause is not.
8. **Rung 0's pass bar is tautological.**
   - "Streak pixels in C_E=0 OR in C_E=1 with high residual" covers nearly every streak pixel. Replace it with the decision number itself: the share of streak pixels in covered vs uncovered space.
     - Mostly covered → warp targets fix it and the generator is off the critical path.
     - Mostly uncovered → a generator is required.
   - This bar also depends on batch-1's streak metric, which does not exist yet. `vse_anchor.py` holds only the birth log so far.
9. **Rung 0 costs less than stated.**
   - D0 is cached at the arc cameras: `output/editing/vse/mip360_kitchen/s3/x1/render_x0eval/arcs/{H-,U,C1}/D0/*.npy` (81 each). So rung 0a runs on CPU. Split it per arc because of the login node's 600 s CPU limit.
   - D0 at the held-out and probe cameras can be rendered inside rung 1's batch-1 eval job. That saves one debug job.
10. **Rung 3 timing is unmeasured.**
    - "1 min per clip" is an estimate. `REPORT_2.txt` gives 4:24-5:53 including model load, clip length not recorded.
    - Four or more arms plus `--render_diagnostics` in a 30-min debug job is tight. Log per-clip time and let arms over budget spill to a second job.
    - Precompute `caption.h5` (Wan UMT5) as a separate step so the text encoder is not loaded in that job.
    - The raw-alpha arm's outcome is already fixed by the code (op≈1 → start from the render at every step). Run it last, as a display-only arm, never as a gate.
11. **The propagate variant is not needed before rung 3 or 4.**
    - One static split per clip is enough for both. Moving the propagate variant (about 150 lines) to before rung 5 shortens the pre-rung-3 code to about 0.5 day.
12. **Rung 5 does not fit one debug job as planned.**
    - "Generate + gate + refit ≈ 25 min" is over a safe 30-min margin: the S3 fan fit alone was about 17 min. Split it into a generator job (artifixer env) and a fit job.
13. **The trust region is uncosted.**
    - The user's rule makes it mandatory, and it is the largest new fit change (705,927 rows are colour-only today). It must be in the code list with a size estimate and CPU tests before rung 5. The other new parts sit behind rungs 3-4.
14. **The 0.74 edit-strength threshold is borrowed.**
    - It comes from VidEdit3D's CLIP rule, and the G1NDiff supplement calls CLIP unreliable for 3D edits. Moving it to DINO keeps an arbitrary value. Label it a starting value and calibrate it on the S3 fan frames before using it as a gate.

## Simpler plan the judge missed
- One function, `coverage(cam, E) → (C_E, rgb_E, seen)`, on D0 (and D_hat inside S). It feeds all of these:
  - fit targets;
  - ArtiFixer's RGB and opacity;
  - next-key and fill selection;
  - geometric Q0.
- Run it warp-first, generator-last. Rung 0a (CPU) and rung 2 (one arm: K colour warp, seen pixels take the edited colour) may remove the covered streaks with no generator.
- ArtiFixer enters only for C_E=0 pixels, as one static split over the uncovered views with all of E as anchors (12 or fewer).
- Progressive propagation is added only if uncovered share > 40% or fading shows.

## Three highest-value changes
1. **Fix the target semantics now; this is mostly code already there.**
   - D0/A0 from g0 instead of D1/A1 from g in `render_arc` and the source depths.
   - `k_colour` default `warp`, backed by the 1.03 vs 1.10 dB evidence.
   - Seen-but-invalid pixels target the backward-sampled edited colour at `w_k`, not the anchor render. Keep `w_seen 0` for generated colour.
   - Use MoGe D_hat, not fitted depth, inside S.
   - Rung 2 then collapses into one arm.
2. **Rewrite rung 0 as a CPU decision test.**
   - Use the cached arc D0. Fold the probe D0 render into rung 1's eval job.
   - The output is the covered/uncovered split of streak pixels. That number decides whether a generator is on the critical path at all.
3. **Trim the path to rung 3 and fix the budget.**
   - Static split (no propagate variant) and a precomputed caption.
   - Arms in order: RC+key-frame-0 > RC > raw (display only), with timing logged.
   - Cost the trust region and schedule it before rung 5. Split rung 5 into a generator job and a fit job.
   - Confirm the SLURM account before the first sbatch.

## Key files
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/gaussian_wrapping/vse_s3.py (lines 24-41, 226, 256, 921-939, 1266, 2062)
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/gaussian_wrapping/beags/vse_masks.py (lines 519, 548, 717-733)
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/gaussian_wrapping/beags/vse_geom.py (lines 17, 508-521)
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/output/editing/vse/mip360_kitchen/s3/x1/render_x0eval/arcs/{H-,U,C1}/D0/
- /leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer/model_training/pipeline/pipeline_base.py (lines 102-116), model_training/pipeline/kv_cache_pipeline.py (lines 267, 305-315), model_training/trainers/trainer_base.py (lines 191-206), model_eval/datasets/reconstructed_colmap_eval.py (lines 295, 357, 376-378)

Glossary: no new short codes here. The plan's own entries (E, C_E, RC-ArtiFixer, rung 0-6) still need adding if it is adopted.

---

# Part 3. Designs

# Minimal-change plan: keep VSE and add ArtiFixer only for the fill pass, with geometry deciding what to edit

## Idea in one paragraph
Keep the VSE pipeline as it is: Qwen keys, VACE arcs near the keys, and the constrained GW fit. Make one global switch: every "what still needs editing" decision uses a geometric edited-coverage map **C_E** instead of rendered alpha. ArtiFixer then replaces only the fill pass (and the chain, if smoke L3 shows it wins). It runs as **RC-ArtiFixer**: RGB = depth-tested warp of the edited images, opacity = eroded C_E, references = edited images. Kept pixels always come from warps of edited images, never from GW renders. So no streak can become a kept pixel, and there is no need to "clean renders" with ArtiFixer. That removes one moving part.

New parts: (1) a C_E wrapper, (2) an ArtiFixer split builder of about 200 lines, (3) a generated-pixel loss mask in the fit (reusing `gen_weight_map`). Plus one debug slurm script.

## Stages in order
**0. C_E (geometry decides, used everywhere).**
- For each target view: `vse_masks.warp_multi` from the edited set E (keys plus accepted frames).
- D_tgt = original 244-view GW median depth D0 outside S, `vse_geom.edit_aware_depth` inside S. Never the fitted model's depth.
- Alpha is switched off: `a_min=0`, and `k_alpha` is not used.
- Output: valid map plus warped RGB.
- C_E replaces alpha `cov` in VSE_PLAN §1b (next key), step 10 (fill-pass selection) and the VACE K masks.

**1. Key K0** (Qwen). Unchanged.

**2. Key fit.** Unchanged, plus batch-1 (birth log, shape caps) and R4 (needles are not locked at key end).

**3. VACE fan arcs** (H+/H-/U) from K0. Unchanged, warp-K mode, with K = C_E.
- VACE stays here because it has depth-hole conditioning and ArtiFixer has no depth input. Near-key parallax needs that.

**4. Constrained fan fit.** Unchanged, plus R1/R2 (no re-split of fresh children, anisotropy and pixel-size caps). Binary lockout is replaced by a graded trust region:
- each row's geometry may move within a bound scaled by its αT contribution mass;
- no row is colour-only;
- L_fs, L_front, veto and surfel seeds stay on.

**5. ArtiFixer fill pass** (new; replaces the planned fill pass and the chain).
- **Targets:** orbit, held-out and probe views with C_E share < 0.98, grouped into short orbit segments. Each segment starts next to a covered frame (propagate.py frontier, Stage I/II).
- **Per frame:**
  - `renders/i.png` = warp RGB, black where C_E = 0;
  - `opacity/i.png` = 255·C_E, eroded by 16 px, intersected per 4×8×8 latent cell, with slivers removed (`remove_small`, `fill_small_holes`).
- **Clip frame 0** = the nearest accepted edited frame, with op = 1. It becomes the KV sink.
- **Anchors:** at most 12 edited images, ranked by how much of the segment's C_E they supply. This is geometric, not ArtiFixer's pose distance.
- **Caption:** an 80-100-word caption of the edited K0, written to `caption.h5`.
- **After generation:**
  - paste back on C_E;
  - MoGe differential depth;
  - accept gate: kept PSNR, seam, DINO edit strength vs K0 ≥ 0.74× the anchor score (catches fading).
- Accepted frames join E, C_E is recomputed, and the next segment runs.

**6. Constrained refit** on ArtiFixer frames.
- Pixel loss only on op = 0 pixels, plus LPIPS. Covered pixels stay owned by their source (`--w_seen 0`).
- The weight ramps up and back down (GenFusion sin λ).
- New rows only where the MoGe depth disagrees with D0.
- Streaks: where C_E = 1 they are supervised by reprojected snow; where C_E = 0 they are regenerated. Rendered opacity is never consulted.

**7. Clean-up (Stage III).**
- Render the fitted GW on the orbit and recompute C_E against all of E.
- Run one more RC-ArtiFixer pass only on views with C_E < 1 or a high render-vs-warp residual. Then a short refit.

**8. S4 keys.** Only as a fallback: if the edit-strength ratio fails on the far side, place a Qwen key where C_E share ≤ 0.5. The meeting segment is then filled by ArtiFixer, with anchors at both ends.

## Model roles
- **Qwen:** edit meaning (the only edit source).
- **VACE-1.3B:** near-key arcs with depth holes.
- **ArtiFixer-1.3B:** posed multi-anchor filling far from the keys.
- **MoGe-2:** geometry of generated content.
- **Constrained GW fit:** the only 3D fusion. No ArtiFixer3D (a fresh 3DGRUT).

## Cost on Leonardo (A100 64 GB)
| Item | Cost |
|---|---|
| C_E per view | < 1 s on GPU (estimate) |
| Qwen key | 266 s, 42 GB |
| VACE | 150 s load + ~170 s per 81 frames, 25 GB |
| MoGe | ~5 s per 81 frames |
| Fan fit | ~17 min per debug job |
| ArtiFixer | 1-2 min load + ~1 min per 81-frame segment, ~15 GB (estimate) |
| Refit, 1500 iterations | 2.5-4 min (estimate) |

One fill round (about 3 segments + MoGe + refit) fits in a 30-min debug job. A full 360 needs several rounds; ask the user before launching it.

## Smoke ladder (cheapest and most decisive first)
- **L0. C_E only, from K0 + S3 accepted frames.** About 5 min on debug QoS.
  - Show ≥ 5 orbit views with the C_E overlay and the streak regions.
  - **Pass:** C_E ≥ 0.9 near the key; it falls smoothly with angle; streak areas in uncovered views have C_E = 0.
- **L1 + L2. One debug job, model loaded once, one uncovered orbit segment.**
  - L1 = raw GW render + raw alpha. Expected result: streaks survive and no snow appears. This confirms the premise.
  - L2 = RC-ArtiFixer.
  - **Pass for L2:**
    - kept PSNR on C_E ≥ 30 dB after paste-back;
    - seam ≤ 1.1;
    - edit-strength ratio ≥ 0.74;
    - median MoGe-vs-D0 relative disagreement in G < 5%;
    - no outdoor or forest content.
- **L3. Same H+ arc, ArtiFixer vs VACE, under LOAO (`--hold_arc`), scored on G pixels.**
  - ArtiFixer replaces the chain only if it wins on PSNR/LPIPS and DINO vs angle.
- **L4. Fill-pass refit on the S3 model.**
  - **Pass:**
    - key drop ≤ 0.5 dB;
    - needle mass and high-frequency energy ratio at far cameras below S3;
    - L_fs ≤ 0.63%;
    - LOAO G-PSNR not worse.
- **L5.** Stage III only if L4 leaves residuals. Then ask before running the full 360.

## Main risks
- **ArtiFixer may ignore "black + op = 0"** inside an otherwise covered frame at 4 steps, or the black may leak through the VAE. Mitigation: 16 px erosion, latent-cell intersection, key frame as frame 0.
- **The edit fades far from the anchors.** Mitigation: the edit-strength gate, then an S4 key fallback.
- **Free layout in G**, because ArtiFixer has no depth input. Mitigation: L_fs, the MoGe gate, new rows only where depth disagrees.
- **Edited anchors are out of distribution:** they are less mutually consistent than real photos.
- **D0 is wrong where the snow thickens.** Mitigation: edit-aware depth inside S.
- **More fits mean more needle generations.** R1/R2 must land before L4.
- **Aspect squeeze:** 1.5 → 1.73 (a 16:9 crop is a test arm).
- **SLURM account:** `gw_artifixer.sh` uses IscrC_ESGS, but the user's memory says IscrC_P2R-GS. Confirm before submitting.

## Code facts checked
`warp_key` (`gaussian_wrapping/beags/vse_masks.py:451`) has an alpha gate `a_min=0.5`, applied at line 548. `kgb_classes`/`warp_classes` (lines 120-122, 622) gate on `k_alpha`. VSE_PLAN lines 63, 108 and 141 use alpha `cov`. These four places are where the switch to C_E happens.

## Glossary entries to add (no edits made)
- **C_E:** geometric edited-coverage map. 1 where a pixel's depth-tested surface point is seen by an edited image, else 0. It replaces alpha.
- **RC-ArtiFixer:** ArtiFixer with RGB = warp of E, opacity = eroded C_E, and the edited images as references.
- **G1NDiff:** the user's editor; reprojection decides keep vs generate.

File to update: /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/GLOSSARY.md

---

# Fixer-centric plan: geometry decides what to edit, ArtiFixer fills it, the constrained GW fit fuses it

**Idea in one line.** Four parts, each doing one job:
- **Qwen** decides what the edit is.
- **Geometry** decides what still needs editing.
- **ArtiFixer** fills only what no edited image sees, using posed edited anchors.
- **The constrained GW fit** merges everything into one 3D model.

Rendered alpha never decides anything.

New terms (add to GLOSSARY.md if adopted):
- **C_E (edited-coverage map):** per pixel, 1 when the pixel's surface point (from reliable depth) is seen, after a depth-tested reprojection, by an edited image. Otherwise 0.
- **RC-ArtiFixer:** ArtiFixer fed with the warped edited colours as its render, eroded C_E as its opacity, and the edited images as references.

## Stages

**0. Reliable geometry (CPU, once).**
- D0 = depth of the original 244-view GW at every orbit and probe camera.
- Inside S, use `edit_aware_depth` = min(D0, key state).
- The fitted model's depth is never used, because it contains the streaks.

**1. Keys.**
- K0 already exists (Qwen) and gets the constrained key fit.
- Add Qwen keys (with K0 as reference) only where C_E coverage falls to 0.5 or below. Expect 2–3 keys spread around the 360.
- These keys replace S4's key role. ArtiFixer cannot be the source of the edit.

**2. C_E split builder (new, about 200 lines, CPU).** For each target frame:
- Run `vse_masks.warp_multi` from the edited set E (keys plus accepted frames) with the alpha gates removed.
- RGB = warped edited colour where C_E = 1, black elsewhere.
- Opacity = C_E, eroded by 16 px, intersected over each 4-frame × 8×8 latent cell, with small parts and slivers removed.
- Anchors: up to 12 members of E, chosen by geometric coverage of the clip (not ArtiFixer's pose distance), at their GW poses.
- Clip frame 0 = the nearest edited image with opacity 1. In training, frames where the render matches GT look like this.
- Caption: an 80–100-word caption of K0 written to `caption.h5`.
- Why this is in distribution: "black RGB + opacity 0" is how ArtiFixer was trained to see "generate here".

**3. RC-ArtiFixer rollout (`propagate.py` variant).**
- Grow outward from each key in 7-frame chunks, in both directions.
- Each round, recompute the RGB, opacity and anchors from the growing E. Today these are static links.
- Composite = paste-back of the warp where C_E = 1, generated pixels elsewhere.

**4. Accept gate** (per frame; rejected frames are dropped):
- kept-pixel PSNR on C_E;
- seam;
- edit-strength ratio of at least 0.74 against the anchors (catches fading toward the original look);
- MoGe-vs-D0 depth disagreement in generated pixels.

**5. Geometry targets.**
- MoGe-2 differential depth on the generated pixels of accepted frames.
- S grows only where several sources agree geometrically.

**6. Constrained GW fit (replaces ArtiFixer3D).**
- Anchors get the full pixel loss.
- ArtiFixer frames get pixel loss plus LPIPS on generated pixels only. Covered pixels already belong to their source (`--w_seen 0`). The weight is ramped up GenFusion-style.
- Geometry is constrained, never frozen:
  - graded unlock (a trust region weighted by αT mass) replaces binary lockout;
  - R1 birth clamp, no re-split of fresh children;
  - R2 anisotropy and pixel-size caps;
  - R4 no needle locking at the key, plus a consolidation phase;
  - L_fs, L_front and veto;
  - surfel seeds on the mesh;
  - new rows only where the target depth disagrees with D0.
- X1 stays off.

**7. Iterate (G1NDiff stages II and III).**
- Render the fitted GW and recompute C_E against E plus accepted frames.
- Pick the next paths where the uncovered share is between 3% and 40%.
- Streaks are uncovered by construction, so they get regenerated, not kept.
- Stop when C_E ≥ 0.9 on the orbit and the probes. Then do one clean-up pass on views with a high residual.

**What it replaces and what stays:**
- Replaced: VACE arcs, depth-hole conditioning, chaining, the meeting arc and the fill pass.
- Stays: Qwen, MoGe, the free-space teacher, the GW fit, and the `vse_masks` code (as C_E).

## Cost on Leonardo (A100 64 GB)

| Item | Cost |
|---|---|
| Qwen key | 266 s, 42 GB |
| C_E split builder | CPU, a few minutes per 100 frames (estimate) |
| ArtiFixer-1.3B | 1–2 min load; measured 4.7–5.9 min per clip including load (A100-40GB, 6 anchors); about 0.5–1 min per 81 frames once loaded (estimate); 13–15 GB peak, so it fits next to GW |
| MoGe-2 | about 5 s per 81 frames |
| GW fit | 1500 its: 2.5–4 min (estimate); fan-sized fit about 17 min; eval 52 s |
| One round | about 20–25 min, so one debug job |

A full 360 orbit takes about 3 rounds. Ask the user before starting it.

## Smoke ladder (cheapest decisive test first)

**L0 (CPU).** Run the split builder on S3 data: H+ arc, held-out views, probes.
- Pass: C_E is latent-aligned and has no slivers.
- Pass: the streak areas in the S3 fan renders are marked uncovered.
- Pass: a grid of ≥5 views with titled columns.

**L1 (one debug job, model loaded once).** Two arms on the same H+ arc plus 2 streaky uncovered views:
- (a) plain ArtiFixer with raw GW alpha;
- (b) RC-ArtiFixer.

Pass bars:
- (a) keeps the streaks (confirms the principle).
- (b) kept PSNR ≥ 34 dB and seam ≤ 0.58 (the VACE levels).
- (b) G-pixel similarity to K0 ≥ VACE's.
- (b) edit-strength ratio ≥ 0.74 at the clip end.

**L2 (same job type).** Extra arms:
- `--render_diagnostics` (measures how much the text matters);
- key as frame 0 vs not;
- 16:9 crop;
- soft-floor opacity test arm.

Pass: a clear winner on the L1 metrics.

**L3 (one round of the fit, debug).**
- Pass: key drop ≤ 0.5 dB.
- Pass: edit-aware L_fs ≤ 1%.
- Pass: needle mass and high-frequency energy at far cameras lower than the S3 fan.
- Pass: LOAO G-pixel PSNR ≥ S3.

**L4 (two rounds over half the orbit).**
- Pass: held-out coverage ≥ 0.9.
- Pass: no fading below 0.74.
- Pass: no growth in needle mass between the two rounds.

**Then ask the user before the full-360 run and before any 14B arm.**

Every rung shows ≥5 views as renders. Account: CLAUDE.md says `IscrC_ESGS`, but the user's memory says `IscrC_P2R-GS`. Confirm which one before the first `sbatch`.

## Main risks

- **Edited anchors are out of distribution.** Qwen keys are only roughly consistent with each other, and ArtiFixer was trained on anchors from one real scene. Use few keys, add them only at coverage ≤ 0.5, and check how the snow looks where two keys meet.
- **Fading far from anchors.** With no CFG and 4 steps, the text pull is weak. The edit-strength gate catches it, and more keys fix it.
- **Layout drift in generated pixels.** ArtiFixer has no depth input. L_fs, MoGe and new rows only where depth disagrees with D0 are the guard.
- **Latent leakage and VAE round-trip.** Erosion plus latent-cell intersection, and paste-back on covered pixels.
- **Streaks come back from densification.** Without R1, R2 and R4, more targets mean more needle generations. These flags come from the batch-1 workflow and are not reviewed yet. L3 depends on them.
- **Aspect squeeze** (1.5 to 1.73) and the first ArtiFixer run on GW output. L1 settles both.

---

# Geometry-first global editing plan (kitchen, "snowy winter")

## Core idea
The constrained GW fit is the only place where 3D is decided. VACE and ArtiFixer are interchangeable **target sources**. Each one hands over the same package: RGB, a per-pixel confidence, a provenance map (kept or generated) and MoGe differential depth. **Geometry, not alpha, decides what to edit.** C_E (the edited-coverage map) is 1 where a pixel's surface point, taken from the reliable geometry, is depth-test visible in an edited image. Opaque streaks that no edited image sees get C_E = 0, so they are regenerated, never kept.

## Stages (in order)
1. **Reliable geometry (once, CPU/GPU, about 5 min).**
   - D0 = original 244-view GW median depth and mesh (`--camera_zfar 1e4`), plus surfel seeds on the GW mesh.
   - Inside S, use `vse_geom.edit_aware_depth`. The fitted model's depth is never used for coverage.
2. **Key (existing).** Qwen edits K0 (266 s). MoGe-2 differential depth (60 ms) gives Cg and S_key.
3. **Coverage (G1NDiff reprojection).**
   - Run `vse_masks.warp_multi` from the edited set E (K0, accepted frames, later keys) onto D_tgt from stage 1, with the alpha gate removed (`k_alpha=0`).
   - Clean the result: shrink by 16 px, remove components smaller than one 16x16 patch, and intersect per 4-frame x 8x8 latent cell.
   - Output per camera: C_E, the warped composite, and the coverage share.
4. **Targets (the source is interchangeable).**
   - **RC-ArtiFixer (default):**
     - inputs: RGB = composite (black where uncovered), opacity = C_E, up to 12 posed references picked from E by geometric coverage, key or nearest accepted frame as clip frame 0 with op = 1;
     - caption.h5 holds an 80-100-word caption of K0.
   - **VACE (fallback, or where depth-hole layout matters):** K/G/B masks from the same C_E.
   - Paste-back on kept pixels for both.
5. **Scoring (nothing is trusted unscored).**
   - Frame gate: kept-pixel PSNR before paste ≥ 33 dB; seam ≤ 0.6; edit strength (DINO to K0) ≥ 0.74x the anchor's, which catches fading toward the original look.
   - Pixel confidence: c = c_depth (MoGe agrees with D0 outside S, or lies in S grown from multi-source agreement) x c_stretch (from the warp). Frames that fail are dropped.
6. **Constrained GW fit (the core).**
   - **Losses:**
     - anchors: full L1 + SSIM;
     - generated pixels: confidence-weighted L1 with a GenFusion sin ramp, plus LPIPS;
     - kept pixels of generated frames: weight 0, since their source already supervises them (`--w_seen 0`).
   - **Geometry is constrained, never frozen:**
     - a trust region replaces binary lockout. Each row gets a cumulative displacement and rotation budget that shrinks with its αT data mass, so all rows can move geometry and none is colour-only;
     - shape-aware growth: birth clamp, no re-split of fresh children, anisotropy and pixel-size caps relative to the start shape;
     - new rows only in S, or where generated depth disagrees with D0 beyond tolerance, and seeded as surfels on the mesh;
     - edit-aware L_fs / L_front;
     - no needle locking at key end, and a final consolidation phase on replay targets.
7. **Expand (G1NDiff stages).**
   - Recompute C_E with the stage-1 geometry.
   - Next path = cameras whose uncovered share is in [3%, 40%]; generate 25% extra and drop the tail.
   - Stage I grows coverage to 0.5, adding a second or third Qwen key in any sector that stalls below 0.5. Stage II fills to 0.9.
   - Stage III cleans up: render the fit at all cameras and probes, then re-target only pixels that are uncovered or have a high streak score, and refit.

## Anchors
- Seed with K0 and its arc.
- A frame joins E only after it passes scoring and its refit agrees with it: render-vs-target score below tolerance, as in EditCast3D.
- References are always fixed anchors from E, never the last generated frame.
- Keys are spaced about 120° apart.

## Drift and streak prevention
- **Drift:**
  - posed fixed anchors;
  - the edit-strength gate;
  - MoGe-vs-D0 agreement plus L_fs, which hold the layout in generated regions (ArtiFixer has no depth input).
- **Streaks:**
  - shape-aware growth, caps and the trust region stop them in the fit;
  - streaks are uncovered by construction, so stage III regenerates them.
- **Measures:** needle-mass share, high-frequency energy ratio against the original, and LOAO (leave-one-arc-out) on G (generated) pixels.

## Cost (A100 64 GB)
| Step | Cost |
|---|---|
| Qwen key | 266 s, 42 GB |
| MoGe-2 | about 5 s per 81 frames |
| Coverage on 244 cameras | a few minutes |
| RC-ArtiFixer | load 1-2 min, then about 30-60 s per 81 frames (estimate), about 15 GB |
| VACE | 150 s load + 170 s per window, 25 GB |
| GW fit | 1500 its in 2.5-4 min; fan-sized fit about 17 min |
| Eval | 52 s |

- One expand round fits one 30-min debug job.
- Full kitchen: about 5-6 debug jobs, about 2.5 GPU-h (estimate).

## Smoke ladder (cheapest decisive first)
| # | Test | Pass bar |
|---|---|---|
| R0 (CPU) | C_E on all cameras from K0 + S3 accepted frames, with D0 | K0 self-coverage ≥ 0.98; IoU ≥ 0.95 with existing warp-K masks; ≥ 80% of current S3 streak pixels fall in uncovered regions (shows streaks are where no edit was seen); ≥ 5-view panels |
| R1 (debug) | Constrained fit only, on the existing S3 targets: trust region + shape growth + surfels | key drop ≤ 0.5 dB; L_fs edit bar ≤ 1%; needle mass ≤ 50% of the S3 fan; held-out high-frequency ratio ≤ 1.2x original; 0 colour-only rows |
| R2 (debug) | One H+ clip with three ArtiFixer arms: raw GW opacity / RC / RC with key as frame 0 | raw arm restores the unedited look (confirms the mechanism); RC kept PSNR ≥ 33 dB; black-seep under 0.5% of pixels; seam ≤ 0.6 |
| R3 (debug) | RC-ArtiFixer vs VACE on the same arc, then fit | RC G-pixel LOAO PSNR/LPIPS ≥ VACE; MoGe-vs-D0 disagreement in G ≤ VACE's |
| R4 (debug) | One full round on uncovered held-out cameras | streak score at uncovered probes down ≥ 50%; key drop ≤ 0.5 dB |
| R5 | Full 360 G1NDiff stages | ask the user first |

## Main risks
- Running ArtiFixer zero-shot on edited anchors is out of distribution: the anchors are only roughly consistent with each other and contain black holes. Fallback is a LoRA trained with coverage as opacity (G1NDiff route).
- The edit fades far from anchors. More Qwen keys fix it; ArtiFixer cannot invent the edit.
- The trust region may let geometry move enough to drop the key again (the X1 lesson). Start with tight budgets.
- D0 far-depth traps (zfar) and max-pool leakage corrupt C_E.
- The 1.5 to 1.73 aspect squeeze; a 16:9 crop arm covers it.
- SLURM account mismatch: gw_artifixer.sh uses IscrC_ESGS, but the user's memory says IscrC_P2R-GS.

## New codes for GLOSSARY.md (not yet added)
- **C_E (edited-coverage map):** per-pixel 1 where the depth-tested surface point is seen by an edited image, else 0. It replaces alpha.
- **RC-ArtiFixer:** ArtiFixer fed RGB = warp of the edited set, opacity = eroded C_E, and the edited images as references.
- **Trust region:** per-row cumulative geometry budget that shrinks with αT mass. It replaces binary lockout.
- **R0-R5:** the smoke-ladder rungs above. They are different from the constrained-fit proposal's R0-R7, so rename them, for example to L0-L5, before adding.