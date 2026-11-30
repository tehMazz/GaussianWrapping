# HANDOFF: inpainting after object removal (G5), state 2026-11-28 ~19:00

**UPDATE 2026-11-29 night: G5 is DONE as the "SI" thread** - frozen method `gwsi`, 15 scenes run, 9 scored. Read
`HANDOFF_SCENE_INPAINT.md` section "FINAL STATE" first; results page https://claude.ai/artifact/2QZ4TPVKAdRCSjjw9xeygX .

Goal: fill the hole left by a removed object in a fitted 3DGS scene, consistently across views. This is the
EASIER sibling of global editing (a bounded hole with a reliably observed surround, instead of a global
restyle), and it inherits every technique the FV/G3 study validated on 2026-11-27/28. Test cases: the kitchen
bulldozer (removal states exist, hollowing leaves hole alpha 2e-7) and spinnerf_7 (the benchmark has
object-free GT for it). Plan lines: `docs/vse/fewview_plan.md` G5 + this file. Every short code is in
`GLOSSARY.md` (section 9 for the FV/G3 codes).

**Read this first: two facts that frame everything.**
1. **No removal hole has ever been filled in this repo.** G5 is a plan line; `output/editing/fv/*/g5_inpaint`
   does not exist; the ArtiFixer diffusion stage has never run on GW output. What follows is validated
   COMPONENTS + a recommended assembly, not a validated pipeline.
2. **A benchmark with ground truth already exists** in the parent folder
   `/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/`: `README.md` + `benchmark/CONTRACT.md`
   (output contract `benchmark/results/<dataset>/<scene>/<method>/renders/<stem>.png`, eval
   `benchmark/eval/run_all.sh --tables`). The scoreboard to beat (SPIn-NeRF, full-image):
   | method | PSNR | LPIPS | FID |
   |---|---|---|---|
   | CoIn (best baseline) | 20.18 | 0.239 | 33.4 |
   | InFusion | 20.12 | 0.263 | 39.8 |
   | our SurfaceLift v4_virtual | 19.50 | n/a | 41.7 |
   | gt_lama2d (2D upper bound) | 28.19 | n/a | n/a |
   360-USID: AuraFusion360_robust 20.16 / FID 62.9; SurfaceLift 3dgs 19.64 / 61.8. Prior own method:
   `CVPR2027/SurfaceLift` (ledger hole, lifted reference, colour/opacity-only fits — note it VIOLATES this
   repo's no-colour-only rule; its v4 uses Qwen grey-fill at virtual cameras). Tables:
   `benchmark/metrics/{SPIn-NeRF,360-USID}.md`.

## 1. The method in 8 lines (recommended assembly, from validated parts)
1. Start from a removal state: `output/recon/gw_beags_final/<scene>/beags` iteration 33000, labels in
   `labels.pt` (44 scenes ready). Delete the object's label; hollowing already emptied the space behind it.
2. Define the hole in 2D per view: the deleted silhouette (alpha mode was enough on dense captures — GAVIS
   added ~0%: kitchen 13.43% vs 13.45%, HANDOFF.md 5d) or the mesh hole (`multilabel_mesh_extraction.py
   --remove k`, ALWAYS `--camera_zfar 10000`).
3. KEEP = real observed background: reproject pixels of OTHER training photos that see behind the object,
   with per-Gaussian VISIBILITY deciding trust — "kept = observed background per the fitted state +
   visibility, not raw reprojection" (GSI-R > warp-K and C6k > C1 both showed raw 2D warps copy
   ghosts/grazing junk forward; the cone-lobe direction term `beags/edit_lobe.py` is the validated trust
   test). CRITICAL: the visibility test must be computed in the ORIGINAL model G0 WITH the object present —
   a background Gaussian counts as observed by a camera only if its transmittance there is high in G0 (not
   occluded by the object). Computed on the removal state, everything looks visible from everywhere and K
   wrongly includes the never-seen footprint. Concretely: run the lobe gradient-mass pass on G0's renders
   with mask = background pixels outside the object silhouette per training photo. This replaces the G3
   keep rule's "already-edited content" with TRUE content — the step that makes removal easier.
4. GENERATE = only the never-observed region (typically the object's contact footprint). On kitchen that
   region includes the known residue: a dark smear + bucket teeth that survive in label-0 renders
   (mislabelled boundary + mixed table Gaussians; HANDOFF.md 7.2, decomposition in
   `output/recon/artifixer/mip360_kitchen/normal/hole_decomposition.json` — silhouette 13.4% of the image).
5. Fill the key view with Qwen (`vace_edit.py qwen`), A/B two input forms in the first probe:
   **(i)** the ORIGINAL photo + an explicit removal instruction with a role-stated reference ("Remove the
   LEGO bulldozer completely. Image 2 shows the same table area without it from another viewpoint; continue
   the table and runner exactly as there."), then compose the keep over the output; or **(ii)** a composite
   input = kept observed background + the hole filled neutrally (grey or the label-0 render) with a
   "complete the hole" prompt — this is the continue-from-composite idea (Q5a) adapted for removal; Q5a's
   LITERAL input (photo fill) is wrong here because the photo shows the object and Qwen would keep it.
   Reference binding was the single biggest win of the G3 study: the reference does nothing without a
   stated role, and structural content must be stated explicitly (Q1 vs Q4 in GLOSSARY §9).
5b. GEOMETRY of the fill: after hollowing the hole is EMPTY SPACE — the fill needs NEW Gaussians. Seed
   from the filled key's depth (the S2/S3 seeding path: seed_from_depth, seed_opacity 0.5; newborns are
   ungated under the FV bundle, which is correct). NEVER trust MoGe depth on generated pixels (the V6
   trap: generated content landed 8-10% in front). For an object on a support surface, fit the SUPPORT
   PLANE from the surrounding D0 (the table) and use it for the G region's seeds and L_d. The union veto
   complements this: never seed where ≥2 views prove the space empty (above the table plane, where the
   object used to be).
6. Composite with the 16 px band (`--k1_band_px 16`), the paste clamp (`--k1_paste_a_range 0.8,1.25`),
   kept pixels bit-exact, band excluded from L1 (`--w_band 0`).
7. Propagate with VACE `pixels` (mask white = generate ONLY the hole; `--hole depth`, never grey), arcs
   anchored on the composite, then fit under the FV bundle (the G2/G3 edit form — growth ON) with the gate
   restricted to cameras that see the hole. REPLAY SOURCE = **the REMOVAL state's renders, never G0** — G0
   contains the object and replaying it would put the bulldozer back in every hole-seeing view. And the
   hole pixels of every replay camera are EXCLUDED (W = 0 inside the per-view hole silhouette, the
   `warp_uncovered` pattern) — otherwise replay pins the hole as empty/see-through.
8. Judge VISUALLY first (the user's standing rule; metrics misled four separate times in the G3 study),
   then score against the benchmark GT.

## 2. Status ladder
| Step | State | Where |
|---|---|---|
| Removal states (44 scenes) | DONE | `output/recon/gw_beags_final/<scene>/` (+ `compare_labels_30000_33000.jpg`, `renders_labels_33000/`) |
| Hollowing (empty space behind objects) | DONE | `hollow_metrics_33000.json` per scene; kitchen hole alpha 2e-7, spinnerf_7 unseen mass 3.6e-5 |
| Hole definition (2D + mesh) | DONE | `beags_artifixer.py --hole_mode alpha|mesh`, `multilabel_mesh_extraction.py` |
| ArtiFixer removal+split | DONE (fern, kitchen) | `output/recon/artifixer/{fern,mip360_kitchen}/normal/` |
| ArtiFixer DIFFUSION fill | **NEVER RUN** | command in HANDOFF.md 7.3 (`AF_ROOT=... sbatch slurm/gw_artifixer.sh ...`) |
| Keep/compose/fit machinery | DONE (validated on G3) | `vse_s3.py` k1 steps + `vse_fewview.py` (section 3 below) |
| G5 hole fill | **NOT STARTED** | planned `output/editing/fv/<scene>/g5_inpaint/` |
| Benchmark eval | READY | parent `benchmark/eval/run_all.sh` |

## 3. What transfers from the FV/G3 study (validated 2026-11-27/28, kitchen)
- **FV fit bundle** (prevents catastrophic forgetting while fitting few views). TWO FORMS — removal needs
  the **G2/G3 edit form** (growth is required for the fill's new Gaussians): gate on blend mass
  (`--fv_gate_signal w --fv_gate_tau 1.0`) + step scale 10 + trust box `--trust_xyz_voxels 0.5
  --trust_scale_ratio 1.5 --trust_opa_delta 1.0 --trust_scale_shrink 1.5` + `--g2_fv_struct 1
  --g2_prune_newborn_only 1 --g2_split_newborn_only 1`, replay = the HOLE-MASKED removal-state renders
  (see §1.7). G1's GT-fit form (replay w 1.0 p 0.4 stride 1 + overlap ring k=48, densify off) is the
  reference result: test-set worst −0.26 dB, pooled mean +0.09 dB while fitting an 8-camera arc (naive
  fit: −7.9 dB mean). Closes in `docs/vse/fewview_plan.md`; recorded flags in
  `output/editing/fv/mip360_kitchen/g2_edit/g2f/args/fan_fit.json`.
- **Keep rule + directional evidence**: kept pixels pasted bit-exact; `--k_source pole_b --ev_hi 0.35
  --ev_lo 0.10 --ev_s_band 0.15 --ev_trust_new_key_deg 60 --ev_b_as_g 1` (it1b's winning recipe,
  `output/editing/fv/mip360_kitchen/g3_loop/it1b/args/`). For removal, the evidence field answers
  "was this background actually OBSERVED from a compatible direction", which is its cleaner, truer use.
- **Reference binding** (the day's key discovery): a reference image binds ONLY with a role-stating prompt,
  and structural content must be stated explicitly (`vse_qwen_probe.Q4_PROMPT` is the template). The
  continue-from-composite IDEA (Q5a) transfers as §1.5's form (ii) — kept background + a neutral hole as
  the Qwen input — never as Q5a's literal photo-fill input (the photo shows the object).
- **Compose machinery**: band 16 px, paste clamp 0.8-1.25, band-out-of-L1, seam/raggedness/Lab metrics
  (`beags/composite_metrics.py`) as ADVISORY only.
- **V8/P2 polish** (being built tonight in `vse_s3.py`, STAGE=p2): render paths through residuals, VACE at
  `--init_sigma 0.62-0.70` with x0-pinned kept cells, photometric-only targets at W 0.5, warm refit.
  For removal: polish the filled hole across a path if the first fill shows view-dependent artefacts.
- **Visual-first judging + recorded replays**: every fit gets `--record_views 10`; decisions from titled
  grids and crops, numbers as sanity with noise bands (L_fs ±0.05pp, PSNR ±1-2 dB run-to-run).
- **Reliability ledger** (`--ledger 1 --ledger_out <dir>`, `beags/ledger.py`): passive per-row supervision
  mass/applied update/at-risk sets; cleared for live use (envelope test passed); use it to find rows that
  carry the hole fill vs rows replay protects.

## 4. What CHANGES for removal (and gets easier)
- "Already edited" content → **real observed background**. Behind most removed objects, pixels seen in
  other training photos are TRUE content: K = photo reprojection where observed (with the directional
  trust test), G = only the never-observed footprint. The generator's job shrinks to a small region with
  strong surrounding context — the easiest inpainting regime.
- The anti-drift anchor becomes trivial: the reference is a REAL PHOTO (no style drift possible), and
  "harmonize against edit 1" becomes "harmonize against the scene itself".
- Replay of the REMOVAL state (hole pixels excluded) is the keep guarantee for the rest of the scene — no
  lockout needed. (Never replay G0: it contains the object.)
- NOT YET VALIDATED for removal (state honestly in any writeup): the observed-background reprojection into
  the hole (built for edits, never run for removal); Qwen's behaviour on hole-completion/removal prompts
  (both input forms of §1.5); the contact-footprint G estimation; the support-plane depth prior and the
  hole seeding (§1.5b); benchmark-scale quality (the components beat nothing yet).

## 5. Prior repo knowledge that applies (lessons that cost GPU runs)
- **GAVIS hole ≈ alpha hole on dense captures** (score saturates): use alpha/mesh mode, keep GAVIS for
  sparse captures (HANDOFF.md 5d).
- **Completion merge fix**: `--filter_cap 0.25 --refit_iters 0 --no_colour_match` to `completion_gs.py`
  (defaults are still the broken old behaviour) — generated Gaussians go pale/grainy otherwise.
- **Union veto rule** (`completion/union.py`): never place generated content where ≥2 views prove the space
  empty — directly reusable as a hole-fill veto.
- **gen7 colour transfer** (`completion/colour_transfer.py`, per-material palette `pm` default): the
  training-free fix when a generated fill is tonally off; the G3 Lab/MKL class transfer
  (`--k1_class_transfer lab`, `composite_metrics.class_lab_transfer`) is the newer in-pipeline form.
- **SPIn-NeRF far-depth traps**: always `--camera_zfar 10000`; the full-bracket rasterizer is for depth
  READ-OUT only (training with it costs 3.4 dB) — `RASTER_PATH` stock for fits.
- **VoxHammer box rule** ("the 2D edit must fit the projected 3D box") — applies if an object is REPLACED
  rather than removed; VoxHammer itself has no removal mode (completion only: `complete_object.py`).
- **Kitchen residue**: label-0 keeps bucket teeth + a dark smear (seen, mislabelled Gaussians — NOT fixed
  by hollowing); any kitchen hole-fill must treat the smear region as part of G, not as observed background.
- **`--data_device cpu` always; never train colour-only** (geometry stays optimizable inside the trust box).

## 6. Data and launches
```bash
# scenes + masks index (44 removal scenes)
/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes/index.json
# spinnerf_7: train masks .../masks/SPIn-NeRF/training/sam2/7/masks ; GT masks .../gt_masks/7/masks
# raw: data/SPIn-NeRF/<s>/images_4 - FIRST 40 (dict order) = object-free test GT, last 60 = training
# kitchen masks: /leonardo_work/IscrC_EditGS/gabri/datasets/mipnerf360_hd_masks/masks/.../kitchen/masks
# shared LaMa reference view: data/SPIn-NeRF_ref/<s>/{image,mask,mask_undilated}.png

# frozen-snapshot launch pattern (ALWAYS for GPU jobs; --export splits on commas - export env in the shell!)
S=/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_<tag>; mkdir -p $S
rsync -a --delete gaussian_wrapping slurm $S/ && ln -sfn $PWD/output $S/output && ln -sfn $PWD/logs $S/logs
cd $S && export STAGE=... KNEW=... EXTRA="..." && sbatch --parsable -A IscrC_P2R-GS --export=ALL slurm/vse_s3.sh

# the k1 keep/compose/fit chain (adapt for the hole): STAGE=k1, STOP_AFTER=<node> to inspect intermediates
# qwen requests run standalone via slurm/qwen_probe.sh (never through qwen_step - its flag record would
# invalidate finished chains); VACE pixels: vace_edit.py pixels --request ... --hole depth
# consolidation/diagnosis: sbatch --export=ALL,RUN=<run>,CMDS=lfs_maps,vtest slurm/vse_consolidate.sh
```
Envs: GW fits `$PY` via `source slurm/common.sh`; Qwen/VACE `qwenedit` env (see `slurm/qwen_probe.sh` header
for the exact VPY + HF cache pins); account `IscrC_P2R-GS`; debug QoS 30 min, 2 running/user — chain jobs
with `--dependency=afterany`, the done-file machinery resumes.

## 7. Suggested first probe (analyst-specced, key-only, no fit — one evening)
1. Kitchen, the existing removal state (label-0 render + hole).
2. One key view of the hole: K = reprojection of observed background from training photos (directional
   trust computed in G0 — §1.3), G = the unobserved footprint ∪ the residue smear.
3. Qwen fill A/B: form (i) photo + removal instruction vs form (ii) composite + neutral hole + complete
   prompt (§1.5), each with a role-stated real-photo reference; compose with the band; seed depths for G
   from the fitted support plane (§1.5b), never MoGe-on-generated.
4. Judge visually: plausible table/runner continuation, no bulldozer ghost (neither from Qwen keeping the
   object nor from replay restoring it), no seam. Only then: one arc + fit smoke under the G2/G3 FV form
   with the gate on hole-seeing cameras and hole-masked removal-state replay.
5. Score the fitted result against the parent benchmark when it reaches scene scale.

## 7b. First key-only probe — OUTCOME (2026-11-29 ~00:05, kitchen DSCF0887)
- The hole is 28.9% of the image; only 19.5% of it was ever observed (the upper band) — the contact
  footprint is genuinely generative, as §4 predicted.
- Form (ii) (keep + grey hole + "complete") FAILS: invents a misaligned wood stripe (the grey region invites
  "table" semantics; the only available reference contains the residue smear).
- Form (i) with a cross-view reference FAILS SILENTLY: Qwen reproduces the REFERENCE's viewpoint (same-view
  gate ratio 0.16); the composite staircases against the observed band. The G3 attempt-1 failure mode.
- **G5-A′ (single-image removal, NO reference, precise continuation instruction) WORKS**: same-view ratio
  1.06, K-obs agreement 25 dB, visually clean (placemat/runner continue, no ghost, no smear).
- **RULES (validated)**: for removal, NO cross-view reference image; ALWAYS run the same-view gate before
  compositing (edge corr outside the hole vs the photo, bar 0.5× the removal-render pair); report K-obs
  agreement inside the observed band.
- Open at key level: the K-obs band adds a faint junction artifact and the K-obs-FREE composite looks as
  good — but K-obs's real role is 3D (pinning true content across views so the fit does not average
  per-view inventions); the arc+fit smoke tests that, not the key.
- Artifacts: output/editing/fv/mip360_kitchen/g5_probe/ (grids, gates in compose/metrics.json).

## 7c. Arc + fit smoke — OUTCOME (2026-11-29 ~01:15, analyst-ruled): VALIDATED THROUGH THE FIT
- Validated: seeds on the fitted support plane (23.5k, 0.86 inliers); same-view gate on 40/40 VACE frames;
  replay hole-masking asserted over 119 cameras; outside-hole PSNR within band; no floaters (55 vs bar 470).
- Result: largely clean removal at 0-52° (reel review found a small residue fleck at the placemat edge
  at 0°); coherent at 86-107° with colour bleed; AT THE FAR SIDE (131-133°, never in
  the arc) the residue smear is MUCH REDUCED BUT NOT GONE — a pink-dappled patch + a dark blotch on the runner.
- LEVERS for the real G5 run: (1) a SECOND KEY on the far side (~130°; same single-image removal recipe +
  same-view gate, K = the arc's reprojection of the first fill, new-key trust ≤ 60°) — the G3 stall rule
  transfers directly; (2) PRE-CLEAN the residue rows in 3D before filling (label-boundary / mixed rows inside
  the object's support, per hole_decomposition.json): prune them or mark them G in EVERY view — the smear is
  not only in the key's G; (3) observing-photo HOLD WEIGHT (real photos pin the runner's true colour), then
  the gen7 / Lab colour transfer as fallback.
- Production path: the vse_s3 k1 pattern + the removal-specific pieces (plane seeds, hole-masked replay,
  single-image removal key, same-view gate). Artifacts: output/editing/fv/mip360_kitchen/g5_probe/smoke/.

## 8. Rules that apply (house)
- Every fit gets the 10-view replay video; keep and show renders of every intermediate step.
- Grids ≥5 views, every column titled. New codes → GLOSSARY same turn.
- Smoke first; ask before full/14B runs. Commit/push only when asked.
- Visual judgment decides; metrics advise (with noise bands).

## 9. Addendum (2026-11-28 night): hold groups for earlier keys — validated
A replayed earlier key served at ~0.4% of draws ERODES steadily (~2 dB per 500 iterations; measured 50.6 →
40.2 → ~32 across two fits); a dedicated hold group at ~0.05 post-key draw share HOLDS it (±1.5 dB). For
removal this applies directly: the REAL reference photos that supervise the kept background are "earlier
keys" — give each its own hold group (normalised across many), or later fits will slowly erode the true
background while serving the fill. The ledger's at-risk map monitors exactly this.
