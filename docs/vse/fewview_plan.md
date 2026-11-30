# FV study — few-view fine-tuning that does not destroy unseen views

Revised plan, 2026-11-27. Replaces the externally-drafted "Phase 0–4 agent plan" (kept nothing of its
Phase 0; its diagnosis phase is largely already answered by our own prior repos — see §1). Written for
the agent that will execute it. Read `CLAUDE.md`, `docs/handoff/HANDOFF_VSE.md` and
`docs/vse/constrained_fit_proposal.md` first. New short codes (FV0…FV6, V_train/V_near/V_unseen, trust
box, gate τ) are in `GLOSSARY.md` §9.

**Goal.** Given the converged GW scene G0 (`output/recon/gw_beags/mip360_kitchen`), fine-tune on a narrow
continuous frontal arc of views and leave every other view essentially untouched. First with GT images
(so any unseen-view damage is purely an optimization artifact), then with edited images. End use: the
VSE loop (S4 and beyond) — this study's winner replaces the current binary lockout in the VSE fit, in
the direction already agreed in `constrained_fit_proposal.md` R7 (graded trust region / Fisher anchor).

**Goal ladder (user, 2026-11-27 night; take the next goal only when the previous one is reached):**
G1 few-view fit on GT views (= §3) → G2 few-view fit with **video-diffusion edits** (user
clarified: the VACE-generated arc frames, not per-view Qwen edits — Qwen only ever edits the key;
reuse the existing S3 key + VACE paste-back targets on the w1s2 base and refit them under FV-best in
place of lockout, so the result is directly comparable to the S3 fit; one synthetic-grade job may
run before it as a sanity check only) (= §4.1) → G3 iterative diffusion loop to a full edit (= §4b)
**Gates (user, before signing off): G1 passes on the §3 metrics bar; G2 and every later goal also
require a visual pass — the executing agent reads the rendered frames (replay-video stills, far/near
grids) and judges artifacts (floaters, haze, streaks, seams) and edit quality; metrics alone never
advance a goal past G1.** → G4 stretch: one more scene
(from the existing `output/recon/gw_beags` bases) + a second edit prompt on kitchen → G5 stretch:
inpaint a removed object (Qwen-remove the object in the arc views, fit under FV-best, judge the hole
from unseen views; kitchen bulldozer first, spinnerf_7 fallback). Per-goal output folders:
`output/editing/fv/<scene>/{g1_gt,g2_edit,g3_loop,g5_inpaint}/...` (G4 = same scheme under its scene).
A night-report artifact (https://claude.ai/artifact/Xkwj5kJUCpj3onxwKWrCoP) is republished at every
goal transition with the current status, tables, grids and videos.

**Cold-handoff line (if the managing session dies, start any new session — e.g.
`claude --model opus` — with this):** "ultracode. Read the memory `fv-study-state`, then
`docs/vse/fewview_plan.md` and `GLOSSARY.md` §9. Check `squeue -u amazzucc` and
`output/editing/fv/mip360_kitchen/g1_gt/*/metrics.json` for the current state, message the session
`bea-gs-gwrap-8e` (ListAgents) to re-split roles, and continue the goal ladder G1→G5 under the
recorded gates (G1 metrics bar; G2+ also a visual pass on rendered frames)."

---

## 1. What is already known — do not re-derive this

Two local repos ran this study before. Their results are the priors; the FV arms test whether they
transfer to the GW codebase (different rasterizer, densification, VSE losses).

### 1a. gsplat-multiview: the mechanism (docs/subset_finetune_handoff.md, subset_watch_handoff.md)

TartanAir Hospital_P010, 4.6M Gaussians, fine-tune on the 4 cameras of one rig, RowAdam, no
densification, 200–5000 steps:

- Naive few-view continuation: dropped views −0.15 dB mean / −2.92 worst at 200 steps; −1.16 mean at 5k.
- **Mechanism (measured by per-view error attribution):** 83–87 % of dropped-view error growth comes
  from Gaussians the pool only *grazes* — alpha·T in (0.001, 0.1). They pass the per-step update gate
  but not a real-visibility gate, so every step they take is driven by light leaking past geometry.
  The top offenders barely move (median |dxyz| 2e-5 scene units) — **they change opacity**
  (|dα| > 0.1 for 429/600, median 0.18). Damage is a staircase: a handful of specific batches do it.
- **Fix v03:** trainable set = only Gaussians with alpha·T > 0.1 in the training views
  (update gate ≡ selection gate). Dropped views: **−0.00 mean / −0.02 worst dB**.
- SelectiveAdam masking alone does not rescue anything (it fixes stale moments, not wrong updates).

### 1b. gs-atoms: the preservation recipe (docs/docs/handoff/HANDOFF.md cluster rounds, classbench; atoms/trust.py)

Converged 2M-Gaussian scene, continue training one camera cluster, drop the rest:

- Drop alone: −1.33 dB on dropped views; renders show smeared floaters and white haze — supervised
  Gaussians **balloon into frustums nobody renders** (2.2 % grow > 2× scale; one view −9 dB).
- Freezing unseen rows fixes their drift but not the ballooning. Adding the **trust box**
  (post-step projection around the pre-fit state: |dxyz| ≤ 0.5 voxel, log-scale growth ≤ log 1.5
  with shrinking free, raw opacity ± 1.0) gives +0.04/+0.05 on dropped views while the trained
  cluster gains *more* than under full supervision.
- Final recipe: masked optimizer + freeze-unseen 0.1 + trust box + one render of the held-out cameras
  freezing every row with contrib_max ≥ 0.01 there → **mean +0.00 / worst −0.04 dB** on dropped views.
- Adam hypothesis confirmed quantitatively: under plain Adam a row visible with probability p
  effectively steps ~1/√p × lr per visit (p = 0.01 → 9.4×). Masked, per-row-clock, bias-corrected
  Adam is ~1× at every p. (gsplat's SelectiveAdam deliberately omits bias correction — gsplat #604.)
- Visibility gate calibration (gate_study): gate on G·T, not alpha·T (opacity resets starve an
  alpha·T gate); threshold 0.1–0.2 ≈ precision/recall 0.82 against GT-depth visibility; each 10× on
  the threshold halves the leak through walls.

### 1c. This repo: constraints and half-answers

- Rasterizer already outputs per-Gaussian blend mass Σ alpha·T (B2, `vis` channel 4) and the training
  loop reads it once per step (B3). The VSE fit already has: masked optimizer + locks
  (`vse_anchor.py: optimizer_step :345`), anchor/keep/aniso losses, birth log, `--vis_gate`,
  `--evidence_gate`, `--sh_mode` (touch-diag workflow), warp targets (w1s2 base),
  `--warp_uncovered orig`.
- Already measured here: keep-loss costs 3–3.4 dB on covered pixels and breaks L_fs; `--vis_gate 0.1`
  **in the edit fit** gave little (but was never tested in a clean GT-fit benchmark — FV2 does that);
  ViewAdam in full training loses 3–4 dB (B4) — do not reuse ViewAdam here.
- Binding decisions (do not violate): **no colour-only fits** — geometry stays optimizable, so the
  end state must be a *graded* trust region, not mass freezing (binary freezing is allowed inside the
  GT benchmark as an oracle arm, not as the shipped mechanism); X1 stays off; w1s2 is the VSE base;
  every arm gets the 10-camera fit replay video; GPU: smoke first, ask before full runs; account
  IscrC_P2R-GS; `--data_device cpu`; frozen code snapshots for GPU jobs.

### 1d. Answers to the four opening hypotheses (evidence-backed)

1. **Skip SH > 0 first?** Yes as a control arm (FV1). But the measured drift is mainly *opacity*, and
   far-view glitter survived SH-zeroing probes — SH freezing alone will not close the problem.
2. **Depth/normal regularization?** Useful against ray-sliding and ballooning (L_d, L_fs, L_aniso all
   exist), but the prior studies reached ~0 dB damage *without* depth losses, via gating + trust box.
   Treat geometry losses as a supplement (FV5 add-on), not the core fix. Anchor depth to G0 only on
   low-residual regions once edits enter (Phase 3), or it fights the edit.
3. **Losses that keep the old status?** A plain L2-to-θ0 loss inside Adam does not work as intended —
   Adam renormalizes the combined gradient (ICLR-2026 "Decouple Optimization in 3DGS"; and our
   keep-loss cost 3+ dB). The working forms are *outside* the gradient path: post-step projection
   (trust box) or decoupled proximal decay, graded per row by an importance weight.
4. **Is Adam's scale invariance the problem?** Confirmed, quantified (1/√p over-stepping), but it is
   only half. The other half is *supervision*: grazed rows get updates whose gradient is not a view of
   them at all. Fixing step magnitude (masking + bias correction) without fixing *who* updates still
   leaves the damage. Update-set selection is the primary lever; optimizer repair is secondary.

---

## 2. Benchmark definition (Phase 1 — build, CPU + one smoke)

Scene: `mip360_kitchen` only (244 train / 35 test cameras, base G0 = `output/recon/gw_beags/mip360_kitchen`).
One scene is enough to pick a winner; a second scene (ask first) only to confirm the final arm.

**View split** (deterministic, written to `output/editing/fv/mip360_kitchen/split.json`):
- `V_train`: 8 contiguous training cameras centred on the S3 key camera K0 (the VSE arc geometry).
- `V_near`: the 4 training cameras adjacent to each end of the arc.
- `V_unseen`: all 35 test cameras + every remaining training camera, binned by angular distance from
  the arc centre (reuse S3's far band, 45–133°). Report per-bin.
- Targets for `V_train` in Phase 2 are the **GT images** (zero edit noise).

**Fitter**: new `gaussian_wrapping/vse_fewview.py` — a thin driver around the existing
`vse_s1.py fit()` that takes an arbitrary camera subset + GT targets and a `--fv_arm` switch; SLURM
`slurm/vse_fewview.sh` (debug QoS; a 1500-it fit is 2.5–4 min, so every arm fits in a smoke job).
Densification OFF for all of Phase 2 (prior studies were refine-only; densification is re-admitted
only in Phase 4 under the winner's constraints). 3000 its.

**Progress replay (user requirement, 2026-11-27): every run of every arm saves progress snapshots
(~20 along 0→3000 its) and gets the 10-camera fit replay video showing the fit evolving from
iteration 0 to 3000** (`slurm/vse_video.sh VIDEOS=fit_fan FIT_VIEWS=10 PROGRESS=20` mechanism; the
10 cameras = K0 + spread held-out cameras, as in S3). No arm is reported without its video.

**Metrics** (one script, `gaussian_wrapping/fv_eval.py`):
- PSNR/SSIM/LPIPS on V_train / V_near / V_unseen, each **both** vs GT and vs the G0 render
  (preservation is "vs G0"; the prior studies' dPSNR numbers are the comparison points).
- Per-Gaussian drift stratified by V_train blend mass w_i (B2 channel 4), buckets
  High / Med / Grazing (w in gate window) / Zero: mean+max |dμ|, |ds|, |dα_raw|, |dSH0|, |dSH>0|.
  This is the direct replication of the 1a mechanism — expect the Grazing bucket to dominate
  unseen-view damage via opacity; if it does not, say so loudly before building fixes.
- Error attribution on the 5 worst V_unseen views (blend-attribution style: which bucket's rows carry
  the error growth). Plus the standard renders: ≥ 5 views, grids with titled columns, and the
  10-camera replay video per arm.

**Checks before GPU**: unit tests for split determinism, bucket assignment, trust-box projection, and
gate ≡ update-set equality (login node: one test file per pytest run).

---

## 3. Phase 2 — arms on GT targets (debug QoS, one scene, ~10 smoke jobs; ask before anything bigger)

Every arm = FV0 plus exactly one change. Rank by: V_unseen dPSNR-vs-G0 (mean and worst), V_train
PSNR-vs-GT, drift table. Prior-repo expectations in brackets.

| Arm | Change | Expectation from priors |
|---|---|---|
| **FV0** | Naive: current fit, visible/sparse Adam, no extra constraint | unseen drops ≥ 1 dB; Grazing bucket, opacity drift [1a] |
| **FV1** | SH control: `--sh_mode` DC-only vs f_rest frozen vs free | helps colour sparkle, does not fix opacity drift [1d.1] |
| **FV2** | **Gate**: trainable set = rows with G·T (or blend mass) ≥ τ in V_train, τ ∈ {0.05, 0.1, 0.2}; moments untouched outside; update gate ≡ selection gate | the single biggest lever: ≈ −0.0 dB unseen [1a v03] |
| **FV3** | **Trust box**: port `gs-atoms/atoms/trust.py` semantics into `vse_anchor` (post-step projection, xyz ≤ 0.5 voxel, scale growth ≤ 1.5, α_raw ± 1.0) on ALL rows, no freezing | kills ballooning of supervised rows [1b]; geometry stays live (satisfies no-colour-only) |
| **FV4** | **Held-out freeze (oracle)**: render the non-arc cameras once, freeze rows with contrib ≥ 0.01 there | upper bound on preservation [1b]; NOT shippable to edits — its graded replacement is FV6 |
| **FV5** | **Replay**: G0 renders from cameras outside the arc mixed in at weight ~0.1–0.3 (GaussianUpdate-style; = our warp-target machinery with G0 as target) | protects without freezing; check it does not dilute the arc fit |
| **FV6** | **Graded anchor**: decoupled proximal pull to θ0 (outside Adam) with per-row weight I_i = blend-mass-in-all-views minus blend-mass-in-V_train (unseen-support proxy, cheap Fisher stand-in) | the shippable form of FV4; this is R7 from constrained_fit_proposal.md |

**FV7** (promoted from contingency to planned arm by the user, 2026-11-27 ~22:55 — "scale each
Gaussian's update delta by how much it changes the training render"): continuous per-row step scaling
by arc-visibility weight, GaussLearner-style (arXiv 2611.23736) but implemented like gs-atoms'
WeightedAdam (which won 15/15 cells there) — NOT ViewAdam (−3–4 dB here, B4). Run as its own arm and
as the fv2+fv7 combo.

Combine the two or three best into **FV-best** (expected: FV2 + FV3 + FV6 or FV5). Acceptance on GT
targets: V_unseen mean dPSNR-vs-G0 ≥ −0.05 dB, worst view ≥ −0.3 dB, V_train within 0.3 dB of FV0's
fit quality, no floaters in the replay video. (Priors reached −0.00/−0.04, so −0.3 worst is lenient.)

---

## 4. Phase 3 — edits (pre-authorized by the user 2026-11-27 evening: if FV-best passes the §3 bar,
continue into this phase and the §4b diffusion loop automatically, overnight, without asking again;
kitchen only, debug-QoS-sized jobs)

1. **Single-arc synthetic edit**: apply a consistent edit to the V_train GT images (global grade +
   one local object recolour). Verify the edit lands on V_train/V_near, V_unseen stays ≥ the Phase-2
   bar **vs G0 on pixels outside the edit's 3D support**, and measure how much FV-best's constraints
   resist the edit (tune τ, box widths, I_i scaling; the edit must be able to change geometry — no
   colour-only).
2. **Iterative 3-arc loop**: arc 1 frontal → G1; arc 2 overlapping ~30 % → G2; arc 3 side → G3.
   Check error compounding and that arc-1 content survives arc 3 (catastrophic-forgetting check).
   Re-admit densification here under FV-best (birth log on; children inherit the parent's box).
3. **Integration**: swap the VSE fit's binary lockout for FV-best (graded trust region), rerun the S3
   fan + chain on w1s2 base, and score against the S4 gate: far PSNR vs warped edit on covered pixels,
   far PSNR vs original render on uncovered pixels, split inside/outside the edit-camera hull.

### 4b. Iterative diffusion loop (the "see what we get" stage)

Continue the real edit chain (S4 direction: new keys/arcs where coverage C_E stalls) under FV-best,
with the **keep rule** inspired by ArtiFixer and G1NDiff (the user's paper; notes in
`global_edit_notes.md` §0): **already-edited-and-fitted content is reprojected into every new arc
frame as hard-kept pixels** — K class, pasted back bit-for-bit, VACE mask = keep — **the diffusion
generates only uncovered pixels, and the edit instruction is never applied twice to the same
content** (no snow-on-snow). This is the existing S2/S3 K/G/B machinery plus FV-best instead of
lockout; the new part is that *all* previously fitted edited surface (not just the last key) defines
K via reprojection. **User confirmed this interpretation 2026-11-27 night** (G1NDiff-style: edited
content is reprojected as hard-kept conditioning, never re-edited).

Each loop iteration ends with: fit replay video (0→3000, 10 views), the S4 gate numbers, and the
orbit video of the current model.

**Evidence-K (user, 2026-11-28 morning, for iteration 2+):** augment the warp-based K/G classes with
a continuous per-pixel edit-evidence map rendered from per-Gaussian labels (edited = gate-trainable,
edited-new = newborns, untouched = fix-ids, via the vis buffer): K = evidence high AND local fit
error low, warp authoritative elsewhere — warp holes are often well-reconstructed regions and should
not all go to the generator. Depth-guided fill per DATENeRF (arXiv 2404.04526); VACE has no depth
channel, so the port is depth-consistent masks + depth-guided key conditioning. Must respect the
warp-colour lesson: render-K may never bake the out-of-hull shell.

---

## 5. Deliverables

1. `docs/vse/fewview_report.md` — FV0…FV6 + FV-best table (all three view sets, vs GT and vs G0),
   drift-bucket histograms, the mechanism confirm/deny verdict, and the chosen VSE default flags.
2. Visual: per-arm comparison grids (RGB + depth + error map, titled columns) and the 10-camera
   replay video per arm; the 3-arc orbit video.
3. Code: `vse_fewview.py`, `fv_eval.py`, trust-box + graded-anchor flags in `vse_anchor.py`
   (defaults off), `slurm/vse_fewview.sh`, tests.
4. Glossary updated as codes appear; docs/handoff/HANDOFF_VSE.md §-entry when the study closes.

## 6. Literature anchor (verified 2026-11-27; all real)

Closest priors: CL-Splats (ICCV 2025, arXiv 2506.21117) — localized re-optimization after change
masks, measured the 40.8→20.8 dB forgetting; GaussLearner (arXiv 2611.23736) — per-Gaussian
reliability weights modulating adaptation and optimizer-state refresh; "A Step to Decouple
Optimization in 3DGS" (ICLR 2026, arXiv 2601.16736) — why loss-based regularization inside Adam
fails, decoupled per-primitive regularization; FocusGS (arXiv 2607.28834) — frozen base + delta layer
+ protection loss; Fisher-guided sparse-view 3DGS (arXiv 2606.20842; FisherRF ECCV 2024 is
view-selection, cite accordingly); GaussianUpdate (arXiv 2508.08867) — generative replay against
forgetting; gsplat issue #604 — SelectiveAdam's missing bias correction; DGE / GaussCtrl / EditSplat
for the multi-view-edit-then-fit loop. Full URL list in the research log
(session workflow wf_bfeee6d9-416).

## Addendum 2026-11-28 ~11:30 (user directives, mid-G3)
- **Judge visually**: the user ruled metrics misleading for the composite choice — the it1b winner is picked by
  visual inspection (brown line gone, bulldozer colour matches edit 1, seam invisible, snow continuous); metrics
  stay as sanity checks only (shell gate, arc G share ≤ 0.35). grid_variants.jpg now carries a K0-edited-key
  style-reference column.
- **New medium goal — training-free style harmonization of consecutive edits**: make edit 2's generated pixels
  match edit 1's visual style with training-free tricks. SoTA survey running (post-hoc colour/OT transfer,
  Poisson/pyramid seam blending, style-aligned diffusion via shared attention / reference conditioning — Qwen's
  request already carries a `reference` field). First instrument: `--k1_class_transfer lab`
  (= class-wise Lab mean+cov matching, the closed-form Gaussian OT map), tested in Job A3 (C6r-t / C2b-t).
- **Adopted anti-drift principle (analyst replies 26-27, drift literature)**: every harmonization target —
  the Qwen key reference, any Lab/OT transfer target, the VACE reference images — is EDIT 1 (K0's edited key
  or renders of edit-1 content), never edit N−1, so style drift cannot compound across iterations.
- **Q-probe result (2026-11-28 12:06, job 65412252)**: the reference was already passed but had no stated role;
  Q1's role-stating prompt alone binds the style (saturated yellow + light dusting ≈ K0's key, layout intact).
  Q2 (reference cropped to the bulldozer) hurts scene snow — full-key reference stays. Q3 (cfg 2.5) adds nothing.
  it1b key instruction = Q1's prompt (vse_qwen_probe.Q1_PROMPT), reference unchanged.
- **User directive (~15:30): Q5 continue-from-composite** — for the next key, test Qwen editing the keep
  composite itself ("complete this partially edited scene", reference kept) against the Q4 recipe; the VACE
  half of the idea (start from the composite) is already the pipeline. Registered with the analyst for the
  next-key Q-probe; current consolidation step unaffected.
- **User directive (~15:55): G3-P2 "global video polish"** — after full (even imperfect) sector coverage, an
  IN2N-style pass with VIDEOS: render trajectories from the fitted 3D (the anchor), VACE/Wan at PARTIAL denoise
  strength (noise/denoise back and forth), gentle refit, 1-2 bounded rounds. Purpose: blend the residuals the
  never-edit-twice keep rule can never fix (glassy cab, haze, uniform K1H- mediocrity). Constraints: anchored on
  K0's edited key every round (anti-drift rule), strictly after keyed coverage, bounded rounds. Feasibility note:
  partial denoise exists only on the open-weight Wan/VACE side (Qwen has no strength knob). Queued as the design
  decision after the consolidation fit; analyst to spec (mask regime, refit weights, gate).
- **G3-P2/V8 ownership settled (peer, ~16:05)**: V8 is unowned; THIS loop builds it in vse_s3.py after the
  peer's V6b port, one shared step, co-specced at consolidation close. Peer inputs: (1) σ 0.923 was V5
  (SDEdit from the UNEDITED composite, rejected — g_edit_strength 0.62); V8 re-noises an EDITED fit render,
  so σ 0.62/0.70 is the right regime. (2) Pins: `--pin x0 --pin_cells group --mask_mode group`, NO release
  (V1 35.47 beat V1dn 34.66; V2 group 37.26/ceiling 39.62), paste-back after decode; verify
  install_sdedit + install_x0_pin together get the SLICED timesteps (only co-exercised in V5 so far).
  (3) Depth trap: never let targets' own MoGe D_hat on VACE-GENERATED pixels enter the target depth
  (V6 diag: generated snow 8-10% in front of the bulldozer, body turned G); reuse the peer's
  `--chain_dt_own drop` + `--chain_keep_k 1` rule in V8's K warp. (4) Parametrise start state
  (FV-best consolidation state vs peer's refit_all) and the path set, not the pipeline.
- **P2 spec amendments (analyst reply 39)**: (1) REQUIRED CPU test before any P2 GPU job — install_x0_pin on a
  sliced schedule at σ 0.70/0.62/1.0: hook fires on every remaining step only, pinned latent cells equal the
  E-warped-K encoding (max|d|=0 at the end), unpinned cells start from the noised guide at exactly σ.
  (2) The MoGe trap applies twice: pins use only E's own depths (never MoGe of generated pixels); polish targets
  are PHOTOMETRIC ONLY at W 0.5 (no L_d on generated pixels; geometry moves via photometric loss inside the
  trust box — satisfies no-colour-only without importing generated depth). V8 waits if the peer's fix fails
  validation. (3) Gate addition: depth-drift map vs the consolidation state on the bulldozer at 3 polish-path
  frames; >5% forward pull flags the contamination.
- **User idea: multiview-editor anchors (~16:05) — resolved by recon**: Omni-3DEdit already tried on this exact
  edit and dropped (anchor-only propagation, 17.9 dB chunk disagreement); EditSplat global smoke inert + MFG
  hallucination (local-edit regime). In-regime but not in tree: DGE (repo's named backup) / GaussCtrl — optional
  half-day checkout only after G3-P2 shows its ceiling. Synthesis: the fitted 3DGS's renders ARE the consistent
  dense anchors — the idea reduces to G3-P2/V8 + T4 two-anchor VACE (un-deferred as the bridge mechanism).
- **Consolidation CLOSED without a cleanup fit (reply-42 tree, third branch, ~17:00)**: render-only cleanup
  tried five ways. V1 (newborn prune): plume −0% — newborns innocent. V2/V3/V4 (supervision-targeted revert,
  incl. outside-S1): plume −82% but STRIP THE EDIT (bare wood, placemat mesh) — the fitted snow layer extends
  beyond S1, so supervision/support proxies overlap the edit. V5 (attribution: plume mass ≥1px ∧
  plume/(plume+edit) ≥0.8): only 170 rows, 157 of them GATE-FIXED (pre-it1b fog), plume −3%. CONCLUSION
  (recorded for the paper): the plume is carried by the edit's own narrowly-seen snow — no row-level surgery can
  separate them. Consolidation fit SKIPPED; the heal folds into G3-P2's refit; P2 path (a) covers orbit 126-133
  explicitly; the plume is P2's first residual.
- **Reply-43 P2 notes**: (1) exposure mechanism (non-blocking, report): the 157 gate-fixed fog rows likely
  predate it1b and became VISIBLE through exposure (it1b changed occluders/brightness around them) — CPU check:
  render the 170 rows alone (start vs it1b state) at orbit 128; identical = exposure. (2) BUILD REQUIREMENT:
  after P2 computes its gate over the polish-path cameras, assert ≥90% of V5's 170 rows (and V2's high-plume
  rows) are TRAINABLE — otherwise the gate used the wrong cameras and P2 cannot touch the plume.
- **Ledger GPU smoke PASS (~17:10, jobs 65429411-13)**: byte-identity unattainable (the fit itself is
  run-to-run nondeterministic on GPU — rasterizer atomics; l0a ≠ l0b with ledger off), so the criterion fell
  back to the envelope test: the ledger arm's per-tensor deviations (max/mean) are statistically
  indistinguishable from the pure nondeterminism envelope. Overhead 4.5% (tripwire quiet), ledger.pt+json
  written, target_draws instrumentation live in fit stats. Ledger CLEARED to ride P2's refit.
- **Reply-44 noise rule for P2**: the fit is nondeterministic, so P2a/P2b-vs-P2c numeric differences are read
  against run-to-run noise (L_fs ±0.05 pp, key PSNR ±1-2 dB, tensors at the envelope); visual judging primary;
  any quoted number carries its noise band; a verdict hinging on a small numeric gap → rerun P2c at another seed.
- **Reply-46 conditions for any future P2-GSI arm (to live in the gsi branch's docstring)**: (1) pin COLOUR is
  never the fit render regardless of classifier — a GSI-K cell without E-warp colour is NOT pinned (goes soft,
  regenerated at σ); (2) GSI classification (edit state ≈ e(p)) must be ANDed with the cone-lobe direction gate
  (s ≥ ev_hi at the frame's direction), on by default — else back-view grazing content is wrongly kept (the C6
  error); (3) P2-GSI runs an A/B against the winning ewarp arm (same paths/σ/seed, visual-first, same gate),
  never replaces it by default. Handoff line: for removal, "kept = observed background per the fitted state +
  visibility", not raw reprojection (GSI-R > warp-K and C6k > C1 agree).
- **P2 CLOSED (reply 51, ~23:20)**: VACE polish adds NO visible value at σ 0.62-0.70 on this scene (two
  control-matched rounds; fog curtain and glassy cab persist in ALL arms — honestly open as G3 residuals;
  future levers: higher σ + K0-style guard, T4 bridge, GSI pins). Plume count rise = misleading #5 (diffuse
  low-alpha fog → denser near-surface content). **Consolidation state = P2c-r3 provisionally** (it1b + 2000-it
  warm refit + K0 hold; all sanities green; K0 42.0, K1 and arcs better than it1b) — visual confirm at video
  time vs it1b, else it1b stays showcase. **NIGHT'S KEY PROCESS FINDING — K0 HOLD GROUPS**: it1b's assembly
  served K0 at ~0.4% of draws → steady erosion (50.6→40.2→~32); an accidental key slot over-healed (+9.6);
  a dedicated hold group at 0.05 post-key share HOLDS (~42). General G3 rule: newest key = key slot; EVERY
  earlier key = its own ~0.05 hold group (normalised); arcs/fan inherit replay. Without hold groups, every
  iteration erodes earlier keys — cumulative forgetting by design. Ledger at-risk map = the monitor.
- **G3-BEST CONFIRMED = P2c-r3 (reply 55 CONCUR, 2026-11-29 ~02:45)**: the provisional ruling above is now
  final — on the frame-128 crop (cmp_064.png, plume frame) and the full it1b-vs-P2c orbit side-by-side there is
  no view where it1b wins; P2c-r3 is equal-or-crisper everywhere. **The G3 consolidation recipe, canonical**:
  it1b composite and fit + a 2000-iteration warm refit under the same assembly with a K0 hold group at 0.05
  (it1b's assembly plus the hold, nothing else). State: output/editing/fv/mip360_kitchen/g3_loop/it1b/p2/p2c/.
  Report v26 updated; reel assembling into output/figures/reel/mip360_kitchen/final/.
- **Daylight fix list APPLIED early (2026-11-29 ~03:20, hold window granted by the peer)**: (1) p2_eval
  depth-drift flag fires on the pulled-pixel SHARE > 5% (P2_DEPTH_FWD_SHARE), not any single pixel — pass key
  renamed bulldozer_forward_pull_share_le_5pct; (2) p2_eval plume/orbit regions computed once from the START
  render (vtest-comparable across arms and states); (3) LEGACY_FLAGS["p2_fit"] = {p2_p_polish: 0.0,
  p2_k0_hold: 0.0} so pre-hold-round records go stale instead of resuming silently (+ regression test in
  test_p2.py). test_p2 16 pass, test_g3 25 pass. None of these change any night verdict (all were made on the
  grids / raw numbers per the analyst's rulings).
- **Peer haze-artefact check NEGATIVE (2026-11-29 ~03:40)**: the peer (s3_orig GSI chain) found its round-3/4
  haze is a runaway densify lineage (splits of one original growing into white sheets >15x birth scale after
  the final prune) and suggested the same check on our states. Ran it on it1b/k1_fit and p2c/p2_fit
  (growth_check.json beside the p2c state): 0 newborn rows beyond 10x/15x/20x birth scale in either state, at
  any opacity. The FV bundle's trust box + shrink cap + newborn-only prune/split evidently prevents that
  failure class here. The consolidation finding (fog = the edit's own narrowly-seen snow, not separable by row
  surgery) STANDS; the fog-curtain levers stay as listed (higher sigma + guard, T4 bridge, GSI pins).
