# Constrained full-parameter VSE fit: proposal + critique (2026-11-27)

Research workflow wf_d792ea68-664 (literature, code status, CPU streak diagnosis). CPU scripts: `docs/vse/constrained_fit_scripts/`. Part 1 is the proposal; part 2 is an adversarial critique that corrects it (read both: the critique changes the ranking).

---

# Part 1. Proposal

# Proposal: constraining the full-parameter VSE fit from few narrow-baseline edited views

Scope. This extends `docs/vse/geometry_priors_and_vidsplat.md` (the prior doc). It does not repeat its sections 1-3
(GaussianEditor anchor, ProEdit, VidEdit3D, L_fs / L_far / L_front, top-1% densify). Every fit below keeps
optimising xyz, scale, rotation and opacity, and may densify. Colour-only fitting is ruled out (user, and
`docs/vse/vfv_colour_only_plan_superseded.md`). No repo file was edited and no GPU job was run.

Words used here (glossary entries proposed at the end):
- **born rows**: Gaussians created during a VSE fit (seeds and densify children).
- **split children**: densify children made by splitting a large parent.
- **needle**: a Gaussian whose longest axis is more than 5x its middle axis (s1/s2 > 5).
- **big needle**: a needle with s1 > 2 cm and opacity > 0.5.

---

## 1. What the CPU diagnosis says causes the streaks

States read: original PLY, S2 key, S3 fan, S3 chain (`output/editing/vse/mip360_kitchen/...`). Scripts and numbers are in
the scratch folder listed at the end.

1. **The needles are born rows, and almost all of them are split children.**
   - Big needles in the fan state: 3,210. Original rows 20%, key densify children 27%, fan densify children 52%,
     seeds 1%.
   - New check today: 97-100% of the big needles born in each fit are split children (birth size above GW's
     clone/split limit, 0.01 x extent).
   - Needle share: split children 39-48%, clone children 10-12%, seeds 1-10%, original free rows 11-13%.
2. **The shape is set at birth.** It does not grow afterwards.
   - For needle children, s1 now / s1 at birth has median 1.06-1.11. Only 19-24% grew more than 1.5x.
   - Split in GW (`scene/gaussian_model.py:2117-2126`) keeps the parent's rotation. It divides every axis by 1.6,
     so the axis ratio is kept. It places children along the parent's axes, so a long parent becomes a row of long
     children: a streak.
   - Children are candidates again at the next densify (`vse_s1.py:819`). So needle lines get split again.
     Children born late are worse: 30% needles (iterations 1-1000), 43% (1000-2000), 59% (2000-3000).
   - Open point: the birth snapshot stores only the largest axis (`vse_anchor.py:183`). So we cannot tell whether
     some children also had their middle axis shrink. The ablation logs the full 3-axis birth scale.
3. **The needles lie in the surface plane, on the surface.**
   - Long axis off the surface for only 9-16%. Long axis along the K0 ray for 14-16% (10% by chance).
   - Median distance to the nearest original centre: 0.5-0.6 cm.
   - They are lateral streaks, not depth smears. A "move only along depth" rule alone will not remove them.
4. **Key-born needles are never repaired.**
   - Needle share of key-born rows: 34.1% after the key fit, 33.7% after the fan, 34.0% after the chain.
   - 1,455 key-born rows get geometry-locked at the end of the key fit (`vse_s2.py:802-803`, Q0 outside S). 43% of
     them are needles, frozen for good.
5. **Many born rows leave S.**
   - Only 52% (key), 42% (fan), 39% (chain) of born rows still have their centre inside S grown by 2 voxels.
   - Needle share outside: 29-36%. Inside: 13%.
6. **A view-count or baseline score does not find the needles.**
   - 98% of free original rows are inside all 49 fan frustums. The max ray angle is 20-30 deg for most rows.
   - Spearman of angle vs needle: +0.10 to +0.12 (more needles at larger angle, the wrong sign for the idea).
   - Low-baseline free rows (< 12 deg) do move more, but they are 0.6% of the free rows.
   - The proxy ignores occlusion. A true conditioning score needs per-row contribution (alpha x T) per view, which
     the rasterizer already returns (`vse_s2.vis_stats`, `vse_s2.py:476`), at about 1 min of GPU per state.
7. **Original free rows change little in shape, but drift laterally.**
   - New needles among them: +1.1 points (10.1% to 11.2%).
   - Centre moves p50 0.72 cm, about 3x their own s1. Only 25% of the move is along the K0 ray.
8. **Context that changes the framing.** 76% of all rows (705,927 of 926,050) already have locked geometry. Those
   rows are colour-only today, from the S1b lockout default (`vse_s2.py:779-780`). They make no streaks, but they
   are exactly the colour-only case the user rules out for the scene as a whole.
9. **Already fine, no action.** The 3D smoothing filter of children is computed over the 244 training cameras plus
   the arc frames, the key and the probes (`vse_s1.py:424`, `:826`). The literature sweep's "one-line filter check"
   is therefore already satisfied.

**Summary.** The streaks come from how we grow new Gaussians (split of large, already elongated parents, repeated
over the fit), from born rows escaping S, and from the key fit locking its own needles. They do not come mainly from
weak view coverage of existing rows.

---

## 2. Ranked interventions

Effort is code plus CPU tests. "Precedent" lists only papers whose mechanism was read (verified). Unverified ones are
marked. Expected effects are guesses until the ablation runs.

### R0. Prerequisites (do first, about 1 h)
- **Fix the `vg_base_front` inheritance.** It is registered as "parent" (`vse_s1.py:495`). Children of
  teacher-accepted rows are then exempt from L_front and the veto (214 offender rows in the needle study). Make
  children not inherit it (AND with `vg_orig_id > 0`, as X1 does at `vse_s3.py:690`). 5 minutes.
- **Log the full birth scale** (3 axes) and the birth type (clone / split / seed) as row extras. About 10 lines in
  `AnchorState.densify` (`beags/vse_anchor.py:414`). This closes open point 1.2.
- **Streak metrics** (section 3). Without them no arm can be judged.

### R1. Shape-aware growth: stop making needles at birth (rank 1)
- **What.**
  1. In `AnchorState.densify`, a split parent with s1/s2 > r_split (default 3) is split **along its long axis
     only**. Two children at ±0.5 s1 along that axis, s1 halved, s2 and s3 kept, so the ratio halves each time.
  2. Simpler first version (about 10 lines): after the split, clamp each child's s1 to r_birth x s2 (default 5).
  3. Children whose parent was itself born in this fit may not split again within 300 iterations. This breaks the
     lineage effect (point 1.2).
  4. Stop densifying earlier in the key fit: `--densify_until_frac 0.4` instead of 0.67 (flag exists,
     `vse_s1.py:253`). The last third of the key children are 59% needles.
- **Precedent.** Spectral-GS (SIGGRAPH Asia 2025, verified): shape-aware splitting by spectral entropy, because
  needles have small positional gradients and standard splitting keeps their shape. LoopSparseGS (TIP 2025,
  verified): split oversized ellipsoids in sparse views. AD-GS (SIGGRAPH Asia 2025, verified): floaters born in
  growth phases are not removed by the photometric loss, so growth is kept in short phases.
- **Where.** `beags/vse_anchor.py:414-491` (after `densify_and_split_radegs`, on the `new` mask). Items 3-4:
  `vse_s1.py:617-619`, `:819`.
- **Already there.** `candidates`, `budget` and the `new` mask. Nothing shape-aware.
- **Effort.** Clamp: 1 h. Long-axis split: 3 h (own split instead of the GW call; same lock asserts).
- **Risk.** Low. Real thin structures (cabinet edges, the snow rim) may need more rows. The key fit may lose
  0.1-0.3 dB if it relied on long splats.
- **Expected effect.** Big needles from children (79% of the fan total) should drop by more than half. Key PSNR:
  small loss, within noise. Arc replay: neutral.

### R2. Shape trust region during the fit: anisotropy and size caps (rank 2)
This is the user's trust-region idea (a), keyed on **shape**, not on view count.
- **What.**
  1. Hinge on the axis ratio, per row: `L_aniso = mean_i w_i · relu(log(s1/s2) − log r_i)`.
     - Born rows: r_i = 5 (the original p90).
     - Free original rows: r_i = max(5, their ratio at the start of the fit). They may not become more needle-like
       than they were. Their legitimate edge shapes stay.
     - Locked rows: not included (they cannot move).
  2. Size cap in pixels: `relu(s1 · f / z − p_max)` in the best edited view of the row, p_max = 6 px (original
     free rows: p90 is 4 K0 pixels; born rows today: 16-38 px).
  3. At every prune step, born rows above 2 r_i or 2 p_max are pruned (with the 200-iteration grace). Prune only
     before the final prune, so repair steps follow (lesson from X1: a prune without repair cost 3.5 dB).
  4. Optional: the effective-rank loss instead of the ratio hinge, with its s_min term (it pushes towards discs).
- **Precedent.** PhysGaussian anisotropy hinge (CVPR 2024, verified). Effective-rank regularisation (NeurIPS 2024,
  verified; needles 16,320 to 23 on DTU at equal Mip-NeRF 360 PSNR). WonderWorld FLAGS Nyquist scale
  s = d/(√2 f cos θ) (CVPR 2025, verified) for the pixel cap.
- **Where.** New loss after `vse_s1.py:743`, computed on `_scaling` only (no extra render). Prune rule in
  `prune_step` (`vse_s1.py:876-905`) next to `standard_prune_mask` (`beags/vse_anchor.py:495-501`). "Best edited
  view" depth: from the target cameras of the fit (CPU projection of centres, once per 100 iterations).
- **Already there.** Only the size prune at 0.1 x extent ≈ 0.5 units. It never bites born rows (their p99 is 0.44).
- **Effort.** 1.5-2 h.
- **Risk.** Low on born rows. Medium on original free rows (edge detail at the key); hence the relative cap.
- **Expected effect.** Removes what R1 still lets through, including children that stretch after birth (19-24%).
  Key PSNR: −0.1 to −0.3 dB. Replay: neutral.

### R3. Containment of born rows (rank 3)
- **What.** At each prune step, a born row whose centre is outside S grown by 2 voxels is pruned. Exempt rows with
  real K0 mass (the existing K0-mass exemption: `key_mass_fn`, `vse_s3.py:816-822`, used at `:696`), because X1 showed the key needs some rows in
  front of D0. Also AND `S.grown(2)` into the densify candidates (`vse_s1.py:819`), so no child is born outside S.
- **Precedent.** CL-Splats (ICCV 2025, verified): Gaussians that leave the changed region's bounding sphere are
  pruned. Without such limits, "optimisation degrades less-observed areas" (PSNR 40.83 to 20.77). GaussianEditor's
  mask-only prune is in the prior doc.
- **Where.** `FreeSpaceGuard.extra_veto` (`vse_s3.py:744-759`) for S3; a `prune_hook` for S2.
- **Already there.** S, `SupportGrid.contains`, the newborn guard, the K0-mass exemption.
- **Effort.** 1 h.
- **Risk.** Medium. S is S_key, 1.6% of K0, never grown from arc evidence. Containing to it may starve arc-only snow.
  Measure the key and replay drops.
- **Expected effect.** Hits the 48-61% of born rows outside S, which carry 29-36% needles.

### R4. Do not lock needles at the end of the key fit; end each fit with a consolidation phase (rank 4)
- **What.**
  1. At key end, before the Q0 lock (`vse_s2.py:799-803`), key-born needles (s1/s2 > 5 or s1 > 6 px) are not
     locked. Either prune them and run 200 repair steps, or reset s1 to r x s2 and run the repair steps.
  2. The last 25% of every fit (key, fan, chain): densify off, R2 caps on, only the key, the replay targets and the
     geometry teachers (no new VACE frames). All parameters stay free. Rows created only to match far VACE pixels
     lose their reason to exist and get pruned or pulled in.
- **Precedent.** GaussianObject (SIGGRAPH Asia 2024, verified): the last 1200 of 4000 iterations use only the
  reference views. GenFusion (CVPR 2025, verified): the generated-view weight goes back to 0 at the end
  (sin schedule).
- **Where.** `vse_s2.py:799-803`; `vse_s1.fit` (the plateau and `prune_until` logic already split the fit into
  phases, `vse_s1.py:560-600`).
- **Already there.** `prune_until` at 80% of the fit, then repair steps.
- **Effort.** 1.5 h.
- **Risk.** Low. The consolidation phase shortens the time on arc frames, so arc fit quality may drop a little.
- **Expected effect.** Removes the 1,455 locked key needles and stops key-born needles from reaching S3.

### R5. Step-size trust region in units of each row's own size (rank 5)
This is the second part of idea (a). It bounds how far geometry may move per step, not whether it may move.
- **What.** After `optimizer_step`, clip each free row's step:
  - centre: the step in the row's own frame, |Δx_k| ≤ κ · s_k along each axis k (κ = 0.1 per step);
  - log-scale: |Δ log s| ≤ 0.02 per step; rotation: ≤ 1 deg per step.
  - κ_i is scaled by a coverage factor c_i in [0.25, 1] from the per-row contribution mass over the edited views
    (`vis_stats`), relative to the same mass over the 244 training views. Rows the edited views barely touch move
    least. Because the frustum proxy is saturated (point 1.6), c_i must come from contribution mass, not frustums.
- **Why.** Adam's step does not depend on the gradient size (our docstring at `vse_s1.py:553` says so). A row that
  one narrow view barely constrains still takes a full step. The clip restores the notion of "small evidence, small
  move". It also bounds the lateral drift of free original rows (median 3x their s1, point 1.7).
- **Precedent.** 3DGS²-TR (ICML 2026, verified): per-Gaussian trust region as a Hellinger bound, which gives
  |Δμ| proportional to the Gaussian's own extent along each axis. InstantSplat (verified): per-point learning rate
  from confidence. FisherRF (ECCV 2024): per-Gaussian diagonal Fisher, additive over views. Verified by the
  sparse-view sweep, only search snippets by the generative sweep; treat the exact formula as unverified.
- **Where.** Next to `apply_s_xyz_mult` (`vse_s1.py:550-556`, call at `:813-815`). The coverage factor is a new
  helper in `beags/vse_geom.py` using `vse_s2.vis_stats`, stored as a row extra with "parent" inheritance.
- **Already there.** `apply_s_xyz_mult` (S membership only, xyz only). The per-group masked optimizer
  (`beags/vse_anchor.py:338-356`).
- **Effort.** Clip: 2 h. Coverage factor: +2-3 h and one GPU minute per state.
- **Risk.** Medium. A clip slows the key fit. Start with the clip on born rows and free original rows outside
  S grown by 2 voxels; keep κ = 1 inside S so the key keeps its speed. Adam moments still see the unclipped step
  (CL-Splats notes this leak); acceptable for a clip.
- **Expected effect.** Small on the needle count (they are set at birth). Larger on the glittery fragments that
  come from small rows drifting off the surface. Neutral on key PSNR if κ = 1 inside S.

### R6. Surfel seeds on the prior surface with depth-only motion (rank 6; the user's idea b, adapted)
- **Decision: adapt.** Seeds today are only about 1,860 rows (1,569 key, about 290 fan, 2 chain). They are already
  sane: 0.9-9.5% needles, 2-7 K0 pixels. Making them depth-only alone changes little. The idea pays off only if
  seeds **replace** split densification as the source of new mass. So R6 has two parts.
- **What.**
  1. Surfel seed: centre on D_hat, x = o + (d + δ) r. Rotation with the short axis along the normal (finite
     differences of D_hat; MoGe-2 normals are not saved today, `vse_moge.py:358-361`, a 1-line change plus a MoGe
     rerun). Scale (σ, σ, 0.1 σ), σ = Nyquist footprint of the seeding view. Opacity 0.1.
  2. For the first third of the fit only δ moves (|δ| ≤ 3 σ_MoGe), and in-plane scale is tied (s1 = s2). After
     that, all parameters are free under the R2 caps. Children of seeds inherit the R2 caps.
  3. Drop seeds at grazing angles (n·v < 0.15) or across depth edges (`vg.depth_discontinuity`). Drop seeds within
     one footprint of an existing Gaussian.
  4. Arm "seed-only growth": in arc fits, gradient densify off; seeds on every accepted frame at stride 2 (not only
     frames 33 and 61, `vse_s3.py:1036`).
- **Precedent.** CoherentGS (ECCV 2024, verified): one Gaussian per pixel moving only along its ray, scale and
  rotation fixed for the first 8k iterations, then freed. WonderWorld FLAGS (CVPR 2025, verified): pixel-aligned
  surfels from depth and normal, Nyquist scale, opacity 0.1, no densification. RI3D (ICCV 2025, verified): opacity
  0.1, 1.4 px footprint. GaussianPro (ICML 2024, verified): new Gaussians from propagated depth and normal.
  ViewCrafter (verified) and ReconX (verified): no densification when fitting generated frames.
- **Where.** `beags/vse_geom.py:444-460` (`seed_points`), `vse_s1.py:452-473` (`with_seed_rows`), the δ
  reparametrisation as a projection after each step next to R5 (`vse_s1.py:813`), not an autograd chain.
- **Already there.** D_hat, U, seeds on the D_hat surface, the teacher seed filter (`vse_s3.py:626-632`).
- **Effort.** 4-6 h, plus a small MoGe GPU rerun for normals (optional).
- **Risk.** Medium. Frame conventions, the 3D filter of thin surfels, interplay with L_dn. Seed-only growth may lack
  mass where S3 needed 46,586 densify children; the key fit keeps densify (with R1).
- **Expected effect.** If seed-only growth holds key and replay PSNR, it removes the fan- and chain-born split
  children entirely (52% of the big needles). Otherwise R6 is a small gain on top of R1-R2.

### R7. Graded unlock of the geometry-locked rows (rank 7; later, high risk)
- **What.** The user's constraint (geometry and appearance are entangled) applies to the 76% of rows that are
  colour-only today. Replace the binary lockout outside S with free geometry under R2 (relative caps), R5 (step
  clip with coverage factor) and an anchor to the original values weighted by the 244-view contribution mass
  (EWC style): `λ Σ_i F_orig,i · |θ_i − θ̂_i|²` over xyz, log-scale, rotation, opacity.
- **Precedent.** CL-Splats (verified) for the failure mode. CGS: Continual Gaussian Splatting (Pacific Graphics
  2025): Fisher-weighted update of non-sensitive Gaussians. **Not verified** (paper not readable).
- **Where.** `vse_s2.py:779-780` (lockout), `AnchorState.anchor_loss` (`beags/vse_anchor.py:518-547`) extended with
  log-scale and rotation terms and a per-row weight.
- **Effort.** 3-4 h plus GPU arms.
- **Risk.** High. The S1b arms made lockout the default because those rows moving caused outliers. Only try after
  R1-R4 pass, judged by the streak metrics.
- **Expected effect.** Better snow shading and thickness on the far side (the actual reason for the user's
  constraint). It may add streaks if the caps are loose.

### R8. Lower-ranked items, cheap to add to an arm if wanted
- **Loss routing** (DNGaussian, CVPR 2024, verified): depth, front and free-space losses send gradient only to
  xyz and opacity, not to scale and rotation. Low value here, because the needles are in-plane and come from split,
  not from depth losses.
- **Softer loss on G pixels** (CAT3D, FlowR, ReconX, all verified): L2 + LPIPS instead of L1 on G pixels, plus the
  CAT3D angle weight exp(−b (θ/25°)²). L1 keeps pushing on outlier pixels, which rewards thin splats. Cheap
  (`vse_s1.py:509-517`).
- **Opacity decay on born rows** (Binocular-guided 3DGS, NeurIPS 2024, verified): alpha × 0.995 per step on born
  rows; rows supported by several views regain it.

---

## 3. Minimal ablation plan on the existing S3 smoke

Constraints: debug QoS, ≤ 30 min per job, ≤ 4 queued jobs. Account `IscrC_P2R-GS`. Frozen code snapshot per batch.

### 3.1 Metrics that see streaks
1. **Needle-mass share at held-out training cameras (new, main metric).**
   - Render with `colors_precomp` = [needle indicator, born indicator, 0], all rows rendered so they occlude.
     Needle indicator: s1/s2 > 5 and s1 > 3 px at that camera.
   - Report the share of alpha mass from needle rows that are born or changed, per camera.
   - Two camera sets: "near" (within 25 deg of K0, not edited) and "far" (more than 45 deg from K0).
   - Reference: the same render of the original model (only its own needles).
2. **Big needles by origin** (CPU, the scratch scripts `rows.py`, `report.py`, `birth2.py`): count of big
   needles by origin (original / key-born / fan-born / chain-born; split / clone / seed), and the share of born
   rows outside S grown by 2 voxels.
3. **Leave-one-arc-out (LOAO).** A new flag `--hold_arc A` drops arc A's targets and seeds from the fan fit
   (`vse_s3.py:1238-1260`). Score the fit at A's 16 accepted frames against A's VACE frames:
   - PSNR and LPIPS on G pixels only (W > 0 and not K; K pixels leak the warped key);
   - depth error vs A's D_hat on its depth mask;
   - needle-mass share at A's cameras.
   - Hold out U (the most distinct arc). A VACE frame is one sample, not ground truth: compare arms against each
     other, not against a bar.
4. **Existing S3 bars.** Key replay drop (≤ 0.5 dB; run-to-run noise about 0.2 dB), replay drops of H+, H−, U,
   L_fs violations with the edit-aware teacher (≤ 1%), probe alpha excess (≤ 2%), locked rows bit-identical.
5. **Renders.** For each arm, a grid of ≥ 5 views: 3 far held-out training cameras, 2 held-out-arc frames. Columns
   with titles: "Original GW", "Baseline fan", "Arm fan", "Needle mass, baseline", "Needle mass, arm".

### 3.2 Arms
Tier A: fan fit only, `FROM=fan_fit` on the `render_x0eval` inputs (about 17 min). Tier B: key fit + fan fit, both
reusing the existing VACE and MoGe inputs (about 25 min). Tier B needs one new flag: start `fan_fit` from another key
state while keeping the run dir's targets. Caveat: those targets were made from the old key state.

| Arm | Tier | Content | Question |
|---|---|---|---|
| `base` | A | current defaults, twice (two seeds) | noise of every metric |
| `grow` | A | R0 fix + R1 (birth clamp, no re-split for 300 it) | does shape-aware growth remove fan-born needles? |
| `grow_cap` | A | `grow` + R2 + R3 | caps and containment on top |
| `grow_cap_clip` | A | `grow_cap` + R5 step clip (κ = 1 inside S, no coverage factor) | does the clip remove the fragments? |
| `key_grow_cap` | B | R1 + R2 + R4 in the key fit (`--densify_until_frac 0.4`), then `grow_cap` in the fan | do key-born needles go away, at what key PSNR? |
| `seed_only` | A | `grow_cap` + R6 seed-only growth in the fan | can seeds replace split growth? (only after R6 is coded) |
| `loao_base`, `loao_best` | A | `base` and the best arm with `--hold_arc U` | does the best arm generalise to an unseen arc? |

Order: `base` x2, `grow`, `grow_cap` first (one batch of 4). Then `grow_cap_clip`, `key_grow_cap`, the two LOAO arms.
`seed_only` last. About 9 jobs, about 3 h of debug QoS in total.

### 3.3 Decision rule
An arm wins when all of these hold:
- needle-mass share at the far cameras drops by at least half vs `base`;
- big needles from born rows drop by at least half;
- key replay drop stays ≤ 0.5 dB, and the other replay drops do not worsen by more than 0.3 dB;
- LOAO G-pixel PSNR does not fall by more than 0.3 dB (and LPIPS does not rise);
- L_fs (edit-aware) and probe alpha stay within their bars.
The winning arm then runs the chain stage once before S4.

---

## 4. What not to do

- **No colour-only fitting.** Not for the whole scene and not as "existing rows change colour only, new snow only
  as discs". The 76% geometry-locked rows are already colour-only; R7 is the way out, not more locking.
- **No view-count or baseline gate from frustums.** It is saturated (98% of free rows in all 49 fan frustums) and
  barely correlated with needles, with the wrong sign. Use contribution mass if a coverage score is needed.
- **No global shape freeze of original rows.** They are about 20% of the big needles and gain few new ones. A freeze
  would only add entanglement problems.
- **No end-of-fit prune without repair steps.** X1 cost 1.5-9 dB of key PSNR this way.
- **No depth-only constraint as the main fix.** The needles are in-plane; the constraint must act on scale and
  split, and only then on xyz.
- **No more chained arcs or S4 before the needle fix.** Key-born needles survive every later fit, and each new fit
  adds about 30% needle children.
- **Do not judge by key PSNR alone, and do not score LOAO on K pixels.**
- **Do not port LM / second-order optimisers, switch to 2DGS, or use DropGaussian on original rows.** They are large
  changes or let hidden rows compensate for the edit (Fisher-dropout paper, verified).
- **Do not raise seed opacity or size.** Today's seeds (opacity 0.5, std 0.6 x spacing) are already larger and more
  opaque than the precedents (0.1, about 1.4 px).
- **Do not redo the Mip filter "fix".** Children already use the training cameras (`vse_s1.py:424`).

---

## Files

Scratch folder (CPU scripts and outputs, no repo edits):
`/scratch_local/claude-132904/-leonardo-work-IscrC-EditGS-repos-CVPR2027-InpaintingPaper-BEA-GS-GWrap/d83c0177-8e5f-4e04-801a-1b7bcc50fb46/scratchpad/research/`
- `rows.py`, `report.py`, `cond.py`, `extra.py`, `extra2.py`, `cond_stats.py`, `in_s.py`, `birth.py`, `birth2.py`
- `report.txt`, `extra.txt`, `extra2.txt`, `cond_stats.json`, `rows.npy`, `cond_*.npy`

## Glossary entries to add (read-only task)
- **born rows**: Gaussians created during a VSE fit (seeds and densify children).
- **split children / clone children**: densify children made by splitting a large parent / copying a small one.
- **needle / big needle**: s1/s2 > 5 / plus s1 > 2 cm and opacity > 0.5.
- **escaped born rows**: born rows whose centre is outside S grown by 2 voxels.
- **needle-mass share**: share of a camera's rendered alpha that comes from needle rows that are born or changed.
- **LOAO**: leave-one-arc-out evaluation (`--hold_arc`), scored on G pixels only.
- **consolidation phase**: the last 25% of a fit, without densify and without new VACE frames.
- **own-scale step clip**: per-row limit on each step, in units of the row's own axes.
- **surfel seed**: a flat seed on D_hat that first moves only along its pixel ray.
- **R0-R8, arms `base` / `grow` / `grow_cap` / `grow_cap_clip` / `key_grow_cap` / `seed_only` / `loao_*`**: the
  interventions and ablation arms of this proposal.


---

# Part 2. Critique

CRITIQUE of proposal_constrained_fit.md. No repo files edited, no GPU jobs. Scratch check script: /scratch_local/claude-132904/-leonardo-work-IscrC-EditGS-repos-CVPR2027-InpaintingPaper-BEA-GS-GWrap/d83c0177-8e5f-4e04-801a-1b7bcc50fb46/scratchpad/research/crit_check.py

## Verdict
The diagnosis is useful, and R1 and R2 are new compared with the prior doc. But the plan keeps the colour-only design the user rejected for 76% of the scene, and leaves it in the last rank (R7). The "split children" evidence is partly true by construction. R5 does not bound what it claims to bound. The main metric rewards the arms that cap shape directly.

## Spot checks
**Citations (WebSearch)**
- **3DGS²-TR** (arXiv 2602.00395, ICML 2026): OK. It uses a per-Gaussian squared-Hellinger trust region on each update, plus a Hutchinson diagonal Hessian. Caveat: it is reported without densification, so it says nothing about children.
- **CL-Splats** (ICCV 2025): mostly OK. It prunes Gaussians whose centres leave the union of HDBSCAN-cluster spheres (radius 1.1 x the 98th-percentile distance, checked every 15 iterations), not one bounding sphere. The "40.83 to 20.77 PSNR" figure did not come up in the search and is unverified.
- **Effective-rank regularisation** (NeurIPS 2024): the mechanism is OK (effective rank goes to 1, so needles; the regulariser reduces them). The "16,320 to 23" count was not found in the search and is unverified.

**Code (file:line)**
- OK: `vse_s1.py:495` (`vg_base_front` registered with "parent"), `vse_s3.py:690` (AND with `vg_orig_id > 0`), `vse_s1.py:819` (densify candidates), `:424` (filter cams), `:253` (`densify_until_frac` 0.67).
- OK: `vse_s2.py:779-780` (lockout) and `:802-803` (Q0 lock outside S), `vse_anchor.py:183` (snapshot stores only the max scale).
- OK: split at `gaussian_model.py:2117-2126` divides scale by 0.8·N = 1.6 and keeps the rotation.

**CPU numbers**
- Reran `birth2.py` on `rows.npy`. It reproduces exactly: split share 65.1% / 86.9% / 88.4%, needle share split vs clone 47.7 vs 12.2, 40.9 vs 12.4, 39.1 vs 10.2, big needles from split 96.6%, 100%, 100%.
- These numbers have a validity problem (error 1).

## Concrete errors, with corrections
1. **The split/clone label is unreliable, and "97-100% of big needles are split children" is near-tautological.**
   - `birth2.py` labels a row as split if its birth scale is > thr/1.6.
   - Clone children copy a parent with max scale <= thr. So any clone child in (thr/1.6, thr] is labelled split. That band holds 39.6% (key), 42.4% (fan) and 49.3% (chain) of the born rows (`crit_check.py`).
   - "Big needle" needs s1 > 2 cm = 0.081 units > thr = 0.0495, and opacity > 0.5.
   - But clone children are born at opacity 0.05 (`vse_anchor.py:470`, `clone_opacity`) and at most thr in size. They cannot qualify unless they grow more than 1.6x and gain opacity. So the result follows from the definition.
   - Clone copies the parent's ratio too. So "split preserves the ratio" does not explain the difference. The likely cause is that the parents above thr (large ones) are the elongated ones.
   - Correction: log the birth type per row (R0 already proposes this; it is required, not optional) and re-state the claim after that. `AnchorState.densify` already returns clone and split counts per call.
2. **"Shape set at birth" is not measured cleanly for key-born rows.**
   - `vse_s2.py:807` (`take_snapshot(soft)`) overwrites the snapshot of the Q0-soft rows at the end of the key fit. For those rows, s1 now / s1 snap is about 1 by construction.
   - Correction: exclude `s2_q0_soft` rows from the key-born statistic, or rely on the R0 birth log.
3. **Point 1.6 ("a view-count gate does not find the needles") is confounded by selection.**
   - Free original rows are, by definition, inside S grown (`vse_s1.py:869-872`, `lockout_rows`). So they are the rows K0 and the fans see best. That is why 98% are in all 49 frustums.
   - The rows that a trust region would actually govern are the 76% locked ones (needed by R7), and they were never scored.
   - Correction: compute contribution mass (alpha·T) over the edited views and over the 244 training views on all rows, locked ones included, before ruling out conditioning. Drop the "do not use a view gate" rule until then.
4. **The colour-only constraint is not respected in practice.**
   - The 705,927 rows (76%) with locked geometry are exactly "existing Gaussians change colour only", which the user rejected. The proposal admits this but puts R7 last, "only after R1-R4 pass".
   - The prior doc (§3, item 6) already proposed geometry-anchored rather than frozen original rows. So R7 is mostly a repeat; only the Fisher weight is new.
   - Correction: move a graded-unlock arm into batch 1 or 2: R7 with R2 caps and an anchor weighted by 244-view contribution mass, for example unlock rows inside S grown by 4-6 voxels first.
5. **R5's per-step clip does not bound sideways drift.**
   - The xyz learning rate is about 1.6e-4 x 4.95 = 7.9e-4 units per step (`vse_s1.py:547`).
   - κ·s_k with κ = 0.1 binds only on axes below about 8e-3 units (about 2 mm). In practice that is the short (normal) axis, so the clip blocks motion along the normal and leaves in-plane motion free. That is the opposite of idea (b), and it does not bound in-plane drift.
   - Over 3,000 iterations, cumulative motion is not bounded at all.
   - Correction: make it a cumulative trust region around the snapshot or birth state, in the row's own frame: |R^T (x − x_snap)|_k <= c·s_k, as a projection after each step, plus a Hellinger-style bound on log-scale and rotation. 3DGS²-TR's Hellinger distance gives exactly this coupled form.
6. **The R0 `vg_base_front` "fix" is a design reversal, not a bug fix.**
   - The comment at `vse_s1.py:493` says the inheritance is intended ("a split replaces the parent with the same content").
   - Turning it off exposes every child of a teacher-accepted row to L_front and the veto, with no repair steps. That is the X1 failure mode (3.5 dB).
   - Correction: make it an arm, or apply it only to children that moved more than s1 from the parent, not a prerequisite bundled into `grow`.
7. **The main metric rewards the shape caps directly.**
   - Needle-mass share is defined as s1/s2 > 5, which is what R1 and R2 clamp. `grow` and `grow_cap` will "win" by definition.
   - Correction: add a metric that does not depend on the shape definition at the far and held-out cameras. Examples: high-frequency or Laplacian energy ratio vs the original GW render, inside a mask of non-edge pixels; depth-order agreement with the original model (`depth_order.py:35`); alpha excess.
8. **Confounded ablation arms.**
   - `grow` bundles the R0 front fix with R1, and `grow_cap` bundles R2 with R3 (containment, rated medium risk). The batch cannot attribute effects.
   - Tier B fan targets were generated from the old key state, so `key_grow_cap` differences in the fan are out of distribution.
   - Tier B (about 25 min) plus needle-mass renders and LOAO (leave-one-arc-out) scoring probably exceeds the 30-min debug limit.
   - The prerequisites (needle-mass renderer, `--hold_arc` flag, the Tier B key-state flag, birth log) are more than "about 1 h".
   - Correction: batch 1 = `base` x2, R1-clamp only, R2-only. Batch 2 = R3, R7-graded. Run the evaluation as a separate short job from saved states.

## The 3 most important missing ideas
1. **A Fisher trust region on all rows, replacing binary lockout.** This is the user's idea (a) applied where it matters.
   - Per-row information I_edit (alpha·T mass over the edited views) vs I_orig (over the 244 views).
   - Geometry is free, with an anchor of weight proportional to I_orig / (I_orig + I_edit) and a cumulative own-frame bound proportional to 1/sqrt(I_edit).
   - Rows the edit views barely see stay near the original geometry but are not frozen. Rows the edit sees well can move. This replaces the 76% lockout and the S-only gate.
2. **Replace heuristic clone/split with MCMC-style relocation** (3DGS-MCMC, NeurIPS 2024).
   - A fixed budget. Low-opacity rows are moved onto high-error rows, with noise shaped by their covariance, plus an opacity/scale L1.
   - This removes the split lineage entirely and does not rely on R6's seed mass being enough. The prior doc borrowed only MCMC's L_opac.
3. **Seed and constrain born rows on the original GW surface, not on MoGe D_hat.**
   - The 244-view GW mesh/SDF (`scene/mesh.py`) is well conditioned; narrow-arc monocular D_hat is not.
   - Parametrise snow children as surfels on the mesh: tangent from the mesh normal, a learned thickness offset along the normal (bounded by δ_add), and in-plane scale tied to the Nyquist footprint.
   - That gives idea (b) the "move only along the normal" rule with a multi-view-consistent surface. It also kills in-plane needles by construction, since s1 = s2 is tied until released.

Sources:
- [3DGS²-TR, arXiv 2602.00395](https://arxiv.org/abs/2602.00395)
- [3DGS²-TR, ICML 2026 poster](https://icml.cc/virtual/2026/poster/64716)
- [CL-Splats, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Ackermann_CL-Splats_Continual_Learning_of_Gaussian_Splatting_with_Local_Optimization_ICCV_2025_paper.pdf)
- [CL-Splats supplement](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Ackermann_CL-Splats_Continual_Learning_ICCV_2025_supplemental.pdf)
- [Effective Rank, arXiv 2406.11672](https://arxiv.org/abs/2406.11672)