# Continual-learning edit sets for VSE: GaussLearner, CL-Splats, GaussianUpdate (notes, 2026-11-28)

Status: notes only; nothing implemented. The user asked to run the DATENeRF loop (VSE v2, `docs/vse/vse_v2_plan.md`) first.

## Verdict

Worth trying, but in a narrow form. GaussLearner's per-Gaussian weight W = P(1-R)/(1-R(S+P)) is a principled upgrade of what G2 (g2f, today's best fan fit) already does with a static mass gate plus the FV7 step scale. It decides edit vs keep from pressure (the edited target disagrees with the current render), not from visibility alone. The original-render anchors at uncovered pixels (--warp_uncovered orig) then count as support, which dilutes pressure on grazed rows. W is re-decided every round, and the reliability R protects what an earlier state already resolved. Almost every piece already exists in code: the two-channel blend_grad, the post-Adam fv_step_scale_apply, per-row SparseGaussianAdam moments, the AVF and lobe pooling, and the chain/k1 state machinery. The new code is one module plus a round hook, about a day of work with CPU tests.

It will not fix the far-view failure by itself. W = 0 wherever no edited image looks, so the placemat behind the bulldozer stays original by design, as in CL-Splats and GaussianUpdate. Only a new state whose VACE arcs actually see that region (GL3), or RC-ArtiFixer, can edit it. The transparent bulldozer was a symptom of the s3_orig fit (lockout); g2f's struct protection already reduces it, and its far grid looks mostly opaque. GL2 (geometry reliability) and GL5 (opacity floor) are targeted follow-ups, worth running only if GL0 shows that well-supported original rows lose opacity or scale.

Order: GL0 (W maps, no fit, about 12 min) → GL1 and GL2 in parallel on g2f's inputs (about 17 min each) → GL3 (a second state whose VACE arcs are conditioned on the first state's model through the R map, about 25 min). Expected gains are modest: +0.3 to +1 dB far keep clean, -10 to -25% keep-pixel glitter, key within ±0.5 dB. The clearest win is R renewal across states: in G3 iteration 1, K0 lost 8.9 dB. No warm-up on the original photos.

## What we already have

- Repo root /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap. Current best fan fit = G2 g2f (output/editing/fv/mip360_kitchen/g2_edit/g2f, flags in args/fan_fit.json). Flags: --fan_start orig --g2_fv 1 --fv_gate_tau 1 (signal w) --fv_step_scale 10, trust box 0.5/1.5/1.0 + --trust_scale_shrink 1.5, --g2_fv_struct 1 --g2_prune_newborn_only 1 --g2_split_newborn_only 1, w1s2 warp targets + --warp_uncovered orig --w_unc 0.5, 5500 its (474 s). Results: 378k of 929k rows gated out; key 50.6 dB; far clean edit (psnr_covered) 28.10; far keep clean 25.19; keep_bad 1.9%; far glitter 154k px. Its far grid still shows the uncovered placemat behind the bulldozer unedited.
- GaussLearner's post-Adam proposal acceptance already exists as FV7. gaussian_wrapping/beags/vse_anchor.py:824 set_fv_step_scale, :838 fv_step_pre and :849 fv_step_scale_apply compute p <- pre + s_i (p - pre) after optimizer_step and leave the Adam moments at full step. It is wired at gaussian_wrapping/vse_s1.py:956-958. Newborn rows get scale 1.0 in end_growth (vse_anchor.py:554-555).
- Hard per-row update gate: vse_anchor.py:370 optimizer_step(gate=). With a False gate the row gets no step and its moments stay bit-identical; the gate comes from :814 set_fv_train. vse_s1.fit re-reads the live gate after densify/prune (vse_s1.py:1001-1002), which is where a round hook belongs.
- The paper's two-channel attribution probe already exists. gaussian_wrapping/beags/edit_lobe.py:89 blend_grad(cam, g, pipe, m, res) returns mass_i = sum_p m w_i(p) and res_mass_i = sum_p m res w_i(p) from one forward and backward pass. With m = the pixel loss weight and res = eta this gives S-plus-P mass and P mass directly. :107 accumulate_edit_masses loops it over targets (per-view (N, V) masses and residuals). gaussian_wrapping/vse_touch_diag.py:808 blend_mass is the same trick.
- Direction-aware pooling, partial: edit_lobe.py:139 lobe_stats (per-row mean edit direction mu, resultant rho, cone theta) and the GAVIS SH-vMF field in gaussian_wrapping/beags/visibility.py:59 build_avf / :80 query_avf (the paper cites GAVIS as DirPool's inspiration). edit_lobe.py:263 render_maps already renders per-row scalars as colours divided by alpha, which is the tool for W/P/R maps and for an R-based K source. vse_s3.py:3448 k1_lobe caches a lobe per start state.
- Visibility-only signal used today: gaussian_wrapping/beags/vse_geom.py:848 accumulate_blend_masses (no-grad sum alpha*T plus cmax). It feeds vse_s3.py:2213 g2_fv_rows (gate + scale; seeds ungated at full step), :2278 apply_g2_fv (computed ONCE at fit start; edit set only, warp targets refused at :2202 g2_e_cams), and gaussian_wrapping/vse_fewview.py:413-418 (FV7 s = clamp(w/fv_step_scale, 0, 1)).
- State 0 and the lockout: vse_s3.py:2134 orig_start builds the original GW plus key seeds (vse_s2.py:564 key_seeds) and fan seeds. Geometry lockout outside S comes from vse_s2.py:571 key_lockout and is skipped under --g2_fv. New content enters only through seeds and newborn densify; --g2_split_newborn_only / --g2_prune_newborn_only already match GaussianUpdate's 'densify only the new Gaussians'.
- Replay of the original model on the keep set: vse_s3.py:1762 uncovered_train_mask and :1946 fit_warp_targets. --warp_uncovered orig trains uncovered pixels of the warp-target cameras with the ORIGINAL render; --warp_uncovered start (k1 only) uses the start-state render. Covered pixels get the warped edit (E onto D0).
- Rounds as states already exist in two forms. (1) vse_s3.py:3238 step_chain_render: a new arc rendered from the fan-fitted model, K from the multi-source warp of every accepted target, K colour per --k_colour, frame 0 = the fitted render. vse_s3.py:3303 step_chain_fit fits it from the fan state with replay groups chain_p_cur 0.6 / chain_p_replay 0.4 and the replay K-drop rule, but refuses --g2_fv at :3304-3306. (2) The G3 loop: vse_s3.py:3634 step_k1_keep (keep rule, K pasted bit for bit, render_arc keep_k at :1402) and :3813 step_k1_fit (gate from a fresh mass pass of the START state over E1). G3 it1: K0 dropped 8.9 dB (50.6 -> 41.6) and fan arcs stayed within 0.2 dB; the job took 22 min including VACE on 3 arcs (723 s).
- Sequential arcs with replay: gaussian_wrapping/vse_s3_seq.py:757 step_render (K from the CURRENT model, earlier arcs' targets as K sources), :922 step_fit, :414 fit_groups (replay by overlap, floor per arc). Never run on the GPU, and it starts from the S2 key state, which the user ruled out.
- Optimizer state: SparseGaussianAdam (submodules/diff-gaussian-rasterization_ms/diff_gaussian_rasterization_ms/__init__.py:497-528) keeps per-row state['exp_avg'] / state['exp_avg_sq'], so the gamma refresh is two in-place multiplies per group. vse_s2.py:326 save_state keeps every vse_ extra, so R can ride in state.pt; vse_s2.py:339 load_state builds a FRESH optimizer, so moments reset between states.
- Measured lessons that bound expectations: G1 GT few-view unseen dPSNR (output/editing/fv/mip360_kitchen/g1_gt/*/report.md) FV0 -7.91, FV7 step scale alone -4.74, FV2 gate -4.58, FV5 replay -0.60, C1 (replay + gate + trust + step scale) +0.07. Replay beat every optimizer-side fix. In s3_orig, keep-loss and VisibleAdam hurt (docs/handoff/HANDOFF_VSE.md 3e/3f). Supervision (warp targets plus uncovered anchoring) is what moved far views.

## Arms (ranked)

### GL0

W-map dry run, no fit (rank 1: decides the rest). One attribution pass at three states: G0, the g2f fan state and the s3_orig c_unc2_pkey05_it8k fan state. Targets are g2f's fit targets: K0 valid pixels, 48 arc targets on W>0, warp targets on W>0 including the uncovered pixels anchored to the original render. Per row it computes eta, then S, P, coverage C and W with R=0, plus S0 from the 244 original photos (training cameras only, ctx.prior_cams). Compare with g2f's static gate (378k gated out, median scale 0.32): the row mass whose decision flips, the P distribution at G0 vs g2f (P should collapse on fitted covered rows), and on bulldozer rows in c_unc2 and g2f the opacity/scale change vs S0 and C. Outputs: grids of at least 5 far views with titled columns (render | W | P | S | C | R0), plus a one-line verdict.

- **Code:** New gaussian_wrapping/beags/vse_gl.py with pure functions, CPU-tested:
- fibonacci_anchors(G)
- eta_map(rgb, tgt, floor=0.03, scale=0.10): eta = 1 - exp(-relu(mean_c|rgb-tgt| - floor)/scale); depth term off (lambda_D = 0)
- attribute_view(cam, g, pipe, w_pix, eta): calls edit_lobe.blend_grad(cam, g, pipe, m=w_pix, res=eta) -> s = mass - pmass, p = pmass
- class DirPool(n, anchors, kappa): add(s, p, xyz, campos) does a vMF softmax over the anchors, accumulating S_g, P_g and soft view count n_g, all (N, G); finish(m0) -> sbar/pbar per anchor, c_g = 1-exp(-(sbar+pbar)/m0), C = 1-prod_g(1-c_g) capped 0.999, share = sum_g c_g pbar/(sbar+pbar) / sum_g c_g, P = C*share, S = C*(1-share)
- gl_weight(S, P, R) = P(1-R)/(1-R(S+P)) clamped to [0, 1]
- renew(R, S_fin, P_init, P_fin, eps=1e-6), the odds-space chi gate
- adam_refresh(opt, W_by_group, gamma_min): exp_avg *= gamma, exp_avg_sq *= gamma^2 per row
- attribution(g, targets, pipe, ...) -> S, P, C
- orig_support(g0, cams, pipe) -> S0
New driver gaussian_wrapping/vse_gl_maps.py (--run, --states, --out output/editing/fv/mip360_kitchen/g2_edit/gl0) and slurm/vse_gl_maps.sh (debug QoS, account IscrC_P2R-GS, frozen snapshot). New tests gaussian_wrapping/tests/test_vse_gl.py:
- 65 near-duplicate views pool to about 1 anchor
- W limits: R=0 gives W=P; P=0 gives W=0
- renew never lowers R
- adam_refresh keeps m/sqrt(v)
No change to vse_s3/vse_s1.
- **GPU cost:** 1 debug job, about 10-12 min on A100: 3 states x about 160 views x (1 no-grad render + 1 render/backward), about 25 s per state; the 244-photo S0 pass about 40 s; map renders and model loads about 4 min. Memory for N x G x 3 accumulators about 0.4 GB.
- **Expected:** No metric change (diagnostic). It predicts the size of GL1/GL2. GL1 is worth running only if W closes rows that g2f's gate keeps open (grazed rows with orig-anchor support), or opens rows it keeps closed, for more than about 5% of the far-view blend mass. GL2 and GL5 are justified only if the bulldozer rows that look transparent in far views are high-S0 original rows that lost opacity or scale (rather than pruned or split rows, which struct protection already covers).
- **Risk:** Low. The eta calibration is our guess, because the paper's calibration is in an unreleased appendix. Read the P histogram at g2f: if fitted covered rows still show P close to C, the 0.03 floor is below the residual floor of the VACE targets (about 30 dB) and must be raised before GL1.

### GL1

Pressure-W rounds inside the one fan fit (rank 2, the core GaussLearner port). g2f's exact bundle and inputs (FROM=fan_fit reuses its VACE/MoGe), with the static gate and step scale replaced by W = P (R = 0), recomputed every 500 its (11 rounds over 5500 its).
- Each round: attribute over ALL fit targets with the CURRENT model, DirPool, set the step scale W (post-Adam), set fv_train = W > 0 (W = 0 rows become struct-protected, i.e. the keep set; the edit set E_t = W > 0), and refresh the Adam moments with gamma = 1-(1-0.5)W.
- Seeds and newborns: W = 1 between rounds.
- Kept: key seeds plus fan seeds, newborn-only prune/split, the trust box, the free-space priors, --warp_uncovered orig (replay of the original model on the keep set), --record_views 10.

- **Code:** - beags/vse_gl.py as in GL0.
- gaussian_wrapping/vse_s1.py fit() (:629): new kwargs round_every=0, round_hook=None. Call round_hook(g, anc, it) right after the prune_until block (:996-1000), when it % round_every == 0 and it < n_iters. Change the gate re-read at :1001 to `if fv_tau > 0 or getattr(anc, 'gl_on', False): fv_gate = anc.fv_train`, and at :768 accept an anc.fv_train set by GL.
- gaussian_wrapping/vse_s3.py add_args (all off by default, byte-identical):
  --gl_w {off,pressure} default off
  --gl_rounds 0
  --gl_targets {all,edit} default all (edit = K0 + arcs only, the G2 'E only' rule)
  --gl_eta_floor 0.03, --gl_eta_scale 0.10
  --gl_anchors 32, --gl_kappa 8.0, --gl_m0 10.0 (px)
  --gl_gamma_min 0.5
  --gl_w_floor 0.0
  --gl_R0 {zero,orig_geo} default zero
  --gl_renew 0
- gl_mode(a) beside g2_fv_mode (:2168): requires --g2_fv 1 and --fan_start orig; refuses --fv_gate_tau > 0 or --fv_step_scale > 0 (both write the same extras); requires --gl_rounds >= 1.
- apply_gl(ctx, run, g, anc, fit_targets, stage, base=None) next to apply_g2_fv (:2278) returns (info, hook). It writes <stage>/gl_rounds.json (per round: mean S/P/C/W, rows with W > 0 and W = 0, mean gamma, seconds) and <stage>/grid_gl_r{0,mid,last}.jpg (at least 5 views, titled: render | W | P | S | C).
- step_fan_fit (:2484-2495): call apply_gl in place of apply_g2_fv when gl is on, and pass round_every = iters // gl_rounds through run_fit (:2076) / _fit (:2107) to s1.fit.
- STEP_FLAGS / step_args: the gl flags are owned by fan_fit and recorded only when on (LEGACY_FLAGS gl_w = 'off').
- Set --fan_time_s_orig 1100 so the extra attribution time does not trigger the time-limit stop.
- Run dir: output/editing/fv/mip360_kitchen/g2_edit/gl1 (the g2_fv run-dir rule).
- GLOSSARY.md: GL0-GL5, eta, S/P/C/W/R, DirPool, chi, gamma refresh, k_source gl.
- **GPU cost:** 1 debug job per seed, about 15-18 min: fit about 8 min, 11 attribution rounds x about 10-25 s, fan_eval + warp_eval about 4 min, in-fit 10-view video. Run seed 0 and seed 1 (2 jobs, parallel) so the comparison with g2f/g2f_s1 has a noise band.
- **Expected:** Versus g2f (key 50.6 dB, far clean edit 28.1, far keep clean 25.2, keep_bad 1.9%, far glitter 154k px, L_fs 0.81-0.84%):
- key: within ±0.5 dB, possibly -1 dB because W decays once the key is fitted and stops the 50 dB overfit;
- far clean edit: 0 to +1 dB (rows that E only grazes but warp targets see get updates the mass gate froze);
- far keep clean: +0.3 to +1 dB, keep_bad 1.9% -> about 1.3-1.6% (support from the uncovered-orig pixels dilutes pressure on grazed rows);
- far glitter: -10 to -20% on keep pixels, about 0 on covered pixels;
- L_fs: at or below g2f;
- cross-arc agreement: unchanged (same arcs);
- uncovered placemat: unchanged (P = 0).
- **Risk:** - VACE targets have a residual floor near 30 dB, so pressure may never resolve, W stays close to C, and GL1 degenerates into FV7 with a new normaliser. Watch mean P per round in gl_rounds.json: it should fall by at least 50%.
- DirPool, G, kappa and eta are our inventions.
- Feeding warp targets into the attribution breaks G2's 'only E feeds the gate' rule. Covered warp pixels inside S sit on D0, which is wrong for snow, so they push pressure onto the wrong rows: exclude S pixels of warp targets, or fall back to --gl_targets edit.
- A W that decays early can under-fit far covered pixels.
- The time limit.

### GL2

GL1 plus geometry reliability R0 = S0 (rank 3, run in parallel with GL1). S0 comes from one attribution pass of G0 against the original training photos. For original rows, R_geo = S0; seeds get R = 0; colour groups keep R = 0, so the global recolour is not resisted (with R0 on colour, the snow colour step would shrink from about 0.4 to about 0.13).
- Geometry groups (xyz, scaling, rotation, opacity, gaussian_features, occupancy_shift) step with W_geo = P(1-R)/(1-R(S+P)); colour groups step with W_col = P.
- This is the Kalman-form graded trust region that the constrained-fit critique asked for (I_orig vs I_edit, rank R7): geometry is constrained, never frozen.

- **Code:** On top of GL1:
- vse_gl.orig_support(g0, ctx.prior_cams, pipe) (held-out cameras excluded), cached in <run>/fan_fit/gl_R0.pt keyed by the G0 PLY sha256 and the eta flags.
- beags/vse_anchor.py: set_fv_step_scale(s, s_geo=None) registers an optional vse_fv_scale_geo; fv_step_pre (:838) keeps group names; fv_step_scale_apply (:849) uses the geo vector for GEOM_GROUPS when it is set (None -> byte-identical); end_growth (:554) sets both vectors to 1.0 for newborns.
- New extras vse_gl_R_col / vse_gl_R_geo with 'parent' inheritance (densify children inherit R, as in the paper); seeds are set to 0 where mark_birth(BIRTH_SEED) runs.
- apply_gl passes s_geo, and adam_refresh uses W_geo for the geometry groups.
- Flag --gl_R0 orig_geo.
- Run dir g2_edit/gl2.
- **GPU cost:** 1 debug job, about 16-19 min (the S0 pass adds about 40 s). Second seed optional.
- **Expected:** Versus GL1:
- key: -0.3 to -1 dB (original-row geometry slows; seeds carry the snow);
- L_fs: down to about 0.5-0.7%;
- far keep clean: +0.3 to +0.8 dB more;
- far glitter: -5 to -15% more;
- bulldozer see-through: reduced, IF GL0 attributed it to opacity/scale loss of high-S0 rows;
- far clean edit: about equal to GL1 (colour is free);
- snow on original surfaces: thinner;
- cross-arc agreement: unchanged.
- **Risk:** - G0 fits its photos at about 30 dB, so S0 is about 0.9 almost everywhere, and W_geo falls to about 0.05-0.3 for rows the fan sees. Too strong, that is a soft lockout and drifts toward the colour-only fit the user rejected. Gate: the share of original rows with W_geo < 0.05 must stay under 50%; otherwise scale R0 by 0.5.
- Eta on photos has a different residual floor than eta on VACE targets.

### GL3

Continual states: new VACE batches conditioned on the current model, with R renewal and replay (rank 4 to run, but the only arm that can move far views on pixels no edited image covers today). The key is NOT its own state: the user ruled the separate key fit a mistake, and s3_orig measured the one fit from the original at +0.9 dB keep clean and +0.2 dB clean edit over key-then-fan.
- State 0 = G0.
- State 1 = the GL1 or GL2 fan fit (K0 + H+/H-/U, arcs conditioned on K0 only as now) with --gl_renew 1: chi-gated R renewal at the end, R saved in fan_fit/state.pt.
- State 2 = a new VACE batch generated from the state-1 model: C1 (the chain on the H+ side) plus C1m (its mirror on the H- side), or the arc facing the largest uncovered mass, chosen from prior-training-camera coverage, never from held-out images.
- VACE conditioning (--k_source gl): K = warp-valid pixels of E whose rendered colour reliability R_col(p) >= 0.5 and rendered pressure P(p) <= 0.3, coloured with the state-1 render. Warp-valid pixels with low R or high P become B; the rest are G. K is pasted back bit for bit (keep rule); frame 0 = the state-1 render; the reference = the K0 aligned key.
- State-2 fit: from state 1, current arcs at 0.6 and replay at 0.4 (K0 + fan targets), warp targets over E0 u E1 with --warp_uncovered start (replay of the current model on the keep set), seeds from the new arcs' frames, W recomputed every 500 its, and the state-1 R lowering W on rows state 1 already resolved (a soft 'never edit twice' in 3D).

- **Code:** - vse_s3.py: --k_source {warp,gl} (default warp; owned by chain_render and k1_render). In render_arc (:1402), after warp_classes: when gl, run a vse_gl.attribution of the start state over E, render R_col and P per pixel with the edit_lobe.render_maps pattern (colors_precomp / alpha), and demote or promote K/B/G as described; keep_k = True.
- step_chain_fit (:3303): replace the --g2_fv refusal at :3304 with the gl path: apply_gl with base = the fan state, targets = [kt] + tc + replay + warp, R loaded from the fan state's vse_gl_R_* extras, --gl_renew applied at the end, round_every passed to run_fit.
- Generalise CHAIN, PARENT (:233) to a list of (name, parent) and add 'C1m' (parent H-) to UID (:234) as 21310.
- New metric arc_agreement(ctx, run, arcs) in gaussian_wrapping/vse_coverage.py: PSNR between the stored targets of each pair of arcs on 3D points that are generated (W > 0 and not K) in both, matched with vm.warp_multi on D0 / edit-aware depth; written to metrics_fan.json and metrics_chain.json.
- Optional (low priority): --gl_save_adam 1 saves per-row exp_avg / exp_avg_sq as extras and restores them in vse_s2.load_state (:339). Today every state starts with a fresh optimizer.
- Run dirs: output/editing/fv/mip360_kitchen/g2_edit/gl3/{fan,chain}.
- **GPU cost:** 2 debug jobs chained with afterok.
- Job A = state 1 (reuse the GL1 or GL2 fan_fit when it ran with --gl_renew 1).
- Job B (one job, about 22-25 min): chain_render about 2 min + VACE on 2 arcs about 8-9 min (240 s per arc) + MoGe about 0.5 min + chain fit 2500 its with 5 rounds about 6 min + chain_eval / warp eval about 4 min. With one arc only, about 18 min.
- Plus the 10-view video job (about 10 min).
- **Expected:** - Far coverage C_E: +5 to +15 points in the sector the new arcs face. Newly covered far pixels reach the covered level (25-28 dB vs the warped edit), so far clean edit rises on the far-camera average.
- Far keep clean on the remaining uncovered pixels: about unchanged.
- K0 drop: at most about 1 dB (G3 it1 lost 8.9 dB without R).
- Fan replay drops: at most 0.5 dB.
- Key PSNR: within 0.5 dB of state 1.
- Cross-arc agreement: overlaps become K by construction, so conflicts disappear; the remaining measure is the B-ring seam, expected at or below the fan's 0.70.
- Glitter: lower in the new sector.
- **Risk:** - Render-K can bake state-1 errors (streaks, the out-of-hull shell) into the VACE conditioning. Requiring high R_col and low P limits this: shell rows are never edit-resolved, so R_col = 0 and they become G.
- Chained arcs drift.
- R never decreases, so a wrong early edit becomes sticky; a low chi limits this.
- load_state's fresh Adam differs from the paper.
- Job B is close to the 30-min limit: drop to one arc if needed.
- Arc order and coverage decide what gets edited.

### GL5

Opacity keep prior on original rows, GaussianUpdate's psi fixed at 1 (rank 5, conditional on GL0). 'Snowy winter' removes nothing, so after each step the raw opacity of rows present at fit start (born_it < 0) is clamped to at least its fit-start value; growth stays bounded by the trust box. Add it as one flag on the better of GL1/GL2. It directly targets the see-through bulldozer, if GL0 attributes it to opacity loss.

- **Code:** - beags/vse_anchor.py begin_trust (:733): new opa_floor=False. trust_project (:753): when on, p.data[orig] = max(p.data[orig], ref[orig]) on _opacity for rows with born_it < 0.
- vse_s1.py: flag --trust_opa_floor {0,1} (default 0, byte-identical), passed at the begin_trust call (:773-776).
- Add the flag to vse_s3's fan_fit and chain_fit flag records.
- Run dir g2_edit/gl5.
- **GPU cost:** 1 debug job, about 15-18 min (same inputs as GL1/GL2).
- **Expected:** - See-through bulldozer removed where it is opacity loss of original rows.
- Far keep clean: 0 to +0.5 dB.
- Key: about equal, or -0.3 dB.
- L_fs: front share may rise slightly (rows cannot fade); watch the edit-aware bar.
- Far clean edit and glitter: about equal.
- Cross-arc agreement: unchanged.
- **Risk:** - It blocks legitimate fading: original rows under new snow stay opaque, giving double surfaces (mostly hidden behind the snow).
- It does nothing if the transparency comes from prune/split, which struct protection and the newborn-only flags already cover.

### GL4

Hard edit set, CL-Splats style, vs soft W (rank 6, optional ablation). Same as GL1, but with a binary set recomputed per round: E_t = rows with pressure share P/(S+P) >= 0.3 over the views that attribute mass to them, AND mass >= 1 px. This follows the released code's 0.3 ratio over visible views; the paper's majority over all frames cost about 5 dB in its own ablation. Inside E_t W = 1, outside 0. Adam moments of rows leaving E_t are zeroed; no densify/prune outside E_t (struct protection). This tests whether the continuous weight matters.

- **Code:** - vse_s3.py: flag --gl_hard 0.0 (default off; > 0 = the share threshold) inside apply_gl.
- vse_gl.hard_set(S, P, C, thr, min_mass=1.0).
- On round transitions, adam_refresh with gamma = 0 on rows leaving E_t.
- Densify and prune exclusion comes from the existing fv_struct path (vse_anchor.py:594, :700), because fv_train = E_t.
- Run dir g2_edit/gl4.
- **GPU cost:** 1 debug job, about 15-18 min.
- **Expected:** Close to g2f, whose gate is already a hard set on mass, and at or below GL1.
- Key: about equal.
- Far keep clean: within ±0.3 dB of GL1.
- Glitter: slightly higher at the E_t boundary (seams between frozen and free rows).
- Cross-arc agreement: unchanged.
It shows how much of GL1's gain comes from the soft weight versus from using pressure.
- **Risk:** - Low information if GL1 is about equal to g2f.
- Boundary seams.
- CL-Splats assumes local changes; with a global edit, E_t at round 0 is nearly everything the edited views see, so locality only appears from round 2 on.

## Warm-up on the full original dataset?

It adds nothing worth the GPU time. The trained GW is already the paper's state 0 (its 'initial reconstruction', trained 30k its). What the continual scheme needs from the original data is S0 = R0, and that is one attribution pass over the photos: render plus backward per camera, about 40 s, no training. Retraining on the full original set would mostly fill the Adam moments with the tiny gradients of a converged model. The first edit gradients would then take steps of about m/sqrt(v), roughly 3 times lr, instead of about 1 times lr from fresh moments: more drift, not less. If it is instead read as a short joint fit on K0 plus all arcs, that is today's one fit (g2f / c_unc2). It is a baseline, not a warm-up, and it removes the continual part.

Original images HELP in three cases:
- (a) estimating R0 = S0 for GL2;
- (b) a check, not training: if G0 renders its own photos clearly below its training PSNR under the fit's renderer (render_geom with the installed rasterizer, filter_3D recomputed), a short photo-only warm-up re-equilibrates. Check that gap first; above about 0.3 dB it matters;
- (c) as evidence of what to keep, but only on pixels no edited image covers.

There, the original RENDER (--warp_uncovered orig) is better than the photo. It has zero residual, so it gives pure support and no pressure. Photos carry the model's own residual of about 30 dB and view-dependent effects, which GaussLearner's eta would turn into pressure on unseen rows: exactly the grazing damage FV0 measured (-7.9 dB). G1 confirms it: replaying G0 renders (FV5/C1) fixed unseen views without any photos.

Original images HURT anywhere an edited image covers. For a global edit that is nearly everything visible: every covered photo pixel says 'no snow' and fights the edit, so photos must be masked to uncovered pixels, where the render already does the job.

## Pitfalls

- The GaussLearner settings needed to reproduce it are not public: the eta calibration, lambda_D, DirPool normalisation, G, kappa, gamma_min and the exact refresh schedule are in an unreleased appendix, and there is no code. Every number in GL1-GL5 is our choice. Sweep only the eta floor/scale (from GL0's P histograms), not everything.
- Pressure treats the generated targets as truth. VACE arcs can disagree with each other on overlapping G pixels, and W scales pressure but cannot arbitrate. Rows pulled two ways keep P high (chi = 0, no R gain) and oscillate. Keep --w_seen 0 and the keep rule, and flag rows whose P does not decay as candidates for regeneration, not averaging.
- Residual floor: arc targets fit at about 30 dB, so with too low an eta floor P never resolves, W stays about equal to coverage C, and the method silently becomes FV7, which alone measured -4.74 dB unseen in G1. The pass check is that mean P per round falls by at least 50% in gl_rounds.json.
- P = 0 wherever no edited image looks, so the uncovered placemat behind the bulldozer stays original in GL1/GL2/GL4/GL5 by design. Do not expect far clean edit gains there; only new arcs (GL3) or RC-ArtiFixer change it, and the order and coverage of arcs decide the result.
- Do not put R0 = S0 on colour groups. S0 is about 0.9 almost everywhere (G0 fits its photos at about 30 dB), so the global recolour would shrink to about a third of its step. Use colour R = 0 and geometry R0 = S0, and check that W_geo is not below 0.05 on most original rows, which would be the rejected colour-only regime.
- Feeding warp targets into the attribution (--gl_targets all) deliberately breaks G2's rule that only E feeds the gate. Covered warp pixels inside S sit on D0, which is wrong for snow geometry, so exclude S pixels of warp targets from the pressure channel. Held-out evaluation cameras must never feed attribution, S0 or the choice of arcs.
- Scale AFTER Adam (fv_step_scale_apply), never the gradient: the paper's pre-Adam ablation loses about 0.5 dB, and Adam's normalisation undoes gradient scaling. Locked rows and seeds: seeds and newborns get W = 1 between rounds (end_growth), and GL needs lockout off (--g2_fv 1); keep the gl/fv exclusivity check.
- Run the round hook after densify/prune at the same iteration, so W, fv_train and the step scale align with the current rows. With fv_train = (W > 0) changing per round, keep --g2_split_newborn_only / --g2_prune_newborn_only on, so rows whose gate reopens are not split away.
- Optimizer memory: load_state builds a fresh optimizer per state (moments reset, equal to gamma = 0 on every row), while the paper keeps one Adam with a gamma refresh. Within a fit, SparseGaussianAdam's moments for rarely-visible rows go stale, and the paper's own Sparse-Adam row had the worst preservation. The per-round refresh is what fixes that, so do not skip it.
- GaussLearner adds no geometry for new content. The snow needs our key and fan seeds (and seeds from state-2 arcs); keep densify on newborns only, as GaussianUpdate does. CL-Splats' GMM sampling is useless here, because a global edit's change masks cover the whole frame.
- CL-Splats-style locality fails at round 0 of a global edit, where E_t is nearly everything the edited views see. Locality only appears in later rounds and states, measured against the already-edited model.
- With --k_source gl, use R_col (edit reliability renewed from edit states), never R_geo or S0. Otherwise well-reconstructed ORIGINAL rows count as 'already edited' and become K, unedited, in new arcs. Render-K must never bake the out-of-hull shell.
- Time and cost: attribution adds about 10-25 s per round. Raise --fan_time_s_orig (1100), or the fit stops on time with fewer its than g2f and the comparison is confounded. The debug QoS allows at most 4 queued jobs; run from a frozen code snapshot; ask the user before anything beyond debug-QoS smoke runs.
- Noise: the key drop varies 0.05-0.33 dB between seeds. Use g2f vs g2f_s1 as the noise band and run GL1 with two seeds. G2+ goals also require a visual pass: every arm needs the 10-view fit replay video (--record_views 10) and grids of at least 5 views with a title on every column.
- The headline +3.41 dB is over O-SCD on scenes with incomplete revisits; on dense data (WAT) it is only about +0.4 dB over plain fine-tuning. Our narrow cone is the favourable regime, but our generated, mutually inconsistent targets are the unfavourable one. Expect sub-dB effects, and judge them visually too.
- Add every new code (GL0-GL5, eta, S/P/C/W/R in GaussLearner's sense, DirPool, chi, gamma refresh, --k_source gl, arc_agreement, C1m) to GLOSSARY.md in the same turn they are introduced. That edit is the orchestrator's job; this step made no file changes.

## Papers

### GaussLearner: 3D Gaussian Primitives as Self-Regulating Continual Learners (arXiv 2611.23736). Authors: Gaoxiang Linghu, Haonan Zhou, Xuanhe Liu, Weili Xu, Kaiyue Zhou*, Jun Xiao, Gaoang Wang* (Zhejiang University; Chengdu Minto Tech). The user wrote "GaussianLearner"; the paper's real name is GaussLearner.

- Venue: arXiv preprint, cs.CV. Only v1 exists (18 Nov 2026, 02:49 UTC), under CC BY 4.0. No venue is listed. The TeX source uses the CVPR 2027 template (main.tex sets \confName CVPR, \confYear 2027), so it is probably a CVPR 2027 submission; that is unverified, and nothing says it was accepted anywhere. Sources I read: the arXiv abstract page, the full TeX source (arxiv.org/src/2611.23736: sections 0-5 plus the bib) and the project page. The appendices the paper cites (A.4, B, C, E.1-E.4, F, H) are NOT public. main.tex says "Supplementary material is built separately from supplementary.tex", and that file is not in the arXiv tarball. So every hyperparameter and detail that the paper puts in an appendix is unverified below.
- Code: No code has been released. The project page https://gaoxiang-linghu.github.io/GaussLearner/ says "Code Coming Soon" (checked 2026-11-28), and the arXiv page links no repository. Paper: https://arxiv.org/abs/2611.23736, HTML: https://arxiv.org/html/2611.23736v1
- Method:
  - Setting. The scene goes through discrete states t = 0..T. Each new state t >= 1 brings 'registered RGB-D observations' O^t. Each Gaussian is a learner g_i = (theta_i, R_i): theta_i are the standard 3DGS parameters, and R_i in [0,1) is its 'cross-state reliability'. The initial reconstruction is trained for 30k iterations, then R_i^0 = S_i^0 (its support at state 0).
  - Inside one state, R stays fixed and the field adapts over K rounds. The experiments use 10 rounds of 300 iterations on CL-Splats and 10 rounds of 1000 iterations on CL-3D and WAT. Support S, pressure P and the learning weight W are recomputed from ALL current-state training views before the first round and after every round. They then stay fixed during the next round. No views from earlier states are used.
  - Per-pixel inconsistency. Render RGB and depth from the current field for each current-state view. Compute eta_p = 1 - exp(-(dRGB_p + lambda_D * dD_p) / (1 + lambda_D)). dRGB and dD are 'calibrated' RGB and log-depth differences. The calibration and lambda_D are in the appendix, so unverified. There is no thresholding and no binary change mask.
  - Alpha-composition attribution. omega_ip = alpha_ip * prod_{j<i} (1 - alpha_jp), the renderer's own blending weight. Per view: support s_i^v = sum_p omega_ip (1 - eta_p) and pressure p_i^v = sum_p omega_ip eta_p. They are computed by differentiating a weighted feature render with respect to two-channel per-Gaussian probes f_i (gradient-weighted feature back-projection, Joseph et al., SIGGRAPH Asia 2025), so no Gaussian-by-pixel tensor is built.
  - Direction-Aware Pooling (DirPool), inspired by GAVIS (the same paper as our beags/visibility.py). Each view gets a direction d_i^v = (c_v - mu_i)/||c_v - mu_i||. That direction is softly assigned to G roughly uniform Fibonacci anchors with a von Mises-Fisher kernel. Weighted averages are taken within each anchor, aggregated by directional coverage, and jointly normalised into S_i >= 0 and P_i >= 0, with S_i + P_i < 1 = the Gaussian's current coverage. The exact normalisation, G and kappa are not in the main text (unverified).
  - Learning weight in Kalman-gain form. pi_obs = 1/(1 - S - P) and pi_hist = R/(1 - R). beta = pi_obs/(pi_obs + pi_hist), and W_i = P_i * beta_i = P_i (1 - R_i) / (1 - R_i (S_i + P_i)). With no history (R = 0), beta = 1 and W = P. An unobserved Gaussian has P = 0, so W = 0 and it is never updated. Support only modulates the response to pressure and never triggers an update by itself.
  - Weight-scaled parameter adaptation (after Adam). Adam first builds the full proposal theta~ = Adam(theta, grad L). The update realised is theta <- theta + W_i (theta~ - theta). The same W applies to position, scale, rotation (with normalised interpolation), opacity and appearance. Scaling the gradient before Adam is explicitly rejected, because Adam's normalisation undoes it.
  - Weight-guided optimizer-memory refresh. gamma_i = 1 - (1 - gamma_min) W_i, then m_i <- gamma_i m_i and v_i <- gamma_i^2 v_i, for every parameter field. This keeps the direction m/sqrt(v) and weakens the history of rows under high pressure. It is applied when W is recomputed, at round boundaries. That timing is my reading of 'refresh optimizer memory for subsequent rounds' and of the 'boundary-retention factor' in Table 3; the exact schedule is in Appendix B (unverified). The gamma_min value is not given.
  - Adaptive density control. The 3DGS opacity pruning and densification are kept: pruning removes the row's R, and splitting copies the parent's R to each child. The main text describes no other mechanism (such as seeding from RGB-D) for adding Gaussians where new content appears. Whether CL-3D 'scene expansion' uses one is unverified.
  - Outcome-gated reliability renewal at the state boundary. chi_i = [(P_init - P_final)/(P_init + eps)]_+, then R_i <- o^-1( o(R_i) + chi_i [ o(S_final) - o(R_i) ]_+ ), where o is the odds. R can only grow, and only when the adaptation resolved pressure AND the final support's odds exceed the current odds. The field then enters the next state with the adapted parameters and the renewed R.
- Change detection: The paper does no explicit change detection: no binary mask, no 2D-to-3D lifting step, no DINO/SAM features, no thresholds in the main text. The pipeline is:
(1) For every current-state training view, render RGB and depth from the current field. Compute a bounded soft inconsistency per pixel, eta_p = 1 - exp(-(dRGB_p + lambda_D dD_p)/(1+lambda_D)), from calibrated RGB and log-depth differences against the RGB-D observation.
(2) Lifting to 3D uses the renderer's own alpha-compositing weights omega_ip = alpha_ip prod_{j<i}(1-alpha_jp). Per view, s_i^v = sum omega (1-eta) and p_i^v = sum omega eta, computed as the gradient of a two-channel weighted feature render with respect to per-Gaussian probes. Occlusion is therefore handled exactly as the renderer handles it.
(3) DirPool fuses the views into S_i and P_i per Gaussian, with S+P < 1 = coverage. It uses Fibonacci direction anchors and a vMF kernel, so redundant nearby views are not over-counted and complementary directions add coverage.
(4) The edit/keep decision is continuous: W_i = P_i(1-R_i)/(1-R_i(S_i+P_i)). Rows with P = 0 (unseen, or seen only where render and observation agree) get W = 0.
(5) This is recomputed before the first round and after every round, so as pressure is resolved, W decays.
The paper argues that binary 2D masks (CL-Splats, O-SCD) are fragile under illumination change and occlusion and push 2D errors into 3D.
Not given in the main text (unverified): lambda_D, the RGB and depth calibration, G, the vMF kappa, the exact DirPool normalisation.
Inputs: the paper assumes registered RGB-D. Where the depth comes from on the CL-Splats and WAT datasets is not stated in the main text.
- Local optimisation: The paper uses no gradient masking and no hard selected set. Every parameter of every Gaussian gets the Adam proposal theta~ = Adam(theta, grad L), and the update realised is theta <- theta + W_i(theta~ - theta). The same scalar W_i applies to xyz, scale, rotation (normalised interpolation), opacity and appearance (SH), so each Gaussian moves as one coherent primitive. Rows with W = 0 (no pressure) do not move at all. The Adam moments are still accumulated from the full gradients each step. On top of that, at each recompute, m <- gamma m and v <- gamma^2 v with gamma = 1-(1-gamma_min)W. High-pressure rows forget their stale history; low-W rows keep it.
The loss L is the 'reconstruction objective'. Its exact terms (L1, SSIM, depth) are not written in the main text (unverified).
Pruning and densification follow standard 3DGS: opacity pruning removes the row and its R; splitting copies the parent's R to the children. The main text describes no special sampling of new Gaussians for added content. New content is handled only by standard densification (unverified whether the appendix adds seeding).
Schedule: 10 rounds x 300 or 1000 iterations per state on one RTX 4090. Timing and efficiency are in Appendix E.3 (not public).
- Forgetting control: GaussLearner uses no replay, no stored history images and no regulariser. Preservation comes from four mechanisms:
(1) Unobserved or consistent Gaussians get P = 0, so W = 0 and they are never updated.
(2) The cross-state reliability R lowers the adaptation share beta = pi_obs/(pi_obs + pi_hist). Rows that were well supported in past states respond less to current pressure, unless the current coverage is high.
(3) Post-Adam proposal acceptance means tiny gradients do not become full Adam steps; the realised step is scaled by W. The paper's pre-Adam gradient-scaling ablation is worse.
(4) Per-row Adam memory retention: low-W rows keep their history, high-W rows have it attenuated.
R renewal is gated. It grows only by the resolved fraction chi of the initial pressure and only towards a higher final support. It never decreases, except that pruning removes the row.
Baselines that use the other families: CLNeRF (replay), 3DGS+EWC (diagonal Fisher quadratic penalty), 3DGS+MAS (output-sensitivity importance penalty), CL-Splats and O-SCD (selective local optimisation; O-SCD adds a final global refinement).
The paper's own limitation: it keeps only the latest state and cannot replay earlier states.
- Results: Headline: +3.41 dB average PSNR over the strongest baseline (O-SCD) across 14 scenes. I checked this from the tables: 29.14 vs 25.72. 'All Gaussian methods share the same initial reconstruction and evaluation protocol.'

CL-3D (their new dataset: 6 real scenes with expansion, object add/remove/rearrange and illumination change; PSNR averaged over states). GaussLearner scores ClubRoom 26.02, FloorLounge 31.10, Fridge 26.39, OfficeHub 27.94, StudyNook 25.00, ApartmentRoom 25.30. The best baseline per scene is 22.33 (CLNeRF), 28.14 (CL-Splats), 24.95 (CLNeRF), 26.23 (CLNeRF), 23.39 (CL-Splats) and 20.87 (CLNeRF). SSIM is best everywhere (0.860-0.961). Plain 3DGS fine-tuning collapses, e.g. StudyNook 9.75 dB. On changed and on unchanged test views GaussLearner is best on both, but those values appear only in a figure.

CL-Splats dataset (4 scenes, state 1): 32.62 / 31.63 / 33.43 / 30.05, against O-SCD 31.05 / 30.24 / 32.88 / 29.70.

WAT (4 scenes, states 1-4 averaged): 31.57 / 28.33 / 27.14 / 31.38, against plain 3DGS 30.60 / 27.80 / 27.46 / 31.02. Plain fine-tuning wins on Grill, which has dense full observations, and on WAT on average GaussLearner is only about +0.4 dB over plain 3DGS (my computation). So the gain shows when revisits are incomplete.

Baseline behaviour: CL-Splats has the best unchanged-view quality among the baselines but is weak on changed views (Fridge appearance change, OfficeHub occlusion). O-SCD's final global optimisation hurts preservation.

Learning dynamics: mean P and W fall within each state.

Component ablation (average of StudyNook, Fridge and ClubRoom; changed / unchanged PSNR). Full method: 26.44 / 22.18.
- View-wise sum instead of DirPool: 26.10 / 21.86.
- W = P (no reliability): 26.02 / 21.90.
- Pre-Adam gradient scaling: 25.90 / 21.75.
- Frozen reliability: 26.06 / 21.87.
- Ungated renewal: 26.05 / 21.88.

Optimizer-memory ablation (changed / unchanged).
- Dense Adam, no refresh: 25.71 / 21.95.
- Sparse Adam (Taming 3DGS): 25.71 / 21.37, the worst preservation.
- Uniform gamma 0.90: 25.68 / 21.98.
- Uniform gamma 0.95: 25.67 / 21.97.
- Full method: 26.44 / 22.18, with mean gamma 0.944 and RMS retention rho_m 0.816, rho_sqrt(v) 0.829. Larger moments are attenuated more.

Caveats: every ablation delta is 0.3-0.8 dB on 3 scenes, with no seeds or variance reported. There is no 'no W at all, same rounds' arm, and no sweep over gamma_min, the round count or G in the main text.
- Limits: The authors' own limits:
- Sensitive to hard illumination (specular reflection, refraction; Appendix E.4).
- Keeps only the latest state, with no retrieval of past states.

Limits I see from reading it:
- The hyperparameters needed to reproduce it are not public: lambda_D, the dRGB and dD calibration, gamma_min, the anchor count G, the vMF kappa, the DirPool normalisation, eps, the exact loss and the exact refresh timing (all in an unreleased appendix). The code is 'coming soon'.
- It assumes the new observations are real, registered, mutually consistent RGB-D views of a physically changed scene. Pressure is treated as truth, and there is no way to arbitrate between conflicting observations.
- It cannot make up content where nothing is observed: P = 0 there, so those rows simply stay as they were.
- New content arrives only through standard densification. No seeding is described.
- R starts at S^0 and never decreases. A well-reconstructed region therefore always resists change to some degree; real changes still happen because P stays high until resolved, but slowly.
- Gains over plain fine-tuning are small when the views are dense (WAT).
- The ablations are small and have no variance.
- Changed and unchanged numbers are given only in a figure.
- Cost: one attribution render plus backward per current-state view per round. Timing is in the unpublished Appendix E.3.
- Transfer to VSE: A. WHAT THE REPO ALREADY HAS (checked in code, files not edited)
- Proposal acceptance after Adam already exists as FV7. `beags/vse_anchor.py` set_fv_step_scale / fv_step_pre / fv_step_scale_apply does p <- pre + s_i (p - pre) after optimizer_step, with Adam moments left at full-step values. vse_s1.py exposes it as --fv_step_scale. vse_fewview.py:413 computes s = clamp(w_train / fv_step_scale, 0, 1), with w_train = blend mass in pixels over the arc views.
- The paper's attribution trick already exists too: `vse_touch_diag.py:808 blend_mass` takes the gradient of a masked render with respect to colors_precomp = 1, which gives sum alpha*T per row. GAVIS (beags/visibility.py build_avf / query_avf, an SH-vMF field) is the paper's DirPool inspiration.
- FV7 is only a partial GaussLearner: it uses visibility (support) and not pressure, it is static (no rounds), and it has no DirPool, no reliability R and no Adam refresh.
- Measured on kitchen, G1 (GT few-view, `output/editing/fv/mip360_kitchen/g1_gt/*/report.md`), unseen_train dPSNR vs G0:

| Arm | Unseen dPSNR |
|---|---|
| FV0, plain fit | -7.91 |
| FV7, step scale alone | -4.74 |
| FV2, hard gate | -4.58 |
| FV5, replay | -0.60 |

- The FV-best bundle C1 = replay + gate + trust box + step scale 10 passed G1. The G2 edit fit g2f passed with gate + step scale + trust + struct protection.
- Lesson: in our narrow-cone setting replay beat every optimizer-side fix, so GaussLearner's 'no replay' claim should not be taken over as is.

B. HOW W WOULD DECIDE EDIT VS KEEP PER GAUSSIAN (concrete)
1. Current-state views O^t of a round = that round's edited images with their loss-weight maps:
   - K0 (valid_key);
   - the stored arc targets (W > 0 pixels);
   - the warp targets at training cameras (covered pixels, `--warp_targets train`);
   - optionally the `--warp_uncovered orig` pixels.
2. Per pixel, eta = 1 - exp(-(dRGB + lambda_D dD)/(1 + lambda_D)).
   - dRGB = mean |render - target| divided by a calibration scale. One option (our choice; the paper's calibration is not public) is the original model's median residual on its own training photos.
   - dD = |log D_render - log D_hat| / sigma_band (MoGe per-band sigma), used only where L_d is trusted.
   - Start with lambda_D = 0, because MoGe depth is noisy.
   - Multiply both (1 - eta) and eta by the pixel's loss weight, so weight-0 pixels (`--w_seen 0`, B ring) give no evidence.
3. s_i^v and p_i^v: blend_mass with channel 0 masked by w(1 - eta) and channel 1 by w*eta. That is one render plus backward per view, and it is exactly the paper's two-channel probe.
4. DirPool: our own version (the exact formula is unavailable), with 32-64 Fibonacci anchors and a vMF kernel per Gaussian. The key effect for VSE: the 65 near-duplicate frames of one 25-degree arc count as about one direction, not 65 views. The paper's 'view-wise sum' ablation is exactly that over-counting.
5. W_i = P_i(1 - R_i)/(1 - R_i(S_i + P_i)), set to 0 on locked groups (keep lockout as a hard mask), applied with fv_step_scale_apply in place of FV7's support scale.
6. The KEEP set falls out by itself:
   - rows no edited image sees (P = 0): behind the bulldozer, back faces, far background;
   - rows seen only where the target already agrees with the render: K pixels warped from the key, orig-anchored uncovered pixels. These give support, not pressure.
   This directly answers the user's 3d hypothesis (rows with tiny gradients get full Adam steps): their W is tiny, and acceptance happens after Adam. The paper's pre-Adam-scaling ablation (-0.5 dB) argues for this placement. The EDIT set = rows with W > 0. W decays round by round as the edit is fitted.
7. Visualise W, P and R by rendering them as colours (colors_precomp) at >= 5 views, with titled grid columns, and keep every round's renders.

C. RELIABILITY FOR A GLOBAL EDIT (the main change needed)
- If R^0 = S^0 comes from the original photos, every well-reconstructed row resists the snow. Example: R = 0.8, coverage 0.5, P = 0.4 gives W = 0.4*0.2/0.6 = 0.13, against 0.4 with R = 0. A global edit must recolour everything it sees, so:
  - colour groups: R^0 = 0, i.e. W_col = P;
  - geometry groups (xyz, scale, rotation, opacity): R^0 = S^0, i.e. W_geo = P(1 - R^0)/(1 - R^0(S + P)).
- This constrains geometry without freezing it, which matches the 'no colour-only fits' rule.
- It is also the candidate fix for the TRANSPARENT BULLDOZER, IF that comes from opacity or scale drift of original rows seen from the narrow fan. This is unverified. Check first, without GPU training: compare the opacity change of the bulldozer rows in s3_orig/c_unc2_pkey05_it8k against their S^0 and their DirPool coverage.
- The per-group split is our variant. The paper applies one W to all parameters.

D. VSE AS CONTINUAL LEARNING OVER ROUNDS
- State 0 = the original GW. It is already the paper's 'initial reconstruction'. Compute S^0 with one attribution pass against the original photos; no warm-up training is needed.
- The user's 'warm up on the full dataset' can mean:
  - (i) the original data: this is state 0, the paper-faithful reading;
  - (ii) a short joint fit on K0 plus all arcs. Then later states replay the same data, so it is no longer continual learning. Use it only as a comparison arm.
- State 1 = key: K0 + K0-only warp targets + key seeds (R = 0). Run K rounds, e.g. 5 x 600 iterations (paper: 10 x 300-1000). Before each round, recompute S, P and W, then refresh the Adam moments (state['exp_avg'] *= gamma, state['exp_avg_sq'] *= gamma^2 per row; gamma_min must be guessed, e.g. 0.5). At the end, renew R with the chi gate. Rows the key fit resolved gain R, which gives a soft version of the Q0 lock and of the 'never edit twice' keep rule.
- State 2 = the fan batch (H+, H-, U). State 3 = chain C1. State 4 = the second key (today's S4 goal).
  - Better: generate each arc after the previous state, with K taken from renders of the CURRENT fitted model (the vse_s3_seq.py K-source rule). Then new frames are conditioned on what was already fitted.
  - Paper-faithful: no replay of K0 (its colour arrives as K-pixel support).
  - Safer, given the G1 lesson: keep `--warp_uncovered orig` and a few key draws.
- For the second key: a rendered (1 - R) map, together with the DirPool per-direction coverage, marks which pixels still need editing; high-R, low-P pixels are 'already edited', i.e. K. That is a GAVIS-style directional decision on which pixels to edit next.
- Keep one Adam state across rounds and states: the gamma refresh replaces an optimizer reset. The paper's Sparse Adam row (unchanged views 21.37 vs dense 21.95) warns that SparseGaussianAdam's stale moments hurt preservation; we use SparseGaussianAdam.
- Densify: children inherit R via register_extra 'parent' inheritance (the mechanism fv_step_scale already uses); seeds and newborns get R = 0. KEEP G2's struct protection (prune and split newborn rows only). The paper densifies all rows, but our G2 showed that is harmful without lockout.
- A low chi (pressure not resolved) marks rows where arcs disagree. Those rows gain no reliability and are candidates for regeneration, not averaging.
- Cost (estimate): about 100-200 views per state x 1 render + backward per round, i.e. minutes per state. Split the states over separate debug jobs from a frozen snapshot.

E. WHAT DOES NOT CARRY OVER
1. VSE targets are generated and can disagree with each other. W scales pressure; it cannot arbitrate, and results depend on arc order.
2. There is no generation for unseen regions. P = 0 keeps them original: that is the 'far keep clean' half, but the 45-133 degree regions no edited image covers stay unedited. A second key or RC-ArtiFixer is still needed.
3. The paper has no replay, while our G1 says replay matters most. Use W gating as a complement.
4. Snow geometry needs our seeds; the paper only densifies.
5. Their RGB-D sensor depth vs our MoGe differential depth.
6. Hyperparameters and code are unavailable, so all numbers above are our choices.
7. Their scenes have broad revisits, while our cone is about 25 degrees; on dense data (WAT) their gain over plain fine-tuning is about +0.4 dB.

F. SUGGESTED SMOKE ARMS (debug QoS, same inputs as c_unc2_pkey05_it8k or g2f, each with the 10-view replay video)
1. Pressure-W in place of FV7's support scale, with R = 0, 8 x 1000-iteration rounds with recompute and gamma refresh.
2. Arm 1 + DirPool.
3. Arm 2 + geometry-only R^0 = S^0.
4. Rounds as states: key -> fan -> chain, with R renewal.

Score them on key PSNR, far clean edit, far keep clean, glitter, L_fs and the visual check. Any short codes adopted for these arms must go into GLOSSARY.md.

### CL-Splats: Continual Learning of Gaussian Splatting with Local Optimization (Ackermann, Kulhanek, Cai, Xu, Pollefeys, Wetzstein, Guibas, Peng; ETH Zurich / Stanford / CTU Prague / Google DeepMind). arXiv 2506.21117 (v1 26 Jun 2025, v2 15 Oct 2025).

- Venue: ICCV 2025. The project page BibTeX and the repo README both say ICCV 2025. The CVF open-access page is listed in search results; pp. 7808-7817 comes from a search summary and I did not check it. The arXiv HTML v2 itself names no venue.
- Code: https://github.com/jan-ackermann/cl-splats. I read HEAD 587fffc (2026-06-12, "refactor: remove dead code and unused depth-map plumbing"). The README calls it a "public reimplementation" built partly with Claude and says it may differ from the paper. In practice it does NOT match the paper: (1) 2D-to-3D lifting uses Depth-Anything-V2 back-projection with kNN to Gaussians, not centre-projection majority voting. (2) The new-point sampling module was deleted; tests/test_bugs.py asserts that clsplats/sampling does not exist. (3) The local-optimization CUDA kernel is struck through in the Todo list, so it was not released; rendering is plain gsplat. (4) Detection uses DINOv2 ViT-B/14 with threshold 0.8 and dilation off, where the paper uses ViT-S/14 with tau=0.5 and dilation. Data: huggingface.co/datasets/ackermannj/cl-splats-dataset. Project page: cl-splats.github.io.
- Method:
  - Setting (Sec. 3): you have the previous 3DGS G^{t-1} and a new image set I^t = (I_0..I_n) that shows local changes. No past information other than G^{t-1} is available, so there are no old images and no replay buffer. Goal: update only the regions that changed.
  - Step 0, poses (Sec. 3.1, Supp. 'Camera Pose Estimation'): COLMAP over all times jointly for real data, Blender poses for synthetic data. The supplement also describes registering new images to an existing model (feature_extractor -> vocab_tree_matcher -> image_registrator). This incremental variant costs about 1.2 dB PSNR and is up to 20x faster.
  - Step 1, 2D change detection (Eq. 1-2): render I_hat_i^{t-1} from G^{t-1} at each new pose c_i^t. Extract DINOv2 patch features F_hat = E(I_hat), F = E(I). Set M_i^t = 1 if cos(F_hat, F) <= tau_1, else 0. Resize to full resolution and dilate.
  - Step 2, lift to 3D by mask majority voting (Sec. 3.2, Supp. Eq. 3): project every Gaussian centre into every new view. c_i = number of views where the centre lands in the mask; o_i = number where it falls outside the image. Then g_i is in O^t iff (4/3) o_i < |I^t| < 2 c_i. The main text phrases this as 'inside the masks in more than K viewpoints', with K unspecified. O^t is the 3D change mask.
  - Step 3, bounding region (Sec. 3.3 'Sphere Pruning', Supp.): HDBSCAN on O^t (min cluster size 1000), outlier removal, then one sphere per cluster. Centre m_i = cluster mean; radius = 1.1 x the 98th-percentile distance to m_i. One object may get several spheres.
  - Step 4, new-point sampling for added objects (Alg. 1-3): if |O^t| >= n, return. If |O^t| = 0, sample uniformly in the bbox of G^{t-1} (Alg. 2). Otherwise run K-Means (K=10) on O.xyz, fit a GMM with cluster centres as means and a diagonal covariance from the 'vector from the center to the furthest point', and sample n/5 points (Alg. 3). In every case keep only samples that pass the same majority vote, add them to O, and recurse until |O| >= n. n is not given. New points get the remaining 3DGS parameters from 'standard SfM-based initialization'. Sampling runs whatever the change type is.
  - Step 5, local optimization (Sec. 3.3, Supp. '3DGS Optimization in Changed Regions'): official 3DGS with all default hyperparameters. Gradients of every Gaussian not in O^t are masked, and only O^t gets optimizer steps ('also prevents unwanted movement due to first and second moment from Adam'). Duplication and pruning touch only O^t (Sec. 11.1). Every 15 iterations, Gaussians of O^t whose centre is outside the union of spheres are removed; on average fewer than 1 Gaussian leaves per iteration. 30k iterations (Sec. 9.1); about 5k (40 s, Quadro RTX 6000) already gives high quality.
  - Step 6, local CUDA kernel (Supp.): project O^t onto a ceil(w/16) x ceil(h/16) boolean tile mask, reusing that projection for the per-tile depth sort. Forward and backward render threads on false tiles exit early, and the backward-preprocess threads of Gaussians outside O^t exit. This gives the same gradients as full 3DGS for O^t (Table 6: 12.93 ms full vs 4.40 ms on a 30% crop).
  - Applications (Sec. 5, 10, 11): (a) Batched or concurrent updates: run the method in parallel on non-overlapping changes, then merge with G^t = O_1^t U O_2^t U G^{t-1} \ G^{t-1}[~I_1 ∩ ~I_2] (Eq. 4, as printed). (b) History recovery: store O^t and its index mask I^t right after selection, before optimization. Reorder so static Gaussians come first (Eq. 7); this ordering holds because only O^t is densified or pruned. Recover G^{t-1} = O^t U G_static^{t-1} (Eq. 9; Alg. 4 recurses for multi-step). Cost: 36 MB per step vs 1173 MB for full checkpoints on real data.
- Change detection: PAPER, inputs: the render of the current model G^{t-1} at each new camera, and the new image. Features: DINOv2 'Dinov2-small-14'. Images are center-cropped to w14 = w - (w mod 14), h14 = h - (h mod 14), ImageNet-normalized, and the last-layer patch tokens are used (floor(w/14) x floor(h/14) grid). The cosine-similarity map is bilinearly resized to (w14, h14), zero-padded back to (w, h), and thresholded at tau_1 = 0.5 (changed if cos <= 0.5). It is then dilated by 2% of the image width, implemented as a conv with an all-ones kernel followed by '> 0' (the main text calls it a 'sliding quadratic kernel').

PAPER, 2D->3D: only the Gaussian CENTRE is projected with the camera projection matrix. No depth or occlusion test is described, and none of the visibility weighting or opacity that GAVIS uses. The rule is Eq. 3: g_i in O^t iff (4/3) o_i < |I^t| < 2 c_i. The authors say this 'guarantees that the changed region is well observed while admitting less robust detection in 2D'.

My observation (derived, not stated): a centre cannot be inside the mask and outside the image in the same view, so c_i <= |I| - o_i. Then 2c_i > |I| forces o_i < |I|/2 < (3/4)|I|, which means the o_i clause as printed is redundant and the rule reduces to 'inside the mask in more than half of ALL new views'. The authors may have meant a majority over in-frame views; unverified. After selection: HDBSCAN (min cluster size 1000), outlier removal, spheres with radius 1.1 x the 98th-percentile distance.

Mask quality (Table 4, synthetic, against manual masks; recall / precision): colour L2 0.761 / 0.281; SSIM 0.745 / 0.332; DINO M from Eq. 2: 0.961 / 0.370; 'w/o dilation' 0.941 / 0.611; full reprojected masks after optimization 0.942 / 0.609. The full masks are tile-blocky because 3DGS is optimized per 16-px tile. The authors stress that recall matters more than precision. Failure case: thin structures make the area too small, and those parts cannot be changed. Naive sampling (fixed count over the whole scene, or a fixed radius around inliers) loses up to 6 dB.

RELEASED CODE, which differs from the paper: DINOv2 ViT-B/14 (dinov2_vitb14), images resized (not cropped), changed if cos < 0.8, dilation off by default (kernel 31), nearest upsample. Lifting (depth_anything_lifter.py):
- Depth-Anything-V2-Small relative depth, aligned per view by least squares 1/z ~ a*mono + b on unchanged pixels with rendered depth > 0. The view is skipped if R^2 < 0.3.
- Up to 2048 changed pixels and 1024 unchanged pixels are back-projected per view. kNN (k=8) to Gaussian means, with scale-normalised distance < 2.5.
- Positives also pass a depth-consistency gate |z_knn - d| < 0.05 + 0.05 d. Contributions are Gaussian-weighted.
- score = 2.0*pos / (2.0*pos + 0.25*neg).
- A Gaussian is kept if visible_views >= 2, positive_views >= 2, seed_views >= 1 and positive/visible >= 0.3; it is active if score > 0.6.
- Primitives: connected components (radius 0.1 x extent of the active set, at most 4096 subsampled points), then a sphere (95th percentile + 0.02) or an OBB when the eigenvalue ratio > 2.
- Local optimisation: PAPER:
- Gradient masking: every Gaussian not in O^t gets zero gradient and no optimizer step, so the static scene is frozen. Masking applies to all parameters; frozen Gaussians keep geometry AND colour.
- Which parameters are free: not listed explicitly. 'All default hyperparameters' of official 3DGS implies all 3DGS parameters of O^t (xyz, scale, rotation, opacity, SH) with the default L1 + 0.2 D-SSIM loss over the full image; no masked loss is described.
- Densification: duplication and pruning act only on O^t.
- Pruning: every 15 iterations, any O^t Gaussian whose centre is outside the union of spheres is deleted.
- Added content: Alg. 1-3 sample new points (bbox-uniform when O is empty, otherwise a K=10 K-Means/GMM around O drawing n/5 per round). Only samples that pass the same mask majority vote are kept, which acts like carving a visual hull from the 2D masks. New points are initialized 'following the standard SfM-based initialization'; how their colour, scale and opacity are set is not stated. Sec. 9.1 adds that, unlike GaussianEditor, the background is kept during this optimization; GaussianEditor-style rendering of only the changed Gaussians diverged and pruned everything.
- Iterations: 30k, with quality already high at 5k.
- Speed: the tile-mask kernel cuts time by about 60% (Table 5: 5 min vs 8 min).

RELEASED CODE:
- Masks grads of all params of inactive rows and also masks means2d.grad, so inactive rows never densify.
- Zeroes Adam exp_avg / exp_avg_sq of inactive rows at the start of each timestep, so momentum from earlier timesteps cannot move frozen rows.
- In the CL phase, gsplat DefaultStrategy runs with prune_opa = 0 and opacity reset never, because both would touch frozen rows. Low-opacity pruning (< 0.005) is applied only to active rows.
- Primitive pruning every 50 iterations, applied after 3 consecutive checks outside by more than 0.02, followed by a primitive refit. lambda_bound (soft distance-to-primitive loss) is 0 by default.
- iters_per_timestep defaults to 100, with sh_degree 0.
- No new-point sampling: added content must come from densifying active Gaussians.
- Forgetting control: Forgetting is controlled ONLY by the hard freeze of everything outside O^t, with exact gradients for O^t. There is no replay of past views or images (the setting assumes none are available), no distillation, and no regularizer toward old parameters; I found none in the text. Ablation (a), no frozen background, drops Level-2 from 40.833 to 20.773 dB.

Also relevant: the '3DGS+M' baseline (all Gaussians free, photometric loss only inside the 2D masks) is much WORSE than plain 3DGS: 15.127 vs 21.993 dB synthetic and 8.585 vs 11.764 dB real. The authors' explanation: 2D masks without 3D locality cause unintended updates elsewhere.

History: store (O^t, I^t) before each optimization, keep static rows first (Eq. 5-8), and recover any earlier state exactly with Alg. 4 (36 MB per step vs 1173 MB). Multi-day experiment (Supp. 11.2, Level-2, 3 changes, 25 images each): 'no error accumulates due to forgetting' (qualitative only).

Concurrent changes are merged with Eq. 4, which assumes NON-overlapping changes.
- Results: Table 2, CL-Splats dataset at 960x540 (PSNR / LPIPS / SSIM / FPS):

| Method | Synthetic | Real |
|---|---|---|
| 3DGS | 21.993 / 0.189 / 0.838 / 221 | 11.764 / 0.376 / 0.399 / 125 |
| 3DGS+M | 15.127 / 0.303 / 0.737 / 254 | 8.585 / 0.461 / 0.271 / 151 |
| GaussianEditor (same masks, 30k it) | 19.801 / 0.197 / 0.871 / 227 | 24.133 / 0.143 / 0.867 / 137 |
| CLNeRF | 26.758 / 0.322 / 0.738 / <1 | 24.541 / 0.373 / 0.658 / <1 |
| CL-NeRF | 30.063 / 0.058 / 0.939 / <1 | 23.268 / 0.290 / 0.725 / <1 |
| CL-Splats | 40.125 / 0.015 / 0.985 / 223 | 28.249 / 0.065 / 0.930 / 135 |

A dense recapture with 3DGS gives about 42 dB, which the authors treat as the upper bound.

Table 3, CL-NeRF dataset (PSNR / LPIPS / SSIM): 3DGS 11.072 / 0.356 / 0.537; CL-NeRF 27.302 / 0.177 / 0.829; CL-Splats 29.984 / 0.156 / 0.839.

Table 4 (masks): see change_detection.

Table 5, Level-2 (PSNR / SSIM / LPIPS / time):

| Variant | Result |
|---|---|
| (a) no frozen background | 20.773 / 0.811 / 0.176 / 8 min |
| (b) all-vote (inside the mask in every view) | 35.611 / 0.881 / 0.102 / 5 min |
| (c) without kernel | 40.812 / 0.978 / 0.018 / 8 min |
| (d) rectangle / OBB primitive | 40.717 / 0.979 / 0.018 / 5 min; boxes cost 3x the FLOPs |
| (e) full | 40.833 / 0.980 / 0.018 / 5 min |

Convergence: 5k iterations in 40 s vs CL-NeRF 25k iterations in 50 min (75x).

Data:
- Synthetic levels: 1 m2 with changes of 10-20% of the scene; 100 m2 with 1-2%; 400 m2 with <1%.
- Each level has 200 base frames and 25 change frames, and covers add / remove / move / multi.
- Real data: 5 iPhone scenes with 100-200 base images and 10-30 change images.
- All edits are local object changes; no global appearance change is tested.
- Limits: Stated by the authors: quality is bounded by the base 3DGS. The method 'assumes localized changes' and 'does not handle global illumination variations'; geometry and appearance updates are left to future work. Large scenes with fine detail (e.g. driving) would not scale easily. Thin structures make the change area too small, and those parts then cannot be changed (Fig. 12).

My observations:
- The voting has no occlusion test (centre projection only).
- Eq. 3 as printed reduces to 'inside the mask in more than half of ALL views' (my derivation). This penalises Gaussians seen in only part of a sweeping camera set, and the all-vote ablation shows stricter voting costs about 5 dB.
- Gaussians that no new image constrains can never change.
- No replay, so Gaussians selected again in a later timestep have no anchor to earlier targets.
- Eq. 4 only handles disjoint changes.

Unverified or missing:
- n for sampling; how sampled points get colour, scale and opacity; the outlier-removal method; K in the main text.
- Whether c_i was meant over in-frame views.
- The exact loss. I assume the default 3DGS loss over the full image; no masked loss is described.
- The final 3k characters of the HTML (end of the per-scene result tables) were not read.

Code: a reimplementation that diverges from the paper (Depth-Anything lifting, no sampling module, no CUDA kernel, threshold 0.8 vs 0.5, 100 iterations per timestep). Paper numbers cannot be assumed to reproduce with it. My copies, for reference only, are in /scratch_local/claude-132904/-leonardo-work-IscrC-EditGS-repos-CVPR2027-InpaintingPaper-BEA-GS-GWrap/d83c0177-8e5f-4e04-801a-1b7bcc50fb46/scratchpad/clsplats_repo/repo; the HTML text is in /scratch_local/claude-132904/-leonardo-work-IscrC-EditGS-repos-CVPR2027-InpaintingPaper-BEA-GS-GWrap/d83c0177-8e5f-4e04-801a-1b7bcc50fb46/scratchpad/scripts_cl/cl.txt.

On the user's 'GaussianLearner* is a November arXiv': I searched for it, but deep-reading it was not my task. No exact match for 'GaussianLearner'. Nearby November-2026 hits are 2611.07979 'Perception Over Geometry' (mesh-based splatting) and 2611.33374 'VersionGS' (versioned Gaussians for dynamic GS); an October-2026 hit is 2610.28490 'Learning from Automatic 3DGS Edits for Online Bayesian Scene Change Detection' (Zhu, Julier). None is confirmed as the intended paper. The orchestrator should ask the user for the link or ID.
- Transfer to VSE: CARRIES OVER:

(1) The core loop matches the user's proposal. In each round, render the CURRENT fitted model at the new arc's cameras, compare it with the arc frames, and select only the Gaussians whose views still disagree. 'Use the learned Gaussians to decide which need editing' is exactly CL-Splats' detect-against-G^{t-1} step, and warm-up then arcs maps onto t = 0, 1, 2, ... For this to work, the arc must be generated conditioned on renders of the current model; otherwise it disagrees everywhere in the overlap and the whole overlap is re-selected. DINOv2 at tau 0.5 is semantic. It will likely flag original-vs-snow surfaces, but probably not two different snow textures, which favours consistency across arcs; it may also miss colour or brightness drift. Both are untested. Table 4 shows pixel L2 and SSIM masks have lower recall (0.76 / 0.75 vs 0.96).

(2) The hard-freeze mechanics are the strongest result (20.8 vs 40.8 dB without them). The released code adds three details our lockout should match: mask the gradients of all params plus means2d.grad (so frozen rows never densify), zero the Adam moments of frozen rows after warm-up, and disable opacity reset and global opacity pruning during the edit rounds. I did not check whether vse_anchor's lock does this. CL-Splats freezes colour too outside O, whereas our lockout freezes only geometry and leaves colour free. Inside the active set everything stays free, which is consistent with the no-colour-only-fit rule.

(3) For the 'seen by the edited cameras' set, use GAVIS PhiT (transmittance-weighted footprint, which handles occlusion) instead of their centre-in-mask count. Use a ratio over in-frustum views (like the released min_positive_ratio 0.3 over visible views), not a majority over all 81 frames: an arc sweeps, so each Gaussian is in frame for only part of it, and stricter voting cost about 5 dB in their ablation.

(4) Per-round history deltas (O^t, I^t, stored before each round) give exact rollback and per-arc ablation for almost no storage.

(5) Sphere or OBB pruning with hysteresis is a cheap way to keep newly added snow Gaussians inside S grown, if we want that bound.

DOES NOT CARRY OVER:

(a) A global edit breaks their localized-change assumption, which they list as a limitation. Against the original model, DINO masks for 'snowy winter' cover about the whole frame. O becomes every Gaussian in the frusta (and behind them, since there is no occlusion test), so there is no locality, no speedup (and the kernel is unreleased anyway), and no useful sphere bound in round 1. Locality only appears from round 2 on, measured against the already-edited model.

(b) There is no replay or regularizer. In overlaps, a Gaussian re-selected in round t is fully free and can overwrite round t-1. CL-Splats is safe here only because real images are consistent ground truth; VACE arcs are not. We still need vse_s3_seq-style replay of earlier arc targets, or a gate that excludes Gaussians already agreeing with the new arc.

(c) It cannot fix the far-view failure. By design, nothing that no new image constrains is ever updated, so the 45-133 deg parts stay at the original look, exactly like our '--warp_uncovered orig' holds. Only an arc that actually covers those parts fixes them, so the order of arcs and their coverage of unseen mass still decide the result.

(d) Their new-point sampling carves with 2D change masks. With masks covering the whole image it does not constrain where new points go, so it adds nothing for snow geometry; our key depth seeds (back-projected edited depth) are the better source. The released code dropped sampling entirely.

(e) Eq. 4 parallel merge needs disjoint changes. Our arcs overlap at K0, so arcs cannot be fitted in parallel and merged.

(f) Their 3DGS+M result (loss only inside 2D masks with all Gaussians free is worse than no mask) warns that pixel-level holds without 3D freezing let unconstrained regions drift. This is plausibly related to the transparent bulldozer, but that is my speculation and untested.

### GaussianUpdate: Continual 3D Gaussian Splatting Update for Changing Environments (Lin Zeng*, Boming Zhao*, Jiarui Hu, Xujie Shen, Ziqiang Dang, Hujun Bao, Zhaopeng Cui; State Key Lab of CAD&CG, Zhejiang University). arXiv 2508.08867v1, 12 Aug 2025. Sources I read in full: the arXiv HTML v1, the ICCV camera-ready PDF (same method text as arXiv) and the 6-page supplementary PDF from the project page. NOTE: the user now says the paper they meant ("GaussianLearner*") is a November arXiv paper. GaussianUpdate is from August 2025, so it is probably not that paper. I did not search for the November one; that was outside this step.

- Venue: ICCV 2025. The arXiv comment says "Accepted to ICCV 2025", the project page header says "ICCV 2025", and a CVF open-access page exists. Project page: https://zju3dv.github.io/GaussianUpdate
- Code: NONE public (checked 2026-11-28). The project page links only to the paper PDF, the supplementary, videos and author profiles. github.com/zju3dv/GaussianUpdate, zl264/GaussianUpdate and BoMingZhao/GaussianUpdate all return 404. A GitHub repo search finds only an unrelated AnaghBenjwal/GaussianUpdate ("persistance object memory gaussian splatting"). Paper PDF: https://raw.githubusercontent.com/BoMingZhao/open_access_assets/main/GaussianUpdate/UpdateGaussian2025ICCV_cameraReady.pdf ; supplementary: .../UpdateGaussian2025ICCV_supp.pdf
- Method:
  - Task: at each new time t you get a full multi-view capture {I_f^t, f=1..N} of the CHANGED real scene, with poses. The 3DGS field from t-1 is updated to t, and every earlier time stays renderable (recall). Changes are modelled as 3 types: lighting change, object disappearance, object addition.
  - Step 0, initial model T0: plain 3DGS initialised from dense MVS points. Outdoor scenes with sky (WAT Community, Spa, Street) also get a 'sky ball' (supp. B): 100,000 points spread uniformly inside a sphere whose radius is 10x the radius of the MVS cloud.
  - Hybrid representation (Eq. 7): a global appearance model {Δs_i^t, ΔY_i^t} = F(H{μ_i, t}). H is a 4D hash grid over (xyz, t) with L=16 levels, 2^21 entries per level, F=4 features and coarsest resolution 16 (supp. A). F is a tiny MLP, 2 layers x 128 neurons, with a 51-d output: 48 SH coefficients plus 3 scales. It predicts INCREMENTAL SH and scale per Gaussian. t is normalised to [0,1] per scene. Old Gaussians' position, rotation and opacity are not touched by this model.
  - Stage 1, global appearance update (7k iters, densify OFF, 'focusing solely on the global appearance model'): (a) render the t-1 model at each new camera to get I_f^{t-1}; (b) run SAM instance segmentation on I_f^t and I_f^{t-1}; (c) compute the IoU between corresponding instances; instances with high IoU give the masks M_f^t and M_f^{t-1}; (d) M_f = M_f^t ∩ M_f^{t-1} is the 'layout-invariant' mask; (e) loss L_st = (1-λ) L1·M_f + λ L_D-SSIM·M_f (Eqs. 8-10), so the hash model learns lighting only on static regions.
  - Stage 2, geometric layout update (8k iters, appearance model FIXED, densify ON for the new points only: the ablation text says 'densifying only the newly added points'): (a) Addition: sparse SfM/COLMAP points of the new capture become the initial Gaussians G_add of new objects. (b) Removal: every previous Gaussian in G_p gets a learnable removal factor m, ψ(m) = 1/(1+e^{-1000 m}) (Eq. 12), multiplied ONLY into the opacity of G_p. (c) Optimised: m and the properties of G_add. Loss L_nd = (1-λ1) L1 + λ1 L_D-SSIM + L_reg (Eq. 11), with L_reg = λ2 (1-ψ(m)) ψ(m) + λ3 BCE(ψ(m), 1) (Eq. 13). The first term pushes ψ to 0 or 1; the BCE term pulls it toward 1 ('keep'). (d) At 5k and 8k iters of this stage: candidates G_c are Gaussians with ψ(m) < τ = 0.01; DBSCAN removes sparse outliers in G_c 'far from surfaces of missing objects'; the rest are 'clustered into a bounding box'; ANY Gaussian of G_p inside the box is pruned, i.e. set inactive in the visibility pool, not deleted.
  - Stage 3, joint refinement (15k iters): optimise the appearance model and the G_add properties together with L_rd = (1-λ) L1 + λ L_D-SSIM (Eq. 14), to clean artifacts around removed objects. After 4k iters of this stage, importance pruning (Eq. 15, after RadSplat): v_i = max over pixels n in N_1 (pixels touched by Gaussian i in all current-time training views) of α_i^n T_i^n; Gaussians with v_i < 0.05 are discarded. The text says it prunes 'excess Gaussians in G_e'; G_e is never defined (probably G_add, UNVERIFIED).
  - Total per update: 7k + 8k + 15k = 30k iters (supp. Table 4 keeps the sum at 30k).
  - Visibility pool P_v (Sec. 3.3): per Gaussian, it records over the whole time span whether it is active. 'Pruned Gaussians will actually be set to inactive, and vice versa.' This gives primitive-level recall of earlier states and the change visualisation (Fig. 5: green = added, red = removed). 'Visibility' here means active/inactive state, NOT camera coverage.
  - Generative replay (Sec. 3.3): store only the camera extrinsics of past training views. At each new time step, re-render those past views from the previous (t-1) model and add them as 'historical cues in our training dataset'. Fig. 2 labels: 'Previous GS -> Differentiable Rendering -> Reply Loss T = K' and 'Current GT Loss T = N+1'. So replay targets carry their own past timestamp (INFERRED from the figure). Not stated: the replay/current mix ratio, the number of replayed views, whether replay is used in all 3 stages, and whether the renders are made once or on the fly.
- Change detection: Three separate mechanisms. None of them uses camera visibility or coverage.
(1) 2D layout-invariant mask (Stage 1 only): inputs are the new real image I_f^t and the render of the t-1 model at the same pose. SAM instance masks are computed on both, the IoU of 'corresponding instances' is computed, and instances with 'high IoU' at both times form M_f^t and M_f^{t-1}, intersected into M_f. NOT STATED: how instances are matched, the IoU threshold, and the SAM settings. This mask is NOT lifted to 3D; it only gates the Stage-1 photometric loss. Ablation without it: 26.18 vs 26.55 dB. The paper says without it the hash model absorbs the geometry-change areas early, and object removal can fail.
(2) 3D removal detection by optimisation, not by projecting masks: each old Gaussian has a learnable gate ψ(m) (steep sigmoid, slope 1000) on its opacity. The photometric loss on the new images, plus L_reg (bimodal term plus BCE toward 1), drives ψ to 0 where content vanished. The 2D-to-3D lifting therefore happens through differentiable rendering of this opacity gate. Threshold τ = 0.01 gives the candidates. DBSCAN (eps and min_samples NOT STATED) drops scattered false candidates. The survivors define 'a bounding box' (whether there is one box or one per cluster is ambiguous, UNVERIFIED), and every old Gaussian inside it is pruned. This runs at Stage-2 iters 5k and 8k.
(3) Addition: there is no detector. Sparse SfM points of the new capture are added as G_add, and only G_add is densified. NOT STATED: whether all SfM points are added or only those in changed regions, and how the new SfM is registered to the old frame (presumably shared poses).
Lighting change is handled globally by the (xyz, t) hash field, with no detection.
- Local optimisation: Which parameters each stage trains (old Gaussians' own μ, Σ, σ, SH appear never to be optimised after T0; this is INFERRED from 'the removal factors m and properties of G_add are optimized' and 'optimize the appearance model and properties of G_add together'; the paper never says 'frozen' explicitly):
- Stage 1: only the appearance model (paper: 'separately optimizing the 4D hash grid'; whether the MLP trains too is not stated explicitly). Densify off. Loss masked by M_f (the only explicit gradient or loss masking in the paper).
- Stage 2: removal factors m of old Gaussians, plus all properties of G_add. The appearance model is frozen. Densify on, for G_add only.
- Stage 3: appearance model plus G_add.
So an old Gaussian can change only through (a) hash-predicted ΔSH and Δscale and (b) a multiplicative opacity gate in [0,1] with a prior toward 1, followed by a cluster-level hard prune.
Pruning: (i) removal prune through τ = 0.01, DBSCAN and bounding box, giving inactive entries in the pool; (ii) importance prune of v_i = max αT < 0.05 over the CURRENT training views, after 4k iters of Stage 3, on 'G_e' (undefined, probably G_add).
Sampling of new Gaussians: COLMAP sparse SfM points of the new images, then standard 3DGS densification of G_add only. Ablation 'w/o Addition' (densify only, no SfM seeds): 25.96 vs 26.55 dB, and Fig. 3 shows new objects under-reconstructed.
Not reported: learning rates, λ, λ1, λ2, λ3.
- Forgetting control: Main tool, generative replay: past camera extrinsics are stored, and past views are re-rendered from the previous model and used as supervision. No past images are stored. Evidence: 'Baseline' (3DGS + appearance model + visibility pool, NO replay) collapses. WAT per-scene PSNR is e.g. Kitchen 16.44, Community 11.13, Street 13.12, vs Ours 28.02, 23.88, 22.80. Upper bound UB = memory replay of ALL past GT images is only slightly better: WAT averages in supp. Table 1 are 26.47 vs 26.31 PSNR (0.83 vs 0.83 SSIM); Synthetic NeRF 33.87 vs 33.44.
Second tool, structural: old Gaussians are never deleted. Removed ones become inactive in the visibility pool, and their own parameters are (inferred) never re-optimised. Appearance is a function of t, so past states are recalled by querying the hash field at a past t.
No EWC/LwF-style regulariser. The only regulariser is L_reg on ψ(m), and its BCE(ψ,1) term is a 'keep' prior.
Replay schedule (ratio, number of views, which stages) is NOT STATED.
Observation (unexplained in the paper): in supp. Tables 5-6 the T0 column is exactly constant across all later updates in every scene (e.g. Community 25.43 from T0 to T9, Breville 29.93, Kitchen 28.94). Later columns decay slowly, e.g. Community T1 23.01 -> 22.98, T3 26.76 -> 26.22.
- Results: Datasets: WAT (World Across Time, from CLNeRF; 10 real scenes, 5-10 time steps, lighting and object changes); Synthetic NeRF (8 static scenes; the training images are split into 10 sequential subsets, and the appearance model and visibility pool are OFF there, so it is pure generative replay on 3DGS); supp. Tanks&Temples (Playground, Truck; 10 sequences).
WAT, Table 1 (Ours vs CLNeRF vs 4DGS, PSNR/SSIM): Breville 30.11/.927 vs 28.02/.826 vs 28.92/.908; Kitchen 28.02/.912 vs 28.40/.877 vs 27.03/.900 (the only scene where CLNeRF wins PSNR); Living room 26.10/.881 vs 24.58/.829; Community 23.88/.764 vs 22.88/.629; Spa 27.84/.891 vs 26.28/.811; Street 22.80/.703 vs 22.53/.612; Car 23.81/.742 vs 22.73/.541; Grill 25.31/.770 vs 24.48/.653; Mac 29.92/.934 vs 29.33/.906; Ninja 27.75/.921 vs 27.19/.878.
WAT averages: Ours 26.55 (my mean of Table 1, which equals Table 3 'Full'); CLNeRF 25.64 (my mean). Supp. Table 1 instead gives NT 16.89/.631, 4DGS 25.70/.816, Ours 26.31/.83, UB 26.47/.83. The 26.31 vs 26.55 gap is unexplained; the supp. probably averages differently (UNVERIFIED).
Synthetic NeRF averages: CLNeRF 32.16/.957, 4DGS 32.18/.959, Ours 33.44/.967, UB 33.87/.969 (NT 22.27/.812).
T&T: Ours 22.93/.744 and 22.44/.770 vs CLNeRF 22.37/.643 and 22.61/.695.
vs 3DGStream (supp. Table 2): Kitchen 28.02 vs 26.40, Breville 30.11 vs 24.90, Car 23.81 vs 20.05.
Ablation, Table 3 (WAT avg PSNR/SSIM): w/o removal factors 25.87/.834 (vanished objects persist); w/o SfM addition (densify only) 25.96/.829; w/o layout-invariant mask 26.18/.839; full 26.55/.844.
NOT ablated: replay on/off for the full model (only the Baseline row), the hash appearance model, importance pruning, the DBSCAN/bbox step, the τ value.
Sequential (Table 4, WAT avg PSNR): after T1 = 26.92 on T1; after T4: T1 26.84, T2 25.92, T3 26.61, T4 26.42.
Stage-iteration sweep (supp. Table 4, Breville): Stage 1 of 6k, 7k or 8k and Stage 2 of 7k, 8k or 9k give 30.08-30.19 dB, so the split is robust.
Memory: on average 870k Gaussians per WAT scene vs 1.5M for retraining at each time step (-42%).
Speed: 34 FPS on WAT vs CLNeRF 0.75 FPS. RTX 3090 24 GB. Training time NOT reported.
- Limits: Stated by the authors: fails on strong reflections (mirrors), where updates give wrong geometry or appearance.
Not stated or unverified: λ, λ1, λ2, λ3; learning rates; SAM instance matching and the IoU threshold; DBSCAN eps and min_samples; one bbox vs one per cluster; which SfM points become G_add and how they are registered; the replay mix ratio, the number of views, and whether renders are made once or on the fly; whether replay runs in every stage; whether old Gaussians' parameters are truly frozen (inferred); how the visibility pool hides G_add when rendering earlier times (not described); the meaning of G_e.
Typos or inconsistencies in the paper: L_D-SSIM is written as SSIM(C,Ĉ), not 1-SSIM; the visibility pool is referenced as 'Sec. 3.2.3' but lives in 3.3; 'generative play'; 'Purning'; the WAT average is 26.55 in the main paper vs 26.31 in the supp.
Structural assumptions: each new time step comes with a full REAL, multi-view-consistent capture with poses, and changes are local (objects added or removed, a car door opening) plus smooth global lighting. There is no mechanism for regions that the new time step does not observe; they simply keep the old state. Old-Gaussian appearance can change only through a smooth (xyz, t) hash field predicting ΔSH and Δscale, and opacity only downward through ψ.
No public code, so any use needs reimplementation.
- Transfer to VSE: KEY CLARIFICATION: GaussianUpdate's 'visibility-aware' means a per-Gaussian active/inactive flag over time. It is NOT camera coverage, so it does not answer 'which Gaussians do the edited images see'; GAVIS remains our tool for that. The paper's 'which Gaussians change' decision comes from (i) a SAM-IoU 2D mask between the new image and the old render, and (ii) a learned per-Gaussian opacity gate. Neither touches unobserved regions, so the paper does NOT address our far-view failure.

CARRIES OVER (ideas marked 'ours' are my proposals, not in the paper):
(1) Staged update matches the user's 'warm up, then continual rounds': Stage 1 appearance on regions with unchanged layout, Stage 2 geometry add and remove, Stage 3 joint refinement, each round about 30k iters. Caveat from memory 'No colour-only fits': a Stage-1 analogue must be a warm-up only, or geometry must be constrained rather than frozen.
(2) Old Gaussians change only through low-dimensional channels (ΔSH and Δscale from a shared field, plus an opacity gate with a keep prior), while new content goes into G_add. This maps onto our lockout. Ours: a SHARED, smooth appearance field (coarse hash levels only, or an MLP on xyz) fitted where edited images exist could carry the 'snowy' colour shift into uncovered regions instead of holding them at the original. Fine hash cells at unseen xyz stay untrained (Δ near 0), so only coarse levels would generalise (unverified).
(3) Opacity gate ψ(m) with BCE(ψ,1), removal only at cluster level (DBSCAN plus bbox), never per-Gaussian drift. A snowy-winter edit removes nothing, so ψ could be fixed at 1: original Gaussians cannot lose opacity. This attacks the 'bulldozer looks transparent' symptom directly (ours).
(4) Seeding of snow geometry from points of the edited images, then densifying ONLY the new Gaussians. Their ablation shows +0.59 dB over densify-only. For generated frames the poses are known, so we can triangulate with fixed poses or use our depth warp and MoGe, then densify G_add only.
(5) Importance pruning (max αT < 0.05) only on new Gaussians. Running it over all Gaussians with edited cameras only would delete exactly the far-view mass we lack.
(6) Replay across rounds: their result 'memory replay (UB) is only about 0.16-0.4 dB above generative replay' says storing the accepted arc targets (what vse_s3_seq.py already does: --s3_p_replay 0.4, --s3_replay_floor, key weight 2) is the upper bound. Re-rendering from the model is the cheaper alternative and may drift.

DOES NOT CARRY OVER:
(a) Their replay preserves OTHER time states, each queried at its own t, so replay targets never conflict with the new-time targets. In VSE the old state should be overwritten. Our '--warp_uncovered orig' (hold uncovered pixels at the original render) is replay of the state we want to replace, at the SAME 'time', so it fights the edit and keeps far views unedited. A faithful analogue would condition appearance on an edit code (t=0 original, t=1 edited) so that holding t=0 does not pin t=1. But that still leaves t=1 undetermined where no edited image looks.
(b) They assume a full real capture at every time step; VACE arcs are partial, generated and possibly mutually inconsistent, and the paper has no consistency handling.
(c) SAM-IoU layout masks between edited and original images might separate colour-only areas (high IoU) from snow-geometry areas (low IoU or new instances), but this is untested on stylised or generated images, and the threshold is unknown.
(d) Hash appearance targets lighting (smooth, global), not semantic texture like snow.
(e) No code, missing hyperparameters, no comparison to CL-Splats.

Net for VSE: borrow the gated opacity with keep prior, seeded and densify-only new Gaussians, the stage order and the stored-target replay. Rounds will still not edit regions no arc covers unless a shared appearance field propagates the edit, or arc ordering targets the unseen mass.
