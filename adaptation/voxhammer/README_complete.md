# Object completion with VoxHammer: the "TRELLIS + 3D (VoxHammer)" arm

Code: `adaptation/complete_object.py` (VoxHammer env, upstream untouched), job: `slurm/gw_complete_vh.sh`,
tests: `adaptation/tests/test_complete_object.py`. Outputs flat in `output/complete_voxhammer/<scene>/k<k>/`.

## Idea

VoxHammer encodes OUR label-k Gaussians (150 renders -> DINOv2 -> TRELLIS latents), inverts both flow stages and
re-samples them, copying the cached latents / K / V back only for the PRESERVED source voxels (source minus the delete
set). Everything else is free: every 4^3 sparse-structure cell without a preserved voxel (kitchen: 3,647 of 4,096,
i.e. all empty space, not only the mask) and the structured latent of every non-preserved voxel. So the mask does not
fence VoxHammer in: it only decides which source voxels lose their latents. What fences the result in is the splice.
For completion:

- **3D mask** = the never-observed voxels of `completion_prepare.py`'s 128^3 grid: `unknown & ~dilate(known, seam_vox)`
  (unknown = not known, free, other or outside). Raw unknown is mostly a thin shell between observed Gaussian centres
  plus the interior, so the seam (default 1 voxel, same as `completion_gs.py --seam_vox`) is removed.
- **Condition** = one of our real prep views, UNEDITED (`--view 00`, `--cond gw`): `2d_render = 2d_edit`, `2d_mask`
  empty. VoxHammer's 2D K/V mixing is then a no-op. The crop uses our own alpha instead of rembg (`--alpha own`).
- **Splice** = our label-k Gaussians that are observed or grey (`seen.pt`, closure Gaussians dropped) + VoxHammer
  Gaussians whose centre is in a never-observed voxel (world -> our object cube lookup), not more than one TRELLIS
  voxel below the table, and not decoded from a preserved voxel (TRELLIS' copy of our own surface can spill up to
  0.75 voxel into never-observed space; `run` saves `edit/slat_coords.npy`, the decoder is voxel-major, 32 Gaussians
  per voxel, and the splice checks that order before using it). Free / other voxels are never part of it.

## Frames

Two similarities of the same world C (GW / COLMAP):
- our object cube (`completion/frame.py`, `prep/object.json`): `x_C = c + s R p`, `p` in [-0.5, 0.5]^3;
- VoxHammer N (`scene_object.py`, `<rt>/transform.json`): `p_N = s R x_C + o`, TRELLIS 64^3 grid, Z up.

Every set is pulled from the TRELLIS grid: TRELLIS point -> C -> object cube -> lookup in our 128^3 grid (`n_to_obj`).

## The mask VoxHammer gets

- `mask`: TRELLIS voxels whose centre is never observed (+ `--dilate` TRELLIS voxels, free / other / outside excluded),
  minus voxels more than one TRELLIS voxel below the table plane (`transform.json` `table_z_N`; `--no_table_clip`).
- `mask` stops with exit 3 and the reason in `mask_info.json` when the set is empty (pysdf would segfault on the empty
  GLB) or when no source voxel would be preserved; it warns above 90 % of the source deleted.
- `delete` (what VoxHammer may regenerate): `mask` (`--delete_rule centre`, default; `any` also takes every voxel with
  any of its 27 samples never observed), plus with `--cells closure` (default) every voxel of a 4^3 cell that
  holds a mask voxel. VoxHammer's sparse-structure stage freezes a whole 4^3 latent cell when one of its voxels is
  preserved (`edit_pipeline.ply_to_ss_mask`, `.all` over the cell). Without the closure most mask voxels next to the
  observed surface would get no new geometry (kitchen: 2,078 of 2,755).
- `mask/mask.glb`: small cubes on the volume rule's sample lattice (27 samples per voxel at centre + {-1/128, 0,
  1/128}^3, selected at >= 3 inside). The centre sample is unique to a voxel, the other 26 are shared with neighbours,
  so `lattice_cover` picks points such that every delete voxel has >= 3 and every other voxel <= 2. pysdf on the
  written GLB selects exactly `delete` (checked in `mask`, and against upstream's own function in the tests).
- `run --mask_from glb` (default) lets upstream mask `mask.glb` (Blender import + pysdf loop) and compares it with
  `mask/voxels_delete.ply` (`mask/mask_check_run.json`); on a mismatch ours is used. `--mask_from ours` skips
  upstream's masking (~48 s). `check` runs the same upstream masking on the login node (CPU) and exits 4 on a mismatch.
- `run` calls `adaptation/run_edit.py` unchanged; the hooks (masking; `--alpha own`: the condition crop uses our
  silhouette instead of rembg on a white flattening; `decode_slat` saves the voxel coords) are set on the upstream
  modules before `run_edit.main()`. It first refuses (exit 2) a mask built from another rt: `mask_info.json` stores
  the rt realpath and the sha1 of `voxels.ply`, `mask/transform_used.json` the transform.

## Steps (`slurm/gw_complete_vh.sh`, STEPS)

| step | env | what |
|---|---|---|
| gs1 | VH, CPU | label k without closure Gaussians -> `gs1/label_k_noclosure.ply` (what the 150 views show) |
| prep | VH, GPU | `scene_object.py prep` from MODEL's `mesh/label_k.ply` + gs1 -> `rt/` (transform, 150 views, voxels) |
| mask | VH, CPU | `mask/{mask.glb, voxels_delete.ply, mask_voxels_N.ply, mask_info.json, mask_preview.jpg}` |
| cond | VH, CPU | `images/{2d_render, 2d_edit, 2d_mask, cond_518}.png`, `cond.json` |
| voxhammer | VH, GPU | own `render/` (PNGs symlinked from rt), `run_edit.py` with our mask and condition -> `edit/` |
| splice | VH, CPU | `splice/{gen_gs_vh.npz, gen_gs_all.npz, object_vh.ply, splice_info.json, splice_preview.jpg}`, `merge_in/gen_gs.npz` |
| compare | GW, GPU | `completion_compare.py --vh_gen <out>` -> `compare/`, `completion_figures.py` -> `compare/by_input/` |
| merge | GW, GPU | `completion_gs.py --gen merge_in` -> `model/`, `beags_render_labels.py` -> `renders_labels/` |

- `splice/gen_gs_vh.npz`: only the added part, world frame, the `gen_gs.npz` keys (xyz, scale, rotation wxyz,
  opacity, f_dc; activated). `splice/gen_gs_all.npz`: all decoded Gaussians. `merge_in/gen_gs.npz`: all decoded minus
  the ones from preserved voxels and below the table; `completion_gs.py` applies the same never-observed rule itself,
  then the seam colour match and the refit (same merge as the TRELLIS + 3D arm).
- One seam for mask, splice and merge: set `SEAM=2`, not `MASK_ARGS="--seam_vox 2"`; splice (exit 2) and the job's
  merge step refuse a seam that differs from the mask's.
- `completion_compare.py --vh_gen` takes an npz, an out dir (its `splice/gen_gs_all.npz`, else `merge_in/gen_gs.npz`)
  or `auto`; the column is titled "TRELLIS + 3D (VoxHammer)", its input cell is the view in `images/cond.json`, and
  `compare/vh_source.json` tells `completion_figures.py` which input-type figure gets the row.

## Kitchen (label 1, `gw_beags_meshocc`, 2026-11-25)

The old round trip `output/voxhammer/kitchen/roundtrip` was made from `gw_beags` (189k label-1 Gaussians), not the
meshocc model of the prep (69k), so the arm makes its own `rt/` from the meshocc model.

`mask` (CPU, 17 s; `mask/mask_info.json`, with the table clip): 13,374 source voxels; 2,745 mask voxels (10 more
than one voxel below the table dropped), 775 of them hold a source voxel (5.8 % of the source); delete set with cell
closure 11,392 voxels, 4,599 of them source (34.4 %, 167 cells); 8,775 source voxels preserved, 128 of them close
enough to spill Gaussians into never-observed voxels (the splice drops those). Without closure 2,068 mask voxels would
sit in frozen cells. `--seam_vox 2` (SEAM=2): 1,106 mask voxels, 1,597 source deleted (11.9 %). Raw unknown
(`--seam_vox 0`): 18,977 mask voxels, 13,358 of 13,374 source voxels deleted. 113 of our 40,733 raw unknown voxels
fall outside TRELLIS' cube (none after the seam). The mask is the underside and the lower interior
(`mask/mask_preview.jpg`).

Checked on the login node:
- `check`: upstream's own masking of `mask.glb` (Blender glTF import, pysdf loop over the 262,144 preset voxels,
  187 s) gives the same 11,392 voxels as ours (`mask/mask_check_upstream.json`).
- `cond`: view 00 = DSCF0887, 779 x 520, GW composite; `images/cond_518.png` is what TRELLIS will see.
- `splice` on a stand-in edit (the old identity run's Gaussians mapped into this `rt/` frame): 67,416 of ours kept
  (54,501 observed + 12,915 grey, 1,567 closure dropped), 45,402 of 476,960 TRELLIS Gaussians added, all under the
  object / inside it (`splice_preview.jpg` in a scratch dir, not kept).
- 10 CPU tests: `python adaptation/tests/test_complete_object.py` (~2 min, one thread).

Run (debug QoS, ~20-25 min, from the repo root):
`sbatch slurm/gw_complete_vh.sh` (all steps), or e.g. `sbatch --export=ALL,STEPS=splice+compare slurm/gw_complete_vh.sh`.
Not run on GPU yet.

## Open points

- The condition view shows the seen side only, and it is the same image for inversion and re-sampling. The sparse
  structure starts from the inverted noise of `voxels.ply` (the meshocc mesh, which already guesses the underside), so
  the freed cells will likely rebuild that shape: expect TRELLIS appearance on GW's guessed geometry rather than new
  geometry. Real generation would need fresh noise in the mask cells (not implemented; a design decision).
- With closure, about a third of the source voxels lose their latents (whole cells); the splice keeps our Gaussians
  there, so it costs context, not output. `--cells exact` or `--seam_vox 2` regenerate less.
- `mesh/label_1.ply` (meshocc) may already cap the underside: those voxels are GW's guess and only go if in the mask.

## Inversion completion (arm "2b-invert")

Code: `adaptation/invert_complete.py` (CLI, VoxHammer env) + `adaptation/invert_core.py` (pure helpers), job:
`slurm/gw_complete_invert.sh`, tests (one file at a time): `adaptation/tests/test_invert_complete.py` (fast units),
`test_invert_complete_toy.py` (src -> cond -> run -> splice with a fake TRELLIS), `test_invert_complete_data.py` (real
preps on disk), `test_invert_complete_trellis.py` (real TRELLIS sampler and multi-image injection, slow).
Outputs flat in `output/complete_invert/<name>/k<k>/`.

Idea: no editing, no mask. Our incomplete object (the observed voxels only) goes through TRELLIS part of the way and
comes out complete:
- **source** = the prep `known` grid (128^3) mapped onto TRELLIS 64^3 in the N frame of the existing `rt/` (27
  sub-samples strictly inside each TRELLIS voxel pulled + known centres pushed, table clip; `--src_rule interior`, the
  default: the old `overlap` sampled the shared faces and made every shell one voxel thicker, carton 16,366 -> 10,598
  voxels against 13,199 in rt). An rt built with `MESH=known_mesh` (spinnerf_7_v2 k1) passes the provenance check
  through its `gs1/gs1_info.json`. GW's closed mesh (`rt/render/voxels.ply`) is not used:
  it already guesses the hidden side. `--src known_mesh` voxelises the marching-cubes mesh of `known` instead.
- **encode once**: DINOv2 features of the 150 `rt` renders (gs1, closure dropped) on the source voxels ->
  structured latent (normalised); `ss_enc(source)` -> sparse-structure latent.
- **SDEdit** to strength t0 (snapped up to TRELLIS's 25-step grid: 0.5 -> 0.538, 0.7 -> 0.702, 0.9 -> 0.905, 1 = plain
  TRELLIS): `x_t0 = (1 - t0) x0 + (s_min + (1 - s_min) t0) eps`, then the stock TRELLIS sampler from that step on, with
  the 8 prep views as a multi-image condition (`inject_sampler_multi_image`, multidiffusion; CFG 5 on t in [0.5, 1]).
  Not VoxHammer's ODE inversion: an exact inversion reproduces its input, holes included (`--ss_noise ode` keeps it as
  an ablation).
- **stage 1** gives a new occupancy (free to grow; floaters not touching the source dropped, table clip). Plain SDEdit
  keeps the coarse layout, so on a forward capture the cells behind the front relief tend to stay empty: the
  `--strength_map` start (cells without a source voxel from t = 1) runs in the same job as variant `sm` (`t050_sm`,
  `t070_sm`);
  **stage 2** (structured latent of that occupancy), default `--slat_start strength_map`: every voxel starts from pure
  noise at t = 1 and, while t >= t0 (`--slat_t0`), the source voxels are reset to `noise_to(their latent, eps, t)`; the
  new voxels get full strength with our observed side as context. The old start (`--slat_start sdedit`: new voxels
  from `--new_init`, 0 = the latent mean, at t0) fed the model a low-energy input and decoded grey, faint back sides;
  `sample_info.json` now logs `opa_new_mean / opa_new_frac_ge_min` vs `opa_src_*` to show that. The noise is indexed
  by voxel coordinate, so a t0 sweep is controlled.
- **splice** (as the VoxHammer arm): drop Gaussians decoded from a source voxel (parent filter) or below the table ->
  `t<T>/merge_in/gen_gs.npz`; **merge** with `completion_gs.py --select unknown` (never-observed voxels) and
  `--select notknown` (not next to known, not in other: forward captures, whose `unknown` grid is wrong). Our rows
  stay bit-exact (asserted in completion_gs.py).

Steps (`STEPS`, default `src+cond+run+splice+merge+render`):

| step | env | what |
|---|---|---|
| src | VH, CPU | provenance check of rt vs prep (exit 2), `src/{voxels_src_N.ply, src_info.json, src_preview.jpg}`, `render/` (150 PNG links, our `voxels.ply`) |
| cond | VH, CPU | `cond/{cond_<view>.png, cond.json, cond_sheet.jpg}` (518 px TRELLIS crops with our alpha; `--cond_src rt_near` = nearest rt renders) |
| run | VH, GPU | `render/features.npz`, `enc/{enc.pt, enc_info.json}`, per tag `t<T>/{occ_N.ply, occ_raw_N.ply, slat_coords.npy, gen_gs_N.ply, sample_info.json}`, `run_info.json` |
| splice | VH, CPU | per tag `{gen_gs_all.npz, merge_in/gen_gs.npz, object_inv.ply, splice_info.json, splice_preview.jpg}`, `sweep.json`, `sweep_preview.jpg` |
| merge | GW, GPU | `t<T>/model_unknown`, `t<T>/model_notknown` |
| render | GW, GPU | `t<T>/renders_unknown`, `t<T>/renders_notknown` (beags_render_labels.py, 8 views) |

`sample_info.json` per tag: `t0_eff`, `ss_start` (sdedit | strength_map | ode), steps and CFG steps per stage, `occ`,
`src_recall` (+ `_tol`, 1-voxel tolerance), `new`, `new_in_allowed / free / other / outside / known`, `enclosed` (voxels
the outside cannot reach through the shell: the closedness, no GW guess; `enclosed_src` for the source alone),
`rt_guess_recall` / `rt_guess_recall_tol` (how much of GW's guessed hidden side TRELLIS also fills: a proxy only),
`yaw_tol` / `best_yaw_deg_diag` (tolerant recall / precision against the source turned by 0/90/180/270: only a
diagnostic at t0 = 1, since for t0 < 1 the occupancy is anchored to the source), `slat_start`, `slat_from_src /
slat_new`, `opa_src_* / opa_new_*`, `gaussians`, `peak_gb`, `voxels_sha1` (the source it was sampled from) and
`run_params`. A wrong front is handled by `RUN_ARGS="--yaw auto"` (stage 1 alone at t0 0.9 for each yaw, keep the yaw
that keeps most of the source; scores in `run_info.json` `yaw_auto`) or `--yaw <deg>`. `enc_info.json` has the SS
latent stats (`ss_x0_std`, inside / outside the source cells) next to the round trip.

Variants: one job runs `VARIANTS` side by side (default `base sm`): base = `t<T>` with `RUN_ARGS` / `T0S`, any other
name V = `t<T>_V` with `RUN_ARGS + RUN_ARGS_V` and `T0S_V` (`sm`: `--strength_map`, 0.5 0.7). `run` writes
`run_info[_V].json` and clears the old splice / merge / render outputs of every tag it rewrites; `splice` gets the
job's tags (by default it skips tags sampled from an older source); an empty (tag, rule) is skipped and a failed
merge / render does not stop the others (the job exits 1 at the end). `MODEL` defaults to the prep's model.

Run (normal QoS; smoke on the debug QoS by adding `--qos=boost_qos_dbg --time=00:30:00`):
`sbatch --export=ALL,SCENE=3dovs_blue_sofa,K=2,T0S=0.7,T0S_sm=0.7 slurm/gw_complete_invert.sh` (`t070` + `t070_sm`),
or without `T0S` for the sweep 0.5 / 0.7 / 0.9 / 1.0 plus `_sm` 0.5 / 0.7. Not run on GPU yet.

Knobs for the known risks: small t0 keeps the holes -> `--strength_map` (variant `sm`, on by default); washed-out new
voxels -> the default `--slat_start strength_map` (check `opa_new_*`); thin or broken shell -> `--src_close 1` or
`--src known_mesh`; source shell still too thick -> `--src_rule push`; seam crack from the parent filter ->
`SPLICE_ARGS="--parent_filter none"`; a film redrawn just in front of the seen surface kept by `--select notknown` ->
`SPLICE_ARGS="--parent_filter src_band"` (check `splice_info` `trellis_by_region.free` against `take_notknown -
take_unknown`); 360 objects without a clear front (8 averaged views can blur the shape; t100 is not a completion
candidate there) -> a variant with `--cond_views 1` or `--mv_mode stochastic`; `--cond gw` shows GW's render of k where
another object hides it (covered_desk k4 views 00/03/07) -> also run `COND=photo_vis` there, with its own
`OUT=output/complete_invert_photovis/3dovs_covered_desk/k4` (cond/ and the tags would otherwise be overwritten). The TRELLIS cube is
fitted to GW's closed mesh (rt), so the object cannot grow past that box along its longest axis.
