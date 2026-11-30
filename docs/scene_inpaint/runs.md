# SI runs (scene inpainting after removal), night 2026-11-29/30

All under `output/editing/fv/<scene>/g5_inpaint/`. Codes: GLOSSARY.md section 10. Launcher `slurm/si_run.sh`,
scene settings `slurm/si_scenes.sh`, snapshots `$TMP/snap_si_*`.

| run | scene | what | outcome |
|---|---|---|---|
| r0_rerun | kitchen | unchanged G5 chain (vse_g5_probe), `slurm/si_chain.sh` | reproduces HANDOFF_INPAINT 7c: key ratio 1.06, K-obs 25.0 dB, outside-hole -1.64 dB (7c: -1.67), floaters 54 (55) |
| r1/clean | kitchen | U-vote clean (vote 0.6, 15 px, box pad 0.15) | 12,836 residue Gaussians (teeth, smear, unseen table under the bulldozer) relabelled |
| r1/k1 + fit_plane | kitchen | clean + key DSCF0887 + 41-frame arc + plane seeds | far side 131-133 deg CLEAN (smear gone); 85-106 deg pink placemat spills over the runner; -0.91 dB outside hole |
| r1/fit_moge | kitchen | arm B seeds (MoGe aligned on ring) | WORSE: ghost runner at 131 deg, dark streaks 52-85 deg; MoGe 3.5 % median off the plane, 31 % in front |
| r1/fit_mogep | kitchen | arm B2 seeds (MoGe shape, Poisson log-depth, border pinned) | same as plane (0.17 % median off the plane, 0 % in front; border-only fill 0.75 %); -0.78 dB |
| r1/k2 + fit_k12_plane | kitchen | + second key DSCF0795 (106 deg), joint fit | 106 deg fixed; intermediate views (DSCF0726/0761) show a translucent pink over the runner where the keys disagree |
| r1/k1w,k2w + fit_k12w_* | kitchen | both keys with K-obs from 16 photos within 140 deg; hold 0.05 / 0.15 | K-obs 29 -> 34 % of the hole; hold weight makes no visible difference; orbit: 2 keys clearly better than 1 (no pink tongue), one faint translucent patch left (layout under the bulldozer never photographed) |
| r3 | kitchen | clean vote 0.85 instead of 0.6 | worse: brown residue survives at 0-26 deg; 0.6 kept |
| r1 | usid_carton | 1 key plane / 3 keys (0, 68, 121 deg) wide K-obs | 3 keys clearly better (68-139 deg clean), -0.66 dB |
| r1 | spinnerf_7 | 1 key; arc vs real-camera trajectory + B2 | both fine (grass fill, slightly greener); -0.28 / -0.24 dB |
| r1, r2 | 3dovs_bench | vote dilation 15 vs 41 px | 41 removes the tart's foil-cup disk; now automatic for objects < 3 % of the image |
| r1 | llff_horns | plane / B2 synthetic arc / B2 real cameras | all foggy; synthetic arc leaves the captured views; NN camera chain zigzags |
| fits (all) | spinnerf_7, horns, bench | first fits crashed (CUDA illegal access) | 197 / 44 / 34 rows with opacity logit +inf; clamped to +-9 in si_inpaint fit |
| v1 | kitchen, carton, spinnerf_7, horns | `slurm/si_scene.sh` end to end (key plan, B2 depth) | spinnerf_7 benchmark: PSNR 21.21, best FID 11.95, LPIPS 0.260, m-PSNR 15.71; carton -0.87 dB; kitchen -2.0 dB (131 deg views); horns: VACE re-invents a skull-like ghost (most of each frame's hole marked "generate") |
| v2 | same 4 | + key reprojection on the Laplace-filled depth inside the hole, + ctransfer | spinnerf_7: saturated green blob, PSNR 18.08, m-PSNR 9.05; kitchen/carton/horns cancelled (kept share collapsed to 1-38 %) |
| v3 | same 4 | splat reprojection (key fill surface, z-buffer) | kept share 90 % (kitchen) / 48 % (horns), but VACE slivers dark: spinnerf_7 PSNR 20.31, m-PSNR 13.30 |
| v4 | v3 probes | + paste-back of kept pixels in the fit | spinnerf_7 PSNR 20.64, LPIPS 0.233, m-PSNR 14.45; horns still dark fragments |
| v5 | v1 probes | v1 reprojection + paste-back | spinnerf_7 PSNR 21.04, LPIPS 0.238, FID 12.07, m-PSNR 15.64; carton PSNR 19.83, LPIPS 0.336, FID 45.0, m-PSNR 17.83 (v1: 19.82 / 0.368 / 47.3); FROZEN |
| v3/fit_g0, v1/fit_g0p | horns | arc generated pixels weight 0 | v3 probe (splat): dark fragments remain; v1 probe: brown ghost gone, grey haze left -> forward-facing rule |
| final | 15 scenes | frozen v5 + ctransfer (`slurm/si_launch15.sh`, REUSE kept the Qwen keys of a first splat-based launch); forward-facing scenes refit with `--arc_g_weight 0` | 13 clean or nearly clean by eye, horns open, kitchen 106 deg tongue; benchmark in HANDOFF_SCENE_INPAINT FINAL STATE |
| final/fit_k4 | kitchen | + 4th key at DSCF0795 (106 deg), joint fit of 4 keys | clean at all 8 views (106 deg strip gone); outside-hole -1.32 dB (3 keys -1.89) |
| fps | kitchen, carton, cookie, then all 360 scenes + bonsai, bench | FPS key plan (farthest-point over camera directions) | kitchen clean in every view (-0.58 dB vs -1.89); 360-USID 7/7 PSNR 20.05 vs 20.04, FID 58.2 vs 60.3; plant better, bonsai dark streaks in one view; ADOPTED (default) |
| final (+8) | spinnerf_1/3/4/9/10/12, usid_newcone/skateboard | remaining benchmark scenes, frozen method | all 17 benchmark scenes scored: SPIn-NeRF 10/10 PSNR 20.08 / LPIPS 0.269 / FID 38.5; 360-USID 7/7 PSNR 20.05 / LPIPS 0.275 / FID 58.2 / KID 11.3 |
| fit_it3k | spinnerf_7, spinnerf_12, carton | 3000 fit iterations instead of 1500 | no change (+-0.05 dB, LPIPS +-0.001): the fit has converged at 1500 |
| INP2D bake1 | kitchen, carton, spinnerf_7 (k1) | native 2D inpainters on one key, modes photo / keep / foot (`slurm/si_inp2d_bake.sh`, grids `<K>/inp2d/grid.jpg`) | qwencn (InstantX Qwen-Image ControlNet-Inpainting) best: no seams, continues placemat/runner and paving strips; keep mode shows speckles from the ragged g_mask edge; osor_sdxl blurry, ghost runner, checker texture; osor_flux failed (protobuf missing), rerun 65610176; carton's cast shadow stays (outside every mask) |
| SI-DG smoke (`dg_smoke`) | kitchen | `slurm/si_dg.sh` seed + patch + fit, 4 FPS keys, fills = old Qwen composites (comp_qg5a2) | first GPU run OK in 123 s (fit 72 s, no VACE); patch masks cover the smear in all 244 views; smear gone in all 8 eval views; outside-hole -0.08 dB (FPS v5: -0.58); fit matches its fills to 1.8-3.5 /255, so the remaining lighter patch tint (64, 97, 102 deg) and pink over the wood gap at 102 deg come from the fills; 1-2 stray patch squares above the object |
