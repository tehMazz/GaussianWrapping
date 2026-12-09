# output/ layout

Grouped on 2026-11-27 (`scripts/maint/reorg_output.py`; move log and pre-reorg code backup in `_reorg/`).
Inside a group the old rule still holds: `<group>/<method>/<scene>/<mode>`, never nested inside a model dir.
In `slurm/*.sh`, `METHOD` carries the group (`METHOD=recon/gw_beags_v2`); `${METHOD}_smoke` etc. land in the same group.

```
recon/                     base reconstructions (GW / BEA-GS training, meshes, priors)
  gw_beags_final/          current base, 44 scenes (the one editing starts from)
  gw_beags_v2/  gw_beags/  gw_beags_meshocc/  gw_today/ (+_smoke)  gwmesh/  pgsr/ (+_smoke)
  mono_prior/  artifixer/  by_dataset/ (symlink view by dataset)
  ablations/               v2 ablations (b6 b7 b9 fb gsa mono_n noreset stock), gw_mono_n(d), depthfix, diag_atoms, ftprobe
editing/
  vse/mip360_kitchen/      global scene editing with a video model (docs/handoff/HANDOFF_VSE.md)
    s1/ s1b/ s2/           early stages; s2/depth_warp = the S2 key run
    s3/x1/                 first S3 runs + X1 veto arms (render = first S3 run, render_x0eval, ...)
    s3/b1/ r2/ r3/ r4/     fit-quality rounds (batch 1, rung 2 warp targets, uncovered anchoring, keep/vis gate)
    s3/videos/             10-camera replay videos, video_<arm>/fit_full_10views.mp4
  vace/                    VACE video-model outputs (smoke = the kitchen key path)
  voxhammer/  omni3dedit/  editsplat/  final_edit_pick/
completion/                hidden-side completion arms: complete (prep), complete_{gs,invert,lsrm,mesh,union,voxhammer}, complete_compare
relighting/
  insertion/<target>/<asset>/   RL study: relit clips and refits of the insertion pairs (docs/handoff/HANDOFF_RELIGHT.md)
figures/                   compare/ (+compare_smoke), recap_page/
smoke_tests/               gw (was smoke), gw_gsa (was smoke_gsa), gw_v2 (was smoke_v2)
```
