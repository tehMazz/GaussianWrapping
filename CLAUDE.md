# BEA-GS on Gaussian Wrapping

Read `docs/handoff/HANDOFF.md` first (goal, decisions, results, open problems, next steps), then `GWBEAGS.md` (setup, scripts, flags).

- `GLOSSARY.md` explains every short code (B10, H3, probe arms, method names) in plain words for the user. When you
  introduce a new code, add it there in the same turn. When you mention a code to the user, it must be in the glossary.

- Python code lives in `gaussian_wrapping/`; run scripts from the repo root as `python gaussian_wrapping/<script>.py`.
- Leonardo: the login node has no GPU. GPU work goes through `slurm/*.sh` (account `IscrC_ESGS`); smoke tests on the
  debug QoS (`slurm/gw_smoke.sh`). Env and modules: `slurm/common.sh`.
- GPU budget: one scene per dataset, smoke first, ask before launching full runs.
- Outputs are grouped: `output/<group>/<method>/<scene>/<mode>` (groups recon, editing, completion, figures, smoke_tests;
  see `output/README.md`), never nested inside a model dir. In slurm scripts `METHOD` includes the group (`recon/gw_beags`).
- Show results as renders (`beags_render_labels.py`: >= 5 views, label 0 and label 1 alone), not only PLYs.
- Images are always loaded on the CPU (`--data_device cpu`, now the `ModelParams` default); never `cuda`.
- BakerH VM run: `docs/handoff/HANDOFF_BAKERH.md`. Object editing with VoxHammer: `docs/handoff/HANDOFF_VOXHAMMER.md`. Global scene editing with a video model (VSE): `docs/handoff/HANDOFF_VSE.md`. Inpainting after object removal (G5): `docs/handoff/HANDOFF_INPAINT.md`. Relighting insertion scenes with a video model (RL) and the DOT3D object match: `docs/handoff/HANDOFF_RELIGHT.md`. BakerH VM scripts follow ArtiFixer's `scripts/bakerh/run_all.sh` REPORT.txt pattern.
- Commit or push only when asked.
