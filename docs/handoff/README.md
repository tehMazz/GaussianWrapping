# Handoff notes

One file per track. Each records the goal, the decisions taken, the results with numbers, the open
problems, and the next steps. `GLOSSARY.md` at the repo root explains every short code used here
(B10, H3, G5, gwsi, probe arms, method names).

Start with `HANDOFF.md`, then `../../GWBEAGS.md` for setup, scripts and flags.

| File | Track | State |
|---|---|---|
| `HANDOFF.md` | Reconstruction + BEA-GS, the base every edit starts from | done, 44 scenes |
| `HANDOFF_BAKERH.md` | Running the pipeline on the BakerH VM (no SLURM) | ported, stages 0–6 |
| `HANDOFF_GSATOMS.md` | GS-Atoms arms and the per-flag diagnostics | closed |
| `HANDOFF_FINAL_BASE_EDITING.md` | What the final editable base model is, and its file layout | done |
| `HANDOFF_EDITING_START.md` | How the editing work was scoped and started | superseded |
| `HANDOFF_RECAP_AUDIT.md` | Audit of what had actually been run and what was claimed | done |
| `HANDOFF_VOXHAMMER.md` | Object completion (compl6, gen7) and object editing | winner clear |
| `HANDOFF_INPAINT.md` | G5, the first hole fill after removal | frozen into `gwsi` |
| `HANDOFF_SCENE_INPAINT.md` | Scene inpainting after removal, the video-diffusion pipeline | frozen as `gwsi`, 17/17 scored |
| `HANDOFF_VSE.md` | Global scene editing with a video model | best arm is GSI round 3b |
| `HANDOFF_INSERTION.md` | Inserting an object into another scene and harmonizing it | 4 pairs done |
| `HANDOFF_RELIGHT.md` | RL study: relight insertion scenes with a video model and refit the Gaussians (object to scene, and whole scene) | study done 2026-12-09; final object match = DOT3D + colour-only fit (section 9, `scripts/dot3d_match.sh`), ready for the BakerH VM |

Plans and design notes live next door in `../vse/`, `../scene_inpaint/` and `../insertion/`.
