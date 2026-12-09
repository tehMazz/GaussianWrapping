# Relighting models for the RL study (survey of 2026-12-08)

What exists online for relighting a rendered 3D scene with a diffusion model, and what each one would cost to run
on Leonardo. Every "released" entry was checked on the Hugging Face file listing and the GitHub tree on 2026-12-08
(no weights were downloaded for the survey). Codes (RL-A, RL-B, ...) are in `GLOSSARY.md` section 16. The study
itself is in `docs/handoff/HANDOFF_RELIGHT.md`.

- **RL-A** = match the inserted object to the scene's light.
- **RL-B** = change the lighting of the whole scene.

## 1. Ranked shortlist

| Rank | Model | Goal | Input it needs | Download | Licence | When |
|---|---|---|---|---|---|---|
| 1 | Qwen-Image-Edit-2511 key + Wan2.1-VACE 1.3B | A, B | relit key frame + depth video | 0 (on disk) | Apache-2.0 | wave 1 |
| 2 | DOT3D | A | composite frame + object mask, per frame | 23.8 GB | Inria, research only | wave 2 |
| 3 | Wan2.1-VACE 14B | A | same as rank 1 | 0 (on disk) | Apache-2.0 | wave 2 (normal queue) |
| 4 | TC-Light | B | video + text prompt | 5.6 GB, new venv | code Apache-2.0, weights CC-BY-NC | wave 2 |
| 5 | DiffusionRenderer (Cosmos 7B) | A, B | video, then an HDR environment map | 59.8 GB, new venv | NVIDIA Open Model | wave 3, first choice |
| 6 | GR3EN | B, indoor | painted light masks + one exterior-light number | 33.8 GB, gated | Apache-2.0 | wave 3, kitchen only |
| 7 | LTX-2.3 relight LoRA | B, outdoor | video with a sun-direction ball in the corner | 72 GB, gated | LTX-2 Community | wave 3, plaza only |
| 8 | Relit-LiVE | B | albedo / roughness / metallic videos + env map | 20.6 GB + rank 5 | Apache-2.0 | only after rank 5 |
| 9 | Over++ | A, shadows only | composite video + three-level mask | 32 GB | Apache-2.0 | fallback if nothing draws shadows |

## 2. Notes per model

### Qwen key + VACE (ranks 1 and 3)
- Route: Qwen-Image-Edit-2511 relights frame 0; VACE keeps frame 0 and generates the other 80 frames with the
  depth video as control. Both are already used by the VF arm and by VSE.
- 1.3B: 81 frames at 832x480 in a few minutes, fits the 30-minute debug queue.
- 14B: 713 s per 81 frames at 768x512, 42.5 GB, needs `--offload` and a normal-queue job.
- Known weakness: with depth control only, VACE re-invents textures
  (`output/editing/vace/mip360_kitchen/window_14B/grid.jpg`). Hence the null clip and the SDEdit start.

### DOT3D (rank 2)
- "Lighting-Consistent Object Transfer Across Radiance Fields", Inria (Violante, Kopanas, Franke, Philip,
  Drettakis), arXiv 2606.22481. GitHub `graphdeco-inria/dot3d`, weights `nviolante/dot3d` (not gated).
- A FLUX.1-schnell fine-tune, 4 steps, one image at a time (no temporal model). Input: the composite render and an
  RGB object mask (object = white). Output: the full frame, so paste back only the edit region.
- Use `image-mask/` only (23.78 GB). It also needs FLUX.1-schnell's VAE, T5 and CLIP (9.9 GB, gated repo). The
  same three parts are on disk inside FLUX.1-Fill-dev
  (`/leonardo_work/IscrC_EditGS/hf_cache_si/models--black-forest-labs--FLUX.1-Fill-dev/`); compare sha256 before
  reusing them. The schnell scheduler config has shift 1.0 and no dynamic shifting.
- Traps: the upstream wrapper loads fp32 (about 67 GB, does not fit an A100 64 GB), so load bf16. It imports
  `einops`, which the qwenedit env lacks (replace by `permute`). The default seed is -1 (random): fix it.
- Its own 3D refit trains colours only with frozen geometry. That breaks the house rule, so only the 2D
  harmoniser is used and the refit is ours.

### TC-Light (rank 4)
- GitHub `Linketic/TC-Light`, weights `TeslaYang123/TC-Light` (3.5 GB) + `stablediffusionapi/realistic-vision-v51`.
- IC-Light on SD 1.5 per frame, then a flow-based optimisation for temporal consistency. Up to 300 frames.
- The authors say it cannot do night or hard shadows. Needs a new uv venv; install `torch_scatter` from the
  prebuilt wheel and leave xformers off.

### DiffusionRenderer, Cosmos version (rank 5)
- GitHub `nv-tlabs/cosmos-transfer1-diffusion-renderer`; weights `nvidia/Diffusion_Renderer_Inverse_Cosmos_7B`,
  `nvidia/Diffusion_Renderer_Forward_Cosmos_7B`, `nvidia/Cosmos-Tokenize1-CV8x8x8-720p` (59.8 GB, not gated).
- Two passes: video to G-buffers (albedo, normals, depth, roughness, metallic), then G-buffers + HDR environment
  map to a relit video. The only candidate with an explicit, controllable light for both goals.
- Works properly only at 1280x704 and 57 frames. Needs a transformer-engine 1.12 build and transformers 4.50.3.
  The env-map pose handling assumes a fixed camera (`fixed_pose`): it must be patched for an orbit.
- Env maps on disk: Blender's `studiolights/world/*.exr` (sunset, night, sunrise, interior, ...), 1024x512.

### GR3EN (rank 6)
- GitHub `xyxingx/gr3en`, weights `xyxingx/GR3EN` (gated: accept the conditions once). Wan2.2-5B based.
- Switches or recolours lights that are painted into a mask, plus one number for exterior light (no direction).
  Trained on synthetic indoor rooms only, so the kitchen is in scope and the plaza is not.

### LTX-2.3 relight LoRA (rank 7)
- Weights `Lightricks/LTX-2.3-22b-IC-LoRA-Relight` (0.33 GB) on top of `Lightricks/LTX-2.3` (46 GB) and Gemma-3-12b.
- The light direction is given by a shaded ball drawn in the top-right corner of every frame (that corner must be
  left out of the fit). Trained on exteriors only. 1280x704, 121 frames.
- Risk: the current code pins CUDA 13.2 wheels, which may need a newer GPU driver than the compute nodes have.

### Relit-LiVE (rank 8)
- GitHub `zhuxing0/Relit-LiVE`, weights `weiqingXiao/Relit-LiVE`, arXiv 2605.06658. Wan2.1-1.3B based, 57 frames.
- Driven by G-buffers and an env map. Our renders give depth and normals, but albedo, roughness and metallic
  would have to come from DiffusionRenderer's first pass. So it only makes sense after rank 5 is installed.

### Over++ (rank 9)
- Weights `luchaoqi/overplusplus` (11.1 GB) on CogVideoX-Fun 5B, arXiv 2512.19661. Adds shadows and reflections
  inside a mask on an 85-frame clip at 384x672. It does not relight the object itself.
- The mask polarity in the README and in the loader look opposite: test on a shipped example first.

## 3. Rejected

| Model | Reason |
|---|---|
| NVIDIA Harmonizer (arXiv 2602.24096) | Released, but its open issue #5 (confirmed by the maintainer) says the checkpoint gives weak shadows and weak object harmonisation; Docker-only install; no mask input |
| UniLumos, RelightVid, Lumen | Trained and shown on people; they regenerate the background |
| Qwen-Image-Edit-2509 relight LoRAs (dx8152) | Trained on 2509, untested on the installed 2511; the qwenedit env has no `peft` |
| IC-Light v2, LightLab, GS-Light, InsertAnywhere, LightBridge | No weights released |
| OpenVideoRelight | Licence excludes the EU |
| DiffusionRenderer, SVD version | Works (22 GB) but only 512x512 and 24 frames; kept as a fallback for rank 5 |
