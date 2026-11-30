## Recommendation: which model to use for the "fill only unseen regions" step

1. **Keep VACE (already installed) as the first choice. Switch it from whole-frame masks to per-pixel masks.** The diffusers VACE pipeline already takes a per-pixel mask:
   - It splits the video into kept pixels, `inactive = video * (1 - mask)`, and pixels to generate, `reactive = video * mask` (pipeline_wan_vace.py:558-565).
   - It folds each 8x8 pixel block of the mask into channels (`permute(2, 4, 0, 1, 3)`, :622), so spatial holes keep pixel precision.
   - Our `run_window` gives each frame only an all-black or all-white mask (gaussian_wrapping/vace_edit.py:142-149).
   - The freeze loop needs no new model, only new inputs:
     - frame = render of the frozen, already-fitted Gaussians where they cover the pixel (opacity/alpha above a threshold, plus a depth check against GW depth), and GW disparity inside the holes;
     - mask = hole mask;
     - `reference_images` = the edited keyframe.
   - VACE was trained on arbitrary masks with mask augmentation for inpainting/outpainting (VACE paper). Edited (snowy) kept pixels are not out of distribution, because VACE reads kept content as-is.
   - Apache-2.0, so usable in the EU.
2. **Why this should stop the drift we saw:** today each window re-encodes the previous window's VACE output (32.0 -> 26.6 -> 23.7 dB). In the freeze loop the kept pixels come from the fitted 3D model, which does not change. Errors therefore cannot pile up through the chain; at most each window adds one fit's worth of blur.
   - TRACE (2604.01207) does exactly this with Wan2.1, with two additions worth copying:
     - It composites the kept pixels back after decoding: `I_out = M_edit*I_gen + M_keep*I_src`.
     - It fits the 3D model with mask-gated gradients, so the fit only updates pixels inside the edit mask.
3. **Practical cautions (my reading of the code, not tested):**
   - Diffusers shrinks the mask in time by `nearest-exact` sampling to (F+3)/4 latent frames (:615, :624). Take the union of the hole mask over each group of 4 frames and dilate it by about 8-16 px, or holes between sampled frames will be treated as kept.
   - VACE does not guarantee that kept pixels come back unchanged (the paper says "seamlessly blending", with no pixel-exact claim). Always composite the kept pixels back after decoding.
   - A RePaint-style re-injection of the kept latents at each `scheduler.step` (:1002) is possible but untested with flow matching.
4. **Second choice, if VACE cannot keep the edit coherent across the seams: EX-4D.** It is a model trained on reprojection holes:
   - Wan2.1-I2V-14B-480P plus a LoRA trained on renders with occlusion holes; its inputs are exactly `--color_video` + `--mask_video`.
   - Apache-2.0, needs 48 GB of GPU memory (fits one A100 64 GB).
   - Its first-frame I2V input can be the edited keyframe.
   - Unverified: the frame count, and how it behaves on stylized input.
5. **Third choice: GEN3C-Cosmos-7B.** It is the only model here that takes several rendered "buffers" at once (merged by max-pooling), so frozen-model renders and keyframe reprojections could go in together.
   - NVIDIA Open Model License, deployment geography "Global".
   - About 43 GB with full offloading; 121 frames.
   - Downside: it is trained to correct the renders it is given, so it will also change visible pixels. It also brings a heavy Cosmos stack.
6. **Do not use:**
   - Voyager: its licence excludes the EU, UK and South Korea (LICENSE s.1(l)), and Leonardo is in Italy.
   - ReCamMaster: no 3D render or hole input.
   - Wan-Fun InP: first and last frame only.
   - DiffuEraser/ProPainter: object removal, no text prompt.
   - Difix3D+/3DGS-Enhancer: these clean up artifacts rather than generate new content. They could serve as a G1NDiff "Stage III" clean-up after the fit, not as the filler.
   - TrajectoryCrafter: usable in academia only, at 384x672 / 49 frames. Keep it as a fallback.

## Table 1: models that fill holes in a partial render (best first)

| # | Model | Conditioning | Visible pixels kept? | Frames / res | Weights / licence | GPU (A100 64 GB?) | Edited partial render as input |
|---|---|---|---|---|---|---|---|
| 1 | **Wan2.1-VACE 1.3B/14B** (installed) | Per-pixel mask + video (kept/generated split, pipeline :558-565), plus reference image(s) and depth/control in the regions it generates | Soft (kept pixels are encoded as context); composite back after decoding | ~81 frames; 1.3B 480p, 14B 480p/720p | HF Wan-AI, Apache-2.0 (model card) | Yes: 1.3B 25 GB measured; 14B ~32 GB bf16 | In distribution: arbitrary-mask inpainting was trained, and kept content is not stylistically constrained |
| 2 | **EX-4D** (ByteDance/Pico) | Colour video of mesh renders with holes + mask video (`--color_video`, `--mask_video`) | Trained to keep visible pixels and fill occlusions (exact or not: unverified) | Wan 480p; frame count unverified | HF yihouxiang/EX-4D, Apache-2.0 | Yes, 48 GB stated | Probably fine, since visible content is copied; stylized input untested |
| 3 | **GEN3C-Cosmos-7B** (NVIDIA) | VAE latents of 3D-cache renders multiplied by the mask, several buffers max-pooled | No: trained to correct the renders | 121 frames; 704x1280 multiview example | HF nvidia/GEN3C-Cosmos-7B; NVIDIA Open Model License; code Apache-2.0 | Yes with offloading (~43 GB max) | Cache "can be edited" (paper: removing cars); stylized input untested |
| 4 | **TrajectoryCrafter** | Point-cloud render + mask concatenated with the noise; source video via Ref-DiT cross-attention (could be the edited previous window) | Not guaranteed (it "corrects" renders) | 49 frames, 384x672 (CogVideoX-Fun-5B) | HF; academic/research only plus CogVideoX licence; no territory clause | Yes, 28 GB or more | Plausible via the reference video; untested |
| 5 | **Uni3C** (Alibaba DAMO) | Point-cloud render video through PCDController (0.95B) on Wan2.1 | No: camera control, no hole mask | Unverified | Weights released, Apache-2.0 | 46-54 GB per GPU on H20 | Render is a guide, not kept content |
| 6 | **FlexWorld** | Video-to-video from incomplete renders of a coarse 3DGS, scene grown step by step | Unverified | CogVideoX-5B-I2V based | Code + weights open (HF page); licence unverified, CogVideoX licence likely | Unverified | Its expansion loop is the closest in design to the user's idea |
| 7 | **ViewCrafter** | Point-cloud renders (DUSt3R) | No | 25 frames, 576x1024 | Apache-2.0 | 23.5 GB | Short windows only |
| 8 | **Voyager** (HunyuanWorld) | Partial RGB + depth from a world cache, with mask, concatenated in latent space; half-window overlap re-noised | No | 49 frames, 540p | **EU/UK/KR excluded**, so not usable | ~60 GB peak, 80 GB recommended | n/a |
| 9 | Wan2.1/2.2-Fun InP | First/last-frame conditioning only (README) | n/a | 81 frames | Code Apache-2.0; weight licence unverified | Yes | No per-pixel mask. Wan2.2-VACE-Fun-A14B exists (VACE scheme); untested upgrade path |
| 10 | DiffuEraser (+ProPainter) | Video + mask, no text prompt | Yes (removal) | 250 frames tested, up to 720p | Apache-2.0, but must follow ProPainter's licence (non-commercial, from memory) | 12-33 GB | Fills from neighbouring frames; cannot invent snowy content |
| 11 | Difix3D+ / 3DGS-Enhancer | Single-step clean-up of renders (Difix); SVD-based with 2 clean end views (Enhancer) | Fixers | Enhancer 26 frames, 512x960 | Difix "NVIDIA License" (commercial terms unverified); Enhancer licence not stated | Difix small; Enhancer ~60 GB | Clean-up after the fit only |
| - | See3D (BAAI) | Masked, noised video as visual condition | - | - | **No repo found (unverified)** | - | - |
| - | VideoFrom3D | Rough 3D + reference style image, anchor views + inbetweening | - | - | GitHub KIMGEONUNG/VideoFrom3D; licence unverified | - | An alternative style pipeline, not hole filling |
| - | Lyra 1/2 (NVIDIA) | Image/text to 3DGS (built on GEN3C); Lyra 2 trains on its own degraded outputs so it learns to "correct drift" | - | - | HF nvidia/Lyra, Lyra-2.0; model licences unverified | A100/H100 | Does not take renders we supply as input; the training idea is useful only |

## Table 2: 3D editing methods with video edit, 3D fit, and anchoring/freezing

| Method | Loop | Anchoring / freezing | Video model | Code |
|---|---|---|---|---|
| **TRACE** (2604.01207, 2026) | Overlapping autoregressive windows; mask-gated 3DGS reconstruction | Keep mask composite; each window conditioned on the decoded tail of the previous window | Wan2.1 (variant in supplement) | None found |
| **V2Edit** (2503.10634) | Render, edit, reconstruct, in up to 6 progressive sub-edits | Noise inversion + attention swap for preservation; nothing frozen | CogVideoX-5b, training-free | Not stated |
| **ViP3DE** (2511.23172, AAAI 26) | Single pass: one edited view conditions the video, then a 3D update | "Geometry-aware denoising" (details unverified) | Unnamed | None |
| **EditCast3D** (2510.13652) | First-frame propagation + selection of consistent views, then feed-forward reconstruction | View selection | Unnamed | Repo empty |
| **View Matters** (2610.08179) | Keyframe-guided 3DGS editing | One-way keyframe-to-other-view propagation, so keyframes are never overwritten (close to freezing) | Unnamed | None found |
| **Tinker** (2508.14811) | Referring multi-view editor + any-view-to-video completion | Edited views are references | Unnamed | BSD-2 academic; scene-completion code not yet released |
| **DATENeRF** (ECCV 24) | Reproject the edited view with NeRF depth, inpaint only disoccluded pixels, then refine | Projection inpainting (image analog of G1NDiff) | SD + depth ControlNet | Project page |
| VICA-NeRF / GaussCtrl | Depth-projected keyframe blending / depth-ControlNet + latent alignment to a reference | Keyframes / reference | Image models (from memory, not re-checked) | Yes |
| Closing the Loop (2607.21848) | Training-free loop closure: pose-matched past latents put back into the KV cache, attention biased by depth reprojection | Fits our loop-closure seam | Autoregressive models only; whether it applies to bidirectional VACE is unverified | None found |

I found no paper that freezes Gaussians fitted from earlier windows and renders them as kept content into later video windows. TRACE (keep-mask composite and mask-gated fit, but it anchors on the previous window's frames, not on a frozen 3D model) and DATENeRF/G1NDiff (the image-model version) are the closest. The user's loop looks new.

Files I read (read-only): gaussian_wrapping/vace_edit.py:136-160 and /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/lib/python3.11/site-packages/diffusers/pipelines/wan/pipeline_wan_vace.py:514-627, :959-1002.

Sources: github.com/nv-tlabs/GEN3C; huggingface.co/nvidia/GEN3C-Cosmos-7B; arxiv.org/html/2503.03751; github.com/TrajectoryCrafter/TrajectoryCrafter (+ License_Model); arxiv.org/html/2503.05638v1; github.com/Tencent-Hunyuan/HunyuanWorld-Voyager (+ LICENSE); arxiv.org/html/2506.04225v1; github.com/Drexubery/ViewCrafter; github.com/KwaiVGI/ReCamMaster; github.com/alibaba-damo-academy/Uni3C; github.com/tau-yihouxiang/EX-4D; github.com/ML-GSAI/FlexWorld; github.com/aigc-apps/VideoX-Fun; huggingface.co/Wan-AI/Wan2.1-VACE-14B; arxiv.org/html/2503.07598; github.com/lixiaowen-xw/DiffuEraser; huggingface.co/nvidia/difix; github.com/xiliu8006/3DGS-Enhancer; raw.githubusercontent.com/nv-tlabs/lyra/main/README.md; arxiv.org/abs/2604.13036; arxiv.org/html/2604.01207; arxiv.org/html/2503.10634v2; arxiv.org/abs/2511.23172; arxiv.org/abs/2510.13652; github.com/UNITES-Lab/EditCast3D; arxiv.org/abs/2610.08179; arxiv.org/abs/2508.14811; github.com/aim-uofa/Tinker; arxiv.org/abs/2404.04526; arxiv.org/abs/2607.21848; arxiv.org/abs/2412.06699; arxiv.org/abs/2509.17985.