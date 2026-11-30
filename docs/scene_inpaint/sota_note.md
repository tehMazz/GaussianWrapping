# Scene inpainting after object removal: what prior work does

Our pipeline fills the hole left when an object's Gaussians are removed from a 3DGS scene: (1) choose the region to
fill (AuraFusion360-style unseen mask from a cross-view depth vote, or our K-obs split: hole pixels whose background
was seen in another photo are kept, the rest, G, is generated); (2) Qwen-Image-Edit makes ONE inpainted key image; (3)
Wan2.1-VACE-1.3B carries it along camera arcs, with kept pixels pasted back; (4) a 3DGS fit with a geometry prior
(support plane, or MoGe depth aligned on a ring of real pixels) that replays the other cameras to protect unseen
views. This note asks three questions of 21 papers and says what we take from each answer. All arXiv ids below were
checked on arxiv.org. "CoIn" is a baseline in our benchmark, but no paper under that name was found (UNVERIFIED).

| Paper | arXiv | Region rule | Consistency | Fill geometry |
|---|---|---|---|---|
| SPIn-NeRF | 2211.12254 | dilated object mask, minus pixels seen elsewhere (-5%) | per-view LaMa + LPIPS | LaMa-inpainted rendered depth |
| Ref-guided NeRF inpaint | 2304.09677 | object mask; disoccluded = no reprojected ref pixel | one ref view + bilateral residual | mono disparity, 4-param fit (scale, shift, x/y tilt) |
| NeRFiller | 2312.04560 | manual 3D occluder, depth check | 2x2 grid SD + dataset update | ZoeDepth ranking loss |
| MALD-NeRF | 2404.09995 | object mask | LoRA LDM + dataset update + patch GAN | ZoeDepth, ranking loss |
| Gaussian Grouping | 2312.00732 | pixels no Gaussian covers after deletion (in practice a Grounding-DINO box) | per-view LaMa, LPIPS | none; 200K cloned Gaussians |
| GaussianEditor | 2311.14521 | KNN interface ring, dilated | per-view 2D fill, MSE | none; anchor loss |
| InFusion | 2404.11613 | object mask +9 px | one ref view | learned depth completion of rendered depth |
| GScream | 2404.13679 | object mask | one ref view + feature cross-attn | Marigold, per-iteration scale/shift |
| AuraFusion360 | 2502.05176 | warped removal regions, vote >= 0.6, SAM2 box | one ref + SDEdit per view (s=0.85) | Marigold guided on a ring (AGDD) |
| 3DGIC | 2502.11801 | mask minus back-projected background, opening | ref warp + LPIPS | inpainted rendered depth |
| RefFusion | 2404.10765 | per-Gaussian label | LoRA-personalised SDS | aligned mono depth seeds |
| MVInpainter | 2408.08000 | object mask | video-style multi-view model | Dust3R after the fact |
| IMFine | 2503.04501 | NBS: dilated mask on pruned scene, SAM box | ref warp + learned refiner | Depth Anything, gradient-matched, pinned outside |
| Inpaint360GS | 2511.06457 | NBS from a virtual circle, SAM-Track | LaMa chained frame to frame | LaMa-inpainted rendered depth |
| Remove360 | 2508.11431 | benchmark only | - | - |
| ObjFiller-3D | 2508.18271 | whole mask (objects) | fine-tuned VACE on a view loop | none |
| GaussVideoDreamer | 2504.10001 | scene generation, not removal: loss-percentile mask + graded change map | AnimateDiff, annealed noise | DepthPro + Pearson loss |
| Difix3D+ | 2503.01774 | no mask | single-step fixer, progressive poses | none |
| GSFixer | 2508.09667 | no mask | video DiT with DINOv2/VGGT tokens | geometry only as tokens |
| VACE / MoGe | 2503.07598 / 2410.19115 | user mask / validity mask | masked V2V / - | depth control / affine point map |

## How the region is chosen

Three families exist. The oldest fill the whole object mask (SPIn-NeRF, InFusion, GScream, MALD-NeRF, RefFusion).
SPIn-NeRF already drops pixels seen in another view, but on its scenes this removes only about 5% of the area. Newer
methods fill only the never-observed region. AuraFusion360 warps each view's removal region into the target view and
keeps a pixel when at least 60% of the other views also miss background there; a SAM2 box prompt cleans the result.
3DGIC back-projects every other view's background with rendered depth and subtracts the hits, then applies a
morphological opening. Ref-guided inpainting marks as disoccluded the masked pixels that no reprojected reference
pixel reaches. Gaussian Grouping states the rule as pixels no remaining Gaussian covers in any view, but in practice
detects the hole with Grounding-DINO. IMFine and Inpaint360GS reach the never-before-seen ("NBS") region without a
depth test; IMFine finds it is about half of the object mask on average. GaussianEditor adds a third idea: the ring of
surviving Gaussians next to the deleted object also needs regeneration, because removal leaves artifacts at the
interfaces.

- We take: the never-observed rule (K-obs already is it); the vote at 0.6 as the AuraFusion360 reference arm; a
  morphological opening on G; the 3DGIC choice of key view = the view with the largest G; the GaussianEditor interface
  ring (KNN of surviving Gaussians, projected and dilated) added to G.
- We skip: whole-mask filling; manual 3D occluders (NeRFiller); learned per-Gaussian mask values (IMFine), since our
  observed-background pass should give a similar region (not tested).

## How views are kept consistent

Per-view 2D fills (SPIn-NeRF, Gaussian Grouping, GaussianEditor) disagree, and the fit averages them into blur.
MALD-NeRF shows that a pixel loss on such fills gives "mist". Most recent methods use one reference view and move it
to the other views by geometry (InFusion, 3DGIC, IMFine), by feature cross-attention (GScream) or by a guided
diffusion pass (AuraFusion360 SDEdit: noise each render partly, denoise toward the reference; RefFusion SDS: score
distillation). Video models are the newest route. ObjFiller-3D fine-tunes a small residual branch of VACE on a looped
360 view sequence (objects, not scenes) and is the closest precedent for our step (3); it never pastes back the known
pixels. VACE itself feeds kept pixels as a conditioning channel but does not promise to return them unchanged.
Difix3D+ shows that adding pseudo-views progressively beats adding them all at once, and GSFixer anneals the
generated-view weight upward.

- We take: decisions 2 and 4 below; outward arc growth if one pass leaves seams.
- We skip: per-view independent 2D fills; scene-specific LoRA or SDS (RefFusion, MALD-NeRF: too slow for our budget);
  training our own refiner (IMFine, ObjFiller-3D).

## Where the fill geometry comes from

Two answers dominate. One completes the scene's own rendered depth (SPIn-NeRF and Inpaint360GS with LaMa, 3DGIC with
LaMa or an LDM; InFusion with a learned model), which keeps scale for free. The other aligns a monocular depth to the
render on observed pixels. The alignment matters more than the model. Ref-guided inpainting fits scale, shift and an
x/y tilt, weighted toward the hole. AuraFusion360 guides Marigold during denoising (AGDD) with a Huber loss on a ring
around the hole. IMFine fits a*D+b near the boundary, then solves for the hole depth by gradient matching with the
depth pinned outside, so the seam is continuous. GScream re-solves scale and shift per view every iteration, and
MALD-NeRF and RefFusion fit them on unmasked pixels only (RefFusion re-aligns every 8 iterations and smooths with a
bilateral solver). MoGe's own solver (1/z-weighted, truncated L1) is exact and cheap. On inpainted frames, NeRFiller,
MALD-NeRF and GaussVideoDreamer add scale-free losses (ranking or Pearson); NeRFiller calls this a softer constraint
than metric depth. Our reading: mono depth on generated pixels is more reliable in order than in scale.

- We take: the support plane as the first choice when the hole sits on one surface; else MoGe on the key image,
  aligned on the real-pixel ring with MoGe's 1/z truncated L1 plus an optional x/y tilt, then IMFine-style gradient
  matching pinned outside the hole; seeds only inside G and inside MoGe's validity mask; on arc frames at most a
  scale-free Pearson loss inside G.
- We skip: metric MoGe on VACE frames; learned depth completion (InFusion: needs training); Dust3R on generated frames
  except as a check.

## Decisions for our pipeline

1. Region: G = hole minus K-obs, plus the GaussianEditor interface ring, cleaned by an opening. The AuraFusion360 vote
   (0.6) runs as the comparison arm. Key view = largest G.
2. Propagation: VACE masked V2V, key image as a zero-mask reference frame, kept pixels in the inactive channel, then
   bit-exact paste-back before fitting.
3. Geometry: plane first; MoGe fallback aligned on the ring (1/z truncated L1, optional tilt), gradient-matched and
   pinned outside the hole; metric seeds from the key image only.
4. Fit losses: full L1/SSIM outside the hole; inside G a lower-weight L1 plus LPIPS, with the LPIPS gradient on colour
   only; generated-frame weight annealed upward.
5. Protection: keep the replay of other cameras (weight 0 inside every hole) and use a soft anchor on existing
   Gaussians, not a hard freeze. Inpaint360GS found freezing gives noisy textures and unstable boundaries, which
   matches our "constrain, never freeze" rule (Gaussian Grouping and AuraFusion360 do freeze; RefFusion routes
   gradients by per-Gaussian label).
6. Evaluation: add the Remove360 residual probe (acc_seg = share of views where Grounded-SAM2 no longer finds the
   object, IoU < 0.3; share of mask pixels whose depth changed) next to K-obs PSNR, to catch ghosts, shadows and a
   re-hallucinated object that PSNR misses.
