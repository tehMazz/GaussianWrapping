# Inserting a 3DGS object into a 3DGS scene: what to try tonight

We want to put a finished 3DGS object (an SH3 PLY in its source-scene COLMAP frame) into another GW / BEA-GS scene.
The system must place the object with no human input, then make it match the scene's light, colour and contact shadow in every view.
This note lists the published work, the criteria we used, three approaches to build in about 5 hours, and a placement pipeline.

## 1. What exists

All rows were checked (exists = true). No row came back as "not found". The arXiv ids are the checked ones.

| Method (arXiv, venue) | Placement mechanism | Harmonization mechanism | Code / weights | Feasibility on our stack |
|---|---|---|---|---|
| D3DR (2503.06740, TMLR 2026) | None; user gives the location | DDS plus SDEdit on object colour/SH with SD2.1 + depth ControlNet + IC-Light LoRAs; per-Gaussian darkening of scene Gaussians for shadow; geometry frozen | Apache-2.0; public HF models; we would need to download ~6-10 GB (IC-Light, RV5.1, ControlNet) | MEDIUM. Needs a py3.8 nerfstudio env and a PLY-to-splatfacto conversion; ~40 min per scene (3 jobs). Port only the darkening-shadow idea |
| MV-CoLight (2505.21483, NeurIPS 2025) | None | Feed-forward 2D Swin harmonizer, then a 3D model that predicts Gaussian colours (~1 s) | MIT; 81 MB weights | MEDIUM-HIGH to run, LOW confidence. Works at 256 px, trained on synthetic data, expects depth-refit Gaussians. Only the 2D stage is easy to smoke-test |
| ComGS (2510.07729, ICLR 2026) | None; 4x4 matrix set by hand | PanoLight SD2.1 completes an HDR panorama at the object; PBR relight with surface octahedral probes; shadow ratio on the scene | MIT + GS non-commercial; ~12 GB selective download | LOW-MEDIUM. The object must be re-made as relightable 2DGS and the scene re-trained; several CUDA extensions |
| LightHarmony3D (2603.29209, arXiv) | None | FLUX Kontext LoRA gives an HDR panorama; Blender Cycles path-traces a mesh against a GS+mesh proxy | No code, no LoRA | NOT FEASIBLE. Mesh objects only; Kontext not on disk |
| GraftRay (2610.37036, arXiv) | None | Intrinsic decomposition (RGB<->X) plus a path tracer over Gaussians; differential rendering for shadows | No code | NOT FEASIBLE. Reference only (differential rendering) |
| DOT3D (2606.22481, CGF/EGSR 2026) | None; interactive viewer | FLUX.1-schnell fine-tune harmonizes each composite view (object light, soft shadow, reflections), then an SH-only fit with fixed geometry | Code + weights (image-mask ckpt ~24 GB); likely Inria research-only licence | FEASIBLE. Purpose-built for our exact task. ~4 s/view, so ~100 views per 30-min job. VAE/text encoders may be reused from FLUX.1-Fill-dev (to verify). Our fit must also move geometry (constrained) |
| TranSplat (2503.22676, ICCP 2026) | None | Analytic SH radiance transfer: per-normal irradiance ratio between source and target env maps; no cast shadow | MIT; no weights | FEASIBLE, 1-2 h. Normals from the shortest Gaussian axis; LDR cubemaps rendered from both 3DGS scenes stand in for HDR |
| LightBridge (2609.02543, arXiv) | None (no insertion) | Relights existing lights with a video diffusion model + Gaussian transformer | Not released | NOT FEASIBLE |
| FreeInsert (2505.01322, ACM MM 2025) | Auto: MLLM parse, Molmo 2D point, Florence-2 region, then SDS refinement; no collision term | Implicit, via LoRA + low-t SDS | Minimal repo, no licence; GPT-4 API | LOW. Borrow the parse -> 2D point -> depth lift idea |
| ElasticFit (2610.07460, NeurIPS 2026; no id was claimed) | Auto: VLM + Set-of-Mark gives region, size, yaw; fit with collision/contact/support terms; PyBullet refine | None | No code | MEDIUM as a recipe (rigid/scale mode in a few hours) |
| GaussianEditor add (2311.14521, CVPR 2024) | Semi-auto: user 2D mask; inpaint, lift, align mono depth to GS depth by least squares | None (concatenation) | S-Lab licence; ~10 GB | HIGH as a recipe: FLUX-Fill/Qwen + MoGe-2 + depth alignment |
| TIP-Editor (2401.14828, SIGGRAPH 2024) | User 3D box | Implicit, via personalization + SDS | Partial code; Baidu weights | LOW |
| TRACE (2604.01207, arXiv) | Auto: Qwen-VL contact points; Procrustes, then 7-DoF refinement with Chamfer, mask and SDF-penetration losses | Context mask grown to cover shadows; Wan2.1 repaints it along a camera path; mask-gated 3DGS refit | Announced, not released | MEDIUM-HIGH as a recipe. Qwen-Edit, SAM3 and VACE (Wan2.1) are already on disk |
| MVInpainter (2408.08000, NeurIPS 2024) | User 3D box | Implicit; spreads the first-view edit over 24 frames | Apache-2.0; ~15 GB; mmcv/mmflow env | MEDIUM-LOW. Regenerates the object; VACE does the same job with no download |
| InseRF (2401.05335, arXiv) | Semi-auto from a 2D box: mono depth aligned to scene depth; scale from focal length and distance; fit silhouette | None | No code | Placement idea only (1-2 h) |
| DiPIR (2408.09702, ECCV 2024) | User pose; proxy ground plane | SG env-map lighting + tone curve + path-traced shadow on a plane, driven by LoRA-SD2.1 distillation | No official code | LOW. Borrow the shadow-catcher plane and the low-dim light/tone model |
| LayoutVLM (2412.02193, CVPR 2025) | GPT-4o proposes poses + relations; Adam over relation + DIoU losses; yaw only; empty rooms | None | Code, no licence; needs GPT-4o + Blender | LOW as-is. Borrow the box-pose optimization (1-2 h) |
| Holodeck (2312.09067, CVPR 2024) | GPT-4 constraints; DFS on a floor grid with 4 yaws; hard no-collision | None | Apache-2.0; needs GPT-4o + Objaverse | NOT FEASIBLE as-is. Borrow the grid/DFS free-space search (~1 h) |
| Add-it (2411.07232, ICLR 2025) | Implicit in FLUX attention; gives a 2D image, not a pose | Implicit 2D shading/shadow in one view | NVIDIA non-commercial; FLUX.1-dev ~24 GB, not on disk | MEDIUM-LOW. Qwen-Edit "add X" does the same placement-oracle job with no download |
| PyBullet + trimesh (tool) | Gravity settle of the object hull on a static concave scene mesh | None (contact points can drive a shadow/AO term) | zlib/MIT; installed in a scratch venv | HIGH. Tested on CPU: settles in 0.15 s. Spawn above the support, use friction and damping |
| DiffusionLight (2312.09168, CVPR 2024) | None | Light estimation only: an SDXL chrome ball gives an HDR env map | MIT; ~10-12 GB | MEDIUM. Only a building block; we still need our own shading |
| R3DG (2311.16043, ECCV 2024) | None | BRDF decomposition + BVH ray-traced shadows | Code; old torch + 3 CUDA extensions | LOW. Retrains object and scene from images |
| GS-IR (2311.16473, CVPR 2024) | None | Inverse rendering + HDRI relight | MIT | LOW. Per-scene retraining; no compositing |
| IC-Light (no arXiv; OpenReview u1cQYxRI1H, ICLR 2025) | None | Background-conditioned 2D relight of the foreground | Apache-2.0; ~2-6 GB, not on disk | HIGH to run, but per view and no scene shadow. Must be fused back into 3DGS |
| DiffusionRenderer (2501.18590, CVPR 2025) | None | Video inverse + forward rendering from G-buffers + env map | Released; SVD version ~16 GB, Cosmos 56 GB | MEDIUM-LOW. Insertion route undocumented; needs an env map |
| Neural Gaffer (2406.07520, NeurIPS 2024) | None | Relights an object crop under an env map, 256 px | MIT; 3.2 GB | MEDIUM. Low res, no shadow |
| ZeroComp (2410.08168, WACV 2025) | None | ControlNet-SD renders object shading + cast/contact shadow from intrinsics | CC BY-NC-SA; few GB | MEDIUM-HIGH. We have depth/normals; per view, so it needs a 3D fuse |
| SpotLight (2411.18665, 3DV 2026) | None | A coarse shadow guides the ZeroComp renderer's light direction | CC BY-NC-SA; same weights as ZeroComp | MEDIUM. Add-on to ZeroComp; our 3D shadow map can feed it |
| AnyDoor (2307.09481, CVPR 2024) | User box | Implicit 2D | MIT | LOW. Old; regenerates the object |
| Insert Anything (2504.15009, AAAI 2026) | User mask | Implicit 2D (FLUX-Fill in-context) | MIT code; 1.85 GB LoRA + gated Redux | MEDIUM-HIGH per view; identity drift |
| FLUX.1 Kontext (2506.15742, arXiv) | Implicit (text) | Implicit (text) | Gated ~24 GB | LOW. Same niche as Qwen-2511 |
| Qwen-Image-Edit 2511 (report 2508.02324) | Implicit (text, multi-image); lift with depth | Implicit; built-in lighting LoRA; can be told to "add a contact shadow" | Apache-2.0; ON DISK, env works | HIGH. No download; per view, so it needs a 3D fit |
| FirePlace (2503.04919, arXiv/CVPR 2025) | MLLM writes constraint triplets on mesh surfaces (normals, DBSCAN heights, hulls); simulated annealing; MLLM prunes; no collision term | None | No code | HIGH as a reimplementation (~2 h) on the GW mesh |
| PlaceIt3D (2505.05288, ICCV 2025) | 3D-LLM predicts placement, anchor and 8-bin yaw masks | None | Code + ckpt; Niantic licence | LOW-MEDIUM. ScanNet-only training |
| DCAP (2611.08005, arXiv) | VLM release state, then physics drop to rest | None | No code | HIGH for the rigid idea (~1 h) |
| HiddenObjects (2604.10675, WACV 2027) | Diffusion-derived 2D box priors per class | None | No code | MEDIUM as a trick (score candidate spots with an inpainter) |
| GS-Light (2511.13684, arXiv) | None | Multi-view IC-Light with geometry-consistent initial latents, then a 3DGS fine-tune | Not released | MEDIUM as an idea (shared latents across views) |
| OmniPaint (2503.08677, ICCV 2025) | User mask | Learned insertion with shadows/reflections | MIT LoRAs; needs FLUX.1-dev ~24 GB | MEDIUM. Download cost |
| GPSDiffusion (no arXiv; CVPR 2025) | None | 2D cast-shadow generation with a geometry prior | Code + ckpt (Baidu/Dropbox) | MEDIUM. 256 px; authors say it is unstable |
| SGDiffusion (2403.15234, CVPR 2024) | None | 2D shadow ControlNet | Code + ckpt | MEDIUM. Fallback to GPSDiffusion |
| Physics-grounded shadow (2512.06174, arXiv) | None | Dominant light direction + geometric shadow, then diffusion refine | No code | HIGH as an idea: we have real 3D, so the shadow can be exact and multi-view consistent |
| Qwen-Edit Light Migration / Relight LoRAs (HF cards, no paper) | None | 2D light transfer from a reference image | Apache-2.0 LoRAs (small) | HIGH-MEDIUM. Made for 2509; untested on 2511 |

## 2. Selection criteria

1. Runs tonight: open code, or a few hours of our own code using models on disk. Downloads stay under ~25 GB. Each step fits a 30-min debug job.
2. No human in the loop: no hand-placed boxes, no clicks, no hand-tuned albedo files.
3. Works on our assets as they are: SH3 3DGS PLYs and GW scenes. No retraining of the scene or the object into another format.
4. Handles both object light/colour and a contact shadow on the scene.
5. Consistent across views: either built in 3D or fused back into 3D. A per-view 2D result alone does not count.
6. Fits our rules: fits move geometry too (constrained, never frozen), and images stay on the CPU.

Dropped, and why:
- D3DR as a full run: py3.8 nerfstudio env, IC-Light download, ~40 min per scene. We keep its per-Gaussian darkening shadow.
- DiPIR and D3DR-style score distillation: slow, per image, and no official DiPIR code.
- ComGS, R3DG, GS-IR: they need retraining in their own formats.
- LightHarmony3D, GraftRay, LightBridge, TRACE (code), FirePlace, ElasticFit, DCAP: no code. We keep their ideas.
- MV-CoLight: low resolution and a synthetic-to-real gap. Possible later 2D baseline.

## 3. Top-3 approaches for tonight (revised ranking)

The evidence changes the starting ranking in two ways.
- DOT3D is a released method for exactly our task: a per-view 2D harmonizer, then a 3D colour fit. That confirms arm 1 and gives it a second, purpose-built harmonizer.
- The physically based arm and the statistical floor become one cheap 3D arm. It also feeds the other two arms a better starting composite, so we build it first.
- Score distillation drops out.

Shared parts (build once, ~1 h): the placement pipeline (section 4), and a renderer that gives the composite, background-only, object mask, depth and normals for N views. The views are the scene's training cameras near the object plus a short orbit.

### Arm 1: per-view 2D harmonizer, then a constrained 3D fit (rank 1, ~1.5 h)
- Steps:
  1. Render the composite (from arm 2 if it is ready, with its geometric shadow) on 8-24 views.
  2. Harmonize each view with Qwen-Image-Edit-2511 (on disk). The prompt is "match the object's lighting and colour to the scene and add a soft contact shadow; do not change anything else". The input is the composite, plus the background view as image 2.
  3. Swap in DOT3D (image-mask checkpoint, ~24 GB download on the login node) if Qwen drifts. DOT3D was trained for this exact input (composite + mask).
  4. Mask-gated fit back into 3D. Object Gaussians: colour/SH plus a small, constrained geometry update (means and scales with a strong anchor loss). Scene Gaussians: only a per-Gaussian darkening factor in [0,1] inside a dilated band under the object. Pixels outside the band are fixed to the original render.
- Borrows: DOT3D (harmonize per view, then fit SH so the views agree), D3DR (shadow as a per-Gaussian darkening parameter on the scene, geometry kept near the input), MV-CoLight (composite + background + mask + depth as inputs), TRACE (mask-gated refit), GS-Light (fixed seed and shared conditioning across views to cut drift).
- Why first: no download needed to start, and a published method (DOT3D) shows the recipe works. The 3D fit averages out per-view noise.
- Risks: Qwen may change object identity or the background. Mitigations are a hard mask outside the dilated band, a low-strength edit, and a pre-check of LPIPS against the composite before fitting.

### Arm 2: 3D geometric shadow + analytic colour transfer (rank 2, ~1 h; the floor and the input to arms 1 and 3)
- Steps:
  1. Light estimate: render cubemaps of the target scene at the insertion point and of the source scene at the object's original place. Take the dominant light direction from the brightest cubemap region, or from GW mesh shading against MoGe-2 normals.
  2. Object colour: per-normal irradiance ratio between the two cubemaps, applied to the SH DC (TranSplat-style). Then match per-channel mean/std inside the object's footprint region (statistical floor).
  3. Contact shadow: cast rays from scene surface points toward the light through the object (Gaussian centres or hull), plus an ambient-occlusion term from the physics contact points. Write the result as a darkening factor on scene Gaussians. It is 3D, so it agrees in every view.
- Borrows: TranSplat (SH ratio transfer), Hu et al. 2512.06174 (geometric shadow from one dominant light), DiPIR (shadow catcher on a support surface), D3DR (darkening parameter), ComGS (light sampled at the insertion point), GraftRay (differential shading only near the object).
- Why second: deterministic, runs in seconds, multi-view consistent by construction, and needs no model. It is the baseline the other arms must beat. It also gives arms 1 and 3 an input that already has a plausible shadow, which edit models keep better than they invent.
- Risks: LDR cubemaps give a weak light direction, and the shadow is hard-edged and low-frequency only. Mitigation: blur the shadow by distance to the contact.

### Arm 3: harmonized key view + VACE video pass along a camera path, then fit (rank 3, ~1.5 h)
- Steps:
  1. Harmonize one key view with arm 1's editor.
  2. Render a smooth path (~33-49 frames) of the arm 2 composite.
  3. Run VACE inpainting on a context band: the object mask dilated to cover the shadow area. Use the key view as the reference or first frame. Composite back everything outside the band.
  4. Fit as in arm 1 over all frames.
- Borrows: TRACE (context video masking with Wan2.1, then mask-gated refit), MVInpainter (spread one edit along a sequence), our VSE work (VACE runs, replay videos).
- Why third: video gives better view consistency than independent edits, but runtime is the risk. Use 1.3B for the smoke test. 14B may not fit a 30-min job at our resolution. TRACE has no code to check against.
- Risks: VACE may redraw the object (identity drift) or wash out texture. Keep the object core unmasked if needed, so VACE only changes the band and the shading.

How to judge (per arm, same scene): renders from at least 5 views plus a replay video. Report LPIPS/PSNR outside the band against the original scene (must stay near zero change), the change in object identity against the plain composite, and a side-by-side grid with a title on every column.

## 4. Placement: recommended automatic pipeline

1. Gravity and scale. Up vector = the GW mesh's largest near-horizontal plane, checked against the mean camera up vector. Metric scale per scene = MoGe-2 metric depth against the rendered GS depth (least squares, as in GaussianEditor and InseRF). That lets us convert the object from its source-scene units to target-scene units.
2. Support surfaces. From the GW mesh: faces with normals near up, clustered by height (DBSCAN), with a convex hull per cluster (FirePlace). Drop surfaces smaller than the object's footprint.
3. Free space. Rasterize each support into a 2D grid. Mark cells blocked where mesh geometry sits within the object's height above the surface. Search (x, y, yaw in 8 bins) with DFS: hard rules are footprint inside the support and no blocked cells (Holodeck). Soft scores: visible in many training cameras, near the image centre, facing the cameras (PlaceIt3D yaw bins).
4. Semantic proposal. Ask Qwen-Image-Edit-2511 to "add a <object class> where it naturally belongs" on 1-3 key views, then segment the new object with SAM3. Lift the mask centre and size through the rendered depth: the 3D point gives the support, the 2D height gives the scale (InseRF: size from focal length and distance; Add-it and HiddenObjects as placement oracles; FreeInsert: 2D point, then depth lift). Use this to rank the free-space candidates. If Qwen2.5-VL is usable from the edit model, it can also act as a judge between the top 3 rendered candidates (FirePlace pruning, ElasticFit Set-of-Mark). Not checked yet.
5. Scale prior. Combine the lifted 2D size with a class size prior (e.g. a mug is ~0.1 m) in metric units, and clamp to the object's source-scene metric size within ±30%.
6. Orientation. The object's up axis comes from its source scene's gravity. Yaw comes from the DFS bin. Then align with the nearest support edge (LayoutVLM align_with) or face the mean camera.
7. Physics settle. Spawn the object hull a few cm above the support and drop it onto the static concave GW mesh in PyBullet (tested; use friction 0.8, damping 0.5, restitution 0, and optionally lock tilt). The rest pose gives exact contact (DCAP, ElasticFit).
8. Final check. SDF penetration of object Gaussian centres against the GW mesh, plus a contact gap under 1 cm (TRACE penetration penalty). If it fails, take the next candidate. Apply the pose to the Gaussians: rotate the means and quaternions, scale the scales, and rotate the SH bands or zero bands 1-3 before arm 2.

Time: steps 1-3 and 6-8 are about 1.5 h of numpy/trimesh/pybullet on CPU. Step 4 is one 30-min debug job.


## Outcome (2026-11-29 night)
Tried: arm 1 (Qwen per view + fit, QF), arm 2 (physically based PB), arm 3 (Qwen key + VACE + fit, VF), plus two
hybrids found during the night: QL (fit one 3D light to the Qwen edits instead of pixels) and QL-P (light direction
from the target light probe). Best consistency: the 3D-light fits (QL, QL-P, VF). Main failure mode: Qwen invents a
different light per view. Full results: docs/handoff/HANDOFF_INSERTION.md section 10 and the results page.
