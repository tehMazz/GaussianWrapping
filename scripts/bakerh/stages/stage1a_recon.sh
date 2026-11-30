#!/usr/bin/env bash
# RECONSTRUCTION ONLY: Gaussian Wrapping 30k with the full recipe, and nothing of BEA-GS.
# No SAM3 masks are needed, no labels, no finetune, no extraction. Run this first to see whether the
# reconstruction itself is good before spending time on segmentation and removal.
#
#   check       venv, photos, sparse/, LPIPS weights (the SAM3 masks are NOT required: NEED_MASKS=0);
#               reports the training-view count and whether the MoGe prior is wanted
#   mono_prior  MoGe-2 depth + normal prior per training photo, when this scene wants it (soft: a missing
#               MoGe env is recorded and training goes on without the prior)
#   train       GW 30k: 'ours' rasterizer, bilateral grid with --bilagrid_identity_weight 10, hollowing,
#               training views capped at MAX_TRAIN_VIEWS (100) chosen by farthest-point sampling,
#               MoGe prior when present                                        -> .../train, iteration 30000
#   export      the same model as a stock INRIA 3DGS PLY, 3D filter baked in   -> .../export
#   metrics     test-view PSNR / SSIM / LPIPS of the 30k model
#
# Usage (from the repo root):
#   bash scripts/bakerh/stages/stage1a_recon.sh                      # all $SCENES, detached
#   bash scripts/bakerh/stages/stage1a_recon.sh --fg                 # in this terminal
#   SCENES="TA_BLUE_MOTOR" bash scripts/bakerh/stages/stage1a_recon.sh
# Knobs: SCENES, GPU, MAX_TRAIN_VIEWS, VIEW_SELECT, MOGE, MOGE_PY, MOGE_CKPT, ITER, FORCE (see ../common.sh).
#
# Estimate per scene at 1600 px with the 100-view cap: roughly 1 h, plus a few minutes for the MoGe prior.
#
# AFTERWARDS. The model lands in the same place the full pipeline uses, so continuing costs nothing extra:
#   bash scripts/bakerh/stages/stage2_segment.sh     # needs the SAM3 masks; or
#   bash scripts/bakerh/stages/stage13_pipeline.sh   # the whole thing; it skips this training
# One trap: a finished phase is skipped, so if you run this WITHOUT the MoGe prior and later want it, the
# training will not be redone. Use FORCE=1 on the train phase, or a separate METHOD=<name> for this run.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
export NEED_MASKS=0
run_stage 1a_recon check,mono_prior,train,export,metrics \
  "  reconstruction only: no masks, no labels, no finetune, no extraction" \
  "  output/$METHOD/<scene>/train/point_cloud/iteration_$ITER/point_cloud.ply   (the 30k GW model)" \
  "  output/$METHOD/<scene>/export/point_cloud.ply                             (stock 3DGS PLY)" \
  "  output/$METHOD/<scene>/train/train_views.json                             (only if the view cap applied)" \
  "  output/$METHOD/<scene>/mono_prior/moge2/                                  (only if the MoGe prior ran)" \
  "  REPORT.txt: 'test views train $ITER' PSNR / SSIM / LPIPS (raw render: the grid lowers it, see" \
  "              docs/handoff/HANDOFF.md 7.1), the view count, and whether the MoGe prior was used" \
  "  REPORT.txt: check for 'WITHOUT the MoGe prior' - it means the prior was wanted but not available" \
  "" \
  "renders to look at (the test renders of the 30k model):" \
  "  output/$METHOD/<scene>/train/test/ours_$ITER/renders/   next to gt/" \
  "" \
  "next, when the reconstruction looks right:" \
  "  bash scripts/bakerh/stages/stage2_segment.sh     (BEA-GS; needs the SAM3 masks)" \
  "  bash scripts/bakerh/stages/stage13_pipeline.sh   (everything; reuses this training)"
