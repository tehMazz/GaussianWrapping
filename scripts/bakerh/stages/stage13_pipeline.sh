#!/usr/bin/env bash
# Stages 1-3 in ONE command: the full training + removal + extraction pipeline, per scene, on one GPU.
#
#   train       Gaussian Wrapping 30k, 'ours' rasterizer + bilateral grid + HOLLOWING  -> .../train, iteration 30000
#   export      the same model as a stock INRIA 3DGS PLY, 3D filter baked in           -> .../export
#   prepare     mask consensus through the rendered median depth + per-Gaussian label votes (writes labels.pt at 30000)
#   finetune    BEA-GS label-aware finetune 30k -> 33k (dilation weight $DW)           -> .../beags, iteration 33000
#   labels      IoU / BIoU / EIoU / BEIoU vs the SAM3 masks, at BOTH 30000 and 33000
#   export_beags  per-label PLYs: label_0 = scene after removal, label_1 = the object  -> .../export_beags
#   renders     $N_VIEWS-view label renders (full | label_0 | label_1 | without_1) + grid_all.jpg
#   showcase    the deliverable grid per scene                                         -> .../showcase
#   metrics     test-view PSNR / SSIM / LPIPS for train(30000) and beags(33000)
#   hollow      hollow metrics of the 33k model (is the space behind the object empty?)
#
# BOTH models are kept: the 30k GW model in .../train (+ .../export) and the 33k BEA-GS model in .../beags
# (+ .../export_beags). Nothing overwrites the 30k: beags_finetune.py writes a new model dir. Finished phases are
# skipped, so a rerun continues where it stopped (FORCE=1 redoes them).
#
# Usage (from the repo root):
#   bash scripts/bakerh/stages/stage13_pipeline.sh            # all $SCENES, detached, survives logout
#   bash scripts/bakerh/stages/stage13_pipeline.sh --fg       # in this terminal
#   SCENES="TA_BLUE_MOTOR" bash scripts/bakerh/stages/stage13_pipeline.sh
#   SKIP_SETUP= bash scripts/bakerh/stages/stage13_pipeline.sh   # also run setup.sh first (default: skip)
# Knobs: SCENES, GPU, DW, FORCE, VARIANT=conf|gridfix, N_VIEWS, ITER, FT_ITER (see ../common.sh, lib.sh).
#
# Estimate per scene at 1600 px: train 1-2 h (longer for Compressor's 923 photos), segmentation 15-30 min,
# extraction 15-30 min. All 7 scenes: expect most of a day.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
run_stage 13_pipeline check,masks,mono_prior,train,export,prepare,finetune,labels,export_beags,renders,showcase,metrics,hollow \
  "  BOTH models, per scene under output/$METHOD/<scene>/:" \
  "    iteration $ITER   train/point_cloud/iteration_$ITER/{point_cloud.ply,labels.pt}  + export/point_cloud.ply" \
  "    iteration $FT_ITER   beags/point_cloud/iteration_$FT_ITER/{point_cloud.ply,labels.pt} + export_beags/label_{0,$LABEL}.ply" \
  "  REPORT.txt: 'test views' PSNR / SSIM / LPIPS at $ITER and $FT_ITER (33k should be ~3 dB over 30k)" \
  "  REPORT.txt: 'BEA-GS vs SAM3 masks' IoU / BIoU at $ITER and $FT_ITER, Gaussians per label, hollow metrics" \
  "  output/$METHOD/showcase/<scene>_grid_all.jpg: photo | full | label_0 background | label_$LABEL object" \
  "" \
  "then check both models are on disk and collect them to copy off the VM:" \
  "  python scripts/bakerh/collect_models.py" \
  "  python scripts/bakerh/collect_models.py --copy /workspace/deliver --hardlink" \
  "" \
  "next (optional): bash scripts/bakerh/stages/stage4_mesh.sh   then stage5_holes.sh, stage6_artifixer.sh"
