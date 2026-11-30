#!/bin/bash
#SBATCH --job-name=gw_smoke_v2
#SBATCH --account=IscrC_ESGS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# Smoke of the 2026-11-25 pipeline before the 2-scenes-per-dataset run (slurm/launch_v2.sh):
#   bilateral grid with --bilagrid_identity_weight 10 (common.sh ROBUST_ARGS), consensus fallback "own" (prepare
#   default), finetune on the frozen training grid (--bilagrid auto) + B10 (--lambda_alpha_obj 2.5),
#   renders_labels_{ITER,FT_ITER} with without_1 and compare_labels_*.jpg.
# 1. pytest of the touched files (GPU), 2. slurm/gw_scene.sh on spinnerf_7 with 2000 GW its + 300 finetune its, MESH=0.
# Usage (from repo root): sbatch slurm/gw_smoke_v2.sh        Outputs: output/smoke_tests/gw_v2/spinnerf_7/...
set -euo pipefail
source slurm/common.sh
PYTEST_LIB=${PYTEST_LIB:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw}
D=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes
O=output/smoke_tests/gw_v2/spinnerf_7
# gw_scene.sh skips every step whose output exists, so a rerun would not test changed code: start clean
# (KEEP=1 resumes a crashed smoke instead).
[ "${KEEP:-0}" = 1 ] || rm -rf "$O"
set -x
( cd gaussian_wrapping && PYTHONPATH=$PYTEST_LIB:$PYTHONPATH $PY -m pytest -q -rs -p no:cacheprovider \
    tests/test_robust.py tests/test_compare_figure.py tests/test_beags_utils.py )
METHOD=smoke_tests/gw_v2 ITER=2000 FT_ITER=2300 MESH=0 FT_ARGS="--ft_iterations 300 --lambda_alpha_obj 2.5" \
  bash slurm/gw_scene.sh spinnerf_7 "$D/scenes/SPIn-NeRF/7" "$D/masks/SPIn-NeRF/training/sam2/7/masks" \
  "$D/masks/SPIn-NeRF/gt_masks/7/masks"
set +x
grep -h "photo loss on the" logs/"${SLURM_JOB_NAME:-gw_smoke_v2}"_"${SLURM_JOB_ID:-x}".out || true
cat output/smoke_tests/gw_v2/spinnerf_7/train/gs_stats.json
echo "smoke_v2 OK: output/smoke_tests/gw_v2/spinnerf_7/compare_labels_2000_2300.jpg"
