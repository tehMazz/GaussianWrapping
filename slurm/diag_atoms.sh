#!/bin/bash
#SBATCH --job-name=diag_atoms
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# 2026-11-26: 700 its of spinnerf_7 with the smoke_gsa flags and ATOMS_DEBUG=1 ([atoms-debug] every 25 its): why
# EpochPrune (B7) saw 99.9 % of the rows as untouched although diag_vis shows vis is right.
set -euo pipefail
source slurm/common.sh
O=output/recon/ablations/diag_atoms/spinnerf_7; rm -rf "$O"
GSA="--optimizer_type view_adam --view_norm max --gate_threshold 0 --no-opacity_reset --opa_decay 0.999 \
  --prune_contrib --contrib_min 0.01 --prune_untouched --epoch_prune_until_iter 15000 --budget_cap 2000000 \
  --lambda_alpha 0.01 --alpha_floor 0.05"
ATOMS_DEBUG=1 $PY gaussian_wrapping/train.py -s /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes/scenes/SPIn-NeRF/7 \
  -m "$O" --eval --iterations ${N:-700} --test_iterations 100000 --save_iterations 100000 \
  $GW_TRAIN_ARGS $ROBUST_ARGS $HOLLOW_ARGS $GSA ${EXTRA:-} 2>&1 | tr '\r' '\n' | grep -a "atoms-debug\|epoch-prune\|INFO\|Error\|Traceback\|line [0-9]" | grep -av "Training progress"
