#!/bin/bash
#SBATCH --job-name=diag_atoms_arms
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# 2026-11-26: B7 (EpochPrune) guards, 2000 its of spinnerf_7 per arm, test PSNR at 2000, final count, time.
set -uo pipefail
source slurm/common.sh
SRC=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes/scenes/SPIn-NeRF/7
B4="--optimizer_type view_adam --view_norm max --gate_threshold 0"
B6="--no-opacity_reset --opa_decay 0.999"
B7="--prune_contrib --contrib_min 0.01 --prune_untouched --epoch_prune_until_iter 15000"
B8="--budget_cap 2000000"
B9="--lambda_alpha 0.01 --alpha_floor 0.05"
run() {  # run TAG ARGS...
  local tag=$1; shift
  echo "===== $tag: $*"
  O=output/recon/ablations/diag_atoms/arm_$tag; rm -rf "$O"
  $PY gaussian_wrapping/train.py -s $SRC -m "$O" --eval --iterations 2000 --test_iterations 2000 \
    --save_iterations 100000 $GW_TRAIN_ARGS $ROBUST_ARGS $HOLLOW_ARGS "$@" 2>&1 | tr '\r' '\n' \
    | grep -a "epoch-prune\|PSNR\|Error\|Traceback\|n_gaussians" | sed 's/.*\(n_gaussians.: [0-9]*\).*\(train_seconds.: [0-9.]*\).*/\1 \2/' | cut -c1-200
  rm -rf "$O"
}
run v2
run noB7 $B4 $B6 $B8 $B9
run B7_from1500 $B4 $B6 $B7 $B8 $B9 --epoch_prune_from_iter 1500
run B7_cap10 $B4 $B6 $B7 $B8 $B9 --epoch_prune_max_frac 0.1
run B7_from500_cap10 $B4 $B6 $B7 $B8 $B9 --epoch_prune_from_iter 500 --epoch_prune_max_frac 0.1
run B7_sparse_from500_cap10 $B6 $B7 $B8 $B9 --epoch_prune_from_iter 500 --epoch_prune_max_frac 0.1
