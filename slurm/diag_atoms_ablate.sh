#!/bin/bash
#SBATCH --job-name=diag_atoms_abl
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:25:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# 2026-11-26: which GS-Atoms flag makes spinnerf_7's Gaussians go dark in the first 100 its (smoke_gsa)?
# Each arm: 300 its, EpochPrune counting but never firing (--epoch_prune_until_iter 0), ATOMS_DEBUG=1.
set -uo pipefail
source slurm/common.sh
SRC=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes/scenes/SPIn-NeRF/7
COUNT="--prune_contrib --epoch_prune_until_iter 0"
B4="--optimizer_type view_adam --view_norm max --gate_threshold 0"
B6="--no-opacity_reset --opa_decay 0.999"
B9="--lambda_alpha 0.01 --alpha_floor 0.05"
run() {  # run TAG ARGS...
  local tag=$1; shift
  echo "===== $tag: $*"
  O=output/recon/ablations/diag_atoms/abl_$tag; rm -rf "$O"
  ATOMS_DEBUG=1 $PY gaussian_wrapping/train.py -s $SRC -m "$O" --eval --iterations 300 --test_iterations 100000 \
    --save_iterations 100000 $GW_TRAIN_ARGS $ROBUST_ARGS $HOLLOW_ARGS $COUNT "$@" 2>&1 | tr '\r' '\n' \
    | grep -a "atoms-debug\|Error\|Traceback" | awk '/Error|Traceback/ || /it (25|50|100|200|275) /' | cut -c1-330
  rm -rf "$O"
}
run none
run B4 $B4
run B6 $B6
run B9 $B9
run B4_B6 $B4 $B6
run B4_B9 $B4 $B9
run grid_off $B4 $B6 $B9 --appearance none
