#!/bin/bash
#SBATCH --job-name=diag_vis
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
# 2026-11-26: why did EpochPrune (B7) call 99.9 % of spinnerf_7's SfM-init Gaussians "untouched" (smoke_gsa)?
# Per Gaussian: on screen vs vis touched vs blend mass, at SfM init, the v2 smoke at 2000 its and v2 at 30k.
set -euo pipefail
source slurm/common.sh
S=/leonardo_work/IscrC_EditGS/tmp_amazzucc/diag/diag_vis.py
$PY $S -m output/smoke_tests/gw_v2/spinnerf_7/train --init
$PY $S -m output/smoke_tests/gw_v2/spinnerf_7/train --iteration 2000
$PY $S -m output/recon/gw_beags_v2/spinnerf_7/train --iteration 30000
