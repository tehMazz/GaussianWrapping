#!/bin/bash
#SBATCH --job-name=vse_touch
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --output=logs/%x_%j.out
# VSE touch diagnosis, the reset test without a refit (gaussian_wrapping/vse_touch_diag.py): per row, the training
# evidence (blend mass over K0 + the fit's stored arc targets + its warp-target cameras, never held-out ones) and the
# change vs the start state; then variants rendered at the far held-out cameras: model | W-reset | SH reset | DC only |
# voxel hidden | voxel box | control, scored by far glitter, clean edit / keep clean PSNR, K0 + 4 target PSNR.
# Writes OUT/metrics.json (verdicts), OUT/grid_far.jpg, OUT/rows.pt. ~2 min setup (teacher) + ~1 min per variant.
#   RUN     S3 run dir of the model (default output/editing/vse/mip360_kitchen/s3/r3/r3_unc05)
#   MODEL   fitted state (default $RUN/fan_fit/state.pt)
#   START   start state of that fit (default $S2RUN/key/state.pt)
#   S2RUN   default output/editing/vse/mip360_kitchen/s2/depth_warp
#   OUT     default output/editing/vse/mip360_kitchen/s3/touch_<run name>
#   EXTRA   more vse_touch_diag.py flags (e.g. "--evidence_max 10 --voxel 0.1 --box_depth 2")
#   sbatch -A IscrC_P2R-GS --export=ALL,RUN=output/editing/vse/mip360_kitchen/s3/r3/r3_unc05 slurm/vse_touch_diag.sh
set -euo pipefail
source slurm/common.sh
RUN=${RUN:-output/editing/vse/mip360_kitchen/s3/r3/r3_unc05}
S2RUN=${S2RUN:-output/editing/vse/mip360_kitchen/s2/depth_warp}
MODEL=${MODEL:-$RUN/fan_fit/state.pt}
START=${START:-$S2RUN/key/state.pt}
OUT=${OUT:-output/editing/vse/mip360_kitchen/s3/touch_$(basename "$RUN")}
S=output/editing/vace/mip360_kitchen/smoke
mkdir -p logs
for f in "$MODEL" "$START" "$RUN/fan_fit/metrics.json" "$RUN/targets/H+/index.json"; do
  [ -f "$f" ] || { echo "missing $f"; exit 2; }
done
$PY gaussian_wrapping/vse_touch_diag.py diag -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \
  --run "$RUN" --s2_run "$S2RUN" --hole depth --k_colour render --key_path "$S/path.json" \
  --keyframe "$S/keyframe.png" --model "model=$MODEL" --start "$START" --out "$OUT" ${EXTRA:-}
echo "vse_touch_diag OK [$(date +%T)]"
