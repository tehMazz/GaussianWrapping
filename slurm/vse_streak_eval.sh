#!/bin/bash
#SBATCH --job-name=vse_streak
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
# VSE streak metrics of saved states (gaussian_wrapping/vse_streak_eval.py; docs/vse/constrained_fit_proposal.md 3.1):
# held-out training cameras near (<= 25 deg) / far (>= 45 deg) from the key K0; per model: detail ratio and glitter
# share vs the original GW render, depth error and depth-order flips vs D0, alpha excess, needle-mass share (by
# origin / birth type), row counts. 'original' (the GW model) is always scored. Writes OUT/metrics.json,
# OUT/grid_far.jpg, OUT/grid_near.jpg. ~2 min setup (teacher) + < 1 min per model.
#   MODELS   space-separated name=path (default: fan and chain of RUN)
#   RUN      S3 run dir for the arcs / key camera (default output/editing/vse/mip360_kitchen/s3/x1/render_x0eval)
#   S2RUN    default output/editing/vse/mip360_kitchen/s2/depth_warp
#   OUT      default <run parent>/streak_<run name>
#   EXTRA    more vse_streak_eval.py flags (e.g. "--far_deg 60 --n_grid 8")
#   M=output/editing/vse/mip360_kitchen/s3/x1/render_x0eval
#   sbatch -A IscrC_P2R-GS --export=ALL,MODELS="fan=$M/fan_fit/state.pt chain=$M/chain_fit/state.pt",\
#     OUT=output/editing/vse/mip360_kitchen/s3/b1/streak_b1 slurm/vse_streak_eval.sh     (one line; --export splits on commas)
set -euo pipefail
source slurm/common.sh
RUN=${RUN:-output/editing/vse/mip360_kitchen/s3/x1/render_x0eval}
S2RUN=${S2RUN:-output/editing/vse/mip360_kitchen/s2/depth_warp}
MODELS=${MODELS:-"fan=$RUN/fan_fit/state.pt chain=$RUN/chain_fit/state.pt"}
S=output/editing/vace/mip360_kitchen/smoke
mkdir -p logs
MARGS=()
for m in $MODELS; do
  [ -f "${m#*=}" ] || { echo "missing state ${m#*=} (MODELS entry $m)"; exit 2; }
  MARGS+=(--model "$m")
done
$PY gaussian_wrapping/vse_streak_eval.py eval -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 --run "$RUN" \
  --s2_run "$S2RUN" --hole depth --k_colour render --key_path "$S/path.json" --keyframe "$S/keyframe.png" \
  "${MARGS[@]}" ${OUT:+--out "$OUT"} ${EXTRA:-}
echo "vse_streak_eval OK [$(date +%T)]"
