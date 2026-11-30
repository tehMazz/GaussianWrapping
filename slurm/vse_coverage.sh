#!/bin/bash
#SBATCH --job-name=vse_coverage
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
# VSE coverage, rung 0 of docs/vse/global_edit_plan.md (gaussian_wrapping/vse_coverage.py): C_E of the edited set E
# (K0 + every accepted stored arc target of RUN, warped onto the ORIGINAL model's depth D0) at the held-out training
# cameras near (<= 25 deg) / far (>= 45 deg) from K0 (and orbit frames with ORBIT_STRIDE); per model: glitter pixels
# (vse_streak_eval's rule) split into covered / seen-only / unseen, render-vs-warped-edit PSNR on covered pixels.
# K0's source depth is D0 + D_key on Cg (--key_s_depth dkey_cg). Writes OUT/metrics.json, OUT/grid_far.jpg,
# OUT/grid_near.jpg (OUT/grid_orbit.jpg); the last log line is the decision (share of far glitter pixels that are
# covered, and covered + seen-only = fixable without a generator). ~2 min setup (teacher) + ~1 min per model.
#   MODELS        space-separated name=path (default: fan and chain of RUN)
#   RUN           S3 run dir with targets/<arc>/ (default output/editing/vse/mip360_kitchen/s3/x1/render_x0eval)
#   S2RUN         default output/editing/vse/mip360_kitchen/s2/depth_warp (key/keyframe_aligned.png, key/depth.pt)
#   OUT           default <run parent>/coverage_<run name>
#   ORBIT_STRIDE  also score every N-th orbit frame (output/editing/vace/mip360_kitchen/smoke/path.json); empty = off
#   EXTRA         more vse_coverage.py flags (e.g. "--arcs H+,H-,U --max_sources 16")
#   sbatch -A IscrC_P2R-GS --export=ALL,ORBIT_STRIDE=13,OUT=output/editing/vse/mip360_kitchen/s3/x1/coverage_x0eval \
#     slurm/vse_coverage.sh     (one line; --export splits on commas)
set -euo pipefail
source slurm/common.sh
RUN=${RUN:-output/editing/vse/mip360_kitchen/s3/x1/render_x0eval}
S2RUN=${S2RUN:-output/editing/vse/mip360_kitchen/s2/depth_warp}
MODELS=${MODELS:-"fan=$RUN/fan_fit/state.pt chain=$RUN/chain_fit/state.pt"}
S=output/editing/vace/mip360_kitchen/smoke
mkdir -p logs
[ -f "$RUN/targets/H+/index.json" ] || { echo "no stored targets in $RUN/targets"; exit 2; }
MARGS=()
for m in $MODELS; do
  [ -f "${m#*=}" ] || { echo "missing state ${m#*=} (MODELS entry $m)"; exit 2; }
  MARGS+=(--model "$m")
done
$PY gaussian_wrapping/vse_coverage.py coverage -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \
  --run "$RUN" --s2_run "$S2RUN" --hole depth --k_colour render --key_path "$S/path.json" \
  --keyframe "$S/keyframe.png" "${MARGS[@]}" ${OUT:+--out "$OUT"} ${ORBIT_STRIDE:+--orbit_stride "$ORBIT_STRIDE"} \
  ${EXTRA:-}
echo "vse_coverage OK [$(date +%T)]"
