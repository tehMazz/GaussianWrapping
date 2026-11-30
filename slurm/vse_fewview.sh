#!/bin/bash
#SBATCH --job-name=vse_fv
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --output=logs/%x_%j.out
# FV study (docs/vse/fewview_plan.md sections 2-3): per arm one few-view fit on the kitchen GT arc
# (gaussian_wrapping/vse_fewview.py) + its eval (gaussian_wrapping/fv_eval.py). Every arm writes the shared split,
# masses, before/after snapshots, state.pt, metrics.json, the grids and the 10-view 0->ITERS fit replay video under
# $OUT/<arm>. A 3000-it fit is ~2.5-4 min, so several arms fit in one debug job.
#   ARM        (required) one of fv0 fv1_dc fv1_frozen fv2 fv3 fv4 fv5 fv6, or a comma list run sequentially
#   OUT        default output/editing/fv/mip360_kitchen      ITERS     default 3000
#   PROGRESS   default 150 (a video frame every this many iterations)
#   FIT_VIEWS  default 10 (views in the replay grid)
#   EXTRA      extra vse_fewview.py flags            FORCE=1   rerun an arm whose state.pt exists
#              (without FORCE an arm is skipped only when its recorded ITERS/PROGRESS/FIT_VIEWS/EXTRA knobs match)
#   TAG        run-dir suffix: each arm runs in $OUT/<arm>_$TAG (give every value of an EXTRA sweep its own TAG,
#              or the second value reuses the first value's dir and is skipped by the state.pt guard)
#   EVAL_EXTRA extra fv_eval.py flags (a flag both scripts read, e.g. --teacher_scale, goes in EXTRA AND here)
#   ARM=fv0 ITERS=600 sbatch slurm/vse_fewview.sh                     # smoke
#   ARM=fv0,fv1_dc,fv2 sbatch slurm/vse_fewview.sh                    # several arms in one job (env-prefix form:
#       sbatch --export=ALL,ARM=fv0,fv1_dc would split the comma list into separate variables)
set -euo pipefail
source slurm/common.sh
ARM=${ARM:-}
OUT=${OUT:-output/editing/fv/mip360_kitchen}
[ -n "$ARM" ] || { echo "set ARM (fv0 fv1_dc fv1_frozen fv2 fv3 fv4 fv5 fv6; comma list ok)"; exit 2; }
M=output/recon/gw_beags/mip360_kitchen/train
S=output/editing/vace/mip360_kitchen/smoke
[ -f "$M/point_cloud/iteration_30000/point_cloud.ply" ] || { echo "missing $M iteration 30000"; exit 2; }
[ -f "$S/path.json" ] || { echo "missing the key path $S/path.json"; exit 2; }
mkdir -p "$OUT" logs
T0=$(date +%s)
STOP_AT=$(( T0 + 27 * 60 ))                      # fits + evals must end by then (30 min job)
timed() {  # timed NAME CMD...
  local name=$1 t
  shift
  echo "== $name start [$(date +%T)]"
  t=$(date +%s)
  "$@"
  echo "$name $(( $(date +%s) - t )) s" | tee -a "$OUT/timing.txt"
}
KNOBS="ITERS=${ITERS:-3000} PROGRESS=${PROGRESS:-150} FIT_VIEWS=${FIT_VIEWS:-10} EXTRA=${EXTRA:-}"
IFS=',' read -ra ARMS <<< "$ARM"
for a in "${ARMS[@]}"; do
  a=${a// /}
  [ -n "$a" ] || continue
  RUN="$OUT/$a${TAG:+_$TAG}"
  # skip only a finished arm whose recorded knobs match this job's (vse_s3.sh check_args convention: a resubmit
  # with different ITERS/PROGRESS/FIT_VIEWS/EXTRA reruns the arm instead of silently keeping the stale fit)
  if [ -f "$RUN/state.pt" ] && [ "${FORCE:-0}" != 1 ]; then
    if [ "$(cat "$RUN/args/knobs.txt" 2>/dev/null)" = "$KNOBS" ]; then
      echo "== skip $a (state.pt exists, knobs match; FORCE=1 reruns)"; continue
    fi
    echo "== rerun $a: knobs changed [$(cat "$RUN/args/knobs.txt" 2>/dev/null || echo none)] -> [$KNOBS]"
  fi
  # fit budget: the driver's pre-fit work (ctx + masses renders) and the whole eval (2x renders of every camera,
  # LPIPS, attribution hybrids, grids) run OUTSIDE --fv_time_limit, so 600 s are reserved for them per arm
  TL=$(( STOP_AT - $(date +%s) - 600 ))
  if [ "$TL" -lt 120 ]; then echo "== skip $a: only $TL s left for its fit"; continue; fi
  timed "fit_$a" $PY gaussian_wrapping/vse_fewview.py -m "$M" --iteration 30000 --fv_arm "$a" --fv_out "$OUT" \
    --key_path "$S/path.json" --fv_iters "${ITERS:-3000}" --fv_progress_every "${PROGRESS:-150}" \
    --fv_views "${FIT_VIEWS:-10}" --fv_time_limit "$TL" ${TAG:+--fv_tag "$TAG"} ${EXTRA:-}
  mkdir -p "$RUN/args" && printf '%s' "$KNOBS" > "$RUN/args/knobs.txt"
  timed "eval_$a" $PY gaussian_wrapping/fv_eval.py -m "$M" --iteration 30000 --run "$RUN" --key_path "$S/path.json" \
    ${EVAL_EXTRA:-}
done
$PY - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
r = lambda x, nd: None if x is None else round(x, nd)
print("FV headline (per-set dPSNR vs G0 mean/worst + V_train PSNR vs GT):")
for arm in sorted(os.listdir(out)):
    p = os.path.join(out, arm, "metrics.json")
    if not os.path.isfile(p):
        continue
    m = json.load(open(p))
    row = {"train_psnr_vs_gt": r(m["sets"]["train"]["vs_gt"]["psnr_mean"], 2)}
    for s in ("near", "unseen_train", "test"):
        v = m["sets"].get(s, {}).get("vs_g0", {})
        row[s] = (r(v.get("dpsnr_mean"), 3), r(v.get("dpsnr_worst"), 3))
    print(f"  {arm} ({m.get('iters')} its): {json.dumps(row)}")
EOF
echo "vse_fewview ARM=$ARM OK, total $(( $(date +%s) - T0 )) s [$(date +%T)]"
