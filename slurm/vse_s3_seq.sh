#!/bin/bash
#SBATCH --job-name=vse_s3_seq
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
# VSE smoke S3, sequential variant (docs/vse/VSE_PLAN.md section 6, row S3): key fan H+ / H- / U + one chained arc C+
# from the S2c key, each arc rendered, generated and fitted in turn, VACE-1.3B, Mip-NeRF 360 kitchen. Resumable, two
# debug jobs (gaussian_wrapping/vse_s3_seq.py docstring for the method; slurm/vse_s3.sh is a separate implementation):
#   PART=A  prep + H+ + H- (ends after fit_hm):   ~16 min expected, ~20 min with both fits at their 240 s cap
#   PART=B  U + C+ + eval (starts with render_u,  ~18 min expected, ~23 min with both fits at their cap
#           which runs while the VACE worker loads)
#   PART=ALL everything (longer than one debug job; for a longer QoS)
# Every step is skipped when its done-file exists, so PART=B resubmitted after a short PART=A continues from the
# first missing step (and PART=A again after a timeout resumes the same way). The chain of done-files (= vse_s3_seq.py
# CHAIN) and the env that writes each:
#   prep               GW         copy + validate the S2c key (prep/, moge_key/, key/), held-out baselines
#   render_<a>         GW         arc <a> frames from the current model, K source, masks, gate, requests
#   vace_<a>           qwenedit   VACE window (through the worker, below)
#   moge_<a>           artifixer  MoGe-2 on the 16 accepted VACE frames + 16 original renders
#   fit_<a>            GW         paste-back, D_hat, fit with replay (key x4 + earlier arcs), replay PSNR, held-out
#   eval               GW         S3 pass, replay-drop table, fan / progress grids
# Consecutive GW steps run in ONE process (e.g. fit_hp,render_hm: model + teacher setup ~35 s once).
# VACE worker (VACE_WORKER=1, default): `vace_worker.py` starts in the background at the beginning of the job (only
# when a VACE step of this part is pending), loads VACE-1.3B once (153 s, overlapping the first GW steps) and runs each
# arc's request put in <run>/vace_queue/ (174 s sampling per arc instead of 153 + 174 s); it holds ~15-26 GB on the GPU
# next to the GW fit (~5 GB) and MoGe (~3 GB) on the 64 GB A100. When the worker is not there (VACE_WORKER=0, the GPU
# is in an exclusive compute mode, the worker died or failed the request), the step falls back to one `vace_edit.py
# pixels` process. The worker exits on <queue>/STOP (written on job exit), when this script is gone, or idle 30 min.
# Flags: `vse_s3_seq.py check_args` first (deletes the outputs of the first GW step whose recorded flags differ from this
# EXTRA, and every later step); VACE steps rerun when HOLE / VACE_EXTRA / the prompt changed (args/vace_<a>.txt).
#   HOLE=depth (default) | grey   VACE hole content
#   RUN                           run dir (default output/editing/vse/mip360_kitchen/s3/seq_${HOLE})
#   KEY                           the S2c key run to start from (default output/editing/vse/mip360_kitchen/s2/depth_warp)
#   EXTRA / VACE_EXTRA            more vse_s3_seq.py / vace_edit.py flags
#   FROM                          rerun from this step on (a NAMES entry below)
#   sbatch --export=ALL,PART=A slurm/vse_s3_seq.sh
#   sbatch --export=ALL,PART=B slurm/vse_s3_seq.sh            (after job A, or with --dependency=afterany:<job A>:
#                                                              afterany, not afterok: a timed-out A must still
#                                                              release B, which resumes from A's done-files)
set -euo pipefail
LDP0=${LD_LIBRARY_PATH:-}
source slurm/common.sh
PART=${PART:-A}
HOLE=${HOLE:-depth}
RUN=${RUN:-output/editing/vse/mip360_kitchen/s3/seq_${HOLE}}
KEY=${KEY:-output/editing/vse/mip360_kitchen/s2/depth_warp}
VACE_WORKER=${VACE_WORKER:-1}
M=output/recon/gw_beags/mip360_kitchen/train
S=output/editing/vace/mip360_kitchen/smoke
WDIR=/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
MPY="env LD_LIBRARY_PATH=$LDP0 PYTHONPATH= HF_HUB_OFFLINE=1 /leonardo_scratch/fast/IscrC_EditGS/envs/artifixer/bin/python"
VID_PROMPT="A kitchen in winter, everything covered in fresh white snow and frost: a wooden table with a LEGO bulldozer \
on a tablecloth, snow on the chairs and the floor, soft cold daylight. The camera slowly orbits around the table."
case "$HOLE" in grey|depth) ;; *) echo "HOLE must be grey or depth"; exit 2 ;; esac
ARCS=(hp hm u cp)
CHAIN=(prep/s3_prep.json)
NAMES=(prep)
for a in "${ARCS[@]}"; do
  CHAIN+=("$a/arc/moge_request.json" "$a/vace/stats.json" "$a/moge_arc/done.json" "$a/arc_fit/metrics.json")
  NAMES+=("render_$a" "vace_$a" "moge_$a" "fit_$a")
done
CHAIN+=(metrics.json)
NAMES+=(eval)
case "$PART" in A) STOP=fit_hm ;; B|ALL) STOP=eval ;; *) echo "PART must be A, B or ALL"; exit 2 ;; esac
idx_of() { local i; for i in "${!NAMES[@]}"; do [ "${NAMES[$i]}" = "$1" ] && { echo "$i"; return; }; done; echo -1; }
STOPI=$(idx_of "$STOP")
[ -f "$M/point_cloud/iteration_30000/point_cloud.ply" ] || { echo "missing $M iteration 30000"; exit 2; }
[ -f "$S/path.json" ] && [ -f "$S/keyframe.png" ] || { echo "missing $S/path.json or keyframe.png"; exit 2; }
[ -f "$RUN/prep/s3_prep.json" ] || [ -f "$KEY/key/state.pt" ] || { echo "missing the S2c key $KEY/key/state.pt"; exit 2; }
mkdir -p "$RUN/args" logs
JOB=${SLURM_JOB_ID:-0}
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "$RUN/gpu_mem_${JOB}.csv" &
SMI=$!
Q="$RUN/vace_queue"
WPID=""
cleanup() {
  kill $SMI 2>/dev/null || true
  if [ -n "$WPID" ]; then touch "$Q/STOP"; sleep 3; kill "$WPID" 2>/dev/null || true; fi
}
trap cleanup EXIT
GWS=($PY gaussian_wrapping/vse_s3_seq.py -m "$M" --iteration 30000 --run "$RUN" --hole "$HOLE" --reuse_from "$KEY"
     --key_path "$S/path.json" --keyframe "$S/keyframe.png" ${EXTRA:-})
invalidate_from() {  # invalidate_from I: delete CHAIN[I..]
  local i
  for (( i = $1; i < ${#CHAIN[@]}; i++ )); do
    if [ -f "$RUN/${CHAIN[$i]}" ]; then echo "   remove stale $RUN/${CHAIN[$i]}"; rm -f "$RUN/${CHAIN[$i]}"; fi
  done
}
if [ -n "${FROM:-}" ]; then
  i=$(idx_of "$FROM")
  [ "$i" -ge 0 ] || { echo "FROM must be one of ${NAMES[*]}"; exit 2; }
  echo "== FROM=$FROM: rerun from ${CHAIN[$i]}"
  invalidate_from "$i"
fi
T0=$(date +%s)
echo "== check recorded flags [$(date +%T)]"
"${GWS[@]}" check_args
VNOW="hole=$HOLE model=$WDIR extra=${VACE_EXTRA:-} prompt=$VID_PROMPT"
for (( i = 0; i < ${#NAMES[@]}; i++ )); do
  case "${NAMES[$i]}" in
    vace_*)
      a=${NAMES[$i]#vace_}
      if [ -f "$RUN/${CHAIN[$i]}" ] && { [ ! -f "$RUN/args/vace_$a.txt" ] || [ "$(cat "$RUN/args/vace_$a.txt")" != "$VNOW" ]; }; then
        echo "== VACE flags of $a changed (or not recorded): rerun from ${NAMES[$i]}"
        invalidate_from "$i"
        break
      fi ;;
  esac
done
# the worker loads while the first GW steps run: start it now (after the flag checks) when a VACE step of this part
# is pending
pending_vace=0
for (( i = 0; i <= STOPI; i++ )); do
  case "${NAMES[$i]}" in vace_*) [ -f "$RUN/${CHAIN[$i]}" ] || pending_vace=1 ;; esac
done
CMODE=$(nvidia-smi --query-gpu=compute_mode --format=csv,noheader 2>/dev/null | head -1 || true)
if [ "$VACE_WORKER" = 1 ] && [ "$pending_vace" = 1 ]; then
  if [[ "$CMODE" == *Exclusive* ]]; then
    echo "== GPU compute mode '$CMODE': no VACE worker (one pixels process per arc)"
  else
    rm -rf "$Q"
    mkdir -p "$Q"
    echo "== VACE worker start [$(date +%T)] (log $RUN/vace_worker_${JOB}.log)"
    $VPY gaussian_wrapping/vace_worker.py --queue "$Q" --model "$WDIR" --prompt "$VID_PROMPT" --hole "$HOLE" \
      --parent_pid $$ ${VACE_EXTRA:-} > "$RUN/vace_worker_${JOB}.log" 2>&1 &
    WPID=$!
  fi
fi
timed() {  # timed NAME CMD...: run, append the time to timing.txt
  local name=$1 t
  shift
  echo "== $name start [$(date +%T)]"
  t=$(date +%s)
  "$@"
  echo "$name $(( $(date +%s) - t )) s" | tee -a "$RUN/timing.txt"
}
run_vace() {  # run_vace ARC: through the worker when it is alive, else (or on its failure) one pixels process
  local a=$1
  local req done="$RUN/$1/vace/stats.json"
  req=$(realpath "$RUN/$a/arc/vace_request.json")
  if [ -n "$WPID" ] && kill -0 "$WPID" 2>/dev/null; then
    rm -f "$Q/$a.err"
    printf '{"request": "%s"}\n' "$req" > "$Q/.$a.tmp" && mv "$Q/.$a.tmp" "$Q/$a.json"
    echo "   queued for the VACE worker (pid $WPID)"
    while [ ! -f "$done" ]; do
      if [ -f "$Q/$a.err" ]; then echo "   VACE worker failed on $a:"; cat "$Q/$a.err"; break; fi
      if ! kill -0 "$WPID" 2>/dev/null; then echo "   VACE worker died (log $RUN/vace_worker_${JOB}.log)"; WPID=""; break; fi
      sleep 5
    done
  fi
  if [ ! -f "$done" ]; then
    $VPY gaussian_wrapping/vace_edit.py pixels --request "$req" --model "$WDIR" --prompt "$VID_PROMPT" --hole "$HOLE" \
      ${VACE_EXTRA:-}
  fi
  printf '%s' "$VNOW" > "$RUN/args/vace_$a.txt"
}
BATCH=()
flush() {  # one GW process for the pending consecutive GW steps
  if [ ${#BATCH[@]} -gt 0 ]; then
    local list
    list=$(IFS=,; echo "${BATCH[*]}")
    timed "gw[$list]" "${GWS[@]}" "$list"
    BATCH=()
  fi
}
for (( i = 0; i <= STOPI; i++ )); do
  n=${NAMES[$i]}
  if [ -f "$RUN/${CHAIN[$i]}" ]; then echo "== skip $n (${CHAIN[$i]} exists)"; continue; fi
  case "$n" in
    vace_*) flush; invalidate_from $(( i + 1 )); timed "$n" run_vace "${n#vace_}" ;;
    moge_*) flush; invalidate_from $(( i + 1 )); a=${n#moge_}
            timed "$n" $MPY gaussian_wrapping/vse_moge.py --request "$RUN/$a/arc/moge_request.json" ;;
    *) BATCH+=("$n") ;;
  esac
done
flush
echo "total $(( $(date +%s) - T0 )) s (PART=$PART)" | tee -a "$RUN/timing.txt"
PEAK=$(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$RUN/gpu_mem_${JOB}.csv")
echo "peak GPU memory (nvidia-smi): $PEAK MiB"
$PY - "$RUN" <<'EOF'
import json, os, sys
run = sys.argv[1]
for a in ("hp", "hm", "u", "cp"):
    p = os.path.join(run, a, "arc_fit", "metrics.json")
    if os.path.exists(p):
        m = json.load(open(p))
        print(a, "accepted", len(m["accepted"]), "fit", m["fit"]["iterations"], "its", round(m["fit"]["seconds"]),
              "s; replay PSNR", {s: round(v["psnr_supervised"], 2) for s, v in m["replay"].items()},
              "; excess", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m["excess"].items()})
p = os.path.join(run, "metrics.json")
if os.path.exists(p):
    m = json.load(open(p))
    print("S3 pass:", json.dumps(m["pass"]))
    print("replay drops (dB):", json.dumps(m["replay_drop_db"]))
EOF
echo "vse_s3_seq PART=$PART OK [$(date +%T)]"
