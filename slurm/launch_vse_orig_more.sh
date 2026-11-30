#!/bin/bash
# More s3_orig arms (same layout as slurm/launch_vse_orig.sh: one folder per arm under
# output/editing/vse/mip360_kitchen/s3_orig/<arm>/, fit + eval + 10-view fit video), given on the command line:
#   bash slurm/launch_vse_orig_more.sh 'pkey05=--arc_p_key 0.5' 'combo=--warp_targets train ...'
# Every arm also gets --fan_start orig --record_views 10 --warp_eval 1. Waits until no other launch_vse_orig*.sh is
# submitting, then feeds the debug QoS (<= 4 jobs; a refused submit is retried). Job ids: s3_orig/jobs.txt.
set -uo pipefail
ROOT=$(pwd)
BASE=output/editing/vse/mip360_kitchen/s3/x1/render_x0eval
OUT=output/editing/vse/mip360_kitchen/s3_orig
SNAP=${SNAP:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_orig}
COMMON="--fan_start orig --record_views 10 --warp_eval 1"
names=(); flags=()
for kv in "$@"; do names+=("${kv%%=*}"); flags+=("${kv#*=}"); done
# wait for the other launchers (they share the 4-job limit)
while pgrep -f 'launch_vse_orig.sh' >/dev/null; do sleep 60; done
[ -d "$SNAP/gaussian_wrapping" ] || { echo "no snapshot $SNAP (run slurm/launch_vse_orig.sh first)"; exit 2; }
if [ "${RESNAP:-0}" = 1 ]; then rsync -a --delete --exclude __pycache__ gaussian_wrapping slurm "$SNAP/"; fi
for i in "${!names[@]}"; do
  a=${names[$i]}; d=$OUT/$a
  [ -e "$d/inputs_copied" ] && continue
  mkdir -p "$d"
  rsync -a --exclude fan_fit --exclude chain_fit --exclude 'metrics_*.json' --exclude 'gpu_mem_*' \
    --exclude 'warp_eval_*' --exclude 'video*' --exclude 'grid_*' --exclude 'replay*' --exclude 'timing*' \
    --exclude 'arcs/C1' --exclude 'vace/C1' --exclude 'moge/C1' --exclude 'targets/C1' --exclude 'moge/chain_*' \
    --exclude 'args/chain_*' --exclude 'args/vace_vace_chain.txt' --exclude 'arcs/chain_start.json' "$BASE/" "$d/"
  echo "$a: ${flags[$i]}" > "$d/ARM.txt"
  date > "$d/inputs_copied"
done
cd "$SNAP"
for i in "${!names[@]}"; do
  a=${names[$i]}
  [ -f "$ROOT/$OUT/$a/metrics_fan.json" ] && { echo "$a done already"; continue; }
  while true; do
    while [ "$(squeue -u "$USER" -h -q boost_qos_dbg -o %j | grep -c '^vo_')" -ge ${MAXQ:-3} ] || [ "$(squeue -u "$USER" -h -q boost_qos_dbg | wc -l)" -ge 4 ]; do sleep 30; done   # own vo_* jobs <= MAXQ, all <= 4 (QoS)
    jid=$(sbatch --parsable -A IscrC_P2R-GS -J "vo_$a" \
      --export=ALL,STAGE=fan,FROM=fan_fit,RUN=$OUT/$a,EXTRA="$COMMON ${flags[$i]}" slurm/vse_s3.sh) && break
    sleep 60
  done
  echo "$(date +%T) $a -> job $jid" | tee -a "$ROOT/$OUT/jobs.txt"
  sleep 5
done
echo "all submitted"
