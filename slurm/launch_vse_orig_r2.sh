#!/bin/bash
# VSE s3_orig round 2 (2026-11-27 night): combinations on the round-1 winner unc1 (--fan_start orig + w1s2 warp targets
# + uncovered pixels held at the original, w_unc 1). One folder per arm: s3_orig/c_<name>/ (ARM.txt, fan_fit/,
# metrics_fan.json, warp_eval_fan/, video/fit_fan_10views.mp4). Same inputs and frozen code as launch_vse_orig.sh.
# Waits until every round-1 arm is submitted, keeps at most MAXQ (default 2) of this user's debug jobs (the FV study
# uses the other 2).   Usage: bash slurm/launch_vse_orig_r2.sh [arm ...]   (ARMS_ONLY=1: list)
set -euo pipefail
ROOT=$(pwd)
BASE=output/editing/vse/mip360_kitchen/s3/x1/render_x0eval
OUT=output/editing/vse/mip360_kitchen/s3_orig
SNAP=${SNAP:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_orig}
COMMON="--fan_start orig --record_views 10 --warp_eval 1"
UNC1="--warp_targets train --w_warp 1 --p_warp 0.3 --warp_stride 2 --warp_seen 1 --warp_uncovered orig --w_unc 1"
declare -A A=(
  [c_unc1_pkey05]="$UNC1 --arc_p_key 0.5"
  [c_unc1_it8k]="$UNC1 --fan_iters_orig 8000 --fan_time_s_orig 1300"
  [c_unc2]="${UNC1% 1} 2"
  [c_unc1_pkey05_it8k]="$UNC1 --arc_p_key 0.5 --fan_iters_orig 8000 --fan_time_s_orig 1300"
)
ORDER=(c_unc1_pkey05 c_unc1_it8k c_unc2 c_unc1_pkey05_it8k)
EXTRA_ARMS=${EXTRA_ARMS:-}                    # "name=flags;name=flags" added after the fixed ones
IFS=';' read -ra XA <<< "$EXTRA_ARMS"
for x in "${XA[@]}"; do [ -n "$x" ] && { A[${x%%=*}]="$UNC1 ${x#*=}"; ORDER+=("${x%%=*}"); }; done
ARMS=("$@")
[ ${#ARMS[@]} -gt 0 ] || ARMS=("${ORDER[@]}")
if [ "${ARMS_ONLY:-0}" = 1 ]; then for a in "${ARMS[@]}"; do echo "$a: ${A[$a]}"; done; exit 0; fi
for a in "${ARMS[@]}"; do
  d=$OUT/$a
  [ -e "$d/inputs_copied" ] && continue
  mkdir -p "$d"
  rsync -a --exclude fan_fit --exclude chain_fit --exclude 'metrics_*.json' --exclude 'gpu_mem_*' \
    --exclude 'warp_eval_*' --exclude 'video*' --exclude 'grid_*' --exclude 'replay*' --exclude 'timing*' \
    --exclude 'arcs/C1' --exclude 'vace/C1' --exclude 'moge/C1' --exclude 'targets/C1' --exclude 'moge/chain_*' \
    --exclude 'args/chain_*' --exclude 'args/vace_vace_chain.txt' --exclude 'arcs/chain_start.json' "$BASE/" "$d/"
  echo "$a: ${A[$a]}" > "$d/ARM.txt"
  date > "$d/inputs_copied"
done
[ "${PREP_ONLY:-0}" = 1 ] && { echo "prepared"; exit 0; }
# wait for round 1: every arm of launch_vse_orig.sh submitted (17 arm lines in jobs.txt)
while [ "$(grep -cE '^[0-9:]+ (base|seed1|x1_|needle_cap|aniso|warp|w1s2|unc|keep|gate)' "$OUT/jobs.txt")" -lt 17 ]; do
  sleep 60; done
cd "$SNAP"
for a in "${ARMS[@]}"; do
  [ -f "$ROOT/$OUT/$a/metrics_fan.json" ] && { echo "$a done already"; continue; }
  while [ "$(squeue -u "$USER" -h -q boost_qos_dbg -o %j | grep -c '^vo_')" -ge ${MAXQ:-2} ]; do sleep 30; done
  until jid=$(sbatch --parsable -A IscrC_P2R-GS -J "vo_$a" \
    --export=ALL,STAGE=fan,FROM=fan_fit,RUN=$OUT/$a,EXTRA="$COMMON ${A[$a]}" slurm/vse_s3.sh); do sleep 60; done
  echo "$(date +%T) $a -> job $jid" | tee -a "$ROOT/$OUT/jobs.txt"
  sleep 5
done
echo "round 2 submitted"
