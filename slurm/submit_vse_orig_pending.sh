#!/bin/bash
# Submit every s3_orig arm folder that has ARM.txt + inputs but no metrics_fan.json and no queued/running job
# (vo_<arm>), with its ARM.txt flags + the round's common flags, from the frozen snapshot; at most MAXQ (default 2)
# vo_* debug jobs at a time (the FV study uses the other 2). Usage: bash slurm/submit_vse_orig_pending.sh [arm ...]
set -uo pipefail
ROOT=$(pwd)
OUT=output/editing/vse/mip360_kitchen/s3_orig
SNAP=${SNAP:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_orig}
COMMON="--fan_start orig --record_views 10 --warp_eval 1"
ARMS=("$@")
if [ ${#ARMS[@]} -eq 0 ]; then
  for d in "$OUT"/*/; do a=$(basename "$d"); [ -f "$d/ARM.txt" ] && [ -f "$d/inputs_copied" ] && ARMS+=("$a"); done
fi
cd "$SNAP"
for a in "${ARMS[@]}"; do
  [ -f "$ROOT/$OUT/$a/metrics_fan.json" ] && continue
  squeue -u "$USER" -h -o %j | grep -qx "vo_$a" && { echo "$a queued already"; continue; }
  flags=$(cut -d: -f2- "$ROOT/$OUT/$a/ARM.txt")
  while [ "$(squeue -u "$USER" -h -q boost_qos_dbg -o %j | grep -c '^vo_')" -ge ${MAXQ:-2} ] || \
        [ "$(squeue -u "$USER" -h -q boost_qos_dbg | wc -l)" -ge 4 ]; do sleep 30; done
  squeue -u "$USER" -h -o %j | grep -qx "vo_$a" && { echo "$a queued meanwhile"; continue; }
  until jid=$(sbatch --parsable -A IscrC_P2R-GS -J "vo_$a" \
    --export=ALL,STAGE=fan,FROM=fan_fit,RUN=$OUT/$a,EXTRA="$COMMON $flags" slurm/vse_s3.sh); do sleep 60; done
  echo "$(date +%T) $a -> job $jid (pending submitter)" | tee -a "$ROOT/$OUT/jobs.txt"
  sleep 5
done
echo "pending submitter done"
