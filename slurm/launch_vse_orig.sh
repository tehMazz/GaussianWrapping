#!/bin/bash
# VSE S3 fan-only round (2026-11-27): every fan-fit arm tried so far (X1, batch 1, rung 2, uncovered anchoring,
# keep-loss / VisibleAdam), rerun with --fan_start orig (ONE fit from the original GW, no separate S2 key fit), each
# in its own folder output/editing/vse/mip360_kitchen/s3_orig/<arm>/ with
#   fan_fit/ (state, metrics), metrics_fan.json, warp_eval_fan/ (far covered PSNR / glitter), and
#   video/fit_fan_10views.mp4 = the fit itself recorded (--record_views 10): original GW -> the arm's final state.
# Inputs (VACE arcs, MoGe, targets) are copied from s3/x1/render_x0eval (the final S3 run; VACE is not rerun).
# Jobs run from a frozen code copy (SNAP) and are fed into the debug QoS (max 4 jobs per user).
# Usage (repo root):  bash slurm/launch_vse_orig.sh [arm ...]      (no args: every arm; ARMS_ONLY=1 lists them)
set -euo pipefail
ROOT=$(pwd)
BASE=output/editing/vse/mip360_kitchen/s3/x1/render_x0eval
OUT=output/editing/vse/mip360_kitchen/s3_orig
SNAP=${SNAP:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_orig}
COMMON="--fan_start orig --record_views 10 --warp_eval 1"
X1="--extent_veto_sigma 2 --extent_veto_views 2 --extent_veto_final 1"
W1S2="--warp_targets train --w_warp 1 --p_warp 0.3 --warp_stride 2 --warp_seen 1"
declare -A A=(
  [base]=""
  [seed1]="--seed 1"
  [x1_d0]="$X1 --x1_teacher d0"
  [x1_edit]="$X1 --x1_teacher edit"
  [x1_km1]="$X1 --x1_teacher edit --x1_key_mass 1.0"
  [x1_km025]="$X1 --x1_teacher edit --x1_key_mass 0.25"
  [needle_cap]="--birth_ratio_max 5 --resplit_grace 300"
  [aniso]="--lambda_aniso 1 --aniso_prune 1"
  [warp025_s4]="--warp_targets train --w_warp 0.25 --p_warp 0.2 --warp_stride 4"
  [warp1_s4]="--warp_targets train --w_warp 1 --p_warp 0.3 --warp_stride 4"
  [w1s2]="$W1S2"
  [unc05]="$W1S2 --warp_uncovered orig --w_unc 0.5"
  [unc1]="$W1S2 --warp_uncovered orig --w_unc 1"
  [keep1]="$W1S2 --lambda_keep 1"
  [keep10]="$W1S2 --lambda_keep 10"
  [gate01]="$W1S2 --vis_gate 0.1"
  [keep1_gate01]="$W1S2 --lambda_keep 1 --vis_gate 0.1"
)
ORDER=(base unc05 w1s2 keep1 seed1 unc1 warp1_s4 warp025_s4 gate01 keep10 keep1_gate01 aniso needle_cap
       x1_edit x1_km025 x1_km1 x1_d0)
ARMS=("$@")
[ ${#ARMS[@]} -gt 0 ] || ARMS=("${ORDER[@]}")
if [ "${ARMS_ONLY:-0}" = 1 ]; then for a in "${ARMS[@]}"; do echo "$a: ${A[$a]}"; done; exit 0; fi
for a in "${ARMS[@]}"; do [ -n "${A[$a]+x}" ] || { echo "unknown arm $a"; exit 2; }; done
# frozen code
mkdir -p "$SNAP"
rsync -a --delete --exclude __pycache__ gaussian_wrapping slurm "$SNAP/"
ln -sfn "$ROOT/output" "$SNAP/output"; ln -sfn "$ROOT/logs" "$SNAP/logs"
# run dirs: the fan inputs of the final S3 run (no fit, no chain, no eval)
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
# feed the debug QoS (max 4 jobs); log the job ids
cd "$SNAP"
for a in "${ARMS[@]}"; do
  while [ "$(squeue -u "$USER" -h -q boost_qos_dbg -o %j | grep -c '^vo_')" -ge ${MAXQ:-3} ] || [ "$(squeue -u "$USER" -h -q boost_qos_dbg | wc -l)" -ge 4 ]; do sleep 30; done   # own vo_* jobs <= MAXQ, all <= 4 (QoS)
  [ -f "$ROOT/$OUT/$a/metrics_fan.json" ] && { echo "$a done already"; continue; }
  until jid=$(sbatch --parsable -A IscrC_P2R-GS -J "vo_$a" \
    --export=ALL,STAGE=fan,FROM=fan_fit,RUN=$OUT/$a,EXTRA="$COMMON ${A[$a]}" slurm/vse_s3.sh); do sleep 60; done
  echo "$(date +%T) $a -> job $jid" | tee -a "$ROOT/$OUT/jobs.txt"
  sleep 5
done
echo "all submitted"
