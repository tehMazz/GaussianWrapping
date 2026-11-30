#!/bin/bash
#SBATCH --job-name=reel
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
# Showcase-reel renders: ONE configurable `gaussian_wrapping/vse_reel.py orbit` call (per-state orbit mp4s +
# side-by-side pair mp4s; captions / final assembly happen later on the CPU). One job per model dir - a state only
# loads on the model it was fitted from (the G5 smoke state needs gw_beags_final/mip360_kitchen/beags at 33000).
#   MODEL     model dir                 (default output/recon/gw_beags/mip360_kitchen/train)
#   IT        model iteration           (default 30000)
#   KEY_PATH  orbit path.json           (default output/editing/vace/mip360_kitchen/smoke/path.json, 260 frames)
#   STATES    (required) "label=path/to/state.pt,label2=..."
#   PAIRS     "a|b,c|d" side-by-side mp4s (labels from STATES; empty = none)
#   OUT       (required) output dir, e.g. output/figures/reel/mip360_kitchen/main
#   STRIDE    every n-th path frame     (default 2)
#   SIZE      WxH render size           (default empty = the path's size)
#   FPS       default 16                EXTRA  more vse_reel.py flags
# Usage (repo root; env-prefix form - STATES/PAIRS carry commas, which --export=ALL,STATES=... would split):
#   STATES="fv0=output/editing/fv/mip360_kitchen/fv0/state.pt" \
#       OUT=output/figures/reel/mip360_kitchen/main sbatch slurm/reel.sh
set -euo pipefail
source slurm/common.sh
MODEL=${MODEL:-output/recon/gw_beags/mip360_kitchen/train}
IT=${IT:-30000}
KEY_PATH=${KEY_PATH:-output/editing/vace/mip360_kitchen/smoke/path.json}
STATES=${STATES:-}
PAIRS=${PAIRS:-}
OUT=${OUT:-}
STRIDE=${STRIDE:-2}
# loud refusals before any GPU time (vse_reel.py re-checks the state files themselves)
[ -n "$STATES" ] || { echo "[reel] set STATES=label=path/to/state.pt,... - refusing"; exit 2; }
[ -n "$OUT" ] || { echo "[reel] set OUT=<output dir> (output/figures/reel/<scene>/<tag>) - refusing"; exit 2; }
[ -f "$MODEL/cfg_args" ] || { echo "[reel] $MODEL/cfg_args missing - not a model dir - refusing"; exit 2; }
has_iter "$MODEL" "$IT" || { echo "[reel] $MODEL has no iteration $IT - refusing"; exit 2; }
[ -f "$KEY_PATH" ] || { echo "[reel] key path $KEY_PATH missing - refusing"; exit 2; }
mkdir -p logs "$OUT"
set -x
$PY gaussian_wrapping/vse_reel.py orbit -m "$MODEL" --iteration "$IT" --key_path "$KEY_PATH" \
    --states "$STATES" ${PAIRS:+--pairs "$PAIRS"} --out "$OUT" --stride "$STRIDE" \
    ${SIZE:+--size "$SIZE"} ${FPS:+--fps "$FPS"} --data_device cpu ${EXTRA:-}
set +x
echo "reel OK [$(date +%T)] -> $OUT"
