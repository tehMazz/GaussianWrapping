#!/usr/bin/env bash
# Final base model (GLOSSARY "gw_beags_final"): v2 (slurm/launch_v2_gsa.sh with GSA_ARGS="") on the STOCK rasterizer,
# plus the MoGe normal prior on the scenes whose COLMAP triangulation angle is low.
# Stock, not the installed full-bracket build: training with full bracket drops spinnerf_7 30k PSNR 23.37 -> 19.95 and
# is 64 % slower (gw_beags_v2_stock vs gw_beags_v2_fb, 2026-11-26). RASTER_PATH puts the stock .so copies first.
# Per scene, output/recon/mono_prior/gates.json (slurm/mono_prior_gate.sh) decides:
#   gate ON : MoGe priors (slurm/mono_prior_prepare.sh, submitted first if output/recon/mono_prior/<name>/moge2 is missing;
#             training waits for it) + "--mono_prior_dir ... --mono_prior_config normal"
#   gate off: plain v2
# Dry run by default; SUBMIT=1 submits.   Usage: [SUBMIT=1] bash slurm/launch_final.sh [name ...]  (no names = all)
set -euo pipefail
export METHOD=${METHOD:-recon/gw_beags_final}
export RASTER_PATH=${RASTER_PATH-/leonardo_work/IscrC_EditGS/tmp_amazzucc/stock_raster}
[ -z "$RASTER_PATH" ] || [ -f "$RASTER_PATH/diff_gaussian_rasterization_ours_beags/_C.cpython-39-x86_64-linux-gnu.so" ] || \
  { echo "no stock rasterizer in $RASTER_PATH" >&2; exit 2; }
GATES=${GATES:-output/recon/mono_prior/gates.json}
[ -f "$GATES" ] || { echo "no $GATES: sbatch slurm/mono_prior_gate.sh first" >&2; exit 2; }
mapfile -t rows < <(python3 - "$GATES" "$@" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))["scenes"]
for n in sorted(g):
    if len(sys.argv) > 2 and n not in sys.argv[2:]:
        continue
    print(n, int(g[n]["on"]), g[n]["angle_deg"])
PY
)
for row in "${rows[@]}"; do
  read -r name on ang <<< "$row"
  dep=""; gsa=""
  if [ "$on" = 1 ]; then
    dir=output/recon/mono_prior/$name/moge2
    gsa="--mono_prior_dir $dir --mono_prior_config normal"
    queued=$(squeue -u "$USER" -h -n "mono_$name" -o %i | head -1)
    if [ ! -f "$dir/stats.json" ] && [ -n "$queued" ]; then
      dep="afterok:$queued"                                  # a prep job for this scene is already queued
    elif [ ! -f "$dir/stats.json" ]; then
      if [ "${SUBMIT:-0}" = 1 ]; then
        pid=$(sbatch --parsable --qos=normal -A "${ACCOUNT:-IscrC_P2R-GS}" -J "mono_$name" slurm/mono_prior_prepare.sh "$name")
        dep="afterok:$pid"
      else
        echo "sbatch -A ${ACCOUNT:-IscrC_P2R-GS} -J mono_$name slurm/mono_prior_prepare.sh $name"; dep="afterok:<prep>"
      fi
    fi
  fi
  echo "# $name  angle $ang deg  mono $([ "$on" = 1 ] && echo ON || echo off)${dep:+  after $dep}"
  SBATCH_DEPENDENCY=$dep GSA_ARGS="$gsa" bash slurm/launch_v2_gsa.sh "$name" 2>&1 | grep -E "sbatch|Submitted|skip|submit"
done
