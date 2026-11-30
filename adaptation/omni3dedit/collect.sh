#!/bin/bash
# Export every finished Omni-3DEdit benchmark scene to $IP/benchmark/results/<dataset>/<scene>/omni3dedit/
# (renders/<stem>.png + meta.json). Rerunnable; unfinished scenes are skipped.
#   bash adaptation/collect.sh                 # everything
#   bash adaptation/collect.sh 360-USID carton
set -euo pipefail
cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/Omni3DEdit
export PYTHONDONTWRITEBYTECODE=1
ARGS=()
[ -n "${1:-}" ] && ARGS+=(--dataset "$1")
[ -n "${2:-}" ] && ARGS+=(--scene "$2")
/leonardo_scratch/fast/IscrC_EditGS/envs/omni3dedit_official/bin/python adaptation/bench_collect.py "${ARGS[@]}"
