#!/bin/bash
#SBATCH --job-name=vace_run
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
# GW edit harness, video part, on Mip-NeRF 360 kitchen. Reuses the orbit render and the Qwen keyframe from
# slurm/vace_smoke.sh (output/editing/vace/mip360_kitchen/smoke/{render,keyframe.png}).
#   MODE=orbit  (default): every window over the 260-frame orbit, chained + loop closure (vace_edit.py orbit)
#   MODE=window: one window, frames START..START+FRAMES-1, keyframe kept as frame 0 (vace_edit.py window)
#   MODEL=1.3B|14B (default 1.3B), TAG = output mode name (default <MODE>_<MODEL>), EXTRA = more vace_edit.py flags.
# 1.3B orbit on the debug QoS (default); 14B needs the normal QoS:
#   sbatch --export=ALL,MODE=orbit slurm/vace_run.sh
#   sbatch --qos=normal --time=01:30:00 --export=ALL,MODE=window,MODEL=14B slurm/vace_run.sh
# Output: output/editing/vace/mip360_kitchen/<TAG>/ (see vace_edit.py for the files).
set -euo pipefail
source slurm/common.sh
S=output/editing/vace/mip360_kitchen/smoke
MODE=${MODE:-orbit}
MODEL=${MODEL:-1.3B}
TAG=${TAG:-${MODE}_${MODEL}}
O=output/editing/vace/mip360_kitchen/$TAG
WDIR=/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-$MODEL-diffusers
FRAMES=${FRAMES:-81}
START=${START:-0}
OFF=""; [ "$MODEL" = 14B ] && OFF="--offload"                  # text encoder leaves the GPU after the prompt
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
VID_PROMPT="A kitchen in winter, everything covered in fresh white snow and frost: a wooden table with a LEGO bulldozer \
on a tablecloth, snow on the chairs and the floor, soft cold daylight. The camera slowly orbits around the table."
[ -f "$S/keyframe.png" ] && [ -f "$S/render/render_info.json" ] || { echo "run slurm/vace_smoke.sh first"; exit 2; }
mkdir -p "$O"
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "$O/gpu_mem_$SLURM_JOB_ID.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
COMMON=(--render "$S/render" --model "$WDIR" --frames "$FRAMES" --prompt "$VID_PROMPT" $OFF ${EXTRA:-})
set -x
if [ "$MODE" = orbit ]; then
  $VPY gaussian_wrapping/vace_edit.py orbit "${COMMON[@]}" --out "$O" --keyframe "$S/keyframe.png"
else
  $VPY gaussian_wrapping/vace_edit.py window "${COMMON[@]}" --out "$O" --start "$START" --keyframe "$S/keyframe.png"
fi
set +x
PEAK=$(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$O/gpu_mem_$SLURM_JOB_ID.csv")
echo "peak GPU memory (nvidia-smi): $PEAK MiB"
/usr/bin/free -g | head -2
echo "vace_run $MODE $MODEL OK [$(date +%T)]"
