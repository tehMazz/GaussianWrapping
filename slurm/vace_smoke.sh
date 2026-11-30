#!/bin/bash
#SBATCH --job-name=vace_smoke
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --output=logs/%x_%j.out
# GW edit harness smoke (global edit, video model) on Mip-NeRF 360 kitchen. Usage (repo root): sbatch slurm/vace_smoke.sh
#   1. orbit path, 260 frames at 768x512 (make_camera_path.py), GW render RGB + depth (render_path_gw.py)
#   2. Qwen-Image-Edit-2511 keyframe edit of frame 0 (vace_edit.py keyframe)
#   3. Wan2.1-VACE (MODEL, default 1.3B) on frames 0..FRAMES-1 (default 33), three variants:
#        keep = frame 0 kept (keyframe) + GW depth control;  ref = keep + keyframe as reference image;
#        depth = GW depth control only, text prompt only (no keyframe)
# Outputs: output/editing/vace/mip360_kitchen/smoke/{path.json,render/,keyframe.png,keyframe_grid.jpg,w0_<variant>/}
# Steps already done are skipped (delete the file to redo). VARIANTS="keep ref depth" selects variants.
set -euo pipefail
source slurm/common.sh
M=output/recon/gw_beags/mip360_kitchen/train
O=${O:-output/editing/vace/mip360_kitchen/smoke}
W=/leonardo_work/IscrC_EditGS/weights
MODEL=${MODEL:-$W/Wan2.1-VACE-1.3B-diffusers}
FRAMES=${FRAMES:-33}
VARIANTS=${VARIANTS:-keep ref depth}
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
KEY_PROMPT="Turn this into a snowy winter scene: cover the table, the LEGO bulldozer, the floor and the furniture with \
fresh white snow and frost. Keep every object, the layout and the camera view exactly the same."
VID_PROMPT="A kitchen in winter, everything covered in fresh white snow and frost: a wooden table with a LEGO bulldozer \
on a tablecloth, snow on the chairs and the floor, soft cold daylight. The camera slowly orbits around the table."
mkdir -p "$O"
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "$O/gpu_mem_$SLURM_JOB_ID.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
set -x
[ -f "$O/path.json" ] || $PY gaussian_wrapping/make_camera_path.py -m "$M" --mode orbit --frames 260 --elev_amp 6 \
    --width 768 --height 512 --out "$O/path.json"
[ -f "$O/render/render_info.json" ] || $PY gaussian_wrapping/render_path_gw.py -m "$M" --iteration 30000 \
    --path "$O/path.json" --out "$O/render"
[ -f "$O/keyframe.png" ] || $VPY gaussian_wrapping/vace_edit.py keyframe --image "$O/render/rgb/00000.png" \
    --prompt "$KEY_PROMPT" --out "$O/keyframe.png"
for V in $VARIANTS; do
  case $V in
    keep)  EX=(--keyframe "$O/keyframe.png") ;;
    ref)   EX=(--keyframe "$O/keyframe.png" --reference) ;;
    depth) EX=() ;;
  esac
  [ -f "$O/w0_$V/stats.json" ] || $VPY gaussian_wrapping/vace_edit.py window --render "$O/render" --model "$MODEL" \
      --out "$O/w0_$V" --start 0 --frames "$FRAMES" --prompt "$VID_PROMPT" "${EX[@]}" || echo "variant $V FAILED"
done
set +x
PEAK=$(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$O/gpu_mem_$SLURM_JOB_ID.csv")
echo "peak GPU memory (nvidia-smi): $PEAK MiB"
echo "vace_smoke OK [$(date +%T)]"
