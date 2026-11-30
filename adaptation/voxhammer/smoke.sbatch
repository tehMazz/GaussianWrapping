#!/bin/bash
#SBATCH --job-name=VH_smoke
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/logs/%x_%j.log
# VoxHammer smoke test on assets/example (ours). One A100 64GB, debug QoS (30 min).
# --mem: 160G (README: host RAM can pass 50 GB during inversion; K/V cache kept on the CPU). Up to 480G fits a node.
#
#   cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer
#   sbatch adaptation/smoke.sbatch                                   # TARGET=image (default)
#   sbatch --export=ALL,TARGET=text  adaptation/smoke.sbatch         # text condition ("A boy." -> "A dog.")
#   sbatch --export=ALL,TARGET=qwen  adaptation/smoke.sbatch         # Qwen-Image-Edit stand-in for utils/inpaint.py
#   sbatch --export=ALL,TARGET=flux  adaptation/smoke.sbatch         # upstream FLUX.1-Fill-dev inpaint (utils/inpaint.py)
#
# TARGET=image: upstream inference.py pipeline (via adaptation/run_edit.py: local weights, offline DINOv2,
#   Gaussian PLY + preview) with the shipped assets/example/images/2d_edit.png -> $BG/output/voxhammer/example/smoke_image/
# TARGET=text: same, text condition -> $BG/output/voxhammer/example/smoke_text/ (copies example/render when it is complete,
#   so Blender is skipped; features and voxel mask are recomputed, as upstream always does)
# TARGET=qwen: adaptation/inpaint_qwen.py on 2d_render.png + 2d_mask.png ("A dog.") -> $BG/output/voxhammer/example/smoke_qwen/
# Logged in <out>/: gpu_mem.csv (nvidia-smi every 1 s), time_v.txt (/usr/bin/time -v), stats.json (per step).
set -euo pipefail
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer/adaptation/runtime_env.sh
TARGET=${TARGET:-image}
CYCLES_DEVICE=${CYCLES_DEVICE:-cuda}
cd "$VH"
mkdir -p output/logs

case "$TARGET" in
  image) OUT=$BG/output/voxhammer/example/smoke_image
         CMD=(python adaptation/run_edit.py --output_dir "$OUT" --image_dir assets/example/images
              --input_model assets/example/model.glb --mask_glb assets/example/mask.glb
              --cycles_device "$CYCLES_DEVICE") ;;
  text)  OUT=$BG/output/voxhammer/example/smoke_text
         SRC_RENDER=$BG/output/voxhammer/example/smoke_image/render
         if [ ! -e "$OUT/render/transforms.json" ] && [ -e "$SRC_RENDER/transforms.json" ] && [ -e "$SRC_RENDER/mesh.ply" ]; then
             mkdir -p "$OUT"; cp -r "$SRC_RENDER" "$OUT/render"; echo "reusing renders from $SRC_RENDER"
         fi
         CMD=(python adaptation/run_edit.py --output_dir "$OUT" --is_text
              --source_prompt "A boy." --target_prompt "A dog."
              --input_model assets/example/model.glb --mask_glb assets/example/mask.glb
              --cycles_device "$CYCLES_DEVICE") ;;
  qwen)  OUT=$BG/output/voxhammer/example/smoke_qwen
         export HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub   # Qwen-Image-Edit-2511, read-only
         CMD=(/leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python adaptation/inpaint_qwen.py
              --image_path assets/example/images/2d_render.png --mask_path assets/example/images/2d_mask.png
              --output_dir "$OUT" --prompt "A dog.") ;;
  flux)  OUT=$BG/output/voxhammer/example/smoke_flux   # upstream utils/inpaint.py, FLUX.1-Fill-dev (bf16, offline cache)
         CMD=(python utils/inpaint.py
              --image_path assets/example/images/2d_render.png --mask_path assets/example/images/2d_mask.png
              --output_dir "$OUT" --prompt "A dog.") ;;
  *) echo "unknown TARGET=$TARGET (image|text|qwen|flux)"; exit 2 ;;
esac
mkdir -p "$OUT"

echo "== VoxHammer smoke TARGET=$TARGET job ${SLURM_JOB_ID:-local} on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "python: $(command -v python)  ATTN_BACKEND=$ATTN_BACKEND SPARSE_ATTN_BACKEND=$SPARSE_ATTN_BACKEND HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
echo "cmd: ${CMD[*]}"

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 1000 > "$OUT/gpu_mem.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT   # TMPDIR: per-job dir from runtime_env.sh

T0=$(date +%s)
set +e
/usr/bin/time -v -o "$OUT/time_v.txt" "${CMD[@]}"
RC=$?
set -e
T1=$(date +%s)
kill $SMI 2>/dev/null || true; wait $SMI 2>/dev/null || true

echo "== exit code: $RC   wall: $((T1 - T0)) s"
PEAK=$(awk -F', ' 'NF>=2 && $2+0>m {m=$2+0} END {print m+0}' "$OUT/gpu_mem.csv")
echo "== peak GPU memory used (nvidia-smi, 1 s): ${PEAK} MiB"
grep -E "Maximum resident set size|Elapsed \(wall clock\)" "$OUT/time_v.txt" | sed 's/^\s*/== /' || true
[ -f "$OUT/stats.json" ] && { echo "== stats.json"; cat "$OUT/stats.json"; echo; }
echo "== outputs"; ls -la "$OUT" || true
exit $RC
