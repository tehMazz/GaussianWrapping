#!/bin/bash
#SBATCH --job-name=ES_edit
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/logs/%x_%j.log
# EditSplat full kitchen edit (ours), upstream settings: all 244 training views, 10 epochs, 20 DDIM steps, IP2P.
# Normal QoS (no --qos): estimated 25-40 min per mode on one A100 (2 x 244 IP2P edits + 2440 L1+LPIPS steps + loading),
# over the 30 min debug limit. One mode per job:
#   cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat
#   sbatch --export=ALL,MODE=object adaptation/edit.sbatch     # -> $BG/output/editsplat/kitchen/edit_object
#   sbatch --export=ALL,MODE=global adaptation/edit.sbatch     # -> $BG/output/editsplat/kitchen/edit_global
# Variants (written to edit_<mode>_<TAG> when TAG is set):
#   OBJ_MFG_MASK=langsam OBJ_AGT=attn TAG=upstream   (upstream LangSAM mask + attention trimming, no labels)
#   GLOBAL_AGT=attn TAG=attn                         (upstream attention trimming on "winter")
set -uo pipefail
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat/adaptation/edit_common.sh
MODE=${MODE:?set MODE=object or MODE=global}
OUT=$BG/output/editsplat/kitchen/edit_${MODE}${TAG:+_$TAG}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "python: $(command -v python)  HF_HUB_OFFLINE=$HF_HUB_OFFLINE  MODE=$MODE EPOCH=${EPOCH:-10} MAX_VIEWS=${MAX_VIEWS:-0}"
prepare_input || exit 1
run_edit "$MODE" "$OUT"
