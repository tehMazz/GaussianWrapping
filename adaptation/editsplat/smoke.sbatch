#!/bin/bash
#SBATCH --job-name=ES_smoke
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/logs/%x_%j.log
# EditSplat smoke test on kitchen (ours): both modes end to end on 24 of the 244 training views, 1 epoch, eval on
# 8 test views. One A100 64GB, debug QoS (30 min). Expected ~6-8 min per mode (model loading dominates).
#   cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat
#   sbatch adaptation/smoke.sbatch                             # MODES="object global" (default)
#   sbatch --export=ALL,MODES=object,OBJ_MFG_MASK=langsam adaptation/smoke.sbatch   # upstream LangSAM path
# -> $BG/output/editsplat/kitchen/smoke_<mode>/ (same layout as the real edits)
set -uo pipefail
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat/adaptation/edit_common.sh
export EPOCH=${EPOCH:-1} MAX_VIEWS=${MAX_VIEWS:-24} EVAL_MAX_VIEWS=${EVAL_MAX_VIEWS:-8}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "python: $(command -v python)  HF_HUB_OFFLINE=$HF_HUB_OFFLINE  EPOCH=$EPOCH MAX_VIEWS=$MAX_VIEWS"
prepare_input || exit 1
RC=0
for m in ${MODES:-object global}; do
    run_edit "$m" "$BG/output/editsplat/kitchen/smoke_$m" --save_targets_every 4 || RC=$?
    echo "== $m rc=$RC"
done
exit $RC
