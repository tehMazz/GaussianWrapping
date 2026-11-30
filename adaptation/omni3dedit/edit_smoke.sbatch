#!/bin/bash
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/logs/%x_%j.log
# Smoke test of the official Omni-3DEdit demo for one task: the README inference command for TASK, on the
# shipped demo JSON, with that task's config + checkpoint. The config's test filter picks the JSON out of
# demo/jsons ("demo_add_*", "demo_color_*", "demo_remove_*"):
#   add        -> demo_add_teddy_bear.json   seva_edit_mmdit_add.yaml        omni3dedit_add.ckpt
#   appearance -> demo_color_bear_black.json seva_edit_mmdit_appearance.yaml omni3dedit_apperance.ckpt
#   remove     -> demo_remove_book.json      seva_edit_mmdit_remove.yaml     omni3dedit_remove.ckpt
# Outputs: $BG/output/omni3dedit/demo/smoke_<task>/results/<editing_type>/<scene>_iter_*/<stem>.png ([source | edited], 576^2 each)
# Profile (wall, peak host RSS, peak GPU memory): logs/omni3dedit/smoke_<task>_<job>.{time,gpu}, edit_profile.tsv
#   sbatch --job-name=O3E_smoke_app --export=ALL,TASK=appearance adaptation/edit_smoke.sbatch
#   sbatch --job-name=O3E_smoke_add --export=ALL,TASK=add        adaptation/edit_smoke.sbatch
set -euo pipefail
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/Omni3DEdit/adaptation/edit_common.sh
TASK=${TASK:-appearance}
[ -n "${YAML[$TASK]:-}" ] || { echo "TASK must be add|appearance|remove, got $TASK"; exit 2; }
OUT=$BG/output/omni3dedit/demo/smoke_$TASK
echo "host=$(hostname) job=${SLURM_JOB_ID:-} task=$TASK cfg=${YAML[$TASK]} ckpt=${CKPT[$TASK]} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
rm -rf "$OUT/results"
omni_infer "$TASK" "$REPO/demo/jsons" "$OUT/results" "smoke_$TASK"
find "$OUT/results" -name '*.png' | sort | sed "s|$REPO/||"
echo "O3E_SMOKE_DONE task=$TASK $(date -Is) elapsed=${SECONDS}s"
