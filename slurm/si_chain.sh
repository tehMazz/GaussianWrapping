#!/bin/bash
#SBATCH --job-name=si_chain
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
# Scene inpainting after removal (SI, docs/handoff/HANDOFF_SCENE_INPAINT.md): the whole G5 chain in ONE job (each stage is short:
# prep ~40 s, Qwen 5-8 min, smoke_prep ~40 s, VACE ~5 min, fit ~1.5 min, eval ~30 s). Runs the UNCHANGED
# vse_g5_probe.py stages (kitchen-only, hard-coded prompts) - the r0 rerun of HANDOFF_INPAINT 7b/7c.
#   OUT     probe dir (required), e.g. output/editing/fv/mip360_kitchen/g5_inpaint/r0_rerun
#   MODEL IT MASKS KEY  as slurm/g5_probe.sh
#   STAGES  space-separated subset of "prep request qwen compose smoke_prep vace smoke_fit smoke_eval" (default all)
#   FIT_EXTRA  extra smoke_fit flags; FIT_RASTER  RASTER_PATH for the fit stage only (default the stock build:
#              HANDOFF_SCENE_INPAINT rule "train on the stock rasterizer"; depth read-out stages keep full-bracket)
set -euo pipefail
source slurm/common.sh
MODEL=${MODEL:-output/recon/gw_beags_final/mip360_kitchen/beags}
IT=${IT:-33000}
OUT=${OUT:?OUT required}
KEY=${KEY:-}
MASKS=${MASKS:-/leonardo_work/IscrC_EditGS/gabri/datasets/mipnerf360_hd_masks/masks/training/sam2/kitchen/masks}
STAGES=${STAGES:-"prep request qwen compose smoke_prep vace smoke_fit smoke_eval"}
FIT_RASTER=${FIT_RASTER-/leonardo_work/IscrC_EditGS/tmp_amazzucc/stock_raster}
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
WDIR=${WDIR:-/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers}
PROMPT=${PROMPT:-"A wooden kitchen table scene seen from a slowly moving camera. Continue the pink placemat, the grey striped table runner and the wooden table smoothly where the masked region is; no new objects, keep everything else exactly as the frames show it."}
mkdir -p logs "$OUT"
G5="gaussian_wrapping/vse_g5_probe.py"
COMMON=(-m "$MODEL" --iteration "$IT" --out "$OUT" --data_device cpu --masks "$MASKS")
t0=$(date +%s)
for st in $STAGES; do
  echo "=== [si_chain] stage $st [$(date +%T), +$(( $(date +%s) - t0 )) s]"
  case "$st" in
  prep) $PY $G5 prep "${COMMON[@]}" ${KEY:+--key "$KEY"} ;;
  request) $PY $G5 request --out "$OUT" ;;
  qwen)
    # only the no-reference A' arm (the validated winner, HANDOFF_INPAINT 7b); the other two requests are moved
    # aside so qwen_probe-style globbing does not spend 2 x 2.5 min on known failures
    mkdir -p "$OUT/qwen/_skipped"; for r in qg5a qg5b; do [ -e "$OUT/qwen/${r}_request.json" ] && mv -f "$OUT/qwen/${r}_request.json" "$OUT/qwen/_skipped/"; done
    $VPY gaussian_wrapping/vace_edit.py qwen --request "$OUT/qwen/qg5a2_request.json" --prompt "unused fallback" ;;
  compose)
    # compose loops over every form in probe.json; restrict to A' (the skipped arms have no edit)
    $PY - "$OUT" <<'EOF'
import json, sys, os
p = os.path.join(sys.argv[1], "qwen", "probe.json"); d = json.load(open(p)); d["forms"] = ["G5-A2"]; json.dump(d, open(p, "w"), indent=1)
EOF
    $PY $G5 compose --out "$OUT" ;;
  smoke_prep|smoke_eval) $PY $G5 "$st" "${COMMON[@]}" ;;
  smoke_fit) RASTER_PATH="$FIT_RASTER" PYTHONPATH="${FIT_RASTER:+$FIT_RASTER:}$PYTHONPATH" \
               $PY $G5 smoke_fit "${COMMON[@]}" ${FIT_EXTRA:-} ;;
  vace) $VPY gaussian_wrapping/vace_edit.py pixels --request "$OUT/smoke/vace_request.json" --model "$WDIR" \
          --prompt "$PROMPT" --hole depth --pin x0 --pin_cells group --mask_mode group ${VACE_EXTRA:-} ;;
  *) echo "[si_chain] unknown stage $st"; exit 2 ;;
  esac
done
echo "si_chain OK [$(date +%T)] total $(( $(date +%s) - t0 )) s -> $OUT"
