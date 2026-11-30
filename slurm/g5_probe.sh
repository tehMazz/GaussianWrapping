#!/bin/bash
#SBATCH --job-name=g5_probe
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
# G5 key-only removal-inpainting probe, prep stage (G5 probe / replies 45-47 / HANDOFF_INPAINT section 7;
# GLOSSARY.md section 9 "G5 probe"): renders the kitchen removal state at an auto-chosen key view, builds the
# hole / K-obs split from the observed-background edit lobe (computed on FULL G0 — section 1.3's occlusion rule)
# and the warped keep colours, and writes keep_rgb + the titled grids under OUT. No fitting here; the Qwen A/B
# runs afterwards through vse_g5_probe.py request + slurm/qwen_probe.sh, compose on the login node.
#   MODEL  the removal-state model dir (default output/recon/gw_beags_final/mip360_kitchen/beags)
#   IT     model iteration (default 33000)
#   OUT    probe dir (default output/editing/fv/mip360_kitchen/g5_probe)
#   KEY    key-view image-name substring (default empty = auto: 3 rendered candidates, largest silhouette wins)
#   REF    reference-view substring (default empty = auto: small-hole view nearest the key, >= 10 deg away)
#   MASKS  sam2 mask dir (default the kitchen training masks)
#   EXTRA  more vse_g5_probe.py prep flags (e.g. "--residue_mode stats --g5_s_hi 0.3")
#   STAGE  prep (default) | smoke_prep | vace | smoke_fit | smoke_eval  — the arc+fit SMOKE stages (reply 53;
#          GLOSSARY.md section 9 "G5 smoke"). smoke_prep/smoke_fit/smoke_eval run vse_g5_probe.py in the GW env;
#          vace runs the smoke's vace_request.json through vace_edit.py pixels in the qwenedit env with the
#          x0-pin on the K cells (--pin x0 --pin_cells group --mask_mode group, the qwen_probe.sh-style request
#          CLI; reply 53 must-have 2). PROMPT overrides the vace stage's continuation prompt.
# Usage (repo root):
#   sbatch slurm/g5_probe.sh
#   sbatch --export=ALL,KEY=DSCF0707,EXTRA="--g5_s_hi 0.30" slurm/g5_probe.sh
#   sbatch --export=ALL,STAGE=smoke_prep slurm/g5_probe.sh    # then STAGE=vace, smoke_fit, smoke_eval in order
set -euo pipefail
source slurm/common.sh
MODEL=${MODEL:-output/recon/gw_beags_final/mip360_kitchen/beags}
IT=${IT:-33000}
OUT=${OUT:-output/editing/fv/mip360_kitchen/g5_probe}
KEY=${KEY:-}
REF=${REF:-}
STAGE=${STAGE:-prep}
MASKS=${MASKS:-/leonardo_work/IscrC_EditGS/gabri/datasets/mipnerf360_hd_masks/masks/training/sam2/kitchen/masks}
mkdir -p logs
# loud refusals before any GPU time (CLAUDE.md: verify assets first; the labels must have been checked by eye)
for f in "$MODEL/cfg_args" "$MODEL/point_cloud/iteration_$IT/labels.pt" \
         "$(dirname "$MODEL")/renders_labels_$IT"; do
  [ -e "$f" ] || { echo "[g5_probe] missing $f: not a verified removal state (model + labels + label renders) - refusing"; exit 2; }
done
[ -d "$MASKS" ] || { echo "[g5_probe] masks dir $MASKS missing - refusing"; exit 2; }
case "$STAGE" in
prep)
  set -x
  $PY gaussian_wrapping/vse_g5_probe.py prep -m "$MODEL" --iteration "$IT" --out "$OUT" --data_device cpu \
      --masks "$MASKS" ${KEY:+--key "$KEY"} ${REF:+--ref "$REF"} ${EXTRA:-}
  set +x
  echo "g5_probe prep OK [$(date +%T)]  (next: python gaussian_wrapping/vse_g5_probe.py request --out $OUT)"
  ;;
smoke_prep|smoke_fit|smoke_eval)
  set -x
  $PY gaussian_wrapping/vse_g5_probe.py "$STAGE" -m "$MODEL" --iteration "$IT" --out "$OUT" --data_device cpu \
      --masks "$MASKS" ${EXTRA:-}
  set +x
  echo "g5_probe $STAGE OK [$(date +%T)]"
  ;;
vace)
  # the smoke's VACE pixels window (reply 53 must-have 2): mask = G only, hole = depth (plane-filled removal D),
  # x0-pin on the K cells via the cls maps smoke_prep wrote (request extra cls_dir; vace_probe contract)
  VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
       HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub
       /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
  WDIR=${WDIR:-/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers}
  RQ="$OUT/smoke/vace_request.json"
  [ -e "$RQ" ] || { echo "[g5_probe] $RQ missing: run STAGE=smoke_prep first - refusing"; exit 2; }
  PROMPT=${PROMPT:-"A wooden kitchen table scene seen from a slowly moving camera. Continue the pink placemat, the grey striped table runner and the wooden table smoothly where the masked region is; no new objects, keep everything else exactly as the frames show it."}
  set -x
  $VPY gaussian_wrapping/vace_edit.py pixels --request "$RQ" --model "$WDIR" --prompt "$PROMPT" \
      --hole depth --pin x0 --pin_cells group --mask_mode group ${VACE_EXTRA:-}
  set +x
  echo "g5_probe vace OK [$(date +%T)]  (next: sbatch --export=ALL,STAGE=smoke_fit,OUT=$OUT slurm/g5_probe.sh)"
  ;;
*)
  echo "[g5_probe] unknown STAGE '$STAGE' (prep | smoke_prep | vace | smoke_fit | smoke_eval) - refusing"; exit 2
  ;;
esac
