#!/bin/bash
#SBATCH --job-name=si_plain
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --output=logs/%x_%j.out
# SI-plain (GLOSSARY section 10; gaussian_wrapping/si_plain.py): ONE key, Qwen-CN key edit, PLAIN VACE from that
# single image (no reprojection; unhooked VACE), four fit arms on the same VACE frames. One job, one scene:
#   setup    copy the key inputs of SRC_KEY + the Qwen-CN comp into $WDIR/k1 (model/masks = symlinks to SRC_KEY's run)
#   moge0    (only with ARC_DEPTH=mogep) MoGe of the Qwen-CN comp
#   arcprep  si_inpaint.py arcprep --reproj none --key_comp: frame 0 = the comp, kept whole; frames 1..40 = removal
#            render with the whole hole marked generate; frozen arc geometry (az 25, el 3.75, radius x1.0625, 41)
#   vace     VACE-1.3B pixels, VACE_FLAGS "--hole depth" (no --pin / --mask_mode hooks), keyframe = the comp
#   vacevid  VACE input / mask / output / fit target per frame -> k1/smoke/vace_inspect/{vace_input_output.mp4,grid}
#   fit      4 arms, same frames, si_inpaint.py fit (frozen v5 recipe, hole-masked removal replay outside the hole):
#              plain_base        no extra flag
#              plain_vadam       --vis_gate 0.1                         (VisibleAdam)
#              plain_keep        --lambda_keep 1 --keep_norm l1         (keep loss)
#              plain_vadam_keep  --vis_gate 0.1 --lambda_keep 1 --keep_norm l1
#   eval     per arm: 8-view grid + orbit video (<arm>/eval/)
#   compare  $WDIR/compare/grid_compare.jpg (photo | removal | key Qwen-CN | 4 arms, key + spread + 2 farthest
#            views), compare.json, orbit_arms.mp4
# Env: SCENE (default mip360_kitchen), SRC_KEY (default g5_inpaint/fps/k1), KEY_COMP (default
#   $SRC_KEY/inp2d/qwencn_photo/comp.png), RUN (default plain), ARC_DEPTH (default mogep = frozen B2), STAGES,
#   ARMS (subset of the 4 tags), DRY=1 (print the stage commands, run setup only).
# Usage: sbatch -A IscrC_P2R-GS slurm/si_plain.sh
set -uo pipefail
SCENE=${SCENE:-mip360_kitchen}
RUN=${RUN:-plain}
source slurm/si_scenes.sh "$SCENE"
source slurm/common.sh
export WDIR=output/editing/fv/$SCENE/g5_inpaint/$RUN PROBE=k1 SEEDS=plane TRAJ=arc
export ARC_DEPTH=${ARC_DEPTH:-mogep}
SRC_KEY=${SRC_KEY:-output/editing/fv/$SCENE/g5_inpaint/fps/k1}
KEY_COMP=${KEY_COMP:-$SRC_KEY/inp2d/qwencn_photo/comp.png}
STAGES=${STAGES:-"setup moge0 arcprep vace vacevid fit eval compare"}
ARMS=${ARMS:-"plain_base plain_vadam plain_keep plain_vadam_keep"}
OUT=$WDIR/$PROBE
IT=${IT:-33000}
mkdir -p logs
arm_flags() {
  case "$1" in
  plain_base) echo "" ;;
  plain_vadam) echo "--vis_gate 0.1" ;;
  plain_keep) echo "--lambda_keep 1 --keep_norm l1" ;;
  plain_vadam_keep) echo "--vis_gate 0.1 --lambda_keep 1 --keep_norm l1" ;;
  *) echo "[si_plain] unknown arm $1" >&2; return 2 ;;
  esac
}
si() {   # si <stage> [VAR=value ...]: one si_run.sh stage with the SI-plain env (DRY=1: print it)
  local st=$1; shift
  if [ -n "${DRY:-}" ]; then echo "[dry] env $* STAGES=$st bash slurm/si_run.sh"; return 0; fi
  env "$@" STAGES="$st" bash slurm/si_run.sh
}
t0=$(date +%s)
DONE_ARMS=""
for st in $STAGES; do
  echo "=== [si_plain] $st [$(date +%T), +$(( $(date +%s) - t0 )) s] $WDIR"
  case "$st" in
  setup) $PY gaussian_wrapping/si_plain.py setup --src_key "$SRC_KEY" --wdir "$WDIR" --probe "$PROBE" \
           --key_comp "$KEY_COMP" || exit 1 ;;
  moge0) [ "$ARC_DEPTH" = mogep ] || { echo "[si_plain] ARC_DEPTH=$ARC_DEPTH: moge0 not needed"; continue; }
         si moge0 MOGE0_EXTRA="--comp $OUT/key_comp.png" || exit 1 ;;
  arcprep) [ -n "${DRY:-}" ] || rm -rf "$OUT/smoke/vace" "$OUT/smoke/vace_inspect"   # new arc frames: old VACE is stale
           si arcprep SMOKE_EXTRA="${SMOKE_EXTRA:-} --reproj none --key_comp $OUT/key_comp.png" || exit 1 ;;
  vace) si vace VACE_FLAGS="--hole depth" || exit 1 ;;
  vacevid) if [ -n "${DRY:-}" ]; then echo "[dry] $PY gaussian_wrapping/si_plain.py vacevid --out $OUT"
           else $PY gaussian_wrapping/si_plain.py vacevid --out "$OUT" || echo "[si_plain] vacevid FAILED (non-fatal)"; fi ;;
  fit) for arm in $ARMS; do
         FL=$(arm_flags "$arm") || exit 2
         if si fit FIT_TAG="$arm" FIT_EXTRA="$FL"; then DONE_ARMS="$DONE_ARMS $arm"
         else echo "[si_plain] LOUD: fit $arm FAILED - skipped"; fi
       done ;;
  eval) for arm in ${DONE_ARMS:-$ARMS}; do
          si eval FIT_TAG="$arm" || echo "[si_plain] LOUD: eval $arm FAILED"
        done ;;
  compare)
    FD=""; for arm in $ARMS; do [ -n "${DRY:-}" ] || [ -e "$WDIR/$arm/state.pt" ] && FD="${FD:+$FD,}$WDIR/$arm"; done
    [ -n "$FD" ] || { echo "[si_plain] no fitted arm - no comparison"; exit 1; }
    CMD=($PY gaussian_wrapping/si_plain.py compare -m "$WDIR/model" --iteration "$IT" --data_device cpu $GARGS
         --fit_dirs "$FD" --out "$WDIR/compare")
    if [ -n "${DRY:-}" ]; then echo "[dry] ${CMD[*]}"; else "${CMD[@]}" || exit 1; fi ;;
  *) echo "[si_plain] unknown stage $st"; exit 2 ;;
  esac
done
echo "si_plain OK [$(date +%T)] total $(( $(date +%s) - t0 )) s -> $WDIR (arms:${DONE_ARMS:- see log})"
