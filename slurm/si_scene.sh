#!/bin/bash
#SBATCH --job-name=si_scene
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --output=logs/%x_%j.out
# SI frozen pipeline, ONE scene end to end (docs/handoff/HANDOFF_SCENE_INPAINT.md; GLOSSARY section 10). Steps:
#   keys   CPU key plan (si_inpaint.py keys, KEY_MODE fps default since 2026-11-30 02:20): key 1 = largest mask;
#          then farthest-point sampling over camera directions (spread >= 120: 4 keys, >= 90: 3, >= 45: 2)
#          (>= 90 deg: 3, 45-90: 2, < 45: 1 key and the trajectory runs through real training poses)
#   clean  U-vote residue pre-clean (vote 0.6, dilation auto 15/41 px)
#   per key: prep (K-obs from up to 16 photos within 140 deg) -> Qwen single-image removal -> mean colour shift
#          (ctransfer: Qwen drift measured outside the hole) -> same-view-gated
#          composite -> MoGe(composite) -> arcprep (arm B2 depth: MoGe shape, Poisson, border pinned) -> VACE-1.3B
#          (a key whose composite fails the gate is skipped, loudly)
#   fit    joint fit over every surviving key (FV bundle, hole-masked replay, k_obs_hold 0.05, keys_hold 0.05)
#   eval   8-view grid + orbit video;  bench (if BENCH_DS set) GT test renders into $IP/benchmark/results
#   REUSE=1  keep an existing clean and existing keys (Qwen + composite + MoGe); redo arcprep, VACE, fit
# Usage: SCENE=usid_carton [RUN=final] [BENCH_DS=360-USID BENCH_SCENE=carton] sbatch -A IscrC_P2R-GS slurm/si_scene.sh
set -uo pipefail
LDP0=${LD_LIBRARY_PATH:-}
SCENE=${SCENE:?SCENE required}
RUN=${RUN:-final}
source slurm/si_scenes.sh "$SCENE"
source slurm/common.sh
export WDIR=output/editing/fv/$SCENE/g5_inpaint/$RUN
mkdir -p "$WDIR" logs
SRC_EXTRA=$(echo "${PREP_EXTRA:-}" | sed -E 's/--ref [^ ]+//')   # the scene's source-angle flags, without --ref
PLAN=$($PY gaussian_wrapping/si_inpaint.py keys --mode "${KEY_MODE:-fps}" --model "$MODEL" --masks "$MASKS" | tail -1)
echo "[si_scene] $SCENE plan: $PLAN"
echo "$PLAN" > "$WDIR/key_plan.json"
KEYS=$(python3 -c "import json,sys;print(' '.join(json.loads(sys.argv[1])['keys']))" "$PLAN")
TRAJ=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['traj'])" "$PLAN")
export TRAJ ARC_DEPTH=mogep
if [ -n "${REUSE:-}" ] && [ -e "$WDIR/model/point_cloud/iteration_33000/labels.pt" ]; then
  echo "[si_scene] REUSE: clean exists, skipped"
else
  STAGES="clean" bash slurm/si_run.sh || { echo "[si_scene] clean FAILED"; exit 1; }
fi
PROBES=""; i=0
for K in $KEYS; do
  i=$((i + 1))
  KST="prep request qwen ctransfer compose moge0 arcprep vace"
  if [ -n "${REUSE:-}" ] && [ -e "$WDIR/k$i/moge0/comp.npy" ] && [ -e "$WDIR/k$i/qwen/qg5a2/ctransfer.json" ]; then
    KST="arcprep vace"; echo "[si_scene] REUSE: key k$i Qwen/compose/MoGe kept, redoing $KST"
  fi
  if PROBE=k$i KEY=$K PREP_EXTRA="--ref $K --n_sources 16 --src_min_deg 1 --src_max_deg 140 $SRC_EXTRA" \
     STAGES="$KST" bash slurm/si_run.sh; then
    PROBES="${PROBES:+$PROBES,}k$i"
  else
    echo "[si_scene] LOUD: key $K (k$i) FAILED (gate or stage error) - skipped"
  fi
done
[ -n "$PROBES" ] || { echo "[si_scene] no key survived - nothing to fit"; exit 1; }
echo "[si_scene] fitting probes $PROBES"
# forward-facing captures (trajectory through real poses): VACE-generated pixels get weight 0 in the fit (on
# spinnerf_2 / spinnerf_book / llff_horns they re-created a dark object-shaped ghost; the poses add no new view)
[ "$TRAJ" = train ] && export FIT_EXTRA="${FIT_EXTRA:-} --arc_g_weight 0"
FIT_PROBES=$PROBES FIT_TAG=fit_final STAGES="fit eval" bash slurm/si_run.sh || exit 1
if [ -n "${BENCH_DS:-}" ]; then
  FIT_TAG=fit_final STAGES="bench" bash slurm/si_run.sh || echo "[si_scene] bench renders FAILED"
fi
echo "si_scene OK $SCENE probes=$PROBES [$(date +%T)]"
