#!/bin/bash
#SBATCH --job-name=g7_mvsam_all
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --output=logs/%x_%j.out
# gen7 study, MV-SAM3D arm, one object end to end in one job: slurm/gw_g7_mvsam.sh (generation, MV-SAM3D env), then
# slurm/gw_g7_merge.sh (register free -> union -> merge -> render, GW env), then `compare` (mvsam.json: how far
# register.py's solution is from MV-SAM3D's own placement). Each step is its own bash process, so the two envs never
# mix. From the repo root, same variables as the two scripts:
#   SCENE=3dovs_bench K=3 sbatch slurm/gw_g7_mvsam_all.sh
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final RUNS="mvsam_p1 mvsam_p2 mvsam_p3 mvsam_p3i" sbatch slurm/gw_g7_mvsam_all.sh
# ~5 min of loading + ~2 min per run + ~2.5 min of chain per run: 3 runs ~20 min, 5 runs ~30 min.
# A failed generation run has no gen_gs_raw.npz: the chain skips it and the job exits 1 at the end.
set -uo pipefail
export SCENE=${SCENE:?SCENE} K=${K:?K}
export NAME=${NAME:-$SCENE}
export RUNS=${RUNS:-mvsam_p1 mvsam_p2 mvsam_p3}
OUT=output/completion/complete_gen7/$NAME/k$K
PREP=output/completion/complete/$NAME/k$K/prep
mkdir -p logs

bash slurm/gw_g7_mvsam.sh
GEN=$?
DONE=""
for r in $RUNS; do [ -f "$OUT/$r/gen_gs_raw.npz" ] && DONE="$DONE $r"; done
[ -n "$DONE" ] || { echo "[ERROR] no run produced gen_gs_raw.npz"; exit 1; }
RUNS="$DONE" REG_MODE=free bash slurm/gw_g7_merge.sh
MERGE=$?
( source slurm/common.sh
  for r in $DONE; do
    [ -f "$OUT/$r/register.json" ] && $PY gaussian_wrapping/completion/mvsam3d_complete.py compare --run "$OUT/$r" --prep "$PREP" > /dev/null
  done
  $PY gaussian_wrapping/completion/mvsam3d_complete.py summary --out "$OUT" )
echo "[INFO] g7 mvsam all ($NAME k$K): generation exit $GEN, chain exit $MERGE"
exit $(( GEN | MERGE ))
