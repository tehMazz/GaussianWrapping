#!/bin/bash
#SBATCH --job-name=g7_mergeprobe
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# gen7 merge probe (GLOSSARY.md "merge probe"): why does the generated side look pale / see-through after the merge?
# The same selected Gaussians (<run>/select/gen_gs.npz, completion/union.py) merged with parts of completion_gs.py
# switched off. From the repo root:
#   SCENE=3dovs_blue_sofa K=2 RUNS="mvsam_p1 rvg_p3it" sbatch -A IscrC_P2R-GS slurm/gw_g7_mergeprobe.sh
# VARIANTS (default all three; the full merge is <run>/model of the gen7 chain):
#   norefit  --refit_iters 0                    no colour / opacity refit on the train views
#   nocm     --no_colour_match                  no colour map fitted on the seam band
#   plain    both off: only the GW conversion (3D filter) is left
#   cap      --filter_cap 0.25: the full merge, but a new Gaussian's 3D filter is at most a quarter of its thinnest
#            axis (thin generated Gaussians keep their opacity); capplain = cap + both off; capnorefit = cap, no refit
# -> output/completion/complete_gen7_mergeprobe/NAME/kK/<run>__<variant>/ (a GW model dir with orbit/, orbit_grid.jpg).
# The log line "[INFO] 3D filter on the ... new rows" says how much opacity the conversion alone costs.
set -euo pipefail
source slurm/common.sh
SCENE=${SCENE:?SCENE} K=${K:?K} RUNS=${RUNS:?RUNS}
if [ "$SCENE" = mip360_kitchen ]; then NAME=${NAME:-mip360_kitchen_final}; else NAME=${NAME:-$SCENE}; fi
MODEL=${MODEL:-output/recon/gw_beags_final/$SCENE/beags}
CITER=${CITER:--1}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
G7=${G7:-output/completion/complete_gen7/$NAME/k$K}
OUT=${OUT:-output/completion/complete_gen7_mergeprobe/$NAME/k$K}
VARIANTS=${VARIANTS:-norefit nocm plain}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$} TORCHINDUCTOR_CACHE_DIR=$TMP_ROOT/torchinductor_cache
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" logs
trap 'rm -rf "$TMPDIR"' EXIT

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
FAILED=""
for RUN in $RUNS; do
  [ -f "$G7/$RUN/select/gen_gs.npz" ] || { echo "no $G7/$RUN/select/gen_gs.npz" >&2; FAILED="$FAILED $RUN"; continue; }
  for V in $VARIANTS; do
    case $V in
      norefit) A="--refit_iters 0" ;;
      nocm)    A="--no_colour_match" ;;
      plain)   A="--refit_iters 0 --no_colour_match" ;;
      cap)     A="--filter_cap 0.25" ;;
      capplain) A="--filter_cap 0.25 --refit_iters 0 --no_colour_match" ;;
      capnorefit) A="--filter_cap 0.25 --refit_iters 0" ;;
      *) echo "unknown variant $V" >&2; exit 1 ;;
    esac
    echo "===== $RUN / $V ($(date +%T))"
    # shellcheck disable=SC2086
    ( set -x
      $PY gaussian_wrapping/completion_gs.py -m "$MODEL" --iteration "$CITER" --label "$K" --prep "$PREP" \
          --gen "$G7/$RUN/select" --select given --out "$OUT/${RUN}__$V" --data_device cpu $A ) || FAILED="$FAILED $RUN/$V"
  done
done
[ -z "$FAILED" ] || { echo "[ERROR] failed:$FAILED"; exit 1; }
echo "g7_mergeprobe OK"
