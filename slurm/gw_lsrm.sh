#!/bin/bash
#SBATCH --job-name=gw_lsrm
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.out
# LSRM arm of the object-completion comparison (GWBEAGS.md, "LSRM arm"): per --cond, prepare -> run -> export with
# gaussian_wrapping/completion/lsrm_complete.py in the LSRM env. From the repo root:
#   sbatch slurm/gw_lsrm.sh                                  (kitchen k1, all three conds)
#   SCENE=mip360_kitchen K=1 CONDS="gw" sbatch slurm/gw_lsrm.sh
# PREP (default output/completion/complete/SCENE/kK/prep) is completion_prepare.py's output. OUT (default
# output/completion/complete_lsrm/SCENE/kK) gets gen (cond gw), gen_photo_sil, gen_photo_vis, like Pixal3D's.
# Time: the GSO example (16 in, 12 out) took 5.3 min on an A100 incl. model load; 8 in / 8 out per cond ~4-5 min,
# so 3 conds ~15 min + checkpoint paging: fits the 30 min debug QoS. If one cond overruns, rerun the rest with CONDS.
set -eo pipefail
ROOT=$(pwd)
SCENE=${SCENE:-mip360_kitchen}
K=${K:-1}
PREP=${PREP:-output/completion/complete/$SCENE/k$K/prep}
OUT=${OUT:-output/completion/complete_lsrm/$SCENE/k$K}
CONDS=${CONDS:-gw photo_sil photo_vis}
export LSRM_ROOT=${LSRM_ROOT:-/leonardo_work/IscrC_EditGS/repos/LSRM}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
# TMPDIR (Blender's temp files) and the Triton cache: never the submitting shell's
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$} TRITON_CACHE_DIR=$TMP_ROOT/triton_cache_lsrm
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" logs
trap 'rm -rf "$TMPDIR"' EXIT

cd "$LSRM_ROOT"
source lsrm_activate.sh      # env and CUDA modules
# as test_rgb.sh: Blender's bundled libs first, then the env's lib/ (for Blender's subprocess)
BLENDER_LIB=$LSRM_ROOT/../blender/blender-4.5.3-linux-x64/lib
if [ -d "$BLENDER_LIB" ]; then
  export LD_LIBRARY_PATH="$BLENDER_LIB:${CONDA_PREFIX:+$CONDA_PREFIX/lib:}${LD_LIBRARY_PATH:-}"
else
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi
cd "$ROOT"
set -u
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# page the checkpoints in sequentially (cold Lustre mmap faults are slow)
time cat "$LSRM_ROOT"/checkpoints/rgb/sparse.pth "$LSRM_ROOT"/dinov3/dinov3_vith16plus.pth \
  $(find "$LSRM_ROOT"/checkpoints/rgb/dense -type f) > /dev/null

ADAPT=gaussian_wrapping/completion/lsrm_complete.py
set -x
FAILED=""
for COND in $CONDS; do
  G=$OUT/gen$([ "$COND" = gw ] || echo "_$COND")
  # one cond failing does not stop the others; the job still exits non-zero at the end
  python $ADAPT prepare --prep "$PREP" --out "$G" --cond "$COND" \
    && python $ADAPT run --out "$G" --lsrm_root "$LSRM_ROOT" \
    && python $ADAPT export --out "$G" \
    || FAILED="$FAILED $COND"
done
set +x
[ -z "$FAILED" ] || { echo "[ERROR] failed conds:$FAILED (rerun with CONDS)"; exit 1; }
echo "[INFO] all conds done: $CONDS"
