#!/bin/bash
#SBATCH --job-name=g7_rvg
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# gen7 study, ReconViaGen v0.2 arm: gaussian_wrapping/completion/reconviagen_complete.py on one object, one model
# load for all its runs. From the repo root (lists with spaces go in the environment, not in --export):
#   SCENE=3dovs_blue_sofa K=2 sbatch slurm/gw_g7_rvg.sh
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final RUNS="rvg_p1 rvg_p2" CHAIN=1 sbatch slurm/gw_g7_rvg.sh
# NAME: output name (default SCENE). RUNS (default "rvg_p1 rvg_p2 rvg_p3 rvg_p3i"; also rvg_p3r, rvg_p2o and the
#   two-pass rvg_p3t, rvg_p3it, rvg_p3rt, which need rvg_p2 before them or on disk):
#   output/completion/complete_gen7/NAME/kK/<run>/{inputs/, gen_gs_raw.npz | gen_gs.npz, rvg.json}.
# RVG_ARGS: more reconviagen_complete.py flags (e.g. "--t0 0.7 --yaws 0 180").
# CHAIN=1: then the gen7 chain (slurm/gw_g7_merge.sh: register -> union -> merge -> render) in the same job, on the
#   runs that wrote their Gaussians (its knobs pass through: STAGES, REG_MODE, UNION_ARGS, GS_ARGS, MODEL, CITER),
#   CHAIN_PAR (default 2) chains side by side on the one GPU, the runs dealt out in turn (their log lines interleave).
# A failed run does not stop the others or the chain; the job then exits 1.
# Env: the TRELLIS overlay venv (TMP_ROOT/venvs/trellis, as slurm/gw_complete.sh) with ReconViaGen's offline caches
# (its leonardo/env.sh); the repo and its caches are read-only for us, so every cache that gets written is ours.
set -euo pipefail
source slurm/common.sh
SCENE=${SCENE:?SCENE} K=${K:?K}
NAME=${NAME:-$SCENE}
RUNS=${RUNS:-rvg_p1 rvg_p2 rvg_p3 rvg_p3i}
CHAIN=${CHAIN:-0}
CHAIN_PAR=${CHAIN_PAR:-2}
RVG_ARGS=${RVG_ARGS-}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
export RECONVIAGEN=${RECONVIAGEN:-/leonardo_work/IscrC_GH-3DGS/gabri/repos/ReconViaGen}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
# TMPDIR / caches: never the submitting shell's (a login-node /scratch_local path is not on the nodes)
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$} TORCHINDUCTOR_CACHE_DIR=$TMP_ROOT/torchinductor_cache
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMP_ROOT/hf_modules_rvg" logs
trap 'rm -rf "$TMPDIR"' EXIT
[ -f "$PREP/object.json" ] || { echo "no prep in $PREP" >&2; exit 1; }

rvg_py() {  # HF_MODULES_CACHE: BiRefNet's remote code is copied there (the HF cache itself is read-only)
  env -u LD_LIBRARY_PATH PYTHONPATH= CUDA_HOME=/leonardo/prod/opt/compilers/cuda/12.1/none \
    LD_LIBRARY_PATH=$GCC12/lib64:/leonardo/prod/opt/compilers/cuda/12.1/none/lib64 CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ \
    HF_HOME=$GABRI_HF TORCH_HOME=$GABRI_HF/torch HF_MODULES_CACHE=$TMP_ROOT/hf_modules_rvg HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 SPCONV_ALGO=native ATTN_BACKEND=flash_attn SPARSE_BACKEND=spconv \
    "$TMP_ROOT/venvs/trellis/bin/python" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# page the checkpoints in sequentially first (safetensors mmaps them: 4 KB faults on Lustre are slow)
cat "$GABRI_HF"/hub/models--Stable-X--trellis-vggt-v0-2/snapshots/*/ckpts/*.safetensors \
    "$GABRI_HF"/hub/models--Stable-X--vggt-object-v0-1/snapshots/*/model.safetensors > /dev/null
FAILED=""
set -x
rvg_py gaussian_wrapping/completion/reconviagen_complete.py --prep "$PREP" --out "$OUT" --runs $RUNS $RVG_ARGS \
    || FAILED="generator"
set +x
if [ "$CHAIN" = 1 ]; then
  DONE=$(for r in $RUNS; do [ -f "$OUT/$r/gen_gs_raw.npz" ] || [ -f "$OUT/$r/gen_gs.npz" ] || continue; echo -n "$r "; done)
  PIDS=""
  for i in $(seq 0 $((CHAIN_PAR - 1))); do
    PART=$(tr ' ' '\n' <<<"$DONE" | awk -v n="$CHAIN_PAR" -v i="$i" 'NF && (NR - 1) % n == i' | tr '\n' ' ')
    [ -n "$PART" ] || continue
    ( export SCENE K NAME PREP OUT RUNS="$PART"; source slurm/gw_g7_merge.sh ) & PIDS="$PIDS $!"
  done
  for p in $PIDS; do wait "$p" || FAILED="$FAILED chain"; done
fi
[ -z "$FAILED" ] || { echo "[ERROR] g7_rvg failed: $FAILED"; exit 1; }
echo "g7_rvg OK: $RUNS"
