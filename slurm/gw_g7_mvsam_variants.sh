#!/bin/bash
#SBATCH --job-name=g7_mvsam
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# gen7 study, MV-SAM3D arms (gaussian_wrapping/completion/mvsam3d_variants.py): the SAM 3D pipeline (and
# Depth-Anything-3 when p1 / p2 are asked) is loaded once and every variant of VARIANTS writes its run dirs.
# About 2 min of loading + ~85 s per variant, peak ~24 GB. From the repo root:
#   sbatch --export=ALL,SCENE=mip360_kitchen,K=1 slurm/gw_g7_mvsam_variants.sh
#   sbatch --export=ALL,SCENE=usid_carton,K=1,VARIANTS="p3",MVSAM_ARGS="--p3_depth scene --tag _scene" slurm/gw_g7_mvsam_variants.sh
# Variables (env): SCENE, K (1), NAME (output name, default SCENE), VARIANTS ("p1 p2 p3"),
#   PREP (output/completion/complete/$NAME/k$K/prep; p2 / p3 need views/render_<i>.png and rdepth_<i>.npy from
#   completion_extra_views.py = slurm/gw_g7_views.sh), OUT (output/completion/complete_gen7/$NAME/k$K),
#   MVSAM_ARGS (extra flags: --seed, --p3_depth, --raw_up, --min_mask_px, --tag, --no_warmup),
#   MVSAM_ROOT (the MV-SAM3D checkout).
# Outputs: $OUT/mvsam_<variant>/{inputs/, work/, gen_gs.npz (world frame, the method's own pose), info.json} and
#   $OUT/mvsam_<variant>reg/{gen_gs_raw.npz (generator frame, for completion/register.py), info.json}; failed.json
#   instead of info.json when a variant fails (the job then exits 1 after the other variants).
# Env: our overlay venv TMP_ROOT/venvs/mvsam3d (uv CPython 3.11.15; its zz_gabri_mvsam3d_env.pth adds the
#   site-packages of the colleague's mvsam3d_env, whose own python we cannot execute) with the exports of the
#   checkout's leonardo/env.sh. The python runs in $TMPDIR/mvsam_cwd (symlinks to the checkout's entries): the
#   checkout is read-only for us and MV-SAM3D reads checkpoints/, notebook/, scripts/ relative to the cwd.
set -euo pipefail
SCENE=${SCENE:?set SCENE}
K=${K:-1}
NAME=${NAME:-$SCENE}
VARIANTS=${VARIANTS:-p1 p2 p3}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
MVSAM_ARGS=${MVSAM_ARGS-}
MVSAM_ROOT=${MVSAM_ROOT:-/leonardo_work/IscrC_GH-3DGS/gabri/repos/MV-SAM3D}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA126=/leonardo/prod/opt/compilers/cuda/12.6/none
PY=$TMP_ROOT/venvs/mvsam3d/bin/python
# TMPDIR (also holds the python's writable cwd): never the submitting shell's
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
CACHE=$TMP_ROOT/mvsam3d_cache   # warp kernels, torch extensions, matplotlib, numba: not the colleague's dirs
mkdir -p "$TMPDIR" "$CACHE/warp" "$CACHE/torch_extensions" "$CACHE/matplotlib" "$CACHE/numba" logs
trap 'rm -rf "$TMPDIR"' EXIT

[ -f "$PREP/object.json" ] || { echo "[ERROR] no prep dir $PREP (slurm/gw_complete.sh STAGES=prep)"; exit 2; }
[ -x "$PY" ] || { echo "[ERROR] no overlay venv python $PY"; exit 2; }

mvsam_py() {  # as MV-SAM3D's leonardo/env.sh (no $CUDA_HOME/lib64: its driver libs break the nodes' own), our python
  env -u LD_LIBRARY_PATH PYTHONPATH="$MVSAM_ROOT" MVSAM_ROOT="$MVSAM_ROOT" CUDA_HOME=$CUDA126 CONDA_PREFIX=$CUDA126 \
    PATH="$CUDA126/bin:$PATH" CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ LD_LIBRARY_PATH=$GCC12/lib64 \
    TORCH_CUDA_ARCH_LIST=8.0 HF_HOME=$GABRI_HF TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LIDRA_SKIP_INIT=1 WARP_CACHE_PATH="$CACHE/warp" TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions" \
    MPLCONFIGDIR="$CACHE/matplotlib" NUMBA_CACHE_DIR="$CACHE/numba" \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$PY" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -x
# shellcheck disable=SC2086
mvsam_py gaussian_wrapping/completion/mvsam3d_variants.py --prep "$PREP" --out "$OUT" --variants $VARIANTS \
  --mvsam_root "$MVSAM_ROOT" --workdir "$TMPDIR/mvsam_cwd" $MVSAM_ARGS
