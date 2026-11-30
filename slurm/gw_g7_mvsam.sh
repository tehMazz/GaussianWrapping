#!/bin/bash
#SBATCH --job-name=g7_mvsam
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --output=logs/%x_%j.out
# gen7 study, MV-SAM3D arm: gaussian_wrapping/completion/mvsam3d_complete.py run, every run of ONE object in one
# process (SAM 3D Objects + DA3 giant are loaded once). From the repo root:
#   SCENE=3dovs_blue_sofa K=2 RUNS="mvsam_p1" sbatch slurm/gw_g7_mvsam.sh                  (smoke: the pig, p1)
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final sbatch slurm/gw_g7_mvsam.sh        (p1 p2 p3)
#   SCENE=3dovs_bench K=3 RUNS="mvsam_p3 mvsam_p3i" sbatch slurm/gw_g7_mvsam.sh
# NAME: output name (default SCENE). RUNS (default "mvsam_p1 mvsam_p2 mvsam_p3"): mvsam_<p1|p2|p3>[i|is][_tag], see
# the adapter's docstring; an inversion run (..i / ..is) needs its base run (default mvsam_<kind>) done before it, in
# this job or an earlier one. MVS_ARGS: more `run` flags (e.g. "--inv_t 0.7 --inv_pin_empty"). Outputs:
# output/completion/complete_gen7/NAME/kK/<run>/{inputs/, gen_gs_raw.npz, gen_gs_own.npz, mvsam.json, ...}; then
#   SCENE=.. K=.. NAME=.. RUNS=".." REG_MODE=free sbatch slurm/gw_g7_merge.sh       (register -> union -> merge -> render)
#   python gaussian_wrapping/completion/mvsam3d_complete.py compare --run <run> --prep <prep>     (CPU, login node)
# ~80 s per run at 8 views + ~5 min of model loading; peak ~24 GB GPU.
# Env: the colleague's MV-SAM3D clone and venv are read-only for us and his venv's python is not executable by us, so
# an overlay venv of ours (same python 3.11.15, a .pth adding his site-packages) runs his code; the exports below are
# his leonardo/env.sh with that venv. Nothing is written into his directories (caches and TMPDIR are ours).
set -euo pipefail
ROOT=$(pwd)
SCENE=${SCENE:?SCENE} K=${K:?K}
NAME=${NAME:-$SCENE}
RUNS=${RUNS:-mvsam_p1 mvsam_p2 mvsam_p3}
PREP=${PREP:-$ROOT/output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-$ROOT/output/completion/complete_gen7/$NAME/k$K}
MVS_ARGS=${MVS_ARGS-}
MVS_ROOT=${MVSAM3D_ROOT:-/leonardo_work/IscrC_GH-3DGS/gabri/repos/MV-SAM3D}
VENV=${MVSAM3D_VENV:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/venvs/mvsam3d}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
[ -f "$PREP/object.json" ] || { echo "no prep in $PREP" >&2; exit 1; }
[ -x "$VENV/bin/python" ] || { echo "no overlay venv $VENV (see GWBEAGS / the adapter's docstring)" >&2; exit 1; }
mkdir -p logs "$OUT"

GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
export CUDA_HOME=/leonardo/prod/opt/compilers/cuda/12.6/none
export CONDA_PREFIX=$CUDA_HOME                      # notebook/inference.py sets CUDA_HOME = $CONDA_PREFIX
export CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++
export LD_LIBRARY_PATH=$GCC12/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$VENV/bin:$CUDA_HOME/bin:$PATH
export PYTHONPATH=$MVS_ROOT                         # run_inference_weighted, sam3d_objects
export MVSAM3D_ROOT=$MVS_ROOT TORCH_CUDA_ARCH_LIST=8.0
export HF_HOME=/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache TORCH_HOME=/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LIDRA_SKIP_INIT=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
CACHE=$TMP_ROOT/mvsam3d_cache
export WARP_CACHE_PATH=$CACHE/warp TORCH_EXTENSIONS_DIR=$CACHE/torch_extensions NUMBA_CACHE_DIR=$CACHE/numba
export MPLCONFIGDIR=$CACHE/matplotlib TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
mkdir -p "$WARP_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$MVS_ROOT"                                      # checkpoints/hf, scripts/, notebook/ are cwd-relative
set -x
python "$ROOT/gaussian_wrapping/completion/mvsam3d_complete.py" run --prep "$PREP" --out "$OUT" --runs $RUNS $MVS_ARGS
set +x
echo "[INFO] g7 mvsam OK ($NAME k$K):" $RUNS
