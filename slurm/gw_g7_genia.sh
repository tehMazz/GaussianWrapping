#!/bin/bash
#SBATCH --job-name=g7_genia
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# gen7 study, GenIA arms (gaussian_wrapping/completion/genia_variants.py): the models are loaded once and every
# variant of VARIANTS writes its run dir. From the repo root:
#   sbatch --export=ALL,SCENE=mip360_kitchen,K=1 slurm/gw_g7_genia.sh
#   sbatch --export=ALL,SCENE=mip360_kitchen,K=1,NAME=mip360_kitchen_final,VARIANTS="p3" slurm/gw_g7_genia.sh
# Variables (env): SCENE, K (1), NAME (output name, default SCENE), VARIANTS ("p1 p2 p3"),
#   PREP (output/completion/complete/$NAME/k$K/prep; p2 / p3 need views/render_<i>.png, and p3 uses
#   views/rdepth_<i>.npy when present: completion_extra_views.py), OUT (output/completion/complete_gen7/$NAME/k$K),
#   GENIA_ARGS (extra flags: --p3_depth, --norm, --seed, --tag, --no_warmup, --override ...), GENIA_ROOT.
# Outputs: $OUT/genia_<variant>/{inputs/, work/, info.json, gen_gs.npz (scene world frame)}; failed.json instead of
#   info.json when a variant fails (the job then exits 1 after the other variants).
# Time: ~4 min model load + a few-step warm-up run + 4-6 min per variant; peak 25-35 GB of GPU memory.
# Env: the overlay venv TMP_ROOT/venvs/genia (our CPython 3.11.15; zz_gabri_genia_env.pth links the site-packages of
#   the colleague's genia_env, whose own bin/python we cannot execute) and the exports of GenIA's leonardo/env.sh,
#   without its venv/bin on PATH. Its bin/ninja (a plain binary) is copied into our venv's bin for torch's JIT builds.
set -euo pipefail
SCENE=${SCENE:?set SCENE}
K=${K:-1}
NAME=${NAME:-$SCENE}
VARIANTS=${VARIANTS:-p1 p2 p3}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
GENIA_ARGS=${GENIA_ARGS-}
export GENIA_ROOT=${GENIA_ROOT:-/leonardo_work/IscrC_GH-3DGS/gabri/repos/GenIA}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
VENV=${GENIA_VENV:-$TMP_ROOT/venvs/genia}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA126=/leonardo/prod/opt/compilers/cuda/12.6/none
# TMPDIR (also GenIA's writable cwd): never the submitting shell's
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
mkdir -p "$TMPDIR" logs
trap 'rm -rf "$TMPDIR"' EXIT

[ -f "$PREP/object.json" ] || { echo "[ERROR] no prep dir $PREP (slurm/gw_complete.sh STAGES=prep)"; exit 2; }
[ -x "$VENV/bin/python" ] || { echo "[ERROR] no overlay venv $VENV"; exit 2; }

genia_py() {  # as GenIA's leonardo/env.sh, with our venv's python. LD_LIBRARY_PATH: gcc 12's libstdc++ only, not
  # $CUDA_HOME/lib64 (its driver libs break the nodes' own driver; torch's wheels bundle the CUDA runtime)
  env -u LD_LIBRARY_PATH -u PYTHONPATH CUDA_HOME=$CUDA126 PATH="$VENV/bin:$CUDA126/bin:$PATH" \
    CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ LD_LIBRARY_PATH=$GCC12/lib64 TORCH_CUDA_ARCH_LIST=8.0 \
    HF_HOME=$GABRI_HF TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPCONV_ALGO=native \
    TORCH_EXTENSIONS_DIR=$TMP_ROOT/torch_extensions_genia MPLCONFIGDIR=$TMPDIR/mpl PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$VENV/bin/python" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -x
# shellcheck disable=SC2086
genia_py gaussian_wrapping/completion/genia_variants.py --prep "$PREP" --out "$OUT" --variants $VARIANTS \
  --workdir "$TMPDIR/genia_cwd" $GENIA_ARGS
