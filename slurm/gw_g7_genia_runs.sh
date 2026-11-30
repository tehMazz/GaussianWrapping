#!/bin/bash
#SBATCH --job-name=g7_genia
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --output=logs/%x_%j.out
# gen7 study, GenIA arm (gaussian_wrapping/completion/genia_complete.py): every run of ONE object in one process
# (SAM 3D and map-anything load once), prepare -> run -> export. From the repo root:
#   SCENE=3dovs_blue_sofa K=2 RUNS="genia_p1" sbatch -A IscrC_P2R-GS slurm/gw_g7_genia_runs.sh        (smoke: the pig)
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final RUNS="genia_p1 genia_p2 genia_p3" sbatch -A IscrC_P2R-GS slurm/gw_g7_genia_runs.sh
# NAME: output name (default SCENE). RUNS: run dirs under output/completion/complete_gen7/NAME/kK, named
# genia_<kind> (kind p1 | p2 | p2photo | p3 | p3d: the name picks the inputs; default "genia_p1 genia_p2 genia_p3").
# KIND_<run> gives the kind of a run with another name (KIND_genia_p3r7=p3). PREP_ARGS: extra `prepare` flags for
# every run; PREP_ARGS_<run>: for one run (PREP_ARGS_genia_p3r7="--p3_release 0.7"). GENIA_ARGS: extra Hydra overrides
# for every run ("dataset.downscale_factor=2"). STAGES (default "prepare run export"). ATTEMPTS (default 2): python
# processes of the run stage; a CUDA fault ends one, the next takes the runs without a result (the failed one last).
# Then the shared chain: SCENE=.. K=.. NAME=.. RUNS=".." sbatch -A IscrC_P2R-GS slurm/gw_g7_merge.sh
# ~3 min of model loading and warm-up, then 4-6 min per run at 8 views; peak 25-35 GB of GPU memory.
# Env: the exports of GenIA's leonardo/env.sh (the colleague's clone: offline HF cache, gcc 12 runtime, CUDA 12.6
# toolchain) with OUR overlay venv's python (venvs/genia: python 3.11.15 + a .pth adding the colleague's
# site-packages; his venv's python is not executable by us). slurm/common.sh is NOT sourced: its cuda/12.2 module
# would put CUDA 12.2 libraries ahead of the ones torch 2.7.1+cu126 bundles. Nothing is written into his directories.
set -euo pipefail
SCENE=${SCENE:?SCENE} K=${K:?K}
NAME=${NAME:-$SCENE}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
RUNS=${RUNS:-genia_p1 genia_p2 genia_p3}
STAGES=${STAGES:-prepare run export}
PREP_ARGS=${PREP_ARGS-}
GENIA_ARGS=${GENIA_ARGS-}
export GENIA_ROOT=${GENIA_ROOT:-/leonardo_work/IscrC_GH-3DGS/gabri/repos/GenIA}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
GENIA_VENV=${GENIA_VENV:-$TMP_ROOT/venvs/genia}
TOOL=${TOOL:-gaussian_wrapping/completion/genia_complete.py}
[ -f "$PREP/object.json" ] || { echo "no prep in $PREP" >&2; exit 1; }
[ -x "$GENIA_VENV/bin/python" ] || { echo "no overlay venv $GENIA_VENV" >&2; exit 1; }

GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
export CUDA_HOME=/leonardo/prod/opt/compilers/cuda/12.6/none
export CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++
export LD_LIBRARY_PATH=$GCC12/lib64     # not $CUDA_HOME/lib64: its driver libs break the nodes' own driver
export PATH=$GENIA_VENV/bin:$CUDA_HOME/bin:$PATH PYTHONPATH= TORCH_CUDA_ARCH_LIST=8.0
export HF_HOME=/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache TORCH_HOME=/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPCONV_ALGO=native
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TORCH_EXTENSIONS_DIR=$TMP_ROOT/torch_extensions_genia TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
export MPLCONFIGDIR=$TMPDIR/mpl
mkdir -p logs "$OUT" "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
trap 'rm -rf "$TMPDIR"' EXIT
GPY=$GENIA_VENV/bin/python
has() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
FAILED=""
if has prepare; then
  for RUN in $RUNS; do
    kind_var=KIND_$RUN; args_var=PREP_ARGS_$RUN
    ( set -x; $GPY $TOOL prepare --prep "$PREP" --out "$OUT/$RUN" ${!kind_var:+--kind ${!kind_var}} $PREP_ARGS ${!args_var-} ) \
      || { echo "[ERROR] prepare $RUN failed"; exit 1; }
  done
fi
if has run; then
  # A CUDA fault ends the python process (exit 3, the CUDA context is gone): a new process then takes the runs that
  # have no result yet, the one that just failed last. At most ATTEMPTS processes (default 2: each costs ~10 min of
  # model loading and warm-up, and the job has one hour).
  TODO=$RUNS
  for attempt in $(seq 1 "${ATTEMPTS:-2}"); do
    if ( set -x; $GPY $TOOL run --out "$OUT" --runs $TODO ${GENIA_ARGS:+--overrides $GENIA_ARGS} ); then TODO=""; break; fi
    LEFT=""
    for RUN in $TODO; do [ -f "$OUT/$RUN/gen/gaussians.npz" ] || LEFT="$LEFT $RUN"; done
    set -- $LEFT
    [ $# -gt 0 ] || { TODO=""; break; }
    first=$1; shift
    TODO="$* $first"; TODO=${TODO# }
    echo "[WARN] run attempt $attempt ended with an error; runs without a result: $TODO"
  done
  [ -z "$TODO" ] || FAILED="run"
fi
if has export; then
  for RUN in $RUNS; do
    [ -f "$OUT/$RUN/gen/gaussians.npz" ] || { echo "[ERROR] $RUN: no gen/gaussians.npz"; FAILED="$FAILED $RUN"; continue; }
    ( set -x; $GPY $TOOL export --out "$OUT/$RUN" --prep "$PREP" ) || FAILED="$FAILED $RUN"
  done
fi
[ -z "$FAILED" ] || { echo "[ERROR] g7_genia failed:$FAILED"; exit 1; }
echo "[INFO] g7_genia OK ($STAGES):" $RUNS
