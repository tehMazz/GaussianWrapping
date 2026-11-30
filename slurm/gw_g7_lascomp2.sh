#!/bin/bash
#SBATCH --job-name=g7_lascomp2
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# gen7 study, LaS-Comp arm: gaussian_wrapping/completion/lascomp2_complete.py on one object, one model load for all
# its runs. From the repo root (lists with spaces go in the environment, not in --export):
#   SCENE=3dovs_blue_sofa K=2 sbatch slurm/gw_g7_lascomp2.sh
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final RUNS="lascomp_p2 lascomp_p3" CHAIN=1 sbatch slurm/gw_g7_lascomp2.sh
#   LOAD_ONLY=1 SCENE=3dovs_blue_sofa K=2 sbatch slurm/gw_g7_lascomp2.sh       # import / model-load smoke
# NAME: output name (default SCENE). RUNS (default "lascomp_p1 lascomp_p2 lascomp_p3"; also lascomp_p2mv):
#   output/completion/complete_gen7/NAME/kK/<run>/{inputs/, gen_gs.npz, sparse_structure.ply, lascomp.json}.
# LASCOMP_ARGS: more lascomp2_complete.py flags (e.g. "--tilts all --seed 2"). TAG: appended to the run dir names
#   (a side experiment next to the canonical runs, e.g. TAG=_yup LASCOMP_ARGS="--tilts +y").
# CHAIN=1: then the gen7 chain (slurm/gw_g7_merge.sh: union -> merge -> render; no register, LaS-Comp is sampled in
#   our cube) in the same job, on the runs that wrote their Gaussians (its knobs pass through: STAGES, UNION_ARGS,
#   GS_ARGS, MODEL, CITER). A failed run does not stop the others or the chain; the job then exits 1.
# Env: the lascomp overlay venv (TMP_ROOT/venvs/lascomp: our CPython 3.10 + a .pth to the ReconViaGen install's
#   site-packages, torch 2.4.0+cu121, xformers) and our patched clone LASCOMP (github.com/DavidYan2001/LaS-Comp),
#   whose ckpt/image-large = TRELLIS-image-large + the sparse-structure encoder in pipeline.json. DINOv2 comes from
#   the local torch hub cache (TORCH_HOME); nothing is downloaded.
set -euo pipefail
source slurm/common.sh
SCENE=${SCENE:?SCENE} K=${K:?K}
NAME=${NAME:-$SCENE}
RUNS=${RUNS:-lascomp_p1 lascomp_p2 lascomp_p3}
CHAIN=${CHAIN:-0}
LOAD_ONLY=${LOAD_ONLY:-0}
LASCOMP_ARGS=${LASCOMP_ARGS-}
TAG=${TAG-}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
export LASCOMP=${LASCOMP:-/leonardo_work/IscrC_EditGS/repos/LaS-Comp}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
# TMPDIR: never the submitting shell's (a login-node /scratch_local path is not on the nodes)
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
mkdir -p "$TMPDIR" logs
trap 'rm -rf "$TMPDIR"' EXIT
[ -f "$PREP/object.json" ] || { echo "no prep in $PREP" >&2; exit 1; }
[ -f "$LASCOMP/ckpt/image-large/pipeline.json" ] || { echo "no checkpoint dir in $LASCOMP/ckpt/image-large" >&2; exit 1; }

las_py() {
  env -u LD_LIBRARY_PATH PYTHONPATH= CUDA_HOME=/leonardo/prod/opt/compilers/cuda/12.1/none \
    LD_LIBRARY_PATH=$GCC12/lib64:/leonardo/prod/opt/compilers/cuda/12.1/none/lib64 CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ \
    HF_HOME=$GABRI_HF TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPCONV_ALGO=native \
    ATTN_BACKEND=xformers SPARSE_BACKEND=spconv "$TMP_ROOT/venvs/lascomp/bin/python" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# page the checkpoints in sequentially first (safetensors mmaps them: 4 KB faults on Lustre are slow)
cat "$LASCOMP"/ckpt/image-large/ckpts/*.safetensors "$GABRI_HF"/torch/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth > /dev/null
FAILED=""
set -x
if [ "$LOAD_ONLY" = 1 ]; then
  las_py gaussian_wrapping/completion/lascomp2_complete.py --prep "$PREP" --out "$OUT" --load_only $LASCOMP_ARGS
  exit 0
fi
las_py gaussian_wrapping/completion/lascomp2_complete.py --prep "$PREP" --out "$OUT" --runs $RUNS ${TAG:+--tag "$TAG"} \
    $LASCOMP_ARGS || FAILED="generator"
set +x
if [ "$CHAIN" = 1 ]; then
  DONE=$(for r in $RUNS; do [ -f "$OUT/$r$TAG/gen_gs.npz" ] && [ -f "$OUT/$r$TAG/lascomp.json" ] || continue; echo -n "$r$TAG "; done)
  if [ -n "$DONE" ]; then
    ( export SCENE K NAME PREP OUT RUNS="$DONE"; source slurm/gw_g7_merge.sh ) || FAILED="$FAILED chain"
  fi
fi
[ -z "$FAILED" ] || { echo "[ERROR] g7_lascomp2 failed: $FAILED"; exit 1; }
echo "g7_lascomp2 OK: $RUNS"
