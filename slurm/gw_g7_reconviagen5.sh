#!/bin/bash
#SBATCH --job-name=g7_rvg5
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.out
# gen7 study, ReconViaGen v0.5 arm: gaussian_wrapping/completion/reconviagen5_complete.py on one object, one model
# load for all its runs. From the repo root (lists with spaces go in the environment, not in --export):
#   SCENE=3dovs_blue_sofa K=2 sbatch slurm/gw_g7_reconviagen5.sh
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final RUNS="rvg5_p1 rvg5_p2" CHAIN=1 sbatch slurm/gw_g7_reconviagen5.sh
#   LOAD_ONLY=1 SCENE=3dovs_blue_sofa K=2 sbatch -J g7_rvg5_load -t 00:20:00 slurm/gw_g7_reconviagen5.sh   (import + load smoke)
# NAME: output name (default SCENE). RUNS (default "rvg5_p1 rvg5_p2 rvg5_p3"):
#   output/completion/complete_gen7/NAME/kK/<run>/{inputs/, gen.glb, structure.npz, gen_gs_raw.npz | gen_gs.npz, rvg5.json}.
#   rvg5_p3 reads the v0.2 arm's pinned structure in OUT/rvg_p3/gen_gs.npz (slurm/gw_g7_rvg.sh); without it, it builds
#   one from our known voxels + rvg5_p2 (which it registers itself when needed). Also (not in the default list):
#   rvg5_p3u = always that second structure; rvg5_p3it = the structure and similarity of OUT/rvg_p3it/gen_gs.npz
#   (the v0.2 arm's two-pass inversion, in the model's own cube): RUNS="rvg5_p3it" CHAIN=1 runs it alone.
# RVG5_ARGS: more reconviagen5_complete.py flags (e.g. "--p3_pipeline_type 1024", "--ss_source direct").
# CHAIN=1: then the gen7 chain (slurm/gw_g7_merge.sh: register -> union -> merge -> render) in the same job, on the
#   runs that wrote their Gaussians (its knobs pass through: STAGES, REG_MODE, UNION_ARGS, GS_ARGS, MODEL, CITER).
# A failed run does not stop the others or the chain; the job then exits 1.
# Env: the overlay venv TMP_ROOT/venvs/rvg5 = the site-packages of the Pixal3D install (TRELLIS.2 stack: torch
#   2.6.0+cu126, flash-attn, o_voxel, cumesh, flex_gemm, nvdiffrast 0.4) + the TRELLIS v1 stack's missing pieces
#   (spconv-cu126, pyvista, pymeshfix, igraph, xatlas); code = our clone RVG5_ROOT of ReconViaGen's v0.5 branch.
#   Weights: HF_HOME = our cache (TRELLIS.2-4B, TRELLIS-image-large; the colleague's read-only snapshots of
#   trellis-vggt-v0-2, vggt-object-v0-1 and the public DINOv3 mirror are linked in), DINOv2 from his torch hub dir.
set -euo pipefail
SCENE=${SCENE:?SCENE} K=${K:?K}
NAME=${NAME:-$SCENE}
RUNS=${RUNS:-rvg5_p1 rvg5_p2 rvg5_p3}
CHAIN=${CHAIN:-0}
LOAD_ONLY=${LOAD_ONLY:-0}
RVG5_ARGS=${RVG5_ARGS-}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
export RVG5_ROOT=${RVG5_ROOT:-/leonardo_work/IscrC_EditGS/repos/ReconViaGen_v05}
OUR_HF=${OUR_HF:-$TMP_ROOT/hf_cache}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA126=/leonardo/prod/opt/compilers/cuda/12.6/none
# TMPDIR (also holds the local TRELLIS.2 pipeline dir) / caches: never the submitting shell's
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
mkdir -p "$TMPDIR" "$TMP_ROOT/triton_cache_rvg5" logs
trap 'rm -rf "$TMPDIR"' EXIT
[ -f "$PREP/object.json" ] || { echo "no prep in $PREP" >&2; exit 1; }

rvg5_py() {  # as slurm/gw_complete.sh's pixal3d_py: the 12.6 lib64 stays off LD_LIBRARY_PATH (its NVML breaks the driver)
  env -u LD_LIBRARY_PATH PYTHONPATH= CUDA_HOME=$CUDA126 PATH=$CUDA126/bin:$PATH LD_LIBRARY_PATH=$GCC12/lib64 \
    CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ HF_HOME=$OUR_HF TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRITON_CACHE_DIR=$TMP_ROOT/triton_cache_rvg5 \
    SPCONV_ALGO=native ATTN_BACKEND=flash_attn SPARSE_BACKEND=spconv XFORMERS_DISABLED=1 OPENCV_IO_ENABLE_OPENEXR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} PYTHONUNBUFFERED=1 \
    "$TMP_ROOT/venvs/rvg5/bin/python" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# page the checkpoints in sequentially first (safetensors mmaps them: 4 KB faults on Lustre are slow)
cat "$OUR_HF"/hub/models--microsoft--TRELLIS.2-4B/snapshots/*/ckpts/*{dec,flow}*.safetensors \
    "$OUR_HF"/hub/models--microsoft--TRELLIS-image-large/snapshots/*/ckpts/ss_dec_conv3d_16l8_fp16.safetensors \
    "$GABRI_HF"/hub/models--Stable-X--trellis-vggt-v0-2/snapshots/*/ckpts/*.safetensors \
    "$GABRI_HF"/hub/models--Stable-X--vggt-object-v0-1/snapshots/*/model.safetensors \
    "$GABRI_HF"/hub/models--camenduru--dinov3-vitl16-pretrain-lvd1689m/snapshots/*/model.safetensors > /dev/null
FAILED=""
EXTRA=""
[ "$LOAD_ONLY" = 1 ] && EXTRA="--load_only"
set -x
# shellcheck disable=SC2086
rvg5_py gaussian_wrapping/completion/reconviagen5_complete.py --prep "$PREP" --out "$OUT" --runs $RUNS \
    --workdir "$TMPDIR" $EXTRA $RVG5_ARGS || FAILED="generator"
set +x
if [ "$CHAIN" = 1 ] && [ "$LOAD_ONLY" != 1 ]; then
  DONE=$(for r in $RUNS; do [ -f "$OUT/$r/gen_gs_raw.npz" ] || [ -f "$OUT/$r/gen_gs.npz" ] || continue; echo -n "$r "; done)
  if [ -n "$DONE" ]; then
    ( export SCENE K NAME PREP OUT RUNS="$DONE"; source slurm/gw_g7_merge.sh ) || FAILED="$FAILED chain"
  fi
fi
[ -z "$FAILED" ] || { echo "[ERROR] g7_rvg5 failed: $FAILED"; exit 1; }
echo "g7_rvg5 OK: $RUNS"
