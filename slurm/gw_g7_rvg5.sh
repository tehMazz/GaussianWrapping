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
# gen7 study, ReconViaGen v0.5 arms (gaussian_wrapping/completion/rvg5_complete.py): ReconViaGen's sparse structure +
# TRELLIS.2 shape / texture. The pipelines are loaded once and every variant of VARIANTS writes its run dir. From the
# repo root:
#   sbatch --export=ALL,SCENE=mip360_kitchen,K=1 slurm/gw_g7_rvg5.sh
#   sbatch --export=ALL,SCENE=usid_carton,K=1,VARIANTS="p3" slurm/gw_g7_rvg5.sh
# Variables (env): SCENE, K (1), NAME (output name, default SCENE), VARIANTS ("p1 p2 p3"),
#   PREP (output/completion/complete/$NAME/k$K/prep; p2 / p3 need views/render_<i>.png from completion_extra_views.py),
#   OUT (output/completion/complete_gen7/$NAME/k$K), RVG5_ARGS (extra flags: --seed, --tag, --pipeline_type,
#   --p3_from, --cond, --low_vram 0, --faces, --gaussians), RVG5_ROOT (the ReconViaGen v0.5 clone, see its PATCHES.md).
# p3 reads our completed sparse structure from $OUT/rvg_p3 (the ReconViaGen v0.2 p3 run, slurm/gw_g7_rvg.sh); without
#   it p3 is skipped (skipped.json), which is not a failure.
# Outputs: $OUT/rvg5_<variant>/{inputs/*.png, info.json, mesh.glb, ss_coords.npy, gen_gs_raw.npz (p1 p2: generator
#   cube, z up) | gen_gs.npz (p3: world frame)}; failed.json instead of info.json when a variant fails (the job then
#   exits 1 after the other variants).
# Env: the overlay venv TMP_ROOT/venvs/g7_rvg5 (links the site-packages of the colleague's pixal3d_env: torch
#   2.6.0+cu126, flash-attn 2.7.3, o_voxel, cumesh, flex_gemm, nvdiffrast; ours on top: spconv-cu126 2.3.8, cumm).
#   Weights: HF cache TMP_ROOT/hf_cache (TRELLIS.2-4B; the colleague's Stable-X / dinov3 snapshots are symlinked in),
#   DINOv2 from his torch hub dir; all offline.
#   The adapter puts the clone's trellis (v1 fork), wheels/vggt and wheels/TRELLIS.2 (trellis2) on sys.path itself.
set -euo pipefail
SCENE=${SCENE:?set SCENE}
K=${K:-1}
NAME=${NAME:-$SCENE}
VARIANTS=${VARIANTS:-p1 p2 p3}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
RVG5_ARGS=${RVG5_ARGS-}
RVG5_ROOT=${RVG5_ROOT:-/leonardo_work/IscrC_EditGS/repos/gen7_ext/ReconViaGen_v05}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}
PY=$TMP_ROOT/venvs/g7_rvg5/bin/python
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA126=/leonardo/prod/opt/compilers/cuda/12.6/none
# TMPDIR and the Triton cache (FlexGEMM / o_voxel JIT their kernels at import): never the submitting shell's
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
TRITON=$TMP_ROOT/triton_cache_g7_rvg5
mkdir -p "$TMPDIR" "$TRITON" logs
trap 'rm -rf "$TMPDIR"' EXIT

rvg5_py() {  # as Pixal3D's leonardo/env.sh (no $CUDA_HOME/lib64 on LD_LIBRARY_PATH: it breaks the node's driver)
  env -u LD_LIBRARY_PATH -u PYTHONPATH RVG5_ROOT="$RVG5_ROOT" CUDA_HOME=$CUDA126 PATH="$CUDA126/bin:$PATH" \
    CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ CUDAHOSTCXX=$GCC12/bin/g++ LD_LIBRARY_PATH=$GCC12/lib64 \
    TORCH_CUDA_ARCH_LIST=8.0 RVG5_HF_HOME=$TMP_ROOT/hf_cache RVG5_TORCH_HOME=$GABRI_HF/torch TRITON_CACHE_DIR=$TRITON \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPCONV_ALGO=native ATTN_BACKEND=flash_attn SPARSE_BACKEND=spconv \
    XFORMERS_DISABLED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$PY" "$@"
}

nvidia-smi
rvg5_py gaussian_wrapping/completion/rvg5_complete.py --check gpu
[ -f "$PREP/object.json" ] || { echo "[ERROR] no prep dir $PREP (slurm/gw_complete.sh STAGES=prep)"; exit 2; }
set -x
# one failing variant does not stop the others (the adapter catches it, writes failed.json and exits 1 at the end)
# shellcheck disable=SC2086
rvg5_py gaussian_wrapping/completion/rvg5_complete.py --prep "$PREP" --out "$OUT" --variants $VARIANTS $RVG5_ARGS
