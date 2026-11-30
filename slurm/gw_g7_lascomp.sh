#!/bin/bash
#SBATCH --job-name=g7_lascomp
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
# gen7 study, LaS-Comp arms (gaussian_wrapping/completion/lascomp_complete.py): one process per variant of VARIANTS
# (after the GPU import check), each writes its run dir. From the repo root:
#   sbatch --export=ALL,SCENE=mip360_kitchen,K=1 slurm/gw_g7_lascomp.sh
#   sbatch --export=ALL,SCENE=usid_carton,K=1,VARIANTS="p3b",LASCOMP_ARGS="--yaw_offsets 0 180" slurm/gw_g7_lascomp.sh
# Variables (env): SCENE, K (1), NAME (output name, default SCENE), VARIANTS ("p3a p3b": our observed points + the
#   best view as photo x visible mask / as the pure GW render, which needs views/render_<i>.png from
#   completion_extra_views.py), PREP (output/completion/complete/$NAME/k$K/prep), OUT
#   (output/completion/complete_gen7/$NAME/k$K), LASCOMP_ARGS (extra flags: --yaw_offsets, --yaws, --view, --seed,
#   --ss_cfg, --min_pts, --mesh off, --tag), LASCOMP_ROOT (our clone, PATCHES.md inside).
# Outputs: $OUT/lascomp_<variant>/{inputs/, yaw_<deg>/{gen_gs.npz, output_mesh.glb, coords64.npy}, gen_gs.npz (world
#   frame, the best yaw), info.json}; failed.json instead of info.json when a variant fails (the job then exits 1
#   after the other variants).
# Env: the g7_lascomp overlay venv (TMP_ROOT/venvs/g7_lascomp: links the site-packages of the ReconViaGen install,
#   torch 2.4.0+cu121, nothing installed on top) with the LaS-Comp clone's `trellis` fork (put on sys.path by the
#   adapter). Weights: TRELLIS-image-large through LASCOMP_ROOT/ckpt/ckpt_image_large, DINOv2 from TORCH_HOME.
# Time: 100 sparse-structure steps with 3 flow evaluations each (x2 inside the CFG interval) per yaw; 4 yaws x 2
#   variants. Not measured yet: if the hour is short, rerun the missing variant with VARIANTS.
set -euo pipefail
SCENE=${SCENE:?set SCENE}
K=${K:-1}
NAME=${NAME:-$SCENE}
VARIANTS=${VARIANTS:-p3a p3b}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
LASCOMP_ARGS=${LASCOMP_ARGS-}
LASCOMP_ROOT=${LASCOMP_ROOT:-/leonardo_work/IscrC_EditGS/repos/gen7_ext/lascomp}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA121=/leonardo/prod/opt/compilers/cuda/12.1/none
PY=$TMP_ROOT/venvs/g7_lascomp/bin/python
# TMPDIR and the Triton cache: never the submitting shell's
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$} TRITON_CACHE_DIR=$TMP_ROOT/triton_cache_g7_lascomp
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" logs
trap 'rm -rf "$TMPDIR"' EXIT

lascomp_py() {  # the TRELLIS v1 stack as ReconViaGen's leonardo/env.sh, with our overlay python
  env -u LD_LIBRARY_PATH PYTHONPATH= LASCOMP_ROOT="$LASCOMP_ROOT" CUDA_HOME=$CUDA121 PATH="$CUDA121/bin:$PATH" \
    CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ LD_LIBRARY_PATH=$GCC12/lib64:$CUDA121/lib64 TORCH_CUDA_ARCH_LIST=8.0 \
    HF_HOME=$TMP_ROOT/hf_cache TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    SPCONV_ALGO=native ATTN_BACKEND=flash_attn SPARSE_BACKEND=spconv OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} \
    "$PY" "$@"
}

nvidia-smi
# GPU-only import check: the patched pipeline with every model on the GPU (flash_attn, spconv, DINOv2 from the hub
# cache); a failure here stops the job before any variant
lascomp_py gaussian_wrapping/completion/lascomp_complete.py --check --prep . --out .
[ -f "$PREP/object.json" ] || { echo "[ERROR] no prep dir $PREP (slurm/gw_complete.sh STAGES=prep)"; exit 2; }

# one failing variant does not stop the others (one process per variant); the job still exits non-zero at the end
FAILED=""
for V in $VARIANTS; do
  set -x
  # shellcheck disable=SC2086
  lascomp_py gaussian_wrapping/completion/lascomp_complete.py --prep "$PREP" --out "$OUT" --variants "$V" \
    $LASCOMP_ARGS || FAILED="$FAILED $V"
  { set +x; } 2>/dev/null
done
[ -z "$FAILED" ] || { echo "[ERROR] failed variants:$FAILED (rerun with VARIANTS)"; exit 1; }
echo "[INFO] all variants done: $VARIANTS"
