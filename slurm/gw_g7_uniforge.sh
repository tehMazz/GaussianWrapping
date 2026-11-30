#!/bin/bash
#SBATCH --job-name=g7_uniforge
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.out
# gen7 study, UniForge3D arms (gaussian_wrapping/completion/uniforge_complete.py): the pipeline is loaded once
# (every checkpoint goes to host RAM first, ~31 GB: hence 96G) and every variant of VARIANTS writes its run dir.
# From the repo root:
#   sbatch --export=ALL,SCENE=mip360_kitchen,K=1,NAME=mip360_kitchen_final slurm/gw_g7_uniforge.sh
#   sbatch --export=ALL,SCENE=usid_carton,K=1,VARIANTS="p3",UF_ARGS="--yaw_offset 90" slurm/gw_g7_uniforge.sh
# Variables (env): SCENE, K (1), NAME (output name, default SCENE), VARIANTS ("p1 p2 p3"), PREP
#   (output/completion/complete/$NAME/k$K/prep; p2 / p3 need views/render_<i>.png from completion_extra_views.py,
#   else they fall back to rgba_<i>.png), OUT (output/completion/complete_gen7/$NAME/k$K; p3 reads
#   $OUT/rvg_p3/coords64.npy), UF_ARGS (extra flags: --seed, --max_views, --yaw_offset, --p3_fill, --gaussians,
#   --high_vram), UNIFORGE_ROOT (the UniForge3D clone).
# Outputs: $OUT/uniforge_<variant>/{inputs/*.png, prediction.glb, coords64_gen.npy, info.json, gen_gs_raw.npz (p1 p2:
#   generator frame) | gen_gs.npz (p3: world frame)}; failed.json instead of info.json when a variant fails (the job
#   then exits 1 after the other variants).
# Env: the overlay venv TMP_ROOT/venvs/g7_uniforge (the colleague's pixal3d_env site-packages: torch 2.6.0+cu126,
#   flash-attn 2.7.3, o_voxel / cumesh / flex_gemm at the commits UniForge3D's setup.sh pins; + peft 0.17.1).
#   Offline: weights in HF_HOME=TMP_ROOT/hf_cache (xibushu/UniForge3D, microsoft/TRELLIS.2-4B,
#   microsoft/TRELLIS-image-large, the ungated DINOv3 mirror); the gated background remover is never loaded.
set -euo pipefail
SCENE=${SCENE:?set SCENE}
K=${K:-1}
NAME=${NAME:-$SCENE}
VARIANTS=${VARIANTS:-p1 p2 p3}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
UF_ARGS=${UF_ARGS-}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
export UNIFORGE_ROOT=${UNIFORGE_ROOT:-/leonardo_work/IscrC_EditGS/repos/gen7_ext/UniForge3D}
PY=$TMP_ROOT/venvs/g7_uniforge/bin/python
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA126=/leonardo/prod/opt/compilers/cuda/12.6/none
# TMPDIR and the Triton cache (FlexGEMM's autotuned kernels): never the submitting shell's
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
TRITON=$TMP_ROOT/triton_cache_g7_uniforge
mkdir -p "$TMPDIR" "$TRITON" logs
trap 'rm -rf "$TMPDIR"' EXIT

uf_py() {  # as Pixal3D's leonardo/env.sh (never $CUDA_HOME/lib64 on LD_LIBRARY_PATH), with our venv's python
  env -u LD_LIBRARY_PATH -u PYTHONPATH CUDA_HOME=$CUDA126 PATH="$CUDA126/bin:$PATH" CC=$GCC12/bin/gcc \
    CXX=$GCC12/bin/g++ CUDAHOSTCXX=$GCC12/bin/g++ LD_LIBRARY_PATH=$GCC12/lib64 TORCH_CUDA_ARCH_LIST=8.0 \
    HF_HOME=$TMP_ROOT/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    TRITON_CACHE_DIR=$TRITON ATTN_BACKEND=flash_attn PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$PY" "$@"
}

nvidia-smi
ADAPT=gaussian_wrapping/completion/uniforge_complete.py
uf_py $ADAPT --check   # flex_gemm / o_voxel / uniforge3d import only on a GPU node; every weight file is listed
[ -f "$PREP/object.json" ] || { echo "[ERROR] no prep dir $PREP (slurm/gw_complete.sh STAGES=prep)"; exit 2; }

# page the checkpoints in sequentially (torch.load(mmap=True) on cold Lustre faults page by page)
SNAP=$TMP_ROOT/hf_cache/hub/models--xibushu--UniForge3D/snapshots
time find -L "$SNAP" -name '*.pt' -exec cat {} + > /dev/null

set -x
# one failing variant does not stop the others (handled in the adapter, which exits 1 at the end)
# shellcheck disable=SC2086
uf_py $ADAPT --prep "$PREP" --out "$OUT" --variants $VARIANTS $UF_ARGS
