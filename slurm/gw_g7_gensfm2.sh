#!/bin/bash
#SBATCH --job-name=g7_gensfm2
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# gen7 study, GenSfM arm (gaussian_wrapping/completion/gensfm2_complete.py): the models are loaded once and every
# variant of VARIANTS writes its run dir. From the repo root (lists with spaces go in the environment):
#   SCENE=mip360_kitchen K=1 sbatch slurm/gw_g7_gensfm2.sh
#   SCENE=usid_carton K=1 VARIANTS="p3" GENSFM_ARGS="--p3_yaw 90 --tag _yaw90" sbatch slurm/gw_g7_gensfm2.sh
#   CHECK_ONLY=1 SCENE=x sbatch slurm/gw_g7_gensfm2.sh          # nvidia-smi + the GPU import check, nothing else
# (slurm/gw_g7_gensfm.sh + completion/gensfm_complete.py are another agent's adapter of the same generator, with
#  other conventions; both write $OUT/gensfm_<variant>: give one of them a --tag when both are run.)
# Variables (env): SCENE, K (1), NAME (output name, default SCENE), VARIANTS ("p1 p2 p3"),
#   PREP (output/completion/complete/$NAME/k$K/prep; p2 / p3 use views/render_<i>.png from completion_extra_views.py,
#   the gw images while they are missing), OUT (output/completion/complete_gen7/$NAME/k$K; p3 reads
#   $OUT/rvg_p3/coords64.npy and is skipped while it is missing), GENSFM_ARGS (extra flags: --seed, --steps, --views,
#   --p3_views, --p3_yaw, --coords, --tag, --no_glb), GENSFM_ROOT (our patched clone), GENSFM_WEIGHTS (bundle dir;
#   default: the dotblue/GenSfm snapshot in HF_HOME).
# Outputs: $OUT/gensfm_<variant>/{inputs/*.png, info.json, gaussian.ply, cameras.json, mesh.glb, views_check.jpg,
#   gen_gs_raw.npz + coords64.npy (p1 p2: GenSfM's frame, with its cameras) | gen_gs.npz (p3: world frame)};
#   failed.json instead of info.json when a variant fails (the job then exits 1 after the other variants);
#   skipped.json when p3 has no coords64.npy.
# Env: the overlay venv TMP_ROOT/venvs/g7_gensfm (our CPython 3.10 + zz_base.pth -> the ReconViaGen install's
#   site-packages: torch 2.4.0+cu121, spconv-cu120, nvdiffrast, the mip-splatting rasteriser; nothing compiled),
#   attention through torch SDPA, DINOv2 from the colleague's torch hub cache; nothing is downloaded.
set -euo pipefail
SCENE=${SCENE:?set SCENE}
K=${K:-1}
NAME=${NAME:-$SCENE}
VARIANTS=${VARIANTS:-p1 p2 p3}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
GENSFM_ARGS=${GENSFM_ARGS-}
CHECK_ONLY=${CHECK_ONLY:-0}
export GENSFM_ROOT=${GENSFM_ROOT:-/leonardo_work/IscrC_EditGS/repos/gen7_ext/GenSfm}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}   # torch hub: DINOv2 code + weights (read-only)
PY=${PY:-$TMP_ROOT/venvs/g7_gensfm/bin/python}
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA121=/leonardo/prod/opt/compilers/cuda/12.1/none
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}   # never the submitting shell's
export TRITON_CACHE_DIR=$TMP_ROOT/triton_cache_g7_gensfm
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" logs
trap 'rm -rf "$TMPDIR"' EXIT

gensfm_py() {  # as ReconViaGen's leonardo/env.sh (the base install), with our overlay python
  env -u LD_LIBRARY_PATH -u PYTHONPATH CUDA_HOME=$CUDA121 PATH="$CUDA121/bin:$PATH" CC=$GCC12/bin/gcc \
    CXX=$GCC12/bin/g++ LD_LIBRARY_PATH=$GCC12/lib64:$CUDA121/lib64 TORCH_CUDA_ARCH_LIST=8.0 \
    HF_HOME=$TMP_ROOT/hf_cache TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 ATTN_BACKEND=sdpa ATTN_BACKEND_WITH_ATTN_BIAS=sdpa SPCONV_ALGO=native \
    SPARSE_BACKEND=spconv OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$PY" "$@"
}

nvidia-smi
gensfm_py gaussian_wrapping/completion/gensfm2_complete.py --check
[ "$CHECK_ONLY" = 1 ] && exit 0

[ -f "$PREP/object.json" ] || { echo "[ERROR] no prep dir $PREP (slurm/gw_complete.sh STAGES=prep)"; exit 2; }
set -x
# shellcheck disable=SC2086
gensfm_py gaussian_wrapping/completion/gensfm2_complete.py --prep "$PREP" --out "$OUT" --variants $VARIANTS \
  --workdir "$TMPDIR/gensfm_eval" $GENSFM_ARGS
