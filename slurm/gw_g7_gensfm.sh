#!/bin/bash
#SBATCH --job-name=g7_gensfm
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# gen7 study, GenSfM arms (gaussian_wrapping/completion/gensfm_complete.py): the models are loaded once and every run
# of RUNS writes its run dir. From the repo root:
#   SCENE=3dovs_blue_sofa K=2 sbatch -A IscrC_P2R-GS slurm/gw_g7_gensfm.sh
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final RUNS="p3" GENSFM_ARGS="--p3_sim register --tag _reg" \
#       sbatch -A IscrC_P2R-GS slurm/gw_g7_gensfm.sh
# Variables (env; lists as assignments before sbatch, `--export` splits on commas): SCENE, K (1), NAME (output name,
#   default SCENE), RUNS ("p1 p2 p3"; "load" = models only; p3 reads gensfm_p2 of this job or of an earlier one),
#   PREP (output/completion/complete/$NAME/k$K/prep; p2 / p3 need views/render_<i>.png from completion_extra_views.py),
#   OUT (output/completion/complete_gen7/$NAME/k$K), GENSFM_ARGS (extra flags: --seed, --views, --tag, --p3_sim,
#   --p3_cams, --p3_pin_t, --p3_noise, --p3_cfg, --p3_variants name:pin_t=..,noise=..,cfg=.. (several p3 runs,
#   gensfm_p3_<name>), --mesh, --steps), GENSFM_ROOT (the GenSfm checkout), GENSFM_BUNDLE (weights dir: pipeline.json
#   + ckpts/). A job takes 5 to 7 min for the three runs, most of it loading the 5.5 GB of weights.
# Outputs: $OUT/gensfm_<run>/{inputs/*.png, gensfm.json, cameras.json, reprojection-XX.png, stage1.npz,
#   gen_gs_raw.npz (p1 p2: GenSfM's frame, with its cameras) | gen_gs.npz + gen_gs_model.npz + register_preview.jpg
#   + pass2_cameras.npz (p3: world frame)}; failed.json when a run fails (the job then exits 1 after the other runs).
#   Then: SCENE=.. K=.. NAME=.. RUNS="gensfm_p1 gensfm_p2 gensfm_p3" sbatch slurm/gw_g7_merge.sh
#   Pose measures of finished p1 / p2 runs again, on the login node (no GPU):
#     python gaussian_wrapping/completion/gensfm_complete.py --prep $PREP --out $OUT --runs p1 p2 --refresh_pose
# Env: the gensfm overlay venv (TMP_ROOT/venvs/gensfm: python 3.10 + the site-packages of the ReconViaGen install,
#   torch 2.4.0+cu121, spconv, the mip-splatting rasteriser, nvdiffrast); attention through torch SDPA.
set -euo pipefail
SCENE=${SCENE:?set SCENE}
K=${K:-1}
NAME=${NAME:-$SCENE}
RUNS=${RUNS:-p1 p2 p3}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
GENSFM_ARGS=${GENSFM_ARGS-}
export GENSFM_ROOT=${GENSFM_ROOT:-/leonardo_work/IscrC_EditGS/repos/GenSfm}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
export GENSFM_BUNDLE=${GENSFM_BUNDLE:-$TMP_ROOT/hf_cache/gensfm_bundle}
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}   # torch hub: DINOv2 code + weights (read-only)
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA121=/leonardo/prod/opt/compilers/cuda/12.1/none
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}   # never the submitting shell's
mkdir -p "$TMPDIR" logs
trap 'rm -rf "$TMPDIR"' EXIT

[ -f "$PREP/object.json" ] || { echo "[ERROR] no prep dir $PREP (slurm/gw_complete.sh STAGES=prep)"; exit 2; }
[ -f "$GENSFM_BUNDLE/pipeline.json" ] || { echo "[ERROR] no GenSfM bundle in $GENSFM_BUNDLE"; exit 2; }

gensfm_py() {
  env -u LD_LIBRARY_PATH -u PYTHONPATH CUDA_HOME=$CUDA121 PATH="$CUDA121/bin:$PATH" CC=$GCC12/bin/gcc \
    CXX=$GCC12/bin/g++ LD_LIBRARY_PATH=$GCC12/lib64:$CUDA121/lib64 TORCH_CUDA_ARCH_LIST=8.0 \
    TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    ATTN_BACKEND=sdpa ATTN_BACKEND_WITH_ATTN_BIAS=sdpa SPCONV_ALGO=native SPARSE_BACKEND=spconv \
    OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$TMP_ROOT/venvs/gensfm/bin/python" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -x
# shellcheck disable=SC2086
gensfm_py gaussian_wrapping/completion/gensfm_complete.py --prep "$PREP" --out "$OUT" --runs $RUNS \
  --workdir "$TMPDIR/gensfm_work" $GENSFM_ARGS
