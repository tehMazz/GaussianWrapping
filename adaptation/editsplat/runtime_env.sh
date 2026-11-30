# Runtime environment for EditSplat jobs (ours). Source it; do not execute it.
#   source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat/adaptation/runtime_env.sh
# Offline caches on /leonardo_work (scratch is full); gcc/12.2.0 + cuda/12.6 modules (the CUDA extensions were
# built with gcc 12 and need its libstdc++). Compute nodes have no internet: HF_HUB_OFFLINE=1.
C=/leonardo_work/IscrC_EditGS/.cache_inpaint
export ES=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat
export BG=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap   # outputs: $BG/output/editsplat/<scene>/<mode>
export ES_ENV=/leonardo_work/IscrC_EditGS/envs_inpaint/editsplat
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/env.sh >/dev/null 2>&1   # gcc/12.2.0 cuda/12.6

# TMPDIR node-local when possible (never the full /leonardo_scratch/fast), else on /leonardo_work
if [ -d /scratch_local ] && [ -w /scratch_local ]; then export TMPDIR=/scratch_local/es_${SLURM_JOB_ID:-$$}
else export TMPDIR=$C/tmp/es_${SLURM_JOB_ID:-$$}; fi
mkdir -p "$TMPDIR"
# caches: set after env.sh, whose defaults point at the full /leonardo_scratch
export HF_HOME=$C/huggingface HF_HUB_CACHE=$C/huggingface/hub   # instruct-pix2pix, sd-v1-4 scheduler, bert, GroundingDINO, CLIP L/14
export TORCH_HOME=$C/torch                                       # hub/checkpoints: sam_vit_h_4b8939.pth, vgg16-397923af.pth (LPIPS)
export XDG_CACHE_HOME=$C/xdg TRITON_CACHE_DIR=$C/triton TORCH_EXTENSIONS_DIR=$C/torch_extensions
export MPLCONFIGDIR=$TMPDIR/mpl TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 DIFFUSERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
source "$ES_ENV/bin/activate"
