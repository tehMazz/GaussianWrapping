# Runtime environment for VoxHammer jobs (ours). Source it; do not execute it.
#   source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer/adaptation/runtime_env.sh
# Offline caches on /leonardo_work (scratch is full), attention backends, gcc/12.2.0 + cuda/12.6 modules
# (the nvdiffrast / diff-gaussian-rasterization extensions were built with gcc 12 and need its libstdc++).

C=/leonardo_work/IscrC_EditGS/.cache_inpaint
export VH=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer
export BG=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap   # outputs: $BG/output/voxhammer/<scene>/<mode>
export VH_ENV=/leonardo_work/IscrC_EditGS/envs_inpaint/voxhammer
export VH_WEIGHTS=/leonardo_work/IscrC_EditGS/weights

# caches: set before the shared env.sh, whose defaults point at the full /leonardo_scratch
export TMPDIR=$C/tmp/vh_${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"
export HF_HOME=$C/huggingface HF_HUB_CACHE=$C/huggingface/hub
export TORCH_HOME=$C/torch                       # hub/facebookresearch_dinov2_main + checkpoints/dinov2_vitl14_reg4_pretrain.pth
export U2NET_HOME=$C/u2net                       # rembg u2net.onnx
export XDG_CACHE_HOME=$C/xdg MPLCONFIGDIR=$C/matplotlib TRITON_CACHE_DIR=$C/triton
export TORCH_EXTENSIONS_DIR=$C/torch_extensions
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/torchinductor
export CUDA_CACHE_PATH=$C/nv_compute_cache CUDA_CACHE_MAXSIZE=4294967296   # Cycles PTX JIT (no sm_80 cubin in bpy)
mkdir -p "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

source /leonardo_work/IscrC_EditGS/repos/CVPR2027/env.sh >/dev/null 2>&1   # gcc/12.2.0 cuda/12.6

# compute nodes have no internet
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

# attention: no flash-attn in this env. edit_pipeline.py sets ATTN_BACKEND=sdpa (dense) at import; the sparse
# modules only accept xformers|flash_attn and otherwise fall back to flash_attn, so set the sparse one.
export ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=xformers SPCONV_ALGO=native
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}

source "$VH_ENV/bin/activate"
