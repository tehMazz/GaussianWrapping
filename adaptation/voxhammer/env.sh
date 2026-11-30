#!/bin/bash
# Rebuild the VoxHammer env + weights from scratch (ours). LOGIN NODE (needs internet), ~30 min.
#   bash /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer/adaptation/env.sh
# The login node kills any process after 600 s of CPU time; every step below stays under it
# (nvdiffrast: 311 s user for the whole build, split over separate nvcc processes; diff-gaussian-rasterization 127 s).
# Env: /leonardo_work/IscrC_EditGS/envs_inpaint/voxhammer (the requested .../envs/ is owned by another
# user and not writable; /leonardo_scratch is full). Differences from requirements.txt: adaptation/README.md.
set -euo pipefail
C=/leonardo_work/IscrC_EditGS/.cache_inpaint
export TMPDIR=$C/tmp UV_CACHE_DIR=$C/uv PIP_CACHE_DIR=$C/pip TORCH_HOME=$C/torch HF_HOME=$C/huggingface \
       HF_HUB_CACHE=$C/huggingface/hub XDG_CACHE_HOME=$C/xdg U2NET_HOME=$C/u2net
mkdir -p "$TMPDIR" "$U2NET_HOME"
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/env.sh >/dev/null 2>&1   # gcc/12.2.0 cuda/12.6, TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=4 OMP_NUM_THREADS=2
VH=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer
VENV=/leonardo_work/IscrC_EditGS/envs_inpaint/voxhammer
W=/leonardo_work/IscrC_EditGS/weights
TP=$VH/adaptation/third_party
PY=$VENV/bin/python
pipi() { uv pip install --python "$PY" "$@"; }

# ---- python env ---------------------------------------------------------------------------------
uv venv --python 3.10 --allow-existing "$VENV"
pipi torch==2.4.0 torchvision==0.19.0 xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
# bpy 4.0.0 bundles mathutils (the standalone mathutils sdist fails to build: no Eigen headers)
pipi "numpy<2" bpy==4.0.0 --extra-index-url https://download.blender.org/pypi/
pipi "numpy<2" rembg pillow tqdm open3d trimesh pysdf opencv-python-headless easydict onnxruntime \
     "transformers==4.46.3" plyfile xatlas pyvista pymeshfix igraph accelerate sentencepiece spconv-cu120 \
     "diffusers==0.34.0" imageio imageio-ffmpeg scipy pandas safetensors huggingface_hub ninja setuptools wheel
# kaolin: every NVIDIA wheel for torch 2.4/cu121 (0.16-0.18) needs GLIBC_2.29 (RHEL8 has 2.28) ->
# minimal shim with the only function TRELLIS uses (kaolin.utils.testing.check_tensor)
pipi "$VH/adaptation/kaolin_shim"
rm -rf "$VH/adaptation/kaolin_shim/build" "$VH/adaptation/kaolin_shim/"*.egg-info

# ---- git deps, cloned under adaptation/third_party (a compute node can rebuild from them offline) --
mkdir -p "$TP"
[ -d "$TP/bpy-renderer" ]  || git clone https://github.com/huanngzh/bpy-renderer.git "$TP/bpy-renderer"
[ -d "$TP/nvdiffrast" ]    || git clone https://github.com/NVlabs/nvdiffrast.git "$TP/nvdiffrast"
[ -d "$TP/utils3d" ]       || git clone https://github.com/EasternJournalist/utils3d.git "$TP/utils3d"
[ -d "$TP/mip-splatting" ] || git clone --recursive https://github.com/autonomousvision/mip-splatting.git "$TP/mip-splatting"
git -C "$TP/bpy-renderer" checkout -q 3ebb94d
git -C "$TP/nvdiffrast" checkout -q 253ac4f
git -C "$TP/utils3d" checkout -q 9a4eb15e4021b67b12c460c7057d642626897ec8
git -C "$TP/mip-splatting" checkout -q dda02ab
pipi "numpy<2" "$TP/bpy-renderer" "$TP/utils3d"
# CUDA extensions (sm_80 only), against the installed torch
pipi --no-build-isolation "$TP/nvdiffrast"
pipi --no-build-isolation "$TP/mip-splatting/submodules/diff-gaussian-rasterization"

# ---- weights ------------------------------------------------------------------------------------
mkdir -p "$W"
hf download microsoft/TRELLIS-image-large --local-dir "$W/TRELLIS-image-large"
hf download microsoft/TRELLIS-text-large --local-dir "$W/TRELLIS-text-large"
# README Step 1 on the local pipeline.json files (originals kept as pipeline.json.orig)
"$PY" - "$W" <<'EOF'
import json, os, shutil, sys
W = sys.argv[1]
I = f"{W}/TRELLIS-image-large/ckpts"
edits = {
    "TRELLIS-image-large": {"sparse_structure_encoder": "ckpts/ss_enc_conv3d_16l8_fp16",
                            "slat_encoder": "ckpts/slat_enc_swin8_B_64l8_fp16"},
    "TRELLIS-text-large": {k: f"{I}/{v}" for k, v in {
        "sparse_structure_encoder": "ss_enc_conv3d_16l8_fp16", "sparse_structure_decoder": "ss_dec_conv3d_16l8_fp16",
        "slat_encoder": "slat_enc_swin8_B_64l8_fp16", "slat_decoder_gs": "slat_dec_gs_swin8_B_64l8gs32_fp16",
        "slat_decoder_rf": "slat_dec_rf_swin8_B_64l8r16_fp16", "slat_decoder_mesh": "slat_dec_mesh_swin8_B_64l8m256c_fp16"}.items()},
}
for d, e in edits.items():
    p = f"{W}/{d}/pipeline.json"
    if not os.path.exists(p + ".orig"):
        shutil.copy(p, p + ".orig")
    c = json.load(open(p + ".orig"))
    c["args"]["models"].update(e)
    json.dump(c, open(p, "w"), indent=4)
    print(p, sorted(c["args"]["models"]))
EOF
# CLIP text encoder of TRELLIS-text-large (text_cond_model), into the HF cache
hf download openai/clip-vit-large-patch14 config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
    special_tokens_map.json preprocessor_config.json model.safetensors
# DINOv2 ViT-L/14-reg (TRELLIS image cond + extract_features): repo -> $TORCH_HOME/hub/facebookresearch_dinov2_main,
# weights -> $TORCH_HOME/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth. rembg u2net.onnx -> $U2NET_HOME.
(cd "$TMPDIR" && "$PY" -c "
import torch, rembg
torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg', pretrained=True, trust_repo=True)
rembg.new_session('u2net')
print('dinov2 + u2net cached')")

# ---- check --------------------------------------------------------------------------------------
cd "$VH" && SPARSE_ATTN_BACKEND=xformers "$PY" -c "import torch, xformers, spconv.pytorch, kaolin, bpy, nvdiffrast.torch, diff_gaussian_rasterization, utils3d, rembg, open3d, pysdf, trimesh; import trellis; print('imports ok')"
