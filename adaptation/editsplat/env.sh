#!/bin/bash
# Rebuild the EditSplat env + weights from scratch (ours). LOGIN NODE (needs internet), ~30-40 min.
#   bash /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat/adaptation/env.sh [step...]
# Steps (default: all, in order): venv deps git cuda weights check
# The login node kills any process after 600 s of CPU time: every CUDA build below is its own uv call
# (nvcc runs as separate processes, MAX_JOBS=4).
# Env: /leonardo_work/IscrC_EditGS/envs_inpaint/editsplat (scratch is full). Differences from upstream
# environment.yaml (py3.9/cu118 conda): adaptation/README.md "Environment".
set -euo pipefail
C=/leonardo_work/IscrC_EditGS/.cache_inpaint
export TMPDIR=$C/tmp UV_CACHE_DIR=$C/uv PIP_CACHE_DIR=$C/pip TORCH_HOME=$C/torch HF_HOME=$C/huggingface \
       HF_HUB_CACHE=$C/huggingface/hub XDG_CACHE_HOME=$C/xdg
mkdir -p "$TMPDIR"
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/env.sh >/dev/null 2>&1   # gcc/12.2.0 cuda/12.6, TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=4 OMP_NUM_THREADS=2
ES=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat
AD=$ES/adaptation
TP=$AD/third_party
VENV=/leonardo_work/IscrC_EditGS/envs_inpaint/editsplat
W=/leonardo_work/IscrC_EditGS/weights/EditSplat
PY=$VENV/bin/python
pipi() { uv pip install --python "$PY" "$@"; }
STEPS=${*:-venv deps git cuda weights check}
has() { [[ " $STEPS " == *" $1 "* ]]; }

# ---- python env (upstream: python 3.9 conda; lang-sam needs < 3.11) -----------------------------
if has venv; then
  uv venv --python 3.10 --allow-existing "$VENV"
  pipi torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
fi

# ---- pip deps (pinned where upstream left them open; see README) ---------------------------------
# diffusers 0.30.3 still imports huggingface_hub.cached_download (removed in hub 0.26) -> hub 0.25.2.
# ImageReward 1.5 imports apply_chunking_to_forward from transformers.modeling_utils -> transformers 4.44.2.
# opencv headless only (supervision / GroundingDINO would otherwise pull opencv-python too).
if has deps; then
  pipi "numpy==1.26.1" "diffusers==0.30.3" "transformers==4.44.2" "huggingface_hub==0.25.2" "accelerate==0.34.2" \
       "datasets==2.21.0" "image-reward==1.5" "timm==0.6.13" "fairscale==0.4.13" \
       plyfile scikit-learn scipy tqdm "opencv-python-headless==4.10.0.84" einops scikit-image matplotlib lpips jaxtyping \
       imageio imageio-ffmpeg ftfy regex safetensors ninja "setuptools<70" wheel \
       addict yapf pycocotools "supervision==0.22.0" defusedxml pyyaml
fi

# ---- git deps (pinned; GroundingDINO cloned under adaptation/third_party for its CUDA op) ----------
if has git; then
  mkdir -p "$TP"
  [ -d "$TP/GroundingDINO" ] || git clone https://github.com/IDEA-Research/GroundingDINO.git "$TP/GroundingDINO"
  git -C "$TP/GroundingDINO" checkout -q 856dde20aee659246248e20734ef9ba5214f5e44
  pipi --no-deps "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf"
  pipi --no-deps --no-build-isolation "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
  # lang-sam (paulguerrero fork, as upstream environment.yaml): --no-deps skips gradio/lightning (unused by lang_sam/)
  pipi --no-deps "git+https://github.com/paulguerrero/lang-sam.git@adc57a72c317e777621e613da30532939be7c0d6"
fi

# ---- CUDA extensions (sm_80 only), against the installed torch ------------------------------------
if has cuda; then
  # GroundingDINO ms_deform_attn op: without it, GPU inference raises NameError '_C' (setup.py builds the
  # CUDA op when TORCH_CUDA_ARCH_LIST is set, which env.sh does)
  pipi --no-deps --no-build-isolation "$TP/GroundingDINO"
  # simple_knn.cu uses FLT_MAX without <cfloat> (fails with gcc 12): force-include it, upstream file untouched
  NVCC_APPEND_FLAGS="-include cfloat" pipi --no-build-isolation "$ES/submodules/simple-knn"
  pipi --no-build-isolation "$ES/submodules/diff-gaussian-rasterization"
  rm -rf "$ES/submodules/simple-knn/build" "$ES/submodules/diff-gaussian-rasterization/build" "$ES/submodules/"*/*.egg-info
  # kernel-0 copy of the EditSplat rasterizer (ours, generated): upstream adds a fixed 0.3 px^2 2D dilation in
  # forward.cu / backward.cu / apply_weights.cu; our GW scene has the 3D filter baked in and was trained and rendered
  # with kernel_size 0. Same sources with 0.3f -> 0.0f, renamed to diff_gaussian_rasterization_k0 so both coexist;
  # adaptation/es_common.py aliases it as diff_gaussian_rasterization unless --raster inria.
  K0=$TP/diff-gaussian-rasterization-k0
  rm -rf "$K0"; cp -r "$ES/submodules/diff-gaussian-rasterization" "$K0"
  rm -rf "$K0/build" "$K0"/*.egg-info
  mv "$K0/diff_gaussian_rasterization" "$K0/diff_gaussian_rasterization_k0"
  sed -i 's/name="diff_gaussian_rasterization"/name="diff_gaussian_rasterization_k0"/; s/packages=\["diff_gaussian_rasterization"\]/packages=["diff_gaussian_rasterization_k0"]/; s/name="diff_gaussian_rasterization._C"/name="diff_gaussian_rasterization_k0._C"/' "$K0/setup.py"
  sed -i 's/+= 0\.3f;/+= 0.0f;/' "$K0/cuda_rasterizer/forward.cu" "$K0/cuda_rasterizer/backward.cu" "$K0/cuda_rasterizer/apply_weights.cu"
  n=$(grep -c "0\.0f;" "$K0/cuda_rasterizer/forward.cu" "$K0/cuda_rasterizer/backward.cu" "$K0/cuda_rasterizer/apply_weights.cu" | awk -F: '{s+=$2} END {print s}')
  if grep -rq "+= 0\.3f" "$K0/cuda_rasterizer"; then echo "k0 patch incomplete"; exit 1; fi
  grep -q 'diff_gaussian_rasterization_k0._C' "$K0/setup.py" || { echo "k0 setup.py rename failed"; exit 1; }
  echo "k0 rasterizer: dilation lines patched (files with 0.0f: $n)"
  pipi --no-build-isolation "$K0"
  rm -rf "$K0/build" "$K0"/*.egg-info "$TP/GroundingDINO/build"
fi

# ---- weights (HF cache + torch hub cache on /leonardo_work; ImageReward into its own dir) ---------
if has weights; then
  HFCLI=$VENV/bin/huggingface-cli
  # InstructPix2Pix, diffusers layout only (skip the 7.7 GB .ckpt/.safetensors originals and fp16/.bin duplicates)
  "$HFCLI" download timbrooks/instruct-pix2pix model_index.json scheduler/scheduler_config.json \
      feature_extractor/preprocessor_config.json safety_checker/config.json safety_checker/model.safetensors \
      text_encoder/config.json text_encoder/model.safetensors tokenizer/merges.txt tokenizer/special_tokens_map.json \
      tokenizer/tokenizer_config.json tokenizer/vocab.json unet/config.json unet/diffusion_pytorch_model.safetensors \
      vae/config.json vae/diffusion_pytorch_model.safetensors
  # DDIM scheduler config only (run_editing.py: DDIMScheduler.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="scheduler"))
  "$HFCLI" download CompVis/stable-diffusion-v1-4 scheduler/scheduler_config.json
  # ImageReward-v1.0 (RM.load downloads to ~/.cache/ImageReward by default; run_bea.py passes download_root=$W/ImageReward)
  "$HFCLI" download THUDM/ImageReward ImageReward.pt med_config.json --local-dir "$W/ImageReward"
  # BLIP tokenizer (ImageReward) + GroundingDINO text encoder
  "$HFCLI" download bert-base-uncased config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors
  # LangSAM: GroundingDINO SwinB (HF cache) + SAM ViT-H (torch hub cache: torch.hub.load_state_dict_from_url)
  "$HFCLI" download ShilongLiu/GroundingDINO groundingdino_swinb_cogcoor.pth GroundingDINO_SwinB.cfg.py
  mkdir -p "$TORCH_HOME/hub/checkpoints"
  [ -s "$TORCH_HOME/hub/checkpoints/sam_vit_h_4b8939.pth" ] || \
      curl -L --fail -o "$TORCH_HOME/hub/checkpoints/sam_vit_h_4b8939.pth" https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
  # LPIPS(net='vgg') backbone (torchvision vgg16) - already in $TORCH_HOME/hub/checkpoints on this machine
  [ -s "$TORCH_HOME/hub/checkpoints/vgg16-397923af.pth" ] || \
      curl -L --fail -o "$TORCH_HOME/hub/checkpoints/vgg16-397923af.pth" https://download.pytorch.org/models/vgg16-397923af.pth
  # CLIP ViT-L/14 for our metrics (adaptation/render_eval.py)
  "$HFCLI" download openai/clip-vit-large-patch14 config.json merges.txt model.safetensors preprocessor_config.json \
      special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json
fi

# ---- check (imports only; the offline model-load checks are in adaptation/README.md) -----------------
if has check; then
  cd "$ES" && "$PY" -c "
import torch, diffusers, transformers, ImageReward, lang_sam, groundingdino, segment_anything, clip, lpips, simple_knn._C
import diff_gaussian_rasterization, diff_gaussian_rasterization_k0
from groundingdino import _C
print('torch', torch.__version__, torch.version.cuda, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__)
print('imports ok')"
fi
