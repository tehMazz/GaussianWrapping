#!/bin/bash
#SBATCH --job-name=si_dl_inp
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
# Downloads for the SI native-inpainter bake-off (InstantX Qwen-Image ControlNet-Inpainting, OSOR SDXL + FLUX-Fill).
# Cache: /leonardo_work/IscrC_EditGS/hf_cache_si (NOT the scratch HF_HOME). Skips duplicate files:
#   Qwen-Image: transformer + configs only (text encoder / VAE reused from Qwen-Image-Edit-2511)
#   FLUX.1-Fill-dev: diffusers folders only (no single-file flux1-fill-dev.safetensors)
#   SDXL-Inpainting 0.1: fp16 variant only;  OSOR: phase 2 weights only
set -uo pipefail
export HF_HUB_CACHE=/leonardo_work/IscrC_EditGS/hf_cache_si
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p "$HF_HUB_CACHE"
PYQ=/leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python
dl() { echo "[dl] $1 [$(date +%T)]"; $PYQ -c "
import sys; from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], allow_patterns=sys.argv[2].split(',') if sys.argv[2] else None)
print('[dl] done', p)" "$1" "${2:-}" || echo "[dl] FAILED $1"; }
dl InstantX/Qwen-Image-ControlNet-Inpainting ""
dl QinmingZhou/OSOR "*phase2*,*.md,*.json,*.yaml"
dl diffusers/stable-diffusion-xl-1.0-inpainting-0.1 "*.json,*.txt,*fp16.safetensors,tokenizer*/*"
dl Qwen/Qwen-Image "model_index.json,transformer/*,scheduler/*,tokenizer/*"
dl black-forest-labs/FLUX.1-Fill-dev "model_index.json,transformer/*,text_encoder/*,text_encoder_2/*,tokenizer/*,tokenizer_2/*,vae/*,scheduler/*"
du -sh "$HF_HUB_CACHE"/models--* ; echo "si_dl_inpainters OK [$(date +%T)]"
