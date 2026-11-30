#!/bin/bash
# Build $ENVS/omni3dedit_official and fetch every weight the offline compute nodes need.
# Run on the login node (compute nodes have no internet). ~15 min + ~25 GB of downloads.
# Differences from requirements.txt:
#   - torch 2.5.1 + the prebuilt xformers 0.0.28.post3 wheel instead of torch 2.5.0 + an xformers git
#     commit (same xformers series, avoids a 40-min source build); jupyter/gevent/embreex/yt-dlp dropped.
#   - basicsr 1.4.2 imports torchvision.transforms.functional_tensor, gone since torchvision 0.17
#     (their own pin, 0.20, has the same problem); patched in site-packages to .functional.
#   - seva/modules/preprocessor.py unpacks ``ori_imgs, images = load_and_preprocess_images(...)``: the authors
#     ran a locally modified VGGT. The pinned upstream commit returns only the tensor, so the env's copy of
#     vggt/utils/load_fn.py gets a wrapper that also returns the original PIL images (only their sizes are
#     used, to rescale the intrinsics). The file is copied first: uv hard-links site-packages to its cache.
# Weights:
#   - checkpoints/omni3dedit_remove.ckpt (HF mutou0308/Omni3DEdit), sdxl-vae/ (stabilityai/sdxl-vae),
#     facebook/VGGT-1B and laion ViT-H-14 into the HF cache.
#   - stabilityai/stable-virtual-camera (SEVA; test_step loads it as the zero-shot baseline) is GATED:
#     request access on huggingface.co with the account whose token is in ~/.cache/huggingface/token.
#   - stabilityai/stable-diffusion-2-1-base (the SEVA VAE) was taken down from HF; the identical files
#     from the public mirror sd2-community/stable-diffusion-2-1-base (same LFS sha256) are linked into
#     the HF cache under the original repo id, so the unmodified code resolves it offline.
set -e
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/env.sh >/dev/null 2>&1
export TMPDIR=/leonardo_scratch/fast/IscrC_EditGS/tmp_amazzucc
REPO=/leonardo_work/IscrC_EditGS/repos/CVPR2027/Omni3DEdit
uv venv --python 3.10 --managed-python --allow-existing $ENVS/omni3dedit_official
source $ENVS/omni3dedit_official/bin/activate
uv pip install torch==2.5.1 torchvision==0.20.1 xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu124
grep -v -E '^(torch|torchvision|torchaudio|triton|xformers|nvidia-|-e |jupyter|notebook|ipykernel|ipywidgets|widgetsnbextension|gevent|embreex|yt-dlp)' \
    $REPO/requirements.txt > $TMPDIR/omni3dedit_reqs.txt
uv pip install -r $TMPDIR/omni3dedit_reqs.txt
uv pip install --no-deps "git+https://github.com/facebookresearch/vggt.git@b02cc03ceee70821ed1231a530c1992507ef9862"
SP=$(python -c "import site; print(site.getsitepackages()[0])")
sed -i 's/from torchvision.transforms.functional_tensor import/from torchvision.transforms.functional import/' $SP/basicsr/data/degradations.py
LF=$SP/vggt/utils/load_fn.py; cp $LF $LF.own && mv $LF.own $LF
grep -q _load_and_preprocess_images_tensor $LF || cat >> $LF <<'PY'


# Omni-3DEdit (seva/modules/preprocessor.py) was written against a locally modified VGGT whose
# loader also returns the original PIL images; added here (env-side) so their code runs unmodified.
_load_and_preprocess_images_tensor = load_and_preprocess_images


def load_and_preprocess_images(image_path_list, mode="crop"):
    originals = [Image.open(p).convert("RGB") for p in image_path_list]
    return originals, _load_and_preprocess_images_tensor(image_path_list, mode=mode)
PY
cd /
python -c "import torch, xformers, vggt, open_clip, pytorch_lightning, basicsr; print('omni3dedit_official env ok', torch.__version__)"

export HF_TOKEN=$(cat ~/.cache/huggingface/token 2>/dev/null || true)
hf download mutou0308/Omni3DEdit omni3dedit_remove.ckpt --local-dir $REPO/checkpoints
hf download stabilityai/sdxl-vae sdxl_vae.safetensors --local-dir $REPO/sdxl-vae
hf download facebook/VGGT-1B
python -c "import open_clip; open_clip.create_model_and_transforms('ViT-H-14', pretrained='laion2b_s32b_b79k')"
hf download sd2-community/stable-diffusion-2-1-base vae/config.json vae/diffusion_pytorch_model.safetensors --local-dir $REPO/sd21base
# Offline lookups want a 40-hex snapshot id and real file entries (not a linked directory).
C=$HF_HOME/hub/models--stabilityai--stable-diffusion-2-1-base; H=$(echo -n sd2-community/stable-diffusion-2-1-base | sha1sum | cut -c1-40)
mkdir -p $C/refs $C/snapshots/$H/vae && echo -n $H > $C/refs/main
for f in config.json diffusion_pytorch_model.safetensors; do ln -sf $REPO/sd21base/vae/$f $C/snapshots/$H/vae/$f; done
hf download stabilityai/stable-virtual-camera model.safetensors config.yaml \
    || echo "!! stable-virtual-camera is gated: request access on huggingface.co, then rerun this line"
