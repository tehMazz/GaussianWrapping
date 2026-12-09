#!/usr/bin/env bash
# BakerH VM: build the small Python env that runs DOT3D, and check its weights folder. Run once, from anywhere:
#
#   bash scripts/bakerh/dot3d_setup.sh
#
# Steps (a finished step is skipped on a rerun):
#   1. venv   $DOT3D_VENV (default <repo>/.venv-dot3d), Python 3.11, built with uv
#   2. pip    torch (CUDA 12.1 wheels, the build the VM's driver already runs), diffusers, transformers, ...
#             and imageio-ffmpeg: its ffmpeg has H.264, which the fit and the comparison need for their videos
#   3. files  the weights folder $DOT3D_DIR (default <repo>/checkpoints/dot3d) holds everything; VERIFY=1 also
#             checks every file against CHECKSUMS.sha256 (about 3 minutes for 32 GB)
#   4. import the env sees the GPU and DOT3D's own pipeline file loads in it
# The weights are on OneDrive: leonardo_ckpts/weights/dot3d (32 GB; link in docs/ONEDRIVE_CHECKPOINTS.md). Copy that
# folder, with its sub-folders, to $DOT3D_DIR. Research use only (Inria licence in the folder; flux_parts/ is under the FLUX.1 [dev] licence).
# Writes output/bakerh_logs/dot3d_setup/SETUP_REPORT.txt; its last line is SETUP OK or SETUP FAIL: <steps>.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
DOT3D_VENV=${DOT3D_VENV:-$ROOT/.venv-dot3d}
DOT3D_DIR=${DOT3D_DIR:-$ROOT/checkpoints/dot3d}
DOT3D_PYVER=${DOT3D_PYVER:-3.11}
TORCH_SPEC=${TORCH_SPEC:-torch==2.5.1}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}
VERIFY=${VERIFY:-0}
GPU=${GPU:-1}
LOG_DIR=${LOG_DIR:-$ROOT/output/bakerh_logs/dot3d_setup}
mkdir -p "$LOG_DIR"
REPORT=$LOG_DIR/SETUP_REPORT.txt
DPY=$DOT3D_VENV/bin/python
exec > >(tee "$LOG_DIR/setup.log") 2>&1
failed=()
step() {  # step NAME CMD...: run, print OK/FAIL, remember failures
  local name=$1; shift
  echo; echo "=== $name"
  if "$@"; then echo "OK   $name" | tee -a "$REPORT"; else echo "FAIL $name" | tee -a "$REPORT"; failed+=("$name"); fi
}
venv() {
  command -v uv > /dev/null || [ ! -x "$HOME/.local/bin/uv" ] || export PATH="$HOME/.local/bin:$PATH"
  command -v uv > /dev/null || { echo "uv not found (curl -LsSf https://astral.sh/uv/install.sh | sh)"; return 1; }
  [ -x "$DPY" ] || uv venv --python "$DOT3D_PYVER" "$DOT3D_VENV"
}
packages() {
  "$DPY" -c "import torch, diffusers, transformers, sentencepiece, google.protobuf, accelerate, safetensors, PIL, imageio_ffmpeg" \
    2> /dev/null && { echo "already installed"; return 0; }
  uv pip install --python "$DPY" "$TORCH_SPEC" --index-url "$TORCH_INDEX" || return 1
  uv pip install --python "$DPY" diffusers==0.39.0 transformers==4.57.6 sentencepiece==0.2.2 "protobuf>=4.25" \
    accelerate==1.15.0 "safetensors>=0.4.5" "numpy<3" pillow imageio-ffmpeg
}
files() {
  local f rc=0
  [ -f "$DOT3D_DIR/CHECKSUMS.sha256" ] || { echo "missing: $DOT3D_DIR/CHECKSUMS.sha256"; rc=1; }
  # every file of the checksum list must be there and not empty (a cut-off copy is caught by VERIFY=1)
  while read -r _ f; do
    [ -s "$DOT3D_DIR/$f" ] || { echo "missing or empty: $DOT3D_DIR/$f"; rc=1; }
  done < <(cat "$DOT3D_DIR/CHECKSUMS.sha256" 2> /dev/null)
  [ $rc = 0 ] || { echo "copy OneDrive leonardo_ckpts/weights/dot3d to $DOT3D_DIR (or set DOT3D_DIR); link: docs/ONEDRIVE_CHECKPOINTS.md"; return 1; }
  [ "$VERIFY" = 1 ] || { echo "all files present (VERIFY=1 also checks their sha256)"; return 0; }
  (cd "$DOT3D_DIR" && sha256sum --quiet -c CHECKSUMS.sha256)
}
imports() {
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH= "$DPY" - "$DOT3D_DIR" <<'PYEOF'
import importlib.util, os, sys
import torch, diffusers, transformers
print("torch", torch.__version__, "diffusers", diffusers.__version__, "transformers", transformers.__version__)
assert torch.cuda.is_available(), "torch does not see a GPU"
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory / 1e9:.0f} GB (DOT3D peaks at 25 GB on 832x480 frames)")
import imageio_ffmpeg
print("ffmpeg with H.264:", imageio_ffmpeg.get_ffmpeg_exe())
spec = importlib.util.spec_from_file_location("pipeline_dot3d", os.path.join(sys.argv[1], "pipeline_dot3d.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert hasattr(mod, "DOT3DHarmonizationPipeline")
print("DOT3D pipeline file loads")
PYEOF
}
echo "DOT3D setup $(date '+%F %T')  venv $DOT3D_VENV  weights $DOT3D_DIR" | tee "$REPORT"
step "1 venv (uv, Python $DOT3D_PYVER)" venv
step "2 packages ($TORCH_SPEC, diffusers, transformers)" packages
step "3 weights folder" files
step "4 GPU + DOT3D pipeline import" imports
echo
if [ ${#failed[@]} -eq 0 ]; then echo "SETUP OK" | tee -a "$REPORT"; else echo "SETUP FAIL: ${failed[*]}" | tee -a "$REPORT"; exit 1; fi
