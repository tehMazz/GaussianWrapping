#!/bin/bash
#SBATCH --job-name=mono_prior
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# MoGe-2 depth + normal priors for one scene, plus their agreement with the COLMAP points (gaussian_wrapping/mono_prior_prepare.py).
#   sbatch slurm/mono_prior_prepare.sh <scene>     scene: any name in the removal index (spinnerf_7, 3dovs_bed, ...)
# Scene dir and image folder (-i) come from the index; images wider than 1008 px are resized to 1008.
# Output: output/recon/mono_prior/<scene>/moge2/{depth,normal}/<image>.npy, stats.json, viz.jpg
set -euo pipefail
S=${1:?scene}
PY=/leonardo_scratch/fast/IscrC_EditGS/envs/artifixer/bin/python
INDEX=${INDEX:-/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes/index.json}
export HF_HUB_OFFLINE=1
read -r SRC IMG < <($PY -c "
import json, sys
e = json.load(open('$INDEX'))['$S']; a = e['args']
print(e['scene_dir'], a[a.index('-i') + 1] if '-i' in a else 'images')")
set -x
$PY gaussian_wrapping/mono_prior_prepare.py -s "$SRC" -i "$IMG" --max_width 1008 --out output/recon/mono_prior/$S/moge2
set +x
echo "mono_prior $S OK [$(date +%T)]"
