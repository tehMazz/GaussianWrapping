#!/bin/bash
#SBATCH --job-name=dot3d_upload
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
# Copy the DOT3D folder (its transformer, its pipeline file, its licence, and flux_parts/ = the FLUX VAE, CLIP, T5 and
# tokenizers) to the checkpoint folder on OneDrive, from where the BakerH VM takes it. No GPU. It runs on the serial
# partition because the login node stops any process after 600 s of CPU, and one file here is 23.8 GB.
#   sbatch -A IscrC_P2R-GS slurm/dot3d_upload.sh
#   SRC  the local folder (links are followed)     REMOTE  an rclone path
# Writes CHECKSUMS.sha256 into the folder first, so the VM can verify the download (sha256sum -c CHECKSUMS.sha256).
# Safe to rerun: files already on the remote with the same size and hash are skipped.
set -euo pipefail
SRC=${SRC:-/leonardo_work/IscrC_EditGS/weights/dot3d}
REMOTE=${REMOTE:-fbk:leonardo_ckpts/weights/dot3d}
RCLONE=${RCLONE:-$(command -v rclone || echo $HOME/bin/rclone)}
cd "$SRC"
if [ ! -s CHECKSUMS.sha256 ]; then
  find -L . -type f -not -path './__pycache__/*' -not -path './.cache/*' -not -name 'CHECKSUMS.sha256*' -print0 \
    | sort -z | xargs -0 sha256sum > CHECKSUMS.sha256.tmp
  mv CHECKSUMS.sha256.tmp CHECKSUMS.sha256
fi
echo "[dot3d_upload] $(wc -l < CHECKSUMS.sha256) files, $(du -shL . | cut -f1) -> $REMOTE [$(date +%T)]"
"$RCLONE" copy -L "$SRC" "$REMOTE" --exclude '__pycache__/**' --exclude '.cache/**' \
  --transfers 2 --onedrive-chunk-size 100M --stats 60s --stats-one-line -v
echo "[dot3d_upload] check [$(date +%T)]"
"$RCLONE" check -L "$SRC" "$REMOTE" --exclude '__pycache__/**' --exclude '.cache/**' --one-way
"$RCLONE" size "$REMOTE"
echo "dot3d_upload OK [$(date +%T)]"
