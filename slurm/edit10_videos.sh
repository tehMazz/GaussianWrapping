#!/bin/bash
#SBATCH --job-name=edit10_videos
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# 360-degree orbit videos of the edit10 objects (VoxHammer/adaptation/orbit_video.py). From the repo root:
#   sbatch slurm/edit10_videos.sh [LIST]      LIST: lines "scene k edit_run_dir" (default logs/edit10_final_runs.txt)
# Per scene:
#   completion: export the Union model (export_3dgs_ply.py --split_labels -> complete_union/<s>/k<k>/export/) and
#               render ours (gw_beags_final export_beags/label_k.ply) | Union (export/label_k.ply)
#               -> output/completion/complete_union/<s>/k<k>/orbit.mp4 (+ orbit.jpg poster)
#   edit:       ours (label_k.ply) | edited (<run>/splice/label_1_edited.ply) -> <run>/orbit.mp4 (+ orbit.jpg)
# Orbit: TRELLIS frame of output/editing/voxhammer/<s>/roundtrip (Z up), 96 frames at 20 deg elevation, 24 fps.
set -euo pipefail
ROOT=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap
cd "$ROOT"
LIST=${1:-logs/edit10_final_runs.txt}
O=output

( source slurm/common.sh
  while read -r s k run; do
    m=$O/complete_union/$s/k$k/model
    [ -f $O/complete_union/$s/k$k/export/label_$k.ply ] || "$PY" gaussian_wrapping/export_3dgs_ply.py -m "$m" --split_labels
  done < "$LIST" )

( set +u; source VoxHammer/adaptation/runtime_env.sh; set -u; cd "$ROOT"
  while read -r s k run; do
    T=$O/voxhammer/$s/roundtrip/transform.json
    ours=$O/gw_beags_final/$s/export_beags/label_$k.ply
    python VoxHammer/adaptation/orbit_video.py --transform $T --out $O/complete_union/$s/k$k/orbit.mp4 \
      --panel "ours (observed + GW hidden-side guess)=$ours" --panel "Union (ours observed + TRELLIS unseen)=$O/complete_union/$s/k$k/export/label_$k.ply"
    python VoxHammer/adaptation/orbit_video.py --transform $T --out $run/orbit.mp4 \
      --panel "before (ours)=$ours" --panel "after (VoxHammer edit, spliced)=$run/splice/label_1_edited.ply"
  done < "$LIST" )
echo "edit10_videos OK"
