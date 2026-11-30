#!/bin/bash
#SBATCH --job-name=vse_video
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --output=logs/%x_%j.out
# VSE result videos of an S3 run dir (gaussian_wrapping/vse_video.py): orbit.mp4 (4 stages x RGB / depth over the 360
# orbit), arc_<A>.mp4 (each arc: original | VACE | fan | chain | depth), fit_fan.mp4 / fit_chain.mp4 (the fits replayed
# in a copy of the run dir, a frame every PROGRESS iterations). ~2 min setup + ~2 min orbit / arcs + ~5 min per fit.
#   RUN      default output/editing/vse/mip360_kitchen/s3/x1/render_x0eval      VIDEOS  default orbit,arcs,fit_fan,fit_chain
#   OUT      default <run parent>/video_<run name>                   PROGRESS default 20
#   FIT_VIEWS 4 (target / render / depth rows) or >= 6 (render-only grid of K0, arc targets and held-out cameras
#            spread by angle to K0; 10 = the before / after diffusion fine-tune view)
#   MODELS   space-separated name=state.pt for VIDEOS=views (one frame per model at the same views)
set -euo pipefail
source slurm/common.sh
RUN=${RUN:-output/editing/vse/mip360_kitchen/s3/x1/render_x0eval}
S=output/editing/vace/mip360_kitchen/smoke
mkdir -p logs
$PY gaussian_wrapping/vse_video.py video -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 --run "$RUN" \
  --s2_run output/editing/vse/mip360_kitchen/s2/depth_warp --hole depth --k_colour render --key_path "$S/path.json" \
  --keyframe "$S/keyframe.png" --videos "${VIDEOS:-orbit,arcs,fit_fan,fit_chain}" \
  --progress_every "${PROGRESS:-20}" --fit_views "${FIT_VIEWS:-4}" ${MODELS:+--models $MODELS} ${OUT:+--video_out "$OUT"} \
  ${EXTRA:-}
