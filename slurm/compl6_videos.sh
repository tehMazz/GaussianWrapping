#!/bin/bash
#SBATCH --job-name=compl6_videos
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.out
# compl6 videos (GLOSSARY.md "compl6 videos"): per object, 360-degree orbit videos of every object-completion arm side
# by side (gaussian_wrapping/completion_videos.py). From the repo root:
#   sbatch slurm/compl6_videos.sh                         all 6 compl6 objects
#   sbatch slurm/compl6_videos.sh usid_carton mip360_bonsai   only these (completion name or scene name)
#   DRY_RUN=1 bash slurm/compl6_videos.sh [names]         login node, no GPU: which panels each video would have
# Env knobs: TAGS (2b-invert tags, default "t090 t050_sm"), INVERT_RULE (notknown | unknown), VIDEOS ("completed
# generators"), VIDEO_ARGS (more completion_videos.py flags, e.g. "--frames 48 --render_px 540").
# Per object -> output/completion/complete_compare/<name>/k<k>/videos/{completed,generators,baselines}.mp4 (+ .jpg poster, _sheet.jpg contact
# sheet, _panels/, sources.json). Arms that are not on disk yet are skipped and listed in the log and sources.json; a
# video that fails to encode is logged in sources.json while the other video is still written (that object counts as
# failed); one failing object does not stop the others (the job exits 1 at the end if any failed). If 1 h is not
# enough for all 6, split the list over two jobs.
set -uo pipefail
ROOT=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap
cd "$ROOT"
source slurm/common.sh
TAGS=${TAGS:-t090 t050_sm}
INVERT_RULE=${INVERT_RULE:-notknown}
VIDEOS=${VIDEOS:-completed generators baselines}
VIDEO_ARGS=${VIDEO_ARGS:-}
BASE_ITER=33000
# scene:k:name (name = completion output name; the kitchen's is mip360_kitchen_final)
OBJS="3dovs_blue_sofa:2:3dovs_blue_sofa 3dovs_covered_desk:4:3dovs_covered_desk 3dovs_bench:3:3dovs_bench
mip360_kitchen:1:mip360_kitchen_final mip360_bonsai:1:mip360_bonsai usid_carton:1:usid_carton"

want=" $* "
fails=()
for o in $OBJS; do
  IFS=: read -r s k name <<< "$o"
  if [ $# -gt 0 ] && [[ "$want" != *" $name "* ]] && [[ "$want" != *" $s "* ]]; then continue; fi
  echo "=== $name k$k ($(date +%T))"
  # shellcheck disable=SC2086
  if ! "$PY" gaussian_wrapping/completion_videos.py -m "output/recon/gw_beags_final/$s/beags" --iteration $BASE_ITER \
      --label "$k" --name "$name" --tags $TAGS --invert_rule "$INVERT_RULE" --videos $VIDEOS $VIDEO_ARGS \
      ${DRY_RUN:+--dry_run}; then
    echo "[FAIL] $name k$k"; fails+=("$name")
  fi
done
if [ ${#fails[@]} -gt 0 ]; then echo "compl6_videos: failed: ${fails[*]}"; exit 1; fi
echo "compl6_videos OK"
