#!/bin/bash
# SI frozen method on the 15-scene set (HANDOFF_SCENE_INPAINT Phase 4). Login node: snapshots the code into
# $TMP/snap_si_<RUN> and submits one slurm/si_scene.sh job per scene (normal QoS, 1h30). GT scenes also write
# benchmark renders as method $METHOD. Usage:  RUN=final METHOD=gwsi bash slurm/si_launch15.sh [scene ...]
# Scene set: 9 with GT (4 SPIn-NeRF, 5 360-USID) + 6 visual-only. mip360_garden from the handoff's proposal is
# replaced by llff_fortress: in garden label 1 is the table, removing it leaves its vase floating (a label issue).
set -euo pipefail
RUN=${RUN:-final}
METHOD=${METHOD:-gwsi}
TMP=/leonardo_work/IscrC_EditGS/tmp_amazzucc
REPO=$(cd "$(dirname "$0")/.." && pwd)
SCENES=${*:-"spinnerf_7 spinnerf_2 spinnerf_book spinnerf_trash usid_carton usid_sunflower usid_cone usid_cookie usid_plant mip360_kitchen mip360_bonsai llff_fortress 3dovs_bench 3dovs_table llff_horns"}
S=$TMP/snap_si_$RUN
mkdir -p "$S"
rsync -a --delete "$REPO/gaussian_wrapping" "$REPO/slurm" "$S/"
ln -sfn "$REPO/output" "$S/output"; ln -sfn "$REPO/logs" "$S/logs"
cd "$S"
for s in $SCENES; do
  B=""
  case "$s" in
    spinnerf_*) B="BENCH_DS=SPIn-NeRF BENCH_SCENE=${s#spinnerf_}" ;;
    usid_*)     B="BENCH_DS=360-USID BENCH_SCENE=${s#usid_}" ;;
  esac
  EXTRA=""
  [ "$s" = llff_horns ] && EXTRA="CLEAN_EXTRA=--box_pad=-1"
  j=$(env SCENE=$s RUN=$RUN REUSE=${REUSE:-} BENCH_METHOD=$METHOD $B $EXTRA \
      sbatch --parsable -A IscrC_P2R-GS -J si_${RUN}_$s --export=ALL slurm/si_scene.sh)
  echo "$s $j"
done | tee "$REPO/logs/si_launch15_${RUN}.txt"
