#!/bin/bash
# Contract §2 housekeeping for exported benchmark scenes: drop the intermediate 7k graphdeco checkpoints
# (src3dgs/ and refit/3dgs/). Final models, raw Omni-3DEdit outputs and renders stay.
#   bash adaptation/bench_cleanup.sh
set -euo pipefail
cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/Omni3DEdit
for m in output/360-USID/* output/SPIn-NeRF/*; do
    ds=$(basename $(dirname $m)); s=$(basename $m)
    r=../benchmark/results/$ds/$s
    [ -f $r/omni3dedit/meta.json ] && rm -rf $m/src3dgs/point_cloud/iteration_7000 && echo "cleaned $m/src3dgs"
    [ -f $r/omni3dedit_refit/meta.json ] && rm -rf $m/refit/3dgs/point_cloud/iteration_7000 && echo "cleaned $m/refit"
done
exit 0
