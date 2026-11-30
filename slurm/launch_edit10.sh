#!/bin/bash
# 10-scene test of the final base model (gw_beags_final, BEA-GS 33k) with VoxHammer, two tasks (2026-11-27):
#   completion: TRELLIS generates only the never-observed part of label k, our observed Gaussians stay bit-exact
#               gw_complete.sh prep -> gw_complete_vh.sh (no compare) -> gw_complete.sh union
#               -> output/completion/complete/<s>/k<k>/prep, output/completion/complete_voxhammer/<s>/k<k>, output/completion/complete_union/<s>/k<k>
#   editing:    VoxHammer round trip (prep + roundtrip + metrics) -> output/editing/voxhammer/<s>/roundtrip; the edit jobs
#               (box + preset per scene) are submitted later, after the round trips are checked
# All on the normal QoS (the debug QoS runs only 2 jobs per user). From the repo root:
#   bash slurm/launch_edit10.sh [rt|complete|all|edit] (default all; edit = one Qwen edit per scene, default preset); job ids -> logs/edit10_ids.txt
# GS0 for multi-object scenes: export_beags/without_<k>.ply (VoxHammer/adaptation/merge_gs0.py), else label_0.ply.
set -euo pipefail
ROOT=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap
cd "$ROOT"
WHAT=${1:-all}
O=$ROOT/output
IDS=logs/edit10_ids.txt
SCENES="mip360_bonsai:1 usid_cone:1 usid_cookie:1 usid_sunflower:1 usid_skateboard:1 lerf_figurines:1 lerf_teatime:1
3dovs_bench:3 3dovs_blue_sofa:2 3dovs_covered_desk:4"
COMPLETE_ONLY="usid_carton:1"   # its round trip and edit exist already
SB="sbatch --parsable -A IscrC_P2R-GS --qos=normal"

cams() { case $1 in mip360_*) echo /leonardo_work/IscrC_EditGS/datasets/mip360/${1#mip360_}/opencv_cameras.json ;;
                    *) echo $O/final_edit_pick/cams/$1.json ;; esac; }

if [ "$WHAT" = edit ]; then   # one Qwen edit per scene: the default preset of VoxHammer/adaptation/edits/<s>.json
  for sk in $SCENES; do
    s=${sk%:*} k=${sk#*:}
    d=$O/gw_beags_final/$s
    gs0=$d/export_beags/label_0.ply
    [ -f "$d/export_beags/without_$k.ply" ] && [ "$(ls $d/export_beags/label_*.ply | wc -l)" -gt 2 ] && gs0=$d/export_beags/without_$k.ply
    EJ=$ROOT/VoxHammer/adaptation/edits/$s.json
    ed=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["default"])' "$EJ")
    E="MESH=$d/mesh/label_$k.ply,GS1=$d/export_beags/label_$k.ply,GS0=$gs0,CAMS=$(cams $s)"
    j=$(cd VoxHammer && $SB --time=00:45:00 -J VH_${s}_edit \
          --export=ALL,$E,RT=$O/voxhammer/$s/roundtrip,EDITS_JSON=$EJ,EDIT=$ed,INPAINTER=qwen,OUT=$O/voxhammer/$s/edit_${ed}_qwen \
          adaptation/kitchen_edit.sbatch)
    echo "$s edit $ed $j" | tee -a $IDS
  done
  exit 0
fi

for sk in $SCENES $([ "$WHAT" = rt ] || echo $COMPLETE_ONLY); do
  s=${sk%:*} k=${sk#*:}
  d=$O/gw_beags_final/$s
  if [ "$WHAT" != complete ] && [[ " $COMPLETE_ONLY " != *" $sk "* ]]; then
    gs0=$d/export_beags/label_0.ply
    [ -f "$d/export_beags/without_$k.ply" ] && [ "$(ls $d/export_beags/label_*.ply | wc -l)" -gt 2 ] && gs0=$d/export_beags/without_$k.ply
    E="MESH=$d/mesh/label_$k.ply,GS1=$d/export_beags/label_$k.ply,GS0=$gs0,CAMS=$(cams $s)"
    j=$(cd VoxHammer && $SB --time=00:30:00 -J VH_${s}_rt \
          --export=ALL,$E,OUT=$O/voxhammer/$s/roundtrip,STEPS=prep+roundtrip+metrics adaptation/kitchen_roundtrip.sbatch)
    echo "$s rt $j" | tee -a $IDS
  fi
  if [ "$WHAT" != rt ]; then
    M=output/recon/gw_beags_final/$s/beags
    j1=$($SB --time=01:00:00 -J cprep_$s --export=ALL,STAGES=prep slurm/gw_complete.sh $s $M $k)
    j2=$($SB --time=01:00:00 -J cvh_$s --dependency=afterok:$j1 \
           --export=ALL,SCENE=$s,K=$k,MODEL=$M,CAMS=$(cams $s),STEPS=gs1+prep+mask+cond+voxhammer+splice+merge \
           slurm/gw_complete_vh.sh)
    j3=$($SB --time=01:00:00 -J cunion_$s --dependency=afterok:$j2 --export=ALL,STAGES=union slurm/gw_complete.sh $s $M $k)
    echo "$s complete $j1 $j2 $j3" | tee -a $IDS
  fi
done
