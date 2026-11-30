#!/bin/bash
# compl6: object-completion comparison on 6 objects of the final base model (gw_beags_final, BEA-GS 33k), 2026-11-27.
# Forward captures: 3dovs_blue_sofa k2 (pig), 3dovs_covered_desk k4 (Pooh), 3dovs_bench k3 (cat).
# 360 captures: mip360_kitchen k1 (bulldozer, outputs named mip360_kitchen_final: the older kitchen arms ran on another
# model), mip360_bonsai k1, usid_carton k1.
# Existing arms launched here (normal QoS, job ids -> logs/compl6_ids.txt):
#   views-only TRELLIS (gs_free) + TRELLIS + 3D pinned (gs)  -> output/completion/complete_gs/<name>/k<k>/{gen,model,renders_labels}
#   Pixal3D (mesh = mesh_gen + mesh_merge with gw_beags_final/<s>/mesh/tets.npz) -> output/completion/complete_mesh/<name>/k<k>
#   LSRM (cond gw)                                           -> output/completion/complete_lsrm/<name>/k<k>/gen
#   kitchen only: prep, TRELLIS + 3D (VoxHammer), Union (the other five have them from edit10)
# The new arms (2a without the empty-space rule, 2b inversion) are launched separately once built.
#   bash slurm/launch_compl6.sh
set -euo pipefail
ROOT=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap
cd "$ROOT"
IDS=logs/compl6_ids.txt
SB="sbatch --parsable -A IscrC_P2R-GS --qos=normal"
# scene k name
OBJS="3dovs_blue_sofa:2:3dovs_blue_sofa 3dovs_covered_desk:4:3dovs_covered_desk 3dovs_bench:3:3dovs_bench
mip360_kitchen:1:mip360_kitchen_final mip360_bonsai:1:mip360_bonsai usid_carton:1:usid_carton"

for o in $OBJS; do
  IFS=: read -r s k name <<< "$o"
  M=output/recon/gw_beags_final/$s/beags
  SUF=${name#$s}                       # "_final" for kitchen, "" otherwise
  dep=""
  if [ ! -f output/completion/complete/$name/k$k/prep/object.json ]; then
    jp=$($SB --time=00:30:00 -J cprep_$name --export=ALL,STAGES=prep,NAME_SUFFIX=$SUF slurm/gw_complete.sh $s $M $k)
    dep="--dependency=afterok:$jp"; echo "$name prep $jp" | tee -a $IDS
  fi
  jt=$($SB --time=01:30:00 -J ctrellis_$name $dep --export=ALL,STAGES="gs_free gs",NAME_SUFFIX=$SUF slurm/gw_complete.sh $s $M $k)
  jm=$($SB --time=02:30:00 -J cpixal_$name $dep --export=ALL,STAGES=mesh,NAME_SUFFIX=$SUF slurm/gw_complete.sh $s $M $k output/recon/gw_beags_final/$s/mesh/tets.npz)
  jl=$($SB --time=01:00:00 -J clsrm_$name $dep --export=ALL,SCENE=$name,K=$k,CONDS=gw,PREP=output/completion/complete/$name/k$k/prep,OUT=output/completion/complete_lsrm/$name/k$k slurm/gw_lsrm.sh)
  echo "$name trellis $jt pixal3d $jm lsrm $jl" | tee -a $IDS
  if [ "$name" = mip360_kitchen_final ]; then
    jv=$($SB --time=01:00:00 -J cvh_$name $dep --export=ALL,SCENE=$s,K=$k,MODEL=$M,PREP=output/completion/complete/$name/k$k/prep,OUT=output/completion/complete_voxhammer/$name/k$k,STEPS=gs1+prep+mask+cond+voxhammer+splice+merge slurm/gw_complete_vh.sh)
    ju=$($SB --time=00:30:00 -J cunion_$name --dependency=afterok:$jv --export=ALL,STAGES=union,NAME_SUFFIX=$SUF slurm/gw_complete.sh $s $M $k)
    echo "$name voxhammer $jv union $ju" | tee -a $IDS
  fi
done
