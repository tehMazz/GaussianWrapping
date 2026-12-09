# RL: the full chain on one pair, for the showcase. Object match first (RL-A1, a1/), then the whole-scene relight
# fitted on top of it (START_PLY of rl_s4.sh), then one grid + orbit video of the stages -> <results>/chain/.
#   PAIR=kitchen|plaza   (needs a1/ and the clips of the looks below)
# Only brightness-only targets (--target_kind lum): they are built from renders of START_PLY, so the object keeps
# its matched look. A raw or tone target would pull it back to the naive paste the clips were made from.
source slurm/steps/rl_pair.sh
export START_PLY=$KR/a1/composite_fit.ply TAG=_on_a1
case $PAIR in
  kitchen) T=mip360_kitchen
           LOOK=sun_lo FITS="depth14_lum"; source slurm/steps/rl_s4.sh
           LOOK=evening_b FITS="tcl_lum"; source slurm/steps/rl_s4.sh
           ST="--variant 'whole scene relit: low sun (VACE 14B)=$KR/b_depth14_sun_lo_lum_on_a1/composite_fit.ply'"
           ST="$ST --variant 'whole scene relit: evening lamp (TC-Light)=$KR/b_tcl_evening_b_lum_on_a1/composite_fit.ply'";;
  plaza)   T=usid_carton
           LOOK=dusk_b FITS="tone_lum"; source slurm/steps/rl_s4.sh
           LOOK=sun_b FITS="tcl_lum"; source slurm/steps/rl_s4.sh
           ST="--variant 'whole scene relit: dusk (colour grade)=$KR/b_tone_dusk_b_lum_on_a1/composite_fit.ply'"
           ST="$ST --variant 'whole scene relit: warm sun (TC-Light)=$KR/b_tcl_sun_b_lum_on_a1/composite_fit.ply'";;
esac
V="--variant 'target scene=output/recon/gw_beags_final/$T/export_beags/point_cloud.ply'"
V="$V --variant 'object inserted (naive paste)=$K/place_sh/composite.ply'"
V="$V --variant 'object matched to the scene (DOT3D)=$KR/a1/composite_fit.ply' $ST"
eval "$PY gaussian_wrapping/insertion/render_views.py --place $K/place_sh --out $KR/chain $V"
