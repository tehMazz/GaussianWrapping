# RL wave 2, RL-A1: DOT3D relights the object in every orbit frame, then the direct fit (mode A).
#   STAGE=smoke          8 kitchen frames: does our wrapper give sane pictures, how fast, how much memory
#   STAGE=full PAIR=kitchen|plaza   80 frames, fit a1/, comparison grid compare_a1/
STAGE=${STAGE:-smoke}; PAIR=${PAIR:-kitchen}
# DOT3D runs in the si_inp env (the FLUX env of the 2D inpainters): the qwenedit env has no protobuf for the T5 tokenizer
SPY="env PYTHONPATH= HF_HUB_OFFLINE=1 /leonardo_work/IscrC_EditGS/si_envs/si_inp/bin/python"
case $PAIR in
  kitchen) T=mip360_kitchen; A=sunflower;;
  plaza)   T=usid_carton; A=bulldozer;;
  *) echo "[rl] unknown pair $PAIR"; exit 1;;
esac
D=$O/$T/$A; DR=output/relighting/insertion/$T/$A; CL=$DR/clip_orbit
if [ $STAGE = smoke ]; then
  $SPY gaussian_wrapping/insertion/rl_dot3d.py --clip $CL --out $DR/dot3d_smoke --limit 8
else
  if [ ! -f $CL/clip.json ]; then $PY gaussian_wrapping/insertion/rl_prep.py clip --place $D/place_sh --out $CL; fi
  $SPY gaussian_wrapping/insertion/rl_dot3d.py --clip $CL --out $DR/dot3d
  $PY gaussian_wrapping/insertion/rl_fit.py --mode A --place $D/place_sh --base_ply $D/place_sh/composite.ply \
      --cams $CL/cameras.json --aux $CL/aux --targets $DR/dot3d/frames --out $DR/a1 --shadow_radius 1.4 --iters 1500
  V="--variant 'target scene=output/recon/gw_beags_final/$T/export_beags/point_cloud.ply'"
  V="$V --variant 'naive paste=$D/place_sh/composite.ply'"
  V="$V --variant 'VF (old: VACE frames + 3D light fit)=$D/vf/fit_sh/composite_fit.ply'"
  V="$V --variant 'RL-A0 (VACE frames, direct fit)=$DR/a0/composite_fit.ply'"
  V="$V --variant 'RL-A1 (DOT3D per frame, direct fit)=$DR/a1/composite_fit.ply'"
  eval "$PY gaussian_wrapping/insertion/render_views.py --place $D/place_sh --out $DR/compare_a1 $V" \
      || echo "[rl] compare_a1 failed"
fi
