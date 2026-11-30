# VF fit (3D light model on the 80 VACE frames) + final renders: target | naive | PB | QF | QL | PB+QL | VF
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower"; do
  set -- $pr; D=$O/$1/$2; T=output/recon/gw_beags_final/$1/export_beags/point_cloud.ply
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind orbit --frames 0:80 --aux $D/renders_base/aux \
      --targets $D/vf/vace3/frames --out $D/vf/fit4 --colour_model light --shadow_radius 1.4 --iters 800 \
      || echo "[vf] fit failed for $1"
  V="--variant 'target scene=$T' --variant 'naive paste=$D/place/composite.ply'"
  V="$V --variant 'PB (physically based)=$D/pb3/composite_pb.ply' --variant 'QF (Qwen per view + fit)=$D/qf/fit6/composite_fit.ply'"
  V="$V --variant 'QL (Qwen + fitted 3D light)=$D/ql/fit4/composite_fit.ply' --variant 'PB+QL=$D/pbql/fit/composite_fit.ply'"
  [ -f $D/vf/fit4/composite_fit.ply ] && V="$V --variant 'VF (Qwen key + VACE + light fit)=$D/vf/fit4/composite_fit.ply'"
  eval "$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_final $V"
done
