# final renders v6 (shadow fade): target | naive | PB | QF | QL | QL-P | PB+QL | VF, 6 views + 80-frame orbit
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower" "lerf_teatime sunflower"; do
  set -- $pr; D=$O/$1/$2; T=output/recon/gw_beags_final/$1/export_beags/point_cloud.ply
  V="--variant 'target scene=$T' --variant 'naive paste=$D/place/composite.ply'"
  V="$V --variant 'PB (physically based)=$D/pb8/composite_pb.ply' --variant 'QF (Qwen per view + fit)=$D/qf/fit6/composite_fit.ply'"
  V="$V --variant 'QL (Qwen + fitted 3D light)=$D/ql/fit5/composite_fit.ply' --variant 'QL-P (sun dir from probe)=$D/qlp/fit2/composite_fit.ply'"
  V="$V --variant 'PB+QL=$D/pbql/fit5/composite_fit.ply'"
  [ -f $D/vf/fit5/composite_fit.ply ] && V="$V --variant 'VF (Qwen key + VACE + light fit)=$D/vf/fit5/composite_fit.ply'"
  eval "$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_final6 $V"
done
