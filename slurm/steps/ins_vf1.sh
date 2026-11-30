# VF fit (81 VACE frames, orbit cameras) + the final 5-column comparison, both pairs
for pr in "mip360_kitchen sunflower" "usid_carton bulldozer"; do
  set -- $pr; D=$O/$1/$2; T=output/recon/gw_beags_final/$1/export_beags/point_cloud.ply
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind orbit --frames 0:80 --aux $D/renders_base/aux \
      --targets $D/vf/vace/frames --out $D/vf/fit --gate_db 18 || echo "[vf] fit failed for $1"
  V="--variant 'target scene=$T' --variant 'naive paste=$D/place/composite.ply'"
  V="$V --variant 'PB (physically based)=$D/pb2/composite_pb.ply' --variant 'QF (Qwen per view + fit)=$D/qf/fit/composite_fit.ply'"
  [ -f $D/vf/fit/composite_fit.ply ] && V="$V --variant 'VF (Qwen key + VACE + fit)=$D/vf/fit/composite_fit.ply'"
  eval "$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_final $V"
done
