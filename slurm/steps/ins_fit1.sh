# PB v2 (probe fill, full-hemisphere shadow), bulldozer base re-render (close orbit), QF fit, comparison renders,
# VACE inputs for kitchen
D=$O/usid_carton/bulldozer; T=output/recon/gw_beags_final/usid_carton/export_beags/point_cloud.ply
$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_base --aux \
    --variant "target scene=$T" --variant "naive paste=$D/place/composite.ply"
for pr in "mip360_kitchen sunflower" "usid_carton bulldozer"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb2 --ablations
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen --out $D/qf/fit
  $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_cmp1 \
      --variant "naive paste=$D/place/composite.ply" --variant "PB (physically based)=$D/pb2/composite_pb.ply" \
      --variant "QF (Qwen per view + fit)=$D/qf/fit/composite_fit.ply"
done
D=$O/mip360_kitchen/sunflower
$PY gaussian_wrapping/insertion/vace_prep.py --place $D/place --renders $D/renders_base --key $D/qf/qwen/orbit000.png \
    --out $D/vf/vace_in
