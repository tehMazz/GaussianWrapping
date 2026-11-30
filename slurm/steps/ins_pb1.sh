# base renders + PB arm + renders with PB, both pairs
for pr in "mip360_kitchen sunflower" "usid_carton bulldozer"; do
  set -- $pr; D=$O/$1/$2; T=output/recon/gw_beags_final/$1/export_beags/point_cloud.ply
  $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_base --aux \
      --variant "target scene=$T" --variant "naive paste=$D/place/composite.ply"
  $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb --ablations
  $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_pb \
      --variant "naive paste=$D/place/composite.ply" --variant "PB relight only=$D/pb/composite_relight_only.ply" \
      --variant "PB shadow only=$D/pb/composite_shadow_only.ply" --variant "PB full=$D/pb/composite_pb.ply"
done
