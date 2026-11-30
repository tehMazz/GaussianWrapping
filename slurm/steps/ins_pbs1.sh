# PB-S: light measured on the real shadow of the scene's own object (label 1), then PB with that light
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/light_from_scene.py --place $D/place --label 1 --out $D/pbs || { echo "[pbs] light failed $1"; continue; }
  $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pbs --light $D/pbs/light.json
  $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_pbs \
      --variant "naive paste=$D/place/composite.ply" --variant "PB (probe shadow)=$D/pb3/composite_pb.ply" \
      --variant "PB-S (light from the scene's own shadow)=$D/pbs/composite_pb.ply" \
      --variant "QL (Qwen + fitted 3D light)=$D/ql/fit4/composite_fit.ply" \
      --variant "VF (Qwen key + VACE + light fit)=$D/vf/fit4/composite_fit.ply"
done
