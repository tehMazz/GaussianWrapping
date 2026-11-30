# PB-S v2: light from the scene's own shadow with a free offset; used only if it explains >= 15 % of the darkening
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/light_from_scene.py --place $D/place --label 1 --out $D/pbs2 || continue
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('$D/pbs2/light.json'))['usable'] else 1)"; then
    $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pbs2 --light $D/pbs2/light.json
    $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_pbs2 \
        --variant "naive paste=$D/place/composite.ply" --variant "PB (probe shadow)=$D/pb3/composite_pb.ply" \
        --variant "PB-S (light from the scene's own shadow)=$D/pbs2/composite_pb.ply" \
        --variant "QL (Qwen + fitted 3D light)=$D/ql/fit4/composite_fit.ply"
  else
    echo "[pbs] $1: scene light not usable (explained < 0.15)"
  fi
done
