# PB v6 (uniform SH radiance scaling) + PB+QL v3 on it, all three pairs
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower" "lerf_teatime sunflower"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb6
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --cams $D/renders_base/cameras.json --kind views \
      --aux $D/renders_base/aux --targets $D/qf/qwen --base_ply $D/pb6/composite_pb.ply --out $D/pbql/fit3 \
      --colour_model light --iters 800 || echo "[pbql] fit failed for $1"
done
