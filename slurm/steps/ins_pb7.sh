# PB v7 (faint rows: median ratio, clip 0.4-2.5) + PB+QL v4 on it, all three pairs
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower" "lerf_teatime sunflower"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb7
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --cams $D/renders_base/cameras.json --kind views \
      --aux $D/renders_base/aux --targets $D/qf/qwen --base_ply $D/pb7/composite_pb.ply --out $D/pbql/fit4 \
      --colour_model light --iters 800 || echo "[pbql] fit failed for $1"
done
