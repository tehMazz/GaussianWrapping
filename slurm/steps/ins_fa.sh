# shadow fade at the band edge: PB v8, QL v5, QL-P v2 (all pairs)
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower" "lerf_teatime sunflower"; do
  set -- $pr; D=$O/$1/$2
  F="--place $D/place --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen"
  $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb8
  $PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/place/composite.ply --out $D/ql/fit5 \
      --colour_model light --iters 800 || echo "[ql] fit failed for $1"
  $PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/place/composite.ply --out $D/qlp/fit2 \
      --colour_model light --fix_sun $D/pb8/pb.json --iters 800 || echo "[qlp] fit failed for $1"
done
