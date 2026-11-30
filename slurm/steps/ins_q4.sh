# fits with the NaN fix: QF v6, QL v4 (from the naive paste), PB+QL (light fit starting from the PB composite)
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower"; do
  set -- $pr; D=$O/$1/$2
  F="--place $D/place --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen"
  $PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/place/composite.ply --out $D/ql/fit4 \
      --colour_model light --iters 800 || echo "[ql] fit failed for $1"
  $PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/pb3/composite_pb.ply --out $D/pbql/fit \
      --colour_model light --iters 800 || echo "[pbql] fit failed for $1"
  $PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/place/composite.ply --out $D/qf/fit6 \
      --iters 1000 || echo "[qf] fit failed for $1"
done
