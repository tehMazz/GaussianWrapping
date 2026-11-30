# shadow fade at the band edge: PB+QL v5 (needs PB v8 from ins_fa), VF v5 (all pairs)
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower" "lerf_teatime sunflower"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind orbit --frames 0:80 --aux $D/renders_base/aux \
      --targets $D/vf/vace3/frames --out $D/vf/fit5 --colour_model light --shadow_radius 1.4 --iters 800 \
      || echo "[vf] fit failed for $1"
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --cams $D/renders_base/cameras.json --kind views \
      --aux $D/renders_base/aux --targets $D/qf/qwen --base_ply $D/pb8/composite_pb.ply --out $D/pbql/fit5 \
      --colour_model light --iters 800 || echo "[pbql] fit failed for $1"
done
