# QL-P: sun direction from the target probe (PB v5 re-run only to write the dominant direction), Qwen fits strengths
for pr in "usid_carton bulldozer" "mip360_kitchen sunflower" "lerf_teatime sunflower"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb5
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --cams $D/renders_base/cameras.json --kind views \
      --aux $D/renders_base/aux --targets $D/qf/qwen --base_ply $D/place/composite.ply --out $D/qlp/fit \
      --colour_model light --fix_sun $D/pb5/pb.json --iters 800 || echo "[qlp] fit failed for $1"
done
