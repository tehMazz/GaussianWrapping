# QF v3 (blurred gate, band geometry frozen) in two colour models: lowdim (free shadow map) and light (QL: 3D sun +
# AO fitted to the Qwen edits), both pairs; comparison renders
for pr in "mip360_kitchen sunflower" "usid_carton bulldozer"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen --out $D/ql/fit \
      --colour_model light --iters 800 || echo "[ql] fit failed for $1"
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen --out $D/qf/fit3 \
      --iters 1000 || echo "[qf] fit failed for $1"
  $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_cmp3 \
      --variant "naive paste=$D/place/composite.ply" --variant "PB (physically based)=$D/pb3/composite_pb.ply" \
      --variant "QF (Qwen per view + fit)=$D/qf/fit3/composite_fit.ply" \
      --variant "QL (Qwen + fitted 3D light)=$D/ql/fit/composite_fit.ply"
done
