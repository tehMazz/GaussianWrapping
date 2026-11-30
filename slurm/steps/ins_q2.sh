# QF v4 + QL v2: occlusion-aware edit region, tight geometry trust (xyz 0.4 % H, scale x1.08, opacity +-0.25)
for pr in "mip360_kitchen sunflower" "usid_carton bulldozer"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen --out $D/ql/fit2 \
      --colour_model light --iters 800 || echo "[ql] fit failed for $1"
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen --out $D/qf/fit4 \
      --iters 1000 || echo "[qf] fit failed for $1"
  $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_cmp4 \
      --variant "naive paste=$D/place/composite.ply" --variant "PB (physically based)=$D/pb3/composite_pb.ply" \
      --variant "QF (Qwen per view + fit)=$D/qf/fit4/composite_fit.ply" \
      --variant "QL (Qwen + fitted 3D light)=$D/ql/fit2/composite_fit.ply"
done
