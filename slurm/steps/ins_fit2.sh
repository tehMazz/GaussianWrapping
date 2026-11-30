# PB3 (no sun boost), QF with the low-dim colour model + colour-matched gate, kitchen VACE inputs, comparison renders
D=$O/mip360_kitchen/sunflower
$PY gaussian_wrapping/insertion/vace_prep.py --place $D/place --renders $D/renders_base --key $D/qf/qwen/orbit000.png \
    --out $D/vf/vace_in
for pr in "mip360_kitchen sunflower" "usid_carton bulldozer"; do
  set -- $pr; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb3 --ablations
  $PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
      --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen --out $D/qf/fit2 \
      --iters 1200 || echo "[qf] fit failed for $1"
  $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_cmp2 \
      --variant "naive paste=$D/place/composite.ply" --variant "PB (physically based)=$D/pb3/composite_pb.ply" \
      --variant "QF (Qwen per view + fit)=$D/qf/fit2/composite_fit.ply"
done
