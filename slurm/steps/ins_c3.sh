# pair C: QL, PB+QL, QF fits + final renders (no VF for pair C: weakest arm, GPU time)
D=$O/lerf_teatime/sunflower; T=output/recon/gw_beags_final/lerf_teatime/export_beags/point_cloud.ply
F="--place $D/place --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/place/composite.ply --out $D/ql/fit4 \
    --colour_model light --iters 800 || echo "[ql] fit failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/pb3/composite_pb.ply --out $D/pbql/fit \
    --colour_model light --iters 800 || echo "[pbql] fit failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/place/composite.ply --out $D/qf/fit6 \
    --iters 1000 || echo "[qf] fit failed"
$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_final \
    --variant "target scene=$T" --variant "naive paste=$D/place/composite.ply" \
    --variant "PB (physically based)=$D/pb3/composite_pb.ply" --variant "QF (Qwen per view + fit)=$D/qf/fit6/composite_fit.ply" \
    --variant "QL (Qwen + fitted 3D light)=$D/ql/fit4/composite_fit.ply" --variant "PB+QL=$D/pbql/fit/composite_fit.ply"
