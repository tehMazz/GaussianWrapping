# INS end-to-end pipeline, part 2: QL, QL-P, PB+QL light fits, final renders (titled grid + orbit), VLM judge
: "${TARGET:?}" "${ASSET:?}"
NOUN=$($PY -c "import sys; sys.path.insert(0,'gaussian_wrapping'); from insertion.objects import ASSETS; print(ASSETS['$ASSET']['noun'])")
D=$O/$TARGET/$ASSET; T=output/recon/gw_beags_final/$TARGET/export_beags/point_cloud.ply
F="--place $D/place --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/place/composite.ply --out $D/ql/fit --colour_model light --iters 800 || echo "[ql] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/place/composite.ply --out $D/qlp/fit --colour_model light --fix_sun $D/pb/pb.json --iters 800 || echo "[qlp] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/pb/composite_pb.ply --out $D/pbql/fit --colour_model light --iters 800 || echo "[pbql] failed"
V="--variant 'target scene=$T' --variant 'naive paste=$D/place/composite.ply' --variant 'PB (physically based)=$D/pb/composite_pb.ply'"
V="$V --variant 'QL (Qwen + fitted 3D light)=$D/ql/fit/composite_fit.ply' --variant 'QL-P (sun dir from probe)=$D/qlp/fit/composite_fit.ply'"
V="$V --variant 'PB+QL=$D/pbql/fit/composite_fit.ply'"
eval "$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_final $V"
$VPY gaussian_wrapping/insertion/vlm_judge.py --renders $D/renders_final --place $D/place --noun "$NOUN" --out $D/renders_final/judge.json || echo "[judge] failed"
