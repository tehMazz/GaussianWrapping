# v7 (asset SH degree 3, rotated exactly): PB, QF, QL, QL-P, PB+QL, VF fits for usid_carton / bulldozer
D=$O/usid_carton/bulldozer; S=$D/place_sh
F="--place $S --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen"
$PY gaussian_wrapping/insertion/relight_pb.py --place $S --out $D/pb_sh
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $S/composite.ply --out $D/ql/fit_sh --colour_model light --iters 800 || echo "[ql] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $S/composite.ply --out $D/qlp/fit_sh --colour_model light --fix_sun $D/pb_sh/pb.json --iters 800 || echo "[qlp] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/pb_sh/composite_pb.ply --out $D/pbql/fit_sh --colour_model light --iters 800 || echo "[pbql] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $S/composite.ply --out $D/qf/fit_sh --iters 1000 || echo "[qf] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py --place $S --base_ply $S/composite.ply --cams $D/renders_base/cameras.json --kind orbit --frames 0:80 --aux $D/renders_base/aux --targets $D/vf/vace3/frames --out $D/vf/fit_sh --colour_model light --shadow_radius 1.4 --iters 800 || echo "[vf] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --targets2 $D/qf/qwen_orbit6 --kind2 orbit --base_ply $S/composite.ply \
    --out $D/ql/fit_joint12 --colour_model light --iters 1000 --search_views 12 || echo "[ql] joint failed"
