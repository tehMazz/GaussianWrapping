# v7 (asset SH degree 3, rotated exactly): PB, QF, QL, QL-P, PB+QL, VF fits for mip360_kitchen / sunflower
D=$O/mip360_kitchen/sunflower; S=$D/place_sh
F="--place $S --cams $D/renders_base/cameras.json --kind views --aux $D/renders_base/aux --targets $D/qf/qwen"
$PY gaussian_wrapping/insertion/relight_pb.py --place $S --out $D/pb_sh
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $S/composite.ply --out $D/ql/fit_sh --colour_model light --iters 800 || echo "[ql] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $S/composite.ply --out $D/qlp/fit_sh --colour_model light --fix_sun $D/pb_sh/pb.json --iters 800 || echo "[qlp] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $D/pb_sh/composite_pb.ply --out $D/pbql/fit_sh --colour_model light --iters 800 || echo "[pbql] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py $F --base_ply $S/composite.ply --out $D/qf/fit_sh --iters 1000 || echo "[qf] failed"
$PY gaussian_wrapping/insertion/fit_harmonize.py --place $S --base_ply $S/composite.ply --cams $D/renders_base/cameras.json --kind orbit --frames 0:80 --aux $D/renders_base/aux --targets $D/vf/vace3/frames --out $D/vf/fit_sh --colour_model light --shadow_radius 1.4 --iters 800 || echo "[vf] failed"
