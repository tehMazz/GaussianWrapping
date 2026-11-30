# joint QL on 12 Qwen edits of pair B (6 training views + 6 orbit frames): does the fitted light settle?
D=$O/usid_carton/bulldozer
$PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --cams $D/renders_base/cameras.json --kind views \
    --aux $D/renders_base/aux --targets $D/qf/qwen --targets2 $D/qf/qwen_orbit6 --kind2 orbit \
    --base_ply $D/place/composite.ply --out $D/ql/fit_joint12 --colour_model light --iters 1000 --search_views 12
