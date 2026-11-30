# light-convergence test (pair B): Qwen on 6 orbit frames (other azimuths), QL fitted on those alone
D=$O/usid_carton/bulldozer; R=$D/renders_base/naive_paste/orbit
$VPY gaussian_wrapping/insertion/qwen_harmonize.py --images $R/orbit013.png $R/orbit027.png $R/orbit040.png \
    $R/orbit053.png $R/orbit067.png $R/orbit000.png --out $D/qf/qwen_orbit6 --noun "yellow LEGO bulldozer" \
    --surface "stone pavement"
$PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --cams $D/renders_base/cameras.json --kind orbit \
    --aux $D/renders_base/aux --targets $D/qf/qwen_orbit6 --base_ply $D/place/composite.ply --out $D/ql/fit_orbit6 \
    --colour_model light --iters 800 || echo "[ql] orbit6 fit failed"
