# VF for pair C: Qwen orbit key, VACE inputs, VACE 1.3B (mixed hole), light fit
D=$O/lerf_teatime/sunflower
$VPY gaussian_wrapping/insertion/qwen_harmonize.py --images "$D/renders_base/naive_paste/orbit/orbit000.png" \
    --out $D/qf/qwen_orbit --noun "vase of sunflowers" --surface "wooden table"
$PY gaussian_wrapping/insertion/vace_prep.py --place $D/place --renders $D/renders_base \
    --key $D/qf/qwen_orbit/orbit000.png --out $D/vf/vace_in3 --shadow_radius 1.4
$VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $D/vf/vace_in3 --out $D/vf/vace3 --hole mixed --prompt "A vase \
of yellow sunflowers in a woven basket standing on a light wooden table in a cafeteria, next to a teddy bear and a cup \
of tea, lit by soft indoor light, with a soft shadow under it. The camera slowly orbits around it."
$PY gaussian_wrapping/insertion/fit_harmonize.py --place $D/place --base_ply $D/place/composite.ply \
    --cams $D/renders_base/cameras.json --kind orbit --frames 0:80 --aux $D/renders_base/aux \
    --targets $D/vf/vace3/frames --out $D/vf/fit4 --colour_model light --shadow_radius 1.4 --iters 800 || echo "[vf] fit failed"
