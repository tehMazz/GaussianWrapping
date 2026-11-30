# VF: bulldozer key (new close orbit) + VACE inputs, then VACE 1.3B on both pairs
D=$O/usid_carton/bulldozer
$VPY gaussian_wrapping/insertion/qwen_harmonize.py --images "$D/renders_base/naive_paste/orbit/orbit000.png" \
    --out $D/qf/qwen_orbit --noun "yellow LEGO bulldozer" --surface "stone pavement"
$PY gaussian_wrapping/insertion/vace_prep.py --place $D/place --renders $D/renders_base \
    --key $D/qf/qwen_orbit/orbit000.png --out $D/vf/vace_in
$VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $D/vf/vace_in --out $D/vf/vace --prompt "A small yellow LEGO \
bulldozer toy standing on a grey stone-paved plaza outdoors, lit by soft daylight, with a soft contact shadow on the \
pavement. The camera slowly orbits around it."
D=$O/mip360_kitchen/sunflower
$VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $D/vf/vace_in --out $D/vf/vace --prompt "A vase of yellow \
sunflowers in a woven basket standing on a wooden kitchen table next to a yellow LEGO bulldozer, lit by the soft light \
of the room, with a soft shadow under it. The camera slowly orbits around the table."
