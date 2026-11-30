# VF v2: tighter shadow band (1.4 footprint radii), hole A/B: mixed (object RGB + grey band) vs rgb
K=$O/mip360_kitchen/sunflower; B=$O/usid_carton/bulldozer
$PY gaussian_wrapping/insertion/vace_prep.py --place $K/place --renders $K/renders_base --key $K/qf/qwen/orbit000.png \
    --out $K/vf/vace_in2 --shadow_radius 1.4
$PY gaussian_wrapping/insertion/vace_prep.py --place $B/place --renders $B/renders_base \
    --key $B/qf/qwen_orbit/orbit000.png --out $B/vf/vace_in2 --shadow_radius 1.4
KP="A vase of yellow sunflowers in a woven basket standing on a wooden kitchen table next to a yellow LEGO bulldozer, lit by the soft light of the room, with a soft shadow under it. The camera slowly orbits around the table."
BP="A small yellow LEGO bulldozer toy standing on a grey stone-paved plaza outdoors, lit by daylight, with its shadow on the pavement. The camera slowly orbits around it."
$VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $K/vf/vace_in2 --out $K/vf/vace_mixed --hole mixed --prompt "$KP"
$VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $B/vf/vace_in2 --out $B/vf/vace_mixed --hole mixed --prompt "$BP"
$VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $K/vf/vace_in2 --out $K/vf/vace_rgb2 --hole rgb --prompt "$KP"
$VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $B/vf/vace_in2 --out $B/vf/vace_rgb2 --hole rgb --prompt "$BP"
