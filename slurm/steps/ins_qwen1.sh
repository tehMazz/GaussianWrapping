# QF step 1: Qwen harmonizes the naive-paste renders (6 views + orbit frame 0 = the VACE key), both pairs
D=$O/mip360_kitchen/sunflower
$VPY gaussian_wrapping/insertion/qwen_harmonize.py --images "$D/renders_base/naive_paste/views/*.png" \
    "$D/renders_base/naive_paste/orbit/orbit000.png" --out $D/qf/qwen --noun "vase of sunflowers" --surface "wooden table"
D=$O/usid_carton/bulldozer
$VPY gaussian_wrapping/insertion/qwen_harmonize.py --images "$D/renders_base/naive_paste/views/*.png" \
    "$D/renders_base/naive_paste/orbit/orbit000.png" --out $D/qf/qwen --noun "yellow LEGO bulldozer" \
    --surface "stone pavement"
