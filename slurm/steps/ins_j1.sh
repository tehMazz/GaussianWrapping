# SH-rotation render test (3 pairs) + VLM judge of the final v6 renders (3 pairs)
mkdir -p $O/_sh_test
for pr in "usid_carton bulldozer|yellow LEGO bulldozer" "mip360_kitchen sunflower|vase of sunflowers" "lerf_teatime sunflower|vase of sunflowers"; do
  IFS='|' read -r sa noun <<< "$pr"; set -- $sa; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/objects.py sh_test --place $D/place --out $O/_sh_test/$1 || echo "[sh] test failed $1"
  $VPY gaussian_wrapping/insertion/vlm_judge.py --renders $D/renders_final6 --place $D/place --noun "$noun" \
      --out $D/renders_final6/judge.json || echo "[judge] failed $1"
done
