# VLM check of the placement: naive composite at each distinct candidate spot (its own 6 views), Qwen2.5-VL rates
# "natural place for a <object>"; kitchen (3 spots) and plaza (4 spots)
for pr in "mip360_kitchen sunflower|vase of sunflowers" "usid_carton bulldozer|yellow LEGO bulldozer"; do
  IFS='|' read -r sa noun <<< "$pr"; set -- $sa; D=$O/$1/$2/spots; L=""
  for r in $D/r*; do
    [ -f $r/composite.ply ] || continue
    $PY gaussian_wrapping/insertion/render_views.py --place $r --out $r/renders --views_only \
        --variant "naive paste at spot $(basename $r)=$r/composite.ply"
    L="$L $r/renders"
  done
  $VPY gaussian_wrapping/insertion/vlm_judge.py --mode place --spots $L --noun "$noun" --out $D/judge_place.json
done
