# VP: semantic placement proposal (Qwen "add the object"), both pairs, then geometric placement with the prior
for pr in "mip360_kitchen sunflower|vase of sunflowers|wooden table" "usid_carton bulldozer|yellow LEGO bulldozer toy|stone pavement"; do
  IFS='|' read -r sa noun surf <<< "$pr"; set -- $sa; D=$O/$1/$2
  $PY gaussian_wrapping/insertion/place_vlm.py request --place $D/place --out $D/vp
  $VPY gaussian_wrapping/insertion/place_vlm.py edit --out $D/vp --noun "$noun" --surface "$surf"
  $PY gaussian_wrapping/insertion/place_vlm.py lift --place $D/place --out $D/vp
  OMP_NUM_THREADS=4 $PY gaussian_wrapping/insertion/place.py --target $1 --asset $2 --scale_json $O/_scale/scale.json \
      --out $D/vp/place --max_pts 200000 --prior $D/vp/proposal.json || echo "[vp] placement with prior failed"
  [ -f $D/vp/place/composite.ply ] && $PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/vp/renders \
      --views_only --variant "geometric spot (default)=$D/place/composite.ply" --variant "VP spot (Qwen proposal)=$D/vp/place/composite.ply"
done
