# INS end-to-end pipeline, part 1 (no tuning): metric scale if missing, placement (SH kept), base renders, PB, Qwen.
# env: TARGET (gw_beags_final scene), ASSET (objects.py name), SURFACE (words for Qwen), optional PLACE_ARGS
: "${TARGET:?}" "${ASSET:?}" "${SURFACE:?}"
NOUN=$($PY -c "import sys; sys.path.insert(0,'gaussian_wrapping'); from insertion.objects import ASSETS; print(ASSETS['$ASSET']['noun'])")
SRC=$($PY -c "import sys; sys.path.insert(0,'gaussian_wrapping'); from insertion.objects import ASSETS; print(ASSETS['$ASSET']['src_scene'])")
D=$O/$TARGET/$ASSET; mkdir -p $D/place
for sc in $TARGET $SRC; do
  if ! $PY -c "import json,sys; sys.exit(0 if '$sc' in json.load(open('$O/_scale/scale.json')) else 1)"; then
    $PY gaussian_wrapping/insertion/metric_scale.py prep --scene $sc --out $O/_scale/$sc --n 6
    $MPY gaussian_wrapping/vse_moge.py --request $O/_scale/$sc/moge_request.json
    $PY gaussian_wrapping/insertion/metric_scale.py ratio --out $O/_scale/scale.json --dirs $(ls -d $O/_scale/*/)
  fi
done
OMP_NUM_THREADS=8 $PY gaussian_wrapping/insertion/place.py --target $TARGET --asset $ASSET --scale_json $O/_scale/scale.json \
    --out $D/place --max_pts 200000 ${PLACE_ARGS:-} 2>&1 | tee $D/place/place.log
T=output/recon/gw_beags_final/$TARGET/export_beags/point_cloud.ply
$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_base --aux \
    --variant "target scene=$T" --variant "naive paste=$D/place/composite.ply"
$PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb
$VPY gaussian_wrapping/insertion/qwen_harmonize.py --images "$D/renders_base/naive_paste/views/*.png" --out $D/qf/qwen \
    --noun "$NOUN" --surface "$SURFACE"
