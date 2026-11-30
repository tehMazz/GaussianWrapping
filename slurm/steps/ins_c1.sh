# pair C (sunflower vase -> lerf_teatime table): metric scale, placement, base renders, PB
$PY gaussian_wrapping/insertion/metric_scale.py prep --scene lerf_teatime --out $O/_scale/lerf_teatime --n 6
$MPY gaussian_wrapping/vse_moge.py --request $O/_scale/lerf_teatime/moge_request.json
$PY gaussian_wrapping/insertion/metric_scale.py ratio --out $O/_scale/scale.json --dirs $O/_scale/usid_carton \
    $O/_scale/mip360_kitchen $O/_scale/mip360_bonsai $O/_scale/usid_sunflower $O/_scale/lerf_teatime
D=$O/lerf_teatime/sunflower; mkdir -p $D/place
OMP_NUM_THREADS=8 $PY gaussian_wrapping/insertion/place.py --target lerf_teatime --asset sunflower \
    --scale_json $O/_scale/scale.json --out $D/place --max_pts 200000 2>&1 | tee $D/place/place.log
T=output/recon/gw_beags_final/lerf_teatime/export_beags/point_cloud.ply
$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_base --aux \
    --variant "target scene=$T" --variant "naive paste=$D/place/composite.ply"
$PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb3 --ablations
