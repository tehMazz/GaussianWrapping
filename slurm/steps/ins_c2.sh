# pair C: base renders, PB, Qwen on the 6 views
D=$O/lerf_teatime/sunflower; T=output/recon/gw_beags_final/lerf_teatime/export_beags/point_cloud.ply
$PY gaussian_wrapping/insertion/render_views.py --place $D/place --out $D/renders_base --aux \
    --variant "target scene=$T" --variant "naive paste=$D/place/composite.ply"
$PY gaussian_wrapping/insertion/relight_pb.py --place $D/place --out $D/pb3 --ablations
$VPY gaussian_wrapping/insertion/qwen_harmonize.py --images "$D/renders_base/naive_paste/views/*.png" --out $D/qf/qwen \
    --noun "vase of sunflowers" --surface "wooden table"
