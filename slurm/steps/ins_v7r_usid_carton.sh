# v7 final renders + VLM judge for usid_carton / bulldozer
D=$O/usid_carton/bulldozer; T=output/recon/gw_beags_final/usid_carton/export_beags/point_cloud.ply
V="--variant 'target scene=$T' --variant 'naive paste=$D/place_sh/composite.ply'"
V="$V --variant 'PB (physically based)=$D/pb_sh/composite_pb.ply' --variant 'QF (Qwen per view + fit)=$D/qf/fit_sh/composite_fit.ply'"
V="$V --variant 'QL (Qwen + fitted 3D light)=$D/ql/fit_sh/composite_fit.ply' --variant 'QL-P (sun dir from probe)=$D/qlp/fit_sh/composite_fit.ply'"
V="$V --variant 'PB+QL=$D/pbql/fit_sh/composite_fit.ply' --variant 'VF (Qwen key + VACE + light fit)=$D/vf/fit_sh/composite_fit.ply'"
eval "$PY gaussian_wrapping/insertion/render_views.py --place $D/place_sh --out $D/renders_final7 $V"
$VPY gaussian_wrapping/insertion/vlm_judge.py --renders $D/renders_final7 --place $D/place_sh --noun "yellow LEGO bulldozer" --out $D/renders_final7/judge.json || echo "[judge] failed"
