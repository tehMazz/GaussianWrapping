# RL wave 1, S1 (GW env): clip folders, no-edit sanity fit, RL-A0 (old VACE frames, new direct fit), plaza spiral check
K=$O/mip360_kitchen/sunflower; B=$O/usid_carton/bulldozer            # inputs: the insertion pairs
RL=output/relighting/insertion; KR=$RL/mip360_kitchen/sunflower; BR=$RL/usid_carton/bulldozer   # results
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY gaussian_wrapping/insertion/rl_prep.py clip --place $K/place_sh --out $KR/clip_orbit
# sanity: targets = the start renders. Gives the noise floor of the fit (Adam noise only; the numbers of the
# real fits are read against this one)
$PY gaussian_wrapping/insertion/rl_fit.py --mode B --place $K/place_sh --base_ply $K/place_sh/composite.ply \
    --cams $KR/clip_orbit/cameras.json --null_targets 1 --iters 100 --record_every 50 --out $KR/sanity
# RL-A0: the 80 VACE frames of the old arm (vf/vace3), fitted directly
$PY gaussian_wrapping/insertion/rl_fit.py --mode A --place $K/place_sh --base_ply $K/place_sh/composite.ply \
    --cams $K/renders_base/cameras.json --aux $K/renders_base/aux --targets $K/vf/vace3/frames --out $KR/a0 \
    --shadow_radius 1.4 --iters 1500
V="--variant 'target scene=output/recon/gw_beags_final/mip360_kitchen/export_beags/point_cloud.ply'"
V="$V --variant 'naive paste=$K/place_sh/composite.ply'"
V="$V --variant 'VF (old: VACE frames + 3D light fit)=$K/vf/fit_sh/composite_fit.ply'"
V="$V --variant 'RL-A0 (same VACE frames, direct fit)=$KR/a0/composite_fit.ply'"
eval "$PY gaussian_wrapping/insertion/render_views.py --place $K/place_sh --out $KR/compare_a0 $V" \
    || echo "[rl] compare_a0 failed"
# plaza: can a wider spiral path see enough ground for RL-B? (wave 2 input)
$PY gaussian_wrapping/insertion/rl_prep.py clip --place $B/place_sh --out $BR/clip_spiral --path spiral \
    --r0 4.4 --r1 1.5 || echo "[rl] plaza spiral clip failed"
$PY gaussian_wrapping/insertion/rl_fit.py --mode A --place $B/place_sh --base_ply $B/place_sh/composite.ply \
    --cams $B/renders_base/cameras.json --aux $B/renders_base/aux --targets $B/vf/vace3/frames --out $BR/a0 \
    --shadow_radius 1.4 --iters 1500 || echo "[rl] plaza RL-A0 failed"
