# RL wave 2: the two remaining object-match arms, and the comparison of all RL-A arms.
#   PARTS="a2 a2_14 a3 compare" PAIR=kitchen|plaza
#   a2       RL-A2: DOT3D's frame 0 as the key, VACE 1.3B carries it around the orbit, direct fit -> a2/
#            (needs <results>/dot3d/frames from rl_w2a.sh STAGE=full)
#   a3       RL-A3: fit of the VACE 14B clip of rl_s3.sh A3=1 (kitchen only) -> a3/
#   compare  grid + orbit video of every RL-A arm that exists -> compare_a/
source slurm/steps/rl_pair.sh
PARTS=${PARTS:-"a2 compare"}
CO=$KR/clip_orbit                    # RL-A always uses the close orbit, also on the plaza
case $PAIR in
  kitchen) T=mip360_kitchen
           VP="$BASE, lit by the soft light of the room, with a soft shadow under it. The camera slowly orbits around the table.";;
  plaza)   T=usid_carton
           VP="A small yellow LEGO bulldozer toy standing on a grey stone-paved plaza outdoors, lit by daylight, with its shadow on the pavement. The camera slowly orbits around it.";;
esac
for part in $PARTS; do
  case $part in
    a2) # vace_prep.py reads <renders>/{cameras.json,aux,naive_paste/orbit}: point those names at the clip folder
        SH=$KR/vace_in_a2/renders; mkdir -p $SH/naive_paste
        ln -sfn $(realpath $CO/cameras.json) $SH/cameras.json; ln -sfn $(realpath $CO/aux) $SH/aux
        ln -sfn $(realpath $CO/src) $SH/naive_paste/orbit
        $PY gaussian_wrapping/insertion/vace_prep.py --place $K/place_sh --renders $SH \
            --key $KR/dot3d/frames/orbit000.png --out $KR/vace_in_a2 --shadow_radius 1.4
        $VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $KR/vace_in_a2 --out $KR/vace_a2 --hole mixed \
            --prompt "$VP"
        $PY gaussian_wrapping/insertion/rl_fit.py --mode A --place $K/place_sh --base_ply $K/place_sh/composite.ply \
            --cams $CO/cameras.json --aux $CO/aux --targets $KR/vace_a2/frames --out $KR/a2 --shadow_radius 1.4 \
            --iters 1500;;
    a2_14) # RL-A2 with the big model: DOT3D's frame 0 as the key, VACE 14B around the orbit (normal queue: the
        # model takes 20 minutes to load). Needs vace_in_a2/ from part a2.
        $VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $KR/vace_in_a2 --out $KR/vace_a2_14 --hole mixed \
            --prompt "$VP" --model /leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-14B-diffusers
        $PY gaussian_wrapping/insertion/rl_fit.py --mode A --place $K/place_sh --base_ply $K/place_sh/composite.ply \
            --cams $CO/cameras.json --aux $CO/aux --targets $KR/vace_a2_14/frames --out $KR/a2_14 --shadow_radius 1.4 \
            --iters 1500;;
    a3) if [ -d $KR/vace14_a3/frames ]; then
          $PY gaussian_wrapping/insertion/rl_fit.py --mode A --place $K/place_sh --base_ply $K/place_sh/composite.ply \
              --cams $K/renders_base/cameras.json --aux $K/renders_base/aux --targets $KR/vace14_a3/frames \
              --out $KR/a3 --shadow_radius 1.4 --iters 1500
        else echo "[rl] no $KR/vace14_a3/frames: RL-A3 skipped"; fi;;
    compare)
        V="--variant 'target scene=output/recon/gw_beags_final/$T/export_beags/point_cloud.ply'"
        V="$V --variant 'naive paste=$K/place_sh/composite.ply'"
        V="$V --variant 'VF (old: VACE 1.3B + 3D light fit)=$K/vf/fit_sh/composite_fit.ply'"
        V="$V --variant 'RL-A0 (VACE 1.3B, direct fit)=$KR/a0/composite_fit.ply'"
        V="$V --variant 'RL-A1 (DOT3D every frame)=$KR/a1/composite_fit.ply'"
        [ -f $KR/a2/composite_fit.ply ] && V="$V --variant 'RL-A2 (DOT3D key + VACE 1.3B)=$KR/a2/composite_fit.ply'"
        [ -f $KR/a3/composite_fit.ply ] && V="$V --variant 'RL-A3 (VACE 14B, direct fit)=$KR/a3/composite_fit.ply'"
        [ -f $KR/a2_14/composite_fit.ply ] && V="$V --variant 'DOT3D key + VACE 14B=$KR/a2_14/composite_fit.ply'"
        eval "$PY gaussian_wrapping/insertion/render_views.py --place $K/place_sh --out $KR/compare_a $V" \
            || echo "[rl] compare_a failed";;
    *) echo "[rl] unknown part $part"; exit 1;;
  esac
done
