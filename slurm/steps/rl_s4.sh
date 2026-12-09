# RL, S4 (GW env): agreement weights + RL-B fits of one pair's clips (PAIR=kitchen|plaza). FITS = which fits; FITS=table for the sheet.
# The null clip does not depend on LOOK: for a second look use FITS="sd_raw sd_light tone".
source slurm/steps/rl_pair.sh
LOOK=${LOOK:-evening}; IT=${IT:-3000}
FITS=${FITS:-"null sd_raw sd_light tone"}
# START_PLY + TAG: start the fits from another scene than the naive paste (the chain: object match first, then the
# whole-scene relight), e.g. START_PLY=$KR/a1/composite_fit.ply TAG=_on_a1 -> fit folders end in _on_a1.
START_PLY=${START_PLY:-$K/place_sh/composite.ply}; TAG=${TAG:-}
fit() {  # fit <out name> <targets dir> [extra flags]
  local out=$1 tg=$2; shift 2
  $PY gaussian_wrapping/insertion/rl_fit.py --mode B --place $K/place_sh --base_ply $START_PLY \
      --cams $CL/cameras.json --targets $tg --out $KR/$out$TAG --iters $IT "$@"
}
if [ ! -f $CL/floor/stats.json ] || [ $CL/clip.json -nt $CL/floor/stats.json ]; then   # agreement of the start renders = the floor
  $PY gaussian_wrapping/insertion/rl_eval.py weights --clip $CL --frames $CL/rgb --out $CL/floor
fi
wts() {  # wts <gen name>: agreement of the generated frames (above the floor) -> loss weights
  local w=$CL/gen/$1/weights/stats.json
  if [ ! -f $w ] || [ $CL/gen/$1/stats.json -nt $w ]; then
    $PY gaussian_wrapping/insertion/rl_eval.py weights --clip $CL --frames $CL/gen/$1/frames \
        --out $CL/gen/$1/weights --floor $CL/floor
  fi
}
for f in $FITS; do
  case $f in
    null)     wts null
              if [ ! -f $KR/b_null/fit.json ] || [ $CL/gen/null/stats.json -nt $KR/b_null/fit.json ]; then
                fit b_null $CL/gen/null/frames --weights $CL/gen/null/weights
              fi;;
    sd_raw)   wts sd_$LOOK;      fit b_sd_${LOOK}_raw $CL/gen/sd_$LOOK/frames --weights $CL/gen/sd_$LOOK/weights;;
    sd_light) wts sd_$LOOK;      fit b_sd_${LOOK}_light $CL/gen/sd_$LOOK/frames --weights $CL/gen/sd_$LOOK/weights \
                                     --target_kind light;;
    sd_nocode) wts sd_$LOOK;     fit b_sd_${LOOK}_light_nocode $CL/gen/sd_$LOOK/frames \
                                     --weights $CL/gen/sd_$LOOK/weights --target_kind light --frame_code 0;;
    tone)     TJ=$CL/tone/sd_$LOOK/tone.json   # the tone-matched frames: missing, or older than the key or the clip
              if [ ! -f $TJ ] || [ $KR/keys/$LOOK.png -nt $TJ ] || [ $CL/clip.json -nt $TJ ]; then
                $PY gaussian_wrapping/insertion/rl_prep.py request --clip $CL --key $KR/keys/$LOOK.png \
                    --name sd_$LOOK --init tone
              fi
              fit b_tone_$LOOK $CL/tone/sd_$LOOK;;
    tone_lum) fit b_tone_${LOOK}_lum $CL/tone/sd_$LOOK --target_kind lum;;   # the grade applied to the START_PLY renders
    depth)    wts depth_$LOOK;   fit b_depth_${LOOK}_light $CL/gen/depth_$LOOK/frames \
                                     --weights $CL/gen/depth_$LOOK/weights --target_kind light;;
    depth_lum) wts depth_$LOOK;  fit b_depth_${LOOK}_lum $CL/gen/depth_$LOOK/frames \
                                     --weights $CL/gen/depth_$LOOK/weights --target_kind lum;;
    tone_noopa) fit b_tone_${LOOK}_noopa $CL/tone/sd_$LOOK --trust_opa 0;;   # diagnostic: does opacity cause the depth drift?
    depth14)  wts depth14_$LOOK; fit b_depth14_${LOOK}_light $CL/gen/depth14_$LOOK/frames \
                                     --weights $CL/gen/depth14_$LOOK/weights --target_kind light;;
    depth14_lum) wts depth14_$LOOK; fit b_depth14_${LOOK}_lum $CL/gen/depth14_$LOOK/frames \
                                     --weights $CL/gen/depth14_$LOOK/weights --target_kind lum;;
    tcl_raw)  wts tcl_$LOOK;     fit b_tcl_${LOOK}_raw $CL/gen/tcl_$LOOK/frames --weights $CL/gen/tcl_$LOOK/weights;;
    tcl_light) wts tcl_$LOOK;    fit b_tcl_${LOOK}_light $CL/gen/tcl_$LOOK/frames --weights $CL/gen/tcl_$LOOK/weights \
                                     --target_kind light;;
    tcl_lum)  wts tcl_$LOOK;     fit b_tcl_${LOOK}_lum $CL/gen/tcl_$LOOK/frames --weights $CL/gen/tcl_$LOOK/weights \
                                     --target_kind lum;;
    table)
      AR=""; VV="--variant 'start (naive paste)=$K/place_sh/composite.ply'"
      for t in "null clip (no relight)=b_null" "tone only (no video model)=b_tone_$LOOK" \
               "SDEdit 0.85, raw target=b_sd_${LOOK}_raw" "SDEdit 0.85, light-only target=b_sd_${LOOK}_light" \
               "light-only, no frame code=b_sd_${LOOK}_light_nocode" "depth-only, light-only target=b_depth_${LOOK}_light" \
               "depth-only, brightness-only target=b_depth_${LOOK}_lum" \
               "depth-only VACE 14B, light-only target=b_depth14_${LOOK}_light" \
               "depth-only VACE 14B, brightness-only target=b_depth14_${LOOK}_lum" \
               "TC-Light, raw target=b_tcl_${LOOK}_raw" "TC-Light, light-only target=b_tcl_${LOOK}_light" \
               "TC-Light, brightness-only target=b_tcl_${LOOK}_lum" \
               "tone only, opacity fixed (diagnostic)=b_tone_${LOOK}_noopa"; do
        d=$KR/${t#*=}
        [ -f $d/fit.json ] && AR="$AR --arm '${t%=*}=$d'" && VV="$VV --variant '${t%=*}=$d/composite_fit.ply'"
      done
      eval "$PY gaussian_wrapping/insertion/rl_eval.py table --clip $CL $AR --out $KR/compare_$LOOK \
          --views_src $K/renders_final7/naive_paste/views"
      if [ "${NO_RENDER:-0}" != 1 ]; then   # NO_RENDER=1: only the table and sheets (CPU, runs on the login node)
        eval "$PY gaussian_wrapping/insertion/render_views.py --place $K/place_sh --out $KR/compare_$LOOK/renders $VV" \
            || echo "[rl] compare renders failed"
      fi;;
    *) echo "[rl] unknown fit $f"; exit 1;;
  esac
done
