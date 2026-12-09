# RL, S3 (qwenedit env): VACE clips of one pair. PAIR=kitchen|plaza, LOOKS = key names (keys/<LOOK>.png; evening*,
# sun*, dusk* share their video prompt, e.g. sun_lo = the light-only sun key), ARMS = which clips:
#   null     unedited key, neutral prompt, SDEdit 0.85: what VACE changes when nothing is relit
#   sd       relit key, SDEdit 0.85 from the tone-matched start renders
#   depth    relit key, every other frame generated from noise with depth control only (VACE 1.3B)
#   depth14  the same with VACE 14B (12 minutes per clip: normal queue only)
# A3=1: afterwards RL-A3, the old VF inputs (vf/vace_in3) through VACE 14B (kitchen).
source slurm/steps/rl_pair.sh
LOOKS=${LOOKS:-${LOOK:-evening}}; ARMS=${ARMS:-"null sd"}
M=/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers
M14=/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-14B-diffusers
newer() { [ ! -f $2 ] || [ $1 -nt $2 ]; }   # key newer than the finished clip -> regenerate it
vace() {  # vace <request name> <model> <prompt> [extra flags]
  local n=$1 m=$2 p=$3; shift 3
  $VPY gaussian_wrapping/vace_edit.py pixels --request $CL/req/$n/request.json --model $m --prompt "$p" --hole depth "$@"
}
for LOOK in $LOOKS; do
  look_prompt $LOOK
  KEY=$KR/keys/$LOOK.png
  for arm in $ARMS; do
    F=""
    case $arm in
      null)  $PY gaussian_wrapping/insertion/rl_prep.py request --clip $CL --key $CL/src/orbit000.png --name null
             vace null $M "$PN" --init_sigma 0.85;;
      sd)    $PY gaussian_wrapping/insertion/rl_prep.py request --clip $CL --key $KEY --name sd_$LOOK --init tone
             if newer $KEY $CL/gen/sd_$LOOK/stats.json; then F=--force; fi
             vace sd_$LOOK $M "$PR_L" --init_sigma 0.85 $F;;
      depth) $PY gaussian_wrapping/insertion/rl_prep.py request --clip $CL --key $KEY --name depth_$LOOK
             if newer $KEY $CL/gen/depth_$LOOK/stats.json; then F=--force; fi
             vace depth_$LOOK $M "$PR_L" $F;;
      depth14) $PY gaussian_wrapping/insertion/rl_prep.py request --clip $CL --key $KEY --name depth14_$LOOK
             if newer $KEY $CL/gen/depth14_$LOOK/stats.json; then F=--force; fi
             vace depth14_$LOOK $M14 "$PR_L" --offload $F || echo "[rl] depth14 $LOOK failed";;
      *)     echo "[rl] unknown arm $arm"; exit 1;;
    esac
    ls $CL/gen | cat
  done
done
if [ "${A3:-0}" = 1 ]; then
  KP="A vase of yellow sunflowers in a woven basket standing on a wooden kitchen table next to a yellow LEGO bulldozer, lit by the soft light of the room, with a soft shadow under it. The camera slowly orbits around the table."
  A=$O/mip360_kitchen/sunflower
  $VPY gaussian_wrapping/insertion/vace_harmonize.py --vin $A/vf/vace_in3 --hole mixed --prompt "$KP" --model $M14 \
      --out output/relighting/insertion/mip360_kitchen/sunflower/vace14_a3 || echo "[rl] RL-A3 VACE 14B failed"
fi
