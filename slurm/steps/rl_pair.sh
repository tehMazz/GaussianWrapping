# RL: per-pair settings, sourced by the rl_s*.sh step files. PAIR=kitchen (default) | plaza.
#   K = the insertion pair (inputs), KR = its results folder, CL = the clip folder RL-B uses,
#   BASE = what the scene shows (video prompt), CAM = how the camera moves, PN = the neutral prompt of the null clip,
#   look_prompt <look> -> PR_L, the video prompt of one look (evening*, sun*, dusk*).
PAIR=${PAIR:-kitchen}
case $PAIR in
  kitchen) K=$O/mip360_kitchen/sunflower; KR=output/relighting/insertion/mip360_kitchen/sunflower; CL=$KR/clip_orbit
           BASE="A vase of yellow sunflowers in a woven basket standing on a wooden kitchen table next to a yellow LEGO bulldozer"
           CAM="The camera slowly orbits around the table."
           PN="$BASE, lit by the soft light of the room. $CAM";;
  plaza)   K=$O/usid_carton/bulldozer; KR=output/relighting/insertion/usid_carton/bulldozer; CL=$KR/clip_spiral
           BASE="A small yellow LEGO bulldozer toy standing next to a cardboard box on a grey stone-paved plaza outdoors"
           CAM="The camera slowly circles around the toy while moving closer."
           PN="$BASE, in soft daylight. $CAM";;
  *) echo "[rl] unknown pair $PAIR"; exit 1;;
esac
look_prompt() {
  case $PAIR:$1 in
    kitchen:evening*) PR_L="$BASE, in the evening, the windows dark, the room lit only by a warm lamp hanging above the table, soft shadows on the table. $CAM";;
    kitchen:sun*)     PR_L="$BASE, low warm sunlight coming in through the window from the side, long soft shadows across the table. $CAM";;
    plaza:dusk*)      PR_L="$BASE, at dusk under an overcast sky, dim cool blue light, no hard shadows. $CAM";;
    plaza:sun*)       PR_L="$BASE, lit by a low warm evening sun from the side, long shadows on the pavement. $CAM";;
    *)                PR_L=${PR:?export PR (the video prompt) for PAIR=$PAIR LOOK=$1};;
  esac
}
