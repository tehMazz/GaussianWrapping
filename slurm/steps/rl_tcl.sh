# RL wave 2, RL-B3: TC-Light relights one pair's clip from a text prompt (no key frame, no depth).
#   PAIR=kitchen|plaza LOOK=<look>   -> <clip>/gen/tcl_<look>/frames ; fit it with rl_s4.sh FITS="tcl_raw tcl_light table"
# TC-Light has its own env and source folder (/leonardo_work/IscrC_EditGS/si_envs/tc_light, install.sh there).
source slurm/steps/rl_pair.sh
LOOK=${LOOK:-evening_b}
TCL=/leonardo_work/IscrC_EditGS/si_envs/tc_light
case $PAIR:$LOOK in
  kitchen:evening*) TP="a wooden kitchen table with a vase of sunflowers and a yellow toy bulldozer, in the evening, warm lamp light from above, dark windows, soft shadows";;
  kitchen:sun*)     TP="a wooden kitchen table with a vase of sunflowers and a yellow toy bulldozer, low warm sunlight from the window on the left, long soft shadows";;
  plaza:dusk*)      TP="a yellow toy bulldozer and a cardboard box on a grey stone plaza, dusk, overcast sky, dim cool blue light";;
  plaza:sun*)       TP="a yellow toy bulldozer and a cardboard box on a grey stone plaza, low warm evening sun from the left, long shadows";;
  *)                TP=${TP:?export TP (the lighting prompt) for PAIR=$PAIR LOOK=$LOOK};;
esac
$PY gaussian_wrapping/insertion/rl_tclight.py prep --clip $CL --name tcl_$LOOK --prompt "$TP"
REQ=$(realpath $CL/req/tcl_$LOOK)
( cd $TCL/src && env -u PYTHONPATH HF_HOME=$TCL/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    $TCL/venv/bin/python run.py --config $REQ/tclight.yaml )
$PY gaussian_wrapping/insertion/rl_tclight.py collect --clip $CL --name tcl_$LOOK
