# RL, S2 (qwenedit env): Qwen-Image-Edit relights the key frame (frame 0 of the pair's clip). One pipeline load,
# 2 looks x 2 guidance values x 2 seeds; every candidate is aligned to the start render and gets a light-only version
# (rl_key.py). PAIR=kitchen|plaza. Kitchen looks evening / sun (first prompts, 2026-12-08, keys/v1) moved the scene
# content; the _b prompts ask for the lighting only.
source slurm/steps/rl_pair.sh
KEEP="Keep every object, the layout and the camera view exactly the same."
case $PAIR in
  kitchen) E1="evening_b=Change only the lighting of this photo to evening: the windows are dark and warm lamp light falls on the table from above. $KEEP"
           E2="sun_b=Change only the lighting of this photo: low warm sunlight falls on the table from the left side and casts long soft shadows. $KEEP";;
  plaza)   E1="dusk_b=Change only the lighting of this photo to dusk under an overcast sky: dim, cool, soft light without hard shadows. $KEEP"
           E2="sun_b=Change only the lighting of this photo: a low warm evening sun from the left side casts long shadows on the pavement. $KEEP";;
esac
$VPY gaussian_wrapping/insertion/rl_key.py qwen --image $CL/src/orbit000.png --depth $CL/depth/00000.npy \
    --out $KR/keys --tag v2 --seeds 0 1 --cfgs 4.0 2.5 --edit "$E1" --edit "$E2"
