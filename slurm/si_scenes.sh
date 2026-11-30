#!/bin/bash
# Per-scene settings for slurm/si_run.sh (SI thread, docs/handoff/HANDOFF_SCENE_INPAINT.md). Usage (login node, before sbatch):
#   source slurm/si_scenes.sh <scene>      -> exports MODEL MASKS GARGS SI_QWEN_PROMPT VPROMPT SMOKE_EXTRA (+ MASK_CH)
# The object is always label 1 (checked by eye on renders_labels_33000/grid_all.jpg, and by clean's IoU check).
# Arc length (SMOKE_EXTRA --az_deg) follows the measured camera spread about the object (max angle of the
# object-visible cameras from the auto key): kitchen 134, carton 141, bench 56, horns 26, spinnerf_7 6 degrees.
si_scene() {
  local s=$1
  local IDX=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes/index.json
  export MODEL=output/recon/gw_beags_final/$s/beags
  export MASKS=$(python3 -c "import json;print(json.load(open('$IDX'))['$s']['masks'])")
  export GARGS="" SMOKE_EXTRA="" MASK_CH="" PREP_EXTRA=""
  local KEEP="Keep the camera view, the layout and every other object exactly the same."
  local VK="no new objects, keep everything else exactly as the frames show it."
  case "$s" in
  mip360_kitchen)
    export SI_QWEN_PROMPT="Remove the yellow LEGO bulldozer completely. Fill the area it covered with the pink placemat, the grey striped table runner and the wooden table exactly as they continue around it. $KEEP"
    export VPROMPT="A wooden kitchen table scene seen from a slowly moving camera. Continue the pink placemat, the grey striped table runner and the wooden table smoothly where the masked region is; $VK" ;;
  mip360_garden)
    export SI_QWEN_PROMPT="Remove the object standing on the round wooden table completely. Fill the area it covered with the weathered wooden table top exactly as it continues around it. $KEEP"
    export VPROMPT="A garden with a round wooden table seen from a slowly moving camera. Continue the wooden table top smoothly where the masked region is; $VK" ;;
  mip360_bonsai)
    export SI_QWEN_PROMPT="Remove the object on the table completely. Fill the area it covered with the table surface and the background exactly as they continue around it. $KEEP"
    export VPROMPT="A room with a table seen from a slowly moving camera. Continue the table and the background smoothly where the masked region is; $VK" ;;
  3dovs_bench)
    export SI_QWEN_PROMPT="Remove the round orange cookie with a face from the wooden deck completely. Fill the area it covered with the grey-brown wooden deck planks and their dark gaps exactly as they continue around it. $KEEP"
    export VPROMPT="Grey-brown wooden deck planks with toys on them, seen from a slowly moving camera. Continue the wooden planks and their gaps smoothly where the masked region is; $VK"
    export SMOKE_EXTRA="--az_deg 25" GARGS="--resolution 1008" PREP_EXTRA="--ref 35" ;;
  llff_horns)
    export SI_QWEN_PROMPT="Remove the large triceratops skull fossil in the centre completely. Fill the area it covered with the museum hall behind it, the glass railings, the windows, the pillars and the floor, exactly as they continue around it. Keep the dark display stand below it. $KEEP"
    export VPROMPT="A bright museum hall with glass railings and windows, seen from a slowly moving camera. Continue the hall, the railings and the floor smoothly where the masked region is; $VK"
    export SMOKE_EXTRA="--az_deg 15" GARGS="--resolution 1008" PREP_EXTRA="--ref DJI_20200223_163225_243" ;;
  spinnerf_*)
    export SI_QWEN_PROMPT="Remove the object on the ground completely. Fill the area it covered with the ground surface (grass, pavement or whatever surrounds it) exactly as it continues around it. $KEEP"
    export VPROMPT="An outdoor ground scene seen from a slowly moving camera. Continue the ground surface smoothly where the masked region is; $VK"
    export GARGS="--camera_zfar 10000" SMOKE_EXTRA="--az_deg 5" PREP_EXTRA="--src_min_deg 1 --src_max_deg 50" ;;
  usid_*)
    export SI_QWEN_PROMPT="Remove the object on the ground completely. Fill the area it covered with the ground surface exactly as it continues around it. $KEEP"
    export VPROMPT="An outdoor scene seen from a slowly moving camera. Continue the ground surface smoothly where the masked region is; $VK" ;;
  3dovs_*|llff_*)
    export GARGS="--resolution 1008"
    export SI_QWEN_PROMPT="Remove the main object completely. Fill the area it covered with the surface and background exactly as they continue around it. $KEEP"
    export VPROMPT="A scene seen from a slowly moving camera. Continue the surfaces smoothly where the masked region is; $VK" ;;
  *) echo "[si_scenes] unknown scene $s"; return 2 ;;
  esac
  # scene-specific prompt overrides (objects checked on grid_all.jpg)
  case "$s" in
  spinnerf_1)
    export SI_QWEN_PROMPT="Remove the brown cardboard box completely. Fill the area it covered with the light-grey granite bench top and its end, the grey gravel strip, the green ivy leaves and the red-mauve diamond-pattern brick paving exactly as they continue around it. $KEEP"
    export VPROMPT="A light-grey granite slab bench beside green ivy ground cover, a grey gravel strip and red-mauve diamond-pattern brick paving, seen from a slowly moving camera. Continue the granite bench, gravel, ivy and brick paving smoothly where the masked region is; $VK" ;;
  spinnerf_3)
    export SI_QWEN_PROMPT="Remove the black backpack completely. Fill the area it covered with the orange plastic mesh fence with oval holes and the green plants behind it, and the brown dirt ground with patchy grass and dry leaves, exactly as they continue around it. $KEEP"
    export VPROMPT="An orange plastic mesh safety fence with green plants behind it, standing on brown dirt with patchy grass and dry leaves, seen from a slowly moving camera. Continue the orange mesh fence, the plants behind it and the dirt and grass ground smoothly where the masked region is; $VK" ;;
  spinnerf_4)
    export SI_QWEN_PROMPT="Remove the brown cardboard box completely. Fill the area it covered with the light-grey concrete steps, their straight edges, risers and treads, exactly as they continue around it. $KEEP"
    export VPROMPT="Outdoor light-grey concrete steps between weathered wooden timber edging, with a black metal handrail and green shrubs on brown dirt, seen from a slowly moving camera. Continue the concrete steps, their edges, risers and treads smoothly where the masked region is; $VK" ;;
  spinnerf_9)
    export SI_QWEN_PROMPT="Remove the brown cardboard box completely. Fill the area it covered with the grey speckled carpet floor and the yellow-orange and red brick wall corner exactly as they continue around it. $KEEP"
    export VPROMPT="A grey speckled carpet floor meeting the corner of a yellow-orange and red brick wall, seen from a slowly moving camera. Continue the grey speckled floor and the brick wall smoothly where the masked region is; $VK" ;;
  spinnerf_10)
    export SI_QWEN_PROMPT="Remove the cream watering can completely. Fill the area it covered with the dark weathered wooden bench top and the white wooden picket fence boards with dark gaps behind it exactly as they continue around it. $KEEP"
    export VPROMPT="A dark weathered wooden bench in front of a white wooden picket fence, on green grass with brown dirt patches, seen from a slowly moving camera. Continue the wooden bench top and the white picket fence boards smoothly where the masked region is; $VK" ;;
  spinnerf_12)
    export SI_QWEN_PROMPT="Remove the red folding chair completely. Fill the area it covered with the green grass lawn and the brown dirt flower bed with green shrubs, grey-blue grasses and purple and red flowers behind it exactly as they continue around it. $KEEP"
    export VPROMPT="A garden with a green grass lawn in front of a brown dirt flower bed with green shrubs and purple and red flowers, seen from a slowly moving camera. Continue the green lawn and the flower bed smoothly where the masked region is; $VK" ;;
  usid_newcone)
    export SI_QWEN_PROMPT="Remove the orange traffic cone completely. Fill the area it covered with the reddish-brown flagstone pavement and its irregular white grout lines exactly as they continue around it. $KEEP"
    export VPROMPT="A reddish-brown flagstone pavement with irregular white grout lines in front of a beige tiled wall with arches and grey gates, seen from a slowly moving camera. Continue the reddish-brown flagstone pavement and its white grout lines smoothly where the masked region is; $VK" ;;
  usid_skateboard)
    export SI_QWEN_PROMPT="Remove the skateboard completely. Fill the area it covered with the grey rectangular stone pavers and the green grass and moss growing in the joints between them, with scattered dry leaves, exactly as they continue around it. $KEEP"
    export VPROMPT="A park path of grey rectangular stone pavers with green grass and moss in the joints and scattered dry leaves, seen from a slowly moving camera. Continue the grey stone pavers and the grassy joints smoothly where the masked region is; $VK" ;;
  llff_fortress)
    export SI_QWEN_PROMPT="Remove the grey stone fortress model completely. Fill the area it covered with the light wooden tabletop with fine straight wood grain exactly as it continues around it. $KEEP"
    export VPROMPT="A long light wooden table with fine straight wood grain, seen from a slowly moving camera. Continue the wooden tabletop and its grain smoothly where the masked region is; $VK" ;;
  mip360_garden)
    export SI_QWEN_PROMPT="Remove the round dark-brown wooden garden table completely. Fill the area it covered with the beige-pink hexagonal stone paving with mossy joints and the green lawn exactly as they continue around it. $KEEP"
    export VPROMPT="A garden with a patio of beige-pink hexagonal stone paving surrounded by green lawn, hedges and a brick wall, seen from a slowly moving camera. Continue the hexagonal paving with mossy joints and the lawn smoothly where the masked region is; $VK" ;;
  mip360_bonsai)
    export SI_QWEN_PROMPT="Remove the pink-blossom LEGO bonsai tree and its black pot completely. Fill the area it covered with the top of the dark-brown slatted wooden stand and the room behind it exactly as they continue around it. $KEEP"
    export VPROMPT="A cluttered room with a dark-brown slatted wooden stand on a purple knitted tablecloth, a red bicycle and a wooden floor, seen from a slowly moving camera. Continue the dark-brown wooden slats of the stand top and the background behind it smoothly where the masked region is; $VK" ;;
  spinnerf_2)
    export SI_QWEN_PROMPT="Remove the tan cardboard box completely. Fill the area it covered with the bare grey-brown dirt around the tree and the brown bark of the trunk base exactly as they continue around it. $KEEP"
    export VPROMPT="A lawn of dry green grass with a tree trunk standing in a patch of bare grey-brown dirt, seen from a slowly moving camera. Continue the grey-brown dirt and the brown bark of the trunk base smoothly where the masked region is; $VK" ;;
  spinnerf_book)
    export SI_QWEN_PROMPT="Remove the upright white illustrated book completely. Fill the area it covered with the red, yellow and grey brick wall, the grey metal pipe and the light birch-wood desktop exactly as they continue around it. $KEEP"
    export VPROMPT="A light birch-wood desk against a red, yellow and grey brick wall with a grey metal pipe, seen from a slowly moving camera. Continue the brick wall pattern, the pipe and the birch-wood desktop smoothly where the masked region is; $VK" ;;
  spinnerf_trash)
    export SI_QWEN_PROMPT="Remove the black plastic waste bin completely. Fill the area it covered with the beige-grey stone floor tiles and the red-brown brick wall with grey metal pipes exactly as they continue around it. $KEEP"
    export VPROMPT="An office corner with a light-wood desk against a red-brown and yellow brick wall with grey metal pipes, on a beige-grey stone tile floor, seen from a slowly moving camera. Continue the stone floor tiles and the brick wall with its pipes smoothly where the masked region is; $VK" ;;
  usid_sunflower)
    export SI_QWEN_PROMPT="Remove the yellow sunflower bouquet in the brown wicker vase completely. Fill the area it covered with the black cushion top with white stitched lines and the library background behind it exactly as they continue around it. $KEEP"
    export VPROMPT="A library lobby with a pink carpet and a dark grey round table holding a black-topped orange leather cushion, seen from a slowly moving camera. Continue the black cushion top with its white stitched lines and the background smoothly where the masked region is; $VK" ;;
  usid_cone)
    export SI_QWEN_PROMPT="Remove the orange-red traffic cone completely. Fill the area it covered with the weathered grey wooden deck planks and the courtyard behind exactly as they continue around it. $KEEP"
    export VPROMPT="A courtyard with a weathered grey wooden plank deck, green shrubs in brick planters and a white building, seen from a slowly moving camera. Continue the grey wooden deck planks and their seams smoothly where the masked region is; $VK" ;;
  usid_cookie)
    export SI_QWEN_PROMPT="Remove the white cookie bag completely. Fill the area it covered with the navy-blue blanket with white geometric line pattern exactly as it continues around it. $KEEP"
    export VPROMPT="A room with a grey sofa and an ottoman covered by a navy-blue blanket with a white geometric line pattern, seen from a slowly moving camera. Continue the navy-blue blanket and its white line pattern smoothly where the masked region is; $VK" ;;
  usid_plant)
    export SI_QWEN_PROMPT="Remove the green monstera plant and its black pot completely. Fill the area it covered with the grey speckled concrete pavement and the wall, steps and grass behind exactly as they continue around it. $KEEP"
    export VPROMPT="An outdoor path of grey speckled concrete next to a white tiled wall, concrete steps and green grass, seen from a slowly moving camera. Continue the grey speckled concrete pavement and the background smoothly where the masked region is; $VK" ;;
  3dovs_table)
    export SI_QWEN_PROMPT="Remove the small teal-haired anime figurine and its clear acrylic stand completely. Fill the area it covered with the plain white wall and the white marble tabletop with faint grey veins exactly as they continue around it. $KEEP"
    export VPROMPT="A white marble tabletop with faint grey veins against a plain white wall, seen from a slowly moving camera. Continue the white wall and the white veined marble smoothly where the masked region is; $VK" ;;
  spinnerf_7)
    export SI_QWEN_PROMPT="Remove the cardboard box completely. Fill the area it covered with the green grass, the grey concrete sidewalk and the round brown manhole cover exactly as they continue around it. $KEEP"
    export VPROMPT="Green grass with a round manhole cover and a concrete sidewalk, seen from a slowly moving camera. Continue the grass, the sidewalk and the manhole cover smoothly where the masked region is; $VK" ;;
  spinnerf_7) ;;
  esac
  case "$s" in
  spinnerf_7)
    export PREP_EXTRA="$PREP_EXTRA --ref 20220819_111741" ;;
  usid_carton)
    export PREP_EXTRA="--ref 00185"
    export SI_QWEN_PROMPT="Remove the cardboard box completely. Fill the area it covered with the plaza paving, light grey speckled stone squares separated by reddish-brown stone strips, exactly as it continues around it. $KEEP"
    export VPROMPT="A paved plaza of light grey stone squares separated by reddish-brown stone strips, seen from a slowly moving camera. Continue the paving pattern smoothly where the masked region is; $VK" ;;
  esac
}
si_scene "$1"
