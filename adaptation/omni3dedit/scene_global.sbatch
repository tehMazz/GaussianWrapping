#!/bin/bash
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/logs/%x_%j.log
# Scene-level Omni-3DEdit test on Mip-NeRF 360 kitchen: one Qwen-Image-Edit-2511 anchor, 3 chunks of 9 views
# (27 entries, 24 distinct views + 3 views listed twice in two chunks), appearance checkpoint; does the edit
# stay consistent across chunks? Layout: scene_global_prep.py; metrics: chunk_consistency.py.
# MODE=global (default): "Turn this photo into a snowy winter scene, ..." on the whole frame.
# MODE=object: "Make the LEGO bulldozer chrome silver metal", Qwen pixels kept inside the dilated object mask.
# STEPS (a+b or a,b): prep (CPU), ref (qwenedit env, Qwen ~60 GB GPU with CPU offload), infer (omni env),
#   metrics. ref and infer can go in separate debug jobs (STEPS=prep+ref, then STEPS=infer+metrics).
# Inputs data/mip360/<scene>/edit_<mode>/ ; outputs $BG/output/omni3dedit/<scene>/edit_<mode>/{results,metrics.json,
#   contact_sheet.png}; profiles logs/omni3dedit/<step>_<mode>_<job>.{time,gpu} + edit_profile.tsv.
#   sbatch --job-name=O3E_glob --export=ALL,MODE=global adaptation/scene_global.sbatch
# Variants (default unchanged when both are unset; output dir edit_<mode>[_perchunk][_cfg<CFG>]):
# VARIANT=perchunk: one Qwen anchor per chunk, next to the chunk centre, one JSON per chunk
#   (scene_global_prep.py --perchunk); inputs data/mip360/<scene>/edit_<mode>_perchunk/.
# CFG=<float> [CFG_MIN=<float>, default CFG]: VERSION_DICT.options.cfg / cfg_min through main.py's dotlist
#   (yaml 3.0 / 3.0). Reuses the existing anchor(s) of edit_<mode>[_perchunk]: STEPS defaults to infer,metrics
#   and prep / ref are refused. The last-20% vanilla-SEVA stage keeps its fixed (1.2, 2.0) (sampling.py).
#   cfg_min is the scale for frames whose camera matches an input (here probably all): keep CFG_MIN = CFG.
#   sbatch --job-name=O3E_obj_pc   --export=ALL,MODE=object,VARIANT=perchunk adaptation/scene_global.sbatch
#   sbatch --job-name=O3E_obj_cfg5 --export=ALL,MODE=object,CFG=5 adaptation/scene_global.sbatch
set -euo pipefail
CFG_OVERRIDE=${CFG:-}; CFG_MIN_OVERRIDE=${CFG_MIN:-${CFG:-}}   # before edit_common.sh (no clash, but explicit)
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/Omni3DEdit/adaptation/edit_common.sh
SCENE=${SCENE:-kitchen}; MODE=${MODE:-global}; VARIANT=${VARIANT:-}
case "$VARIANT" in ""|perchunk) ;; *) echo "VARIANT must be empty or perchunk, got $VARIANT"; exit 2;; esac
DOTLIST=(); CFGTAG=""
if [ -n "$CFG_OVERRIDE" ]; then
    for x in "$CFG_OVERRIDE" "$CFG_MIN_OVERRIDE"; do
        [[ $x =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "CFG / CFG_MIN must be a number, got '$x'"; exit 2; }
    done
    asfloat() { if [[ $1 == *.* ]]; then echo "$1"; else echo "$1.0"; fi; }   # 5 -> 5.0 (a float as in the yaml)
    DOTLIST=("VERSION_DICT.options.cfg=$(asfloat "$CFG_OVERRIDE")"
             "VERSION_DICT.options.cfg_min=$(asfloat "$CFG_MIN_OVERRIDE")")
    CFGTAG=_cfg$CFG_OVERRIDE
    if [ "$CFG_MIN_OVERRIDE" != "$CFG_OVERRIDE" ]; then CFGTAG=${CFGTAG}min$CFG_MIN_OVERRIDE; fi
fi
STEPS=${STEPS:-$([ -n "$CFG_OVERRIDE" ] && echo infer,metrics || echo prep,ref,infer,metrics)}; STEPS=${STEPS//+/,}
has() { [[ ",$STEPS," == *",$1,"* ]]; }
if [ -n "$CFG_OVERRIDE" ] && { has prep || has ref; }; then
    echo "CFG variants reuse the anchor(s) of edit_$MODE${VARIANT:+_$VARIANT}: run its prep,ref without CFG first"; exit 2
fi
S=$REPO/data/mip360/$SCENE; D=$S/edit_$MODE${VARIANT:+_$VARIANT}
NAME=edit_$MODE${VARIANT:+_$VARIANT}$CFGTAG; M=$BG/output/omni3dedit/$SCENE/$NAME
TAG=${MODE}${VARIANT:+_$VARIANT}$CFGTAG
mkdir -p "$M"
cd "$REPO"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} scene=$SCENE mode=$MODE variant=${VARIANT:-single} cfg=${CFG_OVERRIDE:-yaml}" \
     "cfg_min=${CFG_MIN_OVERRIDE:-yaml} steps=$STEPS data=$D out=$M start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if has prep; then
    PC=(); [ "$VARIANT" = perchunk ] && PC=(--perchunk)
    $PY adaptation/scene_global_prep.py --scene "$SCENE" --mode "$MODE" ${PROMPT:+--prompt "$PROMPT"} "${PC[@]}"
fi
# anchors: one per chunk JSON (views.json "anchors"; views.json from before the variants: "anchor")
mapfile -t ANCHORS < <($PY -c "import json,sys; v=json.load(open(sys.argv[1])); print('\n'.join(v.get('anchors') or [v['anchor']]))" "$D/views.json")
[ ${#ANCHORS[@]} -gt 0 ] || { echo "no anchors in $D/views.json"; exit 1; }
echo "anchors: ${ANCHORS[*]}"
if has ref; then
    QPROMPT=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['prompt'])" "$D/views.json")
    IMGS=(); MASK=()
    for a in "${ANCHORS[@]}"; do
        IMGS+=("$S/images/$a.png")
        if [ "$MODE" = object ]; then MASK+=("$S/masks/$a.png"); fi
    done
    if [ ${#MASK[@]} -gt 0 ]; then MASK=(--mask "${MASK[@]}"); fi
    profiled "ref_$TAG" $QPY adaptation/reference_edit.py --image "${IMGS[@]}" --prompt "$QPROMPT" \
        --out "$D/reference" "${MASK[@]}"
fi
if has infer; then
    for a in "${ANCHORS[@]}"; do
        [ -s "$D/reference/$a.png" ] || { echo "no anchor $D/reference/$a.png: run STEPS=ref first"; exit 1; }
    done
    rm -rf "$M/results"
    omni_infer appearance "$D/jsons" "$M/results" "infer_$TAG" "${DOTLIST[@]}"
fi
has metrics && profiled "metrics_$TAG" $PY adaptation/chunk_consistency.py --data "$D" --results "$M/results" --out "$M"
echo "O3E_SCENE_DONE mode=$MODE variant=${VARIANT:-single} cfg=${CFG_OVERRIDE:-yaml} out=$NAME $(date -Is) elapsed=${SECONDS}s"
