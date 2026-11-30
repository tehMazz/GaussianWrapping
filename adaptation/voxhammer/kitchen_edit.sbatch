#!/bin/bash
#SBATCH --job-name=VH_kitchen_edit
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/logs/%x_%j.log
# Kitchen bulldozer (BEA-GS label 1): local VoxHammer SHAPE edit of the front bucket (ours). One A100, debug QoS.
# Needs a finished round trip (kitchen_roundtrip.sbatch prep): its render/ (150 views), transform.json, model.glb and
# images/{2d_render.png,camera.json} are read, never written.
#
#   cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer
#   sbatch adaptation/kitchen_edit.sbatch                                          # EDIT=plow, all steps, FLUX
#     (FLUX output is not pasted back: the fit2d gate fails it on kitchen and the job stops; prefer INPAINTER=qwen)
#   sbatch --export=ALL,EDIT=claw adaptation/kitchen_edit.sbatch
#   sbatch --export=ALL,EDIT=plow,INPAINTER=qwen adaptation/kitchen_edit.sbatch     # Qwen stand-in -> edit_plow_qwen
#   sbatch --export=ALL,EDIT=plow,STEPS=splice+render adaptation/kitchen_edit.sbatch   # redo the CPU/GPU tail only
# STEPS separators: ',' or '+'. Inside --export use '+' (sbatch splits --export at commas: STEPS=splice,render
# would arrive as STEPS=splice), or set it in the environment: STEPS=splice,render sbatch adaptation/kitchen_edit.sbatch
#
# EDIT selects a preset of adaptation/edits/kitchen.json (box, FLUX prompt, CLIP texts, 2D-mask mode, seed).
# Outputs flat in $BG/output/voxhammer/kitchen/edit_$EDIT (FLUX) or edit_${EDIT}_qwen (or $OUT; never the round trip):
#   render/    own copy of the round-trip render dir: the 150 PNGs are symlinks, transforms.json / mesh.ply /
#              voxels.ply copied; VoxHammer writes features.npz, mesh_delete.ply, voxels_delete.ply here
#   transform.json, images/2d_render.png, images/camera.json   copied from the round trip
# Steps (STEPS, default mask,edit2d,fit2d,voxhammer,splice,render):
#   mask       box -> mask/mask.glb (N) + voxels_delete_preview.ply + images/2d_mask.png (conditioning camera,
#              preset mask2d mode + dilation), mask2d_overlay.png                         [CPU, ~20 s]
#   edit2d     INPAINTER=flux (upstream utils/inpaint.py, FLUX.1-Fill-dev, own process, ~36 GB, freed on exit) or
#              qwen (adaptation/inpaint_qwen.py, qwenedit env) -> images/2d_edit.png, edit2d_sheet.jpg  [4-7 min]
#              images/edit2d_src.txt names the dir the edit came from (edit2d_flux, edit2d_qwen, edit2d_qwen_s<seed>)
#   fit2d      gate: does the 2D edit fit the box, and does VoxHammer's rembg keep it? (adaptation/fit2d.py)
#              -> fit2d.json, fit2d.png  [CPU, ~10 s]. On fail the job stops here (exit 3). FIT2D_FORCE=1 goes on
#              and records "forced" in fit2d.json. The voxhammer step refuses a run with no fit2d.json (or a failed
#              one) unless FIT2D_FORCE=1.
#   voxhammer  run_edit.py (upstream pipeline, Blender render skipped: render/ exists) -> edit/output.glb,
#              output_gaussians.ply, output_mesh_N.ply, preview_gs.png, stats.json      [~8 min, ~88 GB RSS]
#   splice     original label-1 Gaussians outside the box + edited TRELLIS Gaussians inside (C) ->
#              splice/label_1_edited.ply, scene_edited.ply (+ labels), mesh_edited.ply (label_1 mesh outside the
#              box + raw edited mesh inside), mesh_edited_full_colmap.ply, splice_info.json      [CPU, ~1 min]
#   render     edit_grid.jpg (6 GW test views: GT | orig | edited | label 0 | label 1 orig | label 1 edited),
#              edit_regions.jpg, canonical_edited_150.jpg, canonical_compare.jpg, metrics.json (preservation
#              PSNR/LPIPS, CLIP ViT-L/14)                                                  [~2 min]
# Expected total ~15-20 min (< 30 min debug limit). Profiling: gpu_mem.csv, time_<step>.txt, steps.tsv -> metrics.json.
#
# fit2d options (env):
#   FIT2D_FORCE=1     run VoxHammer even when the fit2d gate fails or was not run (recorded as forced)
#   FIT2D_ARGS="..."  extra fit2d.py flags, space-separated, no commas (e.g. "--strict": cut-off edits fail too)
#   EDIT2D_SEEDS=0+1  Qwen only: one edit per seed into edit2d_qwen_s<seed>/, stop at the first that passes fit2d
#                     with no warning, else take the best one (fit2d_select.json); the fit2d step then gates it.
#                     Default: the preset seed, into edit2d_qwen/ as before. One Qwen edit takes 4-7 min, VoxHammer
#                     ~8 min: 2 seeds is about 25 min, near the 30 min debug limit. For more seeds split the job:
#                     STEPS=mask+edit2d+fit2d, then (--dependency=afterok) STEPS=voxhammer+splice+render.
# Preset fields read here (scene_object.py ignores them): "qwen_template" -> inpaint_qwen.py --template
# (env QWEN_TEMPLATE overrides it; QWEN_TEMPLATE= turns it off), "keep_shape": true -> fit2d --keep_shape
# "qwen_mask_hint": "none" -> inpaint_qwen.py --mask_hint none (Qwen sees the original pixels and edits them, then is
# pasted back in the mask; use it for keep_shape recolours: with the grey hint Qwen fills the whole box silhouette)
# (env QWEN_MASK_HINT overrides it)
# (appearance-only edits).
set -euo pipefail
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer/adaptation/runtime_env.sh
export HF_HUB_OFFLINE=1
STEPS=${STEPS:-mask,edit2d,fit2d,voxhammer,splice,render}
INPAINTER=${INPAINTER:-flux}
RT=${RT:-$BG/output/voxhammer/kitchen/roundtrip}
EDITS_JSON=${EDITS_JSON:-$VH/adaptation/edits/kitchen.json}
QWEN_PY=${QWEN_PY:-/leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python}
QWEN_HUB=${QWEN_HUB:-/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub}   # Qwen-Image-Edit-2511, read-only
SO="python adaptation/scene_object.py"
# other scenes/objects (defaults: kitchen bulldozer): MESH, GS1, GS0 (label mesh / object GS / background GS, COLMAP frame),
# CAMS (opencv_cameras.json), passed to every scene_object.py call (one shared argparse parser)
SO="$SO${MESH:+ --mesh $MESH}${GS1:+ --gs1 $GS1}${GS0:+ --gs0 $GS0}${CAMS:+ --cams $CAMS}"
cd "$VH"

PRESET_SH=$($SO preset --edit "${EDIT:-}" --edits_json "$EDITS_JSON")
eval "$PRESET_SH"   # EDIT BOX PROMPT CLIP_TEXT SOURCE_TEXT MASK2D MASK2D_DILATE TAKE_NEW_OUTSIDE NEW_DILATE SEED
# env override (after the preset): NEWOUT=1 also splices edited geometry that VoxHammer added outside the box
[ -n "${NEWOUT:-}" ] && TAKE_NEW_OUTSIDE=$NEWOUT
# optional preset fields (fit2d gate, Qwen template) and small JSON readers
pfield() { python -c 'import json,sys; v=json.load(open(sys.argv[1]))["presets"][sys.argv[2]].get(sys.argv[3], ""); print(v if isinstance(v, str) else json.dumps(v))' "$EDITS_JSON" "$EDIT" "$1"; }
jget() { python -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$1" "$2" 2>/dev/null || echo missing; }
QWEN_TEMPLATE=${QWEN_TEMPLATE-$(pfield qwen_template)}
TPL=(); [ -n "$QWEN_TEMPLATE" ] && TPL=(--template "$QWEN_TEMPLATE")
QWEN_MASK_HINT=${QWEN_MASK_HINT-$(pfield qwen_mask_hint)}
[ -z "$QWEN_MASK_HINT" ] || TPL+=(--mask_hint "$QWEN_MASK_HINT")
FIT2D_FLAGS=(); [ "$(pfield keep_shape)" = true ] && FIT2D_FLAGS+=(--keep_shape)
read -r -a FIT2D_EXTRA <<< "${FIT2D_ARGS:-}"
FIT2D_FLAGS+=("${FIT2D_EXTRA[@]}")
case "${FIT2D_FORCE:-0}" in 1|true|True|yes) FIT2D_FORCE=1 ;; *) FIT2D_FORCE=0 ;; esac
case "$INPAINTER" in flux|qwen) ;; *) echo "INPAINTER must be flux or qwen, got $INPAINTER"; exit 2 ;; esac
SUFFIX=; [ "$INPAINTER" = flux ] || SUFFIX=_$INPAINTER   # a Qwen run must not overwrite (or race) the FLUX run
OUT=${OUT:-$BG/output/voxhammer/kitchen/edit_$EDIT$SUFFIX}
if [ "$INPAINTER" = flux ] && [ -n "$QWEN_TEMPLATE" ]; then echo "== qwen_template ignored: INPAINTER=flux"; fi
mkdir -p "$OUT"
# the setup below symlinks PNGs into $OUT/render: with OUT == RT it would replace the round-trip renders
[ "$(realpath "$OUT")" != "$(realpath "$RT")" ] || { echo "OUT must differ from the round trip RT=$RT"; exit 2; }
STEPS=${STEPS//+/,}

echo "== VoxHammer kitchen edit EDIT=$EDIT STEPS=$STEPS INPAINTER=$INPAINTER job ${SLURM_JOB_ID:-local} on $(hostname) $(date)"
echo "$PRESET_SH" | sed 's/^/   /'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "python: $(command -v python)  SPARSE_ATTN_BACKEND=$SPARSE_ATTN_BACKEND HF_HUB_OFFLINE=$HF_HUB_OFFLINE OUT=$OUT"

# own render dir (VoxHammer overwrites render/features.npz, mesh_delete.ply, voxels_delete.ply): PNGs symlinked
for f in transform.json model.glb images/2d_render.png images/camera.json render/transforms.json render/mesh.ply \
         render/voxels.ply render/000.png render/149.png; do
    [ -e "$RT/$f" ] || { echo "missing $RT/$f: run kitchen_roundtrip.sbatch (prep) first"; exit 1; }
done
mkdir -p "$OUT/render" "$OUT/images"
for f in "$RT"/render/[0-9][0-9][0-9].png; do ln -sfn "$f" "$OUT/render/$(basename "$f")"; done
cp -f "$RT/render/transforms.json" "$RT/render/mesh.ply" "$RT/render/voxels.ply" "$OUT/render/"
cp -f "$RT/transform.json" "$OUT/"
cp -f "$RT/images/2d_render.png" "$RT/images/camera.json" "$OUT/images/"
NPNG=$(find "$OUT/render" -maxdepth 1 -name '[0-9][0-9][0-9].png' | wc -l)
[ "$NPNG" -eq 150 ] || { echo "expected 150 render PNGs in $OUT/render, found $NPNG"; exit 1; }

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 1000 > "$OUT/gpu_mem.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT   # TMPDIR: per-job dir from runtime_env.sh

run_step() {   # run_step <name> <cmd...>: /usr/bin/time -v, wall, peak GPU (nvidia-smi) and peak RSS of the step
    local name=$1; shift
    local n0; n0=$(wc -l < "$OUT/gpu_mem.csv")
    local t0; t0=$(date +%s)
    echo "== [$name] $*"
    set +e
    /usr/bin/time -v -o "$OUT/time_$name.txt" "$@"
    local rc=$?
    set -e
    local wall=$(( $(date +%s) - t0 ))
    local peak; peak=$(tail -n +"$((n0 + 1))" "$OUT/gpu_mem.csv" | awk -F', ' 'NF>=2 && $2+0>m {m=$2+0} END {print m+0}')
    local rss; rss=$(awk -F': ' '/Maximum resident set size/ {printf "%.1f", $2/1048576}' "$OUT/time_$name.txt")
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$rc" "$wall" "$peak" "${rss:-nan}" "${SLURM_JOB_ID:-local}" >> "$OUT/steps.tsv"
    echo "== [$name] exit $rc  wall $wall s  peak GPU ${peak} MiB  peak RSS ${rss} GiB"
    if [ "$name" = fit2d ] && [ $rc -eq 3 ]; then
        echo "== [fit2d] GATE FAILED for the reasons printed above (see $OUT/fit2d.png, fit2d.json). VoxHammer not run."
        if [ "$INPAINTER" = flux ]; then
            echo "   FLUX output is not pasted back (it redraws the object outside the box): use INPAINTER=qwen."
        else
            echo "   Try EDIT2D_SEEDS=0+1 (more seeds: split the job, STEPS=mask+edit2d+fit2d then"
            echo "   STEPS=voxhammer+splice+render), a margin qwen_template, or a smaller part in the prompt."
        fi
        echo "   FIT2D_FORCE=1 runs VoxHammer anyway (recorded as forced)."
    fi
    if [ $rc -ne 0 ]; then echo "== [$name] FAILED: later steps skipped"; exit $rc; fi
}
has() { [[ ",$STEPS," == *",$1,"* ]]; }

T0=$(date +%s)
if has mask; then
    rm -f "$OUT/fit2d.json" "$OUT/fit2d.png" "$OUT/fit2d_select.json"   # a gate result is for the old mask
    run_step mask $SO mask --out "$OUT" --box "$BOX" --mask_out "$OUT/mask" --image_out "$OUT/images" \
        --mask2d "$MASK2D" --mask2d_dilate "$MASK2D_DILATE" --no_edit_placeholder
fi

if has edit2d; then
    rm -f "$OUT/images/2d_edit.png" "$OUT/images/inpainter.txt" "$OUT/images/edit2d_src.txt" \
          "$OUT/fit2d.json" "$OUT/fit2d.png" "$OUT/fit2d_select.json"
    qwen_edit() {   # qwen_edit <step name> <out dir> <seed>
        run_step "$1" env HF_HUB_CACHE="$QWEN_HUB" "$QWEN_PY" adaptation/inpaint_qwen.py \
            --image_path "$OUT/images/2d_render.png" --mask_path "$OUT/images/2d_mask.png" \
            --output_dir "$2" --prompt "$PROMPT" --seed "$3" "${TPL[@]}"
    }
    if [ "$INPAINTER" = flux ]; then   # upstream, unchanged: 1024x1024 output, guidance 30, 50 steps, seed 0
        [ -z "${EDIT2D_SEEDS:-}" ] || echo "== EDIT2D_SEEDS ignored: upstream FLUX uses its own fixed seed"
        run_step edit2d python utils/inpaint.py --image_path "$OUT/images/2d_render.png" \
            --mask_path "$OUT/images/2d_mask.png" --output_dir "$OUT/edit2d_flux" --prompt "$PROMPT"
        SRC=edit2d_flux
    elif [ -z "${EDIT2D_SEEDS:-}" ]; then
        qwen_edit edit2d "$OUT/edit2d_qwen" "$SEED"
        SRC=edit2d_qwen
    else   # seed retry: one edit per seed, stop at the first clean fit2d pass, then pick (fit2d_select.json)
        S_LIST=${EDIT2D_SEEDS//+/ }
        read -r -a S_LIST <<< "${S_LIST//,/ }"
        CANDS=()
        for s in "${S_LIST[@]}"; do
            D=$OUT/edit2d_qwen_s$s
            qwen_edit "edit2d_s$s" "$D" "$s"
            CANDS+=("$D/2d_edit.png")
            python adaptation/fit2d.py --images "$OUT/images" --edit "$D/2d_edit.png" --out "$D" \
                "${FIT2D_FLAGS[@]}" || true
            V=$(jget "$D/fit2d.json" verdict)
            echo "== seed $s: fit2d $V"
            if [ "$V" = pass ]; then break; fi
        done
        python adaptation/fit2d.py --images "$OUT/images" --candidates "${CANDS[@]}" --out "$OUT" --quiet \
            "${FIT2D_FLAGS[@]}" || true
        CHOSEN=$(jget "$OUT/fit2d_select.json" chosen)
        [ -f "$CHOSEN" ] || CHOSEN=${CANDS[0]}
        SRC=$(basename "$(dirname "$CHOSEN")")
        echo "== chosen 2D edit: $SRC ($(jget "$OUT/fit2d_select.json" verdict)); the fit2d step gates it"
    fi
    cp -f "$OUT/$SRC/2d_edit.png" "$OUT/images/2d_edit.png"
    echo "$SRC" > "$OUT/images/edit2d_src.txt"
    echo "$INPAINTER: $PROMPT" > "$OUT/images/inpainter.txt"
    run_step sheet2d $SO sheet2d --out "$OUT" --images "$OUT/images" --inpainter "$INPAINTER: $PROMPT"
fi

if has fit2d; then
    [ -f "$OUT/images/2d_edit.png" ] || { echo "no $OUT/images/2d_edit.png: run the edit2d step first"; exit 1; }
    SRC=$(cat "$OUT/images/edit2d_src.txt" 2>/dev/null || echo "edit2d_$INPAINTER")
    RAWARG=(--raw none); [ -f "$OUT/$SRC/raw_2d_edit.png" ] && RAWARG=(--raw "$OUT/$SRC/raw_2d_edit.png")
    FORCEARG=(); [ "$FIT2D_FORCE" = 1 ] && FORCEARG=(--force)
    run_step fit2d python adaptation/fit2d.py --images "$OUT/images" --out "$OUT" "${RAWARG[@]}" \
        "${FIT2D_FLAGS[@]}" "${FORCEARG[@]}"
    if [ "$(jget "$OUT/fit2d.json" forced)" = True ]; then
        echo "== [fit2d] FAILED but FIT2D_FORCE=1: going on (forced)"
    fi
fi

if has voxhammer; then
    [ -f "$OUT/images/2d_edit.png" ] || { echo "no $OUT/images/2d_edit.png: run the edit2d step first"; exit 1; }
    if [ -f "$OUT/fit2d.json" ]; then   # gate result of an earlier job (split runs)
        if [ "$(jget "$OUT/fit2d.json" verdict)" = fail ] && [ "$(jget "$OUT/fit2d.json" forced)" != True ]; then
            if [ "$FIT2D_FORCE" = 1 ]; then
                echo "== fit2d.json says fail; FIT2D_FORCE=1: going on (recorded as forced)"
                python -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["forced"]=True; json.dump(d, open(p, "w"), indent=2)' "$OUT/fit2d.json"
            else
                echo "fit2d.json says the 2D edit does not stay inside the box: refusing (FIT2D_FORCE=1 overrides)"; exit 3
            fi
        fi
    elif [ "$FIT2D_FORCE" = 1 ]; then
        echo "== no fit2d.json: the 2D edit was not checked; FIT2D_FORCE=1: going on"
    else
        echo "no $OUT/fit2d.json: the 2D edit was not checked; add fit2d to STEPS (FIT2D_FORCE=1 overrides)"; exit 3
    fi
    if cmp -s "$OUT/images/2d_edit.png" "$OUT/images/2d_render.png"; then
        echo "2d_edit.png == 2d_render.png (identity edit): refusing"; exit 1
    fi
    [ -f "$OUT/mask/mask.glb" ] || { echo "no $OUT/mask/mask.glb: run the mask step first"; exit 1; }
    rm -f "$OUT/render/features.npz" "$OUT/render/mesh_delete.ply" "$OUT/render/voxels_delete.ply"
    run_step voxhammer python adaptation/run_edit.py --output_dir "$OUT/edit" --render_dir "$OUT/render" \
        --input_model "$RT/model.glb" --mask_glb "$OUT/mask/mask.glb" --image_dir "$OUT/images" --seed "$SEED"
    # upstream mask voxels (Blender import + pysdf loop) vs our vectorized rule
    python - "$OUT" <<'EOF' || true
import sys, numpy as np
sys.path.insert(0, "adaptation"); import scene_object as so
o = sys.argv[1]
k = lambda p: set(map(tuple, so.voxel_keys(p)))
up, ours = k(so.read_mesh_ply(o + "/render/voxels_delete.ply")[0]), k(so.read_mesh_ply(o + "/mask/voxels_delete_preview.ply")[0])
print(f"== voxels_delete: upstream {len(up)}, ours {len(ours)}, identical: {up == ours}")
EOF
fi

if has splice; then
    MESH_E=$OUT/edit/output_mesh_N.ply; MESH_FMT=ply_N
    [ -f "$MESH_E" ] || { MESH_E=$OUT/edit/output.glb; MESH_FMT=glb; }
    NEWFLAG=(); [ "$TAKE_NEW_OUTSIDE" = 1 ] && NEWFLAG=(--take_new_outside)
    run_step splice $SO splice --out "$OUT" --box "$BOX" --gs "$OUT/edit/output_gaussians.ply" --gs_format voxhammer \
        --splice_out "$OUT/splice" --mesh_edited "$MESH_E" --mesh_edited_format "$MESH_FMT" \
        --new_dilate "$NEW_DILATE" "${NEWFLAG[@]}"
    python - "$OUT" <<'EOF' || true
import json, os, sys
o = sys.argv[1]
f = json.load(open(o + "/fit2d.json")) if os.path.exists(o + "/fit2d.json") else {}
s = json.load(open(o + "/splice/splice_info.json"))
print(f"== fit2d {f.get('verdict', 'not run')}{' (forced)' if f.get('forced') else ''}"
      f" | splice edited_new_outside_box {s.get('edited_new_outside_box')}")
EOF
fi

if has render; then
    run_step render $SO edit_metrics --out "$OUT" --box "$BOX" --splice_out "$OUT/splice" --edit_name "$EDIT" \
        --prompt "$PROMPT" --clip_text "$CLIP_TEXT" --source_text "$SOURCE_TEXT" \
        --inpainter "$(cat "$OUT/images/inpainter.txt" 2>/dev/null || echo "$INPAINTER")"
fi
kill $SMI 2>/dev/null || true; wait $SMI 2>/dev/null || true

echo "== total wall: $(( $(date +%s) - T0 )) s"
PEAK=$(awk -F', ' 'NF>=2 && $2+0>m {m=$2+0} END {print m+0}' "$OUT/gpu_mem.csv")
echo "== peak GPU memory used (nvidia-smi, 1 s, whole job): ${PEAK} MiB"
# per-step timings (latest run of each step, any job; 2D edit steps from this job only) -> metrics.json "timings"
python - "$OUT" <<'EOF' || true
import json, os, sys
o = sys.argv[1]
rows = {}
for line in open(os.path.join(o, "steps.tsv")):
    n, rc, wall, gpu, rss, job = line.rstrip("\n").split("\t")
    rows[n] = {"exit": int(rc), "wall_s": int(wall), "peak_gpu_MiB": int(float(gpu)), "peak_rss_GiB": float(rss), "job": job}
# 2D edit steps (edit2d, edit2d_s<seed>): keep only this job's when it ran any, so old seed rows do not add up
cur = os.environ.get("SLURM_JOB_ID", "local")
if any(n.startswith("edit2d") and r["job"] == cur for n, r in rows.items()):
    rows = {n: r for n, r in rows.items() if not n.startswith("edit2d") or r["job"] == cur}
p = os.path.join(o, "metrics.json")
if os.path.exists(p):
    M = json.load(open(p))
    M["timings"] = {"steps": rows, "total_wall_s": sum(r["wall_s"] for r in rows.values()),
                    "peak_gpu_MiB": max(r["peak_gpu_MiB"] for r in rows.values()),
                    "peak_rss_GiB": max(r["peak_rss_GiB"] for r in rows.values()),
                    "source": "steps.tsv (nvidia-smi 1 s sampling, /usr/bin/time -v)"}
    # fit2d gate next to the splice count of new Gaussians outside the box
    fp, sp = os.path.join(o, "fit2d.json"), os.path.join(o, "splice", "splice_info.json")
    if os.path.exists(fp):
        F = json.load(open(fp))
        M["fit2d"] = {k: F.get(k) for k in ("verdict", "forced", "reasons", "metrics", "thresholds", "strict",
                                            "keep_shape")}
        src = os.path.join(o, "images", "edit2d_src.txt")
        M["fit2d"]["edit2d_src"] = open(src).read().strip() if os.path.exists(src) else None
    if os.path.exists(sp):
        M["edited_new_outside_box"] = json.load(open(sp)).get("edited_new_outside_box")
    json.dump(M, open(p, "w"), indent=2)
print("== steps:", json.dumps(rows))
EOF
for f in mask/mask_info.json splice/splice_info.json metrics.json; do
    [ -f "$OUT/$f" ] && { echo "== $f"; head -c 6000 "$OUT/$f"; echo; }
done
echo "== outputs"; ls -la "$OUT" || true
exit 0
