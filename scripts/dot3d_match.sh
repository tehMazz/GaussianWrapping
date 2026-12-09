#!/usr/bin/env bash
# Match an inserted object to its scene's light with DOT3D (final recipe, code RL-A1c; docs/handoff/HANDOFF_RELIGHT.md
# section 9). One command, the same on Leonardo and on the BakerH VM:
#
#   PLACE=<placement folder> OUT=<results folder> bash scripts/dot3d_match.sh [stage ...]
#
# PLACE = what insertion/place.py writes: composite.ply (scene rows, then the object's rows), object_placed.ply,
#         placement.json.
# Stages (default: all, in this order):
#   check    the inputs, the two Pythons, the DOT3D weights and a video encoder are there
#   clip     80 orbit renders of the composite + object mask inputs          -> OUT/clip_orbit/     (GPU, $PY)
#   dot3d    DOT3D relights the object in every frame                        -> OUT/dot3d/          (GPU, $DPY)
#   fit      colour-only 3D fit of the object and its shadow band            -> OUT/a1c/            (GPU, $PY)
#   renders  6 training views + orbit video: scene / naive paste / matched   -> OUT/compare_a1c/    (GPU, $PY)
#   report   OUT/DOT3D_MATCH_REPORT.txt (status and seconds per stage, the numbers of the fit; always written)
# A stage is skipped when its result exists and is newer than what it was made from (the placement for clip, the
# clip for dot3d, the DOT3D frames for fit, the fit for renders). Once a stage runs, every later stage of the same
# call runs too. FORCE=1 runs every requested stage.
# Last line of the report: DOT3D MATCH OK (fit and comparison done and current), DOT3D SMOKE OK (LIMIT run),
# DOT3D MATCH PARTIAL: <what is missing>, or DOT3D MATCH FAIL: <stage>. While a run is going: DOT3D MATCH RUNNING.
# Knobs (env):
#   PY          Python of the Gaussian Wrapping env (renders and fit), may be a command with arguments
#   DPY         Python of the DOT3D env (torch + diffusers + transformers), may be a command with arguments
#   DOT3D_DIR   the weights folder (pipeline_dot3d.py, image-mask/, flux_parts/)
#   FFMPEG      an ffmpeg with H.264 (default: the one insertion/common.py finds)
#   LIMIT=8     smoke: DOT3D on 8 frames only -> OUT/dot3d_smoke/, then stop (no fit)
#   COLOUR_ONLY=1   0 = also train position, scale and opacity inside a small limit (the study's RL-A1, folder a1/)
#   ITERS=1500  SHADOW_RADIUS=1.4  TEXT_ONCE=1  FORCE=0
#   EXTRA_VARIANTS  more columns for the comparison, "title=path.ply" separated by ';'
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
: "${PLACE:?PLACE=<placement folder>}" "${OUT:?OUT=<results folder>}"
PY=${PY:-python}
DPY=${DPY:-$PY}
export DOT3D_DIR=${DOT3D_DIR:-/leonardo_work/IscrC_EditGS/weights/dot3d}
LIMIT=${LIMIT:-0}; COLOUR_ONLY=${COLOUR_ONLY:-1}; ITERS=${ITERS:-1500}; SHADOW_RADIUS=${SHADOW_RADIUS:-1.4}
TEXT_ONCE=${TEXT_ONCE:-1}; FORCE=${FORCE:-0}; EXTRA_VARIANTS=${EXTRA_VARIANTS:-}
FIT=a1c; [ "$COLOUR_ONLY" = 1 ] || FIT=a1
CL=$OUT/clip_orbit
DOUT=$OUT/dot3d; [ "$LIMIT" = 0 ] || DOUT=$OUT/dot3d_smoke
ALL="check clip dot3d fit renders"
STAGES=${*:-$ALL}
[ "$LIMIT" = 0 ] || STAGES=${*:-check clip dot3d}
mkdir -p "$OUT"
REPORT=$OUT/DOT3D_MATCH_REPORT.txt
STATUS=$OUT/.dot3d_match_status; touch "$STATUS"
log() { echo "[dot3d_match $(date +%T)] $*"; }
target_ply() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['target_ply'])" "$PLACE/placement.json"; }
# fresh MARKER INPUT...: the marker exists and no input is newer than it
fresh() { local m=$1 f; shift; [ -f "$m" ] || return 1; for f in "$@"; do [ ! "$f" -nt "$m" ] || return 1; done; }
# set_status STAGE OK|FAIL SECONDS: one line per stage; a stage that ran makes the later stages' old lines void
set_status() {
  local name=$1 keep=1 s tmp=$STATUS.tmp
  : > "$tmp"
  for s in $ALL; do
    [ "$s" != "$name" ] || { keep=0; echo "$name $2 $3" >> "$tmp"; continue; }
    [ $keep = 0 ] && [ "${4:-ran}" = ran ] || { grep "^$s " "$STATUS" >> "$tmp" || true; }
  done
  mv "$tmp" "$STATUS"
}

s_check() {
  local f rc=0
  for f in "$PLACE/composite.ply" "$PLACE/object_placed.ply" "$PLACE/placement.json" \
           "$DOT3D_DIR/pipeline_dot3d.py" "$DOT3D_DIR/image-mask/transformer/config.json" \
           "$DOT3D_DIR/flux_parts/vae" "$DOT3D_DIR/flux_parts/text_encoder" "$DOT3D_DIR/flux_parts/text_encoder_2" \
           "$DOT3D_DIR/flux_parts/tokenizer" "$DOT3D_DIR/flux_parts/tokenizer_2"; do
    [ -e "$f" ] || { echo "missing: $f"; rc=1; }
  done
  [ $rc = 0 ] || return 1
  # the insertion code reads Gaussian PLYs through adaptation/voxhammer/scene_object.py, reached by a link that
  # git cannot carry (it lives inside the VoxHammer submodule)
  [ -f VoxHammer/adaptation/scene_object.py ] \
    || { echo "missing: VoxHammer/adaptation/scene_object.py -> run: bash scripts/bakerh/link_adaptation.sh"; return 1; }
  f=$(target_ply) && [ -f "$f" ] || { echo "missing: the target scene PLY named in placement.json ($f)"; rc=1; }
  $PY -c "import torch, scipy, PIL; assert torch.cuda.is_available(), 'no GPU'" \
    || { echo "PY ($PY): torch with a GPU, scipy and Pillow are needed"; rc=1; }
  $DPY -c "import torch, diffusers, transformers, sentencepiece; assert torch.cuda.is_available(), 'no GPU'; print('DOT3D env: torch', torch.__version__, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__)" \
    || { echo "DPY ($DPY): torch with a GPU, diffusers, transformers and sentencepiece are needed"; rc=1; }
  # the fit and the comparison write H.264 videos: encode four small frames now, not after the optimisation
  $PY -c "
import sys
sys.path.insert(0, 'gaussian_wrapping')
import numpy as np
from insertion import common as C
print('ffmpeg:', C.FFMPEG)
C.write_video([np.zeros((64, 64, 3), np.uint8)] * 4, sys.argv[1])" "$OUT/.ffmpeg_test.mp4" \
    || { echo "no working ffmpeg with H.264: set FFMPEG=<path>, or pip install imageio-ffmpeg into the PY env"; rc=1; }
  rm -f "$OUT/.ffmpeg_test.mp4"
  return $rc
}
s_clip() {
  [ "$FORCE" = 1 ] || ! fresh "$CL/clip.json" "$PLACE/composite.ply" "$PLACE/object_placed.ply" "$PLACE/placement.json" \
    || { log "clip: $CL is current, skipped"; return 3; }
  $PY gaussian_wrapping/insertion/rl_prep.py clip --place "$PLACE" --out "$CL"
}
s_dot3d() {
  local lim=()
  [ "$LIMIT" = 0 ] || lim=(--limit "$LIMIT")
  [ -f "$CL/clip.json" ] || { echo "no clip: run the clip stage first"; return 1; }
  [ "$FORCE" = 1 ] || ! fresh "$DOUT/stats.json" "$CL/clip.json" || { log "dot3d: $DOUT is current, skipped"; return 3; }
  rm -f "$DOUT/stats.json"
  $DPY gaussian_wrapping/insertion/rl_dot3d.py --clip "$CL" --out "$DOUT" --dot3d "$DOT3D_DIR" \
      --text_once "$TEXT_ONCE" ${lim[@]+"${lim[@]}"}
}
s_fit() {
  [ -f "$OUT/dot3d/stats.json" ] || { echo "no DOT3D frames in $OUT/dot3d: run the dot3d stage first (without LIMIT)"; return 1; }
  [ "$FORCE" = 1 ] || ! fresh "$OUT/$FIT/fit.json" "$OUT/dot3d/stats.json" || { log "fit: $OUT/$FIT is current, skipped"; return 3; }
  rm -f "$OUT/$FIT/fit.json"
  $PY gaussian_wrapping/insertion/rl_fit.py --mode A --place "$PLACE" --base_ply "$PLACE/composite.ply" \
      --cams "$CL/cameras.json" --aux "$CL/aux" --targets "$OUT/dot3d/frames" --out "$OUT/$FIT" \
      --shadow_radius "$SHADOW_RADIUS" --iters "$ITERS" --colour_only "$COLOUR_ONLY"
}
s_renders() {
  local v=() e how="colour-only fit"
  [ "$COLOUR_ONLY" = 1 ] || how="geometry trainable"
  [ -f "$OUT/$FIT/fit.json" ] || { echo "no fit in $OUT/$FIT: run the fit stage first"; return 1; }
  [ "$FORCE" = 1 ] || ! fresh "$OUT/compare_$FIT/grid.jpg" "$OUT/$FIT/fit.json" \
    || { log "renders: $OUT/compare_$FIT is current, skipped"; return 3; }
  rm -f "$OUT/compare_$FIT/grid.jpg"
  v+=(--variant "target scene=$(target_ply)" --variant "object inserted (naive paste)=$PLACE/composite.ply")
  if [ -n "$EXTRA_VARIANTS" ]; then
    while IFS= read -r -d ';' e; do [ -z "$e" ] || v+=(--variant "$e"); done <<< "$EXTRA_VARIANTS;"
  fi
  v+=(--variant "object matched (DOT3D, $how)=$OUT/$FIT/composite_fit.ply")
  $PY gaussian_wrapping/insertion/render_views.py --place "$PLACE" --out "$OUT/compare_$FIT" "${v[@]}"
}
verdict() {
  local miss=""
  if grep -q " FAIL " "$STATUS"; then echo "DOT3D MATCH FAIL: $(grep ' FAIL ' "$STATUS" | cut -d' ' -f1 | tr '\n' ' ')"; return; fi
  if [ "$LIMIT" != 0 ]; then
    if [ -f "$DOUT/stats.json" ]; then echo "DOT3D SMOKE OK (DOT3D on $LIMIT frames, no fit)"; else echo "DOT3D MATCH PARTIAL: no DOT3D frames yet"; fi
    return
  fi
  fresh "$CL/clip.json" "$PLACE/composite.ply" "$PLACE/object_placed.ply" "$PLACE/placement.json" || miss="$miss clip"
  fresh "$OUT/dot3d/stats.json" "$CL/clip.json" || miss="$miss dot3d"
  fresh "$OUT/$FIT/fit.json" "$OUT/dot3d/stats.json" || miss="$miss fit"
  fresh "$OUT/compare_$FIT/grid.jpg" "$OUT/$FIT/fit.json" || miss="$miss renders"
  if [ -z "$miss" ]; then echo "DOT3D MATCH OK"; else echo "DOT3D MATCH PARTIAL: missing or out of date:$miss"; fi
}
s_report() {
  {
    echo "DOT3D object match (RL-A1c)   $(date '+%F %T')"
    echo "placement: $PLACE"
    echo "results:   $OUT"
    echo
    echo "stage      status  seconds   (the last time each stage ran or was checked)"
    while read -r name st secs; do printf '%-10s %-7s %s\n' "$name" "$st" "$secs"; done < "$STATUS"
    echo
    python3 - "$DOUT/stats.json" "$OUT/$FIT/fit.json" <<'PYEOF'
import json, os, sys
d, f = sys.argv[1:3]
if os.path.exists(d):
    s = json.load(open(d))
    print(f"DOT3D: {s['frames']} frames, {s['seconds_per_frame']:.1f} s per frame, model load {s['seconds_load']:.0f} s, "
          f"peak GPU memory {s['peak_gpu_gb']:.1f} GB")
if os.path.exists(f):
    s = json.load(open(f))["summary"]
    u = s["supervised"]
    share = "n/a" if u["local_light_share"] is None else f"{u['local_light_share']:.2f}"
    print(f"fit: {s['frames_supervised']} frames fitted, {s['frames_dropped']} rejected, {s['fit_seconds']:.0f} s"
          f"{' (colour only)' if s.get('colour_only') else ''}")
    print(f"  share of DOT3D's light change that reached the 3D scene (1 = all): {share}")
    print(f"  change outside the object and its shadow (0-255, should be about 0): {s['outside_change_255']:.4f}")
    print(f"  largest geometry change of any Gaussian (0 with a colour-only fit): {s.get('geometry_max_change')}")
PYEOF
    echo
    echo "look at:"
    for f in "$DOUT/sheet.jpg" "$OUT/$FIT/targets.jpg" "$OUT/$FIT/fit_replay.mp4" "$OUT/compare_$FIT/grid.jpg" \
             "$OUT/compare_$FIT/grid_crop.jpg" "$OUT/compare_$FIT/orbit.mp4" "$OUT/$FIT/composite_fit.ply"; do
      [ ! -e "$f" ] || echo "  $f"
    done
    echo
    verdict
  } > "$REPORT.tmp"
  mv "$REPORT.tmp" "$REPORT"
  cat "$REPORT"
}

rc=0
for st in $STAGES; do
  [ "$st" = report ] || declare -F "s_$st" > /dev/null || { echo "unknown stage: $st ($ALL report)"; exit 2; }
done
[ "$STAGES" = report ] || echo "DOT3D MATCH RUNNING (started $(date '+%F %T'), stages: $STAGES)" > "$REPORT"
for st in $STAGES; do
  [ "$st" != report ] || continue
  log "stage $st"
  t0=$(date +%s)
  "s_$st"; r=$?
  case $r in
    0) if [ "$st" = check ]; then set_status check OK $(( $(date +%s) - t0 )) kept
       else set_status "$st" OK $(( $(date +%s) - t0 )); FORCE=1; fi ;;
    3) set_status "$st" OK "0 (current, skipped)" kept ;;
    *) set_status "$st" FAIL $(( $(date +%s) - t0 )); rc=1; break ;;
  esac
done
s_report
exit $rc
