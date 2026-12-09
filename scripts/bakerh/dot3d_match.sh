#!/usr/bin/env bash
# BakerH VM: match an inserted object to its scene's light with DOT3D (final recipe RL-A1c). It wraps
# scripts/dot3d_match.sh with the VM's Pythons and runs it in the background.
#
#   PLACE=<placement folder> bash scripts/bakerh/dot3d_match.sh            # all stages, background
#   PLACE=<placement folder> LIMIT=8 bash scripts/bakerh/dot3d_match.sh    # smoke: DOT3D on 8 frames, no fit
#   PLACE=<placement folder> bash scripts/bakerh/dot3d_match.sh --fg fit renders    # foreground, chosen stages
#
# Before the first run: bash scripts/bakerh/dot3d_setup.sh (env + weights), and a placement folder made by
# gaussian_wrapping/insertion/place.py (docs/handoff/HANDOFF_RELIGHT.md section 9 has the commands).
# OUT defaults to output/relighting/insertion/<target>/<object name>, both read from placement.json. Two objects
# with the same name in the same scene share that folder: give OUT yourself then.
# One run at a time: a second call while one is running is refused.
# Log: output/bakerh_logs/dot3d_match/latest/all.log; result: <OUT>/DOT3D_MATCH_REPORT.txt (also copied next to
# the log as REPORT.txt). Its last line: DOT3D MATCH OK, DOT3D SMOKE OK, DOT3D MATCH PARTIAL: ..., DOT3D MATCH
# FAIL: <stage>, or DOT3D MATCH RUNNING while it is going.
# Knobs: GPU (default 1), PY (<repo>/.venv-bakerh), DPY (<repo>/.venv-dot3d), DOT3D_DIR (<repo>/checkpoints/dot3d),
# FFMPEG (default: the H.264 ffmpeg that dot3d_setup.sh put into .venv-dot3d, else the one on the PATH),
# and those of scripts/dot3d_match.sh (COLOUR_ONLY, LIMIT, FORCE, ITERS, EXTRA_VARIANTS, ...).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
: "${PLACE:?PLACE=<placement folder with composite.ply, object_placed.ply, placement.json>}"
[ -f "$PLACE/placement.json" ] || { echo "no placement.json in PLACE=$PLACE (from $(pwd))"; exit 1; }
PLACE=$(cd "$PLACE" && pwd)          # absolute, before the cd below
cd "$ROOT"
GPU=${GPU:-1}
export PY=${PY:-$ROOT/.venv-bakerh/bin/python}
DOT3D_VENV_PY=$ROOT/.venv-dot3d/bin/python
export DPY=${DPY:-env PYTHONPATH= $DOT3D_VENV_PY}
export DOT3D_DIR=${DOT3D_DIR:-$ROOT/checkpoints/dot3d}
export PLACE
if [ -z "${FFMPEG:-}" ] && [ -x "$DOT3D_VENV_PY" ]; then
  FFMPEG=$(PYTHONPATH= "$DOT3D_VENV_PY" -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())" 2> /dev/null || true)
fi
if [ -n "${FFMPEG:-}" ]; then export FFMPEG; else unset FFMPEG; fi
if [ -z "${OUT:-}" ]; then
  OUT=$(python3 -c "
import json, os, sys
P = json.load(open(os.path.join(sys.argv[1], 'placement.json')))
name = lambda v: os.path.splitext(os.path.basename(str(v)))[0]
print(os.path.join('output/relighting/insertion', name(P['target']), name(P.get('asset_name') or P['asset'])))" "$PLACE") \
    || { echo "could not read the scene and object names from $PLACE/placement.json: give OUT=<results folder>"; exit 1; }
fi
export OUT
LOG_ROOT=$ROOT/output/bakerh_logs/dot3d_match
MODE=bg
if [ "${1:-}" = "--fg" ]; then MODE=fg; shift; fi
if [ -z "${BAKERH_CHILD:-}" ] && [ -f "$LOG_ROOT/latest/pgid" ] && kill -0 -- "-$(cat "$LOG_ROOT/latest/pgid")" 2> /dev/null; then
  echo "A DOT3D match is already running; see $LOG_ROOT/latest/all.log (stop: kill -- -\$(cat $LOG_ROOT/latest/pgid))"
  exit 1
fi
STAMP=${BAKERH_STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_DIR=$LOG_ROOT/$STAMP
mkdir -p "$RUN_DIR"
ln -sfn "$STAMP" "$LOG_ROOT/latest"
if [ "$MODE" = bg ]; then
  launcher=(nohup)
  ! command -v setsid > /dev/null || launcher=(setsid nohup)
  BAKERH_CHILD=1 BAKERH_STAMP=$STAMP GPU=$GPU "${launcher[@]}" bash "$HERE/dot3d_match.sh" --fg "$@" \
    >> "$RUN_DIR/all.log" 2>&1 < /dev/null &
  pid=$!
  sleep 2
  kill -0 "$pid" 2> /dev/null || { echo "The run stopped during start-up; see $RUN_DIR/all.log"; exit 1; }
  echo "Started the DOT3D object match (GPU $GPU)."
  echo "  log:    $LOG_ROOT/latest/all.log"
  echo "  report: $OUT/DOT3D_MATCH_REPORT.txt"
  echo "  stop:   kill -- -\$(cat $LOG_ROOT/latest/pgid)"
  exit 0
fi
ps -o pgid= -p $$ | tr -d ' ' > "$RUN_DIR/pgid"
if [ -n "${BAKERH_CHILD:-}" ]; then exec >> "$RUN_DIR/all.log" 2>&1; else exec > >(tee -a "$RUN_DIR/all.log") 2>&1; fi
echo "[$(date '+%F %T')] DOT3D match: PLACE=$PLACE OUT=$OUT GPU=$GPU FFMPEG=${FFMPEG:-(default)}"
rc=0
CUDA_VISIBLE_DEVICES=$GPU bash "$ROOT/scripts/dot3d_match.sh" "$@" || rc=$?
[ ! -f "$OUT/DOT3D_MATCH_REPORT.txt" ] || cp "$OUT/DOT3D_MATCH_REPORT.txt" "$RUN_DIR/REPORT.txt"
rm -f "$RUN_DIR/pgid"
exit $rc
