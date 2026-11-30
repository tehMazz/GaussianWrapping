#!/bin/bash
#SBATCH --job-name=vse_s2
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --output=logs/%x_%j.out
# VSE smoke S2 (docs/vse/VSE_PLAN.md section 6): K0 key fit + one H+ arc through VACE-1.3B, Mip-NeRF 360 kitchen.
# Six sequential CLI steps in one job (three envs, no servers), exchanging files in the run dir:
#   1 key_prep         GW        original render at K0 + 20 teacher renders, MoGe request          ~40 s (est.)
#   2 moge_key         artifixer MoGe-2 on the keyframe, the K0 render and the 20 teacher renders     ~40 s (est.)
#   3 key,arc_render   GW        sigma_MoGe per D0 band (floor 0.015), key alignment, D_key (detrended) / Cg (D0
#                                <= 2 pivot) / S_key (stops above 20 M grid cells), key fit (<= 3000 its, f_dc lr
#                                0.01, f_rest frozen, plateau stop, cap 300 s), Q0 locks; H+ arc renders, the K
#                                source (warp / anchor), K/G/B, latent-group masks, FAIL-FAST GATE, VACE + MoGe
#                                requests                                                           ~4.5 min (est.;
#                                S2 measured 115 s with an 800-it key fit at 18 it/s, jobs 65315083/4)
#   4 vace             qwenedit  per-pixel VACE window, 81 frames, aligned key as reference        ~6 min (350 s
#                                measured in S2, jobs 65315083/4)
#   5 moge_arc         artifixer MoGe-2 on 16 VACE frames + 16 original renders                     ~45 s (est.)
#   6 arc_fit,eval     GW        paste-back, D_hat, 1500-it arc fit, locked-row check, S2 metrics    ~3 min (166 s
#                                measured in S2)
#   + check_args (~15 s) first; with REUSE, steps 1-2 are replaced by `reuse` (~40 s: model load + K0 render check)
#   total ~14 min expected (S2: 696 s); worst case with the fit time limits (300 s key, 420 s arc) ~22 min < 30 min.
#   The gate stops the job after step 3 (exit 1) when the K/G masks are broken: K share at frame 1 < 50% or G share
#   at frame 64 outside [1%, 60%] (arc/stats.json "gate", arc/grid_masks.jpg); VACE is not run.
# Each step is skipped when its output exists (resubmit the same command to resume after a failure or timeout); a
# step that runs first deletes the done-files of every later step (CHAIN, the same list as vse_s2.py), so a rerun
# never mixes new upstream files with old downstream ones (vse_moge.py also redoes a depth whose image is newer).
# Flags are recorded per step (<run>/args/<step>.json, args/vace.txt): the job starts with `vse_s2.py check_args`,
# which deletes the outputs of the first GW step whose recorded flags differ from this job's EXTRA (and every later
# step), and the VACE step reruns when HOLE / VACE_EXTRA / the prompt changed. So resubmitting with another EXTRA on
# the same RUN reruns from the first affected step (FROM is still there to force a rerun).
# Step times go to <run>/timing.txt (shell) and <run>/timing.json (GW steps).
#   HOLE=depth (default) | grey    VACE hole content arm: the teacher disparity image, or grey 128
#   KSRC=warp (default) | anchor   K source: the aligned key forward-warped with the key-fit depth, or the anchored
#                                  render where rows seen at K0 cover the pixel (one job per arm)
#   RUN                            run dir (default output/editing/vse/mip360_kitchen/s2/${HOLE}_${KSRC})
#   REUSE                          a run dir whose prep/ + moge_key/ are copied (validated by vse_s2.py reuse:
#                                  same keyframe pixels, sigma cameras, and a K0 render of the model that must
#                                  match prep/key_orig.png + key_D0.npy) instead of steps 1-2 (~40 s: model load)
#   EXTRA                          more vse_s2.py flags, e.g. "--key_iters 600 --arc_iters 1200 --sigma 0.02"
#   VACE_EXTRA                     more vace_edit.py pixels flags, e.g. "--no_reference --steps 25"
#   FROM                           rerun from this step on: key_prep | moge_key | key | arc_render | vace | moge_arc |
#                                  arc_fit | eval (deletes its done-file and every later one before starting)
#   sbatch --export=ALL,KSRC=warp,REUSE=output/editing/vse/mip360_kitchen/s2/depth slurm/vse_s2.sh
#   sbatch --export=ALL,KSRC=anchor,REUSE=output/editing/vse/mip360_kitchen/s2/depth slurm/vse_s2.sh
# Needs output/recon/gw_beags/mip360_kitchen/train (iteration 30000) and output/editing/vace/mip360_kitchen/smoke/{path.json,
# keyframe.png} (slurm/vace_smoke.sh). Output: output/editing/vse/mip360_kitchen/s2/${HOLE}_${KSRC}/ (see vse_s2.py): metrics.json,
# grid_arc.jpg, grid_views.jpg, key/{grid_key,key_depth,sigma}.jpg, arc/grid_masks.jpg, vace/grid.jpg,
# arc_fit/grid_targets.jpg.
set -euo pipefail
LDP0=${LD_LIBRARY_PATH:-}                               # MoGe runs as in slurm/mono_prior_prepare.sh (no modules)
source slurm/common.sh
HOLE=${HOLE:-depth}
KSRC=${KSRC:-warp}
RUN=${RUN:-output/editing/vse/mip360_kitchen/s2/${HOLE}_${KSRC}}
M=output/recon/gw_beags/mip360_kitchen/train
S=output/editing/vace/mip360_kitchen/smoke
WDIR=/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
MPY="env LD_LIBRARY_PATH=$LDP0 PYTHONPATH= HF_HUB_OFFLINE=1 /leonardo_scratch/fast/IscrC_EditGS/envs/artifixer/bin/python"
# the prompt of slurm/vace_run.sh
VID_PROMPT="A kitchen in winter, everything covered in fresh white snow and frost: a wooden table with a LEGO bulldozer \
on a tablecloth, snow on the chairs and the floor, soft cold daylight. The camera slowly orbits around the table."
case "$HOLE" in grey|depth) ;; *) echo "HOLE must be grey or depth"; exit 2 ;; esac
case "$KSRC" in warp|anchor) ;; *) echo "KSRC must be warp or anchor"; exit 2 ;; esac
[ -f "$M/point_cloud/iteration_30000/point_cloud.ply" ] || { echo "missing $M iteration 30000"; exit 2; }
[ -f "$S/path.json" ] && [ -f "$S/keyframe.png" ] || { echo "run slurm/vace_smoke.sh first (K0 path + keyframe)"; exit 2; }
mkdir -p "$RUN" logs
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "$RUN/gpu_mem_${SLURM_JOB_ID:-0}.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
GWS=($PY gaussian_wrapping/vse_s2.py -m "$M" --iteration 30000 --run "$RUN" --hole "$HOLE" --k_source "$KSRC"
     --key_path "$S/path.json" --keyframe "$S/keyframe.png" ${EXTRA:-})
# every done-file in run order (= vse_s2.py CHAIN) and the step that writes it
CHAIN=(prep/moge_request.json moge_key/done.json key/metrics.json arc/moge_request.json vace/stats.json
       moge_arc/done.json arc_fit/metrics.json metrics.json)
NAMES=(key_prep moge_key key arc_render vace moge_arc arc_fit eval)
invalidate_from() {  # invalidate_from I: delete CHAIN[I..]
  local i
  for (( i = $1; i < ${#CHAIN[@]}; i++ )); do
    if [ -f "$RUN/${CHAIN[$i]}" ]; then echo "   remove stale $RUN/${CHAIN[$i]}"; rm -f "$RUN/${CHAIN[$i]}"; fi
  done
}
if [ -n "${FROM:-}" ]; then
  idx=-1
  for i in "${!NAMES[@]}"; do [ "${NAMES[$i]}" = "$FROM" ] && idx=$i; done
  [ $idx -ge 0 ] || { echo "FROM must be one of ${NAMES[*]}"; exit 2; }
  echo "== FROM=$FROM: rerun from ${CHAIN[$idx]}"
  invalidate_from $idx
fi
T0=$(date +%s)
echo "== check recorded flags [$(date +%T)]"
"${GWS[@]}" check_args
VFP="$RUN/args/vace.txt"
VNOW="hole=$HOLE model=$WDIR extra=${VACE_EXTRA:-} prompt=$VID_PROMPT"
if [ -f "$RUN/vace/stats.json" ] && { [ ! -f "$VFP" ] || [ "$(cat "$VFP")" != "$VNOW" ]; }; then
  echo "== VACE flags changed (or not recorded): rerun from vace"
  invalidate_from 4
fi
if [ -n "${REUSE:-}" ] && [ ! -f "$RUN/prep/moge_request.json" ]; then
  echo "== reuse prep/ + moge_key/ from $REUSE [$(date +%T)]"
  "${GWS[@]}" reuse --reuse_from "$REUSE"
fi
step() {  # step NAME DONE_FILE CMD...: skip when DONE_FILE exists, else delete the later done-files, run, log the time
  local name=$1 done=$2 t i
  shift 2
  if [ -f "$done" ]; then echo "== skip $name ($done exists)"; return; fi
  for i in "${!CHAIN[@]}"; do [ "$RUN/${CHAIN[$i]}" = "$done" ] && invalidate_from $(( i + 1 )); done
  echo "== $name start [$(date +%T)]"
  t=$(date +%s)
  "$@"
  echo "$name $(( $(date +%s) - t )) s" | tee -a "$RUN/timing.txt"
}
step key_prep       "$RUN/prep/moge_request.json" "${GWS[@]}" key_prep
step moge_key       "$RUN/moge_key/done.json"     $MPY gaussian_wrapping/vse_moge.py --request "$RUN/prep/moge_request.json"
step key_arc_render "$RUN/arc/moge_request.json"  "${GWS[@]}" key,arc_render
step vace           "$RUN/vace/stats.json"        $VPY gaussian_wrapping/vace_edit.py pixels \
     --request "$RUN/arc/vace_request.json" --model "$WDIR" --prompt "$VID_PROMPT" --hole "$HOLE" ${VACE_EXTRA:-}
mkdir -p "$RUN/args" && printf '%s' "$VNOW" > "$VFP"
step moge_arc       "$RUN/moge_arc/done.json"     $MPY gaussian_wrapping/vse_moge.py --request "$RUN/arc/moge_request.json"
step arc_fit_eval   "$RUN/metrics.json"           "${GWS[@]}" arc_fit,eval
echo "total $(( $(date +%s) - T0 )) s" | tee -a "$RUN/timing.txt"
PEAK=$(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$RUN/gpu_mem_${SLURM_JOB_ID:-0}.csv")
echo "peak GPU memory (nvidia-smi): $PEAK MiB"
$PY -c "import json; m = json.load(open('$RUN/metrics.json')); k = json.load(open('$RUN/key/metrics.json')); \
a = json.load(open('$RUN/arc/stats.json')); \
print('key PSNR (aligned key, >= 28):', round(k['psnr_key_after_key_fit'], 2), 'SH degree 0 only:', \
round(k['psnr_key_dc_only'], 2), 'stop:', k['fit']['stop'], 'repair its:', k['fit'].get('repair_iterations')); \
print('sigma near / all:', k['sigma'], k['sigma_all_pixels'], 'bands:', (k.get('sigma_bands') or {}).get('sigmas')); \
print('Cg share:', k['key_depth']['cg_share'], 'S grid cells:', k.get('S_key_grid_cells')); \
print('K share frame 1:', a['k_share_frame1'], 'G share frame 64:', a['g_share_last_kept']); \
print('S2 pass:', json.dumps(m['pass']))"
echo "vse_s2 ${HOLE}_${KSRC} OK [$(date +%T)]"
