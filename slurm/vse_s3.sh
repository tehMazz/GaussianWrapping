#!/bin/bash
#SBATCH --job-name=vse_s3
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
# VSE smoke S3 (docs/vse/VSE_PLAN.md section 6, row S3): the key fan (H+ from S2, H- and U new) + one chained arc C1
# continuing H+, VACE-1.3B, Mip-NeRF 360 kitchen, built on the S2 depth_warp run (its key state is reused; the key
# fit is not rerun). Two resumable debug jobs (gaussian_wrapping/vse_s3.py docstring for the method):
#   STAGE=fan    1 fan_render          GW        S2 key state: H+ seen maps + class check, H- and U renders, warp K,
#                                                seen maps, masks, gates, 2 VACE requests, 1 MoGe request ~1.7 min
#                2 vace_fan            qwenedit  ONE pixels process, H- then U (load ~150 s + 2 x ~175 s)  ~8.5 min
#                3 moge_fan            artifixer MoGe-2 on 2 x (16 VACE + 16 original) frames             ~0.7 min
#                4 fan_fit,fan_eval,   GW        joint fit key + H+ + H- + U (2500 its, ~14.5 it/s, cap 480 s),
#                  diag                          replay / L_fs / probe alpha / S2 checks, grids (~4.5 min); diag:
#                                                key-drop A/B (7 H+-only fits of ~110 s + hybrids, --diag_arms in
#                                                priority order), each arm only when it ends before --stop_at
#                                                (diag/partial.json keeps what ran)                    ~14 min
#                total ~22 min with VACE; ~19 min for FROM=fan_fit (VACE / MoGe skipped). Arms left out run in the
#                next diag run (the chain job); diag/metrics.json is written only when every arm ran
#                STOP_AFTER=fan_render | vace_fan | moge_fan (STAGE=fan too): stop the fan step loop right after that
#                node completes (exit 0, no summary), e.g. job A STOP_AFTER=moge_fan (render + VACE + MoGe), then job
#                B FROM=fan_fit (fit + eval + diag) with the SAME EXTRA / VACE_EXTRA (a different VACE_EXTRA reruns
#                VACE). The fan nodes live in the '# ---- fan nodes' block (tests/test_vse_s3.py runs it with stubs)
#   STAGE=chain  1 chain_render        GW        fan state, multi-source warp (K0 + 48 fan targets), start rule,
#                                                C1 renders, masks, gate, requests                        ~2.5 min
#                2 vace_chain          qwenedit  one window (~150 + ~175 s)                               ~5.5 min
#                3 moge_chain          artifixer                                                          ~0.5 min
#                4 chain_fit,          GW        fit from the fan state over key + C1 + replay of the fan targets
#                  chain_eval,diag               (1500 its, cap 420 s), replay table, grids (~4.5 min); diag if not
#                                                done                                                     ~13-19 min
#                (the chain nodes live in the '# ---- chain nodes' block: chain_render vace_chain moge_chain
#                chain_targets chain_fit; chain_targets stores the window's accepted targets in targets/<arc>/; a
#                legacy C1 dir whose chain_fit already stored them skips it)
#   V6 far windows (docs/vse/vse_v2_plan.md V6): STAGE=chain CHAIN_ARC=C1..C9 (continue H+) | C1m..C9m (continue H-),
#                default C1 (the legacy arc, today's files / command line). A non-C1 window gets --chain_arc <arc>,
#                its own done-files (moge/chain_<arc>_request.json, vace/<arc>/, moge/chain_<arc>_done.json,
#                chain_targets/<arc>.json), records args/<step>_<arc>.json and VACE record
#                args/vace_vace_chain_<arc>.txt, and NO own fit: the job ends after chain_targets ("no own fit").
#                STOP_AFTER (STAGE=chain): chain_render | vace_chain | moge_chain | chain_targets. V6 window EXTRA: --chain_frame0 target --chain_priority hop
#                (+ the run's fan flags incl. --cov_depth d0, KCOL=warp); run the windows serially in CHAIN_ORDER
#                (C1, C1m, C2, C2m, ...): each warps the earlier windows' stored targets (--chain_sources all)
#   STAGE=refit_all  refit_all_fit (ONE fit from the original GW, fan_fit's --fan_start orig recipe, over K0 + the fan +
#                every window with chain_targets done; --refit_arcs / --refit_iters_orig / --refit_time_s_orig /
#                --refit_chain_seeds) + refit_all_eval (metrics_refit_all.json, warp eval on E_new and E_old with the
#                fan model, grid_views_refit_all.jpg, grid_arc_<arc>_refit_all.jpg); STOP_AFTER=refit_all_fit. A
#                finished refit whose windows changed is refused by check_args:refit_all: FROM=refit_all_fit
# Each step is skipped when its done-file exists (resubmit the same command to resume after a failure / timeout); a
# GW step that runs deletes the done-files of every step that depends on it (vse_s3.py DEPS), flags are recorded per
# step (<run>/args/<step>.json; VACE: args/vace_<stage>.txt): `vse_s3.py check_args:<stage>` first deletes the
# outputs of the first step whose recorded flags differ from this job's EXTRA (and its dependents); flags added to the
# code since are not a difference; STAGE=chain never deletes the fan outputs (it stops with the diff). A code change
# that alters a step's output without a flag change is rerun on purpose: FROM=<step>.
#   STAGE=fan | chain | k1 | refit_all   (required; k1 = G3 multi-key iteration, GLOSSARY.md section 9; refit_all: V6)
#   KCOL=render (default) | warp     K colour (--k_colour; classification from warp validity either way)
#   RUN                   default output/editing/vse/mip360_kitchen/s3/${KCOL}
#                         G2 (--g2_fv 1 in EXTRA: FV gate / step scale in place of the lockout, fan stage only):
#                         pass RUN under output/editing/fv/mip360_kitchen/g2_edit/<arm> (g2_w1s2, g2_unc05, ...);
#                         vse_s3.py refuses any other dir, so an s3 / s3_orig dir is never touched
#   S2RUN                 default output/editing/vse/mip360_kitchen/s2/depth_warp (read only)
#   EXTRA / VACE_EXTRA    more vse_s3.py / vace_edit.py flags (e.g. EXTRA="--w_seen -1": the S2 weights)
#                         VACE_EXTRA goes to every vace_edit.py pixels call (fan: H- and U; chain: C1; k1 arcs) and is
#                         part of the VACE node's flag record args/vace_<node>.txt (a change reruns that VACE node and
#                         its dependents), e.g. the VSE v2 hooks VACE_EXTRA="--pin x0 --pin_erode 1 --pin_cells group
#                         --mask_mode group" (V2: group masks are rebuilt from the request's <rgb_dir>/../cls, which
#                         every render step writes as arcs/<arc>/cls/)
#                         V3 seqK: EXTRA="--fan_sources seq --fan_seq U --cov_depth d0" with KCOL=warp (U's K = K0 +
#                         H+'s 16 accepted targets; vse_s3.py fan_seq_arcs refuses other combinations)
#                         leave-one-arc-out: EXTRA="--hold_arc U" STAGE=fan in a COPY of the run dir whose fan_fit /
#                         chain done-files are removed (the fan fit and eval are rerun there; the summary prints the
#                         'loao' block; STAGE=chain refuses it). A dir with chain work or a fan fit under another
#                         hold_arc is refused before anything is deleted; the message prints the cp / rm commands
#   FROM                  rerun from this node: fan_render vace_fan moge_fan fan_fit fan_eval diag chain_render
#                         vace_chain moge_chain chain_targets chain_fit chain_eval refit_all_fit refit_all_eval k1_keep
#                         qwen_k1 k1_edit moge_k1 k1_render vace_k1 moge_k1_arcs k1_fit k1_eval (it and its
#                         dependents; a chain node acts on window $CHAIN_ARC and also clears the windows / refit that
#                         used its targets; a chain node with CHAIN_ARC != C1 needs STAGE=chain)
#   STAGE=k1 only (G3 iteration; GPU budget: the full stage will NOT fit one 30-min debug window with Qwen + 3 VACE
#   windows - resubmit the same command, the resume machinery continues; smoke with EXTRA="--chain_max_sources 8"):
#     G2RUN      (required) the finished G2 fan run dir (E0 + the default start state; read only)
#     KNEW       (required) --k_new: the TRAIN camera that becomes K1 (held-out cameras are refused)
#     KREF       --k_new_ref, default $S2RUN/key/keyframe_aligned.png (K0's edited key)
#     IT         --k_it, default 1; RUN then defaults to output/editing/fv/mip360_kitchen/g3_loop/it${IT}
#     START_STATE  --start_state, default $G2RUN/fan_fit/state.pt
#     KEY_PROMPT the Qwen key instruction (default: the same snow instruction as K0's edit)
#     STOP_AFTER stop the k1 step loop right after this node completes (one of: k1_keep qwen_k1 k1_edit moge_k1
#                k1_render vace_k1 moge_k1_arcs k1_fit; empty = run the full stage). The job then exits 0 without
#                the summary; resubmitting the same command without STOP_AFTER continues from the next node (the
#                done-files skip what already ran). STAGE=k1 here (STAGE=fan: its own nodes, above); any other value
#                is refused. Use it to inspect an
#                intermediate output (e.g. STOP_AFTER=k1_edit: look at the composite / same-view gate before
#                spending GPU time on the K1 arcs and VACE)
#     The k1 fit runs under the G2-best flags (gate tau 1 on w, step scale 10, struct, newborn-only prune / split,
#     trust box 0.5/1.5/1.0 + shrink 1.5, lockout off, --record_views 10, warp targets with --warp_uncovered start
#     + warp eval); EXTRA comes after and may override
#   jid=$(sbatch --parsable --export=ALL,STAGE=fan slurm/vse_s3.sh)
#   sbatch --dependency=afterok:$jid --export=ALL,STAGE=chain slurm/vse_s3.sh
#   sbatch --export=ALL,STAGE=k1,G2RUN=output/editing/fv/mip360_kitchen/g2_edit/g2_w1s2,KNEW=DSCF0881 slurm/vse_s3.sh
set -euo pipefail
LDP0=${LD_LIBRARY_PATH:-}
source slurm/common.sh
STAGE=${STAGE:-}
KCOL=${KCOL:-render}
HOLE=${HOLE:-depth}
S2RUN=${S2RUN:-output/editing/vse/mip360_kitchen/s2/depth_warp}
G2RUN=${G2RUN:-}
KNEW=${KNEW:-}
KREF=${KREF:-$S2RUN/key/keyframe_aligned.png}
IT=${IT:-1}
START_STATE=${START_STATE:-}
STOP_AFTER=${STOP_AFTER:-}
# G3-P2 (STAGE=p2, analyst replies 38/39/43/44; GLOSSARY "G3-P2"): the V8 polish round on the finished G3 iteration
# in $RUN. Nodes p2_render (GW: guides + pin cls + masks + requests under p2/$P2_TAG/) -> vace_p2 (one pixels
# process over the three windows, V5-era hooks: --pin x0 --pin_cells group --mask_mode group --init_sigma
# $P2_SIGMA; no sigma release = the --pin_release_sigma 0.0 default) -> p2_fit,p2_eval (GW: warm refit from
# k1_fit/state.pt under the K1_FLAGS bundle + the eval package). No MoGe node: the polish targets are photometric
# only (reply 39). Will NOT fit one 30-min debug window: resubmit the same command, the done-files resume.
#   P2_TAG      the round subdir <run>/p2/<tag> and record suffix; ARMS = separate sbatch runs:
#               P2a: P2_TAG=p2a P2_SIGMA=0.70 | P2b: P2_TAG=p2b P2_SIGMA=0.62 | P2c: P2_TAG=p2c P2_CONTROL=1
#   P2_SIGMA    --init_sigma of the VACE windows AND --p2_sigma of the GW steps (default 0.70)
#   P2_CONTROL  1 = the P2c control arm: p2_render / vace_p2 skipped, p2_fit --p2_control 1 (no new targets)
#   P2_ITERS    --p2_iters (default 2000); P2_PATHS --p2_paths (default orbit,k1hm,bridge)
#   STOP_AFTER (STAGE=p2): p2_render | vace_p2 | p2_fit | p2_eval
#   sbatch --export=ALL,STAGE=p2,G2RUN=...,KNEW=DSCF0881,P2_TAG=p2a,P2_SIGMA=0.70 slurm/vse_s3.sh
P2_TAG=${P2_TAG:-r1}
P2_SIGMA=${P2_SIGMA:-0.70}
P2_CONTROL=${P2_CONTROL:-0}
P2_ITERS=${P2_ITERS:-2000}
P2_PATHS=${P2_PATHS:-orbit,k1hm,bridge}
# p2 polishes the G3 iteration in its own it-dir (set HERE: the k1 RUN-default lines below are extracted verbatim
# by tests/test_vse_s3.py's chain-block test and must stay byte-identical)
if [ "$STAGE" = p2 ]; then RUN=${RUN:-output/editing/fv/mip360_kitchen/g3_loop/it${IT}}; fi
# V6 chain window (STAGE=chain only): C1 = the legacy arc (today's files and command line), C2.. / C1m.. = far windows
CHAIN_ARC=${CHAIN_ARC:-C1}
[[ "$CHAIN_ARC" =~ ^C[1-9]m?$ ]] || { echo "CHAIN_ARC must be C1..C9 or C1m..C9m"; exit 2; }
if [ "$CHAIN_ARC" = C1 ]; then CREQ=moge/chain_request.json; CDONE=moge/chain_done.json; VTAG=
else CREQ=moge/chain_${CHAIN_ARC}_request.json; CDONE=moge/chain_${CHAIN_ARC}_done.json; VTAG=_$CHAIN_ARC; fi
CHAIN_FLAGS=()                  # the refit / fan / k1 jobs never get --chain_arc (nor a VACE record tag)
if [ "$STAGE" = chain ] && [ "$CHAIN_ARC" != C1 ]; then CHAIN_FLAGS=(--chain_arc "$CHAIN_ARC"); else VTAG=; fi
if [ "$STAGE" = k1 ]; then
  RUN=${RUN:-output/editing/fv/mip360_kitchen/g3_loop/it${IT}}
else
  RUN=${RUN:-output/editing/vse/mip360_kitchen/s3/x1/${KCOL}}
fi
M=output/recon/gw_beags/mip360_kitchen/train
S=output/editing/vace/mip360_kitchen/smoke
WDIR=/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
MPY="env LD_LIBRARY_PATH=$LDP0 PYTHONPATH= HF_HUB_OFFLINE=1 /leonardo_scratch/fast/IscrC_EditGS/envs/artifixer/bin/python"
KEY_PROMPT=${KEY_PROMPT:-"Turn this into a snowy winter scene: cover the table, the LEGO bulldozer, the floor and the \
furniture with fresh white snow and frost. Keep every object, the layout and the camera view exactly the same."}
VID_PROMPT="A kitchen in winter, everything covered in fresh white snow and frost: a wooden table with a LEGO bulldozer \
on a tablecloth, snow on the chairs and the floor, soft cold daylight. The camera slowly orbits around the table."
# STAGE=p2 is guarded separately: tests anchor the literal fan|chain|k1|refit_all case line below
if [ "$STAGE" != p2 ]; then
  case "$STAGE" in fan|chain|k1|refit_all) ;; *) echo "STAGE must be fan, chain, k1, refit_all or p2"; exit 2 ;; esac
fi
case "$KCOL" in render|warp) ;; *) echo "KCOL must be render or warp"; exit 2 ;; esac
[ -f "$M/point_cloud/iteration_30000/point_cloud.ply" ] || { echo "missing $M iteration 30000"; exit 2; }
for f in key/state.pt key/depth.pt key/keyframe_aligned.png arc/stats.json arc_fit/state.pt vace/stats.json \
         moge_arc/done.json; do
  [ -f "$S2RUN/$f" ] || { echo "missing the S2 run file $S2RUN/$f"; exit 2; }
done
if [ "$STAGE" = k1 ] || [ "$STAGE" = p2 ]; then     # p2 runs in the k1 it-dir and needs the same identifiers
  [ -n "$G2RUN" ] || { echo "STAGE=$STAGE needs G2RUN=<finished G2 fan run dir>"; exit 2; }
  [ -n "$KNEW" ] || { echo "STAGE=$STAGE needs KNEW=<train camera image_name> (--k_new)"; exit 2; }
  for f in fan_fit/state.pt fan_fit/metrics.json targets/H+/index.json targets/H-/index.json targets/U/index.json; do
    [ -f "$G2RUN/$f" ] || { echo "missing the G2 run file $G2RUN/$f"; exit 2; }
  done
fi
mkdir -p "$RUN/args" logs
JOB=${SLURM_JOB_ID:-0}
T0=$(date +%s)
STOP_AT=$(( T0 + 29 * 60 ))                      # the GW steps (diag arms) must end by then (30 min job)
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "$RUN/gpu_mem_${JOB}.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
K1_FLAGS=()
if [ "$STAGE" = k1 ] || [ "$STAGE" = p2 ]; then     # p2 refits under the same FV-best bundle (reply 38)
  # the k1 flags + the G2-best fit flags (lockout off = the gate replaces it; EXTRA after them may override):
  # warp targets over E0 u E1 with the UNCOVERED pixels held to the START-STATE render (--warp_uncovered start,
  # never 'orig': the pre-edit GW would wash the K0 edit out; vse_s3.py refuses 'orig' inside k1_fit), and the
  # warp eval / per-sector block the summary prints (always on with --warp_targets)
  K1_FLAGS=(--g2_run "$G2RUN" --k_new "$KNEW" --k_new_ref "$KREF" --k_it "$IT" --start_state "$START_STATE"
            --g2_fv 1 --fv_gate_tau 1.0 --fv_gate_signal w --fv_step_scale 10 --g2_fv_struct 1
            --g2_prune_newborn_only 1 --g2_split_newborn_only 1 --trust_xyz_voxels 0.5 --trust_scale_ratio 1.5
            --trust_opa_delta 1.0 --trust_scale_shrink 1.5 --record_views 10
            --warp_targets train --warp_uncovered start --warp_eval 1)
fi
if [ "$STAGE" = p2 ]; then
  # G3-P2 knobs on top of the bundle (reply 38); the reply-34 ledger records live and p2_fit clears its dir first
  K1_FLAGS+=(--p2_tag "$P2_TAG" --p2_sigma "$P2_SIGMA" --p2_iters "$P2_ITERS" --p2_paths "$P2_PATHS"
             --ledger 1 --ledger_out "$RUN/p2/$P2_TAG/ledger")
  if [ "$P2_CONTROL" = 1 ]; then K1_FLAGS+=(--p2_control 1); fi
fi
GWS=($PY gaussian_wrapping/vse_s3.py -m "$M" --iteration 30000 --run "$RUN" --s2_run "$S2RUN" --hole "$HOLE"
     --k_colour "$KCOL" --key_path "$S/path.json" --keyframe "$S/keyframe.png" --stop_at "$STOP_AT"
     "${K1_FLAGS[@]}" "${CHAIN_FLAGS[@]}" ${EXTRA:-})
if [ -n "${FROM:-}" ]; then
  case " chain_render vace_chain moge_chain chain_targets chain_fit chain_eval " in
    *" $FROM "*)   # only STAGE=chain passes --chain_arc: elsewhere a chain node would clear C1, not $CHAIN_ARC
      if [ "$STAGE" != chain ] && [ "$CHAIN_ARC" != C1 ]; then
        echo "FROM=$FROM with CHAIN_ARC=$CHAIN_ARC needs STAGE=chain (STAGE=$STAGE would invalidate window C1)"
        exit 2
      fi ;;
  esac
  echo "== FROM=$FROM: invalidate it and its dependents"
  "${GWS[@]}" "invalidate:$FROM"
fi
echo "== check recorded flags [$(date +%T)]"
"${GWS[@]}" "check_args:$STAGE"    # STAGE=chain never deletes the fan outputs (it stops with the diff)
done_all() { local f; for f in "$@"; do [ -f "$RUN/$f" ] || return 1; done; }
timed() {  # timed NAME CMD...
  local name=$1 t
  shift
  echo "== $name start [$(date +%T)]"
  t=$(date +%s)
  "$@"
  echo "$name $(( $(date +%s) - t )) s" | tee -a "$RUN/timing.txt"
}
VNOW="hole=$HOLE model=$WDIR extra=${VACE_EXTRA:-} prompt=$VID_PROMPT"
vace_step() {  # vace_step NODE ARC...: one pixels process for the arcs' requests (rerun when the VACE flags changed)
  local node=$1 a reqs=() dones=()
  shift
  for a in "$@"; do reqs+=("$RUN/arcs/$a/vace_request.json"); dones+=("vace/$a/stats.json"); done
  local fp="$RUN/args/vace_${node}${VTAG:-}.txt"   # V6: a non-C1 chain window keeps its own VACE record
  if done_all "${dones[@]}" && { [ ! -f "$fp" ] || [ "$(cat "$fp")" != "$VNOW" ]; }; then
    echo "== VACE flags of $node changed (or not recorded): rerun"
    "${GWS[@]}" "invalidate:$node"
  fi
  if done_all "${dones[@]}"; then echo "== skip $node"; return; fi
  # the GW step that writes the requests deletes the old VACE outputs (DEPS); pixels skips a window whose
  # stats.json exists, so a job killed between the two windows resumes with the second one
  timed "$node" $VPY gaussian_wrapping/vace_edit.py pixels --request "${reqs[@]}" --model "$WDIR" \
    --prompt "$VID_PROMPT" --hole "$HOLE" ${VACE_EXTRA:-}
  printf '%s' "$VNOW" > "$fp"
}
moge_step() {  # moge_step NODE REQUEST DONE
  if [ -f "$RUN/$3" ]; then echo "== skip $1"; return; fi
  timed "$1" $MPY gaussian_wrapping/vse_moge.py --request "$RUN/$2"
}
QNOW="model=Qwen-Image-Edit-2511 prompt=$KEY_PROMPT extra=${QWEN_EXTRA:-}"
qwen_step() {  # qwen_step NODE DONE REQUEST...: one Qwen pipeline load in the qwenedit env (flag record as vace_step)
  local node=$1 done=$2
  shift 2
  local fp="$RUN/args/qwen_${node}.txt"
  if [ -f "$RUN/$done" ] && { [ ! -f "$fp" ] || [ "$(cat "$fp")" != "$QNOW" ]; }; then
    echo "== Qwen flags of $node changed (or not recorded): rerun"
    "${GWS[@]}" "invalidate:$node"
  fi
  if [ -f "$RUN/$done" ]; then echo "== skip $node"; return; fi
  timed "$node" $VPY gaussian_wrapping/vace_edit.py qwen --request "$@" --prompt "$KEY_PROMPT" ${QWEN_EXTRA:-}
  printf '%s' "$QNOW" > "$fp"
}
gw_step() {  # gw_step STEPS DONE...: one GW process unless every done-file exists
  local steps=$1
  shift
  if done_all "$@"; then echo "== skip gw[$steps]"; return; fi
  timed "gw[$steps]" "${GWS[@]}" "$steps"
}
# ---- k1 nodes (STOP_AFTER; tests/test_g3.py extracts this block and runs it with stub steps) ----
K1_NODE_ORDER="k1_keep qwen_k1 k1_edit moge_k1 k1_render vace_k1 moge_k1_arcs k1_fit k1_compose qwen_k1_s2 k1_compose2"
k1_node() {  # k1_node NODE: run one k1 node (the done-file skip lives in the *_step helpers)
  case "$1" in
    k1_keep)      gw_step k1_keep qwen/k1_request.json ;;
    qwen_k1)      qwen_step qwen_k1 qwen/k1/stats.json "$RUN/qwen/k1_request.json" ;;
    k1_edit)      gw_step k1_edit moge/k1_request.json ;;
    moge_k1)      moge_step moge_k1 moge/k1_request.json moge/k1_done.json ;;
    k1_render)    gw_step k1_render moge/k1_arcs_request.json ;;
    vace_k1)      vace_step vace_k1 K1H+ K1H- K1U ;;
    moge_k1_arcs) moge_step moge_k1_arcs moge/k1_arcs_request.json moge/k1_arcs_done.json ;;
    k1_fit)       gw_step k1_fit,k1_eval k1_fit/metrics.json metrics_k1.json ;;
    # k1_compose runs only when --k1_variants is in EXTRA; it is resumable: the first pass may write
    # qwen/k1_s2_request.json + k1/variants/pending.json instead of metrics.json, qwen_k1_s2 serves the
    # request, and k1_compose2 reruns the same step to finish (its done-file is k1/variants/metrics.json).
    # tag mode (reply 27 feature 2, the Q-probe scoring): --k1_compose_tag TAG writes under k1/variants_TAG/,
    # so the done-file check must look THERE - gating on the default metrics.json would skip every tag run
    k1_compose)   case " ${EXTRA:-} " in \
                  *" --k1_compose_tag "*) CTAG=$(printf '%s\n' "${EXTRA}" | sed -n 's/.*--k1_compose_tag  *\([^ ]*\).*/\1/p'); \
                    gw_step k1_compose "k1/variants_${CTAG}/metrics.json" ;; \
                  *" --k1_variants "*) gw_step k1_compose k1/variants/metrics.json ;; \
                  *) echo "== skip k1_compose (no --k1_variants)";; esac ;;
    qwen_k1_s2)   if [ -f "$RUN/qwen/k1_s2_request.json" ] && [ ! -f "$RUN/qwen/k1_s2/stats.json" ]; then \
                    qwen_step qwen_k1_s2 qwen/k1_s2/stats.json "$RUN/qwen/k1_s2_request.json"; \
                  else echo "== skip qwen_k1_s2 (no pending second-seed request)"; fi ;;
    k1_compose2)  if [ -f "$RUN/k1/variants/pending.json" ] && [ ! -f "$RUN/k1/variants/metrics.json" ]; then \
                    gw_step k1_compose k1/variants/metrics.json; \
                  else echo "== skip k1_compose2 (compose finished or never pending)"; fi ;;
    *) echo "unknown k1 node $1"; exit 2 ;;
  esac
}
run_k1_nodes() {  # the k1 step loop; STOP_AFTER=<node> sets K1_STOPPED=1 and stops after that node completes
  local node
  for node in $K1_NODE_ORDER; do
    k1_node "$node"
    if [ "$node" = "${STOP_AFTER:-}" ]; then
      echo "== STOP_AFTER=$node: k1 step loop stopped after this node (resubmit without STOP_AFTER to continue)"
      K1_STOPPED=1
      return 0
    fi
  done
}
# ---- end k1 nodes ----
# ---- fan nodes (STOP_AFTER; tests/test_vse_s3.py extracts this block and runs it with stub steps) ----
FAN_NODE_ORDER="fan_render vace_fan moge_fan fan_fit"   # fan_fit = the GW node fan_fit,fan_eval,diag
FAN_STOP_NODES="fan_render vace_fan moge_fan"           # the STOP_AFTER values of STAGE=fan
fan_node() {  # fan_node NODE: run one fan node (the done-file skip lives in the *_step helpers)
  case "$1" in
    fan_render) gw_step fan_render moge/fan_request.json ;;
    vace_fan)   vace_step vace_fan H- U ;;
    moge_fan)   moge_step moge_fan moge/fan_request.json moge/fan_done.json ;;
    fan_fit)    gw_step fan_fit,fan_eval,diag fan_fit/metrics.json metrics_fan.json diag/metrics.json ;;
    *) echo "unknown fan node $1"; exit 2 ;;
  esac
}
run_fan_nodes() {  # the fan step loop; STOP_AFTER=<node> sets FAN_STOPPED=1 and stops after that node completes
  local node
  for node in $FAN_NODE_ORDER; do
    fan_node "$node"
    if [ "$node" = "${STOP_AFTER:-}" ]; then
      echo "== STOP_AFTER=$node: fan step loop stopped after this node (resubmit without STOP_AFTER, e.g. with" \
           "FROM=fan_fit and the same EXTRA / VACE_EXTRA, to continue)"
      FAN_STOPPED=1
      return 0
    fi
  done
}
# ---- end fan nodes ----
# ---- chain nodes (STOP_AFTER; tests/test_vse_s3.py extracts this block and runs it with stub steps) ----
CHAIN_NODE_ORDER="chain_render vace_chain moge_chain chain_targets chain_fit"   # chain_fit = C1's fit+eval+diag
CHAIN_STOP_NODES="chain_render vace_chain moge_chain chain_targets"            # the STOP_AFTER values of STAGE=chain
chain_node() {  # chain_node NODE: run one chain node of window $CHAIN_ARC (the done-file skip lives in the helpers)
  case "$1" in
    chain_render)  gw_step chain_render "$CREQ" ;;
    vace_chain)    vace_step vace_chain "$CHAIN_ARC" ;;
    moge_chain)    moge_step moge_chain "$CREQ" "$CDONE" ;;
    chain_targets) if [ "$CHAIN_ARC" = C1 ] && done_all chain_fit/metrics.json \
                      && ! done_all chain_targets/C1.json; then
                     echo "== skip chain_targets (legacy C1 dir: chain_fit stored the targets)"
                   else gw_step chain_targets "chain_targets/$CHAIN_ARC.json"; fi ;;
    chain_fit)     if [ "$CHAIN_ARC" != C1 ]; then
                     echo "== $CHAIN_ARC is a V6 window: no own fit (STAGE=refit_all fits every window)"
                     CHAIN_STOPPED=1; return 0; fi
                   gw_step chain_fit,chain_eval,diag chain_fit/metrics.json metrics_chain.json diag/metrics.json ;;
    *) echo "unknown chain node $1"; exit 2 ;;
  esac
}
run_chain_nodes() {  # the chain step loop; STOP_AFTER=<node> (or a V6 window's chain_fit) sets CHAIN_STOPPED=1
  local node
  for node in $CHAIN_NODE_ORDER; do
    chain_node "$node"
    [ "${CHAIN_STOPPED:-0}" = 1 ] && return 0
    if [ "$node" = "${STOP_AFTER:-}" ]; then
      echo "== STOP_AFTER=$node: chain step loop stopped after this node"; CHAIN_STOPPED=1; return 0
    fi
  done
}
# ---- end chain nodes ----
# G3-P2 env node (defined OUTSIDE the extracted block, as vace_step is for k1): ONE pixels process over the polish
# windows' requests with the V5-era hooks (vace_probe.add_hook_args; vace_edit routes to run_arm whenever a hook
# flag is off default). --pin_release_sigma 0.0 = no sigma release is already the default - nothing to pass.
# Frame 0 of every polish window is the kept LEAD-IN frame (defect fix 2026-11-28): run_arm --mask_mode group
# rebuilds its mask with frame0_keep=True hardwired (vace_probe.group_masks, read-only peer code), so VACE keeps
# all of frame 0 (output = the guide, fit-render fill included) and the GW side excludes it from the fit targets
# and the request's accepted list (vse_s3.p2_masks / p2_target_frames / p2_accepted; GLOSSARY "P2 lead-in frame").
P2DIR="$RUN/p2/$P2_TAG"
P2_HOOKS="--pin x0 --pin_cells group --mask_mode group --init_sigma $P2_SIGMA"
p2_vace_step() {
  local a reqs=() dones=()
  for a in ${P2_PATHS//,/ }; do
    reqs+=("$P2DIR/arcs/$a/vace_request.json")
    dones+=("p2/$P2_TAG/vace/$a/stats.json")
  done
  local vnow="hole=$HOLE model=$WDIR extra=$P2_HOOKS ${VACE_EXTRA:-} prompt=$VID_PROMPT"
  local fp="$RUN/args/vace_vace_p2_${P2_TAG}.txt"     # per-tag VACE record (arms never clobber each other)
  if done_all "${dones[@]}" && { [ ! -f "$fp" ] || [ "$(cat "$fp")" != "$vnow" ]; }; then
    echo "== VACE flags of vace_p2 changed (or not recorded): rerun"
    "${GWS[@]}" "invalidate:vace_p2"
  fi
  if done_all "${dones[@]}"; then echo "== skip vace_p2"; return; fi
  timed vace_p2 $VPY gaussian_wrapping/vace_edit.py pixels --request "${reqs[@]}" --model "$WDIR" \
    --prompt "$VID_PROMPT" --hole "$HOLE" $P2_HOOKS ${VACE_EXTRA:-}
  printf '%s' "$vnow" > "$fp"
}
# ---- p2 nodes (STOP_AFTER; tests/test_p2.py extracts this block and runs it with stub steps) ----
P2_NODE_ORDER="p2_render vace_p2 p2_fit p2_eval"
p2_node() {  # p2_node NODE: run one G3-P2 node (P2_CONTROL=1 = the P2c arm: no render, no VACE - reply 38)
  case "$1" in
    p2_render) if [ "${P2_CONTROL:-0}" = 1 ]; then echo "== skip p2_render (P2c control: no new targets)"
               else gw_step p2_render "p2/$P2_TAG/render.json"; fi ;;
    vace_p2)   if [ "${P2_CONTROL:-0}" = 1 ]; then echo "== skip vace_p2 (P2c control: no new targets)"
               else p2_vace_step; fi ;;
    p2_fit)    gw_step p2_fit "p2/$P2_TAG/p2_fit/metrics.json" ;;
    p2_eval)   gw_step p2_eval "p2/$P2_TAG/metrics_p2.json" ;;
    *) echo "unknown p2 node $1"; exit 2 ;;
  esac
}
run_p2_nodes() {  # the p2 step loop; STOP_AFTER=<node> sets P2_STOPPED=1 and stops after that node completes
  local node
  for node in $P2_NODE_ORDER; do
    p2_node "$node"
    if [ "$node" = "${STOP_AFTER:-}" ]; then
      echo "== STOP_AFTER=$node: p2 step loop stopped after this node (resubmit without STOP_AFTER to continue)"
      P2_STOPPED=1
      return 0
    fi
  done
}
# ---- end p2 nodes ----
if [ -n "$STOP_AFTER" ]; then
  if [ "$STAGE" = fan ]; then
    case " $FAN_STOP_NODES " in
      *" $STOP_AFTER "*) ;;
      *) echo "STOP_AFTER=$STOP_AFTER: STAGE=fan stops after one of: $FAN_STOP_NODES"; exit 2 ;;
    esac
  elif [ "$STAGE" = chain ]; then
    case " $CHAIN_STOP_NODES " in
      *" $STOP_AFTER "*) ;;
      *) echo "STOP_AFTER=$STOP_AFTER: STAGE=chain stops after one of: $CHAIN_STOP_NODES"; exit 2 ;;
    esac
  elif [ "$STAGE" = p2 ]; then
    case " $P2_NODE_ORDER " in
      *" $STOP_AFTER "*) ;;
      *) echo "STOP_AFTER=$STOP_AFTER: STAGE=p2 stops after one of: $P2_NODE_ORDER"; exit 2 ;;
    esac
  elif [ "$STAGE" = refit_all ]; then
    [ "$STOP_AFTER" = refit_all_fit ] || { echo "STOP_AFTER=$STOP_AFTER: STAGE=refit_all stops after refit_all_fit"
                                           exit 2; }
  else
    [ "$STAGE" = k1 ] || { echo "STOP_AFTER is a STAGE=k1 / STAGE=fan knob"; exit 2; }
    case " $K1_NODE_ORDER " in
      *" $STOP_AFTER "*) ;;
      *) echo "STOP_AFTER=$STOP_AFTER: must be one of: $K1_NODE_ORDER"; exit 2 ;;
    esac
  fi
fi
if [ "$STAGE" = fan ]; then
  FAN_STOPPED=0
  run_fan_nodes
  if [ "$FAN_STOPPED" = 1 ]; then
    echo "total $(( $(date +%s) - T0 )) s (STAGE=fan, STOP_AFTER=$STOP_AFTER)" | tee -a "$RUN/timing.txt"
    echo "peak GPU memory (nvidia-smi): $(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$RUN/gpu_mem_${JOB}.csv") MiB"
    echo "vse_s3 STAGE=fan STOP_AFTER=$STOP_AFTER OK [$(date +%T)]"
    exit 0
  fi
elif [ "$STAGE" = k1 ]; then
  # G3 iteration (vse_s3.py module docstring): GW step writes a request = its done-file, the env step consumes it;
  # the node loop lives in run_k1_nodes above (STOP_AFTER stops it after the named node)
  K1_STOPPED=0
  run_k1_nodes
  if [ "$K1_STOPPED" = 1 ]; then
    echo "total $(( $(date +%s) - T0 )) s (STAGE=k1, STOP_AFTER=$STOP_AFTER)" | tee -a "$RUN/timing.txt"
    echo "vse_s3 STAGE=k1 STOP_AFTER=$STOP_AFTER OK [$(date +%T)]"
    exit 0
  fi
elif [ "$STAGE" = p2 ]; then
  # G3-P2 polish (reply 38) on the FINISHED G3 iteration in $RUN; P2a/P2b/P2c run as separate sbatch jobs, each
  # with its own P2_TAG (one run dir, per-tag files and records). This branch always exits 0 before the shared
  # end-of-job summary below: that heredoc reads metrics_${STAGE}.json at the run root with k1-shaped keys, while
  # the p2 metrics live in p2/$P2_TAG/metrics_p2.json (printed here instead).
  [ -f "$RUN/metrics_k1.json" ] || { echo "run STAGE=k1 first ($RUN/metrics_k1.json missing)"; exit 2; }
  P2_STOPPED=0
  run_p2_nodes
  echo "total $(( $(date +%s) - T0 )) s (STAGE=p2, P2_TAG=$P2_TAG, STOP_AFTER=$STOP_AFTER)" | tee -a "$RUN/timing.txt"
  echo "peak GPU memory (nvidia-smi): $(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$RUN/gpu_mem_${JOB}.csv") MiB"
  if [ "$P2_STOPPED" = 0 ] && [ -f "$P2DIR/metrics_p2.json" ]; then
    # P2EOF, not EOF: tests extract the shared end-of-job summary as the FIRST <<'EOF' heredoc of this file
    $PY - "$P2DIR" <<'P2EOF'
import json, os, sys
m = json.load(open(os.path.join(sys.argv[1], "metrics_p2.json")))
print("P2 pass:", json.dumps(m.get("pass")))
print("forgetting vs the P2 start state (dB, per arc):",
      {a: None if r.get("drop_db") is None else round(r["drop_db"], 3)
       for a, r in (m.get("forgetting", {}).get("per_arc") or {}).items()})
k0 = m.get("k0", {})
print("K0 PSNR:", None if k0.get("psnr") is None else round(k0["psnr"], 2),
      "(start", None if k0.get("psnr_start") is None else round(k0["psnr_start"], 2),
      ", floor", k0.get("floor"), ", band +-", k0.get("noise_band_db"), "dB)")
pl = m.get("plume", {})
print("plume background front share (orbit 126-133):", None if pl.get("start_mean") is None else
      round(pl["start_mean"], 5), "->", None if pl.get("now_mean") is None else round(pl["now_mean"], 5))
print("depth drift (bulldozer forward pull per path):",
      {k: round(v.get("forward_pull_share", 0.0), 4) for k, v in (m.get("depth_drift") or {}).items()})
pins = m.get("pinned_cells") or {}
print("pinned-cell check:", {k: v.get("pass") for k, v in pins.items()})
P2EOF
  fi
  echo "vse_s3 STAGE=p2 P2_TAG=$P2_TAG OK [$(date +%T)]"
  exit 0
elif [ "$STAGE" = refit_all ]; then
  # V6: ONE fit from the original GW over K0 + the fan + every window with stored targets, then its eval
  [ -f "$RUN/metrics_fan.json" ] || { echo "run STAGE=fan first ($RUN/metrics_fan.json missing)"; exit 2; }
  compgen -G "$RUN/chain_targets/*.json" >/dev/null || { echo "no V6 window with stored targets in $RUN/chain_targets"
                                                          exit 2; }
  gw_step refit_all_fit refit_all_fit/metrics.json
  if [ "$STOP_AFTER" = refit_all_fit ]; then
    echo "total $(( $(date +%s) - T0 )) s (STAGE=refit_all, STOP_AFTER=$STOP_AFTER)" | tee -a "$RUN/timing.txt"
    echo "peak GPU memory (nvidia-smi): $(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$RUN/gpu_mem_${JOB}.csv") MiB"
    echo "vse_s3 STAGE=refit_all STOP_AFTER=$STOP_AFTER OK [$(date +%T)]"
    exit 0
  fi
  gw_step refit_all_eval metrics_refit_all.json
else
  [ -f "$RUN/metrics_fan.json" ] || { echo "run STAGE=fan first ($RUN/metrics_fan.json missing)"; exit 2; }
  CHAIN_STOPPED=0
  run_chain_nodes
  if [ "$CHAIN_STOPPED" = 1 ]; then
    echo "total $(( $(date +%s) - T0 )) s (STAGE=chain, CHAIN_ARC=$CHAIN_ARC, STOP_AFTER=$STOP_AFTER)" \
      | tee -a "$RUN/timing.txt"
    echo "peak GPU memory (nvidia-smi): $(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$RUN/gpu_mem_${JOB}.csv") MiB"
    echo "vse_s3 STAGE=chain CHAIN_ARC=$CHAIN_ARC STOP_AFTER=$STOP_AFTER OK [$(date +%T)]"
    exit 0
  fi
fi
echo "total $(( $(date +%s) - T0 )) s (STAGE=$STAGE)" | tee -a "$RUN/timing.txt"
PEAK=$(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$RUN/gpu_mem_${JOB}.csv")
echo "peak GPU memory (nvidia-smi): $PEAK MiB"
$PY - "$RUN" "$STAGE" <<'EOF'
import json, os, sys
run, stage = sys.argv[1], sys.argv[2]
m = json.load(open(os.path.join(run, f"metrics_{stage}.json")))
print(f"S3 {stage} pass:", json.dumps(m["pass"]))
print("replay drop per arc (dB, all / K px):", {a: (round(r["drop_db"], 3), None if r["drop_K_db"] is None else
                                                    round(r["drop_K_db"], 3)) for a, r in m["replay"]["per_arc"].items()})
g = m["geometry"]["now"]
print("L_fs violations vs D0 (held-out, the old bar):", round(g["heldout_train"]["share"], 4), "probe alpha excess:",
      g["probe_alpha_excess"])
if "heldout_train_edit" in g:
    e = g["heldout_train_edit"]
    print("L_fs violations, front vs the edit-aware teacher + behind vs D0 (the bar):", round(e["share"], 4),
          "front", round(e["front_share"], 4), "behind", round(e["behind_share"], 4),
          "original model:", round(m["geometry"]["original"]["heldout_train_edit"]["share"], 4))
lo = m.get("loao")                                # leave-one-arc-out fan (--hold_arc): the held arc's own score
if lo:
    r = lambda x, nd: None if x is None else round(x, nd)
    print(f"LOAO: arc {lo['arc']} held out of the fan fit, {len(lo['frames'])} stored frames ({lo['scored_on']}):",
          {t: {"psnr_G": r(lo[t]["psnr_G"], 2), "ssim_G": r(lo[t]["ssim_G"], 4),
               "depth_rel_err_median": r(lo[t]["depth_rel_err_median"], 4),
               "depth_hole_share": r(lo[t]["depth_hole_share"], 4)} for t in ("fan", "key_state") if t in lo})
    print("LOAO per frame, fan state (frame, G PSNR, G SSIM, depth rel err median):",
          [(f["frame"], r(f["psnr_G"], 2), r(f["ssim_G"], 4), r(f["depth_rel_err_median"], 4))
           for f in lo["fan"]["per_frame"]])
fmj = json.load(open(os.path.join(run, f"{stage}_fit", "metrics.json")))
fm = fmj["fit"]
sq = fmj.get("seq") if stage == "fan" else None   # V3 seqK (--fan_sources seq): U's K from K0 + H+'s targets
if sq:
    print(f"seqK: arcs {sq.get('arcs')} warped K0 + H+'s accepted targets; K share by owner (mean, kept frames):",
          json.dumps(sq.get("k_by_owner_mean_kept")), "; fit's H+ targets identical to the sources:",
          sq.get("h_plus_targets_identical"))
print("free-space guard:", json.dumps(fm.get("free_space_guard")))
wt = fmj.get("warp_targets")                      # --warp_targets (rung 2): the fit's warp targets
if wt:
    cs = wt.get("covered_share_mean_used")
    print(f"warp targets ({wt['mode']}, every {wt['stride']}th prior camera, w_warp {wt['w_warp']}, p_warp "
          f"{wt['p_warp']}, seen {wt['seen']}): {wt['targets']} of {wt['cameras']} cameras (covered share < "
          f"{wt['min_cov']} skipped: {len(wt['skipped_low_coverage'])}), mean covered share "
          f"{None if cs is None else round(cs, 3)}, E = K0 + {wt['E']['arcs']}"
          + (f" minus {wt['E']['replay_k_dropped_px']} K-dropped replay px" if "replay_k_dropped_px" in wt["E"] else "")
          + (f"; w_warp scales: {wt['w_warp_scales']}" if "w_warp_scales" in wt else "") + "; fit draws per group:",
          fm.get("group_draws"))
if stage == "k1":                                 # G3: forgetting table, gate info, per-sector warp eval
    fg = m.get("forgetting", {})
    print(f"forgetting vs the start state (bar {fg.get('bar_db')} dB, K0 + fan arcs): "
          f"{'PASS' if fg.get('pass') else 'FAIL'}",
          {a: None if r.get("drop_db") is None else round(r["drop_db"], 3)
           for a, r in fg.get("per_arc", {}).items()})
    gv = (fmj.get("fit", {}).get("start") or {}).get("g2_fv", {})
    print("k1 gate (masses from the START state over E1):", json.dumps(
        {k: gv.get(k) for k in ("base", "e_cameras", "gated_out", "g0_rows", "seed_rows_ungated",
                                "step_scale_median", "identity")}, default=str)[:600])
    ps = (m.get("warp_eval") or {}).get("per_sector")
    if ps:
        print("warp eval per azimuth sector (A = nearest K0):",
              {s: {"cams": v["cameras"], "cov": round(v["covered_share"], 3),
                   "k1_psnr_cov": None if v.get("k1", {}).get("psnr_covered") is None else
                   round(v["k1"]["psnr_covered"], 2)} for s, v in ps.items()})
we = m.get("warp_eval")                           # info, no bar: vse_coverage's held-out numbers for this model
if we:
    r = lambda x, nd: None if x is None else round(x, nd)
    for sname in ("near", "far"):
        ref_m = we["models"].get("original", we["models"].get("start", {}))   # k1: the start state is the reference
        c, mo, og = we["coverage"].get(sname, {}), we["models"][stage].get(sname, {}), ref_m.get(sname, {})
        print(f"warp_eval {sname} ({c.get('cameras')} held-out cameras; E = K0 + {we['E']['arcs']}): covered share "
              f"{r(c.get('covered_share'), 4)}, {stage} PSNR vs the warped edit on covered px "
              f"{r(mo.get('psnr_covered'), 2)} dB (original {r(og.get('psnr_covered'), 2)}), glitter px "
              f"{mo.get('glitter_px')} (covered {mo.get('glitter_covered_px')}, seen-only "
              f"{mo.get('glitter_seen_only_px')}, uncovered {mo.get('glitter_uncovered_px')}); grids: {we['dir']}/")
        fa = we["models"].get("fan", {}).get(sname)  # V6 refit_all: the fan model scored by the same evaluator
        if fa is not None:
            print(f"warp_eval {sname} fan model on the same E: PSNR on covered {r(fa.get('psnr_covered'), 2)} dB, "
                  f"glitter px {fa.get('glitter_px')}")
we0 = m.get("warp_eval_Eold")                     # refit_all: the same models on the OLD edited set E_old = K0 + fan
if we0:
    for sname in ("near", "far"):
        c, mo, fa = (we0["coverage"].get(sname, {}), we0["models"][stage].get(sname, {}),
                     we0["models"].get("fan", {}).get(sname, {}))
        print(f"warp_eval E_old {sname}: covered {c.get('covered_share')}, {stage} PSNR covered "
              f"{mo.get('psnr_covered')} (fan {fa.get('psnr_covered')}), glitter {mo.get('glitter_px')} "
              f"(fan {fa.get('glitter_px')})")
uv = fmj.get("uncovered_vs_fan")                  # refit_all: prior-camera share that turned from held to edited
if uv:
    print("uncovered (held at the original) minus the refit's, prior cameras:", json.dumps(uv))
p = os.path.join(run, "diag", "metrics.json")
p = p if os.path.exists(p) else os.path.join(run, "diag", "partial.json")
if os.path.exists(p):
    d = json.load(open(p))
    print(f"diag ({os.path.basename(p)}) key drops (dB) / key PSNR right after seeding:",
          {k: (v.get("key_drop_db", "skipped" if "skipped" in v else "error"), v.get("key_psnr_it0_seeded"))
           for k, v in d["ab"].items()},
          "hybrids:", {k: round(v["key_drop_db"], 3) for k, v in d["hybrids"].items() if isinstance(v, dict)})
EOF
echo "vse_s3 STAGE=$STAGE OK [$(date +%T)]"
