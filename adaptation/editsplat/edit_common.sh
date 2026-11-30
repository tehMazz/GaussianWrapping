#!/bin/bash
# Sourced by smoke.sbatch and edit.sbatch (ours): runtime env, the profiled runner and one kitchen edit end to end.
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat/adaptation/runtime_env.sh
trap 'rm -rf "$TMPDIR"' EXIT
LOGS=$BG/logs/editsplat; mkdir -p "$LOGS"
IN=$BG/output/editsplat/kitchen/input            # prepare_kitchen.py output (scene links, chkpnt30000.pth, labels.npy)
MASKS=$BG/Omni3DEdit/data/mip360/kitchen/masks    # per-view bulldozer masks (dilated), 779x520, <DSCFxxxx>.png

# profiled OUT TAG CMD...: wall time, peak host RSS (/usr/bin/time -v), peak GPU memory used (nvidia-smi, 1 s)
# -> OUT/profile/TAG.{time,gpu}; one summary line appended to $LOGS/edit_profile.tsv
profiled() {
    local out=$1 tag=$2; shift 2
    mkdir -p "$out/profile"
    local base=$out/profile/$tag s=$SECONDS rc=0
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$base.gpu" 2>/dev/null &
    local smi=$!
    /usr/bin/time -v -o "$base.time" "$@" || rc=$?
    kill $smi 2>/dev/null || true; wait $smi 2>/dev/null || true
    local wall=$((SECONDS - s))
    local rss_kb; rss_kb=$(awk -F': ' '/Maximum resident set size/{print $2}' "$base.time" 2>/dev/null)
    local gpu_mb; gpu_mb=$(sort -n "$base.gpu" 2>/dev/null | tail -1)
    echo "[profile] $tag rc=$rc wall=${wall}s peak_rss=$(( ${rss_kb:-0} / 1048576 ))GiB (${rss_kb:-?} kB) peak_gpu=${gpu_mb:-?}MiB"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" "$out" "$tag" "$rc" "$wall" \
        "${rss_kb:-}" "${gpu_mb:-}" >> "$LOGS/edit_profile.tsv"
    return $rc
}

prepare_input() {
    if [ -s "$IN/chkpnt30000.pth" ] && [ -s "$IN/labels.npy" ] && [ -s "$IN/views.json" ]; then
        echo "[prepare] reusing $IN"; return 0; fi
    (cd "$ES" && python adaptation/prepare_kitchen.py --out "$IN")
}

# run_edit MODE OUT [extra run_bea.py args...]
#   MODE object: prompt "Make the LEGO bulldozer chrome silver metal"; MFG background mask = our per-view masks
#                (OBJ_MFG_MASK=oracle, or langsam = upstream LangSAM "bulldozer"); AGT = attention x label_1
#                (OBJ_AGT=gate, or attn = upstream, label = label_1 only)
#   MODE global: prompt "Make it a snowy winter scene", target_mask_prompt no_mask, GLOBAL_AGT=off (all Gaussians,
#                no trimming) or attn (upstream attention of "winter")
#   EPOCH (default 10 = upstream), MAX_VIEWS (0 = all 244 training views), RASTER (k0 | inria)
#   DRY_RUN=1: only parse + patch (run_bea.py --dry_run), e.g. on the login node:
#     DRY_RUN=1 bash -c 'source adaptation/edit_common.sh; run_edit object /tmp/x; run_edit global /tmp/y'
run_edit() {
    local mode=$1 out=$2; shift 2
    local common=(-s "$IN/scene" -i images_4 -r 1 --data_device cpu --source_checkpoint "$IN/chkpnt30000.pth"
                  --epoch "${EPOCH:-10}" --max_views "${MAX_VIEWS:-0}" --raster "${RASTER:-k0}" --out "$out")
    local spec
    case "$mode" in
      # CLIP BPE splits "bulldozer" into "bulldo" + "zer</w>": upstream matches object_prompt by substring of a token
      # (last match wins; no match -> crash, issue #9), so the AGT word is "bulldo"
      object) spec=(--target_prompt "Make the LEGO bulldozer chrome silver metal" --object_prompt bulldo
                    --target_mask_prompt bulldozer --sampling_prompt "a photo of a chrome silver metal LEGO bulldozer"
                    --mfg_mask "${OBJ_MFG_MASK:-oracle}" --oracle_mask_dir "$MASKS"
                    --agt "${OBJ_AGT:-gate}" --labels "$IN/labels.npy") ;;
      global) spec=(--target_prompt "Make it a snowy winter scene" --object_prompt winter
                    --target_mask_prompt no_mask --sampling_prompt "a photo of a kitchen in a snowy winter scene"
                    --mfg_mask none --agt "${GLOBAL_AGT:-off}") ;;
      *) echo "unknown mode $mode"; return 2 ;;
    esac
    if [ -n "${DRY_RUN:-}" ]; then   # login-node check of the exact arguments: parse + patch, no model loading
        (cd "$ES" && python adaptation/run_bea.py "${common[@]}" "${spec[@]}" "$@" --dry_run); return $?; fi
    rm -rf "$out/model" "$out/targets" "$out/renders"; mkdir -p "$out"
    echo "== EditSplat $mode -> $out  (job ${SLURM_JOB_ID:-local} on $(hostname), $(date))"
    (cd "$ES" && profiled "$out" edit python adaptation/run_bea.py "${common[@]}" "${spec[@]}" "$@") || return $?
    (cd "$ES" && profiled "$out" eval python adaptation/render_eval.py --out "$out" --mode "$mode" \
        --raster "${RASTER:-k0}" --input_dir "$IN" --mask_dir "$MASKS" ${EVAL_MAX_VIEWS:+--max_views $EVAL_MAX_VIEWS}) || return $?
    echo "== outputs: $out"; ls "$out"
}
