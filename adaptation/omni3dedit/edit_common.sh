#!/bin/bash
# Sourced by edit_smoke.sbatch and scene_global.sbatch: env, offline caches, and a profiled runner for the
# README inference command. Same exports as bench_run.sbatch; TMPDIR node-local (never /leonardo_scratch/fast).
IP=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper
BG=$IP/BEA-GS_GWrap   # outputs: $BG/output/omni3dedit/<scene>/<mode>
REPO=$BG/Omni3DEdit
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/env.sh >/dev/null 2>&1
C=/leonardo_work/IscrC_EditGS/.cache_inpaint
if [ -d /scratch_local ] && [ -w /scratch_local ]; then export TMPDIR=/scratch_local/o3e_${SLURM_JOB_ID:-$$}
else export TMPDIR=$C/tmp/o3e_${SLURM_JOB_ID:-$$}; fi
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export TORCH_HOME=$C/torch XDG_CACHE_HOME=$C/xdg PIP_CACHE_DIR=$C/pip UV_CACHE_DIR=$C/uv \
       TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor MPLCONFIGDIR=$TMPDIR/mpl \
       HF_HOME=$C/huggingface HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
PY=$ENVS/omni3dedit_official/bin/python; QPY=$ENVS/qwenedit/bin/python
LOGS=$BG/logs/omni3dedit; mkdir -p "$LOGS"

declare -A YAML=([add]=configs/train/seva_edit_mmdit_add.yaml [appearance]=configs/train/seva_edit_mmdit_appearance.yaml
                [remove]=configs/train/seva_edit_mmdit_remove.yaml)
declare -A CKPT=([add]=checkpoints/omni3dedit_add.ckpt [appearance]=checkpoints/omni3dedit_apperance.ckpt
                 [remove]=checkpoints/omni3dedit_remove.ckpt)   # "apperance": upstream file name

# profiled TAG CMD...: wall time, peak host RSS (/usr/bin/time -v), peak GPU memory used (nvidia-smi, 1 s)
# -> $LOGS/<TAG>_<job>.{time,gpu}; one summary line appended to $LOGS/edit_profile.tsv
profiled() {
    local tag=$1; shift
    local base=$LOGS/${tag}_${SLURM_JOB_ID:-local} s=$SECONDS rc=0
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$base.gpu" 2>/dev/null &
    local smi=$!
    /usr/bin/time -v -o "$base.time" "$@" || rc=$?
    kill $smi 2>/dev/null || true; wait $smi 2>/dev/null || true
    local wall=$((SECONDS - s))
    local rss_kb; rss_kb=$(awk -F': ' '/Maximum resident set size/{print $2}' "$base.time" 2>/dev/null)
    local gpu_mb; gpu_mb=$(sort -n "$base.gpu" 2>/dev/null | tail -1)
    echo "[profile] $tag rc=$rc wall=${wall}s peak_rss=$(( ${rss_kb:-0} / 1048576 ))GiB (${rss_kb:-?} kB) peak_gpu=${gpu_mb:-?}MiB"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" "$tag" "$rc" "$wall" "${rss_kb:-}" "${gpu_mb:-}" \
        >> "$LOGS/edit_profile.tsv"
    return $rc
}

# omni_infer TASK JSON_FOLDER SAVE_DIR TAG [KEY=VALUE...]: the README command for TASK on one GPU, json folder
# and save dir through their OmegaConf dotlist (as run.sbatch / bench_run.sbatch); extra KEY=VALUE args are
# appended to that dotlist (e.g. VERSION_DICT.options.cfg=7.5 VERSION_DICT.options.cfg_min=7.5).
omni_infer() {
    local task=$1 jf=$2 save=$3 tag=$4; shift 4
    [ -s "$REPO/${CKPT[$task]}" ] || { echo "missing checkpoint ${CKPT[$task]}"; return 1; }
    mkdir -p "$save"
    (cd "$REPO" && profiled "$tag" env CUDA_VISIBLE_DEVICES=0 USE_FLASH_ATTENTION=1 PYTHONPATH=. $PY -u -m torch.distributed.run \
        --nnodes=1 --nproc_per_node=1 --master_addr=localhost --master_port=$((12000 + RANDOM % 2000)) main.py \
        --base=${YAML[$task]} --no_date --train=False --debug --resume=${CKPT[$task]} \
        test_data.params.json_folder="$jf" VERSION_DICT.options.test_save_dir="$save" "$@" </dev/null)
}
