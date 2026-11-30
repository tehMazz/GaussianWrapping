#!/bin/bash
#SBATCH --account=IscrC_EditGS
#SBATCH --partition=boost_usr_prod
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/Omni3DEdit/output/logs/%x_%j.log
# InpaintingPaper benchmark (2026-09): official Omni-3DEdit object removal on the GT test views of one
# 360-USID / SPIn-NeRF scene, following the authors' 360-USID protocol (GitHub issue #2, see
# bench_prepare.py): graphdeco 3DGS on the training views (with the object) rendered at the test
# cameras = source views; the benchmark reference as the edited cond view; the README "Object Removal"
# command (default config, one GPU); the 576^2 centred-crop output pasted back into the frame.
#   sbatch --job-name=O3E_usid_carton --export=ALL,DATASET=360-USID,SCENE=carton adaptation/bench_run.sbatch
# STEPS: subset of prep,src3dgs,json,infer,compose,collect (a+b+c also works; --export splits on commas).
set -euo pipefail
IP=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper
REPO=$IP/Omni3DEdit
G=/leonardo_scratch/fast/IscrC_EditGS/opt/gaussian-splatting_official
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/env.sh >/dev/null 2>&1
# never write to /leonardo_scratch/fast (100% quota): tmp + caches on /leonardo_work or node-local
C=/leonardo_work/IscrC_EditGS/.cache_inpaint
if [ -d /scratch_local ] && [ -w /scratch_local ]; then export TMPDIR=/scratch_local/o3e_${SLURM_JOB_ID:-$$}
else export TMPDIR=$C/tmp/o3e_${SLURM_JOB_ID:-$$}; fi
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export TORCH_HOME=$C/torch XDG_CACHE_HOME=$C/xdg PIP_CACHE_DIR=$C/pip UV_CACHE_DIR=$C/uv \
       TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor MPLCONFIGDIR=$TMPDIR/mpl \
       HF_HOME=$C/huggingface HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
PY=$ENVS/omni3dedit_official/bin/python; GPY=$ENVS/gaussian-splatting/bin/python
# VARIANT=refit (ours, secondary, exported as omni3dedit_refit): edit the training views instead, compose
#   them inside the dilated train masks, graphdeco 3DGS refit, render the test cameras (bench_refit.py).
VARIANT=${VARIANT:-official}
if [ "$VARIANT" = refit ]; then STEPS=${STEPS:-prep,refit_json,refit_infer,refit_compose,refit_3dgs,refit_final,collect}
else STEPS=${STEPS:-prep,src3dgs,json,infer,compose,collect}; fi
STEPS=${STEPS//+/,}
has() { [[ ",$STEPS," == *",$1,"* ]]; }
t() { local s=$SECONDS; "$@" || { echo "STEP FAILED: $*"; exit 1; }; echo "[timing] $*: $((SECONDS - s)) s" | cut -c1-200; }
D=$REPO/data/bench/$DATASET/$SCENE; M=$REPO/output/$DATASET/$SCENE
mkdir -p "$M"
cd "$REPO"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} dataset=$DATASET scene=$SCENE variant=$VARIANT steps=$STEPS start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

has prep    && t $PY adaptation/bench_prepare.py recon --dataset "$DATASET" --scene "$SCENE"
# 3D reconstruction from the full training views (with the object), rendered at the GT test cameras
if has src3dgs; then
    rm -rf "$M/src3dgs"
    t bash -c "cd $G && PYTHONPATH='' $GPY train.py -s '$D/recon_train' -m '$M/src3dgs' --disable_viewer --quiet --test_iterations -1 --port $((6100 + RANDOM % 900))"
    t bash -c "cd $G && PYTHONPATH='' $GPY render.py -m '$M/src3dgs' -s '$D/recon_test' --skip_test --quiet"
fi
has json    && t $PY adaptation/bench_prepare.py json --dataset "$DATASET" --scene "$SCENE" --renders "$M/src3dgs/train/ours_30000/renders"
# README "Object Removal" command on one GPU; json folder and save dir through their OmegaConf dotlist.
if has infer; then
    rm -rf "$M/results"
    t env CUDA_VISIBLE_DEVICES=0 USE_FLASH_ATTENTION=1 PYTHONPATH=. $PY -u -m torch.distributed.run --nnodes=1 \
        --nproc_per_node=1 --master_addr=localhost --master_port=$((12000 + RANDOM % 2000)) main.py \
        --base=configs/train/seva_edit_mmdit_remove.yaml --no_date --train=False --debug \
        --resume=checkpoints/omni3dedit_remove.ckpt \
        test_data.params.json_folder="$D/jsons" VERSION_DICT.options.test_save_dir="$M/results" </dev/null
fi
has compose && t $PY adaptation/bench_compose.py --dataset "$DATASET" --scene "$SCENE"
# --- variant refit ---
R=$M/refit
has refit_json && t $PY adaptation/bench_prepare.py json_refit --dataset "$DATASET" --scene "$SCENE"
if has refit_infer; then
    rm -rf "$R/results"; mkdir -p "$R"
    t env CUDA_VISIBLE_DEVICES=0 USE_FLASH_ATTENTION=1 PYTHONPATH=. $PY -u -m torch.distributed.run --nnodes=1 \
        --nproc_per_node=1 --master_addr=localhost --master_port=$((12000 + RANDOM % 2000)) main.py \
        --base=configs/train/seva_edit_mmdit_remove.yaml --no_date --train=False --debug \
        --resume=checkpoints/omni3dedit_remove.ckpt \
        test_data.params.json_folder="$D/jsons_refit" VERSION_DICT.options.test_save_dir="$R/results" </dev/null
fi
has refit_compose && t $PY adaptation/bench_refit.py compose --dataset "$DATASET" --scene "$SCENE"
if has refit_3dgs; then
    rm -rf "$R/3dgs"
    t bash -c "cd $G && PYTHONPATH='' $GPY train.py -s '$R/colmap' -m '$R/3dgs' --disable_viewer --quiet --test_iterations -1 --port $((6100 + RANDOM % 900))"
    t bash -c "cd $G && PYTHONPATH='' $GPY render.py -m '$R/3dgs' -s '$D/recon_test' --skip_test --quiet"
fi
has refit_final && t $PY adaptation/bench_refit.py final --dataset "$DATASET" --scene "$SCENE"
JOBS=$M/bench_jobs.txt; [ "$VARIANT" = refit ] && JOBS=$R/bench_jobs.txt
echo "${SLURM_JOB_ID:-local} $SECONDS $STEPS $(date -Is)" >> "$JOBS"   # for meta.json (gpu_hours, slurm_jobs)
has collect && bash adaptation/collect.sh "$DATASET" "$SCENE"
echo "OMNI3DEDIT_DONE $(date -Is) elapsed=${SECONDS}s"
