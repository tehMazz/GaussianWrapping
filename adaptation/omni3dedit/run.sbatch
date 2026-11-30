#!/bin/bash
#SBATCH --account=IscrC_EditGS
#SBATCH --partition=boost_usr_prod
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/Omni3DEdit/output/logs/%x_%j.log
# Official Omni-3DEdit (CVPR'26; SEVA multi-view video diffusion, feed-forward) on one of the ArtiFixer
# removal scenes, then a graphdeco 3DGS refit of its edited views. Ours: prepare_scene.py (layout),
# reference.py (the Qwen-Image-Edit cond view), compose.py + the refit (the repo stops at 2D views).
#   sbatch --job-name=O3E_kitchen --export=ALL,SCENE=kitchen adaptation/run.sbatch
# SCENE: kitchen (lego), garden (table + vase). STEPS (a+b; sbatch --export splits on commas):
#   prep, ref, infer, compose, train, render
# PROTOCOL=single (default): one reference for every chunk, as their loader does with one JSON.
# PROTOCOL=perchunk: the authors' 360-USID protocol, a reference per 10-view window (prepare_scene.py
#   --chunk_refs); outputs in output/mip360/<scene>/perchunk.
set -euo pipefail
REPO=/leonardo_work/IscrC_EditGS/repos/CVPR2027/Omni3DEdit
AF=/leonardo_work/IscrC_EditGS/repos/CVPR2027/ArtiFixer
G=/leonardo_scratch/fast/IscrC_EditGS/opt/gaussian-splatting_official
export TMPDIR=/leonardo_scratch/fast/IscrC_EditGS/tmp/job_${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/torchinductor   # --export=ALL would carry the login node's /scratch_local one
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/env.sh >/dev/null 2>&1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
PY=$ENVS/omni3dedit_official/bin/python; QPY=$ENVS/qwenedit/bin/python; GPY=$ENVS/gaussian-splatting/bin/python
STEPS=${STEPS:-prep,ref,infer,compose,train,render}; STEPS=${STEPS//+/,}
has() { [[ ",$STEPS," == *",$1,"* ]]; }
declare -A REF=([kitchen]=DSCF0687 [garden]=DSC08131)       # most centred view with the whole object in frame
declare -A FS=([kitchen]=kitchen [garden]=garden_vase)
PROTOCOL=${PROTOCOL:-single}
D=data/mip360/$SCENE; M=output/mip360/$SCENE; J=jsons; REFS=(); CHUNK=()
[ "$PROTOCOL" = perchunk ] && { M=$M/perchunk; J=jsons_perchunk; REFS=(--stems "$D/chunk_refs.json"); CHUNK=(--chunk_refs); }
RECON=$AF/output/recon/$SCENE/3dgrut_input/$SCENE
cd "$REPO"
echo "host=$(hostname) scene=$SCENE steps=$STEPS protocol=$PROTOCOL"

has prep && $PY adaptation/prepare_scene.py --scene "$SCENE" --colmap_dir "$RECON" \
    --flashsplat_dir "$AF/output/flashsplat/${FS[$SCENE]}" --mask_dir "$AF/datasets/masks_objid/$SCENE" --reference "${REF[$SCENE]}" "${CHUNK[@]}"
has ref && $QPY adaptation/reference.py --inputs "$D" --scene "$SCENE" "${REFS[@]}"
# README "Object Removal" command on one GPU; json folder and save dir through their OmegaConf dotlist.
has infer && CUDA_VISIBLE_DEVICES=0 USE_FLASH_ATTENTION=1 PYTHONPATH=. $PY -u -m torch.distributed.run --nnodes=1 \
    --nproc_per_node=1 --master_addr=localhost --master_port=$((12000 + RANDOM % 2000)) main.py \
    --base=configs/train/seva_edit_mmdit_remove.yaml --no_date --train=False --debug \
    --resume=checkpoints/omni3dedit_remove.ckpt \
    test_data.params.json_folder="$REPO/$D/$J" VERSION_DICT.options.test_save_dir="$REPO/$M/results" </dev/null
has compose && $GPY adaptation/compose.py --method omni3dedit --inputs "$D" --raw "$(ls -d $M/results/remove/${SCENE}_iter_*)" \
    --colmap_dir "$RECON" --graphdeco "$G" --output_dir "$M"
# graphdeco 3DGS on the composed views, rendered at every original view (-s the full scene).
has train && (cd "$G" && PYTHONPATH="" $GPY train.py -s "$REPO/$M/colmap" -m "$REPO/$M/3dgs" --disable_viewer --quiet --test_iterations -1)
has render && (cd "$G" && PYTHONPATH="" $GPY render.py -m "$REPO/$M/3dgs" -s "$RECON" --skip_test --quiet)
echo OMNI3DEDIT_DONE
