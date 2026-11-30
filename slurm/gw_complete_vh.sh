#!/bin/bash
#SBATCH --job-name=gw_complete_vh
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --output=logs/%x_%j.out
# Object completion "TRELLIS + 3D (VoxHammer)" of label K (VoxHammer/adaptation/README_complete.md). From the repo root:
#   sbatch slurm/gw_complete_vh.sh                                    # kitchen, label 1, all steps (~20-25 min)
#   sbatch --export=ALL,STEPS=splice+compare slurm/gw_complete_vh.sh  # redo the tail ('+' between steps: sbatch
#                                                                     # splits --export at commas)
# Variables (env): SCENE (mip360_kitchen), K (1), MODEL (output/recon/gw_beags_meshocc/$SCENE/beags), CITER (-1 = latest),
#   PREP (output/completion/complete/$SCENE/k$K/prep, completion_prepare.py), OUT (output/completion/complete_voxhammer/$SCENE/k$K),
#   RT (VoxHammer prep dir: $OUT/rt, made by step prep from MODEL; set it to an existing round trip and drop prep to
#   reuse one, it must be of the same model), COND (gw | photo_sil | photo_vis), VIEW (00), SEED (0),
#   MESH / GS1 / GS0 / CAMS (prep inputs; defaults from MODEL's run dir and the mip360 dataset), PREP_ARGS (scene_object
#   prep), SEAM (1: our voxels this close to a known one are not never-observed; mask, splice and merge: set
#   the seam here, not in MASK_ARGS), MASK_ARGS (e.g. "--dilate 1 --cells exact", "--no_table_clip"),
#   RUN_ARGS (e.g. "--mask_from ours --alpha rembg"),
#   GS_ARGS (completion_gs.py), GS_GEN / MESH_GEN (the other completion arms, for compare)
# Steps (STEPS, default gs1+prep+mask+cond+voxhammer+splice+compare+merge):
#   gs1        label-K Gaussians without the closure ones -> $OUT/gs1/                           [CPU, ~1 min]
#   prep       scene_object.py prep from MODEL: $RT/{transform.json, model.glb, render/ (150 views of gs1)}  [~2 min]
#   mask       never-observed voxels -> $OUT/mask/{mask.glb, voxels_delete.ply, mask_info.json, mask_preview.jpg}
#   cond       $OUT/images/: 2d_render = 2d_edit = real prep view VIEW (COND), empty 2d_mask       [CPU, seconds]
#   voxhammer  own render dir ($OUT/render: PNGs symlinked, the rest copied, as kitchen_edit.sbatch), then
#              complete_object.py run -> $OUT/edit/output_gaussians.ply                   [~8 min, ~19 GB GPU, ~88 GB RSS]
#   splice     $OUT/splice/{gen_gs_vh.npz, gen_gs_all.npz, object_vh.ply, splice_info.json, splice_preview.jpg},
#              $OUT/merge_in/gen_gs.npz (decoded minus preserved-voxel and below-table Gaussians)          [CPU]
#   compare    completion_compare.py --vh_gen $OUT (all decoded Gaussians, splice/gen_gs_all.npz) next to the other arms
#              -> $OUT/compare/compare_grid.jpg; completion_figures.py -> $OUT/compare/by_input/   [~3 min]
#   merge      completion_gs.py --gen $OUT/merge_in -> $OUT/model (same filter / colour match / refit as TRELLIS + 3D),
#              beags_render_labels.py -> $OUT/renders_labels                                       [~5 min]
set -euo pipefail
ROOT=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap
cd "$ROOT"
SCENE=${SCENE:-mip360_kitchen}
K=${K:-1}
MODEL=${MODEL:-output/recon/gw_beags_meshocc/$SCENE/beags}
RUN_DIR=$(dirname "$MODEL")
CITER=${CITER:--1}
PREP=${PREP:-output/completion/complete/$SCENE/k$K/prep}
OUT=${OUT:-output/completion/complete_voxhammer/$SCENE/k$K}
RT=${RT:-$OUT/rt}
COND=${COND:-gw}
VIEW=${VIEW:-00}
SEED=${SEED:-0}
SEAM=${SEAM:-1}
MESH=${MESH:-$RUN_DIR/mesh/label_$K.ply}
GS1=${GS1:-$OUT/gs1/label_${K}_noclosure.ply}
GS0=${GS0:-$RUN_DIR/export_beags/label_0.ply}
CAMS=${CAMS:-/leonardo_work/IscrC_EditGS/datasets/mip360/${SCENE#mip360_}/opencv_cameras.json}
PREP_ARGS=${PREP_ARGS-}
MASK_ARGS=${MASK_ARGS-}
RUN_ARGS=${RUN_ARGS-}
GS_ARGS=${GS_ARGS-}
GS_GEN=${GS_GEN:-output/completion/complete_gs/$SCENE/k$K/gen}
MESH_GEN=${MESH_GEN:-output/completion/complete_mesh/$SCENE/k$K/gen}
STEPS=${STEPS:-gs1+prep+mask+cond+voxhammer+splice+compare+merge}
STEPS=${STEPS//,/+}
CO=VoxHammer/adaptation/complete_object.py
mkdir -p "$OUT"

vh_py() {  # VoxHammer env (its own modules and venv), in a subshell; off SLURM its per-process TMPDIR is removed
  ( set +u; source VoxHammer/adaptation/runtime_env.sh; cd "$ROOT"; python "$@"; rc=$?
    [ -n "${SLURM_JOB_ID:-}" ] || rm -rf "$TMPDIR"; exit $rc )
}
gw_py() {  # GW env (slurm/common.sh), in a subshell; TMPDIR / inductor cache as slurm/gw_complete.sh
  ( set +u; module purge >/dev/null 2>&1 || true; unset VIRTUAL_ENV; source slurm/common.sh
    TMP_ROOT=/leonardo_work/IscrC_EditGS/tmp_amazzucc
    export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$} TORCHINDUCTOR_CACHE_DIR=$TMP_ROOT/torchinductor_cache
    mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR"; "$PY" "$@"; rc=$?
    [ -n "${SLURM_JOB_ID:-}" ] || rm -rf "$TMPDIR"; exit $rc )
}
export ROOT
export -f vh_py gw_py
cleanup() {
  kill "${SMI:-0}" 2>/dev/null || true
  rm -rf "/leonardo_work/IscrC_EditGS/.cache_inpaint/tmp/vh_${SLURM_JOB_ID:-$$}" \
         "/leonardo_work/IscrC_EditGS/tmp_amazzucc/tmp_${SLURM_JOB_ID:-$$}"
}
trap cleanup EXIT
has() { [[ "+$STEPS+" == *"+$1+"* ]]; }
run_step() {  # run_step <name> <cmd...>: wall, peak RSS -> $OUT/steps.tsv; stop on failure
  local name=$1; shift
  local t0; t0=$(date +%s)
  echo "== [$name] $*"
  set +e
  /usr/bin/time -v -o "$OUT/time_$name.txt" bash -c '"$@"' _ "$@"   # functions are exported below
  local rc=$?
  set -e
  local rss; rss=$(awk -F': ' '/Maximum resident set size/ {printf "%.1f", $2/1048576}' "$OUT/time_$name.txt")
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "${rss:-nan}" "${SLURM_JOB_ID:-local}" >> "$OUT/steps.tsv"
  echo "== [$name] exit $rc, wall $(( $(date +%s) - t0 )) s, peak RSS ${rss:-?} GiB"
  [ $rc -eq 0 ] || { echo "== [$name] FAILED: later steps skipped"; exit $rc; }
}

echo "== complete_vh SCENE=$SCENE K=$K STEPS=$STEPS OUT=$OUT RT=$RT COND=$COND VIEW=$VIEW job ${SLURM_JOB_ID:-local} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 2000 > "$OUT/gpu_mem.csv" 2>/dev/null &
SMI=$!

has gs1 && run_step gs1 vh_py $CO gs1 --out "$OUT" --prep "$PREP" --label "$K" --gs_label "$RUN_DIR/export_beags/label_$K.ply"
if has prep; then  # never overwrite a round trip made elsewhere
  case "$(realpath -m "$RT")/" in "$(realpath -m "$OUT")/"*) ;; *) echo "prep writes RT=$RT: it must be inside OUT=$OUT"; exit 2 ;; esac
  run_step prep vh_py VoxHammer/adaptation/scene_object.py prep --out "$RT" --mesh "$MESH" --gs1 "$GS1" --gs0 "$GS0" \
      --cams "$CAMS" $PREP_ARGS
fi
has mask && run_step mask vh_py $CO mask --out "$OUT" --prep "$PREP" --rt "$RT" --label "$K" --seam_vox "$SEAM" $MASK_ARGS
has cond && run_step cond vh_py $CO cond --out "$OUT" --prep "$PREP" --view "$VIEW" --cond "$COND"
if has voxhammer; then
  # own render dir (VoxHammer writes features.npz, mesh_delete.ply, voxels_delete.ply there): PNGs symlinked
  for f in transform.json model.glb render/transforms.json render/mesh.ply render/voxels.ply render/000.png render/149.png; do
    [ -e "$RT/$f" ] || { echo "missing $RT/$f: run step prep first"; exit 1; }
  done
  [ "$(realpath "$OUT")" != "$(realpath "$RT")" ] || { echo "OUT must differ from RT"; exit 2; }
  mkdir -p "$OUT/render"
  for f in "$RT"/render/[0-9][0-9][0-9].png; do ln -sfn "$(realpath "$f")" "$OUT/render/$(basename "$f")"; done
  cp -f "$RT/render/transforms.json" "$RT/render/mesh.ply" "$RT/render/voxels.ply" "$OUT/render/"
  NPNG=$(find "$OUT/render" -maxdepth 1 -name '[0-9][0-9][0-9].png' | wc -l)
  [ "$NPNG" -eq 150 ] || { echo "expected 150 render PNGs in $OUT/render, found $NPNG"; exit 1; }
  # complete_object.py run stops (exit 2) unless mask/ was built from this RT: same realpath, transform, voxels.ply
  run_step voxhammer vh_py $CO run --out "$OUT" --rt "$RT" --seed "$SEED" $RUN_ARGS
fi
has splice && run_step splice vh_py $CO splice --out "$OUT" --prep "$PREP" --rt "$RT" --label "$K" \
    --gs_label "$RUN_DIR/export_beags/label_$K.ply" --seam_vox "$SEAM"
if has compare; then  # generators alone, same orbit: GW object | TRELLIS arms | TRELLIS + 3D (VoxHammer) | Pixal3D
  run_step compare gw_py gaussian_wrapping/completion_compare.py -m "$MODEL" --iteration "$CITER" --label "$K" \
      --prep "$PREP" --gs_gen "$GS_GEN" --mesh_gen "$MESH_GEN" --vh_gen "$OUT" --out "$OUT/compare"
  run_step figures gw_py gaussian_wrapping/completion_figures.py --prep "$PREP" --gs_gen "$GS_GEN" \
      --mesh_gen "$MESH_GEN" --compare "$OUT/compare"
fi
if has merge; then  # same merge as the TRELLIS + 3D arm (slurm/gw_complete.sh gs_merge), then the label renders
  MSEAM=$(grep -o '"seam_vox": [0-9]*' "$OUT/mask/mask_info.json" | head -1 | grep -o '[0-9]*$' || true)
  [ "${MSEAM:-$SEAM}" = "$SEAM" ] || { echo "SEAM=$SEAM but the mask used seam_vox $MSEAM: set SEAM, not MASK_ARGS"; exit 2; }
  run_step merge gw_py gaussian_wrapping/completion_gs.py -m "$MODEL" --iteration "$CITER" --label "$K" --prep "$PREP" \
      --gen "$OUT/merge_in" --out "$OUT/model" --seam_vox "$SEAM" $GS_ARGS
  run_step render gw_py gaussian_wrapping/beags_render_labels.py -m "$OUT/model" --n_views 8 --out "$OUT/renders_labels"
fi

echo "== outputs"
for f in mask/mask_info.json mask/mask_check_run.json splice/splice_info.json model/completion.json; do
  [ -f "$OUT/$f" ] && { echo "== $f"; head -c 3000 "$OUT/$f"; echo; }
done
echo "complete_vh OK: $STEPS"
