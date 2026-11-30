#!/bin/bash
#SBATCH --job-name=gw_complete
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%j.out
# Object completion of label K of a GW + BEA-GS model, mesh-native and/or Gaussian-native (GWBEAGS.md, "Object
# completion"). From the repo root:
#   sbatch slurm/gw_complete.sh NAME MODEL K [TETS]
#   STAGES="prep gs mesh" (default) | any subset, in order; gs = gs_gen gs_merge, mesh = mesh_gen mesh_merge;
#   union (Union arm: ours + TRELLIS, output/completion/complete_union/NAME/kK$UNION_TAG; UNION_GEN, UNION_FILL, UNION_ARGS),
#   gs_free (TRELLIS without pinning), gs_noempty (= gs_noempty_gen gs_noempty_merge: arm 2a-noempty, TRELLIS + 3D
#   pinned without the proven-empty-space rule, yaw by the strict score (NOEMPTY_YAW_SCORE=strict | default) ->
#   $GS/gen/gen_gs_noempty[_<cond>].npz, $GS/{model,renders_labels}_noempty[_<cond>] with --cond <cond> in TRELLIS_ARGS), gs_free_base / mesh_gen_base (same, input = photo x mask: BASE_CONDS), compare (generators alone, output/completion/complete_compare/NAME/kK), eval (hold-out); CITER (default -1 = latest) of MODEL
#   NAME: output name, e.g. fern; MODEL: GW model dir with labels.pt; TETS: tets.npz (multilabel_mesh_extraction.py
#   --save_tets) for the mesh version
#   NAME_SUFFIX: appended to NAME for the outputs (e.g. _wedge90 for a hold-out run)
# Outputs (flat): output/completion/complete/NAME/kK/prep, output/completion/complete_gs/NAME/kK/{gen,model,renders_labels}
#   (+ {model,renders_labels}_noempty),
#   output/completion/complete_mesh/NAME/kK/{gen,mesh}
# Envs: GW (slurm/common.sh); TRELLIS and Pixal3D: venvs in TMP_ROOT/venvs that link the site-packages of the
# working installs in /leonardo_work/IscrC_EditGS/gabri/venvs (see GWBEAGS.md); models read from offline caches.
set -euo pipefail
source slurm/common.sh
NAME=$1 MODEL=$2 K=$3 TETS=${4:-}
STAGES=${STAGES:-prep gs mesh}
CITER=${CITER:--1}           # MODEL iteration (-1 = latest); not ITER, which slurm/common.sh sets
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
GABRI_HF=${GABRI_HF:-/leonardo_work/IscrC_GH-3DGS/gabri/hf_cache}
# TMPDIR / torch.compile caches: never the submitting shell's (a login-node /scratch_local path is not on the nodes)
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$} TORCHINDUCTOR_CACHE_DIR=$TMP_ROOT/torchinductor_cache
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR"
trap 'rm -rf "$TMPDIR"' EXIT
OUT_NAME=$NAME${NAME_SUFFIX:-}
PREP=output/completion/complete/$OUT_NAME/k$K/prep
GS=output/completion/complete_gs/$OUT_NAME/k$K
MESH=output/completion/complete_mesh/$OUT_NAME/k$K
PREP_ARGS=${PREP_ARGS-}       # e.g. "--n_views 8 --pad 1.3"
TRELLIS_ARGS=${TRELLIS_ARGS-} # e.g. "--yaws 0 180"
GS_ARGS=${GS_ARGS-}           # e.g. "--refit_iters 0 --keep_closure"
PIXAL3D_ARGS=${PIXAL3D_ARGS-} # e.g. "--max_views 4 --faces 200000"
MESH_ARGS=${MESH_ARGS-}       # e.g. "--insert 0"
BASE_CONDS=${BASE_CONDS-photo_sil photo_vis}  # *_base stages: photo x rendered mask, photo x visible mask

trellis_py() {  # TRELLIS env (torch 2.4 cu121, spconv, flash_attn), as ReconViaGen's leonardo/env.sh
  env -u LD_LIBRARY_PATH PYTHONPATH= CUDA_HOME=/leonardo/prod/opt/compilers/cuda/12.1/none \
    LD_LIBRARY_PATH=$GCC12/lib64:/leonardo/prod/opt/compilers/cuda/12.1/none/lib64 \
    TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    SPCONV_ALGO=native ATTN_BACKEND=flash_attn SPARSE_BACKEND=spconv \
    "$TMP_ROOT/venvs/trellis/bin/python" "$@"
}
pixal3d_py() {  # Pixal3D env (torch 2.6 cu126): 12.6 lib64 kept off LD_LIBRARY_PATH (its NVML breaks the driver)
  mkdir -p "$TMP_ROOT/triton_cache_pixal3d"
  env -u LD_LIBRARY_PATH PYTHONPATH= CUDA_HOME=/leonardo/prod/opt/compilers/cuda/12.6/none \
    PATH=/leonardo/prod/opt/compilers/cuda/12.6/none/bin:$PATH LD_LIBRARY_PATH=$GCC12/lib64 \
    CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ HF_HOME=$GABRI_HF TORCH_HOME=$GABRI_HF/torch HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 TRITON_CACHE_DIR=$TMP_ROOT/triton_cache_pixal3d ATTN_BACKEND=flash_attn \
    "$TMP_ROOT/venvs/pixal3d/bin/python" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -x
for STAGE in $STAGES; do
  case $STAGE in
    prep)
      $PY gaussian_wrapping/completion_prepare.py -m "$MODEL" --iteration "$CITER" --label "$K" --out "$PREP" $PREP_ARGS ;;
    gs|gs_gen|gs_merge)
      [ "$STAGE" = gs_merge ] || \
      trellis_py gaussian_wrapping/completion/trellis_complete.py --prep "$PREP" --out "$GS/gen" $TRELLIS_ARGS
      [ "$STAGE" = gs_gen ] && continue
      $PY gaussian_wrapping/completion_gs.py -m "$MODEL" --iteration "$CITER" --label "$K" --prep "$PREP" \
          --gen "$GS/gen" --out "$GS/model" $GS_ARGS
      $PY gaussian_wrapping/beags_render_labels.py -m "$GS/model" --n_views 8 --out "$GS/renders_labels" ;;
    mesh|mesh_gen|mesh_merge)
      [ -n "$TETS" ] || [ "$STAGE" = mesh_gen ] || { echo "mesh merge needs TETS (tets.npz)" >&2; exit 1; }
      # Pixal3D mmaps ~24 GB of checkpoints: page them in sequentially first (concurrent 4 KB faults on Lustre can
      # stretch the load to ~1 h; object-extraction slurm/generative_baseline)
      [ "$STAGE" = mesh_merge ] || cat "$GABRI_HF"/hub/models--{TencentARC--Pixal3D,camenduru--dinov3-vitl16-pretrain-lvd1689m}/blobs/* > /dev/null
      [ "$STAGE" = mesh_merge ] || \
      pixal3d_py gaussian_wrapping/completion/pixal3d_complete.py --prep "$PREP" --out "$MESH/gen" $PIXAL3D_ARGS
      [ "$STAGE" = mesh_gen ] && continue
      $PY gaussian_wrapping/completion_mesh.py --prep "$PREP" --gen "$MESH/gen" --tets "$TETS" --label "$K" \
          --out "$MESH/mesh" $MESH_ARGS ;;
    gs_noempty|gs_noempty_gen|gs_noempty_merge)  # arm 2a-noempty: only other objects forced off (free / outside left
      # to TRELLIS), the yaw still picked with the strict score (NOEMPTY_YAW_SCORE), merge keeps every generated
      # Gaussian not near known and not in other (--select notknown). --cond <c> in TRELLIS_ARGS -> files with _<c>
      NC=$(sed -n 's/.*--cond[ =]\([a-z_]*\).*/\1/p' <<<"$TRELLIS_ARGS")
      NSFX=${NC:+_$NC}; [ "$NC" = gw ] && NSFX=
      [ "$STAGE" = gs_noempty_merge ] || \
      trellis_py gaussian_wrapping/completion/trellis_complete.py --prep "$PREP" --out "$GS/gen" --no_empty \
          --yaw_score "${NOEMPTY_YAW_SCORE:-strict}" $TRELLIS_ARGS
      [ "$STAGE" = gs_noempty_gen ] && continue
      $PY gaussian_wrapping/completion_gs.py -m "$MODEL" --iteration "$CITER" --label "$K" --prep "$PREP" \
          --gen "$GS/gen" --gen_file "gen_gs_noempty$NSFX.npz" --select notknown --out "$GS/model_noempty$NSFX" $GS_ARGS
      $PY gaussian_wrapping/beags_render_labels.py -m "$GS/model_noempty$NSFX" --n_views 8 \
          --out "$GS/renders_labels_noempty$NSFX" ;;
    gs_free)  # TRELLIS from the masked views only (no pinning): the generator alone, for `compare`
      trellis_py gaussian_wrapping/completion/trellis_complete.py --prep "$PREP" --out "$GS/gen" --free $TRELLIS_ARGS ;;
    gs_free_base)  # baselines: TRELLIS views-only from the photo cut out by a mask (BASE_CONDS, completion/cond_views.py)
      for C in $BASE_CONDS; do
        trellis_py gaussian_wrapping/completion/trellis_complete.py --prep "$PREP" --out "$GS/gen" --free --cond "$C" $TRELLIS_ARGS
      done ;;
    mesh_gen_base)  # baselines: Pixal3D from the photo cut out by a mask -> $MESH/gen_<cond>
      cat "$GABRI_HF"/hub/models--{TencentARC--Pixal3D,camenduru--dinov3-vitl16-pretrain-lvd1689m}/blobs/* > /dev/null
      for C in $BASE_CONDS; do
        pixal3d_py gaussian_wrapping/completion/pixal3d_complete.py --prep "$PREP" --out "$MESH/gen_$C" --cond "$C" $PIXAL3D_ARGS
      done ;;
    compare)  # VH_GEN=auto adds the TRELLIS + 3D (VoxHammer) column (slurm/gw_complete_vh.sh). GW object | TRELLIS views (each input) | TRELLIS views+3D | Pixal3D views (each input), same orbit, no merge
      $PY gaussian_wrapping/completion_compare.py -m "$MODEL" --iteration "$CITER" --label "$K" --prep "$PREP" \
          --gs_gen "$GS/gen" --mesh_gen "$MESH/gen" --lsrm_gen "output/completion/complete_lsrm/$OUT_NAME/k$K/gen" ${VH_GEN:+--vh_gen "$VH_GEN"} --out "output/completion/complete_compare/$OUT_NAME/k$K" ;;
    union)  # Union (ours + TRELLIS): completion/union.py selects TRELLIS Gaussians (UNION_GEN, default the VoxHammer
      # merge_in; UNION_FILL = a views-only gen_gs_free*.npz, optional) outside ours and a trusted veto, then merge + render
      UNION=output/completion/complete_union/$OUT_NAME/k$K${UNION_TAG:-}
      $PY gaussian_wrapping/completion/union.py --prep "$PREP" \
          --gen "${UNION_GEN:-output/completion/complete_voxhammer/$OUT_NAME/k$K/merge_in/gen_gs.npz}" \
          ${UNION_FILL:+--fill "$UNION_FILL"} --out "$UNION/select" ${UNION_ARGS:-}
      $PY gaussian_wrapping/completion_gs.py -m "$MODEL" --iteration "$CITER" --label "$K" --prep "$PREP" \
          --gen "$UNION/select" --select given --out "$UNION/model" $GS_ARGS
      $PY gaussian_wrapping/beags_render_labels.py -m "$UNION/model" --n_views 8 --out "$UNION/renders_labels" ;;
    eval)  # wedge hold-out (PREP_ARGS="--holdout_width 90 [--holdout_az A]"): completed side vs the held-out views
      $PY gaussian_wrapping/completion_eval.py -m "$MODEL" --iteration "$CITER" --label "$K" --prep "$PREP" \
          --completed "$GS/model" ;;
    *) echo "unknown stage $STAGE" >&2; exit 1 ;;
  esac
done
set +x
echo "complete OK: $STAGES"
