#!/bin/bash
#SBATCH --job-name=gw_smoke_gsa
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# Smoke of the v2 pipeline (slurm/gw_smoke_v2.sh) + the GS-Atoms training changes that never ran:
#   B6 opacity decay instead of resets, B7 epoch prune (guarded), B8 2M cap, B9 scene alpha -> 1 (B4 ViewAdam: see GSA_ARGS).
# 1. pytest test_visibility.py on the GPU (the rasterizer's 5th vis channel, read by B4/B7, was never checked)
#    + test_arguments.py (--no-opacity_reset parses).
# 2. slurm/gw_scene.sh on spinnerf_7, 2000 GW its + 300 finetune its, MESH=0. Same as smoke_v2 except GSA_ARGS,
#    so output/smoke_tests/gw_v2/spinnerf_7 is the baseline (train_seconds there times sparse_adam vs ViewAdam).
# Usage (from repo root): sbatch slurm/gw_smoke_gsa.sh        Outputs: output/smoke_tests/gw_gsa/spinnerf_7/...
set -euo pipefail
source slurm/common.sh
PYTEST_LIB=${PYTEST_LIB:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw}
D=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes
O=output/smoke_tests/gw_gsa/spinnerf_7
# B4 (ViewAdam) is left out: 2026-11-26 diag_atoms_arms, 2000 its of spinnerf_7, every ViewAdam arm lost 3-4 dB
# (opacity rises so fast that most rows end occluded and densification stalls at ~30k Gaussians). B7 needs the
# guards: early on large blobs occlude ~all rows, and the bare rule pruned 38,722 of 38,760 at it 500.
GSA_ARGS=${GSA_ARGS-"--no-opacity_reset --opa_decay 0.999 \
  --prune_contrib --contrib_min 0.01 --prune_untouched --epoch_prune_until_iter 15000 \
  --epoch_prune_from_iter 500 --epoch_prune_max_frac 0.1 --budget_cap 2000000 \
  --lambda_alpha 0.01 --alpha_floor 0.05"}
[ "${KEEP:-0}" = 1 ] || rm -rf "$O"
mkdir -p "$O"
# 0. Rebuild diff_gaussian_rasterization_ours_beags (vis check (P,4) -> (P,5), rasterize_points.cu:118) in a copy,
#    test that copy, then swap the .so into the installed package with an atomic mv: jobs that already loaded the old
#    .so keep their inode, so a running job cannot crash on a half-written file.
SRC_R=submodules/diff-gaussian-rasterization_ours_beags
PKG=$SRC_R/diff_gaussian_rasterization_ours_beags
NEWR=/leonardo_work/IscrC_EditGS/tmp_amazzucc/raster_variants/beags_vis5
if [ "${BUILD:-1}" = 1 ]; then
  rm -rf "$NEWR"; mkdir -p "$NEWR"
  rsync -a --exclude build --exclude '*.so' --exclude __pycache__ --exclude '*.egg-info' "$SRC_R/" "$NEWR/"
  (cd "$NEWR" && $PY setup.py build_ext --inplace > "$ROOT/$O/build_beags_vis5.log" 2>&1) \
    || { echo "build FAILED"; tail -40 "$O/build_beags_vis5.log"; exit 1; }
fi
set -x
( cd gaussian_wrapping && export PYTHONPATH=$NEWR:$PYTEST_LIB:$PYTHONPATH && \
    $PY -c "import diff_gaussian_rasterization_ours_beags as m; print('testing', m.__file__)" && $PY -m pytest -q -rs -p no:cacheprovider \
    tests/test_visibility.py tests/test_arguments.py )
if [ "${BUILD:-1}" = 1 ]; then
  SO=$(basename "$NEWR"/diff_gaussian_rasterization_ours_beags/_C*.so)
  [ -f "$NEWR.old_$SO" ] || cp "$PKG/$SO" "$NEWR.old_$SO"        # backup of the replaced (vis 4) build
  cp "$NEWR/diff_gaussian_rasterization_ours_beags/$SO" "$PKG/.$SO.new" && mv -f "$PKG/.$SO.new" "$PKG/$SO"
  $PY -c "import diff_gaussian_rasterization_ours_beags as m; print('installed', m.__file__)"
fi
METHOD=smoke_tests/gw_gsa ITER=2000 FT_ITER=2300 MESH=0 FT_ARGS="--ft_iterations 300 --lambda_alpha_obj 2.5" \
  GW_TRAIN_ARGS="$GW_TRAIN_ARGS $GSA_ARGS" \
  bash slurm/gw_scene.sh spinnerf_7 "$D/scenes/SPIn-NeRF/7" "$D/masks/SPIn-NeRF/training/sam2/7/masks" \
  "$D/masks/SPIn-NeRF/gt_masks/7/masks"
set +x
grep -ah "optimizer\|epoch-prune\|opa_decay\|budget\|lambda_alpha\|Stats:" logs/"${SLURM_JOB_NAME:-gw_smoke_gsa}"_"${SLURM_JOB_ID:-x}".out | cut -c1-300 | head -40 || true
echo "smoke_gsa OK: $O/compare_labels_2000_2300.jpg (baseline output/smoke_tests/gw_v2/spinnerf_7)"
