#!/bin/bash
#SBATCH --job-name=build_raster
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
# Rebuild test builds of the rasterizer in $B (default: beags_full beags_relwin beags_infer, 2026-11-26 vis (P,4) -> (P,5)
# check fix) without breaking jobs that loaded them: each variant is built in a scratch copy, then its .so replaces the
# old one with an atomic mv (a running job keeps the old inode), but only after the vis tests pass on the scratch build.
# Usage (from repo root): sbatch slurm/build_raster_variants.sh        VARIANTS="beags_full" sbatch ...
set -euo pipefail
source slurm/common.sh
B=${B:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/raster_variants}
VARIANTS=${VARIANTS:-beags_full beags_relwin beags_infer}
LOGD=$ROOT/logs/build_raster_${SLURM_JOB_ID:-x}
mkdir -p "$LOGD"
for V in $VARIANTS; do
  echo "=== build $V [$(date +%T)]"
  TMPB="$B/.tmp_$V"
  rm -rf "$TMPB"; mkdir -p "$TMPB"
  rsync -a --exclude build --exclude '*.so' --exclude __pycache__ --exclude '*.egg-info' "$B/$V/" "$TMPB/"
  (cd "$TMPB" && $PY setup.py build_ext --inplace > "$LOGD/$V.log" 2>&1) \
    || { echo "build $V FAILED"; tail -30 "$LOGD/$V.log"; exit 1; }
  # test the scratch build first; install it only when the vis tests pass
  (cd gaussian_wrapping && PYTHONPATH=$TMPB:${PYTEST_LIB:-/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw}:$PYTHONPATH \
     $PY -m pytest -q -p no:cacheprovider tests/test_visibility.py -k "vis" 2>&1 | tail -3) \
    || { echo "tests FAILED for $V, $B/$V left unchanged"; exit 1; }
  for so in "$TMPB"/*/_C*.so; do
    pkg=$(basename "$(dirname "$so")"); name=$(basename "$so")
    cp "$so" "$B/$V/$pkg/.$name.new" && mv -f "$B/$V/$pkg/.$name.new" "$B/$V/$pkg/$name"
    echo "installed $B/$V/$pkg/$name"
  done
  rm -rf "$TMPB"
done
echo "build_raster OK: $VARIANTS"
