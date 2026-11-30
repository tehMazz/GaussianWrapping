#!/bin/bash
#SBATCH --job-name=g7_merge
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# >>> ORCHESTRATION NOTE (2026-11-27 22:27): two main loops of the same session are running gen7 in parallel. Before
# >>> launching any gen7 agent or job read output/completion/complete_gen7/README_ORCHESTRATION.md (lock + rule).
# gen7 study, common chain after a generator ran: register -> union -> merge -> render, for every run dir of one
# object (output/completion/complete_gen7/NAME/kK/<run>, <run> = rvg_p1, genia_p2, ...). From the repo root:
#   SCENE=3dovs_bench K=3 sbatch slurm/gw_g7_merge.sh
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final RUNS="rvg_p1 genia_p1" sbatch slurm/gw_g7_merge.sh
# NAME: output name (default SCENE; mip360_kitchen -> mip360_kitchen_final, as slurm/launch_compl6.sh).
# RUNS: run names (default: every sub-dir with gen_gs_raw.npz or gen_gs.npz). STAGES (default all four, in order):
#   register  <run>/gen_gs_raw.npz (generator frame) -> gen_gs.npz, register.json, register_preview.jpg
#             (completion/register.py --mode REG_MODE); skipped when the run has no raw file (a generator posed in
#             our frame writes gen_gs.npz directly)
#   union     completion/union.py: generated Gaussians outside ours and the veto -> <run>/select   (UNION_ARGS)
#   merge     completion_gs.py --select given -> <run>/model   (GS_ARGS, default "--filter_cap 0.25 --refit_iters 0
#             --no_colour_match": no refit, no colour map, filter cap; <run>/model/completion.json has "filter_cap")
#   render    beags_render_labels.py, 8 views -> <run>/renders_labels
# A stage whose output exists is skipped unless FORCE=1, an earlier stage of the same run just ran, or its input file
# is newer (a regenerated gen_gs_raw.npz / gen_gs.npz). One run failing does not stop the others; the job exits 1 at
# the end and lists them. 45 min may not cover every run of an object: resubmit, finished stages are skipped. MODEL (default
# output/recon/gw_beags_final/SCENE/beags), CITER (default -1 = latest, 33000), PREP as slurm/gw_complete.sh.
set -euo pipefail
source slurm/common.sh
SCENE=${SCENE:?SCENE} K=${K:?K}
if [ "$SCENE" = mip360_kitchen ]; then NAME=${NAME:-mip360_kitchen_final}; else NAME=${NAME:-$SCENE}; fi
MODEL=${MODEL:-output/recon/gw_beags_final/$SCENE/beags}
CITER=${CITER:--1}           # MODEL iteration (-1 = latest); not ITER, which slurm/common.sh sets
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
OUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
STAGES=${STAGES:-register union merge render}
REG_MODE=${REG_MODE:-free}   # free: a generator can return an object standing that lies on its side in the scene (3dovs_bench)
FORCE=${FORCE:-0}
# merge settings since the merge probe (2026-11-28, GLOSSARY.md "merge probe", "filter cap"): the generated Gaussians go
# in as generated. The refit made the unseen side grainy and grey (it leaks through our not fully opaque front), the
# seam colour map washed it out, and without the filter cap thin Gaussians kept 25-46 % of their opacity.
# GS_ARGS="" gives completion_gs.py's own defaults (refit 500, colour map, no cap) = the merge before the probe.
GS_ARGS=${GS_ARGS---filter_cap 0.25 --refit_iters 0 --no_colour_match}
UNION_ARGS=${UNION_ARGS-}
if [ -z "${RUNS:-}" ]; then
  RUNS=$(for d in "$OUT"/*/; do [ -f "$d/gen_gs_raw.npz" ] || [ -f "$d/gen_gs.npz" ] || continue; basename "$d"; done)
fi
[ -n "$RUNS" ] || { echo "no run with gen_gs_raw.npz / gen_gs.npz in $OUT" >&2; exit 1; }
[ -f "$PREP/object.json" ] || { echo "no prep in $PREP" >&2; exit 1; }
# TMPDIR / torch caches as slurm/gw_complete.sh: never the submitting shell's (a login-node /scratch_local path is
# not on the nodes)
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$} TORCHINDUCTOR_CACHE_DIR=$TMP_ROOT/torchinductor_cache
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" logs
trap 'rm -rf "$TMPDIR"' EXIT

# todo OUTPUT [INPUT]: does the stage have to run? (forced, an earlier stage just ran, no output, or INPUT is newer)
todo() { [ "$FORCE" = 1 ] || [ "$fresh" = 1 ] || [ ! -e "$1" ] || [ "${2:-$1}" -nt "$1" ]; }

run_one() {  # run_one RUN_DIR: the stages in order; the first failure ends this run (explicit returns: set -e is off
  local R=$1 STAGE fresh=0   # inside a function called under ||)
  for STAGE in $STAGES; do
    case $STAGE in
      register)
        [ -f "$R/gen_gs_raw.npz" ] || continue
        todo "$R/gen_gs.npz" "$R/gen_gs_raw.npz" || continue
        $PY gaussian_wrapping/completion/register.py --prep "$PREP" --raw "$R/gen_gs_raw.npz" --out "$R" \
            --mode "$REG_MODE" || return 1 ;;
      union)
        todo "$R/select/gen_gs.npz" "$R/gen_gs.npz" || continue
        $PY gaussian_wrapping/completion/union.py --prep "$PREP" --gen "$R/gen_gs.npz" --out "$R/select" \
            $UNION_ARGS || return 1 ;;
      merge)
        todo "$R/model/completion.json" "$R/select/gen_gs.npz" || continue
        $PY gaussian_wrapping/completion_gs.py -m "$MODEL" --iteration "$CITER" --label "$K" --prep "$PREP" \
            --gen "$R/select" --select given --out "$R/model" $GS_ARGS || return 1 ;;
      render)
        todo "$R/renders_labels/grid_all.jpg" "$R/model/completion.json" || continue
        $PY gaussian_wrapping/beags_render_labels.py -m "$R/model" --n_views 8 --out "$R/renders_labels" || return 1 ;;
      *) echo "unknown stage $STAGE" >&2; return 1 ;;
    esac
    fresh=1
  done
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -x
FAILED=""
for RUN in $RUNS; do
  run_one "$OUT/$RUN" || FAILED="$FAILED $RUN"
done
set +x
[ -z "$FAILED" ] || { echo "[ERROR] failed runs:$FAILED (rerun with RUNS)"; exit 1; }
echo "[INFO] g7 merge OK ($STAGES):" $RUNS
