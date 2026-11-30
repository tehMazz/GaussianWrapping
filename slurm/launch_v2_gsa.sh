#!/usr/bin/env bash
# gw_beags_v2 (slurm/launch_v2.sh) + the GS-Atoms training changes that pass the smoke (slurm/gw_smoke_gsa.sh):
#   B6 opacity decay instead of resets, B7 epoch prune with guards (from it 500, at most 10 % per prune),
#   B8 2M cap, B9 scene alpha -> 1. B4 ViewAdam is left out (-3..4 dB at 2000 its, see GLOSSARY.md).
# Compared against output/recon/gw_beags_v2/<name>. Dry run by default; SUBMIT=1 submits.
# Usage (from repo root): SUBMIT=1 bash slurm/launch_v2_gsa.sh spinnerf_7 mip360_kitchen
#   one flag: METHOD=recon/ablations/gw_beags_v2_noreset GSA_ARGS="--no-opacity_reset" SUBMIT=1 bash slurm/launch_v2_gsa.sh spinnerf_7
set -euo pipefail
[ "$#" -gt 0 ] || { echo "name the scenes"; exit 1; }
export METHOD=${METHOD:-recon/ablations/gw_beags_v2_gsa}   # before common.sh, which defaults METHOD to gw_beags
source slurm/common.sh
# GSA_ARGS: the GS-Atoms flags on top of v2 (default: all that pass the smoke). Ablations set METHOD + GSA_ARGS.
GSA_ARGS=${GSA_ARGS-"--no-opacity_reset --opa_decay 0.999 \
 --prune_contrib --contrib_min 0.01 --prune_untouched --epoch_prune_until_iter 15000 \
 --epoch_prune_from_iter 500 --epoch_prune_max_frac 0.1 --budget_cap 2000000 --lambda_alpha 0.01 --alpha_floor 0.05"}
export GW_TRAIN_ARGS="$GW_TRAIN_ARGS $GSA_ARGS"
export FT_ARGS=${FT_ARGS-"--lambda_alpha_obj 2.5"}
export MESH=0
exec bash slurm/launch_all_scenes.sh "$@"
