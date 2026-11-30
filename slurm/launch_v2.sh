#!/usr/bin/env bash
# The 2026-11-25 pipeline (smoke: slurm/gw_smoke_v2.sh) up to BEA-GS included, 2 scenes per dataset, through
# slurm/launch_all_scenes.sh -> slurm/gw_scene.sh. Dry run by default; SUBMIT=1 submits.
#   GW 30k: bilateral grid + --bilagrid_identity_weight 10 (common.sh ROBUST_ARGS) + hollowing
#   BEA-GS: consensus fallback "own", finetune on the frozen training grid (--bilagrid auto) + B10 (--lambda_alpha_obj 2.5)
#   no mesh (MESH=0), no ArtiFixer. Per scene: output/$METHOD/<name>/{train,export,beags,export_beags,
#   renders_labels_30000,renders_labels_33000,compare_labels_30000_33000.jpg}
# Scenes: per dataset one the old batch (output/recon/gw_beags) broke or found hard, and one more.
# Usage (from repo root): bash slurm/launch_v2.sh [name ...]       SUBMIT=1 bash slurm/launch_v2.sh
set -euo pipefail
SCENES=(spinnerf_7 spinnerf_2  mip360_kitchen mip360_bicycle  3dovs_bed 3dovs_office_desk
        lerf_figurines lerf_ramen  llff_fern llff_trex  usid_carton usid_plant)
[ "$#" -gt 0 ] && SCENES=("$@")
export METHOD=${METHOD:-recon/gw_beags_v2}
export FT_ARGS=${FT_ARGS-"--lambda_alpha_obj 2.5"}
export MESH=0
exec bash slurm/launch_all_scenes.sh "${SCENES[@]}"
