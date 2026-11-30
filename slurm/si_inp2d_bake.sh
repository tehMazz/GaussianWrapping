#!/bin/bash
#SBATCH --job-name=si_inp2d
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --output=logs/%x_%j.out
# INP2D bake-off (GLOSSARY section 10): native 2D inpainters on SI key views, one model load per method.
#   qwencn (InstantX Qwen-Image ControlNet-Inpainting), osor_sdxl, osor_flux; modes photo + keep; then one grid per key.
# Usage (repo root): JOBS=<jobs.json> sbatch -A IscrC_P2R-GS slurm/si_inp2d_bake.sh
#   jobs.json: [{"key_dir", "mode", "prompt"}] (out is set per method: <key_dir>/inp2d/<method>_<mode>)
set -uo pipefail
JOBS=${JOBS:?JOBS required}
METHODS=${METHODS:-"qwencn osor_sdxl osor_flux"}
export HF_HUB_CACHE=/leonardo_work/IscrC_EditGS/hf_cache_si HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=
export HF_HOME=/leonardo_work/IscrC_EditGS/hf_home_si
P=/leonardo_work/IscrC_EditGS/si_envs/si_inp/bin/python
TMPJ=$(dirname "$JOBS")/$(basename "$JOBS" .json)
for M in $METHODS; do
  $P - "$JOBS" "$M" > "${TMPJ}_$M.json" <<'EOF'
import json, os, sys
jobs, m = json.load(open(sys.argv[1])), sys.argv[2]
print(json.dumps([dict(j, out=os.path.join(j["key_dir"], "inp2d", f"{m}_{j['mode']}")) for j in jobs], indent=1))
EOF
  echo "[bake] $M [$(date +%T)]"
  case $M in
    qwencn)    $P gaussian_wrapping/si_inp2d_qwencn.py --jobs "${TMPJ}_$M.json" || echo "[bake] $M had failures" ;;
    osor_sdxl) $P gaussian_wrapping/si_inp2d_osor.py --backbone sdxl --cache_prompts && \
               $P gaussian_wrapping/si_inp2d_osor.py --backbone sdxl --jobs "${TMPJ}_$M.json" || echo "[bake] $M had failures" ;;
    osor_flux) $P gaussian_wrapping/si_inp2d_osor.py --backbone flux --cache_prompts && \
               $P gaussian_wrapping/si_inp2d_osor.py --backbone flux --jobs "${TMPJ}_$M.json" || echo "[bake] $M had failures" ;;
  esac
done
for K in $($P -c "import json,sys;print(' '.join(sorted({j['key_dir'] for j in json.load(open(sys.argv[1]))})))" "$JOBS"); do
  $P gaussian_wrapping/si_inp2d_grid.py --key_dir "$K" --methods "$(echo $METHODS | tr ' ' ',')" --title "INP2D bake-off: $K"
done
echo "si_inp2d_bake OK [$(date +%T)]"
