#!/bin/bash
#SBATCH --job-name=ins_render
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --output=logs/%x_%j.out
# INS renders: CMDS = ';'-separated render_views.py argument strings (each one run as-is), e.g.
#   export CMDS="--place P --out R --variant 'a=x.ply' --aux; --place ..."; sbatch --export=ALL slurm/ins_render.sh
set -euo pipefail
source slurm/common.sh
export TMPDIR=/leonardo_work/IscrC_EditGS/tmp_amazzucc/ins_tmp; mkdir -p $TMPDIR
IFS=';' read -ra ARR <<< "$CMDS"
for c in "${ARR[@]}"; do
  eval "$PY gaussian_wrapping/insertion/render_views.py $c"
done
echo "ins_render OK [$(date +%T)]"
