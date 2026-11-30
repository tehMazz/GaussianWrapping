#!/bin/bash
#SBATCH --job-name=ins_run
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
# INS generic runner: sources RUNFILE (a bash step file, copied into the snapshot as slurm/steps/<name>.sh) with the
# GW env ($PY), the qwenedit env ($VPY) and the artifixer env ($MPY) defined. Used for every INS GPU step.
set -euo pipefail
LDP0=${LD_LIBRARY_PATH:-}
source slurm/common.sh
export TMPDIR=/leonardo_work/IscrC_EditGS/tmp_amazzucc/ins_tmp; mkdir -p $TMPDIR
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
MPY="env LD_LIBRARY_PATH=$LDP0 PYTHONPATH= HF_HUB_OFFLINE=1 /leonardo_scratch/fast/IscrC_EditGS/envs/artifixer/bin/python"
O=output/editing/insertion
echo "[ins_run] $RUNFILE"; cat "$RUNFILE"
source "$RUNFILE"
echo "ins_run OK [$(date +%T)]"
