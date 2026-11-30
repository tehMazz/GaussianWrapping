#!/bin/bash
#SBATCH --job-name=ins_prep
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:25:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --output=logs/%x_%j.out
# INS (object insertion, docs/handoff/HANDOFF_INSERTION.md) step 0: check renders of the candidate objects + metric scale of the
# source / target scenes (GW depth vs MoGe-2 on the photos). Out: output/editing/insertion/_assets, _scale.
set -euo pipefail
LDP0=${LD_LIBRARY_PATH:-}
source slurm/common.sh
export TMPDIR=/leonardo_work/IscrC_EditGS/tmp_amazzucc/ins_tmp; mkdir -p $TMPDIR
MPY="env LD_LIBRARY_PATH=$LDP0 PYTHONPATH= HF_HUB_OFFLINE=1 /leonardo_scratch/fast/IscrC_EditGS/envs/artifixer/bin/python"
OUT=output/editing/insertion
SCENES=${SCENES:-"usid_carton mip360_kitchen mip360_bonsai usid_sunflower"}
[ -f $OUT/_assets/stats.json ] || $PY gaussian_wrapping/insertion/objects.py check --out $OUT/_assets --names ${NAMES:-carton bulldozer sunflower cone}
DIRS=""
for s in $SCENES; do
  $PY gaussian_wrapping/insertion/metric_scale.py prep --scene $s --out $OUT/_scale/$s --n 6
  $MPY gaussian_wrapping/vse_moge.py --request $OUT/_scale/$s/moge_request.json
  DIRS="$DIRS $OUT/_scale/$s"
done
$PY gaussian_wrapping/insertion/metric_scale.py ratio --dirs $DIRS --out $OUT/_scale/scale.json
echo "ins_prep OK [$(date +%T)]"
