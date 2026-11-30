#!/bin/bash
#SBATCH --job-name=vse_v2_probe
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/logs/%x_%j.out
# VSE v2 job 1 (docs/vse/vse_v2_plan.md section 6): VACE-only hook arms on the stored U window, ONE VACE-1.3B load
# (gaussian_wrapping/vace_probe.py probe). Inputs come from `vse_v2_probe.py build` (CPU, before the job):
#   <PROBE>/requests/<arm>.json, <PROBE>/inputs/V4/, <PROBE>/arm_cfg.json (per-arm seed / hook overrides).
#   PROBE    probe dir (default output/editing/vse/mip360_kitchen/s3_orig/_v2_probe/U)
#   ARMS     ':'-separated arms in run order (--export splits on ','), default base0:base1:ceiling:V1:V1dn:V2:V4:V5
#            (base0 = hook wired with zero cells, must reproduce the stored frames; base1 = seed 1; ceiling = VAE
#            round trip; V1 = x0-pin; V1dn = DATENeRF release at sigma 0.775; V2 = group masks; V4 = H+ context
#            window; V5 = layout start at sigma 0.923)
#   LIMIT_S  no arm starts once elapsed + 190 s > LIMIT_S (default 1500): the job ends cleanly inside 30 min; an arm
#            whose <PROBE>/<arm>/stats.json exists is skipped, so resubmitting the same command continues
#   VACE_EXTRA  more vace_probe.py flags for every arm (the arm cfg overrides them)
#   ALLOW_LIVE=1      run from the live repo anyway (refused by default: another session edits vace_edit.py there)
#   CODE_CHANGE_OK=1  run although the code differs from the probe's earlier job (<PROBE>/code_md5.txt)
# Load ~150 s + ~175-190 s per VACE arm + ~30 s ceiling: all 8 arms need two jobs (resubmit after the first).
# Run from the frozen snapshot (plan section 6 step 3: rsync gaussian_wrapping/ and slurm/, symlink output/ and logs/),
# and resubmit the second job from the same snapshot:
#   cd /leonardo_work/IscrC_EditGS/tmp_amazzucc/snap_v2
#   sbatch -A IscrC_P2R-GS --export=ALL,PROBE=output/editing/vse/mip360_kitchen/s3_orig/_v2_probe/U,ARMS=base0:base1:ceiling:V1:V1dn:V2:V4:V5 slurm/vse_v2_probe.sh
# Scoring runs afterwards on the login node (CPU, GW env, ~3 min):
#   $PY gaussian_wrapping/vse_v2_probe.py score --probe $PROBE
set -euo pipefail
source slurm/common.sh
PROBE=${PROBE:-output/editing/vse/mip360_kitchen/s3_orig/_v2_probe/U}
ARMS=${ARMS:-base0:base1:ceiling:V1:V1dn:V2:V4:V5}
LIMIT_S=${LIMIT_S:-1500}
WDIR=/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
# the stored U baseline's prompt (slurm/vse_s3.sh VID_PROMPT; s3/x1/render/vace/U/stats.json), hole depth, 30 steps,
# CFG 5, shift 3, seed 0, keyframe as reference: vace_probe's defaults = vace_edit.py pixels' defaults
VID_PROMPT="A kitchen in winter, everything covered in fresh white snow and frost: a wooden table with a LEGO bulldozer \
on a tablecloth, snow on the chairs and the floor, soft cold daylight. The camera slowly orbits around the table."
for f in arm_cfg.json build_info.json requests/base0.json; do
  [ -f "$PROBE/$f" ] || { echo "missing $PROBE/$f: run vse_v2_probe.py build first"; exit 2; }
done
# Frozen code only: vace_probe.py imports vace_edit.py at start-up, and another session edits it (and vse_masks.py) in
# the live repo; a half-edited file, or different code in the two jobs of one probe, would break the arm comparison.
LIVE=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap
if [ "$(pwd -P)" = "$(cd "$LIVE" && pwd -P)" ] && [ "${ALLOW_LIVE:-0}" != 1 ]; then
  echo "refusing to run from the live repo $LIVE: submit from the snapshot (cd .../snap_v2), or ALLOW_LIVE=1"; exit 2
fi
CODE="gaussian_wrapping/vace_probe.py gaussian_wrapping/vace_edit.py gaussian_wrapping/beags/vace_hooks.py
      gaussian_wrapping/beags/vse_masks.py"
MD5=$(md5sum $CODE)
if [ -f "$PROBE/code_md5.txt" ]; then
  if [ "$MD5" != "$(cat "$PROBE/code_md5.txt")" ] && [ "${CODE_CHANGE_OK:-0}" != 1 ]; then
    echo "code differs from the probe's earlier job ($PROBE/code_md5.txt), arms would not be comparable:"
    diff <(echo "$MD5") "$PROBE/code_md5.txt" || true
    echo "submit from the same snapshot, or CODE_CHANGE_OK=1"; exit 2
  fi
else
  echo "$MD5" > "$PROBE/code_md5.txt"
fi
echo "code ($(pwd -P)):"; echo "$MD5"
JOB=${SLURM_JOB_ID:-0}
mkdir -p logs
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "$PROBE/gpu_mem_${JOB}.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
echo "== vse_v2_probe arms $ARMS, limit $LIMIT_S s [$(date +%T)]"
T=$(date +%s)
set -x
$VPY gaussian_wrapping/vace_probe.py probe --request "$PROBE/requests/base0.json" --model "$WDIR" \
  --prompt "$VID_PROMPT" --hole depth --arms "$ARMS" --arm_cfg "$PROBE/arm_cfg.json" --out_root "$PROBE" \
  --limit_s "$LIMIT_S" ${VACE_EXTRA:-}
set +x
echo "vace_probe $(( $(date +%s) - T )) s" | tee -a "$PROBE/timing.txt"
PEAK=$(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "$PROBE/gpu_mem_${JOB}.csv")
echo "peak GPU memory (nvidia-smi): $PEAK MiB"
for a in ${ARMS//:/ }; do
  [ -f "$PROBE/$a/stats.json" ] && echo "  done: $a" || echo "  NOT done: $a (resubmit the same command)"
done
echo "vse_v2_probe OK [$(date +%T)]"
