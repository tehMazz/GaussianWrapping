#!/bin/bash
#SBATCH --job-name=vse_consol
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
# G3 consolidation analysis tools (analyst reply 33; GLOSSARY.md section 9 "consolidation tools"): read-only
# diagnostics on a FINISHED g3_loop iteration via gaussian_wrapping/vse_consolidate.py — never through
# slurm/vse_s3.sh (another session owns vse_s3's edits; this script writes only <run>/consolidate/).
# The eval's recorded flags (args/k1_eval.json: k_new, g2_run, s2_run, support grid, eval sizes) are adopted
# by the script itself, so only the run dir is needed here.
#   RUN    iteration run dir (default output/editing/fv/mip360_kitchen/g3_loop/it1b)
#   CMDS   comma list of lfs_maps,arc_audit,lfs_split,plume,vtest (default the first four; vtest = reply 36's
#          render-only V0-V4 cleanup test + reply 42's V5r/V5p attribution variants, pass CMDS=vtest - and VS= when
#          the VS run's files are missing, because the pre-launch check below refuses a missing VS even though vtest
#          itself never reads it). V5 roughly doubles vtest's gradient-trick cameras (~205 vs 49) and rebuilds the
#          warp targets once (~1 min was the fit's own build); if the 30 min debug wall is hit, override at submit:
#          sbatch --qos=normal --time=01:00:00 --export=ALL,CMDS=vtest,VS= slurm/vse_consolidate.sh
#   VS     second run dir for the lfs_maps comparison rows (default it1; empty = off)
#   ARC    arc_audit's arc (default K1H-)
#   ORBIT  1 = lfs_maps also renders the orbit-path maps (reply 35 diag 1; default 1)
#   FRAME  plume's orbit frame (default 128)
#   EXTRA  more vse_consolidate.py flags (e.g. "--views 8")
# Usage (repo root):
#   sbatch [--export=ALL,RUN=...,CMDS=lfs_maps,VS=] slurm/vse_consolidate.sh
#   sbatch --export=ALL,CMDS=vtest,VS= slurm/vse_consolidate.sh        # reply 36 vtest on the default RUN (it1b)
set -euo pipefail
source slurm/common.sh
RUN=${RUN:-output/editing/fv/mip360_kitchen/g3_loop/it1b}
CMDS=${CMDS:-lfs_maps,arc_audit,lfs_split,plume}
VS=${VS:-output/editing/fv/mip360_kitchen/g3_loop/it1}
ARC=${ARC:-K1H-}
ORBIT=${ORBIT:-1}
FRAME=${FRAME:-128}
S=output/editing/vace/mip360_kitchen/smoke
mkdir -p logs
# loud refusals before any GPU time: consolidate needs a finished iteration (fitted state + eval record + metrics)
for f in "$RUN/k1_fit/state.pt" "$RUN/args/k1_eval.json" "$RUN/metrics_k1.json"; do
  [ -f "$f" ] || { echo "[vse_consolidate] missing $f: not a finished G3 iteration - refusing"; exit 2; }
done
if [ -n "$VS" ]; then
  for f in "$VS/k1_fit/state.pt" "$VS/args/k1_eval.json"; do
    [ -f "$f" ] || { echo "[vse_consolidate] VS=$VS missing $f - refusing (set VS= to skip the comparison; the"\
      "script also refuses a VS run whose recorded eval flags differ from RUN's)"; exit 2; }
  done
fi
set -x
$PY gaussian_wrapping/vse_consolidate.py "$CMDS" -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \
  --run "$RUN" --hole depth --key_path "$S/path.json" --keyframe "$S/keyframe.png" \
  --arc "$ARC" --orbit "$ORBIT" --frame "$FRAME" ${VS:+--vs "$VS"} ${EXTRA:-}
set +x
echo "vse_consolidate OK [$(date +%T)]"
