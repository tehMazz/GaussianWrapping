#!/bin/bash
#SBATCH --job-name=qwen_probe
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
# Lever-1 Qwen reference-binding probe (reply 26; GLOSSARY.md section 9 "Q-probe"): runs the q*_request.json files
# written by vse_qwen_probe.py request through vace_edit.py qwen DIRECTLY — never through slurm/vse_s3.sh qwen_step,
# whose args/qwen_qwen_k1.txt flag record would see a changed prompt and invalidate the finished it1 k1 chain.
# One pipeline load serves all arms; prompt / true_cfg / seed come from each request json (the reply-26 edit).
# Usage (repo root):
#   python gaussian_wrapping/vse_qwen_probe.py request --run <it-run> [--variants Q1,Q2,Q3]
#   sbatch [--export=ALL,RUN=<it-run>,OUT=<probe dir>] slurm/qwen_probe.sh
#   python gaussian_wrapping/vse_qwen_probe.py grid --run <it-run>
set -euo pipefail
source slurm/common.sh
RUN=${RUN:-output/editing/fv/mip360_kitchen/g3_loop/it1}
OUT=${OUT:-$RUN/qwen_probe}
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
REQS=("$OUT"/q*_request.json)
[ -e "${REQS[0]}" ] || { echo "[qwen_probe] no q*_request.json in $OUT: run vse_qwen_probe.py request first"; exit 1; }
# every probe request must carry its own prompt: the CLI --prompt below is a NEVER-USED fallback, and running an arm
# on the placeholder would silently measure nothing (loud refusal over silent fallback). And an arm whose done file
# already exists must have been run under THIS request: cmd_qwen skips it as finished, so a stale stats.json
# (prompt/seed/true_cfg of an older probe) would silently stand in for the new treatment — refuse loudly instead
# (identity guard 2026-11-28, mirror of vse_s3's k1_repaint guard; vse_qwen_probe.py request deletes stale outputs).
$VPY -c "
import json, os, sys
for p in sys.argv[1:]:
    req = json.load(open(p))
    if not req.get('prompt'):
        sys.exit(f'[qwen_probe] {p}: request carries no prompt; it would run on the placeholder CLI prompt - refusing')
    done = req.get('done', '')
    if done and os.path.exists(done):
        st = json.load(open(done))
        want = {'prompt': req['prompt'], 'seed': req.get('seed')}
        if 'true_cfg' in req:
            want['true_cfg_scale'] = req['true_cfg']
        bad = {k: (st.get(k), w) for k, w in want.items() if w is not None and st.get(k) != w}
        if bad:
            sys.exit(f'[qwen_probe] {p}: {done} exists but was generated under ANOTHER request ((ran, asked) = {bad});'
                     f' cmd_qwen would skip the arm and the stale edit would pass for the new treatment - re-run'
                     f' vse_qwen_probe.py request (it deletes stale outputs) - refusing')
" "${REQS[@]}"
set -x
$VPY gaussian_wrapping/vace_edit.py qwen --request "${REQS[@]}" \
    --prompt "unused fallback: every qwen_probe request carries its own prompt (reply 26)" ${QWEN_EXTRA:-}
set +x
echo "qwen_probe OK [$(date +%T)]"
