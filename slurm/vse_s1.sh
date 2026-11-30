#!/bin/bash
#SBATCH --job-name=vse_s1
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
# VSE smoke S1 + S1b (docs/vse/VSE_PLAN.md section 6) on Mip-NeRF 360 kitchen, GW env only (no VACE, no MoGe).
#   S1:  identity edit: full finetune with the geometry prior on the original renders; depth-only xyz check, it/s.
#   S1b: synthetic geometry edit (table top +3 cm, 10 cm cube), targets at K0 + its H+ / U arcs only; one fit per arm
#        (default 5: priors_on_depth, priors_on_depth_noisy, priors_on_depth_lockout, priors_on_depth_noisy_lockout,
#        priors_on_depth_fs2; also selectable: priors_off, priors_on, priors_off_depth, priors_on_depth_strong,
#        priors_on_depth_noseed, priors_on_depth_noisy_fs2; the depth arms add L_d to a simulated differential-MoGe
#        depth at the target frames, and all but *_noseed first seed Gaussians at the K0 depth target points in front
#        of the current surface; *_lockout lock the geometry of the original rows outside S + 2 voxels; *_fs2 make
#        L_fs outside S two-sided on 3 training cameras per geometry step). Job 65311289: setup 33 s, S1b fits
#        70-100 s each (fs2 more: 3x the geometry renders) -> about 12-15 min for s1b + 5 arms.
#        Evaluation: unchanged-outlier metric fixed (1 px shift tolerant, GT kept D0; old one still reported) plus an
#        outlier breakdown per arm in the log and an outlier column in grid_<arm>.jpg.
# Needs the kitchen model (output/recon/gw_beags/mip360_kitchen/train, iteration 30000) and the VACE smoke path
# (output/editing/vace/mip360_kitchen/smoke/path.json, its frame 0 is K0; slurm/vace_smoke.sh).
#   STEPS=s1,s1b (default) | s1 | s1b     which steps (one model load and teacher cache for all)
#   S1_ITERS / S1B_ITERS (default 1500)  planned iterations per fit; fits stop early to keep DEADLINE_MIN
#   DEADLINE_MIN (default 26)            wall clock budget of vse_s1.py inside the 30 min job
#   S1B_ARMS                             arms joined by '+' (sbatch --export splits on commas; default: the 5 above)
#   EXTRA                                more vse_s1.py flags, e.g. "--lambda_d 0.5 --dhat_sigma 0.02 --s1b_s_xyz_mult 1"
#                                        or "--seed_frames key_ends --seed_stride 3"
#   sbatch slurm/vse_s1.sh
#   sbatch --export=ALL,STEPS=s1b,S1B_ITERS=2000 slurm/vse_s1.sh
#   sbatch --export=ALL,STEPS=s1b,S1B_ARMS=priors_on+priors_on_depth slurm/vse_s1.sh
# Output: output/editing/vse/mip360_kitchen/{s1,s1b}/ (metrics.json, grid*.jpg; s1b also comparison.json,
#         depth_targets_{clean,noisy}.jpg; see vse_s1.py).
set -euo pipefail
source slurm/common.sh
M=output/recon/gw_beags/mip360_kitchen/train
O=output/editing/vse/mip360_kitchen
STEPS=${STEPS:-s1,s1b}
[ -f "$M/point_cloud/iteration_30000/point_cloud.ply" ] || { echo "missing $M iteration 30000"; exit 2; }
[ -f output/editing/vace/mip360_kitchen/smoke/path.json ] || { echo "run slurm/vace_smoke.sh first (K0 path)"; exit 2; }
mkdir -p "$O" logs
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "logs/vse_s1_gpu_mem_$SLURM_JOB_ID.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
echo "vse_s1 $STEPS start [$(date +%T)]"
set -x
$PY gaussian_wrapping/vse_s1.py -m "$M" --iteration 30000 --steps "$STEPS" --out "$O" \
    --s1_iters "${S1_ITERS:-1500}" --s1b_iters "${S1B_ITERS:-1500}" --deadline_min "${DEADLINE_MIN:-26}" \
    ${S1B_ARMS:+--s1b_arms "$S1B_ARMS"} ${EXTRA:-}
set +x
PEAK=$(awk -F', ' '$2+0>m {m=$2+0} END {print m+0}' "logs/vse_s1_gpu_mem_$SLURM_JOB_ID.csv")
echo "peak GPU memory (nvidia-smi): $PEAK MiB"
/usr/bin/free -g | head -2
echo "vse_s1 $STEPS OK [$(date +%T)]"
