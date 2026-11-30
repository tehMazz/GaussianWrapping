#!/bin/bash
#SBATCH --job-name=mono_gate
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
# Triangulation-angle gate of the MoGe prior for every scene in the removal index -> output/recon/mono_prior/gates.json.
#   sbatch slurm/mono_prior_gate.sh
set -euo pipefail
source slurm/common.sh
$PY gaussian_wrapping/mono_prior_gate.py "$@"
