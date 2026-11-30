#!/bin/bash
#SBATCH --job-name=g7_views
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
# gen7 study, generator inputs without photo pixels: gaussian_wrapping/completion_extra_views.py on every object
# (prep/views/render_<i>.png = the object alone at the prep views, cond "gw_render", rdepth_<i>.npy = its depth;
# prep/views_orbit/ = orbit of the observed Gaussians). It rewrites these files: not while generator jobs read the
# prep dirs. From the repo root:
#   sbatch slurm/gw_g7_views.sh
#   OBJECTS="mip360_bonsai:1:mip360_bonsai" ORBIT=24 sbatch slurm/gw_g7_views.sh
# OBJECTS: "scene:k:name" triples (slurm/launch_compl6.sh's six); model = MODEL_ROOT/<scene>/beags at CITER, prep =
# PREP_ROOT/<name>/k<k>/prep (completion_prepare.py, already on disk). ORBIT: orbit views (0 = none). EXTRA_ARGS:
# more completion_extra_views.py flags. One object failing does not stop the others; the job then exits non-zero.
set -euo pipefail
source slurm/common.sh
OBJECTS=${OBJECTS:-"3dovs_blue_sofa:2:3dovs_blue_sofa 3dovs_covered_desk:4:3dovs_covered_desk 3dovs_bench:3:3dovs_bench
mip360_kitchen:1:mip360_kitchen_final mip360_bonsai:1:mip360_bonsai usid_carton:1:usid_carton"}
MODEL_ROOT=${MODEL_ROOT:-output/recon/gw_beags_final}
PREP_ROOT=${PREP_ROOT:-output/completion/complete}
CITER=${CITER:-33000}        # model iteration; not ITER, which slurm/common.sh sets
ORBIT=${ORBIT:-16}
EXTRA_ARGS=${EXTRA_ARGS-}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
FAILED=""
for o in $OBJECTS; do
  IFS=: read -r s k name <<< "$o"
  echo "===== $name k$k ($(date +%T))"
  ( set -x
    $PY gaussian_wrapping/completion_extra_views.py -m "$MODEL_ROOT/$s/beags" --iteration "$CITER" --label "$k" \
        --prep "$PREP_ROOT/$name/k$k/prep" --orbit "$ORBIT" --data_device cpu $EXTRA_ARGS ) || FAILED="$FAILED $name"
done
[ -z "$FAILED" ] || { echo "[ERROR] failed objects:$FAILED (rerun with OBJECTS)"; exit 1; }
echo "g7_views OK"
