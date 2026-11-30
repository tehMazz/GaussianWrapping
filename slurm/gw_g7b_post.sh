#!/bin/bash
#SBATCH --job-name=g7b_post
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.out
# gen7b (GLOSSARY.md "gen7b"), per object, after slurm/gw_g7_genia_runs.sh made genia_p3id:
#   1. the gen7 merge of genia_p3id (default union, seam 1)
#   2. the seam-0 runs <run>z (genia_p2z, genia_p3z, genia_p3idz, mvsam_p3iz: run dirs whose gen_gs.npz links to <run>)
#      merged with union.py --seam_vox 0 (generated Gaussians may touch our known voxels)
#   3. videos gen7_p2_merged / gen7_p3_merged of the pairs into complete_compare/<name>/k<k>/videos_gen7b
# From the repo root: SCENE=3dovs_blue_sofa K=2 sbatch slurm/gw_g7b_post.sh   (kitchen: SCENE=mip360_kitchen, NAME auto)
set -uo pipefail
SCENE=${SCENE:?SCENE} K=${K:?K}
if [ "$SCENE" = mip360_kitchen ]; then NAME=${NAME:-mip360_kitchen_final}; else NAME=${NAME:-$SCENE}; fi
O=output/completion/complete_gen7/$NAME/k$K
for r in genia_p2 genia_p3 genia_p3id mvsam_p3i; do
  mkdir -p "$O/${r}z"; ln -sfn "../$r/gen_gs.npz" "$O/${r}z/gen_gs.npz"
  echo "gen7b seam-0 copy of $r: gen_gs.npz -> ../$r/gen_gs.npz, merged with union.py --seam_vox 0" > "$O/${r}z/SOURCE.txt"
done
fail=0
if [ -f "$O/genia_p3id/gen_gs.npz" ]; then
  SCENE=$SCENE K=$K NAME=$NAME RUNS="genia_p3id" bash slurm/gw_g7_merge.sh || fail=1
  Z="genia_p2z genia_p3z genia_p3idz mvsam_p3iz"
else
  echo "[WARN] no genia_p3id/gen_gs.npz: skipping it and its seam-0 copy"; fail=1
  Z="genia_p2z genia_p3z mvsam_p3iz"
fi
SCENE=$SCENE K=$K NAME=$NAME RUNS="$Z" STAGES="union merge render" UNION_ARGS="--seam_vox 0" bash slurm/gw_g7_merge.sh || fail=1
VIDEOS="gen7_p2_merged gen7_p3_merged" \
VIDEO_ARGS="--filter_cap 0.25 --out output/completion/complete_compare/$NAME/k$K/videos_gen7b --g7_runs genia_p2 genia_p2z genia_p3 genia_p3z genia_p3d genia_p3id genia_p3idz mvsam_p3i mvsam_p3iz trellis_p3" \
  bash slurm/compl6_videos.sh "$NAME" || fail=1
exit $fail
