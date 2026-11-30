#!/bin/bash
#SBATCH --job-name=si_dg
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --output=logs/%x_%j.out
# SI-DG (DecoupledGaussian-style scene inpainting after removal; GLOSSARY section 10 "SI-DG"; gaussian_wrapping/si_dg.py).
# Geometry of the hole = the GW multi-label mesh closure (slurm/gw_mesh.sh <model> 33000 --remove 1 -> $FINAL/<s>/mesh),
# colour only from inpainted key images (INP2D comp.png). Submit from the repo root:
#   sbatch -A IscrC_P2R-GS --export=ALL,SCENE=mip360_kitchen,FILL_TAG=qwencn_foot slurm/si_dg.sh
#   SCENE     scene id under output/recon/gw_beags_final (required)
#   MODEL     removal-state model (default $FINAL/$SCENE/beags);  MESH_DIR  (default $FINAL/$SCENE/mesh)
#   OUT       DG dir (default output/editing/fv/$SCENE/g5_inpaint/dg)
#   KEYDIRS   comma list of key dirs (default: g5_inpaint/fps/k* when present, else g5_inpaint/final/k*)
#   FILLS     "STEM=comp.png,..." explicit fills; else FILL_TAG builds them from KEYDIRS:
#             FILL_TAG=<method>_<mode> -> <key>/inp2d/<FILL_TAG>/comp.png;  FILL_TAG=qwen -> <key>/compose/comp_qg5a2.png
#             fill mask = mask.png beside comp.png (inp2d) or <key>/g_mask.png (qwen); the fit adds it to the patch mask
#             (no fills: the fit only keeps the scene, nothing is learnt inside the patch)
#   GARGS     model args for every GPU stage (default "--camera_zfar 10000" for spinnerf_*, else empty)
#   STAGES    subset, in order, of: seed patch fit   (seed first: patch z-tests against the residue-free model)
#   SEED_EXTRA PATCH_EXTRA FIT_EXTRA   per-stage flags;  FIT_TAG  fit output subdir (default fit)
#   FIT_RASTER  stock rasterizer build for the fit (as slurm/si_run.sh; empty = installed build)
set -euo pipefail
source slurm/common.sh
SCENE=${SCENE:?SCENE required}
FINAL=output/recon/gw_beags_final
MODEL=${MODEL:-$FINAL/$SCENE/beags}
MESH_DIR=${MESH_DIR:-$FINAL/$SCENE/mesh}
OUT=${OUT:-output/editing/fv/$SCENE/g5_inpaint/dg}
IT=${IT:-33000}
STAGES=${STAGES:-"seed patch fit"}
FIT_TAG=${FIT_TAG:-fit}
FIT_RASTER=${FIT_RASTER-/leonardo_work/IscrC_EditGS/tmp_amazzucc/stock_raster}
case "$SCENE" in spinnerf_*) GARGS=${GARGS-"--camera_zfar 10000"} ;; *) GARGS=${GARGS-} ;; esac
if [ -z "${KEYDIRS:-}" ]; then
  for run in fps final; do
    d=output/editing/fv/$SCENE/g5_inpaint/$run
    ks=$(ls -d "$d"/k[0-9]* 2>/dev/null | tr '\n' ',' | sed 's/,$//') || true
    if [ -n "$ks" ]; then KEYDIRS=$ks; break; fi
  done
fi
KEYDIRS=${KEYDIRS:-}
if [ -z "${FILLS:-}" ] && [ -n "${FILL_TAG:-}" ]; then
  FILLS=""
  for kd in ${KEYDIRS//,/ }; do
    [ -f "$kd/prep.json" ] || { echo "[si_dg] $kd has no prep.json - skipped"; continue; }
    stem=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['key'])" "$kd/prep.json")
    if [ "$FILL_TAG" = qwen ]; then f=$kd/compose/comp_qg5a2.png; else f=$kd/inp2d/$FILL_TAG/comp.png; fi
    if [ -f "$f" ]; then FILLS="${FILLS:+$FILLS,}$stem=$f"; else echo "[si_dg] no fill $f (key $stem) - skipped"; fi
  done
fi
FILLS=${FILLS:-}
[ -f "$MESH_DIR/hole_1_closure.ply" ] && [ -f "$MESH_DIR/tets.npz" ] || {
  echo "[si_dg] $MESH_DIR lacks hole_1_closure.ply / tets.npz: run slurm/gw_mesh.sh $MODEL $IT --remove 1 first"; exit 2; }
mkdir -p logs "$OUT"
echo "[si_dg] SCENE=$SCENE MODEL=$MODEL MESH_DIR=$MESH_DIR OUT=$OUT GARGS='$GARGS'"
echo "[si_dg] KEYDIRS=$KEYDIRS"
echo "[si_dg] FILLS=$FILLS"
SG="gaussian_wrapping/si_dg.py"
P=(-m "$OUT/model" --iteration "$IT" --data_device cpu $GARGS)
t0=$(date +%s)
for st in $STAGES; do
  echo "=== [si_dg] stage $st [$(date +%T), +$(( $(date +%s) - t0 )) s]"
  case "$st" in
  seed)  $PY $SG seed --model "$MODEL" --iteration "$IT" --mesh_dir "$MESH_DIR" --out "$OUT" ${SEED_EXTRA:-} ;;
  patch) $PY $SG patch "${P[@]}" --out "$OUT" --keys "$KEYDIRS" ${PATCH_EXTRA:-} ;;
  fit)   RASTER_PATH="$FIT_RASTER" PYTHONPATH="${FIT_RASTER:+$FIT_RASTER:}$PYTHONPATH" \
           $PY $SG fit "${P[@]}" --out "$OUT" --fills "$FILLS" --tag "$FIT_TAG" ${FIT_EXTRA:-} ;;
  *) echo "[si_dg] unknown stage $st"; exit 2 ;;
  esac
done
echo "si_dg OK [$(date +%T)] total $(( $(date +%s) - t0 )) s -> $OUT"
