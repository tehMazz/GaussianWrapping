#!/bin/bash
#SBATCH --job-name=VH_kitchen_rt
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --output=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/logs/%x_%j.log
# Kitchen bulldozer (BEA-GS label 1) -> VoxHammer/TRELLIS round trip, no edit (ours). One A100, debug QoS.
#
#   cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer
#   sbatch adaptation/kitchen_roundtrip.sbatch                                         # STEPS=prep,roundtrip,metrics,splice
#   sbatch --export=ALL,STEPS=identity adaptation/kitchen_roundtrip.sbatch             # after a run: full VoxHammer, identity edit
#   sbatch --export=ALL,STEPS=prep+roundtrip+metrics+splice+identity adaptation/kitchen_roundtrip.sbatch   # all (~20 min)
# STEPS separators: ',' or '+'; inside --export use '+' (sbatch splits --export at commas).
#
# Steps (adaptation/scene_object.py; outputs flat in $BG/output/voxhammer/kitchen/roundtrip):
#   prep      transform.json, model.glb, render/ (150 RGBA views of our label-1 Gaussians, transforms.json, mesh.ply,
#             voxels.ply), images/ (2d_render / 2d_edit / 2d_mask at upstream's conditioning camera)
#   roundtrip upstream extract_features + TRELLIS-image-large SS enc/dec and SLat enc/dec (no flow, no edit)
#   metrics   metrics.json, roundtrip_grid.jpg (COLMAP test views), canonical_grid.jpg
#   splice    splice/ : original label 1 outside the bucket box + decoded Gaussians inside (pipeline test)
#   identity  run_edit.py (upstream pipeline) with our render dir, a ~3-voxel mask at the top of the object and
#             2d_edit = 2d_render -> identity/; then metrics_identity.json, roundtrip_grid_identity.jpg
# Profiling: gpu_mem.csv (nvidia-smi 1 s, whole job), time_<step>.txt (/usr/bin/time -v), per-step peaks in the log.
set -euo pipefail
source /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/VoxHammer/adaptation/runtime_env.sh
export HF_HUB_OFFLINE=1
STEPS=${STEPS:-prep,roundtrip,metrics,splice}
STEPS=${STEPS//+/,}
OUT=${OUT:-$BG/output/voxhammer/kitchen/roundtrip}
SO="python adaptation/scene_object.py"
# other scenes/objects (defaults: kitchen bulldozer): MESH, GS1, GS0 (label mesh / object GS / background GS, COLMAP frame),
# CAMS (opencv_cameras.json), passed to every scene_object.py call (one shared argparse parser)
SO="$SO${MESH:+ --mesh $MESH}${GS1:+ --gs1 $GS1}${GS0:+ --gs0 $GS0}${CAMS:+ --cams $CAMS}"
cd "$VH"
mkdir -p "$OUT"

echo "== VoxHammer kitchen round trip STEPS=$STEPS job ${SLURM_JOB_ID:-local} on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "python: $(command -v python)  SPARSE_ATTN_BACKEND=$SPARSE_ATTN_BACKEND HF_HUB_OFFLINE=$HF_HUB_OFFLINE OUT=$OUT"

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 1000 > "$OUT/gpu_mem.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT   # TMPDIR: per-job dir from runtime_env.sh

run_step() {   # run_step <name> <cmd...>: /usr/bin/time -v, wall, peak GPU (nvidia-smi) and peak RSS of the step
    local name=$1; shift
    local n0; n0=$(wc -l < "$OUT/gpu_mem.csv")
    local t0; t0=$(date +%s)
    echo "== [$name] $*"
    set +e
    /usr/bin/time -v -o "$OUT/time_$name.txt" "$@"
    local rc=$?
    set -e
    local peak; peak=$(tail -n +"$((n0 + 1))" "$OUT/gpu_mem.csv" | awk -F', ' 'NF>=2 && $2+0>m {m=$2+0} END {print m+0}')
    local rss; rss=$(awk -F': ' '/Maximum resident set size/ {printf "%.1f", $2/1048576}' "$OUT/time_$name.txt")
    echo "== [$name] exit $rc  wall $(( $(date +%s) - t0 )) s  peak GPU ${peak} MiB  peak RSS ${rss} GiB"
    if [ $rc -ne 0 ]; then echo "== [$name] FAILED: later steps skipped"; exit $rc; fi
}
has() { [[ ",$STEPS," == *",$1,"* ]]; }

T0=$(date +%s)
has prep      && run_step prep      $SO prep --out "$OUT" ${PREP_ARGS:-}   # e.g. PREP_ARGS="--up cameras --front_hint x,y,z"
has roundtrip && run_step roundtrip $SO roundtrip --out "$OUT"
has metrics   && run_step metrics   $SO metrics --out "$OUT"
has splice    && run_step splice    $SO splice --out "$OUT" --box "${BOX:-adaptation/boxes/kitchen_bucket.json}" \
                                        --gs "$OUT/decoded_gs_N.ply" --gs_format N
if has identity; then
    rm -rf "$OUT/images_identity" "$OUT/mask_tiny"   # identity: 2d_edit must be a copy of the current 2d_render
    run_step identity_mask $SO mask --out "$OUT" --tiny --mask_out "$OUT/mask_tiny" --image_out "$OUT/images_identity"
    run_step identity python adaptation/run_edit.py --output_dir "$OUT/identity" --render_dir "$OUT/render" \
        --input_model "$OUT/model.glb" --mask_glb "$OUT/mask_tiny/mask.glb" --image_dir "$OUT/images_identity" --seed 0
    # upstream mask voxels (Blender import + pysdf loop) vs our vectorized rule
    python - "$OUT" <<'EOF' || true
import sys, numpy as np
sys.path.insert(0, "adaptation"); import scene_object as so
o = sys.argv[1]
k = lambda p: set(map(tuple, np.floor((p + 0.5) * 64).astype(int)))
up, ours = k(so.read_mesh_ply(o + "/render/voxels_delete.ply")[0]), k(so.read_mesh_ply(o + "/mask_tiny/voxels_delete_preview.ply")[0])
print(f"== voxels_delete: upstream {len(up)}, ours {len(ours)}, identical: {up == ours}")
EOF
    run_step metrics_identity $SO metrics --out "$OUT" --tag identity \
        --decoded "$OUT/identity/output_gaussians.ply" --decoded_format voxhammer \
        --decoded_mesh "$OUT/identity/output.glb" --decoded_mesh_format glb
fi
kill $SMI 2>/dev/null || true; wait $SMI 2>/dev/null || true

echo "== total wall: $(( $(date +%s) - T0 )) s"
PEAK=$(awk -F', ' 'NF>=2 && $2+0>m {m=$2+0} END {print m+0}' "$OUT/gpu_mem.csv")
echo "== peak GPU memory used (nvidia-smi, 1 s, whole job): ${PEAK} MiB"
for f in roundtrip_stats.json metrics.json metrics_identity.json splice/splice_info.json; do
    [ -f "$OUT/$f" ] && { echo "== $f"; head -c 4000 "$OUT/$f"; echo; }
done
echo "== outputs"; ls -la "$OUT" || true
exit 0
