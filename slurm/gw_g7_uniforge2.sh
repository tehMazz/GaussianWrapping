#!/bin/bash
#SBATCH --job-name=g7_uniforge2
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.out
# gen7 study, UniForge3D arms with the two-pass pinned P3 (gaussian_wrapping/completion/uniforge2_complete.py; not
# slurm/gw_g7_uniforge.sh, which runs another agent's uniforge_complete.py): per object the pipeline is loaded once
# and every run of RUNS writes its run dir. From the repo root (sbatch --export splits on commas: pass env assignments):
#   SCENE=3dovs_blue_sofa K=2 CHAIN=1 sbatch -A IscrC_P2R-GS slurm/gw_g7_uniforge2.sh
#   SCENE=mip360_kitchen K=1 NAME=mip360_kitchen_final RUNS="uniforge2_p1 uniforge2_p2 uniforge2_p3 uniforge2_p3x" \
#       CHAIN=1 sbatch -A IscrC_P2R-GS slurm/gw_g7_uniforge2.sh
#   OBJECTS="3dovs_bench:3 mip360_kitchen:1:mip360_kitchen_final" RUNS=uniforge2_p3s CHAIN=1 \
#       sbatch -A IscrC_P2R-GS slurm/gw_g7_uniforge2.sh
# Variables (env):
#   SCENE, K, NAME (output name, default SCENE), or OBJECTS = "scene:k[:name] ..." (several objects in one job, one
#     after the other; the models are loaded again for each, ~3 min)
#   RUNS       default "uniforge2_p1 uniforge2_p2 uniforge2_p3"; extras uniforge2_p3x (pinned, the observed region
#              ours only) and uniforge2_p3s (stage 1 skipped: the structure of rvg_p3 of the same object). The p3 runs
#              need uniforge2_p2 of the same object, from this job or an earlier one. Timing on an A100: ~3 - 8 min
#              per run, + ~1.5 min per run with CHAIN.
#   CHAIN      1 = then the shared chain slurm/gw_g7_merge.sh on the same runs, in this job (register, union, merge,
#              render)
#   PREP       output/completion/complete/$NAME/k$K/prep (p2 / p3 need views/render_<i>.png of
#              completion_extra_views.py); OUT: output/completion/complete_gen7/$NAME/k$K (one object only)
#   UF_ARGS    extra flags: --seed, --n_gaussians, --no-low_vram, --no_reregister, --reg_mode
#   STAGE_SHM  0 = load the checkpoints from Lustre (9 - 13 min) instead of the /dev/shm copy (stage() below)
# Outputs: $OUT/<run>/{inputs/, inputs_grid.jpg, prediction.glb, structure.npz, uniforge.json} and gen_gs_raw.npz
#   (p1, p2: generator frame) | gen_gs.npz + register.json + reregister/ (p3*: world frame); failed.json when a run
#   fails (the job then exits 1 after the other runs).
# Env: the uniforge overlay venv (TMP_ROOT/venvs/uniforge: links the site-packages of the Pixal3D install, torch
#   2.6.0+cu126, + peft 0.17.1); UniForge3D is our clone UNIFORGE_ROOT (unmodified); weights from
#   HF_HOME=TMP_ROOT/hf_cache, offline (xibushu/UniForge3D, microsoft/TRELLIS.2-4B, microsoft/TRELLIS-image-large, the
#   public DINOv3 mirror linked from the colleague's cache); no gated model is read.
set -euo pipefail
if [ -z "${OBJECTS:-}" ]; then
  SCENE=${SCENE:?set SCENE (or OBJECTS)} K=${K:?set K}
  OBJECTS="$SCENE:$K:${NAME:-$SCENE}"
fi
RUNS=${RUNS:-uniforge2_p1 uniforge2_p2 uniforge2_p3}
N_OBJECTS=$(echo $OBJECTS | wc -w)
if [ "$N_OBJECTS" -gt 1 ] && [ -n "${PREP:-}${OUT:-}" ]; then echo "[ERROR] PREP / OUT are for one object"; exit 2; fi
UF_ARGS=${UF_ARGS-}
TMP_ROOT=${TMP_ROOT:-/leonardo_work/IscrC_EditGS/tmp_amazzucc}
UNIFORGE_ROOT=${UNIFORGE_ROOT:-/leonardo_work/IscrC_EditGS/repos/UniForge3D}
HF=$TMP_ROOT/hf_cache
GCC12=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/gcc-12.2.0-lkcazt4letxjj4s7nlhzryoyivevsatz
CUDA126=/leonardo/prod/opt/compilers/cuda/12.6/none
# TMPDIR: never the submitting shell's (a login-node /scratch_local path is not on the nodes)
export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$}
SHM=/dev/shm/g7_uniforge2_${SLURM_JOB_ID:-$$}   # the checkpoints staged in RAM (below)
mkdir -p "$TMPDIR" "$TMP_ROOT/triton_cache_uniforge" logs
trap 'rm -rf "$TMPDIR" "$SHM"' EXIT

UF=$(echo "$HF"/hub/models--xibushu--UniForge3D/snapshots/a084333f2aae0213e85b9a4541752d1221d618db)
DINO=$(echo "$HF"/hub/models--camenduru--dinov3-vitl16-pretrain-lvd1689m/snapshots/3c276edd87d6f6e569ff0c4400e086807d0f3881)
T2=models--microsoft--TRELLIS.2-4B/snapshots/af44b45f2e35a493886929c6d786e563ec68364d/ckpts
T1=models--microsoft--TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96/ckpts
PY_HF=$HF PY_WEIGHTS=$UF PY_DINO=$DINO PY_STAGED=

stage() {  # the ~32 GB of checkpoints copied to /dev/shm: torch.load(mmap) + load_state_dict straight from Lustre took
  # 530 - 800 s per job (page faults one by one, also after a `cat` of the files); a sequential copy takes ~1 min and
  # the load then reads RAM. uniforge2_complete.py deletes the copy once the models are built (UNIFORGE_STAGED).
  local d f
  mkdir -p "$SHM/weights" "$SHM/dino" "$SHM/hf/hub/$T2" "$SHM/hf/hub/$T1" || return 1
  cp -L "$UF/pipeline.json" "$SHM/weights/" || return 1
  for d in "$UF"/uniforge3d/*/; do
    mkdir -p "$SHM/weights/uniforge3d/$(basename "$d")" && cp -L "$d"*.pt "$SHM/weights/uniforge3d/$(basename "$d")/" || return 1
  done
  cp -L "$DINO"/{config.json,model.safetensors,preprocessor_config.json} "$SHM/dino/" || return 1
  cp -L "$HF/hub/$T2"/ss_flow_img_dit_1_3B_64_bf16.safetensors "$SHM/hf/hub/$T2/" || return 1
  for f in shape_dec_next_dc_f16c32_fp16 tex_dec_next_dc_f16c32_fp16; do
    cp -L "$HF/hub/$T2/$f".{json,safetensors} "$SHM/hf/hub/$T2/" || return 1
  done
  for f in ss_enc_conv3d_16l8_fp16 ss_dec_conv3d_16l8_fp16; do
    cp -L "$HF/hub/$T1/$f".{json,safetensors} "$SHM/hf/hub/$T1/" || return 1
  done
}

uniforge_py() {  # Pixal3D env (torch 2.6 cu126): 12.6 lib64 kept off LD_LIBRARY_PATH (its NVML breaks the driver)
  env -u LD_LIBRARY_PATH PYTHONPATH= CUDA_HOME=$CUDA126 PATH=$CUDA126/bin:$PATH LD_LIBRARY_PATH=$GCC12/lib64 \
    CC=$GCC12/bin/gcc CXX=$GCC12/bin/g++ HF_HOME=$PY_HF HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TRITON_CACHE_DIR=$TMP_ROOT/triton_cache_uniforge \
    ATTN_BACKEND=flash_attn UNIFORGE_ROOT="$UNIFORGE_ROOT" UNIFORGE_WEIGHTS="$PY_WEIGHTS" UNIFORGE_DINO="$PY_DINO" \
    UNIFORGE_SS_ENC="$PY_HF/hub/$T1/ss_enc_conv3d_16l8_fp16" UNIFORGE_STAGED="$PY_STAGED" UNIFORGE_SOURCE="$UF" \
    OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$TMP_ROOT/venvs/uniforge/bin/python" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "${STAGE_SHM:-1}" = 1 ] && stage; then
  PY_HF=$SHM/hf PY_WEIGHTS=$SHM/weights PY_DINO=$SHM/dino PY_STAGED=$SHM
  echo "[INFO] checkpoints staged in $SHM: $(du -sh "$SHM" | cut -f1) ($(date +%T))"
else
  rm -rf "$SHM"
  echo "[WARN] checkpoints not staged in /dev/shm: loading from $HF ($(date +%T))"
fi
GEN_FAILED=0
I=0
for O in $OBJECTS; do
  I=$((I + 1))
  IFS=: read -r SCENE K NAME <<< "$O"
  NAME=${NAME:-$SCENE}
  OPREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
  OOUT=${OUT:-output/completion/complete_gen7/$NAME/k$K}
  echo "===== $NAME k$K: $RUNS ($(date +%T))"
  [ -f "$OPREP/object.json" ] || { echo "[ERROR] no prep dir $OPREP (slurm/gw_complete.sh STAGES=prep)"; GEN_FAILED=1; continue; }
  STAGED_NOW=; [ "$I" = "$N_OBJECTS" ] && STAGED_NOW=$PY_STAGED   # the RAM copy is freed once the last object has loaded
  set -x
  # shellcheck disable=SC2086
  PY_STAGED=$STAGED_NOW uniforge_py gaussian_wrapping/completion/uniforge2_complete.py --prep "$OPREP" --out "$OOUT" \
      --runs $RUNS $UF_ARGS || GEN_FAILED=1
  set +x
  if [ "${CHAIN:-0}" = 1 ]; then  # the shared chain on the runs that wrote their Gaussians (GW env, its own modules)
    DONE=$(for r in $RUNS; do [ -f "$OOUT/$r/gen_gs_raw.npz" ] || [ -f "$OOUT/$r/gen_gs.npz" ] || continue; [ -f "$OOUT/$r/failed.json" ] || echo "$r"; done)
    if [ -n "$DONE" ]; then
      ( SCENE="$SCENE" K="$K" NAME="$NAME" PREP="$OPREP" OUT="$OOUT" RUNS="$(echo $DONE)" bash slurm/gw_g7_merge.sh ) || GEN_FAILED=1
    fi
  fi
done
[ "$GEN_FAILED" = 0 ] || { echo "[ERROR] a run or the chain failed (see above)"; exit 1; }
echo "[INFO] g7 uniforge2 OK: $RUNS on $OBJECTS"
