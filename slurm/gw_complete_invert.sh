#!/bin/bash
#SBATCH --job-name=gw_complete_invert
#SBATCH --account=IscrC_P2R-GS
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# Object completion "2b-invert" (inversion completion) of label K (VoxHammer/adaptation/README_complete.md, section
# "Inversion completion"; GLOSSARY.md section 8). Our observed voxels are encoded into TRELLIS, noised to strength t0
# (SDEdit) and denoised with our prep views (multi-image); the merge adds only generated Gaussians. From the repo root:
#   sbatch --export=ALL,SCENE=3dovs_blue_sofa,K=2,T0S=0.7,T0S_sm=0.7 slurm/gw_complete_invert.sh  # smoke: t070, t070_sm
#   sbatch --export=ALL,SCENE=3dovs_blue_sofa,K=2 slurm/gw_complete_invert.sh   # plain 0.5 0.7 0.9 1.0 + _sm 0.5 0.7
#   sbatch --export=ALL,SCENE=usid_carton,K=1,VARIANTS=base,STEPS=splice+merge+render,MERGE_T0S=0.9 slurm/gw_complete_invert.sh
#   (debug QoS for a smoke: add --qos=boost_qos_dbg --time=00:30:00 before the script; '+' between steps and '_'
#   between t0 values: sbatch splits --export at commas)
# Needs: the completion prep (slurm/gw_complete.sh STAGES=prep) and the VoxHammer completion rt of the same model
#   (slurm/gw_complete_vh.sh STEPS=gs1+prep): on disk for the 6 compl6 objects.
# Variables (env): SCENE (usid_carton), K (1), NAME (output name: $SCENE; mip360_kitchen -> mip360_kitchen_final),
#   MODEL (default: the prep's model, $PREP/object.json stats.model; an explicit MODEL must be that model), CITER
#   (-1 = latest), PREP (output/completion/complete/$NAME/k$K/prep),
#   RT (output/completion/complete_voxhammer/$NAME/k$K/rt), OUT (output/completion/complete_invert/$NAME/k$K),
#   T0S ("0.5 0.7 0.9 1.0", or 0.5_0.7), SEEDS ("0"), MERGE_T0S (= T0S: which t0 to merge + render), COND (gw |
#   photo_sil | photo_vis), SEAM (1: splice, run metrics and merge), SELECTS ("unknown notknown": completion_gs.py
#   --select, one model per rule), SRC_ARGS (e.g. "--src known_mesh", "--src_close 1", "--src_rule push"), COND_ARGS (e.g. "--cond_src
#   rt_near"), RUN_ARGS (e.g. "--slat_t0 1.0 --new_init randn", "--strength_map", "--yaw 90", "--ss_noise ode"),
#   SPLICE_ARGS (e.g. "--parent_filter none" | "--parent_filter src_band"), GS_ARGS (completion_gs.py),
#   VARIANTS ("base sm"): runs side by side in one job, one `run` per variant; base = tags t<T> with RUN_ARGS and T0S;
#   any other name V = tags t<T>_V with RUN_ARGS + RUN_ARGS_V and T0S_V (default T0S), merged at MERGE_T0S_V (default
#   T0S_V). Built in: sm = stage-1 strength map (RUN_ARGS_sm "--strength_map", T0S_sm "0.5 0.7"). Example of another
#   variant: VARIANTS=base_v1,RUN_ARGS_v1="--cond_views 1" (a one-view condition)
# Steps (STEPS, default src+cond+run+splice+merge+render):
#   src     VH  CPU  prep known -> TRELLIS 64^3 source voxels, provenance check of RT, $OUT/render (PNGs linked from
#                    RT, our voxels.ply) -> $OUT/src/{voxels_src_N.ply, src_info.json, src_preview.jpg}    [~20 s]
#   cond    VH  CPU  $OUT/cond/{cond_<view>.png, cond.json, cond_sheet.jpg}: 518 px crops of the prep views  [s]
#   run     VH  GPU  per variant: features, encode once, every (t0, seed) -> $OUT/t<T>[_V]/{occ_N.ply, slat_coords.npy,
#                    gen_gs_N.ply, sample_info.json}, $OUT/enc/, $OUT/run_info[_V].json  [~5-8 min for 4 t0, <= ~18 GiB]
#   splice  VH  CPU  $OUT/t<T>/{gen_gs_all.npz, merge_in/gen_gs.npz, object_inv.ply, splice_info.json,
#                    splice_preview.jpg}, $OUT/sweep.json, $OUT/sweep_preview.jpg                            [~10 s / t0]
#   merge   GW  GPU  completion_gs.py --gen $OUT/t<T>/merge_in --select <rule> -> $OUT/t<T>/model_<rule>  [~1 min each]
#   render  GW  GPU  beags_render_labels.py -> $OUT/t<T>/renders_<rule>                                  [~30 s each]
#   A (tag, rule) with nothing to add (empty occupancy, or take_<rule> 0 in splice_info.json) is skipped; a failed
#   merge / render does not stop the other ones (rc in steps.tsv), the job exits 1 at the end.
# Tags: t<T> = t0 x 100 with 3 digits (t050 t070 t090 t100); seeds other than 0 add _s<seed> (t070_s1); a variant V
#   adds _V (t070_sm).
set -euo pipefail
ROOT=/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap
cd "$ROOT"
SCENE=${SCENE:-usid_carton}
K=${K:-1}
if [ "$SCENE" = mip360_kitchen ]; then NAME=${NAME:-mip360_kitchen_final}; else NAME=${NAME:-$SCENE}; fi
CITER=${CITER:--1}
PREP=${PREP:-output/completion/complete/$NAME/k$K/prep}
RT=${RT:-output/completion/complete_voxhammer/$NAME/k$K/rt}
OUT=${OUT:-output/completion/complete_invert/$NAME/k$K}
T0S=${T0S:-0.5 0.7 0.9 1.0}
T0S=${T0S//_/ }
SEEDS=${SEEDS:-0}
SEEDS=${SEEDS//_/ }
MERGE_T0S=${MERGE_T0S:-$T0S}
MERGE_T0S=${MERGE_T0S//_/ }
COND=${COND:-gw}
SEAM=${SEAM:-1}
SELECTS=${SELECTS:-unknown notknown}
SELECTS=${SELECTS//_/ }
SRC_ARGS=${SRC_ARGS-}
COND_ARGS=${COND_ARGS-}
RUN_ARGS=${RUN_ARGS-}
SPLICE_ARGS=${SPLICE_ARGS-}
GS_ARGS=${GS_ARGS-}
STEPS=${STEPS:-src+cond+run+splice+merge+render}
STEPS=${STEPS//,/+}
VARIANTS=${VARIANTS:-base sm}
VARIANTS=${VARIANTS//_/ }
RUN_ARGS_sm=${RUN_ARGS_sm---strength_map}
T0S_sm=${T0S_sm:-0.5 0.7}
IC=VoxHammer/adaptation/invert_complete.py
mkdir -p "$OUT" logs
for f in "$PREP/object.json" "$PREP/grids.npz" "$PREP/seen.pt" "$RT/transform.json" "$RT/render/voxels.ply"; do
  [ -e "$f" ] || { echo "missing $f (completion prep: slurm/gw_complete.sh STAGES=prep; rt: slurm/gw_complete_vh.sh STEPS=gs1+prep)"; exit 1; }
done
# the merge must use the model the prep (and the splice's label PLY) came from
PREP_MODEL=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["stats"]["model"])' "$PREP/object.json")
MODEL=${MODEL:-$PREP_MODEL}
[ "$(realpath -m "$MODEL")" = "$(realpath -m "$PREP_MODEL")" ] || {
  echo "MODEL=$MODEL but the prep was made from $PREP_MODEL"; exit 2; }
for V in $VARIANTS; do
  [[ "$V" =~ ^[A-Za-z0-9]+$ ]] || { echo "variant '$V': letters and digits only"; exit 2; }
done
vsfx() { [ "$1" = base ] || printf '_%s' "$1"; }                     # variant -> tag suffix
vvar() { local n="$1_$2"; printf '%s' "${!n-}"; }                    # vvar RUN_ARGS sm -> $RUN_ARGS_sm
vt0s() { [ "$1" = base ] && { echo "$T0S"; return; }; local t; t=$(vvar T0S "$1"); t=${t:-$T0S}; echo "${t//_/ }"; }
vmerge() {
  if [ "$1" = base ]; then echo "$MERGE_T0S"; return; fi
  local t; t=$(vvar MERGE_T0S "$1"); t=${t:-$(vt0s "$1")}; echo "${t//_/ }"
}

vh_py() {  # VoxHammer env (its own modules and venv), in a subshell; off SLURM its per-process TMPDIR is removed
  ( set +u; source VoxHammer/adaptation/runtime_env.sh; cd "$ROOT"; python "$@"; rc=$?
    [ -n "${SLURM_JOB_ID:-}" ] || rm -rf "$TMPDIR"; exit $rc )
}
gw_py() {  # GW env (slurm/common.sh), in a subshell; TMPDIR / inductor cache as slurm/gw_complete.sh
  ( set +u; module purge >/dev/null 2>&1 || true; unset VIRTUAL_ENV; source slurm/common.sh
    TMP_ROOT=/leonardo_work/IscrC_EditGS/tmp_amazzucc
    export TMPDIR=$TMP_ROOT/tmp_${SLURM_JOB_ID:-$$} TORCHINDUCTOR_CACHE_DIR=$TMP_ROOT/torchinductor_cache
    mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR"; "$PY" "$@"; rc=$?
    [ -n "${SLURM_JOB_ID:-}" ] || rm -rf "$TMPDIR"; exit $rc )
}
export ROOT
export -f vh_py gw_py
cleanup() {
  kill "${SMI:-0}" 2>/dev/null || true
  rm -rf "/leonardo_work/IscrC_EditGS/.cache_inpaint/tmp/vh_${SLURM_JOB_ID:-$$}" \
         "/leonardo_work/IscrC_EditGS/tmp_amazzucc/tmp_${SLURM_JOB_ID:-$$}"
}
trap cleanup EXIT
has() { [[ "+$STEPS+" == *"+$1+"* ]]; }
FAILED=0
run_step() {  # run_step [--soft] <name> <cmd...>: wall, peak RSS -> $OUT/steps.tsv; stop on failure (--soft: count it)
  local soft=0; [ "$1" = --soft ] && { soft=1; shift; }
  local name=$1; shift
  local t0; t0=$(date +%s)
  echo "== [$name] $*"
  set +e
  /usr/bin/time -v -o "$OUT/time_$name.txt" bash -c '"$@"' _ "$@"   # functions are exported above
  local rc=$?
  set -e
  local rss; rss=$(awk -F': ' '/Maximum resident set size/ {printf "%.1f", $2/1048576}' "$OUT/time_$name.txt")
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "${rss:-nan}" "${SLURM_JOB_ID:-local}" >> "$OUT/steps.tsv"
  echo "== [$name] exit $rc, wall $(( $(date +%s) - t0 )) s, peak RSS ${rss:-?} GiB"
  if [ $rc -ne 0 ]; then
    [ $soft -eq 1 ] && { echo "== [$name] FAILED (rc $rc): going on, the job exits 1 at the end"; FAILED=$((FAILED + 1)); return 0; }
    echo "== [$name] FAILED: later steps skipped"; exit $rc
  fi
}
tag_of() {  # tag_of <t0> <seed> [<suffix>] -> t070 | t070_s1 | t070_sm (= invert_core.tag)
  awk -v t="$1" -v s="$2" -v v="${3-}" 'BEGIN { printf "t%03d", int(t * 100 + 0.5); if (s != 0) printf "_s%d", s; printf "%s", v }'
}
jget() {  # jget <json> <key>: top-level value ('' if the file or key is missing)
  python3 -c 'import json, sys
try:
    v = json.load(open(sys.argv[1])).get(sys.argv[2], "")
except (OSError, ValueError):
    v = ""
print(v)' "$1" "$2"
}

echo "== complete_invert SCENE=$SCENE K=$K NAME=$NAME STEPS=$STEPS VARIANTS='$VARIANTS' T0S='$T0S' SEEDS='$SEEDS' MODEL=$MODEL OUT=$OUT RT=$RT job ${SLURM_JOB_ID:-local} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 2000 > "$OUT/gpu_mem.csv" 2>/dev/null &
SMI=$!

COMMON=(--out "$OUT" --prep "$PREP" --rt "$RT")
has src && run_step src vh_py $IC src "${COMMON[@]}" $SRC_ARGS
has cond && run_step cond vh_py $IC cond "${COMMON[@]}" --cond "$COND" $COND_ARGS
# shellcheck disable=SC2086
if has run; then
  for V in $VARIANTS; do
    SFX=$(vsfx "$V")
    run_step "run${SFX}" vh_py $IC run "${COMMON[@]}" --t0 $(vt0s "$V") --seeds $SEEDS --seam_vox "$SEAM" \
        ${SFX:+--variant "$V"} $RUN_ARGS $( [ "$V" = base ] || vvar RUN_ARGS "$V" )
  done
fi
TAGS=()  # every tag of this job: variants x seeds x t0
for V in $VARIANTS; do
  for S in $SEEDS; do for T in $(vt0s "$V"); do TAGS+=("$(tag_of "$T" "$S" "$(vsfx "$V")")"); done; done
done
has splice && run_step splice vh_py $IC splice "${COMMON[@]}" --label "$K" --seam_vox "$SEAM" --tags "${TAGS[@]}" $SPLICE_ARGS
if has merge || has render; then
  for V in $VARIANTS; do
    for S in $SEEDS; do
      for T in $(vmerge "$V"); do
        TG=$(tag_of "$T" "$S" "$(vsfx "$V")")
        ERR=$(jget "$OUT/$TG/sample_info.json" error)
        if [ -n "$ERR" ]; then echo "== skip $TG: $ERR"; continue; fi
        for SEL in $SELECTS; do
          if has merge; then
            if [ ! -f "$OUT/$TG/merge_in/gen_gs.npz" ]; then
              echo "== [merge_${TG}_$SEL] missing $OUT/$TG/merge_in/gen_gs.npz: run splice"; FAILED=$((FAILED + 1)); continue
            fi
            TAKE=$(jget "$OUT/$TG/splice_info.json" "take_$SEL")
            if [ "$TAKE" = 0 ]; then echo "== skip $TG $SEL: 0 Gaussians to add (splice_info take_$SEL)"; continue; fi
            SSEAM=$(grep -o '"seam_vox": [0-9]*' "$OUT/$TG/splice_info.json" | head -1 | grep -o '[0-9]*$' || true)
            [ "${SSEAM:-$SEAM}" = "$SEAM" ] || { echo "SEAM=$SEAM but $TG was spliced with seam_vox $SSEAM"; exit 2; }
            run_step --soft "merge_${TG}_$SEL" gw_py gaussian_wrapping/completion_gs.py -m "$MODEL" --iteration "$CITER" \
                --label "$K" --prep "$PREP" --gen "$OUT/$TG/merge_in" --select "$SEL" --seam_vox "$SEAM" \
                --out "$OUT/$TG/model_$SEL" $GS_ARGS
          fi
          if has render; then
            [ -d "$OUT/$TG/model_$SEL" ] || { echo "== skip render $TG $SEL: no model_$SEL"; continue; }
            run_step --soft "render_${TG}_$SEL" gw_py gaussian_wrapping/beags_render_labels.py \
                -m "$OUT/$TG/model_$SEL" --n_views 8 --out "$OUT/$TG/renders_$SEL"
          fi
        done
      done
    done
  done
fi

echo "== outputs"
for f in src/src_info.json enc/enc_info.json $(cd "$OUT" && ls run_info*.json 2>/dev/null); do
  [ -f "$OUT/$f" ] && { echo "== $f"; head -c 2500 "$OUT/$f"; echo; }
done
for d in "$OUT"/t[0-9][0-9][0-9]*; do
  [ -d "$d" ] || continue
  for f in sample_info.json splice_info.json model_unknown/completion.json model_notknown/completion.json; do
    [ -f "$d/$f" ] && { echo "== $(basename "$d")/$f"; head -c 1500 "$d/$f"; echo; }
  done
done
[ "$FAILED" -eq 0 ] || { echo "complete_invert: $FAILED merge / render step(s) failed (steps.tsv)"; exit 1; }
echo "complete_invert OK: $STEPS"
