#!/bin/bash
#SBATCH --job-name=si_run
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
# Scene inpainting after removal (SI, docs/handoff/HANDOFF_SCENE_INPAINT.md; GLOSSARY section 10), any scene, one job.
# Layout: WDIR = output/editing/fv/<scene>/g5_inpaint/<run>: clean -> WDIR/{model,masks,unseen2d,grid_clean.jpg};
# probe (one key) -> WDIR/<PROBE> (vse_g5_probe layout); fit -> WDIR/<FIT_TAG>.
#   MODEL     original removal-state model dir (output/recon/gw_beags_final/<scene>/beags)
#   MASKS     scene sam2 masks dir (index.json "masks");  MASK_CH  object channel (default = label 1)
#   WDIR      work dir (required);  PROBE  probe subdir (default k1);  KEY  key image substring (default auto)
#   GARGS     global model args for every GW stage (e.g. "--camera_zfar 10000" for SPIn-NeRF)
#   CLEAN_EXTRA PREP_EXTRA SMOKE_EXTRA FIT_EXTRA EVAL_EXTRA   per-stage extra flags
#   SI_QWEN_PROMPT  the per-scene single-image removal instruction (required for request);  SI_RESIDUE none|lower
#   VPROMPT   the VACE continuation prompt (required for vace)
#   FIT_PROBES comma list of probe subdirs (default PROBE);  FIT_TAG (default fit_<SEEDS>);  SEEDS plane|moge|none
#   STAGES    subset, in order, of: clean prep request qwen compose [smoke_prep | moge0 arcprep] vace moge fit eval
#   ARC_DEPTH arcprep fill depth: mogep (arm B2, default) | plane
#   VACE_FLAGS  vace sampler flags (default: the frozen hooked set "--hole depth --pin x0 --pin_cells group
#             --mask_mode group"; SI-plain sets "--hole depth" = the unhooked diffusers VACE call)
#   MOGE0_EXTRA  more moge0 flags (SI-plain: --comp <key composite>)
set -euo pipefail
LDP0=${LD_LIBRARY_PATH:-}
source slurm/common.sh
MODEL=${MODEL:?MODEL required}
MASKS=${MASKS:?MASKS required}
WDIR=${WDIR:?WDIR required}
PROBE=${PROBE:-k1}
KEY=${KEY:-}
IT=${IT:-33000}
GARGS=${GARGS:-}
SEEDS=${SEEDS:-plane}
FIT_PROBES=${FIT_PROBES:-$PROBE}
FIT_TAG=${FIT_TAG:-fit_$SEEDS}
export SI_RESIDUE=${SI_RESIDUE:-none}
STAGES=${STAGES:-"clean prep request qwen compose smoke_prep vace fit eval"}
FIT_RASTER=${FIT_RASTER-/leonardo_work/IscrC_EditGS/tmp_amazzucc/stock_raster}
VPY="env PYTHONPATH=/leonardo_work/IscrC_EditGS/envs_inpaint/vace_extra HF_HUB_OFFLINE=1
     HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub
     /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python"
MPY="env LD_LIBRARY_PATH=$LDP0 PYTHONPATH= HF_HUB_OFFLINE=1 /leonardo_scratch/fast/IscrC_EditGS/envs/artifixer/bin/python"
VW=${VW:-/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers}
SI="gaussian_wrapping/si_inpaint.py"
VACE_FLAGS=${VACE_FLAGS-"--hole depth --pin x0 --pin_cells group --mask_mode group"}
mkdir -p logs "$WDIR"
DM="$WDIR/model"; DMASK="$WDIR/masks"; OUT="$WDIR/$PROBE"
P=(-m "$DM" --iteration "$IT" --data_device cpu $GARGS)
t0=$(date +%s)
for st in $STAGES; do
  echo "=== [si_run] stage $st [$(date +%T), +$(( $(date +%s) - t0 )) s] WDIR=$WDIR PROBE=$PROBE"
  case "$st" in
  clean) $PY $SI clean -m "$MODEL" --iteration "$IT" --data_device cpu $GARGS --out "$WDIR" --masks "$MASKS" \
           ${MASK_CH:+--mask_ch $MASK_CH} ${CLEAN_EXTRA:-} ;;
  prep) $PY $SI g5 prep "${P[@]}" --out "$OUT" --masks "$DMASK" ${KEY:+--key "$KEY"} ${PREP_EXTRA:-} ;;
  request) : "${SI_QWEN_PROMPT:?SI_QWEN_PROMPT required}"; export SI_QWEN_PROMPT
           $PY $SI g5 request --out "$OUT" ;;
  qwen)
    mkdir -p "$OUT/qwen/_skipped"; for r in qg5a qg5b; do [ -e "$OUT/qwen/${r}_request.json" ] && mv -f "$OUT/qwen/${r}_request.json" "$OUT/qwen/_skipped/"; done
    $VPY gaussian_wrapping/vace_edit.py qwen --request "$OUT/qwen/qg5a2_request.json" --prompt "unused fallback" ;;
  compose)
    $PY - "$OUT" <<'EOF'
import json, sys, os
p = os.path.join(sys.argv[1], "qwen", "probe.json"); d = json.load(open(p)); d["forms"] = ["G5-A2"]; json.dump(d, open(p, "w"), indent=1)
EOF
    $PY $SI g5 compose --out "$OUT" ;;
  smoke_prep) $PY $SI g5 smoke_prep "${P[@]}" --out "$OUT" --masks "$DMASK" ${SMOKE_EXTRA:-} ;;
  vace) : "${VPROMPT:?VPROMPT required}"
        $VPY gaussian_wrapping/vace_edit.py pixels --request "$OUT/smoke/vace_request.json" --model "$VW" \
          --prompt "$VPROMPT" $VACE_FLAGS ${VACE_EXTRA:-} ;;
  ctransfer) $PY $SI ctransfer --out "$OUT" ;;
  moge0) $PY $SI moge0 --out "$OUT" ${MOGE0_EXTRA:-}
         $MPY gaussian_wrapping/vse_moge.py --request "$OUT/moge0/moge_request.json" ;;
  arcprep) $PY $SI arcprep "${P[@]}" --out "$OUT" --masks "$DMASK" --depth "${ARC_DEPTH:-mogep}" --traj "${TRAJ:-arc}" ${SMOKE_EXTRA:-} ;;
  moge) $PY $SI moge --out "$OUT" --mode request
        $MPY gaussian_wrapping/vse_moge.py --request "$OUT/smoke/moge/moge_request.json"
        $PY $SI moge --out "$OUT" --mode seeds ;;
  fit) PR=""; for p in ${FIT_PROBES//,/ }; do PR="${PR:+$PR,}$WDIR/$p"; done
       RASTER_PATH="$FIT_RASTER" PYTHONPATH="${FIT_RASTER:+$FIT_RASTER:}$PYTHONPATH" \
         $PY $SI fit "${P[@]}" --probes "$PR" --fit_dir "$WDIR/$FIT_TAG" --seeds "$SEEDS" ${FIT_EXTRA:-} ;;
  eval) $PY $SI eval "${P[@]}" --fit_dir "$WDIR/$FIT_TAG" ${EVAL_EXTRA:-} ;;
  bench) $PY $SI bench "${P[@]}" --fit_dir "$WDIR/$FIT_TAG" --bench_ds "${BENCH_DS:?}" --bench_scene "${BENCH_SCENE:?}" \
          --method "${BENCH_METHOD:-gwsi}" ${BENCH_EXTRA:-} ;;
  *) echo "[si_run] unknown stage $st"; exit 2 ;;
  esac
done
echo "si_run OK [$(date +%T)] total $(( $(date +%s) - t0 )) s -> $WDIR"
