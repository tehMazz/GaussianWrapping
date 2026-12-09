# Final object match with DOT3D (RL-A1c): scripts/dot3d_match.sh on Leonardo (clip -> DOT3D on every frame ->
# colour-only fit a1c/ -> comparison compare_a1c/ -> DOT3D_MATCH_REPORT.txt).
#   PAIR=kitchen|plaza           the two study pairs (their clip and DOT3D frames exist, so only the fit and the
#                                comparison run; the study's geometry-trainable fit a1/ is added as a column)
#   PLACE=<placement folder> OUT=<results folder>     any other insertion
#   CHECK=1                      instead: DOT3D on 4 frames three ways (prompt encoded per frame, encoded once, and
#                                once in the env built by scripts/bakerh/dot3d_setup.sh if VMPY is set), with the
#                                largest pixel difference between them -> OUT/dot3d_check/check.json
#   other knobs: those of scripts/dot3d_match.sh (COLOUR_ONLY, LIMIT, FORCE, ITERS, ...)
# DOT3D runs in the si_inp env (the FLUX env of the 2D inpainters): the qwenedit env has no protobuf for the T5 tokenizer
SPY=${SPY:-"env PYTHONPATH= HF_HUB_OFFLINE=1 /leonardo_work/IscrC_EditGS/si_envs/si_inp/bin/python"}
case ${PAIR:-} in
  kitchen) T=mip360_kitchen; A=sunflower;;
  plaza)   T=usid_carton; A=bulldozer;;
  "")      : "${PLACE:?PAIR=kitchen|plaza, or PLACE and OUT}" "${OUT:?OUT=<results folder>}";;
  *) echo "[rl] unknown pair $PAIR"; exit 1;;
esac
if [ -n "${PAIR:-}" ]; then
  PLACE=$O/$T/$A/place_sh; OUT=output/relighting/insertion/$T/$A
  [ ! -f $OUT/a1/composite_fit.ply ] || EXTRA_VARIANTS="RL-A1 (DOT3D, geometry trainable)=$OUT/a1/composite_fit.ply"
fi
if [ "${CHECK:-0}" = 1 ]; then
  CK=$OUT/dot3d_check
  $SPY gaussian_wrapping/insertion/rl_dot3d.py --clip $OUT/clip_orbit --out $CK/per_frame --limit 4 --text_once 0
  $SPY gaussian_wrapping/insertion/rl_dot3d.py --clip $OUT/clip_orbit --out $CK/once --limit 4 --text_once 1
  ARMS="per_frame once"
  if [ -n "${VMPY:-}" ]; then
    env PYTHONPATH= HF_HUB_OFFLINE=1 $VMPY gaussian_wrapping/insertion/rl_dot3d.py --clip $OUT/clip_orbit \
        --out $CK/vm_env --limit 4 --text_once 1 && ARMS="$ARMS vm_env"
  fi
  $PY - $CK $ARMS <<'PYEOF'
import json, os, sys
import numpy as np
from PIL import Image
ck, ref, *others = sys.argv[1:]
res = {a: json.load(open(os.path.join(ck, a, "stats.json"))) for a in [ref] + others}
out = {a: {"peak_gpu_gb": res[a]["peak_gpu_gb"], "seconds_per_frame": res[a]["seconds_per_frame"]} for a in res}
names = sorted(os.listdir(os.path.join(ck, ref, "frames")))
for a in others:
    d = [np.abs(np.asarray(Image.open(os.path.join(ck, ref, "frames", n)), np.int16)
                - np.asarray(Image.open(os.path.join(ck, a, "frames", n)), np.int16)) for n in names]
    out[a]["max_abs_diff_255_vs_" + ref] = int(max(x.max() for x in d))
    out[a]["mean_abs_diff_255_vs_" + ref] = float(np.mean([x.mean() for x in d]))
json.dump(out, open(os.path.join(ck, "check.json"), "w"), indent=1)
print("[rl] dot3d check", json.dumps(out))
PYEOF
else
  export PLACE OUT EXTRA_VARIANTS=${EXTRA_VARIANTS:-}
  PY="$PY" DPY="$SPY" bash scripts/dot3d_match.sh ${STAGES:-}
fi
