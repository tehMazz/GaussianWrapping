# RL, the two tests proposed at the recap of 2026-12-09. NOT RUN YET: needs the user's go (a normal-queue job,
# about 65 minutes: VACE 14B loads for 20 minutes in each of its two runs, 12 minutes per clip).
#   sbatch -A IscrC_P2R-GS --qos=normal --time=01:30:00 ... RUNFILE=slurm/steps/rl_next.sh slurm/ins_run.sh
# 1. plaza, low sun: VACE 14B with depth control on the key sun_b (the open case: long cast shadows outdoors)
# 2. kitchen, object match: DOT3D key carried around by VACE 14B (DOT3D's colour with a real shadow)
# Fits afterwards on the debug queue:
#   RUNFILE=slurm/steps/rl_s4.sh PAIR=plaza LOOK=sun_b FITS="depth14_lum table"
#   RUNFILE=slurm/steps/rl_a23.sh PAIR=kitchen PARTS=compare
PAIR=plaza; LOOKS=sun_b; ARMS=depth14; A3=0
source slurm/steps/rl_s3.sh
PAIR=kitchen; PARTS=a2_14
source slurm/steps/rl_a23.sh
