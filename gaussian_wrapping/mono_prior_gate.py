"""Triangulation-angle gate of the MoGe prior (regularizer/mono_prior.py) for every scene of the removal index.

    python gaussian_wrapping/mono_prior_gate.py [--index <index.json>] [--out output/recon/mono_prior/gates.json] [--max_deg 5]

Per scene: COLMAP's median triangulation angle (median over 3D points of the widest angle between two cameras that see
it) and whether the "auto" gate turns the prior on (angle < --max_deg). Same function train.py uses, so the list
matches what training will decide. Needs the GW env (it imports gaussian_wrapping/scene).
"""
import argparse
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from regularization.regularizer.mono_prior import median_triangulation_angle  # noqa: E402

INDEX = "/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/data/removal_scenes/index.json"

ap = argparse.ArgumentParser()
ap.add_argument("--index", default=INDEX)
ap.add_argument("--out", default="output/recon/mono_prior/gates.json")
ap.add_argument("--max_deg", type=float, default=5.0)
a = ap.parse_args()

index = json.load(open(a.index))
res = {}
for name in sorted(index):
    ang = median_triangulation_angle(index[name]["scene_dir"])
    res[name] = {"angle_deg": ang, "on": ang is not None and ang < a.max_deg, "scene_dir": index[name]["scene_dir"]}
    print(f"[gate] {name:22s} {'n/a' if ang is None else f'{ang:6.2f}'} deg -> {'ON' if res[name]['on'] else 'off'}",
          flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump({"max_deg": a.max_deg, "scenes": res}, open(a.out, "w"), indent=1)
print(f"[gate] {sum(r['on'] for r in res.values())}/{len(res)} scenes ON -> {a.out}")
