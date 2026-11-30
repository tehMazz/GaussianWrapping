"""INS: rebuild an existing placement with the asset's full SH (rotated exactly) instead of SH0. Same pose.

    python gaussian_wrapping/insertion/resh.py --place <pair>/place --out <pair>/place_sh      (login node is fine)
Copies placement.json (n_object unchanged) and writes object_placed.ply + composite.ply with SH degree 3.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402
from insertion.objects import asset  # noqa: E402


def main(a):
    P = json.load(open(os.path.join(a.place, "placement.json")))
    A = asset(P["asset"])
    g = C.read_gs_ply(A["ply"])
    g["opacity"] = np.clip(np.nan_to_num(g["opacity"], nan=0.0, posinf=15.0, neginf=-15.0), -15.0, 15.0)
    R, s, t = np.array(P["similarity"]["R"]), P["similarity"]["s"], np.array(P["similarity"]["t"])
    obj = C.apply_similarity_sh(g, R, s, t)
    old = C.read_gs_ply(os.path.join(a.place, "object_placed.ply"))
    assert C.gs_len(old) == C.gs_len(obj), "row count changed"
    C.log("max |xyz - SH0 placement|", float(np.abs(old["xyz"] - obj["xyz"]).max()))
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(os.path.join(a.place, "placement.json"), os.path.join(a.out, "placement.json"))
    C.write_gs_ply(os.path.join(a.out, "object_placed.ply"), obj)
    C.write_gs_ply(os.path.join(a.out, "composite.ply"), C.gs_concat([C.read_gs_ply(P["target_ply"]), obj]))
    C.log("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
