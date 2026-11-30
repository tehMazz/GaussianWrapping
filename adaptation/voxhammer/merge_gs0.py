"""GS0 for VoxHammer on a multi-object scene: every export_beags/label_<j>.ply with j != k, concatenated.

    python adaptation/merge_gs0.py --export <run>/export_beags --label k [--out <run>/export_beags/without_<k>.ply]

label_0.ply holds only the background. With other labelled objects (3DOVS, LERF), GS0 = label_0 alone makes the
edited scene lose them (docs/handoff/HANDOFF_FINAL_BASE_EDITING.md section 3). All label files must share one vertex layout
(export_3dgs_ply.py --split_labels writes them that way); the script checks it. CPU, numpy + plyfile.
"""
import argparse
import glob
import os
import re

import numpy as np
from plyfile import PlyData, PlyElement


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--export", required=True, help="export_beags dir with label_<j>.ply")
    p.add_argument("--label", type=int, required=True, help="the edited label k (left out)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or os.path.join(a.export, f"without_{a.label}.ply")
    files = sorted(glob.glob(os.path.join(a.export, "label_*.ply")),
                   key=lambda f: int(re.search(r"label_(\d+)\.ply$", f).group(1)))
    keep = [f for f in files if int(re.search(r"label_(\d+)\.ply$", f).group(1)) != a.label]
    if len(keep) == len(files):
        raise SystemExit(f"label_{a.label}.ply not found in {a.export}")
    arrays = [PlyData.read(f)["vertex"].data for f in keep]
    dtype = arrays[0].dtype
    for f, arr in zip(keep, arrays):
        if arr.dtype != dtype:
            raise SystemExit(f"vertex layout of {f} differs from {keep[0]}")
    merged = np.concatenate(arrays)
    PlyData([PlyElement.describe(merged, "vertex")], text=False).write(out)
    print(f"[merge_gs0] {', '.join(os.path.basename(f) for f in keep)}: {len(merged)} Gaussians -> {out}")


if __name__ == "__main__":
    main()
