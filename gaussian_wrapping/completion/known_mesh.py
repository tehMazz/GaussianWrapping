"""Mesh of the observed shell (prep grids.npz `known`) in world coordinates, numpy + skimage, CPU.

    python gaussian_wrapping/completion/known_mesh.py --prep output/completion/complete/<scene>/k<k>/prep --out <ply> [--close 1]

For gw_complete_vh.sh (MESH=...) when the GW label mesh is broken or covers only part of the object (spinnerf_7 v2:
label_1.ply is a 5x7x4 fragment of a ~28-unit box). VoxHammer's scene_object.py prep frames its N cube on the mesh
bbox and voxelises the mesh surface as the source shape, so this mesh gives the cube the observed object's extent and
the source voxels exactly our observed voxels; the unseen side stays empty, as hollowing says.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import ObjectFrame, dilate, load_grids  # noqa: E402


def known_mesh(known, frame, close=1):
    """(V world, F) from marching cubes on `known` dilated by `close` voxels (fills 1-voxel gaps in the shell)."""
    from skimage.measure import marching_cubes
    occ = dilate(known, close) if close > 0 else known
    res = occ.shape[0]
    pad = np.pad(occ.astype(np.float32), 1)
    V, F, _, _ = marching_cubes(pad, 0.5)
    p = (V - 1 + 0.5) / res - 0.5  # padded index -> object cube, voxel centres at (idx + 0.5) / res - 0.5
    return frame.to_world(p), F.astype(np.int64)


def write_ply(path, V, F):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n"
                 f"property float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        f.write(np.asarray(V, "<f4").tobytes())
        rec = np.empty(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"], rec["i"] = 3, F
        f.write(rec.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--close", type=int, default=1, help="dilate `known` by this many voxels before marching cubes")
    a = ap.parse_args()
    frame = ObjectFrame.load(os.path.join(a.prep, "object.json"))
    grids = load_grids(os.path.join(a.prep, "grids.npz"))
    V, F = known_mesh(grids["known"], frame, a.close)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_ply(a.out, V, F)
    print(f"[known_mesh] {int(grids['known'].sum())} known voxels -> {len(V)} vertices, {len(F)} faces, "
          f"bbox {V.min(0).round(2).tolist()} .. {V.max(0).round(2).tolist()} -> {a.out}")


if __name__ == "__main__":
    main()
