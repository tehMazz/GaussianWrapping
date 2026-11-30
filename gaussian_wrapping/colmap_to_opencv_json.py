"""COLMAP sparse/0 -> opencv_cameras.json at the GW training resolution (numpy only, CPU, any env).

    python gaussian_wrapping/colmap_to_opencv_json.py -s <scene dir> [--images images] [-r -1] --out <json>

Writes {"scene_name", "frames": [{"file_path" (absolute), "fx", "fy", "cx", "cy", "w", "h", "w2c" (4x4, OpenCV)}]},
the format of the Mip-NeRF 360 opencv_cameras.json files that VoxHammer/adaptation/scene_object.py reads (--cams).
Resolution follows utils/camera_utils.loadCam: -r 1/2/4/8 divides, -r -1 shrinks to width 1600 when wider, any
other -r > 0 is a target width. Distortion parameters are ignored (GW assumes undistorted images, centred or not).
"""
import argparse
import importlib.util
import json
import os

import numpy as np

# scene/colmap_loader.py is numpy only; load the file alone (scene/__init__.py imports the CUDA extensions)
_spec = importlib.util.spec_from_file_location(
    "colmap_loader", os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene", "colmap_loader.py"))
_cl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cl)
qvec2rotmat, read_extrinsics_binary, read_extrinsics_text = _cl.qvec2rotmat, _cl.read_extrinsics_binary, _cl.read_extrinsics_text
read_intrinsics_binary, read_intrinsics_text = _cl.read_intrinsics_binary, _cl.read_intrinsics_text


def gw_size(w, h, r):
    """(new_w, new_h, scale) as utils/camera_utils.loadCam with resolution_scale 1."""
    if r in (1, 2, 4, 8):
        return round(w / r), round(h / r), w / round(w / r)
    down = (w / 1600 if w > 1600 else 1.0) if r == -1 else max(1.0, w / r)
    return int(w / down), int(h / down), down


def intrinsics(cam):
    """fx, fy, cx, cy at the original resolution."""
    p = cam.params
    if cam.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        return p[0], p[0], p[1], p[2]
    return p[0], p[1], p[2], p[3]  # PINHOLE, OPENCV, OPENCV_FISHEYE, FULL_OPENCV, ...


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-s", "--source", required=True)
    ap.add_argument("--images", default="images")
    ap.add_argument("-r", "--resolution", type=int, default=-1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sp = os.path.join(a.source, "sparse", "0")
    try:
        extr, intr = read_extrinsics_binary(os.path.join(sp, "images.bin")), read_intrinsics_binary(os.path.join(sp, "cameras.bin"))
    except (FileNotFoundError, OSError):
        extr, intr = read_extrinsics_text(os.path.join(sp, "images.txt")), read_intrinsics_text(os.path.join(sp, "cameras.txt"))
    from PIL import Image
    frames = []
    for im in sorted(extr.values(), key=lambda e: e.name):
        cam = intr[im.camera_id]
        path = os.path.abspath(os.path.join(a.source, a.images, im.name))
        # GW sizes the camera from the image file (e.g. images_4 is 4x smaller than COLMAP's cameras), then applies -r
        with Image.open(path) as f:
            file_w, file_h = f.size
        w, h, s = gw_size(file_w, file_h, a.resolution)
        fx, fy, cx, cy = intrinsics(cam)
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = qvec2rotmat(im.qvec), np.asarray(im.tvec)
        # pixel scale per axis from COLMAP's size to the final integer size (PILtoTorch resizes to exactly (w, h))
        sx, sy = w / cam.width, h / cam.height
        frames.append({"file_path": path,
                       "fx": fx * sx, "fy": fy * sy, "cx": cx * sx, "cy": cy * sy, "w": w, "h": h,
                       "w2c": w2c.tolist()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"scene_name": os.path.basename(os.path.normpath(a.source)), "frames": frames}, f)
    print(f"[INFO] {len(frames)} cameras, {frames[0]['w']}x{frames[0]['h']} -> {a.out}")


if __name__ == "__main__":
    main()
