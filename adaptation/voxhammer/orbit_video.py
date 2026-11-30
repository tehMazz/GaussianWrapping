"""360-degree orbit video of one object, several Gaussian PLYs side by side (GPU, VoxHammer env).

    python adaptation/orbit_video.py --transform <rt>/transform.json --out video.mp4 \
        --panel "before=<label_k.ply>" --panel "after=<label_k_edited.ply>" [--frames 96 --elev 20 --res 480 --fps 24]

Cameras: a circle around the object in the TRELLIS frame N of the round trip (transform.json: p_N = s R p_C + o,
Z up, object in [-0.5, 0.5]^3), radius --radius (2.0) with a --fov (40 deg) pinhole, as the 150 VoxHammer feature
views; each camera is mapped to the COLMAP frame and every PLY (COLMAP frame, Inria 3DGS, 3D filter baked) is
rendered with kernel 0 on white (scene_object.render_gs). Every panel gets its title in a band on top. H.264 MP4
(yuv420p, imageio-ffmpeg) plus a poster JPEG of frame 0 next to it (<out>.jpg).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_object as so  # noqa: E402


def orbit_c2w_gl(az_deg, el_deg, radius):
    az, el = np.radians(az_deg), np.radians(el_deg)
    eye = radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, -fwd, eye  # OpenGL: camera looks along -z
    return c2w


def title_band(text, width, h=40):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (width, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    d.text((10, 9), text, fill=(20, 24, 32), font=font)
    return np.asarray(im)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--transform", required=True)
    p.add_argument("--panel", action="append", required=True, help="title=ply (COLMAP frame), repeat")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--elev", type=float, default=20.0)
    p.add_argument("--radius", type=float, default=2.0)
    p.add_argument("--fov", type=float, default=40.0)
    p.add_argument("--res", type=int, default=480)
    p.add_argument("--fps", type=int, default=24)
    a = p.parse_args()
    import imageio.v2 as imageio
    from PIL import Image

    sim = so.Similarity.load(a.transform)
    panels = []
    for spec in a.panel:
        title, path = spec.split("=", 1)
        panels.append((title, so.to_torch_gs(so.read_gs_ply(path))))
    bands = [title_band(t, a.res) for t, _ in panels]
    gap = np.full((a.res + bands[0].shape[0], 8, 3), 255, np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    w = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8)
    white = (1.0, 1.0, 1.0)
    for i in range(a.frames):
        cam = so.pinhole(so.gl_to_cv(orbit_c2w_gl(360.0 * i / a.frames - 45.0, a.elev, a.radius)), np.radians(a.fov), a.res)
        camC = so.cam_N_to_C(sim, cam)
        cols = []
        for (title, g), band in zip(panels, bands):
            img = so.to_u8(so.render_gs(g, camC, white, 0.0, alpha=False)[0])
            cols += [np.concatenate([band, img], 0), gap]
        frame = np.concatenate(cols[:-1], 1)
        if i == 0:
            Image.fromarray(frame).save(os.path.splitext(a.out)[0] + ".jpg", quality=88)
        w.append_data(frame)
    w.close()
    print(f"[orbit_video] {len(panels)} panels x {a.frames} frames -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
