"""INS: titled side-by-side orbit video + orbit grid from render dirs already on disk (CPU, login node).

    python gaussian_wrapping/insertion/make_video.py --out <dir>/orbit.mp4 --col "title=<dir with orbit/*.png>" ...
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402


def main(a):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    cols = [c.split("=", 1) for c in a.col]
    files = [sorted(glob.glob(os.path.join(d, a.sub, "*.png"))) for _, d in cols]
    n = min(len(f) for f in files)
    frames = []
    for i in range(n):
        ims = [Image.open(f[i]).convert("RGB") for f in files]
        if a.width:
            ims = [im.resize((a.width, int(im.height * a.width / im.width)), Image.LANCZOS) for im in ims]
        W, H = ims[0].size
        canvas = Image.new("RGB", (W * len(ims), H + 24), (0, 0, 0))
        d = ImageDraw.Draw(canvas)
        for j, (im, (t, _)) in enumerate(zip(ims, cols)):
            canvas.paste(im, (j * W, 24))
            d.text((j * W + 6, 3), t, fill=(255, 255, 255), font=font)
        frames.append(np.asarray(canvas))
    C.write_video(frames, a.out, fps=a.fps)
    if a.grid:
        C.titled_grid([[np.asarray(Image.open(f[k]).convert("RGB")) for f in files] for k in range(0, n, max(1, n // 6))],
                      [t for t, _ in cols], a.grid, width=a.width or 420)
    C.log("wrote", a.out, n, "frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--col", action="append", required=True)
    ap.add_argument("--sub", default="orbit")
    ap.add_argument("--grid", default=None)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--fps", type=int, default=20)
    main(ap.parse_args())
