"""SI native-inpainter bake-off (INP2D): one comparison grid per key view.

Rows: for each mode (photo = key photo + hole mask; keep = keep_rgb + g_mask; foot = removal render + footprint HIDDEN mask), the full frame and a native-resolution
crop around the hole. Columns (titled): the model input with the mask outline, the current pipeline's Qwen composite
(compose/comp_qg5a2.png, global Qwen edit pasted with a 16 px band), then comp.png of every method folder found under
<key_dir>/inp2d/<method>_<mode>/ (hard paste: model output inside the mask, input bit-exact outside).
Usage: python gaussian_wrapping/si_inp2d_grid.py --key_dir K [--methods qwencn,osor_sdxl,osor_flux] [--out K/inp2d/grid.jpg]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load(p, size=None):
    if not os.path.exists(p):
        return None
    im = Image.open(p).convert("RGB")
    return im.resize(size, Image.LANCZOS) if size and im.size != size else im


def outline(im, mask):
    a = np.array(im).copy()
    m = mask > 127
    e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    e = e | np.roll(e, 1, 0) | np.roll(e, 1, 1)
    a[e] = (0, 255, 255)
    return Image.fromarray(a)


def bbox(mask, pad, W, H):
    ys, xs = np.nonzero(mask > 127)
    if len(xs) == 0:
        return (0, 0, W, H)
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad), min(H, ys.max() + pad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key_dir", required=True)
    ap.add_argument("--methods", default="qwencn,osor_sdxl,osor_flux")
    ap.add_argument("--out", default="")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    K = a.key_dir
    photo = Image.open(os.path.join(K, "key_photo.png")).convert("RGB")
    W, H = photo.size
    methods = [m for m in a.methods.split(",") if m]
    cols = ["model input (cyan = mask)", "current: global Qwen + paste"] + [f"{m} (hard paste)" for m in methods]
    tw = 420
    font = ImageFont.load_default(size=15) if hasattr(ImageFont, "load_default") else None
    rows = []
    modes = [("photo", "key_photo.png", "hole.png"), ("keep", "keep_rgb.png", "g_mask.png")]
    if os.path.exists(os.path.join(K, "footprint", "mask_hidden.png")):
        modes.append(("foot", "removal_render.png", "footprint/mask_hidden.png"))
    for mode, img, msk in modes:
        inp = Image.open(os.path.join(K, img)).convert("RGB")
        mask = np.array(Image.open(os.path.join(K, msk)).convert("L"))
        tiles = [outline(inp, mask), load(os.path.join(K, "compose", "comp_qg5a2.png"), (W, H))]
        for m in methods:
            tiles.append(load(os.path.join(K, "inp2d", f"{m}_{mode}", "comp.png"), (W, H)))
        x0, y0, x1, y1 = bbox(np.array(Image.open(os.path.join(K, "hole.png")).convert("L")), 24, W, H)
        rows.append((f"{mode}: full frame", [t.resize((tw, int(tw * H / W)), Image.LANCZOS) if t else None for t in tiles]))
        cw = tw
        ch = int(cw * (y1 - y0) / max(1, x1 - x0))
        rows.append((f"{mode}: hole crop", [t.crop((x0, y0, x1, y1)).resize((cw, ch), Image.LANCZOS) if t else None
                                            for t in tiles]))
    lw, th = 150, 40
    Htot = th + sum(max(t.size[1] for t in r[1] if t) for r in rows) + (30 if a.title else 0)
    G = Image.new("RGB", (lw + tw * len(cols), Htot), "white")
    d = ImageDraw.Draw(G)
    y = 0
    if a.title:
        d.text((8, 6), a.title, fill="black", font=font)
        y = 30
    for i, c in enumerate(cols):
        d.text((lw + i * tw + 6, y + 10), c, fill="black", font=font)
    y += th
    for label, tiles in rows:
        h = max(t.size[1] for t in tiles if t)
        d.text((6, y + h // 2 - 8), label, fill="black", font=font)
        for i, t in enumerate(tiles):
            if t is None:
                d.text((lw + i * tw + 10, y + h // 2), "missing", fill="red", font=font)
            else:
                G.paste(t, (lw + i * tw, y))
        y += h
    out = a.out or os.path.join(K, "inp2d", "grid.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    G.save(out, quality=92)
    print("[grid]", out)


if __name__ == "__main__":
    main()
