"""RL (relighting study, docs/handoff/HANDOFF_RELIGHT.md): pictures and videos of the recap page. CPU only.

    python gaussian_wrapping/insertion/rl_report.py [--rl output/relighting/insertion] [--out output/relighting/report]

Reads the renders that render_views.py wrote under <pair>/chain and <pair>/compare_<look>/renders
(<variant slug>/orbit/orbitNNN.png) and writes into <out>/assets:
    chain_<pair>.mp4        the stages side by side along the orbit, every column titled, 1920 px wide
    chain_<pair>.jpg        4 orbit frames x the stages
    reel_<pair>.mp4         draft showcase reel, 1920x1080: the orbit plays on and cross-fades from stage to stage
    b_<pair>_<look>.jpg     whole-scene arms of one look, 4 orbit frames x arms
    a_<pair>.jpg            the grid of all object-match arms (compare_a/grid_crop.jpg, resized)
    keys_<pair>.jpg         start render next to the chosen relit key frames
    fit_<name>.mp4          fit_orbit.mp4 of one fit (start | generated | fit), resized for the browser
The page itself (<out>/index.html) is written by hand; this script only makes its media.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402

PAIRS = {"kitchen": "mip360_kitchen/sunflower", "plaza": "usid_carton/bulldozer"}
ROWS = [4, 24, 44, 64]                      # orbit frames shown in the still grids
CHAIN = {
    "kitchen": ["target scene", "object inserted (naive paste)", "object matched to the scene (DOT3D)",
                "whole scene relit: low sun (VACE 14B)", "whole scene relit: evening lamp (TC-Light)"],
    "plaza": ["target scene", "object inserted (naive paste)", "object matched to the scene (DOT3D)",
              "whole scene relit: dusk (colour grade)", "whole scene relit: warm sun (TC-Light)"],
}
LOOKS = {   # (pair, look) -> arms shown, by their name in rl_s4.sh's table
    ("kitchen", "sun_lo"): ["start (naive paste)", "tone only (no video model)",
                            "depth-only, brightness-only target", "depth-only VACE 14B, brightness-only target"],
    ("kitchen", "evening_b"): ["start (naive paste)", "tone only (no video model)",
                               "depth-only VACE 14B, brightness-only target", "TC-Light, brightness-only target"],
    ("plaza", "dusk_b"): ["start (naive paste)", "tone only (no video model)", "depth-only, brightness-only target"],
    ("plaza", "sun_b"): ["start (naive paste)", "tone only (no video model)", "depth-only, brightness-only target",
                         "TC-Light, brightness-only target"],
}
SHORT = {"start (naive paste)": "start (object pasted in)", "tone only (no video model)": "colour grade only",
         "depth-only, brightness-only target": "VACE 1.3B + fit", "depth-only VACE 14B, brightness-only target":
         "VACE 14B + fit", "TC-Light, brightness-only target": "TC-Light + fit"}
FITS = {"fit_kitchen_sun_vace14": "kitchen/b_depth14_sun_lo_lum", "fit_kitchen_evening_tclight":
        "kitchen/b_tcl_evening_b_lum"}


def slug(name):
    """render_views.py's folder name of a variant."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def frame(folder, name, k):
    return C.load_rgb(os.path.join(folder, slug(name), "orbit", f"orbit{k:03d}.png"))


def strip(ims, titles, width):
    """one titled row, total width `width` (even height, for the video encoder)."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
    w = width // len(ims)
    h = int(round(ims[0].shape[0] * w / ims[0].shape[1]))
    H = 28 + h + (28 + h) % 2
    can = Image.new("RGB", (w * len(ims), H), (255, 255, 255))
    d = ImageDraw.Draw(can)
    for j, (im, t) in enumerate(zip(ims, titles)):
        can.paste(Image.fromarray(im).resize((w, h), Image.LANCZOS), (j * w, 28))
        d.text((j * w + 4, 6), t, fill=(0, 0, 0), font=font)
    return np.asarray(can)


def reel(folder, names, captions, path, size=(1920, 1080), loop=80, fade=12, fps=20):
    """draft showcase reel: the orbit plays on, and at the end of every turn the scene cross-fades to the next
    stage. The orbit is closed, so the camera never jumps. One caption per stage, bottom left."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 34)
    except Exception:
        font = ImageFont.load_default()
    W, H = size

    def big(n, k):
        im = Image.fromarray(frame(folder, n, k % loop))
        sc = min(W / im.width, H / im.height)
        im = im.resize((int(im.width * sc) // 2 * 2, int(im.height * sc) // 2 * 2), Image.LANCZOS)
        can = Image.new("RGB", (W, H), (0, 0, 0))
        can.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
        return can

    def label(can, text):
        d = ImageDraw.Draw(can, "RGBA")
        w = d.textlength(text, font=font)
        d.rectangle([40, H - 104, 40 + w + 36, H - 44], fill=(0, 0, 0, 150))
        d.text((58, H - 96), text, fill=(255, 255, 255, 255), font=font)
        return np.asarray(can)

    out = []
    for i, n in enumerate(names):
        for k in range(loop):
            can = big(n, k)
            last = i + 1 < len(names) and k >= loop - fade      # fade to the next stage at the end of the turn
            if last:
                t = (k - (loop - fade) + 1) / (fade + 1)
                can = Image.blend(can, big(names[i + 1], k), t)
            out.append(label(can, captions[i + 1] if last and t > 0.5 else captions[i]))
    C.write_video(out, path, fps=fps)


def main(a):
    A = os.path.join(a.out, "assets")
    os.makedirs(A, exist_ok=True)
    for pair, sub in PAIRS.items():
        D = os.path.join(a.rl, sub)
        ch = os.path.join(D, "chain")
        if os.path.isdir(os.path.join(ch, slug(CHAIN[pair][0]))):
            names = [n for n in CHAIN[pair] if os.path.isdir(os.path.join(ch, slug(n)))]
            titles = [n.replace("whole scene relit: ", "relit: ").replace("object ", "") for n in names]
            C.write_video([strip([frame(ch, n, k) for n in names], titles, 1920) for k in range(80)],
                          os.path.join(A, f"chain_{pair}.mp4"), fps=20)
            C.titled_grid([[frame(ch, n, k) for n in names] for k in ROWS], titles,
                          os.path.join(A, f"chain_{pair}.jpg"), width=384, quality=86)
            caps = [f"{j + 1}. " + t for j, t in enumerate(
                [{"target scene": "the scene", "inserted (naive paste)": "object inserted",
                  "matched to the scene (DOT3D)": "object matched to the scene"}.get(t, t.replace("relit: ", "whole scene relit: "))
                 for t in titles])]
            if a.reel:
                reel(ch, names, caps, os.path.join(A, f"reel_{pair}.mp4"))
            C.log("chain", pair, names)
        for (p, look), arms in LOOKS.items():
            R = os.path.join(D, f"compare_{look}", "renders")
            if p != pair or not os.path.isdir(R):
                continue
            arms = [n for n in arms if os.path.isdir(os.path.join(R, slug(n)))]
            C.titled_grid([[frame(R, n, k) for n in arms] for k in ROWS], [SHORT[n] for n in arms],
                          os.path.join(A, f"b_{pair}_{look}.jpg"), width=480, quality=86)
            C.log("look", pair, look, arms)
        g = os.path.join(D, "compare_a", "grid_crop.jpg")
        if os.path.exists(g):
            from PIL import Image
            im = Image.open(g)
            im.thumbnail((2000, 4000), Image.LANCZOS)
            im.save(os.path.join(A, f"a_{pair}.jpg"), quality=84)
        clip = os.path.join(D, "clip_orbit" if pair == "kitchen" else "clip_spiral")
        keys = [k for k in (("sun_lo", "evening_b") if pair == "kitchen" else ("dusk_b", "sun_b"))
                if os.path.exists(os.path.join(D, "keys", k + ".png"))]
        C.titled_grid([[C.load_rgb(os.path.join(clip, "src", "orbit000.png"))] +
                       [C.load_rgb(os.path.join(D, "keys", k + ".png")) for k in keys]],
                      ["start render (frame 0)"] + [f"relit key frame: {k}" for k in keys],
                      os.path.join(A, f"keys_{pair}.jpg"), width=560, quality=86)
    for name, rel in FITS.items():
        pair, fit = rel.split("/")
        src = os.path.join(a.rl, PAIRS[pair], fit, "fit_orbit.mp4")
        if os.path.exists(src):   # 2496 px wide -> 1872: every browser plays it
            subprocess.run([C.FFMPEG, "-y", "-loglevel", "error", "-i", src, "-vf", "scale=1872:-2", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "23", os.path.join(A, name + ".mp4")], check=True)
    for f in sorted(os.listdir(A)):
        C.log(f"{os.path.getsize(os.path.join(A, f)) / 1e6:6.2f} MB  {f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", default="output/relighting/insertion")
    ap.add_argument("--out", default="output/relighting/report")
    ap.add_argument("--reel", type=int, default=1, help="1: also write the draft reels reel_<pair>.mp4 (1920x1080)")
    main(ap.parse_args())
