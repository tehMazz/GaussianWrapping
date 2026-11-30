"""INS arm VF, step 1 (GW env, CPU is enough): VACE inputs for an 81-frame closed orbit around the inserted object.

    python gaussian_wrapping/insertion/vace_prep.py --place <pair>/place --renders <pair>/renders_base \
        --key <pair>/qf/qwen/orbit000.png --out <pair>/vf/vace_in
Frames 0..79 = the naive-paste orbit renders, frame 80 = frame 0 (loop closure). Masks (white = generate): the edit
region E of fit_harmonize.edit_region (object silhouette + shadow band) dilated by --grow px; frames 0 and 80 are
kept (black) and carry the KEY = the Qwen-harmonized orbit frame 0, pasted inside E only (outside E it is the render,
so the kept frame agrees exactly with the scene).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402
from insertion.fit_harmonize import edit_region, dilate  # noqa: E402


def main(a):
    P = json.load(open(os.path.join(a.place, "placement.json")))
    cams = json.load(open(os.path.join(a.renders, "cameras.json")))["orbit"]
    for sub in ("input", "mask", "objmask"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    n = len(cams)
    key = None
    for k in range(n + 1):
        cj = cams[k % n]
        c = dict(cj, w2c=np.array(cj["w2c"]))
        rgb = C.load_rgb(os.path.join(a.renders, "naive_paste", "orbit", cj["name"] + ".png"))
        oa = C.load_rgb(os.path.join(a.renders, "aux", "orbit", cj["name"] + "_objalpha.png"))[..., 0] / 255.0
        zs = np.load(os.path.join(a.renders, "aux", "orbit", cj["name"] + "_scene_depth.npy"))
        zo = np.load(os.path.join(a.renders, "aux", "orbit", cj["name"] + "_obj_depth.npy"))
        E, w = edit_region(c, oa, zs, P, a, zo)
        if k % n == 0:
            if key is None:
                Q = C.load_rgb(a.key, (c["W"], c["H"])).astype(np.float32)
                out_m = ~dilate(E, 2 * a.dilate)  # undo the editor's global re-toning (as fit_harmonize does)
                for ch in range(3):
                    A_ = np.stack([Q[..., ch][out_m], np.ones(int(out_m.sum()))], 1)
                    coef = np.linalg.lstsq(A_, rgb[..., ch][out_m].astype(np.float32), rcond=None)[0]
                    Q[..., ch] = Q[..., ch] * coef[0] + coef[1]
                Q = np.clip(Q, 0, 255)
                key = (w[..., None] * Q + (1 - w[..., None]) * rgb).astype(np.uint8)
            C.save_png(os.path.join(a.out, "input", f"{k:05d}.png"), key)
            C.save_png(os.path.join(a.out, "mask", f"{k:05d}.png"), np.zeros(E.shape, np.uint8))
            C.save_png(os.path.join(a.out, "objmask", f"{k:05d}.png"), np.zeros(E.shape, np.uint8))
        else:
            C.save_png(os.path.join(a.out, "input", f"{k:05d}.png"), rgb)
            C.save_png(os.path.join(a.out, "mask", f"{k:05d}.png"), (dilate(E, a.grow) * 255).astype(np.uint8))
            C.save_png(os.path.join(a.out, "objmask", f"{k:05d}.png"),
                       (dilate((oa > 0.03) & ((zs <= 0) | (zo <= 0) | (zo < zs * 1.01)), a.dilate) * 255).astype(np.uint8))
    C.save_png(os.path.join(a.out, "key.png"), key)
    C.json_dump({"frames": n + 1, "width": int(cams[0]["W"]), "height": int(cams[0]["H"]), "noun": P["noun"]},
                os.path.join(a.out, "vace_in.json"))
    C.log("wrote", a.out, n + 1, "frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--feather", type=float, default=2.0)
    ap.add_argument("--shadow_radius", type=float, default=2.0)
    ap.add_argument("--grow", type=int, default=8)
    main(ap.parse_args())
