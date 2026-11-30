"""INS placement option VP: a semantic spot proposal from an image editor, lifted to 3D (Add-it / InseRF / FreeInsert
idea, with models on disk). The geometric checks of place.py (support, collision, framing) still decide.

  1. request (GW env, CPU): pick --n views that see the support plane near the scene focus well; write their renders
     (target scene only) to <out>/src/<cam>.png
  2. edit (qwenedit env, GPU): qwen_harmonize.py-style call with ADD_PROMPT on each -> <out>/edit/<cam>.png
  3. lift (GW env, CPU): the added object = the largest connected blob of |edit - render| (Lab distance > --thr,
     opened); its base pixel (bottom-centre of the blob) -> camera ray -> the support plane = a 3D point; the blob's
     pixel height -> an implied object height (reported, not used: our metric scale decides the size).
     Writes proposal.json {points, mean, per view}; place.py --prior <proposal.json> uses the mean as the focus prior.

    python gaussian_wrapping/insertion/place_vlm.py request --place <pair>/place --out <pair>/vp
    python gaussian_wrapping/insertion/place_vlm.py edit --out <pair>/vp --noun "..." --surface "..."   (qwenedit env)
    python gaussian_wrapping/insertion/place_vlm.py lift --place <pair>/place --out <pair>/vp
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ADD_PROMPT = ("Add one {noun} standing on the {surface}, at the place where a person would naturally put it, fully "
              "visible, at a realistic size for this scene. Do not change anything else in the photo: keep the camera "
              "view, the background and every other object exactly the same.")


def cmd_request(a):
    from insertion import common as C
    P = json.load(open(os.path.join(a.place, "placement.json")))
    cams = {c["name"]: c for c in C.load_cams(P["cams"])}
    # views independent of the geometric pick: evenly spaced training cameras (they all look at the scene focus)
    allc = list(cams)
    names = [allc[int(i)] for i in np.linspace(0, len(allc) - 1, a.n, endpoint=False).round()]
    m = C.gw_model(C.read_gs_ply(P["target_ply"]))
    os.makedirs(os.path.join(a.out, "src"), exist_ok=True)
    for nme in names:
        C.save_png(os.path.join(a.out, "src", nme + ".png"), C.to_u8(C.render(m, cams[nme])["rgb"]))
    C.json_dump({"views": names}, os.path.join(a.out, "request.json"))


def cmd_edit(a):
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image
    pipe = QwenImageEditPlusPipeline.from_pretrained(a.qwen, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    os.makedirs(os.path.join(a.out, "edit"), exist_ok=True)
    prompt = ADD_PROMPT.format(noun=a.noun, surface=a.surface)
    for f in sorted(glob.glob(os.path.join(a.out, "src", "*.png"))):
        o = os.path.join(a.out, "edit", os.path.basename(f))
        if os.path.exists(o):
            continue
        src = Image.open(f).convert("RGB")
        out = pipe(image=[src], prompt=prompt, negative_prompt=" ", num_inference_steps=a.steps, true_cfg_scale=4.0,
                   guidance_scale=1.0, generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
        out.convert("RGB").resize(src.size, Image.LANCZOS).save(o)
        print("[place_vlm] edited", f, flush=True)
    json.dump({"prompt": prompt}, open(os.path.join(a.out, "edit", "prompt.json"), "w"))


def lab(x):
    from skimage.color import rgb2lab
    return rgb2lab(x)


def cmd_lift(a):
    from scipy import ndimage
    from insertion import common as C
    P = json.load(open(os.path.join(a.place, "placement.json")))
    cams = {c["name"]: c for c in C.load_cams(P["cams"])}
    n = np.array(P["plane"]["n"])
    d = float(P["plane"]["d"])
    pts, per, tiles = [], [], []
    for f in sorted(glob.glob(os.path.join(a.out, "edit", "*.png"))):
        nme = os.path.splitext(os.path.basename(f))[0]
        c = cams[nme]
        src = C.load_rgb(os.path.join(a.out, "src", nme + ".png")).astype(np.float32) / 255
        ed = C.load_rgb(f, (src.shape[1], src.shape[0])).astype(np.float32) / 255
        try:
            dist = np.linalg.norm(lab(ed) - lab(src), axis=-1)
        except Exception:
            dist = 100 * np.linalg.norm(ed - src, axis=-1)
        mask = ndimage.binary_opening(dist > a.thr, iterations=2)
        lbl, k = ndimage.label(mask)
        if k == 0:
            per.append({"view": nme, "found": False})
            continue
        sizes = ndimage.sum(mask, lbl, range(1, k + 1))
        blob = lbl == (1 + int(np.argmax(sizes)))
        ys, xs = np.where(blob)
        vb = np.percentile(ys, 98)
        ub = float(np.median(xs[ys >= np.percentile(ys, 90)]))
        # ray through the base pixel -> plane
        c2w = np.linalg.inv(c["w2c"])
        o = c2w[:3, 3]
        r = c2w[:3, :3] @ np.array([(ub + 0.5 - c["cx"]) / c["fx"], (vb + 0.5 - c["cy"]) / c["fy"], 1.0])
        t = -(n @ o + d) / (n @ r)
        X = o + t * r
        hpx = float(ys.max() - ys.min())
        implied_h = hpx / c["fy"] * t * np.linalg.norm(r) * 1.0
        per.append({"view": nme, "found": True, "base_px": [ub, float(vb)], "point": X.tolist(), "blob_frac":
                    float(blob.mean()), "implied_height_units": float(implied_h)})
        if t > 0:
            pts.append(X)
        vis = (src * 0.6).copy()
        vis[blob] = ed[blob]
        tiles.append([C.to_u8(src), C.to_u8(ed), C.to_u8(vis)])
    if tiles:
        C.titled_grid(tiles, ["target render", "Qwen: add the object", "found blob (lifted to the plane)"],
                      os.path.join(a.out, "proposal.jpg"), width=360)
    res = {"per_view": per, "points": [p.tolist() for p in pts],
           "mean": np.mean(pts, 0).tolist() if pts else None,
           "spread": float(np.linalg.norm(np.std(pts, 0))) if len(pts) > 1 else None}
    C.json_dump(res, os.path.join(a.out, "proposal.json"))
    C.log("proposal", res["mean"], "spread", res["spread"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("request")
    r.add_argument("--place", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=3)
    e = sp.add_parser("edit")
    e.add_argument("--out", required=True)
    e.add_argument("--noun", required=True)
    e.add_argument("--surface", required=True)
    e.add_argument("--qwen", default="Qwen/Qwen-Image-Edit-2511")
    e.add_argument("--steps", type=int, default=30)
    e.add_argument("--seed", type=int, default=0)
    li = sp.add_parser("lift")
    li.add_argument("--place", required=True)
    li.add_argument("--out", required=True)
    li.add_argument("--thr", type=float, default=18.0, help="Lab distance for 'changed'")
    a = ap.parse_args()
    {"request": cmd_request, "edit": cmd_edit, "lift": cmd_lift}[a.cmd](a)
