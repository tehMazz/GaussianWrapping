"""INS renders: >= 5 training views + an orbit video around the inserted object, for several composites side by side.

    python gaussian_wrapping/insertion/render_views.py --place <pair>/place --out <pair>/renders \
        --variant "target scene=<target full ply>" --variant "naive paste=<pair>/place/composite.ply" ... [--aux]
Each variant: <out>/<slug>/views/<cam>.png and <out>/<slug>/orbit/<i>.png; then grid.jpg (rows = views, one titled column
per variant) and orbit.mp4 (variants side by side, titled). --aux also writes, for the arms, per view and orbit frame:
object alpha (object alone), scene-only depth and composite depth (aux/{views,orbit}/<name>_{objalpha.png,
scene_depth.npy, comp_depth.npy}) and cameras.json (OpenCV w2c + intrinsics of every rendered camera).
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def cameras(place, n_orbit=80, orbit_scale=1.0, orbit_wh=(832, 480), fill=0.4):
    P = json.load(open(os.path.join(place, "placement.json")))
    cams = {c["name"]: c for c in C.load_cams(P["cams"])}
    views = [cams[v] for v in P["views"]]
    o = P["orbit"]
    n = np.array(P["plane"]["n"])
    ref = views[0] if views else list(cams.values())[0]
    start = C.cam_centre(ref) - np.array(o["centre"])
    # orbit at VACE's size (832x480): same vertical FoV as the reference camera
    Wo, Ho = orbit_wh
    fy = ref["fy"] * Ho / ref["H"]
    ref_o = dict(ref, W=Wo, H=Ho, fx=fy, fy=fy, cx=Wo / 2, cy=Ho / 2)
    # radius: the median seeing-camera distance, but no farther than where the object fills ~fill of the frame height
    r_fill = fy * P["height_target_units"] / (fill * Ho)
    radius = min(o["radius"], r_fill) * orbit_scale
    orbit = C.orbit_cams(np.array(o["centre"]), n, ref_o, radius, max(5.0, o["elev_deg"]), n_orbit,
                         start_dir=start)
    return P, views, orbit


def cam_json(c):
    return {"name": c["name"], "w2c": np.asarray(c["w2c"]).tolist(), "fx": c["fx"], "fy": c["fy"], "cx": c["cx"],
            "cy": c["cy"], "W": c["W"], "H": c["H"]}


def main(a):
    import torch
    P, views, orbit = cameras(a.place, a.n_orbit, a.orbit_scale)
    if a.views_only:
        orbit = []
    variants = []
    for v in a.variant:
        title, path = v.split("=", 1)
        variants.append((title, path))
    os.makedirs(a.out, exist_ok=True)
    C.json_dump({"views": [cam_json(c) for c in views], "orbit": [cam_json(c) for c in orbit]},
                os.path.join(a.out, "cameras.json"))
    frames = {}
    for title, path in variants:
        sd = os.path.join(a.out, slug(title))
        g = C.read_gs_ply(path)
        m = C.gw_model(g)
        fv, fo = [], []
        for c in views:
            im = C.to_u8(C.render(m, c, bg=(0, 0, 0))["rgb"])
            C.save_png(os.path.join(sd, "views", c["name"] + ".png"), im)
            fv.append(im)
        for c in orbit:
            im = C.to_u8(C.render(m, c, bg=(0, 0, 0))["rgb"])
            C.save_png(os.path.join(sd, "orbit", c["name"] + ".png"), im)
            fo.append(im)
        frames[title] = (fv, fo)
        del m
        torch.cuda.empty_cache()
        C.log("rendered", title)
    if a.aux:
        ad = os.path.join(a.out, "aux")
        obj = C.gw_model(C.read_gs_ply(os.path.join(a.place, "object_placed.ply")))
        scene = C.gw_model(C.read_gs_ply(P["target_ply"] if "target_ply" in P else a.target_ply))
        comp = C.gw_model(C.read_gs_ply(os.path.join(a.place, "composite.ply")))
        for kind, cl in (("views", views), ("orbit", orbit)):
            for c in cl:
                ra = C.render(obj, c, depth=True)
                C.save_png(os.path.join(ad, kind, c["name"] + "_objalpha.png"), C.to_u8(ra["alpha"]))
                np.save(os.path.join(ad, kind, c["name"] + "_obj_depth.npy"), ra["depth"].cpu().numpy())
                np.save(os.path.join(ad, kind, c["name"] + "_scene_depth.npy"),
                        C.render(scene, c, depth=True)["depth"].cpu().numpy())
                np.save(os.path.join(ad, kind, c["name"] + "_comp_depth.npy"),
                        C.render(comp, c, depth=True)["depth"].cpu().numpy())
        del obj, scene, comp
    titles = [t for t, _ in variants]
    rows = [[frames[t][0][i] for t in titles] for i in range(len(views))]
    if rows:
        C.titled_grid(rows, titles, os.path.join(a.out, "grid.jpg"), width=a.width,
                      row_titles=[c["name"] for c in views])
    # zoomed crops around the object: box = projected object bbox (ring of points) x 1.6, same box for every variant
    if rows:
        crow = []
        o = P["orbit"]
        cen, n = np.array(o["centre"]), np.array(P["plane"]["n"])
        e1, e2 = np.array(P["plane"]["e1"]), np.array(P["plane"]["e2"])
        r, h = P["footprint_radius"], P["height_target_units"]
        ring = np.array([cen + r * (np.cos(t) * e1 + np.sin(t) * e2) + z * n
                         for t in np.linspace(0, 2 * np.pi, 12, endpoint=False) for z in (-0.5 * h, 0.5 * h)])
        for i, c in enumerate(views):
            uv, _ = C.project(c, ring)
            (u0, v0), (u1, v1) = uv.min(0), uv.max(0)
            cu, cv, half = (u0 + u1) / 2, (v0 + v1) / 2, 0.8 * max(u1 - u0, v1 - v0)
            a0, b0 = int(max(0, cu - half)), int(max(0, cv - half))
            a1, b1 = int(min(c["W"], cu + half)), int(min(c["H"], cv + half))
            if a1 - a0 < 8 or b1 - b0 < 8:
                a0, b0, a1, b1 = 0, 0, c["W"], c["H"]
            crow.append([frames[t][0][i][b0:b1, a0:a1] for t in titles])
        C.titled_grid(crow, titles, os.path.join(a.out, "grid_crop.jpg"), width=a.width,
                      row_titles=[c["name"] for c in views])
    side = []
    for i in range(len(orbit)):
        side.append(np.concatenate([frames[t][1][i] for t in titles], 1))
    if side:
        from PIL import Image, ImageDraw
        W1 = frames[titles[0]][1][0].shape[1]
        out = []
        for f in side:
            im = Image.fromarray(f)
            d = ImageDraw.Draw(im)
            for j, t in enumerate(titles):
                d.rectangle([j * W1, 0, j * W1 + 8 * len(t) + 10, 20], fill=(0, 0, 0))
                d.text((j * W1 + 5, 4), t, fill=(255, 255, 255))
            out.append(np.asarray(im))
        C.write_video(out, os.path.join(a.out, "orbit.mp4"), fps=a.fps)
        C.titled_grid([[frames[t][1][k] for t in titles] for k in range(0, len(orbit), max(1, len(orbit) // 6))],
                      titles, os.path.join(a.out, "orbit_grid.jpg"), width=a.width)
    C.log("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", action="append", required=True, help='"title=path.ply"')
    ap.add_argument("--aux", action="store_true")
    ap.add_argument("--target_ply", default=None)
    ap.add_argument("--n_orbit", type=int, default=80)
    ap.add_argument("--views_only", action="store_true")
    ap.add_argument("--orbit_scale", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=420)
    ap.add_argument("--fps", type=int, default=20)
    main(ap.parse_args())
