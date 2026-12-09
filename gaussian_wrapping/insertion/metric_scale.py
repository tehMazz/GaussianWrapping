"""INS metric scale: metres per COLMAP unit of a GW scene, from MoGe-2 metric depth on the real photos.

COLMAP units differ per scene, so an object moved from scene A to scene B needs A's and B's metric scale to keep its
real size. Per scene: n training photos (evenly spaced), GW median depth rendered at the same cameras (GW env, GPU),
MoGe-2 metric depth of the photo (artifixer env, gaussian_wrapping/vse_moge.py), ratio = median(MoGe / GW) over the
pixels where both are valid and the GW depth is in its near 80 % (far sky / background is where MoGe is least sure).

    python gaussian_wrapping/insertion/metric_scale.py prep --scene usid_carton --out <dir>/usid_carton [--n 6]
    python gaussian_wrapping/vse_moge.py --request <dir>/usid_carton/moge_request.json      (artifixer env)
    python gaussian_wrapping/insertion/metric_scale.py ratio --dirs <dir>/usid_carton ...  -> <dir>/scale.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402

O = os.path.join(C.REPO, "output")


def scene_json(scene):
    """None for a gw_beags_final scene name; the dict of a scene given as a JSON file (any other dataset or machine):
    {"name": scene name, "ply": full-scene exported Gaussian PLY, "cams": opencv_cameras.json
     (colmap_to_opencv_json.py writes one), optional "src": image root}."""
    if scene.endswith(".json") and os.path.isfile(scene):
        s = json.load(open(scene))
        s.setdefault("name", os.path.splitext(os.path.basename(scene))[0])
        s.setdefault("src", os.path.dirname(s["cams"]))
        return s
    return None


def scene_name(scene):
    s = scene_json(scene)
    return s["name"] if s else scene


def scene_paths(scene):
    """(full-scene exported PLY, opencv cameras json, image root) of a gw_beags_final scene, or of a scene JSON file
    (scene_json)."""
    s = scene_json(scene)
    if s:
        return s["ply"], s["cams"], s["src"]
    ply = os.path.join(O, "recon/gw_beags_final", scene, "export_beags/point_cloud.ply")
    cfg = open(os.path.join(O, "recon/gw_beags_final", scene, "beags/cfg_args")).read()
    src = cfg.split("source_path='")[1].split("'")[0]
    cams = os.path.join(src, "opencv_cameras.json")
    if not os.path.exists(cams):
        cams = os.path.join(O, "editing/final_edit_pick/cams", scene + ".json")
    return ply, cams, src


def image_path(cam, src):
    p = cam["file_path"]
    return p if os.path.isabs(p) else os.path.join(src, p)


def cmd_prep(a):
    import torch
    ply, cams_path, src = scene_paths(a.scene)
    cams = C.load_cams(cams_path)
    idx = np.linspace(0, len(cams) - 1, a.n).round().astype(int)
    g = C.read_gs_ply(ply)
    m = C.gw_model(g)
    os.makedirs(a.out, exist_ok=True)
    items = []
    for i in idx:
        c = cams[i]
        img = image_path(c, src)
        from PIL import Image
        Wp, Hp = Image.open(img).size
        cr = C.scaled_cam(c, Wp, Hp)
        r = C.render(m, cr, depth=True)
        np.save(os.path.join(a.out, f"gw_{c['name']}.npy"), r["depth"].cpu().numpy().astype(np.float32))
        C.save_png(os.path.join(a.out, f"gw_{c['name']}.png"), C.to_u8(r["rgb"]))
        fov = np.degrees(2 * np.arctan(Wp / (2 * cr["fx"])))
        items.append({"image": img, "out": os.path.join(a.out, f"moge_{c['name']}.npy"), "fov_x_deg": float(fov)})
    C.json_dump({"kind": "moge", "version": 1, "items": items, "done": os.path.join(a.out, "moge_done.json")}, os.path.join(a.out, "moge_request.json"))
    C.json_dump({"scene": scene_name(a.scene), "ply": ply, "cams": cams_path, "views": [cams[i]["name"] for i in idx]},
                os.path.join(a.out, "prep.json"))
    C.log("prep", a.scene, len(items), "views")
    del m
    torch.cuda.empty_cache()


def cmd_ratio(a):
    res = {}
    for d in a.dirs:
        info = json.load(open(os.path.join(d, "prep.json")))
        per = []
        for v in info["views"]:
            z = np.load(os.path.join(d, f"gw_{v}.npy"))
            mo = np.load(os.path.join(d, f"moge_{v}.npy"))
            if mo.shape != z.shape:
                from PIL import Image
                mo = np.asarray(Image.fromarray(mo).resize(z.shape[::-1], Image.NEAREST))
            ok = (z > 0) & (mo > 0)
            if ok.sum() < 1000:
                continue
            zz = z[ok]
            near = zz <= np.percentile(zz, 80)
            r = (mo[ok] / zz)[near]
            per.append(float(np.median(r)))
        per = np.array(per)
        res[info["scene"]] = {"m_per_unit": float(np.median(per)), "per_view": per.tolist(),
                              "spread": float(np.std(per) / max(np.median(per), 1e-9))}
        C.log(info["scene"], "m/unit", res[info["scene"]]["m_per_unit"], "spread", res[info["scene"]]["spread"])
    C.json_dump(res, a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=6)
    r = sp.add_parser("ratio")
    r.add_argument("--dirs", nargs="+", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prep": cmd_prep, "ratio": cmd_ratio}[a.cmd](a)
