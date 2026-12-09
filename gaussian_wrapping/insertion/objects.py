"""INS asset registry + check renders of the candidate objects (the handoff marks their quality UNVERIFIED).

    python gaussian_wrapping/insertion/objects.py check --out output/editing/insertion/_assets   (GW env, GPU)
    # an object outside the registry: write its object JSON (place.py --asset <that file>); numpy only
    python gaussian_wrapping/insertion/objects.py frame --ply <object-only.ply> --cams <opencv_cameras.json>
        --out <object.json> [--name valve] [--src_scene NAME] [--noun "red valve"]
Each object: completed object-only PLY in its source scene's COLMAP frame + its frame (object.json: centre, R with
R[:,2] = up, scale). Writes per object a titled grid of 8 orbit views (SH as stored, and SH0 only) + stats.json.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402

O = os.path.join(C.REPO, "output")
ASSETS = {
    "carton": {"src_scene": "usid_carton", "ply": "completion/complete_voxhammer/usid_carton/k1/splice/object_vh.ply",
               "frame": "completion/complete/usid_carton/k1/prep/object.json", "noun": "cardboard box"},
    "bulldozer": {"src_scene": "mip360_kitchen",
                  "ply": "completion/complete_voxhammer/mip360_kitchen_final/k1/splice/object_vh.ply",
                  "frame": "completion/complete/mip360_kitchen_final/k1/prep/object.json", "noun": "yellow LEGO bulldozer"},
    "sunflower": {"src_scene": "usid_sunflower",
                  "ply": "completion/complete_voxhammer/usid_sunflower/k1/splice/object_vh.ply",
                  "frame": "completion/complete/usid_sunflower/k1/prep/object.json", "noun": "vase of sunflowers"},
    "cone": {"src_scene": "usid_cone", "ply": "completion/complete_voxhammer/usid_cone/k1/splice/object_vh.ply",
             "frame": "completion/complete/usid_cone/k1/prep/object.json", "noun": "traffic cone"},
}


def asset(name):
    """An object of the registry above, or (any other dataset or machine) the path of a JSON file:
    {"name": short name of the object, "ply": object-only Gaussian PLY in its source scene's frame,
     "src_scene": name, "noun": words for the object, "centre": [x, y, z], "R": 3x3 with R[:, 2] = the object's
     up, "scale": its size in source units}
    where "frame": <object.json of completion_prepare.py> may replace centre / R / scale. The returned dict always
    has "name" (the registry key, or the JSON's name, default: the PLY's file name)."""
    if name.endswith(".json") and os.path.isfile(name):
        a = json.load(open(name))
        fr = json.load(open(a["frame"])) if a.get("frame") else a
        a.setdefault("name", os.path.splitext(os.path.basename(a["ply"]))[0])
        a.setdefault("src_scene", a["name"])
        a.setdefault("noun", "object")
    else:
        a = dict(ASSETS[name], name=name)
        a["ply"] = os.path.join(O, a["ply"])
        a["frame"] = os.path.join(O, a["frame"])
        fr = json.load(open(a["frame"]))
    a["centre"] = np.array(fr["centre"], np.float64)
    a["R"] = np.array(fr["R"], np.float64)
    a["scale"] = float(fr["scale"])
    return a


def cmd_check(a):
    from insertion.metric_scale import scene_paths
    stats = {}
    for name in a.names:
        A = asset(name)
        g = C.read_gs_ply(A["ply"])
        op = C.sigmoid(g["opacity"][:, 0])
        rest_nz = float(np.mean(np.abs(g["f_rest"]).sum(1) > 0)) if g["f_rest"].shape[1] else 0.0
        _, cams_path, _ = scene_paths(A["src_scene"])
        ref = C.load_cams(cams_path)[0]
        up = A["R"][:, 2]
        cen = A["centre"]
        rad = 0.5 * A["scale"] * 1.6
        W = 512
        rows = []
        for gg, tag in ((g, "stored SH"), (C.to_sh0(g), "SH0 only")):
            m = C.gw_model(gg)
            row = []
            for el in (20.0,):
                for c in C.orbit_cams(cen, up, ref, rad / np.tan(np.arctan(ref["W"] / (2 * ref["fx"]))), el, 8,
                                      W=W, H=int(W * ref["H"] / ref["W"]), start_dir=A["R"][:, 0]):
                    row.append(C.to_u8(C.render(m, c, bg=(1, 1, 1))["rgb"]))
            rows.append(row)
            del m
        C.titled_grid(rows, [f"az {45 * i}" for i in range(8)], os.path.join(a.out, f"{name}_check.jpg"), width=256,
                      row_titles=["stored SH", "SH0 only"])
        stats[name] = {"n": C.gs_len(g), "sh_rest_nonzero_frac": rest_nz, "opaque_frac": float(np.mean(op > 0.5)),
                       "src_scene": A["src_scene"]}
        C.log(name, stats[name])
    C.json_dump(stats, os.path.join(a.out, "stats.json"))


def cmd_sh_test(a):
    """GPU check of the SH rotation: the object moved by its placement similarity and rendered from the camera moved by
    the same similarity must match the original render (full SH); the SH0 version shows what dropping SH loses."""
    import torch
    from insertion.metric_scale import scene_paths
    P = json.load(open(os.path.join(a.place, "placement.json")))
    A = asset(P["asset"])
    g = C.read_gs_ply(A["ply"])
    g["opacity"] = np.clip(np.nan_to_num(g["opacity"], posinf=15, neginf=-15), -15, 15)
    R, s, t = np.array(P["similarity"]["R"]), P["similarity"]["s"], np.array(P["similarity"]["t"])
    g_sh = C.apply_similarity_sh(g, R, s, t)
    g_0 = C.apply_similarity(C.to_sh0(g), R, s, t)
    _, cams_path, _ = scene_paths(A["src_scene"])
    ref = C.load_cams(cams_path)[0]
    cen = A["centre"]
    rad = 0.5 * A["scale"] * 1.6 / np.tan(np.arctan(ref["W"] / (2 * ref["fx"])))
    rows, stats = [], []
    m_src, m_sh, m_0 = C.gw_model(g), C.gw_model(g_sh), C.gw_model(g_0)
    for c in C.orbit_cams(cen, A["R"][:, 2], ref, rad, 25.0, 6, W=512, H=384, start_dir=A["R"][:, 0]):
        c2w = np.linalg.inv(c["w2c"])
        c2 = dict(c)
        M = np.eye(4)
        M[:3, :3] = R @ c2w[:3, :3]
        M[:3, 3] = s * R @ c2w[:3, 3] + t
        c2["w2c"] = np.linalg.inv(M)
        im0 = C.render(m_src, c, bg=(1, 1, 1))["rgb"]
        im1 = C.render(m_sh, c2, bg=(1, 1, 1))["rgb"]
        im2 = C.render(m_0, c2, bg=(1, 1, 1))["rgb"]
        p = lambda x, y: float(-10 * torch.log10(((x - y) ** 2).mean().clamp_min(1e-12)))
        stats.append({"cam": c["name"], "psnr_rotated_sh": p(im0, im1), "psnr_sh0": p(im0, im2)})
        rows.append([C.to_u8(im0), C.to_u8(im1), C.to_u8(im2)])
    C.titled_grid(rows, ["source object, source camera", "moved object, SH rotated", "moved object, SH0 only"],
                  os.path.join(a.out, f"sh_test_{P['asset']}.jpg"), width=300)
    C.json_dump(stats, os.path.join(a.out, f"sh_test_{P['asset']}.json"))
    C.log("sh test", P["asset"], [(round(x["psnr_rotated_sh"], 1), round(x["psnr_sh0"], 1)) for x in stats])


def object_frame(xyz, opacity, up):
    """-> {"centre", "R", "scale"} of an object from its Gaussians: centre = middle of the 1-99 % box of the opaque
    ones, R[:, 2] = up (the other two axes are any pair that completes a right-handed frame), scale = 2.3 x the
    99 % distance from the centre (a little more than the object's diameter, as completion_prepare.py's)."""
    solid = opacity > 0.5
    pts = xyz[solid if solid.sum() >= 10 else np.ones(len(xyz), bool)].astype(np.float64)
    lo, hi = np.percentile(pts, 1, 0), np.percentile(pts, 99, 0)
    centre = (lo + hi) / 2
    up = C.unit(np.asarray(up, np.float64))
    e1 = np.cross(up, np.eye(3)[int(np.argmin(np.abs(up)))])
    e1 = C.unit(e1)
    e2 = np.cross(up, e1)
    radius = float(np.percentile(np.linalg.norm(pts - centre, axis=1), 99))
    return {"centre": centre.tolist(), "R": np.stack([e1, e2, up], 1).tolist(), "scale": 2.3 * radius}


def cmd_frame(a):
    """Write the object JSON of an object-only PLY (numpy only, any env): its frame from the Gaussians, its up from
    the mean camera up of the scene it was cut from."""
    g = C.read_gs_ply(a.ply)
    cams = C.load_cams(a.cams)
    up = C.unit(np.mean([-np.linalg.inv(c["w2c"])[:3, 1] for c in cams], 0))   # OpenCV y points down
    fr = object_frame(g["xyz"], C.sigmoid(g["opacity"][:, 0]), up)
    fr.update(name=a.name or os.path.splitext(os.path.basename(a.ply))[0], ply=os.path.abspath(a.ply),
              src_scene=a.src_scene, noun=a.noun)
    C.json_dump(fr, a.out)
    C.log(f"object JSON {a.out}: {C.gs_len(g)} Gaussians, centre {np.round(fr['centre'], 3).tolist()}, "
          f"up {np.round(up, 3).tolist()}, scale {fr['scale']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("frame", help="object JSON for place.py --asset, from an object-only PLY")
    f.add_argument("--ply", required=True)
    f.add_argument("--cams", required=True, help="opencv_cameras.json of the scene the object was cut from")
    f.add_argument("--out", required=True)
    f.add_argument("--name", default="", help="short name of the object, used in folder names (default: the PLY's file name)")
    f.add_argument("--src_scene", default="object")
    f.add_argument("--noun", default="object", help="two or three words that name the object")
    p = sp.add_parser("check")
    p.add_argument("--out", required=True)
    p.add_argument("--names", nargs="+", default=list(ASSETS))
    q = sp.add_parser("sh_test")
    q.add_argument("--place", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    {"check": cmd_check, "sh_test": cmd_sh_test, "frame": cmd_frame}[a.cmd](a)
