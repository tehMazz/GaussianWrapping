"""INS asset registry + check renders of the candidate objects (the handoff marks their quality UNVERIFIED).

    python gaussian_wrapping/insertion/objects.py check --out output/editing/insertion/_assets   (GW env, GPU)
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
    a = dict(ASSETS[name])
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("check")
    p.add_argument("--out", required=True)
    p.add_argument("--names", nargs="+", default=list(ASSETS))
    q = sp.add_parser("sh_test")
    q.add_argument("--place", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    {"check": cmd_check, "sh_test": cmd_sh_test}[a.cmd](a)
