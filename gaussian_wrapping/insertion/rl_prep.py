"""RL (relighting study, docs/handoff/HANDOFF_RELIGHT.md), step 1: clip folders and VACE requests for an insertion pair.

    # GW env, GPU: render the composite along a camera path -> a clip folder
    python gaussian_wrapping/insertion/rl_prep.py clip --place <pair>/place_sh --out <rl dir>/clip_orbit
        [--path spiral --r0 4.4 --r1 1.5]        (plaza: one turn from far to near; the default is the closed orbit)
    # any env, CPU: a `vace_edit.py pixels` request (every frame but the key is generated)
    python gaussian_wrapping/insertion/rl_prep.py request --clip <clip> --key <relit key.png> --name b2 --init tone

clip folder:
    cameras.json           {"views": the pair's 6 training cameras, "orbit": the path cameras, "closed": bool}
    src/<name>.png         the start render of every path camera (composite, black background)
    rgb/%05d.png, depth/%05d.npy   the same as an 81-frame VACE window (closed path: frame 80 = frame 0)
    aux/orbit/<name>_{objalpha.png,obj_depth.npy,scene_depth.npy,comp_depth.npy}   as render_views.py --aux
    clip.json              per frame: empty-pixel share (alpha < 0.5), near depth, object height in pixels
request (req/<name>/): rgb/ (frame 0 = the key; the others = start renders, or tone-matched ones with --init tone),
    mask/ (frame 0 black = keep, the others white = generate), request.json (out_dir = <clip>/gen/<name>);
    tone/<name>/%05d.png = every start render under the key's global colour grade (the tone-only baseline's targets).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402

FRAMES = 81  # one VACE window (4k + 1)


def spiral_radii(n, r0, r1):
    """n radii from r0 to r1, geometric (equal zoom ratio per frame)."""
    t = np.linspace(0.0, 1.0, n)
    return r0 * (r1 / r0) ** t


def window_index(k, n_cams, closed):
    """camera index of window frame k: a closed path of 80 cameras repeats camera 0 as frame 80."""
    return k % n_cams if closed else k


def fit_tone(src, key, valid=None):
    """3x4 affine colour grade M with key ~ [src, 1] M (least squares over valid pixels). src, key: HxWx3 in [0, 1]."""
    x = src.reshape(-1, 3).astype(np.float64)
    y = key.reshape(-1, 3).astype(np.float64)
    if valid is not None:
        v = valid.reshape(-1)
        x, y = x[v], y[v]
    A = np.concatenate([x, np.ones((len(x), 1))], 1)
    return np.linalg.lstsq(A, y, rcond=None)[0]  # (4, 3)


def apply_tone(img, M):
    x = img.reshape(-1, 3).astype(np.float64)
    out = np.concatenate([x, np.ones((len(x), 1))], 1) @ M
    return np.clip(out, 0, 1).reshape(img.shape).astype(np.float32)


def path_cameras(place, kind="orbit", r0=None, r1=None, wh=(832, 480)):
    """-> (placement, views, path cameras, closed). orbit: render_views' 80-camera closed circle. spiral: 81 cameras,
    one turn, radius r0 -> r1 (same centre, elevation and intrinsics), not closed."""
    from insertion.render_views import cameras
    if kind == "orbit":
        P, views, orbit = cameras(place, 80, 1.0, wh)
        return P, views, orbit, True
    P, views, orbit = cameras(place, FRAMES, 1.0, wh)
    cen = np.array(P["orbit"]["centre"])
    up = C.unit(np.array(P["plane"]["n"]))
    rad = spiral_radii(len(orbit), r0, r1)
    out = []
    for c, r in zip(orbit, rad):
        d = C.unit(C.cam_centre(c) - cen)
        out.append(C.make_cam(C.look_at_w2c(cen + r * d, cen, up), c["fx"], c["fy"], c["W"], c["H"], name=c["name"]))
    return P, views, out, False


def cmd_clip(a):
    import torch
    from insertion.render_views import cam_json
    P, views, cams, closed = path_cameras(a.place, a.path, a.r0, a.r1)
    for sub in ("src", "rgb", "depth", os.path.join("aux", "orbit")):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    C.json_dump({"views": [cam_json(c) for c in views], "orbit": [cam_json(c) for c in cams], "closed": closed},
                os.path.join(a.out, "cameras.json"))
    rend = {}
    for tag, ply in (("comp", os.path.join(a.place, "composite.ply")),
                     ("obj", os.path.join(a.place, "object_placed.ply")), ("scene", P["target_ply"])):
        m = C.gw_model(C.read_gs_ply(ply))
        rend[tag] = []
        for c in cams:
            r = C.render(m, c, depth=True)
            rend[tag].append((C.to_u8(r["rgb"]), r["alpha"].cpu().numpy(), r["depth"].cpu().numpy()))
        del m
        torch.cuda.empty_cache()
        C.log("rendered", tag, len(cams), "cameras")
    stats = []
    ad = os.path.join(a.out, "aux", "orbit")
    for i, c in enumerate(cams):
        rgb, al, z = rend["comp"][i]
        C.save_png(os.path.join(a.out, "src", c["name"] + ".png"), rgb)
        C.save_png(os.path.join(ad, c["name"] + "_objalpha.png"), C.to_u8(rend["obj"][i][1]))
        np.save(os.path.join(ad, c["name"] + "_obj_depth.npy"), rend["obj"][i][2])
        np.save(os.path.join(ad, c["name"] + "_scene_depth.npy"), rend["scene"][i][2])
        np.save(os.path.join(ad, c["name"] + "_comp_depth.npy"), z)
        rows = np.where((rend["obj"][i][1] > 0.5).any(1))[0]
        stats.append({"name": c["name"], "empty_share": float((al < 0.5).mean()),
                      "near_depth_p1": float(np.percentile(z[z > 0], 1)) if (z > 0).any() else 0.0,
                      "object_height_px": int(rows.max() - rows.min() + 1) if len(rows) else 0})
    n = len(cams)
    for k in range(FRAMES):
        i = window_index(k, n, closed)
        C.save_png(os.path.join(a.out, "rgb", f"{k:05d}.png"), rend["comp"][i][0])
        np.save(os.path.join(a.out, "depth", f"{k:05d}.npy"), rend["comp"][i][2].astype(np.float32))
    es = np.array([s["empty_share"] for s in stats])
    oh = np.array([s["object_height_px"] for s in stats])
    C.json_dump({"place": os.path.abspath(a.place), "path": a.path, "closed": closed, "frames": FRAMES, "cameras": n,
                 "width": cams[0]["W"], "height": cams[0]["H"], "empty_share_mean": float(es.mean()),
                 "empty_share_max": float(es.max()), "object_height_px_min": int(oh.min()),
                 "object_height_px_max": int(oh.max()), "per_frame": stats}, os.path.join(a.out, "clip.json"))
    pick = list(range(0, n, max(1, n // 6)))[:6]
    C.titled_grid([[rend["comp"][i][0] for i in pick]], [f"{cams[i]['name']} (empty {es[i]:.2f})" for i in pick],
                  os.path.join(a.out, "clip_grid.jpg"), width=300)
    C.log(f"clip {a.out}: {n} cameras ({'closed' if closed else 'open'} {a.path}), empty pixels mean {es.mean():.3f} "
          f"max {es.max():.3f}, object height {oh.min()}-{oh.max()} px, near depth (1st pct) min "
          f"{min(s['near_depth_p1'] for s in stats):.2f}")


def cmd_request(a):
    from beags import vse_masks as vm
    cj = json.load(open(os.path.join(a.clip, "cameras.json")))
    cams, closed = cj["orbit"], cj["closed"]
    n = len(cams)
    W, H = cams[0]["W"], cams[0]["H"]
    rd = os.path.join(a.clip, "req", a.name)
    for sub in ("rgb", "mask"):
        os.makedirs(os.path.join(rd, sub), exist_ok=True)
    src = [C.load_rgb(os.path.join(a.clip, "rgb", f"{k:05d}.png")) for k in range(FRAMES)]
    key = C.load_rgb(a.key, (W, H))
    frames = src
    if a.init == "tone":
        valid = np.load(os.path.join(a.clip, "depth", "00000.npy")) > 0
        M = fit_tone(src[0].astype(np.float32) / 255, key.astype(np.float32) / 255, valid)
        frames = [C.to_u8(apply_tone(s.astype(np.float32) / 255, M)) for s in src]
        td = os.path.join(a.clip, "tone", a.name)
        for k, f in enumerate(frames):
            C.save_png(os.path.join(td, f"{k:05d}.png"), f)
        C.json_dump({"key": os.path.abspath(a.key), "affine_4x3": M}, os.path.join(td, "tone.json"))
    for k in range(FRAMES):
        is_key = k == 0 or (closed and k == FRAMES - 1)  # a closed path ends on the key's camera: start from the key
        C.save_png(os.path.join(rd, "rgb", f"{k:05d}.png"), key if is_key else frames[k])
        # frame 0 is kept; the last frame is generated too (the mask channel of the last latent reads frame 79)
        C.save_png(os.path.join(rd, "mask", f"{k:05d}.png"), np.full((H, W), 0 if k == 0 else 255, np.uint8))
    req = vm.vace_request(FRAMES, FRAMES, W, H, os.path.join(rd, "rgb"), os.path.join(rd, "mask"),
                          os.path.join(a.clip, "depth"), a.key, a.hole, os.path.join(a.clip, "gen", a.name), [])
    vm.write_request(os.path.join(rd, "request.json"), "vace", req)
    C.log(f"request {rd}/request.json: key {a.key}, init {a.init}, hole {a.hole} -> {req['out_dir']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clip")
    c.add_argument("--place", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--path", choices=["orbit", "spiral"], default="orbit")
    c.add_argument("--r0", type=float, default=4.4)
    c.add_argument("--r1", type=float, default=1.5)
    r = sub.add_parser("request")
    r.add_argument("--clip", required=True)
    r.add_argument("--key", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--init", choices=["src", "tone"], default="src")
    r.add_argument("--hole", choices=["grey", "depth"], default="depth")
    a = ap.parse_args()
    {"clip": cmd_clip, "request": cmd_request}[a.cmd](a)


if __name__ == "__main__":
    main()
