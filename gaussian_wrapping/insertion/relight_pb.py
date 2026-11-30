"""INS arm PB: physically based harmonization, training-free (GW env, GPU, ~1 min).

    python gaussian_wrapping/insertion/relight_pb.py --place <pair>/place --out <pair>/pb [--sun_boost auto]

1. Light probes: a 6-face cubemap rendered from each 3DGS scene at the object's middle: in the SOURCE scene with
   the object removed (export_beags/label_0.ply; the never-seen footprint below it is filled from the ring around
   it, in both probes) and in the TARGET scene (without the object). Pixels are taken as sRGB and linearised.
   Optional sun: clipped pixels (luminance > 0.97) covering < 3 % of the sphere in the upper hemisphere get
   x --sun_boost (LDR probes clip the sun; auto = 6 when such a patch exists, else 1).
2. Object relight (TranSplat-style irradiance ratio): per Gaussian normal n (shortest axis, flipped outward from
   the object centre; round Gaussians use the direction from the centre), E(n) = order-2 SH irradiance of the probe
   (Ramamoorthi & Hanrahan). colour_lin *= clamp(E_target(n) / E_source(R^T n), 1/4, 4), per channel. The ratio
   keeps the object's own baked shading (ambient occlusion, texture) and only swaps the light it was captured in.
3. Contact shadow (shadow catcher on the existing scene Gaussians, DiPIR / D3DR-style darkening): for scene
   Gaussians near the footprint (within --shadow_radius x footprint radius, within the plane band), the fraction of
   probe light (cosine-weighted over the upper hemisphere of the plane normal) that the object's occupancy blocks:
   rays through a 64^3 opacity grid of the object. colour_lin *= 1 - blocked (SH rest scaled the same).
Writes object_pb.ply, composite_pb.ply, probes.jpg (cubemap crosses), pb.json.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402
from insertion.metric_scale import scene_paths  # noqa: E402

FACES = [  # (forward, up) in a local frame whose z = world up
    ((1, 0, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)),
    ((0, 0, 1), (0, -1, 0)), ((0, 0, -1), (0, 1, 0))]


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def cubemap(m, centre, basis, res=96):
    """render 6 faces (90 deg) at centre; returns directions (N,3 world) , radiance (N,3 sRGB), solid angles (N,)."""
    dirs, cols, sa, alph = [], [], [], []
    f = res / 2.0
    u = (np.arange(res) + 0.5 - res / 2) / f
    uu, vv = np.meshgrid(u, u)
    dw = 1.0 / (1 + uu ** 2 + vv ** 2) ** 1.5 * (2.0 / res) ** 2  # solid angle of a cube texel
    faces = []
    for fw, up in FACES:
        fw_w = basis @ np.array(fw, float)
        up_w = basis @ np.array(up, float)
        w2c = C.look_at_w2c(centre, centre + fw_w, up_w)
        c = C.make_cam(w2c, f, f, res, res)
        r = C.render(m, c, bg=(0, 0, 0))
        rgb = r["rgb"].permute(1, 2, 0).cpu().numpy()
        al = r["alpha"].cpu().numpy()
        rgb = rgb / np.clip(al[..., None], 1e-3, None) * (al[..., None] > 0.05)  # un-premultiply (black bg)
        Rc = np.linalg.inv(w2c)[:3, :3]
        d = np.stack([uu, vv, np.ones_like(uu)], -1) @ Rc.T
        dirs.append(C.unit(d.reshape(-1, 3)))
        cols.append(rgb.reshape(-1, 3))
        sa.append(dw.reshape(-1))
        alph.append(al.reshape(-1))
        faces.append(np.clip(rgb, 0, 1))
    return np.concatenate(dirs), np.concatenate(cols), np.concatenate(sa), faces, np.concatenate(alph)


def fill_unseen(dirs, lin, alpha, up, thr=0.5):
    """directions the capture never saw render transparent (black): fill them with the solid-angle mean of the seen
    pixels of the same hemisphere (above / below the horizon), so a missing ceiling does not read as darkness."""
    out = lin.copy()
    seen = alpha >= thr
    for side in (dirs @ up >= 0, dirs @ up < 0):
        ok = side & seen
        if ok.any():
            out[side & ~seen] = lin[ok].mean(0)
    return out, float(1 - seen.mean())


def fill_footprint(dirs, lin, up, cone_deg=35.0, ring_deg=60.0):
    """replace the never-seen patch straight below the object by the median of the ring around it."""
    down = -(dirs @ up)
    th = np.degrees(np.arccos(np.clip(down, -1, 1)))
    cone = th < cone_deg
    ring = (th >= cone_deg) & (th < ring_deg)
    out = lin.copy()
    if ring.any():
        out[cone] = np.median(lin[ring], 0)
    return out


def sh9(d):
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    return np.stack([0.282095 * np.ones_like(x), 0.488603 * y, 0.488603 * z, 0.488603 * x, 1.092548 * x * y,
                     1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y)], 1)


def sh_project(dirs, lin, sa):
    return sh9(dirs).T @ (lin * sa[:, None])  # (9,3)


def irradiance(L, n):
    A = np.array([math.pi, 2 * math.pi / 3, 2 * math.pi / 3, 2 * math.pi / 3] + [math.pi / 4] * 5)
    return np.clip((sh9(n) * A) @ L, 1e-4, None)  # (N,3)


def gaussian_normals(g, centre):
    sc = np.exp(g["scale"])
    R = C.quat_to_mat(g["rot"].astype(np.float64))
    k = np.argmin(sc, 1)
    n = R[np.arange(len(k)), :, k]
    out = C.unit(g["xyz"].astype(np.float64) - centre)
    srt = np.sort(sc, 1)
    flat = srt[:, 0] < 0.5 * srt[:, 1]
    n = n * np.sign(np.sum(n * out, 1, keepdims=True) + 1e-9)
    return np.where(flat[:, None], n, out)


def sun_boost(dirs, srgb, sa, up, boost):
    lum = srgb @ np.array([0.2126, 0.7152, 0.0722])
    hot = (lum > 0.97) & (dirs @ up > 0.05)
    frac = sa[hot].sum() / (4 * math.pi)
    if boost == "auto":
        b = 6.0 if 0 < frac < 0.03 else 1.0
    else:
        b = float(boost)
    w = np.ones(len(dirs))
    w[hot] = b
    return w, float(frac), b


def occupancy_grid(obj, res=64, pad=0.05):
    import torch
    xyz = obj["xyz"].astype(np.float64)
    op = C.sigmoid(obj["opacity"][:, 0])
    lo, hi = xyz.min(0), xyz.max(0)
    ext = hi - lo
    lo, hi = lo - pad * ext, hi + pad * ext
    vox = (hi - lo) / res
    ijk = np.clip(((xyz - lo) / vox).astype(int), 0, res - 1)
    G = np.zeros((res, res, res), np.float32)
    np.maximum.at(G, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), op.astype(np.float32))
    Gt = torch.tensor(G, device="cuda")[None, None]
    Gt = torch.nn.functional.max_pool3d(Gt, 3, 1, 1)  # close the gaps between centres
    return Gt, lo, hi


def blocked_fraction(P, n, dirs_w, Lw, Gt, lo, hi, n_steps=96):
    """per point: fraction of cosine-weighted probe light blocked by the object. dirs_w: (K,3) upper hemisphere of n."""
    import torch
    dev = "cuda"
    Pt = torch.tensor(P, dtype=torch.float32, device=dev)
    D = torch.tensor(dirs_w, dtype=torch.float32, device=dev)
    lo_t = torch.tensor(lo, dtype=torch.float32, device=dev)
    hi_t = torch.tensor(hi, dtype=torch.float32, device=dev)
    w = torch.tensor(Lw, dtype=torch.float32, device=dev)  # (K,) luminance x cos x solid angle
    tmax = float(np.linalg.norm(hi - lo)) * 1.5
    out = []
    for i in range(0, len(Pt), 256):
        p = Pt[i:i + 256]  # (B,3)
        ts = torch.linspace(0.0, tmax, n_steps, device=dev)[1:]
        X = p[:, None, None, :] + D[None, :, None, :] * ts[None, None, :, None]  # (B,K,S,3)
        u = (X - lo_t) / (hi_t - lo_t) * 2 - 1
        grid = u[..., [2, 1, 0]].reshape(1, -1, 1, 1, 3)
        a = torch.nn.functional.grid_sample(Gt, grid, align_corners=False, padding_mode="zeros").reshape(X.shape[:3])
        a = a.clamp(0, 0.95) * (1.0 - math.exp(-1.0))  # per-step opacity of a filled voxel
        T = torch.prod(1 - a, dim=2)  # (B,K)
        out.append(((1 - T) * w[None]).sum(1) / w.sum())
    return torch.cat(out).cpu().numpy()


def recolour(g, rows, factor_lin):
    """Scale the full SH radiance of `rows` (base colour AND view-dependent bands, every view alike) by the sRGB-domain
    factor f = factor_lin^(1/2.2) per channel: colour(view)' = f * colour(view), i.e. dc' = (f (C0 dc + 0.5) - 0.5) / C0
    and rest' = f rest. Scaling the base colour in linear light but the bands by another factor made glossy surfaces
    (LERF table) BRIGHTER where the bands are negative."""
    out = {k: v.copy() for k, v in g.items()}
    f = np.clip(np.asarray(factor_lin, np.float64), 1e-4, None) ** (1 / 2.2)  # (N, 3)
    c = g["f_dc"][rows].astype(np.float64) * C.SH_C0 + 0.5
    out["f_dc"][rows] = ((f * c - 0.5) / C.SH_C0).astype(np.float32)
    if g["f_rest"].shape[1]:
        k = g["f_rest"].shape[1] // 3  # channel-major (3, k)
        fr = g["f_rest"][rows].reshape(-1, 3, k) * f[:, :, None]
        out["f_rest"][rows] = fr.reshape(-1, 3 * k).astype(np.float32)
    return out

def main(a):
    P = json.load(open(os.path.join(a.place, "placement.json")))
    os.makedirs(a.out, exist_ok=True)
    n_up = np.array(P["plane"]["n"])
    e1 = np.array(P["plane"]["e1"])
    e2 = np.array(P["plane"]["e2"])
    basis_t = np.stack([e1, e2, n_up], 1)
    mid_t = np.array(P["orbit"]["centre"])
    R, s, t = np.array(P["similarity"]["R"]), P["similarity"]["s"], np.array(P["similarity"]["t"])
    mid_s = R.T @ (mid_t - t) / s  # the same point in the source frame
    basis_s = R.T @ basis_t
    # ---- probes
    src_ply = os.path.join(C.REPO, "output/recon/gw_beags_final", P["src_scene"], "export_beags/label_0.ply")
    tgt_ply = P["target_ply"]
    probes = {}
    for name, ply, cen, B in (("source", src_ply, mid_s, basis_s), ("target", tgt_ply, mid_t, basis_t)):
        # the rasterizer culls Gaussians nearer than 0.2 units to the camera: scale the scene up x10 around the probe
        # centre (directions and radiance unchanged), so a probe 0.14 units above the floor still sees the floor
        g = C.read_gs_ply(ply)
        kz = 10.0
        g["xyz"] = (cen + kz * (g["xyz"].astype(np.float64) - cen)).astype(np.float32)
        g["scale"] = g["scale"] + np.float32(np.log(kz))
        m = C.gw_model(g)
        d, col, sa, faces, al = cubemap(m, cen, B, res=a.res)
        del m
        up_w = B[:, 2]
        lin, unseen = fill_unseen(d, srgb_to_lin(np.clip(col, 0, 1)), al, up_w)
        lin = fill_footprint(d, lin, up_w)
        w, frac, b = sun_boost(d, col, sa, up_w, a.sun_boost)
        lin = lin * w[:, None]
        probes[name] = {"dirs": d, "lin": lin, "sa": sa, "L": sh_project(d, lin, sa), "sun_frac": frac, "boost": b,
                        "faces": faces, "up": up_w, "unseen": unseen}
        C.log(f"probe {name}: mean radiance {lin.mean(0).round(3)}, unseen {unseen:.3f}, sun patch {frac:.4f} -> boost {b}")
    # probe sheet: 6 faces per probe
    C.titled_grid([[C.to_u8(f) for f in probes[k]["faces"]] for k in ("source", "target")],
                  ["+e1", "-e1", "+e2", "-e2", "up", "down"], os.path.join(a.out, "probes.jpg"), width=160,
                  row_titles=["source probe", "target probe"])
    # ---- object relight
    obj = C.read_gs_ply(os.path.join(a.place, "object_placed.ply"))
    nrm_t = gaussian_normals(obj, mid_t)
    E_t = irradiance(probes["target"]["L"], nrm_t)
    E_s = irradiance(probes["source"]["L"], nrm_t @ R)  # R^T n, row form
    ratio = np.clip(E_t / E_s, 1 / 4, 4) ** a.strength
    lum_w = np.array([0.2126, 0.7152, 0.0722])
    rl = (ratio @ lum_w)[:, None]
    ratio = rl * (ratio / rl) ** a.chroma  # keep the brightness change, damp the tint change
    # faint Gaussians (completion leftovers around the base) would light up as a visible patch under a x3 gain: they
    # take the median ratio, and every ratio stays within [0.4, 2.5]
    faint = C.sigmoid(np.clip(obj["opacity"][:, 0], -15, 15)) < 0.3
    ratio[faint] = np.median(ratio[~faint], 0)
    ratio = np.clip(ratio, 0.4, 2.5)
    obj_pb = recolour(obj, np.arange(C.gs_len(obj)), ratio)
    C.log(f"object ratio: median {np.median(ratio, 0).round(3)}, p5 {np.percentile(ratio, 5, 0).round(3)}, "
          f"p95 {np.percentile(ratio, 95, 0).round(3)}")
    # ---- shadow catcher on scene Gaussians near the footprint
    gt = C.read_gs_ply(tgt_ply)
    base = np.array(P["base"])
    rel = gt["xyz"].astype(np.float64) - base
    h = rel @ n_up
    hor = np.linalg.norm(rel - np.outer(h, n_up), axis=1)
    rf = P["footprint_radius"] * P["similarity"]["s"] / P["similarity"]["s"]  # already in target units
    band = (hor < a.shadow_radius * rf) & (h > -0.15 * P["height_target_units"]) & \
           (h < a.band_height * P["height_target_units"])
    rows = np.where(band)[0]
    # hemisphere directions around the plane normal, weighted by the target probe luminance x cos x solid angle
    pr = probes["target"]
    # coarse directions: average-pool each face res -> a.shadow_res (all of the hemisphere is tested)
    f = a.res // a.shadow_res
    def pool(x):
        x = x.reshape(6, a.res, a.res, -1)
        return x.reshape(6, a.shadow_res, f, a.shadow_res, f, -1).mean((2, 4)).reshape(-1, x.shape[-1])
    Dc = C.unit(pool(pr["dirs"]))
    lin_c = pool(pr["lin"])
    sa_c = pool(pr["sa"][:, None])[:, 0] * f * f
    up_side = Dc @ n_up > 0.0
    D = Dc[up_side]
    lum = lin_c[up_side] @ np.array([0.2126, 0.7152, 0.0722])
    Lw = lum * (D @ n_up) * sa_c[up_side]
    k = np.arange(len(D))
    Gt, lo, hi = occupancy_grid(obj)
    blk = blocked_fraction(gt["xyz"][rows].astype(np.float64), n_up, D[k], Lw[k], Gt, lo, hi)
    # light the top-K miss: rescale to the full hemisphere weight
    frac_k = Lw[k].sum() / Lw.sum()
    blk = blk * frac_k
    if a.light:  # PB-S: the light measured on the scene's own shadow (light_from_scene.py) replaces the probe shadow
        L = json.load(open(a.light))
        kf = np.arange(256) + 0.5
        ph, ct = np.pi * (1 + 5 ** 0.5) * kf, kf / 256
        st = np.sqrt(1 - ct ** 2)
        Bm = np.stack([e1, e2, n_up], 1)
        Dh = np.stack([st * np.cos(ph), st * np.sin(ph), ct], 1) @ Bm.T
        Pr = gt["xyz"][rows].astype(np.float64)
        ao = blocked_fraction(Pr, n_up, Dh, ct, Gt, lo, hi)
        el, az = math.radians(L["sun_elevation_deg"]), math.radians(L["sun_azimuth_deg"])
        occ = 0
        for j in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            e_, a_ = el + 0.03 * j[0], az + 0.03 * j[1]
            dj = Bm @ np.array([math.cos(e_) * math.cos(a_), math.cos(e_) * math.sin(a_), math.sin(e_)])
            occ = occ + blocked_fraction(Pr, n_up, dj[None], np.ones(1), Gt, lo, hi) / 5
        blk = L["k_amb"] * ao + L["k_sun"] * occ
        C.log(f"PB-S shadow from the scene light: k_amb {L['k_amb']:.3f}, k_sun {L['k_sun']:.3f}, "
              f"elevation {L['sun_elevation_deg']:.1f}, azimuth {L['sun_azimuth_deg']:.1f}; blocked max {blk.max():.3f}")
    # fade the shadow over the outer 30 % of the band radius (a hard cut drew a visible edge under broad area light)
    Rb = a.shadow_radius * rf
    blk = blk * np.clip((Rb - hor[rows]) / (0.3 * Rb), 0, 1)
    fac = np.clip(1 - a.shadow_strength * blk, 0.05, 1)[:, None].repeat(3, 1)
    comp = recolour(gt, rows, fac)
    C.log(f"shadow: {len(rows)} scene Gaussians in the band, blocked mean {blk.mean():.3f}, max {blk.max():.3f}, "
          f"{len(D)} directions")
    C.write_gs_ply(os.path.join(a.out, "object_pb.ply"), obj_pb)
    C.write_gs_ply(os.path.join(a.out, "composite_pb.ply"), C.gs_concat([comp, obj_pb]))
    # also the parts alone (ablation): relight only / shadow only
    if a.ablations:
        C.write_gs_ply(os.path.join(a.out, "composite_relight_only.ply"), C.gs_concat([gt, obj_pb]))
        C.write_gs_ply(os.path.join(a.out, "composite_shadow_only.ply"), C.gs_concat([comp, obj]))
    # dominant light direction of the target probe: the first-order SH vector of its luminance (sh9 order y, z, x)
    Ll = probes["target"]["L"] @ np.array([0.2126, 0.7152, 0.0722])
    dom = np.array([Ll[3], Ll[1], Ll[2]])
    directionality = float(np.linalg.norm(dom) / max(abs(Ll[0]), 1e-9))
    dom = dom / max(np.linalg.norm(dom), 1e-12)
    dl = np.array([dom @ e1, dom @ e2, dom @ n_up])
    dom_el = math.degrees(math.asin(np.clip(dl[2], -1, 1)))
    dom_az = math.degrees(math.atan2(dl[1], dl[0])) % 360
    C.log(f"target probe dominant light: elevation {dom_el:.1f}, azimuth {dom_az:.1f}, directionality {directionality:.3f}")
    C.json_dump({"dominant_dir_world": dom, "dominant_elevation_deg": dom_el, "dominant_azimuth_deg": dom_az,
                 "directionality": directionality,
                 "probes": {k: {"sun_frac": v["sun_frac"], "boost": v["boost"], "mean_lin": v["lin"].mean(0)}
                            for k, v in probes.items()},
                 "ratio_median": np.median(ratio, 0), "shadow_rows": int(len(rows)), "blocked_mean": float(blk.mean()),
                 "blocked_max": float(blk.max()), "args": vars(a)}, os.path.join(a.out, "pb.json"))
    C.log("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=96)
    ap.add_argument("--sun_boost", default="1", help="x on clipped sky pixels; auto = 6 for a small clipped patch")
    ap.add_argument("--strength", type=float, default=1.0, help="exponent on the irradiance ratio")
    ap.add_argument("--shadow_radius", type=float, default=2.0, help="x footprint radius")
    ap.add_argument("--band_height", type=float, default=0.12, help="x object height above the plane")
    ap.add_argument("--shadow_strength", type=float, default=1.0)
    ap.add_argument("--shadow_res", type=int, default=16, help="directions per cube face edge for the shadow")
    ap.add_argument("--chroma", type=float, default=0.5, help="exponent on the tint part of the ratio (0: grey)")
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--light", default=None, help="light_from_scene.py light.json (PB-S)")
    main(ap.parse_args())
