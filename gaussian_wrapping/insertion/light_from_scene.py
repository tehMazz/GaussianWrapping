"""INS arm PB-S, step 1: estimate the scene's light from the REAL shadow of an object already in the target scene.

    python gaussian_wrapping/insertion/light_from_scene.py --place <pair>/place --label 1 --out <pair>/pbs   (GW env, GPU)

The target scene's own labelled object k (export_beags/label_<k>.ply) casts a real shadow on the support plane.
Model (same as QL): ground colour = local albedo x (1 - k_amb AO(x) - k_sun (1 - T_sun(x, d))), with AO and T
ray-marched through object k's opacity grid. Observed darkening r(x) = luminance of each ground Gaussian near k divided
by the median luminance of ground Gaussians in a far ring (local albedo; robust to the pavement pattern by medians).
For every sun direction on a grid (elevation 10-85 deg x 36 azimuths), (k_amb, k_sun) >= 0 by least squares on the
Gaussians of the annulus [0.9, 3] x k's footprint radius; best direction refined on a finer grid. Writes light.json
(sun direction in world and plane frames, k_sun, k_amb, residuals) and fit.jpg (observed vs predicted darkening on
the plane, top view).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402
from insertion.relight_pb import occupancy_grid, blocked_fraction  # noqa: E402


def lum(g):
    return C.sh0_rgb(g).clip(0, 1) @ np.array([0.2126, 0.7152, 0.0722])


def nnls2(A, b):
    """min ||c + A x - b||, x >= 0 (2 unknowns, enumerate the active sets), c free: the offset absorbs the local
    albedo mismatch, so only the spatial pattern of the darkening has to come from the light. Returns (rss, x, c)."""
    best = (np.inf, np.zeros(2), 0.0)
    for act in ([0, 1], [0], [1], []):
        x = np.zeros(2)
        M = np.concatenate([np.ones((len(b), 1)), A[:, act]], 1)
        sol = np.linalg.lstsq(M, b, rcond=None)[0]
        if (sol[1:] < 0).any():
            continue
        x[act] = sol[1:]
        r = float(np.sum((sol[0] + A @ x - b) ** 2))
        if r < best[0]:
            best = (r, x, float(sol[0]))
    return best


def main(a):
    import torch
    P = json.load(open(os.path.join(a.place, "placement.json")))
    os.makedirs(a.out, exist_ok=True)
    n, d = np.array(P["plane"]["n"]), float(P["plane"]["d"])
    e1, e2 = np.array(P["plane"]["e1"]), np.array(P["plane"]["e2"])
    exp_dir = os.path.dirname(P["target_ply"])
    gk = C.read_gs_ply(os.path.join(exp_dir, f"label_{a.label}.ply"))
    g0 = C.read_gs_ply(os.path.join(exp_dir, "label_0.ply"))
    opk = C.sigmoid(gk["opacity"][:, 0])
    xk = gk["xyz"][opk > 0.5].astype(np.float64)
    hk = xk @ n + d
    on = (hk > -0.02 * np.ptp(hk))
    xk = xk[on]
    base = np.median(xk, 0) - (np.median(xk, 0) @ n + d) * n
    rel = xk - base
    uv = np.stack([rel @ e1, rel @ e2], 1)
    rk = float(np.percentile(np.linalg.norm(uv, axis=1), 98))
    Hk = float(np.percentile(xk @ n + d, 99))
    C.log(f"existing object {a.label}: footprint radius {rk:.3f}, height {Hk:.3f}, base {np.round(base, 3)}")
    # ground Gaussians of label 0 near the plane
    op0 = C.sigmoid(g0["opacity"][:, 0])
    x0 = g0["xyz"].astype(np.float64)
    h0 = x0 @ n + d
    r0 = x0 - base
    hor = np.linalg.norm(np.stack([r0 @ e1, r0 @ e2], 1), axis=1)
    ground = (op0 > 0.5) & (np.abs(h0) < a.band_h * Hk)
    ann = ground & (hor > a.r_in * rk) & (hor < a.r_out * rk)
    far = ground & (hor > a.r_far0 * rk) & (hor < a.r_far1 * rk)
    L0 = lum(C.gs_subset(g0, far))
    alb = float(np.median(L0))
    Lann = lum(C.gs_subset(g0, ann))
    # robust: per-Gaussian ratio, then median over small plane cells (removes the pavement pattern noise)
    r_obs = Lann / alb
    Pa = x0[ann]
    cell = a.cell * rk
    ua, va = (Pa - base) @ e1, (Pa - base) @ e2
    key = (np.floor(ua / cell).astype(int) * 100003 + np.floor(va / cell).astype(int))
    uniq, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv)
    order = np.argsort(inv, kind="stable")
    splits = np.cumsum(cnt)[:-1]
    med = np.array([np.median(x) for x in np.split(r_obs[order], splits)])
    rep = order[np.r_[0, splits]]
    ok = cnt >= 3
    Pc = Pa[rep][ok]
    rc = med[ok]
    C.log(f"albedo lum {alb:.3f} from {int(far.sum())} far ground Gaussians; {len(Pc)} annulus cells, "
          f"observed darkening median {np.median(1 - rc):.3f}, p90 {np.percentile(1 - rc, 90):.3f}")
    gko = C.gs_subset(gk, opk > 0.3)
    Gt, lo, hi = occupancy_grid(gko)
    kf = np.arange(256) + 0.5
    ph, ct = np.pi * (1 + 5 ** 0.5) * kf, kf / 256
    st = np.sqrt(1 - ct ** 2)
    B = np.stack([e1, e2, n], 1)
    Dh = np.stack([st * np.cos(ph), st * np.sin(ph), ct], 1) @ B.T
    ao = blocked_fraction(Pc, n, Dh, ct, Gt, lo, hi)

    def sun_occ(el, az):
        dd = B @ np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        jit = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
        occ = 0
        for j in jit:
            e_, a_ = el + 0.03 * j[0], az + 0.03 * j[1]
            dj = B @ np.array([math.cos(e_) * math.cos(a_), math.cos(e_) * math.sin(a_), math.sin(e_)])
            occ = occ + blocked_fraction(Pc, n, dj[None], np.ones(1), Gt, lo, hi)
        return occ / len(jit), dd

    y = 1 - rc
    res = []
    for el in np.radians(np.arange(10, 86, 7.5)):
        for az in np.radians(np.arange(0, 360, 10)):
            s, _ = sun_occ(el, az)
            r2, x, _c = nnls2(np.stack([ao, s], 1), y)
            res.append((r2, el, az, x))
    res.sort(key=lambda t: t[0])
    r2, el0, az0, x0_ = res[0]
    for el in el0 + np.radians(np.arange(-6, 6.1, 2)):
        for az in az0 + np.radians(np.arange(-8, 8.1, 2)):
            s, _ = sun_occ(el, az)
            r2b, x, _c = nnls2(np.stack([ao, s], 1), y)
            if r2b < r2:
                r2, el0, az0, x0_ = r2b, el, az, x
    s_best, dbest = sun_occ(el0, az0)
    r2_amb, x_amb, _c = nnls2(np.stack([ao, np.zeros_like(ao)], 1), y)
    _r, _x, c_best = nnls2(np.stack([ao, s_best], 1), y)
    tot = float(np.sum((y - y.mean()) ** 2))
    out = {"label": a.label, "sun_elevation_deg": math.degrees(el0), "sun_azimuth_deg": math.degrees(az0) % 360,
           "sun_dir_world": dbest, "k_amb": float(x0_[0]), "k_sun": float(x0_[1]),
           "r2_explained": 1 - r2 / max(tot, 1e-12), "offset": c_best,
           "usable": bool(1 - r2 / max(tot, 1e-12) >= a.min_explained), "r2_explained_ambient_only": 1 - r2_amb / max(tot, 1e-12),
           "n_cells": int(len(Pc)), "albedo_lum": alb, "footprint_radius": rk, "height": Hk,
           "second_best": [(math.degrees(t[1]), math.degrees(t[2]) % 360, t[0]) for t in res[1:4]]}
    C.json_dump(out, os.path.join(a.out, "light.json"))
    C.log(f"scene light: elevation {out['sun_elevation_deg']:.1f}, azimuth {out['sun_azimuth_deg']:.1f}, k_sun "
          f"{out['k_sun']:.3f}, k_amb {out['k_amb']:.3f}; explained {out['r2_explained']:.2f} "
          f"(ambient only {out['r2_explained_ambient_only']:.2f})")
    # top view: observed vs predicted darkening
    pred = c_best + x0_[0] * ao + x0_[1] * s_best
    Rv = a.r_out * rk
    S = 240
    imgs = []
    for val in (y, pred):
        im = np.full((S, S), np.nan)
        ui = ((((Pc - base) @ e1) / Rv + 1) / 2 * (S - 1)).astype(int).clip(0, S - 1)
        vi = ((((Pc - base) @ e2) / Rv + 1) / 2 * (S - 1)).astype(int).clip(0, S - 1)
        im[vi, ui] = val
        from scipy.ndimage import grey_dilation
        v = np.nan_to_num(im, nan=0.0)
        v = grey_dilation(v, size=(5, 5))
        imgs.append(np.stack([np.clip(v / 0.5, 0, 1)] * 3, -1))
    C.titled_grid([[C.to_u8(i) for i in imgs]], ["observed darkening (top view)", "fitted light: predicted"],
                  os.path.join(a.out, "fit.jpg"), width=320)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", required=True)
    ap.add_argument("--label", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band_h", type=float, default=0.06, help="ground band, x object height")
    ap.add_argument("--r_in", type=float, default=0.9)
    ap.add_argument("--r_out", type=float, default=3.0)
    ap.add_argument("--r_far0", type=float, default=3.5)
    ap.add_argument("--r_far1", type=float, default=6.0)
    ap.add_argument("--cell", type=float, default=0.08, help="median cell size, x footprint radius")
    ap.add_argument("--min_explained", type=float, default=0.15)
    main(ap.parse_args())
