"""INS automatic placement (no human input): where, how big, which way, on what, without collision.

    python gaussian_wrapping/insertion/place.py --target mip360_bonsai --asset carton --scale_json <_scale/scale.json>
        --out output/editing/insertion/<pair>/place          (numpy only: runs on the login node)
    # a scene or an object outside the Leonardo registry (BakerH VM): JSON files instead of names, and a manual scale
    python gaussian_wrapping/insertion/place.py --target <scene.json> --asset <object.json> --scale 1.0 --out <dir>
        scene.json  = metric_scale.scene_json's format, object.json = objects.asset's format

Steps (all in the target's COLMAP frame):
 1. up prior = mean camera up; scene focus L = point closest to all optical axes.
 2. support planes: iterative RANSAC on opaque surface Gaussians near L, normals within --max_tilt of up; each plane
    is refit by least squares on its inliers.
 3. per plane a 2D grid: a cell is SUPPORT when it holds plane inliers, BLOCKED when opaque Gaussians sit above the
    plane in it (between --clear_lo and the object's height x 1.15).
 4. scale = metric: object size in metres (source scene m/unit, metric_scale.py) -> target units. Fallback --scale.
 5. candidates: every support cell x 8 yaws; the object's footprint (convex hull of its opaque Gaussians, + margin)
    must cover only SUPPORT and non-BLOCKED cells (collision test). Score = visibility (training cameras that see the
    object's middle unoccluded, point z-buffer test, and at >= --min_px pixels) x focus prior (near L) x clearance.
 6. yaw: among the collision-free yaws at the winning spot, show the broad side to the cameras that see it.
 7. contact: the object's bottom (1st percentile of its opaque Gaussians' heights) snaps to the local plane height
    (median of the inliers under the footprint), sunk by --sink x height.
Writes placement.json, object_placed.ply (SH0), composite.ply (target + object, SH padded), plane_maps.jpg.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402
from insertion.metric_scale import scene_name, scene_paths  # noqa: E402
from insertion.objects import asset  # noqa: E402


def focus_point(cams):
    """least-squares point closest to every optical axis."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c in cams:
        o, d = C.cam_centre(c), C.cam_forward(c)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


def mesh_samples(scene, n=1500000, seed=0, centre=None, radius=None, up=None):
    """area-weighted surface samples (points, face normals) of the scene's GW multi-label mesh."""
    import trimesh
    path = os.path.join(C.REPO, "output/recon/gw_beags_final", scene, "mesh/mesh_labels.ply")
    m = trimesh.load(path, process=False)
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces)
    if centre is not None:  # vertical cylinder around the focus (keeps the floor far below it)
        rel = V[F].mean(1) - centre
        F = F[np.linalg.norm(rel - np.outer(rel @ up, up), axis=1) < radius]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(2 * area[:, None], 1e-20)
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    sq = np.sqrt(r1)
    P = (1 - sq)[:, None] * a[fi] + (sq * (1 - r2))[:, None] * b[fi] + (sq * r2)[:, None] * c[fi]
    return P, nrm[fi]


def gaussian_samples(g, centre, radius, up, min_opacity=0.5, flat=0.35):
    """opaque, flat Gaussians in a vertical cylinder around centre: (positions, normals = shortest axis)."""
    op = C.sigmoid(g["opacity"][:, 0])
    sc = np.exp(g["scale"])
    srt = np.sort(sc, 1)
    rel = g["xyz"].astype(np.float64) - centre
    hor = np.linalg.norm(rel - np.outer(rel @ up, up), axis=1)
    keep = (op > min_opacity) & (hor < radius)
    P_all = g["xyz"][keep].astype(np.float64)
    is_flat = (srt[keep, 0] < flat * srt[keep, 1])
    R = C.quat_to_mat(g["rot"][keep].astype(np.float64))  # (n,3,3)
    k = np.argmin(sc[keep], 1)
    Nrm = R[np.arange(len(k)), :, k]
    Nrm[~is_flat] = 0.0  # no reliable normal: never a plane hypothesis / inlier
    return P_all, Nrm


def fit_plane_lsq(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    return n, -float(n @ c)


def ransac_planes(P, up, n_planes=4, thr=0.01, iters=300, max_tilt=20.0, min_inliers=2000, seed=0, N=None,
                  n_tol=20.0):
    rng = np.random.default_rng(seed)
    planes = []
    remain = np.arange(len(P))
    cos_n = math.cos(math.radians(n_tol))

    def inl_fn(Q, NQ, n, d):
        ok = np.abs(Q @ n + d) < thr
        if NQ is not None:
            ok &= np.abs(NQ @ n) > cos_n
        return ok
    cos_t = math.cos(math.radians(max_tilt))
    for _ in range(n_planes):
        if len(remain) < min_inliers:
            break
        Q = P[remain]
        NQ = None if N is None else N[remain]
        best, best_cnt = None, 0
        hyp = np.arange(len(Q))
        if NQ is not None:  # 1-point hypotheses from near-horizontal surface samples (their own normal)
            hyp = hyp[np.abs(NQ @ up) >= cos_t]
        if len(hyp) == 0:
            break
        for _ in range(iters):
            if NQ is not None:
                i0 = rng.choice(hyp)
                n = NQ[i0] * (1 if NQ[i0] @ up >= 0 else -1)
                p0 = Q[i0]
            else:
                i = rng.choice(len(Q), 3, replace=False)
                n = np.cross(Q[i[1]] - Q[i[0]], Q[i[2]] - Q[i[0]])
                nn = np.linalg.norm(n)
                if nn < 1e-12:
                    continue
                n = n / nn
                if n @ up < 0:
                    n = -n
                p0 = Q[i[0]]
            if n @ up < cos_t:
                continue
            d = -n @ p0
            cnt = int(np.sum(inl_fn(Q, NQ, n, d)))
            if cnt > best_cnt:
                best, best_cnt = (n, d), cnt
        if best is None or best_cnt < min_inliers:
            break
        n, d = best
        inl = inl_fn(Q, NQ, n, d)
        n2, d2 = fit_plane_lsq(Q[inl])
        if n2 @ up < 0:
            n2, d2 = -n2, -d2
        inl = inl_fn(Q, NQ, n2, d2)
        dup = any(abs(float(p["n"] @ n2)) > 0.995 and abs(p["d"] - d2) < 4 * thr for p in planes)
        if not dup:
            planes.append({"n": n2, "d": d2, "idx": remain[inl], "count": int(inl.sum())})
        remain = remain[np.abs(Q @ n2 + d2) >= 4 * thr]
    return planes


def plane_basis(n, ref):
    e1 = C.unit(ref - (ref @ n) * n)
    e2 = np.cross(n, e1)
    return e1, e2


def zbuffers(cams, P, down=4):
    """per camera a coarse point z-buffer of the opaque scene points (min z), min-filtered 5x5."""
    from scipy.ndimage import minimum_filter
    zbs = []
    for c in cams:
        W, H = c["W"] // down, c["H"] // down
        uv, z = C.project(c, P)
        uv = uv / down
        ok = (z > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        zb = np.full(H * W, np.inf, np.float32)
        lin = uv[ok, 1].astype(int) * W + uv[ok, 0].astype(int)
        np.minimum.at(zb, lin, z[ok].astype(np.float32))
        zbs.append(minimum_filter(zb.reshape(H, W), size=5))
    return zbs


def visible(cams, zbs, X, down=4, margin=0.06, occl_tol=0.93):
    """(n_cams, n_pts) bool: X inside the image (with margin) and in front of the z-buffer."""
    out = np.zeros((len(cams), len(X)), bool)
    for k, (c, zb) in enumerate(zip(cams, zbs)):
        uv, z = C.project(c, X)
        W, H = c["W"], c["H"]
        inside = (z > 1e-3) & (uv[:, 0] > margin * W) & (uv[:, 0] < (1 - margin) * W) & \
                 (uv[:, 1] > margin * H) & (uv[:, 1] < (1 - margin) * H)
        ui = np.clip((uv[:, 0] / down).astype(int), 0, zb.shape[1] - 1)
        vi = np.clip((uv[:, 1] / down).astype(int), 0, zb.shape[0] - 1)
        out[k] = inside & (z * occl_tol <= zb[vi, ui])
    return out


def hull2d(xy):
    from scipy.spatial import ConvexHull
    h = ConvexHull(xy)
    return xy[h.vertices]


def in_poly(pts, poly):
    """points (N,2) inside convex polygon (CCW vertices)."""
    inside = np.ones(len(pts), bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cr = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
        inside &= cr >= 0
    return inside


def rot2(t):
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def main(a):
    os.makedirs(a.out, exist_ok=True)
    A = asset(a.asset)
    ply_t, cams_t, _ = scene_paths(a.target)
    tname = scene_name(a.target)   # a.target is a gw_beags_final scene name or a scene JSON file
    cams = C.load_cams(cams_t)
    gt = C.read_gs_ply(ply_t)
    op_t = C.sigmoid(gt["opacity"][:, 0])
    smax_t = np.exp(gt["scale"]).max(1)

    # ---- object in its canonical frame (z up, source units, centred at the frame centre)
    go = C.read_gs_ply(A["ply"])
    if not a.keep_sh:
        go = C.to_sh0(go)
    go["opacity"] = np.clip(np.nan_to_num(go["opacity"], nan=0.0, posinf=15.0, neginf=-15.0), -15.0, 15.0)
    Ro = A["R"]
    q = (go["xyz"].astype(np.float64) - A["centre"]) @ Ro  # canonical coords = R^T (x - c)
    op_o = C.sigmoid(go["opacity"][:, 0])
    solid = op_o > 0.5
    z_bot = float(np.percentile(q[solid, 2], 1.0))
    z_top = float(np.percentile(q[solid, 2], 99.5))
    xy_c = np.median(q[solid, :2], 0)

    # ---- scale
    if a.scale is not None:
        s = float(a.scale)
        scale_src = "manual"
    else:
        sc = json.load(open(a.scale_json))
        s = sc[A["src_scene"]]["m_per_unit"] / sc[tname]["m_per_unit"]
        scale_src = f"metric: {A['src_scene']} {sc[A['src_scene']]['m_per_unit']:.4f} m/u, " \
                    f"{tname} {sc[tname]['m_per_unit']:.4f} m/u"
    s *= a.scale_mult
    height_src = z_top - z_bot
    height_t = s * height_src
    foot_src = hull2d(q[solid, :2] - xy_c)
    C.log(f"asset {a.asset}: height {height_src:.4f} src units -> {height_t:.4f} target units (s={s:.4f}, {scale_src})")
    m_per_unit_t = None
    if a.scale is None:
        m_per_unit_t = sc[tname]["m_per_unit"]
        C.log(f"  metric height {height_t * m_per_unit_t:.3f} m")

    # ---- scene focus, up, opaque surface points
    up = so_up = C.unit(np.mean([-np.linalg.inv(c["w2c"])[:3, 1] for c in cams], 0))
    L = focus_point(cams)
    cam_d = np.median([np.linalg.norm(C.cam_centre(c) - L) for c in cams])
    rng = np.random.default_rng(0)
    if a.surface == "mesh":
        MP, MN = mesh_samples(tname, centre=L, radius=a.radius_mult * cam_d, up=up)
    else:
        MP, MN = gaussian_samples(gt, L, a.radius_mult * cam_d, up)
    near = np.ones(len(MP), bool)
    MP, MN = MP[near], MN[near]
    idx_s = rng.choice(len(MP), min(a.max_pts, len(MP)), replace=False)
    P, PN = MP[idx_s], MN[idx_s]
    thr = a.plane_thr * cam_d
    hz = np.abs(PN @ up) > math.cos(math.radians(35))  # gravity: dominant near-horizontal surface normal
    Nh = PN[hz] * np.sign(PN[hz] @ up)[:, None]
    ev, evec = np.linalg.eigh(Nh.T @ Nh)
    g_up = evec[:, -1] * (1 if evec[:, -1] @ up >= 0 else -1)
    C.log(f"gravity: dominant near-horizontal surface normal, {math.degrees(math.acos(min(1, float(g_up @ up)))):.1f} deg "
          f"from the camera-mean up")
    up = g_up
    planes = ransac_planes(P, up, n_planes=a.n_planes, thr=thr, max_tilt=a.max_tilt,
                           min_inliers=max(500, int(0.01 * len(P))), N=PN)
    C.log(f"focus {np.round(L, 3)}, cam dist {cam_d:.3f}, {len(P)} surface pts, {len(planes)} planes:",
          [(p["count"], round(float(p["n"] @ up), 3), round(float(-p["d"]), 3)) for p in planes])

    prior = None
    prior_pts = None
    if a.prior:
        pj = json.load(open(a.prior))
        if pj.get("points"):
            prior_pts = np.array(pj["points"], np.float64)  # every view's proposal: score by the nearest one
            prior = prior_pts.mean(0)
            C.log(f"semantic prior (VP) at {np.round(prior, 3)}")
    # ---- visibility machinery
    cam_sub = cams[:: max(1, len(cams) // a.n_cams)]
    zpts = MP[rng.choice(len(MP), min(800000, len(MP)), replace=False)]
    zbs = zbuffers(cam_sub, zpts)

    # ---- object footprint in target units (+ margin)
    foot = foot_src * s * (1 + a.margin)
    r_foot = float(np.max(np.linalg.norm(foot, axis=1)))
    cell = r_foot / a.cells_per_radius
    best = None
    pool = []
    maps = []
    Xall = MP
    opq = np.ones(len(MP), bool)
    for pi, pl in enumerate(planes):
        n, d = pl["n"], pl["d"]
        e1, e2 = plane_basis(n, C.cam_centre(cams[0]) - L)
        h = Xall @ n + d  # signed height over the plane
        lo, hi = a.clear_lo * cam_d, 1.15 * height_t
        Pin = P[(np.abs(P @ n + d) < thr) & (np.abs(PN @ n) > math.cos(math.radians(20)))]
        uv_in = np.stack([Pin @ e1, Pin @ e2], 1)
        # grid extent: the plane's inliers
        u0, v0 = uv_in.min(0) - cell
        u1, v1 = uv_in.max(0) + cell
        nu, nv = int((u1 - u0) / cell) + 1, int((v1 - v0) / cell) + 1
        if nu * nv > 4e6:
            continue
        sup = np.zeros((nv, nu), np.int32)
        np.add.at(sup, (((uv_in[:, 1] - v0) / cell).astype(int), ((uv_in[:, 0] - u0) / cell).astype(int)), 1)
        blk_pts = opq & (h > lo) & (h < hi)
        Xb = Xall[blk_pts]
        ub, vb = (Xb @ e1 - u0) / cell, (Xb @ e2 - v0) / cell
        okb = (ub >= 0) & (ub < nu) & (vb >= 0) & (vb < nv)
        blk = np.zeros((nv, nu), np.int32)
        np.add.at(blk, (vb[okb].astype(int), ub[okb].astype(int)), 1)
        # below-plane opaque points under a "support" cell (e.g. a table top seen from below) do not matter
        from scipy.ndimage import binary_closing
        support = binary_closing(sup >= a.min_sup, iterations=1) | (sup >= a.min_sup)
        blocked = blk >= a.min_blk
        free = support & ~blocked
        cand = np.argwhere(free)
        if len(cand) > a.max_cand:
            cand = cand[rng.choice(len(cand), a.max_cand, replace=False)]
        # centres in 3D, at the object's mid height
        cu = u0 + (cand[:, 1] + 0.5) * cell
        cv = v0 + (cand[:, 0] + 0.5) * cell
        ref_pt = L if prior is None else prior
        if prior is not None and np.min(np.abs(prior_pts @ n + d)) > 0.05 * cam_d:
            C.log(f"plane {pi}: the semantic prior is {float(prior @ n + d):.3f} off this plane: skipped")
            continue
        base = ref_pt - (ref_pt @ n + d) * n  # focus (or the semantic prior) projected on the plane
        b_u, b_v = base @ e1, base @ e2
        P0 = np.outer(cu - b_u, e1) + np.outer(cv - b_v, e2) + base
        mid = P0 + 0.5 * height_t * n
        vis = visible(cam_sub, zbs, mid)
        top = visible(cam_sub, zbs, P0 + 0.95 * height_t * n)
        # on-screen size: object height in pixels at each camera
        px_ok = np.zeros_like(vis)
        for k, c in enumerate(cam_sub):
            dist = np.linalg.norm(mid - C.cam_centre(c), axis=1)
            px_ok[k] = (c["fy"] * height_t / np.maximum(dist, 1e-6)) >= a.min_px
        # whole object in frame: a ring of 8 points (footprint radius, bottom and top) inside the image
        r_in = r_foot / (1 + a.margin)
        ring = []
        for ang in np.linspace(0, 2 * np.pi, 4, endpoint=False):
            off = r_in * (np.cos(ang) * e1 + np.sin(ang) * e2)
            ring += [P0 + off, P0 + off + height_t * n]
        framed = np.ones_like(vis)
        for k, c in enumerate(cam_sub):
            for Q in ring:
                uv, zc = C.project(c, Q)
                framed[k] &= (zc > 0) & (uv[:, 0] > 0.03 * c["W"]) & (uv[:, 0] < 0.97 * c["W"]) & \
                    (uv[:, 1] > 0.03 * c["H"]) & (uv[:, 1] < 0.97 * c["H"])
        seen = vis & top & px_ok
        vis_frac = 0.5 * (seen.mean(0) + (seen & framed).mean(0))  # framing is a bonus, not a filter
        dfoc = np.linalg.norm(np.stack([cu - b_u, cv - b_v], 1), axis=1)
        if prior_pts is not None:  # distance to the nearest proposal (on the plane)
            pu, pv = prior_pts @ e1, prior_pts @ e2
            dfoc = np.min(np.hypot(cu[:, None] - pu[None], cv[:, None] - pv[None]), 1)
        # collision-free yaws per candidate
        yaws = np.radians(np.arange(0, 180, 22.5))
        fine = np.zeros((len(cand), len(yaws)), bool)
        gy, gx = np.mgrid[-1:1.01:0.1, -1:1.01:0.1]
        probe = np.stack([gx.ravel(), gy.ravel()], 1) * r_foot
        for yi, yw in enumerate(yaws):
            poly = foot @ rot2(yw).T
            pr = probe[in_poly(probe, poly)]
            pr = np.concatenate([pr, poly], 0)
            for ci in range(len(cand)):
                if vis_frac[ci] < a.min_vis:
                    continue
                pu = ((cu[ci] + pr[:, 0] - u0) / cell).astype(int)
                pv = ((cv[ci] + pr[:, 1] - v0) / cell).astype(int)
                okp = (pu >= 0) & (pu < nu) & (pv >= 0) & (pv < nv)
                if not okp.all():
                    continue
                fine[ci, yi] = (~blocked[pv, pu]).all() and support[pv, pu].mean() >= a.min_support_frac
        any_ok = fine.any(1)
        C.log(f"  plane {pi}: focus height over plane {float(L @ n + d):.3f}, cand {len(cand)}, vis_frac max "
              f"{vis_frac.max() if len(vis_frac) else 0:.2f} / >= min_vis {int((vis_frac >= a.min_vis).sum())}, "
              f"mid-visible max {vis.mean(0).max() if len(cand) else 0:.2f}, px_ok max {px_ok.mean(0).max() if len(cand) else 0:.2f}")
        # clearance: distance (cells) to the nearest blocked cell
        from scipy.ndimage import distance_transform_edt
        clr = distance_transform_edt(~blocked) * cell
        clear = clr[cand[:, 0], cand[:, 1]]
        score = vis_frac * np.exp(-dfoc / ((a.prior_sigma if prior is not None else a.focus_sigma) * cam_d)) * np.minimum(1.0, clear / (2.0 * r_foot)) * any_ok
        score_map = np.zeros((nv, nu))
        score_map[cand[:, 0], cand[:, 1]] = score
        maps.append((pi, support, blocked, score_map, pl["count"]))
        C.log(f"plane {pi}: {nu}x{nv} cells of {cell:.4f}, support {support.sum()}, blocked {blocked.sum()}, "
              f"free {free.sum()}, collision-free cand {int(any_ok.sum())}, best score {score.max() if len(score) else 0:.3f}")
        for ci in np.argsort(-score)[:200]:  # pool the best candidates of every plane
            if score[ci] <= 0:
                break
            pool.append({"plane": pi, "n": n, "d": d, "e1": e1, "e2": e2, "P0": P0[ci], "score": float(score[ci]),
                         "vis_frac": float(vis_frac[ci]), "clear": float(clear[ci]), "dfoc": float(dfoc[ci]),
                         "yaws_ok": yaws[fine[ci]].tolist(), "cell": cell,
                         "seen_cams": [cam_sub[k]["name"] for k in np.where(seen[:, ci])[0]],
                         "cand_rc": cand[ci].tolist(), "grid": [u0, v0, nu, nv]})
    # distinct spots, best first: a spot counts only if >= 2 footprint radii from every better one (--rank picks one)
    pool.sort(key=lambda c: -c["score"])
    distinct = []
    for c in pool:
        if all(np.linalg.norm(c["P0"] - o["P0"]) >= 2 * r_foot for o in distinct):
            distinct.append(c)
    C.log(f"{len(distinct)} distinct collision-free spots; scores " + ", ".join(f"{c['score']:.3f}" for c in distinct[:6]))
    if len(distinct) <= a.rank:
        raise SystemExit(f"[place] no collision-free, visible spot of rank {a.rank} ({len(distinct)} distinct spots)")
    best = distinct[a.rank]

    # ---- yaw: broad side towards the cameras that see the spot (among collision-free yaws)
    n, e1, e2 = best["n"], best["e1"], best["e2"]
    cen_cams = np.mean([C.cam_centre(c) for c in cams if c["name"] in best["seen_cams"]], 0)
    to_cam = cen_cams - best["P0"]
    to_cam_uv = C.unit(np.array([to_cam @ e1, to_cam @ e2]))
    # object's broad side normal (canonical): the minor axis of the footprint
    cov = np.cov((q[solid, :2] - xy_c).T)
    w, V = np.linalg.eigh(cov)
    minor = V[:, 0]
    yaw_cands = np.array(best["yaws_ok"] + [y + math.pi for y in best["yaws_ok"]])
    al = [abs(rot2(y) @ minor @ to_cam_uv) for y in yaw_cands]
    yaw = float(yaw_cands[int(np.argmax(al))])
    # ---- assemble the similarity: x_t = s * Rt @ (R_o^T (x - c) - [xy_c, z_bot]) + base
    Rt_basis = np.stack([e1, e2, n], 1)  # canonical (x, y, z-up) -> target
    Rz = np.eye(3)
    Rz[:2, :2] = rot2(yaw)
    Rtot = Rt_basis @ Rz @ Ro.T
    assert abs(np.linalg.det(Rtot) - 1) < 1e-6
    # local plane height under the footprint
    Pin = P[np.abs(P @ n + best["d"]) < 3 * thr]
    rel = Pin - best["P0"]
    loc = np.linalg.norm(rel - np.outer(rel @ n, n), axis=1) < r_foot
    dh = float(np.median(rel[loc] @ n)) if loc.sum() > 20 else 0.0
    base = best["P0"] + (dh - a.sink * height_t) * n
    off = np.array([xy_c[0], xy_c[1], z_bot])
    t = base - s * Rtot @ (A["centre"] + Ro @ off)
    # x_t = s Rtot x + t  (check: x = c + Ro off -> base)
    obj = C.apply_similarity_sh(go, Rtot, s, t)  # view-dependent SH rotated exactly (common.sh_rotate_rest)
    xyz_o = obj["xyz"].astype(np.float64)
    # final collision check in 3D: opaque scene Gaussians inside the object's hull volume
    rel_t = gt["xyz"].astype(np.float64) - base
    hgt = rel_t @ n
    uvt = np.stack([rel_t @ e1, rel_t @ e2], 1)
    poly = (foot_src * s) @ rot2(yaw).T
    inside = in_poly(uvt, poly) & (hgt > a.clear_lo * cam_d) & (hgt < height_t) & (op_t > 0.5)
    C.log(f"placed at {np.round(base, 4)}, yaw {math.degrees(yaw):.1f} deg, local dh {dh:.4f}, "
          f"opaque scene Gaussians inside the object volume: {int(inside.sum())}")
    # ---- views: training cameras that see the object best, spread in azimuth
    mid = base + 0.5 * height_t * n
    vis_all = visible(cams, zbuffers(cams, zpts), mid[None])[:, 0]
    dist = np.array([np.linalg.norm(C.cam_centre(c) - mid) for c in cams])
    px = np.array([c["fy"] * height_t for c in cams]) / dist
    # whole object in frame: the 8 corners of its oriented box project inside the image (3 % margin)
    xyz_o = obj["xyz"][C.sigmoid(obj["opacity"][:, 0]) > 0.5].astype(np.float64)
    loc = (xyz_o - base) @ np.stack([e1, e2, n], 1)
    lo_b, hi_b = np.percentile(loc, 1, 0), np.percentile(loc, 99, 0)
    corners = np.array([[x, y, z] for x in (lo_b[0], hi_b[0]) for y in (lo_b[1], hi_b[1]) for z in (lo_b[2], hi_b[2])])
    corners = base + corners @ np.stack([e1, e2, n], 0)
    in_frame = np.zeros(len(cams), bool)
    for i, c in enumerate(cams):
        uv, zc = C.project(c, corners)
        in_frame[i] = (zc > 0).all() and (uv[:, 0] > 0.03 * c["W"]).all() and (uv[:, 0] < 0.97 * c["W"]).all() and \
            (uv[:, 1] > 0.03 * c["H"]).all() and (uv[:, 1] < 0.97 * c["H"]).all()
    good = np.where(vis_all & (px >= a.min_px) & in_frame)[0]
    if len(good) < a.n_views:  # fill with partially framed views (closest to framed: fewest corners out)
        part = np.where(vis_all & (px >= a.min_px) & ~in_frame)[0]
        out_cnt = []
        for i in part:
            uv, zc = C.project(cams[i], corners)
            out_cnt.append(np.sum((uv[:, 0] < 0) | (uv[:, 0] > cams[i]["W"]) | (uv[:, 1] < 0) | (uv[:, 1] > cams[i]["H"])))
        extra = part[np.argsort(out_cnt, kind="stable")][: 3 * (a.n_views - len(good))]
        good = np.concatenate([good, extra]).astype(int)
    C.log(f"views: {int(vis_all.sum())} cameras see the middle, {int(in_frame.sum())} frame the whole object, "
          f"{len(good)} both + >= {a.min_px} px")
    az = np.array([math.atan2((C.cam_centre(cams[i]) - mid) @ e2, (C.cam_centre(cams[i]) - mid) @ e1) for i in good])
    order = np.argsort(az)
    pick = [int(good[order[int(j)]]) for j in np.linspace(0, len(order) - 1, min(a.n_views, len(order)), endpoint=False)
            .round().astype(int)] if len(good) else []
    # orbit for videos: radius / elevation = medians over the seeing cameras
    if len(good):
        rel_c = np.array([C.cam_centre(cams[i]) - mid for i in good])
        rad = float(np.median(np.linalg.norm(rel_c, axis=1)))
        elev = float(np.degrees(np.median(np.arcsin(np.clip((rel_c @ n) / np.linalg.norm(rel_c, axis=1), -1, 1)))))
    else:
        rad, elev = float(cam_d), 20.0
    res = {"target": tname, "asset": a.asset, "asset_name": A["name"], "src_scene": A["src_scene"], "noun": A["noun"], "target_ply": ply_t,
           "similarity": {"R": Rtot, "s": s, "t": t, "convention": "x_target = s * R @ x_source + t"},
           "scale_source": scale_src, "height_target_units": height_t,
           "height_m": (height_t * m_per_unit_t) if m_per_unit_t else None,
           "plane": {"n": n, "d": best["d"], "local_dh": dh, "e1": e1, "e2": e2}, "base": base, "yaw_deg": math.degrees(yaw),
           "up_prior": so_up, "focus": L, "cam_dist": cam_d, "footprint_radius": r_foot / (1 + a.margin),
           "score": best["score"], "vis_frac": best["vis_frac"], "clearance": best["clear"], "focus_dist": best["dfoc"],
           "collision_gaussians": int(inside.sum()), "n_seeing_cams": int(len(good)),
           "views": [cams[i]["name"] for i in pick], "orbit": {"centre": mid, "radius": rad, "elev_deg": elev},
           "n_target": C.gs_len(gt), "n_object": C.gs_len(obj), "cams": cams_t, "args": vars(a)}
    C.json_dump(res, os.path.join(a.out, "placement.json"))
    C.write_gs_ply(os.path.join(a.out, "object_placed.ply"), obj)
    if not a.no_composite:
        comp = C.gs_concat([gt, obj])
        C.write_gs_ply(os.path.join(a.out, "composite.ply"), comp)
    # ---- plane maps: support / blocked / score (+ chosen cell)
    from PIL import Image
    tiles = []
    for pi, sup_, blk_, sm, cnt in maps:
        img = np.zeros(sup_.shape + (3,), np.uint8)
        img[sup_] = (90, 90, 90)
        img[blk_] = (200, 40, 40)
        if sm.max() > 0:
            v = sm / sm.max()
            vv = v[sm > 0]
            img[sm > 0] = np.stack([0 * vv, 80 + 175 * vv, 0 * vv], 1).astype(np.uint8)
        if pi == best["plane"]:
            r0, c0 = best["cand_rc"]
            img[max(0, r0 - 1):r0 + 2, max(0, c0 - 1):c0 + 2] = (255, 255, 0)
        im = Image.fromarray(img[::-1]).resize((300, max(1, int(300 * img.shape[0] / img.shape[1]))), Image.NEAREST)
        tiles.append(np.asarray(im))
    if tiles:
        C.titled_grid([tiles], [f"plane {m_[0]} ({m_[4]} pts){' CHOSEN' if m_[0] == best['plane'] else ''}"
                                for m_ in maps], os.path.join(a.out, "plane_maps.jpg"), width=300)
    C.log("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--asset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale_json", default=None)
    ap.add_argument("--scale", type=float, default=None, help="manual source->target scale (skips metric)")
    ap.add_argument("--scale_mult", type=float, default=1.0)
    ap.add_argument("--radius_mult", type=float, default=1.0, help="search radius around the focus, x cam distance")
    ap.add_argument("--max_pts", type=int, default=400000)
    ap.add_argument("--plane_thr", type=float, default=0.004, help="RANSAC inlier band, x cam distance")
    ap.add_argument("--n_planes", type=int, default=4)
    ap.add_argument("--max_tilt", type=float, default=10.0)
    ap.add_argument("--n_cams", type=int, default=60)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--cells_per_radius", type=float, default=4.0)
    ap.add_argument("--clear_lo", type=float, default=0.01, help="blocked above this height, x cam distance")
    ap.add_argument("--min_sup", type=int, default=1)
    ap.add_argument("--min_blk", type=int, default=3)
    ap.add_argument("--surface", choices=["gaussians", "mesh"], default="gaussians",
                    help="plane / blocking / z-buffer source (the USID meshes have large spurious surfaces)")
    ap.add_argument("--min_support_frac", type=float, default=0.9)
    ap.add_argument("--max_cand", type=int, default=3000)
    ap.add_argument("--min_vis", type=float, default=0.15)
    ap.add_argument("--min_px", type=float, default=40.0)
    ap.add_argument("--focus_sigma", type=float, default=0.35)
    ap.add_argument("--sink", type=float, default=0.003)
    ap.add_argument("--n_views", type=int, default=6)
    ap.add_argument("--no_composite", action="store_true")
    ap.add_argument("--keep_sh", type=int, default=1, help="1: keep and rotate SH degree 3; 0: drop to SH0 (night-1 runs)")
    ap.add_argument("--prior_sigma", type=float, default=0.12)
    ap.add_argument("--rank", type=int, default=0, help="take the rank-th best distinct spot (0 = best)")
    ap.add_argument("--prior", default=None, help="place_vlm.py proposal.json: its mean replaces the focus prior")
    main(ap.parse_args())
