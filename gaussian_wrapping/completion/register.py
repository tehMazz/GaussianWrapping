"""Place a generator's Gaussians (its own frame, unknown similarity) on our partially observed object: numpy / scipy /
PIL, CPU.

    python gaussian_wrapping/completion/register.py --prep output/completion/complete/<name>/k<k>/prep \
        --raw <run>/gen_gs_raw.npz --out <run> [--mode auto|upright|free] [--seed 0]

Reads the RAW file (xyz, scale and opacity activated, rotation (w, x, y, z), f_dc raw SH0; optional `up` (3,) and
cam_c2w (n, 4, 4) + cam_names (n,)) and finds p_obj = s * R @ p_gen + t into the prep object frame (frame.ObjectFrame:
cube [-0.5, 0.5]^3, z = up):
  candidates  the axis-aligned cube rotations, each followed by frame.fit_similarity_yaw (trimmed ICP: yaw about z +
              translation, scale from the heights) started at -30 / 0 / +30 deg, so together they cover every yaw.
              The raw `up`, if any, is first turned onto +z; upright = the 4 rotations that keep +z, free = all 24,
              auto = upright when the raw file has `up`, else free. `up` is the generator's idea of the object's up,
              not the scene's (3dovs_bench: a toy cat lying on its side, generated standing), so the gen7 chain runs
              free (slurm/gw_g7_merge.sh REG_MODE). One more candidate when the raw file has the input cameras: the
              closed-form similarity (Umeyama) between the generator's camera centres and ours.
  score       mean silhouette IoU - CHAMFER_W * chamfer / observed radius - COLOUR_W * colour error, per prep view on
              the crop around the object resized to SIL_SIDE px. IoU: the generated points (opacity >= 0.1) projected,
              closed by SIL_CLOSE px, against the rgba alpha (the object alone, hidden parts included), counted inside
              the image only. colour error: mean |rgb difference| between the points' front surface (SH0 colour) and
              the rgba colour; it separates the orientations a symmetric shape leaves open (a box turned by 180 deg:
              same silhouettes, same chamfer). chamfer: the symmetric trimmed distance of
              fit_similarity_yaw (observed -> generated 0.9, generated -> observed 0.3), in object-cube units.
  scale       the height-based scale is wrong when the generator adds a base or our partial does not span the height:
              every candidate gets a 1-D scale search (SCALE_COARSE: 0.6 .. 1.6 x, translation re-fitted by trimmed
              ICP at each), the best REFINE_TOP then a fine one with the translation and the rotation re-fitted, once
              yaw only and once the full rotation; before it their coarse search is repeated with the ICP run to
              convergence (RECOARSE_ITERS), and the winner is polished (polish(): Nelder-Mead on the score over scale
              and translation): with a base plate under the generated object the short ICP stops before the score's
              maximum and a shrunk copy scored higher.
  tilt        the object rarely sits on a cube rotation + yaw (a generator's up is the object's own and our z is an
              estimate: the covered desk's toy leans 21 deg, the bench's cat is rolled much further), so after the
              coarse scale search every candidate gets a full-rotation trimmed ICP run to convergence (tilted()) and
              keeps it when it scores higher. A fixed 10 steps stalled half-way (views-only TRELLIS outputs: mean IoU
              of 3dovs_bench 0.73 -> 0.82 once converged, covered desk 0.89 -> 0.91, blue sofa 0.93 -> 0.94; the other
              three unchanged). Measured reach, the same 6 outputs turned off a cube rotation first: 20 deg, all 6
              back on the untilted placement (median point distance <= 0.025 cube edges); 30 deg, 4 within 0.02, the
              carton 0.06 off (16 deg about z short, IoU 0.84 for 0.86) and the blue sofa, seen from the front only,
              in another pose (IoU 0.90 for 0.94). A frame further off needs the generator's cameras (cam_c2w).
  ambiguity   a symmetric shape is decided by the colour term alone: usid_carton (a box) keeps its pose with a margin
              of 0.03 and comes out upside down (half a turn about a horizontal axis, margin 0.01) when the Gaussians
              are grey (f_dc = 0); the other five keep theirs. `margin` in register.json = the score lead over the
              best candidate more than 20 deg away: look at register_preview.jpg when it is small.
In register.json `yaw` = the fitted turn about z on top of cube rotation `cube` (not the total yaw: read `R` for that),
`tilt` = how far the result left that cube rotation's up; R / t / scale are the whole p_obj = s R p_gen + t.
Writes <out>/gen_gs.npz (xyz, scale, rotation, opacity, f_dc in the scene's world frame: what union.py --gen and
completion_gs.py read), <out>/register.json (solution, per-view IoU, every candidate's score, distance to the camera
prior) and <out>/register_preview.jpg (one titled column per prep view: photo + our silhouette outline / generated
points + the same outline).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import ObjectFrame, fit_similarity_yaw, mat_to_quat, quat_mul, rot_z  # noqa: E402

GEN_KEYS = ("xyz", "scale", "rotation", "opacity", "f_dc")
C0 = 0.28209479177387814
SIL_SIDE, SIL_CLOSE = 160, 2  # silhouette raster: longest image side (px), closing radius (px)
CHAMFER_W, COLOUR_W = 1.0, 1.0
CROP_PAD, FRONT_TOL = 0.5, 0.04  # crop padding (x silhouette box), front-surface depth slack (x cube edge)
YAW_STARTS = (-30.0, 0.0, 30.0)  # per cube rotation; the 4 rotations about z make it a 30 deg grid over the circle
SCALE_COARSE = np.geomspace(0.6, 1.6, 7)
SCALE_FINE = np.linspace(-0.1, 0.1, 9)  # log-scale offsets around the best coarse factor
REFINE_TOP = 3
RECOARSE_ITERS, POLISH_EVALS = 40, 80  # ICP steps of the best candidates' second coarse search; polish evaluations
TILT_ITERS, N_TILT = 150, 1000  # the tilt ICP: most steps (it stops when converged), observed points it uses
N_GEN, N_ICP, N_OBS = 20000, 8000, 3000  # generated points for the silhouettes / for ICP, observed points


def cube_rotations():
    """The 24 proper axis-aligned rotations; the first 4 keep +z (yaw 0, 90, 180, 270), index 0 = identity."""
    import itertools
    rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.zeros((3, 3))
            R[np.arange(3), perm] = signs
            if np.linalg.det(R) > 0:
                rots.append(R)
    yaw = lambda R: np.degrees(np.arctan2(R[1, 0], R[0, 0])) % 360
    return np.stack(sorted(rots, key=lambda R: (R[2, 2] < 0.5, yaw(R) if R[2, 2] > 0.5 else 0.0)))


CUBE_ROTS = cube_rotations()


def rot_a_to_b(a, b):
    """The smallest rotation taking direction a onto direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:  # opposite: half a turn about any axis orthogonal to a
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def umeyama(src, dst):
    """Closed-form similarity dst ~ s * R @ src + t (least squares, proper rotation)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ S @ Vt
    s = float((D * np.diag(S)).sum() / (xs ** 2).sum(1).mean())
    return s, R, md - s * R @ ms


def apply_similarity(raw, frame, s, R, t):
    """RAW Gaussians moved by p_obj = s * R @ p_gen + t, then into the world: the five WORLD arrays (float32)."""
    p = np.asarray(raw["xyz"], np.float64) @ (s * np.asarray(R)).T + t
    M = frame.R @ R  # generator axes -> world axes
    return {"xyz": frame.to_world(p).astype(np.float32),
            "scale": (np.asarray(raw["scale"], np.float64) * s * frame.scale).astype(np.float32),
            "rotation": quat_mul(mat_to_quat(M), raw["rotation"]).astype(np.float32),
            "opacity": np.asarray(raw["opacity"], np.float32),
            "f_dc": np.asarray(raw["f_dc"], np.float32)}


def sh0_rgb(f_dc):
    return np.clip(0.5 + C0 * np.asarray(f_dc, np.float64), 0, 1)


def load_views(prep, frame, side=SIL_SIDE):
    """prep/views -> list of dicts, one per view, on the crop around the object's silhouette (its box padded by
    CROP_PAD of its size per side, cut at the image border) resized to `side` px on its longest side:
    name, P (3, 4) object-cube point -> crop pixels (x, y, z = camera depth in world units), w, h, box (x0, y0, x1, y1
    in the photo), sil (h, w) bool = the object alone (rgba alpha, closed), rgb (h, w, 3) in [0, 1] (rgba colour),
    centre (3,) = the camera centre in the object cube, tol = the depth slack of the front-surface test."""
    vd = os.path.join(prep, "views")
    with open(os.path.join(vd, "cams.json")) as f:
        cams = json.load(f)
    views = []
    for c in cams:
        c2w, K, W, H = np.asarray(c["c2w"], np.float64), np.asarray(c["K"], np.float64), int(c["W"]), int(c["H"])
        rgba = Image.open(os.path.join(vd, f"rgba_{c['name']}.png")).convert("RGBA")
        ys, xs = np.nonzero(np.asarray(rgba.getchannel("A")) > 127)
        px, py = CROP_PAD * (xs.max() + 1 - xs.min()), CROP_PAD * (ys.max() + 1 - ys.min())
        x0, y0 = max(0, int(xs.min() - px)), max(0, int(ys.min() - py))
        x1, y1 = min(W, int(xs.max() + 1 + px) + 1), min(H, int(ys.max() + 1 + py) + 1)
        f = side / max(x1 - x0, y1 - y0)
        w, h = max(1, round((x1 - x0) * f)), max(1, round((y1 - y0) * f))
        w2c = np.linalg.inv(c2w)
        Kc = np.array([[w / (x1 - x0), 0, -x0 * w / (x1 - x0)], [0, h / (y1 - y0), -y0 * h / (y1 - y0)], [0, 0, 1]]) @ K
        P = Kc @ np.concatenate([w2c[:3, :3] @ (frame.scale * frame.R),
                                 (w2c[:3, :3] @ frame.centre + w2c[:3, 3])[:, None]], 1)
        small = np.asarray(rgba.crop((x0, y0, x1, y1)).resize((w, h), Image.BOX), np.float64) / 255
        views.append({"name": c["name"], "P": P, "w": w, "h": h, "box": (x0, y0, x1, y1),
                      "sil": close(small[..., 3] > 0.5), "rgb": small[..., :3], "centre": frame.to_obj(c2w[:3, 3]),
                      "tol": FRONT_TOL * frame.scale})
    return views


def close(mask, r=SIL_CLOSE):
    """Binary closing by r px (closes the gaps between projected points); the image border does not erode."""
    from scipy.ndimage import binary_dilation, binary_erosion
    if r <= 0:
        return mask
    st = np.ones((3, 3), bool)
    return binary_erosion(binary_dilation(mask, st, iterations=r), st, iterations=r, border_value=1)


def project(p, view):
    """(N, 3) object-cube points -> int cols, rows, camera z, in-image flags of the view's reduced image."""
    uvz = p @ view["P"][:, :3].T + view["P"][:, 3]
    z = uvz[:, 2]
    zc = np.maximum(z, 1e-9)
    u, v = np.floor(uvz[:, 0] / zc).astype(np.int64), np.floor(uvz[:, 1] / zc).astype(np.int64)
    inside = (z > 1e-6) & (u >= 0) & (u < view["w"]) & (v >= 0) & (v < view["h"])
    return u, v, z, inside


def view_terms(p, rgb, views):
    """Per view: IoU of the points' closed raster with the silhouette, inside the crop (points that project outside
    are dropped, as the photo's silhouette is cut there too), and the colour error = mean |rgb difference| between
    the points' front surface (within tol of the nearest depth in the 5 x 5 px around) and the photo, over the
    silhouette pixels the front surface hits (1 when it hits none). Returns (V,), (V,)."""
    from scipy.ndimage import minimum_filter
    iou, col = np.zeros(len(views)), np.ones(len(views))
    for i, view in enumerate(views):
        u, v, z, inside = project(p, view)
        u, v, z = u[inside], v[inside], z[inside]
        flat = v * view["w"] + u
        zmin = np.full(view["h"] * view["w"], np.inf)
        np.minimum.at(zmin, flat, z)
        mask = close(np.isfinite(zmin).reshape(view["h"], view["w"]))
        iou[i] = (mask & view["sil"]).sum() / max((mask | view["sil"]).sum(), 1)
        near = minimum_filter(zmin.reshape(view["h"], view["w"]), size=5, mode="nearest").ravel()
        front = (z <= near[flat] + view["tol"]) & view["sil"].ravel()[flat]
        if front.any():
            n = np.bincount(flat[front], minlength=len(zmin))
            mean = np.stack([np.bincount(flat[front], rgb[inside][front, k], len(zmin)) for k in range(3)], 1)
            hit = n > 0
            col[i] = np.abs(mean[hit] / n[hit, None] - view["rgb"].reshape(-1, 3)[hit]).mean()
    return iou, col


class Scorer:
    """Scores p_obj = s R p_gen + t: silhouettes from `gen` (N_GEN points), chamfer and ICP between `obs` and gen[:N_ICP]."""

    def __init__(self, gen, rgb, obs, views):
        from scipy.spatial import cKDTree
        self.gen, self.rgb, self.sub, self.obs, self.views = gen, rgb, gen[:N_ICP], obs, views
        self.tree_gen, self.tree_obs, self.gen_median = cKDTree(self.sub), cKDTree(obs), np.median(gen, 0)
        self.radius = float(np.sqrt(((obs - obs.mean(0)) ** 2).sum(1).mean()))

    def nearest_gen(self, s, R, t, n=None):
        """each observed point's (the first n: obs is in random order) nearest generated point: distances (object
        units) and indices into self.sub."""
        d, idx = self.tree_gen.query((self.obs[:n] - t) @ R / s)
        return d * s, idx

    def chamfer(self, s, R, t, trim=0.9, trim_gen=0.3):
        tm = lambda d, frac: float(np.sort(d)[: max(1, int(frac * len(d)))].mean())
        return tm(self.nearest_gen(s, R, t)[0], trim) + tm(self.tree_obs.query(self.sub @ (s * R).T + t)[0], trim_gen)

    def __call__(self, s, R, t):
        iou, col = view_terms(self.gen @ (s * R).T + t, self.rgb, self.views)
        ch = self.chamfer(s, R, t)
        return {"s": float(s), "R": R, "t": np.asarray(t, np.float64), "iou": iou, "mean_iou": float(iou.mean()),
                "chamfer": ch, "colour": float(col.mean()),
                "score": float(iou.mean() - CHAMFER_W * ch / self.radius - COLOUR_W * col.mean())}

    def icp(self, s, R, t, rot=None, iters=10, trim=0.9, tol=1e-4, n=None):
        """Trimmed ICP at a fixed scale, observed (the first n) -> generated: the translation, plus the rotation about
        z (rot = 'yaw') or the full rotation (rot = 'full', Kabsch). At most `iters` steps, fewer once a step changes
        R and t (object units) by less than tol."""
        for _ in range(iters):
            d, idx = self.nearest_gen(s, R, t, n)
            keep = d <= np.quantile(d, trim)
            x, y = self.sub[idx[keep]] @ (s * R).T + t, self.obs[:n][keep]
            xc, yc = x - x.mean(0), y - y.mean(0)
            if rot == "yaw":
                Rd = rot_z(np.degrees(np.arctan2((xc[:, 0] * yc[:, 1] - xc[:, 1] * yc[:, 0]).sum(),
                                                 (xc[:, :2] * yc[:, :2]).sum())))
            elif rot == "full":
                U, _, Vt = np.linalg.svd(xc.T @ yc)
                Rd = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            else:
                Rd = np.eye(3)
            t_new = Rd @ (t - x.mean(0)) + y.mean(0)
            step = max(np.abs(Rd - np.eye(3)).max(), np.abs(t_new - t).max())
            R, t = Rd @ R, t_new
            if step < tol:
                break
        return R, t

    def rescaled(self, c, factor, rot=None, iters=None):
        """candidate c at scale c.s * factor (about the generated points' median), ICP re-fitted, scored."""
        s = c["s"] * factor
        t = c["t"] + (c["s"] - s) * c["R"] @ self.gen_median
        R, t = self.icp(s, c["R"], t, rot, iters=iters or (10 if rot else 5))
        return self(s, R, t)


def refine_scale(scorer, c, factors, rot=None, iters=None):
    """best of c and its rescaled versions (by score)."""
    return max([c] + [scorer.rescaled(c, f, rot, iters) for f in factors], key=lambda x: x["score"])


def tilted(scorer, c):
    """best (by score) of c and c after a full-rotation trimmed ICP run to convergence (<= TILT_ITERS steps, on N_TILT
    observed points: point-to-point ICP slides slowly along flat or round parts, a box 20 deg off needs ~100 steps)."""
    R, t = scorer.icp(c["s"], c["R"], c["t"], "full", TILT_ITERS, n=N_TILT)
    return max(c, scorer(c["s"], R, t), key=lambda x: x["score"])


def polish(scorer, c, evals=POLISH_EVALS):
    """Local ascent of the score over (log scale about the generated median, translation), Nelder-Mead from c. ICP's
    fixed point is not the score's maximum when the generator adds a part we never saw: a base plate drags the
    translation (synthetic plate wider than the object: with the converged coarse search and this, scale 1.43 for
    1.44 and 0.004 cube edges off, instead of 1.15 and 0.12)."""
    from scipy.optimize import minimize
    g = c["R"] @ scorer.gen_median

    def at(x):
        s = c["s"] * np.exp(x[0])
        return scorer(s, c["R"], c["t"] + (c["s"] - s) * g + x[1:])
    simplex = np.vstack([np.zeros(4), np.diag([0.04, 0.02, 0.02, 0.02])])
    res = minimize(lambda x: -at(x)["score"], np.zeros(4), method="Nelder-Mead",
                   options={"maxfev": evals, "initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-4})
    out = at(res.x)
    return out if out["score"] > c["score"] else c


def yaw_candidates(obs, gen_icp, A):
    """fit_similarity_yaw of the observed points onto A @ generated (it fits x_gen ~ s' Rz x_obs + t'), inverted to
    p_obj = s R p_gen + t: s = 1 / s', R = Rz^T A, t = -Rz^T t' / s'."""
    s_, Rz, t_, _ = fit_similarity_yaw(obs, gen_icp @ A.T, yaws=YAW_STARTS, iters=20)
    return 1.0 / s_, Rz.T @ A, -Rz.T @ t_ / s_


def camera_prior(raw, views):
    """(s, R, t) from the generator's input-camera centres onto ours (object cube), or None (< 3 shared views)."""
    if "cam_c2w" not in raw or "cam_names" not in raw:
        return None
    ours = {v["name"]: v["centre"] for v in views}
    pairs = [(np.asarray(c)[:3, 3], ours[str(n)]) for c, n in zip(raw["cam_c2w"], raw["cam_names"]) if str(n) in ours]
    if len(pairs) < 3:
        return None
    return umeyama(np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs]))


def similarity_gap(a, b):
    """how far two (s, R, t) are: rotation angle (deg), scale ratio a / b, translation distance (object units)."""
    cos = np.clip((np.trace(a[1].T @ b[1]) - 1) / 2, -1, 1)
    return {"rot_deg": float(np.degrees(np.arccos(cos))), "scale_ratio": float(a[0] / b[0]),
            "t_dist": float(np.linalg.norm(np.asarray(a[2]) - np.asarray(b[2])))}


def register(raw, prep_dir, mode="auto", seed=0):
    """raw (RAW dict) -> (world dict (GEN_KEYS, scene frame), info dict (JSON-able: register.json)). In info, R / t /
    scale are the whole p_obj = s R p_gen + t; `yaw` and `tilt` are what the fit added on top of the chosen cube
    rotation (R = Rfit @ CUBE_ROTS[cube] @ up_rotation): Rfit's angle about z and how far it moved the up axis."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    frame = ObjectFrame.load(os.path.join(prep_dir, "object.json"))
    views = load_views(prep_dir, frame)
    with np.load(os.path.join(prep_dir, "observed.npz")) as d:
        obs_all = frame.to_obj(d["observed"])
    obs = obs_all[rng.choice(len(obs_all), min(N_OBS, len(obs_all)), replace=False)]
    opaque = np.flatnonzero(np.asarray(raw["opacity"]) >= 0.1)
    pick = rng.choice(opaque, min(N_GEN, len(opaque)), replace=False)
    gen, rgb = np.asarray(raw["xyz"], np.float64)[pick], sh0_rgb(raw["f_dc"][pick])
    if mode == "auto":
        mode = "upright" if "up" in raw else "free"
    # `up` is turned onto +z in every mode: free then also holds the upright pose of an oblique `up`
    U = rot_a_to_b(np.asarray(raw["up"], np.float64), np.array([0.0, 0.0, 1.0])) if "up" in raw else np.eye(3)
    scorer = Scorer(gen, rgb, obs, views)

    def candidate(name, cube, sim):  # the start scored -> coarse scale search -> converged tilt
        start = scorer(*sim)
        return dict(tilted(scorer, refine_scale(scorer, start, SCALE_COARSE)), name=name, cube=cube, start=start)

    cands = [candidate(f"cube{c:02d}", c, yaw_candidates(obs, scorer.sub, CUBE_ROTS[c] @ U))
             for c in range(4 if mode == "upright" else 24)]
    prior = camera_prior(raw, views)
    if prior is not None:
        cands.append(candidate("cameras", -1, prior))
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["score"])
    for i in order[:REFINE_TOP]:
        # 5 ICP steps leave the translation short at the right scale when the generator adds a base (a shrunk copy
        # then scores higher): the coarse search again from the start, ICP run to convergence, then the tilt
        coarse = max(cands[i], tilted(scorer, refine_scale(scorer, cands[i]["start"], SCALE_COARSE,
                                                           iters=RECOARSE_ITERS)), key=lambda x: x["score"])
        fine = max((refine_scale(scorer, coarse, np.exp(SCALE_FINE), rot) for rot in ("yaw", "full")),
                   key=lambda x: x["score"])
        cands[i] = dict(cands[i], **{k: fine[k] for k in ("s", "R", "t", "iou", "mean_iou", "chamfer", "colour", "score")})
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["score"])
    cands[order[0]] = dict(cands[order[0]], **polish(scorer, cands[order[0]]))
    best = cands[order[0]]
    s, R, t = best["s"], best["R"], best["t"]
    Rz = R @ (CUBE_ROTS[best["cube"]] @ U).T if best["cube"] >= 0 else R  # what the fit added to the cube rotation
    info = {"mode": mode, "candidate": best["name"], "cube": int(best["cube"]),
            "yaw": float(np.degrees(np.arctan2(Rz[1, 0], Rz[0, 0]))),
            "tilt": float(np.degrees(np.arccos(np.clip(Rz[2, 2], -1, 1)))), "scale": float(s), "R": R.tolist(),
            "t": t.tolist(), "up_rotation": U.tolist(), "scale_start": best["start"]["s"],
            "chamfer": best["chamfer"], "colour": best["colour"],
            "iou": {v["name"]: float(x) for v, x in zip(views, best["iou"])},
            "mean_iou": best["mean_iou"], "score": best["score"],
            "margin": min([best["score"] - cands[i]["score"] for i in order
                           if similarity_gap((1, cands[i]["R"], t), (1, R, t))["rot_deg"] > 20], default=None),
            "candidates": [{"name": cands[i]["name"], "score": cands[i]["score"], "mean_iou": cands[i]["mean_iou"],
                            "chamfer": cands[i]["chamfer"], "colour": cands[i]["colour"], "scale": cands[i]["s"],
                            "rot_to_best_deg": similarity_gap((1, cands[i]["R"], t), (1, R, t))["rot_deg"],
                            "score_start": cands[i]["start"]["score"], "fine": i in order[:REFINE_TOP]}
                           for i in order],
            "camera_prior": None if prior is None else dict(similarity_gap((s, R, t), prior), scale=float(prior[0])),
            "world_scale": float(s * frame.scale),
            "counts": {"raw": int(len(raw["xyz"])), "opaque": int(len(opaque)), "gen_used": int(len(gen)),
                       "observed": int(len(obs_all)), "obs_used": int(len(obs)), "views": len(views)},
            "seconds": round(time.time() - t0, 1)}
    return apply_similarity(raw, frame, s, R, t), info


def outline(mask):
    from scipy.ndimage import binary_erosion
    return mask & ~binary_erosion(mask, np.ones((3, 3), bool))


def preview(raw, prep_dir, info, path, width=260, seed=0):
    """columns (titled: view name + IoU): the prep views, cropped around the object; rows: the photo with our
    silhouette outline (red) / the generated points (opacity >= 0.1, SH0 colour, nearest on top) with the same outline."""
    from PIL import ImageDraw
    frame = ObjectFrame.load(os.path.join(prep_dir, "object.json"))
    views = load_views(prep_dir, frame, side=width)
    keep = np.flatnonzero(np.asarray(raw["opacity"]) >= 0.1)
    keep = keep[np.random.default_rng(seed).choice(len(keep), min(200000, len(keep)), replace=False)]
    p = np.asarray(raw["xyz"], np.float64)[keep] @ (info["scale"] * np.asarray(info["R"])).T + np.asarray(info["t"])
    rgb = (sh0_rgb(raw["f_dc"][keep]) * 255).astype(np.uint8)
    head, lab, h = 22, 120, max(v["h"] for v in views)
    img = Image.new("RGB", (lab + width * len(views), head + 2 * h), "white")
    dr = ImageDraw.Draw(img)
    dr.text((4, head + h // 2), "photo + our outline", fill="black")
    dr.text((4, head + h + h // 2), "generated points", fill="black")
    for c, view in enumerate(views):
        dr.text((lab + c * width + 6, 5), f"view {view['name']}  IoU {info['iou'][view['name']]:.2f}", fill="black")
        edge = outline(view["sil"])
        photo = np.asarray(Image.open(os.path.join(prep_dir, "views", f"photo_{view['name']}.png")).convert("RGB")
                           .crop(view["box"]).resize((view["w"], view["h"]), Image.BILINEAR)).copy()
        photo[edge] = (255, 0, 0)
        tile = np.full((view["h"], view["w"], 3), 255, np.uint8)
        u, v, z, inside = project(p, view)
        far_first = np.argsort(-z[inside])
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):  # 2 x 2 px per point
            tile[np.minimum(v[inside][far_first] + dv, view["h"] - 1),
                 np.minimum(u[inside][far_first] + du, view["w"] - 1)] = rgb[inside][far_first]
        tile[edge] = (255, 0, 0)
        img.paste(Image.fromarray(photo), (lab + c * width, head))
        img.paste(Image.fromarray(tile), (lab + c * width, head + h))
    img.save(path, quality=90)


def load_raw(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--raw", required=True, help="gen_gs_raw.npz (generator frame)")
    ap.add_argument("--out", required=True, help="run dir: gen_gs.npz, register.json, register_preview.jpg")
    ap.add_argument("--mode", default="auto", choices=["auto", "upright", "free"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    raw = load_raw(a.raw)
    world, info = register(raw, a.prep, a.mode, a.seed)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "gen_gs.npz"), **world)
    preview(raw, a.prep, info, os.path.join(a.out, "register_preview.jpg"), seed=a.seed)
    with open(os.path.join(a.out, "register.json"), "w") as f:
        json.dump(dict(info, raw=os.path.abspath(a.raw), prep=os.path.abspath(a.prep)), f, indent=1)
    margin = "none" if info["margin"] is None else f"{info['margin']:.3f}"
    print(f"[register] {info['mode']} -> {info['candidate']} yaw {info['yaw']:.1f} tilt {info['tilt']:.1f} scale "
          f"{info['scale']:.3f} IoU {info['mean_iou']:.3f} chamfer {info['chamfer']:.4f} colour {info['colour']:.3f} "
          f"margin {margin} ({info['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
