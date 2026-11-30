"""gen7 study, GenSfM arms (gensfm env): GenSfM (https://github.com/dotb1ue/GenSfm: joint shape + camera diffusion
on 2-4 uncalibrated masked views, then a pose-aware appearance stage) on the prep views of one object.

    python gaussian_wrapping/completion/gensfm_complete.py --prep <prep dir> --out <gen7 object dir> \
        [--runs p1 p2 p3] [--seed 1] [--views 00 03 05 02] [--tag _x] [--p3_sim auto] [--p3_cams ours] \
        [--p3_pin_t 0.5] [--p3_noise pred] [--p3_cfg 7.5] [--p3_variants ...] [--mesh]

Views: GenSfM takes at most 4. Rule (choose_views): the prep view with the largest visible area first, then, one at a
time, the view whose direction (object centre -> camera) is farthest in angle from the views already taken (ties: the
larger visible area). The same 4 views feed every run of the object.
Inputs: GenSfM crops the alpha box x 1.2 and refuses a crop that leaves the image, so every view is pasted on a
transparent square canvas centred on its alpha box (pad_for_crop); <run>/inputs/<name>.png are the exact files fed.
Runs (<out>/gensfm_<run><tag>/):
  p1  the photos cut by the object's visible mask (cond_views "photo_vis")           -> gen_gs_raw.npz
  p2  our GW renders of the object alone (cond_views "gw_render")                    -> gen_gs_raw.npz
      --refresh_pose --runs p1 p2: no generation, gensfm.json "pose" recomputed from the run's files (CPU).
  p3  two passes, our partial 3D inside the generator. Pass 1 = p2 (this process or <out>/gensfm_p2 on disk): its
      cameras and shape give the FULL similarity model cube -> our object cube (the model's up is the object's own,
      not the scene's). Candidates: "cams" (rotation = mean of the per-view camera rotations over the views that
      agree with ours, scale + translation from their centres), "cams_pnp" (the same on GenSfM's poses re-solved
      with our intrinsics), "reproj" (7-parameter fit: our cameras see the pass-1 points where GenSfM's do),
      "centres" (Umeyama on all the centres), "register" (completion/register.py on the pass-1 Gaussians). Taken
      (--p3_sim auto) = the lowest of: pass-1 occupancy against our grids (grid_violation: known voxels missed +
      occupancy in proven-empty space) + how far GenSfM's agreeing cameras are from ours under it.
      Pass 2 = stage 1 again, same seed and views, with our grids resampled into the model's 64^3 cube
      (resample_grids: known -> on, free | other | outside -> off) and pinned as completion/trellis_complete.py pins
      TRELLIS: the predicted structure x0 is decoded to occupancy (their ss_decoder = TRELLIS' file), the constraints
      applied, the result re-encoded (TRELLIS' ss encoder: GenSfM ships none; the latent space is the same, see
      gensfm.json "vae_round_trip") into the constrained 16^3 latent cells, and the step continues from that x0.
      Only the structure latent is touched: the per-view pose latents are denoised jointly and see the pinned
      structure. WHEN: pinning every step with trellis_complete's re-noising diverges here (inside GenSfM's guidance
      interval, t >= 0.5, strength 7.5, the predicted occupancy grows to most of the cube: pig, 205 k of 262 k
      voxels), so by default only the steps after the guidance interval are pinned (--p3_pin_t 0.5: the last 6 of
      25). Until then the run is pass 1 again (same noise; GPU arithmetic is not bit-exact, the two differ a
      little), so the coarse shape is the model's own and the pins correct it where we observed. --p3_noise init
      --p3_pin_t 1 is the variant that pins all 25 steps (constrained cells follow the straight path from the
      initial noise to the pinned x0; stable under guidance, but speckles on the pig).
      Stage 2 runs on the pinned occupancy (components detached from the known voxels dropped) with OUR cameras
      moved into the model frame (--p3_cams pred: GenSfM's pass-2 poses). The result goes to the world through the
      same similarity -> gen_gs.npz (no registration; gen_gs_model.npz = the model-frame copy with those cameras,
      register_preview.jpg = register.py's preview of that placement, gensfm.json p3.register_residual = how far
      register.py's own answer on the result is from it).
      --p3_variants name:pin_t=..,noise=..,cfg=..,noop=1 ...: several p3 runs in one job -> gensfm_p3_<name>.
Every run dir: inputs/, gensfm.json (views, seconds, peak GPU, pose agreement, reprojection error), cameras.json
(GenSfM's cameras, their format + names; p3: the cameras stage 2 used), reprojection-XX.png (input | the generated
Gaussians rendered at that camera), stage1.npz (occupancy, poses, structure latent).
Pose agreement (gensfm.json "pose", per camera solve: "dlt" = GenSfM's own, "pnp_our_K" = its pose volumes solved
with our intrinsics). GenSfM sees a crop, so its camera looks at the object while ours looks where the photo was
aimed: rotations are compared with our camera turned to look through GenSfM's principal point (cams_in_object).
pair_rot_deg = GenSfM's relative rotation between two views against ours (no alignment needed;
a misplaced view shows as a row of large values and is left out of inlier_views); "cams" = after
similarity_from_cameras: per view the rotation left (deg) and the camera-centre error / the camera's distance to
the object centre; "reproj" = after similarity_from_reprojection: the pixel distance between a generated point seen
by GenSfM's camera and the same point moved to the scene and seen by ours (reproj_rel: / the crop side).
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)  # frame.py, gen_io.py, register.py, cond_views.py: numpy / scipy / PIL only

import numpy as np
from PIL import Image

from cond_views import CONDS, load_cond_rgba
from frame import ObjectFrame, load_grids, lookup, voxel_centres
from gen_io import from_trellis_gaussian, load_raw, save_raw

GENSFM_ROOT = os.environ.get("GENSFM_ROOT", "/leonardo_work/IscrC_EditGS/repos/GenSfm")
GENSFM_BUNDLE = os.environ.get("GENSFM_BUNDLE", "/leonardo_work/IscrC_EditGS/tmp_amazzucc/hf_cache/gensfm_bundle")
SS_ENC = os.environ.get("GENSFM_SS_ENC", "/leonardo_work/IscrC_EditGS/tmp_amazzucc/hf_cache/hub/"
                        "models--microsoft--TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96/"
                        "ckpts/ss_enc_conv3d_16l8_fp16")
MAX_VIEWS, CROP_RATIO, PAD_MARGIN, ALPHA_MIN = 4, 1.2, 8, 128
P3_PIN_T = 0.5  # p3 pins the stage-1 steps with t <= this (GenSfM guides t in [0.5, 1])
CAM_INLIER_DEG = 15.0  # views whose relative rotations agree with ours within this take part in the camera similarity
RUN_COND = {"p1": "photo_vis", "p2": "gw_render", "p3": "gw_render"}
VIEW_RULE = ("largest visible area first, then greedily the view whose direction from the object centre is farthest "
             "(angle) from the views already taken")
DATA_TO_MESH = [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]


# ---------------------------------------------------------------------------- env-independent parts (CPU tests)
def view_dirs(cams, centre):
    """unit directions object centre -> camera centre, (n, 3)."""
    d = np.stack([np.asarray(c["c2w"], np.float64)[:3, 3] for c in cams]) - np.asarray(centre, np.float64)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def choose_views(cams, centre, n=MAX_VIEWS):
    """VIEW_RULE -> indices into cams, in the order they are fed."""
    d = view_dirs(cams, centre)
    area = np.array([float(c.get("visible_px", 0)) for c in cams])
    picked = [int(np.argmax(area))]
    while len(picked) < min(n, len(cams)):
        ang = np.degrees(np.arccos(np.clip(d @ d[picked].T, -1.0, 1.0))).min(1)
        ang[picked] = -1.0
        best = np.flatnonzero(ang >= ang.max() - 1e-9)
        picked.append(int(best[np.argmax(area[best])]))
    return picked


def crop_box(alpha, ratio=CROP_RATIO):
    """GenSfM's crop of an image with this alpha (trellis/datasets/components.py get_crop_bbox, no padding allowed):
    -> ((left, top, right, bottom), wanted half size). The half size it uses is the wanted one (alpha box x ratio / 2)
    cut to what fits around the box centre."""
    h, w = alpha.shape
    ys, xs = np.nonzero(alpha)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cx, cy = int(round((x0 + (x1 + 1)) / 2)), int(round((y0 + (y1 + 1)) / 2))
    want = int(round(0.5 * max(x1 - x0 + 1, y1 - y0 + 1) * ratio))
    half = min(want, cx, cy, w - cx, h - cy)
    left, top = max(0, min(cx - half, w - 2 * half)), max(0, min(cy - half, h - 2 * half))
    return (left, top, left + 2 * half, top + 2 * half), want


def pad_for_crop(rgba, ratio=CROP_RATIO, margin=PAD_MARGIN, alpha_min=ALPHA_MIN):
    """(H, W, 4) uint8 -> (canvas (S, S, 4) uint8, (ox, oy)): the image on a transparent square canvas centred on its
    alpha box, big enough for GenSfM's box x ratio crop plus `margin` px; canvas pixel (x, y) = image pixel
    (x + ox, y + oy). Pixels with alpha < alpha_min become fully transparent (GenSfM boxes every non-zero alpha)."""
    rgba = np.array(rgba, dtype=np.uint8)
    rgba[rgba[..., 3] < alpha_min] = 0
    if not rgba[..., 3].any():
        raise ValueError("empty foreground mask")
    h, w = rgba.shape[:2]
    ys, xs = np.nonzero(rgba[..., 3])
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cx, cy = int(round((x0 + (x1 + 1)) / 2)), int(round((y0 + (y1 + 1)) / 2))
    half = int(round(0.5 * max(x1 - x0 + 1, y1 - y0 + 1) * ratio)) + margin
    ox, oy = cx - half, cy - half
    canvas = np.zeros((2 * half, 2 * half, 4), np.uint8)
    sx0, sy0, sx1, sy1 = max(ox, 0), max(oy, 0), min(ox + 2 * half, w), min(oy + 2 * half, h)
    canvas[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox] = rgba[sy0:sy1, sx0:sx1]
    return canvas, (ox, oy)


def crop_K(K_px, offset, crop):
    """our pixel K of the photo -> GenSfM's normalised K of its crop (uv in [0, 1], origin = the crop's top-left
    corner); offset = pad_for_crop's (ox, oy), crop = GenSfM's crop box on the canvas."""
    (ox, oy), (left, top, right, bottom) = offset, crop
    A = np.array([[1.0 / (right - left), 0.0, -(ox + left) / (right - left)],
                  [0.0, 1.0 / (bottom - top), -(oy + top) / (bottom - top)], [0.0, 0.0, 1.0]])
    return A @ np.asarray(K_px, np.float64)


def photo_K(K_norm, offset, crop):
    """inverse of crop_K: GenSfM's normalised crop K -> pixel K of the photo."""
    (ox, oy), (left, top, right, bottom) = offset, crop
    A = np.array([[right - left, 0.0, ox + left], [0.0, bottom - top, oy + top], [0.0, 0.0, 1.0]], np.float64)
    return A @ np.asarray(K_norm, np.float64)


def w2c_to_c2w(w2c):
    """(n, 4, 4) OpenCV world-to-camera (GenSfM's extrinsics) -> camera-to-world."""
    return np.linalg.inv(np.asarray(w2c, np.float64))


def raw_with_cameras(raw, w2c, names):
    """save_raw arguments + GenSfM's cameras as gen7 wants them: cam_c2w (n, 4, 4) and cam_names = prep view names."""
    if len(w2c) != len(names):
        raise ValueError(f"{len(names)} names for {len(w2c)} cameras")
    return dict(raw, cam_c2w=w2c_to_c2w(w2c), cam_names=[str(n) for n in names])


def aim_rotation(K, pixel):
    """the smallest rotation (camera frame) that takes the optical axis onto the ray through `pixel` (x, y)."""
    ray = np.linalg.solve(np.asarray(K, np.float64), [float(pixel[0]), float(pixel[1]), 1.0])
    ray /= np.linalg.norm(ray)
    v, c = np.cross([0.0, 0.0, 1.0], ray), float(ray[2])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def cams_in_object(cams, frame, aim_px=None):
    """prep cameras (OpenCV c2w, world) -> (n, 4, 4) c2w in the object cube (rotation kept rigid, centre in cube
    units). aim_px (n, 2) photo pixels: each camera turned about its centre to look along that pixel's ray. GenSfM
    sees a crop around the object and returns a camera whose axis goes through the crop (its principal point), not
    through our photo's centre: its rotation is compared with our camera aimed at that same pixel."""
    out = np.tile(np.eye(4), (len(cams), 1, 1))
    for i, c in enumerate(cams):
        c2w = np.asarray(c["c2w"], np.float64)
        R = c2w[:3, :3] if aim_px is None else c2w[:3, :3] @ aim_rotation(c["K"], aim_px[i])
        out[i, :3, :3] = frame.R.T @ R
        out[i, :3, 3] = frame.to_obj(c2w[:3, 3])
    return out


def mean_rotation(Rs):
    """chordal mean of rotations (n, 3, 3): the rotation nearest to their average."""
    U, _, Vt = np.linalg.svd(np.mean(np.asarray(Rs, np.float64), 0))
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def rot_angle(R):
    """rotation angle of a 3 x 3 rotation, degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def pair_rotation_errors(gen_c2w, obj_c2w):
    """(n, n) degrees: how far GenSfM's relative rotation between views i and j is from ours. Needs no alignment (a
    similarity between the two frames cancels), so a view GenSfM misplaced shows as a row of large values."""
    Rs = np.stack([np.asarray(o)[:3, :3] @ np.asarray(g)[:3, :3].T for g, o in zip(gen_c2w, obj_c2w)])
    return np.array([[rot_angle(a.T @ b) for b in Rs] for a in Rs])


def camera_inliers(gen_c2w, obj_c2w, inlier_deg=CAM_INLIER_DEG):
    """the largest set of views whose relative rotations agree with ours within inlier_deg of one of them (ties: the
    tighter set) -> sorted indices. GenSfM can put one view on the wrong side of the object."""
    ang = pair_rotation_errors(gen_c2w, obj_c2w)
    ok = ang <= inlier_deg
    best = max(range(len(ang)), key=lambda i: (ok[i].sum(), -ang[i][ok[i]].mean()))
    return np.flatnonzero(ok[best])


def similarity_from_cameras(gen_c2w, obj_c2w, inlier_deg=CAM_INLIER_DEG):
    """p_obj = s R p_gen + t from the same cameras in both frames ((n, 4, 4) c2w each), on the views of
    camera_inliers: R = the mean of the per-view R_obj R_gen^T (orientation: defined even when the centres are
    collinear, as on a forward-facing capture), then s and t by least squares on the camera centres with that R
    (all the centres when fewer than 2 views agree). -> (s, R, t)."""
    gen_c2w, obj_c2w = np.asarray(gen_c2w, np.float64), np.asarray(obj_c2w, np.float64)
    inl = camera_inliers(gen_c2w, obj_c2w, inlier_deg)
    R = mean_rotation(np.stack([obj_c2w[i, :3, :3] @ gen_c2w[i, :3, :3].T for i in inl]))
    use = inl if len(inl) >= 2 else np.arange(len(gen_c2w))
    x, y = gen_c2w[use, :3, 3], obj_c2w[use, :3, 3]
    xc, yc = x - x.mean(0), y - y.mean(0)
    den = float((xc ** 2).sum())
    if den < 1e-12:
        raise ValueError("coincident camera centres: no scale")
    s = float(((xc @ R.T) * yc).sum() / den)
    if s <= 0:
        raise ValueError(f"camera centres give a non-positive scale ({s:.3g})")
    return s, R, y.mean(0) - s * R @ x.mean(0)


def similarity_from_reprojection(points, gen_w2c, gen_K_px, cams, frame, init, views=None, sizes=None):
    """p_obj = s R p_gen + t such that OUR cameras see the generated points where GenSfM's cameras see them: least
    squares (soft L1) over the 7 parameters on the pixel distance of reprojection_error, per view divided by
    sizes[i] (the crop side), started at init, on `views` (indices; default all). GenSfM's own reprojection is
    tight, its camera distance is not (focal / depth ambiguity): this fit uses only the former. -> (s, R, t)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    points = np.asarray(points, np.float64)
    views = list(range(len(cams))) if views is None else [int(v) for v in views]
    sizes = [1.0] * len(cams) if sizes is None else sizes
    seen = [project_px(points, gen_w2c[i], gen_K_px[i])[0] for i in views]
    ours = [(np.linalg.inv(np.asarray(cams[i]["c2w"], np.float64)), np.asarray(cams[i]["K"], np.float64)) for i in views]
    s0, R0, t0 = init

    def unpack(x):
        return s0 * np.exp(x[0]), Rotation.from_rotvec(x[1:4]).as_matrix() @ R0, t0 + x[4:7]

    def residual(x):
        s, R, t = unpack(x)
        world = frame.to_world(points @ (s * R).T + t)
        out = []
        for (w2c, K), uv, i in zip(ours, seen, views):
            cam = world @ w2c[:3, :3].T + w2c[:3, 3]
            px = (cam @ K.T)[:, :2] / np.maximum(cam[:, 2:3], 1e-6 * frame.scale)
            out.append((px - uv) / sizes[i])
        return np.concatenate(out).ravel()
    sol = least_squares(residual, np.zeros(7), loss="soft_l1", f_scale=0.02, max_nfev=200)
    return unpack(sol.x)


def pose_agreement(gen_c2w, obj_c2w, sim):
    """GenSfM's cameras moved by sim = (s, R, t) against ours (object cube): per view the rotation left (deg) and the
    centre error / our camera's distance to the object centre (the cube origin)."""
    s, R, t = sim
    gen_c2w, obj_c2w = np.asarray(gen_c2w, np.float64), np.asarray(obj_c2w, np.float64)
    rot = [rot_angle(o[:3, :3].T @ R @ g[:3, :3]) for g, o in zip(gen_c2w, obj_c2w)]
    moved = gen_c2w[:, :3, 3] @ (s * R).T + t
    rel = (np.linalg.norm(moved - obj_c2w[:, :3, 3], axis=1) / np.linalg.norm(obj_c2w[:, :3, 3], axis=1)).tolist()
    return {"rot_deg": rot, "rot_deg_mean": float(np.mean(rot)), "trans_rel": rel, "trans_rel_mean": float(np.mean(rel))}


def model_extrinsics(c2w_world, frame, sim):
    """our camera (OpenCV c2w, world) as a rigid OpenCV world-to-camera in the generator's frame, for
    p_obj = s R p_gen + t: x_cam / (frame.scale s) = E [p_gen, 1]."""
    s, R, t = sim
    w2c = np.linalg.inv(np.asarray(c2w_world, np.float64))
    A = frame.R @ R
    b = frame.centre + frame.scale * frame.R @ np.asarray(t, np.float64)
    E = np.eye(4)
    E[:3, :3] = w2c[:3, :3] @ A
    E[:3, 3] = (w2c[:3, :3] @ b + w2c[:3, 3]) / (frame.scale * s)
    return E


def project_px(X, w2c, K):
    """(N, 3) points -> (N, 2) pixels (or normalised uv, as K), (N,) camera z."""
    cam = X @ np.asarray(w2c)[:3, :3].T + np.asarray(w2c)[:3, 3]
    uvw = cam @ np.asarray(K).T
    return uvw[:, :2] / uvw[:, 2:3], cam[:, 2]


def reprojection_error(points, gen_w2c, gen_K_px, sim, frame, cams):
    """per view: mean pixel distance (photo pixels) between generated points seen by GenSfM's camera (its K mapped to
    the photo, photo_K) and the same points moved to the scene by sim and seen by our camera."""
    s, R, t = sim
    world = frame.to_world(np.asarray(points, np.float64) @ (s * R).T + t)
    out = []
    for E, K, c in zip(gen_w2c, gen_K_px, cams):
        a, _ = project_px(np.asarray(points, np.float64), E, K)
        b, _ = project_px(world, np.linalg.inv(np.asarray(c["c2w"], np.float64)), c["K"])
        out.append(float(np.linalg.norm(a - b, axis=1).mean()))
    return out


def resample_grids(grids, sim, res=64, sub=None):
    """our 128^3 prep grids -> the generator's res^3 cube through p_obj = s R p_gen + t: (known, forbid) bool res^3.
    Each generator voxel is sampled at sub^3 points (sub: at least 3 per axis and 2 per prep cell): known = any sample
    in a known cell; forbid = EVERY sample in a free | other | outside cell, and not known. Samples that leave our
    cube are unknown (neither)."""
    s, R, t = sim
    sub = sub or max(3, int(np.ceil(2 * s * grids["known"].shape[0] / (2 * res))) + 1)
    q = voxel_centres(res)
    offs = ((np.arange(sub) + 0.5) / sub - 0.5) / res
    empty = grids["free"] | grids["other"] | grids["outside"]
    known, forbid = np.zeros(len(q), bool), np.ones(len(q), bool)
    M = (s * np.asarray(R, np.float64)).T
    for dx in offs:
        for dy in offs:
            for dz in offs:
                p = (q + [dx, dy, dz]) @ M + t
                known |= lookup(grids["known"], p)
                forbid &= lookup(empty, p)
    known = known.reshape((res,) * 3)
    return known, forbid.reshape((res,) * 3) & ~known


def known_outside(grids, sim):
    """fraction of our known cells that fall outside the generator's cube under sim (lost to the pinning)."""
    s, R, t = sim
    p = voxel_centres(grids["known"].shape[0])[grids["known"].ravel()]
    if len(p) == 0:
        return 0.0
    q = (p - t) @ np.asarray(R, np.float64) / s
    return float((np.abs(q).max(1) > 0.5).mean())


def grid_violation(occ, known, forbid):
    """how badly an occupancy (bool res^3) breaks the constraints: (known voxels with no occupied voxel within 1
    voxel / known voxels, occupied voxels in forbidden space / occupied voxels)."""
    from scipy.ndimage import binary_dilation
    if not known.any() or not occ.any():
        return 1.0, 1.0
    near = binary_dilation(occ, np.ones((3, 3, 3), bool))
    return float((known & ~near).sum() / known.sum()), float((occ & forbid).sum() / occ.sum())


def attached(occ, known):
    """occupied voxels in 26-connected components that touch the known voxels (numpy bool res^3) -> (kept | known,
    voxels dropped)."""
    from scipy.ndimage import binary_dilation, label
    comp, _ = label(occ, structure=np.ones((3, 3, 3), bool))
    keep = np.unique(comp[binary_dilation(known, np.ones((3, 3, 3), bool)) & occ])
    out = np.isin(comp, keep[keep > 0]) | known
    return out, int(occ.sum() - (out & occ).sum())


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def sim_dict(sim):
    return {"scale": float(sim[0]), "R": np.asarray(sim[1]).tolist(), "t": np.asarray(sim[2]).tolist()}


def write_inputs(run_dir, prep, names, cond):
    """<run>/inputs/<name>.png (padded RGBA canvases) -> list of {name, path, offset, size}."""
    d = os.path.join(run_dir, "inputs")
    os.makedirs(d, exist_ok=True)
    recs = []
    for name in names:
        canvas, off = pad_for_crop(load_cond_rgba(prep, name, cond))
        path = os.path.join(d, f"{name}.png")
        Image.fromarray(canvas).save(path)
        recs.append({"name": name, "path": path, "offset": [int(off[0]), int(off[1])], "size": int(canvas.shape[0]),
                     "crop_expected": list(crop_box(canvas[..., 3])[0])})
    return recs


# ---------------------------------------------------------------------------- GenSfM (torch, GPU)
def setup_gensfm(root):
    """GenSfM's `trellis` package on the path, with the two things this stack needs: typing.Unpack (python 3.11+,
    used once as an annotation in trellis/utils/geometry_utils.py:800) and DINOv2 from the local torch hub dir
    (compute nodes have no internet; torch.hub.load probes GitHub first)."""
    import typing
    for k, v in (("ATTN_BACKEND", "sdpa"), ("ATTN_BACKEND_WITH_ATTN_BIAS", "sdpa"), ("SPCONV_ALGO", "native"),
                 ("SPARSE_BACKEND", "spconv")):  # GenSfM's README: torch SDPA, no flash-attn / xformers
        os.environ.setdefault(k, v)
    if not hasattr(typing, "Unpack"):
        import typing_extensions
        typing.Unpack = typing_extensions.Unpack
        typing.__all__.append("Unpack")
    if root not in sys.path:
        sys.path.insert(0, root)
    import torch
    local = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    if os.path.isdir(local) and not getattr(torch.hub.load, "_gensfm_local", False):
        hub_load = torch.hub.load

        def load(repo_or_dir, model, *a, **k):
            if repo_or_dir == "facebookresearch/dinov2":
                k.pop("source", None)
                return hub_load(local, model, *a, source="local", **k)
            return hub_load(repo_or_dir, model, *a, **k)
        load._gensfm_local = True
        torch.hub.load = load


def load_models(bundle, ss_enc_path, inputs, workdir, mesh=False, steps=None):
    """-> (evaluator with the bundle's models and DINOv2 loaded, TRELLIS ss encoder, preprocessing dict)."""
    import copy
    from trellis import evaluators, models
    from trellis.pipelines.gensfm import NATIVE_INFERENCE_OPTIONS, GenSfMPipeline
    pipe = GenSfMPipeline.from_pretrained(bundle)
    cfgs = dict(pipe.model_cfgs)
    if not mesh:
        cfgs.pop("slat_decoder_mesh")  # the Gaussians are all gen7 reads; no FlexiCubes pass
    options = copy.deepcopy(pipe.inference)
    options.update(NATIVE_INFERENCE_OPTIONS)
    if steps is not None:
        for key in ("ssuv_sampler_args", "slat_sampler_args"):
            options[key]["params"]["steps"] = steps
    ev = evaluators.VisualImageConditionedMultiPoseSparseFlowMatchingEvaluator(cfgs, inputs, output_dir=workdir, **options)
    for m in ev.models.values():
        m.eval()
    ev._init_image_cond_model()
    enc = models.from_pretrained(ss_enc_path).cuda().eval()
    return ev, enc, pipe.preprocessing


def seed_all(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stage1(ev, condition, seed, sampler=None, **params):
    """GenSfM stage 1 (trellis/pipelines/gensfm.py reconstruct + MultiPoseSparseFlowMatchingEvaluator._sample_ssuv):
    structure latent and per-view pose latents from noise, decoded. sampler: a replacement (pinned) sampler; params:
    sampler parameters that replace the bundle's (cfg_strength, ...). The noise is drawn exactly as in their code,
    so the same seed gives the same start with or without a replacement sampler."""
    import torch
    seed_all(seed)
    with torch.no_grad():
        if sampler is None and not params:
            return ev._sample_ssuv(cond=condition)[0]
        args = ev.get_inference_cond(condition, type="ssuv")
        den = ev.models["ssuv_denoiser"] if "ssuv_denoiser" in ev.models else ev.models["denoiser"]
        n, v, res, pres = condition.shape[0], condition.shape[1], den.resolution, den.pose_resolution
        x = torch.randn((n, den.shape_in_channels, res, res, res), dtype=condition.dtype, device=condition.device)
        P = torch.randn((n, v, den.pose_in_channels, pres, pres, pres), dtype=condition.dtype, device=condition.device)
        result = (sampler or ev.ssuv_sampler).sample(model=den, noise=(x, P), **args,
                                                     **{**ev.ssuv_sampler_params, **params}, verbose=False)
        return ev._decode_ssuv(*result.samples)


def solve_poses(ev, preds, K_known=None):
    """GenSfM's cameras from the decoded pose volumes: (V, 4, 4) world-to-camera, (V, 3, 3) normalised K, (V,)
    their residual. K_known (V, 3, 3) normalised crop K: PnP with it instead of the full DLT."""
    import torch
    with torch.no_grad():
        ssuv, uv = preds["ssuv_recon"].flatten(0, 1), preds["uv_volume_pred"].flatten(0, 1)
        if K_known is None:
            return ev._solve_pose_from_ssuv(ssuv, uv)
        old = ev.use_gt_intrinsics
        ev.use_gt_intrinsics = True
        try:
            return ev._solve_pose_from_ssuv(ssuv, uv, intrinsics_gt=K_known)
        finally:
            ev.use_gt_intrinsics = old


def stage2(ev, condition, occ, extr, intr):
    """GenSfM stage 2 on an occupancy (64^3 bool cuda) with cameras (V, 4, 4), (V, 3, 3): decoded representations."""
    import torch
    with torch.no_grad():
        noise = ev._make_randn_sparse_latent_from_ss(occ[None, None].int())
        if len(noise.coords) == 0:
            raise RuntimeError("no occupied voxel")
        uvs = ev._make_sparse_uvs_from_pose(noise, extr[None], intr[None])
        return ev._sample_slat(cond=condition, noise=noise, uvs=uvs)


def make_pinned_sampler(ev, ss_enc, known, forbid, log, pin_t=1.0, noise="pred"):
    """GenSfM's stage-1 sampler with the structure pinned (module docstring, p3). known, forbid: bool 64^3 cuda.
    Steps with t <= pin_t are pinned: the predicted structure x0 is decoded, known forced on and forbid off, the
    result re-encoded into the 16^3 latent cells that hold a constraint, and the next state rebuilt from that x0 and
    noise = "pred": the noise this step's prediction implies (as completion/trellis_complete.py; the other cells
          then get exactly the Euler step), or
    noise = "init": the run's initial noise in the constrained cells (inpainting by replacement: those cells follow
          the straight path noise -> pinned x0), the Euler step elsewhere.
    The pose latents always take the model's own step. log: list, one dict per step (the unpinned prediction)."""
    import torch
    import torch.nn.functional as F
    dec = ev.models["ss_decoder"]
    den = ev.models["ssuv_denoiser"] if "ssuv_denoiser" in ev.models else ev.models["denoiser"]
    cell = F.max_pool3d((known | forbid)[None, None].float(), known.shape[0] // den.resolution)
    n_known = max(int(known.sum()), 1)
    nz = dec.latent_channels

    class Pinned(type(ev.ssuv_sampler)):
        @torch.no_grad()
        def sample(self, model, noise, *a, **k):
            self.eps0 = noise[0]
            return super().sample(model, noise, *a, **k)

        @torch.no_grad()
        def sample_once(self, model, x_t_and_P_t, t, t_prev, cond=None, **kwargs):
            (x_prev, P_prev), out = super().sample_once(model, x_t_and_P_t, t, t_prev, cond, **kwargs)
            x_t, x0 = x_t_and_P_t[0], out.pred_x_0.clone()
            eps = self._xstart_to_eps(x_t, t, x0)
            occ = dec(x0[:, :nz])[0, 0] > 0
            pinned = bool(t <= pin_t)
            log.append({"t": float(t), "pinned": pinned, "occ": int(occ.sum()), "in_forbid": int((occ & forbid).sum()),
                        "known_missed": int((known & ~occ).sum()),
                        "violation": float(((occ & forbid).sum() + (known & ~occ).sum()) / n_known),
                        "x0_std": float(x0.std()), "eps_std": float(eps.std())})
            if not pinned:
                return (x_prev, P_prev), out
            z = ss_enc(((occ | known) & ~forbid)[None, None].float(), sample_posterior=False).to(x0.dtype)
            x0[:, :nz] = cell * z + (1 - cell) * x0[:, :nz]
            a_prev = self.sigma_min + (1 - self.sigma_min) * t_prev
            if noise == "init":
                x_prev = x_prev.clone()
                x_prev[:, :nz] = cell * ((1 - t_prev) * z + a_prev * self.eps0[:, :nz]) + (1 - cell) * x_prev[:, :nz]
            else:
                x_prev = (1 - t_prev) * x0 + a_prev * eps
            out.pred_x_t, out.pred_x_0 = x_prev, x0
            return (x_prev, P_prev), out
    return Pinned(ev.ssuv_sampler.sigma_min)


def render_views(ev, gs, extr, intr):
    """the Gaussians at cameras (V, 4, 4), (V, 3, 3): colour (V, 3, r, r) on black and coverage (V, r, r) in [0, 1]."""
    import torch
    from trellis.utils.render_utils import get_renderer
    renderer = get_renderer(gs, resolution=ev.render_resolution, bg_color=(0.0, 0.0, 0.0))
    white = torch.ones_like(gs.get_xyz)
    col, cov = [], []
    with torch.no_grad():
        for E, K in zip(extr, intr):
            col.append(renderer.render(gs, E, K)["color"].clamp(0, 1))
            cov.append(renderer.render(gs, E, K, colors_overwrite=white)["color"].mean(0).clamp(0, 1))
    return torch.stack(col), torch.stack(cov)


def save_reprojections(run_dir, inputs, colour, coverage):
    """reprojection-XX.png = [the 518 px input | the Gaussians at the camera]; -> per-view silhouette IoU."""
    ious = []
    for i in range(len(colour)):
        left = (inputs.condition[i].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        right = (colour[i].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(np.concatenate([left, right], 1)).save(os.path.join(run_dir, f"reprojection-{i:02d}.png"))
        a, b = inputs.rgba[i][3].numpy() > 0.5, coverage[i].cpu().numpy() > 0.5
        ious.append(float((a & b).sum() / max((a | b).sum(), 1)))
    return ious


def pose_block(gen_w2c, K_norm, recs, cams, frame, points, extra_init=None):
    """gensfm.json "pose" entry for one set of GenSfM cameras (numpy) -> (dict, {"cams": sim, "reproj": sim, "inliers":
    view indices}). Rotations are compared with our cameras aimed at GenSfM's principal point (cams_in_object).
    pair_rot_deg needs no alignment; "cams" = after similarity_from_cameras; "reproj" = after
    similarity_from_reprojection (started at "cams" and at extra_init, the lower reprojection kept). *_inliers =
    means over the views of camera_inliers."""
    K_px = [photo_K(k, r["offset"], r["crop"]) for k, r in zip(K_norm, recs)]
    gen_c2w, obj_c2w = w2c_to_c2w(gen_w2c), cams_in_object(cams, frame, [k[:2, 2] for k in K_px])
    sizes = [float(r["crop"][2] - r["crop"][0]) for r in recs]
    pair, inl = pair_rotation_errors(gen_c2w, obj_c2w), camera_inliers(gen_c2w, obj_c2w)
    off = pair[np.ix_(inl, inl)][~np.eye(len(inl), dtype=bool)]
    out = {"focal_ratio": [float(k[0, 0] / np.asarray(c["K"])[0, 0]) for k, c in zip(K_px, cams)],
           "pair_rot_deg": pair.round(2).tolist(), "inlier_views": [recs[i]["name"] for i in inl],
           "inlier_deg": CAM_INLIER_DEG, "pair_rot_deg_inliers_mean": float(off.mean()) if len(off) else None}
    sims = {"inliers": inl}

    def entry(sim):
        px = np.array(reprojection_error(points, gen_w2c, K_px, sim, frame, cams))
        e = dict(similarity=sim_dict(sim), **pose_agreement(gen_c2w, obj_c2w, sim), reproj_px=px.tolist(),
                 reproj_rel=(px / sizes).tolist())
        e.update(rot_deg_inliers=float(np.mean(np.array(e["rot_deg"])[inl])),
                 trans_rel_inliers=float(np.mean(np.array(e["trans_rel"])[inl])),
                 reproj_px_inliers=float(px[inl].mean()), reproj_rel_inliers=float((px / sizes)[inl].mean()))
        return e
    try:
        sims["cams"] = similarity_from_cameras(gen_c2w, obj_c2w)
    except ValueError as e:
        return dict(out, error=str(e)), sims
    out["cams"] = entry(sims["cams"])
    if len(inl) >= 2:
        best = None
        for init in [sims["cams"]] + ([extra_init] if extra_init is not None else []):
            try:
                sim = similarity_from_reprojection(points[:2000], gen_w2c, K_px, cams, frame, init, inl, sizes)
                e = entry(sim)
                if np.isfinite(e["reproj_px_inliers"]) and (best is None or e["reproj_px_inliers"] < best[1]["reproj_px_inliers"]):
                    best = (sim, e)
            except Exception as ex:
                out["reproj_error"] = repr(ex)
        if best is not None:
            sims["reproj"], out["reproj"] = best
    if len(cams) >= 3:
        from register import similarity_gap, umeyama
        cen = umeyama(gen_c2w[:, :3, 3], obj_c2w[:, :3, 3])
        out["centres_umeyama"] = dict(similarity_gap(sims["cams"], cen), scale=float(cen[0]))
    return out, sims


def sub_points(raw, n=20000, seed=0):
    keep = np.flatnonzero(np.asarray(raw["opacity"]) >= 0.1)
    keep = keep[np.random.default_rng(seed).choice(len(keep), min(n, len(keep)), replace=False)]
    return np.asarray(raw["xyz"], np.float64)[keep]


def write_cameras(run_dir, extr, intr, recs, extra=None):
    """cameras.json as GenSfM's example_multi_image.export_result writes it, plus the prep view names, the K in photo
    pixels and the canvas offsets."""
    from trellis.pipelines.gensfm import source_intrinsics
    crops = [{"crop_normalized": (np.array(r["crop"], np.float64).reshape(2, 2) / r["size"]).tolist()} for r in recs]
    cams = {"convention": "OpenCV world-to-camera; normalized complete K; data coordinates are Z-up",
            "intrinsics": np.asarray(intr).tolist(), "extrinsics": np.asarray(extr).tolist(),
            "intrinsics_source": source_intrinsics(np.asarray(intr), crops),
            "source_frame": "the padded canvas inputs/<name>.png", "data_to_mesh": DATA_TO_MESH,
            "gt_assisted_alignment": False, "names": [r["name"] for r in recs],
            "intrinsics_photo_px": [photo_K(k, r["offset"], r["crop"]).tolist() for k, r in zip(np.asarray(intr), recs)],
            "canvas_offset_in_photo": [r["offset"] for r in recs], "crop_on_canvas": [r["crop"] for r in recs]}
    cams.update(extra or {})
    with open(os.path.join(run_dir, "cameras.json"), "w") as f:
        json.dump(jsonable(cams), f, indent=1)


class Context:
    def __init__(self, args):
        self.args, self.prep = args, args.prep
        self.frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
        self.grids = load_grids(os.path.join(args.prep, "grids.npz"))
        with open(os.path.join(args.prep, "views", "cams.json")) as f:
            all_cams = json.load(f)
        by_name = {c["name"]: i for i, c in enumerate(all_cams)}
        picks = [by_name[n] for n in args.views] if args.views else choose_views(all_cams, self.frame.centre, args.n_views)
        self.cams = [all_cams[i] for i in picks]
        self.names = [c["name"] for c in self.cams]
        d = view_dirs(self.cams, self.frame.centre)
        self.view_angles = np.degrees(np.arccos(np.clip(d @ d.T, -1, 1)))
        self.torch = None  # set by main once GenSfM is on the path (refresh_pose runs without it)
        self.ev = self.ss_enc = None
        self.pass1 = self.p3_sim = None  # the p2 run of this process; p3's similarity (shared by its variants)

    def run_dir(self, run):
        return os.path.join(self.args.out, f"gensfm_{run}{self.args.tag}")

    def base_info(self, run, cond, recs):
        a = self.args
        return {"run": run, "cond": cond, "views": self.names, "view_rule": VIEW_RULE if not a.views else "--views",
                "view_image_names": [c.get("image_name") for c in self.cams],
                "view_visible_px": [c.get("visible_px") for c in self.cams],
                "view_angles_deg": self.view_angles.round(2).tolist(), "seed": a.seed,
                "steps": self.ev.ssuv_sampler_params.get("steps"), "stage1_sampler": dict(self.ev.ssuv_sampler_params),
                "stage2_sampler": dict(self.ev.slat_sampler_params), "inputs": recs, "bundle": a.bundle,
                "gensfm_root": a.gensfm, "ss_encoder": a.ss_enc}

    def known_K_np(self, recs):
        """our intrinsics as GenSfM's normalised crop K, (V, 3, 3)."""
        return np.stack([crop_K(c["K"], r["offset"], r["crop"]) for c, r in zip(self.cams, recs)])

    def known_K(self, recs):
        return self.torch.tensor(self.known_K_np(recs), dtype=self.torch.float32, device="cuda")


def prepare_inputs(ctx, run_dir, cond):
    """inputs/ + GenSfM's InputViews (its own crop, checked against crop_box) -> (recs with "crop", InputViews)."""
    from trellis.pipelines.gensfm import InputViews
    recs = write_inputs(run_dir, ctx.prep, ctx.names, cond)
    inputs = InputViews([r["path"] for r in recs], CROP_RATIO)
    for r, rec in zip(recs, inputs.records):
        r["crop"] = [int(v) for v in rec["crop_pixels"]]
        if r["crop"] != r["crop_expected"]:
            print(f"[WARN] view {r['name']}: GenSfM crop {r['crop']} != expected {r['crop_expected']}", flush=True)
        if r["crop"][2] - r["crop"][0] != 2 * int(round((r["size"] - 2 * PAD_MARGIN) / 2)):
            print(f"[WARN] view {r['name']}: crop {r['crop']} is not the full x{CROP_RATIO} box", flush=True)
    return recs, inputs


def vae_round_trip(ctx, occ, x_latent):
    """is GenSfM's stage-1 structure latent TRELLIS' ss VAE space? occupancy -> TRELLIS ss encoder -> their decoder:
    IoU with the occupancy, and how far the re-encoded latent is from the generated one."""
    torch = ctx.torch
    with torch.no_grad():
        z = ctx.ss_enc(occ[None, None].float(), sample_posterior=False)
        back = ctx.ev.models["ss_decoder"](z)[0, 0] > 0
        nz = z.shape[1]
        x = x_latent[:, :nz].float()
        return {"iou": float((back & occ).sum() / (back | occ).sum().clamp_min(1)),
                "latent_rel_err": float((z.float() - x).norm() / x.norm().clamp_min(1e-9)),
                "latent_cosine": float(torch.nn.functional.cosine_similarity(z.float().flatten(), x.flatten(), dim=0))}


def finish_run(ctx, run_dir, info, recs, inputs, gs, raw, extr, intr, occ, preds, extr_pnp, t0):
    """what every run writes after its Gaussians exist: reprojections, cameras.json, stage1.npz, gensfm.json."""
    torch = ctx.torch
    colour, coverage = render_views(ctx.ev, gs, extr, intr)
    info["self_reproj_iou"] = save_reprojections(run_dir, inputs, colour, coverage)
    extr_np, intr_np = extr.double().cpu().numpy(), intr.double().cpu().numpy()
    extra = {}
    if extr_pnp is not None:
        extra["extrinsics_pnp_our_K"] = extr_pnp
        extra["intrinsics_our_K"] = ctx.known_K(recs).double().cpu().numpy()
    write_cameras(run_dir, extr_np, intr_np, recs, extra)
    coords = occ.nonzero().cpu().numpy().astype(np.uint8)
    np.savez_compressed(os.path.join(run_dir, "stage1.npz"), coords64=coords, extrinsics=extr_np, intrinsics=intr_np,
                        names=np.asarray(ctx.names), x_latent=preds["x_pred_latent"][0].float().cpu().numpy(),
                        **({"extrinsics_pnp": extr_pnp} if extr_pnp is not None else {}))
    info.update(voxels=int(len(coords)), gaussians=int(len(raw["xyz"])),
                opaque=int((np.asarray(raw["opacity"]) >= 0.1).sum()), seconds=round(time.time() - t0, 1),
                peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
    with open(os.path.join(run_dir, "gensfm.json"), "w") as f:
        json.dump(jsonable(info), f, indent=1)
    return info


def pnp_poses(ctx, preds, recs):
    """GenSfM's pose volumes solved with OUR intrinsics (their solve_pnp_known_k): (V, 4, 4) numpy or None."""
    try:
        e, _, _ = solve_poses(ctx.ev, preds, ctx.known_K(recs))
        e = e.double().cpu().numpy()
        if not np.isfinite(e).all() or (np.linalg.det(e[:, :3, :3]) < 0.5).any():
            raise RuntimeError("non-rigid or non-finite PnP pose")
        return e
    except Exception as ex:  # their PnP is an extra here: the run does not depend on it
        print(f"[WARN] PnP with our K failed: {ex}", flush=True)
        return None


def pose_line(p):
    """one log line of a pose_block entry."""
    c, r = p.get("cams", {}), p.get("reproj", {})
    nan = float("nan")
    return (f"views agreeing with ours {p.get('inlier_views')} (pairwise rotation error "
            f"{p.get('pair_rot_deg_inliers_mean') or nan:.1f} deg), after the camera similarity rot "
            f"{c.get('rot_deg_inliers', nan):.1f} deg / centre {c.get('trans_rel_inliers', nan):.3f}, after the "
            f"reprojection fit {r.get('reproj_px_inliers', nan):.1f} px ({100 * r.get('reproj_rel_inliers', nan):.1f}% of the crop)")


def pose_blocks(ctx, extr, intr, extr_pnp, recs, pts):
    """gensfm.json "pose": {"dlt": GenSfM's own cameras, "pnp_our_K": its pose volumes solved with our intrinsics}."""
    out, pnp = {}, {}
    if extr_pnp is not None:
        out["pnp_our_K"], pnp = pose_block(extr_pnp, ctx.known_K_np(recs), recs, ctx.cams, ctx.frame, pts)
    out["dlt"], _ = pose_block(extr, intr, recs, ctx.cams, ctx.frame, pts, pnp.get("reproj"))
    return out


def refresh_pose(ctx, run):
    """recompute gensfm.json "pose" of a finished p1 / p2 run from its files (CPU, no GenSfM): after a change of the
    pose measures every run reports the same ones."""
    run_dir = ctx.run_dir(run)
    path = os.path.join(run_dir, "gensfm.json")
    with open(path) as f:
        info = json.load(f)
    if info["views"] != ctx.names:
        raise RuntimeError(f"{run_dir} used views {info['views']}, the rule gives {ctx.names}")
    with np.load(os.path.join(run_dir, "stage1.npz")) as z:
        extr, intr = z["extrinsics"], z["intrinsics"]
        extr_pnp = z["extrinsics_pnp"] if "extrinsics_pnp" in z.files else None
    pts = sub_points(load_raw(os.path.join(run_dir, "gen_gs_raw.npz")))
    info["pose"] = pose_blocks(ctx, extr, intr, extr_pnp, info["inputs"], pts)
    with open(path, "w") as f:
        json.dump(jsonable(info), f, indent=1)
    print(f"[{run}] pose refreshed: {pose_line(info['pose']['dlt'])}", flush=True)


def run_views(ctx, run, cond):
    """p1 / p2: GenSfM as released on 4 prep views -> gen_gs_raw.npz (model frame, with its cameras)."""
    torch, ev, a = ctx.torch, ctx.ev, ctx.args
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    run_dir = ctx.run_dir(run)
    recs, inputs = prepare_inputs(ctx, run_dir, cond)
    condition = inputs.condition[None].to(ev.device)
    preds = stage1(ev, condition, a.seed)
    extr, intr, dlt_err = solve_poses(ev, preds)
    if not torch.isfinite(extr).all() or not torch.isfinite(intr).all():
        raise RuntimeError("non-finite predicted camera parameters")
    occ = preds["ss_recon"][0, 0].bool()
    out = stage2(ev, condition, occ, extr, intr)
    gs = out["gaussian"][0]
    raw = from_trellis_gaussian(gs)
    extr_np, intr_np = extr.double().cpu().numpy(), intr.double().cpu().numpy()
    raw_cams = save_raw(os.path.join(run_dir, "gen_gs_raw.npz"), **raw_with_cameras(raw, extr_np, ctx.names))
    info = ctx.base_info(run, cond, recs)
    pts = sub_points(raw)
    info["dlt_residual"] = dlt_err.cpu().numpy().tolist()
    extr_pnp = pnp_poses(ctx, preds, recs)
    info["pose"] = pose_blocks(ctx, extr_np, intr_np, extr_pnp, recs, pts)
    info["vae_round_trip"] = vae_round_trip(ctx, occ, preds["x_pred_latent"])
    if a.mesh:
        try:
            from pathlib import Path
            import example_multi_image as ex
            exp = Path(run_dir) / "their_export"
            exp.mkdir(exist_ok=True)
            ex.export_result(out, extr, intr, inputs, exp)
            info["their_export"] = str(exp)
        except Exception as e:
            info["their_export_error"] = repr(e)
            traceback.print_exc()
    finish_run(ctx, run_dir, info, recs, inputs, gs, raw, extr, intr, occ, preds, extr_pnp, t0)
    print(f"[{run}] {info['voxels']} voxels, {info['gaussians']} Gaussians; {pose_line(info['pose']['dlt'])}; own "
          f"reprojection IoU {np.mean(info['self_reproj_iou']):.3f}; VAE round trip IoU "
          f"{info['vae_round_trip']['iou']:.3f}; {info['seconds']} s, peak {info['peak_gb']} GB -> {run_dir}", flush=True)
    return {"raw": raw_cams, "occ": occ.cpu().numpy(), "extr": extr_np, "intr": intr_np, "extr_pnp": extr_pnp,
            "dir": run_dir}  # raw as the file holds it (with the cameras), as load_pass1


def load_pass1(ctx, run_dir):
    """a finished p2 run from disk, as run_views returns it."""
    raw = load_raw(os.path.join(run_dir, "gen_gs_raw.npz"))
    with np.load(os.path.join(run_dir, "stage1.npz")) as z:
        names = [str(n) for n in z["names"]]
        if names != ctx.names:
            raise RuntimeError(f"{run_dir} used views {names}, this run {ctx.names}")
        occ = np.zeros((64,) * 3, bool)
        occ[tuple(z["coords64"].astype(np.int64).T)] = True
        return {"raw": raw, "occ": occ, "extr": z["extrinsics"], "intr": z["intrinsics"],
                "extr_pnp": z["extrinsics_pnp"] if "extrinsics_pnp" in z.files else None, "dir": run_dir}


def p3_similarity(ctx, pass1, recs):
    """candidates for p_obj = s R p_gen + t (the FULL similarity: the model's up need not be the scene's) and their
    grid violation on the pass-1 occupancy -> (dict name -> entry, chosen name, chosen (s, R, t))."""
    import register as reg
    a, obj_c2w = ctx.args, cams_in_object(ctx.cams, ctx.frame)
    gen_c2w = w2c_to_c2w(pass1["extr"])
    pts = sub_points(pass1["raw"])
    sims, pnp = {}, {}
    if pass1.get("extr_pnp") is not None:
        _, pnp = pose_block(pass1["extr_pnp"], ctx.known_K_np(recs), recs, ctx.cams, ctx.frame, pts)
        if "cams" in pnp:
            sims["cams_pnp"] = pnp["cams"]
    _, dlt = pose_block(pass1["extr"], pass1["intr"], recs, ctx.cams, ctx.frame, pts, pnp.get("reproj"))
    sims.update({k: dlt[k] for k in ("cams", "reproj") if k in dlt})
    if len(gen_c2w) >= 3:
        sims["centres"] = reg.umeyama(gen_c2w[:, :3, 3], obj_c2w[:, :3, 3])
    reg_info = None
    try:
        _, reg_info = reg.register(pass1["raw"], ctx.prep, a.reg_mode, a.seed)
        sims["register"] = (reg_info["scale"], np.asarray(reg_info["R"]), np.asarray(reg_info["t"]))
    except Exception as e:
        print(f"[p3] candidate register failed: {e}", flush=True)
    sims = {k: (float(v[0]), np.asarray(v[1]), np.asarray(v[2])) for k, v in sims.items() if np.isfinite(v[0]) and v[0] > 0}
    if not sims:
        raise RuntimeError("no similarity candidate")
    # GenSfM's own cameras (the views that agree with ours) as a second witness: under the right similarity our
    # cameras see the pass-1 points near where GenSfM's do. It separates the placements a symmetric shape leaves open.
    inl = dlt["inliers"]
    K_px = [photo_K(k, r["offset"], r["crop"]) for k, r in zip(pass1["intr"], recs)]
    sizes = np.array([float(r["crop"][2] - r["crop"][0]) for r in recs])
    cands = {}
    for name, sim in sims.items():
        known, forbid = resample_grids(ctx.grids, sim)
        missed, spill = grid_violation(pass1["occ"], known, forbid)
        lost = known_outside(ctx.grids, sim)
        px = np.array(reprojection_error(pts, pass1["extr"], K_px, sim, ctx.frame, ctx.cams)) / sizes
        cam = float(min(px[inl].mean(), 1.0)) if len(inl) >= 2 else 0.0
        cands[name] = dict(sim_dict(sim), known64=int(known.sum()), forbid64=int(forbid.sum()), known_missed=missed,
                           occ_in_forbid=spill, known_outside_cube=lost, camera_reproj_rel=cam,
                           score=lost + (1 - lost) * missed + spill + cam)
        print(f"[p3] similarity {name:9s}: scale {sim[0]:.3f}, known missed {missed:.3f}, occupancy in forbidden "
              f"{spill:.3f}, known outside the cube {lost:.3f}, GenSfM's cameras off by {100 * cam:.1f}% of the crop "
              f"-> score {cands[name]['score']:.3f}", flush=True)
    chosen = a.p3_sim if a.p3_sim != "auto" else min(cands, key=lambda n: cands[n]["score"])
    if chosen not in sims:
        raise RuntimeError(f"--p3_sim {chosen}: not available ({list(sims)})")
    for name in cands:
        cands[name]["gap_to_chosen"] = reg.similarity_gap(sims[name], sims[chosen])
    if reg_info is not None:
        cands["register"].update({k: reg_info[k] for k in ("candidate", "mean_iou", "chamfer", "colour", "margin", "yaw", "tilt")})
    return cands, chosen, sims[chosen]


def parse_variant(text, a):
    """"name:pin_t=0.5,noise=init,cfg=3,noop=1" -> dict (name '' = the plain gensfm_p3 dir; defaults from the flags)."""
    name, _, opts = text.partition(":")
    v = {"name": "" if name in ("", "default") else name, "pin_t": a.p3_pin_t, "noise": a.p3_noise, "cfg": a.p3_cfg,
         "noop": False}
    for kv in filter(None, opts.split(",")):
        k, _, val = kv.partition("=")
        if k not in v or k == "name":
            raise ValueError(f"--p3_variants {text}: unknown option {k}")
        v[k] = val if k == "noise" else bool(int(val)) if k == "noop" else float(val)
    if v["noise"] not in ("pred", "init"):
        raise ValueError(f"--p3_variants {text}: noise is pred or init")
    return v


def run_p3(ctx, var):
    """two-pass pinned GenSfM (module docstring) -> gen_gs.npz in the scene's world frame. var: parse_variant."""
    import register as reg
    torch, ev, a = ctx.torch, ctx.ev, ctx.args
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    run = "p3" + (f"_{var['name']}" if var["name"] else "")
    run_dir = ctx.run_dir(run)
    pass1 = ctx.pass1 or load_pass1(ctx, os.path.join(a.out, f"gensfm_{a.p3_from}"))
    recs, inputs = prepare_inputs(ctx, run_dir, RUN_COND["p3"])
    if ctx.p3_sim is None:
        ctx.p3_sim = p3_similarity(ctx, pass1, recs)
    cands, chosen, sim = ctx.p3_sim
    known_np, forbid_np = resample_grids(ctx.grids, sim)
    if not known_np.any():
        raise RuntimeError("no known voxel inside the model cube under the chosen similarity")
    known, forbid = torch.from_numpy(known_np).cuda(), torch.from_numpy(forbid_np).cuda()
    condition = inputs.condition[None].to(ev.device)
    params = {} if var["cfg"] is None else {"cfg_strength": float(var["cfg"])}
    log = []
    if var["noop"]:  # control: the replacement sampler with nothing to pin must give pass 1 again
        none = torch.zeros_like(known)
        preds = stage1(ev, condition, a.seed, make_pinned_sampler(ev, ctx.ss_enc, none, none, log), **params)
        occ = preds["ss_recon"][0, 0].bool().cpu().numpy()
        iou = float((occ & pass1["occ"]).sum() / max((occ | pass1["occ"]).sum(), 1))
        print(f"[{run}] control without constraints: {int(occ.sum())} voxels, IoU with pass 1 {iou:.4f}; predicted "
              f"occupancy per step {[s['occ'] for s in log]}", flush=True)
        with open(os.path.join(run_dir, "gensfm.json"), "w") as f:
            json.dump(jsonable({"run": run, "noop": True, "voxels": int(occ.sum()), "iou_with_pass1": iou, "steps": log}), f, indent=1)
        return
    sampler = make_pinned_sampler(ev, ctx.ss_enc, known, forbid, log, var["pin_t"], var["noise"])
    preds = stage1(ev, condition, a.seed, sampler, **params)
    free_occ = preds["ss_recon"][0, 0].bool()
    occ_np, n_float = attached(((free_occ | known) & ~forbid).cpu().numpy(), known_np)
    occ = torch.from_numpy(occ_np).cuda()

    pred_extr, pred_intr, dlt_err = solve_poses(ev, preds)
    pred_ok = bool(torch.isfinite(pred_extr).all() and torch.isfinite(pred_intr).all())
    our_extr = np.stack([model_extrinsics(c["c2w"], ctx.frame, sim) for c in ctx.cams])
    our_intr = ctx.known_K(recs)
    if a.p3_cams == "ours":
        extr, intr = torch.tensor(our_extr, dtype=torch.float32, device="cuda"), our_intr
    else:
        if not pred_ok:
            raise RuntimeError("non-finite pass-2 cameras (--p3_cams pred)")
        extr, intr = pred_extr, pred_intr
    out = stage2(ev, condition, occ, extr, intr)
    gs = out["gaussian"][0]
    raw = from_trellis_gaussian(gs)
    extr_np = extr.double().cpu().numpy()
    save_raw(os.path.join(run_dir, "gen_gs_model.npz"), **raw_with_cameras(raw, extr_np, ctx.names))
    world = reg.apply_similarity(raw, ctx.frame, *sim)
    np.savez(os.path.join(run_dir, "gen_gs.npz"), **world)

    info = ctx.base_info(run, RUN_COND["p3"], recs)
    pts = sub_points(raw)
    p1o = pass1["occ"]
    p3 = {"pass1": pass1["dir"], "variant": var, "candidates": cands, "chosen": chosen, "similarity": sim_dict(sim),
          "known64": int(known_np.sum()), "forbid64": int(forbid_np.sum()),
          "known_outside_cube": known_outside(ctx.grids, sim), "pass1_voxels": int(p1o.sum()),
          "pass1_violation": dict(zip(("known_missed", "occ_in_forbid"), grid_violation(p1o, known_np, forbid_np))),
          "steps": log, "violation_mean": float(np.mean([s["violation"] for s in log])),
          "violation_first_last": [log[0]["violation"], log[-1]["violation"]],
          "final_free_voxels": int(free_occ.sum()), "final_in_forbid": int((free_occ & forbid).sum()),
          "final_known_missed": int((known & ~free_occ).sum()), "detached_voxels_dropped": n_float,
          # where the result differs from pass 1: voxels of pass 1 kept, voxels added outside pass 1 and the pins
          "pass1_kept": float((occ_np & p1o).sum() / max(p1o.sum(), 1)),
          "new_voxels": int((occ_np & ~p1o & ~known_np).sum()), "stage2_cameras": a.p3_cams}
    if pred_ok:  # GenSfM's pass-2 cameras against ours, both in the model frame: no alignment involved
        pe, pk = pred_extr.double().cpu().numpy(), pred_intr.double().cpu().numpy()
        K_px = [photo_K(k, r["offset"], r["crop"]) for k, r in zip(pk, recs)]
        obj_c2w = cams_in_object(ctx.cams, ctx.frame, [k[:2, 2] for k in K_px])
        np.savez_compressed(os.path.join(run_dir, "pass2_cameras.npz"), extrinsics=pe, intrinsics=pk, names=np.asarray(ctx.names))
        p3["pred_pose_vs_ours"] = dict(pose_agreement(w2c_to_c2w(pe), obj_c2w, sim),
                                       reproj_px=reprojection_error(pts, pe, K_px, sim, ctx.frame, ctx.cams),
                                       focal_ratio=[float(k[0, 0] / np.asarray(c["K"])[0, 0]) for k, c in zip(K_px, ctx.cams)],
                                       dlt_residual=dlt_err.cpu().numpy().tolist())
        info["pose"] = {"dlt": pose_block(pe, pk, recs, ctx.cams, ctx.frame, pts)[0]}
    # the placement we wrote against register.py's own answer on the same Gaussians
    try:
        views = reg.load_views(ctx.prep, ctx.frame)
        iou, col = reg.view_terms(pts @ (sim[0] * sim[1]).T + sim[2], _sub_rgb(raw), views)
        placed = {"scale": sim[0], "R": sim[1].tolist(), "t": sim[2].tolist(),
                  "iou": {v["name"]: float(x) for v, x in zip(views, iou)}}
        p3["placement"] = {"iou": placed["iou"], "mean_iou": float(iou.mean()), "colour": float(col.mean())}
        reg.preview(raw, ctx.prep, placed, os.path.join(run_dir, "register_preview.jpg"), seed=a.seed)
        if not a.p3_no_residual:
            _, rinfo = reg.register(raw, ctx.prep, a.reg_mode, a.seed)  # raw has no cameras: shape, silhouettes, colour
            p3["register_residual"] = dict(reg.similarity_gap(sim, (rinfo["scale"], np.asarray(rinfo["R"]), np.asarray(rinfo["t"]))),
                                           register_candidate=rinfo["candidate"], register_mean_iou=rinfo["mean_iou"],
                                           register_scale=rinfo["scale"])
    except Exception as e:
        p3["register_error"] = repr(e)
        traceback.print_exc()
    info["p3"] = p3
    info["vae_round_trip"] = vae_round_trip(ctx, occ, preds["x_pred_latent"])
    finish_run(ctx, run_dir, info, recs, inputs, gs, raw, extr, intr, occ, preds, None, t0)
    rr = p3.get("register_residual", {})
    nan = float("nan")
    print(f"[{run}] pin_t {var['pin_t']}, noise {var['noise']}, cfg {var['cfg']}; similarity {chosen} (scale {sim[0]:.3f}); "
          f"pinned {p3['known64']} known / {p3['forbid64']} forbidden voxels; predicted occupancy per step "
          f"{[s['occ'] for s in log]}; last free prediction {p3['final_free_voxels']} voxels with {p3['final_in_forbid']} "
          f"in forbidden space and {p3['final_known_missed']} known missed; result {info['voxels']} voxels (pass 1: "
          f"{p3['pass1_voxels']}, {100 * p3['pass1_kept']:.0f}% of them kept, {p3['new_voxels']} new outside pass 1 and "
          f"the pins, {n_float} detached dropped), {info['gaussians']} Gaussians; placement IoU "
          f"{p3.get('placement', {}).get('mean_iou', nan):.3f}, own reprojection IoU {np.mean(info['self_reproj_iou']):.3f}; "
          f"vs register.py: rot {rr.get('rot_deg', nan):.2f} deg, scale x{rr.get('scale_ratio', nan):.3f}, t "
          f"{rr.get('t_dist', nan):.4f}; {info['seconds']} s, peak {info['peak_gb']} GB -> {run_dir}", flush=True)


def _sub_rgb(raw, n=20000, seed=0):
    """SH0 colours of sub_points(raw, n, seed)'s points."""
    import register as reg
    keep = np.flatnonzero(np.asarray(raw["opacity"]) >= 0.1)
    keep = keep[np.random.default_rng(seed).choice(len(keep), min(n, len(keep)), replace=False)]
    return reg.sh0_rgb(np.asarray(raw["f_dc"])[keep])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="output/completion/complete_gen7/<NAME>/k<k>")
    ap.add_argument("--runs", nargs="+", default=["p1", "p2", "p3"], choices=["load", "p1", "p2", "p3"],
                    help="load = models only (smoke)")
    ap.add_argument("--tag", default="", help="suffix of the run dirs (variants)")
    ap.add_argument("--views", nargs="+", default=None, help="prep view names in feeding order (default: VIEW_RULE)")
    ap.add_argument("--n_views", type=int, default=MAX_VIEWS)
    ap.add_argument("--seed", type=int, default=1, help="GenSfM's default")
    ap.add_argument("--steps", type=int, default=None, help="denoising steps of both stages (bundle: 25)")
    ap.add_argument("--p1_cond", default=RUN_COND["p1"], choices=CONDS)
    ap.add_argument("--p2_cond", default=RUN_COND["p2"], choices=CONDS)
    ap.add_argument("--p3_from", default="p2", help="pass-1 run name (in this process, else <out>/gensfm_<name>)")
    ap.add_argument("--p3_sim", default="auto", choices=["auto", "cams", "reproj", "centres", "cams_pnp", "register"])
    ap.add_argument("--p3_cams", default="ours", choices=["ours", "pred"], help="stage-2 cameras of p3")
    ap.add_argument("--p3_pin_t", type=float, default=P3_PIN_T,
                    help="p3: steps with t <= this are pinned (1 = every step; 0.5 = the steps after the guidance interval)")
    ap.add_argument("--p3_noise", default="pred", choices=["pred", "init"], help="p3: make_pinned_sampler's noise")
    ap.add_argument("--p3_cfg", type=float, default=None, help="p3: stage-1 guidance strength (default: the bundle's 7.5)")
    ap.add_argument("--p3_variants", nargs="+", default=None,
                    help="several p3 runs in one job: name:pin_t=..,noise=..,cfg=..,noop=1 -> gensfm_p3_<name> "
                         "('default' = gensfm_p3; noop = control without constraints)")
    ap.add_argument("--p3_no_residual", action="store_true", help="p3: skip register.py on the result (the residual)")
    ap.add_argument("--reg_mode", default="free", choices=["auto", "upright", "free"],
                    help="register.py mode of p3's register candidate and residual (free: all 24 cube rotations; a "
                         "generator's up is the object's own, not the scene's)")
    ap.add_argument("--mesh", action="store_true", help="also GenSfM's own export (mesh.glb, mesh reprojections)")
    ap.add_argument("--gensfm", default=GENSFM_ROOT)
    ap.add_argument("--bundle", default=GENSFM_BUNDLE)
    ap.add_argument("--ss_enc", default=SS_ENC)
    ap.add_argument("--workdir", default=None, help="scratch dir of the evaluator (default: a temp dir)")
    ap.add_argument("--refresh_pose", action="store_true",
                    help="no generation: recompute gensfm.json 'pose' of the finished --runs (p1 / p2) from their files (CPU)")
    args = ap.parse_args()
    if args.n_views < 2 or args.n_views > MAX_VIEWS or (args.views and not 2 <= len(args.views) <= MAX_VIEWS):
        ap.error(f"GenSfM takes 2 to {MAX_VIEWS} views")
    try:
        variants = [parse_variant(v, args) for v in (args.p3_variants or ["default"])]
    except ValueError as e:
        ap.error(str(e))
    RUN_COND.update(p1=args.p1_cond, p2=args.p2_cond, p3=args.p2_cond)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    ctx = Context(args)
    if args.refresh_pose:
        for run in [r for r in args.runs if r in ("p1", "p2")]:
            refresh_pose(ctx, run)
        return
    setup_gensfm(args.gensfm)
    import tempfile
    import torch
    ctx.torch = torch
    print(f"[views] {ctx.names} (photos {[c.get('image_name') for c in ctx.cams]}; rule: "
          f"{VIEW_RULE if not args.views else '--views'}); visible px {[c.get('visible_px') for c in ctx.cams]}; "
          f"smallest angle between two of them {np.sort(ctx.view_angles, 1)[:, 1].min():.1f} deg, largest "
          f"{ctx.view_angles.max():.1f} deg", flush=True)
    work = args.workdir or tempfile.mkdtemp(prefix="gensfm-")
    os.makedirs(work, exist_ok=True)
    from trellis.pipelines.gensfm import InputViews
    probe = write_inputs(os.path.join(work, "probe"), ctx.prep, ctx.names, "gw")
    ctx.ev, ctx.ss_enc, pre = load_models(args.bundle, args.ss_enc, InputViews([r["path"] for r in probe], CROP_RATIO),
                                          work, args.mesh, args.steps)
    print(f"[LOAD OK] torch {torch.__version__}, {torch.cuda.get_device_name(0)}, preprocessing {pre}, models "
          f"{list(ctx.ev.models)}, {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB", flush=True)
    jobs = []  # (run dir name, callable)
    for run in [r for r in args.runs if r != "load"]:
        if run == "p3":
            jobs += [("p3" + (f"_{v['name']}" if v["name"] else ""), lambda v=v: run_p3(ctx, v)) for v in variants]
        else:
            jobs.append((run, lambda run=run: run_views(ctx, run, RUN_COND[run])))
    failed = []
    for run, fn in jobs:
        try:
            res = fn()
            if run == args.p3_from:
                ctx.pass1 = res
        except Exception as e:
            traceback.print_exc()
            os.makedirs(ctx.run_dir(run), exist_ok=True)
            with open(os.path.join(ctx.run_dir(run), "failed.json"), "w") as f:
                json.dump({"run": run, "error": repr(e), "traceback": traceback.format_exc()}, f, indent=1)
            failed.append(run)
        else:
            if os.path.exists(os.path.join(ctx.run_dir(run), "failed.json")):
                os.remove(os.path.join(ctx.run_dir(run), "failed.json"))
    if not args.workdir:
        shutil.rmtree(work, ignore_errors=True)
    if failed:
        print(f"[ERROR] failed runs: {failed}", flush=True)
        sys.exit(1)
    print(f"[INFO] gensfm OK: {[j[0] for j in jobs]}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
