"""Pick a subset of training views that covers the scene, for captures with far more photos than training needs.

Used by Scene (train.py --max_train_views N [--view_select fps|stride]). Test views are never touched, so the
numbers stay comparable with a full run. Pure numpy: no torch, no CUDA extensions, so it imports on a login node.

Why farthest-point sampling: the goal is "the N photos that explain as much of the scene as possible", i.e. spread
over the capture rather than N in a row. FPS on the camera pose gives exactly that - each new view is the one
furthest from everything chosen so far - and it is what the scene-inpainting key plan already uses (GLOSSARY "FPS
key plan"). Position alone would happily pick two cameras standing together and looking opposite ways, so the
feature is the camera centre (in units of the scene radius) plus its viewing direction, weighted by --view_dir_weight.
"""
import numpy as np


def camera_poses(cam_infos):
    """Camera centres and unit viewing directions in world space, (N, 3) each.

    CameraInfo carries the world-to-camera rotation as R.T and the translation as T, so
    W2C = [[R.T, T], [0, 1]] and C2W = [[R, -R @ T], [0, 1]]: the centre is -R @ T and the forward axis is R[:, 2].
    """
    centres, dirs = [], []
    for cam in cam_infos:
        R = np.asarray(cam.R, dtype=np.float64)
        T = np.asarray(cam.T, dtype=np.float64).reshape(3)
        centres.append(-R @ T)
        d = R[:, 2]
        n = np.linalg.norm(d)
        dirs.append(d / n if n > 0 else np.zeros(3))
    return np.asarray(centres), np.asarray(dirs)


def fps_order(feat, n, seed_index=None):
    """Greedy farthest-point sampling over rows of feat; returns n row indices, first to last.

    Deterministic: the seed is the row closest to the centroid unless seed_index says otherwise.
    """
    n = min(n, len(feat))
    if n <= 0:
        return []
    if seed_index is None:
        seed_index = int(np.argmin(np.linalg.norm(feat - feat.mean(axis=0), axis=1)))
    chosen = [int(seed_index)]
    d = np.linalg.norm(feat - feat[seed_index], axis=1)
    while len(chosen) < n:
        nxt = int(np.argmax(d))
        if d[nxt] <= 0:      # every remaining row coincides with one already chosen
            rest = [i for i in range(len(feat)) if i not in set(chosen)]
            chosen.extend(rest[: n - len(chosen)])
            break
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(feat - feat[nxt], axis=1))
    return chosen


def select_views(cam_infos, n, mode="fps", dir_weight=0.3):
    """Pick n of cam_infos. Returns (kept_in_original_order, info_dict).

    mode: fps = farthest-point sampling on (centre / radius, dir_weight * direction); stride = every k-th view
    (a baseline: cheap, but it follows the capture order, so it under-covers a capture that lingers in one place).
    """
    total = len(cam_infos)
    if n <= 0 or total <= n:
        return list(cam_infos), {"mode": "all", "kept": total, "total": total,
                                 "names": [c.image_name for c in cam_infos]}
    centres, dirs = camera_poses(cam_infos)
    radius = float(np.max(np.linalg.norm(centres - centres.mean(axis=0), axis=1))) or 1.0
    if mode == "stride":
        idx = sorted(np.linspace(0, total - 1, n).round().astype(int).tolist())
        idx = sorted(set(idx))
        for i in range(total):                       # linspace can collide after rounding
            if len(idx) >= n:
                break
            if i not in idx:
                idx.append(i)
        idx = sorted(idx)[:n]
    elif mode == "fps":
        feat = np.hstack([centres / radius, dir_weight * dirs])
        idx = sorted(fps_order(feat, n))
    else:
        raise ValueError(f"--view_select must be fps or stride, not {mode!r}")

    kept = [cam_infos[i] for i in idx]
    kc = centres[idx]
    # how well the kept views stand in for the dropped ones: for each dropped camera, the distance (in units of the
    # scene radius) to the nearest kept camera. A small max means no part of the capture is left unrepresented.
    dropped = [i for i in range(total) if i not in set(idx)]
    if dropped:
        gaps = [float(np.min(np.linalg.norm(kc - centres[i], axis=1)) / radius) for i in dropped]
        cover = {"nearest_kept_camera_median": round(float(np.median(gaps)), 4),
                 "nearest_kept_camera_max": round(float(np.max(gaps)), 4)}
    else:
        cover = {}
    info = {"mode": mode, "kept": len(kept), "total": total, "dir_weight": dir_weight,
            "scene_radius": round(radius, 4), "coverage_in_scene_radii": cover,
            "indices": idx, "names": [c.image_name for c in kept]}
    return kept, info
