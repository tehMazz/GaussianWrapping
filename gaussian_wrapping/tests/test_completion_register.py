"""CPU tests of the generator -> object registration (completion/register.py) on a synthetic prep dir.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_register.py

The object: three boxes (a body, a tower on one corner, a nub on one side; no symmetry), every face its own colour,
seen by 8 cameras on a front cone. observed.npz holds the faces that look at a camera; the "generator" returns the
whole object under a random similarity.
"""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import register as reg  # noqa: E402
from frame import ObjectFrame, quat_to_mat, rot_z  # noqa: E402

BOXES = [((-0.30, -0.18, -0.25), (0.30, 0.18, -0.05)),  # body
         ((0.12, 0.02, -0.05), (0.28, 0.16, 0.30)),     # tower
         ((-0.22, -0.30, -0.25), (-0.08, -0.18, -0.12))]  # nub
FRAME = ObjectFrame([1.0, 2.0, 3.0], rot_z(25.0) @ np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), 2.0)
W, H, F = 320, 240, 300.0


def sample_boxes(boxes, n, rng):
    """surface points of the union of boxes (object cube), their outward normals and per-face colours."""
    pts, nrm, col = [], [], []
    for b, (lo, hi) in enumerate(boxes):
        lo, hi = np.array(lo), np.array(hi)
        for axis in range(3):
            for side in (0, 1):
                p = rng.uniform(lo, hi, (n, 3))
                p[:, axis] = hi[axis] if side else lo[axis]
                normal = np.zeros(3)
                normal[axis] = 1.0 if side else -1.0
                inner = np.zeros(len(p), bool)
                for o, (lo2, hi2) in enumerate(boxes):
                    if o != b:
                        inner |= np.all((p > np.array(lo2) + 1e-6) & (p < np.array(hi2) - 1e-6), axis=1)
                pts.append(p[~inner])
                nrm.append(np.tile(normal, ((~inner).sum(), 1)))
                col.append(np.tile(np.random.default_rng(100 + 6 * b + 2 * axis + side).uniform(0.1, 0.9, 3),
                                   ((~inner).sum(), 1)))
    return np.concatenate(pts), np.concatenate(nrm), np.concatenate(col)


def cameras():
    """8 OpenCV c2w (world) on a cone in front (-y) of the object, looking at its centre; and their centres (object)."""
    out, centres = [], []
    for i, az in enumerate(np.linspace(-70, 70, 8)):
        el = np.deg2rad(20 + 5 * (i % 3))
        c = 2.0 * np.array([np.sin(np.deg2rad(az)) * np.cos(el), -np.cos(np.deg2rad(az)) * np.cos(el), np.sin(el)])
        z = -c / np.linalg.norm(c)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        c2w = np.eye(4)
        c2w[:3, :3] = FRAME.R @ np.stack([x, np.cross(z, x), z], 1)
        c2w[:3, 3] = FRAME.to_world(c)
        out.append(c2w)
        centres.append(c)
    return out, np.array(centres)


def render(world, col, c2w, K):
    """points -> (H, W, 4) uint8: nearest point's colour, 3 x 3 px per point; alpha = covered."""
    cam = (world - c2w[:3, 3]) @ c2w[:3, :3]
    u, v = np.floor(cam[:, :2] / cam[:, 2:] * F + K[:2, 2]).astype(int).T
    img = np.zeros((H, W, 4), np.uint8)
    rgba = np.concatenate([(col * 255).astype(np.uint8), np.full((len(col), 1), 255, np.uint8)], 1)
    for i in np.argsort(-cam[:, 2]):  # max(.., 0) on both ends: a negative stop would count from the far border
        img[max(v[i] - 1, 0):max(v[i] + 2, 0), max(u[i] - 1, 0):max(u[i] + 2, 0)] = rgba[i]
    return img


def write_prep(path, boxes=BOXES, cy=H / 2):
    rng = np.random.default_rng(0)
    p, n, col = sample_boxes(boxes, 1500, rng)
    c2ws, centres = cameras()
    K = np.array([[F, 0, W / 2], [0, F, cy], [0, 0, 1]])
    os.makedirs(os.path.join(path, "views"))
    with open(os.path.join(path, "object.json"), "w") as f:
        json.dump(FRAME.to_dict(), f)
    seen = np.zeros(len(p), bool)
    cams = []
    for i, c2w in enumerate(c2ws):
        to_cam = centres[i] - p
        seen |= (n * to_cam).sum(1) / np.linalg.norm(to_cam, axis=1) > 0.3
        rgba = render(FRAME.to_world(p), col, c2w, K)
        photo = np.where(rgba[..., 3:] > 0, rgba[..., :3], 128).astype(np.uint8)
        Image.fromarray(rgba).save(os.path.join(path, "views", f"rgba_{i:02d}.png"))
        Image.fromarray(photo).save(os.path.join(path, "views", f"photo_{i:02d}.png"))
        Image.fromarray(rgba[..., 3]).save(os.path.join(path, "views", f"vis_{i:02d}.png"))
        cams.append({"name": f"{i:02d}", "image_name": f"{i:05d}", "c2w": c2w.tolist(), "K": K.tolist(), "W": W, "H": H})
    with open(os.path.join(path, "views", "cams.json"), "w") as f:
        json.dump(cams, f)
    np.savez(os.path.join(path, "observed.npz"), observed=FRAME.to_world(p[seen]).astype(np.float32))
    return c2ws


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("prep"))
    return path, write_prep(path)


def make_raw(s, R, t, seed=1, boxes=BOXES, n=1200):
    """the generator's Gaussians: the object (other samples than the prep's) with p_obj = s R p_gen + t.
    Returns (raw, p_obj)."""
    rng = np.random.default_rng(seed)
    p, _, col = sample_boxes(boxes, n, rng)
    q = rng.normal(size=(len(p), 4))
    raw = {"xyz": ((p - t) @ R / s).astype(np.float32), "scale": rng.uniform(0.002, 0.02, (len(p), 3)).astype(np.float32),
           "rotation": (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32),
           "opacity": np.full(len(p), 0.9, np.float32), "f_dc": ((col - 0.5) / reg.C0).astype(np.float32)}
    return raw, p


def assert_placed(world, info, p_obj, s, tol=0.02):
    err = np.linalg.norm(FRAME.to_obj(world["xyz"]) - p_obj, axis=1)
    assert err.mean() < tol, (err.mean(), info["candidate"], info["scale"], s)
    assert abs(info["scale"] / s - 1) < 0.04


def covariances(scale, rotation):
    R = quat_to_mat(rotation)
    return R @ (np.asarray(scale, np.float64)[:, :, None] ** 2 * np.swapaxes(R, 1, 2))


def test_cube_rotations():
    C = reg.CUBE_ROTS
    assert C.shape == (24, 3, 3) and np.allclose(C[0], np.eye(3))
    assert np.allclose(np.linalg.det(C), 1) and np.allclose(C @ np.swapaxes(C, 1, 2), np.eye(3))
    assert len({tuple(c.ravel().round().astype(int)) for c in C}) == 24
    assert all(np.allclose(C[i], rot_z(90 * i)) for i in range(4))


def test_umeyama_and_rot_a_to_b():
    rng = np.random.default_rng(0)
    R = reg.CUBE_ROTS[7] @ rot_z(33.0)
    x = rng.normal(size=(6, 3))
    s, R2, t = reg.umeyama(x, 1.7 * x @ R.T + [0.3, -0.2, 0.9])
    assert np.isclose(s, 1.7) and np.allclose(R2, R) and np.allclose(t, [0.3, -0.2, 0.9])
    for a in ([0.0, 1, 0], [0.0, 0, -1], [0.3, -0.5, 0.8]):
        U = reg.rot_a_to_b(np.array(a), np.array([0.0, 0, 1]))
        assert np.allclose(U @ a / np.linalg.norm(a), [0, 0, 1]) and np.isclose(np.linalg.det(U), 1)


def test_apply_similarity_moves_positions_and_covariances():
    s, R, t = 1.6, rot_z(40.0) @ reg.CUBE_ROTS[13], np.array([0.1, -0.05, 0.2])
    raw, _ = make_raw(1.0, np.eye(3), np.zeros(3), n=20)
    world = reg.apply_similarity(raw, FRAME, s, R, t)
    assert all(world[k].dtype == np.float32 for k in reg.GEN_KEYS)
    assert np.allclose(world["xyz"], FRAME.to_world(raw["xyz"].astype(np.float64) @ (s * R).T + t), atol=1e-5)
    M, k = FRAME.R @ R, s * FRAME.scale  # x_world = centre + k M p_gen + const
    want = k ** 2 * M @ covariances(raw["scale"], raw["rotation"]) @ M.T
    assert np.allclose(covariances(world["scale"], world["rotation"]), want, rtol=1e-3, atol=1e-9)


def test_views_score_the_true_pose_and_stop_at_the_image_border(prep, tmp_path):
    """load_views + view_terms without any fit: the object's own points give a high IoU and a low colour error, a half
    turn about z a clearly worse one; with the principal point pushed down until the image border cuts the object in
    every view, the points beyond the border are dropped (the photo's silhouette is cut there too) and the IoU holds."""
    p, _, col = sample_boxes(BOXES, 1200, np.random.default_rng(1))
    views = reg.load_views(prep[0], FRAME)
    iou, colour = reg.view_terms(p, col, views)
    assert iou.min() > 0.9 and colour.max() < 0.08
    iou_flip, colour_flip = reg.view_terms(p @ rot_z(180.0).T, col, views)
    assert iou_flip.mean() < iou.mean() - 0.2 and colour_flip.mean() > colour.mean() + 0.1
    write_prep(str(tmp_path / "cut"), cy=H / 2 + 95)
    cut = reg.load_views(str(tmp_path / "cut"), FRAME)
    assert all(v["box"][3] == H for v in cut)                    # every crop ends at the image's lower border ...
    assert max(reg.project(p, v)[3].mean() for v in cut) < 0.9   # ... which cuts the object
    iou_cut, colour_cut = reg.view_terms(p, col, cut)
    assert iou_cut.min() > 0.85 and colour_cut.max() < 0.08


def test_upright_recovers_similarity(prep):
    s, R, t = 0.55, rot_z(137.0), np.array([0.08, -0.05, 0.03])
    raw, p_obj = make_raw(s, R, t)
    raw["up"] = np.array([0.0, 0.0, 1.0])
    world, info = reg.register(raw, prep[0], mode="auto")
    assert info["mode"] == "upright" and len(info["candidates"]) == 4  # auto: `up` present -> upright
    assert_placed(world, info, p_obj, s)
    assert np.allclose(np.array(info["R"]), R, atol=0.05) and info["margin"] > 0.05
    assert min(info["iou"].values()) > 0.85


def test_upright_turns_a_tilted_up_axis(prep):
    """the generator's up is its +y: `up` brings it onto +z before the yaw search."""
    s, R, t = 1.3, rot_z(-70.0) @ reg.rot_a_to_b(np.array([0.0, 1, 0]), np.array([0.0, 0, 1])), np.array([0.0, 0.1, -0.05])
    raw, p_obj = make_raw(s, R, t, seed=2)
    raw["up"] = np.array([0.0, 1.0, 0.0])
    world, info = reg.register(raw, prep[0], mode="upright")
    assert_placed(world, info, p_obj, s)


def test_tilt_off_the_cube_rotations_is_recovered(prep):
    """the generator's up is 25 deg off ours (its up is the object's own, our z is an estimate): no cube rotation +
    yaw holds the pose, the candidates' converged full-rotation ICP finds it."""
    lean = reg.rot_a_to_b(np.array([0.0, 0, 1]), np.array([np.sin(np.deg2rad(25.0)), 0, np.cos(np.deg2rad(25.0))]))
    s, R, t = 0.9, rot_z(40.0) @ lean, np.array([0.03, -0.02, 0.04])
    raw, p_obj = make_raw(s, R, t, seed=7)
    raw["up"] = np.array([0.0, 0.0, 1.0])
    world, info = reg.register(raw, prep[0], mode="upright")
    assert_placed(world, info, p_obj, s)
    assert abs(info["tilt"] - 25) < 3 and np.allclose(np.array(info["R"]), R, atol=0.05)


def test_free_recovers_similarity(prep):
    """no `up`: a cube rotation that lays the object on its side, a yaw, a scale, a translation."""
    s, R, t = 2.2, rot_z(52.0) @ reg.CUBE_ROTS[17], np.array([-0.06, 0.04, 0.05])
    raw, p_obj = make_raw(s, R, t, seed=3)
    world, info = reg.register(raw, prep[0], mode="auto")
    assert info["mode"] == "free" and len(info["candidates"]) == 24
    assert_placed(world, info, p_obj, s)
    assert info["margin"] > 0.05


def test_scale_search_fixes_a_base_plate(prep):
    """the generator adds a plinth under the object: the height-based scale shrinks everything (-25%), the search
    brings it back to a few % (the plinth sticks out of every silhouette, so a slightly small object still pays)."""
    s, R, t = 0.8, rot_z(20.0), np.zeros(3)
    plinth = BOXES + [((-0.30, -0.18, -0.43), (0.30, 0.18, -0.25))]
    raw, p_all = make_raw(s, R, t, seed=4, boxes=plinth)
    world, info = reg.register(raw, prep[0], mode="upright")
    assert info["scale_start"] / s < 0.85
    assert abs(info["scale"] / s - 1) < 0.06
    err = np.linalg.norm(FRAME.to_obj(world["xyz"]) - p_all, axis=1)
    assert err.mean() < 0.03


def test_camera_prior_is_a_candidate_and_reported(prep):
    """the object lies on its side in the generator's frame and the mode is upright: none of the 4 cube candidates
    holds the pose, the candidate from the generator's input cameras does."""
    s, R, t = 1.4, rot_z(200.0) @ reg.CUBE_ROTS[9], np.array([0.02, 0.03, -0.04])
    raw, p_obj = make_raw(s, R, t, seed=5)
    cams = []
    for c2w in prep[1]:  # our cameras expressed in the generator's frame
        g = np.eye(4)
        g[:3, 3] = (FRAME.to_obj(c2w[:3, 3]) - t) @ R / s
        g[:3, :3] = R.T @ FRAME.R.T @ c2w[:3, :3]
        cams.append(g)
    raw["cam_c2w"], raw["cam_names"] = np.stack(cams), np.array([f"{i:02d}" for i in range(8)])
    world, info = reg.register(raw, prep[0], mode="upright")
    assert_placed(world, info, p_obj, s)
    assert info["candidate"] == "cameras" and info["cube"] == -1 and len(info["candidates"]) == 5
    assert info["margin"] > 0.2
    gap = info["camera_prior"]
    assert gap["rot_deg"] < 3 and abs(gap["scale_ratio"] - 1) < 0.04 and gap["t_dist"] < 0.02


def test_cli_writes_the_run_dir(prep, tmp_path, monkeypatch):
    raw, _ = make_raw(0.9, rot_z(300.0), np.array([0.01, 0.0, 0.02]), seed=6)
    raw["up"] = np.array([0.0, 0.0, 1.0])
    np.savez(tmp_path / "gen_gs_raw.npz", **raw)
    monkeypatch.setattr(sys, "argv", ["register.py", "--prep", prep[0], "--raw", str(tmp_path / "gen_gs_raw.npz"),
                                      "--out", str(tmp_path / "run")])
    reg.main()
    with np.load(tmp_path / "run" / "gen_gs.npz") as d:
        assert set(d.files) == set(reg.GEN_KEYS) and len(d["xyz"]) == len(raw["xyz"])
    with open(tmp_path / "run" / "register.json") as f:
        info = json.load(f)
    assert info["mode"] == "upright" and set(info["iou"]) == {f"{i:02d}" for i in range(8)}
    with Image.open(tmp_path / "run" / "register_preview.jpg") as im:
        assert im.size[0] > 8 * 200
