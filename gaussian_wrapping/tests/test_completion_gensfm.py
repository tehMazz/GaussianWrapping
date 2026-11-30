"""CPU tests of the env-independent parts of the GenSfM arm (completion/gensfm_complete.py): view choice, transparent
padding for GenSfM's crop, cameras into the raw file, the similarity from cameras, grids through a similarity.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_gensfm.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import gensfm_complete as gc  # noqa: E402
from frame import ObjectFrame, lookup, quat_to_mat, rot_z, voxel_centres  # noqa: E402
from gen_io import load_raw, save_raw  # noqa: E402


def look_at_c2w(eye, target, up=(0.0, 0.0, 1.0)):
    """OpenCV camera-to-world (x right, y down, z forward) at eye, looking at target."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.stack([x, np.cross(z, x), z], 1), eye
    return m


def ring_cams(azimuths, areas, centre=(1.0, 2.0, 3.0), radius=4.0, height=1.0):
    cams = []
    for i, (az, area) in enumerate(zip(azimuths, areas)):
        a = np.radians(az)
        eye = np.asarray(centre) + [radius * np.cos(a), radius * np.sin(a), height]
        cams.append({"name": f"{i:02d}", "c2w": look_at_c2w(eye, centre).tolist(), "visible_px": area,
                     "K": [[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]], "W": 320, "H": 240})
    return cams


def random_rotation(rng):
    q = rng.normal(size=4)
    return quat_to_mat(q[None])[0]


def test_choose_views_largest_area_then_spread():
    # a cluster of similar views at 0..15 deg, then 90, 180, 270: the largest area first, then the far ones
    cams = ring_cams([0, 5, 10, 15, 90, 180, 270], [100, 900, 300, 200, 50, 60, 70])
    picks = gc.choose_views(cams, (1.0, 2.0, 3.0), 4)
    assert picks[0] == 1  # largest visible area
    assert sorted(picks[1:]) == [4, 5, 6]  # the three views away from the cluster, never a second cluster view
    assert picks[1] == 5  # the farthest from view 1 (5 deg): 180 deg
    d = gc.view_dirs(cams, (1.0, 2.0, 3.0))
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)


def test_choose_views_ties_and_small_sets():
    cams = ring_cams([0, 120, 240], [10, 10, 30])
    assert gc.choose_views(cams, (1.0, 2.0, 3.0), 4) == [2, 1, 0] or gc.choose_views(cams, (1.0, 2.0, 3.0), 4) == [2, 0, 1]
    assert len(gc.choose_views(cams, (1.0, 2.0, 3.0), 2)) == 2
    # equal angles: the larger visible area wins the tie
    cams = ring_cams([0, 90, -90], [50, 10, 20])
    assert gc.choose_views(cams, (1.0, 2.0, 3.0), 2) == [0, 2]


@pytest.mark.parametrize("box", [(0, 5, 60, 90), (200, 150, 319, 239), (100, 0, 180, 40), (3, 3, 316, 236)])
def test_pad_for_crop_makes_the_full_crop_fit(box):
    """an object touching the photo's border: on the canvas GenSfM's own crop rule keeps the full x1.2 box and every
    foreground pixel, and canvas pixels map back to the photo by the offset."""
    rng = np.random.default_rng(0)
    rgba = np.zeros((240, 320, 4), np.uint8)
    x0, y0, x1, y1 = box
    rgba[y0:y1 + 1, x0:x1 + 1, :3] = rng.integers(1, 255, (y1 - y0 + 1, x1 - x0 + 1, 3))
    rgba[y0:y1 + 1, x0:x1 + 1, 3] = 255
    # on the photo itself the crop is cut short (the case GenSfM refuses or silently shrinks)
    (l0, t0, r0, b0), want = gc.crop_box(rgba[..., 3])
    assert r0 - l0 < 2 * want
    canvas, (ox, oy) = gc.pad_for_crop(rgba)
    assert canvas.shape[0] == canvas.shape[1] and canvas.dtype == np.uint8
    (left, top, right, bottom), want2 = gc.crop_box(canvas[..., 3])
    assert want2 == want and right - left == 2 * want and bottom - top == 2 * want
    assert 0 <= left and 0 <= top and right <= canvas.shape[1] and bottom <= canvas.shape[0]
    crop = canvas[top:bottom, left:right]
    assert np.count_nonzero(crop[..., 3]) == np.count_nonzero(rgba[..., 3])  # GenSfM's truncation test
    ys, xs = np.nonzero(canvas[..., 3])
    assert np.array_equal(canvas[ys, xs], rgba[ys + oy, xs + ox])
    # the object box sits in the middle of the crop with the x1.2 margin on its longer side
    cys, cxs = np.nonzero(crop[..., 3])
    longer = max(x1 - x0 + 1, y1 - y0 + 1)
    assert abs((cxs.min() + cxs.max() + 1) / 2 - want) <= 1 and abs((cys.min() + cys.max() + 1) / 2 - want) <= 1
    assert abs(2 * want - 1.2 * longer) <= 1


def test_pad_for_crop_drops_faint_alpha_and_rejects_empty():
    rgba = np.zeros((100, 100, 4), np.uint8)
    rgba[40:60, 40:60] = 255
    rgba[5, 5] = (255, 255, 255, 30)  # a faint speck far away would blow up the alpha box
    canvas, _ = gc.pad_for_crop(rgba)
    assert canvas.shape[0] == 2 * (int(round(0.5 * 20 * 1.2)) + gc.PAD_MARGIN)
    with pytest.raises(ValueError):
        gc.pad_for_crop(np.zeros((10, 10, 4), np.uint8))


def test_crop_K_round_trip_and_projection():
    K = np.array([[1200.0, 0, 800], [0, 1210.0, 600], [0, 0, 1]])
    offset, crop = (150, -40), (8, 8, 608, 608)
    Kn = gc.crop_K(K, offset, crop)
    assert np.allclose(gc.photo_K(Kn, offset, crop), K)
    X = np.array([[0.1, -0.2, 2.0], [-0.3, 0.1, 3.0]])
    px = (X @ K.T)[:, :2] / X[:, 2:]
    uv = (X @ Kn.T)[:, :2] / X[:, 2:]
    assert np.allclose(uv * 600 + [150 + 8, -40 + 8], px)  # crop uv -> canvas pixel -> photo pixel


def test_w2c_to_c2w_and_names_into_the_raw_file(tmp_path):
    rng = np.random.default_rng(1)
    c2w = np.stack([look_at_c2w(rng.normal(size=3) * 2 + [0, 0, 3], (0, 0, 0)) for _ in range(4)])
    w2c = np.linalg.inv(c2w)
    assert np.allclose(gc.w2c_to_c2w(w2c), c2w)
    n = 50
    raw = {"xyz": rng.normal(size=(n, 3)), "scale": np.full((n, 3), 0.01), "rotation": np.tile([1.0, 0, 0, 0], (n, 1)),
           "opacity": np.full(n, 0.9), "f_dc": rng.normal(size=(n, 3)), "up": [0.0, 0.0, 1.0]}
    names = ["00", "05", "03", "02"]
    path = str(tmp_path / "gen_gs_raw.npz")
    save_raw(path, **gc.raw_with_cameras(raw, w2c, names))
    back = load_raw(path)
    assert [str(x) for x in back["cam_names"]] == names
    assert back["cam_c2w"].shape == (4, 4, 4) and np.allclose(back["cam_c2w"], c2w, atol=1e-5)
    assert np.allclose(back["cam_c2w"] @ w2c, np.eye(4), atol=1e-4)
    assert np.allclose(back["up"], [0, 0, 1])
    with pytest.raises(ValueError):
        gc.raw_with_cameras(raw, w2c, names[:3])


def scene_and_model_cams(rng, azimuths, sim):
    """our cameras (world) around an object frame, and the same cameras in a generator frame with p_obj = s R p_gen + t."""
    frame = ObjectFrame([1.0, 2.0, 3.0], rot_z(25.0) @ np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), 2.5)
    cams = ring_cams(azimuths, [100] * len(azimuths), centre=frame.centre, radius=5.0, height=1.5)
    obj = gc.cams_in_object(cams, frame)
    s, R, t = sim
    gen = np.tile(np.eye(4), (len(cams), 1, 1))
    gen[:, :3, :3] = R.T @ obj[:, :3, :3]
    gen[:, :3, 3] = (obj[:, :3, 3] - t) @ R / s
    return frame, cams, obj, gen


def test_similarity_from_cameras_recovers_a_synthetic_similarity():
    rng = np.random.default_rng(2)
    sim = (0.37, random_rotation(rng), np.array([0.05, -0.1, 0.2]))
    frame, cams, obj, gen = scene_and_model_cams(rng, [0, 40, 95, 170], sim)
    assert np.allclose(obj[:, :3, :3] @ obj[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-9)  # rigid in the cube
    s, R, t = gc.similarity_from_cameras(gen, obj)
    assert np.isclose(s, sim[0]) and np.allclose(R, sim[1], atol=1e-9) and np.allclose(t, sim[2], atol=1e-9)
    agree = gc.pose_agreement(gen, obj, (s, R, t))
    assert agree["rot_deg_mean"] < 1e-5 and agree["trans_rel_mean"] < 1e-9
    # the Umeyama fit on the centres alone finds the same similarity on this well-spread set
    import register as reg
    s2, R2, t2 = reg.umeyama(gen[:, :3, 3], obj[:, :3, 3])
    assert np.isclose(s2, sim[0]) and np.allclose(R2, sim[1], atol=1e-7) and np.allclose(t2, sim[2], atol=1e-7)


def test_similarity_from_cameras_with_collinear_centres_and_noise():
    """a forward-facing track: the centres lie on a line, so they do not fix the rotation about it; the cameras'
    orientations do."""
    rng = np.random.default_rng(3)
    sim = (1.4, random_rotation(rng), np.array([-0.2, 0.1, 0.05]))
    frame = ObjectFrame([0.0, 0.0, 0.0], np.eye(3), 1.0)
    cams = [{"name": f"{i:02d}", "c2w": look_at_c2w([x, -4.0, 0.5], (0, 0, 0)).tolist()} for i, x in enumerate((-1.5, -0.5, 0.5, 1.5))]
    obj = gc.cams_in_object(cams, frame)
    gen = np.tile(np.eye(4), (4, 1, 1))
    gen[:, :3, :3] = sim[1].T @ obj[:, :3, :3]
    gen[:, :3, 3] = (obj[:, :3, 3] - sim[2]) @ sim[1] / sim[0]
    s, R, t = gc.similarity_from_cameras(gen, obj)
    assert np.isclose(s, sim[0]) and np.allclose(R, sim[1], atol=1e-9) and np.allclose(t, sim[2], atol=1e-9)
    # 2 deg of rotation noise per camera: the mean rotation stays within ~2 deg
    noisy = gen.copy()
    for i in range(4):
        axis = rng.normal(size=3)
        axis *= np.radians(2.0) / np.linalg.norm(axis)
        w = np.linalg.norm(axis)
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]) / w
        noisy[i, :3, :3] = (np.eye(3) + np.sin(w) * Kx + (1 - np.cos(w)) * Kx @ Kx) @ gen[i, :3, :3]
    _, Rn, _ = gc.similarity_from_cameras(noisy, obj)
    assert np.degrees(np.arccos(np.clip((np.trace(Rn.T @ sim[1]) - 1) / 2, -1, 1))) < 2.5
    same = gen.copy()
    same[:, :3, 3] = gen[0, :3, 3]
    with pytest.raises(ValueError):
        gc.similarity_from_cameras(same, obj)


def test_a_misplaced_view_is_left_out_of_the_camera_similarity():
    """GenSfM can put one view on the wrong side of the object (the pig: 3 of 4 views within ~7 deg, one 110 deg
    off). The pairwise rotation errors show it without any alignment, and the similarity uses the agreeing views."""
    rng = np.random.default_rng(6)
    sim = (0.6, random_rotation(rng), np.array([0.1, -0.05, 0.02]))
    frame, cams, obj, gen = scene_and_model_cams(rng, [0, 35, 80, 130], sim)
    bad = gen.copy()
    turn = np.eye(4)
    turn[:3, :3] = rot_z(110.0)
    bad[2] = turn @ gen[2]  # view 2 swung 110 deg around the model's z axis
    pair = gc.pair_rotation_errors(bad, obj)
    assert pair.shape == (4, 4) and np.allclose(np.diag(pair), 0, atol=1e-5)
    good = [0, 1, 3]
    assert pair[np.ix_(good, good)].max() < 1e-4 and np.allclose(pair[2, good], 110.0, atol=1e-4)
    assert gc.camera_inliers(bad, obj).tolist() == good
    s, R, t = gc.similarity_from_cameras(bad, obj)
    assert np.isclose(s, sim[0]) and np.allclose(R, sim[1], atol=1e-8) and np.allclose(t, sim[2], atol=1e-8)
    agree = gc.pose_agreement(bad, obj, (s, R, t))
    assert max(agree["rot_deg"][i] for i in good) < 1e-4 and np.isclose(agree["rot_deg"][2], 110.0, atol=1e-4)
    # the plain mean over all four views (every view an inlier) is pulled away by the bad one
    _, R_all, _ = gc.similarity_from_cameras(bad, obj, inlier_deg=181.0)
    assert gc.rot_angle(R_all.T @ sim[1]) > 10


def test_similarity_from_reprojection_recovers_the_similarity_from_a_poor_start():
    """GenSfM's reprojection is tight but its camera distance is not: the fit must find the similarity under which
    our cameras see the points where GenSfM's cameras do, from a start with the wrong scale and a tilted rotation."""
    rng = np.random.default_rng(7)
    sim = (0.7, random_rotation(rng), np.array([0.03, 0.02, -0.05]))
    frame, cams, obj, gen = scene_and_model_cams(rng, [0, 40, 85, 150], sim)
    pts = rng.uniform(-0.35, 0.35, (300, 3))
    E = np.stack([gc.model_extrinsics(c["c2w"], frame, sim) for c in cams])  # the generator's true cameras
    K_px = [np.asarray(c["K"], float) for c in cams]
    tilt = quat_to_mat(np.array([[np.cos(np.radians(6)), np.sin(np.radians(6)), 0.0, 0.0]]))[0]  # 12 deg about x
    start = (0.45, tilt @ sim[1], sim[2] + [0.05, -0.04, 0.03])
    assert np.mean(gc.reprojection_error(pts, E, K_px, start, frame, cams)) > 10
    s, R, t = gc.similarity_from_reprojection(pts, E, K_px, cams, frame, start, sizes=[200.0] * 4)
    assert np.isclose(s, sim[0], rtol=1e-4) and gc.rot_angle(R.T @ sim[1]) < 0.02 and np.allclose(t, sim[2], atol=1e-4)
    assert max(gc.reprojection_error(pts, E, K_px, (s, R, t), frame, cams)) < 0.05
    # a view with a wrong camera, left out through `views`, does not move the fit
    E_bad = E.copy()
    E_bad[1, :3, 3] += [0.3, 0.0, 0.2]
    s2, R2, t2 = gc.similarity_from_reprojection(pts, E_bad, K_px, cams, frame, start, views=[0, 2, 3], sizes=[200.0] * 4)
    assert np.isclose(s2, sim[0], rtol=1e-4) and gc.rot_angle(R2.T @ sim[1]) < 0.02
    px = gc.reprojection_error(pts, E_bad, K_px, (s2, R2, t2), frame, cams)
    assert px[1] > 20 and max(px[0], px[2], px[3]) < 0.05


def test_pose_block_reports_inliers_and_both_similarities():
    rng = np.random.default_rng(8)
    sim = (0.8, random_rotation(rng), np.array([0.02, 0.03, -0.04]))
    frame, cams, obj, gen = scene_and_model_cams(rng, [10, 60, 110, 170], sim)
    recs = [{"name": c["name"], "offset": [20, 10], "crop": [8, 8, 208, 208]} for c in cams]
    E = np.stack([gc.model_extrinsics(c["c2w"], frame, sim) for c in cams])
    K_norm = [gc.crop_K(c["K"], r["offset"], r["crop"]) for c, r in zip(cams, recs)]
    pts = rng.uniform(-0.3, 0.3, (500, 3))
    out, sims = gc.pose_block(E, K_norm, recs, cams, frame, pts)
    assert out["inlier_views"] == [c["name"] for c in cams] and out["pair_rot_deg_inliers_mean"] < 1e-4
    assert np.allclose(out["focal_ratio"], 1.0)
    for key in ("cams", "reproj"):
        assert np.isclose(sims[key][0], sim[0], rtol=1e-4) and gc.rot_angle(sims[key][1].T @ sim[1]) < 0.05
        assert out[key]["rot_deg_inliers"] < 0.05 and out[key]["trans_rel_inliers"] < 1e-3
        assert out[key]["reproj_px_inliers"] < 0.1 and out[key]["reproj_rel_inliers"] < 1e-3
    assert "views agreeing with ours" in gc.pose_line(out)
    import json
    json.dumps(gc.jsonable(out))


def test_rotations_are_compared_with_our_camera_aimed_at_the_crop():
    """GenSfM gets a crop of an object that sits off the photo's centre and answers with a camera looking at the
    object. That is our camera turned about its centre: no pose error, although the rotations differ by the off-axis
    angle. pose_block compares with our camera aimed at GenSfM's principal point."""
    rng = np.random.default_rng(9)
    sim = (0.8, random_rotation(rng), np.array([0.02, 0.03, -0.04]))
    frame, cams, obj, gen = scene_and_model_cams(rng, [10, 60, 110, 170], sim)
    pp = [(40.0, 60.0), (250.0, 200.0), (90.0, 30.0), (300.0, 120.0)]  # where the object's crop centre falls
    R = gc.aim_rotation(cams[0]["K"], pp[0])
    ray = np.linalg.solve(np.asarray(cams[0]["K"], float), [40.0, 60.0, 1.0])
    assert np.allclose(R @ [0, 0, 1.0], ray / np.linalg.norm(ray)) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(gc.aim_rotation(cams[0]["K"], (160.0, 120.0)), np.eye(3))  # the photo's own principal point
    aimed = gc.cams_in_object(cams, frame, pp)
    assert np.allclose(aimed[:, :3, 3], obj[:, :3, 3])  # the centres do not move
    # the generator's cameras: ours aimed at pp, with the principal point there (same focal)
    recs = [{"name": c["name"], "offset": [0, 0], "crop": [0, 0, 320, 320]} for c in cams]
    E, K_norm = [], []
    for c, q in zip(cams, pp):
        c2w = np.array(c["c2w"])
        c2w[:3, :3] = c2w[:3, :3] @ gc.aim_rotation(c["K"], q)
        E.append(gc.model_extrinsics(c2w, frame, sim))
        K_norm.append(gc.crop_K([[300.0, 0, q[0]], [0, 300.0, q[1]], [0, 0, 1]], (0, 0), (0, 0, 320, 320)))
    pts = rng.uniform(-0.3, 0.3, (400, 3))
    out, sims = gc.pose_block(np.stack(E), K_norm, recs, cams, frame, pts)
    assert out["pair_rot_deg_inliers_mean"] < 1e-4 and len(out["inlier_views"]) == 4
    assert out["cams"]["rot_deg_inliers"] < 1e-4 and out["cams"]["trans_rel_inliers"] < 1e-6
    assert np.isclose(sims["cams"][0], sim[0]) and gc.rot_angle(sims["cams"][1].T @ sim[1]) < 1e-4
    # without the aiming the same cameras would look 15 - 30 deg wrong
    plain = gc.pair_rotation_errors(gc.w2c_to_c2w(np.stack(E)), obj)
    assert plain[~np.eye(4, dtype=bool)].min() > 10
    # a turned camera with the same focal is not the same image away from the principal point: a few pixels remain
    assert out["cams"]["reproj_px_inliers"] < 20


def test_parse_variant():
    import types
    a = types.SimpleNamespace(p3_pin_t=0.5, p3_noise="pred", p3_cfg=None)
    assert gc.parse_variant("default", a) == {"name": "", "pin_t": 0.5, "noise": "pred", "cfg": None, "noop": False}
    v = gc.parse_variant("init:pin_t=1,noise=init,cfg=3", a)
    assert v == {"name": "init", "pin_t": 1.0, "noise": "init", "cfg": 3.0, "noop": False}
    assert gc.parse_variant("noop:noop=1", a)["noop"] is True
    for bad in ("x:foo=1", "x:noise=other", "x:name=y"):
        with pytest.raises(ValueError):
            gc.parse_variant(bad, a)


def test_model_extrinsics_and_reprojection_agree_with_our_cameras():
    """a generator point seen through model_extrinsics + crop_K lands on the photo pixel of its world position in our
    camera; reprojection_error of the true cameras is zero and grows with a wrong pose."""
    rng = np.random.default_rng(4)
    sim = (0.8, random_rotation(rng), np.array([0.02, 0.03, -0.04]))
    frame, cams, obj, gen = scene_and_model_cams(rng, [10, 80, 200, 300], sim)
    pts = rng.uniform(-0.4, 0.4, (200, 3))
    world = frame.to_world(pts @ (sim[0] * sim[1]).T + sim[2])
    offset, crop = (20, 10), (8, 8, 208, 208)
    E = np.stack([gc.model_extrinsics(c["c2w"], frame, sim) for c in cams])
    assert np.allclose(E[:, :3, :3] @ E[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-9)
    assert np.allclose(gc.w2c_to_c2w(E), gen, atol=1e-9)  # the same cameras as the similarity predicts
    for e, c in zip(E, cams):
        uv, z = gc.project_px(pts, e, gc.crop_K(c["K"], offset, crop))
        px, zw = gc.project_px(world, np.linalg.inv(np.asarray(c["c2w"])), c["K"])
        assert (z > 0).all() and np.allclose(z * frame.scale * sim[0], zw)
        assert np.allclose(uv * 200 + [20 + 8, 10 + 8], px, atol=1e-6)
    K_px = [np.asarray(c["K"], float) for c in cams]
    assert max(gc.reprojection_error(pts, E, K_px, sim, frame, cams)) < 1e-6
    bad = E.copy()
    bad[:, 0, 3] += 0.05
    assert min(gc.reprojection_error(pts, bad, K_px, sim, frame, cams)) > 1.0


def make_grids(res=128):
    """a known slab, free space on one side of it, unknown on the other."""
    p = voxel_centres(res).reshape(res, res, res, 3)
    known = (np.abs(p[..., 0]) < 0.3) & (np.abs(p[..., 1]) < 0.2) & (p[..., 2] > -0.05) & (p[..., 2] < 0.05)
    free = (p[..., 2] >= 0.1) & ~known
    z = np.zeros_like(known)
    return {"known": known, "free": free, "other": z.copy(), "outside": z.copy(), "unknown": ~(known | free)}


def test_resample_grids_identity_is_any_known_all_forbidden():
    g = make_grids()
    known, forbid = gc.resample_grids(g, (1.0, np.eye(3), np.zeros(3)), res=64)
    pool = lambda a: a.reshape(64, 2, 64, 2, 64, 2)
    assert np.array_equal(known, pool(g["known"]).any((1, 3, 5)))
    assert np.array_equal(forbid, pool(g["free"]).all((1, 3, 5)) & ~known)
    assert not (known & forbid).any() and known.any() and forbid.any()
    # a generator voxel half in free space, half unknown, is not forbidden
    odd = {k: v.copy() for k, v in g.items()}
    p = voxel_centres(128).reshape(128, 128, 128, 3)
    odd["free"] = (p[..., 2] >= 0.1 + 1.0 / 128) & ~g["known"]  # the boundary moved by one prep cell
    known2, forbid2 = gc.resample_grids(odd, (1.0, np.eye(3), np.zeros(3)), res=64)
    k = int(np.floor((0.1 + 0.5) * 64))  # the generator layer that straddles the boundary
    assert not forbid2[:, :, k].any() and forbid2[:, :, k + 1].any()


def test_resample_grids_through_a_similarity():
    g = make_grids()
    rng = np.random.default_rng(5)
    sim = (0.8, random_rotation(rng), np.array([0.03, -0.02, 0.04]))
    known, forbid = gc.resample_grids(g, sim, res=64)
    q = voxel_centres(64)
    p = q @ (sim[0] * sim[1]).T + sim[2]
    # every generator voxel whose centre maps into a known cell is known, and known ones lie on the slab (within one
    # generator voxel's diagonal)
    assert known.ravel()[lookup(g["known"], p)].all()
    slack = sim[0] * np.sqrt(3) / 64
    kp = p[known.ravel()]
    assert (np.abs(kp[:, 0]) < 0.3 + slack).all() and (np.abs(kp[:, 1]) < 0.2 + slack).all() and (np.abs(kp[:, 2]) < 0.05 + slack).all()
    # forbidden voxels lie in free space, never beyond our cube (unknown there), never on a known voxel
    fp = p[forbid.ravel()]
    assert len(fp) and (fp[:, 2] >= 0.1).all() and (np.abs(fp).max(1) < 0.5).all() and not (known & forbid).any()
    # the known volume is preserved up to the discretisation: |known cells| / s^3 generator voxels of 1/64
    expect = g["known"].sum() / 128 ** 3 / sim[0] ** 3 * 64 ** 3
    assert 0.8 * expect < known.sum() < 2.5 * expect
    assert gc.known_outside(g, sim) == 0.0
    assert gc.known_outside(g, (0.5, np.eye(3), np.zeros(3))) > 0.0  # a model cube half our size loses known cells


def test_grid_violation_and_attached():
    g = make_grids()
    ident = (1.0, np.eye(3), np.zeros(3))
    known, forbid = gc.resample_grids(g, ident, res=64)
    assert gc.grid_violation(known, known, forbid) == (0.0, 0.0)
    shifted = np.roll(known, 12, axis=2)  # the slab pushed into free space
    missed, spill = gc.grid_violation(shifted, known, forbid)
    assert missed == 1.0 and spill > 0.5
    # the right similarity scores better than a wrong one on the same occupancy
    k2, f2 = gc.resample_grids(g, (1.0, rot_z(90.0), np.array([0.0, 0.0, 0.15])), res=64)
    assert sum(gc.grid_violation(known, k2, f2)) > sum(gc.grid_violation(known, known, forbid))
    assert gc.grid_violation(np.zeros_like(known), known, forbid) == (1.0, 1.0)
    occ = known.copy()
    occ[2:4, 2:4, 2:4] = True  # a floater
    kept, dropped = gc.attached(occ, known)
    assert dropped == 8 and np.array_equal(kept, known)


def test_write_inputs_and_jsonable(tmp_path):
    from PIL import Image
    views = tmp_path / "prep" / "views"
    views.mkdir(parents=True)
    photo = np.full((60, 80, 3), 200, np.uint8)
    vis = np.zeros((60, 80), np.uint8)
    vis[10:40, 0:30] = 255  # touches the left border
    Image.fromarray(photo).save(views / "photo_00.png")
    Image.fromarray(vis).save(views / "vis_00.png")
    Image.fromarray(np.dstack([photo, vis])).save(views / "rgba_00.png")
    recs = gc.write_inputs(str(tmp_path / "run"), str(tmp_path / "prep"), ["00"], "photo_vis")
    img = np.asarray(Image.open(recs[0]["path"]))
    assert img.shape == (recs[0]["size"], recs[0]["size"], 4) and (img[..., 3] > 0).sum() == (vis > 0).sum()
    left, top, right, bottom = recs[0]["crop_expected"]
    assert right - left == 2 * int(round(0.5 * 30 * 1.2))
    import json
    json.dumps(gc.jsonable({"a": np.float32(1.5), "b": np.arange(3), 3: (np.int64(2), [np.bool_(True)])}))
