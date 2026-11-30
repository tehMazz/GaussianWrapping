"""CPU tests of completion/gensfm2_complete.py (the GenSfM arm of gen7): view choice, GenSfM's crop and intrinsics
convention, our cameras in the generator cube, the voxel -> pixel twin of its stage 2, its PLY frame."""
import ast
import json
import os
import sys
from types import SimpleNamespace
from typing import Tuple

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import gensfm2_complete as gc  # noqa: E402
from frame import ObjectFrame, quat_to_mat, rot_z  # noqa: E402
from gen_io import from_3dgs_ply  # noqa: E402

COMPONENTS = os.path.join(gc.GENSFM_ROOT, "trellis", "datasets", "components.py")


def make_frame(seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    return ObjectFrame(rng.normal(size=3), q, 2.5)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """OpenCV c2w (x right, y down, z forward)."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = np.stack([x, np.cross(z, x), z], 1), eye
    return c2w


def blob(H, W, x0, y0, x1, y1):
    a = np.zeros((H, W, 4), np.uint8)
    a[y0:y1 + 1, x0:x1 + 1] = (200, 100, 50, 255)
    return a


# ---------------------------------------------------------------------------------------------------- views
def test_select_views_largest_first_and_spread():
    px = [100, 900, 500, 400, 450, 300]
    az = [0, 10, 12, 100, 190, 280]
    got = gc.select_views(px, az, 4)
    assert got[0] == 1  # the largest visible area leads
    assert set(got) == {1, 4, 3, 5}  # farthest in azimuth: 190, then 100 / 280; 12 deg (next to the first) is left out
    assert [px[i] for i in got] == sorted((px[i] for i in got), reverse=True)


def test_select_views_small_views_only_fill_up():
    px, az = [1000, 900, 50, 40, 0], [0, 5, 180, 90, 270]
    assert gc.select_views(px, az, 2) == [0, 1]  # 50 and 40 px are under a quarter of the largest
    assert gc.select_views(px, az, 4) == [0, 1, 2, 3]  # too few pass: they fill up, the empty view never
    assert gc.select_views([0, 0], [0, 1], 4) == []


def test_select_views_wraps_azimuth():
    assert gc.angle_gap(350, 10) == pytest.approx(20)
    assert gc.select_views([10, 9, 8], [350, 10, 170], 2) == [0, 2]


def test_view_azimuths():
    frame = make_frame()
    c2w = [look_at(frame.to_world(np.array([np.cos(a), np.sin(a), 0.3])), frame.centre) for a in np.deg2rad([0, 90, -135])]
    np.testing.assert_allclose(gc.view_azimuths(c2w, frame), [0, 90, -135], atol=1e-9)


# ----------------------------------------------------------------------------------------------------- crop
def gensfm_get_crop_bbox():
    """GenSfM's own get_crop_bbox, cut out of its source (no package import: `trellis` stays untouched)."""
    if not os.path.exists(COMPONENTS):
        pytest.skip(f"no GenSfM clone at {gc.GENSFM_ROOT}")
    tree = ast.parse(open(COMPONENTS).read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ImageConditionedMixin")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_crop_bbox")
    ns = {"np": np, "Image": Image, "Tuple": Tuple}
    exec(compile(ast.Module([fn], []), COMPONENTS, "exec"), ns)
    return ns["get_crop_bbox"]


@pytest.mark.parametrize("box", [(40, 30, 99, 80), (0, 0, 50, 20), (150, 60, 199, 119), (10, 5, 16, 100), (3, 3, 3, 3)])
def test_crop_bbox_is_gensfm_s(box):
    theirs = gensfm_get_crop_bbox()
    rgba = blob(120, 200, *box)
    for pad in (False, True):
        me = SimpleNamespace(crop_size_ratio=gc.CROP_RATIO, is_eval=True, crop_num_discretization_buckets=None,
                             crop_allow_padding=pad, override_buekct_idx=None)
        assert gc.crop_bbox(rgba[..., 3], gc.CROP_RATIO, pad) == tuple(theirs(me, Image.fromarray(rgba)))


@pytest.mark.parametrize("box", [(40, 30, 99, 80), (0, 0, 50, 20), (150, 60, 199, 119), (10, 5, 16, 100), (41, 30, 99, 81)])
def test_pad_crop_keeps_the_object_and_its_window(box):
    rgba = blob(120, 200, *box)
    canvas, origin = gc.pad_crop(rgba)
    assert canvas.shape[0] == canvas.shape[1]
    assert int((canvas[..., 3] > 0).sum()) == int((rgba[..., 3] > 0).sum())  # nothing cut
    crop = gc.crop_bbox(canvas[..., 3], gc.CROP_RATIO, allow_padding=False)  # what GenSfM does to the canvas
    left, top, side = gc.fed_window(origin, crop)
    assert side == canvas.shape[0] - 2 * gc.PAD_MARGIN  # the canvas minus its margin
    cut = canvas[crop[1]:crop[3], crop[0]:crop[2]]
    assert int((cut[..., 3] > 0).sum()) == int((rgba[..., 3] > 0).sum())  # GenSfM's truncation check passes
    ys, xs = np.nonzero(cut[..., 3])  # a canvas pixel is the photo pixel at window origin + its position
    np.testing.assert_array_equal(cut[ys, xs], rgba[ys + top, xs + left])
    w = max(box[2] - box[0], box[3] - box[1]) + 1
    assert side == 2 * int(round(0.5 * w * gc.CROP_RATIO))  # the full ratio, wherever the object sits


def test_fed_window_rejects_non_square():
    with pytest.raises(ValueError):
        gc.fed_window((0, 0), (0, 0, 10, 12))


def test_clean_rgba():
    a = np.full((2, 2, 4), 200, np.uint8)
    a[0, 0, 3], a[1, 1, 3] = 5, gc.ALPHA_FLOOR
    out = gc.clean_rgba(a)
    assert (out[0, 0] == 0).all() and out[1, 1, 3] == gc.ALPHA_FLOOR and a[0, 0, 3] == 5


def test_crop_intrinsics_maps_pixels_to_crop_units():
    K = np.array([[600.0, 0, 310.0], [0, 590.0, 255.0], [0, 0, 1]])
    win = (120, -30, 240)
    Kn = gc.crop_intrinsics(K, win)
    x = np.array([0.2, -0.1, 2.0])
    px = (K @ x)[:2] / x[2]
    uv = (Kn @ x)[:2] / x[2]
    np.testing.assert_allclose(uv, [(px[0] - 120) / 240, (px[1] + 30) / 240])
    np.testing.assert_allclose(gc.photo_intrinsics(Kn, win), K, atol=1e-9)
    np.testing.assert_allclose(Kn[2], [0, 0, 1])


# --------------------------------------------------------------------------------------------------- frames
@pytest.mark.parametrize("yaw", [0.0, 90.0, 180.0, 270.0])
def test_our_camera_in_the_generator_cube(yaw):
    """a voxel of the prep cube, turned into the generator cube and projected as GenSfM's stage 2 does, lands on
    the photo pixel our camera sees it at."""
    frame = make_frame(1)
    rng = np.random.default_rng(2)
    coords = rng.integers(0, 64, size=(200, 3))
    c2w = look_at(frame.to_world(np.array([1.1, -0.9, 0.6])), frame.centre + 0.1)
    K = np.array([[700.0, 0, 400.0], [0, 700.0, 300.0], [0, 0, 1]])
    win = (250, 130, 310)
    world = frame.to_world((coords + 0.5) / 64 - 0.5)
    cam = (world - c2w[:3, 3]) @ c2w[:3, :3]
    px = (cam @ K.T)[:, :2] / cam[:, 2:3]
    uv, depth = gc.project_uv(gc.rot90_coords(coords, yaw), gc.cube_extrinsics(c2w, frame, yaw), gc.crop_intrinsics(K, win))
    np.testing.assert_allclose(uv * win[2] + win[:2], px, atol=1e-6)
    np.testing.assert_allclose(depth * frame.scale, cam[:, 2], atol=1e-9)  # extrinsics are in cube units


def test_cube_extrinsics_inverse_is_the_camera_in_the_cube():
    frame = make_frame(3)
    c2w = look_at(frame.to_world(np.array([0.2, 1.4, 0.5])), frame.centre)
    back = gc.w2c_to_c2w(gc.cube_extrinsics(c2w, frame, 90.0)[None])[0]
    np.testing.assert_allclose(back[:3, 3], rot_z(90.0) @ frame.to_obj(c2w[:3, 3]), atol=1e-9)
    np.testing.assert_allclose(back[:3, :3].T @ back[:3, :3], np.eye(3), atol=1e-9)


def test_rot90_coords():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 64, size=(50, 3))
    np.testing.assert_array_equal(gc.rot90_coords(c, 0), c)
    np.testing.assert_array_equal(gc.rot90_coords(gc.rot90_coords(c, 90), 270), c)
    for yaw in (90, 180, 270, -90, 450):
        centres = ((c + 0.5) / 64 - 0.5) @ rot_z(yaw).T
        np.testing.assert_allclose((gc.rot90_coords(c, yaw) + 0.5) / 64 - 0.5, centres, atol=1e-12)
    with pytest.raises(ValueError):
        gc.rot90_coords(c, 30)


def test_check_coords():
    c = np.array([[1, 2, 3], [1, 2, 3], [0, 63, 5]])
    assert gc.check_coords(c).shape == (2, 3)
    assert gc.check_coords(c.astype(np.float32)).dtype == np.int64
    for bad in (np.zeros((0, 3), int), np.zeros((4, 4), int), np.array([[0, 0, 64]]), np.array([[0.5, 1, 2]])):
        with pytest.raises(ValueError):
            gc.check_coords(bad)


def test_uv_cover_tells_the_right_frame_from_a_wrong_one():
    """a ball of voxels and its own silhouette: covered in the right frame, not when the cube is shifted."""
    frame = ObjectFrame([0, 0, 0], np.eye(3), 1.0)
    g = np.stack(np.meshgrid(*[np.arange(64)] * 3, indexing="ij"), -1).reshape(-1, 3)
    ball = g[np.linalg.norm((g + 0.5) / 64 - 0.5, axis=1) < 0.3]
    c2w = look_at(np.array([0.0, -2.0, 0.0]), np.zeros(3))
    Kn = np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1]])
    E = gc.cube_extrinsics(c2w, frame)
    uv, depth = gc.project_uv(ball, E, Kn)
    S = 128
    alpha = np.zeros((S, S), np.uint8)
    p = np.clip((uv * S).astype(int), 0, S - 1)
    alpha[p[:, 1], p[:, 0]] = 255
    good = gc.uv_cover(uv, depth, alpha)
    assert good["in_front"] == 1 and good["in_frame"] == 1 and good["on_alpha"] == 1 and good["alpha_hit"] == 1
    moved = ball + [20, 0, 12]
    bad = gc.uv_cover(*gc.project_uv(moved[(moved < 64).all(1)], E, Kn), alpha)
    assert bad["on_alpha"] < 0.6 and bad["alpha_hit"] < 0.6
    behind = gc.uv_cover(*gc.project_uv(ball, gc.cube_extrinsics(look_at(np.array([0.0, 0.1, 0.0]), [0, -2.0, 0]), frame), Kn), alpha)
    assert behind["in_front"] < 1


# ------------------------------------------------------------------------------------------------ Gaussians
def random_gaussians(n=40, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    return {"xyz": rng.uniform(-0.5, 0.5, (n, 3)), "scale": rng.uniform(0.002, 0.02, (n, 3)),
            "rotation": q / np.linalg.norm(q, axis=1, keepdims=True), "opacity": rng.uniform(0.05, 0.95, n),
            "f_dc": rng.normal(size=(n, 3))}


def test_ply_to_data_frame_undoes_gensfm_save_ply(tmp_path):
    """a PLY written as GenSfM's Gaussian.save_ply writes it (frame turned by PLY_T, log scale, logit opacity,
    rotations left unnormalised) reads back as the data-frame Gaussians."""
    from plyfile import PlyData, PlyElement
    g = random_gaussians()
    R_ply = gc.PLY_T @ quat_to_mat(g["rotation"])
    from frame import mat_to_quat
    q_ply = np.stack([mat_to_quat(R) for R in R_ply]) * 3.0  # any norm
    cols = np.concatenate([g["xyz"] @ gc.PLY_T.T, np.zeros((len(q_ply), 3)), g["f_dc"],
                           np.log(g["opacity"] / (1 - g["opacity"]))[:, None], np.log(g["scale"]), q_ply], 1)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    el = np.empty(len(cols), dtype=[(n, "f4") for n in names])
    el[:] = list(map(tuple, cols))
    path = str(tmp_path / "gaussian.ply")
    PlyData([PlyElement.describe(el, "vertex")]).write(path)
    back = gc.ply_to_data_frame(from_3dgs_ply(path))
    gap = gc.raw_gap(back, g)
    assert max(gap.values()) < 1e-5, gap
    assert (g["xyz"] @ gc.PLY_T.T)[:, 1] == pytest.approx(-g["xyz"][:, 2])  # the PLY's y is the data frame's -z


def test_raw_gap_sees_a_wrong_frame():
    g = random_gaussians()
    turned = dict(g, xyz=g["xyz"] @ gc.PLY_T.T)
    assert gc.raw_gap(turned, g)["xyz"] > 0.1
    assert gc.raw_gap(dict(g, rotation=-g["rotation"]), g)["rotation"] < 1e-12  # q and -q: the same rotation


@pytest.mark.parametrize("yaw", [0.0, 90.0])
def test_to_world(yaw):
    frame, g = make_frame(4), random_gaussians(seed=1)
    w = gc.to_world(g, frame, yaw)
    np.testing.assert_allclose(w["xyz"], frame.to_world(g["xyz"] @ rot_z(yaw)), atol=1e-5)  # p = Rz^T q
    np.testing.assert_allclose(w["scale"], frame.scale * g["scale"], rtol=1e-6)
    M = frame.R @ rot_z(yaw).T
    cov = lambda R, s: R @ np.diag(s ** 2) @ R.T  # noqa: E731
    Rg, Rw = quat_to_mat(g["rotation"]), quat_to_mat(w["rotation"])
    for i in range(5):
        np.testing.assert_allclose(cov(Rw[i], w["scale"][i]), frame.scale ** 2 * M @ cov(Rg[i], g["scale"][i]) @ M.T,
                                   atol=1e-6)
    assert all(w[k].dtype == np.float32 for k in w) and w["opacity"].shape == (len(g["xyz"]),)


# ---------------------------------------------------------------------------------------------------- files
def test_find_coords_and_weights(tmp_path, monkeypatch):
    path, note = gc.find_coords(str(tmp_path))
    assert path is None and "rvg_p3" in note and "missing" in note
    (tmp_path / "rvg_p3").mkdir()
    np.save(tmp_path / "rvg_p3" / "coords64.npy", np.zeros((1, 3), int))
    assert gc.find_coords(str(tmp_path))[0] == str(tmp_path / "rvg_p3" / "coords64.npy")
    assert gc.find_coords(str(tmp_path), str(tmp_path / "x.npy"))[0] is None

    monkeypatch.delenv("GENSFM_WEIGHTS", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert gc.default_weights() == "dotblue/GenSfm"
    snap = tmp_path / "hub" / gc.HF_REPO_DIR / "snapshots" / "abc"
    (snap / "ckpts").mkdir(parents=True)
    (snap / "pipeline.json").write_text("{}")
    assert gc.default_weights() == str(snap)
    assert "ckpts/stage1_joint.safetensors" in gc.missing_bundle_files(str(snap))
    for f in gc.BUNDLE_FILES:
        (snap / f).write_text("")
    assert gc.missing_bundle_files(str(snap)) == []
    monkeypatch.setenv("GENSFM_WEIGHTS", "/somewhere")
    assert gc.default_weights() == "/somewhere"


def test_quarter_turns():
    assert [gc.quarter_turns(y) for y in (0, 90, 180, 270, 360, -90)] == [0, 1, 2, 3, 0, 3]
    with pytest.raises(ValueError):
        gc.quarter_turns(45)


def test_prepare_inputs(tmp_path):
    """a prep dir with 6 views: 4 are fed, the largest visible area first, each as the padded square crop; a view
    without foreground is never taken; p2 falls back to the gw images while the renders are missing."""
    frame = ObjectFrame([0, 0, 0], np.eye(3), 1.0)
    views = tmp_path / "prep" / "views"
    views.mkdir(parents=True)
    cams, H, W = [], 120, 160
    for i, (az, size) in enumerate([(0, 30), (20, 50), (90, 40), (180, 44), (270, 36), (300, 2)]):
        a = np.deg2rad(az)
        vis = np.zeros((H, W), np.uint8)
        vis[10:10 + size, 5:5 + size] = 255  # touches the photo's corner region: the crop needs padding
        Image.fromarray(vis).save(views / f"vis_{i:02d}.png")
        rgb = np.full((H, W, 3), 90, np.uint8)
        Image.fromarray(rgb).save(views / f"photo_{i:02d}.png")
        Image.fromarray(np.dstack([rgb, vis])).save(views / f"rgba_{i:02d}.png")
        cams.append({"name": f"{i:02d}", "c2w": look_at(2 * np.array([np.cos(a), np.sin(a), 0.2]), np.zeros(3)).tolist(),
                     "K": [[100.0, 0, 80.0], [0, 100.0, 60.0], [0, 0, 1]], "W": W, "H": H, "visible_px": size * size})
    (views / "cams.json").write_text(json.dumps(cams))
    out = tmp_path / "run"
    (out / "inputs").mkdir(parents=True)
    kind, got = gc.prepare_inputs(str(tmp_path / "prep"), frame, "p1", 4, str(out))
    assert kind == "photo_vis" and got[0]["name"] == "01" and "05" not in [v["name"] for v in got] and len(got) == 4
    assert [v["visible_px"] for v in got] == sorted((v["visible_px"] for v in got), reverse=True)
    for v in got:
        fed = np.asarray(Image.open(v["path"]))
        assert fed.shape[0] == fed.shape[1] and fed.shape[2] == 4 and (fed[..., 3] == 0).any()
        assert int((fed[..., 3] > 0).sum()) == v["alpha_px"] == v["visible_px"]
        assert v["origin"][0] < 0 or v["origin"][1] < 0  # the window leaves the photo: padded
    assert sorted(os.listdir(out / "inputs")) == sorted(f"{v['name']}.png" for v in got)
    kind2, _ = gc.prepare_inputs(str(tmp_path / "prep"), frame, "p2", 4, str(out))
    assert kind2 == "gw"  # no render_<i>.png yet
