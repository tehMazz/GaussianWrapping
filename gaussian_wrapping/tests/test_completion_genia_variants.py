"""CPU tests of the GenIA arms of the gen7 study (completion/genia_variants.py): no model is loaded.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_genia_variants.py
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import genia_variants as gv  # noqa: E402

H, W = 40, 60
K = np.array([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1]])
CENTRE, RADIUS = np.array([0.0, 0.0, 4.0]), 1.0


def _c2w(x):
    """camera at (x, 0, 0) looking down +z (OpenCV)."""
    m = np.eye(4)
    m[0, 3] = x
    return m


def _box(x0, x1, y0=5, y1=35):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


@pytest.fixture
def prep(tmp_path):
    """3 views. vis = columns 10..30 (view 02: nothing visible), render alpha = columns 12..48, full-scene depth 4
    with a hole (0) in rows 5..8, object-alone depth 4.2 inside the alpha."""
    v = tmp_path / "views"
    v.mkdir()
    cams = [{"name": f"{i:02d}", "c2w": _c2w(x).tolist(), "K": K.tolist(), "W": W, "H": H}
            for i, x in enumerate((-1.0, 0.0, 4.0))]
    (v / "cams.json").write_text(json.dumps(cams))
    rng = np.random.default_rng(0)
    for i in range(3):
        n = f"{i:02d}"
        photo = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        render = rng.integers(0, 250, (H, W, 3), dtype=np.uint8)
        vis = _box(10, 30) if i < 2 else np.zeros((H, W), bool)
        alpha = _box(12, 48)
        Image.fromarray(photo).save(v / f"photo_{n}.png")
        Image.fromarray(vis.astype(np.uint8) * 255).save(v / f"vis_{n}.png")
        Image.fromarray(np.dstack([photo, alpha.astype(np.uint8) * 255])).save(v / f"rgba_{n}.png")
        Image.fromarray(np.dstack([render, alpha.astype(np.uint8) * 255])).save(v / f"render_{n}.png")
        depth = np.full((H, W), 4.0, np.float32)
        depth[5:8] = 0.0
        np.save(v / f"depth_{n}.npy", depth)
    (tmp_path / "object.json").write_text(json.dumps({"sphere_centre": CENTRE.tolist(), "sphere_radius": 3.0}))
    return str(tmp_path)


def _add_rdepth(prep):
    for i in range(3):
        np.save(os.path.join(prep, "views", f"rdepth_{i:02d}.npy"), np.where(_box(12, 48), 4.2, 0.0).astype(np.float32))


def _img(path):
    return np.asarray(Image.open(path))


# ------------------------------------------------------------------------------------------------- inputs
def test_p1_files_mask_and_poses_schema(prep, tmp_path):
    dst = str(tmp_path / "run" / "inputs")
    meta = gv.write_inputs(prep, "p1", dst)
    # view 02 has an empty visible mask: left out, the frames stay 0..n-1
    assert [v["name"] for v in meta["views"]] == ["00", "01"] and [d["name"] for d in meta["dropped"]] == ["02"]
    assert sorted(os.listdir(os.path.join(dst, "rgbs"))) == ["00000.png", "00001.png"]
    assert sorted(os.listdir(os.path.join(dst, "segmentations"))) == ["00000.png", "00001.png"]
    assert not os.path.exists(os.path.join(dst, "depth"))
    for i, n in enumerate(("00", "01")):
        rgb = _img(os.path.join(dst, "rgbs", f"{i:05d}.png"))
        assert rgb.shape == (H, W, 3) and np.array_equal(rgb, _img(os.path.join(prep, "views", f"photo_{n}.png")))
        seg_im = Image.open(os.path.join(dst, "segmentations", f"{i:05d}.png"))
        seg = np.asarray(seg_im)
        assert seg_im.mode == "L" and seg.dtype == np.uint8 and set(np.unique(seg)) == {0, 1}  # 1 = the object
        assert np.array_equal(seg == 1, _box(10, 30))
        rgba = _img(os.path.join(dst, "rgba", f"{i:05d}.png"))
        assert np.array_equal(rgba[..., 3] == 255, _box(10, 30)) and np.array_equal(rgba[..., :3], rgb)
    poses = json.load(open(os.path.join(dst, "poses.json")))
    assert list(poses) == ["cameras"] and len(poses["cameras"]) == 2
    for i, c in enumerate(poses["cameras"]):
        assert set(c) == {"frame", "view", "c2w", "K"} and c["frame"] == i and c["view"] == i
        assert np.shape(c["c2w"]) == (4, 4) and np.shape(c["K"]) == (3, 3)
        assert np.allclose(c["K"], K)                       # pixel K, unchanged (continuous pixel coordinates)
        assert np.allclose(np.asarray(c["c2w"])[3], [0, 0, 0, 1])
    assert json.load(open(os.path.join(dst, "views.json")))["normalisation"] == meta["normalisation"]


def test_p2_render_on_white(prep, tmp_path):
    dst = str(tmp_path / "inputs")
    meta = gv.write_inputs(prep, "p2", dst)
    assert len(meta["views"]) == 3 and meta["kind"] == "gw_render" and meta["depth_source"] is None
    alpha = _box(12, 48)
    for i in range(3):
        rgb = _img(os.path.join(dst, "rgbs", f"{i:05d}.png"))
        render = _img(os.path.join(prep, "views", f"render_{i:02d}.png"))
        assert (rgb[~alpha] == 255).all() and np.array_equal(rgb[alpha], render[..., :3][alpha])
        assert np.array_equal(_img(os.path.join(dst, "segmentations", f"{i:05d}.png")) == 1, alpha)


def test_p2_needs_the_renders(prep, tmp_path):
    os.remove(os.path.join(prep, "views", "render_01.png"))
    with pytest.raises(FileNotFoundError, match="completion_extra_views"):
        gv.write_inputs(prep, "p2", str(tmp_path / "inputs"))


# ------------------------------------------------------------------------------------------- normalisation
def test_world_normalisation_round_trip():
    rng = np.random.default_rng(1)
    c2ws = np.stack([_c2w(x) for x in (-1.0, 0.0, 4.0)])
    c2ws[:, :3, 3] += [0.3, -2.0, 5.0]
    s, t = gv.world_normalisation(c2ws)
    pos = np.stack([gv.normalise_c2w(m, s, t)[:3, 3] for m in c2ws])
    assert np.allclose(pos.mean(0), 0) and np.isclose(np.linalg.norm(pos, axis=1).max(), 1.0)
    assert np.allclose(gv.normalise_c2w(c2ws[0], s, t)[:3, :3], c2ws[0][:3, :3])
    # a world point seen by a camera and its normalised copy seen by the normalised camera: same pixel, depth x s
    x = rng.normal(size=(50, 3)) + [0.0, 0.0, 12.0]
    for m in c2ws:
        mn = gv.normalise_c2w(m, s, t)
        cam = (x - m[:3, 3]) @ m[:3, :3]
        camn = (s * (x - t) - mn[:3, 3]) @ mn[:3, :3]
        assert np.allclose(camn, s * cam)
        assert np.allclose(camn[:, :2] / camn[:, 2:], cam[:, :2] / cam[:, 2:])
    g = {"xyz": s * (x - t), "scale": np.full((50, 3), 0.02), "rotation": np.tile([1.0, 0, 0, 0], (50, 1)),
         "opacity": np.full(50, 0.5), "f_dc": np.zeros((50, 3))}
    back = gv.denormalise_gaussians(g, s, t)
    assert np.allclose(back["xyz"], x) and np.allclose(back["scale"], 0.02 / s)
    assert back["rotation"] is g["rotation"] and back["opacity"] is g["opacity"]
    assert gv.world_normalisation(c2ws, "none")[0] == 1.0
    with pytest.raises(ValueError):
        gv.world_normalisation(np.stack([_c2w(1.0)] * 3))  # no baseline


def test_poses_are_normalised(prep, tmp_path):
    meta = gv.write_inputs(prep, "p2", str(tmp_path / "inputs"))
    s, t = meta["normalisation"]["s"], np.asarray(meta["normalisation"]["t"])
    assert np.allclose(t, [1.0, 0, 0]) and np.isclose(s, 1 / 3.0)  # cameras at x = -1, 0, 4
    cams = json.load(open(tmp_path / "inputs" / "poses.json"))["cameras"]
    assert np.allclose([np.asarray(c["c2w"])[:3, 3] for c in cams], [[-2 / 3, 0, 0], [-1 / 3, 0, 0], [1, 0, 0]])
    assert gv.write_inputs(prep, "p2", str(tmp_path / "inputs"), norm="none")["normalisation"]["s"] == 1.0


# ------------------------------------------------------------------------------------------------- depth
def test_p3_depth_masking_scene(prep, tmp_path):
    dst = str(tmp_path / "inputs")
    meta = gv.write_inputs(prep, "p3", dst)  # no rdepth files: auto = scene
    assert meta["depth_source"] == "scene" and [v["name"] for v in meta["views"]] == ["00", "01"]
    valid = _box(12, 48) & _box(10, 30)  # the mask (render alpha) and visible ...
    valid[5:8] = False                   # ... and depth > 0
    for i in range(2):
        d = np.load(os.path.join(dst, "depth", f"{i:05d}.npy"))
        assert d.dtype == np.float32 and d.shape == (H, W)
        assert np.array_equal(d > 0, valid) and np.allclose(d[valid], 4.0)  # scene units on disk
        assert meta["views"][i]["depth_px"] == valid.sum() and meta["views"][i]["depth_in_sphere"] == 1.0
    assert [d["name"] for d in meta["dropped"]] == ["02"]  # the object is hidden there: no depth of its own
    norm = gv.load_capture_depths(dst, meta)
    assert set(norm) == {0, 1} and np.allclose(norm[0][valid], 4.0 * meta["normalisation"]["s"])


def test_p3_depth_rdepth(prep, tmp_path):
    with pytest.raises(FileNotFoundError, match="rdepth"):
        gv.write_inputs(prep, "p3", str(tmp_path / "x"), p3_depth="rdepth")
    _add_rdepth(prep)
    dst = str(tmp_path / "inputs")
    meta = gv.write_inputs(prep, "p3", dst)
    assert meta["depth_source"] == "rdepth" and len(meta["views"]) == 3  # the object alone: view 02 has depth too
    d = np.load(os.path.join(dst, "depth", "00002.npy"))
    assert np.array_equal(d > 0, _box(12, 48)) and np.allclose(d[d > 0], 4.2)
    assert gv.write_inputs(prep, "p3", dst, p3_depth="scene")["depth_source"] == "scene"


def test_unproject_uses_pixel_centres():
    depth = np.zeros((H, W), np.float32)
    depth[20, 30] = 2.0   # the pixel right / below the principal point (cx = 30, cy = 20): centre at +0.5
    p = gv.unproject(depth, K, _c2w(1.0))
    assert np.allclose(p, [[1.0 + 0.5 / 50 * 2, 0.5 / 50 * 2, 2.0]])


class _Seq:
    def __init__(self, frames):
        self._frame_keys, self._asset_indices, self._frames = list(frames), list(range(len(frames))), frames
        self.downscale_factor = 1

    def __getitem__(self, k):
        return self._frames[k]


def _frame(mask, ma_depth):
    return SimpleNamespace(masks={1: mask}, K_matrix=K / 2 * [[1], [1], [2]], depth_map_z=ma_depth.copy(),
                           valid_mask=np.ones_like(mask), pointmap=np.zeros(mask.shape + (3,), np.float32))


def _crop(image, hw):  # stand-in for GenIA's crop: every second pixel
    out = image[::2, ::2]
    assert out.shape == tuple(hw)
    return out


def _pointmap(depth, Km, valid):  # GenIA's depth_to_pointmap: integer pixel coordinates, NaN where invalid
    z = np.where(valid, depth, np.nan)
    v, u = np.meshgrid(np.arange(depth.shape[0]), np.arange(depth.shape[1]), indexing="ij")
    return np.stack([(u - Km[0, 2]) * z / Km[0, 0], (v - Km[1, 2]) * z / Km[1, 1], z], -1)


def test_override_depth():
    h, w = H // 2, W // 2
    mask = np.zeros((h, w), bool)
    mask[4:16, 5:25] = True
    ours = np.zeros((H, W), np.float32)
    ours[:, :40] = 2.0            # our depth covers columns < 40 (model columns < 20) only
    ours[10] = np.nan             # a broken row (model row 5)
    frames = {"a": _frame(mask, np.full((h, w), 3.0, np.float32)), "b": _frame(mask, np.full((h, w), 1.0, np.float32))}
    seq = _Seq(frames)
    rows = gv.override_depth(seq, {0: ours, 1: ours}, crop=_crop, pointmap=_pointmap)
    valid = mask.copy()
    valid[:, 20:] = False
    valid[5] = False
    for f, row, ratio in zip(frames.values(), rows, (1.5, 0.5)):
        assert f.depth_map_z.dtype == np.float32 and f.valid_mask.dtype == bool and f.pointmap.dtype == np.float32
        assert np.array_equal(f.valid_mask, valid)
        assert np.allclose(f.depth_map_z[valid], 2.0) and (f.depth_map_z[~valid] == 0).all()
        assert np.isnan(f.pointmap[~valid]).all() and np.isfinite(f.pointmap[valid]).all()
        assert np.allclose(f.pointmap[valid][:, 2], 2.0)
        assert np.allclose(f.pointmap[6, 15], [(15 - 15.0) * 2 / 25, (6 - 10.0) * 2 / 25, 2.0])  # K of the model size
        assert row["valid_px"] == valid.sum() and row["mask_px"] == mask.sum() and row["model_hw"] == [h, w]
        assert np.isclose(row["replaced_over_ours_median"], ratio)  # map-anything's depth / ours
    with pytest.raises(KeyError):
        gv.override_depth(_Seq(dict(frames)), {0: ours}, crop=_crop, pointmap=_pointmap)
    with pytest.raises(ValueError, match="no pixel"):
        gv.override_depth(_Seq(dict(frames)), {0: np.zeros_like(ours), 1: ours}, crop=_crop, pointmap=_pointmap)
    seq.downscale_factor = 2
    with pytest.raises(ValueError, match="downscale"):
        gv.override_depth(seq, {0: ours, 1: ours}, crop=_crop, pointmap=_pointmap)


def test_override_depth_with_genias_functions():
    """the real crop and point map (needs the GenIA env: the overlay venv python)."""
    pytest.importorskip("cv2")
    os.environ.setdefault("LIDRA_SKIP_INIT", "1")
    pytest.importorskip("genia.core.utils.sequence")
    from genia.core.utils.sequence import _crop_masks_to_match, crop_resize_intrinsics, fixed_mapping_size
    h0, w0 = 520, 779
    tw, th = fixed_mapping_size(w0 / h0)
    K0 = np.array([[800.0, 0, w0 / 2], [0, 800.0, h0 / 2], [0, 0, 1]], np.float32)
    mask0 = np.zeros((h0, w0), bool)
    mask0[100:400, 200:600] = True
    depth0 = np.where(mask0, 3.0, 0.0).astype(np.float32)
    depth0[100:400, 200:260] = 0.0  # no surface of ours on the left of the mask
    mask = _crop_masks_to_match({1: mask0}, (h0, w0), (th, tw))[1]
    frame = SimpleNamespace(masks={1: mask}, K_matrix=crop_resize_intrinsics(K0, (h0, w0), (th, tw)),
                            depth_map_z=np.full((th, tw), 2.0, np.float32), valid_mask=None,
                            pointmap=np.zeros((th, tw, 3), np.float32))
    row = gv.override_depth(_Seq({"a": frame}), {0: depth0})[0]
    assert row["model_hw"] == [th, tw] == [336, 518]
    # the depth went through the same nearest crop as the mask: valid = the mask minus the strip without depth
    expect = _crop_masks_to_match({1: depth0 > 0}, (h0, w0), (th, tw))[1]
    assert np.array_equal(frame.valid_mask, expect) and 0 < expect.sum() < mask.sum()
    v, u = np.argwhere(expect)[0]
    Km = frame.K_matrix
    assert np.allclose(frame.pointmap[v, u], [(u - Km[0, 2]) * 3 / Km[0, 0], (v - Km[1, 2]) * 3 / Km[1, 1], 3.0], atol=1e-5)
    assert np.isnan(frame.pointmap[~expect]).all()


# ------------------------------------------------------------------------------------------------ output
def test_export_world(tmp_path):
    plyfile = pytest.importorskip("plyfile")
    n, rng = 20, np.random.default_rng(2)
    xyz, f_dc = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    rot = rng.normal(size=(n, 4))
    cols = np.concatenate([xyz, f_dc, np.zeros((n, 1)), np.full((n, 3), np.log(0.1)), rot], 1)
    v = np.zeros(n, dtype=[(k, "f4") for k in names])
    for i, k in enumerate(names):
        v[k] = cols[:, i]
    ply = str(tmp_path / "world.ply")
    plyfile.PlyData([plyfile.PlyElement.describe(v, "vertex")]).write(ply)
    s, t = 0.25, np.array([1.0, -2.0, 3.0])
    assert gv.export_world(ply, str(tmp_path / "gen_gs.npz"), s, t) == n
    g = np.load(tmp_path / "gen_gs.npz")
    assert set(g.files) == {"xyz", "scale", "rotation", "opacity", "f_dc"} and g["xyz"].dtype == np.float32
    assert np.allclose(g["xyz"], xyz / s + t, atol=1e-5) and np.allclose(g["scale"], 0.1 / s, atol=1e-6)
    assert np.allclose(g["opacity"], 0.5) and np.allclose(g["f_dc"], f_dc, atol=1e-6)
    assert np.allclose(np.linalg.norm(g["rotation"], axis=1), 1.0, atol=1e-5)
    assert np.allclose(g["rotation"], rot / np.linalg.norm(rot, axis=1, keepdims=True), atol=1e-5)


def test_recipe_is_the_colleagues():
    path = os.path.join(gv.GENIA_ROOT, "leonardo", "gen_object.py")
    if not os.path.isfile(path):
        pytest.skip(f"{path} is not readable here")
    recipe, warmup = gv.recipe_of(path)
    assert recipe == gv.RECIPE and warmup == gv.WARMUP


# -------------------------------------------------------------------------------------------------- main
def test_prepare_only_one_variant_failing_does_not_stop_the_others(prep, tmp_path):
    for i in range(3):
        os.remove(os.path.join(prep, "views", f"render_{i:02d}.png"))
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        gv.main(["--prep", prep, "--out", str(out), "--variants", "p2", "p1", "p3", "--prepare_only", "--tag", "_t"])
    assert e.value.code == 1
    assert "completion_extra_views" in json.load(open(out / "genia_p2_t" / "failed.json"))["error"]
    assert (out / "genia_p3_t" / "failed.json").exists()
    assert (out / "genia_p1_t" / "inputs" / "poses.json").exists() and not (out / "genia_p1_t" / "failed.json").exists()


def test_prepare_only_clears_stale_results(prep, tmp_path):
    run = tmp_path / "out" / "genia_p1"
    (run / "work").mkdir(parents=True)
    for f in ("gen_gs.npz", "info.json", "failed.json"):
        (run / f).write_text("stale")
    gv.main(["--prep", prep, "--out", str(tmp_path / "out"), "--variants", "p1", "--prepare_only"])
    assert sorted(os.listdir(run)) == ["inputs"]
