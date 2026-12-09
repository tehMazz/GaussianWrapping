"""RL (relighting study) pure helpers of insertion/rl_prep.py, rl_fit.py and rl_eval.py. CPU only.

    python -m pytest -q gaussian_wrapping/tests/test_rl.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))
from insertion import rl_eval, rl_fit, rl_key, rl_prep  # noqa: E402


def test_window_index_closed_path_repeats_camera_zero():
    assert [rl_prep.window_index(k, 80, True) for k in (0, 79, 80)] == [0, 79, 0]
    assert [rl_prep.window_index(k, 81, False) for k in (0, 79, 80)] == [0, 79, 80]


def test_spiral_radii_geometric():
    r = rl_prep.spiral_radii(81, 4.4, 1.5)
    assert r[0] == pytest.approx(4.4) and r[-1] == pytest.approx(1.5)
    ratio = r[1:] / r[:-1]
    assert np.allclose(ratio, ratio[0])


def test_tone_fit_recovers_a_global_grade():
    rng = np.random.default_rng(0)
    src = rng.uniform(0.1, 0.7, (16, 20, 3)).astype(np.float32)             # 0.7 * 1.2 + 0.05 < 1: no clipping
    key = (src * np.array([1.2, 0.9, 0.6]) + np.array([0.05, 0.0, -0.02])).astype(np.float32)
    M = rl_prep.fit_tone(src, key)
    assert np.abs(rl_prep.apply_tone(src, M) - key).max() < 1e-4


def test_light_only_target_keeps_texture_takes_light():
    rng = np.random.default_rng(1)
    tex = rng.uniform(0.3, 0.6, (64, 64, 3)).astype(np.float32)
    assert np.abs(rl_fit.light_only_target(tex, tex, 6.0) - tex).max() < 1e-5  # no relight: unchanged
    dark = rl_fit.light_only_target(tex, np.full_like(tex, 0.2), 6.0)       # flat darker frame: texture survives
    assert dark.mean() < 0.6 * tex.mean()
    assert np.corrcoef(dark.ravel(), tex.ravel())[0, 1] > 0.95


def test_masked_blur_ignores_invalid_pixels():
    x = np.ones((32, 32), np.float32)
    valid = np.ones((32, 32), bool)
    valid[:, 16:] = False
    x[:, 16:] = 0.0                                                           # empty (black) half must not leak in
    b = rl_fit.masked_blur(x, 4.0, valid)
    assert np.abs(b[:, :16] - 1).max() < 1e-3


def test_ecorr_same_structure_vs_other():
    rng = np.random.default_rng(2)
    a = np.zeros((48, 48, 3), np.float32)
    a[10:30, 12:36] = 0.8
    assert rl_fit.ecorr(a, a * 0.5 + 0.1) > 0.99                              # a relight keeps the edges
    assert rl_fit.ecorr(a, rng.uniform(0, 1, a.shape).astype(np.float32)) < 0.3


def test_tone_transfer_share():
    s = np.full((4, 4, 3), 0.5, np.float32)
    t = np.full((4, 4, 3), 0.3, np.float32)
    assert rl_fit.tone_transfer(s, t, t) == pytest.approx(1.0)
    assert rl_fit.tone_transfer(s, s, t) == pytest.approx(0.0)
    assert rl_fit.tone_transfer(s, (s + t) / 2, t) == pytest.approx(0.5)
    assert rl_fit.tone_transfer(s, s, s) is None


def test_held_out_and_find_target(tmp_path):
    assert [k for k in range(20) if rl_fit.held_out(k, 8, 4)] == [4, 12]
    assert not any(rl_fit.held_out(k, 0, 4) for k in range(20))
    (tmp_path / "00003.png").write_bytes(b"x")
    (tmp_path / "orbit005.png").write_bytes(b"x")
    assert rl_fit.find_target(str(tmp_path), 3, "orbit003").endswith("00003.png")
    assert rl_fit.find_target(str(tmp_path), 5, "orbit005").endswith("orbit005.png")
    assert rl_fit.find_target(str(tmp_path), 7, "orbit007") is None


def test_frame_code_zero_mean_and_identity():
    torch = pytest.importorskip("torch")
    code = torch.tensor([[0.2, 0.0, -0.1, 0.01, 0.0, 0.0], [0.0, 0.1, 0.1, -0.03, 0.02, 0.0]])
    cz = rl_fit.centred_code(code)
    assert torch.allclose(cz.mean(0), torch.zeros(6), atol=1e-7)
    img = torch.rand(3, 5, 7)
    assert torch.allclose(rl_fit.apply_code(img, torch.zeros(6)), img)
    same = rl_fit.centred_code(torch.ones(4, 6) * 0.3)                        # a shared shift is removed entirely
    assert torch.allclose(same, torch.zeros(4, 6), atol=1e-7)


def test_neighbours_closed_and_open():
    assert rl_eval.neighbours(1, 80, 4, True) == [77, 5]
    assert rl_eval.neighbours(1, 81, 4, False) == [5]
    assert rl_eval.neighbours(80, 81, 4, False) == [76]
    # frames held out by the fit (k % 8 == 4) are never a neighbour: the next frame outwards is used
    assert rl_eval.neighbours(0, 80, 4, True, 8, 4) == [75, 5]
    assert rl_eval.neighbours(8, 80, 4, True, 8, 4) == [3, 13]
    assert rl_eval.neighbours(1, 80, 4, True, 8, 4) == [77, 5]
    for k in range(80):
        assert not any(j % 8 == 4 for j in rl_eval.neighbours(k, 80, 4, True, 8, 4))


def test_warp_identity_and_occlusion():
    torch = pytest.importorskip("torch")
    cam = {"w2c": np.eye(4), "fx": 20.0, "fy": 20.0, "cx": 8.0, "cy": 6.0}
    z = torch.full((12, 16), 2.0)
    img = torch.rand(12, 16, 3)
    w, ok = rl_eval.warp_into(cam, z, cam, z, img)
    assert bool(ok.all()) and torch.allclose(w, img, atol=1e-5)               # same camera: the image itself
    _, ok2 = rl_eval.warp_into(cam, z, cam, z * 0.5, img)                     # neighbour sees a nearer surface
    assert not bool(ok2.any())


def test_local_light_is_zero_for_a_global_grade():
    rng = np.random.default_rng(3)
    s = rng.uniform(0.2, 0.7, (64, 64, 3)).astype(np.float32)
    valid = np.ones((64, 64), bool)
    graded = (s * 0.5 + 0.05).astype(np.float32)
    e, share = rl_fit.local_light(s, graded, graded, valid, 4.0)
    assert e < 0.5 and share is None                                          # a pure colour grade has no local light
    shadow = graded.copy()
    shadow[20:44, 20:44] *= 0.4                                               # a dark patch = local light
    e, share = rl_fit.local_light(s, shadow, shadow, valid, 4.0)
    assert e > 2 and share == pytest.approx(1.0, abs=1e-3)
    assert rl_fit.local_light(s, graded, shadow, valid, 4.0)[1] < 0.2         # a fit with only the grade: ~0


def test_lum_target_takes_shadow_not_local_colour():
    rng = np.random.default_rng(4)
    s = rng.uniform(0.3, 0.6, (64, 64, 3)).astype(np.float32)
    q = (s * 0.6).astype(np.float32)
    q[16:48, 16:48] *= 0.4                                                    # a shadow
    q[:12, :12] = [0.9, 0.1, 0.1]                                             # invented red content
    t = rl_fit.lum_light_target(s, q, 4.0)
    assert t[28:36, 28:36].mean() < 0.6 * t[52:, 52:].mean()                  # the shadow came through
    corner = t[2:8, 2:8].reshape(-1, 3).mean(0)
    assert corner[0] / corner[1] < 1.3                                        # the red did not


def test_key_pick_and_light_change():
    c = [{"ecorr_aligned": 0.9, "light_change_255": 2.0},    # barely relit: not eligible
         {"ecorr_aligned": 0.4, "light_change_255": 40.0},
         {"ecorr_aligned": 0.6, "light_change_255": 30.0}]
    assert rl_key.pick_best(c, 12.0) == 2
    assert rl_key.pick_best(c[:1], 12.0) == 0                                 # nothing eligible: largest change
    src = np.full((32, 32, 3), 0.5, np.float32)
    valid = np.ones((32, 32), bool)
    assert rl_key.light_change(src, src * 0.8, valid) == pytest.approx(0.1 * 255, abs=0.2)


def test_tclight_size_and_config():
    from insertion import rl_tclight as T
    assert T.scaled_size(832, 480, 1.25) == (1040, 600)
    assert all(v % 8 == 0 for v in T.scaled_size(833, 481, 1.3))
    import yaml
    c = yaml.safe_load(T.config_text("/x/req", 1040, 600, 'warm "evening": lamp', 0.01, 123))
    assert c["data"]["rgb_path"] == "/x/req/input" and c["data"]["height"] == 600 and c["data"]["width"] == 1040
    assert c["generation"]["prompt"] == {"edit": 'warm "evening": lamp'}
    assert c["enable_xformers_memory_efficient_attention"] is False


def test_dot3d_missing_files_and_visible_mask(tmp_path):
    from insertion import rl_dot3d as D
    d = tmp_path / "dot3d"
    miss = D.missing_files(str(d), str(d / "flux_parts"))
    assert len(miss) == 2 + len(D.PARTS)
    (d / "image-mask" / "transformer").mkdir(parents=True)
    (d / "image-mask" / "transformer" / "config.json").write_text("{}")
    (d / "pipeline_dot3d.py").write_text("")
    for p in D.PARTS:
        (d / "flux_parts" / p).mkdir(parents=True)
    assert D.missing_files(str(d), str(d / "flux_parts")) == []
    # the mask keeps object pixels in front of the scene (or over nothing), drops hidden and empty ones
    alpha = np.array([[1.0, 1.0, 1.0, 0.2]])
    obj = np.array([[2.0, 2.0, 2.0, 2.0]])
    scene = np.array([[3.0, 1.0, 0.0, 3.0]])
    assert D.visible_mask(alpha, obj, scene).tolist() == [[True, False, True, False]]


def _has_registry():
    from insertion import objects as Ob
    return Path(Ob.O, Ob.ASSETS["bulldozer"]["frame"]).is_file()


def test_scene_and_object_given_as_json_files(tmp_path):
    """place.py outside the Leonardo registry (BakerH VM): a scene and an object as JSON files with explicit paths."""
    import json

    from insertion import metric_scale as M
    from insertion import objects as Ob
    sj = tmp_path / "PCV.json"
    sj.write_text(json.dumps({"ply": "/d/scene.ply", "cams": "/d/sparse/opencv_cameras.json"}))
    assert M.scene_paths(str(sj)) == ("/d/scene.ply", "/d/sparse/opencv_cameras.json", "/d/sparse")
    assert M.scene_name(str(sj)) == "PCV" and M.scene_name("usid_carton") == "usid_carton"
    assert M.scene_json("usid_carton") is None
    R = np.eye(3).tolist()
    oj = tmp_path / "valve.json"
    oj.write_text(json.dumps({"ply": "/d/valve.ply", "centre": [1, 2, 3], "R": R, "scale": 0.5, "noun": "red valve"}))
    a = Ob.asset(str(oj))
    assert a["ply"] == "/d/valve.ply" and a["noun"] == "red valve" and a["src_scene"] == "valve"
    assert a["name"] == "valve"                         # default name = the PLY's file name
    if _has_registry():                                 # Leonardo only: a registry object is named by its key
        assert Ob.asset("bulldozer")["name"] == "bulldozer"
    assert a["centre"].tolist() == [1, 2, 3] and a["R"].shape == (3, 3) and a["scale"] == 0.5
    fr = tmp_path / "object.json"                       # centre / R / scale from a completion_prepare.py frame file
    fr.write_text(json.dumps({"centre": [0, 0, 1], "R": R, "scale": 2.0}))
    oj.write_text(json.dumps({"ply": "/d/valve.ply", "frame": str(fr), "src_scene": "TA_TURBINE"}))
    a = Ob.asset(str(oj))
    assert a["centre"].tolist() == [0, 0, 1] and a["scale"] == 2.0 and a["src_scene"] == "TA_TURBINE"


def test_object_frame_from_gaussians():
    from insertion import objects as Ob
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-1, 1, (4000, 3)) * np.array([0.5, 0.5, 1.0]) + np.array([3.0, -2.0, 5.0])
    xyz[:5] += 50.0                                    # a few stray Gaussians must not move the frame
    op = np.ones(4000)
    op[5:400] = 0.1                                    # transparent ones are ignored, wherever they are
    xyz[5:400] += np.array([4.0, 0.0, 0.0])
    fr = Ob.object_frame(xyz, op, up=[0.0, -0.9, -0.1])
    R = np.array(fr["R"])
    assert np.allclose(fr["centre"], [3.0, -2.0, 5.0], atol=0.05)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(R[:, 2], np.array([0.0, -0.9, -0.1]) / np.linalg.norm([0.0, -0.9, -0.1]))
    assert 2.0 < fr["scale"] < 3.0                     # the box's half diagonal is 1.22
