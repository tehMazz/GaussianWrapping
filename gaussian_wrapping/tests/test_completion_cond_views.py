"""CPU tests of the generator input views (completion/cond_views.py) and of completion_extra_views.py's orbit poses.

    python -m pytest -q gaussian_wrapping/tests/test_completion_cond_views.py      (gaussian_wrapping env, no GPU)
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from completion.cond_views import CONDS, load_cond_rgba, suffix  # noqa: E402

H, W = 6, 8


class Stub(types.ModuleType):
    """a module whose every attribute is None: `from <GPU-only module> import x` works."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


@pytest.fixture
def prep(tmp_path):
    """one view "00": k's silhouette = columns 2..5, visible = columns 2..3 (an occluder hides 4..5); the photo is
    red, the composite green, the GW render blue; composite and render carry the silhouette as a 0 / 255 alpha."""
    d = tmp_path / "views"
    d.mkdir()
    sil = np.zeros((H, W), bool)
    sil[:, 2:6] = True
    vis = np.zeros((H, W), bool)
    vis[:, 2:4] = True

    def rgba(colour):
        im = np.zeros((H, W, 4), np.uint8)
        im[..., :3] = colour
        im[..., 3] = sil * 255
        return im

    Image.fromarray(rgba((0, 200, 0))).save(d / "rgba_00.png")
    Image.fromarray(np.full((H, W, 3), (200, 0, 0), np.uint8)).save(d / "photo_00.png")
    Image.fromarray((vis * 255).astype(np.uint8)).save(d / "vis_00.png")
    Image.fromarray(rgba((0, 0, 200))).save(d / "render_00.png")
    return str(tmp_path), sil, vis


def test_conds_and_suffix():
    assert CONDS == ("gw", "photo_sil", "photo_vis", "gw_render")
    assert suffix("gw") == "" and [suffix(c) for c in CONDS[1:]] == ["_photo_sil", "_photo_vis", "_gw_render"]


@pytest.mark.parametrize("mode, colour, alpha", [("gw", (0, 200, 0), "sil"), ("photo_sil", (200, 0, 0), "sil"),
                                                 ("photo_vis", (200, 0, 0), "vis"), ("gw_render", (0, 0, 200), "sil")])
def test_load_cond_rgba(prep, mode, colour, alpha):
    path, sil, vis = prep
    im = load_cond_rgba(path, "00", mode)
    assert im.shape == (H, W, 4) and im.dtype == np.uint8
    mask = {"sil": sil, "vis": vis}[alpha]
    assert np.array_equal(im[..., 3], mask * 255)  # binary alpha
    assert np.all(im[mask][:, :3] == colour)
    if mode.startswith("photo"):  # the photo is kept under the transparent pixels too
        assert np.all(im[..., :3] == colour)
    else:  # the file as is
        file = {"gw": "rgba_00.png", "gw_render": "render_00.png"}[mode]
        assert np.array_equal(im, np.asarray(Image.open(Path(path) / "views" / file)))


def test_default_mode_is_gw(prep):
    assert np.array_equal(load_cond_rgba(prep[0], "00"), load_cond_rgba(prep[0], "00", "gw"))


def test_gw_render_missing_file(prep):
    (Path(prep[0]) / "views" / "render_00.png").unlink()
    with pytest.raises(FileNotFoundError, match="completion_extra_views.py"):
        load_cond_rgba(prep[0], "00", "gw_render")
    assert load_cond_rgba(prep[0], "00", "gw").shape == (H, W, 4)  # the other inputs do not need it


def test_unknown_mode(prep):
    with pytest.raises(ValueError, match="one of"):
        load_cond_rgba(prep[0], "00", "sam")


def test_orbit_poses(monkeypatch):
    # orbit_poses is numpy only: the script's GPU-only imports are stubbed (`scene` does not import on the login
    # node: simple_knn needs gcc 12's libstdc++), so this never skips
    for name in ("beags.common", "completion.gw_utils", "completion_prepare", "gaussian_renderer.beags_api"):
        monkeypatch.setitem(sys.modules, name, Stub(name))
    spec = importlib.util.spec_from_file_location("completion_extra_views_poses", GW / "completion_extra_views.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    rng = np.random.default_rng(0)
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R[:, 2] *= np.sign(np.linalg.det(R))
    centre, radius, size = np.array([1.0, -2.0, 3.0]), 0.8, 768
    dist, views = ev.orbit_poses(centre, R, radius, 16, size, 40.0, 0.7, 20.0)
    assert [v["name"] for v in views] == [f"{i:02d}" for i in range(16)]
    assert [v["elevation"] for v in views] == [20.0] * 8 + [-20.0] * 8
    assert views[1]["azimuth"] == 45.0 and views[8]["azimuth"] == 22.5
    for v in views:
        c2w, K = np.array(v["c2w"]), np.array(v["K"])
        assert np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3)) and np.isclose(np.linalg.det(c2w[:3, :3]), 1.0)
        eye = c2w[:3, 3]
        assert np.isclose(np.linalg.norm(eye - centre), dist)
        assert np.allclose(c2w[:3, 2], (centre - eye) / dist)       # OpenCV: +z looks at the centre
        assert c2w[:3, 1] @ R[:, 2] < 0                             # +y is down
        assert np.isclose(np.degrees(np.arcsin((eye - centre) @ R[:, 2] / dist)), v["elevation"])
        az = np.degrees(np.arctan2((eye - centre) @ R[:, 1], (eye - centre) @ R[:, 0]))  # 0 = the frame's x, 90 = y
        assert abs((az - v["azimuth"] + 180) % 360 - 180) < 1e-6
        # the sphere's outline: project its tangent points in the image plane's x direction
        s = radius / dist
        tangent = centre + radius * (-s * c2w[:3, 2] + np.sqrt(1 - s * s) * c2w[:3, 0])
        cam = (tangent - eye) @ c2w[:3, :3]
        u = K[0, 0] * cam[0] / cam[2] + K[0, 2]
        assert np.isclose(2 * (u - size / 2) / size, 0.7)
        assert (v["W"], v["H"]) == (size, size) and K[0, 2] == K[1, 2] == size / 2
    with pytest.raises(AssertionError):
        ev.orbit_poses(centre, R, radius, 5, size, 40.0, 0.7, 20.0)
