"""CPU tests of the training-view subset (train.py --max_train_views, utils/view_select.py), numpy only, no GPU.

Checks the properties the recipe relies on: the right count, test views untouched (Scene's job, asserted via the
returned list only), original order kept, determinism, and that FPS really spreads over the capture where a stride
baseline would not.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.view_select import camera_poses, fps_order, select_views  # noqa: E402


def cam(centre, forward=(0.0, 0.0, 1.0), name=None):
    """A CameraInfo-shaped stub: W2C = [[R.T, T]], so R columns are the camera axes and T = -R.T @ centre."""
    f = np.asarray(forward, dtype=np.float64)
    f = f / np.linalg.norm(f)
    up = np.array([0.0, 1.0, 0.0]) if abs(f[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(up, f); x /= np.linalg.norm(x)
    y = np.cross(f, x)
    R = np.stack([x, y, f], axis=1)              # columns = camera axes in world space
    T = -R.T @ np.asarray(centre, dtype=np.float64)
    return SimpleNamespace(R=R, T=T, image_name=name or f"c{centre[0]:.1f}_{centre[1]:.1f}_{centre[2]:.1f}")


def ring(n, radius=4.0):
    """A turntable capture: n cameras on a circle, each looking at the origin."""
    out = []
    for i in range(n):
        a = 2 * np.pi * i / n
        c = np.array([radius * np.cos(a), 0.0, radius * np.sin(a)])
        out.append(cam(c, forward=-c, name=f"v{i:04d}"))
    return out


def test_camera_poses_recovers_centre_and_direction():
    c = np.array([1.0, -2.0, 3.0])
    f = np.array([0.0, 0.0, 1.0])
    centres, dirs = camera_poses([cam(c, forward=f)])
    assert np.allclose(centres[0], c, atol=1e-9)
    assert np.allclose(dirs[0], f, atol=1e-9)


def test_no_subset_when_enough_views():
    cams = ring(8)
    kept, info = select_views(cams, 20)
    assert len(kept) == 8 and info["mode"] == "all"
    kept, info = select_views(cams, 0)
    assert len(kept) == 8 and info["mode"] == "all"


def test_count_order_and_determinism():
    cams = ring(200)
    kept, info = select_views(cams, 100)
    assert len(kept) == 100 == info["kept"] and info["total"] == 200
    names = [c.image_name for c in kept]
    assert names == sorted(names), "kept views must stay in the original capture order"
    kept2, info2 = select_views(cams, 100)
    assert info["indices"] == info2["indices"], "selection must be deterministic"


def test_fps_spreads_over_the_capture_better_than_stride():
    """Half the capture lingers in one spot: FPS must still cover the other half, a stride must not."""
    lingering = [cam(np.array([4.0, 0.0, 0.0]) + 0.01 * i, forward=(-1, 0, 0), name=f"a{i:04d}")
                 for i in range(100)]
    spread = ring(100)[50:]                                  # a distinct arc of the circle
    cams = lingering + spread
    kept_fps, info_fps = select_views(cams, 20, mode="fps")
    kept_str, info_str = select_views(cams, 20, mode="stride")
    far_fps = sum(1 for c in kept_fps if c.image_name.startswith("v"))
    far_str = sum(1 for c in kept_str if c.image_name.startswith("v"))
    assert far_fps > far_str, f"fps took {far_fps} of the spread arc, stride took {far_str}"
    # the headline property: no dropped camera is left far from a kept one
    assert info_fps["coverage_in_scene_radii"]["nearest_kept_camera_max"] < \
           info_str["coverage_in_scene_radii"]["nearest_kept_camera_max"]


def test_direction_matters_for_cameras_standing_together():
    """Two cameras at the same place looking opposite ways are two different views, and FPS must see that."""
    here = np.array([0.0, 0.0, 0.0])
    cams = [cam(here, forward=(0, 0, 1), name="fwd"), cam(here, forward=(0, 0, -1), name="bwd")] + \
           [cam(np.array([3.0, 0.0, 0.0]) + 0.001 * i, forward=(1, 0, 0), name=f"pile{i}") for i in range(10)]
    kept, _ = select_views(cams, 3, mode="fps", dir_weight=1.0)
    names = {c.image_name for c in kept}
    assert "fwd" in names and "bwd" in names, f"both directions should survive, got {names}"


def test_degenerate_all_identical_cameras():
    cams = [cam(np.zeros(3), name=f"same{i}") for i in range(10)]
    kept, info = select_views(cams, 4, mode="fps")
    assert len(kept) == 4 and info["kept"] == 4


def test_stride_returns_exactly_n():
    for total, n in ((200, 100), (101, 100), (923, 100), (7, 3)):
        kept, _ = select_views(ring(total), n, mode="stride")
        assert len(kept) == n, (total, n, len(kept))


def test_fps_returns_exactly_n():
    for total, n in ((200, 100), (101, 100), (923, 100), (7, 3)):
        kept, _ = select_views(ring(total), n, mode="fps")
        assert len(kept) == n, (total, n, len(kept))


def test_bad_mode_is_rejected():
    with pytest.raises(ValueError):
        select_views(ring(10), 5, mode="random")


def test_fps_order_seeded_is_stable():
    feat = np.random.RandomState(0).rand(50, 3)
    a = fps_order(feat, 10, seed_index=0)
    b = fps_order(feat, 10, seed_index=0)
    assert a == b and a[0] == 0 and len(set(a)) == 10
