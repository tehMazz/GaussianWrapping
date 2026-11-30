"""vse_reel.py CPU tests: the orbit pose rebuild (count / stride / values / refusals), the --states and --pairs
parsers, and the side-by-side compositor on synthetic frames (correct widths + a title bar naming left / right).

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/test_reel.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

import vse_reel as vr  # noqa: E402


def fake_path(n=260, w=768, h=512):
    """A synthetic path.json dict shaped like the smoke orbit (frame k's w2c carries k in [0, 3] so values are
    checkable)."""
    frames = []
    for k in range(n):
        w2c = np.eye(4)
        w2c[0, 3] = float(k)
        frames.append({"w2c": w2c.tolist()})
    return {"frames": frames, "fovx": 0.9, "fovy": 0.62, "width": w, "height": h}


# ====================================================================== orbit pose rebuild
def test_orbit_poses_count_and_stride():
    p = fake_path(260)
    for stride in (1, 2, 7):
        ids, w2cs = vr.orbit_poses(p, stride)
        assert len(ids) == len(w2cs) == math.ceil(260 / stride)
        assert ids == list(range(0, 260, stride))
    ids, w2cs = vr.orbit_poses(p, 2)           # the night's setting: 260 frames, stride 2 -> 130
    assert len(ids) == 130 and ids[0] == 0 and ids[-1] == 258
    assert w2cs[3][0, 3] == 6.0                # frame ids[3] = 6: the rebuilt pose IS that path frame's w2c
    assert w2cs[0].shape == (4, 4) and w2cs[0].dtype == np.float64


def test_orbit_poses_refusals():
    p = fake_path(10)
    with pytest.raises(SystemExit):
        vr.orbit_poses(p, 0)                   # stride < 1
    with pytest.raises(SystemExit):
        vr.orbit_poses({"frames": [], "fovx": 1, "fovy": 1, "width": 8, "height": 8}, 1)   # empty path
    with pytest.raises(SystemExit):
        vr.orbit_poses({"frames": p["frames"]}, 1)                                         # missing fov / size keys
    bad = fake_path(3)
    del bad["frames"][1]["w2c"]
    with pytest.raises(SystemExit):
        vr.orbit_poses(bad, 1)                 # a frame without w2c


# ====================================================================== parsers
def test_parse_states():
    st = vr.parse_states(" fv0=a/state.pt, fv5_c1 = b/state.pt ,it1b=c.pt")
    assert list(st) == ["fv0", "fv5_c1", "it1b"]            # order kept
    assert st["fv5_c1"] == "b/state.pt"
    for bad in ("", "fv0", "=x.pt", "fv0=", "fv0=a.pt,fv0=b.pt", "a b=c.pt"):
        with pytest.raises(SystemExit):
            vr.parse_states(bad)


def test_parse_pairs():
    labels = ["fv0", "fv5_c1", "it1b", "p2c"]
    assert vr.parse_pairs("", labels) == []
    assert vr.parse_pairs("fv0|fv5_c1, it1b|p2c", labels) == [("fv0", "fv5_c1"), ("it1b", "p2c")]
    for bad in ("fv0", "fv0|", "fv0|fv5_c1|it1b", "fv0|nope", "fv0|fv0"):
        with pytest.raises(SystemExit):
            vr.parse_pairs(bad, labels)


def test_parse_size():
    assert vr.parse_size("") is None
    assert vr.parse_size("768x512") == (768, 512)
    with pytest.raises(SystemExit):
        vr.parse_size("768")
    with pytest.raises(SystemExit):
        vr.parse_size("768x512x3")


# ====================================================================== side-by-side compositor
def test_sbs_frame_geometry_and_titles():
    w, h = 320, 180
    left = Image.new("RGB", (w, h), (200, 30, 30))
    right = Image.new("RGB", (w, h), (30, 30, 200))
    out = vr.sbs_frame(left, right, "left: fv0", "right: fv5_c1")
    assert out.size == (2 * w, h + vr.BAR_H)                 # width doubles, one title bar on top
    a = np.asarray(out)
    assert tuple(a[vr.BAR_H + h // 2, w // 4]) == (200, 30, 30)          # left half = the left frame
    assert tuple(a[vr.BAR_H + h // 2, w + w // 4]) == (30, 30, 200)      # right half = the right frame
    bar = a[: vr.BAR_H]
    assert tuple(bar[2, 2 * w - 4]) == (255, 255, 255)       # bar background is white ...
    assert bar[:, : w - 1].min() < 128                       # ... and each half's title drew dark pixels
    assert bar[:, w + 1:].min() < 128
    assert (a[:, w - 1] == 0).all() and (a[:, w] == 0).all()  # the divider between the halves


def test_sbs_frame_refuses_mismatched_sizes():
    with pytest.raises(SystemExit):
        vr.sbs_frame(Image.new("RGB", (64, 48)), Image.new("RGB", (64, 50)), "a", "b")
