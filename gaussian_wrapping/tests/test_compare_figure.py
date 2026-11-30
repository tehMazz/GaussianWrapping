"""beags_compare_figure.py on synthetic render dirs (CPU). Run from gaussian_wrapping/: python -m pytest -q tests/test_compare_figure.py"""
import os
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from beags_compare_figure import build


def _renders(run, it, views, kinds, size=(40, 30)):
    for k in kinds:
        os.makedirs(run / f"renders_labels_{it}" / k, exist_ok=True)
        for v in views:
            Image.new("RGB", size, (it % 255, 10, 10)).save(run / f"renders_labels_{it}" / k / v)


def test_compare_figure_layout(tmp_path):
    kinds = ["gt", "full", "label_0", "label_1", "without_1"]
    _renders(tmp_path, 30000, ["a.png", "b.png", "c.png"], kinds)
    _renders(tmp_path, 33000, ["a.png", "b.png"], kinds)                    # c missing at 33k: dropped
    out, n = build(str(tmp_path), [30000, 33000], 1, cell=64)
    assert n == 2 and os.path.basename(out) == "compare_labels_30000_33000.jpg"
    img = Image.open(out)
    assert img.width == 7 * (64 + 4)                                        # photo + 2 x (full, object, without)
    assert img.height > 2 * 48                                              # two rows of 64x48 cells + header


def test_compare_figure_needs_without_renders(tmp_path):
    _renders(tmp_path, 30000, ["a.png"], ["full", "label_1"])
    _renders(tmp_path, 33000, ["a.png"], ["full", "label_1"])
    with pytest.raises(FileNotFoundError, match="--remove 1"):
        build(str(tmp_path), [30000, 33000], 1, cell=64)
