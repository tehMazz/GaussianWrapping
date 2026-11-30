#!/usr/bin/env python3
"""Full-resolution test-view renders from Omni-3DEdit's 576^2 outputs (benchmark 2026-09).

Omni-3DEdit sees a centred square crop of every source view (``seva.eval.transform_img_and_K``,
mode "crop": 960x540 -> x 210..750, 1008x567 -> x 220.5..787.5) and returns the edited crop at 576^2,
saved as [source | edited] under ``results/remove/<scene>_iter_*/<stem>.png``. The edited half is
resized back onto its crop box (Lanczos) and pasted over the source view (the graphdeco 3DGS render of
the scene with the object at that test camera); the left/right bands outside the crop, which the
model never sees, stay the source render. No mask is used (the test views have none that the method
could know), so the whole crop is the model's output.

    output/<dataset>/<scene>/final/<stem>.png   one per GT test view, GT size
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def omni_box(w: int, h: int, size: int = 576) -> tuple[float, float, float, float]:
    """Their ``transform_img_and_K(mode='crop')`` centred crop, mapped back to photo pixels (as compose.py)."""
    rfs = size / min(w, h)
    rh, rw = math.ceil(rfs * h), math.ceil(rfs * w)
    ct = min(max(0, int(0.5 * rh) - size // 2), rh - size)
    cl = min(max(0, int(0.5 * rw) - size // 2), rw - size)
    return cl / rfs, ct / rfs, (cl + size) / rfs, (ct + size) / rfs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--scene", required=True)
    a = p.parse_args()
    d = REPO / "data" / "bench" / a.dataset / a.scene
    m = REPO / "output" / a.dataset / a.scene
    views = json.loads((d / "views.json").read_text())
    raws = sorted((m / "results" / "remove").glob(f"{a.scene}_iter_*"))
    assert len(raws) == 1, f"expected one results dir, got {raws}"
    raw = raws[0]
    out = m / "final"
    out.mkdir(exist_ok=True)
    W, H = views["size"]
    x0, y0, x1, y1 = omni_box(W, H)
    X0, X1 = int(math.floor(x0)), int(math.ceil(x1))  # sub-pixel box (SPIn-NeRF): resize to the covering px box
    Y0, Y1 = int(math.floor(y0)), int(math.ceil(y1))
    for stem in views["test"]:
        src = Image.open(d / "remove" / a.scene / "source_view" / f"{stem}.png").convert("RGB")
        assert src.size == (W, H), (stem, src.size)
        pair = Image.open(raw / f"{stem}.png").convert("RGB")
        edited = pair.crop((pair.width // 2, 0, pair.width, pair.height))
        canvas = np.asarray(src).copy()
        canvas[Y0:Y1, X0:X1] = np.asarray(edited.resize((X1 - X0, Y1 - Y0), Image.LANCZOS))
        Image.fromarray(canvas).save(out / f"{stem}.png")
    (m / "compose.json").write_text(json.dumps({"raw": str(raw), "crop_box_px": [X0, Y0, X1, Y1], "size": [W, H],
                                                "n": len(views["test"])}, indent=1))
    print(f"{a.dataset}/{a.scene}: {len(views['test'])} test views composed, crop box x {X0}..{X1} y {Y0}..{Y1} -> {out}")


if __name__ == "__main__":
    main()
