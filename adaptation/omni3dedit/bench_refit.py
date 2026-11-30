#!/usr/bin/env python3
"""Variant ``omni3dedit_refit`` (ours, secondary to the authors' protocol): 3DGS refit of Omni-3DEdit's
edited *training* views, rendered at the GT test cameras (the route of the earlier mip360 adaptation).

compose: each training view's 576^2 output is resized back onto its centred crop box and pasted into the
photo inside the dilated object mask (dataset train masks, 10 px, 4 px feather); the reference view is the
reference image itself. Views whose mask falls outside the crop by more than 1 % cannot be cleaned and are
left out of the refit (listed in refit/compose.json). Then graphdeco 3DGS (bench_run.sbatch) on
refit/colmap and rendering at recon_test; ``final`` copies those renders to refit/final/<stem>.png.

    python adaptation/bench_refit.py compose --dataset 360-USID --scene carton
    python adaptation/bench_refit.py final   --dataset 360-USID --scene carton
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation

REPO = Path(__file__).resolve().parents[1]
IP = REPO.parent


def omni_box(w: int, h: int, size: int = 576) -> tuple[float, float, float, float]:
    rfs = size / min(w, h)
    rh, rw = math.ceil(rfs * h), math.ceil(rfs * w)
    ct = min(max(0, int(0.5 * rh) - size // 2), rh - size)
    cl = min(max(0, int(0.5 * rw) - size // 2), rw - size)
    return cl / rfs, ct / rfs, (cl + size) / rfs, (ct + size) / rfs


def train_mask(dataset: str, scene: str, stem: str, size: tuple[int, int]) -> np.ndarray:
    if dataset == "360-USID":
        d = IP / "data" / "360-USID" / scene / "object_masks"
        f = next(p for p in d.iterdir() if p.stem == stem)
        m = np.asarray(Image.open(f).convert("L")) > 127
    else:
        m = np.asarray(Image.open(IP / "data" / "SPIn-NeRF" / scene / "images_4" / "label" / f"{stem}.png").convert("L")) > 0
    assert m.shape == (size[1], size[0]), (stem, m.shape, size)
    return m


def compose(dataset: str, scene: str, dilate_px: int = 10, feather_px: int = 4, max_outside: float = 0.01) -> None:
    d = REPO / "data" / "bench" / dataset / scene
    m = REPO / "output" / dataset / scene / "refit"
    views = json.loads((d / "views.json").read_text())
    raws = sorted((m / "results" / "remove").glob(f"{scene}_iter_*"))
    assert len(raws) == 1, raws
    raw, ref = raws[0], views["reference"]
    W, H = views["size"]
    x0, y0, x1, y1 = (int(round(v)) for v in omni_box(W, H))
    inside = np.zeros((H, W), bool)
    inside[y0:y1, x0:x1] = True
    col = m / "colmap"
    if col.exists():
        shutil.rmtree(col)
    (col / "images").mkdir(parents=True)
    (col / "sparse" / "0").mkdir(parents=True)
    train_files = {p.stem: p for p in (d / "recon_train" / "images").iterdir()}
    kept, dropped = [], {}
    for stem in views["train"]:
        photo_path = train_files[stem]
        out_path = col / "images" / photo_path.name
        photo = np.asarray(Image.open(photo_path).convert("RGB"), np.float32)
        if stem == ref:
            comp = Image.open(views["reference_image"]).convert("RGB")
        else:
            mask = binary_dilation(train_mask(dataset, scene, stem, (W, H)), iterations=dilate_px)
            outside = float((mask & ~inside).sum() / max(mask.sum(), 1))
            if outside > max_outside:
                dropped[stem] = round(outside, 4)
                continue
            pair = Image.open(raw / f"{stem}.png").convert("RGB")
            edited = pair.crop((pair.width // 2, 0, pair.width, pair.height)).resize((x1 - x0, y1 - y0), Image.LANCZOS)
            canvas = photo.copy()
            canvas[y0:y1, x0:x1] = np.asarray(edited, np.float32)
            mimg = Image.fromarray((mask * 255).astype(np.uint8))
            alpha = np.asarray(mimg.filter(ImageFilter.GaussianBlur(feather_px)), np.float32) / 255.0
            alpha = (np.maximum(alpha, mask.astype(np.float32)) * inside)[..., None]
            comp = Image.fromarray((alpha * canvas + (1 - alpha) * photo).round().clip(0, 255).astype(np.uint8))
        if photo_path.suffix.lower() in (".jpg", ".jpeg"):
            comp.save(out_path, quality=100, subsampling=0)
        else:
            comp.save(out_path)
        kept.append(photo_path.name)
    src_sparse = d / "recon_train" / "sparse" / "0"
    shutil.copy(src_sparse / "cameras.txt", col / "sparse" / "0" / "cameras.txt")
    lines = (src_sparse / "images.txt").read_text().splitlines()
    with open(col / "sparse" / "0" / "images.txt", "w") as f:
        for line in lines:
            if line.strip() and line.split()[-1] in kept:
                f.write(line + "\n\n")
    for n in ("points3D.bin", "points3D.ply"):
        if (src_sparse / n).exists():
            (col / "sparse" / "0" / n).symlink_to((src_sparse / n).resolve())
    (m / "compose.json").write_text(json.dumps({"kept": len(kept), "dropped_outside_crop": dropped,
                                                "crop_box_px": [x0, y0, x1, y1], "dilate_px": dilate_px}, indent=1))
    print(f"refit compose {dataset}/{scene}: {len(kept)} views kept, {len(dropped)} dropped (mask outside the crop)")


def final(dataset: str, scene: str) -> None:
    d = REPO / "data" / "bench" / dataset / scene
    m = REPO / "output" / dataset / scene / "refit"
    test = json.loads((d / "views.json").read_text())["test"]
    rend = sorted((m / "3dgs" / "train" / "ours_30000" / "renders").glob("*.png"))
    assert len(rend) == len(test), (len(rend), len(test))
    (m / "final").mkdir(exist_ok=True)
    for i, stem in enumerate(test):  # graphdeco renders the cameras sorted by file name = views.json order
        shutil.copy(rend[i], m / "final" / f"{stem}.png")
    print(f"refit final {dataset}/{scene}: {len(test)} test renders")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["compose", "final"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--scene", required=True)
    a = p.parse_args()
    (compose if a.what == "compose" else final)(a.dataset, a.scene)


if __name__ == "__main__":
    main()
