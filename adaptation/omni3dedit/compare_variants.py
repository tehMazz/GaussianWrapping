#!/usr/bin/env python3
"""Compare the kitchen scene-test variants of one mode (scene_global.sbatch: default, perchunk, cfg<X>, ...).

Reads every ``output/omni3dedit/<scene>/edit_<mode>[_*]/metrics.json`` (chunk_consistency.py) and writes

    output/omni3dedit/<scene>/compare_<mode>/
        table.md / table.json   one row per variant: duplicated-view agreement A vs B (PSNR, PSNR inside the
                                mask, LPIPS), PSNR vs source over all views and over the non-anchor views
                                (an anchor is edited on purpose; perchunk has 3 of them), and outside the mask
        side_by_side.png        3 views, one per chunk (the middle non-duplicated view of each chunk):
                                source | default | each variant; object mode crops around the object

Run in the omni3dedit_official env (torch for the 576^2 crop of the masks):
    $ENVS/omni3dedit_official/bin/python adaptation/compare_variants.py --mode object
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunk_consistency import SIZE, crop576, label, load_pair  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO.parent / "output" / "omni3dedit"
COLS = [("psnr_AB", "PSNR A/B"), ("psnr_AB_inside_mask", "PSNR A/B in mask"), ("lpips_AB", "LPIPS A/B"),
        ("psnr_vs_source_all_views", "PSNR vs src (all)"), ("psnr_vs_source_non_anchor", "PSNR vs src (non-anchor)"),
        ("psnr_outside_mask_all_views", "PSNR out-mask (all)"),
        ("psnr_outside_mask_non_anchor", "PSNR out-mask (non-anchor)"), ("n_views_missing", "missing")]


def sort_key(name: str, mode: str) -> tuple:
    rest = name[len(f"edit_{mode}"):]
    m = re.search(r"_cfg([0-9.]+)", rest)
    return (rest != "", "perchunk" in rest, float(m.group(1)) if m else 0.0, rest)


def mean(xs: list) -> float | None:
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isinf(x)]
    return round(float(np.mean(xs)), 4) if xs else None


def row_for(metrics: dict, anchors: list[str]) -> dict:
    s, views = metrics.get("summary", {}), metrics.get("views", {})
    non_anchor = [r for k, r in views.items() if k not in anchors]
    return {"psnr_AB": s.get("psnr_AB"), "psnr_AB_inside_mask": s.get("psnr_AB_inside_mask"),
            "lpips_AB": s.get("lpips_AB"), "psnr_vs_source_all_views": s.get("psnr_vs_source_all_views"),
            "psnr_vs_source_non_anchor": mean([r.get("psnr_vs_source") for r in non_anchor]),
            "psnr_outside_mask_all_views": s.get("psnr_vs_source_outside_mask_all_views"),
            "psnr_outside_mask_non_anchor": mean([r.get("psnr_vs_source_outside_mask") for r in non_anchor]),
            "n_views_missing": s.get("n_views_missing"), "anchors": anchors}


def outputs(variant_dir: Path) -> dict[str, Path]:
    """name -> [source | edited] PNG over every <scene_name>_iter_* dir of the variant."""
    return {f.stem: f for f in sorted((variant_dir / "results").glob("*/*_iter_*/*.png"))}


def object_box(scene_dir: Path, stem: str, margin: float = 0.35, min_side: int = 192) -> tuple[int, int, int, int]:
    """Square box (576^2 crop pixels) around the object mask, `margin` of its size on each side."""
    m = np.asarray(Image.open(scene_dir / "masks" / f"{stem}.png").convert("L"), np.float32)[..., None] / 255.0
    m = crop576(m)[..., 0] > 0.5
    if not m.any():
        return 0, 0, SIZE, SIZE
    ys, xs = np.nonzero(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    side = int(min(SIZE, max(min_side, (1 + 2 * margin) * max(np.ptp(ys), np.ptp(xs)))))
    y0 = int(min(max(0, cy - side / 2), SIZE - side))
    x0 = int(min(max(0, cx - side / 2), SIZE - side))
    return x0, y0, x0 + side, y0 + side


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("global", "object"), required=True)
    p.add_argument("--scene", default="kitchen")
    p.add_argument("--root", type=Path, default=OUT_ROOT, help="output/omni3dedit")
    p.add_argument("--views", nargs="+", help="Stems to show (default: one per chunk).")
    p.add_argument("--out", type=Path, help="Default <root>/<scene>/compare_<mode>.")
    args = p.parse_args()

    base = args.root / args.scene
    default = f"edit_{args.mode}"
    dirs = sorted([d for d in base.iterdir() if d.is_dir() and (d.name == default or d.name.startswith(default + "_"))
                   and (d / "metrics.json").exists()], key=lambda d: sort_key(d.name, args.mode))
    assert dirs, f"no {default}*/metrics.json under {base}"
    scene_dir = REPO / "data" / "mip360" / args.scene
    views_default = json.loads((scene_dir / default / "views.json").read_text())

    rows = {}
    for d in dirs:
        m = json.loads((d / "metrics.json").read_text())
        anchors = m.get("anchor_stems")
        if not anchors:                         # metrics.json from before the variants: the single anchor
            vj = scene_dir / ("_".join(d.name.split("_")[:2]) + ("_perchunk" if "_perchunk" in d.name else "")) / "views.json"
            v = json.loads(vj.read_text())
            anchors = v.get("anchors") or [v["anchor"]]
        rows[d.name] = row_for(m, anchors)

    cols = [c for c in COLS if args.mode == "object" or "mask" not in c[0]]
    fmt = lambda x: "-" if x is None else (f"{x:.4f}" if isinstance(x, float) and x < 1 else str(x))  # noqa: E731
    lines = ["| variant | anchors | " + " | ".join(h for _, h in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name, r in rows.items():
        lines.append(f"| {name} | {' '.join(r['anchors'])} | " + " | ".join(fmt(r[k]) for k, _ in cols) + " |")
    table = "\n".join(lines)
    print(table)

    out = args.out or base / f"compare_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.md").write_text(table + "\n")
    (out / "table.json").write_text(json.dumps(rows, indent=1))

    # side-by-side: one view per chunk (middle of the chunk's non-duplicated views)
    if args.views:
        show = [(s, "") for s in args.views]
    else:
        dups = set(views_default["duplicates"])
        show = []
        for c, chunk in enumerate(views_default["chunk_stems"]):
            own = [s for s in chunk if s not in dups]
            show.append((own[len(own) // 2], "ABC"[c]))
    outs = {d.name: outputs(d) for d in dirs}
    t = SIZE // 2
    sheet = Image.new("RGB", ((1 + len(dirs)) * t, len(show) * t), (255, 255, 255))
    for i, (stem, chunk) in enumerate(show):
        src = next((load_pair(o[stem])[0] for o in outs.values() if stem in o), None)
        box = object_box(scene_dir, stem) if args.mode == "object" else (0, 0, SIZE, SIZE)
        x0, y0, x1, y1 = box
        cells = [(src, f"{stem} source" + (f" (chunk {chunk})" if chunk else ""))]
        for name in outs:
            e = load_pair(outs[name][stem])[1] if stem in outs[name] else None
            cells.append((e, name.replace(f"edit_{args.mode}", "default", 1) if name == default
                          else name[len(default) + 1:]))
        for j, (img, text) in enumerate(cells):
            if img is None:
                continue
            sheet.paste(label(img[y0:y1, x0:x1], text), (j * t, i * t))
    sheet.save(out / "side_by_side.png")
    print(f"views: {' '.join(s for s, _ in show)}\n-> {out / 'table.md'}, {out / 'side_by_side.png'}")


if __name__ == "__main__":
    main()
