#!/usr/bin/env python3
"""Lay one of the ArtiFixer removal scenes out as the unmodified Omni-3DEdit test loader reads it.

    data/mip360/<scene>/images/<stem>.png   the photos the ArtiFixer 3DGUT reconstruction was trained on
    data/mip360/<scene>/masks/<stem>.png    object footprint (255 = object), only for compose.py
    data/mip360/<scene>/views.json          name-sorted stems + reference stem
    data/mip360/<scene>/jsons/demo_remove_<scene>.json
    data/mip360/<scene>/remove/<scene>/source_view/<stem>.png -> images/
    data/mip360/<scene>/remove/<scene>/cond_view/<ref>.png    -> reference/<ref>.png (reference.py)

Footprint: SAM2 mask (ArtiFixer datasets/masks_objid) union projected FlashSplat object opacity
> 0.05, dilated 12 px -- the footprint of ArtiFixer's own removal variants (build_removal_split.py).
Garden uses FlashSplat ``garden_vase``, so the vase standing on the table goes too.

Their ``seva/seva_test_dataset_edit.py`` globs ``<json_folder>/{dataset}_{editing_type}_*.json``
(the remove config allows dataset "demo", type "remove"), keeps the first pair as the fixed edited
reference and walks the rest in chunks of 9, padding the last chunk cyclically. One JSON therefore
covers the whole scene: the reference, then every other view in name (= capture trajectory) order.
Omni-3DEdit is mask- and pose-free (VGGT per chunk); the only edited image it reads is the
reference's ``edited_path``. For the other views the loader also loads ``edited_path`` into the
target slot, but only frames flagged as inputs are encoded (``SevaConditioner.forward``), so it
points at the source photo.

``--chunk_refs`` adds the authors' 360-USID protocol (GitHub issue #2: the 10 source views and the
reference must be close; they took "one close GT view as reference" per 10 views): consecutive
windows of 10 views along the trajectory, each its own JSON in ``jsons_perchunk/`` whose reference
is the window's middle view, edited by reference.py (list in ``chunk_refs.json``). Still their loader.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

REPO = Path(__file__).resolve().parents[1]


def link(target: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(target, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--colmap_dir", type=Path, required=True, help="ArtiFixer output/recon/<scene>/3dgrut_input/<scene>.")
    parser.add_argument("--flashsplat_dir", type=Path, required=True, help="ArtiFixer output/flashsplat/<scene> (garden: garden_vase).")
    parser.add_argument("--mask_dir", type=Path, required=True, help="ArtiFixer datasets/masks_objid/<scene>.")
    parser.add_argument("--reference", required=True, help="Stem of the view that gets the 2D edit.")
    parser.add_argument("--dilate_px", type=int, default=12)
    parser.add_argument("--fg_opacity_threshold", type=float, default=0.05)
    parser.add_argument("--chunk_refs", action="store_true", help="Also write the per-chunk-reference JSONs.")
    args = parser.parse_args()

    d = REPO / "data" / "mip360" / args.scene
    index_by_name = {n: int(i) for i, n in json.loads((args.flashsplat_dir / "frame_names.json").read_text()).items()}
    for sub in ("images", "masks", "jsons"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    stems = []
    for photo_path in sorted((args.colmap_dir / "images").iterdir()):
        stem = photo_path.stem
        photo = Image.open(photo_path).convert("RGB")
        w, h = photo.size
        sam = np.load(args.mask_dir / f"{stem}.npy")
        if sam.shape != (h, w):
            sam = np.asarray(Image.fromarray(sam).resize((w, h), Image.NEAREST))
        fg = np.asarray(Image.open(args.flashsplat_dir / "foreground_renders_opacity"
                                   / f"{index_by_name[photo_path.name]:05d}.png").convert("L"))
        assert fg.shape == (h, w), f"{stem}: opacity {fg.shape} vs photo {(h, w)}"
        mask = binary_dilation((sam > 0) | (fg / 255.0 > args.fg_opacity_threshold), iterations=args.dilate_px)
        photo.save(d / "images" / f"{stem}.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(d / "masks" / f"{stem}.png")
        stems.append(stem)
    assert args.reference in stems, f"reference {args.reference} not among the views"
    (d / "views.json").write_text(json.dumps({"stems": stems, "reference": args.reference, "dilate_px": args.dilate_px}, indent=1))

    ref = args.reference
    order = [ref] + [s for s in stems if s != ref]
    src, cond = d / "remove" / args.scene / "source_view", d / "remove" / args.scene / "cond_view"
    src.mkdir(parents=True, exist_ok=True)
    cond.mkdir(parents=True, exist_ok=True)
    for stem in order:
        link(Path("../../../images") / f"{stem}.png", src / f"{stem}.png")
    link(Path("../../../reference") / f"{ref}.png", cond / f"{ref}.png")
    rel = f"../remove/{args.scene}"
    pairs = [{"original_path": f"{rel}/source_view/{s}.png",
              "edited_path": f"{rel}/{'cond_view' if s == ref else 'source_view'}/{s}.png",
              "original_source_path": "", "success": True, "device_id": 0} for s in order]
    (d / "jsons" / f"demo_remove_{args.scene}.json").write_text(json.dumps({
        "editing_type": "remove", "instruction": "", "scene_name": args.scene,
        "num_images": len(pairs), "successful_edits": len(pairs), "image_pairs": pairs}, indent=2))
    print(f"{args.scene}: {len(stems)} views ({w}x{h}), reference {ref}, {-(-(len(pairs) - 1) // 9)} chunks -> {d}")
    if args.chunk_refs:
        write_chunk_refs(d, args.scene, stems)


def write_chunk_refs(d: Path, scene: str, stems: list[str]) -> None:
    jdir, cond = d / "jsons_perchunk", d / "remove" / scene / "cond_view"
    jdir.mkdir(exist_ok=True)
    refs = []
    for c, start in enumerate(range(0, len(stems), 10)):
        window = stems[start:start + 10]
        ref = window[len(window) // 2]
        refs.append(ref)
        link(Path("../../../reference") / f"{ref}.png", cond / f"{ref}.png")
        rel = f"../remove/{scene}"
        pairs = [{"original_path": f"{rel}/source_view/{s}.png",
                  "edited_path": f"{rel}/{'cond_view' if s == ref else 'source_view'}/{s}.png",
                  "original_source_path": "", "success": True, "device_id": 0}
                 for s in [ref] + [s for s in window if s != ref]]
        (jdir / f"demo_remove_{scene}-c{c:02d}.json").write_text(json.dumps({
            "editing_type": "remove", "instruction": "", "scene_name": scene,
            "num_images": len(pairs), "successful_edits": len(pairs), "image_pairs": pairs}, indent=2))
    (d / "chunk_refs.json").write_text(json.dumps(refs))
    print(f"{scene}: {len(refs)} chunks with their own reference -> {jdir}")


if __name__ == "__main__":
    main()
