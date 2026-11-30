#!/usr/bin/env python3
"""Scene-level Omni-3DEdit test layout: does an appearance / global edit stay consistent across chunks?

CPU only (PIL + numpy), reads ``data/mip360/<scene>`` from prepare_scene.py and writes

    data/mip360/<scene>/edit_<mode>/
        views.json                                   anchor, prompt, chunks, duplicate map (for chunk_consistency.py)
        jsons/demo_color_<scene>-<mode>.json         their JSON (one file; the appearance config keeps "demo_color_*")
        color/<scene>_<mode>/source_view/<name>.png  -> ../../../../images/<stem>.png
        color/<scene>_<mode>/cond_view/<anchor>.png  -> ../../../reference/<anchor>.png   (dangling until STEPS=ref)
        reference/                                   reference_edit.py output (Qwen-Image-Edit-2511)

Their test loader (seva/seva_test_dataset_edit.py) keeps image_pairs[0] as the fixed edited anchor in every
sample and walks image_pairs[1:] in chunks of 9 (the last chunk padded cyclically). With 27 entries after
the anchor there are exactly 3 chunks and no padding. ``27 - n_dup`` distinct views are taken around the
anchor in trajectory (= name) order with ``--stride``; ``n_dup`` of them are listed a second time, in another
chunk, under the name ``<stem>-dup<chunk letter>`` (a symlink to the same photo). Outputs are saved by
the basename of ``original_path`` (test_step in seva/model_engine_edit_mmdit.py), and test_step cuts
names at the first ``__``, so ``<stem>__dupB`` would overwrite ``<stem>``; ``-`` does not.

    --dup_mode overlap (default): chunk B starts with the last n_dup views of chunk A (sliding window).
    --dup_mode far: the first n_dup views of chunk A are appended to chunk C (far in the trajectory).

editing_type is "color_change": VGGT then runs on the source photos (for "add" it runs on edited_path),
and edited_path of every non-anchor view points at its source photo (only input frames are encoded).

``--perchunk`` (the authors' 360-USID protocol, GitHub issue #2: "select one closed GT view as reference
view" for each set of 10 source views): same 27 entries / chunks / duplicates as above, but each chunk gets
its OWN anchor and its own JSON, written to ``edit_<mode>_perchunk/``:

    jsons/demo_color_<scene>-<mode>-pc<X>.json   [anchor_X, the 9 views of chunk X]  -> one sample each
    scene_name <scene>_<mode>_pc<X>              -> results/color_change/<scene>_<mode>_pc<X>_iter_*/

anchor_X is the trajectory frame closest to the mean trajectory index of chunk X's 9 views that is not one of
the 24 measured views (they are every --stride-th frame, so it is the frame next to the chunk's middle view;
ties go to the earlier frame). Keeping it outside the 24 views keeps every sample at anchor + the same 9
views as the single-anchor run, so only the anchor differs and the duplicates are measured the same way.
Distinct scene names give every chunk its own result directory; the stems never repeat across chunks
anyway (anchors differ, duplicates carry ``-dup<X>``). reference_edit.py edits the 3 anchors in one process.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
PROMPTS = {
    "global": "Turn this photo into a snowy winter scene, keep the same layout and objects",
    "object": "Make the LEGO bulldozer chrome silver metal",
}
CHUNK = 9          # their loader: anchor + 9 views per sample
N_CHUNKS = 3


def omni_box(w: int, h: int, size: int = 576) -> tuple[float, float, float, float]:
    """transform_img_and_K(mode='crop') centred crop in photo pixels (same as compose.py)."""
    rfs = size / min(w, h)
    rh, rw = math.ceil(rfs * h), math.ceil(rfs * w)
    ct = min(max(0, int(0.5 * rh) - size // 2), rh - size)
    cl = min(max(0, int(0.5 * rw) - size // 2), rw - size)
    return cl / rfs, ct / rfs, (cl + size) / rfs, (ct + size) / rfs


def link(target: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(target, dst)


def loader_chunks(names: list[str]) -> list[list[str]]:
    """Exactly what SEVAEDITDATASET.__init__ does with image_pairs (anchor first)."""
    first, rest = names[0], names[1:]
    out = []
    for i in range((len(rest) + 8) // 9):
        s = [first] + rest[i * 9:min((i + 1) * 9, len(rest))]
        while len(s) < 10:
            s.append(rest[(len(s) - 1) % len(rest)])
        out.append(s)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default="kitchen")
    p.add_argument("--mode", choices=sorted(PROMPTS), default="global")
    p.add_argument("--prompt", help="Qwen instruction; default per mode.")
    p.add_argument("--anchor", help="Anchor stem; default the removal reference in views.json.")
    p.add_argument("--stride", type=int, default=2, help="Trajectory stride between the distinct views.")
    p.add_argument("--n_dup", type=int, default=3)
    p.add_argument("--dup_mode", choices=("overlap", "far"), default="overlap")
    p.add_argument("--perchunk", action="store_true",
                   help="One anchor + one JSON per chunk (anchor next to the chunk centre) in edit_<mode>_perchunk/.")
    args = p.parse_args()
    assert 0 < args.n_dup < CHUNK

    src = REPO / "data" / "mip360" / args.scene
    views = json.loads((src / "views.json").read_text())
    stems, anchor = views["stems"], args.anchor or views["reference"]
    prompt = args.prompt or PROMPTS[args.mode]
    n_unique = N_CHUNKS * CHUNK - args.n_dup

    # distinct views: n_unique around the anchor, every --stride frames, trajectory order, anchor excluded
    a = stems.index(anchor)
    half = n_unique // 2
    lo = a - half * args.stride
    lo = max(0, min(lo, len(stems) - 1 - (n_unique * args.stride)))
    idx = [i for i in range(lo, len(stems), args.stride) if i != a][:n_unique]
    assert len(idx) == n_unique, f"only {len(idx)} views with stride {args.stride}"
    u = [stems[i] for i in idx]

    n = args.n_dup
    if args.dup_mode == "overlap":
        chunks = [u[:CHUNK], u[CHUNK - n:CHUNK] + u[CHUNK:2 * CHUNK - n], u[2 * CHUNK - n:]]
        dup_of = {s: (0, 1) for s in u[CHUNK - n:CHUNK]}
    else:
        chunks = [u[:CHUNK], u[CHUNK:2 * CHUNK], u[2 * CHUNK:] + u[:n]]
        dup_of = {s: (0, 2) for s in u[:n]}
    letters = "ABC"
    entries, seen = [], set()               # (name, stem) after the anchor, chunk by chunk
    for c, chunk in enumerate(chunks):
        assert len(chunk) == CHUNK
        for s in chunk:
            name = s if s not in seen else f"{s}-dup{letters[c]}"
            seen.add(s)
            entries.append((name, s))
    names = [anchor] + [e[0] for e in entries]
    sim = loader_chunks(names)
    assert len(sim) == N_CHUNKS and all(len(set(c)) == 10 for c in sim), "loader would pad or repeat"
    assert len(set(names)) == len(names), "output names collide"

    if args.perchunk:
        # chunk X: [anchor_X] + its 9 entries (as in the single-anchor run); one JSON, one scene name each
        measured = set(u)
        anchors = []
        for c in range(N_CHUNKS):
            centre = float(np.mean([stems.index(s) for s in chunks[c]]))
            cand = [i for i in range(len(stems)) if stems[i] not in measured and stems[i] not in anchors]
            anchors.append(stems[min(cand, key=lambda i: (abs(i - centre), i))])
        groups = [(f"{args.scene}_{args.mode}_pc{letters[c]}", anchors[c], sim[c][1:], f"-pc{letters[c]}")
                  for c in range(N_CHUNKS)]
        sim = [[anchors[c]] + sim[c][1:] for c in range(N_CHUNKS)]
        assert loader_chunks(sim[0]) == [sim[0]], "a 10-entry JSON must give exactly one sample"
        assert len({n for c in sim for n in c}) == sum(len(c) for c in sim), "output names collide across chunks"
        d, color_name = src / f"edit_{args.mode}_perchunk", f"{args.scene}_{args.mode}_perchunk"
    else:
        anchors = [anchor]
        groups = [(f"{args.scene}_{args.mode}", anchor, names[1:], "")]
        d, color_name = src / f"edit_{args.mode}", f"{args.scene}_{args.mode}"
    scene_names = [g[0] for g in groups]
    scene_name = scene_names[0] if len(groups) == 1 else None

    sv, cv = d / "color" / color_name / "source_view", d / "color" / color_name / "cond_view"
    for sub in (sv, cv, d / "jsons", d / "reference"):
        sub.mkdir(parents=True, exist_ok=True)
    for old in list(sv.iterdir()) + list(cv.iterdir()):
        old.unlink()
    for name, s in [(a, a) for a in anchors] + entries:
        link(Path("../../../../images") / f"{s}.png", sv / f"{name}.png")
    for a in anchors:
        link(Path("../../../reference") / f"{a}.png", cv / f"{a}.png")
    rel = f"../color/{color_name}"
    for old in (d / "jsons").glob("*.json"):
        old.unlink()
    jpaths = []
    for sn, a, rest, suffix in groups:
        pairs = [{"original_path": f"{rel}/source_view/{nm}.png",
                  "edited_path": f"{rel}/{'cond_view' if nm == a else 'source_view'}/{nm}.png",
                  "original_source_path": "", "success": True, "device_id": 0} for nm in [a] + list(rest)]
        jpath = d / "jsons" / f"demo_color_{args.scene}-{args.mode}{suffix}.json"
        jpath.write_text(json.dumps({
            "editing_type": "color_change", "instruction": prompt, "scene_name": sn,
            "num_images": len(pairs), "successful_edits": len(pairs), "image_pairs": pairs}, indent=2))
        jpaths.append(jpath)

    w, h = Image.open(src / "images" / f"{anchor}.png").size
    x0, y0, x1, y1 = (int(round(v)) for v in omni_box(w, h))
    mask_in_crop = {}
    if args.mode == "object":
        for s in anchors + u:
            m = np.asarray(Image.open(src / "masks" / f"{s}.png").convert("L")) > 127
            mask_in_crop[s] = round(float(m[y0:y1, x0:x1].sum() / max(m.sum(), 1)), 4)
    dups = {s: {"chunks": [letters[ca], letters[cb]], "names": [s, f"{s}-dup{letters[cb]}"]}
            for s, (ca, cb) in dup_of.items()}
    # anchor / scene_name / json: the single-anchor fields (null with --perchunk); anchors / scene_names /
    # jsons: one per JSON (chunk_consistency.py and scene_global.sbatch read these, falling back to the former)
    (d / "views.json").write_text(json.dumps({
        "scene": args.scene, "mode": args.mode, "prompt": prompt, "variant": "perchunk" if args.perchunk else "",
        "anchor": anchor if not args.perchunk else None, "anchors": anchors, "stride": args.stride,
        "dup_mode": args.dup_mode, "scene_name": scene_name, "scene_names": scene_names,
        "editing_type": "color_change", "json": str(jpaths[0].relative_to(d)) if len(jpaths) == 1 else None,
        "jsons": [str(j.relative_to(d)) for j in jpaths], "photo_size": [w, h], "crop_box_xyxy": [x0, y0, x1, y1],
        "unique": u, "chunks": [[anchors[min(c, len(anchors) - 1)]] + ch[1:] for c, ch in enumerate(sim)],
        "chunk_stems": chunks, "duplicates": dups, "mask_fraction_in_crop": mask_in_crop}, indent=1))

    print(f"{color_name}: anchor(s) {' '.join(anchors)}, {len(u)} distinct views (stride {args.stride}, "
          f"{stems[idx[0]]}..{stems[idx[-1]]}), {len(dups)} duplicated ({args.dup_mode}) -> {d}")
    for c, chunk in enumerate(sim):
        print(f"  chunk {letters[c]}: {' '.join(chunk)}")
    print(f"  duplicates: {json.dumps(dups)}")
    if mask_in_crop:
        print(f"  mask fraction inside the 576^2 crop: min {min(mask_in_crop.values()):.3f}; "
              f"anchors {', '.join(f'{a} {mask_in_crop[a]:.3f}' for a in anchors)}")
    print(f"  prompt: {prompt!r}")
    for j, sn in zip(jpaths, scene_names):
        print(f"  json: {j}  (scene_name {sn})")


if __name__ == "__main__":
    main()
