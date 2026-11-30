#!/usr/bin/env python3
"""Cross-chunk consistency of an Omni-3DEdit appearance / global edit (layout: scene_global_prep.py).

Their test_step saves every view as a 576 x 1152 PNG [source crop | edited crop] named by the stem of
``original_path``. A duplicated view ``<stem>`` (chunk A) / ``<stem>-dup<X>`` (chunk X) was edited twice,
in two different 10-view samples that share only the anchor; the two edited crops should agree if the
edit is consistent across chunks.

    metrics.json
      duplicates.<stem>: psnr / ssim / lpips between the two edited versions (+ source-vs-source PSNR, inf
                         when both copies saw the same input), and each copy's PSNR vs its source
      views.<name>:      PSNR edited vs source (whole crop); object mode also outside / inside the mask
      anchor:            the anchor slot's output vs the Qwen cond view (same crop); the slot is written by
                         every chunk, so the file holds the last chunk's (C) version
      anchors.<stem>:    the same per anchor (one per chunk with --perchunk; ``anchor`` = the first one)
      summary:           means (+ psnr_vs_source_non_anchor_views: the edited anchors left out)
    contact_sheet.png    per anchor (source | Qwen cond | model output), then per duplicate:
                         source | chunk A | chunk B | 4 x |A - B|

Per-chunk layout (scene_global_prep.py --perchunk): views.json lists ``anchors`` and ``scene_names`` (one
per chunk JSON); every ``<scene_name>_iter_*`` directory under --results is read and the outputs are merged
by name (names never repeat across chunks there).

LPIPS (AlexNet, lpips package; torchvision AlexNet weights from $TORCH_HOME) when it loads offline,
SSIM (skimage) always. Run in the omni3dedit_official env.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

SIZE = 576


def crop576(img: np.ndarray) -> np.ndarray:
    """transform_img_and_K(mode='crop'): area resize to cover 576^2, centred crop. HxWxC float in [0, 1]."""
    import torch
    import torch.nn.functional as F
    h, w = img.shape[:2]
    rfs = SIZE / min(w, h)
    rh, rw = math.ceil(rfs * h), math.ceil(rfs * w)
    t = F.interpolate(torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[None].float(), (rh, rw),
                      mode="area")[0].numpy().transpose(1, 2, 0)
    ct = min(max(0, int(0.5 * rh) - SIZE // 2), rh - SIZE)
    cl = min(max(0, int(0.5 * rw) - SIZE // 2), rw - SIZE)
    return t[ct:ct + SIZE, cl:cl + SIZE]


def load_pair(path: Path) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
    assert a.shape[:2] == (SIZE, 2 * SIZE), f"{path}: {a.shape}"
    return a[:, :SIZE], a[:, SIZE:]


def psnr(a: np.ndarray, b: np.ndarray, m: np.ndarray | None = None) -> float:
    d = (a - b) ** 2
    mse = float(d.mean()) if m is None else (float(d[m].mean()) if m.any() else float("nan"))
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=1.0))


def make_lpips():
    try:
        import lpips
        import torch
        net = lpips.LPIPS(net="alex", verbose=False).eval()

        def f(a: np.ndarray, b: np.ndarray) -> float:
            ta, tb = (torch.from_numpy(x.transpose(2, 0, 1))[None] * 2 - 1 for x in (a, b))
            with torch.no_grad():
                return float(net(ta, tb).item())
        return f, None
    except Exception as e:                      # offline weights missing, etc.
        return None, f"{type(e).__name__}: {e}"


def r4(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else ("inf" if math.isinf(x) else round(x, 4))


def label(img: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray((img.clip(0, 1) * 255).round().astype(np.uint8)).resize((SIZE // 2,) * 2, Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 8 + 7 * len(text), 16), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return im


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="data/mip360/<scene>/edit_<mode> (scene_global_prep.py).")
    p.add_argument("--results", type=Path, required=True,
                   help="Their save dir results/color_change/<scene>_<mode>_iter_* (or its parent 'results').")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mask_margin_px", type=int, default=6,
                   help="Object mode: extra dilation (photo px) of the mask before 'outside' is measured.")
    args = p.parse_args()

    v = json.loads((args.data / "views.json").read_text())
    anchors = v.get("anchors") or [v["anchor"]]            # views.json from before --perchunk: one anchor
    scene_names = v.get("scene_names") or [v["scene_name"]]
    files: dict[str, Path] = {}                               # output name -> PNG, merged over the chunk dirs
    res_dirs = []
    if any(args.results.glob("*.png")):
        res_dirs = [args.results]
    else:
        for sn in scene_names:
            cands = sorted(args.results.glob(f"*/{sn}_iter_*")) + sorted(args.results.glob(f"{sn}_iter_*"))
            assert cands, f"no {sn}_iter_* under {args.results}"
            res_dirs.append(cands[-1])
    for rd in res_dirs:
        for f in sorted(rd.glob("*.png")):
            files[f.stem] = f
    scene_dir = args.data.parent                  # data/mip360/<scene>
    anchor, obj = anchors[0], v["mode"] == "object"
    lp, lp_err = make_lpips()

    def mask576(stem: str) -> np.ndarray:
        m = np.asarray(Image.open(scene_dir / "masks" / f"{stem}.png").convert("L")) > 127
        m = binary_dilation(m, iterations=args.mask_margin_px)
        return crop576(m[..., None].astype(np.float32))[..., 0] > 0

    out = {"results_dir": str(res_dirs[0]) if len(res_dirs) == 1 else [str(r) for r in res_dirs],
           "mode": v["mode"], "prompt": v["prompt"], "variant": v.get("variant", ""), "anchor": anchor,
           "anchor_stems": anchors, "lpips": "alex" if lp else f"unavailable ({lp_err}); SSIM only",
           "duplicates": {}, "views": {}}
    names = anchors + [n for c in v["chunks"] for n in c[1:]]
    nofile = args.results / "__missing__"
    for name in dict.fromkeys(names):
        f = files.get(name, nofile / f"{name}.png")
        if not f.exists():
            out["views"][name] = {"missing": str(f)}
            continue
        s, e = load_pair(f)
        rec = {"psnr_vs_source": r4(psnr(e, s))}
        if obj:
            m = mask576(name.split("-dup")[0])
            rec["psnr_vs_source_outside_mask"] = r4(psnr(e, s, ~m))
            rec["psnr_vs_source_inside_mask"] = r4(psnr(e, s, m))
            rec["mask_fraction_of_crop"] = r4(float(m.mean()))
        out["views"][name] = rec

    sheet_rows = []
    out["anchors"] = {}
    for ci, a in enumerate(anchors):
        ref_path = args.data / "reference" / f"{a}.png"
        if a not in files:
            continue
        s, e = load_pair(files[a])
        slot = "chunk C" if len(anchors) == 1 else f"chunk {'ABC'[ci]}"
        row = [label(s, f"{a} source"), label(e, f"model anchor slot ({slot})")]
        if ref_path.exists():
            q = crop576(np.asarray(Image.open(ref_path).convert("RGB"), np.float32) / 255.0)
            out["anchors"][a] = {"psnr_output_vs_cond": r4(psnr(e, q)), "ssim_output_vs_cond": r4(ssim(e, q)),
                                 "psnr_cond_vs_source": r4(psnr(q, s))}
            row.insert(1, label(q, "Qwen cond view"))
        sheet_rows.append(row)
    if anchor in out["anchors"]:
        out["anchor"] = out["anchors"][anchor]

    for stem, dup in v["duplicates"].items():
        fa, fb = (files.get(n, nofile / f"{n}.png") for n in dup["names"])
        if not (fa.exists() and fb.exists()):
            out["duplicates"][stem] = {"missing": [str(x) for x in (fa, fb) if not x.exists()]}
            continue
        sa, ea = load_pair(fa)
        sb, eb = load_pair(fb)
        rec = {"chunks": dup["chunks"], "psnr_AB": r4(psnr(ea, eb)), "ssim_AB": r4(ssim(ea, eb)),
               "lpips_AB": r4(lp(ea, eb)) if lp else None, "psnr_source_A_vs_B": r4(psnr(sa, sb)),
               "psnr_A_vs_source": r4(psnr(ea, sa)), "psnr_B_vs_source": r4(psnr(eb, sb))}
        if obj:
            m = mask576(stem)
            rec["psnr_AB_inside_mask"] = r4(psnr(ea, eb, m))
            rec["psnr_AB_outside_mask"] = r4(psnr(ea, eb, ~m))
        out["duplicates"][stem] = rec
        a_, b_ = dup["chunks"]
        sheet_rows.append([label(sa, f"{stem} source"), label(ea, f"chunk {a_}"), label(eb, f"chunk {b_}"),
                           label(np.abs(ea - eb) * 4, f"4x|{a_}-{b_}|  PSNR {rec['psnr_AB']}")])  # r4: float or "inf"

    def mean(key: str, d: dict) -> float | None:
        xs = [r[key] for r in d.values() if isinstance(r.get(key), (int, float)) and not math.isinf(r[key])]
        return r4(float(np.mean(xs))) if xs else None
    out["summary"] = {k: mean(k, out["duplicates"]) for k in ("psnr_AB", "ssim_AB", "lpips_AB")}
    out["summary"]["psnr_vs_source_all_views"] = mean("psnr_vs_source", out["views"])
    non_anchor = {k: r for k, r in out["views"].items() if k not in anchors}
    out["summary"]["psnr_vs_source_non_anchor_views"] = mean("psnr_vs_source", non_anchor)
    if obj:
        out["summary"]["psnr_vs_source_outside_mask_all_views"] = mean("psnr_vs_source_outside_mask", out["views"])
        out["summary"]["psnr_vs_source_outside_mask_non_anchor_views"] = mean("psnr_vs_source_outside_mask",
                                                                                non_anchor)
        out["summary"]["psnr_AB_inside_mask"] = mean("psnr_AB_inside_mask", out["duplicates"])
    out["summary"]["n_duplicates_measured"] = sum("psnr_AB" in r for r in out["duplicates"].values())
    out["summary"]["n_views_missing"] = sum("missing" in r for r in out["views"].values())

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(out, indent=1))
    if sheet_rows:
        cols, t = max(len(r) for r in sheet_rows), SIZE // 2
        sheet = Image.new("RGB", (cols * t, len(sheet_rows) * t), (255, 255, 255))
        for i, row in enumerate(sheet_rows):
            for j, im in enumerate(row):
                sheet.paste(im, (j * t, i * t))
        sheet.save(args.out / "contact_sheet.png")
    print(json.dumps(out["summary"], indent=1))
    print(f"-> {args.out / 'metrics.json'}, {args.out / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
