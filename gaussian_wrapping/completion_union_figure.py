"""Union completion figure + real-view check for one or more scenes (CPU, PIL + numpy).

    python gaussian_wrapping/completion_union_figure.py --scenes mip360_bonsai:1 usid_cone:1 ... [--root output]

Per scene <s>, label <k>:
  output/completion/complete_union/<s>/k<k>/union_figure.jpg
      object k alone on the completion orbit (completion_gs.py model/orbit/{before,after}_el<E>_az<A>.png, 8 azimuths at
      20 deg above and 30 deg below the object): rows "ours (BEA-GS 33k, GW hidden-side guess included)" and
      "Union (ours observed + TRELLIS where never observed)", one titled column per azimuth, cropped to the object
  output/completion/complete_union/<s>/k<k>/union_realviews.json
      the full scene from the 8 beags_render_labels.py cameras: Union (renders_labels/full) vs ours
      (gw_beags_final/<s>/renders_labels_33000/full), PSNR per view and mean. Our observed Gaussians are bit-exact
      (completion_gs.py asserts it), so a drop here means the added Gaussians cover something a camera sees.
Prints one summary row per scene.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw

AZ = [0, 45, 90, 135, 180, 225, 270, 315]
ELS = ["+20", "-30"]


def load(p):
    return np.asarray(Image.open(p).convert("RGB"))


def bbox_nonwhite(imgs, thr=245, pad=12):
    m = np.zeros(imgs[0].shape[:2], bool)
    for im in imgs:
        m |= (im < thr).any(-1)
    ys, xs = np.where(m)
    if len(ys) == 0:
        return 0, 0, imgs[0].shape[1], imgs[0].shape[0]
    H, W = m.shape
    return max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, W), min(ys.max() + pad, H)


def figure(orbit, out, tile=220, label_w=230, head=22):
    rows = []  # (row title, [images])
    for el in ELS:
        rows.append((f"ours, {el} deg", [load(f"{orbit}/before_el{el}_az{a:03d}.png") for a in AZ]))
        rows.append((f"Union, {el} deg", [load(f"{orbit}/after_el{el}_az{a:03d}.png") for a in AZ]))
    x0, y0, x1, y1 = bbox_nonwhite([im for _, ims in rows for im in ims])
    w, h = x1 - x0, y1 - y0
    th = int(round(tile * h / max(w, 1)))
    sheet = Image.new("RGB", (label_w + tile * len(AZ), head + th * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for j, a in enumerate(AZ):
        d.text((label_w + j * tile + 4, 4), f"azimuth {a}", fill="black")
    for i, (name, ims) in enumerate(rows):
        y = head + i * th
        d.text((4, y + th // 2 - 6), name, fill="black")
        for j, im in enumerate(ims):
            sheet.paste(Image.fromarray(im[y0:y1, x0:x1]).resize((tile, th), Image.LANCZOS), (label_w + j * tile, y))
        if i % 2 == 1 and i < len(rows) - 1:
            d.line([(0, y + th), (sheet.width, y + th)], fill=(180, 180, 180), width=2)
    sheet.save(out, quality=90)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenes", nargs="+", required=True, help="scene:k ...")
    p.add_argument("--root", default="output")
    a = p.parse_args()
    print(f"{'scene':22s} k  closure_removed  added  voxels_known  voxels_added  realview_PSNR_mean  min")
    for sk in a.scenes:
        s, k = sk.split(":")
        u = os.path.join(a.root, "completion", "complete_union", s, f"k{k}")
        figure(os.path.join(u, "model", "orbit"), os.path.join(u, "union_figure.jpg"))
        ours_dir = os.path.join(a.root, "recon", "gw_beags_final", s, "renders_labels_33000", "full")
        views = sorted(f for f in os.listdir(os.path.join(u, "renders_labels", "full")) if f.endswith(".png"))
        per = {}
        for v in views:
            if os.path.exists(os.path.join(ours_dir, v)):
                per[v[:-4]] = psnr(load(os.path.join(u, "renders_labels", "full", v)), load(os.path.join(ours_dir, v)))
        finite = [x for x in per.values() if np.isfinite(x)]
        mean = float(np.mean(finite)) if finite else float("inf")
        comp = json.load(open(os.path.join(u, "model", "completion.json")))
        info = json.load(open(os.path.join(u, "select", "union_info.json")))
        res = {"per_view_psnr": per, "mean_psnr_finite": mean, "n_identical": len(per) - len(finite),
               "closure_removed": comp["closure_removed"], "added": comp["added"],
               "voxels_known": info["voxels_known"], "voxels_added": info["voxels_added"]}
        with open(os.path.join(u, "union_realviews.json"), "w") as f:
            json.dump(res, f, indent=1)
        mn = min(per.values()) if per else float("nan")
        print(f"{s:22s} {k}  {comp['closure_removed']:15d}  {comp['added']:5d}  {info['voxels_known']:12d}  "
              f"{info['voxels_added']:12d}  {mean:17.1f}  {mn:5.1f}")


if __name__ == "__main__":
    main()
