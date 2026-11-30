"""Before / after BEA-GS, side by side (CPU only; login node is fine).

    python gaussian_wrapping/beags_compare_figure.py output/<method>/<name> [--its 30000 33000] [--label 1] [--cell 320]

Reads <dir>/renders_labels_<it>/{gt,full,label_<k>,without_<k>}/<view>.png (beags_render_labels.py --remove k) for
each iteration and writes <dir>/compare_labels_<it0>_<it1>.jpg:
    one row per view: photo | it0 full | it0 object k | it0 without k | it1 full | it1 object k | it1 without k
Only views rendered at every iteration are used (same view rule, so normally all of them).
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _cell(path, width):
    img = Image.open(path).convert("RGB")
    return img.resize((width, max(1, round(img.height * width / img.width))), Image.LANCZOS)


def build(run_dir, its, label, cell):
    dirs = [os.path.join(run_dir, f"renders_labels_{it}") for it in its]
    kinds = ["full", f"label_{label}", f"without_{label}"]
    for d in dirs:
        for k in kinds:
            if not os.path.isdir(os.path.join(d, k)):
                raise FileNotFoundError(f"{os.path.join(d, k)} (beags_render_labels.py --remove {label})")
    views = sorted(set.intersection(*[set(os.listdir(os.path.join(d, "full"))) for d in dirs]))
    if not views:
        raise FileNotFoundError(f"no view rendered at every iteration in {dirs}")
    gt_dir = next((os.path.join(d, "gt") for d in dirs if os.path.isdir(os.path.join(d, "gt"))), None)

    stage = ["GW"] + ["BEA-GS"] * (len(its) - 1)          # first iteration = end of GW, later ones = finetuned
    headers = ["photo"] + [f"{st} {it}: {name}" for st, it in zip(stage, its)
                           for name in ("full", f"object {label}", f"without {label}")]
    rows = []
    for v in views:
        row = [_cell(os.path.join(gt_dir, v), cell) if gt_dir and os.path.exists(os.path.join(gt_dir, v))
               else Image.new("RGB", (cell, cell), "white")]
        row += [_cell(os.path.join(d, k, v), cell) for d in dirs for k in kinds]
        rows.append(row)

    font = _font(max(12, cell // 18))
    head_h, gap = 2 * font.size, 4
    height = head_h + sum(max(c.height for c in r) + gap for r in rows)
    width = len(headers) * (cell + gap)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    for j, h in enumerate(headers):
        draw.text((j * (cell + gap) + 4, font.size // 2), h, fill="black", font=font)
    y = head_h
    for r in rows:
        for j, c in enumerate(r):
            sheet.paste(c, (j * (cell + gap), y))
        y += max(c.height for c in r) + gap
    out = os.path.join(run_dir, f"compare_labels_{its[0]}_{its[-1]}.jpg")
    sheet.save(out, quality=90)
    return out, len(views)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", help="output/<method>/<name>")
    p.add_argument("--its", type=int, nargs="+", default=[30000, 33000])
    p.add_argument("--label", type=int, default=1, help="object label (the removed one)")
    p.add_argument("--cell", type=int, default=320, help="cell width in px")
    a = p.parse_args()
    out, n = build(a.run_dir, a.its, a.label, a.cell)
    print(f"[compare] {n} views -> {out}")


if __name__ == "__main__":
    main()
