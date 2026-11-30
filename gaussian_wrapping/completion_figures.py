"""Object completion, generators alone: one pair of figures per input type (numpy + PIL only, any env, CPU).

    python gaussian_wrapping/completion_figures.py --prep <prep dir> --gs_gen <trellis gen dir> \
        --mesh_gen <pixal3d gen dir> --compare <completion_compare.py out dir> [--lsrm_gen <lsrm gen dir>] [--out <dir>]

For every input type (completion/cond_views.py: gw, photo_sil, photo_vis) writes to <out> (default <compare>/by_input):
    <cond>_1_input.jpg    how the input is built, one row per input view:
                          photo | k visible | k hidden by other objects | k silhouette (GW render) | the input |
                          what TRELLIS received (518 crop) | what Pixal3D received (re-aimed view) |
                          what LSRM received (with --lsrm_gen)
    <cond>_2_results.jpg  one row per method on the 8 orbit views of completion_compare.py:
                          GW object (reference) | TRELLIS views only (registered) | TRELLIS + 3D (gw only) |
                          TRELLIS + 3D (VoxHammer) (when completion_compare.py --vh_gen rendered it; in the figure of
                          its own input type, <compare>/vh_source.json, default gw) | Pixal3D | LSRM (when rendered)
    summary.json          per input and method: silhouette IoU and PSNR against the GW object render, mean over
                          the 8 orbit views. The GW object is our reconstruction, not ground truth: on a well-observed
                          object (kitchen) this measures agreement, on a partly hidden one its unseen side is a guess too.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from completion.cond_views import CONDS, load_cond_rgba, suffix  # noqa: E402

BG = 0.55  # completion_compare.py background
CELL = 256
ORBIT = ["el+20_az000", "el+20_az090", "el+20_az180", "el+20_az270",
         "el-30_az000", "el-30_az090", "el-30_az180", "el-30_az270"]
NAMES = {"gw": "GW comp.", "photo_sil": "photo x render mask", "photo_vis": "photo x visible mask",
         "gw_render": "GW render"}
RECIPE = {
    "gw": "photo where k is visible + our GW render of k alone where another object hides it; alpha = k's rendered silhouette",
    "photo_sil": "photo cut by k's rendered silhouette; where another object hides k, that object's pixels stay in",
    "photo_vis": "photo cut by k's visible pixels only; hidden parts of k are transparent (like a 2D SAM mask)",
    "gw_render": "our GW render of k alone everywhere (no photo pixel); alpha = k's rendered silhouette",
}


def font(size, bold=False):
    for p in (f"/usr/share/fonts/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
              f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def u8(x):
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def square_crop(img, box, size=CELL, fill=BG):
    """Crop (y0, y1, x0, x1) padded to a square with `fill`, resized to size x size; img float (H, W, C)."""
    y0, y1, x0, x1 = box
    h, w = y1 - y0, x1 - x0
    s = max(h, w)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    Y0, X0 = int(round(cy - s / 2)), int(round(cx - s / 2))
    out = np.full((s, s, img.shape[2]), fill, np.float64)
    H, W = img.shape[:2]
    ys, xs = max(0, Y0), max(0, X0)
    ye, xe = min(H, Y0 + s), min(W, X0 + s)
    out[ys - Y0:ye - Y0, xs - X0:xe - X0] = img[ys:ye, xs:xe]
    return np.asarray(Image.fromarray(u8(out[..., :3])).resize((size, size), Image.LANCZOS))


def bbox(mask, margin=0.15):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0, mask.shape[0], 0, mask.shape[1]
    m = int(margin * max(np.ptp(ys), np.ptp(xs))) + 4
    return ys.min() - m, ys.max() + m + 1, xs.min() - m, xs.max() + m + 1


def overlay(rgb, mask, colour, a=0.55):
    out = rgb * 0.45
    out[mask] = (1 - a) * rgb[mask] + a * np.array(colour)
    return out


def fit_cell(im_u8, size=CELL, fill=BG):
    """Letterbox any image (RGBA composited over BG) into size x size."""
    im = im_u8.astype(np.float64) / 255
    if im.shape[2] == 4:
        im = im[..., :3] * im[..., 3:] + fill * (1 - im[..., 3:])
    f = min(size / im.shape[1], size / im.shape[0])
    w, h = max(1, int(im.shape[1] * f)), max(1, int(im.shape[0] * f))
    small = np.asarray(Image.fromarray(u8(im)).resize((w, h), Image.LANCZOS))
    cell = np.full((size, size, 3), int(fill * 255), np.uint8)
    cell[(size - h) // 2:(size - h) // 2 + h, (size - w) // 2:(size - w) // 2 + w] = small
    return cell


def compose(title, subtitle, col_titles, rows, row_labels=None, label_w=230):
    """rows: list of lists of (CELL, CELL, 3) uint8; titles over every column, optional labels left of every row."""
    n_cols = max(len(r) for r in rows)
    lw = label_w if row_labels else 0
    head, col_h = 74, 44
    W, H = lw + n_cols * CELL, head + col_h + len(rows) * CELL
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((10, 8), title, fill=(20, 20, 20), font=font(26, True))
    d.text((10, 44), subtitle, fill=(90, 90, 90), font=font(16))
    f = font(15, True)
    for j, t in enumerate(col_titles):
        lines = wrap(d, t, f, CELL - 8)
        for k, line in enumerate(lines[:2]):
            tw = d.textlength(line, font=f)
            d.text((lw + j * CELL + (CELL - tw) / 2, head + 2 + 19 * k), line, fill=(170, 20, 20), font=f)
    for i, row in enumerate(rows):
        y = head + col_h + i * CELL
        for j, cell in enumerate(row):
            canvas.paste(Image.fromarray(cell), (lw + j * CELL, y))
        if row_labels:
            fl = font(15, True)
            yy = y + 10
            for k, block in enumerate(row_labels[i]):
                for line in wrap(d, block, fl if k == 0 else font(14), lw - 16):
                    d.text((8, yy), line, fill=(20, 20, 20) if k == 0 else (80, 80, 80), font=fl if k == 0 else font(14))
                    yy += 19
                yy += 6
    return canvas


def wrap(d, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def input_figure(prep, gs_gen, mesh_gen, cond, n_views, lsrm_gen=""):
    d = os.path.join(prep, "views")
    rows, labels = [], []
    for i in range(n_views):
        name = f"{i:02d}"
        rgba = load_cond_rgba(prep, name, "gw").astype(np.float64) / 255
        photo = np.asarray(Image.open(os.path.join(d, f"photo_{name}.png")).convert("RGB"), np.float64) / 255
        vis = np.asarray(Image.open(os.path.join(d, f"vis_{name}.png")).convert("L")) > 127
        occ = np.asarray(Image.open(os.path.join(d, f"occ_{name}.png")).convert("L")) > 127
        sil = rgba[..., 3] > 0.5
        box = bbox(sil | vis)
        inp = load_cond_rgba(prep, name, cond).astype(np.float64) / 255
        inp_rgb = inp[..., :3] * inp[..., 3:] + BG * (1 - inp[..., 3:])
        row = [square_crop(photo, box),
               square_crop(overlay(photo, vis, (0.1, 0.85, 0.2)), box),
               square_crop(overlay(photo, occ, (0.95, 0.1, 0.1)), box),
               square_crop(np.repeat(sil[..., None].astype(np.float64), 3, -1), box, fill=0.0),
               square_crop(inp_rgb, box)]
        tp = os.path.join(gs_gen, f"cond{suffix(cond)}_{name}.png")
        row.append(fit_cell(np.asarray(Image.open(tp).convert("RGBA"))) if os.path.exists(tp)
                   else np.full((CELL, CELL, 3), 255, np.uint8))
        pd = mesh_gen + suffix(cond)
        pp = os.path.join(pd, "views", f"view{name}.png")
        row.append(fit_cell(np.asarray(Image.open(pp).convert("RGBA"))) if os.path.exists(pp)
                   else np.full((CELL, CELL, 3), 255, np.uint8))
        if lsrm_gen:  # lsrm_complete.py prepare: rgb (white outside the object) + mask per view
            ld = os.path.join(lsrm_gen + suffix(cond), "lsrm_data", "obj", "images", "rgb")
            lr, lm = os.path.join(ld, f"rgb{i:07d}.png"), os.path.join(ld, f"mask{i:07d}.png")
            if os.path.exists(lr) and os.path.exists(lm):
                rgba = np.concatenate([np.asarray(Image.open(lr).convert("RGB")),
                                       np.asarray(Image.open(lm).convert("L"))[..., None]], -1)
                row.append(fit_cell(rgba))
            else:
                row.append(np.full((CELL, CELL, 3), 255, np.uint8))
        rows.append(row)
        labels.append([f"view {name}", f"k visible {vis.sum() / max(sil.sum(), 1):.0%} of silhouette",
                       f"hidden by others {occ.sum() / max(sil.sum(), 1):.0%}"])
    cols = ["photo", "k visible (green)", "k hidden by another object (red)", "k silhouette (GW render)",
            f"INPUT: {NAMES[cond]}", "what TRELLIS received (518 px crop)", "what Pixal3D received (re-aimed)"]
    if lsrm_gen:
        cols.append("what LSRM received (re-aimed)")
    return compose(f"Input '{NAMES[cond]}': how it is built", RECIPE[cond], cols, rows, labels)


def center_square(img):
    """Central square crop. The orbit renders are not square (e.g. 16:9) and orbit_cameras sizes the object to the
    shorter side, so this keeps the whole object; resizing the full frame to a square would squeeze it."""
    h, w = img.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]


def fg_mask(img):
    return np.abs(img - BG).max(-1) > 6 / 255


def load_view(compare, folder, view):
    p = os.path.join(compare, folder, f"{view}.png")
    return np.asarray(Image.open(p).convert("RGB"), np.float64) / 255 if os.path.exists(p) else None


def vh_cond(compare):
    """input type of the VoxHammer column (completion_compare.py vh_source.json; gw when absent)."""
    p = os.path.join(compare, "vh_source.json")
    if not os.path.exists(p):
        return "gw"
    with open(p) as f:
        return json.load(f).get("cond", "gw")


def results_figure(compare, cond):
    n = NAMES[cond]
    key = lambda s: s.replace(" ", "_").replace("+", "p").replace(".", "")   # completion_compare.py folder names
    methods = [("GW object (reference)", "our reconstruction of k", key("GW object")),
               ("TRELLIS, views only", "pose-free; placed by a scale / yaw / shift fit", key(f"TRELLIS {n} (reg.)")),
               ("TRELLIS + 3D", "our observed voxels pinned during sampling", key(f"TRELLIS {n} +3D")),
               *([("TRELLIS + 3D (VoxHammer)", "our object encoded and re-sampled; only seen voxels keep their "
                   "latents (all decoded Gaussians shown)", key("TRELLIS + 3D (VoxHammer)"))]
                 if cond == vh_cond(compare) else []),
               ("Pixal3D", "posed views; lands in our frame directly", key(f"Pixal3D {n}")),
               ("LSRM", "posed views, feed-forward reconstruction, no generative prior", key(f"LSRM {n}"))]
    ref = {v: load_view(compare, methods[0][2], v) for v in ORBIT}
    rows, labels, stats = [], [], {}
    for title, what, folder in methods:
        imgs = [load_view(compare, folder, v) for v in ORBIT]
        if all(im is None for im in imgs):
            continue
        ious, psnrs = [], []
        for v, im in zip(ORBIT, imgs):
            if im is None or ref[v] is None:
                continue
            a, b = fg_mask(im), fg_mask(ref[v])
            ious.append((a & b).sum() / max((a | b).sum(), 1))
            u = a | b
            psnrs.append(-10 * np.log10(max(((im[u] - ref[v][u]) ** 2).mean(), 1e-10)) if u.any() else np.nan)
        rows.append([u8(im) if im is not None else np.full((CELL, CELL, 3), 255, np.uint8) for im in imgs])
        rows[-1] = [np.asarray(Image.fromarray(center_square(c)).resize((CELL, CELL), Image.LANCZOS)) for c in rows[-1]]
        lab = [title, what]
        if folder != methods[0][2]:
            stats[title] = {"silhouette_iou": float(np.nanmean(ious)), "psnr_db": float(np.nanmean(psnrs))}
            lab.append(f"vs GW object: IoU {stats[title]['silhouette_iou']:.2f}, PSNR {stats[title]['psnr_db']:.1f} dB")
        labels.append(lab)
    cols = [v.replace("el", "elev ").replace("_az", ", azim ") + " deg" for v in ORBIT]
    fig = compose(f"Input '{n}': each method, same 8 orbit views",
                  "IoU / PSNR = agreement with our reconstruction over the 8 views (not ground truth on unseen parts)",
                  cols, rows, labels)
    return fig, stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prep", required=True)
    p.add_argument("--gs_gen", required=True)
    p.add_argument("--mesh_gen", required=True)
    p.add_argument("--compare", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--n_views", type=int, default=8)
    p.add_argument("--conds", nargs="+", default=["gw", "photo_sil", "photo_vis"], choices=CONDS,
                   help="input types to draw (one per call keeps each process under the login-node CPU limit); "
                        "gw_render only on request: it needs completion_extra_views.py's render_<i>.png")
    p.add_argument("--lsrm_gen", default="", help="lsrm_complete.py out dir: adds what LSRM received to the input figure")
    a = p.parse_args()
    out = a.out or os.path.join(a.compare, "by_input")
    os.makedirs(out, exist_ok=True)
    sp = os.path.join(out, "summary.json")
    summary = json.load(open(sp)) if os.path.exists(sp) else {}  # merged across calls
    for cond in a.conds:
        input_figure(a.prep, a.gs_gen, a.mesh_gen, cond, a.n_views, a.lsrm_gen).save(os.path.join(out, f"{cond}_1_input.jpg"),
                                                                         quality=90)
        fig, stats = results_figure(a.compare, cond)
        fig.save(os.path.join(out, f"{cond}_2_results.jpg"), quality=90)
        summary[cond] = stats
        print(f"[FIG] {cond}: " + "; ".join(f"{m} IoU {s['silhouette_iou']:.2f} PSNR {s['psnr_db']:.1f}"
                                            for m, s in stats.items()), flush=True)
    with open(sp, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[INFO] figures -> {out}")


if __name__ == "__main__":
    main()
