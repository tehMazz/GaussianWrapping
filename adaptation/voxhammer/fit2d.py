#!/usr/bin/env python
"""fit2d gate (ours): does the 2D edit fit inside the 3D box, and does rembg keep it? CPU, ~10 s.

VoxHammer is conditioned on ONE edited view (images/2d_edit.png) and edits only inside a 3D box. The 2D mask
(images/2d_mask.png) is that box projected at the conditioning camera, dilated by mask2d_dilate_px (8). We erode the
mask back by that amount to get the box itself. "New part" = edit foreground where our render (2d_render.png, RGBA)
was empty background. Foreground = rembg u2net (what VoxHammer uses) OR a not-near-white colour rule (--fg auto;
--fg colour skips rembg and cannot see white or light-grey parts).

  obj_chg_out  share of object pixels more than 16 px outside the mask that the inpainter changed (best of +-2 px
               shifts, so a small misalignment does not count). FLUX redraws the whole image; Qwen pastes its
               result back inside the mask only, so it is 0 for Qwen. FAIL above 0.01.
  out_px       new-part pixels in the edit more than 32 px outside the box: the edit draws outside the box (no
               paste-back can put them there, so only FLUX-like edits have them). FAIL above 200.
  cut_len      length (px) of the mask border where the new part runs into it over empty background: the part is
               cut off by the box. WARN above 24.
  over_px      new-part pixels more than 4 px past the box, in the edit or in Qwen's raw output before the paste
               (raw: only pieces that touch the box): the part is bigger than the box. WARN above 150.
  seg_kept     rembg mode only: share of the edited content inside the box (colour changed and not white) that
               rembg keeps as foreground. VoxHammer runs rembg on 2d_edit.png before conditioning (edit_pipeline.py
               preprocess_image), so content rembg drops is invisible to it (FLUX plow blade: 0.05). FAIL below 0.7.
  shape_iou    silhouette IoU of edit and render inside the mask; only with --keep_shape (colour-only edits):
               FAIL below 0.9.

cut_len and over_px are warnings by default: on kitchen the Qwen plow broke both (it is cut off on three sides) and
still gave the best 3D result. --strict turns them into failures (same thresholds). Pixel values are for 1024 px
images. Thresholds were set on the kitchen runs (docs/handoff/HANDOFF_VOXHAMMER.md section 5); they are not validated.

    python adaptation/fit2d.py --images <run>/images                 # -> <run>/fit2d.json, <run>/fit2d.png
    python adaptation/fit2d.py --images <run>/images --candidates <run>/edit2d_qwen_s0/2d_edit.png <run>/edit2d_qwen_s1/2d_edit.png
Exit code 0 on pass (or warn, or --force), 3 on fail.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

EXIT_FAIL = 3

# pixel parameters (1024 px images)
P = dict(t_fg=40,          # colour foreground: 255 - min channel (blur 1) > t_fg, on white
         t_chg=40,         # changed (colour mode): max channel |edit - render| (blur 1.5) > t_chg
         t_new=15,         # changed (rembg mode): lower, so light parts on white still count
         t_obj=15,         # changed object pixel outside the mask: same difference > t_obj
         shift_px=2,       # obj_chg_out: best global shift within +-shift_px
         band_px=6,        # inner border band of the mask (the image edge counts as border)
         far_px=24,        # band pixel counts for cut_len only if this far from the object
         obj_out_px=16,    # obj_chg_out: object pixels this far outside the mask
         box_tol_px=4,     # over_px: new part further than this past the box
         out_px=32,        # out_px: new part further than this past the box (beyond any paste-back + feather)
         min_part_px=20,   # new-part pieces smaller than this are noise
         min_edit_px=500)  # seg_kept: not checked below this much edited content in the box

# default thresholds; None = not checked at that level
THRESH = dict(max_obj_chg_out=0.01, max_out_px=200,
              max_cut_len=None, warn_cut_len=24,
              max_over_px=None, warn_over_px=150,
              min_seg_kept=0.7, min_shape_iou=None)
STRICT = dict(max_cut_len=24, max_over_px=150)
KEEP_SHAPE_MIN_IOU = 0.9
CHECKS = ("obj_chg_out", "seg_kept", "out_px", "cut_len", "over_px", "shape_iou")
MIN_CHECKS = ("seg_kept", "shape_iou")

WHY = {
    "obj_chg_out": "the inpainter changed {pct} of the object outside the box, so the 2D edit is not confined to the "
                   "box (FLUX redraws the whole image; Qwen pastes back inside the mask)",
    "out_px": "{n} px of new content lie more than 32 px outside the box: the 2D edit draws outside the box",
    "cut_len": "the new part runs into the box border over empty background along {n} px: it is cut off by the "
               "box; ask for a smaller part, use another seed or a template that asks for a margin",
    "over_px": "{n} px of the new part lie past the box (edit or Qwen's raw output): the part is bigger than the box",
    "seg_kept": "rembg keeps only {pct} of the edited content inside the box; VoxHammer removes the background "
                "with rembg before conditioning, so it does not see the new part",
    "shape_iou": "the silhouette inside the box changed (IoU {val}), but this edit should keep the shape",
}
SKIPPED = {"obj_chg_out": "no object pixels more than 16 px outside the box",
           "seg_kept": "colour foreground rule (--fg colour), or under 500 px of edited content inside the box",
           "shape_iou": "nothing inside the box"}


# ------------------------------------------------------------------------------------- morphology / filters
def _hdilate(m, w):
    """running OR over [x - w, x + w] along rows."""
    if w <= 0:
        return m.copy()
    H, W = m.shape
    c = np.zeros((H, W + 1), np.int32)
    np.cumsum(m, 1, out=c[:, 1:])
    x = np.arange(W)
    return (c[:, np.minimum(x + w + 1, W)] - c[:, np.maximum(x - w, 0)]) > 0


def dilate_disk(m, r):
    """binary dilation with the disk dx^2 + dy^2 <= r^2 (row spans, exact)."""
    m = np.asarray(m, bool)
    if r <= 0:
        return m.copy()
    H = m.shape[0]
    out = np.zeros_like(m)
    rows = {}
    for dy in range(-r, r + 1):
        w = int(np.floor(np.sqrt(r * r - dy * dy)))
        if w not in rows:
            rows[w] = _hdilate(m, w)
        out[max(dy, 0):H + min(dy, 0)] |= rows[w][max(-dy, 0):H - max(dy, 0)]
    return out


def erode_disk(m, r, outside=True):
    """binary erosion with the disk; outside=True treats pixels beyond the image as inside the mask."""
    m = np.asarray(m, bool)
    if outside or r <= 0:
        return ~dilate_disk(~m, r)
    p = np.pad(m, r, constant_values=False)
    return ~dilate_disk(~p, r)[r:-r, r:-r]


def dilate_square(m, r):
    """(2r+1)^2 square, as PIL MaxFilter in inpaint_qwen.py."""
    return _hdilate(_hdilate(np.asarray(m, bool), r).T, r).T


def blur(img, sigma):
    """separable Gaussian, radius ceil(3 sigma), reflect border; float32 (H, W, C)."""
    x = np.asarray(img, np.float32)
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for ax in (0, 1):
        pad = [(0, 0)] * x.ndim
        pad[ax] = (r, r)
        xp = np.pad(x, pad, mode="reflect")
        n = x.shape[ax]
        acc = np.zeros_like(x)
        for i, kv in enumerate(k):
            acc += kv * np.take(xp, np.arange(i, i + n), axis=ax)
        x = acc
    return x


def frac(a, b):
    nb = int(np.count_nonzero(b))
    return float(np.count_nonzero(a & b)) / nb if nb else None


def drop_small(m, min_px):
    """remove 8-connected pieces smaller than min_px."""
    lab, n = ndi.label(m, np.ones((3, 3), bool))
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def touching(m, region):
    """8-connected pieces of m that overlap region."""
    lab, n = ndi.label(m, np.ones((3, 3), bool))
    if n == 0:
        return m
    hit = np.zeros(n + 1, bool)
    hit[np.unique(lab[region & m])] = True
    hit[0] = False
    return hit[lab]


# ------------------------------------------------------------------------------------- images
def on_white(rgba):
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3] * a + 255 * (1 - a)).round().astype(np.uint8)


def load_rgb(path, size=None):
    """RGB(A) image on white; resized (LANCZOS) to size=(W, H) if it differs (FLUX returns 1024x1024)."""
    x = on_white(np.asarray(Image.open(path).convert("RGBA")))
    if size is not None and (x.shape[1], x.shape[0]) != tuple(size):
        x = np.asarray(Image.fromarray(x).resize(tuple(size), Image.LANCZOS))
    return x


def fg_mask(rgb):
    """colour rule: not near-white. Blind to white / light-grey parts (use rembg)."""
    return (255 - blur(rgb, 1.0).min(-1)) > P["t_fg"]


_SESSION = []


def rembg_fg(rgb):
    """rembg u2net alpha > 127, the same segmentation VoxHammer runs on 2d_edit.png (edit_pipeline.py)."""
    import rembg
    if not _SESSION:
        _SESSION.append(rembg.new_session("u2net"))
    a = np.asarray(rembg.remove(Image.fromarray(rgb), session=_SESSION[0]).convert("RGBA"))[..., 3]
    return a > 127


def resolve_fg(fg):
    if fg != "auto":
        return fg
    try:
        import rembg  # noqa: F401
        return "rembg"
    except Exception:
        return "colour"


def diff_max(a, b):
    return np.abs(blur(a, 1.5) - blur(b, 1.5)).max(-1)


# ------------------------------------------------------------------------------------- metrics
def prepare(render_rgba, mask, box_px=8, fg="colour"):
    """render-side masks, shared by all candidate edits. render_rgba (H, W, 4) uint8, mask (H, W) bool.
    box_px: how much the mask was dilated around the projected box (mask_info.json mask2d_dilate_px)."""
    alpha = render_rgba[..., 3]
    M = np.asarray(mask, bool)
    fg = resolve_fg(fg)
    box = erode_disk(M, box_px) if box_px > 0 else M
    if not box.any():
        box = M
    fgR = alpha > 127
    R = on_white(render_rgba)
    ctx = dict(R=R, bR=blur(R, 1.5), M=M, box=box, fgR=fgR, bgR=~dilate_disk(alpha > 32, 3), fg=fg)
    ctx["seg"] = rembg_fg if fg == "rembg" else fg_mask
    ctx["t_new"] = P["t_new"] if fg == "rembg" else P["t_chg"]
    ctx["band"] = M & ~erode_disk(M, P["band_px"], outside=False)
    ctx["band_far"] = ctx["band"] & ctx["bgR"] & ~dilate_disk(fgR, P["far_px"])
    ctx["obj_out"] = fgR & ~dilate_disk(M, P["obj_out_px"])
    ctx["beyond"] = ~dilate_disk(box, P["box_tol_px"])
    ctx["far_out"] = ~dilate_disk(box, P["out_px"])
    # shape_iou: union of alpha, colour rule and rembg on the render, the same union on the edit (rembg alone
    # is unreliable on flat synthetic shapes, the colour rule alone misses light parts)
    ctx["fgR_shape"] = fgR | fg_mask(R) | (rembg_fg(R) if fg == "rembg" else False)
    return ctx


def obj_change(ctx, bE):
    """share of obj_out pixels whose colour changed, at the best global shift within +-shift_px."""
    obj = ctx["obj_out"]
    if not obj.any():
        return None, np.zeros_like(obj), (0, 0)
    ys, xs = np.nonzero(obj)
    H, W = obj.shape
    ref = ctx["bR"][ys, xs]
    best = None
    s = P["shift_px"]
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            ch = np.abs(bE[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)] - ref).max(-1) > P["t_obj"]
            n = int(ch.sum())
            if best is None or n < best[0] or (n == best[0] and abs(dy) + abs(dx) < sum(map(abs, best[2]))):
                best = (n, ch, (dy, dx))
    px = np.zeros_like(obj)
    px[ys[best[1]], xs[best[1]]] = True
    return best[0] / len(ys), px, best[2]


def new_part(ctx, img):
    """new foreground where the render was empty background, small pieces dropped; also returns blur(img)."""
    b = blur(img, 1.5)
    D = np.abs(b - ctx["bR"]).max(-1)
    col = fg_mask(img)
    seg = ctx["seg"](img) if ctx["fg"] == "rembg" else col
    # rembg mode: rembg OR colour rule, so neither a light part (colour misses it) nor a dark piece rembg
    # ignores is missed
    fg = seg | col
    return drop_small(fg & ctx["bgR"] & (D > ctx["t_new"]), P["min_part_px"]), seg, col, D, b


def evaluate(ctx, E, raw=None):
    """metrics of edit E (H, W, 3 uint8 on white) and the pixel masks behind them (for the figure).
    raw: Qwen's output before compositing (same size), or None."""
    M = ctx["M"]
    newE, fgE, colE, D, bE = new_part(ctx, E)
    occ, chg_px, shift = obj_change(ctx, bE)
    contact = newE & ctx["band_far"]
    over_e = newE & ctx["beyond"]
    out = newE & ctx["far_out"]
    fgE_shape = fgE | colE | (ctx["fgR_shape"] & (D <= P["t_chg"]))   # unchanged object pixels stay foreground
    # visible edited content inside the box; thin lines (edges of a small shift) and small pieces ignored
    edited = drop_small(erode_disk(ctx["box"] & colE & (D > P["t_chg"]), 2), P["min_part_px"])
    rembg = ctx["fg"] == "rembg"
    px = dict(obj_chg=chg_px, contact=contact, over=over_e, out=out, newfg=newE,
              seg_drop=edited & ~fgE if rembg else np.zeros_like(M))
    m = dict(obj_chg_out=occ, obj_chg_shift=list(shift),
             out_px=int(out.sum()),
             cut_len=round(int(contact.sum()) / P["band_px"], 1),
             over_px=int(over_e.sum()), over_edit_px=int(over_e.sum()), over_raw_px=None,
             seg_kept=frac(fgE, edited) if rembg and edited.sum() >= P["min_edit_px"] else None,
             shape_iou=frac(fgE_shape & ctx["fgR_shape"] & M, (fgE_shape | ctx["fgR_shape"]) & M),
             empty_filled=frac(newE, ctx["bgR"] & ctx["box"]),
             fg=ctx["fg"], mask_px=int(M.sum()), box_px=int(ctx["box"].sum()), newfg_px=int(newE.sum()))
    if raw is not None:
        newW = new_part(ctx, raw)[0]
        over_r = touching(newW, ctx["box"]) & ctx["beyond"]   # pieces that continue from inside the box
        m["over_raw_px"] = int(over_r.sum())
        m["over_px"] = int((over_e | over_r).sum())
        px["raw_over"] = over_r
    return m, px


def thresholds(args=None, strict=False, keep_shape=False, **over):
    t = dict(THRESH)
    if strict:
        t.update(STRICT)
    if keep_shape:
        t["min_shape_iou"] = KEEP_SHAPE_MIN_IOU
    if args is not None:
        for k in t:
            v = getattr(args, k, None)
            if v is not None:
                t[k] = None if v < 0 else v       # a negative value switches a check off
    t.update(over)
    return t


def _say(name, v):
    return WHY[name].format(pct=f"{100 * v:.1f}%", val=f"{v:.2f}", n=f"{v:.0f}")


def judge(m, t):
    """verdict 'pass' | 'warn' | 'fail', plain-word reasons, per-check rows, and a score (lower = better)."""
    checks, reasons, notes, score = [], [], [], 0.0
    for name in CHECKS:
        v = m.get(name)
        if name in MIN_CHECKS:
            fail, warn, kind = t.get("min_" + name), None, "min"
        else:
            fail, warn, kind = t.get("max_" + name), t.get("warn_" + name), "max"
        if fail is None and warn is None:
            continue
        status = "skipped" if v is None else "ok"
        if v is not None:
            if kind == "max":
                if fail is not None and v > fail:
                    status = "fail"
                elif warn is not None and v > warn:
                    status = "warn"
                score = max(score, v / max(warn if warn is not None else fail, 1e-6))
            else:
                if v < fail:
                    status = "fail"
                score = max(score, (1 - v) / max(1 - fail, 1e-6))
        checks.append(dict(name=name, value=v, warn_above=warn if kind == "max" else None,
                           fail_above=fail if kind == "max" else None, fail_below=fail if kind == "min" else None,
                           status=status))
        if status in ("fail", "warn"):
            vs = f"{v:.3g}" if isinstance(v, float) else str(v)
            reasons.append(f"{status.upper()} {name} = {vs}: " + _say(name, v))
        elif status == "skipped":
            notes.append(f"{name} not checked ({SKIPPED.get(name, 'no value')})")
    st = [c["status"] for c in checks]
    verdict = "fail" if "fail" in st else "warn" if "warn" in st else "pass"
    if verdict == "pass":
        reasons = ["all checks passed: the new part stays inside the box"]
    return dict(verdict=verdict, reasons=reasons + notes, checks=checks, score=round(score, 4))


def rank_key(j):
    return ({"pass": 0, "warn": 1, "fail": 2}[j["verdict"]], j["score"])


# ------------------------------------------------------------------------------------- figure
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # Pillow < 10.1
        return ImageFont.load_default()


def _outline(m):
    return m & ~erode_disk(m, 1)


def _crop_box(ctx, pad=60, extra=()):
    sel = dilate_disk(ctx["M"], pad) | (ctx["fgR"] & dilate_disk(ctx["M"], 200))
    for e in extra:
        sel |= e
    ys, xs = np.nonzero(sel)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def figure(ctx, E, px, judged, path, raw=None, title="", metrics=None):
    """render | edit (| Qwen raw), cropped; a title per column; summary line on top."""
    M = ctx["M"]
    lines = [(_outline(M), (0, 0, 255)), (_outline(ctx["box"]), (0, 170, 0))]

    def paint(base, marks):
        o = base.astype(np.float32)
        for m, col in marks:
            m = dilate_disk(m, 1)
            o[m] = 0.35 * o[m] + 0.65 * np.array(col)
        for m, col in lines:
            o[m] = col
        return o.round().clip(0, 255).astype(np.uint8)

    zero = np.zeros_like(M)
    panels = [(paint(ctx["R"], [(px["obj_chg"], (255, 0, 255))]),
               "2d_render (our GS): blue = mask, green = 3D box, magenta = object changed outside the box"),
              (paint(E, [(px["obj_chg"], (255, 0, 255)), (px["over"], (255, 140, 0)), (px["out"], (140, 0, 200)),
                         (px["seg_drop"], (0, 200, 255)), (px["contact"], (255, 0, 0))]),
               "2d_edit: red = new part cut by the box border, orange = past the box, purple = far outside, "
               "cyan = dropped by rembg")]
    if raw is not None:
        panels.append((paint(raw, [(px.get("raw_over", zero), (255, 140, 0))]),
                       "Qwen raw (before paste-back): orange = new part drawn past the box"))
    y0, y1, x0, x1 = _crop_box(ctx, extra=[px["out"]])
    crops = [p[y0:y1, x0:x1] for p, _ in panels]
    h, w = crops[0].shape[:2]
    s = min(1.0, 620 / w)
    hs, ws = int(round(h * s)), int(round(w * s))
    head, cap, gap = 34, 40, 8
    canvas = Image.new("RGB", (len(crops) * (ws + gap) - gap, head + cap + hs), "white")
    d = ImageDraw.Draw(canvas)
    f1, f2 = _font(16), _font(13)
    col = {"pass": (0, 130, 0), "warn": (200, 120, 0), "fail": (200, 0, 0)}[judged["verdict"]]
    head_txt = summary_line(title, metrics, judged) if metrics else f"fit2d {judged['verdict'].upper()} {title}"
    d.text((4, 6), head_txt, fill=col, font=f1)
    for i, (c, (_, t)) in enumerate(zip(crops, panels)):
        x = i * (ws + gap)
        im = Image.fromarray(c).resize((ws, hs), Image.LANCZOS) if s != 1.0 else Image.fromarray(c)
        canvas.paste(im, (x, head + cap))
        words, row = t.split(" "), ""
        rows = []
        for wd in words:                      # wrap the column title to the panel width
            if d.textlength(row + " " + wd, font=f2) > ws - 4 and row:
                rows.append(row)
                row = wd
            else:
                row = (row + " " + wd).strip()
        rows.append(row)
        for k, r in enumerate(rows[:2]):
            d.text((x + 2, head + 2 + 16 * k), r, fill=(0, 0, 0), font=f2)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    canvas.save(path)


# ------------------------------------------------------------------------------------- CLI
def _fmt(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def summary_line(name, m, j):
    return (f"fit2d {j['verdict'].upper()}{' (forced)' if j.get('forced') else ''} {name}: "
            f"obj_chg_out {_fmt(m['obj_chg_out'])} out_px {m['out_px']} cut_len {_fmt(m['cut_len'], 0)} "
            f"over_px {m['over_px']} seg_kept {_fmt(m['seg_kept'], 2)} shape_iou {_fmt(m['shape_iou'], 2)} [{m['fg']}]")


def _box_px(images):
    p = os.path.join(os.path.dirname(os.path.abspath(images)), "mask", "mask_info.json")
    try:
        return int(json.load(open(p)).get("mask2d_dilate_px", 8))
    except (OSError, ValueError, TypeError):
        return 8


def _auto_raw(images, edit_path):
    """Qwen raw output for this edit: raw_2d_edit.png next to the edit, else <run>/<images/edit2d_src.txt>/,
    else <run>/edit2d_qwen/ for a Qwen run without edit2d_src.txt (images/inpainter.txt)."""
    p = os.path.join(os.path.dirname(os.path.abspath(edit_path)), "raw_2d_edit.png")
    if os.path.exists(p):
        return p
    run = os.path.dirname(os.path.abspath(images))
    try:
        src = open(os.path.join(images, "edit2d_src.txt")).read().strip()
        p = os.path.join(run, src, "raw_2d_edit.png")
        return p if src and os.path.exists(p) else None
    except OSError:
        pass
    try:
        inp = open(os.path.join(images, "inpainter.txt")).read().strip()
    except OSError:
        return None
    p = os.path.join(run, "edit2d_qwen", "raw_2d_edit.png")
    return p if inp.startswith("qwen") and os.path.exists(p) else None


def run_one(ctx, size, edit_path, raw_path, t):
    E = load_rgb(edit_path, size)
    raw = load_rgb(raw_path, size) if raw_path else None
    m, px = evaluate(ctx, E, raw)
    return E, raw, m, px, judge(m, t)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="dir with 2d_render.png (RGBA) and 2d_mask.png")
    p.add_argument("--edit", default=None, help="edit to check (default: <images>/2d_edit.png)")
    p.add_argument("--raw", default=None, help="Qwen raw output (default: raw_2d_edit.png next to the edit, then "
                                               "<run>/<images/edit2d_src.txt>/); 'none' to skip")
    p.add_argument("--out", default=None, help="writes <out>/fit2d.json and <out>/fit2d.png (default: <images>/..)")
    p.add_argument("--json", default=None, help="write the JSON here instead of <out>/fit2d.json")
    p.add_argument("--candidates", nargs="+", default=None,
                   help="several edits (e.g. one per seed): evaluate all, choose the first that passes with no "
                        "warning, else the best one; writes <out>/fit2d_select.json")
    p.add_argument("--fg", default="auto", choices=["auto", "rembg", "colour"],
                   help="foreground: rembg u2net (as VoxHammer) or the not-near-white colour rule; auto = rembg "
                        "if installed")
    p.add_argument("--box_px", type=int, default=None,
                   help="mask dilation around the box (default: mask/mask_info.json mask2d_dilate_px, else 8)")
    p.add_argument("--strict", action="store_true", help="cut_len > 24 and over_px > 150 fail instead of warn")
    p.add_argument("--keep_shape", action="store_true", help="appearance-only edit: shape_iou < 0.9 fails")
    p.add_argument("--force", action="store_true", help="exit 0 even on fail; recorded as forced")
    for k, v in THRESH.items():
        p.add_argument("--" + k, type=float, default=None, help=f"threshold (default {v}; negative = off)")
    p.add_argument("--quiet", action="store_true", help="no figure")
    a = p.parse_args(argv)

    images = os.path.abspath(a.images)
    out = os.path.abspath(a.out or os.path.dirname(images))
    rgba = np.asarray(Image.open(os.path.join(images, "2d_render.png")).convert("RGBA"))
    H, W = rgba.shape[:2]
    mask = np.asarray(Image.open(os.path.join(images, "2d_mask.png")).convert("L").resize((W, H), Image.NEAREST)) > 127
    if not mask.any():
        raise SystemExit(f"empty mask: {images}/2d_mask.png")
    box_px = a.box_px if a.box_px is not None else _box_px(images)
    ctx = prepare(rgba, mask, box_px=box_px, fg=a.fg)
    t = thresholds(a, strict=a.strict, keep_shape=a.keep_shape)
    common = dict(images=images, thresholds=t, params=P, strict=a.strict, keep_shape=a.keep_shape,
                  fg=ctx["fg"], box_dilate_px=box_px)

    if a.candidates:
        rows = []
        for c in a.candidates:
            raw_p = None if a.raw == "none" else _auto_raw(images, c)
            E, raw, m, px, j = run_one(ctx, (W, H), c, raw_p, t)
            rows.append(dict(edit=os.path.abspath(c), raw=raw_p, metrics=m, **j))
            print(summary_line(c, m, j), flush=True)
            if not a.quiet:
                figure(ctx, E, px, j, os.path.join(os.path.dirname(os.path.abspath(c)), "fit2d.png"), raw,
                       title=os.path.basename(os.path.dirname(os.path.abspath(c))), metrics=m)
        first_pass = [r for r in rows if r["verdict"] == "pass"]
        best = first_pass[0] if first_pass else min(rows, key=rank_key)
        sel = dict(chosen=best["edit"], chosen_index=rows.index(best), verdict=best["verdict"],
                   forced=bool(a.force and best["verdict"] == "fail"),
                   rule="first candidate that passes with no warning, else the best (fewest failures, then score)",
                   candidates=rows, **common)
        path = a.json or os.path.join(out, "fit2d_select.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(sel, open(path, "w"), indent=2)
        print(f"fit2d chosen: {best['edit']} ({best['verdict']}) -> {path}", flush=True)
        return EXIT_FAIL if best["verdict"] == "fail" and not a.force else 0

    edit = os.path.abspath(a.edit or os.path.join(images, "2d_edit.png"))
    raw_p = None if a.raw == "none" else (a.raw or _auto_raw(images, edit))
    E, raw, m, px, j = run_one(ctx, (W, H), edit, raw_p, t)
    j["forced"] = bool(a.force and j["verdict"] == "fail")
    res = dict(edit=edit, raw=raw_p, metrics=m, **j, **common)
    path = a.json or os.path.join(out, "fit2d.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"), indent=2)
    if not a.quiet:
        figure(ctx, E, px, j, os.path.join(out, "fit2d.png"), raw, title=os.path.basename(out), metrics=m)
    print(summary_line(os.path.basename(out), m, j), flush=True)
    for r in j["reasons"]:
        print("   " + r, flush=True)
    return EXIT_FAIL if j["verdict"] == "fail" and not a.force else 0


if __name__ == "__main__":
    sys.exit(main())
