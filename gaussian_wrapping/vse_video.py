"""VSE result videos (S3 run dir): what the edited 3DGS looks like and how it gets fitted. GPU (one debug job,
slurm/vse_video.sh). Writes in --video_out (default <run>/../video_<run name>):

    orbit.mp4         full 360 deg orbit (output/editing/vace/.../smoke/path.json, frame 0 = the key K0): 4 models side by side,
                      RGB row + depth row: original GW | after the key fit (S2) | after the fan fit | after the chain fit
    arc_<A>.mp4       every arc (H+, H-, U, C1), 81 frames: original GW | VACE output | 3DGS after the fan fit | 3DGS
                      after the chain fit | depth after the chain fit; the 16 frames used as training targets are
                      marked (green frame), frames past --arc_keep are marked "not used"
    fit_fan.mp4       the fan fit replayed (same flags, same seed, a copy of the run dir in <out>/fit_run): every
    fit_chain.mp4     --progress_every iterations, 4 views (K0, one H+ target, one U / C1 target, one held-out training
                      camera): target row (what the fit is pulled to), current render, current depth, key PSNR
    fit_<stage>_<N>views.mp4  --fit_views N >= 6: the fit replay as a render-only grid of N views (K0, the middle target
                      of each arc, held-out training cameras spread by angle to K0), to watch an edit spread into
                      views no edited image covers (e.g. the diffusion fine-tune)
    views.mp4         VIDEOS=views: one frame per model (--models name=path, plus the original GW) at the same views
    still_*.jpg       a few frames of each video
The fit replays change nothing in the run dir; their own outputs stay in <out>/fit_run.

    python gaussian_wrapping/vse_video.py video -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \
        --run output/editing/vse/mip360_kitchen/s3/x1/render_x0eval --s2_run output/editing/vse/mip360_kitchen/s2/depth_warp \
        --hole depth --k_colour render --key_path output/editing/vace/mip360_kitchen/smoke/path.json \
        --keyframe output/editing/vace/mip360_kitchen/smoke/keyframe.png [--videos orbit,arcs,fit_fan,fit_chain]
"""
import json
import os
import shutil
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
import torch
from PIL import Image, ImageDraw

import vse_s1 as s1
import vse_s2 as s2
import vse_s3 as s3
from beags import vse_geom as vg
from compose_videos import FFMPEG, font

TILE_W = 384
GREEN, GREY = (40, 200, 60), (150, 150, 150)


def log(msg):
    print(f"[vse_video] {msg} [{time.strftime('%H:%M:%S')}]", flush=True)


def add_args(p):
    s3.add_args(p)
    p.add_argument("--video_out", default="")
    p.add_argument("--videos", default="orbit,arcs,fit_fan,fit_chain")
    p.add_argument("--progress_every", type=int, default=20, help="fit videos: one frame every this many iterations")
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--fit_fps", type=int, default=8)
    p.add_argument("--orbit_stride", type=int, default=1, help="orbit: every n-th of the 260 path frames")
    p.add_argument("--fit_views", type=int, default=4,
                   help="fit videos: 4 = target / render / depth rows of K0, an H+ and a U (C1) target and one held-out "
                        "camera; >= 6 = render-only grid of K0, the middle target of each arc and held-out training "
                        "cameras spread evenly over their angle to K0 (10: how an edit spreads to uncovered views)")
    p.add_argument("--models", nargs="*", default=[],
                   help="views video: name=state.pt models rendered side by side at the --fit_views views")


# ---------------------------------------------------------------- tiles
def to_pil(rgb):
    return Image.fromarray((rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))


def depth_pil(D, lo, hi):
    D = D.float().cpu()
    return s1._pil_cmap(D, lo, hi, valid=D > 0)


def fit_w(im, w=TILE_W):
    return im.resize((w, int(round(w * im.height / im.width))), Image.BILINEAR)


def mark(im, colour, text=None):
    im = im.copy()
    d = ImageDraw.Draw(im)
    for k in range(4):
        d.rectangle([k, k, im.width - 1 - k, im.height - 1 - k], outline=colour)
    if text:
        f = font(14)
        d.rectangle([4, im.height - 24, 12 + int(d.textlength(text, font=f)), im.height - 4], fill=(0, 0, 0))
        d.text((8, im.height - 22), text, fill=colour, font=f)
    return im


def compose(rows, titles, header, row_labels=None):
    """rows: list of lists of PIL tiles (same size); one title per column (wrapped), header line on top."""
    tw, th = rows[0][0].size
    f, fh = font(14), font(17)
    lines = []
    for t in titles:
        words, cur, out = t.split(), "", []
        for w in words:
            if font(14).getlength(cur + " " + w) > tw - 8 and cur:
                out.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        out.append(cur)
        lines.append(out)
    title_h = 8 + 18 * max(len(x) for x in lines)
    head_h = 30
    W, H = tw * len(titles), head_h + title_h + th * len(rows)
    W, H = W + W % 2, H + H % 2
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((6, 5), header, fill=(0, 0, 0), font=fh)
    for c, ls in enumerate(lines):
        for i, ln in enumerate(ls):
            d.text((c * tw + 4, head_h + 2 + 18 * i), ln, fill=(0, 0, 0), font=f)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            canvas.paste(im, (c * tw, head_h + title_h + r * th))
        if row_labels:
            d.rectangle([0, head_h + title_h + r * th, 8 + int(d.textlength(row_labels[r], font=f)),
                         head_h + title_h + r * th + 20], fill=(0, 0, 0))
            d.text((4, head_h + title_h + r * th + 2), row_labels[r], fill=(255, 255, 255), font=f)
    return canvas


class Writer:
    def __init__(self, out, name):
        self.dir = os.path.join(out, "frames", name)
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        self.out, self.name, self.n = out, name, 0

    def add(self, im):
        im.save(os.path.join(self.dir, f"{self.n:05d}.jpg"), quality=92)
        self.n += 1

    def close(self, fps, stills=(0.0, 0.25, 0.5, 0.75, 1.0)):
        mp4 = os.path.join(self.out, f"{self.name}.mp4")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                        os.path.join(self.dir, "%05d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        "-movflags", "+faststart", mp4], check=True)
        for s in stills:
            k = min(self.n - 1, int(round(s * (self.n - 1))))
            shutil.copy(os.path.join(self.dir, f"{k:05d}.jpg"), os.path.join(self.out, f"still_{self.name}_{k:05d}.jpg"))
        log(f"{mp4}: {self.n} frames")


def load(ctx, path):
    g, _, _ = s2.load_state(ctx, path)
    return g


# ---------------------------------------------------------------- videos
@torch.no_grad()
def orbit_video(ctx, run, out, models):
    a = ctx.args
    p = json.load(open(a.key_path))
    W, H = int(p["width"]), int(p["height"])
    cams = [vg.make_camera(np.asarray(f["w2c"]), p["fovx"], p["fovy"], W, H, f"orbit/{k:03d}", 23000 + k)
            for k, f in enumerate(p["frames"])][::a.orbit_stride]
    ds = [s2.render_np(c, models[0][1], ctx.pipe)[1] for c in cams[::20]]
    v = torch.cat([d[d > 0].float().cpu() for d in ds])
    lo, hi = float(torch.quantile(v, 0.02)), float(torch.quantile(v, 0.98))
    titles = [t for t, _ in models]
    w = Writer(out, "orbit")
    n = len(p["frames"])
    for i, cam in enumerate(cams):
        k = i * a.orbit_stride
        deg = 360.0 * k / n
        rgb, dep = [], []
        for _, g in models:
            r, D, _ = s2.render_np(cam, g, ctx.pipe)
            rgb.append(fit_w(to_pil(r)))
            dep.append(fit_w(depth_pil(D, lo, hi)))
        hdr = (f"VSE 'snowy winter' on Mip-NeRF 360 kitchen, 360 deg orbit, frame {k}/{n} ({deg:.0f} deg from the "
               f"key K0). The edit is fitted around the key only (arcs within ~25 deg, at frames 0 / {n})")
        w.add(compose([rgb, dep], titles, hdr, row_labels=["RGB", "depth (red = near)"]))
    w.close(a.fps)


@torch.no_grad()
def arc_videos(ctx, run, out, g0, g_fan, g_chain):
    a = ctx.args
    titles = ["original GW render", "VACE output (video model)", "3DGS after the fan fit",
              "3DGS after the chain fit", "depth after the chain fit (red = near)"]
    for name in s3.FAN + [s3.CHAIN]:
        cams = s3.arc_cams(ctx, name, run)
        files = s3.ArcFiles(run, ctx.s2run, name)
        acc = set(s3.stored_frames(run, name))
        W, H = int(cams[0].image_width), int(cams[0].image_height)
        ds = [s2.render_np(c, g_chain, ctx.pipe)[1] for c in cams[::10]]
        v = torch.cat([d[d > 0].float().cpu() for d in ds])
        lo, hi = float(torch.quantile(v, 0.02)), float(torch.quantile(v, 0.98))
        w = Writer(out, f"arc_{name}")
        for k, cam in enumerate(cams):
            o = fit_w(to_pil(s2.render_np(cam, g0, ctx.pipe)[0]))
            vp = files.vace_frame(k)
            vace = fit_w(Image.open(vp).convert("RGB").resize((W, H), Image.BILINEAR)) if os.path.exists(vp) \
                else Image.new("RGB", o.size, (90, 90, 90))
            if k in acc or k == 0:
                vace = mark(vace, GREEN, "key K0" if (k == 0 and name != s3.CHAIN) else "training target")
            elif k >= a.arc_keep:
                vace = mark(vace, GREY, f"not used (past frame {a.arc_keep - 1})")
            rf = fit_w(to_pil(s2.render_np(cam, g_fan, ctx.pipe)[0]))
            r, D, _ = s2.render_np(cam, g_chain, ctx.pipe)
            hdr = f"arc {name}: frame {k}/80 ({len(acc)} training targets, green; the fit sees only those)"
            w.add(compose([[o, vace, rf, fit_w(to_pil(r)), fit_w(depth_pil(D, lo, hi))]], titles, hdr))
        w.close(a.fps)


def spread_views(ctx, run, n, arcs, include=()):
    """n views: K0, the middle stored target of each arc in arcs, then held-out training cameras (never fit targets)
    spread evenly over their angle to K0 (vse_streak_eval.view_angles: max of the view-direction angle and the centre
    angle about the pivot). include (vse_s3 G3, default () = byte-identical): held-out camera names forced into the
    picked set before the angle spread (exact image_name or unique suffix; a 0- or 2+-camera match is refused loudly,
    never silently picked). -> [(title, cam, angle_deg)], sorted by angle."""
    from vse_streak_eval import view_angles
    kv = vg.View.from_camera(ctx.key)
    pd = ctx.pivot_depth if hasattr(ctx, "pivot_depth") else ctx.r_med
    pivot = (kv.centre + float(pd) * kv.forward).numpy()

    def ang(cam):
        v = vg.View.from_camera(cam)
        return float(view_angles(v.forward.numpy()[None], v.centre.numpy()[None], kv.forward.numpy(),
                                 kv.centre.numpy(), pivot)[2][0])
    out = [("key K0 (edited)", ctx.key, 0.0)]
    for name in arcs:
        tg = s3.load_targets(ctx, run, name)
        t = tg[len(tg) // 2]
        out.append((f"{name} target {t['name'].split('/')[-1]}", t["cam"], ang(t["cam"])))
    held = list(ctx.held)
    if include:
        forced = {}
        for suf in include:
            m = [c for c in held if c.image_name == suf] or [c for c in held if c.image_name.endswith(str(suf))]
            if len(m) != 1:
                raise SystemExit(f"[vse_video] spread_views include {suf!r}: "
                                 + (f"ambiguous, matches {sorted(c.image_name for c in m)}" if m
                                    else "no held-out camera matches (exact or suffix)"))
            forced[m[0].image_name] = m[0]
        out += [(f"held-out {nm}", c, ang(c)) for nm, c in forced.items()]
        held = [c for c in held if c.image_name not in forced]
    a_held = np.array([ang(c) for c in held])
    order = np.argsort(a_held)
    k = max(0, n - len(out))
    pick = order[np.unique(np.linspace(0, len(order) - 1, k).round().astype(int))] if k else []
    out += [(f"held-out {held[i].image_name}", held[i], float(a_held[i])) for i in pick]
    return sorted(out, key=lambda x: x[2])


def grid_rows(tiles, titles, cols=5):
    """Tiles in rows of `cols`; column title = the titles of that column's tiles, top to bottom (each names its view)."""
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    blank = Image.new("RGB", tiles[0].size, (255, 255, 255))
    rows[-1] = rows[-1] + [blank] * (cols - len(rows[-1]))
    col_titles = [" / ".join(titles[r * cols + c] for r in range(len(rows)) if r * cols + c < len(titles))
                  for c in range(cols)]
    return rows, col_titles


@torch.no_grad()
def views_video(ctx, run, out, models, n):
    """One frame per model: the same n views (spread_views) rendered by each model, so that a before / after edit
    or fine-tune comparison can be paged through (and a still per model)."""
    a = ctx.args
    views = spread_views(ctx, run, n, ["H+", "U"])
    titles = [f"{t} ({d:.0f} deg)" for t, _, d in views]
    w = Writer(out, "views")
    for name, g in models:
        tiles = [fit_w(to_pil(s2.render_np(cam, g, ctx.pipe)[0]), 320) for _, cam, _ in views]
        rows, ct = grid_rows(tiles, titles)
        w.add(compose(rows, ct, f"model '{name}': {len(views)} views sorted by angle to the key K0 (column title: top / "
                                f"bottom view)", row_labels=[f"{name}"] * len(rows)))
    w.close(1, stills=[i / max(1, len(models) - 1) for i in range(len(models))])


def pick_held(ctx):
    for c in ctx.held:
        if "DSCF0849" in c.image_name:
            return c
    return ctx.held[len(ctx.held) // 2]


def fit_video(ctx, run, out, stage):
    """Replay the fan / chain fit in a copy of the run dir with a diag hook that renders 4 views."""
    a = ctx.args
    fr = os.path.join(out, "fit_run")
    if not os.path.exists(os.path.join(fr, "done_copy")):
        shutil.rmtree(fr, ignore_errors=True)
        shutil.copytree(run.root, fr, ignore=shutil.ignore_patterns("diag", "gpu_mem_*", "*.jpg"))
        open(os.path.join(fr, "done_copy"), "w").write("1")
    frun = s2.Run(fr)
    key_st, S, sigma, kd, I_key, valid_key, _ = s3.key_meta(ctx, ctx.s2run)
    arcs = ["H+", "U"] if stage == "fan" else ["H+", s3.CHAIN]
    if stage == "chain" and s3.CHAIN not in ctx.arcs:
        s3.add_arc(ctx, s3.CHAIN, s3.arc_w2cs(ctx, s3.CHAIN, run), s3.UID[s3.CHAIN])
    if a.fit_views >= 6:
        return fit_video_grid(ctx, run, out, stage, frun, arcs)
    views = [("key K0", ctx.key, I_key.float())]
    for n in arcs:
        tg = s3.load_targets(ctx, run, n)
        t = tg[len(tg) // 2]
        views.append((f"{n} target {t['name'].split('/')[-1]}", t["cam"], t["rgb"].float()))
    held = pick_held(ctx)
    with torch.no_grad():
        ref_held = s2.render_np(held, ctx.g0, ctx.pipe)[0].cpu()
    views.append((f"held-out {held.image_name} (no target)", held, ref_held))
    lo_hi = []
    with torch.no_grad():
        for _, cam, _ in views:
            D = s2.render_np(cam, ctx.g0, ctx.pipe)[1]
            v = D[D > 0].float().cpu()
            lo_hi.append((float(torch.quantile(v, 0.02)), float(torch.quantile(v, 0.98))))
    titles = [nm for nm, _, _ in views]
    w = Writer(out, f"fit_{stage}")
    every = a.progress_every
    state = {"calls": 0}
    orig = s3.key_psnr_fn

    def patched(ctx_, I_, valid_):
        base = orig(ctx_, I_, valid_)

        @torch.no_grad()
        def f(g):
            res = base(g)
            c = state["calls"]
            it = 0 if c == 0 else (1 if c == 1 else (c - 1) * every)
            state["calls"] += 1
            tgt, cur, dep = [], [], []
            for (nm, cam, ref), (lo, hi) in zip(views, lo_hi):
                r, D, _ = s2.render_np(cam, g, ctx.pipe)
                tgt.append(fit_w(to_pil(ref)))
                cur.append(fit_w(to_pil(r)))
                dep.append(fit_w(depth_pil(D, lo, hi)))
            iters = a.fan_iters if stage == "fan" else a.chain_iters
            hdr = (f"{stage} fit replay: iteration {min(it, iters)}/{iters}, rows {g._xyz.shape[0]}, "
                   f"key PSNR {res['key_psnr']:.2f} dB")
            w.add(compose([tgt, cur, dep], titles, hdr,
                          row_labels=["target (fit pulls here) / reference", "3DGS now", "depth now"]))
            return res
        return f

    s3.key_psnr_fn = patched
    s1.TRACE_EVERY = every
    try:
        s3.seed_all(a)
        (s3.step_fan_fit if stage == "fan" else s3.step_chain_fit)(ctx, frun)
    finally:
        s3.key_psnr_fn = orig
        s1.TRACE_EVERY = 100
    w.close(a.fit_fps)


def run_replay(ctx, stage, frun, hook):
    """Replay the stage's fit with key_psnr_fn wrapped by hook(base_fn, g) -> res (one call per trace step)."""
    a = ctx.args
    orig = s3.key_psnr_fn

    def patched(ctx_, I_, valid_):
        base = orig(ctx_, I_, valid_)
        return torch.no_grad()(lambda g: hook(base, g))

    s3.key_psnr_fn = patched
    s1.TRACE_EVERY = a.progress_every
    try:
        s3.seed_all(a)
        (s3.step_fan_fit if stage == "fan" else s3.step_chain_fit)(ctx, frun)
    finally:
        s3.key_psnr_fn = orig
        s1.TRACE_EVERY = 100


def fit_video_grid(ctx, run, out, stage, frun, arcs):
    """--fit_views >= 6: render-only grid of the spread views, one frame per trace step (how the fit spreads the edit
    into views no edited image covers). Also stills of the first and last frame."""
    a = ctx.args
    views = spread_views(ctx, run, a.fit_views, arcs)
    titles = [f"{t} ({d:.0f} deg)" for t, _, d in views]
    w = Writer(out, f"fit_{stage}_{len(views)}views")
    every, iters = a.progress_every, (a.fan_iters if stage == "fan" else a.chain_iters)
    state = {"calls": 0}

    def hook(base, g):
        res = base(g)
        c = state["calls"]
        it = 0 if c == 0 else (1 if c == 1 else (c - 1) * every)
        state["calls"] += 1
        tiles = [fit_w(to_pil(s2.render_np(cam, g, ctx.pipe)[0]), 320) for _, cam, _ in views]
        rows, ct = grid_rows(tiles, titles)
        w.add(compose(rows, ct, f"{stage} fit replay: iteration {min(it, iters)}/{iters}, rows {g._xyz.shape[0]}, key "
                                f"PSNR {res['key_psnr']:.2f} dB; {len(views)} views sorted by angle to K0 (column title: "
                                f"top / bottom view)"))
        return res
    run_replay(ctx, stage, frun, hook)
    w.close(a.fit_fps)


def fit_key_video(ctx, run, out):
    """--videos fit_key: the S2 KEY fit replayed (original GW -> the state fitted to the edited key K0), as the
    --fit_views grid, starting with a frame of the ORIGINAL model. Runs vse_s2.step_key in a copy of the S2 run dir
    (prep/, moge_key/, args/: its inputs) with a diag hook injected into vse_s1.fit (step_key passes none). Every fan /
    chain arm starts from this key state, so one key replay serves them all (concat_videos joins it with an arm's
    fan replay into fit_full_<N>views.mp4)."""
    a = ctx.args
    kr = os.path.join(out, "key_run")
    if not os.path.exists(os.path.join(kr, "done_copy")):
        shutil.rmtree(kr, ignore_errors=True)
        os.makedirs(kr)
        for sub in ("prep", "moge_key", "args"):
            shutil.copytree(ctx.s2run(sub), os.path.join(kr, sub))
        open(os.path.join(kr, "done_copy"), "w").write("1")
    krun = s2.Run(kr)
    _, _, _, _, I_key, valid_key, _ = s3.key_meta(ctx, ctx.s2run)
    base = s3.key_psnr_fn(ctx, I_key, valid_key)
    views = spread_views(ctx, run, max(a.fit_views, 6), ["H+", "U"])
    titles = [f"{t} ({d:.0f} deg)" for t, _, d in views]
    w = Writer(out, f"fit_key_{len(views)}views")
    every, iters = a.progress_every, a.key_iters
    state = {"calls": 0}

    @torch.no_grad()
    def frame(g, label):
        res = base(g)
        tiles = [fit_w(to_pil(s2.render_np(cam, g, ctx.pipe)[0]), 320) for _, cam, _ in views]
        rows, ct = grid_rows(tiles, titles)
        w.add(compose(rows, ct, f"{label}, rows {g._xyz.shape[0]}, key PSNR {res['key_psnr']:.2f} dB; "
                                f"{len(views)} views sorted by angle to K0 (column title: top / bottom view)"))
        return res

    for _ in range(3):                                   # hold the original kitchen for a moment
        frame(ctx.g0, "ORIGINAL GW kitchen (before any edit)")

    def hook(g):
        c = state["calls"]
        it = 0 if c == 0 else (1 if c == 1 else (c - 1) * every)
        state["calls"] += 1
        return frame(g, f"KEY fit (S2) replay: iteration {min(it, iters)}/{iters} (fits the edited key K0 only)")

    orig_fit = s1.fit

    def fit_wrapped(*args_, **kw):
        if kw.get("diag") is None and str(kw.get("tag", "")).startswith("[S2 key]"):
            kw["diag"] = hook
        return orig_fit(*args_, **kw)
    s1.fit = fit_wrapped
    s1.TRACE_EVERY = every
    try:
        s3.seed_all(a)
        s2.step_key(ctx, krun)
    finally:
        s1.fit = orig_fit
        s1.TRACE_EVERY = 100
    w.close(a.fit_fps)


def concat_videos(out, parts, name, fps):
    """Join frame folders (out/frames/<part>, in order) into out/<name>.mp4 (e.g. the key replay + an arm's fan
    replay = the edit from the original kitchen to the arm's final state)."""
    w = Writer(out, name)
    for d in parts:
        for f in sorted(os.listdir(d)):
            if f.endswith(".jpg"):
                shutil.copy(os.path.join(d, f), os.path.join(w.dir, f"{w.n:05d}.jpg"))
                w.n += 1
    w.close(fps)


def main():
    from beags.common import parse_args
    dataset, pipe, opt, args = parse_args("VSE videos", add_args)
    run = s2.Run(args.run)
    out = args.video_out or os.path.join(os.path.dirname(os.path.abspath(args.run)),
                                   "video_" + os.path.basename(os.path.normpath(args.run)))
    os.makedirs(out, exist_ok=True)
    vids = [v for v in args.videos.split(",") if v]
    t0 = time.time()
    s3.seed_all(args)
    ctx = s3.make_s3_ctx(dataset, pipe, opt, args, run)
    if "orbit" in vids or "arcs" in vids:
        g_key = load(ctx, ctx.s2run("key", "state.pt"))
        g_fan = load(ctx, run("fan_fit", "state.pt"))
        g_chain = load(ctx, run("chain_fit", "state.pt"))
        if "orbit" in vids:
            orbit_video(ctx, run, out, [("original GW", ctx.g0), ("after the key fit (S2, edited key only)", g_key),
                                        ("after the fan fit (key + H+ / H- / U arcs)", g_fan),
                                        ("after the chain fit (+ C1 arc)", g_chain)])
        if "arcs" in vids:
            arc_videos(ctx, run, out, ctx.g0, g_fan, g_chain)
        del g_key, g_fan, g_chain
        torch.cuda.empty_cache()
    if "views" in vids:
        ms = [("original GW", ctx.g0)] + [(nm, load(ctx, p)) for nm, p in (m.split("=", 1) for m in args.models)]
        views_video(ctx, run, out, ms, max(args.fit_views, 6))
        del ms
        torch.cuda.empty_cache()
    if "fit_key" in vids:
        fit_key_video(ctx, run, out)
    for stage in ("fan", "chain"):
        if f"fit_{stage}" in vids:
            fit_video(ctx, run, out, stage)
    log(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
