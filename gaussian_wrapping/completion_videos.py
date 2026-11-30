"""compl6 videos: 360-degree orbit videos of one object, every object-completion arm side by side (GW env, GPU).

    python gaussian_wrapping/completion_videos.py -m output/recon/gw_beags_final/<scene>/beags --iteration 33000 \
        --label k --name <name> [--tags t090 t050_sm] [--invert_rule notknown] [--videos completed generators baselines] \
        [--panel_px 360] [--render_px 720] [--frames 72] [--fps 24] [--dry_run]

<name> = the completion output name (mip360_kitchen_final for the kitchen, else the scene name). Defaults:
--prep output/completion/complete/<name>/k<k>/prep, --out output/completion/complete_compare/<name>/k<k>/videos. Writes in --out:
    completed.mp4   the FINAL object after each arm's merge with ours (label k alone, white background):
                    ours (gw_beags_final label k: observed + GW's hidden-side guess) | 2a pinned (complete_gs/model) |
                    2a no-empty (complete_gs/model_noempty) | VoxHammer (complete_voxhammer/model) | Union
                    (complete_union/model) | 2b inversion, one panel per --tags tag (complete_invert/t<tag>/model_<rule>) |
                    Pixal3D completed mesh (complete_mesh/mesh/completed_<k>.ply) | LSRM generator only (no merge exists)
    generators.mp4  each generator ALONE before any merge (as completion_compare.py defines them): ours | views-only
                    TRELLIS registered (gen_gs_free.npz) | TRELLIS +3D pinned (gen_gs.npz) | its no-empty twin
                    (gen_gs_noempty.npz) | VoxHammer (splice/gen_gs_all.npz) | 2b per tag (t<tag>/gen_gs_all.npz: every
                    decoded Gaussian, world frame, written by invert_complete.py splice) | Pixal3D gen_world.ply |
                    LSRM gen_world.ply
    <video>.jpg           poster (frame 0)
    <video>_sheet.jpg     contact sheet: 8 azimuths (columns) x 2 elevations per arm (rows)
    <video>_panels/<arm>/<view>.png   the 16 contact-sheet views of every panel at panel size
    sources.json          panels used / skipped (with the reason) per video
gen7 videos (--videos gen7_p1 gen7_p2 gen7_p3 and <video>_merged; GLOSSARY.md "gen7"): one panel per run dir of
output/completion/complete_gen7/<name>/k<k>/<method>_<tag> (gen7_runs): gen7_p<n> = ours | each generator ALONE
(<run>/gen_gs.npz, scene frame: registered by completion/register.py or placed by the generator), tags p<n>*;
gen7_p<n>_merged = ours | each <run>/model (ours bit-exact + the generator only where nothing was observed).
Orbit: completion/gw_utils.orbit_cameras around the prep object frame (up = object z, the object sphere fills the
panel; square panels with the shorter FoV of train view 0), --frames per loop at +20 deg elevation, then --frames at
-30 deg (the unseen parts of 360 captures are bottoms). Grid of --cols panels per row, each with a 40 px title band, a
caption band on top naming the loop. Gaussians: render_labels (the model's 3D filter and kernel, as completion_compare.py
and completion_gs.py render_orbits), rendered at --render_px and area-downsampled; meshes: completion/mesh_render.py
render_mesh (headlight shading x vertex colours). Missing or failing sources are skipped and logged, never fatal. A
video whose encode / sheet fails is logged (sources.json videos.<video>.error, rewritten after every video) without
stopping the other video; the script then exits 1.
Encoder: a static ffmpeg with libx264 (--ffmpeg), raw RGB frames on stdin -> H.264 yuv420p mp4.
--dry_run (CPU, login node): only the source discovery and the frame layout, nothing is loaded or written.
"""
import json
import math
import os
import re
import subprocess
import sys
from argparse import ArgumentParser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
sys.path.insert(0, BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'submodules'))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = ("/leonardo_work/IscrC_EditGS/envs_inpaint/voxhammer/lib/python3.10/site-packages/imageio_ffmpeg/binaries/"
          "ffmpeg-linux-x86_64-v9.0.2")
ELEVATIONS = (20.0, -30.0)
LOOP_CAPTION = {20.0: "from 20° above", -30.0: "from 30° below"}
VIDEO_TITLE = {"completed": "final object after each arm's merge with ours",
               "generators": "each generator alone, before any merge",
               "baselines": "generators fed with our renders vs the photo cut out by a mask"}
# gen7 (GLOSSARY.md): seven multi-view generators x input kinds; run dirs complete_gen7/<name>/k<k>/<method>_<tag>
G7_METHODS = {"rvg": "ReconViaGen v0.2", "rvg5": "ReconViaGen v0.5", "genia": "GenIA", "mvsam": "MV-SAM3D",
              "lascomp": "LaS-Comp", "uniforge": "UniForge3D", "gensfm": "GenSfM",
              "trellis": "compl6 reference, TRELLIS (VoxHammer + Union)"}  # trellis_p3: the compl6 Union arm, re-merged
G7_TAGS = {"p1": "photos + mask", "p2": "our renders", "p2o": "our renders + orbit views of our Gaussians",
           "p2mv": "our renders, all views", "p3": "our 3D inside the generator", "p3t": "our 3D, pinned in the generator's frame",
           "p3i": "our 3D, inversion start", "p3r": "our 3D, the authors' refinement", "p3d": "our depth instead of estimated depth",
           "p3s": "sparse structure from ReconViaGen v0.2 P3"}
# uniforge2_*: the implementation whose runs are on disk (not a model version); the compl6 reference stays last
G7_METHODS = {**{m: t for m, t in G7_METHODS.items() if m != "trellis"}, "uniforge2": "UniForge3D",
              "trellis": G7_METHODS["trellis"]}
# P3 titles per run dir: what "our 3D inside the generator" means differs per generator (owner reports, adapter docs)
G7_RUN_TITLES = {"rvg_p3it": "our voxels, inversion start in its own frame",
                 "rvg5_p3u": "structure = our voxels + its P2 where unseen",
                 "genia_p3": "our voxels, masked shape-latent inversion",
                 "genia_p3d": "our depth instead of estimated depth",
                 "mvsam_p3i": "our voxels held in the latent until t=0.5",
                 "lascomp_p3": "our observed points as the partial shape",
                 "uniforge2_p3": "our voxels pinned (two passes)",
                 "uniforge2_p3x": "our voxels pinned, its own copy of them removed",
                 "gensfm_p3": "our voxels pinned in the last 6 of 25 steps",
                 "trellis_p3": "best compl6 arm, merged again like gen7",
                 # gen7b (GLOSSARY.md): <run>z = the same generated Gaussians merged with union.py --seam_vox 0
                 "genia_p3id": "inversion + our depth",
                 "genia_p2z": "our renders, seam-0 merge",
                 "genia_p3z": "our voxels, masked inversion, seam-0 merge",
                 "genia_p3idz": "inversion + our depth, seam-0 merge",
                 "mvsam_p3iz": "our voxels held until t=0.5, seam-0 merge"}
G7_VIDEOS = ("gen7_p1", "gen7_p2", "gen7_p3")  # generators alone; "<video>_merged" = after the Union-style merge with ours
VIDEO_TITLE.update({"gen7_p1": "P1, generators fed with the photos cut out by the visible mask (alone, registered)",
                    "gen7_p2": "P2, generators fed with our renders of the object alone (alone, registered)",
                    "gen7_p3": "P3, generators that take our partial 3D (alone)",
                    "gen7_p1_merged": "P1 generators merged with ours (ours kept, generator only where unseen)",
                    "gen7_p2_merged": "P2 generators merged with ours (ours kept, generator only where unseen)",
                    "gen7_p3_merged": "P3 generators merged with ours (ours kept, generator only where unseen)"})
ALL_VIDEOS = ("completed", "generators", "baselines") + G7_VIDEOS + tuple(f"{v}_merged" for v in G7_VIDEOS)
TITLE_H, CAPTION_H = 40, 48
SHEET_AZ = 8  # contact sheet: azimuths per elevation


# ------------------------------------------------------------------------------------------------ discovery (CPU)
def latest_iteration(model_dir):
    """highest N with <model_dir>/point_cloud/iteration_N/point_cloud.ply, or None."""
    d = os.path.join(model_dir, "point_cloud")
    its = []
    if os.path.isdir(d):
        for e in os.listdir(d):
            m = re.fullmatch(r"iteration_(\d+)", e)
            if m and os.path.exists(os.path.join(d, e, "point_cloud.ply")):
                its.append(int(m.group(1)))
    return max(its) if its else None


def gw_model_status(model_dir):
    """(ply path, '') when model_dir is a GW model with labels.pt, else ('', why)."""
    it = latest_iteration(model_dir)
    if it is None:
        return "", f"no point_cloud/iteration_*/point_cloud.ply in {model_dir}"
    ply = os.path.join(model_dir, "point_cloud", f"iteration_{it}", "point_cloud.ply")
    if not os.path.exists(os.path.join(os.path.dirname(ply), "labels.pt")):
        return "", f"no labels.pt next to {ply}"
    return ply, ""


def norm_tag(tag):
    return tag if tag.startswith("t") else f"t{tag}"


def tag_words(tag):
    """t090 -> 't0 0.9'; t050_sm -> 't0 0.5 + strength map'; t070_s1 -> 't0 0.7, seed 1'."""
    m = re.fullmatch(r"t(\d{3})((?:_s\d+)?)((?:_.+)?)", norm_tag(tag))
    if not m:
        return tag
    words = f"t0 {int(m.group(1)) / 100:g}"
    if m.group(2):
        words += f", seed {m.group(2)[2:]}"
    variant = m.group(3)[1:] if m.group(3) else ""
    if variant:
        words += " + strength map" if variant == "sm" else f" + {variant}"
    return words


def slug(title):
    s = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
    return s or "panel"


def gen7_runs(g7, only=None):
    """complete_gen7/<name>/k<k> -> [(method key, variant, tag, run dir)] in G7_METHODS then G7_TAGS order. A run dir
    is <method>_<tag>; a digit after the method (uniforge2_p1: a second implementation's runs) is kept in the title.
    only: run-dir names to keep (--g7_runs: one chosen P3 variant per generator), None = every run."""
    runs = []
    for d in sorted(os.listdir(g7)) if os.path.isdir(g7) else []:
        m = re.fullmatch(r"([a-z]+?)(\d*)_(p\d[a-z]*)", d)
        if m is None or not os.path.isdir(os.path.join(g7, d)) or (only is not None and d not in only):
            continue
        key = m.group(1) + m.group(2) if m.group(1) + m.group(2) in G7_METHODS else m.group(1)
        variant = "" if key == m.group(1) + m.group(2) else m.group(2)
        if key in G7_METHODS:
            runs.append((key, variant, m.group(3), os.path.join(g7, d)))
    order = lambda r: (list(G7_METHODS).index(r[0]), r[1], list(G7_TAGS).index(r[2]) if r[2] in G7_TAGS else 99, r[2])  # noqa: E731
    return sorted(runs, key=order)


def discover(out_root, name, k, base_model, tags, rule, g7_only=None):
    """-> {video: (panels, skipped)}; panel = {title, kind (label | gs_model | gen_npz | gen_free_npz | mesh), path};
    skipped = [{title, why}]. Only file existence is checked here."""
    O = lambda *p: os.path.join(out_root, *p)  # noqa: E731
    gs, inv = O("completion", "complete_gs", name, f"k{k}"), O("completion", "complete_invert", name, f"k{k}")
    lsrm = O("completion", "complete_lsrm", name, f"k{k}", "gen", "gen_world.ply")
    base_ply, base_why = gw_model_status(base_model)
    ours = [("ours (observed + GW's hidden-side guess)", "label", base_ply, base_why)]

    def model(title, d):
        ply, why = gw_model_status(d)
        return title, "gs_model", ply, why

    def file(title, kind, p):
        return title, kind, (p if os.path.exists(p) else ""), ("" if os.path.exists(p) else f"missing {p}")

    completed = ours + [
        model("2a: TRELLIS + 3D pinned, merged", os.path.join(gs, "model")),
        model("2a no-empty: TRELLIS + 3D pinned without the empty-space rule, merged", os.path.join(gs, "model_noempty")),
        model("TRELLIS + 3D (VoxHammer), merged", O("completion", "complete_voxhammer", name, f"k{k}", "model")),
        model("Union: ours + TRELLIS", O("completion", "complete_union", name, f"k{k}", "model"))]
    completed += [model(f"2b inversion ({tag_words(t)}), merged ({rule})",
                        os.path.join(inv, norm_tag(t), f"model_{rule}")) for t in tags]
    completed += [file("Pixal3D, mesh merged with ours", "mesh", O("completion", "complete_mesh", name, f"k{k}", "mesh", f"completed_{k}.ply")),
                  file("LSRM generator only (LSRM has no merge with ours)", "mesh", lsrm)]
    vh = O("completion", "complete_voxhammer", name, f"k{k}", "splice", "gen_gs_all.npz")
    if not os.path.exists(vh):  # completion_compare.vh_gen_path's fallback
        vh_in = O("completion", "complete_voxhammer", name, f"k{k}", "merge_in", "gen_gs.npz")
        vh = vh_in if os.path.exists(vh_in) else vh
    generators = ours + [
        file("TRELLIS from our views only (registered)", "gen_free_npz", os.path.join(gs, "gen", "gen_gs_free.npz")),
        file("TRELLIS + our 3D pinned (2a generator)", "gen_npz", os.path.join(gs, "gen", "gen_gs.npz")),
        file("TRELLIS + 3D pinned, no empty-space rule (2a no-empty generator)", "gen_npz",
             os.path.join(gs, "gen", "gen_gs_noempty.npz")),
        file("TRELLIS + 3D (VoxHammer), all decoded Gaussians", "gen_npz", vh)]
    generators += [file(f"2b inversion ({tag_words(t)}), all decoded Gaussians", "gen_npz",
                        os.path.join(inv, norm_tag(t), "gen_gs_all.npz")) for t in tags]
    generators += [file("Pixal3D from our views", "mesh", O("completion", "complete_mesh", name, f"k{k}", "gen", "gen_world.ply")),
                   file("LSRM from our views", "mesh", lsrm)]
    # baselines: the same generators fed with the real photo cut out by a mask instead of our renders
    # (slurm/gw_complete.sh gs_free_base / mesh_gen_base, completion/cond_views.py: photo_sil, photo_vis)
    words = {"photo_sil": "photo x our silhouette", "photo_vis": "photo x visible mask"}
    baselines = ours + [file("TRELLIS from our renders (registered)", "gen_free_npz", os.path.join(gs, "gen", "gen_gs_free.npz"))]
    baselines += [file(f"TRELLIS from {words[c]} (registered)", "gen_free_npz", os.path.join(gs, "gen", f"gen_gs_free_{c}.npz"))
                  for c in ("photo_sil", "photo_vis")]
    baselines += [file("Pixal3D from our renders", "mesh", O("completion", "complete_mesh", name, f"k{k}", "gen", "gen_world.ply"))]
    baselines += [file(f"Pixal3D from {words[c]}", "mesh", O("completion", "complete_mesh", name, f"k{k}", f"gen_{c}", "gen_world.ply"))
                  for c in ("photo_sil", "photo_vis")]
    baselines += [file("LSRM from our renders", "mesh", lsrm)]
    g7 = {v: list(ours) for v in ALL_VIDEOS if v.startswith("gen7")}
    for key, variant, tag, d in gen7_runs(O("completion", "complete_gen7", name, f"k{k}"), g7_only):
        video = f"gen7_{tag[:2]}"
        if video not in g7:
            continue
        b = os.path.basename(d)
        what = G7_RUN_TITLES.get(b, G7_TAGS.get(tag, tag))
        sfx = {"cm": ", colours matched to ours",  # gen7c: <run>cm = <run> with one colour map to ours
               "pm": ", colours matched per material"}  # gen7d: <run>pm = one colour map per material (palette map)
        if b not in G7_RUN_TITLES and b[-2:] in sfx:
            what = G7_RUN_TITLES.get(b[:-2], G7_TAGS.get(tag[:-2], tag[:-2])) + sfx[b[-2:]]
        title = f"{G7_METHODS[key]}{' (v' + variant + ')' if variant else ''}: {what}"
        g7[video].append(file(title, "gen_npz", os.path.join(d, "gen_gs.npz")))
        g7[f"{video}_merged"].append(model(f"{title}, merged", os.path.join(d, "model")))
    out = {}
    for video, items in (("completed", completed), ("generators", generators), ("baselines", baselines), *g7.items()):
        panels = [{"title": t, "kind": kd, "path": p} for t, kd, p, why in items if p]
        skipped = [{"title": t, "why": why} for t, kd, p, why in items if not p]
        out[video] = (panels, skipped)
    return out


# ------------------------------------------------------------------------------------------------ layout (CPU)
def ceil16(x):
    return int(math.ceil(x / 16) * 16)


def grid_layout(n, cols=4, panel=360, title_h=TITLE_H, caption_h=CAPTION_H):
    """frame size (multiples of 16) and the top-left corner of each panel's cell (title band + panel); the last row
    is centred. -> {W, H, cols, rows, cells: [(x, y)]}."""
    cols = max(1, min(cols, n))
    rows = int(math.ceil(n / cols))
    cell_h = title_h + panel
    W, H = ceil16(cols * panel), ceil16(caption_h + rows * cell_h)
    x0 = (W - cols * panel) // 2
    cells = []
    for i in range(n):
        r, c = divmod(i, cols)
        in_row = min(cols, n - r * cols)
        shift = (cols - in_row) * panel // 2
        cells.append((x0 + shift + c * panel, caption_h + r * cell_h))
    return {"W": W, "H": H, "cols": cols, "rows": rows, "cells": cells, "panel": panel, "title_h": title_h,
            "caption_h": caption_h}


_FONTS = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _FONTS:
        names = ("DejaVuSans-Bold.ttf",) if bold else ("DejaVuSans.ttf",)
        f = None
        for d in ("/usr/share/fonts/dejavu", "/usr/share/fonts/truetype/dejavu"):
            for n in names:
                if os.path.exists(os.path.join(d, n)):
                    f = ImageFont.truetype(os.path.join(d, n), size)
                    break
            if f:
                break
        if f is None:
            try:
                f = ImageFont.truetype(names[0], size)
            except OSError:
                f = ImageFont.load_default(size=size)
        _FONTS[key] = f
    return _FONTS[key]


def wrap(draw, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=f) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def fit_text(draw, text, width, height, sizes=(17, 16, 15, 14, 13, 12, 11), max_lines=2):
    """largest font size whose greedy word wrap fits width x height in <= max_lines -> (font, lines)."""
    for s in sizes:
        f = font(s)
        lines = wrap(draw, text, f, width)
        if len(lines) <= max_lines and len(lines) * int(s * 1.2) <= height and \
                all(draw.textlength(ln, font=f) <= width for ln in lines):
            return f, lines
    f = font(sizes[-1])
    lines = wrap(draw, text, f, width)[:max_lines]
    while lines and draw.textlength(lines[-1] + "...", font=f) > width:
        lines[-1] = lines[-1][:-1]
    lines[-1] = lines[-1] + "..."
    return f, lines


def draw_lines(draw, box, text, colour=(25, 25, 30), sizes=(17, 16, 15, 14, 13, 12, 11), max_lines=2):
    """text centred in box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    f, lines = fit_text(draw, text, x1 - x0 - 12, y1 - y0 - 2, sizes, max_lines)
    lh = int(f.size * 1.2)
    y = y0 + (y1 - y0 - lh * len(lines)) // 2
    for ln in lines:
        draw.text(((x0 + x1 - draw.textlength(ln, font=f)) / 2, y), ln, fill=colour, font=f)
        y += lh


def frame_background(layout, titles, caption):
    """static part of every frame: white canvas, caption band, title bands, cell borders (PIL image)."""
    im = Image.new("RGB", (layout["W"], layout["H"]), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, layout["W"] - 1, layout["caption_h"] - 1], fill=(236, 238, 242))
    draw_lines(d, (0, 0, layout["W"], layout["caption_h"]), caption, sizes=(22, 20, 18, 16), max_lines=1)
    P, T = layout["panel"], layout["title_h"]
    for (x, y), t in zip(layout["cells"], titles):
        draw_lines(d, (x, y, x + P, y + T), t)
        d.line([x, y + T - 1, x + P - 1, y + T - 1], fill=(225, 225, 228))
        d.rectangle([x, y, x + P - 1, y + T + P - 1], outline=(215, 215, 220))
    return im


def compose(layout, backgrounds, panels, i, n_loop):
    """frame i: the loop's background with every panel's frame i pasted below its title band (uint8 H x W x 3)."""
    bg = backgrounds[min(i // n_loop, len(backgrounds) - 1)]
    out = np.array(bg)
    P, T = layout["panel"], layout["title_h"]
    for (x, y), frames in zip(layout["cells"], panels):
        out[y + T:y + T + P, x + 1:x + P - 1] = frames[i][:, 1:P - 1]  # keep the 1 px cell border
    return out


def captions(video, name, k, elevations=ELEVATIONS):
    return [f"{name} k{k}: {VIDEO_TITLE[video]}  |  {LOOP_CAPTION.get(el, f'elevation {el:+g} deg')}"
            for el in elevations]


def sheet_idx(n_loop):
    """the SHEET_AZ frame indices (within one loop) of the contact sheet; floor, so always < n_loop (a short
    --frames repeats frames instead of reading into the next loop)."""
    return [j * n_loop // SHEET_AZ for j in range(SHEET_AZ)]


def contact_sheet(titles, panels, n_loop, thumb=200, label_w=250, elevations=ELEVATIONS, head_h=36):
    """rows: every panel x every elevation (titled 'arm / from ...'); columns: SHEET_AZ azimuths (titled)."""
    idx = sheet_idx(n_loop)
    n_rows = len(panels) * len(elevations)
    im = Image.new("RGB", (label_w + SHEET_AZ * thumb, head_h + n_rows * thumb), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for j, f in enumerate(idx):
        draw_lines(d, (label_w + j * thumb, 0, label_w + (j + 1) * thumb, head_h),
                   f"azimuth {round(360 * f / n_loop)}°", max_lines=1)
    r = 0
    for t, frames in zip(titles, panels):
        for e, el in enumerate(elevations):
            y = head_h + r * thumb
            draw_lines(d, (0, y, label_w, y + thumb), f"{t} / {LOOP_CAPTION.get(el, el)}",
                       sizes=(15, 14, 13, 12, 11), max_lines=6)
            for j, f in enumerate(idx):
                im.paste(Image.fromarray(frames[e * n_loop + f]).resize((thumb, thumb), Image.LANCZOS),
                         (label_w + j * thumb, y))
                d.rectangle([label_w + j * thumb, y, label_w + (j + 1) * thumb - 1, y + thumb - 1],
                            outline=(215, 215, 220))
            r += 1
    return im


def encode(frames_iter, size, path, fps, ffmpeg):
    """raw RGB frames on stdin -> H.264 yuv420p mp4 (written to <path>.part.mp4, renamed when ffmpeg succeeds)."""
    w, h = size
    assert w % 16 == 0 and h % 16 == 0, (w, h)
    tmp = path[:-4] + ".part.mp4"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n, ok = 0, False
    try:
        try:
            for fr in frames_iter:
                assert fr.shape == (h, w, 3) and fr.dtype == np.uint8, fr.shape
                proc.stdin.write(np.ascontiguousarray(fr).tobytes())
                n += 1
        except BrokenPipeError:  # ffmpeg died: its return code (below) is the error worth raising
            pass
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}) for {path} after {n} frames")
        os.replace(tmp, path)
        ok = True
    finally:  # any failure (ffmpeg, a bad frame): no stray .part.mp4
        if not ok and os.path.exists(tmp):
            os.remove(tmp)
    print(f"[video] {path}: {n} frames, {w}x{h}, {fps} fps", flush=True)
    return n


def write_video(out_dir, video, titles, panels, name, k, a):
    """mp4 + poster + contact sheet + the sheet views per panel."""
    n_loop = a.frames
    layout = grid_layout(len(panels), a.cols, a.panel_px)
    bgs = [frame_background(layout, titles, c) for c in captions(video, name, k)]
    n_total = n_loop * len(ELEVATIONS)
    mp4 = os.path.join(out_dir, f"{video}.mp4")
    encode((compose(layout, bgs, panels, i, n_loop) for i in range(n_total)), (layout["W"], layout["H"]), mp4,
           a.fps, a.ffmpeg)
    Image.fromarray(compose(layout, bgs, panels, 0, n_loop)).save(os.path.join(out_dir, f"{video}.jpg"), quality=92)
    contact_sheet(titles, panels, n_loop, a.sheet_px).save(os.path.join(out_dir, f"{video}_sheet.jpg"), quality=90)
    for t, frames in zip(titles, panels):
        d = os.path.join(out_dir, f"{video}_panels", slug(t))
        os.makedirs(d, exist_ok=True)
        for e, el in enumerate(ELEVATIONS):
            for f in sheet_idx(n_loop):
                Image.fromarray(frames[e * n_loop + f]).save(
                    os.path.join(d, f"el{int(el):+03d}_az{round(360 * f / n_loop):03d}.png"))
    return layout


# ------------------------------------------------------------------------------------------------ arguments
def add_args(parser):
    parser.add_argument("--label", type=int, required=True)
    parser.add_argument("--name", required=True,
                        help="completion output name (output/completion/complete*/<name>/k<k>), e.g. mip360_kitchen_final")
    parser.add_argument("--prep", default="", help="default output/completion/complete/<name>/k<k>/prep")
    parser.add_argument("--out", default="", help="default output/completion/complete_compare/<name>/k<k>/videos")
    parser.add_argument("--out_root", default=os.path.join(ROOT_DIR, "output"), help="where the arm folders are")
    parser.add_argument("--tags", nargs="*", default=["t090", "t050_sm"],
                        help="2b-invert tags, one panel each (complete_invert/<name>/k<k>/<tag>); missing = skipped")
    parser.add_argument("--invert_rule", default="notknown", choices=("notknown", "unknown"),
                        help="2b-invert merged model: t<tag>/model_<rule>")
    parser.add_argument("--videos", nargs="+", default=["completed", "generators"], choices=ALL_VIDEOS)
    parser.add_argument("--g7_runs", nargs="+", default=None,
                        help="gen7 videos: only these run dirs (rvg_p3t genia_p3d ...); default every <method>_<tag>")
    parser.add_argument("--filter_cap", type=float, default=None,
                        help="generator-alone panels: completion_gs.py --filter_cap (0.25 = thin generated Gaussians "
                             "keep their opacity; default: no cap, the compl6 videos' look)")
    parser.add_argument("--frames", type=int, default=72, help="frames per loop (two loops: +20 and -30 deg)")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--panel_px", type=int, default=360)
    parser.add_argument("--render_px", type=int, default=720, help="render size, area-downsampled to --panel_px")
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--sheet_px", type=int, default=200, help="contact-sheet thumbnail size")
    parser.add_argument("--ffmpeg", default=FFMPEG)
    parser.add_argument("--no_register", action="store_true",
                        help="views-only TRELLIS where its yaw search put it (completion_compare.py --no_register)")
    parser.add_argument("--dry_run", action="store_true",
                        help="CPU: print the discovered panels and the frame layout, load and write nothing")


def resolve_paths(args, model_path):
    k = args.label
    prep = args.prep or os.path.join(args.out_root, "completion", "complete", args.name, f"k{k}", "prep")
    out = args.out or os.path.join(args.out_root, "completion", "complete_compare", args.name, f"k{k}", "videos")
    return prep, out, discover(args.out_root, args.name, k, model_path, args.tags, args.invert_rule, args.g7_runs)


def report(found, a):
    for video, (panels, skipped) in found.items():
        if video not in a.videos:
            continue
        lay = grid_layout(len(panels), a.cols, a.panel_px) if panels else None
        size = f"{lay['W']}x{lay['H']}, {lay['rows']} rows" if lay else "no panel"
        print(f"[{video}] {len(panels)} panels ({size}), {a.frames * len(ELEVATIONS)} frames at {a.fps} fps")
        for p in panels:
            print(f"    + {p['title']}  [{p['kind']}] {os.path.relpath(p['path'], ROOT_DIR)}")
        for s in skipped:
            print(f"    - SKIP {s['title']}: {s['why']}")


# ------------------------------------------------------------------------------------------------ GPU
def main():
    if "--dry_run" in sys.argv:  # no torch / CUDA imports: runs on the login node
        p = ArgumentParser("completion_videos --dry_run")
        p.add_argument("-m", "--model_path", required=True)
        p.add_argument("--iteration", type=int, default=-1)
        add_args(p)
        a, _ = p.parse_known_args()
        prep, out, found = resolve_paths(a, os.path.abspath(a.model_path))
        print(f"[dry_run] prep {prep} ({'ok' if os.path.exists(os.path.join(prep, 'object.json')) else 'MISSING'}), "
              f"out {out}")
        report(found, a)
        return
    run()


def run():
    import torch
    import torch.nn.functional as F
    from types import SimpleNamespace

    from beags.common import load_model, parse_args
    from completion.frame import ObjectFrame, register_gen_to_observed
    from completion.gw_utils import PARAMS, orbit_cameras, sh0_to_rgb
    from completion_gs import append_generated
    from gaussian_renderer.beags_api import render_labels
    from scene import GaussianModel

    dataset, pipe, opt, a = parse_args("compl6 videos: every completion arm on one orbit", add_args)
    k = a.label
    prep, out_dir, found = resolve_paths(a, os.path.abspath(dataset.model_path))
    report(found, a)
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))  # no prep, no orbit: the only fatal error
    os.makedirs(out_dir, exist_ok=True)
    torch.set_grad_enabled(False)

    scene, gaussians = load_model(dataset, a.iteration, with_labels=True)
    train = list(scene.getTrainCameras())
    fov = min(train[0].FoVx, train[0].FoVy)
    ref = SimpleNamespace(image_width=a.render_px, image_height=a.render_px, FoVx=fov, FoVy=fov)  # square panels
    cams = orbit_cameras(frame, ref, train, n=a.frames, elevations=ELEVATIONS)  # orbit_cameras' layout, n per loop
    white = torch.ones(3, device="cuda")

    def to_panel(img):  # (3, R, R) float [0, 1] on cuda -> (P, P, 3) uint8
        if img.shape[-1] != a.panel_px:
            img = F.interpolate(img[None], size=(a.panel_px, a.panel_px), mode="area")[0]
        return (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()

    def gs_frames(g, mask):
        return np.stack([to_panel(render_labels(cam, g, pipe, white, mask=mask)["render"]) for _, cam in cams])

    ctx = None

    def mesh_frames(path):
        nonlocal ctx
        import nvdiffrast.torch as dr
        import trimesh
        from completion.mesh_render import render_mesh
        from completion_compare import minicam_w2c_K
        mesh = trimesh.load(path, process=False)
        if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
            raise ValueError(f"{path}: no faces")
        ctx = ctx or dr.RasterizeCudaContext()
        out = []
        for _, cam in cams:
            img = render_mesh(ctx, mesh, *minicam_w2c_K(cam), colour=True, bg=1.0)
            out.append(to_panel(torch.from_numpy(np.ascontiguousarray(img)).float().cuda().permute(2, 0, 1)))
        return np.stack(out)

    def load_gw(ply):  # a merged model dir (completion_gs.py save_model): Gaussians + labels.pt, no cameras
        g = GaussianModel(dataset.sh_degree, use_radegs_densification=True,
                          use_unbounded_opacity=dataset.use_unbounded_opacity)
        g.load_ply(ply)
        if g.labels is None:
            raise ValueError(f"{ply}: no labels")
        g.init_culling(1)
        g.max_radii2D = torch.zeros(g.get_xyz.shape[0], device="cuda")
        return g

    # base model: ours, and the generators appended one at a time (completion_compare.py's way)
    obj_idx = torch.nonzero(gaussians.labels == k).squeeze(1)
    obj_xyz = gaussians.get_xyz[obj_idx].detach().double().cpu().numpy()
    n_base = gaussians._xyz.shape[0]
    seen = torch.load(os.path.join(prep, "seen.pt"))
    obs_xyz = None
    if seen["observed"].shape[0] == n_base:
        obs_xyz = gaussians.get_xyz[seen["observed"].cuda()].detach().double().cpu().numpy()
    cache, log = {}, {v: {"panels": [], "skipped": list(found[v][1])} for v in a.videos}
    base_filter = gaussians.filter_3D.clone() if isinstance(getattr(gaussians, "filter_3D", None), torch.Tensor) \
        else None

    def restore_base():
        """drops every row past n_base by index (appended rows are at the end: obj_idx stays valid), per tensor, so
        a half-done append_rows (some tensors grown, some not) is undone too; puts back the base 3D filter."""
        for name in PARAMS:
            t = getattr(gaussians, name, None)
            if isinstance(t, torch.Tensor) and t.dim() > 0 and t.shape[0] > n_base:
                setattr(gaussians, name, torch.nn.Parameter(t.detach()[:n_base].clone(), requires_grad=t.requires_grad))
        if base_filter is not None:
            gaussians.filter_3D = base_filter.clone()
        for name, t in gaussians.extras.items():
            if t.shape[0] > n_base:
                gaussians.extras[name] = t[:n_base]
        assert gaussians._xyz.shape[0] == n_base and gaussians.labels.shape[0] == n_base

    def frames_for(p):
        key = (p["kind"], os.path.abspath(p["path"]))
        if key in cache:
            return cache[key]
        if p["kind"] == "label":
            fr = gs_frames(gaussians, gaussians.labels == k)
        elif p["kind"] == "mesh":
            fr = mesh_frames(p["path"])
        elif p["kind"] in ("gen_npz", "gen_free_npz"):
            g = dict(np.load(p["path"]))
            note = ""
            if p["kind"] == "gen_free_npz" and not a.no_register:
                if obs_xyz is None:
                    raise ValueError("prep seen.pt was made on another model: cannot register")
                g, reg = register_gen_to_observed(g, frame, obs_xyz)
                note = f"scale {reg['scale']:.3f}, yaw {reg['yaw']:.1f} deg, trimmed error {reg['err']:.4f}"
                print(f"[REG] {p['path']}: {note}", flush=True)
            lab = 10_000
            try:
                append_generated(gaussians, g["xyz"], g["scale"], g["rotation"], g["opacity"],
                                 np.clip(sh0_to_rgb(g["f_dc"]), 0, 1), obj_idx, obj_xyz, train, lab, a.filter_cap)
                fr = gs_frames(gaussians, gaussians.labels == lab)
            finally:  # back to the base rows even when the append failed half way (they still carry the parent label)
                restore_base()
            if note:
                p["registration"] = note
        elif p["kind"] == "gs_model":
            g = load_gw(p["path"])
            try:
                fr = gs_frames(g, g.labels == k)
            finally:
                del g
                torch.cuda.empty_cache()
        else:
            raise ValueError(p["kind"])
        cache[key] = fr
        return fr

    def write_sources():
        with open(os.path.join(out_dir, "sources.json"), "w") as f:
            json.dump({"name": a.name, "label": k, "model": os.path.abspath(dataset.model_path),
                       "prep": os.path.abspath(prep),
                       "orbit": {"frames_per_loop": a.frames, "elevations": list(ELEVATIONS), "render_px": a.render_px,
                                 "panel_px": a.panel_px}, "videos": log}, f, indent=1)

    gen_videos = [v for v in ("generators", "baselines") + G7_VIDEOS if v in a.videos]  # first: they use the base model
    for video in gen_videos + [v for v in ALL_VIDEOS if v in a.videos and v not in gen_videos]:
        titles, panels = [], []
        for p in found[video][0]:
            try:
                fr = frames_for(p)
            except Exception as e:  # noqa: BLE001  never crash the whole object for one source
                print(f"[SKIP] {video} / {p['title']}: {type(e).__name__}: {e}", flush=True)
                log[video]["skipped"].append({"title": p["title"], "why": f"{type(e).__name__}: {e}"})
                torch.cuda.empty_cache()
                continue
            titles.append(p["title"])
            panels.append(fr)
            log[video]["panels"].append(dict(p))
            print(f"[INFO] {video} / {p['title']}: {len(fr)} frames", flush=True)
        if video.startswith("gen7") or video == "baselines" or (video == "generators" and "baselines" not in a.videos):
            # gen7 panels are never shared between videos; else: the last compl6 generator video is done
            for key in [c for c in cache if c[0] not in ("label", "mesh")]:
                cache.pop(key)
        if not panels:
            print(f"[WARN] {video}: no panel, no video", flush=True)
            write_sources()
            continue
        try:
            lay = write_video(out_dir, video, titles, panels, a.name, k, a)
            log[video].update(size=[lay["W"], lay["H"]], frames=len(panels[0]), fps=a.fps)
        except Exception as e:  # noqa: BLE001  a failed encode / sheet costs this video, not the other one
            log[video]["error"] = f"{type(e).__name__}: {e}"
            print(f"[ERROR] {video}: {log[video]['error']}", flush=True)
            part = os.path.join(out_dir, f"{video}.part.mp4")
            if os.path.exists(part):
                os.remove(part)
        write_sources()  # after every video: a later crash keeps what is already done
    for s in sum((log[v]["skipped"] for v in log), []):
        print(f"[SKIPPED] {s['title']}: {s['why']}")
    print(f"[INFO] -> {out_dir}")
    failed = [v for v in log if "error" in log[v]]
    if failed:  # everything else is written; the non-zero exit makes compl6_videos.sh list the object as failed
        print(f"[FAIL] videos not written: {', '.join(failed)} (sources.json has the error)", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
