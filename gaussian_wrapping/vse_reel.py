"""Showcase-reel renders: saved VSE states rendered along the smoke orbit path, one mp4 per state plus optional
side-by-side comparison mp4s. Rendering only - captions and the final assembly happen later on the CPU.

    python gaussian_wrapping/vse_reel.py orbit -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \
        --key_path output/editing/vace/mip360_kitchen/smoke/path.json \
        --states "fv0=output/editing/fv/mip360_kitchen/fv0/state.pt,fv5_c1=..." \
        --pairs "fv0|fv5_c1" --out output/figures/reel/mip360_kitchen/main --stride 2
    (GPU; slurm/reel.sh runs ONE such call on the debug QoS.)

The orbit cameras are rebuilt deterministically from --key_path exactly as vse_consolidate.orbit_cams_and_teachers
does (vg.make_camera on path.json's w2c frames, uid 23000 + k), every --stride-th of the path's frames. Each state
(vse_s2.save_state format) is loaded with vse_s2.load_state on the light vse_fewview ctx (no teacher - enough for
pure rendering), so -m / --iteration MUST name the model the state was fitted from (e.g. the G5 smoke state needs
output/recon/gw_beags_final/mip360_kitchen/beags at 33000, not the main edit model); nothing here is tied to one
model dir. Missing state files, a missing path.json and unknown pair labels are refused loudly before any GPU work.

Writes, in --out:
    <label>/%05d.png          every rendered frame of that state (frame i = path frame ids[i])
    <label>.mp4               that state's orbit video (libx264 yuv420p, the compose_videos encoder)
    sbs_<a>_vs_<b>.mp4        per --pairs "a|b" entry: a | b side by side with a title bar naming left / right
    reel.json                 what was rendered (model, iteration, states, frame ids, size)
"""
import json
import os
import re
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
from PIL import Image, ImageDraw

from compose_videos import FFMPEG, encode, font

BAR_H = 36          # side-by-side title-bar height (px)
LABEL_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def log(msg):
    print(f"[vse_reel] {msg} [{time.strftime('%H:%M:%S')}]", flush=True)


def add_args(parser):
    # the ctx flags are the few vse_fewview.make_fv_ctx actually reads (s1.add_args would collide on --out)
    parser.add_argument("cmd", choices=["orbit"], help="subcommand (only 'orbit' for now)")
    parser.add_argument("--key_path", default="output/editing/vace/mip360_kitchen/smoke/path.json",
                        help="orbit path.json (the smoke orbit: 260 frames, frame 0 = the key K0)")
    parser.add_argument("--key_index", type=int, default=0, help="which path frame is K0 (ctx building only)")
    parser.add_argument("--states", required=True,
                        help='comma list "label=path/to/state.pt"; each label becomes <out>/<label>/ + <label>.mp4')
    parser.add_argument("--pairs", default="",
                        help='comma list "a|b": writes <out>/sbs_<a>_vs_<b>.mp4 (a left, b right); labels must be '
                             "in --states")
    parser.add_argument("--out", required=True, help="output dir (output/figures/reel/<scene>/<tag>)")
    parser.add_argument("--stride", type=int, default=2, help="every n-th path frame")
    parser.add_argument("--size", default="", help="render size WxH (default: the path.json size)")
    parser.add_argument("--fps", type=int, default=16)
    # ctx flags (vse_s2.make_ctx(teacher=False) -> vse_s1.build_cameras + init_ctx + make_fv_ctx), s1 defaults
    parser.add_argument("--teacher_scale", type=float, default=1.0)
    parser.add_argument("--ft_dc_lr", type=float, default=0.0013)
    parser.add_argument("--heldout_every", type=int, default=8)
    parser.add_argument("--n_probes", type=int, default=32)
    parser.add_argument("--probe_seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)


# ====================================================================== pure helpers (CPU, tests/test_reel.py)
def parse_states(spec):
    """'a=path1,b=path2' -> ordered {label: path}. Loud refusals: empty spec, an item without '=', an empty label or
    path, a label unsafe for file names, a duplicate label."""
    out = {}
    items = [s.strip() for s in str(spec or "").split(",") if s.strip()]
    if not items:
        raise SystemExit("[vse_reel] --states is empty: give 'label=path/to/state.pt,label2=...' - refusing")
    for it in items:
        if "=" not in it:
            raise SystemExit(f"[vse_reel] --states item {it!r} has no '=': use label=path/to/state.pt - refusing")
        lab, path = (x.strip() for x in it.split("=", 1))
        if not lab or not path:
            raise SystemExit(f"[vse_reel] --states item {it!r}: empty label or path - refusing")
        if not LABEL_RE.match(lab):
            raise SystemExit(f"[vse_reel] state label {lab!r}: letters / digits / _ / - only (it names "
                             f"<out>/<label>/ and <label>.mp4) - refusing")
        if lab in out:
            raise SystemExit(f"[vse_reel] duplicate state label {lab!r} - refusing")
        out[lab] = path
    return out


def parse_pairs(spec, labels):
    """'a|b,c|d' -> [(a, b), (c, d)]. Loud refusals: an item that is not exactly 'left|right', a label not in
    --states, a pair of one label with itself. '' -> []."""
    labels = set(labels)
    pairs = []
    for it in (s.strip() for s in str(spec or "").split(",") if s.strip()):
        parts = [x.strip() for x in it.split("|")]
        if len(parts) != 2 or not all(parts):
            raise SystemExit(f"[vse_reel] --pairs item {it!r}: use 'left|right' - refusing")
        a, b = parts
        for lab in (a, b):
            if lab not in labels:
                raise SystemExit(f"[vse_reel] --pairs label {lab!r} is not in --states "
                                 f"({sorted(labels)}) - refusing")
        if a == b:
            raise SystemExit(f"[vse_reel] --pairs item {it!r} compares {a!r} with itself - refusing")
        pairs.append((a, b))
    return pairs


def orbit_poses(p, stride):
    """The orbit poses rebuilt deterministically from a loaded path.json dict, every stride-th frame (the same
    construction as vse_consolidate.orbit_cams_and_teachers / vse_video.orbit_video, as (id, w2c) instead of
    cameras so it is CPU-testable). -> (ids, [np.float64 (4, 4) w2c]). Loud refusals: stride < 1, missing keys,
    an empty frame list, a frame without w2c."""
    if int(stride) < 1:
        raise SystemExit(f"[vse_reel] --stride {stride} must be >= 1 - refusing")
    for k in ("frames", "fovx", "fovy", "width", "height"):
        if k not in p:
            raise SystemExit(f"[vse_reel] path.json has no {k!r} key - not an orbit path - refusing")
    n = len(p["frames"])
    if n == 0:
        raise SystemExit("[vse_reel] path.json has 0 frames - refusing")
    ids = list(range(0, n, int(stride)))
    w2cs = []
    for k in ids:
        f = p["frames"][k]
        if "w2c" not in f:
            raise SystemExit(f"[vse_reel] path frame {k} has no w2c - refusing")
        w2cs.append(np.asarray(f["w2c"], dtype=np.float64))
    return ids, w2cs


def parse_size(spec):
    """'WxH' -> (W, H); '' -> None. Loud refusal on anything else."""
    s = str(spec or "").strip()
    if not s:
        return None
    m = re.match(r"^(\d+)x(\d+)$", s)
    if not m:
        raise SystemExit(f"[vse_reel] --size {spec!r}: use WxH, e.g. 768x512 - refusing")
    return int(m.group(1)), int(m.group(2))


def sbs_frame(left, right, left_title, right_title, f=None):
    """left | right side by side under a white title bar; each column's title (what it shows) sits over its own
    half, a 2 px divider between the halves. Refuses mismatched frame sizes loudly."""
    if left.size != right.size:
        raise SystemExit(f"[vse_reel] side-by-side frames differ in size: {left.size} vs {right.size} - refusing")
    w, h = left.size
    fnt = f or font(max(14, w // 32))
    canvas = Image.new("RGB", (2 * w, h + BAR_H), (255, 255, 255))
    canvas.paste(left, (0, BAR_H))
    canvas.paste(right, (w, BAR_H))
    d = ImageDraw.Draw(canvas)
    d.text((6, 8), left_title, fill=(0, 0, 0), font=fnt)
    d.text((w + 6, 8), right_title, fill=(0, 0, 0), font=fnt)
    d.rectangle([w - 1, 0, w, h + BAR_H], fill=(0, 0, 0))
    return canvas


# ====================================================================== GPU subcommand
def check_inputs(args):
    """Every loud refusal before any GPU work: the states parse + exist, the pairs parse, the path parses with the
    stride, the size parses. -> (states, pairs, path dict, ids, w2cs, size)."""
    states = parse_states(args.states)
    pairs = parse_pairs(args.pairs, list(states))
    missing = [f"  {lab} = {path}" for lab, path in states.items()
               if path != "G0" and not os.path.exists(path)]   # 'G0' = the unedited base model pseudo-state
    if missing:
        raise SystemExit("[vse_reel] missing state file(s):\n" + "\n".join(missing) + "\n- refusing (nothing rendered)")
    if not os.path.exists(args.key_path):
        raise SystemExit(f"[vse_reel] --key_path {args.key_path} missing - refusing")
    p = json.load(open(args.key_path))
    ids, w2cs = orbit_poses(p, args.stride)
    size = parse_size(args.size) or (int(p["width"]), int(p["height"]))
    return states, pairs, p, ids, w2cs, size


def png_frames(d, n):
    """Generator over <d>/%05d.png as PIL RGB (the per-state frames written by cmd_orbit)."""
    for i in range(n):
        yield Image.open(os.path.join(d, f"{i:05d}.png")).convert("RGB")


def cmd_orbit(dataset, pipe, opt, args):
    import torch
    import vse_s2 as s2
    from beags import vse_geom as vg
    from vse_fewview import make_fv_ctx
    states, pairs, p, ids, w2cs, (W, H) = check_inputs(args)
    if (W, H) != (int(p["width"]), int(p["height"])):
        log(f"WARNING: rendering at {W}x{H} instead of the path's {p['width']}x{p['height']} (FoV unchanged: a "
            f"different aspect ratio stretches)")
    os.makedirs(args.out, exist_ok=True)
    log(f"{len(states)} state(s) {list(states)}, {len(ids)}/{len(p['frames'])} path frames (stride {args.stride}), "
        f"{W}x{H}, {len(pairs)} pair(s) -> {args.out}")
    ctx = make_fv_ctx(dataset, pipe, opt, args)        # no teacher: cameras + G0 only, enough for load_state + render
    cams = [vg.make_camera(w2c, p["fovx"], p["fovy"], W, H, f"orbit/{k:03d}", 23000 + k)
            for k, w2c in zip(ids, w2cs)]
    for lab, path in states.items():
        t0 = time.time()
        if path == "G0":                       # pseudo-state: render the UNEDITED base model (ctx.g0) itself -
            g = ctx.g0                         # the "before" column of the before/after panel
        else:
            g, _, _ = s2.load_state(ctx, path)
        fdir = os.path.join(args.out, lab)
        os.makedirs(fdir, exist_ok=True)
        with torch.no_grad():
            for i, cam in enumerate(cams):
                rgb, _, _ = s2.render_np(cam, g, ctx.pipe)
                s2.save_png(os.path.join(fdir, f"{i:05d}.png"), rgb)
        encode(png_frames(fdir, len(cams)), (W, H), os.path.join(args.out, f"{lab}.mp4"), args.fps, FFMPEG)
        log(f"{lab}: {len(cams)} frames ({g._xyz.shape[0]} rows, {path}) in {time.time() - t0:.0f} s")
        if path != "G0":
            del g
        torch.cuda.empty_cache()
    for a, b in pairs:
        frames = (sbs_frame(fa, fb, f"left: {a}", f"right: {b}")
                  for fa, fb in zip(png_frames(os.path.join(args.out, a), len(cams)),
                                    png_frames(os.path.join(args.out, b), len(cams))))
        encode(frames, (2 * W, H + BAR_H), os.path.join(args.out, f"sbs_{a}_vs_{b}.mp4"), args.fps, FFMPEG)
    with open(os.path.join(args.out, "reel.json"), "w") as f:
        json.dump({"model": dataset.model_path, "iteration": int(args.iteration), "key_path": args.key_path,
                   "stride": int(args.stride), "frame_ids": ids, "size": [W, H], "fps": int(args.fps),
                   "states": {k: os.path.abspath(v) for k, v in states.items()},
                   "pairs": [list(x) for x in pairs]}, f, indent=1)


def main():
    from beags.common import parse_args
    dataset, pipe, opt, args = parse_args("Showcase reel renders (orbit videos per saved state)", add_args)
    t0 = time.time()
    cmd_orbit(dataset, pipe, opt, args)
    log(f"done in {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
