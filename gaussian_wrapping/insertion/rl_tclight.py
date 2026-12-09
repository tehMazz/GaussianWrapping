"""RL-B3 (relighting study, docs/handoff/HANDOFF_RELIGHT.md): TC-Light relights the clip from a text prompt.

    # GW env, CPU: copy the clip's start renders and write TC-Light's config
    python gaussian_wrapping/insertion/rl_tclight.py prep --clip <clip> --name tcl_<look> --prompt "<lighting>"
    # TC-Light env (/leonardo_work/IscrC_EditGS/si_envs/tc_light), GPU, run from its source folder:
    cd /leonardo_work/IscrC_EditGS/si_envs/tc_light/src && ../venv/bin/python run.py --config <clip>/req/tcl_<look>/tclight.yaml
    # GW env, CPU: bring its frames back to the clip's size and layout
    python gaussian_wrapping/insertion/rl_tclight.py collect --clip <clip> --name tcl_<look>

TC-Light (Linketic/TC-Light, NeurIPS 2025) = IC-Light (SD 1.5) on every frame with shared attention, then an
optimisation that makes the frames agree along the optical flow. Input: a video and a text prompt. No key frame, no
depth. The authors say it cannot do night or hard shadows.
prep writes <clip>/req/<name>/{input/%05d.png, tclight.yaml}: TC-Light saves its optical flow next to its input, so it
gets its own copy of the frames. It runs at --scale x the clip size (default 1.25: 1040x600; the authors ask for
more than 512 px), collect resizes back.
collect writes <clip>/gen/<name>/{frames/%05d.png, grid.jpg, stats.json}: the layout of the VACE clips, so
rl_eval.py weights and rl_fit.py --mode B take it as it is.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402

TCL = "/leonardo_work/IscrC_EditGS/si_envs/tc_light"


def scaled_size(w, h, scale):
    """clip size -> TC-Light size: scaled and rounded to multiples of 8."""
    return int(round(w * scale / 8)) * 8, int(round(h * scale / 8)) * 8


def config_text(req, w, h, prompt, alpha, seed):
    """the yaml TC-Light reads (run from its source folder, so base_config is relative to it)."""
    return (f'work_dir: "{req}/work"\n'
            f'data:\n  scene_type: "video"\n  rgb_path: "{req}/input"\n  height: {h}\n  width: {w}\n  fps: 16\n'
            f'generation:\n  alpha_t: {alpha}\n  frame_range: [0, -1, 1]\n  save_frame: true\n'
            f'  prompt:\n    edit: {json.dumps(prompt)}\n'
            f'seed: {seed}\nenable_xformers_memory_efficient_attention: false\n'
            f'base_config: configs/tclight_default.yaml\n')


def cmd_prep(a):
    req = os.path.abspath(os.path.join(a.clip, "req", a.name))
    src = sorted(glob.glob(os.path.join(a.clip, "rgb", "*.png")))
    assert src, f"no frames in {a.clip}/rgb"
    for sub in ("input", "work"):   # a fresh run: TC-Light's flow cache and old results belong to the old frames
        shutil.rmtree(os.path.join(req, sub), ignore_errors=True)
    os.makedirs(os.path.join(req, "input"))
    for f in src:
        shutil.copyfile(f, os.path.join(req, "input", os.path.basename(f)))
    h0, w0 = C.load_rgb(src[0]).shape[:2]
    w, h = scaled_size(w0, h0, a.scale)
    open(os.path.join(req, "tclight.yaml"), "w").write(config_text(req, w, h, a.prompt, a.alpha, a.seed))
    C.json_dump({"prompt": a.prompt, "frames": len(src), "width": w, "height": h, "clip_width": w0,
                 "clip_height": h0, "alpha_t": a.alpha, "seed": a.seed}, os.path.join(req, "request.json"))
    C.log(f"wrote {req}: {len(src)} frames, TC-Light size {w}x{h}")


def cmd_collect(a):
    req = os.path.abspath(os.path.join(a.clip, "req", a.name))
    R = json.load(open(os.path.join(req, "request.json")))
    runs = sorted(glob.glob(os.path.join(req, "work", "*_edit")))   # TC-Light names the folder after its settings
    assert len(runs) == 1, f"expected one result folder in {req}/work, found {runs}"
    run = runs[0]
    got = sorted(glob.glob(os.path.join(run, "frames", "*.png")))
    assert len(got) == R["frames"], f"{run}/frames has {len(got)} frames, expected {R['frames']}"
    out = os.path.join(a.clip, "gen", a.name)
    size = (R["clip_width"], R["clip_height"])
    rows = []
    for k, f in enumerate(got):
        im = C.load_rgb(f, size)
        C.save_png(os.path.join(out, "frames", f"{k:05d}.png"), im)
        if k % 10 == 0:
            rows.append(([C.load_rgb(os.path.join(a.clip, "rgb", f"{k:05d}.png")), im], f"frame {k}"))
    C.titled_grid([r for r, _ in rows], ["start render (input)", "TC-Light output"], os.path.join(out, "grid.jpg"),
                  width=416, row_titles=[t for _, t in rows])
    cfg = glob.glob(os.path.join(run, "*.yaml"))
    C.json_dump(dict(R, model="TC-Light", run=run, config=cfg[0] if cfg else ""), os.path.join(out, "stats.json"))
    C.log(f"wrote {out}: {len(got)} frames at {size[0]}x{size[1]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("prep", "collect"):
        p = sub.add_parser(nm)
        p.add_argument("--clip", required=True, help="clip folder of rl_prep.py clip")
        p.add_argument("--name", required=True, help="name of the arm, e.g. tcl_evening")
        if nm == "prep":
            p.add_argument("--prompt", required=True, help="the lighting, in words")
            p.add_argument("--scale", type=float, default=1.25)
            p.add_argument("--alpha", type=float, default=0.01, help="TC-Light's multi-axis denoising weight")
            p.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    {"prep": cmd_prep, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
