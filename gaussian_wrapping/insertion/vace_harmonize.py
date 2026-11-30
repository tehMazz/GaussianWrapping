"""INS arm VF, step 2: Wan2.1-VACE propagates the harmonized key around the orbit (qwenedit env, GPU).

    python gaussian_wrapping/insertion/vace_harmonize.py --vin <pair>/vf/vace_in --out <pair>/vf/vace \
        --prompt "<scene + object description>" [--model .../Wan2.1-VACE-1.3B-diffusers] [--hole rgb|grey]
video[k] = the naive render (frames 0 / 80: the key), mask[k] white inside the edit region; hole rgb (default): the
masked pixels keep the naive render as VACE's reactive input (a re-shade of existing content, not a blank fill);
grey: 128 there. reference_images = [key] unless --no_reference. Writes frames/%05d.png, edit.mp4, grid.jpg,
stats.json.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NEG = ("Bright tones, overexposed, static, blurred details, subtitles, worst quality, low quality, JPEG compression "
       "residue, ugly, incomplete, deformed, messy background, flickering, camera shake")


def main(a):
    import torch
    from PIL import Image
    import vace_edit as ve
    info = json.load(open(os.path.join(a.vin, "vace_in.json")))
    W, H, n = info["width"], info["height"], info["frames"]
    rgb = [Image.open(f).convert("RGB") for f in sorted(glob.glob(os.path.join(a.vin, "input", "*.png")))][:n]
    mask = [Image.open(f).convert("L") for f in sorted(glob.glob(os.path.join(a.vin, "mask", "*.png")))][:n]
    if a.hole == "grey":
        video = [Image.composite(Image.new("RGB", (W, H), (128, 128, 128)), r, m) for r, m in zip(rgb, mask)]
    elif a.hole == "mixed":  # object pixels keep their RGB (re-shade), the shadow band is grey (free to draw)
        om = [Image.open(f).convert("L") for f in sorted(glob.glob(os.path.join(a.vin, "objmask", "*.png")))][:n]
        band = [Image.fromarray(((np.asarray(m) > 127) & (np.asarray(o) < 128)).astype(np.uint8) * 255)
                for m, o in zip(mask, om)]
        video = [Image.composite(Image.new("RGB", (W, H), (128, 128, 128)), r, b) for r, b in zip(rgb, band)]
    else:
        video = rgb
    key = Image.open(os.path.join(a.vin, "key.png")).convert("RGB")
    a.flow_shift, a.offload, a.scheduler = 3.0, False, "unipc"
    t0 = time.time()
    pipe = ve.load_pipe(a)
    load_s = time.time() - t0
    t1 = time.time()
    out = pipe(video=video, mask=mask, reference_images=None if a.no_reference else [key],
               conditioning_scale=a.cond_scale, prompt=a.prompt, negative_prompt=NEG, height=H, width=W, num_frames=n,
               num_inference_steps=a.steps, guidance_scale=a.cfg, generator=torch.Generator().manual_seed(a.seed),
               output_type="pil").frames[0]
    secs = time.time() - t1
    out = [im.convert("RGB") for im in out[-n:]]
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    for k in range(n):
        out[k].save(os.path.join(a.out, "frames", f"{k:05d}.png"))
    from diffusers.utils import export_to_video
    export_to_video(list(out), os.path.join(a.out, "edit.mp4"), fps=16)
    pick = np.linspace(0, n - 1, 6).round().astype(int)
    rows = [np.concatenate([np.asarray(video[k]), np.asarray(mask[k].convert("RGB")), np.asarray(out[k])], 1)
            for k in pick]
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.out, "grid.jpg"), quality=88)
    json.dump({"prompt": a.prompt, "hole": a.hole, "reference": not a.no_reference, "steps": a.steps, "cfg": a.cfg,
               "seconds": secs, "load_s": load_s, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
               "model": a.model}, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(f"[vace_harmonize] {n} frames in {secs:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--model", default="/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers")
    ap.add_argument("--hole", choices=["rgb", "grey", "mixed"], default="rgb")
    ap.add_argument("--no_reference", action="store_true")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--cond_scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
