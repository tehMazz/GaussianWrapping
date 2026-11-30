"""Global scene editing with a video model (GW edit harness, video part). Runs in the qwenedit env (diffusers >= 0.35).

    keyframe: edit one GW path render with Qwen-Image-Edit-2511 (whole image, no mask)
        python gaussian_wrapping/vace_edit.py keyframe --image <render>/rgb/00000.png --prompt "<instruction>" --out key.png
    qwen: Qwen-Image-Edit on request files (G3 k1: vse_s3.py k1_keep writes them; image + reference as a 2-image
    input, one pipeline load, resume on the done file)
        python gaussian_wrapping/vace_edit.py qwen --request <run>/qwen/k1_request.json --prompt "<instruction>"
    window: edit frames [start, start+frames) of a GW path render (render_path_gw.py output) with Wan2.1-VACE.
        python gaussian_wrapping/vace_edit.py window --render <render dir> --model <VACE diffusers dir> --out <dir>
               --start 0 --frames 33 --prompt "<scene description>" [--keyframe key.png] [--prev <window dir> --overlap 16]
               [--reference] [--steps 30] [--cfg 5.0] [--cond_scale 1.0] [--offload]

VACE conditioning per frame (diffusers WanVACEPipeline): `video` holds what each frame is conditioned on and `mask`
says what to do with it (black = keep the pixels, white = generate, guided by the frame as a control signal).
  - frame 0 (with --keyframe) or the first --overlap frames (with --prev, taken from the previous window's output):
    the edited RGB, mask black (kept);
  - every other frame: the GW depth as a disparity image (near = bright, the Depth-Anything convention VACE was
    trained with), mask white.
--reference also passes the keyframe as a VACE reference image (appearance hint, not tied to a frame).
Disparity is normalised with one pair of percentiles over the whole render, so all windows share the same scale.

    orbit: all windows over a closed path in one process (model loaded once). Window j starts at j*stride and keeps
    its first `overlap` frames from window j-1; the last window wraps past the end and also keeps the wrapped frames
    from window 0 (loop closure). Window 0 keeps the keyframe as frame 0.
        python gaussian_wrapping/vace_edit.py orbit --render <render dir> --model <VACE dir> --out <dir>
               --keyframe key.png --prompt "..." [--frames 81 --overlap 16]
    Writes <out>/w<j>/ (as `window`), <out>/frames/%05d.png (each frame from the first window that generated it),
    <out>/orbit.mp4, <out>/grid.jpg (6 frames x [GW render, edit]), <out>/seams.jpg (the two frames on each side of every
    window seam) and <out>/orbit_stats.json (mean |difference| between consecutive frames, in 0-255: median vs seams;
    PSNR of each kept overlap after VACE, i.e. how exactly "keep" was honoured).

    pixels: one window with PER-PIXEL keep masks (VSE S2, docs/vse/VSE_PLAN.md step 4), from a request file written by
    vse_s2.py arc_render (beags/vse_masks.vace_request: rgb_dir = anchored-model renders, frame 0 = the key edit;
    mask_dir = latent-group consistent masks, white = generate; depth_dir = teacher depth .npy):
        python gaussian_wrapping/vace_edit.py pixels --request <run>/arc/vace_request.json [more requests] --model
               <VACE dir> --prompt "..." [--hole grey|depth] [--out <dir>] [--no_reference] [--steps 30] [--cfg 5.0]
    Several --request: the pipe loads once and runs them in order (VSE S3 fan: H- and U); a request whose out_dir
    has stats.json is skipped unless --force.
    VSE v2 hooks (docs/vse/vse_v2_plan.md V1-V5; defaults = the run above, byte-identical): --pin x0 [--pin_cells
    mask|group --pin_erode 1 --pin_release_sigma 0.0], --mask_mode group, --init_sigma 0.923, --scheduler euler, and
    the request extras offset / disparity_range (V4) route the window through vace_probe.run_arm (same pipe
    call + beags/vace_hooks.py, more stats). Only `pixels` imports vace_probe (flags and hooks).
    video = M * hole + (1 - M) * rgb per pixel, mask = M, reference_images = [keyframe]. Hole content: grey (128,
    default) or the teacher disparity image (as `window`'s control, percentiles over the arc's depth files). Writes
    <out>/frames/%05d.png (raw VACE), <out>/input/%05d.png (the conditioning video), <out>/grid.jpg (5 frames x [input,
    mask, VACE output]) and <out>/stats.json (kept_psnr_db per frame and pooled over the kept frames 0..kept-1, on
    the pixels with M = 0: how exactly VACE reproduced the kept render).

window writes <out>/frames/%05d.png (global frame index), <out>/control/%05d.png, <out>/edit.mp4, <out>/grid.jpg
(5 frames x [GW render, control, VACE output]) and <out>/stats.json (seconds, peak GPU memory, settings).
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

NEG = ("Bright tones, overexposed, static, blurred details, subtitles, worst quality, low quality, JPEG compression "
       "residue, ugly, incomplete, deformed, messy background, flickering, camera shake")


def load_rgb(path, size=None):
    im = Image.open(path).convert("RGB")
    return im.resize(size, Image.LANCZOS) if size and im.size != size else im


def check_live_image(img, path, min_mean=2.0, min_std=2.0):
    """Fail-fast guard: refuse a black / constant input image (mean or std below the bars on the 0-255 scale) with
    an error naming the file. Added after G3 it1 attempt 1, where a zero stand-in reached Qwen as "K1's photo" and
    the edit regenerated K0's view. img: PIL or numpy on 0-255."""
    x = np.asarray(img, dtype=np.float32)
    if float(x.mean()) < min_mean or float(x.std()) < min_std:
        raise ValueError(f"[vace_edit] {path}: black / constant input image (mean {x.mean():.3f}, std {x.std():.3f} "
                         f"on the 0-255 scale, bars {min_mean} / {min_std}); a black / constant image must never "
                         f"reach a model")


def qwen_inputs(req):
    """The guarded inputs of one qwen request -> (src PIL, reference PIL or None); a black / constant image is
    refused before the pipeline sees it."""
    src = load_rgb(req["image"])
    check_live_image(src, req["image"])
    ref = None
    if req.get("reference"):
        ref = load_rgb(req["reference"])
        check_live_image(ref, req["reference"])
    return src, ref


def disparity_range(depth_dir, sample=40):
    """2nd / 98th percentile of 1/z over a sample of frames (z = 0 means no surface)."""
    files = sorted(glob.glob(os.path.join(depth_dir, "*.npy")))
    vals = []
    for f in files[:: max(1, len(files) // sample)]:
        z = np.load(f).astype(np.float32)
        vals.append(1.0 / z[z > 0])
    v = np.concatenate(vals)
    return float(np.percentile(v, 2)), float(np.percentile(v, 98))


def depth_image(path, lo, hi):
    z = np.load(path).astype(np.float32)
    d = np.where(z > 0, 1.0 / np.maximum(z, 1e-6), 0.0)
    d = np.clip((d - lo) / (hi - lo), 0, 1)
    d[z <= 0] = 0
    g = (d * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g] * 3, -1))


def titled_grid(rows, titles, scale=0.5):
    """rows: list of lists of PIL images (same size); one title per column."""
    w, h = rows[0][0].size
    w, h = int(w * scale), int(h * scale)
    bar = 28
    grid = Image.new("RGB", (w * len(titles), bar + h * len(rows)), "white")
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for c, t in enumerate(titles):
        draw.text((c * w + 6, 4), t, fill="black", font=font)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            grid.paste(im.resize((w, h), Image.LANCZOS), (c * w, bar + r * h))
    return grid


def cmd_keyframe(a):
    from diffusers import QwenImageEditPlusPipeline
    src = load_rgb(a.image)
    pipe = QwenImageEditPlusPipeline.from_pretrained(a.qwen, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    t0 = time.time()
    out = pipe(image=[src], prompt=a.prompt, negative_prompt=" ", num_inference_steps=a.steps,
               true_cfg_scale=a.true_cfg_scale, guidance_scale=1.0,
               generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
    out = out.convert("RGB").resize(src.size, Image.LANCZOS)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.save(a.out)
    titled_grid([[src, out]], ["GW render (frame 0)", "Qwen keyframe edit"], scale=1.0).save(
        os.path.splitext(a.out)[0] + "_grid.jpg", quality=92)
    json.dump({"prompt": a.prompt, "seconds": time.time() - t0, "steps": a.steps, "seed": a.seed,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9},
              open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"[keyframe] {a.image} -> {a.out}")


def cmd_qwen(a):
    """G3 k1 (vse_s3.py step_k1_keep writes the requests): Qwen-Image-Edit on request files, ONE pipeline load, each
    request = {"image" (K1's original photo), "reference" (K0's edited key, rides as a second input image so the new
    key matches the first edit's look), "out", "done", "width", "height"[, "seed" (overrides --seed: the C1s2
    second-seed arm), "strength" (a low-strength repaint; refused loudly when the pipeline cannot honour it),
    "prompt" / "true_cfg" (the lever-1 Q-probe, reply 26: per-request overrides of --prompt / --true_cfg_scale)]}.
    A request whose done file exists is
    skipped (resume, as `pixels`); the done stats.json is written last. The same snow instruction as K0's edit is
    passed by slurm/vse_s3.sh (--prompt "$KEY_PROMPT")."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from beags.vse_masks import read_request
    from diffusers import QwenImageEditPlusPipeline
    reqs = a.request if isinstance(a.request, list) else [a.request]
    todo = []
    for r in reqs:
        req = read_request(r, "qwen")
        if os.path.exists(req["done"]) and not a.force:
            print(f"[qwen] skip {r}: {req['done']} exists", flush=True)
            continue
        todo.append((r, req))
    if not todo:
        return
    t0 = time.time()
    pipe = QwenImageEditPlusPipeline.from_pretrained(a.qwen, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    load_s = time.time() - t0
    for i, (r, req) in enumerate(todo):
        t1 = time.time()
        src, ref = qwen_inputs(req)                       # guarded: a black / constant input never reaches the model
        images = [src] if ref is None else [src, ref]
        # per-request overrides: 'seed' (vse_s3 k1_compose C1s2 writes seed 2; the CLI --seed is the default) and
        # 'strength' (vse_s3's E3 repaint). A low-strength request is passed through only when the pipeline's call
        # takes a strength parameter; otherwise it is REFUSED loudly - running it at full strength would silently
        # regenerate every non-K pixel and the E3/C3 arm would measure the wrong treatment.
        seed = int(req.get("seed", a.seed))
        # lever 1 (reply 26): per-request 'prompt' / 'true_cfg' override the CLI, so the Q-probe arms vary the
        # instruction / cfg while sharing ONE pipeline load. Both are always honorable by the pipeline (no refusal
        # path needed); the defaults are the CLI flags, so existing k1 requests run byte-identical.
        prompt = req.get("prompt", a.prompt)
        tcfg = float(req.get("true_cfg", a.true_cfg_scale))
        strength = req.get("strength")
        extra = {}
        if strength is not None and float(strength) < 1.0:
            import inspect
            if "strength" in inspect.signature(pipe.__call__).parameters:
                extra["strength"] = float(strength)
            else:
                raise SystemExit(f"[qwen] {r}: request asks for strength {strength}, but "
                                 f"{type(pipe).__name__}.__call__ has no strength parameter and no partial-noise "
                                 f"fallback is implemented; refusing to run the edit at full strength (it would "
                                 f"not be the low-strength repaint the request describes)")
        torch.cuda.reset_peak_memory_stats()
        out = pipe(image=images, prompt=prompt, negative_prompt=" ", num_inference_steps=a.steps,
                   true_cfg_scale=tcfg, guidance_scale=1.0,
                   generator=torch.Generator("cuda").manual_seed(seed), **extra).images[0]
        out = out.convert("RGB").resize((int(req["width"]), int(req["height"])), Image.LANCZOS)
        os.makedirs(os.path.dirname(os.path.abspath(req["out"])), exist_ok=True)
        out.save(req["out"])
        titled_grid([[src, ref.resize(src.size, Image.LANCZOS) if ref is not None else src,
                      out.resize(src.size, Image.LANCZOS)]],
                    ["original photo (K1)", "reference (K0's edit)" if ref is not None else "no reference (= photo)",
                     "Qwen edit"], scale=1.0).save(os.path.splitext(req["out"])[0] + "_grid.jpg", quality=92)
        stats = {"request": os.path.abspath(r), "model": a.qwen, "prompt": prompt, "steps": a.steps,
                 "seed": seed, "strength": (float(strength) if strength is not None else None),
                 "true_cfg_scale": tcfg, "reference": ref is not None,
                 "size": [int(req["width"]), int(req["height"])], "load_seconds": load_s if i == 0 else 0.0,
                 "seconds": time.time() - t1, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        json.dump(stats, open(req["done"], "w"), indent=1)
        print(f"[qwen] {req['image']} -> {req['out']} ({stats['seconds']:.0f} s, load {load_s:.0f} s)", flush=True)


def load_pipe(a):
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=a.flow_shift)
    if getattr(a, "scheduler", "unipc") == "euler":                   # VSE v2 fallback sampler (vace_probe.py)
        from vace_probe import euler_scheduler
        pipe.scheduler = euler_scheduler(a.flow_shift)
    if a.offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe


class Render:
    def __init__(self, path):
        self.rgb = sorted(glob.glob(os.path.join(path, "rgb", "*.png")))
        self.depth_dir = os.path.join(path, "depth")
        self.n = len(self.rgb)
        self.size = Image.open(self.rgb[0]).size                       # (W, H)
        assert self.size[0] % 16 == 0 and self.size[1] % 16 == 0, f"render size {self.size}: not a multiple of 16"
        self.lo, self.hi = disparity_range(self.depth_dir)

    def depth(self, i):
        return depth_image(os.path.join(self.depth_dir, f"{i:05d}.npy"), self.lo, self.hi)


def run_window(pipe, a, R, out_dir, idx, keep, reference=None):
    """idx: global frame indices (len 4k+1); keep: {local index: PIL RGB}. Writes out_dir as described above."""
    from diffusers.utils import export_to_video
    assert (len(idx) - 1) % 4 == 0, "VACE needs 4k+1 frames"
    W, H = R.size
    video, mask, control = [], [], []
    black, white = Image.new("L", R.size, 0), Image.new("L", R.size, 255)
    for k, i in enumerate(idx):
        dimg = R.depth(i)
        control.append(dimg)
        if k in keep:
            video.append(keep[k]); mask.append(black)
        else:
            video.append(dimg); mask.append(white)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = pipe(video=video, mask=mask, reference_images=reference, conditioning_scale=a.cond_scale, prompt=a.prompt,
               negative_prompt=NEG, height=H, width=W, num_frames=len(idx), num_inference_steps=a.steps,
               guidance_scale=a.cfg, generator=torch.Generator().manual_seed(a.seed), output_type="pil").frames[0]
    secs = time.time() - t0
    out = out[-len(idx):]                                              # drop reference latents' frames, if any
    os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "control"), exist_ok=True)
    for k, i in enumerate(idx):
        out[k].save(os.path.join(out_dir, "frames", f"{i:05d}.png"))
        control[k].save(os.path.join(out_dir, "control", f"{i:05d}.png"))
    export_to_video(list(out), os.path.join(out_dir, "edit.mp4"), fps=16)
    pick = np.linspace(0, len(idx) - 1, 5).round().astype(int)
    rows = [[load_rgb(R.rgb[idx[k]]), control[k], out[k]] for k in pick]
    titled_grid(rows, ["GW render", "GW depth (control unless kept)", "VACE output"]).save(
        os.path.join(out_dir, "grid.jpg"), quality=92)
    kept_psnr = {}
    for k, im in keep.items():
        mse = np.mean((np.asarray(im, np.float32) - np.asarray(out[k], np.float32)) ** 2)
        kept_psnr[int(idx[k])] = float(10 * np.log10(255 ** 2 / max(mse, 1e-6)))
    stats = {"model": a.model, "frames": idx, "size": [W, H], "kept_local": sorted(keep),
             "kept_psnr_db": kept_psnr, "reference": reference is not None, "steps": a.steps, "cfg": a.cfg,
             "cond_scale": a.cond_scale, "flow_shift": a.flow_shift, "seed": a.seed, "offload": a.offload,
             "prompt": a.prompt, "disparity_range": [R.lo, R.hi], "seconds": secs,
             "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9, "grid_frames": [idx[k] for k in pick]}
    json.dump(stats, open(os.path.join(out_dir, "stats.json"), "w"), indent=1)
    print(f"[window] {len(idx)} frames {idx[0]}..{idx[-1]} in {secs:.0f} s, "
          f"peak {stats['peak_gpu_gb']:.1f} GB -> {out_dir}", flush=True)
    return out


def cmd_window(a):
    R = Render(a.render)
    idx = [(a.start + k) % R.n for k in range(a.frames)]
    keep = {}
    if a.keyframe:
        keep[0] = load_rgb(a.keyframe, R.size)
    if a.prev:
        for k in range(a.overlap):
            keep[k] = load_rgb(os.path.join(a.prev, "frames", f"{idx[k]:05d}.png"), R.size)
    ref = [keep[0]] if (a.reference and 0 in keep) else None
    run_window(load_pipe(a), a, R, a.out, idx, keep, ref)


def cmd_orbit(a):
    from diffusers.utils import export_to_video
    R = Render(a.render)
    stride = a.frames - a.overlap
    nw = -(-R.n // stride)                                             # ceil: the last window wraps into window 0
    pipe = load_pipe(a)
    owner, outs = {}, []
    for j in range(nw):
        s = j * stride
        idx = [(s + k) % R.n for k in range(a.frames)]
        wdir = os.path.join(a.out, f"w{j}")
        keep = {}
        if j == 0:
            keep[0] = load_rgb(a.keyframe, R.size)
        else:
            for k in range(a.overlap):
                keep[k] = outs[j - 1][idx[k]]
        if j > 0:                                                       # loop closure: frames done by window 0
            for k in range(a.frames):
                if s + k >= R.n and idx[k] in outs[0]:
                    keep[k] = outs[0][idx[k]]
        ref = [load_rgb(a.keyframe, R.size)] if a.reference else None
        if os.path.exists(os.path.join(wdir, "stats.json")):            # resume
            frames = [Image.open(os.path.join(wdir, "frames", f"{i:05d}.png")).convert("RGB") for i in idx]
            print(f"[orbit] reuse {wdir}", flush=True)
        else:
            frames = run_window(pipe, a, R, wdir, idx, keep, ref)
        outs.append({i: f for i, f in zip(idx, frames)})
        for k, i in enumerate(idx):
            if k not in keep and i not in owner:
                owner[i] = j
    for i in range(R.n):
        owner.setdefault(i, 0)                                          # frame 0: the keyframe slot of window 0
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    seq = [outs[owner[i]][i] for i in range(R.n)]
    for i, f in enumerate(seq):
        f.save(os.path.join(a.out, "frames", f"{i:05d}.png"))
    export_to_video(list(seq), os.path.join(a.out, "orbit.mp4"), fps=16)
    arr = [np.asarray(f, np.float32) for f in seq]
    diff = [float(np.abs(arr[(i + 1) % R.n] - arr[i]).mean()) for i in range(R.n)]  # i -> i+1 (wraps)
    gw = [np.asarray(load_rgb(p), np.float32) for p in R.rgb]
    gw_diff = [float(np.abs(gw[(i + 1) % R.n] - gw[i]).mean()) for i in range(R.n)]
    seams = [i for i in range(R.n) if owner[i] != owner[(i + 1) % R.n]]
    pick = np.linspace(0, R.n - 1, 6, endpoint=False).round().astype(int)
    titled_grid([[load_rgb(R.rgb[i]), seq[i]] for i in pick], ["GW render", "VACE orbit edit"]).save(
        os.path.join(a.out, "grid.jpg"), quality=92)
    titled_grid([[seq[i], seq[(i + 1) % R.n]] for i in seams],
                ["last frame before seam", "first frame after seam"]).save(os.path.join(a.out, "seams.jpg"), quality=92)
    kept = {}
    for j in range(nw):
        kept[f"w{j}"] = json.load(open(os.path.join(a.out, f"w{j}", "stats.json")))["kept_psnr_db"]
    st = {"frames": R.n, "windows": nw, "stride": stride, "overlap": a.overlap, "owner": owner, "seams": seams,
          "consecutive_diff": diff, "gw_consecutive_diff": gw_diff,
          "median_diff": float(np.median(diff)), "seam_diff": {int(i): diff[i] for i in seams},
          "median_gw_diff": float(np.median(gw_diff)), "seam_gw_diff": {int(i): gw_diff[i] for i in seams},
          "kept_psnr_db": kept}
    json.dump(st, open(os.path.join(a.out, "orbit_stats.json"), "w"), indent=1)
    print(f"[orbit] {R.n} frames, {nw} windows, median |diff| {st['median_diff']:.2f} "
          f"(GW render {st['median_gw_diff']:.2f}), seams {st['seam_diff']} -> {a.out}", flush=True)


def pixel_inputs(req, hole=None):
    """(rgb frames, masks (L, 255 = generate), hole images, video = M * hole + (1 - M) * rgb) of a pixels request."""
    W, H = req["width"], req["height"]
    hole = hole or req["hole"]
    n = req["frames"]
    rgb = [load_rgb(os.path.join(req["rgb_dir"], f"{k:05d}.png"), (W, H)) for k in range(n)]
    mask = []
    for k in range(n):
        m = Image.open(os.path.join(req["mask_dir"], f"{k:05d}.png")).convert("L")
        mask.append(m if m.size == (W, H) else m.resize((W, H), Image.NEAREST))
    if hole == "grey":
        holes = [Image.new("RGB", (W, H), (128, 128, 128))] * n
    elif hole == "depth":
        lo, hi = disparity_range(req["depth_dir"])
        holes = [depth_image(os.path.join(req["depth_dir"], f"{k:05d}.npy"), lo, hi) for k in range(n)]
        holes = [h if h.size == (W, H) else h.resize((W, H), Image.BILINEAR) for h in holes]
    else:
        raise ValueError(f"hole {hole!r}")
    video = [Image.composite(h, r, m) for h, r, m in zip(holes, rgb, mask)]
    return rgb, mask, holes, video


def kept_psnr(rgb, out, mask, kept, first=1):
    """PSNR (dB) of VACE output vs input on the kept pixels (mask 0): per frame, and pooled over frames first..kept-1.
    first = 1: frame 0 (the key) is left out of the pool, since the key latent's mask channel samples frame 1's
    mask (beags/vse_masks docstring); its own number stays in the per-frame dict."""
    per, se, cnt = {}, 0.0, 0
    for k in range(len(rgb)):
        m = np.asarray(mask[k]) < 128
        if not m.any():
            continue
        d = (np.asarray(rgb[k], np.float32) - np.asarray(out[k], np.float32))[m] ** 2
        per[k] = float(10 * np.log10(255 ** 2 / max(float(d.mean()), 1e-6)))
        if first <= k < kept:
            se += float(d.sum())
            cnt += d.size
    pooled = float(10 * np.log10(255 ** 2 / max(se / cnt, 1e-6))) if cnt else None
    return per, pooled


def run_pixels(pipe, a, request, out=None, load_s=0.0, batched=False):
    """One per-pixel VACE window (the `pixels` request) with a loaded pipe; writes out_dir/{frames,input}/, edit.mp4,
    grid.jpg and, last, stats.json (the done-file of the step). Returns the stats dict."""
    import sys
    from diffusers.utils import export_to_video
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from beags.vse_masks import read_request
    req = read_request(request, "vace")
    out_dir = out or req["out_dir"]
    from vace_probe import hooks_requested, run_arm
    if hooks_requested(a, req):                       # VSE v2 hooks: the same pipe call + beags/vace_hooks.py
        return run_arm(pipe, a, request, "pixels", out_dir, load_s=load_s, batched=batched)
    hole = a.hole or req["hole"]
    W, H, n = req["width"], req["height"], req["frames"]
    rgb, mask, holes, video = pixel_inputs(req, hole)
    ref = None if a.no_reference else [load_rgb(req["keyframe"], (W, H))]
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    out = pipe(video=video, mask=mask, reference_images=ref, conditioning_scale=a.cond_scale, prompt=a.prompt,
               negative_prompt=NEG, height=H, width=W, num_frames=n, num_inference_steps=a.steps,
               guidance_scale=a.cfg, generator=torch.Generator().manual_seed(a.seed), output_type="pil").frames[0]
    secs = time.time() - t1
    out = [im.convert("RGB") for im in out[-n:]]
    for sub in ("frames", "input"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    for k in range(n):
        out[k].save(os.path.join(out_dir, "frames", f"{k:05d}.png"))
        video[k].save(os.path.join(out_dir, "input", f"{k:05d}.png"))
    export_to_video(list(out), os.path.join(out_dir, "edit.mp4"), fps=16)
    per, pooled = kept_psnr(rgb, out, mask, req["kept"])
    pick = np.linspace(0, req["kept"] - 1, 5).round().astype(int)
    rows = [[video[k], mask[k].convert("RGB"), out[k]] for k in pick]
    titled_grid(rows, [f"VACE input ({hole} hole)", "mask (white = generate)", "VACE output (raw)"]).save(
        os.path.join(out_dir, "grid.jpg"), quality=92)
    gen_share = [float((np.asarray(m) >= 128).mean()) for m in mask]
    stats = {"request": os.path.abspath(request), "model": a.model, "frames": n, "kept": req["kept"],
             "size": [W, H], "hole": hole, "reference": ref is not None, "steps": a.steps, "cfg": a.cfg,
             "cond_scale": a.cond_scale, "flow_shift": a.flow_shift, "seed": a.seed, "offload": a.offload,
             "prompt": a.prompt, "load_seconds": load_s, "seconds": secs, "batched": bool(batched),
             "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9, "generate_share": gen_share,
             "kept_psnr_db": per, "kept_psnr_db_pooled": pooled, "kept_psnr_pooled_frames": [1, req["kept"] - 1],
             "grid_frames": pick.tolist()}
    json.dump(stats, open(os.path.join(out_dir, "stats.json"), "w"), indent=1)
    print(f"[pixels] {n} frames, {hole} hole, load {load_s:.0f} s, VACE {secs:.0f} s, kept PSNR (frames 1-"
          f"{req['kept'] - 1}) {pooled} dB, peak {stats['peak_gpu_gb']:.1f} GB -> {out_dir}", flush=True)
    return stats


def cmd_pixels(a):
    """One pipe load, then every --request in order (VSE S3: the fan's H- and U windows in one process). A request
    whose out_dir already has stats.json is skipped (resume after a timeout between windows)."""
    reqs = a.request if isinstance(a.request, list) else [a.request]
    if a.out and len(reqs) > 1:
        raise SystemExit("--out needs a single --request (each request names its own out_dir)")
    todo = []
    for r in reqs:
        from_req = json.load(open(r)).get("out_dir")
        out = a.out or from_req
        if os.path.exists(os.path.join(out, "stats.json")) and not a.force:
            print(f"[pixels] skip {r}: {out}/stats.json exists", flush=True)
            continue
        todo.append((r, a.out or None))
    if not todo:
        return
    t0 = time.time()
    pipe = load_pipe(a)
    load_s = time.time() - t0
    for i, (r, out) in enumerate(todo):
        run_pixels(pipe, a, r, out, load_s=load_s if i == 0 else 0.0, batched=len(todo) > 1)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def add_vace_args(w):
    w.add_argument("--render", required=True, help="render_path_gw.py output dir (rgb/, depth/)")
    w.add_argument("--model", required=True, help="Wan2.1-VACE diffusers dir")
    w.add_argument("--out", required=True)
    w.add_argument("--frames", type=int, default=81)
    w.add_argument("--overlap", type=int, default=16)
    w.add_argument("--prompt", required=True)
    w.add_argument("--reference", action="store_true")
    w.add_argument("--steps", type=int, default=30)
    w.add_argument("--cfg", type=float, default=5.0)
    w.add_argument("--cond_scale", type=float, default=1.0)
    w.add_argument("--flow_shift", type=float, default=3.0, help="3 for 480p, 5 for 720p (Wan)")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--offload", action="store_true", help="model CPU offload (text encoder off the GPU after use)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keyframe")
    k.add_argument("--image", required=True)
    k.add_argument("--prompt", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--qwen", default="Qwen/Qwen-Image-Edit-2511")
    k.add_argument("--steps", type=int, default=40)
    k.add_argument("--true_cfg_scale", type=float, default=4.0)
    k.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("window")
    add_vace_args(w)
    w.add_argument("--start", type=int, default=0)
    w.add_argument("--keyframe", default="")
    w.add_argument("--prev", default="", help="previous window dir: its frames [start, start+overlap) are kept")
    o = sub.add_parser("orbit")
    add_vace_args(o)
    o.add_argument("--keyframe", required=True)
    q = sub.add_parser("qwen")
    q.add_argument("--request", required=True, nargs="+",
                   help="qwen request json from vse_s3.py k1_keep (several: one pipeline load, run in order)")
    q.add_argument("--force", action="store_true", help="rerun requests whose done file exists")
    q.add_argument("--prompt", required=True, help="the key edit instruction (the same as K0's)")
    q.add_argument("--qwen", default="Qwen/Qwen-Image-Edit-2511")
    q.add_argument("--steps", type=int, default=40)
    q.add_argument("--true_cfg_scale", type=float, default=4.0)
    q.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("pixels")
    p.add_argument("--request", required=True, nargs="+",
                   help="vace_request.json from vse_s2.py arc_render / vse_s3.py (several: one load, run in order)")
    p.add_argument("--force", action="store_true", help="rerun requests whose out_dir has stats.json")
    p.add_argument("--model", required=True, help="Wan2.1-VACE diffusers dir")
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", default="", help="default: the request's out_dir")
    p.add_argument("--hole", choices=["grey", "depth"], default=None, help="hole content (default: the request's)")
    p.add_argument("--no_reference", action="store_true", help="do not pass the keyframe as a reference image")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=5.0)
    p.add_argument("--cond_scale", type=float, default=1.0)
    p.add_argument("--flow_shift", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--offload", action="store_true")
    import sys
    if sys.argv[1:2] == ["pixels"]:                   # VSE v2 hook flags, pixels only: keyframe / qwen / window /
        from vace_probe import add_hook_args          # orbit never import vace_probe or beags/vace_hooks.py
        add_hook_args(p)                              # --pin, --pin_cells, --pin_erode, --pin_release_sigma,
    a = ap.parse_args()                               # --mask_mode, --g_dilate, --init_sigma, --scheduler
    {"keyframe": cmd_keyframe, "window": cmd_window, "orbit": cmd_orbit, "pixels": cmd_pixels,
     "qwen": cmd_qwen}[a.cmd](a)


if __name__ == "__main__":
    main()
