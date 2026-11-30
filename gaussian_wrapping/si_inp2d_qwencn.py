"""SI native-inpainter adapter: InstantX Qwen-Image ControlNet-Inpainting on one or many key views (INP2D arm "qwencn").

What it does
    Fills a masked region of a key-view photo with a mask-native inpainter (Qwen-Image + the InstantX inpainting
    ControlNet), instead of the current "global Qwen-Image-Edit on the whole photo, then paste" step that leaves seams.
    The base transformer only ever sees the masked image (masked pixels set to -1 before VAE encoding) and the mask, so
    nothing outside the hole has to be re-synthesised.

Inputs (key-view folder K, all images the same size inside one folder; sizes differ between scenes)
    key_photo.png  RGB photo with the object visible
    hole.png       uint8 {0,255}, region to remove (silhouette dilated + residue)
    g_mask.png     uint8 {0,255}, part of the hole not observed in other photos (must be generated)
    keep_rgb.png   RGB: photo outside the hole, observed background (K-obs) inside where known, garbage inside g_mask
    --mode photo : image = key_photo.png, mask = hole.png   (native object removal)
    --mode keep  : image = keep_rgb.png,  mask = g_mask.png (only the unobserved part, conditioned on K-obs)
    Mask polarity: white (255) = generate. That is the pipeline's convention too (masked_image[mask > 0.5] = -1 and the
    control mask channel is 1 - mask), so masks are passed as they are.

Usage (from the repo root)
    python gaussian_wrapping/si_inp2d_qwencn.py --key_dir K --mode photo|keep --out OUTDIR [--prompt STR] [--seed 0]
        [--steps 30] [--res 1328] [--true_cfg 4.0] [--cn_scale 1.0] [--negative_prompt " "] [--offload model|none]
        [--base_dir ...] [--controlnet_dir ...] [--edit_dir ...] [--tokenizer_dir ...] [--dry_run]
    python gaussian_wrapping/si_inp2d_qwencn.py --jobs JOBS.json [shared flags]
        JOBS.json = [{"key_dir": K, "mode": "photo", "out": OUTDIR, "prompt": "..."}, ...]; optional per-job keys:
        seed, steps, negative_prompt, true_cfg, cn_scale, res. One model load serves every job. A single run is a
        one-item job list. --out defaults to K/inp2d/qwencn_<mode> (the folder si_inp2d_grid.py reads).

Outputs (OUTDIR, created; each file written to a temp name then renamed)
    input.png  image fed to the model, key resolution
    mask.png   mask fed to the model, key resolution, {0,255}
    raw.png    model output resized back to key resolution (Lanczos)
    comp.png   raw inside the mask, input bit-exact outside (hard paste, no band)
    stats.json method, mode, model paths, prompt, seed, steps, cfg, conditioning scale, work_resolution [w,h],
               seconds (generation only), load_seconds, leak_outside_mask (mean |raw - input| in 0-255 outside a 4 px
               dilation of the mask), peak_gpu_gb, config checks

Weights (resolved at RUNTIME, nothing is downloaded: HF_HUB_OFFLINE=1 is set unless the caller set it)
    ControlNet  InstantX/Qwen-Image-ControlNet-Inpainting   in --hf_cache (default /leonardo_work/IscrC_EditGS/hf_cache_si;
                exported as HF_HUB_CACHE, overriding the caller's; an HF_HOME under the scratch area is redirected to
                /leonardo_work/IscrC_EditGS/hf_home_si so nothing is written there)
    Base        Qwen/Qwen-Image: transformer/, scheduler/, tokenizer/, model_index.json only (same cache)
    Text encoder + VAE from the local Qwen-Image-Edit-2511 snapshot (/leonardo_work/IscrC_EditGS/hf_cache_moved). Why:
        they were not downloaded for Qwen-Image to save 17 GB. Checked on the Hub (2026-11-30): the four
        text_encoder shards and vae/diffusion_pytorch_model.safetensors of Qwen-Image and Qwen-Image-Edit-2511 have
        identical sha256, and the classes match Qwen-Image's model_index.json (Qwen2_5_VLForConditionalGeneration,
        AutoencoderKLQwenImage). Only the config.json files differ in metadata; the script re-checks the classes and
        records them in stats.json. If Qwen-Image's tokenizer/ is missing, the Edit snapshot's tokenizer is used
        (identical files).
    Snapshot dirs are found by globbing models--<org>--<name>/snapshots/* and taking the newest one whose needed
    files are all present (sharded weights: every shard in the index must exist); explicit --*_dir flags override.

Defaults and why
    steps 30, true_cfg 4.0, negative prompt " ", controlnet_conditioning_scale 1.0: the model card's inference
        example (the card leaves the scale as a variable; its demo app passes 1.0).
    --res 1328: the work resolution keeps the key-view aspect ratio and has about 1328 x 1328 = 1.76 MP, both sides
        rounded to multiples of 16 (VAE factor 8 x 2x2 latent packing). Why: the ControlNet was trained at 1328x1328 and
        Qwen-Image's native aspect buckets are all ~1.6-1.8 MP (e.g. 3:2 = 1584x1056). The demo app instead puts the
        SHORT side at 1328, which for a 779x520 view is 2.6 MP and 2.5x upsampling for no gain. Never cropped: the
        whole frame is resized (image Lanczos, mask nearest then re-binarised), and the output is resized back.
    Prompt: describe what fills the hole and the scene (the card: "descriptive, not instructive"; the model is prompt
        sensitive). A generic background description is used when no prompt is given.
    Memory: transformer 41 GB + text encoder 16 GB + ControlNet 4 GB in bf16 do not fit an A100 64 GB together, so
        --offload model (default) uses enable_model_cpu_offload(): text_encoder -> transformer -> vae are swapped,
        the ControlNet stays on the GPU during denoising. Peak is about 46-50 GB GPU (estimate); ~62 GB of bf16
        weights live in host RAM, so ask slurm for --mem=120G.
    Seed: a CPU torch.Generator, so a given seed gives the same noise on any GPU; torch.manual_seed(seed) too, because
        the pipeline samples the VAE posterior of the masked image from the global RNG.
    --dry_run: no model, the "output" is a blurred, slightly shifted copy of the input; checks I/O, resizing, the
        paste and the leak metric on the CPU (login node).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

METHOD = "qwencn"
HF_CACHE_DEFAULT = "/leonardo_work/IscrC_EditGS/hf_cache_si"
EDIT_CACHE_DEFAULT = "/leonardo_work/IscrC_EditGS/hf_cache_moved"
HF_HOME_SAFE = "/leonardo_work/IscrC_EditGS/hf_home_si"
CN_REPO = "InstantX/Qwen-Image-ControlNet-Inpainting"
BASE_REPO = "Qwen/Qwen-Image"
EDIT_REPO = "Qwen/Qwen-Image-Edit-2511"
DEFAULT_PROMPT = ("a clean photograph of the scene, the background surfaces, textures and lighting continue naturally "
                  "and seamlessly, nothing in the foreground")
MODES = {"photo": ("key_photo.png", "hole.png"), "keep": ("keep_rgb.png", "g_mask.png"),
         # foot (2026-11-30): removal render + footprint HIDDEN mask (si_footprint.py), no K-obs
         "foot": ("removal_render.png", "footprint/mask_hidden.png")}


# ----------------------------------------------------------------------------------------------- snapshot resolution
def _files_ok(snap, need):
    """need: list of relative paths; a path ending in '.index.json' also requires every shard it lists."""
    for rel in need:
        p = os.path.join(snap, rel)
        if not os.path.exists(p):  # follows symlinks: a dangling link (blob still downloading) counts as missing
            return False
        if rel.endswith(".index.json"):
            try:
                shards = set(json.load(open(p))["weight_map"].values())
            except Exception:
                return False
            if not all(os.path.exists(os.path.join(os.path.dirname(p), s)) for s in shards):
                return False
    return True


def resolve_snapshot(cache, repo, need, override=""):
    if override:
        if not _files_ok(override, need):
            raise FileNotFoundError(f"{override}: missing some of {need}")
        return override
    root = os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots")
    snaps = sorted(glob.glob(os.path.join(root, "*")), key=os.path.getmtime, reverse=True)
    ref = os.path.join(os.path.dirname(root), "refs", "main")
    if os.path.exists(ref):  # prefer the snapshot refs/main points to
        h = open(ref).read().strip()
        snaps.sort(key=lambda s: os.path.basename(s) != h)
    for s in snaps:
        if _files_ok(s, need):
            return s
    raise FileNotFoundError(f"no complete snapshot of {repo} under {root} (need {need}); still downloading?")


def resolve_all(a):
    cache = os.environ.get("HF_HUB_CACHE", HF_CACHE_DEFAULT)
    cn = resolve_snapshot(cache, CN_REPO, ["config.json", "diffusion_pytorch_model.safetensors"], a.controlnet_dir)
    base = resolve_snapshot(cache, BASE_REPO, ["model_index.json", "scheduler/scheduler_config.json",
                                               "transformer/config.json",
                                               "transformer/diffusion_pytorch_model.safetensors.index.json"],
                            a.base_dir)
    edit = resolve_snapshot(EDIT_CACHE_DEFAULT, EDIT_REPO, ["text_encoder/config.json",
                                                            "text_encoder/model.safetensors.index.json",
                                                            "vae/config.json",
                                                            "vae/diffusion_pytorch_model.safetensors"], a.edit_dir)
    tok = a.tokenizer_dir
    if not tok:
        tok = os.path.join(base, "tokenizer")
        if not _files_ok(tok, ["vocab.json", "merges.txt", "tokenizer_config.json"]):
            tok = os.path.join(edit, "tokenizer")
    return {"controlnet": cn, "base": base, "text_encoder": os.path.join(edit, "text_encoder"),
            "vae": os.path.join(edit, "vae"), "tokenizer": tok}


def check_configs(paths):
    """Compare the Edit snapshot's text_encoder / vae classes with what Qwen-Image's model_index.json expects."""
    mi = json.load(open(os.path.join(paths["base"], "model_index.json")))
    te = json.load(open(os.path.join(paths["text_encoder"], "config.json")))
    vae = json.load(open(os.path.join(paths["vae"], "config.json")))
    cn = json.load(open(os.path.join(paths["controlnet"], "config.json")))
    tr = json.load(open(os.path.join(paths["base"], "transformer", "config.json")))
    out = {"expected_text_encoder": mi["text_encoder"][1], "got_text_encoder": (te.get("architectures") or ["?"])[0],
           "expected_vae": mi["vae"][1], "got_vae": vae.get("_class_name"),
           "expected_tokenizer": mi["tokenizer"][1]}
    out["text_encoder_match"] = out["expected_text_encoder"] == out["got_text_encoder"]
    out["vae_match"] = out["expected_vae"] == out["got_vae"]
    keys = ("num_attention_heads", "attention_head_dim", "joint_attention_dim", "in_channels", "patch_size")
    out["controlnet_vs_transformer_mismatch"] = {k: [cn.get(k), tr.get(k)] for k in keys if cn.get(k) != tr.get(k)}
    out["ok"] = out["text_encoder_match"] and out["vae_match"] and not out["controlnet_vs_transformer_mismatch"]
    return out


# ---------------------------------------------------------------------------------------------------- image helpers
def load_rgb(p):
    return Image.open(p).convert("RGB")


def load_mask(p):
    return (np.array(Image.open(p).convert("L")) > 127).astype(np.uint8) * 255


def work_size(W, H, res, mult=16):
    """Same aspect, about res*res pixels, both sides multiples of `mult`."""
    s = res / np.sqrt(W * H)
    return max(mult, int(round(W * s / mult)) * mult), max(mult, int(round(H * s / mult)) * mult)


def to_work(img, mask, wh):
    img_w = img.resize(wh, Image.LANCZOS)
    m = np.array(Image.fromarray(mask).resize(wh, Image.NEAREST)) > 127
    return img_w, Image.fromarray(m.astype(np.uint8) * 255)


def dilate(mask, px):
    return np.array(Image.fromarray(mask).filter(ImageFilter.MaxFilter(2 * px + 1))) > 127 if px > 0 else mask > 127


def compose(raw, inp, mask):
    m = (mask > 127)[..., None]
    return np.where(m, np.asarray(raw), np.asarray(inp)).astype(np.uint8)


def leak_outside(raw, inp, mask, px=4):
    out = ~dilate(mask, px)
    if not out.any():
        return 0.0
    d = np.abs(np.asarray(raw, np.float32) - np.asarray(inp, np.float32))
    return float(d[out].mean())


def save_png(arr_or_img, path):
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    tmp = path + ".tmp.png"
    im.save(tmp)
    os.replace(tmp, path)


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------- model
def build_pipe(paths, offload):
    import torch
    from diffusers import (AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageControlNetInpaintPipeline,
                           QwenImageControlNetModel, QwenImageTransformer2DModel)
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer

    bf = torch.bfloat16
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(paths["base"], subfolder="scheduler")
    tokenizer = Qwen2Tokenizer.from_pretrained(paths["tokenizer"])
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(paths["text_encoder"], dtype=bf)
    vae = AutoencoderKLQwenImage.from_pretrained(paths["vae"], torch_dtype=bf)
    transformer = QwenImageTransformer2DModel.from_pretrained(paths["base"], subfolder="transformer", torch_dtype=bf)
    controlnet = QwenImageControlNetModel.from_pretrained(paths["controlnet"], torch_dtype=bf)
    pipe = QwenImageControlNetInpaintPipeline(scheduler=scheduler, vae=vae, text_encoder=text_encoder,
                                              tokenizer=tokenizer, transformer=transformer, controlnet=controlnet)
    if offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=False)
    return pipe


def run_model(pipe, img_w, mask_w, job):
    import torch
    # The pipeline VAE-encodes the masked image with latent_dist.sample() and NO generator, i.e. from the global (CUDA)
    # RNG; seed it too (as the InstantX demo app's set_seed does), else the same --seed gives different results.
    torch.manual_seed(int(job["seed"]))
    g = torch.Generator("cpu").manual_seed(int(job["seed"]))
    out = pipe(prompt=job["prompt"], negative_prompt=job["negative_prompt"], control_image=img_w, control_mask=mask_w,
               controlnet_conditioning_scale=float(job["cn_scale"]), width=img_w.size[0], height=img_w.size[1],
               num_inference_steps=int(job["steps"]), true_cfg_scale=float(job["true_cfg"]), generator=g)
    return out.images[0].convert("RGB")


def run_dummy(img_w, mask_w, job):
    """CPU stand-in for the model: blurred input, shifted by 3 grey levels everywhere (exercises the leak metric)."""
    a = np.asarray(img_w.filter(ImageFilter.GaussianBlur(6)), np.int16) + 3
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# ------------------------------------------------------------------------------------------------------------ jobs
def do_job(job, pipe, paths, cfg_check, a, load_seconds):
    K, mode = job["key_dir"], job["mode"]
    if mode not in MODES:
        raise ValueError(f"mode must be photo|keep, got {mode}")
    out = job["out"] or os.path.join(K, "inp2d", f"{METHOD}_{mode}")
    img_name, mask_name = MODES[mode]
    img = load_rgb(os.path.join(K, img_name))
    mask = load_mask(os.path.join(K, mask_name))
    os.makedirs(out, exist_ok=True)  # only after the inputs loaded: a bad key_dir leaves no empty OUTDIR behind
    W, H = img.size
    if mask.shape != (H, W):
        raise ValueError(f"{K}: {mask_name} is {mask.shape[::-1]}, {img_name} is {(W, H)}")
    wh = work_size(W, H, int(job["res"]))
    img_w, mask_w = to_work(img, mask, wh)

    peak = None
    t0 = time.time()
    if not mask.any():
        raw_w, note = img_w, "empty mask: no generation, raw = input"
    elif a.dry_run:
        raw_w, note = run_dummy(img_w, mask_w, job), "dry_run: dummy output (blur + 3), no model"
    else:
        import torch
        torch.cuda.reset_peak_memory_stats()
        raw_w, note = run_model(pipe, img_w, mask_w, job), ""
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
    secs = time.time() - t0
    if raw_w.size != wh:
        raise RuntimeError(f"model returned {raw_w.size}, expected {wh}")

    raw = raw_w.resize((W, H), Image.LANCZOS)
    comp = compose(raw, img, mask)
    leak = leak_outside(raw, img, mask, 4)
    assert np.array_equal(comp[mask == 0], np.asarray(img)[mask == 0])

    save_png(img, os.path.join(out, "input.png"))
    save_png(mask, os.path.join(out, "mask.png"))
    save_png(raw, os.path.join(out, "raw.png"))
    save_png(comp, os.path.join(out, "comp.png"))
    stats = {"method": METHOD, "mode": mode, "key_dir": K, "image": img_name, "mask": mask_name,
             "model_paths": paths, "config_check": cfg_check, "prompt": job["prompt"],
             "negative_prompt": job["negative_prompt"], "seed": int(job["seed"]), "steps": int(job["steps"]),
             "true_cfg_scale": float(job["true_cfg"]), "controlnet_conditioning_scale": float(job["cn_scale"]),
             "res_target_side": int(job["res"]), "key_resolution": [W, H], "work_resolution": list(wh),
             "mask_fraction": float((mask > 0).mean()), "seconds": round(secs, 2),
             "load_seconds": round(load_seconds, 2), "leak_outside_mask": round(leak, 4),
             "peak_gpu_gb": None if peak is None else round(peak, 3), "offload": a.offload,
             "dry_run": bool(a.dry_run), "note": note}
    save_json(stats, os.path.join(out, "stats.json"))
    print(f"[{METHOD}] {K} {mode}: work {wh}, {secs:.1f}s, leak {leak:.2f}, peak {stats['peak_gpu_gb']} GB -> {out}",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description="InstantX Qwen-Image ControlNet-Inpainting adapter (see module docstring)")
    ap.add_argument("--key_dir", default="")
    ap.add_argument("--mode", choices=list(MODES), default="photo")
    ap.add_argument("--out", default="", help="default K/inp2d/qwencn_<mode>")
    ap.add_argument("--jobs", default="", help="JSON list of {key_dir, mode, out, prompt, [seed, steps, ...]}")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--negative_prompt", default=" ")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--res", type=int, default=1328, help="work resolution ~ res*res pixels, key aspect kept")
    ap.add_argument("--true_cfg", type=float, default=4.0)
    ap.add_argument("--cn_scale", type=float, default=1.0, help="controlnet_conditioning_scale")
    ap.add_argument("--offload", choices=["model", "none"], default="model")
    ap.add_argument("--base_dir", default="", help="Qwen-Image snapshot (transformer/, scheduler/, tokenizer/)")
    ap.add_argument("--controlnet_dir", default="", help="InstantX ControlNet snapshot")
    ap.add_argument("--edit_dir", default="", help="Qwen-Image-Edit-2511 snapshot (text_encoder/, vae/)")
    ap.add_argument("--tokenizer_dir", default="")
    ap.add_argument("--hf_cache", default=HF_CACHE_DEFAULT, help="hub cache holding the ControlNet + Qwen-Image")
    ap.add_argument("--dry_run", action="store_true", help="no model: dummy output, CPU only")
    a = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # Forced, not setdefault: other SI scripts export HF_HUB_CACHE=<scratch hub>, which does not hold these weights.
    os.environ["HF_HUB_CACHE"] = a.hf_cache
    # The login/compute shells export HF_HOME under /leonardo_scratch/fast/IscrC_EditGS, which must never be written;
    # point HF_HOME (modules/xet/token caches) at the work area before diffusers/transformers are imported.
    if os.environ.get("HF_HOME", "").startswith("/leonardo_scratch/fast/IscrC_EditGS"):
        os.environ["HF_HOME"] = HF_HOME_SAFE

    shared = {"prompt": a.prompt, "negative_prompt": a.negative_prompt, "seed": a.seed, "steps": a.steps,
              "res": a.res, "true_cfg": a.true_cfg, "cn_scale": a.cn_scale}
    if a.jobs:
        raw_jobs = json.load(open(a.jobs))
    elif a.key_dir:
        raw_jobs = [{"key_dir": a.key_dir, "mode": a.mode, "out": a.out}]
    else:
        ap.error("give --key_dir or --jobs")
    jobs = []
    for j in raw_jobs:
        jj = dict(shared)
        jj.update({k: v for k, v in j.items() if v is not None})
        jj.setdefault("out", "")
        jj.setdefault("mode", "photo")
        if not jj.get("prompt"):
            jj["prompt"] = DEFAULT_PROMPT
        jobs.append(jj)

    paths = resolve_all(a)
    cfg_check = check_configs(paths)
    print(f"[{METHOD}] weights: {json.dumps(paths, indent=1)}\n[{METHOD}] config check: {cfg_check}", flush=True)
    if not cfg_check["ok"]:
        print(f"[{METHOD}] WARNING: component mismatch, see config check above", flush=True)

    pipe, load_s = None, 0.0
    if not a.dry_run:
        t0 = time.time()
        pipe = build_pipe(paths, a.offload)
        load_s = time.time() - t0
        print(f"[{METHOD}] pipeline loaded in {load_s:.0f}s (offload={a.offload})", flush=True)

    failed = 0
    for j in jobs:
        try:
            do_job(j, pipe, paths, cfg_check, a, load_s)
        except Exception as e:  # one bad key view must not kill the batch
            failed += 1
            print(f"[{METHOD}] FAILED {j.get('key_dir')} {j.get('mode')}: {type(e).__name__}: {e}", flush=True)
    print(f"[{METHOD}] done: {len(jobs) - failed}/{len(jobs)} ok", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
