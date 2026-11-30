"""SI native-inpainter adapter: OSOR (ECCV 2026, one-step effect-aware object removal) on one or many key views
(INP2D arms "osor_sdxl" and "osor_flux").

What it does
    Removes / fills a masked region of a key-view photo with OSOR, a one-step diffusion remover with an alpha head, in
    place of the current "global Qwen-Image-Edit on the whole photo, then paste" step that leaves seams. Two backbones
    (--backbone): sdxl = OSOR-SDXL-Inpainting (LoRA r256 + 5-channel conv_out on SDXL-Inpainting 0.1), flux =
    OSOR-FLUX-Fill (LoRA r64 + 68-channel proj_out on FLUX.1-Fill-dev). Only Phase II (effect-aware) weights are used.
    The model code is NOT copied: the backbone dir of our clone (/leonardo_work/IscrC_EditGS/repos/osor/<osor-...>) is
    put first on sys.path and its scripts/inference_enhance.py is imported as a module; its SDXLInferenceEnhance /
    FluxInferenceEnhance class (VAE + scheduler + DiffGANGeneratorEnhance / FluxGeneratorEnhance + fixed prompt
    embedder) and its infer() are used as they are: noise the encoded input to t = model_t (config: 400), one generator
    pass -> (eps or velocity, alpha logits), x0 estimate, latent blend z = x0*alpha + z_in*(1-alpha), VAE decode.
    One process serves one backbone (both clones use the top-level package name `src`).

Inputs (key-view folder K, all images the same size inside one folder; sizes differ between scenes)
    key_photo.png  RGB photo with the object visible
    hole.png       uint8 {0,255}, region to remove (silhouette dilated + residue)
    g_mask.png     uint8 {0,255}, part of the hole not observed in other photos (must be generated)
    keep_rgb.png   RGB: photo outside the hole, observed background (K-obs) inside where known, garbage inside g_mask
    --mode photo : image = key_photo.png, mask = hole.png   (native object removal, what OSOR was trained for)
    --mode keep  : image = keep_rgb.png,  mask = g_mask.png (only the unobserved part, conditioned on K-obs)
    Mask polarity: white (255) = remove/generate, same as OSOR's masks. Masks are binarised (> 127) at key resolution.

Usage (from the repo root)
    python gaussian_wrapping/si_inp2d_osor.py --backbone sdxl|flux --key_dir K --mode photo|keep --out OUTDIR
        [--prompt STR] [--seed 0] [--steps 1] [--res N] [--model_t 400] [--guidance 30] [--base_dir ...]
        [--weights ...] [--prompt_embeds ...] [--cache_prompts] [--recache_prompts] [--dry_run]
    python gaussian_wrapping/si_inp2d_osor.py --backbone sdxl|flux --jobs JOBS.json [shared flags]
        JOBS.json = [{"key_dir": K, "mode": "photo", "out": OUTDIR, "prompt": "..."}, ...]; optional per-job keys:
        seed, res, model_t, guidance. One model load serves every job; a single run is a one-item job list.
        --out defaults to K/inp2d/osor_<backbone>_<mode> (the folder si_inp2d_grid.py reads).
    python gaussian_wrapping/si_inp2d_osor.py --backbone sdxl|flux --cache_prompts
        only writes the fixed prompt embeddings (GPU job; see below) and exits when no job is given.

Outputs (OUTDIR, created; each file written to a temp name then renamed)
    input.png  image fed to the model, key resolution (bit-exact copy of key_photo.png / keep_rgb.png)
    mask.png   mask fed to the model, key resolution, {0,255}
    raw.png    OSOR's own output (its alpha latent blend, NO pixel paste-back: the paper setting) resized back to the
               key resolution with bicubic (as their script does)
    alpha.png  predicted alpha (sigmoid of the alpha head, latent grid upsampled bilinearly as in their script) at key
               resolution, 0-255; it may extend beyond the mask (shadows/reflections) - that is the point of OSOR
    comp.png   raw inside the mask, input bit-exact outside (our hard paste, no band)
    stats.json method, backbone, mode, model paths (+ OSOR clone commit), prompt (recorded, ignored), fixed prompt,
               seed, steps (recorded, ignored), model_t, guidance, work_resolution [w,h], seconds (inference only),
               load_seconds, leak_outside_mask (mean |raw - input| in 0-255 outside a 4 px square dilation of the mask;
               for OSOR this includes VAE reconstruction error and alpha spill: raw is a full VAE decode), alpha stats,
               weight-load check, peak_gpu_gb

Weights (resolved at RUNTIME, nothing is downloaded: HF_HUB_OFFLINE=1 is set unless the caller set it)
    OSOR       QinmingZhou/OSOR: osor-sdxlinpainting/weights/sdxlinpainting_phase2.pth,
               osor-fluxfill/weights/fluxfill_phase2.pth                       in $HF_HUB_CACHE
    Base sdxl  diffusers/stable-diffusion-xl-1.0-inpainting-0.1 (only the fp16-variant safetensors were downloaded;
               the variant is detected per subfolder and injected with small from_pretrained wrappers set on their
               modules at runtime - their files are not edited)
    Base flux  black-forest-labs/FLUX.1-Fill-dev (diffusers folders)
    Default $HF_HUB_CACHE = /leonardo_work/IscrC_EditGS/hf_cache_si. Snapshot dirs: newest complete one under
    models--<org>--<name>/snapshots/* (refs/main preferred; sharded weights need every shard); --base_dir / --weights
    override. The checkpoint must exist (their loader silently falls back to random init; ours refuses) and after
    loading every checkpoint key must have landed in the model (their load uses strict=False and only prints counts).
    Checked on the login node with a meta-device model (diffusers 0.39 / peft 0.17): the 1544 SDXL keys and the FLUX
    keys match the model's trainable parameters exactly.

Fixed prompt (why --prompt is ignored)
    OSOR was trained with one fixed prompt, "Remove the instance of object" (configs/phase2.yaml), whose text
    embeddings are cached once and reused; inference never encodes another prompt. --prompt / job "prompt" is only
    written to stats.json. The cache lives at <clone>/<osor-...>/pretrained_weights/fixed_prompt_embeds.pt. If it is
    missing (or --recache_prompts), the main run first builds it with their scripts/cache_prompts.py (imported, run
    with a temp copy of configs/phase2.yaml whose base path / output path point at our snapshot / cache file), then
    frees the text encoders. sdxl: CLIP-L + bigG text encoders (fp16 variant); flux: their code loads the whole
    FluxFillPipeline to the GPU (~34 GB, fits an A100 64 GB) and calls encode_prompt (T5 max_sequence_length 512).

Defaults and why
    --res: sdxl 512 (their README; rule = their _calculate_resize_dimensions: short side -> res, both sides rounded UP
        to multiples of 16; images whose short side is below res are only rounded up). flux 1024 (their flux script
        has no flag; rule: long side capped at res, both sides floored to multiples of 16). E.g. 779x520 -> sdxl 768x512,
        flux 768x512. The rule is re-implemented here (so --dry_run needs no model code) and checked against theirs at
        runtime. Never cropped: image bicubic (theirs), mask nearest then binarised; output resized back.
    --model_t 400, --guidance 30 (flux only): model.model_t / model.guidance_scale of configs/phase2.yaml, equal to
        their inference defaults. LoRA rank / target modules also come from that config (equal to their hard-coded
        lists). --steps is accepted for CLI compatibility and ignored: OSOR is one step.
    Seed: torch.manual_seed(seed) right before each infer(); their code draws the noise (and the VAE posterior sample)
        from the global CUDA generator, so results are reproducible on the same GPU type.
    Memory: sdxl ~8 GB, flux ~27 GB (bf16 transformer + fp32 LoRA) on the GPU, no offload needed on an A100 64 GB.
    The CLIP ConvNeXt backbone in the config (clip_backbone) is only used by the training discriminator (SMMPatchGAN);
    inference never imports it (open_clip / vision_aided_loss are not installed and not needed).
    --dry_run: no model, the "output" is a blurred, slightly shifted copy of the input and alpha = mask; checks I/O,
        resizing, the paste and the leak metric on the CPU (login node).
"""
import sys

# the si_inp venv imports the qwenedit env's packages (/leonardo_scratch/fast/IscrC_EditGS/..., writable by us):
# never write .pyc files there (also set PYTHONDONTWRITEBYTECODE=1 in the job for the interpreter's own start-up)
sys.dont_write_bytecode = True

import argparse
import glob
import json
import os
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image, ImageFilter

HF_CACHE_DEFAULT = "/leonardo_work/IscrC_EditGS/hf_cache_si"
OSOR_CLONE = "/leonardo_work/IscrC_EditGS/repos/osor"
OSOR_REPO = "QinmingZhou/OSOR"
MODES = {"photo": ("key_photo.png", "hole.png"), "keep": ("keep_rgb.png", "g_mask.png"),
         # foot (2026-11-30): removal render + footprint HIDDEN mask (si_footprint.py), no K-obs
         "foot": ("removal_render.png", "footprint/mask_hidden.png")}
BACKBONES = {
    "sdxl": {"dir": "osor-sdxlinpainting", "base_repo": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
             "weights": "osor-sdxlinpainting/weights/sdxlinpainting_phase2.pth", "default_res": 512,
             "infer_class": "SDXLInferenceEnhance", "base_key": "sdxl_base",
             "need": ["model_index.json", "scheduler/scheduler_config.json", "unet/config.json", "vae/config.json"],
             "weights_subdirs": ["unet", "vae"], "text_subdirs": ["text_encoder", "text_encoder_2"]},
    "flux": {"dir": "osor-fluxfill", "base_repo": "black-forest-labs/FLUX.1-Fill-dev",
             "weights": "osor-fluxfill/weights/fluxfill_phase2.pth", "default_res": 1024,
             "infer_class": "FluxInferenceEnhance", "base_key": "flux_base",
             "need": ["model_index.json", "scheduler/scheduler_config.json", "transformer/config.json",
                      "transformer/diffusion_pytorch_model.safetensors.index.json", "vae/config.json",
                      "vae/diffusion_pytorch_model.safetensors"],
             "weights_subdirs": [], "text_subdirs": ["text_encoder", "text_encoder_2"]},
}
# expected shapes of the cached fixed-prompt embeddings (prompt_embeds, pooled_prompt_embeds), batch 1
EMBED_SHAPES = {"sdxl": ((1, 77, 2048), (1, 1280)), "flux": ((1, 512, 4096), (1, 768))}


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


def _snapshots(cache, repo):
    root = os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots")
    snaps = sorted(glob.glob(os.path.join(root, "*")), key=os.path.getmtime, reverse=True)
    ref = os.path.join(os.path.dirname(root), "refs", "main")
    if os.path.exists(ref):  # prefer the snapshot refs/main points to
        h = open(ref).read().strip()
        snaps.sort(key=lambda s: os.path.basename(s) != h)
    return root, snaps


def detect_variant(folder):
    """None if full-precision weights exist in `folder`, 'fp16' if only *.fp16.* weights exist, else 'missing'."""
    names = set(os.listdir(folder)) if os.path.isdir(folder) else set()
    full = [n for n in names if n.endswith((".safetensors", ".bin", ".safetensors.index.json", ".bin.index.json"))
            and ".fp16." not in n]
    if any(os.path.exists(os.path.join(folder, n)) for n in full):
        return None
    if any(".fp16." in n and os.path.exists(os.path.join(folder, n)) for n in names):
        return "fp16"
    return "missing"


def _base_ok(snap, spec, with_text):
    if not _files_ok(snap, spec["need"]):
        return False
    subs = spec["weights_subdirs"] + (spec["text_subdirs"] if with_text else [])
    return all(detect_variant(os.path.join(snap, s)) != "missing" for s in subs)


def resolve_paths(a, spec, with_text):
    cache = os.environ.get("HF_HUB_CACHE", HF_CACHE_DEFAULT)
    if a.base_dir:
        if not _base_ok(a.base_dir, spec, with_text):
            raise FileNotFoundError(f"{a.base_dir}: incomplete base model")
        base = a.base_dir
    else:
        root, snaps = _snapshots(cache, spec["base_repo"])
        base = next((s for s in snaps if _base_ok(s, spec, with_text)), None)
        if base is None:
            raise FileNotFoundError(f"no complete snapshot of {spec['base_repo']} under {root}; still downloading?")
    if a.weights:
        w = a.weights
    else:
        root, snaps = _snapshots(cache, OSOR_REPO)
        w = next((os.path.join(s, spec["weights"]) for s in snaps if os.path.exists(os.path.join(s, spec["weights"]))),
                 os.path.join(root, "<missing>", spec["weights"]))
    if not os.path.isfile(w):
        raise FileNotFoundError(f"OSOR phase-2 weights not found: {w}")
    code = os.path.join(OSOR_CLONE, spec["dir"])
    pe = a.prompt_embeds or os.path.join(code, "pretrained_weights", "fixed_prompt_embeds.pt")
    return {"base": base, "weights": w, "prompt_embeds": pe, "osor_code": code, "osor_commit": _git_head(OSOR_CLONE)}


def _git_head(repo):
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30).stdout.strip() or None
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------- image helpers
def load_rgb(p):
    return Image.open(p).convert("RGB")


def load_mask(p):
    return (np.array(Image.open(p).convert("L")) > 127).astype(np.uint8) * 255


def work_size(backbone, W, H, res):
    """Re-implementation of OSOR's _calculate_resize_dimensions (checked against theirs once the model is loaded)."""
    if backbone == "sdxl":  # osor-sdxlinpainting/scripts/inference_enhance.py
        if min(W, H) < res:
            nw, nh = W, H
        elif W < H:
            nw, nh = res, int(H * res / W)
        else:
            nw, nh = int(W * res / H), res
        return (nw + 15) // 16 * 16, (nh + 15) // 16 * 16
    # flux: osor-fluxfill/scripts/inference_enhance.py (MAX_LENGTH cap, floor to 16)
    if max(W, H) > res:
        s = res / float(max(W, H))
        W, H = max(1, int(W * s)), max(1, int(H * s))
    return max(16, (W // 16) * 16), max(16, (H // 16) * 16)


def to_work(img, mask, wh):
    img_w = img.resize(wh, Image.BICUBIC)  # their scripts: image BICUBIC, mask NEAREST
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


def alpha_stats(alpha, mask, px=4):
    a = np.asarray(alpha, np.float32) / 255.0
    m = mask > 127
    out = ~dilate(mask, px)
    return {"alpha_mean_in_mask": round(float(a[m].mean()), 4) if m.any() else None,
            "alpha_frac_lt05_in_mask": round(float((a[m] < 0.5).mean()), 4) if m.any() else None,
            "alpha_frac_gt05_outside_dilated_mask": round(float((a[out] > 0.5).mean()), 4) if out.any() else None}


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
class _VariantLoader:
    """Stand-in for a class whose from_pretrained is called by OSOR code: adds variant='fp16' when the requested
    (sub)folder only holds *.fp16.* weights. Set as a module attribute of their modules; their files stay untouched."""

    def __init__(self, cls):
        self.cls = cls

    def from_pretrained(self, path, *args, **kw):
        folder = os.path.join(path, kw.get("subfolder") or "")
        v = detect_variant(folder)
        if v == "fp16" and "variant" not in kw:
            kw["variant"] = "fp16"
            print(f"[osor] {self.cls.__name__}: loading fp16 variant from {folder}", flush=True)
        return self.cls.from_pretrained(path, *args, **kw)


def _import_file(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _osor_on_path(code):
    """Put the backbone dir first so `src` resolves to it (namespace package, no __init__.py)."""
    for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
        del sys.modules[k]
    if code in sys.path:
        sys.path.remove(code)
    sys.path.insert(0, code)


def load_config(code):
    from omegaconf import OmegaConf
    return OmegaConf.load(os.path.join(code, "configs", "phase2.yaml"))


def cache_prompts(backbone, spec, paths, cfg, force):
    """Run their scripts/cache_prompts.py with a temp config pointing at our base snapshot and cache path."""
    pe = paths["prompt_embeds"]
    if os.path.exists(pe) and not force:
        return False
    import torch
    from omegaconf import OmegaConf
    code = paths["osor_code"]
    _osor_on_path(code)
    mod = _import_file(f"osor_{backbone}_cache_prompts", os.path.join(code, "scripts", "cache_prompts.py"))
    if backbone == "sdxl":  # text encoders are fp16-variant only in our snapshot
        mod.CLIPTextModel = _VariantLoader(mod.CLIPTextModel)
        mod.CLIPTextModelWithProjection = _VariantLoader(mod.CLIPTextModelWithProjection)
    os.makedirs(os.path.dirname(pe), exist_ok=True)
    tmp_pe = pe + f".tmp{os.getpid()}.pt"
    c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    c.model[spec["base_key"]] = paths["base"]
    c.model.prompt_embeds_path = tmp_pe
    with tempfile.TemporaryDirectory() as td:
        yp = os.path.join(td, "phase2.yaml")
        OmegaConf.save(c, yp)
        print(f"[osor] caching fixed prompt '{cfg.model.fixed_prompt}' -> {pe}", flush=True)
        mod.cache_prompts(yp)
    os.replace(tmp_pe, pe)
    del mod
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return True


def check_prompt_cache(backbone, pe, fixed_prompt):
    import torch
    d = torch.load(pe, map_location="cpu")
    shp = (tuple(d["prompt_embeds"].shape), tuple(d["pooled_prompt_embeds"].shape))
    out = {"prompt": d.get("prompt"), "shapes": [list(s) for s in shp]}
    out["ok"] = d.get("prompt") == fixed_prompt and shp == EMBED_SHAPES[backbone]
    if not out["ok"]:
        raise RuntimeError(f"prompt cache {pe} does not match: {out}, expected '{fixed_prompt}' {EMBED_SHAPES[backbone]}")
    return out


def build_model(backbone, spec, paths, cfg, model_t, guidance):
    import torch
    code = paths["osor_code"]
    _osor_on_path(code)
    inf = _import_file(f"osor_{backbone}_inference_enhance", os.path.join(code, "scripts", "inference_enhance.py"))
    gen = sys.modules["src.models.generator"]
    # `src` is a namespace package: a regular `src` package anywhere on PYTHONPATH would win over it
    if not os.path.realpath(gen.__file__).startswith(os.path.realpath(code) + os.sep):
        raise RuntimeError(f"src.models.generator resolved to {gen.__file__}, not under {code}; clean PYTHONPATH")
    if backbone == "sdxl":
        gen.UNet2DConditionModel = _VariantLoader(gen.UNet2DConditionModel)
    inf.AutoencoderKL = _VariantLoader(inf.AutoencoderKL)
    lora = cfg.model.lora
    kw = dict(base_model_path=paths["base"], weight_path=paths["weights"], prompt_embeds_path=paths["prompt_embeds"],
              lora_modules=list(lora.modules), lora_rank=int(lora.rank), model_t=int(model_t), device="cuda",
              weight_dtype=torch.bfloat16)
    if backbone == "flux":
        kw["guidance_scale"] = float(guidance)
    model = getattr(inf, spec["infer_class"])(**kw)

    # their loader uses strict=False and only prints counts: verify every checkpoint key landed in the model
    sd = torch.load(paths["weights"], map_location="cpu", mmap=True, weights_only=True)
    ck = {k.replace("module.", "").replace("_orig_mod.", "") for k in sd}
    mk = set(model.G.state_dict().keys())
    trainable = {n for n, p in model.G.named_parameters() if "lora_" in n or ".conv_out." in n or n.endswith(
        "base_model.model.proj_out.weight") or n.endswith("base_model.model.proj_out.bias")}
    check = {"ckpt_keys": len(ck), "ckpt_keys_not_in_model": len(ck - mk),
             "lora_or_head_params_not_in_ckpt": len(trainable - ck)}
    check["ok"] = check["ckpt_keys_not_in_model"] == 0 and check["lora_or_head_params_not_in_ckpt"] == 0
    del sd
    if not check["ok"]:
        raise RuntimeError(f"OSOR weights did not load cleanly: {check}; e.g. {sorted(ck - mk)[:3]} "
                           f"{sorted(trainable - ck)[:3]}")
    return model, inf, check


def run_model(backbone, model, inf, img_w, mask_w, job, res):
    import torch
    from torchvision.transforms.functional import to_tensor
    W, H = img_w.size
    model.model_t = int(job["model_t"])
    if backbone == "flux":
        model.guidance_scale = float(job["guidance"])
    lq = to_tensor(img_w).unsqueeze(0).to(model.device)
    m = to_tensor(mask_w).unsqueeze(0).to(model.device)  # {0,1}
    torch.manual_seed(int(job["seed"]))
    torch.cuda.manual_seed_all(int(job["seed"]))
    res_pil, alpha_pils = model.infer(lq=lq, mask=m, return_type="pil")
    return res_pil[0].convert("RGB"), alpha_pils[0].convert("L")


def run_dummy(img_w, mask_w):
    """CPU stand-in for the model: blurred input, shifted by 3 grey levels everywhere; alpha = mask."""
    a = np.asarray(img_w.filter(ImageFilter.GaussianBlur(6)), np.int16) + 3
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), mask_w.copy()


# ------------------------------------------------------------------------------------------------------------ jobs
def do_job(job, ctx):
    a, backbone = ctx["args"], ctx["backbone"]
    method = f"osor_{backbone}"
    K, mode = job["key_dir"], job["mode"]
    if mode not in MODES:
        raise ValueError(f"mode must be photo|keep, got {mode}")
    out = job["out"] or os.path.join(K, "inp2d", f"{method}_{mode}")
    img_name, mask_name = MODES[mode]
    img = load_rgb(os.path.join(K, img_name))
    mask = load_mask(os.path.join(K, mask_name))
    W, H = img.size
    if mask.shape != (H, W):
        raise ValueError(f"{K}: {mask_name} is {mask.shape[::-1]}, {img_name} is {(W, H)}")
    os.makedirs(out, exist_ok=True)  # only once the inputs are known to be readable
    res = int(job["res"])
    wh = work_size(backbone, W, H, res)
    if ctx["inf"] is not None:  # our rule must equal theirs
        theirs = ctx["inf"]._calculate_resize_dimensions(W, H, res)
        if tuple(theirs) != tuple(wh):
            raise RuntimeError(f"work size mismatch: ours {wh}, OSOR's {theirs}")
    img_w, mask_w = to_work(img, mask, wh)

    peak = None
    t0 = time.time()
    if not mask.any():
        raw_w, alpha_w, note = img_w, Image.new("L", wh, 0), "empty mask: no generation, raw = input"
    elif a.dry_run:
        (raw_w, alpha_w), note = run_dummy(img_w, mask_w), "dry_run: dummy output (blur + 3), alpha = mask, no model"
    else:
        import torch
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        raw_w, alpha_w = run_model(backbone, ctx["model"], ctx["inf"], img_w, mask_w, job, res)
        torch.cuda.synchronize()
        note = ""
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
    secs = time.time() - t0
    if raw_w.size != wh:
        raise RuntimeError(f"model returned {raw_w.size}, expected {wh}")

    # their scripts resize the result back with BICUBIC; empty mask: raw is the input itself (no resampling round trip)
    raw = img.copy() if not mask.any() else raw_w.resize((W, H), Image.BICUBIC)
    alpha = alpha_w.resize((W, H), Image.BILINEAR)  # their paste_back resizes alpha with BILINEAR
    comp = compose(raw, img, mask)
    leak = leak_outside(raw, img, mask, 4)
    assert np.array_equal(comp[mask == 0], np.asarray(img)[mask == 0])

    save_png(img, os.path.join(out, "input.png"))
    save_png(mask, os.path.join(out, "mask.png"))
    save_png(raw, os.path.join(out, "raw.png"))
    save_png(alpha, os.path.join(out, "alpha.png"))
    save_png(comp, os.path.join(out, "comp.png"))
    stats = {"method": method, "backbone": backbone, "mode": mode, "key_dir": K, "image": img_name,
             "mask": mask_name, "model_paths": ctx["paths"], "weight_load_check": ctx["load_check"],
             "prompt_cache_check": ctx["prompt_check"],
             "prompt": job["prompt"], "prompt_used": False, "fixed_prompt": ctx["fixed_prompt"],
             "seed": int(job["seed"]), "steps": int(job["steps"]), "steps_used": 1,
             "model_t": int(job["model_t"]), "guidance": float(job["guidance"]) if backbone == "flux" else None,
             "res": res, "key_resolution": [W, H], "work_resolution": list(wh),
             "mask_fraction": float((mask > 0).mean()), "seconds": round(secs, 3),
             "load_seconds": round(ctx["load_seconds"], 2), "leak_outside_mask": round(leak, 4),
             **alpha_stats(alpha, mask, 4), "paste_back_in_raw": False,
             "peak_gpu_gb": None if peak is None else round(peak, 3), "dry_run": bool(a.dry_run), "note": note}
    save_json(stats, os.path.join(out, "stats.json"))
    print(f"[{method}] {K} {mode}: work {wh}, {secs:.2f}s, leak {leak:.2f}, alpha_in {stats['alpha_mean_in_mask']}, "
          f"peak {stats['peak_gpu_gb']} GB -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="OSOR one-step object-removal adapter (see module docstring)")
    ap.add_argument("--backbone", choices=list(BACKBONES), default="sdxl")
    ap.add_argument("--key_dir", default="")
    ap.add_argument("--mode", choices=list(MODES), default="photo")
    ap.add_argument("--out", default="", help="default K/inp2d/osor_<backbone>_<mode>")
    ap.add_argument("--jobs", default="", help="JSON list of {key_dir, mode, out, prompt, [seed, res, model_t, ...]}")
    ap.add_argument("--prompt", default="", help="recorded only: OSOR always uses its fixed prompt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1, help="recorded only: OSOR is one step")
    ap.add_argument("--res", type=int, default=0, help="sdxl: short side (default 512); flux: long-side cap (1024)")
    ap.add_argument("--model_t", type=int, default=0, help="default: model.model_t of configs/phase2.yaml (400)")
    ap.add_argument("--guidance", type=float, default=0.0, help="flux only; default model.guidance_scale (30)")
    ap.add_argument("--base_dir", default="", help="base model snapshot (SDXL-Inpainting 0.1 / FLUX.1-Fill-dev)")
    ap.add_argument("--weights", default="", help="OSOR phase-2 .pth")
    ap.add_argument("--prompt_embeds", default="", help="default <clone>/<backbone dir>/pretrained_weights/"
                                                         "fixed_prompt_embeds.pt")
    ap.add_argument("--cache_prompts", action="store_true", help="write the fixed prompt embeddings if missing; "
                                                                  "exits after that when no job is given")
    ap.add_argument("--recache_prompts", action="store_true", help="rewrite the fixed prompt embeddings")
    ap.add_argument("--dry_run", action="store_true", help="no model: dummy output, CPU only")
    a = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_CACHE", HF_CACHE_DEFAULT)
    backbone, spec = a.backbone, BACKBONES[a.backbone]
    method = f"osor_{backbone}"
    code = os.path.join(OSOR_CLONE, spec["dir"])
    cfg = load_config(code)
    model_t = a.model_t or int(cfg.model.model_t)
    guidance = a.guidance or float(cfg.model.get("guidance_scale", 30.0))

    shared = {"prompt": a.prompt, "seed": a.seed, "steps": a.steps, "res": a.res or spec["default_res"],
              "model_t": model_t, "guidance": guidance}
    if a.jobs:
        raw_jobs = json.load(open(a.jobs))
    elif a.key_dir:
        raw_jobs = [{"key_dir": a.key_dir, "mode": a.mode, "out": a.out}]
    elif a.cache_prompts or a.recache_prompts:
        raw_jobs = []
    else:
        ap.error("give --key_dir, --jobs or --cache_prompts")
    jobs = []
    for j in raw_jobs:
        jj = dict(shared)
        jj.update({k: v for k, v in j.items() if v is not None})
        jj.setdefault("out", "")
        jj.setdefault("mode", "photo")
        jobs.append(jj)

    need_cache = not a.dry_run and (a.cache_prompts or a.recache_prompts or bool(jobs))
    paths = resolve_paths(a, spec, with_text=need_cache and (a.recache_prompts or not os.path.exists(
        a.prompt_embeds or os.path.join(code, "pretrained_weights", "fixed_prompt_embeds.pt"))))
    print(f"[{method}] paths: {json.dumps(paths, indent=1)}\n[{method}] fixed prompt: '{cfg.model.fixed_prompt}', "
          f"model_t {model_t}, guidance {guidance if backbone == 'flux' else '-'}, lora r{cfg.model.lora.rank}",
          flush=True)

    ctx = {"args": a, "backbone": backbone, "paths": paths, "model": None, "inf": None, "load_check": None,
           "prompt_check": None, "fixed_prompt": str(cfg.model.fixed_prompt), "load_seconds": 0.0}
    if need_cache:
        t0 = time.time()
        made = cache_prompts(backbone, spec, paths, cfg, a.recache_prompts)
        ctx["prompt_check"] = check_prompt_cache(backbone, paths["prompt_embeds"], ctx["fixed_prompt"])
        print(f"[{method}] prompt cache {'written' if made else 'present'} ({time.time() - t0:.0f}s): "
              f"{ctx['prompt_check']}", flush=True)
    if not jobs:
        return

    if not a.dry_run:
        t0 = time.time()
        ctx["model"], ctx["inf"], ctx["load_check"] = build_model(backbone, spec, paths, cfg, model_t, guidance)
        ctx["load_seconds"] = time.time() - t0
        print(f"[{method}] model loaded in {ctx['load_seconds']:.0f}s, weight check {ctx['load_check']}", flush=True)

    failed = 0
    for j in jobs:
        try:
            do_job(j, ctx)
        except Exception as e:  # one bad key view must not kill the batch
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"[{method}] FAILED {j.get('key_dir')} {j.get('mode')}: {type(e).__name__}: {e}", flush=True)
    print(f"[{method}] done: {len(jobs) - failed}/{len(jobs)} ok", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
