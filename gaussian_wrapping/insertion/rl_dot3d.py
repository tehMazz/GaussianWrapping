"""RL-A1 (relighting study, docs/handoff/HANDOFF_RELIGHT.md): DOT3D relights the inserted object in every frame.

    # si_inp env (/leonardo_work/IscrC_EditGS/si_envs/si_inp, the FLUX env; qwenedit lacks protobuf), GPU
    python gaussian_wrapping/insertion/rl_dot3d.py --clip <rl dir>/clip_orbit --out <rl dir>/dot3d [--limit 8]
        [--seed 0] [--steps 4] [--views <dir of <view>.png composites> --views_aux <aux/views dir>]
        [--dot3d <weights folder>] [--flux <folder with vae, text_encoder, text_encoder_2, tokenizer, tokenizer_2>]
The whole run is scripts/dot3d_match.sh (clip -> this -> colour-only fit -> comparison renders).

DOT3D (Inria, "Lighting-Consistent Object Transfer Across Radiance Fields", weights nviolante/dot3d, research-only
licence) is a FLUX.1-schnell fine-tune: input = the composite render + a mask of the pasted object (white = object),
output = the whole frame with the object relit and its shadow drawn. One image at a time, 4 steps, empty prompt.

Our wrapper instead of the upstream one (wrappers/wrapper_dot3d.py), because that one
  - loads everything in fp32 (about 67 GB, does not fit an A100 64 GB): here bf16;
  - downloads FLUX.1-schnell (gated): here the VAE, CLIP and T5 of the on-disk FLUX.1-Fill-dev (the same public
    models; sizes equal, files not byte-identical, so the smoke sheet is the check) and schnell's scheduler written
    by hand (shift 1.0, no dynamic shifting);
  - imports einops (not installed) and uses a random seed by default: here permute and a fixed seed.
The pipeline class itself is DOT3D's own file, loaded from the weights folder (never copied into this repo).

Weights folder (--dot3d, or the env variable DOT3D_DIR; the same layout on Leonardo, on OneDrive and on the VM):
    pipeline_dot3d.py, LICENSE, image-mask/transformer/, flux_parts/{vae,text_encoder,text_encoder_2,tokenizer,
    tokenizer_2}, CHECKSUMS.sha256.   --flux (or DOT3D_FLUX) defaults to <weights folder>/flux_parts.
--text_once 1 (default): the prompt is always empty, so it is encoded once, by the text encoders alone on the GPU,
and they are dropped before the transformer is loaded there. Same pictures (checked: no pixel differs), lower peak
GPU memory (stats.json: peak_gpu_gb). 0 = everything on the GPU, prompt encoded per frame (the study's behaviour).

Mask: the object's visible pixels in that frame: object alpha > 0.5 and the object not behind the scene
(obj_depth <= scene_depth * 1.02, or no scene there), from <clip>/aux/orbit.
Writes <out>/frames/<name>.png (DOT3D's full frame; rl_fit.py --mode A cuts out the edit region itself),
<out>/masks/<name>.png, <out>/sheet.jpg and <out>/stats.json (seconds per frame, peak GPU memory).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402

DOT3D = os.environ.get("DOT3D_DIR", "/leonardo_work/IscrC_EditGS/weights/dot3d")
FLUX = os.environ.get("DOT3D_FLUX", "")   # "" = <weights folder>/flux_parts
PARTS = ("vae", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2")


def missing_files(dot3d, flux, variant="image-mask"):
    """-> the paths DOT3D needs and that are not there (empty list = ready)."""
    need = [os.path.join(dot3d, "pipeline_dot3d.py"), os.path.join(dot3d, variant, "transformer", "config.json")]
    need += [os.path.join(flux, p) for p in PARTS]
    return [p for p in need if not os.path.exists(p)]


def visible_mask(objalpha, obj_depth, scene_depth, tol=0.02):
    """object pixels that are not hidden behind the scene. objalpha in [0, 1]; depths HxW, 0 = empty."""
    front = (scene_depth <= 0) | (obj_depth <= scene_depth * (1 + tol))
    return (objalpha > 0.5) & (obj_depth > 0) & front


def pad16(x):
    """HxWxC -> reflect-padded to multiples of 16 (bottom and right)."""
    h, w = x.shape[:2]
    return np.pad(x, ((0, (16 - h % 16) % 16), (0, (16 - w % 16) % 16), (0, 0)), mode="reflect")


def load_pipe(dot3d, flux, variant, text_once=True):
    """-> (pipeline on the GPU, the encoded empty prompt or None). text_once: the two text encoders go to the GPU
    alone, encode the empty prompt and are dropped BEFORE the transformer is moved there, so the three never sit
    on the GPU together."""
    import torch
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
    spec = importlib.util.spec_from_file_location("pipeline_dot3d", os.path.join(dot3d, "pipeline_dot3d.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dt = torch.bfloat16
    pipe = mod.DOT3DHarmonizationPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False,
                                                  base_shift=0.5, max_shift=1.15, base_image_seq_len=256,
                                                  max_image_seq_len=4096),
        vae=AutoencoderKL.from_pretrained(flux, subfolder="vae", torch_dtype=dt),
        text_encoder=CLIPTextModel.from_pretrained(flux, subfolder="text_encoder", torch_dtype=dt),
        tokenizer=CLIPTokenizer.from_pretrained(flux, subfolder="tokenizer"),
        text_encoder_2=T5EncoderModel.from_pretrained(flux, subfolder="text_encoder_2", torch_dtype=dt),
        tokenizer_2=T5TokenizerFast.from_pretrained(flux, subfolder="tokenizer_2"),
        transformer=FluxTransformer2DModel.from_pretrained(os.path.join(dot3d, variant), subfolder="transformer",
                                                           torch_dtype=dt))
    pipe.set_progress_bar_config(disable=True)
    text = None
    if text_once:
        pipe.text_encoder.to("cuda")
        pipe.text_encoder_2.to("cuda")
        text = encode_empty_prompt(pipe)
    pipe = pipe.to("cuda")
    return pipe, text


def encode_empty_prompt(pipe):
    """-> the embeddings of the empty prompt (the only prompt DOT3D is run with); the two text encoders are then
    dropped from the pipeline, which frees about 10 GB of GPU memory. (Dropped, not moved to the CPU: the pipeline
    takes its device from whichever of its parts it looks at first.)"""
    import gc

    import torch
    with torch.no_grad():
        pe, pooled, _ = pipe.encode_prompt(prompt=[""], prompt_2=None, device="cuda", max_sequence_length=512)
    pipe.text_encoder = None
    pipe.text_encoder_2 = None
    gc.collect()
    torch.cuda.empty_cache()
    return {"prompt_embeds": pe, "pooled_prompt_embeds": pooled}


def relight(pipe, image_u8, mask_bool, steps, seed, text=None):
    """image_u8 HxWx3, mask_bool HxW -> DOT3D's frame, HxWx3 uint8. text = encode_empty_prompt(pipe), or None to
    encode the empty prompt in this call."""
    import torch
    h, w = image_u8.shape[:2]
    T = lambda x: (torch.tensor(pad16(x)).permute(2, 0, 1)[None].float().cuda() * 2 - 1)  # noqa: E731
    img = T(image_u8.astype(np.float32) / 255)
    msk = T(np.repeat(mask_bool[..., None].astype(np.float32), 3, -1))
    out = pipe(conditional_images=[msk, img], reference_image=None, num_inference_steps=steps,
               guidance_scale=0, diffusion_steps=1, max_sequence_length=512, height=img.shape[2],
               width=img.shape[3], generator=torch.Generator(device="cuda").manual_seed(seed),
               **(text or {"prompt": [""]}))[0][0]
    return np.asarray(out.convert("RGB"))[:h, :w]


def main(a):
    import torch
    cams = json.load(open(os.path.join(a.clip, "cameras.json")))["orbit"]
    names = [c["name"] for c in cams]
    if a.limit:
        names = [names[i] for i in np.linspace(0, len(names) - 1, a.limit).round().astype(int)]
    jobs = [(n, os.path.join(a.clip, "src", n + ".png"), os.path.join(a.clip, "aux", "orbit")) for n in names]
    if a.views:
        jobs += [(os.path.splitext(f)[0], os.path.join(a.views, f), a.views_aux) for f in sorted(os.listdir(a.views))
                 if f.endswith(".png")]
    miss = missing_files(a.dot3d, a.flux, a.variant)
    if miss:
        raise SystemExit("[rl_dot3d] missing: " + ", ".join(miss) + " (set --dot3d / --flux or DOT3D_DIR)")
    t0 = time.time()
    pipe, text = load_pipe(a.dot3d, a.flux, a.variant, a.text_once)
    t_load = time.time() - t0
    C.log(f"DOT3D loaded in {t_load:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    rows, secs = [], []
    for i, (name, img_p, aux) in enumerate(jobs):
        img = C.load_rgb(img_p)
        oa = C.load_rgb(os.path.join(aux, name + "_objalpha.png"))[..., 0].astype(np.float32) / 255
        m = visible_mask(oa, np.load(os.path.join(aux, name + "_obj_depth.npy")),
                         np.load(os.path.join(aux, name + "_scene_depth.npy")))
        t1 = time.time()
        out = relight(pipe, img, m, a.steps, a.seed, text)
        secs.append(time.time() - t1)
        C.save_png(os.path.join(a.out, "frames", name + ".png"), out)
        C.save_png(os.path.join(a.out, "masks", name + ".png"), (m * 255).astype(np.uint8))
        if i % max(1, len(jobs) // 8) == 0 and len(rows) < 8:
            diff = np.abs(out.astype(np.float32) - img.astype(np.float32)).mean(-1)
            rows.append(([img, np.repeat((m * 255).astype(np.uint8)[..., None], 3, -1), out,
                          np.repeat(np.clip(diff * 4, 0, 255).astype(np.uint8)[..., None], 3, -1)], name))
        if i % 10 == 0:
            C.log(f"{i + 1}/{len(jobs)} {name}: {secs[-1]:.1f} s")
    C.titled_grid([r for r, _ in rows], ["composite render (input)", "object mask (input)", "DOT3D output",
                                         "change x4 (white = changed)"],
                  os.path.join(a.out, "sheet.jpg"), width=360, row_titles=[n for _, n in rows])
    C.json_dump({"frames": len(jobs), "seconds_load": t_load, "seconds_per_frame": float(np.mean(secs[1:] or secs)),
                 "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9, "steps": a.steps, "seed": a.seed,
                 "variant": a.variant, "flux_parts": a.flux, "text_once": bool(a.text_once)},
                os.path.join(a.out, "stats.json"))
    C.log(f"wrote {a.out}: {len(jobs)} frames, {np.mean(secs[1:] or secs):.1f} s per frame, peak "
          f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="clip folder of rl_prep.py clip (src/, aux/orbit/, cameras.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only this many frames, spread over the path (smoke)")
    ap.add_argument("--views", default="", help="optional dir of extra composites <name>.png (training views)")
    ap.add_argument("--views_aux", default="", help="their aux dir (<name>_objalpha.png, _obj_depth.npy, ...)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="image-mask")
    ap.add_argument("--dot3d", default=DOT3D)
    ap.add_argument("--flux", default=FLUX, help="default: <--dot3d>/flux_parts")
    ap.add_argument("--text_once", type=int, default=1,
                    help="1: encode the empty prompt once, then move the text encoders off the GPU")
    args = ap.parse_args()
    args.flux = args.flux or os.path.join(args.dot3d, "flux_parts")
    main(args)
