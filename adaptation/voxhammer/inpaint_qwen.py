#!/usr/bin/env python3
"""Qwen-Image-Edit-2511 stand-in for utils/inpaint.py (ours; FLUX.1-Fill-dev is gated, HTTP 403 for us).

Same contract as utils/inpaint.py:
    in : --image_path (2d_render.png, RGBA or RGB), --mask_path (2d_mask.png, white = edit), --prompt
    out: <output_dir>/2d_edit.png  plus copies of the inputs as 2d_render.png and 2d_mask.png
Differences:
  * Qwen-Image-Edit is an instruction editor, not a masked inpainter, so the mask is shown to it as a
    flat grey fill of the dilated mask (--mask_hint gray, default) and the prompt is wrapped in an
    instruction (--template, `{prompt}` is replaced by --prompt with its final period removed);
  * Qwen's output is resized to the input size and composited over the input (RGBA -> white
    background, as utils/inpaint.py does) inside the mask dilated by --dilate_px with a --feather_px
    blur, so 2d_edit.png equals the render outside the edit region. FLUX's output was 1024x1024
    whatever the input size; ours always has the input size.
  * the raw Qwen output is kept as raw_2d_edit.png, the image Qwen saw as qwen_input.png.

Run with the existing Qwen env, offline:
    HF_HUB_OFFLINE=1 HF_HUB_CACHE=/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub \
    /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python adaptation/inpaint_qwen.py \
        --image_path assets/example/images/2d_render.png --mask_path assets/example/images/2d_mask.png \
        --output_dir ../output/voxhammer/example/smoke_qwen --prompt "A dog."
"""
import argparse
import os
import shutil

import numpy as np
import torch
from PIL import Image, ImageFilter

TEMPLATE = ("Fill the flat grey area with {prompt}, matching the style, lighting, materials and viewpoint of the "
            "rest of the image. Keep everything outside the grey area exactly unchanged.")
TEMPLATE_NOHINT = "Change the image so that it shows {prompt}. Keep everything else exactly unchanged."


def to_rgb_white(image):
    if image.mode == "RGBA":
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        bg.paste(image, (0, 0), image)
        return bg.convert("RGB")
    return image.convert("RGB")


def dilate(mask_bin, px):
    m = Image.fromarray((mask_bin * 255).astype(np.uint8))
    if px > 0:
        m = m.filter(ImageFilter.MaxFilter(2 * px + 1))
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image_path", default="assets/example/images/2d_render.png")
    p.add_argument("--mask_path", default="assets/example/images/2d_mask.png")
    p.add_argument("--output_dir", default="outputs/images")
    p.add_argument("--prompt", default="A dog.")
    p.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    p.add_argument("--mask_hint", choices=["gray", "none"], default="gray")
    p.add_argument("--template", default=None, help="instruction with a {prompt} placeholder")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--true_cfg_scale", type=float, default=4.0)
    p.add_argument("--dilate_px", type=int, default=8)
    p.add_argument("--feather_px", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_offload", action="store_true", help="keep the whole pipeline on the GPU")
    args = p.parse_args()

    image = to_rgb_white(Image.open(args.image_path))
    mask_l = Image.open(args.mask_path).convert("L")
    if mask_l.size != image.size:
        mask_l = mask_l.resize(image.size, Image.NEAREST)
    mask_bin = (np.asarray(mask_l) > 127).astype(np.float32)
    if mask_bin.sum() == 0:
        raise ValueError(f"empty mask: {args.mask_path}")
    mask_dil = dilate(mask_bin, args.dilate_px)

    qin = image
    if args.mask_hint == "gray":
        arr = np.asarray(image).copy()
        arr[np.asarray(mask_dil) > 127] = 128
        qin = Image.fromarray(arr)
    template = args.template or (TEMPLATE if args.mask_hint == "gray" else TEMPLATE_NOHINT)
    instruction = template.format(prompt=args.prompt.strip().rstrip("."))
    print(f"instruction: {instruction!r}", flush=True)

    from diffusers import QwenImageEditPlusPipeline
    pipe = QwenImageEditPlusPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    if args.no_offload:
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    edited = pipe(image=[qin], prompt=instruction, negative_prompt=" ", num_inference_steps=args.steps,
                  true_cfg_scale=args.true_cfg_scale, guidance_scale=1.0,
                  generator=torch.Generator("cuda").manual_seed(args.seed)).images[0]
    raw = edited.convert("RGB")
    edited = raw.resize(image.size, Image.LANCZOS)

    alpha = np.asarray(mask_dil.filter(ImageFilter.GaussianBlur(args.feather_px)), np.float32)[..., None] / 255.0
    alpha = np.maximum(alpha, np.asarray(mask_dil, np.float32)[..., None] / 255.0)  # full weight inside
    comp = alpha * np.asarray(edited, np.float32) + (1 - alpha) * np.asarray(image, np.float32)

    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(args.output_dir, "2d_edit.png")
    Image.fromarray(comp.round().clip(0, 255).astype(np.uint8)).save(out)
    raw.save(os.path.join(args.output_dir, "raw_2d_edit.png"))
    qin.save(os.path.join(args.output_dir, "qwen_input.png"))
    for src, name in ((args.image_path, "2d_render.png"), (args.mask_path, "2d_mask.png")):
        dst = os.path.join(args.output_dir, name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy(src, dst)
    print(f"Inpainting completed! {out} ({image.size[0]}x{image.size[1]}), raw Qwen {raw.size}; "
          f"inputs copied to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
