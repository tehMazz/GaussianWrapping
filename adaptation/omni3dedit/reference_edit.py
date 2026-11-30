#!/usr/bin/env python3
"""Edited cond view for an Omni-3DEdit appearance / global edit, with Qwen-Image-Edit-2511 (qwenedit env).

Same model and sampler settings as reference.py (40 steps, true CFG 4, seed 0, CPU offload), but the
instruction is free-form and the compositing is optional:

- ``--mask`` absent (global edit): the whole Qwen frame is the reference, resized to the photo.
- ``--mask`` given (object edit): Qwen's pixels are kept only inside the mask (4 px Gaussian feather,
  full weight inside the mask), the photo everywhere else -- reference.py's removal compositing.

    <out>/<stem>.png        what Omni-3DEdit consumes (cond_view)
    <out>/raw_<stem>.png    raw Qwen output, resized to the photo
    <out>/prompt.json       instruction + settings (one record per stem under "per_image")

Several ``--image`` (and as many ``--mask``, in the same order) are edited in one process with the pipeline
loaded once, each with the same prompt and seed (scene_global.sbatch VARIANT=perchunk: one anchor per chunk).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def composite(photo: Image.Image, edited: Image.Image, mask: Image.Image, feather_px: int) -> Image.Image:
    """reference.py's compositing: feathered mask, full weight inside it."""
    m = np.asarray(mask.convert("L"), dtype=np.float32)[..., None] / 255.0
    alpha = np.asarray(mask.convert("L").filter(ImageFilter.GaussianBlur(feather_px)), dtype=np.float32)[..., None] / 255.0
    alpha = np.maximum(alpha, m)
    out = alpha * np.asarray(edited, np.float32) + (1 - alpha) * np.asarray(photo, np.float32)
    return Image.fromarray(out.round().clip(0, 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, nargs="+", required=True, help="Source photo(s) of the anchor view(s).")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--mask", type=Path, nargs="+",
                        help="Object mask(s) (255 = edit), one per --image; absent = global edit, no compositing.")
    parser.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--feather_px", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    masks = args.mask or [None] * len(args.image)
    assert len(masks) == len(args.image), f"{len(args.image)} --image but {len(masks)} --mask"

    import torch
    from diffusers import QwenImageEditPlusPipeline

    pipe = QwenImageEditPlusPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for image, mask in zip(args.image, masks):
        photo = Image.open(image).convert("RGB")
        edited = pipe(image=[photo], prompt=args.prompt, negative_prompt=" ",
                      num_inference_steps=args.steps, true_cfg_scale=args.true_cfg_scale, guidance_scale=1.0,
                      generator=torch.Generator("cuda").manual_seed(args.seed)).images[0]
        edited = edited.convert("RGB").resize(photo.size, Image.LANCZOS)
        stem = image.stem
        edited.save(args.out / f"raw_{stem}.png")
        final = composite(photo, edited, Image.open(mask), args.feather_px) if mask else edited
        final.save(args.out / f"{stem}.png")
        records.append({"stem": stem, "mask": str(mask) if mask else None})
        print(f"reference {stem}: {args.prompt!r} mask={mask} -> {args.out / (stem + '.png')}", flush=True)
    (args.out / "prompt.json").write_text(json.dumps({
        "stem": records[0]["stem"], "stems": [r["stem"] for r in records], "prompt": args.prompt,
        "mask": records[0]["mask"], "per_image": records, "model": args.model, "steps": args.steps,
        "true_cfg_scale": args.true_cfg_scale, "feather_px": args.feather_px, "seed": args.seed}, indent=1))
    if torch.cuda.is_available():
        print(f"[qwen] torch peak GPU allocated: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
