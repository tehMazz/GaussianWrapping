"""INS arm QF, step 1: Qwen-Image-Edit-2511 harmonizes rendered composites, one image per call (qwenedit env, GPU).

    python gaussian_wrapping/insertion/qwen_harmonize.py --images <dir>/views/*.png --out <dir> --noun "vase of
        sunflowers" --surface "wooden table" [--seed 0 --steps 30 --true_cfg 4.0] [--extra "<sentence>"]
One pipeline load; resume: an output that exists is skipped. Single input image, no reference (HANDOFF_INPAINT 7b:
cross-view references make Qwen copy the reference's viewpoint). Writes <out>/<name>.png at the input size,
<out>/<name>_pair.jpg (input | output) and <out>/qwen.json (prompt, seed, timings).
"""
import argparse
import glob
import json
import os
import time

PROMPT = ("The {noun} in this photo was pasted in digitally and does not match the scene. Make it look like it was "
          "really photographed here: relight the {noun} so its brightness, colour temperature, contrast and shading "
          "match the light in this scene, and add a realistic soft contact shadow on the {surface} where it touches "
          "it, plus a cast shadow consistent with the scene's light direction. Do not move, resize, rotate or reshape "
          "the {noun}, keep all its parts and details. Do not change anything else in the photo: keep the camera "
          "view, the background and every other object exactly the same.")


def main(a):
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image
    files = []
    for pat in a.images:
        files += sorted(glob.glob(pat))
    os.makedirs(a.out, exist_ok=True)
    prompt = PROMPT.format(noun=a.noun, surface=a.surface) + (" " + a.extra if a.extra else "")
    todo = [f for f in files if not os.path.exists(os.path.join(a.out, os.path.basename(f)))]
    log = {"prompt": prompt, "seed": a.seed, "steps": a.steps, "true_cfg": a.true_cfg, "items": []}
    if todo:
        t0 = time.time()
        pipe = QwenImageEditPlusPipeline.from_pretrained(a.qwen, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        log["load_s"] = time.time() - t0
        for f in todo:
            t1 = time.time()
            src = Image.open(f).convert("RGB")
            out = pipe(image=[src], prompt=prompt, negative_prompt=" ", num_inference_steps=a.steps,
                       true_cfg_scale=a.true_cfg, guidance_scale=1.0,
                       generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
            out = out.convert("RGB").resize(src.size, Image.LANCZOS)
            name = os.path.basename(f)
            out.save(os.path.join(a.out, name))
            pair = Image.new("RGB", (src.width * 2, src.height))
            pair.paste(src, (0, 0))
            pair.paste(out, (src.width, 0))
            pair.save(os.path.join(a.out, os.path.splitext(name)[0] + "_pair.jpg"), quality=90)
            log["items"].append({"in": f, "out": os.path.join(a.out, name), "s": time.time() - t1})
            print(f"[qwen_harmonize] {f} ({time.time() - t1:.0f} s)", flush=True)
    old = os.path.join(a.out, "qwen.json")
    if os.path.exists(old):
        prev = json.load(open(old))
        log["items"] = prev.get("items", []) + log["items"]
    json.dump(log, open(old, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--noun", required=True)
    ap.add_argument("--surface", required=True)
    ap.add_argument("--extra", default="")
    ap.add_argument("--qwen", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--true_cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
