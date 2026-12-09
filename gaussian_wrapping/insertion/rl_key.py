"""RL (relighting study, docs/handoff/HANDOFF_RELIGHT.md), step 2: relit key frames that stay on the scene's geometry.

    # qwenedit env, GPU: several Qwen-Image-Edit relights of one start render, ONE pipeline load
    python gaussian_wrapping/insertion/rl_key.py qwen --image <clip>/src/orbit000.png --depth <clip>/depth/00000.npy \
        --out <rl dir>/keys --edit "evening=<instruction>" --edit "sun=<instruction>" [--seeds 0 1] [--cfgs 4.0 2.5]
    # any env, CPU: the same post-processing for key images that already exist
    python gaussian_wrapping/insertion/rl_key.py post --image <start> --depth <depth.npy> --out <keys dir> \
        --key "evening=<raw key.png>" ...

Qwen relights well but does not keep the picture in place (2026-12-08: it zoomed out by 19 % to show the lamp, and
redrew the bulldozer). A key that is off the geometry cannot be frame 0 of a depth-controlled clip. So every candidate
is post-processed:
    <name>_c<i>_raw.png   Qwen's output
    <name>_c<i>.png       aligned: scale + shift that best lines its edges up with the start render (vse_masks.align_key)
    <name>_c<i>_lo.png    light-only: start * blur(aligned) / blur(start). The start render's own geometry and texture
                          with the candidate's smooth brightness and colour. Always on the geometry.
and scored: edge match with the start render (1 = same structure) and light change (mean colour change of the blurred
image, 0-255). Per name the candidate with the best edge match among those with a light change >= --min_change is
copied to <name>.png (aligned) and <name>_lo.png (light-only). keys_<tag>.jpg shows every candidate.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402
from insertion.rl_fit import ecorr, light_only_target, masked_blur  # noqa: E402


def light_change(src, img, valid, sigma=12.0):
    """mean absolute difference of the blurred images over valid pixels, on the 0-255 scale."""
    d = [np.abs(masked_blur(img[..., c], sigma, valid) - masked_blur(src[..., c], sigma, valid)) for c in range(3)]
    return float(np.stack(d, -1)[valid].mean() * 255)


def pick_best(cands, min_change):
    """cands: dicts with ecorr_aligned and light_change_255 -> index of the chosen one (best edge match among the
    candidates that really changed the light; if none did, the one with the largest light change)."""
    ok = [i for i, c in enumerate(cands) if c["light_change_255"] >= min_change]
    if ok:
        return max(ok, key=lambda i: cands[i]["ecorr_aligned"])
    return max(range(len(cands)), key=lambda i: cands[i]["light_change_255"])


def post_one(src, valid, raw, blur):
    """src, raw: HxWx3 float in [0, 1] -> (aligned, light-only, metrics)."""
    import torch
    from beags import vse_masks as vm
    T = lambda x: torch.tensor(x).permute(2, 0, 1)  # noqa: E731
    al, av, info = vm.align_key(T(src), T(raw), scales=np.linspace(0.80, 1.20, 81))
    al = al.permute(1, 2, 0).numpy().astype(np.float32)
    v = valid & av.numpy()
    lo = light_only_target(src, al, blur, v)
    lo[~valid] = src[~valid]
    return al, lo, {"scale": float(info["s"]), "tx": float(info["tx"]), "ty": float(info["ty"]),
                    "ecorr_raw": ecorr(raw, src, valid), "ecorr_aligned": ecorr(al, src, v),
                    "ecorr_light_only": ecorr(lo, src, valid), "light_change_255": light_change(src, al, v),
                    "light_change_lo_255": light_change(src, lo, valid)}


def finish(a, src, valid, cands, tag):
    """cands: list of (name, label, raw float image, extra dict). Writes every file and the sheet."""
    os.makedirs(a.out, exist_ok=True)
    by_name, rows, titles = {}, [], []
    for name, label, raw, extra in cands:
        al, lo, m = post_one(src, valid, raw, a.light_blur)
        i = len(by_name.setdefault(name, []))
        stem = os.path.join(a.out, f"{name}_c{i}")
        C.save_png(stem + "_raw.png", C.to_u8(raw))
        C.save_png(stem + ".png", C.to_u8(al))
        C.save_png(stem + "_lo.png", C.to_u8(lo))
        by_name[name].append(dict(m, label=label, stem=stem, **extra))
        rows.append([C.to_u8(src), C.to_u8(raw), C.to_u8(al), C.to_u8(lo)])
        titles.append(f"{name} c{i} {label}\nedge {m['ecorr_aligned']:.2f} zoom {m['scale']:.2f}")
        C.log(f"{name} c{i} ({label}): scale {m['scale']:.3f} shift ({m['tx']:.1f}, {m['ty']:.1f}), edge match raw "
              f"{m['ecorr_raw']:.3f} aligned {m['ecorr_aligned']:.3f}, light change {m['light_change_255']:.1f} / 255")
    chosen = {}
    for name, cs in by_name.items():
        j = pick_best(cs, a.min_change)
        shutil.copyfile(cs[j]["stem"] + ".png", os.path.join(a.out, name + ".png"))
        shutil.copyfile(cs[j]["stem"] + "_lo.png", os.path.join(a.out, name + "_lo.png"))
        chosen[name] = j
        C.log(f"{name}: chose c{j} ({cs[j]['label']})")
    C.titled_grid(rows, ["start render", "Qwen output", "aligned to the start (scale + shift)",
                         "light-only key (start geometry, Qwen light)"],
                  os.path.join(a.out, f"keys_{tag}.jpg"), width=416, row_titles=titles)
    C.json_dump({"image": os.path.abspath(a.image), "light_blur": a.light_blur, "min_change": a.min_change,
                 "chosen": chosen, "candidates": by_name}, os.path.join(a.out, f"keys_{tag}.json"))


def load_inputs(a):
    src = C.load_rgb(a.image).astype(np.float32) / 255
    valid = (np.load(a.depth) > 0) if a.depth else np.ones(src.shape[:2], bool)
    return src, valid


def cmd_post(a):
    src, valid = load_inputs(a)
    H, W = src.shape[:2]
    cands = []
    for kv in a.key:
        name, path = kv.split("=", 1)
        cands.append((name, os.path.basename(path), C.load_rgb(path, (W, H)).astype(np.float32) / 255, {"raw": path}))
    finish(a, src, valid, cands, a.tag)


def cmd_qwen(a):
    import time
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image
    src, valid = load_inputs(a)
    H, W = src.shape[:2]
    pil = Image.open(a.image).convert("RGB")
    pipe = QwenImageEditPlusPipeline.from_pretrained(a.qwen, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    cands = []
    for kv in a.edit:
        name, prompt = kv.split("=", 1)
        for cfg in a.cfgs:
            for seed in a.seeds:
                t0 = time.time()
                out = pipe(image=[pil], prompt=prompt, negative_prompt=" ", num_inference_steps=a.steps,
                           true_cfg_scale=cfg, guidance_scale=1.0,
                           generator=torch.Generator("cuda").manual_seed(seed)).images[0]
                raw = np.asarray(out.convert("RGB").resize((W, H), Image.LANCZOS)).astype(np.float32) / 255
                cands.append((name, f"cfg {cfg:g} seed {seed}", raw,
                              {"prompt": prompt, "cfg": cfg, "seed": seed, "seconds": time.time() - t0}))
                C.log(f"qwen {name} cfg {cfg:g} seed {seed}: {time.time() - t0:.0f} s")
    del pipe
    torch.cuda.empty_cache()
    finish(a, src, valid, cands, a.tag)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("qwen", "post"):
        p = sub.add_parser(nm)
        p.add_argument("--image", required=True, help="the start render of the key camera")
        p.add_argument("--depth", default="", help="its depth .npy (0 = empty pixel)")
        p.add_argument("--out", required=True)
        p.add_argument("--tag", default=nm, help="name of the sheet: keys_<tag>.jpg")
        p.add_argument("--light_blur", type=float, default=8.0)
        p.add_argument("--min_change", type=float, default=12.0)
        if nm == "qwen":
            p.add_argument("--edit", action="append", required=True, help='"name=instruction"')
            p.add_argument("--seeds", type=int, nargs="+", default=[0])
            p.add_argument("--cfgs", type=float, nargs="+", default=[4.0])
            p.add_argument("--steps", type=int, default=40)
            p.add_argument("--qwen", default="Qwen/Qwen-Image-Edit-2511")
        else:
            p.add_argument("--key", action="append", required=True, help='"name=raw key.png"')
    a = ap.parse_args()
    {"qwen": cmd_qwen, "post": cmd_post}[a.cmd](a)


if __name__ == "__main__":
    main()
