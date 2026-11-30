"""INS advisory judge: Qwen2.5-VL-7B (the text encoder shipped inside Qwen-Image-Edit-2511, it has the vision tower
and lm_head) rates how real an inserted object looks (qwenedit env, GPU, offline).

    python gaussian_wrapping/insertion/vlm_judge.py --renders <pair>/renders_final6 --place <pair>/place \
        --noun "vase of sunflowers" --out <pair>/judge.json

For every training view of the render dir and every variant folder (except the target scene), a crop around the object
(the projected object box x 1.6, as render_views.py's grid_crop) is shown alone with RATE_PROMPT; the score is the
expected digit under the model's next-token distribution restricted to "0".."9" (smooth, no text parsing). Variants
are visited in a per-view shuffled order. Writes per-view scores, the mean per variant and a rank. Advisory only:
visual judgement decides (house rule).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RATE_PROMPT = ("This photo shows a {noun} that was digitally inserted into a real scene. Rate how realistic the "
               "{noun} looks in this photo, judging only: does its lighting, brightness and colour match the scene, "
               "and does it have a believable contact shadow so that it really stands on the surface instead of "
               "floating? Answer with a single digit from 0 (obviously fake) to 9 (indistinguishable from real).")
PLACE_PROMPT = ("Look at where the {noun} stands in this photo. Is this a natural, sensible place for a {noun} in this "
                "scene - somewhere a person would really put it, on a suitable surface, not blocking or crowding other "
                "things? Ignore image quality and lighting. Answer with a single digit from 0 (absurd place) to 9 "
                "(exactly where it belongs).")
QWEN = "/leonardo_scratch/fast/IscrC_EditGS/.cache/huggingface/hub/models--Qwen--Qwen-Image-Edit-2511/snapshots"


def project(c, X):
    X = np.asarray(X, np.float64)
    w2c = np.asarray(c["w2c"])
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    return np.stack([c["fx"] * Xc[:, 0] / Xc[:, 2] + c["cx"], c["fy"] * Xc[:, 1] / Xc[:, 2] + c["cy"]], 1)


def crop_box(P, c):
    o = P["orbit"]
    cen, n = np.array(o["centre"]), np.array(P["plane"]["n"])
    e1, e2 = np.array(P["plane"]["e1"]), np.array(P["plane"]["e2"])
    r, h = P["footprint_radius"], P["height_target_units"]
    ring = np.array([cen + r * (np.cos(t) * e1 + np.sin(t) * e2) + z * n
                     for t in np.linspace(0, 2 * np.pi, 12, endpoint=False) for z in (-0.5 * h, 0.5 * h)])
    uv = project(c, ring)
    (u0, v0), (u1, v1) = uv.min(0), uv.max(0)
    cu, cv, half = (u0 + u1) / 2, (v0 + v1) / 2, 0.8 * max(u1 - u0, v1 - v0)
    return (int(max(0, cu - half)), int(max(0, cv - half)), int(min(c["W"], cu + half)), int(min(c["H"], cv + half)))


def main(a):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    snap = sorted(glob.glob(os.path.join(QWEN, "*")))[0]
    proc = AutoProcessor.from_pretrained(os.path.join(snap, "processor"))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(os.path.join(snap, "text_encoder"),
                                                               torch_dtype=torch.bfloat16).cuda().eval()
    digit_ids = [proc.tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)]
    def rate(im, prompt):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = proc(text=[text], images=[im], return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**inp).logits[0, -1].float()
        pr = torch.softmax(logits[digit_ids], 0).cpu().numpy()
        return float((pr * np.arange(10)).sum()), pr
    if a.mode == "place":  # rank candidate spots: full frames of each spot's own naive composite renders
        res = {}
        for d in a.spots:
            files = sorted(glob.glob(os.path.join(d, "*", "views", "*.png")))
            sc = []
            for f in files:
                im = Image.open(f).convert("RGB")
                im = im.resize((640, int(640 * im.height / im.width)))
                sc.append(rate(im, PLACE_PROMPT.format(noun=a.noun))[0])
            res[d] = {"mean": float(np.mean(sc)) if sc else None, "per_view": sc}
            print(f"[judge] spot {d}: {res[d]['mean']}", flush=True)
        best = max((d for d in res if res[d]["mean"] is not None), key=lambda d: res[d]["mean"])
        json.dump({"prompt": PLACE_PROMPT.format(noun=a.noun), "spots": res, "best": best}, open(a.out, "w"), indent=1)
        print(f"[judge] best spot {best}", flush=True)
        return
    P = json.load(open(os.path.join(a.place, "placement.json")))
    cams = json.load(open(os.path.join(a.renders, "cameras.json")))["views"]
    variants = sorted(d for d in os.listdir(a.renders) if os.path.isdir(os.path.join(a.renders, d, "views"))
                      and d != "target_scene")
    rng = np.random.default_rng(0)
    per = {v: [] for v in variants}
    for c in cams:
        box = crop_box(P, c)
        order = list(rng.permutation(variants))
        for v in order:
            im = Image.open(os.path.join(a.renders, v, "views", c["name"] + ".png")).convert("RGB").crop(box)
            im = im.resize((448, int(448 * im.height / max(im.width, 1))))
            msgs = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": RATE_PROMPT.format(noun=a.noun)}]}]
            text = proc.apply_chat_template(msgs, add_generation_prompt=True)
            inp = proc(text=[text], images=[im], return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**inp).logits[0, -1].float()
            pr = torch.softmax(logits[digit_ids], 0).cpu().numpy()
            per[v].append({"view": c["name"], "score": float((pr * np.arange(10)).sum()), "p": pr.round(3).tolist()})
        print(f"[judge] {c['name']}: " + ", ".join(f"{v} {per[v][-1]['score']:.2f}" for v in variants), flush=True)
    mean = {v: float(np.mean([x["score"] for x in per[v]])) for v in variants}
    rank = sorted(mean, key=lambda v: -mean[v])
    json.dump({"prompt": RATE_PROMPT.format(noun=a.noun), "mean": mean, "rank": rank, "per_view": per},
              open(a.out, "w"), indent=1)
    print("[judge] mean: " + ", ".join(f"{v} {mean[v]:.2f}" for v in rank), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="arms", choices=["arms", "place"])
    ap.add_argument("--spots", nargs="*", default=[], help="place mode: render dirs of candidate spots")
    ap.add_argument("--renders", default="")
    ap.add_argument("--place", default="")
    ap.add_argument("--noun", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
