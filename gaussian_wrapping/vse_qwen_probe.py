"""Lever-1 Qwen reference-binding probe (reply 26; GLOSSARY.md section 9, "Q-probe").

WHY: it1's K1 edit drifts from K0's look although K0's edited key rides into Qwen as a second input image — the k1
prompt never SAYS what image 2 is, so the model is free to treat it as decoration (lever 1 of reply 26: bind the
reference through the prompt before touching seeds or strengths). The probe re-edits the SAME K1 photo under three
arms that only vary how the reference is bound:

  Q0  it1's existing edit (qwen/k1/edit.png) reused as the baseline — nothing is rerun;
  Q1  a role-stating prompt (Q1_PROMPT: image 1 = the scene to edit, image 2 = the same scene already edited,
      match its snow, keep the bulldozer yellow), the FULL K0 edited key as reference, seed 0;
  Q2  the Q1 prompt with the reference CROPPED to the bulldozer (yellow-mask bbox grown 1.5x about its centre):
      does a reference that is mostly bulldozer bind the object's look harder?
  Q3  (only when asked) the Q1 prompt at true_cfg 2.5: does a weaker text pull keep more of the reference?
  Q4a/Q4b (reply 28) the Q4_PROMPT with EXPLICIT snow quantities (Q1 bound the colour but delivered light frost
      instead of K0's snow caps + deep table snow), full-key reference, seeds 0 / 2 (snow placement varies by seed
      and this is the arm it1b commits to).

CPU here, GPU through vace_edit.py qwen. "request" writes the per-variant request jsons (+ the reference pngs)
OUTSIDE the it-run's step graph — default <run>/qwen_probe/, NEVER under qwen/k1* (those are vse_s3 done-files, and
slurm/vse_s3.sh's args/qwen_*.txt flag record would invalidate the finished k1 chain on any prompt change). Each
request carries its own "prompt" (and Q3 its "true_cfg"), honored per request by cmd_qwen since the reply-26
additive edit, so ONE pipeline load serves all arms. "grid" builds the titled comparison grid and advisory Lab
numbers after the job (metrics are advisory ONLY: the user judges visually, 2026-11-28).

Identity guard (2026-11-28, mirror of vse_s3's k1_repaint guard: "never silently re-hardened"): cmd_qwen resumes on
the done file, so a re-run of "request" with a new prompt/seed/crop would otherwise leave OLD edits that the GPU job
skips as finished and the grid then presents as the NEW treatment. Three fences: (1) every request records its
reference png's sha256 and "request" DELETES an arm's edit.png/stats.json when the request it rewrites differs from
the one on disk (a changed --crop_grow changes ref_q2's sha, so Q2 goes stale too); (2) slurm/qwen_probe.sh refuses
an arm whose existing stats.json disagrees with its request; (3) "grid" refuses when any arm's stats.json
prompt/seed (/true_cfg for Q3) disagree with probe.json — a stale edit never reaches a conclusion silently.

    python gaussian_wrapping/vse_qwen_probe.py request --run output/editing/fv/mip360_kitchen/g3_loop/it1 \
        [--s2run output/editing/vse/mip360_kitchen/s2/depth_warp] [--variants Q1,Q2,Q3] [--out <run>/qwen_probe]
    sbatch slurm/qwen_probe.sh                  # vace_edit.py qwen on <out>/q*_request.json, one pipeline load
    python gaussian_wrapping/vse_qwen_probe.py grid --run output/editing/fv/mip360_kitchen/g3_loop/it1

vse_s3.py is deliberately NOT imported (its module ctx is heavy and another session owns in-flight edits there);
the zoom-box helper is a local mirror of vse_s3._zoom_box.
"""
import argparse
import hashlib
import json
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vse_s1 as s1  # noqa: E402
import vse_s2 as s2  # noqa: E402
from beags import composite_metrics as cmet  # noqa: E402
from beags import vse_masks as vm  # noqa: E402

# The role-stating prompt (lever 1): unlike it1's KEY_PROMPT it names what each input image IS, so the model has to
# bind the reference instead of guessing its role.
Q1_PROMPT = ("Image 1 is the scene to edit. Image 2 shows the same scene from another viewpoint, already edited. "
             "Turn image 1 into the same snowy winter scene as image 2: match image 2's snow amount and texture, "
             "and keep the LEGO bulldozer the same yellow colour with the same light snow dusting as in image 2. "
             "Keep every object, the layout and the camera view of image 1 exactly the same.")
Q3_TRUE_CFG = 2.5            # Q3: weaker text pull than the k1 default 4.0
# Q4 (reply 28): Q1 bound the COLOUR but not the snow AMOUNT (light frost instead of K0's snow caps + deep table
# snow). The amount is structural - no colour transfer reaches it - so the prompt states it explicitly. Two seeds
# (Q4a = 0, Q4b = 2) because snow placement varies by seed and this is the arm it1b would commit to.
Q4_PROMPT = ("Image 1 is the scene to edit. Image 2 shows the same scene from another viewpoint, already edited. "
             "Turn image 1 into exactly the same snowy winter scene as image 2. Match image 2's snow amount: thick "
             "fresh snow covering the whole table and the table runner completely, and snow piled on the LEGO "
             "bulldozer's roof, cab, bucket and tracks as in image 2. The bulldozer's yellow must stay as saturated "
             "as in image 2. Keep every object, the layout and the camera view of image 1 exactly the same.")
# Q5 (reply 37, user-directed "continue from the composite"): the INPUT already shows the kept edit-1 pixels, so
# style consistency comes from the input pixels, not instruction-following (the input-level form of SDEdit
# seeding). Q5a = K pixels (K_dir) from the keep, everything else K1's ORIGINAL photo (the clean seed, bakes no
# render defects); Q5b = the user's literal form, everything else the g2f START RENDER (risk: baking its glassy
# shell into the key - the paste-back and same-view gate contain K only). An 8 px feather at the K boundary
# INSIDE THE INPUT ONLY, so Qwen does not read a hard cut as an object edge.
Q5_ADD = ("Image 1 is partially edited: some regions already show the finished snow. Complete the edit on the "
          "remaining regions so they continue the edited regions seamlessly and match image 2 exactly, with the "
          "same snow amount, snow texture and bulldozer colour.")
Q5_PROMPT = Q4_PROMPT + " " + Q5_ADD
Q5_FEATHER_PX = 8
CROP_GROW = 1.5              # Q2: the yellow bbox grown this much about its centre
MIN_YELLOW_PX = 32           # stray yellow pixels dropped before the bbox (vse_masks.remove_small)
ZOOM_OBJ = "0.28,0.22,0.75,0.75"   # the run's recorded bulldozer zoom (vse_s3 --zoom_obj default)
VARIANTS = ("Q1", "Q2", "Q3", "Q4a", "Q4b", "Q5a", "Q5b")
TITLES = {"Q0": "Q0: it1 edit (old prompt)", "Q1": "Q1: role-stating prompt", "Q2": "Q2: + ref cropped to bulldozer",
          "Q3": f"Q3: + true_cfg {Q3_TRUE_CFG}", "Q4a": "Q4a: + explicit snow amount (seed 0)",
          "Q4b": "Q4b: + explicit snow amount (seed 2)",
          "Q5a": "Q5a: continue-from-composite input (photo fill)",
          "Q5b": "Q5b: continue-from-composite input (g2f render fill)"}
# per-arm (prompt, seed override, true_cfg): None seed = the CLI --seed; the identity guards carry these per arm
ARM = {"Q1": (Q1_PROMPT, None, None), "Q2": (Q1_PROMPT, None, None), "Q3": (Q1_PROMPT, None, Q3_TRUE_CFG),
       "Q4a": (Q4_PROMPT, 0, None), "Q4b": (Q4_PROMPT, 2, None),
       "Q5a": (Q5_PROMPT, 0, None), "Q5b": (Q5_PROMPT, 0, None)}
Q5_FILL = {"Q5a": "orig.png", "Q5b": "start_render.png"}   # the non-K fill of each Q5 input (k1/<file> of the run)


def build_q5_input(run, name, out):
    """Reply 37: the Q5 seed image - K pixels (the RAW directional K, k1/K_dir.png) from the keep image,
    everything else the arm's fill (photo / g2f render), blended with an 8 px feather at the K boundary inside
    the INPUT only. Needs a run whose k1_keep ran under a directional --k_source (K_dir.png; it1b has it) -
    loud refusal otherwise. -> the saved input path."""
    import torch
    for f in ("K_dir.png", "keep_rgb.png", Q5_FILL[name]):
        if not os.path.exists(run("k1", f)):
            raise SystemExit(f"[qwen_probe] {name}: {run('k1', f)} missing - the Q5 seed needs a directional-keep "
                             f"run (k1_keep with --k_source pole_b writes K_dir.png; use --run .../it1b)")
    K = s2.load_mask(run("k1", "K_dir.png")).bool()
    keep = s2.load_img(run("k1", "keep_rgb.png"))
    fill = s2.load_img(run("k1", Q5_FILL[name]))
    if fill.shape != keep.shape:
        raise SystemExit(f"[qwen_probe] {name}: fill {tuple(fill.shape)} vs keep {tuple(keep.shape)} size mismatch")
    # feather: distance-free approximation via repeated dilation - weight 1 inside the eroded K, ramping to 0
    # outside K over Q5_FEATHER_PX, exactly like vse_masks.band_weight's linear ramp but on the input image only
    w = K.float()
    m = K.clone()
    for i in range(Q5_FEATHER_PX):
        m = vm.dilate(m, 1)
        w = torch.maximum(w, m.float() * (1.0 - (i + 1) / (Q5_FEATHER_PX + 1)))
    inp = (w[None] * keep.float() + (1 - w[None]) * fill.float()).clamp(0, 1)
    p = os.path.join(out, f"input_{name.lower()}.png")
    s2.save_png(p, inp)
    return p


def sha256_file(path):
    """sha256 of a file (the reference png's identity inside a request). Local mirror of vse_s3._sha256 — vse_s3 is
    not imported here, see the module docstring."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zoom_box(spec, W, H):
    """'x0,y0,x1,y1' (relative) -> an int pixel crop box matched to the frame aspect (the grid resizes every tile to
    one size, so an off-aspect crop would distort): the shorter side grows about the box centre, clamped into the
    image. Local mirror of vse_s3._zoom_box (vse_s3 is not imported here, see the module docstring)."""
    x0, y0, x1, y1 = (float(v) for v in spec.split(","))
    bx0, by0, bx1, by1 = x0 * W, y0 * H, x1 * W, y1 * H
    bw, bh = max(bx1 - bx0, 1.0), max(by1 - by0, 1.0)
    if bw / bh > W / H:
        grow = bw * H / W - bh
        by0, by1 = by0 - grow / 2, by1 + grow / 2
    else:
        grow = bh * W / H - bw
        bx0, bx1 = bx0 - grow / 2, bx1 + grow / 2
    bw, bh = bx1 - bx0, by1 - by0
    bx0 = min(max(bx0, 0.0), W - bw) if bw <= W else 0.0
    by0 = min(max(by0, 0.0), H - bh) if bh <= H else 0.0
    return (int(round(bx0)), int(round(by0)), int(round(min(bx0 + bw, W))), int(round(min(by0 + bh, H))))


def bulldozer_bbox(img, grow=CROP_GROW):
    """The bulldozer's bounding box in an edited key: yellow pixels (composite_metrics.yellow_mask on Lab, hue
    70-100 deg and C* > 30) with stray specks dropped, the bbox of what remains grown `grow`x about its centre and
    clamped to the image. img (3, H, W) in [0, 1] -> (x0, y0, x1, y1) ints. Raises when the key holds no yellow
    region: a snow-only crop would be a near-uniform reference that check_live_image refuses downstream — fail here,
    naming the cause, instead of shipping a request that aborts on the GPU."""
    m = vm.remove_small(cmet.yellow_mask(cmet.rgb_to_lab(img)), MIN_YELLOW_PX)
    if not bool(m.any()):
        raise SystemExit(f"[qwen_probe] no yellow (bulldozer) region of >= {MIN_YELLOW_PX} px in the key: cannot "
                         f"build Q2's cropped reference (a crop without the object would be near-uniform and "
                         f"check_live_image would refuse it); check the key image")
    ys, xs = m.nonzero(as_tuple=True)
    H, W = m.shape
    x0, x1 = float(xs.min()), float(xs.max()) + 1.0
    y0, y1 = float(ys.min()), float(ys.max()) + 1.0
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * grow, (y1 - y0) / 2 * grow
    return (max(0, int(round(cx - hw))), max(0, int(round(cy - hh))),
            min(W, int(round(cx + hw))), min(H, int(round(cy + hh))))


def load_base_request(run):
    """it1's k1 request: the probe inherits K1's photo path and output size from it (same conventions, zero chance
    of editing the wrong photo). Loud refusal when the run has none — a probe without the real k1 photo is a
    different experiment."""
    p = run("qwen", "k1_request.json")
    if not os.path.exists(p):
        raise SystemExit(f"[qwen_probe] {p} not found: the probe inherits K1's photo and size from the it-run's k1 "
                         f"request (run vse_s3 k1_keep first, or point --run at a finished it-run)")
    return vm.read_request(p, "qwen")


def probe_dir(a, run):
    return os.path.abspath(a.out) if a.out else run("qwen_probe")


def parse_variants(spec):
    canon = {v.upper(): v for v in VARIANTS}   # case-insensitive in, canonical casing out (Q4a, not Q4A)
    names = [canon.get(v.strip().upper(), v.strip()) for v in spec.split(",") if v.strip()]
    bad = [v for v in names if v not in VARIANTS]
    if bad or not names:
        raise SystemExit(f"[qwen_probe] unknown variant(s) {bad or spec!r}: --variants takes a comma list of "
                         f"{', '.join(VARIANTS)} (Q0 is it1's existing edit, never re-run)")
    return names


def cmd_request(a):
    run = s2.Run(os.path.abspath(a.run))
    out = probe_dir(a, run)
    os.makedirs(out, exist_ok=True)
    base = load_base_request(run)
    W, H = int(base["width"]), int(base["height"])
    s2run = s2.Run(os.path.abspath(a.s2run))
    kp = s2run("key", "keyframe_aligned.png")
    if not os.path.exists(kp):
        kp = s2run("prep", "keyframe.png")
    if not os.path.exists(kp):
        raise SystemExit(f"[qwen_probe] no K0 edited key under {a.s2run} (key/keyframe_aligned.png or "
                         f"prep/keyframe.png): the probe needs K0's edit as the reference")
    Wk, Hk = Image.open(kp).size
    I_key, _, key_path = s2.load_key(s2run, Wk, Hk)        # native size: the reference is never resampled here
    ref_full = os.path.join(out, "ref_q1.png")             # copied in, so the probe dir is self-contained
    s2.save_png(ref_full, I_key)
    names = parse_variants(a.variants)
    box = None
    if "Q2" in names:
        box = bulldozer_bbox(I_key, a.crop_grow)
        s2.save_png(os.path.join(out, "ref_q2.png"), I_key[:, box[1]:box[3], box[0]:box[2]])

    def write(name, ref_path, true_cfg=None, prompt=Q1_PROMPT, seed=None, image=None):
        d = {"image": os.path.realpath(image or base["image"]), "reference": os.path.realpath(ref_path),
             "reference_sha256": sha256_file(ref_path),  # identity: a --crop_grow change changes ref_q2's sha
             "out": os.path.join(out, name, "edit.png"), "done": os.path.join(out, name, "stats.json"),
             "width": W, "height": H, "seed": a.seed if seed is None else int(seed), "prompt": prompt}
        if true_cfg is not None:
            d["true_cfg"] = float(true_cfg)
        rq = os.path.join(out, f"{name}_request.json")
        # identity guard (mirror of vse_s3's k1_repaint guard, 2026-11-28): outputs generated under ANOTHER request
        # are deleted and re-requested, never silently reused — cmd_qwen resumes on the done file, so without this a
        # re-run with a new prompt/seed/crop would skip every arm and the grid would show the OLD treatment.
        old = None
        if os.path.exists(rq):
            try:
                old = json.load(open(rq))
            except Exception:
                old = None                     # unreadable request = unknown provenance = stale
        new = vm.write_request(rq, "qwen", d)
        if old != new:
            stale = [p for p in (d["done"], d["out"], os.path.splitext(d["out"])[0] + "_grid.jpg")
                     if os.path.exists(p)]
            for p in stale:
                os.remove(p)
            if stale:
                print(f"[qwen_probe] {name}: the request changed -> deleted stale output(s) {stale} (an edit of the"
                      f" OLD request must never pass for the new treatment; re-run slurm/qwen_probe.sh)")
        return new

    reqs, arm_specs = [], {}
    for v in names:
        name = v.lower()
        prompt, seed, tcfg = ARM[v]
        img = build_q5_input(run, v, out) if v in Q5_FILL else None   # reply 37: the continue-from-composite seed
        d = write(name, os.path.join(out, "ref_q2.png") if v == "Q2" else ref_full, tcfg, prompt, seed, image=img)
        arm_specs[v] = {"prompt": d["prompt"], "seed": d["seed"],
                        **({"true_cfg": d["true_cfg"]} if "true_cfg" in d else {}),
                        **({"input": d["image"]} if img else {})}
        reqs.append(os.path.join(out, f"{name}_request.json"))
    s2.dump(os.path.join(out, "probe.json"),
            {"variants": names, "seed": a.seed, "image": os.path.realpath(base["image"]),
             "key": os.path.realpath(key_path), "bbox_q2": list(box) if box else None, "crop_grow": a.crop_grow,
             "q0_edit": run("qwen", "k1", "edit.png"), "prompt": Q1_PROMPT, "true_cfg_q3": Q3_TRUE_CFG,
             "arm_specs": arm_specs})
    print(f"[qwen_probe] {len(reqs)} request(s) in {out} ({', '.join(names)}); run them with:\n"
          f"  sbatch --export=ALL,RUN={run.root},OUT={out} slurm/qwen_probe.sh")
    return reqs


def cmd_grid(a):
    run = s2.Run(os.path.abspath(a.run))
    out = probe_dir(a, run)
    pj = os.path.join(out, "probe.json")
    if not os.path.exists(pj):
        raise SystemExit(f"[qwen_probe] {pj} not found: run `vse_qwen_probe.py request` first")
    probe = json.load(open(pj))
    cols = [("K1 photo (input)", probe["image"]), ("Q0: it1 edit (old prompt)", probe["q0_edit"])]
    cols += [(TITLES[v], os.path.join(out, v.lower(), "edit.png")) for v in probe["variants"]]
    cols += [("K0 edited key (style reference)", probe["key"])]
    missing = [p for _, p in cols if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"[qwen_probe] missing image(s) {missing}: the grid compares FINISHED edits; run the qwen "
                         f"job (slurm/qwen_probe.sh) first, and check the it1 run for Q0")
    # identity cross-check (2026-11-28, mirror of the k1_repaint guard): every probe arm's stats.json (what the GPU
    # job actually ran) must agree with probe.json (what the user asked for) — cmd_qwen resumes on the done file, so
    # a stale edit of an OLDER prompt/seed would otherwise be presented as the new treatment. Q0 is exempt: it IS
    # it1's old-prompt edit, that is its whole point.
    for v in probe["variants"]:
        sp = os.path.join(out, v.lower(), "stats.json")
        if not os.path.exists(sp):
            raise SystemExit(f"[qwen_probe] {sp} missing: {v}'s edit cannot be tied to a request (stats.json is "
                             f"cmd_qwen's done file, written last) — run slurm/qwen_probe.sh to completion first")
        st = json.load(open(sp))
        spec = (probe.get("arm_specs") or {}).get(v)
        if spec is not None:                   # per-arm prompt/seed (Q4, reply 28); older probe.json: the shared keys
            want = {"prompt": spec["prompt"], "seed": spec["seed"]}
            if "true_cfg" in spec:
                want["true_cfg_scale"] = spec["true_cfg"]
        else:
            want = {"prompt": probe["prompt"], "seed": probe["seed"]}
            if v == "Q3":
                want["true_cfg_scale"] = probe["true_cfg_q3"]
        bad = {k: {"ran": st.get(k), "probe": w} for k, w in want.items() if st.get(k) != w}
        if bad:
            raise SystemExit(f"[qwen_probe] {v}: {sp} was generated under ANOTHER request than probe.json describes "
                             f"({bad}); the edit on disk is a stale treatment — re-run `vse_qwen_probe.py request` "
                             f"(it deletes stale outputs) and resubmit slurm/qwen_probe.sh before the grid")
    tiles = [Image.open(p).convert("RGB") for _, p in cols]
    zooms = [im.crop(zoom_box(a.zoom_obj, *im.size)) for im in tiles]
    s1.save_grid(os.path.join(out, "grid_qprobe.jpg"),
                 [("full frame", tiles), ("bulldozer zoom", zooms)], [t for t, _ in cols], a.grid_width,
                 header=f"Q-probe (lever 1, reply 26): does telling Qwen what image 2 IS bind K0's look? seed "
                        f"{probe['seed']}; codes in GLOSSARY.md section 9 — judge VISUALLY, Lab numbers advisory")
    # advisory only (user 2026-11-28: metrics are misleading, judge visually): Lab snow/yellow distance vs K0's key
    I_key = s2.load_img(probe["key"])
    mets = {"advisory": "k0_consistency Lab distance vs K0's edited key (snow + yellow classes); ADVISORY only — "
                        "the winner is picked visually on grid_qprobe.jpg",
            "variants": {}}
    for title, p in cols[1:-1]:
        code = title.split(":")[0]
        mets["variants"][code] = cmet.k0_consistency(s2.load_img(p), I_key)
        d = mets["variants"][code]["distance"]
        print(f"[qwen_probe] {code}: k0 Lab distance {'n/a' if d is None else f'{d:.2f}'} (advisory)")
    s2.dump(os.path.join(out, "metrics.json"), mets)
    print(f"[qwen_probe] grid -> {os.path.join(out, 'grid_qprobe.jpg')}")
    return mets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("request", "grid"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True, help="the it-run dir (holds qwen/k1_request.json and qwen/k1/)")
        p.add_argument("--out", default="", help="probe dir OUTSIDE the step graph (default <run>/qwen_probe)")
        if name == "request":
            p.add_argument("--s2run", default="output/editing/vse/mip360_kitchen/s2/depth_warp",
                           help="the S2 run whose edited key is the reference (vse_s2.load_key)")
            p.add_argument("--variants", default="Q1,Q2", help=f"comma list of {','.join(VARIANTS)}")
            p.add_argument("--crop_grow", type=float, default=CROP_GROW, help="Q2 bbox growth about its centre")
            p.add_argument("--seed", type=int, default=0, help="one seed for every arm: only prompt/reference vary")
        else:
            p.add_argument("--zoom_obj", default=ZOOM_OBJ, help="relative bulldozer zoom box x0,y0,x1,y1")
            p.add_argument("--grid_width", type=int, default=360, help="grid tile width in px")
    a = ap.parse_args(argv)
    return {"request": cmd_request, "grid": cmd_grid}[a.cmd](a)


if __name__ == "__main__":
    main()
