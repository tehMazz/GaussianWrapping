"""VSE v2 job 1 (docs/vse/vse_v2_plan.md sections 5-6): ONE Wan2.1-VACE load, then several hook arms on one stored
VACE window, each written like `vace_edit.py pixels` writes a window. Runs in the qwenedit env (diffusers 0.39.0).

    probe: python gaussian_wrapping/vace_probe.py probe --request <arc>/vace_request.json --model <VACE dir>
               --prompt "..." --hole depth --arms base0:base1:ceiling:V1:V1dn:V2:V4:V5 --arm_cfg <probe>/arm_cfg.json
               --out_root <probe> [--limit_s 1500]
    Arms run in the given order; an arm whose <out_root>/<arm>/stats.json exists is skipped (resubmit = continue);
    no new arm starts once elapsed + --arm_budget_s (190 s) would pass --limit_s, so a 30-min debug job ends cleanly.
    <probe>/arm_cfg.json (vse_v2_probe.py build writes it) holds per-arm overrides of the hook flags below plus
    "seed", "request" (another request file, e.g. V4's context window), "kind": "ceiling" (VAE encode + decode of the
    input only, no transformer: the best kept PSNR any latent method can reach) and "repro_dir" (a stored VACE dir
    whose frames this arm must reproduce: base0's wiring check, stats repro_psnr_db).

Hook flags (defaults = `vace_edit.py pixels` today; docs/vse/vace_edit_hooks.patch adds the same flags to pixels):
    --pin {off,x0}            x0-pin (V1): hold kept latent cells at the encoded input (beags/vace_hooks.py)
    --pin_cells {mask,group,none}  which cells: request-mask keep in all 4 frames (mask), cls == K (group, V2), or
                              none (hook wired with zero cells: base0's reproducibility check)
    --pin_erode 1             cell erosion of the pinned set
    --pin_release_sigma 0.0   0 = hold to the end (V1); r > 0 = pin only while sigma > r (V1dn: DATENeRF 0.775)
    --mask_mode {chain,group} group (V2): masks rebuilt from cls with own-group OR (g_dilate 16), saved to
                              <out>/mask_used/, prepare_masks patched to the group max, pin cells forced to group
    --init_sigma 1.0          < 1 (V5): start at the step whose sigma is nearest to it (0.92 / 0.923 -> step 6 of
                              30, s0 0.92317) from (1 - s0) enc(input) + s0 noise
    --scheduler {unipc,euler} the sampler (euler = FlowMatchEulerDiscreteScheduler, shift --flow_shift; fallback)

Request extras honoured here (written by vse_v2_probe.py build): "cls_dir" (default <rgb_dir>/../cls: L PNGs, 0 = K,
1 = B, 2 = G), "offset" (V4 context window: arc frame 1 sits at window frame `offset`, arc frame 0 = K0 at
offset - 1; frames/, input/ and every metric are written in ARC numbering, the raw window in frames_window/), and
"disparity_range" [lo, hi] (the depth hole uses this range instead of the percentiles over depth_dir, so a context
window keeps the arc's own hole images).

stats.json (written last) = run_pixels' fields + the hook config and:
    kept_psnr_db_pooled        raw VACE vs input (rgb_dir) on mask-keep pixels of the mask USED, frames 1..kept-1
    kept_psnr_reqmask_pooled   the same on the REQUEST mask (one pixel set for every arm)
    kept_psnr_Kclass_raw       the same on ALL cls == K pixels (identical set for every arm; V2 comparable)
    ring_psnr_db               on the paste-back colour ring: K pixels within 8 px of a non-K pixel
                               (vse_masks.paste_back: ring = dilate(blend, 8) & ~blend, blend = M & non-K = non-K)
    bring_psnr_db              on the B pixels within 8 px of K (the other side of the seam; input = anchor render)
    ring_gain_a / ring_gain_b  paste-back colour gains (ring_colour_match), mean over the accepted frames
    k_drift                    on the pixels of the cells V1 pins (request mask, erode 1): how far VACE moved
                               copied K content (lower for V1dn by design); k_drift_own on this arm's pinned cells
    repro_psnr_db              mean per-frame PSNR vs <repro_dir>/frames (base0)
    encode_seconds             VAE encodes this arm ran itself (0 when the per-process cache had them)
    encode_seconds_uncached    what this arm's extra encodes cost uncached (x0-pin / layout start): the plan's time
                               bar counts it, because every real `pixels --pin x0` window pays it
    pin_channel_conflict       pinned cells whose mask-channel token says generate (vace_hooks.pin_channel_conflict:
                               with chain masks latent 0, whose stock channel reads frame 1; V4's last context latent)
"""
import argparse
import json
import math
import os
import sys
import time
from argparse import Namespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vace_edit as ve  # noqa: E402  (read-only: load_pipe, pixel_inputs, kept_psnr, titled_grid, NEG, load_rgb)
from beags import vace_hooks as vh  # noqa: E402
from beags import vse_masks as vm  # noqa: E402

T_PROC = time.time()
HOOK_DEFAULTS = {"pin": "off", "pin_cells": "mask", "pin_erode": 1, "pin_release_sigma": 0.0, "mask_mode": "chain",
                 "init_sigma": 1.0, "g_dilate": 16}
ARM_KEYS = set(HOOK_DEFAULTS) | {"seed", "request", "kind", "repro_dir", "scheduler", "note"}
RING_PX = 8


# ====================================================================== flags
def add_hook_args(p):
    """The VSE v2 hook flags (probe CLI and, through docs/vse/vace_edit_hooks.patch, vace_edit.py pixels)."""
    p.add_argument("--pin", choices=["off", "x0"], default="off",
                   help="x0-pin (V1): hold kept latent cells at the encoded input through sampling")
    p.add_argument("--pin_cells", choices=["mask", "group", "none"], default="mask",
                   help="cells to pin: request-mask keep in all frames of the latent group / cls == K (V2) / none "
                        "(the hook wired with zero cells: base0)")
    p.add_argument("--pin_erode", type=int, default=1, help="erode the pinned cell set by this many cells")
    p.add_argument("--pin_release_sigma", type=float, default=0.0,
                   help="0 = pin to the end (V1); r > 0 = pin only while sigma > r (V1dn, DATENeRF: 0.775)")
    p.add_argument("--mask_mode", choices=["chain", "group"], default="chain",
                   help="group (V2): masks rebuilt from cls without the mask chain + group-max prepare_masks")
    p.add_argument("--g_dilate", type=int, default=16, help="G dilation of the --mask_mode group masks (px)")
    p.add_argument("--init_sigma", type=float, default=1.0,
                   help="< 1 (V5): start sampling at the step whose sigma is nearest to this (0.92 or 0.923 = step 6 "
                        "of 30, sigma 0.92317) from the noised encoded input (1 = off)")
    p.add_argument("--scheduler", choices=["unipc", "euler"], default="unipc",
                   help="sampler: UniPC (Wan default) or FlowMatchEuler (fallback, same --flow_shift)")


def add_pixel_args(p):
    """vace_edit.py pixels' sampling flags (same names and defaults, so base0 is the stored baseline's call)."""
    p.add_argument("--model", required=True, help="Wan2.1-VACE diffusers dir")
    p.add_argument("--prompt", required=True)
    p.add_argument("--hole", choices=["grey", "depth"], default=None, help="hole content (default: the request's)")
    p.add_argument("--no_reference", action="store_true", help="do not pass the keyframe as a reference image")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=5.0)
    p.add_argument("--cond_scale", type=float, default=1.0)
    p.add_argument("--flow_shift", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--offload", action="store_true")


def hooks_requested(a, req):
    """True when a pixels run needs run_arm instead of vace_edit.run_pixels (any hook flag off its default, or a
    request with the v2 extras); False keeps `pixels` byte-identical."""
    for k, v in HOOK_DEFAULTS.items():
        if getattr(a, k, v) != v:
            return True
    return getattr(a, "scheduler", "unipc") != "unipc" or bool(req.get("offset")) or "disparity_range" in req


def arm_namespace(a, cfg):
    """The CLI namespace with one arm's overrides; refuses unknown keys and a per-arm scheduler change (the pipe and
    its scheduler are loaded once)."""
    bad = set(cfg) - ARM_KEYS
    if bad:
        raise SystemExit(f"[vace_probe] arm cfg keys {sorted(bad)} unknown (allowed: {sorted(ARM_KEYS)})")
    if cfg.get("scheduler", a.scheduler) != a.scheduler:
        raise SystemExit("[vace_probe] the scheduler is per process (--scheduler), not per arm")
    aa = Namespace(**vars(a))
    for k, v in cfg.items():
        setattr(aa, k, v)
    aa.kind = cfg.get("kind", "vace")
    aa.repro_dir = cfg.get("repro_dir", "")
    return aa


# ====================================================================== pipe
def euler_scheduler(flow_shift):
    """FlowMatchEulerDiscreteScheduler with Wan's shift. Its step casts the new sample back to the model output's
    dtype (bf16 from the transformer); the wrapper hands it an fp32 velocity so the latents stay fp32 as with UniPC."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=float(flow_shift))
    orig = s.step

    def step(model_output, timestep, sample, *args, **kwargs):
        return orig(model_output.float(), timestep, sample, *args, **kwargs)
    s.step = step
    return s


def load_probe_pipe(a):
    pipe = ve.load_pipe(a)
    if a.scheduler == "euler":
        pipe.scheduler = euler_scheduler(a.flow_shift)
    return pipe


def _cuda_reset():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _cuda_peak():
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


# ====================================================================== request I/O
def arc_start(req):
    """Window index of arc frame 0: 0, or offset - 1 for a context window (module docstring)."""
    off = int(req.get("offset", 0) or 0)
    return off - 1 if off > 0 else 0


def cls_dir_of(req):
    return req.get("cls_dir") or os.path.join(os.path.dirname(req["rgb_dir"].rstrip("/")), "cls")


def load_cls(req, n=None):
    """(n, H, W) int8 class maps of the request (cls_dir PNGs: 0 = K, 1 = B, 2 = G), or None when missing."""
    d = cls_dir_of(req)
    n = req["frames"] if n is None else n
    paths = [os.path.join(d, f"{k:05d}.png") for k in range(n)]
    if not all(os.path.exists(p) for p in paths):
        return None
    W, H = req["width"], req["height"]
    out = []
    for p in paths:
        im = Image.open(p)
        im = im if im.size == (W, H) else im.resize((W, H), Image.NEAREST)
        out.append(torch.from_numpy(np.asarray(im).astype(np.int8)))
    return torch.stack(out)


def probe_inputs(req, hole):
    """vace_edit.pixel_inputs, except that a request with "disparity_range" builds the depth hole with that range."""
    if hole != "depth" or "disparity_range" not in req:
        return ve.pixel_inputs(req, hole)
    rgb, mask, _, _ = ve.pixel_inputs(req, "grey")
    W, H = req["width"], req["height"]
    lo, hi = (float(x) for x in req["disparity_range"])
    holes = [ve.depth_image(os.path.join(req["depth_dir"], f"{k:05d}.npy"), lo, hi) for k in range(req["frames"])]
    holes = [h if h.size == (W, H) else h.resize((W, H), Image.BILINEAR) for h in holes]
    video = [Image.composite(h, r, m) for h, r, m in zip(holes, rgb, mask)]
    return rgb, mask, holes, video


def mask_stack(masks):
    """List of PIL L masks -> (T, H, W) uint8 tensor (255 = generate)."""
    return torch.from_numpy(np.stack([np.asarray(m) for m in masks]))


def group_masks(cls, out_dir, g_dilate=16):
    """V2 masks from cls (vace_hooks.generate_masks_group), saved to <out_dir>/mask_used/; list of PIL L."""
    M = vh.generate_masks_group(cls, g_dilate)
    d = os.path.join(out_dir, "mask_used")
    os.makedirs(d, exist_ok=True)
    ims = []
    for k in range(M.shape[0]):
        im = Image.fromarray(M[k].numpy().astype(np.uint8) * 255)
        im.save(os.path.join(d, f"{k:05d}.png"))
        ims.append(im)
    return ims


# ====================================================================== metrics (CPU; also used by vse_v2_probe.py score)
def _arr(im):
    return np.asarray(im, dtype=np.float32)


def _psnr(se, cnt):
    return float(10 * math.log10(255.0 ** 2 / max(se / cnt, 1e-6))) if cnt else None


class Pool:
    """Pooled PSNR accumulator over (image, image, mask) triples on 0-255."""

    def __init__(self):
        self.se, self.cnt = 0.0, 0

    def add(self, x, y, m):
        m = np.asarray(m, bool)
        if m.any():
            d = (x - y)[m]
            self.se += float((d.astype(np.float64) ** 2).sum())
            self.cnt += d.size

    def psnr(self):
        return _psnr(self.se, self.cnt)


def ring_masks(cls_f, ring_px=RING_PX):
    """(paste-back ring: K pixels within ring_px of non-K, B side: B pixels within ring_px of K) for one frame."""
    K = cls_f == vm.K_CLS
    ring = vm.dilate(~K, ring_px) & K
    bring = vm.dilate(K, ring_px) & (cls_f == vm.B_CLS)
    return ring, bring


def ref_pin_pixels(mask_req, erode=1):
    """(T, H, W) bool pixels of the cells V1 pins (request mask, erode 1, no reference slot): k_drift's pixel set."""
    c = vh.pin_cells(mask_stack(mask_req) if isinstance(mask_req, (list, tuple)) else mask_req, 0, erode, "mask")
    return vh.cells_to_pixels(c, 0, c.shape[2] * 4 - 3)


def arm_metrics(rgb, out, mask_used, mask_req, cls, kept, accepted=None, own_px=None, ref_px=None):
    """The probe's per-arm stats on frames 1..kept-1 (arc numbering): see the module docstring. rgb, out: lists of
    PIL RGB (the request's rgb = the K content, raw VACE); mask_used / mask_req: lists of PIL L; cls (T, H, W) int8
    or None; own_px / ref_px: (T, H, W) bool pinned pixels (this arm / V1's reference set) or None."""
    per, pooled = ve.kept_psnr(rgb, out, mask_used, kept)
    _, pooled_req = ve.kept_psnr(rgb, out, mask_req, kept)
    st = {"kept_psnr_db": per, "kept_psnr_db_pooled": pooled, "kept_psnr_reqmask_pooled": pooled_req,
          "kept_psnr_pooled_frames": [1, kept - 1]}
    if ref_px is None:
        ref_px = ref_pin_pixels(mask_req)
    if cls is None:
        st["kclass_note"] = "no cls maps: Kclass / ring / k_drift metrics skipped"
        return st
    acc = set(accepted or [])
    pk, pr, pb, pd, po = Pool(), Pool(), Pool(), Pool(), Pool()
    ga, gb = [], []
    for f in range(1, kept):
        x, y = _arr(rgb[f]), _arr(out[f])
        c = cls[f]
        K = (c == vm.K_CLS).numpy()
        ring, bring = ring_masks(c)
        pk.add(x, y, K)
        pr.add(x, y, ring.numpy())
        pb.add(x, y, bring.numpy())
        pd.add(x, y, ref_px[f].numpy() & K)
        if own_px is not None:
            po.add(x, y, own_px[f].numpy() & K)
        if f in acc and bool(ring.any()):
            vt = torch.from_numpy(y / 255.0).permute(2, 0, 1)
            rt = torch.from_numpy(x / 255.0).permute(2, 0, 1)
            a_, b_ = vm.ring_colour_match(vt, rt, ring)
            ga.append(a_.tolist())
            gb.append(b_.tolist())
    st.update({"kept_psnr_Kclass_raw": pk.psnr(), "ring_psnr_db": pr.psnr(), "bring_psnr_db": pb.psnr(),
               "k_drift": pd.psnr(), "k_drift_own": po.psnr() if own_px is not None else None,
               "ring_gain_a": np.mean(ga, 0).tolist() if ga else None,
               "ring_gain_b": np.mean(gb, 0).tolist() if gb else None,
               "kclass_pixels": pk.cnt // 3, "ring_pixels": pr.cnt // 3, "k_drift_pixels": pd.cnt // 3})
    return st


def repro_stats(out, ref_dir):
    """PSNR of each output frame vs <ref_dir>/frames/%05d.png (all pixels): mean, min, pooled, identical count."""
    per, pool, same = [], Pool(), 0
    for k, im in enumerate(out):
        p = os.path.join(ref_dir, "frames", f"{k:05d}.png")
        if not os.path.exists(p):
            break
        x, y = _arr(Image.open(p).convert("RGB")), _arr(im)
        full = np.ones(x.shape[:2], bool)
        q = Pool()
        q.add(x, y, full)
        pool.add(x, y, full)
        per.append(q.psnr())
        same += int(q.se == 0.0)
    return {"repro_dir": ref_dir, "repro_psnr_db": float(np.mean([min(v, 99.0) for v in per])) if per else None,
            "repro_psnr_min": float(min(per)) if per else None, "repro_psnr_pooled": pool.psnr(),
            "repro_identical_frames": same, "repro_frames": len(per)}


# ====================================================================== one arm
def _encode_cached(pipe, cache, key, frames, H, W):
    """encode_norm once per (dir, size) and process: V1 / V1dn / V2 / V5 / ceiling share the arc's latents.
    Returns (z, seconds spent now: 0 on a cache hit, seconds the encode cost when it ran: the uncached cost)."""
    if key in cache:
        z, cost = cache[key]
        return z, 0.0, cost
    t = time.time()
    z = vh.encode_norm(pipe, frames, H, W)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cost = time.time() - t
    cache[key] = (z, cost)
    return z, cost, cost


def _save_window(out_dir, out_arc, video_arc, out, video, s):
    from diffusers.utils import export_to_video
    for sub in ("frames", "input"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    for k in range(len(out_arc)):
        out_arc[k].save(os.path.join(out_dir, "frames", f"{k:05d}.png"))
        video_arc[k].save(os.path.join(out_dir, "input", f"{k:05d}.png"))
    if s > 0:                                                            # context window: the raw window too
        for sub, ims in (("frames_window", out), ("input_window", video)):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
            for k, im in enumerate(ims):
                im.save(os.path.join(out_dir, sub, f"{k:05d}.png"))
    export_to_video(list(out_arc), os.path.join(out_dir, "edit.mp4"), fps=16)


def _grid(out_dir, kept, video_arc, mask_arc, out_arc, titles3, pin_px=None):
    """grid.jpg: 5 frames x [input, mask, (pinned cells), output]; titles3 = the input, mask and output titles."""
    pick = np.linspace(0, kept - 1, 5).round().astype(int)
    rows, titles = [], list(titles3[:2])
    if pin_px is not None:
        titles.append("x0-pinned cells (white)")
    titles.append(titles3[2])
    for k in pick:
        row = [video_arc[k], mask_arc[k].convert("RGB")]
        if pin_px is not None:
            row.append(Image.fromarray(pin_px[k].numpy().astype(np.uint8) * 255).convert("RGB"))
        rows.append(row + [out_arc[k]])
    ve.titled_grid(rows, titles).save(os.path.join(out_dir, "grid.jpg"), quality=92)
    return pick.tolist()


def run_arm(pipe, a, request, arm, out_dir, load_s=0.0, batched=False, cache=None):
    """One probe arm = vace_edit.run_pixels' exact pipe call plus the hooks of `a` (installed right before pipe(...),
    undone in finally). a: the CLI namespace merged with the arm's cfg (arm_namespace). Writes out_dir/frames,
    input/, edit.mp4, grid.jpg and, last, stats.json; returns the stats dict."""
    cache = {} if cache is None else cache
    req = vm.read_request(request, "vace")
    out_dir = out_dir or req["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    hole = a.hole or req["hole"]
    W, H, n = req["width"], req["height"], req["frames"]
    kept = int(req["kept"])
    s = arc_start(req)
    rgb, mask_req, holes, video = probe_inputs(req, hole)
    cls = load_cls(req, n)
    mask = mask_req
    if a.mask_mode == "group":
        if cls is None:
            raise SystemExit(f"[vace_probe] {arm}: --mask_mode group needs cls maps in {cls_dir_of(req)}")
        mask = group_masks(cls, out_dir, int(getattr(a, "g_dilate", 16)))
        video = [Image.composite(h, r, m) for h, r, m in zip(holes, rgb, mask)]
    ref = None if a.no_reference else [ve.load_rgb(req["keyframe"], (W, H))]
    n_ref = 0 if ref is None else 1
    pin_mode = "group" if a.mask_mode == "group" and a.pin_cells != "none" else a.pin_cells
    kind = getattr(a, "kind", "vace")
    _cuda_reset()
    enc_s, enc_cost, cells, s0, undos, hook_log = 0.0, 0.0, None, None, [], {}
    if kind == "ceiling":                                                # V0: VAE round trip of rgb_dir only
        t1 = time.time()
        z, enc_s, enc_cost = _encode_cached(pipe, cache, ("rgb", req["rgb_dir"], n, W, H), rgb, H, W)
        out = vh.decode_norm(pipe, z)
        secs = time.time() - t1
        video = rgb                                                      # what went through the VAE: input/ = rgb_dir
    else:
        try:
            if a.pin == "x0":
                if pin_mode == "none":
                    cells = torch.zeros((1, 1, n_ref + vh.latent_frames(n), H // 8, W // 8), dtype=torch.bool)
                else:
                    cells = vh.pin_cells(mask_stack(mask), n_ref, int(a.pin_erode), pin_mode, cls)
                if bool(cells.any()):
                    z, enc_s, enc_cost = _encode_cached(pipe, cache, ("rgb", req["rgb_dir"], n, W, H), rgb, H, W)
                else:
                    z = torch.zeros((1, 16, vh.latent_frames(n), H // 8, W // 8))
                undos.append(vh.install_x0_pin(pipe.scheduler, z, cells, float(a.pin_release_sigma)))
                hook_log["pin"] = undos[-1].log
            latents = None
            if float(a.init_sigma) < 1.0:
                s0, u = vh.install_sdedit(pipe.scheduler, float(a.init_sigma), int(a.steps))
                undos.append(u)
                hook_log["sdedit"] = u.log
                z, e1, c1 = _encode_cached(pipe, cache, ("rgb", req["rgb_dir"], n, W, H), rgb, H, W)
                parts = [z]
                if a.pin != "x0" or not bool(cells.any()):                # not counted by the pin's encode above
                    enc_cost += c1
                enc_s += e1
                if ref is not None:
                    zr, e2, c2 = _encode_cached(pipe, cache, ("ref", req["keyframe"], W, H), ref, H, W)
                    parts = [zr, z]
                    enc_s, enc_cost = enc_s + e2, enc_cost + c2
                dev = vh._device(pipe)
                noise = vh.pipeline_noise(vh.latent_shape(n, H, W, n_ref), a.seed, dev)
                latents = vh.sdedit_latents(torch.cat(parts, 2), noise, s0)
            if a.mask_mode == "group":
                undos.append(vh.patch_group_masks(pipe))
            t1 = time.time()
            out = pipe(video=video, mask=mask, reference_images=ref, conditioning_scale=a.cond_scale, prompt=a.prompt,
                       negative_prompt=ve.NEG, height=H, width=W, num_frames=n, num_inference_steps=a.steps,
                       guidance_scale=a.cfg, generator=torch.Generator().manual_seed(a.seed), latents=latents,
                       output_type="pil").frames[0]
            secs = time.time() - t1
        finally:
            for u in reversed(undos):
                u()
    out = [im.convert("RGB") for im in out[-n:]]
    out_arc, rgb_arc, video_arc = out[s:], rgb[s:], video[s:]
    mask_arc, mreq_arc = mask[s:], mask_req[s:]
    cls_arc = cls[s:] if cls is not None else None
    own_px = vh.cells_to_pixels(cells, n_ref, n)[s:] if cells is not None and bool(cells.any()) else None
    _save_window(out_dir, out_arc, video_arc, out, video, s)
    if cells is not None:
        np.save(os.path.join(out_dir, "pin_cells.npy"), cells[0, 0].numpy())
    titles3 = (["rgb_dir (K content, no hole)", "request mask (not used)", "VAE round trip of rgb_dir"]
               if kind == "ceiling" else [f"VACE input ({hole} hole)", "mask used (white = generate)",
                                          "VACE output (raw)"])
    pick = _grid(out_dir, kept, video_arc, mask_arc, out_arc, titles3, own_px if a.pin == "x0" else None)
    met = arm_metrics(rgb_arc, out_arc, mask_arc, mreq_arc, cls_arc, kept, req.get("accepted"), own_px,
                      ref_pin_pixels(mreq_arc))
    gen_share = [float((np.asarray(m) >= 128).mean()) for m in mask_arc]
    stats = {"arm": arm, "kind": kind, "request": os.path.abspath(request), "model": a.model, "frames": n,
             "kept": kept, "size": [W, H], "hole": hole, "reference": ref is not None, "steps": a.steps, "cfg": a.cfg,
             "cond_scale": a.cond_scale, "flow_shift": a.flow_shift, "seed": a.seed, "offload": a.offload,
             "prompt": a.prompt, "scheduler": a.scheduler, "load_seconds": load_s, "seconds": secs,
             "encode_seconds": enc_s, "encode_seconds_uncached": enc_cost, "batched": bool(batched),
             "peak_gpu_gb": _cuda_peak(),
             "generate_share": gen_share, "grid_frames": pick,
             "hooks": {"pin": a.pin, "pin_cells": pin_mode, "pin_erode": int(a.pin_erode),
                       "pin_release_sigma": float(a.pin_release_sigma), "mask_mode": a.mask_mode,
                       "g_dilate": int(getattr(a, "g_dilate", 16)), "init_sigma": float(a.init_sigma),
                       "init_sigma_actual": s0, "offset": int(req.get("offset", 0) or 0), "arc_frame0_in_window": s,
                       "disparity_range": req.get("disparity_range"), "cls_dir": cls_dir_of(req)},
             "pin_cell_share": vh.cell_shares(cells, n_ref) if cells is not None else None,
             "pinned_cells": int(cells.sum()) if cells is not None else 0,
             "pin_channel_conflict": (vh.pin_channel_conflict(cells, n_ref, mask_stack(mask), a.mask_mode)
                                      if cells is not None and bool(cells.any()) else None),
             "hook_log": {k: [[r.get("step"), round(r.get("sigma", 0.0), 5), r.get("pinned")]
                              + (["restart"] if r.get("restart") else []) for r in v]
                          if k == "pin" else v for k, v in hook_log.items()},
             **met}
    if getattr(a, "repro_dir", ""):
        stats.update(repro_stats(out_arc, a.repro_dir))
    json.dump(stats, open(os.path.join(out_dir, "stats.json"), "w"), indent=1)
    print(f"[probe] {arm}: {kind} {secs:.0f} s (encode {enc_s:.0f} s), kept {met.get('kept_psnr_db_pooled')} / "
          f"Kclass {met.get('kept_psnr_Kclass_raw')} / ring {met.get('ring_psnr_db')} / k_drift {met.get('k_drift')} "
          f"dB" + (f", repro {stats.get('repro_psnr_db')} dB" if "repro_psnr_db" in stats else "")
          + f", peak {stats['peak_gpu_gb']:.1f} GB -> {out_dir}", flush=True)
    return stats


# ====================================================================== probe CLI
def cmd_probe(a, loader=load_probe_pipe):
    """One pipe load, then each arm in order (module docstring). loader: the pipe factory (tests pass a fake)."""
    cfg_all = json.load(open(a.arm_cfg)) if a.arm_cfg else {}
    arms = [x for x in a.arms.split(":") if x]
    names = [k for k in cfg_all if not k.startswith("_")]
    for arm in arms:                                                     # validate every arm before the load
        arm_namespace(a, cfg_all.get(arm, {}))
    missing = [arm for arm in arms if arm not in names]
    if missing and a.arm_cfg:
        print(f"[probe] arms without a cfg entry (CLI flags only): {missing}", flush=True)
    todo = [arm for arm in arms if a.force or not os.path.exists(os.path.join(a.out_root, arm, "stats.json"))]
    for arm in arms:
        if arm not in todo:
            print(f"[probe] skip {arm}: {a.out_root}/{arm}/stats.json exists", flush=True)
    prog = {"arms": arms, "done": [x for x in arms if x not in todo], "ran": [], "not_started": [],
            "limit_s": a.limit_s}
    if todo:
        t0 = time.time()
        pipe = loader(a)
        load_s = time.time() - t0
        cache = {}
        for i, arm in enumerate(todo):
            el = time.time() - T_PROC
            if el + a.arm_budget_s > a.limit_s:
                prog["not_started"] = todo[i:]
                print(f"[probe] stop: elapsed {el:.0f} s + {a.arm_budget_s:.0f} s > --limit_s {a.limit_s:.0f} s; "
                      f"not started: {todo[i:]} (resubmit to continue)", flush=True)
                break
            aa = arm_namespace(a, cfg_all.get(arm, {}))
            run_arm(pipe, aa, aa.request or a.request, arm, os.path.join(a.out_root, arm),
                    load_s=load_s if i == 0 else 0.0, batched=len(todo) > 1, cache=cache)
            prog["ran"].append(arm)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    prog["elapsed_s"] = time.time() - T_PROC
    os.makedirs(a.out_root, exist_ok=True)
    json.dump(prog, open(os.path.join(a.out_root, f"probe_progress_{os.environ.get('SLURM_JOB_ID', 'local')}.json"),
                         "w"), indent=1)
    return prog


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="one VACE load, several hook arms on one request")
    p.add_argument("--request", required=True, help="default request (an arm cfg 'request' overrides it)")
    p.add_argument("--arms", required=True, help="arm names in run order, ':'-separated (sbatch --export splits ',')")
    p.add_argument("--arm_cfg", default="", help="json {arm: {overrides}} (vse_v2_probe.py build writes it)")
    p.add_argument("--out_root", required=True, help="arm outputs go to <out_root>/<arm>/")
    p.add_argument("--limit_s", type=float, default=1500.0, help="start no arm after elapsed + --arm_budget_s > this")
    p.add_argument("--arm_budget_s", type=float, default=190.0, help="time reserved for one arm (VACE ~175 s)")
    p.add_argument("--force", action="store_true", help="rerun arms whose stats.json exists")
    add_pixel_args(p)
    add_hook_args(p)
    a = ap.parse_args()
    {"probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    main()
