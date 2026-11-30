"""VSE v2 job 1 inputs and scoring (docs/vse/vse_v2_plan.md section 6; CPU, GW env). The VACE arms themselves run in
the qwenedit env (vace_probe.py probe, slurm/vse_v2_probe.sh).

    build: python gaussian_wrapping/vse_v2_probe.py build --src <arc dir with vace_request.json>
               --hplus_targets <run>/targets/H+ --key <keyframe png> --out <probe dir>
               [--hplus_arc <s2 run>/arc] [--baseline <stored vace dir of the arc>] [--n_ctx 16]
    score: python gaussian_wrapping/vse_v2_probe.py score --probe <probe dir> [--baseline <stored vace dir>]
               [--hplus_targets <run>/targets/H+] [--xa_stride 1]

build writes (inputs only; refused once an arm has run, unless --force: probe inputs are frozen):
    <probe>/requests/<arm>.json   the arc's request with out_dir = <probe>/<arm>, realpaths and "cls_dir";
    <probe>/inputs/V4/            V4's 81-frame context window (positions 0..n_ctx-1 = the H+ accepted targets in
                                  reverse order 61, 57, ..., 1 so the camera walks back to K0; position n_ctx = K0;
                                  then the arc's frames 1..64), with masks all-keep on the context, the arc's own masks
                                  after it (latent-consistent in the window because n_ctx is a multiple of 4: see
                                  build_info.json v4.window_mask_check), the arc's D0 (H+ D0 on the context, never used
                                  as hole), cls (all K on the context), "offset" = n_ctx + 1 (arc frame i sits at window
                                  frame n_ctx + i) and "disparity_range" = the arc's own (the depth hole of frames 1..64
                                  is then the stored baseline's exactly);
    <probe>/arm_cfg.json          per-arm overrides for vace_probe.py (ARM_ORDER, default_arm_cfg);
    <probe>/build_info.json       sources, frame counts and CPU checks (stored masks == generate_masks(cls, 16); V2's
                                  generate shares / kept cells vs the chain; V4 window checks).
score writes probe_metrics.json, probe_table.md (with the plan's pass bars), grid_kept.jpg and grid_gen.jpg (frames
1, 17, 33, 49, 61; a title on every column). Every arm is re-scored from its frames/ against the SAME arc inputs, so
the numbers are comparable across arms and with the stored baseline:
    kept / kept_reqmask / Kclass / ring / bring / k_drift   vace_probe.arm_metrics
    g_edit_strength   mean |out - rgb_orig| on G / mean |input - rgb_orig| on K (frames 1..kept-1; ~1 = G as edited as K)
    g_layout          Sobel edge correlation of out vs rgb_orig on G pixels (vse_masks.edge_map, as vse_s3.edge_corr but
                      restricted to G), G-weighted mean over the accepted frames
    XA vs H+          the H+ targets' generated pixels warped into the arc's accepted frames (vse_xarc, arc D0 as target
                      depth), compared with the arm's raw output where the arc generated (cls != K); K-on-K control
    seed floor        base0 vs base1 on G and on the XA overlap (how different two samples of the same window are)
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vace_edit as ve  # noqa: E402  (read-only: disparity_range, titled_grid, load_rgb)
import vace_probe as vp  # noqa: E402
import vse_xarc as xa  # noqa: E402
from beags import vace_hooks as vh  # noqa: E402
from beags import vse_masks as vm  # noqa: E402

ARM_ORDER = ["base0", "base1", "ceiling", "V1", "V1dn", "V2", "V4", "V5"]
GRID_FRAMES = [1, 17, 33, 49, 61]
DATENERF_RELEASE = 0.775                 # sigma at step 14 of 30 (UniPC, shift 3): DATENeRF's 5-of-20 release point
LAYOUT_SIGMA = 0.923                     # step 6 of 30 (plan V5)


def default_arm_cfg(requests, baseline):
    """Job 1 arms (plan section 6 table + the user's DATENeRF arm V1dn), in ARM_ORDER."""
    cfg = {
        "base0": {"seed": 0, "pin": "x0", "pin_cells": "none", "repro_dir": baseline,
                  "note": "x0-pin hook wired with zero cells: must reproduce the stored baseline frames"},
        "base1": {"seed": 1, "note": "seed floor: a second sample of the same window"},
        "ceiling": {"kind": "ceiling", "note": "VAE encode + decode of the input only"},
        "V1": {"seed": 0, "pin": "x0", "pin_erode": 1, "note": "x0-pin to the end"},
        "V1dn": {"seed": 0, "pin": "x0", "pin_erode": 1, "pin_release_sigma": DATENERF_RELEASE,
                 "note": "DATENeRF hybrid: pinned while sigma > 0.775 (steps 0-13 of 30), then VACE may redo K"},
        "V2": {"seed": 0, "pin": "x0", "pin_erode": 1, "pin_cells": "group", "mask_mode": "group", "g_dilate": 16,
               "note": "V1 + own-group masks from cls + group-max prepare_masks"},
        "V4": {"seed": 0, "pin": "x0", "pin_erode": 1, "note": "V1 on the H+ context window"},
        "V5": {"seed": 0, "pin": "x0", "pin_erode": 1, "init_sigma": LAYOUT_SIGMA,
               "note": "V1 + layout start at sigma 0.923 from the noised encoded input"},
    }
    for arm in cfg:
        cfg[arm]["request"] = requests[arm]
    return cfg


# ====================================================================== small I/O helpers
def n_files(d, ext, n):
    return sum(os.path.exists(os.path.join(d, f"{k:05d}{ext}")) for k in range(n))


def load_masks(d, n, size):
    out = []
    for k in range(n):
        m = Image.open(os.path.join(d, f"{k:05d}.png")).convert("L")
        out.append(m if m.size == size else m.resize(size, Image.NEAREST))
    return out


def bool_stack(masks):
    return torch.from_numpy(np.stack([np.asarray(m) >= 128 for m in masks]))


def to_t(im):
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)


def copy_or_resize_rgb(src, dst, size):
    im = Image.open(src)
    if im.size == size and im.mode == "RGB" and src.endswith(".png"):
        shutil.copyfile(src, dst)
    else:
        im.convert("RGB").resize(size, Image.LANCZOS).save(dst)
    return im.size


def write_req(path, obj):
    obj = {k: v for k, v in obj.items() if k not in ("kind", "version")}
    vm.write_request(path, "vace", obj)
    return path


# ====================================================================== build
def v2_preview(cls, mask_req):
    """CPU check of V2 on the real arc (plan V2 'measured'): generate shares chain vs own-group, cells kept per latent
    (request mask vs cls == K, erode 0 / 1), and the conflict share = eroded K cells whose nearest-exact mask channel
    says generate (the cells pin_cells group would pin against the chain mask)."""
    T = cls.shape[0]
    M_chain = bool_stack(mask_req)
    M_group = vh.generate_masks_group(cls, 16)
    lat_m0 = vh.cell_shares(vh.pin_cells(M_chain, 0, 0, "mask"), 0)
    lat_g0 = vh.cell_shares(vh.pin_cells(M_chain, 0, 0, "group", cls), 0)
    lat_m1 = vh.cell_shares(vh.pin_cells(M_chain, 0, 1, "mask"), 0)
    lat_g1 = vh.cell_shares(vh.pin_cells(M_chain, 0, 1, "group", cls), 0)
    kc = vh.pin_cells(M_chain, 0, 1, "group", cls)[0, 0]
    samples = vm.latent_sample_frames(T)
    conflict = []
    for k, s in enumerate(samples):
        chan = torch.nn.functional.max_pool2d(M_chain[s].float()[None, None], 8, 8)[0, 0] > 0.5
        nk = int(kc[k].sum())
        conflict.append(float((kc[k] & chan).sum()) / nk if nk else 0.0)
    return {"generate_share_chain": [float(m.float().mean()) for m in M_chain],
            "generate_share_group": [float(m.float().mean()) for m in M_group],
            "mean_generate_share_frames_1_28": {"chain": float(M_chain[1:29].float().mean()),
                                                "group": float(M_group[1:29].float().mean())},
            "cells_kept_erode0": {"mask": lat_m0, "group": lat_g0},
            "cells_kept_erode1": {"mask": lat_m1, "group": lat_g1},
            "eroded_K_cells_channel_generate_share": conflict}


def window_mask_check(masks, n_ctx):
    """Per window latent: are its group frames and its nearest-exact sample frame identical in the mask? A context
    latent whose sample is the first arc frame (n_ctx + 1) reads that frame's mask (the key-latent case of the
    arc itself: its channel says 'generate' where arc frame 1 does)."""
    M = bool_stack(masks)
    T = M.shape[0]
    groups, samples = vm.latent_groups(T), vm.latent_sample_frames(T)
    bad = []
    for k, (g, s) in enumerate(zip(groups, samples)):
        fr = sorted(set(g) | ({s} if k > 0 else set()))
        if not all(torch.equal(M[fr[0]], M[f]) for f in fr[1:]):
            bad.append({"latent": k, "frames": g, "sample": s,
                        "channel_generate_share": float(M[s].float().mean()),
                        "group_generate_share": float(M[g].float().mean())})
    return {"inconsistent_latents": bad, "arc_latents_consistent": all(b["latent"] <= n_ctx // 4 for b in bad)}


def build_context(a, req, src, out, n_ctx):
    """V4's window (module docstring); returns (request dict, info)."""
    W, H, T = req["width"], req["height"], req["frames"]
    tdir = os.path.realpath(a.hplus_targets)
    hdir = os.path.realpath(a.hplus_arc)
    hframes = sorted(xa.target_frames(tdir), reverse=True)
    if len(hframes) < n_ctx:
        raise SystemExit(f"[build] {tdir}: {len(hframes)} H+ targets < n_ctx {n_ctx}")
    hframes = hframes[:n_ctx]
    n_u = T - n_ctx - 1
    if n_ctx % 4:
        raise SystemExit(f"[build] n_ctx {n_ctx}: must be a multiple of 4 (latent groups of the arc frames)")
    if n_u < 1 or n_u > req["kept"] - 1:
        raise SystemExit(f"[build] {T} window frames - {n_ctx} context - K0 = {n_u} arc frames; the arc keeps "
                         f"{req['kept'] - 1}")
    d = os.path.join(out, "inputs", "V4")
    sub = {s: os.path.join(d, s) for s in ("rgb", "mask", "D0", "cls")}
    for p in sub.values():
        os.makedirs(p, exist_ok=True)
    zero = Image.new("L", (W, H), 0)
    pos, sizes = [], set()
    for i, k in enumerate(hframes):
        sizes.add(copy_or_resize_rgb(os.path.join(tdir, "rgb", f"{k:05d}.png"), f"{sub['rgb']}/{i:05d}.png", (W, H)))
        shutil.copyfile(os.path.join(hdir, "D0", f"{k:05d}.npy"), f"{sub['D0']}/{i:05d}.npy")
        pos.append(f"H+ target {k}")
    sizes.add(copy_or_resize_rgb(os.path.realpath(a.key), f"{sub['rgb']}/{n_ctx:05d}.png", (W, H)))
    shutil.copyfile(os.path.join(req["depth_dir"], "00000.npy"), f"{sub['D0']}/{n_ctx:05d}.npy")
    pos.append("K0")
    for i in range(n_ctx + 1):
        zero.save(f"{sub['mask']}/{i:05d}.png")
        Image.fromarray(np.zeros((H, W), np.uint8)).save(f"{sub['cls']}/{i:05d}.png")
    for j in range(1, n_u + 1):
        w = n_ctx + j
        shutil.copyfile(os.path.join(req["rgb_dir"], f"{j:05d}.png"), f"{sub['rgb']}/{w:05d}.png")
        shutil.copyfile(os.path.join(req["mask_dir"], f"{j:05d}.png"), f"{sub['mask']}/{w:05d}.png")
        shutil.copyfile(os.path.join(req["depth_dir"], f"{j:05d}.npy"), f"{sub['D0']}/{w:05d}.npy")
        shutil.copyfile(os.path.join(req["cls_dir"], f"{j:05d}.png"), f"{sub['cls']}/{w:05d}.png")
        pos.append(f"arc frame {j}")
    lo, hi = ve.disparity_range(req["depth_dir"])
    creq = {"frames": T, "kept": n_u + 1, "width": W, "height": H, "rgb_dir": sub["rgb"], "mask_dir": sub["mask"],
            "depth_dir": sub["D0"], "keyframe": os.path.realpath(a.key), "hole": req["hole"],
            "out_dir": os.path.join(out, "V4"), "accepted": [k for k in req["accepted"] if k <= n_u],
            "latent_sample_frames": vm.latent_sample_frames(T), "cls_dir": sub["cls"], "offset": n_ctx + 1,
            "disparity_range": [lo, hi],
            "context": {"n_ctx": n_ctx, "source": tdir, "source_arc_dir": hdir, "h_frames": hframes,
                        "arc_dir": src, "positions": pos}}
    key_rgb = np.asarray(Image.open(f"{sub['rgb']}/{n_ctx:05d}.png").convert("RGB"), np.int16)
    arc0 = np.asarray(Image.open(os.path.join(req["rgb_dir"], "00000.png")).convert("RGB"), np.int16)
    info = {"dir": d, "frames": {s: n_files(p, ".npy" if s == "D0" else ".png", T) for s, p in sub.items()},
            "positions": {"context": [0, n_ctx - 1], "K0": n_ctx, "arc_frames_1_to_n": [n_ctx + 1, T - 1]},
            "h_frames": hframes, "arc_frames": n_u, "source_rgb_sizes": sorted(sizes),
            "key_equals_arc_frame0_max_abs": int(np.abs(key_rgb - arc0).max()),
            "disparity_range_arc": [lo, hi],
            "window_mask_check": window_mask_check(load_masks(sub["mask"], T, (W, H)), n_ctx)}
    return creq, info


def cmd_build(a):
    src = os.path.realpath(a.src)
    out = os.path.abspath(a.out)
    req = vm.read_request(os.path.join(src, "vace_request.json"), "vace")
    done = [arm for arm in ARM_ORDER if os.path.exists(os.path.join(out, arm, "stats.json"))]
    if done and not a.force:
        raise SystemExit(f"[build] {out}: arms {done} already ran on these inputs; --force to rebuild them")
    T, W, H = req["frames"], req["width"], req["height"]
    base = dict(req)
    for k in ("rgb_dir", "mask_dir", "depth_dir", "keyframe"):
        base[k] = os.path.realpath(req[k])
    base["cls_dir"] = os.path.realpath(os.path.join(src, "cls"))
    counts = {"rgb": n_files(base["rgb_dir"], ".png", T), "mask": n_files(base["mask_dir"], ".png", T),
              "depth": n_files(base["depth_dir"], ".npy", T), "cls": n_files(base["cls_dir"], ".png", T),
              "rgb_orig": n_files(os.path.join(src, "rgb_orig"), ".png", T)}
    if min(counts.values()) < T:
        raise SystemExit(f"[build] {src}: missing frames {counts} (need {T} each)")
    baseline = os.path.realpath(a.baseline or req["out_dir"])
    os.makedirs(os.path.join(out, "requests"), exist_ok=True)
    reqs = {}
    for arm in ARM_ORDER:
        if arm == "V4":
            continue
        reqs[arm] = write_req(os.path.join(out, "requests", f"{arm}.json"), {**base, "out_dir": os.path.join(out, arm)})
    creq, v4info = build_context(a, base, src, out, a.n_ctx)
    reqs["V4"] = write_req(os.path.join(out, "requests", "V4.json"), creq)
    cfg = {"_comment": "vace_probe.py probe --arm_cfg: per-arm overrides (docs/vse/vse_v2_plan.md section 6 + V1dn)",
           **default_arm_cfg(reqs, baseline)}
    json.dump(cfg, open(os.path.join(out, "arm_cfg.json"), "w"), indent=1)
    cls = torch.stack([torch.from_numpy(np.asarray(Image.open(os.path.join(base["cls_dir"], f"{k:05d}.png")))
                                        .astype(np.int8)) for k in range(T)])
    mask_req = load_masks(base["mask_dir"], T, (W, H))
    stored_eq = bool(torch.equal(bool_stack(mask_req), vm.generate_masks(cls, 16)))
    vals = sorted(int(v) for v in torch.unique(cls))
    info = {"src": src, "request": os.path.join(src, "vace_request.json"), "baseline": baseline,
            "baseline_frames": n_files(os.path.join(baseline, "frames"), ".png", T),
            "hplus_targets": os.path.realpath(a.hplus_targets), "hplus_arc": os.path.realpath(a.hplus_arc),
            "key": os.path.realpath(a.key), "frames": T, "kept": req["kept"], "size": [W, H], "counts": counts,
            "cls_values": vals, "cls_format": "L png, 0 = K, 1 = B, 2 = G (vse_s2.save_cls)",
            "stored_mask_equals_generate_masks_cls_16": stored_eq, "arms": ARM_ORDER, "requests": reqs,
            "v2_preview": v2_preview(cls, mask_req), "v4": v4info}
    json.dump(info, open(os.path.join(out, "build_info.json"), "w"), indent=1)
    vi = v4info["window_mask_check"]
    print(f"[build] {out}: {len(reqs)} requests, arm_cfg.json; stored masks == generate_masks(cls, 16): {stored_eq}; "
          f"V4 window {v4info['frames']} (arc frames 1..{v4info['arc_frames']} at {a.n_ctx + 1}..{T - 1}), "
          f"inconsistent latents {[b['latent'] for b in vi['inconsistent_latents']]}; V2 generate share frames 1-28 "
          f"{info['v2_preview']['mean_generate_share_frames_1_28']}", flush=True)
    return info


# ====================================================================== score
def masked_corr(x, y, m):
    m = m.bool()
    if int(m.sum()) < 16:
        return None
    a_, b_ = x[m].double(), y[m].double()
    a_, b_ = a_ - a_.mean(), b_ - b_.mean()
    den = float((a_.norm() * b_.norm()))
    return float((a_ * b_).sum()) / den if den > 0 else None


def load_arm(probe, arm, kept, size):
    d = os.path.join(probe, arm)
    if not os.path.exists(os.path.join(d, "stats.json")):
        return None
    frames = [Image.open(os.path.join(d, "frames", f"{k:05d}.png")).convert("RGB") for k in range(kept)]
    frames = [f if f.size == size else f.resize(size, Image.LANCZOS) for f in frames]
    return {"dir": d, "frames": frames, "stats": json.load(open(os.path.join(d, "stats.json")))}


def xa_warps(info, frames, mode, cache_path, threads=4):
    """H+ targets (mode G: generated, K: kept pixels) warped into the arc's frames (arc D0 as target depth); cached."""
    key = {"targets": info["hplus_targets"], "arc": info["hplus_arc"], "src": info["src"], "frames": frames,
           "mode": mode}
    if os.path.exists(cache_path):
        c = torch.load(cache_path)
        if c.get("key") == key:
            return c["warps"]
    torch.set_num_threads(threads)
    tdir, hdir, src = info["hplus_targets"], info["hplus_arc"], info["src"]
    sources = xa.target_sources(tdir, hdir, xa.load_views(os.path.join(hdir, "cams.json")), xa.target_frames(tdir),
                                mode)
    views = xa.load_views(os.path.join(src, "cams.json"))
    warps = {}
    for k in frames:
        rgb, valid = xa.warp_sources(sources, xa.read_d0(src, k), views[k])
        warps[k] = (rgb.half(), valid)
    torch.save({"key": key, "warps": warps}, cache_path)
    return warps


def arm_seconds(m):
    """Wall time of one real window of this arm: the pipe call plus the extra VAE encodes the hooks need, counted
    uncached (the probe caches encodes across arms, but every `pixels --pin x0` window pays its own)."""
    if not m or m.get("seconds") is None:
        return None
    return float(m["seconds"]) + float(m.get("encode_seconds_uncached") or 0.0)


def bars(m):
    """docs/vse/vse_v2_plan.md section 6 pass bars (None = an arm is missing)."""
    A = m["arms"]
    g = lambda arm, k: (A.get(arm) or {}).get(k)  # noqa: E731
    b0 = lambda k: g("base0", k)  # noqa: E731
    out = {}

    def bar(name, ok, detail):
        out[name] = {"pass": ok, "detail": detail}

    def all_set(*v):
        return all(x is not None for x in v)
    r = b0("repro_psnr_db")
    bar("base0_repro_ge_40", None if r is None else r >= 40.0, f"repro {r}")
    C, k0 = g("ceiling", "kept_psnr_reqmask_pooled"), b0("kept_psnr_reqmask_pooled")
    for arm in ("V1", "V1dn", "V2"):                                    # plan: V2 must also hold the V1 bars
        k1, r1, r0 = g(arm, "kept_psnr_reqmask_pooled"), g(arm, "ring_psnr_db"), b0("ring_psnr_db")
        e1, e0, t1, t0 = g(arm, "g_edit_strength"), b0("g_edit_strength"), arm_seconds(A.get(arm)), b0("seconds")
        if all_set(k1, C, k0):
            bar(f"{arm}_kept_ge_min(C-1,base0+1)", k1 >= min(C - 1, k0 + 1), f"{k1:.2f} vs min({C - 1:.2f}, "
                                                                               f"{k0 + 1:.2f})")
        if all_set(r1, r0):
            bar(f"{arm}_ring_ge_base0+1", r1 >= r0 + 1, f"{r1:.2f} vs {r0 + 1:.2f}")
        if all_set(e1, e0):
            bar(f"{arm}_g_edit_0.85-1.15x", 0.85 * e0 <= e1 <= 1.15 * e0, f"{e1:.3f} vs base0 {e0:.3f}")
        if all_set(t1, t0):
            enc = g(arm, "encode_seconds_uncached") or 0.0
            bar(f"{arm}_time_le_1.1x", t1 <= 1.1 * t0, f"{t1:.0f} s (sampling {t1 - enc:.0f} + encode {enc:.0f}) "
                                                       f"vs {t0:.0f} s, limit {1.1 * t0:.0f}")
    k2, k1, kc = g("V2", "kept_psnr_Kclass_raw"), g("V1", "kept_psnr_Kclass_raw"), g("ceiling", "kept_psnr_Kclass_raw")
    if all_set(k2, k1, kc):
        bar("V2_Kclass_ge_V1+1_or_C-1.5", k2 >= k1 + 1 or k2 >= kc - 1.5, f"{k2:.2f} vs {k1 + 1:.2f} / {kc - 1.5:.2f}")
    x4, x0, x1 = (((A.get(arm) or {}).get("xa") or {}).get("lowpass_psnr_db") for arm in ("V4", "base0", "base1"))
    if all_set(x4, x0, x1):
        need = max(1.0, 2 * abs(x1 - x0))
        bar("V4_lowpass_XA_gain", x4 - x0 >= need, f"+{x4 - x0:.2f} dB vs {need:.2f}")
    k4 = g("V4", "kept_psnr_reqmask_pooled")
    if all_set(k4, k0):
        bar("V4_kept_ge_base0-0.5", k4 >= k0 - 0.5, f"{k4:.2f} vs {k0 - 0.5:.2f}")
    l5, l0, e5, e0 = g("V5", "g_layout"), b0("g_layout"), g("V5", "g_edit_strength"), b0("g_edit_strength")
    if all_set(l5, l0):
        bar("V5_g_layout_gt_base0", l5 > l0, f"{l5:.3f} vs {l0:.3f}")
    if all_set(e5, e0):
        bar("V5_g_edit_ge_0.8x", e5 >= 0.8 * e0, f"{e5:.3f} vs {0.8 * e0:.3f}")
    peaks = {arm: v.get("peak_gpu_gb") for arm, v in A.items() if v and v.get("peak_gpu_gb")}
    if peaks:
        bar("peak_gpu_le_30GB", max(peaks.values()) <= 30.0, f"max {max(peaks.values()):.1f} GB")
    return out


def cmd_score(a):
    t0 = time.time()
    torch.set_num_threads(a.threads)
    probe = os.path.abspath(a.probe)
    info = json.load(open(os.path.join(probe, "build_info.json")))
    if a.hplus_targets:
        info["hplus_targets"] = os.path.realpath(a.hplus_targets)
    if a.hplus_arc:
        info["hplus_arc"] = os.path.realpath(a.hplus_arc)
    baseline = os.path.realpath(a.baseline or info["baseline"])
    req = vm.read_request(info["requests"]["base0"], "vace")
    W, H, T, kept = req["width"], req["height"], req["frames"], int(req["kept"])
    size = (W, H)
    src = info["src"]
    rgb = [ve.load_rgb(os.path.join(req["rgb_dir"], f"{k:05d}.png"), size) for k in range(kept)]
    orig = [ve.load_rgb(os.path.join(src, "rgb_orig", f"{k:05d}.png"), size) for k in range(kept)]
    mask_req = load_masks(req["mask_dir"], kept, size)
    cls = vp.load_cls(req, kept)
    ref_px = vp.ref_pin_pixels(mask_req)
    acc = [k for k in req["accepted"] if 0 < k < kept]
    xa_frames = acc[::max(1, a.xa_stride)]
    for f in GRID_FRAMES:
        if f in acc and f not in xa_frames:
            xa_frames.append(f)
    xa_frames = sorted(xa_frames)
    warpG = xa_warps(info, xa_frames, "G", os.path.join(probe, "xa_cache_G.pt"), a.threads)
    kc_frames = xa_frames[::max(1, a.k_stride)]
    warpK = xa_warps(info, kc_frames, "K", os.path.join(probe, "xa_cache_K.pt"), a.threads)
    gen = {k: cls[k] != vm.K_CLS for k in xa_frames}
    Gm = {k: cls[k] == vm.G_CLS for k in range(kept)}
    # arm-independent pieces: g_edit_strength's denominator, the K-on-K control
    num_k = cnt_k = 0.0
    for f in range(1, kept):
        Km = (cls[f] == vm.K_CLS).numpy()
        d = np.abs(np.asarray(rgb[f], np.float32) - np.asarray(orig[f], np.float32))[Km]
        num_k += float(d.sum())
        cnt_k += d.size
    den_edit = num_k / max(cnt_k, 1)
    kctl = xa.Agree()
    for k in kc_frames:
        rw, val = warpK[k]
        kctl.add(rw.float(), to_t(rgb[k]), val & (cls[k] == vm.K_CLS))
    k_ctrl = {**kctl.result(), "frames": kc_frames,
              "overlap_share_of_K": float(np.mean([float((warpK[k][1] & (cls[k] == vm.K_CLS)).sum())
                                                   / max(int((cls[k] == vm.K_CLS).sum()), 1) for k in kc_frames]))}
    arms = {}
    loaded = {}
    names = ARM_ORDER + ["baseline"]
    for arm in names:
        L = load_arm(probe, arm, kept, size) if arm != "baseline" else (
            {"dir": baseline, "frames": [Image.open(os.path.join(baseline, "frames", f"{k:05d}.png")).convert("RGB")
                                         for k in range(kept)],
             "stats": json.load(open(os.path.join(baseline, "stats.json")))}
            if os.path.exists(os.path.join(baseline, "stats.json")) else None)
        if L is None:
            arms[arm] = None
            continue
        loaded[arm] = L
        out, st = L["frames"], L["stats"]
        mask_used = load_masks(os.path.join(L["dir"], "mask_used"), kept, size) \
            if os.path.isdir(os.path.join(L["dir"], "mask_used")) else mask_req
        own_px = None
        pc = os.path.join(L["dir"], "pin_cells.npy")
        if os.path.exists(pc):
            c = torch.from_numpy(np.load(pc))
            n_ref = 1 if st.get("reference", True) else 0
            if bool(c.any()):
                s = int((st.get("hooks") or {}).get("arc_frame0_in_window", 0))
                own_px = vh.cells_to_pixels(c[None, None], n_ref, (c.shape[0] - n_ref) * 4 - 3)[s:s + kept]
        met = vp.arm_metrics(rgb, out, mask_used, mask_req, cls, kept, acc, own_px, ref_px)
        met.pop("kept_psnr_db", None)
        num = cnt = 0.0
        for f in range(1, kept):
            d = np.abs(np.asarray(out[f], np.float32) - np.asarray(orig[f], np.float32))[Gm[f].numpy()]
            num += float(d.sum())
            cnt += d.size
        met["g_edit_strength"] = (num / max(cnt, 1)) / max(den_edit, 1e-6)
        wsum = csum = 0.0
        for f in acc:
            r_ = masked_corr(vm.edge_map(to_t(out[f])), vm.edge_map(to_t(orig[f])), Gm[f])
            if r_ is not None:
                w = float(Gm[f].sum())
                wsum += w * r_
                csum += w
        met["g_layout"] = wsum / csum if csum else None
        ag = xa.Agree()
        ov = []
        for k in xa_frames:
            rw, val = warpG[k]
            m = val & gen[k]
            ov.append(float(m.sum()) / max(int(gen[k].sum()), 1))
            ag.add(rw.float(), to_t(out[k]), m)
        met["xa"] = {**ag.result(), "overlap_share_of_generated": float(np.mean(ov)), "frames": xa_frames}
        for k in ("seconds", "encode_seconds", "encode_seconds_uncached", "peak_gpu_gb", "pinned_cells", "seed",
                  "hooks", "pin_cell_share", "pin_channel_conflict"):
            if k in st:
                met[k] = st[k]
        if arm == "base0":
            met.update(vp.repro_stats([Image.open(os.path.join(L["dir"], "frames", f"{k:05d}.png")).convert("RGB")
                                       for k in range(T)], baseline))
        arms[arm] = met
    seed = None
    if "base0" in loaded and "base1" in loaded:
        sG, sO = xa.Agree(), xa.Agree()
        for k in xa_frames:
            x0_, x1_ = to_t(loaded["base0"]["frames"][k]), to_t(loaded["base1"]["frames"][k])
            sG.add(x0_, x1_, Gm[k])
            sO.add(x0_, x1_, warpG[k][1] & gen[k])
        seed = {"on_G": sG.result(), "on_xa_overlap": sO.result(), "frames": xa_frames}
    res = {"probe": probe, "baseline": baseline, "kept": kept, "xa_frames": xa_frames, "k_control": k_ctrl,
           "seed_floor": seed, "g_edit_denominator_K": den_edit, "arms": arms}
    res["bars"] = bars(res)
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(probe, "probe_metrics.json"), "w"), indent=1)
    write_table(probe, res)
    write_grids(probe, req, rgb, mask_req, cls, loaded, warpG, gen)
    print(f"[score] {probe}: {sum(v is not None for v in arms.values())} arms scored in {res['seconds']:.0f} s -> "
          f"probe_metrics.json, probe_table.md, grid_kept.jpg, grid_gen.jpg", flush=True)
    return res


def _f(v, fmt="{:.2f}"):
    return "-" if v is None else fmt.format(v)


def write_table(probe, res):
    cols = [("seconds", "s", "{:.0f}"), ("encode_seconds_uncached", "+ encode s", "{:.0f}"),
            ("kept_psnr_db_pooled", "kept (mask used)", "{:.2f}"),
            ("kept_psnr_reqmask_pooled", "kept (req mask)", "{:.2f}"), ("kept_psnr_Kclass_raw", "Kclass", "{:.2f}"),
            ("ring_psnr_db", "ring", "{:.2f}"), ("bring_psnr_db", "B-ring", "{:.2f}"), ("k_drift", "k_drift", "{:.2f}"),
            ("g_edit_strength", "g_edit", "{:.3f}"), ("g_layout", "g_layout", "{:.3f}")]
    head = ["arm"] + [c[1] for c in cols] + ["XA dB", "XA low-pass", "XA dE", "XA px", "repro"]
    lines = [f"# VSE v2 probe: {probe}", "", f"Scored {time.strftime('%Y-%m-%d %H:%M')}; frames 1-{res['kept'] - 1} "
             f"pooled; XA at frames {res['xa_frames']} (H+ generated warped into U generated).", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for arm, m in res["arms"].items():
        if m is None:
            lines.append(f"| {arm} | not run |" + " |" * (len(head) - 2))
            continue
        x = m.get("xa") or {}
        row = [arm] + [_f(m.get(k), f) for k, _, f in cols] + [_f(x.get("psnr_db")), _f(x.get("lowpass_psnr_db")),
                                                               _f(x.get("lab_de_mean")), _f(x.get("pixels"), "{:d}"),
                                                               _f(m.get("repro_psnr_db"))]
        lines.append("| " + " | ".join(row) + " |")
    s, k = res["seed_floor"], res["k_control"]
    lines += ["", f"- K-on-K warp control: {_f(k.get('psnr_db'))} dB (low-pass {_f(k.get('lowpass_psnr_db'))}), "
                  f"overlap {_f(k.get('overlap_share_of_K'), '{:.3f}')} of K"]
    if s:
        lines.append(f"- seed floor (base0 vs base1): on G {_f(s['on_G']['psnr_db'])} dB / low-pass "
                     f"{_f(s['on_G']['lowpass_psnr_db'])}; on the XA overlap {_f(s['on_xa_overlap']['psnr_db'])} dB / "
                     f"low-pass {_f(s['on_xa_overlap']['lowpass_psnr_db'])}")
    lines.append("- s = the pipe call; + encode s = the extra VAE encodes of x0-pin / layout start, uncached (the "
                 "probe shares one encode across arms, a real window pays it): the time bar uses their sum")
    for arm, m in res["arms"].items():
        c = (m or {}).get("pin_channel_conflict") or {}
        if c.get("cells"):
            where = "; ".join(f"latent {w['latent']} (frames {w['frames'][0]}-{w['frames'][-1]}, its channel reads "
                              f"frame {w['channel_reads'][0]}: {100 * c['per_latent'][w['latent']]:.1f}% of its pinned "
                              f"cells)" for w in c.get("where", []))
            lines.append(f"- {arm}: {c['cells']} pinned cells ({100 * c['share']:.1f}%) carry 'generate' "
                         f"mask-channel tokens (window numbering: {where}). VACE was told to generate cells the pin "
                         f"holds, and a latent also feeds the next frames through the causal decoder, so part of this "
                         f"arm's change vs base0 comes from that conflict, not from the pin alone")
    lines += ["", "## Pass bars (docs/vse/vse_v2_plan.md section 6)", ""]
    for name, b in res["bars"].items():
        lines.append(f"- {name}: {'PASS' if b['pass'] else ('FAIL' if b['pass'] is False else 'n/a')} ({b['detail']})")
    open(os.path.join(probe, "probe_table.md"), "w").write("\n".join(lines) + "\n")


def write_grids(probe, req, rgb, mask_req, cls, loaded, warpG, gen):
    W, H = req["width"], req["height"]
    frames = [f for f in GRID_FRAMES if f < len(rgb)]
    black = Image.new("RGB", (W, H))
    b0 = loaded.get("base0")
    rows, titles = [], [f"VACE input; rows f{','.join(map(str, frames))}",
                        "mask (white = generate)", "K/B/G (green K, yellow B, red G)", "stored baseline (raw)"]
    kept_arms = [arm for arm in ("V1", "V1dn", "V2", "V5") if arm in loaded]
    titles += [f"{arm} (raw)" for arm in kept_arms]
    if "V1" in loaded:
        titles.append("V1 |error| vs input on K, x4")
    for f in frames:
        inp = Image.open(os.path.join(b0["dir"], "input", f"{f:05d}.png")).convert("RGB") if b0 else black
        row = [inp, mask_req[f].convert("RGB"), Image.fromarray(vm.class_image(cls[f])),
               loaded["baseline"]["frames"][f] if "baseline" in loaded else black]
        row += [loaded[arm]["frames"][f] for arm in kept_arms]
        if "V1" in loaded:
            e = np.abs(np.asarray(loaded["V1"]["frames"][f], np.float32) - np.asarray(rgb[f], np.float32)) * 4
            e[(cls[f] != vm.K_CLS).numpy()] = 0
            row.append(Image.fromarray(e.clip(0, 255).astype(np.uint8)))
        rows.append(row)
    ve.titled_grid(rows, titles, scale=0.5).save(os.path.join(probe, "grid_kept.jpg"), quality=90)
    gen_arms = [arm for arm in ("base0", "base1", "V1", "V1dn", "V4") if arm in loaded]
    titles = [f"{arm} (raw)" for arm in gen_arms] + ["H+ warped into U (overlap)"]
    titles[0] = f"{titles[0]}; rows f{','.join(map(str, frames))}"
    rows = []
    for f in frames:
        row = [loaded[arm]["frames"][f] for arm in gen_arms]
        if f in warpG:
            rw, val = warpG[f]
            m = (val & gen[f]).numpy()
            img = (rw.float().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            img[~m] = 0
            row.append(Image.fromarray(img))
        else:
            row.append(black)
        rows.append(row)
    ve.titled_grid(rows, titles, scale=0.5).save(os.path.join(probe, "grid_gen.jpg"), quality=90)


def main():
    ap = argparse.ArgumentParser(description="VSE v2 job 1: build the probe inputs / score the probe arms (CPU)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="per-arm requests, V4's context window, arm_cfg.json, build_info.json")
    b.add_argument("--src", required=True, help="arc dir with vace_request.json, cls/, rgb_orig/, cams.json")
    b.add_argument("--hplus_targets", required=True, help="<run>/targets/H+ (rgb/, w/, K/, dhat/, dmask/, index.json)")
    b.add_argument("--key", required=True, help="K0's edited keyframe png (V4 window position n_ctx)")
    b.add_argument("--out", required=True, help="probe dir (requests/, inputs/, arm_cfg.json, build_info.json)")
    b.add_argument("--hplus_arc", default="", help="H+ arc dir with cams.json, D0/ (default <key>/../../arc)")
    b.add_argument("--baseline", default="", help="stored VACE dir of the arc (default: the request's out_dir)")
    b.add_argument("--n_ctx", type=int, default=16, help="H+ targets placed in front of K0 in V4's window")
    b.add_argument("--force", action="store_true", help="rebuild although arms already ran on the old inputs")
    s = sub.add_parser("score", help="probe_metrics.json, probe_table.md, grid_kept.jpg, grid_gen.jpg")
    s.add_argument("--probe", required=True, help="probe dir (build + vace_probe.py probe outputs)")
    s.add_argument("--baseline", default="", help="stored VACE dir (default: build_info.json's)")
    s.add_argument("--hplus_targets", default="", help="override build_info.json's H+ targets dir")
    s.add_argument("--hplus_arc", default="", help="override build_info.json's H+ arc dir")
    s.add_argument("--xa_stride", type=int, default=1, help="XA on every n-th accepted frame (grid frames always)")
    s.add_argument("--k_stride", type=int, default=2, help="K-on-K control on every n-th XA frame")
    s.add_argument("--threads", type=int, default=4, help="torch CPU threads (login node: 600 s CPU per process)")
    a = ap.parse_args()
    if a.cmd == "build" and not a.hplus_arc:
        a.hplus_arc = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(a.key))), "arc")
    {"build": cmd_build, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
