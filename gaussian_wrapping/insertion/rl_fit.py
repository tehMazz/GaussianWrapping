"""RL (relighting study, docs/handoff/HANDOFF_RELIGHT.md), step 3: fit generated frames back into the composite 3DGS.

    # RL-A (object matched to the scene): only the object and the shadow band may change
    python gaussian_wrapping/insertion/rl_fit.py --mode A --place <pair>/place_sh --base_ply <composite.ply> \
        --cams <cameras.json> --aux <aux dir> --targets <frames dir> --out <rl dir>/<arm>
    # RL-B (whole-scene relight): every Gaussian the supervised frames see may change
    python gaussian_wrapping/insertion/rl_fit.py --mode B --place <pair>/place_sh --base_ply <composite.ply> \
        --cams <clip>/cameras.json --targets <clip>/gen/<name>/frames --out <rl dir>/<arm> [--target_kind light]

<rl dir> = output/relighting/insertion/<target>/<asset>.
A sibling of fit_harmonize.py (left untouched: its v7 results must stay reproducible); it fits the frames directly
instead of through one 3D light. Targets are <targets>/%05d.png (or <camera name>.png) for the "orbit" cameras of
--cams; frame 80 of a closed clip is never used.

Trainable (house rule: no colour-only fit, geometry stays trainable inside a trust region):
  position, scale, opacity, colour (DC and SH rest); rotation frozen; no densify, no prune.
  --colour_only 1: only the colour (DC and SH rest) is trained; position, scale and opacity stay exactly as they
  are. The user's choice of 2026-12-09 for the object match with DOT3D (RL-A1c, scripts/dot3d_match.sh): DOT3D
  changes shading and colour, never shape, so there is nothing for the geometry to follow. Everywhere else the
  house rule stands.
  Position step of a row = its own limit / --xyz_steps (Adam's noise alone then stays far from the limit, so
  "rows at the position bound" counts rows the images really pushed there).
  A: object rows + shadow-band rows. Band rows: half trust, colour may only darken, SH rest frozen.
  B: rows seen by >= --min_seen supervised frames; the rest stays untouched (share reported as "unrelit").
Target:
  A: generated frame inside the edit region E (object + shadow band), start render outside; colour-matched outside
     E; same-view gate (--gate_db) as fit_harmonize.
  B: the whole generated frame (--target_kind raw) or start * blur(generated) / blur(start) (light: the source
     texture with the generated lighting); empty pixels (start alpha < 0.5) are left out; edge-structure gate.
Loss: 0.8 L1 + 0.2 (1 - SSIM) + --w_lpips LPIPS-VGG. B: L1 weighted by --weights maps (rl_eval.py weights), and a
6-number per-frame colour code (gain + offset per channel, zero mean over the frames) absorbs flicker.
Held out: B: every --holdout_every-th path frame; both modes: the pair's training views (rendered, never fitted).
Writes composite_fit.ply, fit.json, targets.jpg, heldout.jpg, fit_replay.mp4 (10 cameras), fit_orbit.mp4,
renders/{orbit,views}/<name>.png.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402
from insertion.fit_harmonize import band_rows, dilate, edit_region, psnr  # noqa: E402


# ------------------------------------------------------------------------------------------ pure helpers
def masked_blur(x, sigma, valid=None):
    """Gaussian blur of an HxW map that ignores invalid pixels (normalised convolution)."""
    from scipy.ndimage import gaussian_filter
    if valid is None:
        return gaussian_filter(x, sigma)
    v = valid.astype(np.float32)
    return gaussian_filter(x * v, sigma) / np.maximum(gaussian_filter(v, sigma), 1e-4)


def light_only_target(r0, Q, sigma, valid=None, eps=0.02):
    """start * blur(generated) / blur(start), per channel: keeps the start render's texture and takes only the
    low-frequency lighting of the generated frame. r0, Q: HxWx3 in [0, 1]."""
    out = np.empty_like(r0)
    for ch in range(3):
        num = masked_blur(Q[..., ch], sigma, valid)
        den = masked_blur(r0[..., ch], sigma, valid)
        out[..., ch] = r0[..., ch] * (num + eps) / (den + eps)
    return np.clip(out, 0, 1).astype(np.float32)


def lum_light_target(r0, Q, sigma, valid=None, eps=0.02):
    """Like light_only_target, but only the BRIGHTNESS is taken locally: the start render gets one gain per colour
    channel (mean of the generated frame / mean of the start render), then is multiplied by blur(grey generated) /
    blur(grey of that). Shadows and pools of light come through; local colours of content the video model invented
    do not. (A least-squares colour fit was tried first, 2026-12-08: against re-invented texture it flattens the
    contrast and the result is hazy; a plain gain keeps the start render's contrast.)"""
    v = np.ones(r0.shape[:2], bool) if valid is None else valid
    gain = (Q[v].mean(0) + eps) / (r0[v].mean(0) + eps)
    g = r0 * gain[None, None]
    ratio = (masked_blur(Q.mean(-1), sigma, valid) + eps) / (masked_blur(g.mean(-1), sigma, valid) + eps)
    return np.clip(g * ratio[..., None], 0, 1).astype(np.float32)


def ecorr(x, y, m=None):
    """Correlation of the edge maps (Sobel magnitude of the blurred grey image) of two images: 1 = same structure."""
    from scipy.ndimage import gaussian_filter, sobel

    def edges(im):
        g = gaussian_filter(im.mean(-1), 1.0)
        return np.hypot(sobel(g, 0), sobel(g, 1))
    ex, ey = edges(x), edges(y)
    if m is not None:
        ex, ey = ex[m], ey[m]
    ex, ey = ex - ex.mean(), ey - ey.mean()
    return float((ex * ey).sum() / max(math.sqrt(float((ex ** 2).sum()) * float((ey ** 2).sum())), 1e-12))


def tone_transfer(start, fit, target, m=None):
    """Share of the start -> target mean-colour shift that the fit reproduces (1 = all of it, 0 = none). None when
    the target barely differs from the start."""
    f = (lambda im: im[m].mean(0)) if m is not None else (lambda im: im.reshape(-1, 3).mean(0))
    s, r, t = f(start), f(fit), f(target)
    d = t - s
    if float(np.linalg.norm(d)) < 0.01:
        return None
    return float(np.dot(r - s, d) / np.dot(d, d))


def local_light(start, fit, target, valid, sigma=12.0):
    """The part of the relight that is NOT one global colour change. The best global colour grade start -> target
    (3x4 affine, rl_prep.fit_tone) is removed from the blurred target and from the blurred fit:
    -> (energy = mean |blurred target - graded blurred start| on the 0-255 scale: how much local lighting (shadows,
        pools of light) the target has; 0 for a pure colour grade,
        share = how much of that local part the fit reproduces: 1 = all, 0 = none; None when energy < 1)."""
    v4 = _down4(valid.astype(np.float32)) > 0.5
    bs, bf, bt = (blur_small(im, valid, sigma) for im in (start, fit, target))
    return local_light_blurred(bs, bf, bt, v4)


def _down4(x):
    """4x4 block mean (the statistic needs no full resolution)."""
    H, W = x.shape[0] // 4 * 4, x.shape[1] // 4 * 4
    x = x[:H, :W]
    return x.reshape(H // 4, 4, W // 4, 4, *x.shape[2:]).mean((1, 3))


def blur_small(im, valid, sigma=12.0):
    """im (H,W,3) -> its masked blur at quarter resolution."""
    v = _down4(valid.astype(np.float32))
    num = _down4(im * valid[..., None])
    from scipy.ndimage import gaussian_filter
    den = np.maximum(gaussian_filter(v, sigma / 4), 1e-4)
    return np.stack([gaussian_filter(num[..., c], sigma / 4) / den for c in range(3)], -1).astype(np.float32)


def local_light_blurred(bs, bf, bt, valid):
    """local_light on images that are already blurred (blur_small)."""
    from insertion.rl_prep import apply_tone, fit_tone
    base = apply_tone(bs, fit_tone(bs, bt, valid))
    rt, rf = (bt - base)[valid], (bf - base)[valid]
    energy = float(np.abs(rt).mean() * 255)
    if energy < 1.0:
        return energy, None
    return energy, float((rf * rt).sum() / max(float((rt * rt).sum()), 1e-12))


def centred_code(code):
    """Per-frame colour codes with their mean over the frames removed (the scene itself must carry the mean relight)."""
    return code - code.mean(0, keepdim=True)


def apply_code(img, c6):
    """img (3,H,W) * exp(gain) + offset, c6 = (gain r,g,b, offset r,g,b)."""
    import torch
    return img * torch.exp(c6[:3])[:, None, None] + c6[3:][:, None, None]


def held_out(k, every, phase):
    return every > 0 and k % every == phase


def find_target(targets, k, name):
    for cand in (os.path.join(targets, f"{k:05d}.png"), os.path.join(targets, name + ".png")):
        if os.path.exists(cand):
            return cand
    return None


def visible_counts(xyz, views, tol=0.1):
    """Number of views in which each Gaussian centre projects inside the image on (or in front of) the rendered
    surface. xyz (N,3) cuda tensor; views: dicts with cam and depth (numpy HxW, 0 = empty)."""
    import torch
    cnt = torch.zeros(xyz.shape[0], dtype=torch.int32, device=xyz.device)
    for v in views:
        c = v["cam"]
        w2c = torch.tensor(np.asarray(c["w2c"]), dtype=torch.float32, device=xyz.device)
        Xc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = Xc[:, 2]
        zs = z.clamp(min=1e-6)
        u = (c["fx"] * Xc[:, 0] / zs + c["cx"]).floor().long()
        w_ = (c["fy"] * Xc[:, 1] / zs + c["cy"]).floor().long()
        inb = (z > 0.01) & (u >= 0) & (u < c["W"]) & (w_ >= 0) & (w_ < c["H"])
        zd = torch.tensor(v["depth"], dtype=torch.float32, device=xyz.device)[w_.clamp(0, c["H"] - 1),
                                                                               u.clamp(0, c["W"] - 1)]
        cnt += (inb & (zd > 0) & (z <= zd * (1 + tol))).int()
    return cnt


# ------------------------------------------------------------------------------------------------- main
def main(a):
    import torch
    from lpipsPyTorch import lpips as lpips_fn
    from utils.loss_utils import ssim
    t_start = time.time()
    A = a.mode == "A"
    P = json.load(open(os.path.join(a.place, "placement.json")))
    cj = json.load(open(a.cams))
    camj = cj["orbit"]
    os.makedirs(a.out, exist_ok=True)
    g = C.read_gs_ply(a.base_ply)
    g["opacity"] = np.clip(np.nan_to_num(g["opacity"], nan=0.0, posinf=15.0, neginf=-15.0), -15.0, 15.0)
    N = C.gs_len(g)
    n_obj = P["n_object"]
    Ht = P["height_target_units"]
    obj_rows = np.zeros(N, bool)
    obj_rows[N - n_obj:] = True
    m = C.gw_model(g, requires_grad=True)
    dev = "cuda"

    def lp(x, y):
        return lpips_fn(x.clamp(0, 1)[None] * 2 - 1, y.clamp(0, 1)[None] * 2 - 1, net_type="vgg").mean()

    # ---- targets (kept on the CPU; one is moved to the GPU per step)
    views = []
    for k, c0 in enumerate(camj):
        c = dict(c0, w2c=np.array(c0["w2c"]))
        name = c["name"]
        tp = None if a.null_targets else find_target(a.targets, k, name)
        if tp is None and not a.null_targets:
            continue
        r = C.render(m, c, depth=True)
        r0 = r["rgb"].permute(1, 2, 0).cpu().numpy()
        z0 = r["depth"].cpu().numpy()
        Q = r0.copy() if a.null_targets else C.load_rgb(tp, (c["W"], c["H"])).astype(np.float32) / 255
        v = {"k": k, "name": name, "cam": c, "mc": C.minicam(c), "r0": r0, "depth": z0, "Q_raw": Q}
        if A:
            oa = C.load_rgb(os.path.join(a.aux, "orbit", name + "_objalpha.png"))[..., 0].astype(np.float32) / 255
            zs = np.load(os.path.join(a.aux, "orbit", name + "_scene_depth.npy"))
            zo_p = os.path.join(a.aux, "orbit", name + "_obj_depth.npy")
            E, w = edit_region(c, oa, zs, P, a, np.load(zo_p) if os.path.exists(zo_p) else None)
            outside = ~dilate(E, 2 * a.dilate)
            if a.colour_match and not a.null_targets:  # undo the generator's global re-toning (as fit_harmonize)
                Qm = np.empty_like(Q)
                for ch in range(3):
                    A_ = np.stack([Q[..., ch][outside], np.ones(int(outside.sum()))], 1)
                    coef = np.linalg.lstsq(A_, r0[..., ch][outside], rcond=None)[0]
                    Qm[..., ch] = Q[..., ch] * coef[0] + coef[1]
                Q = np.clip(Qm, 0, 1)
            from scipy.ndimage import gaussian_filter as _gf
            blur = lambda x: np.stack([_gf(x[..., ch], a.gate_blur) for ch in range(3)], -1)  # noqa: E731
            gate = psnr(blur(Q), blur(r0), outside)
            v.update(Q=Q, T=(w[..., None] * Q + (1 - w[..., None]) * r0).astype(np.float32), E=E,
                     valid=np.ones(E.shape, bool), gate=gate, ok=bool(gate >= a.gate_db), held=False)
        else:
            valid = ~dilate(z0 <= 0, a.erode_valid)
            gate = ecorr(Q, r0, valid)
            T = {"light": lambda: light_only_target(r0, Q, a.light_blur, valid),
                 "lum": lambda: lum_light_target(r0, Q, a.light_blur, valid), "raw": lambda: Q}[a.target_kind]()
            v.update(Q=Q, T=T, E=valid, valid=valid, gate=gate, ok=bool(gate >= a.gate_ecorr),
                     held=held_out(k, a.holdout_every, a.holdout_phase))
            wp = os.path.join(a.weights, f"{k:05d}.npy") if a.weights else ""
            v["W"] = np.load(wp).astype(np.float32) if wp and os.path.exists(wp) else None
        views.append(v)
        C.log(f"target {name}: gate {v['gate']:.2f} ({'ok' if v['ok'] else 'DROPPED'})"
              f"{' held out' if v['held'] else ''}, region {v['E'].mean():.3f}")
    sup = [v for v in views if v["ok"] and not v["held"]]
    if not sup:
        raise SystemExit("[rl_fit] no usable target")
    for i, v in enumerate(sup):
        v["si"] = i

    # ---- trainable rows
    rows = np.zeros(N, bool)
    bnd = np.zeros(N, bool)
    if A:
        bnd = band_rows(g, P, a, n_obj)
        rows = obj_rows | bnd
    else:
        cnt = visible_counts(m._xyz.detach(), sup).cpu().numpy()
        rows = cnt >= a.min_seen
        seen_any = visible_counts(m._xyz.detach(), views).cpu().numpy() >= 1
    rows_t = torch.tensor(rows, device=dev)
    obj_t = torch.tensor(obj_rows, device=dev)
    bnd_t = torch.tensor(bnd, device=dev)
    rest_t = (rows_t & ~bnd_t) if A else rows_t
    x0, s0, o0 = m._xyz.detach().clone(), m._scaling.detach().clone(), m._opacity.detach().clone()
    dc0 = m._features_dc.detach().clone()

    def masked(mask):
        return lambda gr: torch.nan_to_num(gr, 0.0, 0.0, 0.0) * mask.view(-1, *([1] * (gr.dim() - 1))).to(gr.dtype)
    m._rotation.requires_grad_(False)
    geom = [] if a.colour_only else [m._xyz, m._scaling, m._opacity]
    for p in (m._xyz, m._scaling, m._opacity):
        p.requires_grad_(not a.colour_only)
    for p in geom + [m._features_dc]:
        p.register_hook(masked(rows_t))
    # _xyz is stepped in units of each row's own limit (scaled by lim_x right after opt.step)
    groups = [{"params": [p], "lr": lr} for p, lr in zip(geom, (1.0 / a.xyz_steps, a.lr_scale, a.lr_opa))]
    groups.append({"params": [m._features_dc], "lr": a.lr_dc})
    if m._features_rest.shape[1] > 0:
        m._features_rest.register_hook(masked(rest_t))
        groups.append({"params": [m._features_rest], "lr": a.lr_rest})
    else:
        m._features_rest.requires_grad_(False)
    code = None
    if not A and a.frame_code:
        code = torch.zeros(len(sup), 6, device=dev, requires_grad=True)
        groups.append({"params": [code], "lr": a.lr_code})
    opt = torch.optim.Adam(groups, eps=1e-15)
    if A:  # as fit_harmonize: object rows full trust, band rows half
        lim_x = torch.where(obj_t, a.trust_xyz * Ht, 0.5 * a.trust_xyz * Ht)[:, None]
        lim_s = torch.where(obj_t, math.log(a.trust_scale), 0.5 * math.log(a.trust_scale))[:, None]
        lim_o = torch.where(obj_t, a.trust_opa, 0.5 * a.trust_opa)[:, None]
    else:      # every row: a fraction of its own size
        lim_x = (a.trust_own * torch.exp(s0).median(1).values)[:, None]
        lim_s = torch.full((N, 1), math.log(a.trust_scale), device=dev)
        lim_o = torch.full((N, 1), a.trust_opa, device=dev)
    C.log(f"mode {a.mode}{' (colour only)' if a.colour_only else ''}: {len(sup)} supervised frames, {sum(v['held'] for v in views)} held out, "
          f"{sum(not v['ok'] for v in views)} dropped; trainable rows {int(rows.sum())} / {N}")

    # ---- target sheet
    pick = views[:: max(1, len(views) // 8)][:8]
    last = "edit region" if A else "loss weight (black = unused)"

    def last_col(v):
        if A:
            return C.to_u8(np.where(v["E"][..., None], v["Q"], v["r0"] * 0.4))
        w = v["valid"].astype(np.float32) * (v["W"] if v.get("W") is not None else 1.0)
        return C.to_u8(np.repeat(w[..., None], 3, -1))
    C.titled_grid([[C.to_u8(v["r0"]), C.to_u8(v["Q_raw"]), C.to_u8(v["T"]), last_col(v)] for v in pick],
                  ["start render", "generated frame", "fit target", last], os.path.join(a.out, "targets.jpg"), width=300,
                  row_titles=[f"{v['name']}{' held' if v['held'] else ''}{'' if v['ok'] else ' DROP'}" for v in pick])

    # ---- optimisation
    rec = [views[i] for i in np.linspace(0, len(views) - 1, min(10, len(views))).round().astype(int)]
    replay, losses, nan_rows = [], [], 0
    rng = np.random.default_rng(0)
    if a.w_lpips > 0:  # build LPIPS-VGG outside the timer
        with torch.no_grad():
            lp(torch.zeros(3, 64, 64, device=dev), torch.zeros(3, 64, 64, device=dev))
    t_fit = time.time()
    from PIL import Image
    for it in range(a.iters + 1):
        if it % a.record_every == 0 or it == a.iters:
            tiles = [np.asarray(Image.fromarray(C.to_u8(C.render(m, v["mc"])["rgb"])).resize((320, 184))) for v in rec]
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
            replay.append(np.concatenate([np.concatenate(tiles[i:i + 5], 1) for i in range(0, len(tiles), 5)], 0))
        if it == a.iters:
            break
        v = sup[rng.integers(len(sup))]
        T = torch.tensor(v["T"], device=dev).permute(2, 0, 1)
        V = torch.tensor(v["valid"], device=dev, dtype=torch.float32)[None]
        Wt = V if v.get("W") is None else V * torch.tensor(v["W"], device=dev)[None]
        out = C.render(m, v["mc"], grad=True)["rgb"]
        reg = 0.0
        if code is not None:
            cz = centred_code(code)
            out = apply_code(out, cz[v["si"]])
            reg = 1e-2 * (cz ** 2).mean()
        l1 = ((out - T).abs() * Wt).sum() / (3 * Wt.sum() + 1e-6)
        loss = 0.8 * l1 + 0.2 * (1 - ssim((out * V)[None], (T * V)[None])) + reg
        if a.w_lpips > 0:
            loss = loss + a.w_lpips * lp(out * V, T * V)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        xp = m._xyz.data.clone()
        opt.step()
        with torch.no_grad():
            m._xyz.data = xp + (m._xyz.data - xp) * lim_x
            for p_, p0_ in ((m._xyz, x0), (m._scaling, s0), (m._opacity, o0), (m._features_dc, dc0)):
                bad = ~torch.isfinite(p_.data).reshape(N, -1).all(1)  # a non-finite row returns to its start
                if bad.any():
                    p_.data[bad] = p0_[bad]
                    nan_rows += int(bad.sum())
            m._xyz.data = x0 + (m._xyz.data - x0).clamp(-lim_x, lim_x)
            m._scaling.data = s0 + (m._scaling.data - s0).clamp(-lim_s, lim_s)
            m._opacity.data = o0 + (m._opacity.data - o0).clamp(-lim_o, lim_o)
            if A and bool(bnd_t.any()):  # shadow band: colour may only darken
                m._features_dc.data[bnd_t] = torch.minimum(m._features_dc.data[bnd_t], dc0[bnd_t])
        losses.append(float(l1))
        if it % 100 == 0:
            C.log(f"it {it}: L1 {np.mean(losses[-100:]):.4f} ({(it + 1) / (time.time() - t_fit):.1f} it/s)")
    fit_seconds = time.time() - t_fit
    C.write_gs_ply(os.path.join(a.out, "composite_fit.ply"), C.gw_dict(m))   # first: a video failure must not lose it
    C.write_video(replay, os.path.join(a.out, "fit_replay.mp4"), fps=4)

    # ---- renders and numbers
    stats, side = [], []
    for v in views:
        r = C.render(m, v["mc"], depth=True)
        fit = r["rgb"].permute(1, 2, 0).cpu().numpy()
        C.save_png(os.path.join(a.out, "renders", "orbit", v["name"] + ".png"), C.to_u8(fit))
        zf = r["depth"].cpu().numpy()
        both = (v["depth"] > 0) & (zf > 0)
        mm = v["E"]
        tt = lambda x: torch.tensor(x * v["valid"][..., None], device=dev).permute(2, 0, 1).float()  # noqa: E731
        v4 = _down4(v["valid"].astype(np.float32)) > 0.5
        bs_, bf_ = blur_small(v["r0"], v["valid"]), blur_small(fit, v["valid"])
        ll_t = local_light_blurred(bs_, bf_, blur_small(v["T"], v["valid"]), v4)
        ll_q = local_light_blurred(bs_, bf_, blur_small(v["Q_raw"], v["valid"]), v4)
        with torch.no_grad():
            lp_s, lp_f = float(lp(tt(v["r0"]), tt(v["T"]))), float(lp(tt(fit), tt(v["T"])))
        st = {"name": v["name"], "used": bool(v["ok"] and not v["held"]), "held_out": bool(v["held"]),
              "gate": v["gate"], "gate_ok": bool(v["ok"]), "region": float(mm.mean()),
              "l1_start": float(np.abs(v["r0"] - v["T"])[mm].mean()), "l1_fit": float(np.abs(fit - v["T"])[mm].mean()),
              "lpips_start": lp_s, "lpips_fit": lp_f, "tone_transfer": tone_transfer(v["r0"], fit, v["T"], mm),
              "edge_corr_fit_vs_start": ecorr(fit, v["r0"], v["valid"]),
              # fit vs start can never exceed target vs start: a strong relight lowers both. What the FIT lost is
              # fit vs target.
              "edge_corr_target_vs_start": ecorr(v["T"], v["r0"], v["valid"]),
              "edge_corr_fit_vs_target": ecorr(fit, v["T"], v["valid"]),
              "local_light_255": ll_t[0], "local_light_share": ll_t[1], "local_light_gen_255": ll_q[0],
              "depth_drift": float((np.abs(zf - v["depth"])[both] / v["depth"][both]).mean()) if both.any() else 0.0}
        if A:
            st["outside_change_255"] = float(np.abs(fit - v["r0"])[~dilate(mm, 2 * a.dilate)].mean() * 255)
        stats.append(st)
        side.append(np.concatenate([C.to_u8(v["r0"]), C.to_u8(v["Q_raw"]), C.to_u8(fit)], 1))
        v["fit"] = fit
    from PIL import ImageDraw
    Wd = views[0]["cam"]["W"]
    vid = []
    for f, v in zip(side, views):
        im = Image.fromarray(f)
        d = ImageDraw.Draw(im)
        for j, t in enumerate(("start render", "generated frame" + (" (held out)" if v["held"] else ""), "fit")):
            d.rectangle([j * Wd, 0, j * Wd + 8 * len(t) + 10, 20], fill=(0, 0, 0))
            d.text((j * Wd + 5, 4), t, fill=(255, 255, 255))
        vid.append(np.asarray(im))
    C.write_video(vid, os.path.join(a.out, "fit_orbit.mp4"), fps=20)
    held = [v for v in views if v["held"]]
    if held:
        hp = held[:: max(1, len(held) // 6)][:6]
        C.titled_grid([[C.to_u8(v["r0"]), C.to_u8(v["Q_raw"]), C.to_u8(v["fit"])] for v in hp],
                      ["start render", "generated frame (not fitted)", "fit"], os.path.join(a.out, "heldout.jpg"),
                      width=360, row_titles=[v["name"] for v in hp])
    vrows = []
    for c0 in cj.get("views", []):
        c = dict(c0, w2c=np.array(c0["w2c"]))
        fit = C.to_u8(C.render(m, c)["rgb"])
        C.save_png(os.path.join(a.out, "renders", "views", c["name"] + ".png"), fit)
        vrows.append((c, fit))
    if vrows:
        m0 = C.gw_model(g)
        C.titled_grid([[C.to_u8(C.render(m0, c)["rgb"]), fit] for c, fit in vrows],
                      ["start render (training view)", "fit (view never fitted)"],
                      os.path.join(a.out, "views.jpg"), width=420, row_titles=[c["name"] for c, _ in vrows])
        del m0
    with torch.no_grad():
        dx = (m._xyz - x0).abs().amax(1, keepdim=True)
        at_x = float(((dx >= 0.99 * lim_x) & rows_t[:, None]).float().sum() / max(1, int(rows.sum())))
        at_s = float((((m._scaling - s0).abs().amax(1, keepdim=True) >= 0.99 * lim_s) & rows_t[:, None]).float().sum()
                     / max(1, int(rows.sum())))
        at_o = float((((m._opacity - o0).abs() >= 0.99 * lim_o) & rows_t[:, None]).float().sum() / max(1, int(rows.sum())))
        cz = centred_code(code).detach().cpu().numpy() if code is not None else None
        moved = {"xyz": float(dx.max()), "scale": float((m._scaling - s0).abs().max()),
                 "opacity": float((m._opacity - o0).abs().max())}
    if a.colour_only and max(moved.values()) > 0:
        raise SystemExit(f"[rl_fit] --colour_only 1, but the geometry changed: {moved}")

    def mean_of(key, sel):
        vals = [s[key] for s in stats if sel(s) and s[key] is not None]
        return float(np.mean(vals)) if vals else None
    summary = {"mode": a.mode, "colour_only": bool(a.colour_only), "n_rows": int(N), "n_trainable": int(rows.sum()), "n_object": int(n_obj),
               "n_band": int(bnd.sum()), "unrelit_share_of_rows": float(1 - rows.mean()),
               "unrelit_share_of_seen_rows": (float(1 - rows[seen_any].mean()) if not A else None),
               "frames_supervised": len(sup), "frames_held_out": len(held),
               "frames_dropped": sum(not v["ok"] for v in views),   # every rejected frame, held-out ones included
               "frames_dropped_held_out": sum(v["held"] and not v["ok"] for v in views),
               "rows_at_trust_bound": {"xyz": at_x, "scale": at_s, "opacity": at_o},
               "geometry_max_change": moved,   # largest change of any row; all 0.0 with --colour_only 1
               "nan_row_resets": nan_rows, "loss_l1_last100": float(np.mean(losses[-100:])) if losses else 0.0,
               "fit_seconds": fit_seconds, "it_per_s": a.iters / max(fit_seconds, 1e-6),
               "total_seconds": time.time() - t_start,
               "frame_code": ({"gain_min": float(np.exp(cz[:, :3]).min()), "gain_max": float(np.exp(cz[:, :3]).max()),
                               "offset_min": float(cz[:, 3:].min()), "offset_max": float(cz[:, 3:].max())}
                              if cz is not None else None),
               "supervised": {k: mean_of(k, lambda s: s["used"]) for k in
                              ("l1_start", "l1_fit", "lpips_start", "lpips_fit", "tone_transfer",
                               "edge_corr_fit_vs_start", "edge_corr_target_vs_start", "edge_corr_fit_vs_target",
                               "depth_drift", "local_light_255", "local_light_share", "local_light_gen_255")},
               "held_out": {k: mean_of(k, lambda s: s["held_out"]) for k in
                            ("l1_start", "l1_fit", "lpips_start", "lpips_fit", "tone_transfer",
                             "edge_corr_fit_vs_start", "edge_corr_target_vs_start", "edge_corr_fit_vs_target",
                             "depth_drift", "local_light_255", "local_light_share", "local_light_gen_255")},
               # held-out frames whose generated frame passed the structure check: the fit's own quality. The block
               # above also counts the rejected ones: the end-to-end number.
               "held_out_accepted": {k: mean_of(k, lambda s: s["held_out"] and s["gate_ok"]) for k in
                                     ("lpips_fit", "tone_transfer", "local_light_share", "edge_corr_fit_vs_target")},
               "outside_change_255": mean_of("outside_change_255", lambda s: True) if A else None}
    C.json_dump({"summary": summary, "frames": stats, "args": vars(a)}, os.path.join(a.out, "fit.json"))
    C.log("summary", json.dumps({k: summary[k] for k in ("n_trainable", "unrelit_share_of_rows", "rows_at_trust_bound",
                                                           "it_per_s", "supervised", "held_out")}))
    C.log("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["A", "B"], required=True)
    ap.add_argument("--place", required=True)
    ap.add_argument("--base_ply", required=True)
    ap.add_argument("--cams", required=True, help='cameras.json with "orbit" (fitted path) and "views" (held out)')
    ap.add_argument("--aux", default="", help="mode A: dir with orbit/<name>_{objalpha.png,scene_depth.npy,obj_depth.npy}")
    ap.add_argument("--targets", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--null_targets", type=int, default=0, help="1: targets = the start renders (sanity: the noise floor of the fit)")
    ap.add_argument("--target_kind", choices=["raw", "light", "lum"], default="raw",
                    help="raw: the generated frame; light: start * blur(gen) / blur(start); lum: global colour "
                         "change + local brightness only")
    ap.add_argument("--light_blur", type=float, default=12.0)
    ap.add_argument("--weights", default="", help="mode B: dir of %%05d.npy loss-weight maps (rl_eval.py weights)")
    ap.add_argument("--frame_code", type=int, default=1)
    ap.add_argument("--holdout_every", type=int, default=8)
    ap.add_argument("--holdout_phase", type=int, default=4)
    ap.add_argument("--min_seen", type=int, default=3)
    ap.add_argument("--erode_valid", type=int, default=4)
    ap.add_argument("--gate_ecorr", type=float, default=0.2)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--record_every", type=int, default=150)
    ap.add_argument("--w_lpips", type=float, default=0.1)
    ap.add_argument("--lr_dc", type=float, default=0.01)
    ap.add_argument("--lr_rest", type=float, default=0.0005)
    ap.add_argument("--xyz_steps", type=float, default=300.0, help="position step per iteration = the row's limit / this")
    ap.add_argument("--lr_scale", type=float, default=0.0002)
    ap.add_argument("--lr_opa", type=float, default=0.001)
    ap.add_argument("--lr_code", type=float, default=0.001)
    ap.add_argument("--trust_xyz", type=float, default=0.004)
    ap.add_argument("--trust_scale", type=float, default=1.08)
    ap.add_argument("--trust_opa", type=float, default=0.25)
    ap.add_argument("--trust_own", type=float, default=0.25, help="mode B: position limit = this x the row's own size")
    # mode A edit region and gate (fit_harmonize's flags and defaults)
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--feather", type=float, default=2.0)
    ap.add_argument("--shadow_radius", type=float, default=2.0)
    ap.add_argument("--gate_db", type=float, default=22.0)
    ap.add_argument("--gate_blur", type=float, default=2.0)
    ap.add_argument("--colour_match", type=int, default=1)
    ap.add_argument("--colour_only", type=int, default=0,
                    help="1: train only the colour (DC + SH rest); position, scale and opacity stay untouched")
    args = ap.parse_args()
    if args.mode == "A":
        args.holdout_every = 0
        if not args.aux:
            ap.error("--mode A needs --aux")
    if not args.targets and not args.null_targets:
        ap.error("--targets or --null_targets 1")
    main(args)
