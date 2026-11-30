"""MoGe-2 step of VSE S2 (docs/vse/VSE_PLAN.md steps 0.6, 1.1, 6) and the differential-depth helpers.

CLI (artifixer env: it has the `moge` package; GPU):
    python gaussian_wrapping/vse_moge.py --request <run>/prep/moge_request.json [--ckpt <model.pt>]
Request (beags/vse_masks.moge_request, written by vse_s2.py): {"items": [{"image", "out" (.npy), "fov_x_deg"}],
"done": marker}. Every image goes through MoGeModel.infer(image, fov_x=fov_x_deg) (the true horizontal FoV, as
mono_prior_prepare.py) and its metric z-depth is saved as float32 (H, W), 0 where MoGe's mask is off. Items whose
.npy exists and is newer than its image are skipped (resumable; a rewritten image is redone). The marker JSON gets
the timing. Offline: HF_HUB_OFFLINE=1, the checkpoint is the local HF-cache file of Ruicheng/moge-2-vitl-normal
(mono_prior_prepare.CKPT).

Helpers (pure torch, imported by vse_s2.py in the GW env; units: D0 in COLMAP units, MoGe in metres):
  fit_affine        y ~ s x + b, least squares with two rounds of 3-MAD trimming.
  mono_sigma        sigma_MoGe (plan 0.6): per teacher render, MoGe aligned to D0 by fit_affine; relative residual
                    r = (s M + b - D0) / D0; sigma = 1.4826 MAD(r); the median over renders. near_max (S2b): only
                    pixels with D0 <= near_max (vse_s2.py: 2 x the pivot depth) count.
  band_sigma        S2c: the same residual per D0 band (edges in scene units, vse_s2.py: 0.75, 1, 1.25, 1.5, 2, 3 x the
                    pivot depth; alignment on the near pixels as mono_sigma) -> SigmaBands: sigma as a function of
                    D0, floored at sigma_floor (the key's MoGe(I_key) -> MoGe(R_orig) alignment leaves an error the
                    teacher renders never measure). Kitchen, first S2 run: 0.007 (D0 < 0.75 pivot) ... 0.022
                    (1.5-2 pivot), 0.05 beyond 2 pivot.
  depth_trend       S2c: per D0 band the median of the relative MoGe difference (edited vs original), interpolated
                    piecewise-linearly in D0 over the band medians: the smooth depth-dependent bend that one global
                    affine alignment leaves (kitchen key: +7% near, -3.5% at 1.25-2 pivot, +7% at 2-3 pivot, no
                    geometry in it). The median per band ignores an edited minority of the band.
  key_depth         plan 1.1: (s, b) from MoGe(R_orig) vs D0 on all valid pixels; MoGe(I_key) is first aligned to
                    MoGe(R_orig) by fit_affine (a, c) over all valid pixels (the trimming rejects the edited
                    minority): MoGe's metric scale drifts by a few % from image to image, and sigma_MoGe is measured
                    after an affine alignment, so the difference must be too; S2c: then the depth_trend is removed
                    (detrend_edges). dD = s (aligned MoGe(I_key) - MoGe(R_orig)); D_key = D0 + dD;
                    Cg = {-dD / D0 > k sigma(D0)} (surface came forward) on D0 <= near_max only (no sigma is measured
                    beyond it), 8-connected components of >= min_px pixels.
  arc_depth         plan step 6, per frame: MoGe(edited) aligned to MoGe(R_orig) (a, c by fit_affine) on the pixels
                    VACE kept that the key fit left unchanged (K & ~M & |D_anc - D0| <= k sigma D0; all valid pixels
                    when fewer than min_align_px), dM = aligned MoGe(edited) - MoGe(R_orig). One (s, b) per arc fitted
                    on the "fit pixels" = K & ~M & D_anc > 0 of the ACCEPTED frames (dK = D_anchored - D0 ~ s dM + b;
                    K pixels inside the generate mask M are VACE content, not the anchored render) when they carry a
                    geometry change (>= min_change_px pixels with |dK| > k sigma D0) and s lands within s_ratio of
                    the global MoGe scale s_o (MoGe(R_orig) vs D0, pooled over the arc); otherwise s = s_o and b =
                    median(dK - s dM) on the fit pixels. D_hat = D0 + s dM + b, with |s dM + b| < k sigma(D0) D0 set
                    to D0 (appearance-only change), and D0 beyond near_max. Gate: the arc's depth is dropped when the
                    median of the fit-pixel residual |D0 + s dM + b - D_anc| / D_anc in units of sigma(D0) exceeds k
                    (= the old "median residual <= k sigma" for a constant sigma). S2c: sigma may be a SigmaBands, and
                    each frame's depth_trend (on its aligning pixels) is removed after its alignment.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = ("/leonardo_work/IscrC_EditGS/gabri/hf_cache/hub/models--Ruicheng--moge-2-vitl-normal/snapshots/"
        "b135031bae30b5ac2ae141a0e68717795ce38340/model.pt")      # = mono_prior_prepare.CKPT


# ====================================================================== pure helpers
def _mad(x):
    return float((x - x.median()).abs().median()) if x.numel() else 0.0


def fit_affine(x, y, w=None, trim=3.0, rounds=2):
    """(s, b) minimising sum w (s x + b - y)^2, refit twice without residuals beyond trim x 1.4826 MAD.
    x, y: 1-D tensors. Fewer than 3 points or a constant x: s = 1, b = median(y - x)."""
    x, y = x.double().flatten(), y.double().flatten()
    w = torch.ones_like(x) if w is None else w.double().flatten()
    keep = torch.isfinite(x) & torch.isfinite(y) & (w > 0)
    s, b = 1.0, float((y - x)[keep].median()) if keep.any() else 0.0
    for _ in range(rounds + 1):
        if int(keep.sum()) < 3:
            break
        xx, yy, ww = x[keep], y[keep], w[keep]
        sw = ww.sum()
        mx, my = (ww * xx).sum() / sw, (ww * yy).sum() / sw
        vx = (ww * (xx - mx) ** 2).sum() / sw
        if float(vx) < 1e-18:
            s, b = 1.0, float((yy - xx).median())
            break
        s = float((ww * (xx - mx) * (yy - my)).sum() / sw / vx)
        b = float(my - s * mx)
        r = s * x + b - y
        sig = 1.4826 * _mad(r[keep])
        if sig <= 0:
            break
        new = keep & ((r - r[keep].median()).abs() <= trim * sig)
        if bool((new == keep).all()):
            break
        keep = new
    return s, b


def mono_sigma(pairs, min_px=1000, near_max=None):
    """pairs: [(M (H, W) MoGe depth, D0 (H, W) teacher depth)]. near_max: only pixels with D0 <= near_max enter the
    alignment and the residual (S2b: far background / windows dominated some renders' sigma); renders with fewer
    than min_px such pixels are skipped. Returns (sigma, per-render list of dicts)."""
    per = []
    for M, D0 in pairs:
        M, D0 = M.float(), D0.float()
        v = (M > 0) & (D0 > 0) & torch.isfinite(M)
        if near_max is not None:
            v &= D0 <= near_max
        if int(v.sum()) < min_px:
            continue
        s, b = fit_affine(M[v], D0[v])
        r = (s * M[v] + b - D0[v]) / D0[v]
        per.append({"s": s, "b": b, "px": int(v.sum()), "sigma": 1.4826 * _mad(r),
                    "median_abs_rel": float(r.abs().median())})
    if not per:
        raise ValueError("mono_sigma: no render with enough valid pixels")
    return float(np.median([p["sigma"] for p in per])), per


class SigmaBands:
    """sigma_MoGe as a function of the teacher depth D0: one value per band (edges: increasing interior edges in
    scene units), each at least `floor`; `scalar` is the reference value (the near-pixel sigma) for logs, seeds and
    grids. float(obj) = scalar."""

    def __init__(self, edges, sigmas, floor=0.0, scalar=None):
        self.edges = [float(e) for e in edges]
        if len(sigmas) != len(self.edges) + 1:
            raise ValueError(f"{len(self.edges)} edges need {len(self.edges) + 1} band sigmas, got {len(sigmas)}")
        filled = list(sigmas)
        for i in range(len(filled)):                  # unmeasured bands: the nearest measured band (nearer first)
            if filled[i] is None:
                cand = [j for j in range(len(filled)) if sigmas[j] is not None]
                if not cand:
                    raise ValueError("SigmaBands: no band measured")
                filled[i] = sigmas[min(cand, key=lambda j: (abs(j - i), j))]
        self.measured = [s is not None for s in sigmas]
        self.floor = float(floor)
        self.sigmas = [max(float(s), self.floor) for s in filled]
        self.scalar = float(scalar) if scalar is not None else float(np.median(self.sigmas))

    def __float__(self):
        return self.scalar

    def __call__(self, D0):
        D0 = D0.float()
        idx = torch.bucketize(D0, torch.tensor(self.edges, dtype=D0.dtype, device=D0.device), right=False)
        return torch.tensor(self.sigmas, dtype=D0.dtype, device=D0.device)[idx]

    def to_dict(self):
        return {"edges": self.edges, "sigmas": self.sigmas, "measured": self.measured, "floor": self.floor,
                "scalar": self.scalar}

    @classmethod
    def from_dict(cls, d):
        return cls(d["edges"], d["sigmas"], 0.0, d.get("scalar"))


def sigma_px(sigma, D0):
    """Per-pixel sigma (H, W) for a float / SigmaBands / SigmaBands dict."""
    if isinstance(sigma, dict):
        sigma = SigmaBands.from_dict(sigma)
    if isinstance(sigma, SigmaBands):
        return sigma(D0)
    return torch.full_like(D0.float(), float(sigma))


def band_sigma(pairs, edges, near_max=None, min_px=1000, floor=0.0, scalar=None):
    """sigma_MoGe per D0 band (module docstring): per render MoGe is aligned to D0 by fit_affine on the pixels with
    D0 <= near_max (all when None), then 1.4826 MAD of the relative residual on each band's pixels (bands with
    >= min_px pixels in that render); the median over renders per band. Returns (SigmaBands, per-band info)."""
    nb = len(edges) + 1
    vals = [[] for _ in range(nb)]
    for M, D0 in pairs:
        M, D0 = M.float(), D0.float()
        v = (M > 0) & (D0 > 0) & torch.isfinite(M)
        va = v & (D0 <= near_max) if near_max is not None else v
        if int(va.sum()) < min_px:
            continue
        s, b = fit_affine(M[va], D0[va])
        r = (s * M + b - D0) / D0.clamp_min(1e-6)
        idx = torch.bucketize(D0, torch.tensor([float(e) for e in edges], dtype=D0.dtype, device=D0.device),
                              right=False)
        for i in range(nb):
            m = v & (idx == i)
            if int(m.sum()) >= min_px:
                vals[i].append(1.4826 * _mad(r[m]))
    sig = [float(np.median(v)) if v else None for v in vals]
    info = [{"lo": 0.0 if i == 0 else float(edges[i - 1]), "hi": None if i == nb - 1 else float(edges[i]),
             "renders": len(vals[i]), "sigma": sig[i]} for i in range(nb)]
    return SigmaBands(edges, sig, floor, scalar), info


def depth_trend(rel, D0, mask, edges, min_px=2000):
    """Smooth depth-dependent bias of a relative depth difference (module docstring): per D0 band (interior edges in
    scene units) with >= min_px mask pixels, (median D0, median rel); np.interp over those points (constant beyond
    the outer ones). Returns (trend (H, W), points [[D0, rel, px], ...]); zeros without any band."""
    m = mask.bool() & torch.isfinite(rel) & (D0 > 0)
    idx = torch.bucketize(D0.float(), torch.tensor([float(e) for e in edges], dtype=torch.float32, device=D0.device),
                          right=False)
    pts = []
    for i in range(len(edges) + 1):
        mb = m & (idx == i)
        n = int(mb.sum())
        if n >= min_px:
            pts.append([float(D0[mb].median()), float(rel[mb].median()), n])
    if not pts:
        return torch.zeros_like(D0, dtype=torch.float32), []
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    tr = np.interp(D0.detach().float().cpu().numpy(), xs, ys).astype(np.float32)
    return torch.from_numpy(tr).to(D0.device), pts


def key_depth(M_key, M_orig, D0, sigma, k=3.0, min_px=400, align=True, near_max=None, detrend_edges=None,
              detrend_min_px=2000):
    """plan 1.1 (module docstring). align=False skips the MoGe(I_key) -> MoGe(R_orig) alignment. sigma: float or
    SigmaBands (per-pixel threshold k sigma(D0)); near_max: Cg only where D0 <= near_max; detrend_edges: remove the
    depth_trend of the aligned difference (S2c). Returns (D_key (H, W), Cg (H, W) bool, info)."""
    from beags.vse_masks import remove_small
    if isinstance(sigma, dict):
        sigma = SigmaBands.from_dict(sigma)
    M_key, M_orig, D0 = M_key.float(), M_orig.float(), D0.float()
    valid = (D0 > 0) & (M_orig > 0) & (M_key > 0)
    s, b = fit_affine(M_orig[valid], D0[valid])
    a_al, c_al = fit_affine(M_key[valid], M_orig[valid]) if (align and bool(valid.any())) else (1.0, 0.0)
    M_al = a_al * M_key + c_al
    pts = None
    if detrend_edges is not None and bool(valid.any()):
        rel_m = torch.where(valid, (M_al - M_orig) / M_orig.clamp_min(1e-6), torch.zeros_like(D0))
        tr, pts = depth_trend(rel_m, D0, valid, detrend_edges, detrend_min_px)
        M_al = M_al - tr * M_orig
    dD = torch.where(valid, s * (M_al - M_orig), torch.zeros_like(D0))
    D_key = torch.where(valid, (D0 + dD).clamp_min(1e-3), torch.zeros_like(D0))
    sig = sigma_px(sigma, D0)
    raw = valid & (-dD / D0.clamp_min(1e-6) > k * sig)
    if near_max is not None:
        raw &= D0 <= near_max
    Cg = remove_small(raw, min_px)
    rel = (dD / D0.clamp_min(1e-6))[valid]
    info = {"s": s, "b": b, "align_a": a_al, "align_c": c_al, "valid_px": int(valid.sum()), "sigma": float(sigma),
            "sigma_bands": sigma.to_dict() if isinstance(sigma, SigmaBands) else None, "near_max": near_max,
            "detrend_points_D0_rel_px": pts, "k": k,
            "min_px": min_px, "cg_raw_px": int(raw.sum()), "cg_px": int(Cg.sum()), "cg_share": float(Cg.float().mean()),
            "cg_D0_max": float(D0[Cg].max()) if bool(Cg.any()) else None,
            "dD_rel_p05": float(torch.quantile(rel, 0.05)) if rel.numel() else None,
            "dD_rel_median": float(rel.median()) if rel.numel() else None,
            "cg_median_dD_units": float(dD[Cg].median()) if bool(Cg.any()) else None}
    return D_key, Cg, info


def arc_depth(frames, sigma, k=3.0, min_change_px=400, s_ratio=(0.25, 4.0), align=True, min_align_px=1000,
              near_max=None, detrend_edges=None, detrend_min_px=2000):
    """plan step 6 (module docstring). frames: list of dicts with (H, W) tensors M_e, M_o, D0, D_anc, bool K, and
    optionally bool M (VACE generate mask; default none) and "accepted" (default True). Sets f["M_e_al"] (the aligned
    MoGe(edited)) on every frame. sigma: float or SigmaBands; near_max: no depth change and no gate pixel beyond it;
    detrend_edges: remove each frame's depth_trend after its alignment. Returns (list of D_hat (H, W) or None when
    the gate drops the arc, info)."""
    if isinstance(sigma, dict):
        sigma = SigmaBands.from_dict(sigma)
    xo, yo, dm, dk, chg, per = [], [], [], [], [], []
    for f in frames:
        v = (f["D0"] > 0) & (f["M_o"] > 0) & (f["M_e"] > 0)
        M = f.get("M")
        Kf = f["K"].bool() & (~M.bool() if M is not None else torch.ones_like(v))
        f["_sig"] = sigma_px(sigma, f["D0"])
        same = (f["D_anc"] > 0) & ((f["D_anc"] - f["D0"]).abs() <= k * f["_sig"] * f["D0"])
        al = v & Kf & same
        mode = "K kept unchanged"
        if int(al.sum()) < min_align_px:
            al, mode = v, "all valid"
        a_al, c_al = fit_affine(f["M_e"][al], f["M_o"][al]) if (align and bool(al.any())) else (1.0, 0.0)
        f["M_e_al"] = torch.where(f["M_e"] > 0, a_al * f["M_e"].float() + c_al, torch.zeros_like(f["M_e"]).float())
        pts = None
        if detrend_edges is not None:
            rel_m = torch.where(v, (f["M_e_al"] - f["M_o"]) / f["M_o"].clamp_min(1e-6), torch.zeros_like(f["D0"]))
            tr, pts = depth_trend(rel_m, f["D0"], al & v, detrend_edges, detrend_min_px)
            f["M_e_al"] = torch.where(v, f["M_e_al"] - tr * f["M_o"], f["M_e_al"])
        per.append({"align_a": a_al, "align_c": c_al, "align_px": int(al.sum()),
                    "align_mode": mode if align else "off", "accepted": bool(f.get("accepted", True)),
                    "detrend_points": pts})
        xo.append(f["M_o"][v].float())
        yo.append(f["D0"][v].float())
        kv = v & Kf & (f["D_anc"] > 0)
        if near_max is not None:
            kv = kv & (f["D0"] <= near_max)
        if not f.get("accepted", True):
            kv = torch.zeros_like(kv)
        per[-1]["fit_px"] = int(kv.sum())
        dm.append((f["M_e_al"] - f["M_o"])[kv].float())
        d = (f["D_anc"] - f["D0"])[kv].float()
        dk.append(d)
        chg.append((d.abs() > k * f["_sig"][kv] * f["D0"][kv].float()))
        f["_kv"] = kv
    s_o, b_o = fit_affine(torch.cat(xo), torch.cat(yo)) if xo else (1.0, 0.0)
    dm, dk, chg = torch.cat(dm), torch.cat(dk), torch.cat(chg)
    n_k, n_chg = int(dm.numel()), int(chg.sum())
    mode = "global_scale"
    s, b = s_o, float((dk - s_o * dm).median()) if n_k else 0.0
    if n_chg >= min_change_px and float(dm.double().var()) < 1e-18:
        mode = "global_scale (no MoGe change on the fit pixels)"     # fit_affine would return its s = 1 fallback
    elif n_chg >= min_change_px:
        s_k, b_k = fit_affine(dm, dk)
        if s_ratio[0] * s_o <= s_k <= s_ratio[1] * s_o:
            s, b, mode = s_k, b_k, "fit_on_K"
        else:
            mode = "global_scale (K fit s out of range)"
    out, res, res_sig, sig_fit = [], [], [], []
    for f in frames:
        v = (f["D0"] > 0) & (f["M_o"] > 0) & (f["M_e"] > 0)
        dD = torch.where(v, s * (f["M_e_al"] - f["M_o"]).float() + b, torch.zeros_like(f["D0"]).float())
        kv = f.pop("_kv")
        sig = f.pop("_sig")
        if bool(kv.any()):
            r = ((f["D0"] + dD - f["D_anc"]).abs() / f["D_anc"].clamp_min(1e-6))[kv]
            res.append(r)
            res_sig.append(r / sig[kv].clamp_min(1e-9))
            sig_fit.append(sig[kv])
        small = dD.abs() < k * sig * f["D0"].float()
        if near_max is not None:
            small |= f["D0"] > near_max
        dD = torch.where(small, torch.zeros_like(dD), dD)
        out.append(torch.where(v, (f["D0"].float() + dD).clamp_min(1e-3), torch.zeros_like(dD)))
    med_res = float(torch.cat(res).median()) if res else None
    med_sig = float(torch.cat(res_sig).median()) if res_sig else None
    gate = med_sig is not None and med_sig <= k
    bar = k * float(torch.cat(sig_fit).median()) if sig_fit else k * float(sigma)
    info = {"s_global": s_o, "b_global": b_o, "s": s, "b": b, "mode": mode, "k_px": n_k, "k_change_px": n_chg,
            "median_k_residual_rel": med_res, "median_k_residual_sigmas": med_sig, "gate_bar_sigmas": k,
            "gate_bar_rel": bar, "gate_pass": bool(gate), "sigma": float(sigma), "near_max": near_max,
            "per_frame": per}
    return (out if gate else [None] * len(frames)), info


def stale(image, out):
    """True when out is missing or older than image (a rerun upstream step rewrote the image)."""
    if not os.path.exists(out):
        return True
    return os.path.exists(image) and os.path.getmtime(image) > os.path.getmtime(out)


# ====================================================================== CLI
def main():
    from beags.vse_masks import read_request
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    req = read_request(a.request, "moge")
    todo = [it for it in req["items"] if stale(it["image"], it["out"])]
    t0 = time.time()
    info = {"items": len(req["items"]), "todo": len(todo)}
    if todo:
        from PIL import Image
        from moge.model.v2 import MoGeModel
        model = MoGeModel.from_pretrained(a.ckpt).cuda().eval()
        info["load_s"] = time.time() - t0
        t1 = time.time()
        for it in todo:
            im = np.asarray(Image.open(it["image"]).convert("RGB"))
            x = torch.from_numpy(im).permute(2, 0, 1).float().div(255).cuda()
            with torch.no_grad():
                o = model.infer(x, fov_x=it["fov_x_deg"])
            depth = o["depth"].float().cpu().numpy()
            mask = o["mask"].bool().cpu().numpy() & np.isfinite(depth)
            os.makedirs(os.path.dirname(it["out"]), exist_ok=True)
            np.save(it["out"], np.where(mask, depth, 0).astype(np.float32))
        info["infer_s"] = time.time() - t1
        info["s_per_image"] = info["infer_s"] / len(todo)
        info["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    info["seconds"] = time.time() - t0
    with open(req["done"], "w") as f:
        json.dump(info, f, indent=1)
    print(f"[vse_moge] {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, _HERE)
    main()
