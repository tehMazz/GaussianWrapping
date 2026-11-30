"""Composite-variant metrics (night analyst reply 19, item 7; GLOSSARY.md section 9). Pure CPU: every function takes
tensors (and for the grids a `save_grid` callable, vse_s1.save_grid's signature), nothing here touches a model, a
renderer or vse_s3. Used by vse_s3.step_k1_compose to score the C1..C6 composite variants of one K1 edit:

  g_share        share of G (generated) pixels of a class map - the key composite's; the K1-arc masks' share is
                 pooled by the caller (vse_s3.arc_g_share).
  raggedness     how ragged the K region is, on the 8x8 CELL grid (the VACE mask granularity): number of 8-connected
                 K-cell components, compactness P^2 / (4 pi A) (1 = a disc, larger = raggeder; P = exposed 4-edges of
                 the K cells, image border counts as exposed), and the share of K cells with a 4-neighbour non-K cell
                 in the image ("K adjacent to G").
  seam_score     gradient energy on the KEEP/GENERATED boundary (night analyst reply 23, item 1): a +/- 4 px band
                 around the edge of the GENERATE mask (Qwen pixels vs warp/render pixels) of the composite over the
                 same band of a reference image (the K1 photo): ~1 = the seam is no busier than real texture,
                 >> 1 = a visible seam.
  seam_kb_edge   the pre-reply-23 score, kept as a secondary field: the same ratio on a +/- 2 px band around the
                 K-mask edge. It never touched a Qwen pixel (the B ring sits between K and G), so a step on the
                 generated side of the paste was invisible to it.
  temporal_iou   mean IoU of the K mask between consecutive arc frames (reply 23 item 2: per-variant arc masks).
  k0_consistency the Lab colour-consistency of the variant against K0's edited key: per class (snow = L* > 80 and
                 C* < 15; yellow = hue 70-100 deg and C* > 30) the distance |d mean| (L2 in Lab) + the Frobenius norm
                 of the covariance difference normalised by the reference covariance's norm. Small = the variant's
                 snow / yellow looks like the first key's.
  shell_leakage  render-K pixels (K pixels filled with RENDER colour by a directional --k_source, never warp
                 evidence) that land on shell labels (pixels the e map says unedited rows carry: e < ev_lo - the
                 original object's shell behind the edit). Those pixels freeze pre-edit content as "final".
  ledger         the per-frame demoted / filled ledger rides through unchanged (vse_s3.directional_k writes it).

Grids (the titled grids the user rule asks for):
  composite_grid  "K1 photo | Qwen raw | C1..C5 | mask row per arm": one column per variant, composites on the first
                  row, K/G/B class maps on the second.
  e2_mask_grid    the E2 mask comparison (reply 23 item 5): warp-K | PURE directional K (s >= ev_hi AND e >= 0.8) |
                  signed difference | s map | e map | lobe coverage, one row per view (K1 + the --e2_cams views).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from beags import vse_masks as vm

CELL = 8                     # the cell grid of the morphology / raggedness metrics (the 8x8 VACE mask granularity)
SNOW_L, SNOW_C = 80.0, 15.0              # snow: L* > 80 and C* < 15
YELLOW_HUE, YELLOW_C = (70.0, 100.0), 30.0   # yellow: hue 70-100 deg and C* > 30
MIN_CLASS_PX = 16            # fewer class pixels than this: no stable mean / covariance, the entry reports None


# ====================================================================== colour (sRGB -> CIE L*a*b*, D65)
def rgb_to_lab(rgb):
    """(3, H, W) sRGB in [0, 1] -> (3, H, W) CIE L*a*b* (D65, 2 deg observer)."""
    x = rgb.float().clamp(0, 1)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(1e-8) ** 2.4)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], dtype=torch.float32, device=x.device)
    xyz = torch.einsum("ij,jhw->ihw", M, lin)
    wn = torch.tensor([0.95047, 1.0, 1.08883], device=x.device)[:, None, None]
    t = xyz / wn
    d = 6.0 / 29.0
    f = torch.where(t > d ** 3, t.clamp_min(1e-8) ** (1.0 / 3.0), t / (3 * d * d) + 4.0 / 29.0)
    return torch.stack([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])])


def lab_to_rgb(lab):
    """(3, H, W) CIE L*a*b* (D65) -> (3, H, W) sRGB in [0, 1]: the exact inverse of rgb_to_lab."""
    fy = (lab[0] + 16.0) / 116.0
    f = torch.stack([fy + lab[1] / 500.0, fy, fy - lab[2] / 200.0])
    d = 6.0 / 29.0
    t = torch.where(f > d, f ** 3, 3 * d * d * (f - 4.0 / 29.0))
    wn = torch.tensor([0.95047, 1.0, 1.08883], device=lab.device)[:, None, None]
    xyz = t * wn
    Mi = torch.tensor([[3.2404542, -1.5371385, -0.4985314],
                       [-0.9692660, 1.8760108, 0.0415560],
                       [0.0556434, -0.2040259, 1.0572252]], dtype=torch.float32, device=lab.device)
    lin = torch.einsum("ij,jhw->ihw", Mi, xyz).clamp(0, 1)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp_min(1e-8) ** (1 / 2.4) - 0.055).clamp(0, 1)


def _cov_sqrt(cov, inv=False, eps=1e-4):
    """Symmetric square root (or inverse square root) of a 3x3 covariance, eigenvalues floored at eps."""
    w, V = torch.linalg.eigh(cov.double())
    w = w.clamp_min(eps)
    s = w.rsqrt() if inv else w.sqrt()
    return (V @ torch.diag(s) @ V.T).float()


def class_lab_transfer(comp, photo, ref_key, region, min_px=200):
    """Reply 24 (`--k1_class_transfer lab`, the -t composite variants): class-wise Lab colour transfer that fixes
    generator style drift on the edited object without touching the snow. Bulldozer region = yellow-class pixels of
    the UNEDITED K1 photo (so the region is found even where the generator paled it) minus snow-class pixels of the
    composite, inside `region` (the generated pixels + the band - hard-kept K is never touched). Those pixels' Lab
    mean and covariance are matched to the ref (K0's edited key) yellow non-snow pixels: x' = A (x - mu_s) + mu_r,
    A = cov_r^(1/2) cov_s^(-1/2) (symmetric roots). Too few source or reference pixels (< min_px): the transfer is
    SKIPPED and the info says so - never a silent partial transfer. -> (comp', info)."""
    lab_c, lab_p, lab_r = rgb_to_lab(comp), rgb_to_lab(photo.to(comp.device)), rgb_to_lab(ref_key.to(comp.device))
    src = yellow_mask(lab_p) & ~snow_mask(lab_c) & region.bool().to(comp.device)
    ref = yellow_mask(lab_r) & ~snow_mask(lab_r)
    info = {"src_px": int(src.sum()), "ref_px": int(ref.sum()), "min_px": int(min_px), "applied": False}
    if info["src_px"] < min_px or info["ref_px"] < min_px:
        info["skipped"] = f"src {info['src_px']} / ref {info['ref_px']} px < {min_px}: no stable statistics"
        return comp, info
    (mu_s, cov_s), (mu_r, cov_r) = lab_stats(lab_c, src), lab_stats(lab_r, ref)
    # the MKL / Gaussian optimal-transport map (Pitie & Kokaram 2007): of all linear maps matching mean +
    # covariance, the one with minimal pixel displacement (less hue-rotation risk than a plain root ratio)
    s_h, s_hi = _cov_sqrt(cov_s), _cov_sqrt(cov_s, inv=True)
    A = s_hi @ _cov_sqrt(s_h @ cov_r @ s_h) @ s_hi
    x = lab_c[:, src]
    lab_c[:, src] = (A @ (x - mu_s[:, None]) + mu_r[:, None])
    out = torch.where(src[None], lab_to_rgb(lab_c), comp.float())
    d_mu = float((mu_s - mu_r).norm())
    info.update(applied=True, d_mean_before=d_mu,
                d_mean_after=float((lab_stats(rgb_to_lab(out), src)[0] - mu_r).norm()))
    return out, info


def preview_identity_check(comp_preview, comp_run, hard_k, max_one_share=0.05):
    """Reply 32: the standing regression tolerance between the k1_compose preview and the pipeline's k1_edit
    composite (both as saved, i.e. quantized uint8-scale tensors in [0,1]). PASS iff (a) hard-K pixels are EXACT
    (max |d| = 0 - the keep rule), (b) every other pixel differs by at most 1 level of 255 (the float-preview vs
    PNG-quantized-keep rounding), and (c) the count of |d| = 1 pixels stays under max_one_share of the frame - a
    future recipe change then fails loudly instead of hiding inside 'rounding'. -> info dict with 'pass'."""
    d = ((comp_preview.float() - comp_run.float()).abs().amax(0) * 255.0).round()
    hard_k = hard_k.bool().to(d.device)
    n = d.numel()
    info = {"hard_k_max": int(d[hard_k].max()) if int(hard_k.sum()) else 0,
            "max_level": int(d.max()), "one_level_px": int((d == 1).sum()),
            "over_one_px": int((d > 1).sum()), "frame_px": int(n),
            "one_level_share": float((d == 1).sum()) / n, "max_one_share": float(max_one_share)}
    info["pass"] = info["hard_k_max"] == 0 and info["over_one_px"] == 0 and \
        info["one_level_share"] <= max_one_share
    return info


def chroma_hue(lab):
    """(C* (H, W), hue in degrees [0, 360) (H, W)) of a Lab image."""
    C = torch.hypot(lab[1], lab[2])
    h = torch.rad2deg(torch.atan2(lab[2], lab[1])) % 360.0
    return C, h


def snow_mask(lab):
    """Snow pixels: L* > 80 and C* < 15."""
    C, _ = chroma_hue(lab)
    return (lab[0] > SNOW_L) & (C < SNOW_C)


def yellow_mask(lab):
    """Yellow pixels: hue 70-100 deg and C* > 30."""
    C, h = chroma_hue(lab)
    return (h >= YELLOW_HUE[0]) & (h <= YELLOW_HUE[1]) & (C > YELLOW_C)


def lab_stats(lab, mask):
    """(mean (3,), covariance (3, 3)) of the Lab values over mask pixels; None with fewer than MIN_CLASS_PX."""
    mask = mask.bool()
    if int(mask.sum()) < MIN_CLASS_PX:
        return None
    x = lab[:, mask].float()                 # (3, n)
    mu = x.mean(1)
    xc = x - mu[:, None]
    cov = xc @ xc.T / max(x.shape[1] - 1, 1)
    return mu, cov


def k0_consistency(rgb_var, rgb_key):
    """The K0-consistency Lab metric: per class (snow, yellow, each image on its OWN class mask) the distance
    |d mean| + ||cov_var - cov_key||_F / max(||cov_key||_F, eps) vs K0's edited key. -> {"snow": {...}, "yellow":
    {...}, "distance": sum of the available class distances or None}."""
    lab_v, lab_k = rgb_to_lab(rgb_var), rgb_to_lab(rgb_key.to(rgb_var.device))
    out, dists = {}, []
    for cname, fmask in (("snow", snow_mask), ("yellow", yellow_mask)):
        mv, mk = fmask(lab_v), fmask(lab_k)
        sv, sk = lab_stats(lab_v, mv), lab_stats(lab_k, mk)
        entry = {"px_var": int(mv.sum()), "px_key": int(mk.sum())}
        if sv is None or sk is None:
            entry.update(d_mean=None, d_cov_fro_norm=None, distance=None)
        else:
            dm = float((sv[0] - sk[0]).norm())
            dc = float((sv[1] - sk[1]).norm()) / max(float(sk[1].norm()), 1e-6)
            entry.update(d_mean=dm, d_cov_fro_norm=dc, distance=dm + dc)
            dists.append(dm + dc)
        out[cname] = entry
    out["distance"] = float(sum(dists)) if dists else None
    return out


# ====================================================================== cell grid (8x8) helpers
def _cell_pool(x, cell=CELL, reduce="mean"):
    """(H, W) float -> (ceil(H/cell), ceil(W/cell)): the mean (over the REAL pixels of each cell, edge cells not
    diluted by padding) or max per cell."""
    H, W = x.shape
    Hp, Wp = math.ceil(H / cell) * cell, math.ceil(W / cell) * cell
    xp = F.pad(x.float()[None, None], (0, Wp - W, 0, Hp - H))
    if reduce == "max":
        return F.max_pool2d(xp, cell)[0, 0]
    ones = F.pad(torch.ones_like(x.float())[None, None], (0, Wp - W, 0, Hp - H))
    s = F.avg_pool2d(xp, cell, divisor_override=1)[0, 0]
    n = F.avg_pool2d(ones, cell, divisor_override=1)[0, 0]
    return s / n.clamp_min(1.0)


def cell_occupancy(mask, cell=CELL):
    """(H, W) bool -> per-cell share of True pixels (edge cells over their real pixel count)."""
    return _cell_pool(mask.bool().float(), cell)


def cell_mean(x, cell=CELL):
    """(H, W) float -> per-cell mean (edge cells over their real pixel count)."""
    return _cell_pool(x.float(), cell)


def expand_cells(cm, H, W, cell=CELL):
    """(Hc, Wc) bool cell mask -> (H, W) bool pixel mask (each cell's pixels)."""
    return cm.bool().repeat_interleave(cell, 0).repeat_interleave(cell, 1)[:H, :W]


# ====================================================================== raggedness and shares
def raggedness(K, cell=CELL):
    """Raggedness of a K mask on the cell grid (module docstring): {"k_cells", "components", "perimeter_cells",
    "compactness", "k_adjacent_to_g_share"}. compactness = P^2 / (4 pi A), None when no K cell."""
    ck = cell_occupancy(K, cell) >= 0.5
    A = int(ck.sum())
    if A == 0:
        return {"k_cells": 0, "components": 0, "perimeter_cells": 0, "compactness": None,
                "k_adjacent_to_g_share": None}
    _, sizes = vm.components(ck)
    ncomp = int((sizes > 0).sum())
    pad = F.pad(ck.float()[None, None], (1, 1, 1, 1))[0, 0] > 0.5
    core = pad[1:-1, 1:-1]
    P, adj = 0, torch.zeros_like(core)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = pad[1 + dy:pad.shape[0] - 1 + dy, 1 + dx:pad.shape[1] - 1 + dx]
        P += int((core & ~nb).sum())                                    # exposed edge (border counts as exposed)
    # K cells with an in-image non-K 4-neighbour ("adjacent to G"); the image border is not a G neighbour
    Hc, Wc = ck.shape
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y0, y1 = max(dy, 0), Hc + min(dy, 0)
        x0, x1 = max(dx, 0), Wc + min(dx, 0)
        adj[y0:y1, x0:x1] |= ck[y0:y1, x0:x1] & ~ck[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return {"k_cells": A, "components": ncomp, "perimeter_cells": P,
            "compactness": float(P * P / (4 * math.pi * A)),
            "k_adjacent_to_g_share": float(adj.sum()) / A}


def g_share(cls):
    """Share of G pixels of a class map."""
    return float((cls == vm.G_CLS).float().mean())


def _grad_mag(img):
    """(H, W) |dx| + |dy| of the grey image (zero-padded finite differences)."""
    x = img.float()
    if x.dim() == 3:
        x = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    gx = F.pad(x[:, 1:] - x[:, :-1], (0, 1, 0, 0))
    gy = F.pad(x[1:, :] - x[:-1, :], (0, 0, 0, 1))
    return gx.abs() + gy.abs()


def _band_ratio(comp, ref, band):
    """Gradient energy of the composite over the reference's on `band`; None on an empty band."""
    if not bool(band.any()):
        return None
    return float(_grad_mag(comp)[band].mean()) / max(float(_grad_mag(ref.to(comp.device))[band].mean()), 1e-6)


def seam_score(comp, ref, gen, band_px=4):
    """Reply 23 item 1: gradient energy on the KEEP/GENERATED boundary - a +/- band_px band around the edge of the
    GENERATE mask `gen` (the pixels that carry Qwen content), dilate(gen, band) & ~erode(gen, band), of the
    composite over the reference image's on the same band; None on an empty band (gen all or nothing). Unlike
    seam_kb_edge this band straddles the Qwen pixels, so a generated-side step scores."""
    gen = gen.bool()
    return _band_ratio(comp, ref, vm.dilate(gen, band_px) & ~vm.erode(gen, band_px))


def seam_kb_edge(comp, ref, K, band_px=2):
    """The pre-reply-23 seam score, kept as a secondary field: the same ratio on the K-mask edge band
    (dilate(K, band) & ~erode(K, band)). It never touches a Qwen pixel - the B ring sits between K and G - so it
    misses steps on the generated side; seam_score is the primary metric."""
    K = K.bool()
    return _band_ratio(comp, ref, vm.dilate(K, band_px) & ~vm.erode(K, band_px))


def temporal_iou(ks):
    """Mean IoU of the K mask between consecutive frames (reply 23 item 2). ks: ordered iterable of (H, W) bool
    masks. Pairs whose union is empty are skipped. -> {"mean" (None without a scorable pair), "pairs",
    "skipped_empty"}."""
    vals, skipped, prev = [], 0, None
    for k in ks:
        k = k.bool()
        if prev is not None:
            u = int((k | prev).sum())
            if u == 0:
                skipped += 1
            else:
                vals.append(float((k & prev).sum()) / u)
        prev = k
    return {"mean": float(np.mean(vals)) if vals else None, "pairs": len(vals), "skipped_empty": skipped}


def shell_leakage(fill, shell):
    """Render-K pixels (`fill`) that land on shell labels (`shell`; None = no e map available). -> {"render_k_px",
    "on_shell_px", "share"} (share None without fill pixels or without a shell map)."""
    fill = fill.bool()
    n = int(fill.sum())
    if shell is None:
        return {"render_k_px": n, "on_shell_px": None, "share": None}
    on = int((fill & shell.bool().to(fill.device)).sum())
    return {"render_k_px": n, "on_shell_px": on, "share": on / n if n else None}


# ====================================================================== grids
def _pil(t):
    x = (t.detach().float().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    return Image.fromarray(np.transpose(x, (1, 2, 0)))


def _mask_pil(m):
    return Image.fromarray((m.detach().cpu().bool().numpy() * 255).astype(np.uint8)).convert("RGB")


def _map_pil(x, lo=0.0, hi=1.0):
    y = ((x.detach().float().cpu() - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
    return Image.fromarray((y.numpy() * 255).astype(np.uint8)).convert("RGB")


def composite_grid(path, save_grid, photo, qwen_raw, variants, width, header="", zooms=None, ref_key=None):
    """The titled composite grid: columns = K1 photo | Qwen raw | [K0 edited key (reference)] | one per variant;
    row 1 the composites, row 2 the K/G/B class maps ("mask row per arm"); then one zoomed crop row per `zooms`
    entry (reply 23 item 8: (label, (x0, y0, x1, y1) pixel box), the box pre-matched to the frame aspect so the
    grid tiles stay undistorted). ref_key (reply 24 / user 2026-11-28: judge visually): K0's EDITED key, shown
    full (it is another view - a K1-frame crop box means nothing on it) in every image row so the edit-style match
    (bulldozer colour, snow look) is judged by eye against edit 1. variants: ordered {name: {"comp" (3, H, W),
    "cls" (H, W) int8}}."""
    names = list(variants)
    p0 = _pil(photo)
    q0 = _pil(qwen_raw)
    blank = Image.new("RGB", p0.size, (30, 30, 30))
    lead, titles = [p0, q0], ["K1 photo", "Qwen raw (aligned)"]
    r0 = None
    if ref_key is not None:
        r0 = _pil(ref_key).resize(p0.size)
        lead, titles = lead + [r0], titles + ["K0 edited key (style reference)"]
    rows = [("composite", lead + [_pil(variants[n]["comp"]) for n in names]),
            ("K/G/B (green K, yellow B, red G)",
             [blank] * len(lead) + [Image.fromarray(vm.class_image(variants[n]["cls"])) for n in names])]
    for label, box in (zooms or []):
        rows.append((f"zoom: {label}",
                     [p0.crop(box), q0.crop(box)] + ([] if r0 is None else [r0])
                     + [_pil(variants[n]["comp"]).crop(box) for n in names]))
    save_grid(path, rows, titles + names, width, header=header)


def e2_mask_grid(path, save_grid, rows, width, header=""):
    """The E2 mask-comparison grid (reply 23 item 5): per view (label, warp_K bool, pure directional K bool, s map,
    e map, lobe coverage), columns warp-K | PURE directional K (s >= ev_hi AND e >= 0.8, no warp or alpha term) |
    signed difference (green = added by the lobe, red = demoted: pixels warp K claims that the pure directional
    evidence does not) | s map | e map | lobe coverage."""
    out = []
    for label, wk, dk, s, e, cov in rows:
        wk, dk = wk.bool().cpu(), dk.bool().cpu()
        diff = np.zeros((*wk.shape, 3), dtype=np.uint8)
        diff[(dk & ~wk).numpy()] = (60, 200, 60)
        diff[(wk & ~dk).numpy()] = (220, 50, 50)
        out.append((label, [_mask_pil(wk), _mask_pil(dk), Image.fromarray(diff), _map_pil(s), _map_pil(e),
                            _map_pil(cov)]))
    save_grid(path, out, ["warp K", "pure directional K (s >= ev_hi AND e >= 0.8)",
                          "difference (green = added, red = demoted)", "s map (directional edited evidence)",
                          "e map (edited-weight fraction)", "lobe coverage (blend-weighted ok rows)"],
              width, header=header)
