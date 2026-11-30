"""Image-space pieces of a VSE arc (docs/vse/VSE_PLAN.md steps 2-5): coverage, K/G/B classes, the latent-group
VACE mask, paste-back, seam ratios and the request files that hand an arc between the three envs.

Pure torch (+ scipy.ndimage for connected components), no GW import: runs in the GW, qwenedit and artifixer envs.

    cov = coverage(anchored_alphaT, alpha)                      # render colors_precomp = anchored rows -> rgb[0]
    cls = kgb_classes(cov, alpha)                               # (H, W) int8: K_CLS / B_CLS / G_CLS
    M   = generate_masks(cls_seq)                               # (T, H, W) bool, True = VACE generates
    target, info = paste_back(vace_rgb, render_rgb, M[t], blend=M[t] & (cls[t] != K_CLS))   # K = render, exactly

Classes (plan step 3): K = cov >= 0.9 and alpha >= 0.5 (anchored Gaussians cover the pixel: keep, paste back),
G = cov <= 0.1 (nothing anchored: VACE generates), B = the rest plus an 8 px ring of K pixels around every non-K
pixel. Tiny non-K holes inside K (<= hole_px pixels) are filled into K and K specks of <= hole_px pixels are dropped,
so a few uncovered pixels between anchored Gaussians do not spawn a 17x17 B square each. Frame 0 (the key) is K
everywhere (the caller sets it).

Latent groups (docs/vse/vace_mask_mechanics.md section 1; diffusers 0.39.0 pipeline_wan_vace.py prepare_masks,
qwenedit env, lines 614-625): the VACE mask channel of latent frame k is the pixel mask of ONE frame, picked by
F.interpolate(..., size=n_latent, mode="nearest-exact") over the time axis: frames [1, 5, 9, ..., 75, 79] for 81
frames (latent_sample_frames reproduces this by running the same interpolate on a frame-index ramp). The causal
VAE groups pixel frames as latent 0 = {0}, latent k >= 1 = {4k-3, ..., 4k}. The pixel-exact inactive/reactive split
(prepare_video_latents, M > 0.5) uses each frame's own mask. generate_masks therefore:
  1. per frame: generate = not K, plus G dilated by g_dilate (16) px;
  2. per latent k: keep_k = pixels kept in EVERY frame that feeds latent k: its group, and the frame the mask channel
     samples (latent 0 = frame 0 only: frame 0 is the key and is always kept);
  3. per frame f: kept only if every latent that frame feeds keeps the pixel, iterated to a fixed point: a sampled
     frame feeds two latents (for 81 frames latents 1-6 sample the FIRST frame of the next group), so a pixel that
     group k+1 generates also becomes "generate" in group k, and so on back along that chain.
So no pixel is "kept" in a frame whose group (or whose mask-channel sample) generates it, the mask channel of
latent k contains every pixel any frame of group k generates, and for latents k >= 1 a pixel kept in any frame of
latent k is kept in latent k's mask channel too (checked against diffusers' prepare_masks in tests/test_vse_s2.py).
Latent 0 is the exception no mask can fix: its channel samples frame 1's mask while frame 0 (the key) is fully kept in
the video, so the key latent's channel says "generate" wherever frame 1 does (vse_s2.py logs that share as
latent0_channel_generate_share and reports frame 0's kept PSNR apart from the pooled one). The price of the chain:
early groups generate the union of the G of the next few groups (up to frame 28 for latent 1 of 81 frames), so the
generate mask M of a frame is a superset of its non-K pixels and covers some of its K pixels. Dilations are square
(Chebyshev distance).

Paste-back (plan step 5): only the BLEND region takes VACE pixels: blend = M & non-K (B and G pixels VACE
generated); K pixels are the render even where M marks them "generate" (K never comes from VACE). VACE colours are
matched to the render on a ring_px ring outside the blend region (per channel a*x + b, least squares, a clamped to
[1/3, 3]); then target = w * (a*vace + b) + (1 - w) * render with w = blend region feathered INWARD over feather_px
pixels (the feather falls inside the B ring), and target = render exactly on every pixel outside the blend region.
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

K_CLS, B_CLS, G_CLS = 0, 1, 2
CLS_NAMES = {K_CLS: "K", B_CLS: "B", G_CLS: "G"}
CLS_PALETTE = np.array([[50, 170, 70], [245, 200, 40], [220, 45, 45]], dtype=np.uint8)   # K green, B yellow, G red
REQUEST_VERSION = 1


# ====================================================================== morphology
def _as4(mask):
    """(H, W) or (T, H, W) -> (T, 1, H, W) float, and a function that restores the input shape as bool."""
    shp = mask.shape
    x = mask.reshape(-1, 1, shp[-2], shp[-1]).float()
    return x, lambda y: (y > 0.5).reshape(shp)


def dilate(mask, r):
    """Square (Chebyshev) dilation of a bool mask (..., H, W) by r pixels; pixels outside the image count as False."""
    if r <= 0:
        return mask.bool().clone()
    x, back = _as4(mask.bool())
    r = int(r)
    x = F.max_pool2d(x, (1, 2 * r + 1), stride=1, padding=(0, r))        # separable: rows, then columns
    return back(F.max_pool2d(x, (2 * r + 1, 1), stride=1, padding=(r, 0)))


def erode(mask, r):
    """Square erosion by r pixels; pixels outside the image count as True (the image border is not an edge)."""
    if r <= 0:
        return mask.bool().clone()
    return ~dilate(~mask.bool(), r)


def components(mask):
    """8-connected components of an (H, W) bool mask -> (labels (H, W) int64 tensor, 0 = background; sizes (n+1,)
    int64 tensor, sizes[0] = 0)."""
    from scipy import ndimage
    m = mask.detach().cpu().numpy().astype(bool)
    lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    return torch.from_numpy(lab.astype(np.int64)).to(mask.device), torch.from_numpy(sizes.astype(np.int64))


def remove_small(mask, min_px):
    """Drop the 8-connected components of an (H, W) bool mask with fewer than min_px pixels."""
    if min_px <= 1 or not bool(mask.any()):
        return mask.bool().clone()
    lab, sizes = components(mask)
    keep = sizes.to(mask.device) >= min_px
    keep[0] = False
    return keep[lab]


def fill_small_holes(mask, max_px):
    """Set the 8-connected components of ~mask with at most max_px pixels to True."""
    if max_px <= 0:
        return mask.bool().clone()
    return ~remove_small(~mask.bool(), int(max_px) + 1)


# ====================================================================== coverage and classes
def coverage(anchored, alpha, eps=1e-3):
    """cov = (sum of alpha*T over anchored Gaussians) / alpha_total, 0 where alpha_total <= eps. Both (H, W):
    `anchored` is channel 0 of a render with colors_precomp = 1 on anchored rows, 0 elsewhere (black background)."""
    alpha = alpha.float()
    return torch.where(alpha > eps, (anchored.float() / alpha.clamp_min(eps)).clamp(0, 1), torch.zeros_like(alpha))


def kgb_classes(cov, alpha, k_cov=0.9, k_alpha=0.5, g_cov=0.1, ring_px=8, hole_px=16):
    """(H, W) int8 class map, see the module docstring."""
    K = (cov >= k_cov) & (alpha >= k_alpha)
    K = fill_small_holes(K, hole_px)
    K = remove_small(K, hole_px + 1)
    G = (cov <= g_cov) & ~K
    if ring_px > 0:
        K = K & ~dilate(~K, ring_px)
    cls = torch.full(cov.shape, B_CLS, dtype=torch.int8, device=cov.device)
    cls[K] = K_CLS
    cls[G] = G_CLS
    return cls


def class_shares(cls):
    n = max(cls.numel(), 1)
    return {CLS_NAMES[c]: float((cls == c).sum()) / n for c in (K_CLS, B_CLS, G_CLS)}


def class_image(cls):
    """(H, W) int8 class map -> (H, W, 3) uint8 (K green, B yellow, G red)."""
    return CLS_PALETTE[cls.detach().cpu().long().clamp(0, 2).numpy()]


# ====================================================================== latent groups (VACE mask channel)
def latent_count(num_frames, temporal=4):
    """Latent frames of a num_frames video (prepare_masks: (num_frames + 3) // 4)."""
    return (int(num_frames) + temporal - 1) // temporal


def latent_sample_frames(num_frames, temporal=4):
    """Pixel frame whose mask the VACE mask channel uses for each latent frame: the time axis of diffusers'
    prepare_masks interpolate (nearest-exact), run on a frame-index ramp. 81 frames -> [1, 5, 9, ..., 75, 79]."""
    n_lat = latent_count(num_frames, temporal)
    ramp = torch.arange(int(num_frames), dtype=torch.float32).view(1, 1, -1, 1, 1)
    out = F.interpolate(ramp, size=(n_lat, 1, 1), mode="nearest-exact")
    return [int(round(v)) for v in out.flatten().tolist()]


def latent_groups(num_frames, temporal=4):
    """Pixel frames each latent frame encodes (causal Wan VAE): [[0], [1, 2, 3, 4], [5, ..., 8], ...]."""
    if (num_frames - 1) % temporal:
        raise ValueError(f"{num_frames} frames: VACE needs {temporal}k + 1")
    return [[0]] + [list(range(temporal * k - temporal + 1, temporal * k + 1))
                    for k in range(1, latent_count(num_frames, temporal))]


def latent_feeds(num_frames, temporal=4, frame0_keep=True):
    """Per latent k: the pixel frames whose masks reach it (its group + the mask-channel sample). With frame0_keep
    latent 0 is frame 0 alone (the key, always kept; its mask channel then reads frame 1, which group 1 covers)."""
    groups, samples = latent_groups(num_frames, temporal), latent_sample_frames(num_frames, temporal)
    feeds = []
    for k, (grp, s) in enumerate(zip(groups, samples)):
        feeds.append(sorted(set(grp)) if (k == 0 and frame0_keep) else sorted(set(grp) | {s}))
    return feeds


def group_generate(gen, temporal=4, frame0_keep=True):
    """(T, H, W) bool per-frame generate masks -> latent-group consistent masks (module docstring, steps 2-3)."""
    gen = gen.bool()
    T = gen.shape[0]
    feeds = latent_feeds(T, temporal, frame0_keep)
    out_keep = ~gen
    for _ in range(len(feeds) + 1):                       # a chain of sampled frames is at most len(feeds) long
        before = out_keep.clone()
        for fk in feeds:
            kk = out_keep[fk].all(0)
            for f in fk:
                out_keep[f] &= kk
        if torch.equal(before, out_keep):
            break
    M = ~out_keep
    if frame0_keep:
        M[0] = False
    return M


def generate_masks(cls_seq, g_dilate=16, temporal=4, frame0_keep=True):
    """(T, H, W) class maps -> (T, H, W) bool VACE generate masks (True = generate / white)."""
    gen = (cls_seq != K_CLS) | dilate(cls_seq == G_CLS, g_dilate)
    return group_generate(gen, temporal, frame0_keep)


# ====================================================================== paste-back
def ring_colour_match(src, dst, ring, a_range=(1.0 / 3.0, 3.0), min_px=64):
    """Per channel dst ~ a * src + b on the ring pixels (least squares, a clamped to a_range, then b refit).
    Fewer than min_px ring pixels: a = 1, b = mean(dst - src) (0 without any). src, dst: (3, H, W); ring (H, W).
    Returns (a (3,), b (3,))."""
    ring = ring.bool()
    n = int(ring.sum())
    a = torch.ones(3, dtype=torch.float32, device=src.device)
    b = torch.zeros(3, dtype=torch.float32, device=src.device)
    if n == 0:
        return a, b
    x, y = src[:, ring].float(), dst[:, ring].float()
    if n < min_px:
        return a, (y - x).mean(1)
    mx, my = x.mean(1), y.mean(1)
    vx = ((x - mx[:, None]) ** 2).mean(1)
    cxy = ((x - mx[:, None]) * (y - my[:, None])).mean(1)
    a = torch.where(vx > 1e-8, cxy / vx.clamp_min(1e-8), torch.ones_like(vx)).clamp(*a_range)
    return a, my - a * mx


def inward_feather(gen, px):
    """Blend weight inside the generate mask: 1/px on its border pixels, rising to 1 at px pixels deep; 0 outside."""
    gen = gen.bool()
    if px <= 1:
        return gen.float()
    w = torch.zeros(gen.shape, dtype=torch.float32, device=gen.device)
    for e in range(int(px)):
        w += erode(gen, e).float()
    return w / float(px)


def paste_back(vace, render, gen, ring_px=8, feather_px=8, a_range=(1.0 / 3.0, 3.0), blend=None):
    """target = w * clamp(a * vace + b) + (1 - w) * render (module docstring). vace, render: (3, H, W) in [0, 1];
    gen: (H, W) bool VACE generate mask; blend: (H, W) bool pixels that take VACE content (default gen; always
    restricted to gen: VACE reproduces the kept pixels). The S2 caller passes blend = gen & non-K, so every K pixel is
    the render even where gen covers it. Returns (target (3, H, W), info dict)."""
    gen = gen.bool()
    blend = gen if blend is None else (blend.bool() & gen)
    ring = dilate(blend, ring_px) & ~blend
    a, b = ring_colour_match(vace, render, ring, a_range)
    v = (a[:, None, None] * vace.float() + b[:, None, None]).clamp(0, 1)
    w = inward_feather(blend, feather_px)
    target = w[None] * v + (1 - w[None]) * render.float()
    target = torch.where(blend[None], target, render.float())          # exact outside the blend region
    return target, {"a": a.tolist(), "b": b.tolist(), "ring_px": int(ring.sum()),
                    "generate_share": float(gen.float().mean()), "blend_share": float(blend.float().mean()),
                    "generate_not_blended_px": int((gen & ~blend).sum())}


# ====================================================================== key alignment (S2b --align_key)
def edge_map(img, blur=1.0):
    """(3, H, W) or (H, W) image -> (H, W) Sobel gradient magnitude of the grey image, Gaussian-blurred (sigma blur
    px), normalised to mean 0 / std 1."""
    x = img.float()
    if x.dim() == 3:
        x = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])
    x = x[None, None]
    kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device) / 8
    gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kx[None, None])
    gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kx.T.contiguous()[None, None])
    e = (gx ** 2 + gy ** 2).sqrt()
    if blur > 0:
        r = max(1, int(math.ceil(3 * blur)))
        k = torch.exp(-torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) ** 2 / (2 * blur ** 2))
        k = k / k.sum()
        e = F.conv2d(F.pad(e, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        e = F.conv2d(F.pad(e, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    e = e[0, 0]
    return (e - e.mean()) / e.std().clamp_min(1e-8)


def similarity_warp(img, s, tx, ty, mode="bilinear", fill="zero"):
    """out(x) = img(A^-1 x), A(y) = c + s (y - c) + (tx, ty), c = image centre, pixel coordinates (x right, y down,
    pixel centres at +0.5). img: (C, H, W). Returns (out (C, H, W), valid (H, W) bool: A^-1 x inside the pixel-centre
    box of img). Outside valid, out = 0 (fill "zero") or the nearest border pixel of img (fill "border": the aligned
    key, so VACE never sees a black frame). s = 1, t = 0 returns img itself (no resampling)."""
    C, H, W = img.shape
    if s == 1.0 and tx == 0.0 and ty == 0.0:
        return img.clone(), torch.ones(H, W, dtype=torch.bool, device=img.device)
    xs = torch.arange(W, dtype=torch.float32, device=img.device) + 0.5
    ys = torch.arange(H, dtype=torch.float32, device=img.device) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    sx = W / 2 + (xx - W / 2 - tx) / s
    sy = H / 2 + (yy - H / 2 - ty) / s
    valid = (sx >= 0.5 - 1e-4) & (sx <= W - 0.5 + 1e-4) & (sy >= 0.5 - 1e-4) & (sy <= H - 0.5 + 1e-4)
    grid = torch.stack([sx / W * 2 - 1, sy / H * 2 - 1], -1)[None]
    out = F.grid_sample(img[None].float(), grid, mode=mode, padding_mode="border", align_corners=False)[0]
    if fill == "border":
        return out, valid
    return out * valid[None], valid


def phase_correlation(a, b):
    """Shift t (tx, ty) with b(x) ~ a(x - t), sub-pixel (parabola on the peak), and the normalised peak height.
    a, b: (H, W) float, already windowed."""
    Fa, Fb = torch.fft.rfft2(a.double()), torch.fft.rfft2(b.double())
    R = Fb * Fa.conj()
    R = R / R.abs().clamp_min(1e-12)
    r = torch.fft.irfft2(R, s=a.shape)
    H, W = a.shape
    i = int(torch.argmax(r))
    py, px = divmod(i, W)

    def peak1(v_m, v_0, v_p):
        den = v_m - 2 * v_0 + v_p
        return 0.0 if abs(float(den)) < 1e-15 else float(0.5 * (v_m - v_p) / den)
    dx = peak1(r[py, (px - 1) % W], r[py, px], r[py, (px + 1) % W])
    dy = peak1(r[(py - 1) % H, px], r[py, px], r[(py + 1) % H, px])
    tx = px + dx if px <= W // 2 else px + dx - W
    ty = py + dy if py <= H // 2 else py + dy - H
    return (float(tx), float(ty)), float(r[py, px])


def estimate_similarity(ref, mov, scales=None, blur=1.0, max_shift=None):
    """Similarity (s, tx, ty) of mov to ref (the Qwen key to the K0 render) on edge maps: for every scale s of the
    grid, mov's edges scaled by s about the centre are phase-correlated with ref's edges (Hann window); the scale with
    the highest correlation peak wins, refined by a parabola over its neighbours, then the shift is re-measured at the
    refined scale. similarity_warp(mov, s, tx, ty) then lines mov up with ref. ref, mov: (3, H, W) or (H, W).
    Returns (s, tx, ty, info)."""
    scales = np.linspace(0.96, 1.04, 33) if scales is None else np.asarray(scales, dtype=np.float64)
    er, em = edge_map(ref, blur), edge_map(mov, blur)
    H, W = er.shape
    win = torch.outer(torch.hann_window(H, periodic=False, dtype=torch.float64),
                      torch.hann_window(W, periodic=False, dtype=torch.float64)).to(er.device)
    a = er.double() * win
    peaks, shifts = [], []
    for s in scales:
        m = similarity_warp(em[None], float(s), 0.0, 0.0)[0][0]
        t, pk = phase_correlation(a, m.double() * win)
        if max_shift is not None and max(abs(t[0]), abs(t[1])) > max_shift:
            pk = -1.0
        peaks.append(pk)
        shifts.append(t)
    j = int(np.argmax(peaks))
    # fine grid (1/10 of the coarse step) around the best coarse scale, then a parabola on the fine peak
    step = float(scales[1] - scales[0]) if len(scales) > 1 else 0.0
    fine = np.linspace(scales[j] - step, scales[j] + step, 21) if step > 0 else np.asarray([scales[j]])
    fpk = []
    for s in fine:
        m = similarity_warp(em[None], float(s), 0.0, 0.0)[0][0]
        t, pk = phase_correlation(a, m.double() * win)
        fpk.append(-1.0 if (max_shift is not None and max(abs(t[0]), abs(t[1])) > max_shift) else pk)
    jf = int(np.argmax(fpk))
    s_best = float(fine[jf])
    if 0 < jf < len(fine) - 1:
        den = fpk[jf - 1] - 2 * fpk[jf] + fpk[jf + 1]
        if abs(den) > 1e-15:
            off = float(np.clip(0.5 * (fpk[jf - 1] - fpk[jf + 1]) / den, -0.5, 0.5))
            s_best = float(fine[jf] + off * (fine[1] - fine[0]))
    m = similarity_warp(em[None], s_best, 0.0, 0.0)[0][0]
    # shift of the scaled mov relative to ref: ref(x) ~ m(x - t) -> phase_correlation(m, ref)
    t, pk = phase_correlation(m.double() * win, a)
    info = {"scale_grid": [float(scales[0]), float(scales[-1]), len(scales)], "peak": pk,
            "peak_identity": phase_correlation(em.double() * win, a)[1], "scale_grid_best": float(scales[j])}
    return s_best, t[0], t[1], info


def align_key(ref, mov, min_scale_dev=1e-3, min_shift_px=0.25, **kw):
    """--align_key: estimate_similarity of mov (the Qwen key) to ref (the K0 render), then warp mov when the
    transform moves a border pixel by more than about min_scale_dev x half the width or the shift exceeds
    min_shift_px; otherwise mov is returned untouched (identity). The strip the warp does not cover (a shrink leaves
    2-4 px on every side) is filled with the nearest border pixel, not black: the aligned key is VACE's reference
    and frame 0 of its input, and the K source; `valid` marks the covered pixels (the key fit's photometric weight).
    Returns (aligned (3, H, W), valid (H, W) bool, info with s, tx, ty, applied, border_px = the largest displacement
    of an image corner)."""
    s, tx, ty, info = estimate_similarity(ref, mov, **kw)
    H, W = mov.shape[-2:]
    border = abs(s - 1) * 0.5 * math.hypot(W, H) + math.hypot(tx, ty)
    apply = abs(s - 1) > min_scale_dev or math.hypot(tx, ty) > min_shift_px
    info.update({"s": s, "tx": tx, "ty": ty, "applied": bool(apply), "border_px": float(border),
                 "min_scale_dev": min_scale_dev, "min_shift_px": min_shift_px})
    if not apply:
        return mov.clone(), torch.ones(H, W, dtype=torch.bool, device=mov.device), info
    out, valid = similarity_warp(mov, s, tx, ty, fill="border")
    info["valid_share"] = float(valid.float().mean())
    return out, valid, info


# ====================================================================== warp of the key into an arc frame (K source)
def _rays(view, device):
    """(H, W, 3) world direction per pixel centre (camera z = 1) and the origin, for a pinhole with x_cam = x R + t
    (vse_geom.View convention: R = c2w rotation, pixel col = floor(x/z fx + W/2))."""
    j = (torch.arange(view.W, device=device, dtype=torch.float32) + 0.5 - view.W / 2) / view.fx
    i = (torch.arange(view.H, device=device, dtype=torch.float32) + 0.5 - view.H / 2) / view.fy
    d_cam = torch.stack([j[None, :].expand(view.H, -1), i[:, None].expand(-1, view.W),
                         torch.ones(view.H, view.W, device=device)], -1)
    R, t = view.R.to(device).float(), view.t.to(device).float()
    return d_cam @ R.T, -t @ R.T


def _project_cont(view, X):
    """(..., 3) world points -> continuous pixel coordinates (u, v) with pixel centres at j + 0.5, camera z."""
    p = X @ view.R.to(X).float() + view.t.to(X).float()
    z = p[..., 2]
    zc = z.clamp_min(1e-6)
    return p[..., 0] / zc * view.fx + view.W / 2, p[..., 1] / zc * view.fy + view.H / 2, z


def depth_edges(D, rel=0.03):
    """Depth discontinuities: pixels whose disparity 1/D breaks the local linear trend (horizontal or vertical
    second difference > rel x their own disparity; a plane, however slanted, has a linear disparity and is no edge),
    dilated by 1 px so both sides of a step are marked; plus pixels next to D = 0 (D: (H, W) z-depth, 0 = none)."""
    D = D.float()
    v = D > 0
    inv = torch.where(v, 1.0 / D.clamp_min(1e-12), torch.zeros_like(D))
    e = torch.zeros_like(v)
    lx = (inv[:, :-2] - 2 * inv[:, 1:-1] + inv[:, 2:]).abs()
    ly = (inv[:-2, :] - 2 * inv[1:-1, :] + inv[2:, :]).abs()
    e[:, 1:-1] |= lx > rel * inv[:, 1:-1]
    e[1:-1, :] |= ly > rel * inv[1:-1, :]
    e = dilate(e & v, 1)
    near_hole = dilate(~v, 1) & v
    return (e & v) | near_hole


def _slack(D, cap_rel=None):
    """Depth change across one pixel on the pixel's own surface: per axis the SMALLER of the differences to the two
    neighbours (both D > 0; one side when the other is missing), the larger of the two axes. On a slanted plane it is
    the depth gradient; at a depth step the step side is ignored, so a comparison next to an edge stays strict.
    cap_rel: the slack is at most cap_rel x D (the same-surface scale of warp_key's edge_rel): a 1-px structure (thin
    part, mixed silhouette pixel, speckle) differs from BOTH neighbours, so the smaller difference is a whole depth
    step, and without the cap any depth would pass there."""
    D = D.float()
    v = D > 0
    big = torch.full_like(D, float("inf"))

    def axis(dl, vl, dr, vr):
        a_ = torch.where(vl, dl, big)
        b_ = torch.where(vr, dr, big)
        m = torch.minimum(a_, b_)
        return torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    dx = (D[:, 1:] - D[:, :-1]).abs()
    vx = v[:, 1:] & v[:, :-1]
    dy = (D[1:, :] - D[:-1, :]).abs()
    vy = v[1:, :] & v[:-1, :]
    left, right = torch.zeros_like(D), torch.zeros_like(D)
    vl, vr = torch.zeros_like(v), torch.zeros_like(v)
    left[:, 1:], vl[:, 1:] = dx, vx
    right[:, :-1], vr[:, :-1] = dx, vx
    up, down = torch.zeros_like(D), torch.zeros_like(D)
    vu, vd = torch.zeros_like(v), torch.zeros_like(v)
    up[1:, :], vu[1:, :] = dy, vy
    down[:-1, :], vd[:-1, :] = dy, vy
    out = torch.maximum(axis(left, vl, right, vr), axis(up, vu, down, vd))
    return out if cap_rel is None else torch.minimum(out, cap_rel * D)


def _src_mask(D_src, valid_src=None, edge_px=0, edge_rel=0.03):
    """Usable source pixels of a warp: D_src > 0, valid_src, and with edge_px > 0 off the dilated depth edges."""
    src_ok = D_src > 0
    if valid_src is not None:
        src_ok &= valid_src.bool().to(D_src.device)
    if edge_px > 0:
        src_ok &= ~dilate(depth_edges(D_src, edge_rel), edge_px - 1)
    return src_ok


def _crack_fill(zbuf):
    """1-px cracks of a z-buffer (inf = empty): an empty pixel between two filled neighbours (horizontally, vertically
    or diagonally) takes the nearer of their depths. Returns (filled z-buffer, crack (H, W) bool)."""
    Ht, Wt = zbuf.shape
    filled = torch.isfinite(zbuf)
    zf = zbuf.clone()
    crack = torch.zeros_like(filled)
    zpad = F.pad(zbuf[None, None], (1, 1, 1, 1), value=float("inf"))[0, 0]
    for (a0, b0), (a1, b1) in (((0, 1), (2, 1)), ((1, 0), (1, 2)), ((0, 0), (2, 2)), ((0, 2), (2, 0))):
        za, zb = zpad[a0:a0 + Ht, b0:b0 + Wt], zpad[a1:a1 + Ht, b1:b1 + Wt]
        ok = ~filled & ~crack & torch.isfinite(za) & torch.isfinite(zb)
        zf = torch.where(ok, torch.minimum(za, zb), zf)
        crack |= ok
    return zf, crack


def _backward(I_src, D_src, src_ok, src_view, D_tgt, tgt_view, tol_rel, edge_rel):
    """Backward reprojection of the target pixels (their depth D_tgt) into the source: the depth-aware bilinear sample
    of I_src there (only the taps on the same surface: their D_src agrees with the reprojected depth within tol_rel +
    the source's one-pixel slack) and the "seen" test (inside the source frame, those taps carry >= half of the
    bilinear weight). Returns (rgb (3, Ht, Wt) NOT masked, seen (Ht, Wt) bool, in_src (Ht, Wt) bool)."""
    dev_ = D_src.device
    Hs, Ws = int(src_view.H), int(src_view.W)
    Ht, Wt = int(tgt_view.H), int(tgt_view.W)
    dt, ot = _rays(tgt_view, dev_)
    Xt = ot + dt * D_tgt[..., None]
    us, vs, zs = _project_cont(src_view, Xt)
    e_ = 1e-3                                                           # float slack at the border pixel centres
    in_src = (D_tgt > 0) & (zs > 1e-6) & (us >= 0.5 - e_) & (us <= Ws - 0.5 + e_) & (vs >= 0.5 - e_) & \
        (vs <= Hs - 0.5 + e_)
    # depth-aware bilinear sample: only the taps on the same surface (their D_src agrees with the reprojected
    # depth) take part, so a pixel next to a silhouette does not blend in the occluder's colour; the pixel is
    # backward-valid when those taps carry >= half of the bilinear weight
    slack_s = _slack(D_src, edge_rel)
    x, y = us - 0.5, vs - 0.5
    x0, y0 = torch.floor(x), torch.floor(y)
    fx_, fy_ = x - x0, y - y0
    I_k = I_src.float().to(dev_)
    acc = torch.zeros(3, Ht, Wt, device=dev_)
    wsum = torch.zeros(Ht, Wt, device=dev_)
    for dx_, dy_, w in ((0, 0, (1 - fx_) * (1 - fy_)), (1, 0, fx_ * (1 - fy_)), (0, 1, (1 - fx_) * fy_),
                        (1, 1, fx_ * fy_)):
        cx = (x0 + dx_).long().clamp(0, Ws - 1)
        cy = (y0 + dy_).long().clamp(0, Hs - 1)
        ok = src_ok[cy, cx] & ((D_src[cy, cx] - zs).abs() <= tol_rel * zs.clamp_min(1e-6) + slack_s[cy, cx])
        w = torch.where(ok & in_src, w, torch.zeros_like(w))
        acc += w[None] * I_k[:, cy, cx]
        wsum += w
    rgb = acc / wsum.clamp_min(1e-8)[None]
    return rgb, in_src & (wsum >= 0.5), in_src


def backward_sample(I_src, D_src, src_view, D_tgt, tgt_view, valid_src=None, tol_rel=0.02, edge_rel=0.03,
                    edge_px=0):
    """The edited colour a source image shows at each target pixel's point (S3 --seen_colour edited): the target
    pixel is lifted with D_tgt, reprojected into the source and I_src is sampled there (depth-aware bilinear, only
    the taps on the same surface: warp_key's colour sample), wherever the source SEES the point (warp_key's "seen"
    map: inside the source frame on a source surface of the same depth), whether or not warp_key's stricter forward
    tests (stretch, z-buffer agreement, alpha) made the pixel K. Same arguments as warp_key. Returns (rgb (3, Ht, Wt),
    0 where not seen; seen (Ht, Wt) bool)."""
    D_src, D_tgt = D_src.float(), D_tgt.float()
    src_ok = _src_mask(D_src, valid_src, edge_px, edge_rel)
    rgb, seen, _ = _backward(I_src, D_src, src_ok, src_view, D_tgt, tgt_view, tol_rel, edge_rel)
    return torch.where(seen[None], rgb, torch.zeros_like(rgb)), seen


def forward_depth(D_src, src_view, tgt_view, valid_src=None):
    """z-buffer of a source's points in a target view (warp_key's forward splat): every source pixel with D_src > 0
    (and valid_src) is lifted to its 3D point and projected into the target, each target pixel keeps the nearest
    camera z, 1-px cracks take the nearer depth of the pair. Returns (Ht, Wt) float, inf where nothing landed (equal
    to warp_key's return_maps "z" for the same source pixels)."""
    dev_ = D_src.device
    Ht, Wt = int(tgt_view.H), int(tgt_view.W)
    D_src = D_src.float()
    src_ok = _src_mask(D_src, valid_src)
    d, o = _rays(src_view, dev_)
    u, v, z = _project_cont(tgt_view, o + d * D_src[..., None])
    col, row = torch.floor(u).long(), torch.floor(v).long()
    ins = src_ok & (z > 1e-6) & (col >= 0) & (col < Wt) & (row >= 0) & (row < Ht)
    inf = torch.full((Ht * Wt,), float("inf"), device=dev_)
    zbuf = inf.scatter_reduce(0, (row * Wt + col)[ins], z[ins], reduce="amin", include_self=True).view(Ht, Wt)
    zf, crack = _crack_fill(zbuf)
    return torch.where(torch.isfinite(zbuf) | crack, zf, torch.full_like(zf, float("inf")))


def _same_surface(D_src, src_ok, edge_rel):
    """Source neighbour pairs on one surface (warp_key's stretch test, forward_depth_dense's cells): (same_r (Hs, Ws-1),
    same_d (Hs-1, Ws)) bool, both pixels usable and |dD| <= edge_rel x D."""
    same_r = src_ok[:, 1:] & src_ok[:, :-1] & ((D_src[:, 1:] - D_src[:, :-1]).abs() <= edge_rel * D_src[:, :-1])
    same_d = src_ok[1:, :] & src_ok[:-1, :] & ((D_src[1:, :] - D_src[:-1, :]).abs() <= edge_rel * D_src[:-1, :])
    return same_r, same_d


def forward_depth_dense(D_src, src_view, tgt_view, valid_src=None, edge_rel=0.03, cap_px=8):
    """forward_depth made dense where the target MAGNIFIES the source (S3 --cov_depth d0's edit depth: one splat per
    source point leaves most pixels of a magnified surface empty; forward_depth's 1-px crack fill closes only
    spacings below 2 px):
      - every same-surface 2x2 cell of usable source pixels (its four sides pass warp_key's same_r / same_d test,
        |dD| <= edge_rel x D) is rasterized as two triangles into the target z-buffer: the pixel centres inside
        take the triangle's depth, perspective-correct (1/z is linear in the image across a planar triangle); a
        triangle whose pixel-centre bounding box exceeds cap_px + 1 pixels a side is left out (a grazing or
        > cap_px x magnified cell: edit_target_depth's hole rule handles it);
      - forward_depth's point splats (+ 1-px cracks) fill the pixels no triangle covers, and replace a triangle
        depth more than edge_rel behind them (the near side of a depth step);
      - pixels still empty take the depth of a source point whose footprint covers them: a square of radius
        ceil(spacing / 2) around its pixel (spacing = its largest splat spacing to a same-surface 4-neighbour,
        capped at cap_px; 0 below 1 px, a minified surface is dense already), nearest wins: the half source pixel beyond the outer pixel centres, i.e. a surface's
        silhouette edge, which no cell covers (constant depth over the square, so only where nothing else
        landed).
    Returns (Ht, Wt) float, inf where nothing landed."""
    dev_ = D_src.device
    Ht, Wt = int(tgt_view.H), int(tgt_view.W)
    D_src = D_src.float()
    src_ok = _src_mask(D_src, valid_src)
    d, o = _rays(src_view, dev_)
    u, v, z = _project_cont(tgt_view, o + d * D_src[..., None])
    ok = src_ok & (z > 1e-6)
    same_r, same_d = _same_surface(D_src, ok, edge_rel)
    inf = torch.full((Ht * Wt,), float("inf"), device=dev_)
    zt = inf.clone()
    cap = int(cap_px)
    # 1. triangles of the same-surface cells: corners a (i, j), b (i, j+1), c (i+1, j+1), e (i+1, j)
    cell = same_r[:-1, :] & same_r[1:, :] & same_d[:, :-1] & same_d[:, 1:]
    if bool(cell.any()) and cap >= 0:
        P = [(u[sl], v[sl], z[sl]) for sl in ((slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)),
                                              (slice(1, None), slice(1, None)), (slice(1, None), slice(None, -1)))]
        P = [tuple(x[cell] for x in p) for p in P]
        for (u0, v0, z0), (u1, v1, z1), (u2, v2, z2) in ((P[0], P[1], P[2]), (P[0], P[2], P[3])):
            c0 = torch.ceil(torch.minimum(torch.minimum(u0, u1), u2) - 0.5)
            c1 = torch.floor(torch.maximum(torch.maximum(u0, u1), u2) - 0.5)
            r0 = torch.ceil(torch.minimum(torch.minimum(v0, v1), v2) - 0.5)
            r1 = torch.floor(torch.maximum(torch.maximum(v0, v1), v2) - 0.5)
            area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
            keep = (c1 - c0 <= cap) & (r1 - r0 <= cap) & (c1 >= 0) & (c0 < Wt) & (r1 >= 0) & (r0 < Ht) & \
                (area.abs() > 1e-12)
            u0, v0, u1, v1, u2, v2, c0, c1, r0, r1, area = (x[keep] for x in (u0, v0, u1, v1, u2, v2, c0, c1, r0,
                                                                               r1, area))
            if not bool(keep.any()):
                continue
            iz0, iz1, iz2 = 1.0 / z0[keep], 1.0 / z1[keep], 1.0 / z2[keep]
            for dy in range(int((r1 - r0).max().clamp(0, cap)) + 1):      # only as far as the largest box
                for dx in range(int((c1 - c0).max().clamp(0, cap)) + 1):
                    px, py = c0 + dx, r0 + dy
                    m = (px <= c1) & (py <= r1) & (px >= 0) & (px < Wt) & (py >= 0) & (py < Ht)
                    if not bool(m.any()):
                        continue
                    cx, cy = px + 0.5 - u0, py + 0.5 - v0
                    w1 = (cx * (v2 - v0) - (u2 - u0) * cy) / area
                    w2 = ((u1 - u0) * cy - cx * (v1 - v0)) / area
                    w0 = 1 - w1 - w2
                    m &= (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                    iz = w0 * iz0 + w1 * iz1 + w2 * iz2
                    m &= iz > 0
                    zt = zt.scatter_reduce(0, (py.long() * Wt + px.long())[m], 1.0 / iz[m], reduce="amin",
                                           include_self=True)
    # 2. the point splats (+ cracks) where no triangle landed or more than edge_rel in front of it (the near side of
    # a depth step); a splat's depth is its point's, not the pixel centre's, so on a slanted surface it would beat
    # the exact triangle depth by up to one pixel's depth change
    zt = zt.view(Ht, Wt)
    zp = forward_depth(D_src, src_view, tgt_view, valid_src=valid_src)
    zt = torch.where(torch.isfinite(zp) & (~torch.isfinite(zt) | (zp < zt * (1 - edge_rel))), zp, zt)
    # 3. footprints: radius ceil(spacing / 2) on the surface's own spacing (the toy: ceil beats floor on both
    # the K and the seen colour errors at the silhouette, an under-covered edge keeps D0 behind the edit)
    sp = torch.zeros_like(u)
    sp_r = torch.where(same_r, torch.hypot(u[:, 1:] - u[:, :-1], v[:, 1:] - v[:, :-1]), torch.zeros_like(same_r,
                                                                                                         dtype=u.dtype))
    sp_d = torch.where(same_d, torch.hypot(u[1:, :] - u[:-1, :], v[1:, :] - v[:-1, :]), torch.zeros_like(same_d,
                                                                                                         dtype=u.dtype))
    sp[:, :-1] = torch.maximum(sp[:, :-1], sp_r)
    sp[:, 1:] = torch.maximum(sp[:, 1:], sp_r)
    sp[:-1, :] = torch.maximum(sp[:-1, :], sp_d)
    sp[1:, :] = torch.maximum(sp[1:, :], sp_d)
    rad = torch.where(sp >= 1, torch.ceil(sp / 2), torch.zeros_like(sp)).clamp(0, cap).long()
    col, row = torch.floor(u).long(), torch.floor(v).long()
    pts = ok & (rad > 0) & (col >= -cap) & (col < Wt + cap) & (row >= -cap) & (row < Ht + cap)
    zf = inf.clone()
    if bool(pts.any()):
        col, row, zp, rad = col[pts], row[pts], z[pts], rad[pts]
        rmax = int(rad.max())
        for dy in range(-rmax, rmax + 1):
            for dx in range(-rmax, rmax + 1):
                px, py = col + dx, row + dy
                m = (rad >= max(abs(dx), abs(dy))) & (px >= 0) & (px < Wt) & (py >= 0) & (py < Ht)
                zf = zf.scatter_reduce(0, (py * Wt + px)[m], zp[m], reduce="amin", include_self=True)
    zf = zf.view(Ht, Wt)
    return torch.where(torch.isfinite(zt), zt, zf)


def edit_target_depth(D0, A0, s_mask, edits, tgt_view, edge_rel=0.03, cap_px=8):
    """S3 --cov_depth d0: the depth / alpha a warp tests a target frame against, from reliable geometry only (never a
    fitted model's depth): the ORIGINAL model's D0 / A0, except inside the frame's edit-support mask s_mask (rays that
    meet S before the D0 surface), where D0 is wrong for the edit. There the edited source points (edits: list of
    (D_src, src_view, edit mask), the source pixels whose depth is a non-fitted edit depth, e.g. the key's MoGe
    differential D_key on Cg) are carried into the frame as a dense surface (forward_depth_dense: same-surface cells
    rasterized, so a frame that magnifies the edit gets the edit depth on every pixel, not one splat per source
    point); an edit depth nearer than D0, or where D0 has no surface, replaces D0 there with alpha 1 (material the
    edit added, seen by an edited image). An edit depth behind D0 leaves D0 (the frame's ray then hits original
    geometry first; an edit that REMOVED material is therefore generated, not warped: conservative).
    Hole rule (the cells forward_depth_dense leaves out, > cap_px x magnified): an s_mask pixel with no edit depth,
    inside the closing (radius cap_px; outside the frame counts as none) of the pixels that have one, where even the farthest edit depth within cap_px
    is more than edge_rel in front of D0 (or D0 is empty), would keep the original surface HIDDEN behind the added
    material (a warp would find it seen by a source beside the edit, with the original colour): it gets D = 0, A = 0,
    so the warp calls it invalid and not seen (G: generated). Returns (D (H, W), A (H, W), used (H, W) bool = the
    pixels at an edit depth); holes = D == 0 where D0 > 0."""
    D0, A0 = D0.float(), A0.float()
    used = torch.zeros(D0.shape, dtype=torch.bool, device=D0.device)
    if s_mask is None or not edits:
        return D0.clone(), A0.clone(), used
    z = torch.full_like(D0, float("inf"))
    for D_s, v_s, e in edits:
        if e is None or not bool(e.any()):
            continue
        z = torch.minimum(z, forward_depth_dense(D_s, v_s, tgt_view, valid_src=e, edge_rel=edge_rel,
                                                 cap_px=cap_px).to(D0.device))
    sm = s_mask.bool().to(D0.device)
    fin = torch.isfinite(z)
    used = sm & fin & ((D0 <= 0) | (z < D0))
    D, A = torch.where(used, z, D0), torch.where(used, torch.ones_like(A0), A0)
    if cap_px > 0 and bool(fin.any()):
        r = int(cap_px)
        zmax = F.max_pool2d(torch.where(fin, z, torch.full_like(z, -1.0))[None, None], 2 * r + 1, stride=1,
                            padding=r)[0, 0]
        pad = F.pad(fin[None, None].float(), (r, r, r, r))[0, 0] > 0.5      # outside the frame = no edit depth:
        closed = erode(dilate(pad, r), r)[r:-r, r:-r]                         # a strip to the border is no gap
        hole = sm & ~fin & closed & (zmax > 0) & ((D0 <= 0) | (zmax < D0 * (1 - edge_rel)))
        D, A = torch.where(hole, torch.zeros_like(D), D), torch.where(hole, torch.zeros_like(A), A)
    return D, A, used


def warp_key(I_key, D_src, src_view, D_tgt, A_tgt, tgt_view, valid_src=None, tol_rel=0.02, edge_rel=0.03,
             stretch_px=2.0, a_min=0.5, edge_px=0, return_maps=False):
    """Warp the (aligned) key image into a target view (S2b K source, --k_source warp).

    Forward splat with a z-buffer: every key pixel with D_src > 0 (and valid_src) is lifted to its 3D point (the
    key-fit model's median depth at K0) and projected into the target; each target pixel keeps the nearest point;
    1-px cracks (an empty pixel between two filled ones, horizontally, vertically or diagonally) take the nearer
    depth of the pair. A target pixel is VALID when
      - it is filled (splat or crack fill) and its z-buffer depth agrees with D_tgt (the key-fit model's rendered
        depth there) within tol_rel x D_tgt + the one-pixel depth change of its surface (_slack): a point the key
        did not see (disocclusion) leaves the z-buffer on the occluder or empty;
      - the winning key pixel is not stretched: its splat spacing to its right / lower neighbour ON THE SAME SURFACE
        (|dD| <= edge_rel D) is <= stretch_px (a magnified, blurry splat; across a depth step the gap is the
        disocclusion, which stays empty anyway);
      - A_tgt >= a_min; with edge_px > 0 also off the depth edges (depth_edges) of D_tgt / D_src dilated by edge_px
        (default 0: the depth tests above already reject the wrong side of an edge);
      - the backward reprojection of the pixel (D_tgt) lands inside the key frame where key pixels whose depth
        agrees (same tolerance) carry >= half of the bilinear weight (outside the key frustum = invalid).
    Colour: depth-aware bilinear sample of I_key at that backward reprojection (only taps on the same surface;
    sharp, sub-pixel; at the key camera itself the sample is I_key exactly). I_key (3, H, W); D_* (H, W) z-depth (0 = none); views: vse_geom.View-like (R, t, fx,
    fy, W, H). The one-pixel slack is capped at edge_rel x D (_slack), so a 1-px occluder in the key cannot pass
    the background it hides as valid. Returns (rgb (3, Ht, Wt), valid (Ht, Wt) bool, info dict of shares), and with
    return_maps also {"z": z-buffer depth of the splats (Ht, Wt; crack-filled, inf where nothing landed), "seen":
    the backward test alone (Ht, Wt) bool: the target pixel's point (D_tgt) lies inside the source frame on a source
    surface of the same depth, i.e. the source SEES it, whether or not the stricter forward tests made it valid,
    "rgb_seen": the colour sample on the seen pixels, 0 elsewhere (backward_sample)}
    (S3: warp_multi's z-buffer; the L_gen weight of pixels an earlier target already constrains)."""
    dev_ = D_src.device
    Ht, Wt = int(tgt_view.H), int(tgt_view.W)
    D_src, D_tgt, A_tgt = D_src.float(), D_tgt.float(), A_tgt.float()
    src_ok = _src_mask(D_src, valid_src, edge_px, edge_rel)
    d, o = _rays(src_view, dev_)
    X = o + d * D_src[..., None]                                        # (Hs, Ws, 3)
    u, v, z = _project_cont(tgt_view, X)
    # stretch: spacing in the target to the right / lower key neighbour on the same surface
    du = torch.zeros_like(u)
    sp_r = torch.hypot(u[:, 1:] - u[:, :-1], v[:, 1:] - v[:, :-1])
    sp_d = torch.hypot(u[1:, :] - u[:-1, :], v[1:, :] - v[:-1, :])
    same_r, same_d = _same_surface(D_src, src_ok, edge_rel)
    du[:, :-1] = torch.where(same_r, sp_r, du[:, :-1])
    du[:-1, :] = torch.maximum(du[:-1, :], torch.where(same_d, sp_d, torch.zeros_like(sp_d)))
    stretched_src = du > stretch_px
    col, row = torch.floor(u).long(), torch.floor(v).long()
    ins = src_ok & (z > 1e-6) & (col >= 0) & (col < Wt) & (row >= 0) & (row < Ht)
    idx = (row * Wt + col)[ins]
    zz = z[ins]
    inf = torch.full((Ht * Wt,), float("inf"), device=dev_)
    zbuf = inf.scatter_reduce(0, idx, zz, reduce="amin", include_self=True)
    win = zz <= zbuf[idx] * (1 + 1e-6)                                  # the nearest splat(s) of each pixel
    st = torch.zeros(Ht * Wt, dtype=torch.bool, device=dev_)
    st[idx[win]] = stretched_src[ins][win]
    zbuf, st = zbuf.view(Ht, Wt), st.view(Ht, Wt)
    filled = torch.isfinite(zbuf)
    zf, crack = _crack_fill(zbuf)                                       # 1-px cracks: the nearer neighbour depth
    cover = filled | crack
    agree = cover & ((zf - D_tgt).abs() <= tol_rel * D_tgt.clamp_min(1e-6) + _slack(D_tgt, edge_rel)) & (D_tgt > 0)
    tgt_edge = dilate(depth_edges(D_tgt, edge_rel), edge_px - 1) if edge_px > 0 else torch.zeros_like(agree)
    # backward reprojection with D_tgt: colour sample + the classical occlusion check against D_src
    rgb_all, back_ok, in_src = _backward(I_key, D_src, src_ok, src_view, D_tgt, tgt_view, tol_rel, edge_rel)
    valid = agree & ~st & ~tgt_edge & (A_tgt >= a_min) & back_ok
    rgb = torch.where(valid[None], rgb_all, torch.zeros_like(rgb_all))
    n = float(Ht * Wt)
    info = {"valid": float(valid.sum()) / n, "splat_filled": float(filled.sum()) / n,
            "crack_filled": float(crack.sum()) / n, "depth_agree": float(agree.sum()) / n,
            "stretched": float((cover & st).sum()) / n, "target_depth_edges": float(tgt_edge.sum()) / n,
            "outside_key_frustum": float(((D_tgt > 0) & ~in_src).sum()) / n,
            "backward_occluded": float((in_src & ~back_ok).sum()) / n,
            "low_alpha": float((A_tgt < a_min).sum()) / n}
    if return_maps:
        info["seen"] = float(back_ok.sum()) / n
        return rgb, valid, info, {"z": torch.where(cover, zf, torch.full_like(zf, float("inf"))), "seen": back_ok,
                                  "rgb_seen": torch.where(back_ok[None], rgb_all, torch.zeros_like(rgb_all))}
    return rgb, valid, info


# ====================================================================== multi-source warp (S3 chained arcs)
def combine_sources(rgbs, valids, zs, z_tol_rel=0.05):
    """Per target pixel, one of several warped sources (lists in PRIORITY order, best first): z-buffer first (only
    sources whose splat depth is within z_tol_rel of the nearest VALID splat of any source take part: a source whose
    surface lies behind another source's surface there is occluded), then the first of them in priority order.
    z_tol_rel must be >= the validity tolerance of warp_key (2% + the 1-px slack): two valid splats of one surface
    differ by up to that (CPU toy: 1% made the second source win on key-valid pixels).
    rgbs: (3, H, W) each; valids: (H, W) bool; zs: (H, W) splat depth (inf = none). Returns (rgb (3, H, W),
    valid (H, W) bool = some source valid, src (H, W) int64 = chosen list index, -1 = none)."""
    S = len(rgbs)
    if S == 0:
        raise ValueError("combine_sources: no sources")
    inf = float("inf")
    Z = torch.stack([torch.where(v.bool(), z.float(), torch.full_like(z.float(), inf)) for v, z in zip(valids, zs)])
    zmin = Z.min(0).values
    front = torch.isfinite(Z) & (Z <= zmin * (1 + z_tol_rel))
    rank = torch.arange(S, device=Z.device).view(S, 1, 1).expand_as(Z)
    first = torch.where(front, rank, torch.full_like(rank, S)).min(0).values
    valid = first < S
    rgb = torch.zeros_like(rgbs[0].float())
    for i in range(S):
        rgb = torch.where((first == i)[None], rgbs[i].float(), rgb)
    return rgb, valid, torch.where(valid, first, torch.full_like(first, -1))


def warp_multi(sources, D_tgt, A_tgt, tgt_view, order=None, z_tol_rel=0.05, seen_colour=False, **warp_kw):
    """Multi-source K (S3 chained arc): every source {"rgb" (3, Hs, Ws), "D" (Hs, Ws) its depth, "view", optional
    "valid" (Hs, Ws) usable source pixels, "name"} is warped into the target (warp_key: z-buffer, depth agreement with
    D_tgt, stretch, backward check), then combine_sources picks per pixel: z-buffer, then priority = `order` (indices
    into sources, best first; default the list order; S3: the key first, then the sources nearest the target).
    Returns (rgb, valid, src (H, W) int64 index into `sources`, -1 = none, info); info["seen_map"] (H, W) bool = OR
    over the sources of warp_key's "seen" map (some earlier image sees the pixel's point). seen_colour (S3
    --seen_colour edited): also info["seen_rgb"] (3, H, W) = the backward-sampled colour (backward_sample) of the
    FIRST source in priority order that sees the pixel (0 where none) and info["seen_src"] (H, W) int64 = that
    source's index into `sources` (-1 = none); every source that sees a point sees it at the target's depth, so the
    z-buffer has no say there. One source = warp_key exactly."""
    order = list(range(len(sources))) if order is None else list(order)
    rgbs, valids, zs, per = [], [], [], []
    seen = torch.zeros(D_tgt.shape, dtype=torch.bool, device=D_tgt.device)
    if seen_colour:
        seen_rgb = torch.zeros((3,) + tuple(D_tgt.shape), device=D_tgt.device)
        seen_src = torch.full(D_tgt.shape, -1, dtype=torch.int64, device=D_tgt.device)
    for i in order:
        s = sources[i]
        rgb, val, inf_, mp = warp_key(s["rgb"], s["D"], s["view"], D_tgt, A_tgt, tgt_view, valid_src=s.get("valid"),
                                      return_maps=True, **warp_kw)
        rgbs.append(rgb)
        valids.append(val)
        zs.append(mp["z"])
        if seen_colour:
            new = mp["seen"].bool() & ~seen
            seen_rgb = torch.where(new[None], mp["rgb_seen"].float(), seen_rgb)
            seen_src = torch.where(new, torch.full_like(seen_src, i), seen_src)
        seen |= mp["seen"].bool()
        per.append(inf_["valid"])
    rgb, valid, pos = combine_sources(rgbs, valids, zs, z_tol_rel)
    src = torch.full_like(pos, -1)
    for p, i in enumerate(order):
        src = torch.where(pos == p, torch.full_like(src, i), src)
    n = float(valid.numel())
    info = {"valid": float(valid.sum()) / n, "sources": len(order),
            "chosen_share": {sources[i].get("name", str(i)): float((src == i).sum()) / n for i in order
                             if bool((src == i).any())},
            "valid_share_per_source": {sources[i].get("name", str(i)): v for i, v in zip(order, per)},
            "seen": float(seen.sum()) / n}
    info["seen_map"] = seen
    if seen_colour:
        info["seen_rgb"], info["seen_src"] = seen_rgb, seen_src
    return rgb, valid, src, info


def warp_classes(valid, alpha, ring_px=8, hole_px=16, k_alpha=0.5):
    """K/G/B of a warp-K frame: K = valid (alpha >= k_alpha), G = not valid, B = the ring_px ring of K around G;
    holes / specks up to hole_px handled as kgb_classes (cov = valid as 0 / 1)."""
    return kgb_classes(valid.float(), alpha, 0.9, k_alpha, 0.1, ring_px, hole_px)


# ====================================================================== fail-fast gate (S2b, before VACE)
def mask_gate(per_frame, last, k1_min=0.5, g_band=(0.01, 0.60)):
    """per_frame: list of {"K", "G", ...} class shares per arc frame. Pass when frame 1's K share >= k1_min and the
    G share of frame `last` lies in g_band. Returns (ok, info)."""
    k1 = float(per_frame[1]["K"]) if len(per_frame) > 1 else 0.0
    gl = float(per_frame[last]["G"])
    reasons = []
    if k1 < k1_min:
        reasons.append(f"K share at frame 1 {100 * k1:.1f}% < {100 * k1_min:.0f}%")
    if not (g_band[0] <= gl <= g_band[1]):
        reasons.append(f"G share at frame {last} {100 * gl:.1f}% outside [{100 * g_band[0]:.0f}%, "
                       f"{100 * g_band[1]:.0f}%]")
    return not reasons, {"k_share_frame1": k1, "g_share_last": gl, "last": int(last), "k1_min": k1_min,
                         "g_band": list(g_band), "pass": not reasons, "reasons": reasons}


# ====================================================================== metrics
def psnr_on(x, y, mask=None):
    """PSNR (dB) of two (3, H, W) images in [0, 1] over mask pixels (all when None); None on an empty mask."""
    d = (x.float() - y.float()) ** 2
    if mask is not None:
        mask = mask.bool()
        if not bool(mask.any()):
            return None
        d = d[:, mask]
    mse = float(d.mean())
    return 10 * math.log10(1.0 / max(mse, 1e-12))


def sq_err_sum(x, y, mask):
    """(sum of squared differences over mask pixels and channels, count) for pooled PSNR."""
    mask = mask.bool()
    return float(((x.float() - y.float()) ** 2)[:, mask].sum()), int(mask.sum()) * x.shape[0]


def seam_ratios(edit, ref, band=None):
    """Consecutive-frame change of an edited sequence over that of a reference sequence (vace_edit.py orbit_stats):
    r_i = mean|e_{i+1} - e_i| / mean|r_{i+1} - r_i| (over band_i | band_{i+1} pixels when band is given). edit, ref:
    lists of (3, H, W); band: list of (H, W) bool or None. Returns the list of r_i (None where the band is empty)."""
    out = []
    for i in range(len(edit) - 1):
        de = (edit[i + 1].float() - edit[i].float()).abs()
        dr = (ref[i + 1].float() - ref[i].float()).abs()
        if band is not None:
            m = band[i].bool() | band[i + 1].bool()
            if not bool(m.any()):
                out.append(None)
                continue
            de, dr = de[:, m], dr[:, m]
        out.append(float(de.mean()) / max(float(dr.mean()), 1e-6))
    return out


# ====================================================================== request files (GW -> qwenedit / artifixer)
def check_live_image(img, path, min_mean=2.0, min_std=2.0):
    """Fail-fast guard before an image reaches a model (Qwen / VACE / MoGe): refuse a black / constant image, mean
    or std below the bars on the 0-255 scale. img: a torch tensor in [0, 1] ((3, H, W) or (H, W)), or a numpy array /
    PIL image on 0-255. Raises ValueError naming `path`. Added after G3 it1 attempt 1, where a zero stand-in
    (vse_geom.scaled_camera's zero original_image) reached Qwen as "K1's photo" and the edit regenerated K0's view
    (K0 forgetting -21 dB)."""
    if torch.is_tensor(img):
        x = img.detach().float().cpu() * 255.0
    else:
        x = torch.from_numpy(np.asarray(img).astype(np.float32))
    mean, std = float(x.mean()), float(x.std())
    if mean < min_mean or std < min_std:
        raise ValueError(f"[check_live_image] {path}: black / constant image (mean {mean:.3f}, std {std:.3f} on the "
                         f"0-255 scale, bars {min_mean} / {min_std}); a black / constant image must never reach a "
                         f"model")


def write_request(path, kind, obj):
    """JSON request for another env: {"kind", "version", ...obj}. Paths inside should be absolute."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    d = {"kind": kind, "version": REQUEST_VERSION, **obj}
    with open(path, "w") as f:
        json.dump(d, f, indent=1)
    return d


def read_request(path, kind):
    with open(path) as f:
        d = json.load(f)
    if d.get("kind") != kind or d.get("version") != REQUEST_VERSION:
        raise ValueError(f"{path}: expected a {kind} request v{REQUEST_VERSION}, got {d.get('kind')} v{d.get('version')}")
    return d


def vace_request(frames, kept, width, height, rgb_dir, mask_dir, depth_dir, keyframe, hole, out_dir, accepted,
                 temporal=4):
    """Request of the per-pixel VACE step (vace_edit.py pixels): files <dir>/%05d.png (rgb, mask: L, 255 =
    generate), <depth_dir>/%05d.npy (teacher depth, for hole = depth), all absolute with symlinks resolved (a job run
    from a snapshot copy whose output/ links to the repo writes repo paths, valid after the snapshot is gone)."""
    if (frames - 1) % temporal:
        raise ValueError(f"{frames} frames: VACE needs {temporal}k + 1")
    if width % 16 or height % 16:
        raise ValueError(f"{width}x{height}: VACE needs multiples of 16")
    if hole not in ("grey", "depth"):
        raise ValueError(f"hole {hole!r}: grey | depth")
    ab = os.path.realpath
    return {"frames": int(frames), "kept": int(kept), "width": int(width), "height": int(height),
            "rgb_dir": ab(rgb_dir), "mask_dir": ab(mask_dir), "depth_dir": ab(depth_dir), "keyframe": ab(keyframe),
            "hole": hole, "out_dir": ab(out_dir), "accepted": [int(k) for k in accepted],
            "latent_sample_frames": latent_sample_frames(frames, temporal)}


def gen_weight_map(cls, seen=None, U=None, D_hat=None, w_b=0.25, w_k=0.25, w_seen=None, seen_colour="anchor"):
    """L_gen weight of an arc target (plan section 3): K = w_k; B = w_b; G = U where a depth estimate D_hat (> 0)
    exists, 1 elsewhere (U None: 1). S3 (w_seen not None): B and G pixels whose surface point an EARLIER image already
    sees (seen: warp_key / warp_multi "seen" map) get w_seen instead: their target colour is VACE's (B: the paste-back
    blend; G: generated), and the S2 key drop came partly from them (S3 diagnosis on the S2 files: of the weighted
    pull of the H+ targets on K0-visible points, B pairs carried 44% and G pairs 34%, at mean |target - I_key| 0.061
    and 0.109; K pairs 23% at 0.005; review: the seen map covers ~99% of the B pull but only ~15% of the G pull, the
    rest is on G pixels at K / B borders). w_seen None = the S2 weights. seen_colour "edited" (S3 --seen_colour):
    the seen B / G pixels carry the edited colour a source shows there (backward_sample), not VACE's, so they get
    w_k as K pixels do (w_seen, which is for VACE colour, then applies to no pixel). Returns (H, W) float32."""
    if seen_colour not in ("anchor", "edited"):
        raise ValueError(f"seen_colour {seen_colour!r}: anchor | edited")
    G, B, K = cls == G_CLS, cls == B_CLS, cls == K_CLS
    if U is None:
        u = torch.ones(cls.shape, dtype=torch.float32, device=cls.device)
    else:
        u = (torch.where(D_hat > 0, U, torch.ones_like(U)) if D_hat is not None else U).float()
    w = torch.where(G, u, torch.zeros_like(u)) + float(w_b) * B.float() + float(w_k) * K.float()
    ws = float(w_k) if seen_colour == "edited" else w_seen
    if ws is not None and seen is not None:
        w = torch.where(seen.bool().to(cls.device) & (G | B), torch.full_like(w, float(ws)), w)
    return w


def moge_request(items, done):
    """Request of the MoGe step (vse_moge.py): items = [{"image", "out" (.npy), "fov_x_deg"}], done = marker JSON.
    Paths absolute with symlinks resolved (as vace_request)."""
    out = []
    for it in items:
        if not {"image", "out", "fov_x_deg"} <= set(it):
            raise ValueError(f"moge item needs image, out, fov_x_deg: {it}")
        out.append({"image": os.path.realpath(it["image"]), "out": os.path.realpath(it["out"]),
                    "fov_x_deg": float(it["fov_x_deg"])})
    return {"items": out, "done": os.path.realpath(done)}
