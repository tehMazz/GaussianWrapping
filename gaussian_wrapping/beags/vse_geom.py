"""Geometry prior of a VSE finetune: the ORIGINAL GW model is a free-space teacher (docs/vse/VSE_PLAN.md sections 2-4).

    from beags.vse_geom import (TeacherCache, SupportGrid, fs_loss, far_loss, front_loss, veto_mask, probe_gate,
                                probe_agreement, render_geom, scaled_camera, make_camera)
    teacher = TeacherCache()
    for cam in train_cams + probe_cams:               # once, before any update, no grad
        teacher.add(cam, g_orig, pipe, kind="train" | "probe")
    teacher.set_support(S)                             # S: SupportGrid (edit support) -> per-view mask + entry depth
    t = teacher.get(cam.image_name, "cuda")            # D0, A0, N0, s_mask, s_enter on the GPU
    out = render_geom(cam, g, pipe)                    # differentiable D, A, N (+ rgb)
    loss = 0.5 * fs_loss(out["D"], t["D0"], t["A0"], t["s_mask"], s_enter=t["s_enter"])[0]
    loss += 0.5 * front_loss(g.get_xyz, g.get_opacity[:, 0], views, D0mins, A0s, exempt=S.contains(g.get_xyz))[0]
    prune |= veto_mask(g.get_xyz, views, D0mins, A0s, exempt=...)

Pieces (all depths are camera z, in COLMAP units; 4.03 units ~ 1 m on kitchen, MoGe scale, unverified):
  View            pinhole of a camera (x_cam = x @ R + t, pixel = floor(x/z * f + W/2), the free_space.py convention).
  TeacherCache    D0 (median depth, 0 where A0 < 0.5), A0 (alpha), N0 (facing camera-space normal) of the original model,
                  rendered once per camera and kept on the CPU; optional GPU mirror of D0min/A0 for the per-centre terms.
  probe_gate      plan step 0.4: reject a probe whose min D0 < 0.1 r or whose coverage is outside [0.5, 1.0] (the plan's
                  upper bound 0.98 rejected all 32 kitchen probes: an enclosed 360 scene covers every probe pixel, 1.00).
  probe_agreement reprojects a probe's D0 into nearby training views: share of testable pixels that agree (weight).
  fs_loss         L_fs per pixel: outside S relu(D0 - tau_add - D)/D0 + 0.25 relu(D - D0 - tau_rm)/D0; inside S two-sided
                  to a depth estimate D_S (tolerance), or one-sided against the S entry depth / a cap without one.
  alpha_deficit   hole term: mean relu(A0 - 0.05 - A) where A0 > 0.5 outside S (fs_loss skips pixels with D = 0, so
                  without it a surface that vanished is never pulled back).
  far_loss        L_far on probes: w_p * (L_fs + 0.5 relu(A - A0 - 0.05) + 0.5 alpha_deficit + 0.1 L_order), L_order =
                  GW's compute_depth_order_loss (regularization/depth/depth_order.py) with D0 as the prior depth
                  (pairs with a pixel or its shifted partner inside S or teacher-invalid are dropped).
  normal_teacher_loss  1 - <N, N0> where A0 > 0.5 outside S (plan L_n, teacher target outside Cg u S).
  depth_target_loss    L_d (plan section 3): mean over the target pixels of U |D - D_hat| / D_hat.
  smooth_noise / simulate_mono_depth / depth_edit_mask  S1b stand-in for differential MoGe (plan step 1.1 / step 6):
                  D_hat = D0 + (1 + eps_s)(D_gt - D0) + sigma D_gt n (n: unit-std blurred white noise), supervised where
                  the edit moved the surface (|D_gt - D0| > thresh) or inside the S projection.
  reproject_consistency  U = exp(-|z_j - D_j(u_j)| / (tol z_j)) against neighbouring frames (plan step 6, U_G).
  seen_by         per pixel: is its surface point visible in any of a set of views (S1b: edit pixels the targets saw).
  edit_aware_depth  D0 -> min(D0, D_anc) where an edited view sees the anchor's surface (S3 X1 teacher, --x1_teacher).
  front_loss      L_front: mean over (row, view) of sigma(o_i) relu(D0min(u_i) - tau_add - z_i)/D0min(u_i), centres only
                  (catches faint fog that the median depth never sees). D0min = k x k min-pool of D0, so a centre on a
                  silhouette is compared with the nearby foreground, not with the background behind the edge.
  veto_mask       prune veto: centre in front of D0min - tau_add in >= 2 views with A0 > 0.5 (outside S).
  extent_front_counts  the same test on the centre and centre +- k s_j e_j along the 2 largest axes (extent_points):
                  needles / tilted discs whose centre is on the surface but whose body reaches into free space (S3).
  tolerant_rel_err / depth_discontinuity / within_px / outlier_breakdown  S1b unchanged-region metric: depth error
                  that tolerates a 1 px silhouette shift, D0 discontinuities, pixel distance to the edit, and the
                  outlier breakdown by sign / distance / discontinuity / label / A0.
  SupportGrid     S as a dense boolean voxel grid (box around the edit); contains(x), ray_mask(view, D0) -> per-pixel
                  mask + depth where the pixel ray first enters S; from_points (given S, S1b), from_votes (>= k sources).
  free_grid_from_teacher / free_loss  hollow/free_space.py's march_free_space on the cached D0 (bounds around the edit),
                  minus S; free_loss = mean o'G(x) [x in free] over sampled free rows (the lambda_free term only).
  render_geom, depth_normal_loss, make_camera, scaled_camera  GPU helpers (render_ours, train.py's DN term).

Everything above render_geom is pure torch and runs on the CPU (tests/test_vse.py).
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

TAU_ADD = 0.08        # units: ~2 cm at 4.03 units/m (plan section 3)
TAU_RM_REL = 0.01     # x D0
W_BACK = 0.25         # weight of the "surface went behind D0" side of L_fs
A0_MIN = 0.5          # teacher pixels with A0 <= this carry no depth evidence
KITCHEN_UNITS_PER_M = 4.03  # median MoGe scale on kitchen (output/recon/mono_prior/.../stats.json, CV 0.156): unverified


# ====================================================================== camera geometry (pure)
@dataclass
class View:
    """Pinhole camera: x_cam = x @ R + t (row vectors, R = GW Camera.R = c2w rotation), pixel (col, row) =
    floor(x/z * fx + W/2), floor(y/z * fy + H/2) (hollow/free_space.py and the rasterizer's pixel centres)."""
    R: torch.Tensor   # (3, 3)
    t: torch.Tensor   # (3,)
    fx: float
    fy: float
    W: int
    H: int
    name: str = ""

    @classmethod
    def from_w2c(cls, w2c, fovx, fovy, W, H, name="", device="cpu"):
        w2c = torch.as_tensor(np.asarray(w2c), dtype=torch.float32, device=device)
        return cls(w2c[:3, :3].T.contiguous(), w2c[:3, 3].clone(), W / (2 * math.tan(fovx / 2)),
                   H / (2 * math.tan(fovy / 2)), int(W), int(H), name)

    @classmethod
    def from_camera(cls, cam, device="cpu"):
        W, H = int(cam.image_width), int(cam.image_height)
        return cls(torch.as_tensor(np.asarray(cam.R), dtype=torch.float32, device=device),
                   torch.as_tensor(np.asarray(cam.T), dtype=torch.float32, device=device),
                   W / (2 * math.tan(cam.FoVx / 2)), H / (2 * math.tan(cam.FoVy / 2)), W, H, cam.image_name)

    def to(self, device):
        return View(self.R.to(device), self.t.to(device), self.fx, self.fy, self.W, self.H, self.name)

    @property
    def centre(self):
        return -self.t @ self.R.T

    @property
    def forward(self):
        """World direction of the optical axis (camera +z)."""
        return self.R[:, 2]


def project(view, x):
    """(N, 3) world points -> (col, row) int64 pixel, z (N,), inside (N,) bool (in the image and z > 1e-6)."""
    p = x @ view.R.to(x) + view.t.to(x)
    z = p[:, 2]
    zc = z.clamp_min(1e-6)
    col = torch.floor(p[:, 0] / zc * view.fx + view.W / 2).long()
    row = torch.floor(p[:, 1] / zc * view.fy + view.H / 2).long()
    inside = (z > 1e-6) & (col >= 0) & (col < view.W) & (row >= 0) & (row < view.H)
    return col, row, z, inside


def pixel_rays(view, device="cpu"):
    """(H, W, 3) world direction per pixel centre, scaled so that the camera-z of origin + s * d is s; and the origin."""
    j = (torch.arange(view.W, device=device, dtype=torch.float32) + 0.5 - view.W / 2) / view.fx
    i = (torch.arange(view.H, device=device, dtype=torch.float32) + 0.5 - view.H / 2) / view.fy
    d_cam = torch.stack([j[None, :].expand(view.H, -1), i[:, None].expand(-1, view.W),
                         torch.ones(view.H, view.W, device=device)], -1)
    return d_cam @ view.R.to(device).T, view.centre.to(device)


def backproject(view, D, stride=1):
    """World points (M, 3) and their (row, col) of the pixels with D > 0 (every `stride`-th pixel)."""
    d, o = pixel_rays(view, D.device)
    D, d = D[::stride, ::stride], d[::stride, ::stride]
    keep = D > 0
    rows, cols = torch.nonzero(keep, as_tuple=True)
    return o + d[keep] * D[keep][:, None], rows * stride, cols * stride


def minpool_depth(D, k=5):
    """k x k minimum of the valid (> 0) depths; 0 where the window holds none. D: (H, W)."""
    if k <= 1:
        return D
    big = torch.where(D > 0, D, torch.full_like(D, float("inf")))
    m = -F.max_pool2d(-big[None, None], k, stride=1, padding=k // 2)[0, 0]
    return torch.where(torch.isinf(m), torch.zeros_like(m), m)


def facing(n_cam):
    """(3, H, W) camera-space normals flipped to face the camera (render_path_gw.facing_normal)."""
    n = F.normalize(n_cam, dim=0)
    return torch.where(n[2:3] > 0, -n, n)


# ====================================================================== per-pixel losses (pure)
def _sq(x):
    """(1, H, W) or (H, W) -> (H, W)."""
    return x[0] if x.dim() == 3 else x


def fs_loss(D, D0, A0, s_mask=None, D_S=None, sigma_S=None, s_enter=None, cap=None, tau_add=TAU_ADD,
            tau_rm_rel=TAU_RM_REL, w_back=W_BACK, a0_min=A0_MIN, two_sided_tau=None):
    """L_fs of one view. Returns (loss, stats).

    D, D0, A0: (H, W) or (1, H, W): rendered median depth (0 = no T=0.5 crossing), teacher depth (0 where A0 < 0.5),
    teacher alpha. Pixels count when A0 > a0_min, D0 > 0 and D > 0 (no depth gradient without a crossing).
      outside S:   relu(D0 - tau_add - D)/D0 + w_back relu(D - D0 - tau_rm_rel D0)/D0
                   two_sided_tau t (S1b fs2 arm): relu(|D - D0|/D0 - t) instead (both sides, equal weight)
      inside S, with a depth estimate D_S (and 2 sigma tolerance sigma_S, units or (H, W)):
                   relu(|D - D_S| - 2 sigma_S)/D_S
      inside S, without one (D_S None or 0 at the pixel): one-sided, the surface may come forward up to the depth where
                   the pixel ray enters S (s_enter, from SupportGrid.ray_mask) and at most `cap` units in front of D0:
                   relu(limit - D)/D0, limit = max(s_enter, D0 - cap) (only the bounds given; neither = no term).
    The mean runs over all valid pixels (inside and outside S)."""
    D, D0, A0 = _sq(D), _sq(D0).to(D), _sq(A0).to(D)
    valid = (A0 > a0_min) & (D0 > 0) & (D > 0)
    inS = torch.zeros_like(valid) if s_mask is None else _sq(s_mask).to(valid.device).bool()
    D0s = D0.clamp_min(1e-6)
    if two_sided_tau is None:
        out = (torch.relu(D0 - tau_add - D) + w_back * torch.relu(D - D0 - tau_rm_rel * D0)) / D0s
    else:
        out = torch.relu((D - D0).abs() / D0s - two_sided_tau)
    term = torch.where(inS, torch.zeros_like(out), out)
    has_est = torch.zeros_like(valid)
    if D_S is not None:
        D_S = _sq(D_S).to(D)
        has_est = inS & (D_S > 0)
        tol = 0.0 if sigma_S is None else 2 * (_sq(sigma_S).to(D) if torch.is_tensor(sigma_S) else float(sigma_S))
        est = torch.relu((D - D_S).abs() - tol) / D_S.clamp_min(1e-6)
        term = torch.where(has_est, est, term)
    if s_enter is not None or cap is not None:
        limit = torch.full_like(D, -float("inf"))
        if s_enter is not None:
            e = _sq(s_enter).to(D)
            limit = torch.maximum(limit, torch.where(torch.isfinite(e), e, D0))
        if cap is not None:
            limit = torch.maximum(limit, D0 - cap)
        one = torch.relu(limit - D) / D0s
        term = torch.where(inS & ~has_est, one, term)
    n = valid.sum()
    loss = (term * valid).sum() / n.clamp_min(1)
    with torch.no_grad():
        vo = valid & ~inS
        stats = {"valid": int(n), "in_S": int((valid & inS).sum()),
                 "front_viol": float(((D0 - tau_add - D) > 0)[vo].float().mean()) if vo.any() else 0.0}
    return loss, stats


def alpha_excess(A, A0, s_mask=None, margin=0.05):
    """mean over pixels outside S of relu(A - A0 - margin): mass where the teacher saw (more) empty space."""
    A, A0 = _sq(A), _sq(A0).to(_sq(A))
    keep = torch.ones_like(A, dtype=torch.bool) if s_mask is None else ~_sq(s_mask).to(A.device).bool()
    n = keep.sum()
    return (torch.relu(A - A0 - margin) * keep).sum() / n.clamp_min(1)


def alpha_deficit(A, A0, s_mask=None, margin=0.05, a0_min=A0_MIN):
    """mean over teacher-valid pixels (A0 > a0_min) outside S of relu(A0 - margin - A): holes where the teacher saw a
    surface. fs_loss skips pixels with D = 0 (no T = 0.5 crossing), so without this term nothing pulls a vanished
    surface back; it mirrors alpha_excess."""
    A, A0 = _sq(A), _sq(A0).to(_sq(A))
    keep = A0 > a0_min
    if s_mask is not None:
        keep = keep & ~_sq(s_mask).to(A.device).bool()
    n = keep.sum()
    return (torch.relu(A0 - margin - A) * keep).sum() / n.clamp_min(1)


def order_loss(D, D0, valid=None, extent=1.0, max_pixel_shift_ratio=0.05):
    """GW's ordinal depth loss (regularization/depth/depth_order.py:35) with the teacher D0 as the prior depth,
    averaged over pixels whose own and shifted partner depths are valid in both maps (and `valid`).
    The prior is zeroed outside `valid` before the shift, so a pair whose PARTNER is invalid (e.g. inside S) drops
    out as well: the edit inside S gets no order constraint from the original D0 near S boundaries."""
    from regularization.depth.depth_order import compute_depth_order_loss
    D, D0 = _sq(D), _sq(D0).to(_sq(D))
    if valid is not None:
        D0 = torch.where(_sq(valid).to(D0.device).bool(), D0, torch.zeros_like(D0))
    out = compute_depth_order_loss(D[None], D0[None], scene_extent=extent, max_pixel_shift_ratio=max_pixel_shift_ratio,
                                   reduction="none", debug=True)
    keep = (D > 0) & (D0 > 0) & (_sq(out["shifted_depth"]) > 0) & (_sq(out["shifted_prior_depth"]) > 0)
    if valid is not None:
        keep &= _sq(valid).to(keep.device).bool()
    n = keep.sum()
    return (_sq(out["depth_order_loss"]) * keep).sum() / n.clamp_min(1)


def far_loss(D, A, D0, A0, s_mask=None, weight=1.0, s_enter=None, w_alpha=0.5, w_order=0.1, extent=1.0,
             w_hole=0.5, **fs_kw):
    """L_far of one probe view: weight * (L_fs + w_alpha * alpha_excess + w_hole * alpha_deficit + w_order * L_order
    outside S). The depth-order term needs only D and D0 (no DAv2 prior), so it is included."""
    fs, stats = fs_loss(D, D0, A0, s_mask, s_enter=s_enter, **fs_kw)
    ae = alpha_excess(A, A0, s_mask)
    ad = alpha_deficit(A, A0, s_mask) if w_hole > 0 else D.sum() * 0
    valid = _sq(A0) > A0_MIN
    if s_mask is not None:
        valid = valid & ~_sq(s_mask).to(valid.device).bool()
    lo = order_loss(D, D0, valid, extent) if w_order > 0 else D.sum() * 0
    stats.update(alpha_excess=float(ae), alpha_deficit=float(ad), order=float(lo))
    return weight * (fs + w_alpha * ae + w_hole * ad + w_order * lo), stats


def normal_teacher_loss(N, N0, A0, s_mask=None, a0_min=A0_MIN):
    """mean of 1 - <N, N0> over pixels with A0 > a0_min outside S. N, N0: (3, H, W), facing the camera."""
    N, N0 = F.normalize(N, dim=0), F.normalize(N0.to(N), dim=0)
    keep = (_sq(A0).to(N) > a0_min) & (N0.abs().sum(0) > 0)
    if s_mask is not None:
        keep &= ~_sq(s_mask).to(N.device).bool()
    n = keep.sum()
    return ((1 - (N * N0).sum(0)) * keep).sum() / n.clamp_min(1)


# ====================================================================== unchanged-region evaluation (pure; S1b)
def _win_minmax(D, k):
    """k x k window (min, max) of the valid (> 0) depths of D (H, W), and whether the window holds an invalid one.
    Outside the image counts as neither valid nor invalid. min = inf / max = 0 where the window holds no valid."""
    r = k // 2
    big = torch.where(D > 0, D, torch.full_like(D, float("inf")))
    mn = -F.max_pool2d(-big[None, None], k, stride=1, padding=r)[0, 0]
    mx = F.max_pool2d(torch.where(D > 0, D, torch.zeros_like(D))[None, None], k, stride=1, padding=r)[0, 0]
    inv = F.max_pool2d((D <= 0).float()[None, None], k, stride=1, padding=r)[0, 0] > 0
    return mn, mx, inv


def tolerant_rel_err(D, D0, tol_px=1):
    """Shift-tolerant |D - D0| / D0 per pixel: the minimum over the (2 tol_px + 1)^2 window q of |D(p) - D0(q)| / D0(q)
    over valid D0(q) > 0, so a silhouette that moved by <= tol_px pixels is not an error (the plain error flips by
    the full foreground/background gap there). 1 where no valid D0 is near. A hole (D = 0, no surface) is 1 unless
    the window holds a pixel without a reference surface (D0 <= 0; image borders are replicated, not invalid): then
    the silhouette shrank by <= tol_px, the mirror of a grown silhouette, which the minimum already forgives (S1b
    review: thin parts whose alpha slips just below 0.5 next to empty space). tol_px 0: the plain error (holes 1)."""
    D, D0 = _sq(D).float(), _sq(D0).float().to(_sq(D).device)
    H, W = D.shape
    k = 2 * int(tol_px) + 1
    hole_ok = torch.zeros_like(D, dtype=torch.bool)
    if k <= 1:
        e = (D - D0).abs() / D0.clamp_min(1e-6)
        e = torch.where(D0 > 0, e, torch.full_like(e, float("inf")))
    else:
        nb = F.unfold(D0[None, None], k, padding=k // 2)[0].view(k * k, H, W)        # zero padding = invalid
        e = torch.where(nb > 0, (D[None] - nb).abs() / nb.clamp_min(1e-6), torch.full_like(nb, float("inf")))
        e = e.min(0).values
        r = k // 2
        inv = F.pad((D0 <= 0).float()[None, None], (r, r, r, r), mode="replicate")
        hole_ok = F.max_pool2d(inv, k, stride=1)[0, 0] > 0
    e = torch.where(torch.isfinite(e), e, torch.ones_like(e))
    return torch.where(D > 0, e, torch.where(hole_ok, torch.zeros_like(e), torch.ones_like(e)))


def depth_discontinuity(D0, rel=0.05, k=3):
    """Pixels whose k x k window of D0 spans more than a factor 1 + rel, or mixes valid and invalid D0: a shift of
    k // 2 pixels there can change the median depth by more than rel (|grad log D0| > log(1 + rel) per pixel)."""
    D0 = _sq(D0).float()
    mn, mx, inv = _win_minmax(D0, k)
    return (mx > (1 + rel) * mn) | (inv & (mx > 0))


def within_px(mask, r):
    """Pixels within r pixels (Chebyshev: a (2r+1)^2 square) of a True pixel of mask (H, W)."""
    m = _sq(mask).float()[None, None]
    if r <= 0:
        return m[0, 0] > 0
    m = F.max_pool2d(m, (2 * r + 1, 1), stride=1, padding=(r, 0))
    m = F.max_pool2d(m, (1, 2 * r + 1), stride=1, padding=(0, r))
    return m[0, 0] > 0


OUTLIER_BINS = {"sign": ("front", "behind", "hole"), "dist": ("le10px", "10_40px", "gt40px"),
                "disc": ("on_disc", "off_disc"), "label": ("label0", "label1", "label_other"),
                "alpha": ("A0_lt_0.9", "A0_ge_0.9")}


@torch.no_grad()
def outlier_breakdown(D, D0, A0, region, outlier, edit_region=None, labels=None, disc=None, a0_hi=0.9,
                      near_px=(10, 40)):
    """Counts per diagnostic bin of the `region` pixels (e.g. the unchanged ones) and of the `outlier` pixels among
    them: {category: {bin: [n_outlier, n_region]}} (categories and bins: OUTLIER_BINS).
      sign   front: 0 < D < D0 (a surface came forward), behind: D >= D0, hole: D = 0 (no T = 0.5 crossing)
      dist   Chebyshev pixel distance to edit_region (<= near_px[0], <= near_px[1], farther; none given: farther)
      disc   on a D0 depth discontinuity (`disc`, depth_discontinuity) or not
      label  teacher object label per pixel (0, 1, anything else incl. mixed / unknown); labels None: no category
      alpha  teacher alpha A0 < a0_hi or not"""
    D, D0, A0 = _sq(D), _sq(D0).to(_sq(D)), _sq(A0).to(_sq(D))
    reg = _sq(region).to(D.device).bool()
    out = _sq(outlier).to(D.device).bool() & reg
    bins = {"sign": [(D > 0) & (D < D0), (D > 0) & (D >= D0), D <= 0]}
    if edit_region is not None and _sq(edit_region).any():
        n1, n2 = within_px(edit_region, near_px[0]), within_px(edit_region, near_px[1])
        bins["dist"] = [n1, n2 & ~n1, ~n2]
    else:
        far = torch.ones_like(reg)
        bins["dist"] = [~far, ~far, far]
    dc = torch.zeros_like(reg) if disc is None else _sq(disc).to(D.device).bool()
    bins["disc"] = [dc, ~dc]
    if labels is not None:
        lb = _sq(labels).to(D.device)
        bins["label"] = [lb == 0, lb == 1, (lb != 0) & (lb != 1)]
    lo = A0 < a0_hi
    bins["alpha"] = [lo, ~lo]
    return {cat: {name: [int((out & m).sum()), int((reg & m).sum())] for name, m in zip(OUTLIER_BINS[cat], ms)}
            for cat, ms in bins.items()}


def add_breakdown(acc, counts):
    """Sum outlier_breakdown counts into acc (in place; returns acc)."""
    for cat, bins in counts.items():
        a = acc.setdefault(cat, {})
        for name, (no, nr) in bins.items():
            x = a.setdefault(name, [0, 0])
            x[0] += no
            x[1] += nr
    return acc


def breakdown_shares(counts):
    """{category: {bin: {"share": share of the outliers in the bin, "rate": outlier rate of the bin's pixels,
    "base": share of the region's pixels in the bin}}} (None where the denominator is 0) + "n_outlier", "n_region"."""
    res, n_out, n_reg = {}, None, None
    for cat, bins in counts.items():
        to = sum(v[0] for v in bins.values())
        tr = sum(v[1] for v in bins.values())
        n_out, n_reg = (to, tr) if n_out is None else (n_out, n_reg)
        res[cat] = {name: {"share": no / to if to else None, "rate": no / nr if nr else None,
                           "base": nr / tr if tr else None} for name, (no, nr) in bins.items()}
    res["n_outlier"], res["n_region"] = n_out or 0, n_reg or 0
    return res


# ====================================================================== edit depth target L_d (pure)
def depth_target_loss(D, D_hat, mask, U=None):
    """L_d of one view (plan section 3, mono_prior.py:139-145 form): U-weighted mean over the target pixels (mask,
    D_hat > 0 and D > 0: no depth gradient without a T = 0.5 crossing) of |D - D_hat| / D_hat. U: (H, W) weight
    (None = 1). The mean is over sum(U), not the pixel count: U only shifts weight between pixels, the total stays
    lambda_d (a uniformly low U, e.g. 0.25 from 1% depth noise against a 1% tolerance, must not cut L_d 4x; S1b
    review). sum(U) is clamped at 1 (fewer than one pixel's worth of weight is down-weighted). Returns (loss, stats)."""
    D, D_hat = _sq(D), _sq(D_hat).to(_sq(D))
    keep = _sq(mask).to(D.device).bool() & (D_hat > 0) & (D > 0)
    w = torch.ones_like(D) if U is None else _sq(U).to(D)
    rel = (D - D_hat).abs() / D_hat.clamp_min(1e-6)
    n = keep.sum()
    wsum = (w * keep).sum()
    loss = (w * rel * keep).sum() / wsum.clamp_min(1.0)
    with torch.no_grad():
        stats = {"px": int(n), "u_sum": float(wsum), "median_rel": float(rel[keep].median()) if n > 0 else None}
    return loss, stats


def smooth_noise(H, W, blur_px, generator=None):
    """(H, W) spatially smooth noise with zero mean and unit std: white noise blurred by a Gaussian of std blur_px
    pixels (separable, reflect padding; blur_px <= 0: white). Deterministic for a seeded CPU generator."""
    n = torch.randn(1, 1, H, W, generator=generator)
    if blur_px > 0:
        r = int(math.ceil(3 * blur_px))
        x = torch.arange(-r, r + 1, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / blur_px) ** 2)
        k = k / k.sum()
        ph, pw = min(r, H - 1), min(r, W - 1)
        n = F.conv2d(F.pad(n, (pw, pw, 0, 0), mode="reflect"), k[r - pw:r + pw + 1].view(1, 1, 1, -1))
        n = F.conv2d(F.pad(n, (0, 0, ph, ph), mode="reflect"), k[r - ph:r + ph + 1].view(1, 1, -1, 1))
    n = n[0, 0]
    return (n - n.mean()) / n.std().clamp_min(1e-12)


def simulate_mono_depth(D0, D_gt, eps_s=0.0, sigma_rel=0.0, noise=None):
    """Simulated differential mono depth (S1b stand-in for MoGe, plan step 1.1): D_hat = D0 + (1 + eps_s)(D_gt - D0)
    + sigma_rel D_gt noise, where D0 > 0 and D_gt > 0 (0 elsewhere). eps_s: scale error of the depth change ΔD;
    noise: (H, W) unit-std field (smooth_noise), needed when sigma_rel > 0."""
    D0, D_gt = _sq(D0).float(), _sq(D_gt).float().to(_sq(D0).device)
    valid = (D0 > 0) & (D_gt > 0)
    Dh = D0 + (1.0 + eps_s) * (D_gt - D0)
    if sigma_rel > 0:
        if noise is None:
            raise ValueError("simulate_mono_depth: sigma_rel > 0 needs a noise field")
        Dh = Dh + sigma_rel * D_gt * _sq(noise).to(Dh)
    return torch.where(valid, Dh.clamp_min(1e-3), torch.zeros_like(Dh))


def depth_edit_mask(D0, D_gt, s_mask=None, thresh=0.02):
    """Pixels that carry the edit depth target: the edit moved the surface (|D_gt - D0| > thresh units) or the pixel
    ray meets S (s_mask), where both depths exist."""
    D0, D_gt = _sq(D0), _sq(D_gt).to(_sq(D0))
    m = (D_gt - D0).abs() > thresh
    if s_mask is not None:
        m = m | _sq(s_mask).to(m.device).bool()
    return m & (D0 > 0) & (D_gt > 0)


@torch.no_grad()
def seed_points(view, D_hat, D_ref, mask, rgb, stride=2, gap=0.05, rel_gap=0.0):
    """Seed-from-depth (anchor_semantics.md: "monocular depth seeds new Gaussian centres"): every `stride`-th pixel of
    mask where the depth target comes in front of the current surface by more than gap + rel_gap D_hat units
    (rel_gap: keeps depth noise from seeding a floater layer; S1b uses 3 sigma_rel), or where D_ref = 0, is
    back-projected to D_hat. Densify clones / splits stay in their parent's plane, so mass above the
    table (the S1b cube) is otherwise reachable only by moving table Gaussians up to ~1 unit along the rays.
    rgb: (3, H, W) target colour. Returns (points (M, 3), colours (M, 3), spacing (M,): world size of `stride` pixels
    at D_hat)."""
    Dh = _sq(D_hat).float()
    Dr = _sq(D_ref).float().to(Dh.device)
    m = _sq(mask).to(Dh.device).bool() & (Dh > 0) & ((Dr <= 0) | (Dh < Dr - gap - rel_gap * Dh))
    x, rows, cols = backproject(view, torch.where(m, Dh, torch.zeros_like(Dh)), stride)
    col = rgb.float().to(Dh.device)[:, rows, cols].T                     # (3, H, W): not _sq (it takes channel 0)
    spacing = Dh[rows, cols] * stride / view.fx
    return x, col.clamp(0, 1), spacing


@torch.no_grad()
def reproject_consistency(D_i, view_i, D_js, view_js, tol_rel=0.01, occl_rel=0.05):
    """U per pixel of view i (plan step 6, U_G): the pixel's point (from D_i) is projected into each neighbour j;
    r_j = |z_j - D_j(u_j)| / (tol_rel z_j) where testable (inside j, D_j > 0, and not hidden behind j's surface:
    z_j <= (1 + occl_rel) D_j). U = exp(-min_j r_j); 1 where no neighbour can test the pixel, 0 where D_i = 0.
    Returns (U (H, W), tested (H, W) bool)."""
    D_i = _sq(D_i).float()
    H, W = D_i.shape
    x, rows, cols = backproject(view_i, D_i)
    best = torch.full((x.shape[0],), float("inf"), device=D_i.device)
    tested = torch.zeros(x.shape[0], dtype=torch.bool, device=D_i.device)
    for D_j, vj in zip(D_js, view_js):
        col, row, z, inside = project(vj, x)
        d = _sq(D_j).float().to(D_i.device)
        dj = torch.zeros_like(z)
        dj[inside] = d[row[inside], col[inside]]
        ok = inside & (dj > 0) & (z <= (1 + occl_rel) * dj)
        r = (z - dj).abs() / (tol_rel * z.clamp_min(1e-6))
        best = torch.where(ok, torch.minimum(best, r), best)
        tested |= ok
    u = torch.where(tested, torch.exp(-best), torch.ones_like(best))
    U = torch.zeros(H, W, device=D_i.device)
    T = torch.zeros(H, W, dtype=torch.bool, device=D_i.device)
    U[rows, cols] = u
    T[rows, cols] = tested
    return U, T


@torch.no_grad()
def seen_by(view, D, mask, views_t, D_ts, tol_rel=0.02):
    """(H, W) bool: mask pixels whose surface point (from D) is visible in at least one of views_t (inside the image,
    |z - D_t(u)| <= tol_rel D_t(u)). S1b: the edited pixels of a held-out view that some target frame showed."""
    D = _sq(D).float()
    Dm = torch.where(_sq(mask).to(D.device).bool(), D, torch.zeros_like(D))
    x, rows, cols = backproject(view, Dm)
    seen = torch.zeros(x.shape[0], dtype=torch.bool, device=D.device)
    for vt, Dt in zip(views_t, D_ts):
        col, row, z, inside = project(vt, x)
        d = _sq(Dt).float().to(D.device)
        dt = torch.zeros_like(z)
        dt[inside] = d[row[inside], col[inside]]
        seen |= inside & (dt > 0) & ((z - dt).abs() <= tol_rel * dt)
    out = torch.zeros_like(Dm, dtype=torch.bool)
    out[rows, cols] = seen
    return out


def edit_aware_depth(view, D0, D_anc, views_e, D_es, tol_rel=0.02):
    """Free-space teacher depth of one (training) view for an edit: D0, replaced by min(D0, D_anc) on the pixels where
    the anchor model's surface point (from its depth D_anc at this view) is seen by an edited view (seen_by against
    views_e / D_es: the key K0 and the accepted targets with the anchor's depth there) and D0, D_anc > 0. Elsewhere
    (no edited image sees the point, or the views disagree) the original D0 stays the teacher. Never deeper than D0,
    so a front test against it (front_counts / extent_front_counts, after the same min-pool) flags a subset of what
    D0 flags: material an edit legitimately added in front of D0 (snow on the table) is no longer free space where an
    edited image shows it. Returns (D_teach (H, W), seen (H, W) bool)."""
    D0, D_anc = _sq(D0).float(), _sq(D_anc).float().to(_sq(D0).device)
    both = (D0 > 0) & (D_anc > 0)
    if not views_e or not bool(both.any()):
        return D0.clone(), torch.zeros_like(both)
    seen = seen_by(view, D_anc, both, views_e, D_es, tol_rel) & both
    return torch.where(seen, torch.minimum(D0, D_anc), D0), seen


# ====================================================================== per-centre terms (pure)
def front_terms(xyz, view, D0min, A0, s_mask=None, tau_add=TAU_ADD, a0_min=A0_MIN):
    """Per row: (viol, valid). viol_i = relu(D0min(u_i) - tau_add - z_i) / D0min(u_i) where valid (centre projects into
    the image at a pixel with A0 > a0_min, D0min > 0, outside the per-pixel S mask), else 0. Differentiable in xyz."""
    col, row, z, inside = project(view, xyz)
    W = view.W
    idx = (row.clamp(0, view.H - 1) * W + col.clamp(0, W - 1))
    d0 = D0min.reshape(-1).to(xyz)[idx]
    a0 = A0.reshape(-1).to(xyz)[idx]
    valid = inside & (d0 > 0) & (a0 > a0_min)
    if s_mask is not None:
        valid &= ~s_mask.reshape(-1).to(xyz.device).bool()[idx]
    viol = torch.relu(d0 - tau_add - z) / d0.clamp_min(1e-6)
    return torch.where(valid, viol, torch.zeros_like(viol)), valid


def front_loss(xyz, opacity, views, D0mins, A0s, s_masks=None, exempt=None, tau_add=TAU_ADD, norm="violators"):
    """L_front over several views. opacity: (N,) activated (sigma(o_i)); exempt: (N,) rows left out (inside S, locked,
    teacher-accepted). norm = "violators": sum / number of violating (row, view) pairs (a per-floater mean, so the
    term does not vanish on a 1M-row model); "valid": sum / number of valid pairs (the plan's mean over rows).
    Returns (loss, number of violating pairs)."""
    total = xyz.sum() * 0
    n_viol, n_valid = 0, 0
    for k, (view, d0m, a0) in enumerate(zip(views, D0mins, A0s)):
        viol, valid = front_terms(xyz, view, d0m, a0, None if s_masks is None else s_masks[k], tau_add)
        if exempt is not None:
            viol = torch.where(exempt, torch.zeros_like(viol), viol)
            valid = valid & ~exempt
        total = total + (opacity * viol).sum()
        n_viol += int((viol > 0).sum())
        n_valid += int(valid.sum())
    denom = n_viol if norm == "violators" else n_valid
    return total / max(denom, 1), n_viol


@torch.no_grad()
def front_counts(xyz, views, D0mins, A0s, s_masks=None, exempt=None, tau_add=TAU_ADD, chunk=1 << 22):
    """(N,) int: in how many views the centre lies in front of D0min - tau_add (valid pixels, outside S)."""
    n = xyz.shape[0]
    count = torch.zeros(n, dtype=torch.int32, device=xyz.device)
    for k, (view, d0m, a0) in enumerate(zip(views, D0mins, A0s)):
        sm = None if s_masks is None else s_masks[k]
        for s in range(0, n, chunk):
            viol, _ = front_terms(xyz[s:s + chunk], view, d0m, a0, sm, tau_add)
            count[s:s + chunk] += (viol > 0).int()
    if exempt is not None:
        count[exempt] = 0
    return count


def veto_mask(xyz, views, D0mins, A0s, s_masks=None, exempt=None, tau_add=TAU_ADD, min_views=2):
    """(N,) bool prune veto: centre in front of D0min - tau_add in >= min_views views (plan: training views, A0 > 0.5,
    u outside S). Exempt rows (in S, locked, teacher-accepted) are never vetoed."""
    return front_counts(xyz, views, D0mins, A0s, s_masks, exempt, tau_add) >= min_views


def quat_to_rotmat(q):
    """(N, 4) quaternions (w, x, y, z; normalised here) -> (N, 3, 3), as utils.general_utils.build_rotation (whose
    output is CUDA-only): columns are the Gaussian's local axes in world space."""
    q = F.normalize(q.float(), dim=-1)
    r, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
                        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
                        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def extent_points(xyz, scaling, rotation, k=2.0, axes=2):
    """(N, 1 + 2 axes, 3): the centre and centre +- k s_j e_j along the `axes` largest axes of each Gaussian (scaling:
    (N, 3) activated scales, rotation: (N, 4) quaternions). A needle or a tilted disc whose centre sits on (or behind)
    the surface reaches in front of it with these points; the centre alone does not show it."""
    R = quat_to_rotmat(rotation).to(xyz)
    s, order = scaling.to(xyz).sort(dim=1)
    pts = [xyz]
    for a in range(3 - int(axes), 3):
        e = torch.gather(R, 2, order[:, None, a:a + 1].expand(-1, 3, 1))[:, :, 0] * (k * s[:, a:a + 1])
        pts += [xyz + e, xyz - e]
    return torch.stack(pts, 1)


def extent_front_counts(xyz, scaling, rotation, views, D0mins, A0s, s_masks=None, k=2.0, tau_add=TAU_ADD, axes=2,
                        chunk=1 << 20):
    """(N,) int: in how many views ANY of the row's extent_points lies in front of D0min - tau_add (A0 > 0.5, pixel
    outside the S mask): front_counts with the Gaussian's k-sigma extent instead of its centre (k = 0: the centre)."""
    n = xyz.shape[0]
    count = torch.zeros(n, dtype=torch.int32, device=xyz.device)
    if n == 0:
        return count
    for s0 in range(0, n, chunk):
        P = extent_points(xyz[s0:s0 + chunk], scaling[s0:s0 + chunk], rotation[s0:s0 + chunk], k, axes) if k > 0 \
            else xyz[s0:s0 + chunk, None]
        flat = P.reshape(-1, 3)
        for i, (view, d0m, a0) in enumerate(zip(views, D0mins, A0s)):
            sm = None if s_masks is None else s_masks[i]
            viol, _ = front_terms(flat, view, d0m, a0, sm, tau_add)
            count[s0:s0 + chunk] += (viol.reshape(P.shape[0], P.shape[1]) > 0).any(1).int()
    return count


# ====================================================================== probes (pure)
def probe_gate(D0, A0, radius, min_depth_frac=0.1, cov_range=(0.5, 1.0), quantile=0.001):
    """Plan step 0.4. ok unless the near teacher depth (the `quantile` of D0 over covered pixels: a robust min) is
    below min_depth_frac * radius, or the covered share (A0 > 0.5 and D0 > 0) is outside cov_range.
    The upper bound defaults to 1.0: in an enclosed 360 scene every probe pixel sees a surface (kitchen: coverage 1.00
    on all 32 probes, which the plan's 0.98 rejected); a lower one only makes sense for scenes with open sky."""
    D0, A0 = _sq(D0).float(), _sq(A0).float()
    valid = (A0 > A0_MIN) & (D0 > 0)
    cov = float(valid.float().mean())
    dmin = float(torch.quantile(D0[valid], quantile)) if valid.sum() > 10 else 0.0
    ok = cov_range[0] <= cov <= cov_range[1] and dmin >= min_depth_frac * radius
    return ok, {"coverage": cov, "min_depth": dmin, "radius": float(radius)}


def probe_agreement(D0_p, view_p, D0_trains, view_trains, tol=0.02, stride=4):
    """Share of a probe's testable surface points that nearby training views confirm.

    Each probe pixel with D0 > 0 (every `stride`-th) is lifted to 3D and projected into each training view. At a pixel
    with D0_t > 0: |z - D0_t| <= tol D0_t agrees; z < (1 - tol) D0_t disagrees (the training view sees through the
    probe's surface: a teacher artefact the probe alone shows); z > (1 + tol) D0_t is occluded there (not testable).
    Returns (agreement in [0, 1] (1.0 when nothing is testable), counts)."""
    x, _, _ = backproject(view_p, _sq(D0_p).float(), stride)
    agree = disagree = 0
    for D0_t, vt in zip(D0_trains, view_trains):
        col, row, z, inside = project(vt, x)
        d = _sq(D0_t).float().to(x.device)
        dt = torch.zeros_like(z)
        dt[inside] = d[row[inside], col[inside]]
        test = inside & (dt > 0)
        rel = (z - dt) / dt.clamp_min(1e-6)
        agree += int((test & (rel.abs() <= tol)).sum())
        disagree += int((test & (rel < -tol)).sum())
    n = agree + disagree
    return (agree / n if n else 1.0), {"agree": agree, "disagree": disagree}


def nearest_views(view, views, k=4):
    """Indices of the k views whose camera centres are closest to view's."""
    c = view.centre
    d = torch.stack([(v.centre.to(c) - c).norm() for v in views])
    return torch.argsort(d)[:k].tolist()


# ====================================================================== edit support S (pure)
@dataclass
class SupportGrid:
    """Dense boolean voxel grid over a box: voxel (i, j, k) covers origin + [i, i+1) x voxel (per axis)."""
    occ: torch.Tensor     # (X, Y, Z) bool
    origin: torch.Tensor  # (3,)
    voxel: float

    @classmethod
    def from_points(cls, points, voxel, dilate=2, pad=None):
        """Voxels holding any point, dilated by `dilate` voxels (box: points' AABB + pad, default dilate + 1 voxels)."""
        pad = (dilate + 1) * voxel if pad is None else pad
        lo = points.min(0).values - pad
        hi = points.max(0).values + pad
        dims = torch.ceil((hi - lo) / voxel).long().clamp_min(1)
        occ = torch.zeros(*dims.tolist(), dtype=torch.bool, device=points.device)
        ijk = torch.floor((points - lo) / voxel).long()
        ijk = torch.minimum(ijk.clamp_min(0), dims - 1)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        g = cls(occ, lo, float(voxel))
        return g.dilated(dilate)

    @classmethod
    def from_votes(cls, point_sets, voxel, min_votes=2, dilate=0, pad=None):
        """S from independent sources (plan section 3): a voxel joins when >= min_votes of the point sets place
        geometry in it. One point set per independent generation (a Qwen key, or one key's arc fan)."""
        allp = torch.cat(point_sets)
        # the box needs room for the final dilation (max_pool3d keeps the box size and would cut it at the edge)
        base = cls.from_points(allp, voxel, dilate=0, pad=(dilate + 1) * voxel if pad is None else pad)
        count = torch.zeros(base.occ.shape, dtype=torch.int32, device=allp.device)
        for p in point_sets:
            count += cls(torch.zeros_like(base.occ), base.origin, voxel)._mark(p).int()
        return cls(count >= min_votes, base.origin, float(voxel)).dilated(dilate)

    def _mark(self, points):
        ijk, inside = self._ijk(points)
        occ = self.occ.clone()
        occ[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]] = True
        return occ

    def dilated(self, n):
        if n <= 0:
            return self
        k = 2 * n + 1
        occ = F.max_pool3d(self.occ[None, None].float(), k, stride=1, padding=n)[0, 0] > 0
        return SupportGrid(occ, self.origin, self.voxel)

    def grown(self, n):
        """S dilated by n voxels in a box padded by n voxels (dilated() keeps the box, so it would cut the growth at
        the box faces; S1b lockout arms)."""
        if n <= 0:
            return self
        occ = F.pad(self.occ[None, None].float(), (n,) * 6)[0, 0] > 0
        return SupportGrid(occ, self.origin - n * self.voxel, self.voxel).dilated(n)

    def to(self, device):
        return SupportGrid(self.occ.to(device), self.origin.to(device), self.voxel)

    def _ijk(self, x):
        dims = torch.tensor(self.occ.shape, device=x.device)
        ijk = torch.floor((x - self.origin.to(x)) / self.voxel).long()
        inside = ((ijk >= 0) & (ijk < dims)).all(-1)
        return torch.minimum(ijk.clamp_min(0), dims - 1), inside

    def contains(self, x):
        """(N,) bool: x lies in an occupied voxel."""
        ijk, inside = self._ijk(x)
        return inside & self.occ.to(x.device)[ijk[:, 0], ijk[:, 1], ijk[:, 2]]

    @property
    def bounds(self):
        return self.origin, self.origin + torch.tensor(self.occ.shape, device=self.origin.device) * self.voxel

    @property
    def volume(self):
        return int(self.occ.sum()) * self.voxel ** 3

    @torch.no_grad()
    def ray_mask(self, view, D0=None, margin=None, near=0.05, chunk=1 << 22):
        """Per pixel: (mask (H, W) bool, enter (H, W) camera-z of the first S sample, +inf where none).

        The pixel ray is sampled every voxel/2 between `near` and D0 + margin (default 2 voxels; the box exit where
        D0 = 0 or D0 is None), clipped to the grid box. mask = the ray meets S before (or at) the teacher surface."""
        margin = 2 * self.voxel if margin is None else margin
        dev = self.occ.device
        d, o = pixel_rays(view, dev)
        d = d.reshape(-1, 3)
        lo, hi = self.bounds
        inv = 1.0 / torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
        t0, t1 = (lo - o) * inv, (hi - o) * inv
        tin = torch.minimum(t0, t1).max(-1).values.clamp_min(near)
        tout = torch.maximum(t0, t1).min(-1).values
        if D0 is not None:
            d0 = _sq(D0).reshape(-1).to(dev).float()
            tout = torch.where(d0 > 0, torch.minimum(tout, d0 + margin), tout)
        hit = tout > tin
        enter = torch.full((view.H * view.W,), float("inf"), device=dev)
        idx = torch.nonzero(hit).squeeze(1)
        if idx.numel():
            step = 0.5 * self.voxel / d[idx].norm(dim=-1)          # z step that moves voxel/2 along the ray
            n = int(torch.ceil(((tout[idx] - tin[idx]) / step).max()).item()) + 1
            per = max(1, chunk // n)
            for s in range(0, idx.numel(), per):
                ii = idx[s:s + per]
                ks = torch.arange(n, device=dev, dtype=torch.float32)
                z = tin[ii, None] + ks[None] * step[s:s + per, None]             # (m, n)
                ok = z <= tout[ii, None]
                pts = o + d[ii, None, :] * z[..., None]
                inS = self.contains(pts.reshape(-1, 3)).reshape(z.shape) & ok
                first = torch.where(inS, z, torch.full_like(z, float("inf"))).min(-1).values
                enter[ii] = first
        enter = enter.reshape(view.H, view.W)
        return torch.isfinite(enter), enter


# ====================================================================== plane fit (pure; S1b table selection)
def fit_plane_ransac(points, up=None, max_angle_deg=20.0, thresh=0.02, iters=500, seed=0):
    """Dominant plane n.x = d of (M, 3) points (RANSAC + least-squares refit on the inliers). With `up`, only planes
    whose normal is within max_angle_deg of up are kept and n is oriented along up. Returns (n, d, inlier mask)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    m = points.shape[0]
    if m < 3:
        raise ValueError("need >= 3 points")
    pts = points.float()
    best, best_n = None, -1
    cos_min = math.cos(math.radians(max_angle_deg))
    upv = None if up is None else F.normalize(torch.as_tensor(up, dtype=torch.float32, device=pts.device), dim=0)
    tri = torch.randint(0, m, (iters, 3), generator=gen).to(pts.device)
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    nrm = torch.cross(b - a, c - a, dim=-1)
    ok = nrm.norm(dim=-1) > 1e-9
    nrm = F.normalize(nrm, dim=-1)
    if upv is not None:
        ok &= (nrm @ upv).abs() >= cos_min
    for k in torch.nonzero(ok).squeeze(1).tolist():
        inl = ((pts - a[k]) @ nrm[k]).abs() < thresh
        cnt = int(inl.sum())
        if cnt > best_n:
            best, best_n = inl, cnt
    if best is None:
        raise RuntimeError("fit_plane_ransac: no plane within the angle limit")
    q = pts[best]
    cen = q.mean(0)
    _, _, vh = torch.linalg.svd(q - cen, full_matrices=False)
    n = vh[-1]
    if upv is not None and float(n @ upv) < 0:
        n = -n
    d = float(n @ cen)
    inl = ((pts @ n) - d).abs() < thresh
    return n, d, inl


# ====================================================================== GPU helpers (render_ours, cameras)
def make_camera(w2c, fovx, fovy, W, H, name, uid=0, image=None):
    """GW Camera (scene/cameras.py) for an OpenCV w2c; the image (CPU) defaults to zeros of the render size."""
    from scene.cameras import Camera
    w2c = np.asarray(w2c, dtype=np.float64)
    img = torch.zeros(3, int(H), int(W)) if image is None else image
    return Camera(colmap_id=uid, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=fovx, FoVy=fovy, image=img, gt_alpha_mask=None,
                  image_name=name, uid=uid, data_device="cpu", zfar=1e4)


def scaled_camera(cam, factor=0.5, name=None):
    """Same pose and FoV as cam, rendered at round(factor x size) (factor 1.0: a fresh copy at the same size)."""
    from scene.cameras import Camera
    W, H = int(round(cam.image_width * factor)), int(round(cam.image_height * factor))
    return Camera(colmap_id=cam.colmap_id, R=cam.R, T=cam.T, FoVx=cam.FoVx, FoVy=cam.FoVy,
                  image=torch.zeros(3, H, W), gt_alpha_mask=None, image_name=name or cam.image_name, uid=cam.uid,
                  data_device="cpu", zfar=getattr(cam, "zfar", 100.0))


def render_geom(cam, g, pipe, bg=None, mask=None, colors=None, require_depth=True, vis=False):
    """render_ours in one pass -> {"rgb" (3,H,W), "D" (H,W) median z-depth (0 = no crossing), "A" (H,W),
    "N" (3,H,W) facing normals, "pkg": the full render dict}. Differentiable (wrap in no_grad for caches)."""
    from gaussian_renderer.ours import render_ours
    bg = torch.zeros(3, device=g.get_xyz.device) if bg is None else bg
    kw = {"vis": True} if vis else {}            # vis: pkg["vis"] (P, 5) per-Gaussian transmittance stats (no grad)
    pkg = render_ours(cam, g, pipe, bg, require_depth=require_depth, mask=mask, colors_precomp=colors, **kw)
    D = torch.nan_to_num(pkg["median_depth"][0], 0.0).clamp_min(0)
    return {"rgb": pkg["render"], "D": D, "A": pkg["alpha"][0], "N": facing(pkg["normal"]), "pkg": pkg}


@torch.no_grad()
def accumulate_blend_masses(g, cams, pipe):
    """One no-grad render pass over cams on model g. Per camera v = render_geom(vis=True) pkg["vis"] (P, 5):
    w += v[:, 4] (blend mass sum alpha*T, in pixels); cmax = max over views of
    c_v = v[:, 4] / max(v[:, 1], v[:, 2]).clamp_min(1) (mean alpha*T per footprint pixel, in [0, 1]).
    Returns (w, cmax) float32 (N,) on g's device. The one shared implementation of the FV / --g2_fv visibility
    signal (vse_fewview.accumulate_masses and vse_s3.apply_g2_fv both call it)."""
    n = g._xyz.shape[0]
    dev = g._xyz.device
    w = torch.zeros(n, dtype=torch.float32, device=dev)
    cmax = torch.zeros(n, dtype=torch.float32, device=dev)
    for cam in cams:
        v = render_geom(cam, g, pipe, vis=True)["pkg"]["vis"]
        w += v[:, 4].float()
        cmax = torch.maximum(cmax, v[:, 4].float() / torch.maximum(v[:, 1], v[:, 2]).float().clamp_min(1.0))
    return w, cmax


def depth_normal_loss(cam, pkg):
    """train.py's depth-normal term (mask_depth_normal branch, :466-511): 1 - <N_render, normal(D)> on valid pixels,
    mean over the image. `ours` renders one depth (expected = median), so the 0.6 blend is the median depth."""
    from utils.geometry_utils import depth_to_normal_with_mask
    depth = pkg["median_depth"]
    dn, valid = depth_to_normal_with_mask(cam, depth)
    err = 1 - torch.linalg.vecdot(pkg["normal"], dn, dim=0)
    return torch.where(valid.squeeze(), err, torch.zeros_like(err)).mean()


class TeacherCache:
    """D0 / A0 / N0 of the ORIGINAL model per camera (CPU: D0 float32, A0 and N0 float16), plus the S mask and S entry
    depth after set_support. ~4.9 MB per 779 x 520 view (kitchen's native training size; ~1.5 GB host RAM for 244
    training + 32 probe + 33 key/arc views)."""

    def __init__(self):
        self.entries = {}
        self.views = {}
        self.cams = {}
        self._gpu = {}

    @torch.no_grad()
    def add(self, cam, g, pipe, kind, meta=None):
        out = render_geom(cam, g, pipe)
        D = torch.where(out["A"] < A0_MIN, torch.zeros_like(out["D"]), out["D"])
        self.entries[cam.image_name] = {"D0": D.float().cpu(), "A0": out["A"].half().cpu(), "N0": out["N"].half().cpu(),
                                        "kind": kind, "meta": meta or {}}
        self.views[cam.image_name] = View.from_camera(cam)
        self.cams[cam.image_name] = cam
        return out

    def names(self, kind=None):
        return [k for k, e in self.entries.items() if kind is None or e["kind"] == kind]

    @torch.no_grad()
    def set_support(self, grid, margin=None, names=None):
        """Per-view S mask and S entry depth from a SupportGrid (None clears them)."""
        for name in (names or list(self.entries)):
            e = self.entries[name]
            if grid is None:
                e.pop("s_mask", None)
                e.pop("s_enter", None)
                continue
            view = self.views[name].to(grid.occ.device)
            m, enter = grid.ray_mask(view, e["D0"].to(grid.occ.device), margin)
            e["s_mask"], e["s_enter"] = m.cpu(), enter.cpu()
        self._gpu.clear()

    def get(self, name, device="cuda"):
        """Entry on `device` as float32 (D0, A0, N0, s_mask, s_enter when set)."""
        e = self.entries[name]
        out = {k: (v.to(device).float() if k != "s_mask" else v.to(device))
               for k, v in e.items() if torch.is_tensor(v)}
        out.setdefault("s_mask", None)
        out.setdefault("s_enter", None)
        return out

    @torch.no_grad()
    def mirror(self, names, k=5, device="cuda"):
        """GPU lists (views, D0min fp16, A0 fp16, s_mask) for the per-centre terms over `names` (cached)."""
        key = (tuple(names), k)
        if key not in self._gpu:
            views, d0m, a0, sm = [], [], [], []
            for n in names:
                e = self.entries[n]
                views.append(self.views[n].to(device))
                d0m.append(minpool_depth(e["D0"].to(device), k).half())
                a0.append(e["A0"].to(device))
                sm.append(e["s_mask"].to(device) if "s_mask" in e else None)
            self._gpu[key] = (views, d0m, a0, None if any(s is None for s in sm) else sm)
        return self._gpu[key]

    def nbytes(self):
        return sum(v.numel() * v.element_size() for e in self.entries.values() for v in e.values() if torch.is_tensor(v))


# ====================================================================== free grid from the teacher (L_free)
@torch.no_grad()
def free_grid_from_teacher(teacher, names, bounds, voxel, min_views=2, margin_voxels=2, device="cuda"):
    """hollow/free_space.py march_free_space over the cached D0 of `names` (no re-render), inside `bounds`."""
    from hollow.free_space import march_free_space
    cams = [teacher.cams[n] for n in names]
    depths = [teacher.entries[n]["D0"] for n in names]
    lo, hi = bounds
    return march_free_space(cams, depths, lo.to(device).float(), hi.to(device).float(), voxel, min_views,
                            margin_voxels)


def free_loss(g, grid, support=None, rows=None, max_gaussians=100_000, samples_per_gaussian=4, limit=3.0):
    """lambda_free part of FreeSpacePrior (free_space.py:218-237) only: mean o'G(x) [x in free grid, x not in S] over
    samples in the +-3 sigma box of up to max_gaussians random rows of `rows` (default all). Returns (loss, touched)."""
    from hollow.free_space import _own_density, _params
    mu, rot, scale, opacity = _params(g)
    pool = torch.arange(mu.shape[0], device=mu.device) if rows is None else torch.nonzero(rows).squeeze(1)
    if pool.numel() == 0:
        return mu.sum() * 0, None
    gid = pool[torch.randperm(pool.numel(), device=mu.device)[:max_gaussians]].repeat_interleave(samples_per_gaussian)
    x, dens = _own_density(mu, rot, scale, opacity, gid, limit)
    inside = grid.contains(x)
    if support is not None:
        inside &= ~support.contains(x)
    touched = torch.zeros(mu.shape[0], dtype=torch.bool, device=mu.device)
    touched[gid] = True
    return (dens * inside).mean(), touched
