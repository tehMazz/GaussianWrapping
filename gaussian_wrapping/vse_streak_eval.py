"""VSE streak metrics (docs/vse/constrained_fit_proposal.md section 3.1 + critique error 7): score saved VSE states on
views no edited image covers, with metrics that do NOT define a streak by shape alone. GPU (one debug job,
slurm/vse_streak_eval.sh). Nothing in the run dir is changed; everything goes to --out.

Why not a shape count only: the shape-control arms (birth needle cap, stretch-ratio limit) remove s1/s2 > 5 rows by
construction, so a needle count "wins" for them whatever the render looks like. The image / depth metrics below are
measured against the ORIGINAL GW model (244 views, no streaks) at held-out training cameras and do not look at the
row shapes; the needle-mass render is reported beside them, never alone.

Cameras: the held-out training cameras (ctx.held, every --heldout_every-th training camera; no fit sees them as a
target), split by their angle to the key K0: angle = max(angle between the viewing directions, angle between the
camera centres seen from the pivot on K0's centre ray at the teacher depth). near: angle <= --near_deg (25, the arcs'
span); far: angle >= --far_deg (45); the cameras between are counted, not scored.

Metrics per model and camera set (pixels: A0 > 0.5, outside the teacher S mask, not on D0 discontinuities
(vse_geom.depth_discontinuity, --disc_rel, 3 x 3); "original" = ctx.g0 is always scored first as the reference):
  hf_ratio          mean |Laplacian(grey render)| / the same of the ORIGINAL render (1 = as sharp as GW; streaks and
                    glitter raise it, a blur lowers it)
  glitter_share     share of the pixels whose |Laplacian| exceeds 2x (--glitter_ratio) the original's and
                    --glitter_floor (absolute, grey in [0, 1]; flat areas would count sensor-level noise otherwise)
  depth_rel_median  median |D - D0| / D0 (D > 0); hole_share = D = 0 (no T = 0.5 crossing) on the same pixels
  order_flip_share  share of pixel pairs (random shifts up to 5% of the image, as GW's depth-order loss) with a
                    clear D0 order (|dD0| > --order_min_rel x D0) whose order in D is reversed
  depth_order_loss  GW's compute_depth_order_loss (regularization/depth/depth_order.py, D0 as prior, holes filled
                    with D0) averaged over the same pixels whose shifted partner is a scored pixel too (the prior is
                    zeroed off them before the shift, as vse_geom.order_loss; seeded per camera)
  alpha_excess      vse_geom.alpha_excess(A, A0, S) over the whole image (mass where GW saw empty space)
  needle_mass_share render with colors_precomp = per-row indicators (all rows drawn, so they occlude): needle =
                    s1/s2 > --needle_ratio and s1 projected > --needle_px pixels at that camera (s1 fx / z of the
                    centre, an upper bound of the on-screen length); share of the alpha mass on the model's covered
                    pixels (A > 0.5) that comes from needle rows, split by origin (original / born) and, when the
                    state has the --birth_extra row extra (birth type), by the birth type of the BORN rows
Rows (CPU on the saved tensors): count, needle share (s1/s2 > ratio) and big needles (s1 > --big_needle_m, opacity
> 0.5; vse_geom.KITCHEN_UNITS_PER_M) by origin: original (vg_orig_id > 0), born in an earlier fit (vse_born_it -2),
born in this state's own fit (vse_born_it >= 0); locked rows; and by birth type of the born rows when present.
Birth split: born rows only (origin != original); a born row with code BIRTH_ORIGINAL was born before the log
existed (e.g. the S2 key-born rows of every fan arm: the key state has no vg_birth) and is reported as 'unlogged'.

Outputs (--out): metrics.json, grid_far.jpg (>= 5 far views: 'Original GW', every model, 'needle mass <model>' for
every model incl. the original), grid_near.jpg (near views, same columns).

    python gaussian_wrapping/vse_streak_eval.py eval -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \\
        --run output/editing/vse/mip360_kitchen/s3/x1/render_x0eval --s2_run output/editing/vse/mip360_kitchen/s2/depth_warp \\
        --hole depth --k_colour render --key_path output/editing/vace/mip360_kitchen/smoke/path.json \\
        --keyframe output/editing/vace/mip360_kitchen/smoke/keyframe.png \\
        --model fan=output/editing/vse/mip360_kitchen/s3/x1/render_x0eval/fan_fit/state.pt --out output/editing/vse/.../streak_eval
"""
import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
import torch
import torch.nn.functional as F

from beags import vse_geom as vg

ORIGINAL, EARLIER, THIS_FIT = 0, 1, 2
ORIGIN_NAMES = {ORIGINAL: "original", EARLIER: "born_earlier_fit", THIS_FIT: "born_this_fit"}
BIRTH_UNLOGGED = 0    # beags/vse_anchor.BIRTH_ORIGINAL: the code every row of a state saved before the log gets
GREY_W = (0.299, 0.587, 0.114)
LAP = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
RED, CYAN = (1.0, 0.15, 0.1), (0.1, 0.9, 1.0)


def log(msg):
    print(f"[vse_streak_eval] {msg} [{time.strftime('%H:%M:%S')}]", flush=True)


def add_args(p):
    import vse_s3 as s3
    s3.add_args(p)
    p.add_argument("--model", dest="models", action="append", default=[],
                   help="name=path of a saved state (vse_s2.save_state), repeatable; 'original' (ctx.g0) is always "
                        "scored first and is a reserved name")
    p.set_defaults(out="")     # vse_s1's --out (its S1 output root) is this script's output dir; '' = the default
    p.add_argument("--near_deg", type=float, default=25.0)
    p.add_argument("--far_deg", type=float, default=45.0)
    p.add_argument("--needle_ratio", type=float, default=5.0)
    p.add_argument("--needle_px", type=float, default=3.0)
    p.add_argument("--big_needle_m", type=float, default=0.02, help="big needle: s1 > this (metres) and opacity > 0.5")
    p.add_argument("--glitter_ratio", type=float, default=2.0)
    p.add_argument("--glitter_floor", type=float, default=0.02)
    p.add_argument("--order_min_rel", type=float, default=0.01)
    p.add_argument("--order_pairs", type=int, default=200000, help="pixel pairs per camera for order_flip_share")
    p.add_argument("--birth_extra", default="vg_birth", help="row extra with the birth type (skipped when absent)")
    p.add_argument("--n_grid", type=int, default=6, help="views per grid (>= 5)")


# ====================================================================== pure parts (CPU tests)
def parse_models(specs):
    """['name=path', ...] -> [(name, path)]; names unique, 'original' reserved (ctx.g0 is always scored)."""
    out, seen = [], set()
    for s in specs:
        if "=" not in s:
            raise ValueError(f"--model wants name=path, got {s!r}")
        name, path = s.split("=", 1)
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f"--model wants name=path, got {s!r}")
        if name == "original":
            raise ValueError("'original' is reserved for the loaded GW model (always scored)")
        if name in seen:
            raise ValueError(f"duplicate model name {name!r}")
        seen.add(name)
        out.append((name, path))
    return out


def grey(img):
    """(3, H, W) RGB or (H, W) -> (H, W) luma."""
    if img.dim() == 2:
        return img.float()
    w = torch.tensor(GREY_W, dtype=torch.float32, device=img.device)
    return (img.float() * w[:, None, None]).sum(0)


def abs_laplacian(img):
    """|4-neighbour Laplacian| of the grey image (replicate border, so the image edge adds nothing)."""
    x = grey(img)[None, None]
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(x, LAP.to(x)[None, None])[0, 0].abs()


def hf_sums(L, L_ref, mask, glitter_ratio=2.0, glitter_floor=0.02):
    """Sums for hf_ratio / glitter_share (aggregated over cameras by summing): {sum, sum_ref, n, glitter}."""
    m = vg._sq(mask).bool().to(L.device)
    Lm, Lr = L[m], L_ref.to(L.device)[m]
    gl = (Lm > glitter_ratio * Lr) & (Lm > glitter_floor)
    return {"sum": float(Lm.sum()), "sum_ref": float(Lr.sum()), "n": int(m.sum()), "glitter": int(gl.sum())}


def ratio_of(num, den):
    return None if den <= 0 else float(num) / float(den)


def laplacian_ratio(img, ref, mask):
    """mean |Lap(grey img)| / mean |Lap(grey ref)| on mask (None when the reference has no detail there)."""
    s = hf_sums(abs_laplacian(img), abs_laplacian(ref), mask)
    return ratio_of(s["sum"], s["sum_ref"])


def glitter_share(img, ref, mask, ratio=2.0, floor=0.02):
    """Share of the mask pixels where |Lap(img)| > ratio x |Lap(ref)| and > floor."""
    s = hf_sums(abs_laplacian(img), abs_laplacian(ref), mask, ratio, floor)
    return ratio_of(s["glitter"], s["n"])


def eval_mask(D0, A0, s_mask=None, disc_rel=0.05, a0_min=vg.A0_MIN):
    """Scored pixels: A0 > a0_min and D0 > 0, outside S, not on D0 discontinuities (3 x 3)."""
    D0, A0 = vg._sq(D0).float(), vg._sq(A0).float().to(vg._sq(D0).device)
    m = (A0 > a0_min) & (D0 > 0) & ~vg.depth_discontinuity(D0, disc_rel, 3)
    if s_mask is not None:
        m &= ~vg._sq(s_mask).bool().to(m.device)
    return m


def rel_depth_errors(D, D0, mask):
    """|D - D0| / D0 on mask & D > 0 (1-D tensor) and the hole count (mask & D <= 0)."""
    D, D0 = vg._sq(D).float(), vg._sq(D0).float().to(vg._sq(D).device)
    m = vg._sq(mask).bool().to(D.device)
    has = m & (D > 0) & (D0 > 0)
    return ((D[has] - D0[has]).abs() / D0[has]), int((m & (D <= 0)).sum())


def order_flip_counts(D, D0, mask, max_shift_ratio=0.05, min_rel=0.01, n_pairs=200000, seed=0):
    """Pairwise depth-order disagreement of D with D0 -> (flips, pairs). Pairs: a mask pixel p and p + a random
    shift (|dx|, |dy| <= max_shift_ratio x max(H, W), not 0, inside the image and the mask; D > 0 at both); a pair
    counts when D0 orders it clearly (|D0p - D0q| > min_rel min(D0p, D0q)), a flip when D orders it the other way
    (a tie in D is not a flip). Shape-free: a streak in front of a surface reverses its order with the neighbours."""
    D, D0 = vg._sq(D).float(), vg._sq(D0).float().to(vg._sq(D).device)
    H, W = D.shape
    m = vg._sq(mask).bool().to(D.device) & (D > 0) & (D0 > 0)
    idx = m.flatten().nonzero().squeeze(1).cpu()
    if idx.numel() == 0:
        return 0, 0
    gen = torch.Generator().manual_seed(int(seed))
    if idx.numel() > n_pairs:
        idx = idx[torch.randperm(idx.numel(), generator=gen)[:n_pairs]]
    s = max(int(round(max_shift_ratio * max(H, W))), 1)
    sh = torch.randint(-s, s + 1, (idx.numel(), 2), generator=gen)
    r, c = idx // W + sh[:, 0], idx % W + sh[:, 1]
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W) & ((sh[:, 0] != 0) | (sh[:, 1] != 0))
    p, q = idx[ok], (r * W + c)[ok]
    mf, Df, D0f = m.flatten().cpu(), D.flatten().cpu(), D0.flatten().cpu()
    keep = mf[q]
    p, q = p[keep], q[keep]
    d0p, d0q, dp, dq = D0f[p], D0f[q], Df[p], Df[q]
    clear = (d0p - d0q).abs() > min_rel * torch.minimum(d0p, d0q)
    flip = clear & ((dp - dq) * (d0p - d0q) < 0)
    return int(flip.sum()), int(clear.sum())


def depth_order_sums(D, D0, mask, extent=1.0, seed=0, max_shift_ratio=0.05):
    """GW's compute_depth_order_loss of D (holes filled with D0) against D0 -> (loss sum, pixels) over the mask pixels
    whose shifted PARTNER is a mask pixel too. The prior is zeroed outside the mask before the shift (as
    vse_geom.order_loss): a partner inside S, on a D0 edge or where D0 = 0 would otherwise compare the edit inside S
    with the original D0 and add an edit-dependent offset to every edited arm (0 for 'original'), read as streak
    damage. The partner shifts come from the global torch RNG, seeded here per camera."""
    from regularization.depth.depth_order import compute_depth_order_loss
    D, D0 = vg._sq(D).float(), vg._sq(D0).float().to(vg._sq(D).device)
    m = vg._sq(mask).bool().to(D.device)
    D0v = torch.where(m, D0, torch.zeros_like(D0))
    Dfill = torch.where(D > 0, D, D0v)
    torch.manual_seed(int(seed))
    o = compute_depth_order_loss(Dfill[None], D0v[None], scene_extent=extent, max_pixel_shift_ratio=max_shift_ratio,
                                 reduction="none", debug=True)
    keep = m & (vg._sq(o["shifted_prior_depth"]) > 0)
    return float(vg._sq(o["depth_order_loss"])[keep].sum()), int(keep.sum())


def needle_indicator(scales, xyz, R, t, fx, ratio=5.0, min_px=3.0):
    """(N,) bool: s1/s2 > ratio (activated scales, sorted s1 >= s2 >= s3) and s1 fx / z > min_px at the camera
    (x_cam = x @ R + t, vse_geom.View convention; z <= 0 is never a needle there)."""
    s = scales.float().sort(dim=1, descending=True).values
    shape = s[:, 0] > ratio * s[:, 1].clamp_min(1e-12)
    z = (xyz.float() @ R.to(xyz).float() + t.to(xyz).float())[:, 2]
    px = s[:, 0] * float(fx) / z.clamp_min(1e-6)
    return shape & (z > 1e-6) & (px > min_px)


def shape_needle(scales, ratio=5.0):
    """(N,) bool: s1/s2 > ratio (camera-free; the CPU row statistics of the proposal)."""
    s = scales.float().sort(dim=1, descending=True).values
    return s[:, 0] > ratio * s[:, 1].clamp_min(1e-12)


def _angle_deg(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-12)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True).clip(1e-12)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0)))


def view_angles(fwd, centre, fwd0, centre0, pivot):
    """Angles (deg) of N cameras to the key: between the viewing directions, and between the centres seen from the
    pivot. fwd / centre (N, 3), fwd0 / centre0 / pivot (3,). -> (dir_deg, centre_deg, angle_deg = max of the two)."""
    fwd, centre = np.atleast_2d(np.asarray(fwd, float)), np.atleast_2d(np.asarray(centre, float))
    fwd0, centre0, pivot = (np.asarray(x, float) for x in (fwd0, centre0, pivot))
    d = _angle_deg(fwd, fwd0[None])
    c = _angle_deg(centre - pivot[None], (centre0 - pivot)[None])
    return d, c, np.maximum(d, c)


def split_by_angle(angle_deg, near_deg=25.0, far_deg=45.0):
    """Indices: near (angle <= near_deg), far (angle >= far_deg), mid (between; not scored)."""
    a = np.asarray(angle_deg, float)
    near = [int(i) for i in np.where(a <= near_deg)[0]]
    far = [int(i) for i in np.where(a >= far_deg)[0]]
    mid = [int(i) for i in np.where((a > near_deg) & (a < far_deg))[0]]
    return near, far, mid


def row_origin(extras, n):
    """(n,) int8 origin per row from the saved extras: ORIGINAL (vg_orig_id > 0; vse_born_it -1 when there is no
    vg_orig_id; every row when neither exists, e.g. the loaded GW model), EARLIER (born in an earlier fit: vse_born_it
    -2, vse_s2.BORN_EARLIER) or THIS_FIT (born in the fit that saved the state: vse_born_it >= 0)."""
    oid, born = extras.get("vg_orig_id"), extras.get("vse_born_it")
    if oid is None and born is None:
        return torch.zeros(n, dtype=torch.int8)
    orig = (oid.cpu() > 0) if oid is not None else (born.cpu() == -1)
    lab = torch.full((n,), EARLIER, dtype=torch.int8)
    if born is not None:
        lab[born.cpu() >= 0] = THIS_FIT
    lab[orig] = ORIGINAL
    return lab


def birth_names():
    """{code: name} of the birth-type extra: a module's BIRTH_NAMES (dict or sequence) when defined, else its int
    BIRTH_* constants (beags/vse_anchor.py: BIRTH_ORIGINAL 0 -> 'original', CLONE 1, SPLIT 2, SEED 3), else {}."""
    for modname in ("beags.vse_anchor", "vse_s1"):
        try:
            mod = __import__(modname, fromlist=["x"])
        except Exception:
            continue
        names = getattr(mod, "BIRTH_NAMES", None)
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, (list, tuple)):
            return {i: str(v) for i, v in enumerate(names)}
        consts = {v: k[len("BIRTH_"):].lower() for k, v in vars(mod).items()
                  if k.startswith("BIRTH_") and isinstance(v, int) and not isinstance(v, bool)}
        if consts:
            return consts
    return {}


def birth_label(code, names):
    return names.get(int(code), f"birth={int(code)}")


def birth_groups(birth, origin, names, unlogged_code=BIRTH_UNLOGGED):
    """[(label, (N,) bool)] over the BORN rows only (origin != ORIGINAL), one per birth code present. Original rows
    are left out: the log gives BIRTH_ORIGINAL to every row of a state saved before it existed, so the S2 key state
    (no vg_birth) hands that code to its ~15.6k key-born rows too, and a 'birth original' group would mix ~900k GW
    rows with them. Born rows with that code are labelled 'unlogged' (born before the log)."""
    b, born = birth.reshape(-1), origin.to(birth.device) != ORIGINAL
    out = []
    for v in torch.unique(b[born]).tolist():
        lab = "unlogged" if int(v) == unlogged_code else birth_label(v, names)
        out.append((lab, born & (b == v)))
    return out


def row_stats(scales, opacity, origin, birth=None, locked_geom=None, locked_color=None, ratio=5.0, big_s1=0.0806,
              names=None):
    """CPU row statistics: per origin (and per birth type) rows, needle share (s1/s2 > ratio) and big needles
    (needle with s1 > big_s1 units and opacity > 0.5); locked counts."""
    names = names or {}
    s = scales.float().cpu().sort(dim=1, descending=True).values
    nd = s[:, 0] > ratio * s[:, 1].clamp_min(1e-12)
    big = nd & (s[:, 0] > big_s1) & (opacity.float().cpu().reshape(-1) > 0.5)

    def block(m):
        k = int(m.sum())
        return {"rows": k, "needles": int((nd & m).sum()), "needle_share": ratio_of(int((nd & m).sum()), k),
                "big_needles": int((big & m).sum())}

    origin = origin.cpu()
    out = {"all": block(torch.ones_like(nd)),
           "by_origin": {ORIGIN_NAMES[o]: block(origin == o) for o in ORIGIN_NAMES},
           "big_needle_share_born": ratio_of(int((big & (origin != ORIGINAL)).sum()), int(big.sum()))}
    if locked_geom is not None:
        lg = locked_geom.cpu().bool()
        out["locked_geom"] = block(lg)
        out["free_original"] = block((origin == ORIGINAL) & ~lg)
    if locked_color is not None:
        out["locked_color_rows"] = int(locked_color.cpu().bool().sum())
    if birth is not None:
        b = birth.cpu().reshape(-1)
        out["by_birth"] = {lab: block(m) for lab, m in birth_groups(b, origin, names)}       # born rows only
        out["original_rows_with_birth_code"] = int(((origin == ORIGINAL) & (b != BIRTH_UNLOGGED)).sum())   # expect 0
    return out


def mass_share(sum_ind, sum_alpha):
    return ratio_of(sum_ind, sum_alpha)


def needle_tile(base_rgb, m_born, m_orig):
    """(3, H, W) in [0, 1]: the render in dim grey, needle alpha mass of born rows in red, of original rows in cyan."""
    g = grey(base_rgb).clamp(0, 1) * 0.45
    tot = (m_born + m_orig).clamp(0, 1)
    out = g[None] * (1 - tot)[None]
    for col, m in ((RED, m_born), (CYAN, m_orig)):
        out = out + torch.tensor(col, dtype=out.dtype, device=out.device)[:, None, None] * m.clamp(0, 1)[None]
    return out.clamp(0, 1)


def pick_grid(order_far, extra, n):
    """Grid views: up to n far cameras (spread over their angle order) and, when fewer than n, the next ones of
    `extra` (largest angle first)."""
    if len(order_far) >= n:
        return [order_far[int(i)] for i in np.linspace(0, len(order_far) - 1, n).round().astype(int)]
    return list(order_far) + list(extra)[:n - len(order_far)]


def aggregate(per_cam, names):
    """Set-level metrics from the per-camera sums of the cameras in `names`."""
    if not names:
        return {"cameras": 0}
    S = lambda k: sum(per_cam[n][k] for n in names)                      # noqa: E731
    rel = torch.cat([per_cam[n]["_rel"] for n in names])
    out = {"cameras": len(names),
           "hf_ratio": ratio_of(S("hf_sum"), S("hf_sum_ref")),
           "glitter_share": ratio_of(S("hf_glitter"), S("hf_n")),
           "scored_px": S("hf_n"),
           "depth_rel_median": float(np.median(rel.numpy())) if rel.numel() else None,
           "depth_rel_p90": float(np.percentile(rel.numpy(), 90)) if rel.numel() else None,
           "hole_share": ratio_of(S("holes"), S("hf_n")),
           "order_flip_share": ratio_of(S("flips"), S("pairs")),
           "depth_order_loss": ratio_of(S("do_sum"), S("do_n")),
           "alpha_excess": float(np.mean([per_cam[n]["alpha_excess"] for n in names])),
           "needle_mass_share": ratio_of(S("nm_needle"), S("nm_alpha")),
           "needle_mass_share_born": ratio_of(S("nm_needle_born"), S("nm_alpha")),
           "needle_mass_share_original": ratio_of(max(S("nm_needle") - S("nm_needle_born"), 0.0), S("nm_alpha")),
           "born_mass_share": ratio_of(S("nm_born"), S("nm_alpha"))}
    keys = sorted({k for n in names for k in per_cam[n].get("nm_birth", {})})
    if keys:
        out["needle_mass_share_by_birth"] = {
            k: ratio_of(sum(per_cam[n]["nm_birth"].get(k, (0.0, 0.0))[0] for n in names), S("nm_alpha"))
            for k in keys}
        out["mass_share_by_birth"] = {
            k: ratio_of(sum(per_cam[n]["nm_birth"].get(k, (0.0, 0.0))[1] for n in names), S("nm_alpha"))
            for k in keys}
    return out


# ====================================================================== GPU parts
def _dev():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _pil(x):
    from PIL import Image
    return Image.fromarray((x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))


@torch.no_grad()
def indicator_render(s2, cam, g, pipe, inds):
    """Alpha mass maps (H, W) of per-row indicators (list of (N,) bool / float): one colors_precomp render per 3."""
    out = []
    for k in range(0, len(inds), 3):
        chunk = inds[k:k + 3]
        cols = torch.zeros(g.get_xyz.shape[0], 3, device=g.get_xyz.device)
        for j, ind in enumerate(chunk):
            cols[:, j] = ind.float().to(cols.device)
        rgb = s2.render_np(cam, g, pipe, colors=cols)[0]
        out += [rgb[j].float() for j in range(len(chunk))]
    return out


@torch.no_grad()
def score_camera(ctx, s2, cam, g, origin, birth, names, ref, a, cam_index):
    """Per-camera sums for one model (see aggregate) + the tiles' source images."""
    d = _dev()
    t = ctx.teacher.get(cam.image_name, d)
    rgb, D, A = s2.render_np(cam, g, ctx.pipe)
    mask = eval_mask(t["D0"], t["A0"], t["s_mask"], a.disc_rel)
    hs = hf_sums(abs_laplacian(rgb), ref["L"].to(d), mask, a.glitter_ratio, a.glitter_floor)
    rel, holes = rel_depth_errors(D, t["D0"], mask)
    flips, pairs = order_flip_counts(D, t["D0"], mask, 0.05, a.order_min_rel, a.order_pairs, seed=a.seed + cam_index)
    do_sum, do_n = depth_order_sums(D, t["D0"], mask, ctx.extent, seed=a.seed + cam_index)
    view = vg.View.from_camera(cam).to(d)
    nd = needle_indicator(g.get_scaling, g.get_xyz, view.R, view.t, view.fx, a.needle_ratio, a.needle_px)
    born = (origin != ORIGINAL).to(d)
    inds = [nd, nd & born, born]
    bkeys = []
    if birth is not None:
        for lab, m in birth_groups(birth.to(d), origin.to(d), names):                     # born rows only
            bkeys.append(lab)
            inds += [nd & m, m]
    maps = indicator_render(s2, cam, g, ctx.pipe, inds)
    cov = A > vg.A0_MIN
    nm = {k: float(m[cov].sum()) for k, m in zip(("nm_needle", "nm_needle_born", "nm_born"), maps[:3])}
    pc = {"hf_sum": hs["sum"], "hf_sum_ref": hs["sum_ref"], "hf_n": hs["n"], "hf_glitter": hs["glitter"],
          "_rel": rel.cpu(), "depth_rel_median": float(rel.median()) if rel.numel() else None, "holes": holes,
          "flips": flips, "pairs": pairs, "do_sum": do_sum, "do_n": do_n,
          "alpha_excess": float(vg.alpha_excess(A, t["A0"], t["s_mask"])), "nm_alpha": float(A[cov].sum()),
          "covered_px": int(cov.sum()), "needle_rows_in_view": int(nd.sum()), **nm,
          "nm_birth": {k: (float(maps[3 + 2 * i][cov].sum()), float(maps[4 + 2 * i][cov].sum()))
                       for i, k in enumerate(bkeys)}}
    pc["hf_ratio"] = ratio_of(pc["hf_sum"], pc["hf_sum_ref"])
    pc["needle_mass_share"] = ratio_of(pc["nm_needle"], pc["nm_alpha"])
    return pc, (rgb.cpu(), maps[1].cpu(), (maps[0] - maps[1]).clamp_min(0).cpu())


def load_model(ctx, s2, name, path):
    """-> (g, raw extras on the CPU). 'original' = ctx.g0; else vse_s2.load_state (no seed rows, same row order; its
    born_it remap is why the origin is read from the raw saved extras)."""
    if name == "original":
        return ctx.g0, {k: v.detach().cpu() for k, v in getattr(ctx.g0, "extras", {}).items()}
    g, _, st = s2.load_state(ctx, path)
    return g, st["extras"]


def main():
    from beags.common import parse_args
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_s3 as s3
    dataset, pipe, opt, args = parse_args("VSE streak eval", add_args)
    t0 = time.time()
    args.run = args.run or "output/editing/vse/mip360_kitchen/s3/x1/render_x0eval"
    models = [("original", None)] + parse_models(args.models)
    run = s2.Run(args.run)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.run)),
                                   "streak_" + os.path.basename(os.path.normpath(args.run)))
    os.makedirs(out, exist_ok=True)
    s3.seed_all(args)
    ctx = s3.make_s3_ctx(dataset, pipe, opt, args, run)
    s3.key_meta(ctx, ctx.s2run)                               # sets the key support S in the teacher (s_mask)
    res = run_eval(ctx, s2, args, models, out, s1.save_grid)
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"done in {res['seconds']:.0f} s -> {out}/metrics.json")


def run_eval(ctx, s2, args, models, out, save_grid):
    """Everything after the context: camera split, original detail reference, every model's rows and per-camera
    sums, the grids (save_grid = vse_s1.save_grid) -> the metrics dict (main adds the time and writes metrics.json).
    ctx needs key, held, teacher (with the S mask set), pipe, g0, extent and pivot_depth (or r_med); s2 needs
    render_np and load_state. Split from main so that a CPU test runs it with a fake renderer."""
    # ---- cameras
    kv = vg.View.from_camera(ctx.key)
    pd = ctx.pivot_depth if hasattr(ctx, "pivot_depth") else ctx.r_med
    pivot = (kv.centre + float(pd) * kv.forward).numpy()
    cams = list(ctx.held)
    views = [vg.View.from_camera(c) for c in cams]
    dd, cd, ang = view_angles(np.stack([v.forward.numpy() for v in views]), np.stack([v.centre.numpy() for v in views]),
                              kv.forward.numpy(), kv.centre.numpy(), pivot)
    near, far, mid = split_by_angle(ang, args.near_deg, args.far_deg)
    sets = {"near": [cams[i].image_name for i in near], "far": [cams[i].image_name for i in far]}
    log(f"held-out training cameras {len(cams)}: near (<= {args.near_deg} deg) {len(near)}, far (>= {args.far_deg} "
        f"deg) {len(far)}, between {len(mid)} (not scored)")
    scored = [cams[i] for i in near + far]
    order_far = [cams[i] for i in sorted(far, key=lambda i: ang[i])]
    rest = [cams[i] for i in sorted(mid + near, key=lambda i: -ang[i])]
    n_grid = max(5, args.n_grid)
    grid = {"far": pick_grid(order_far, rest, n_grid),
            "near": pick_grid([cams[i] for i in sorted(near, key=lambda i: ang[i])], [], n_grid)}
    gnames = {c.image_name for v in grid.values() for c in v}
    ang_of = {c.image_name: float(ang[i]) for i, c in enumerate(cams)}
    # ---- the original render as the detail reference
    ref = {}
    with torch.no_grad():
        for cam in scored:
            rgb = s2.render_np(cam, ctx.g0, ctx.pipe)[0]
            ref[cam.image_name] = {"L": abs_laplacian(rgb).cpu()}
    names = birth_names()
    big_s1 = args.big_needle_m * vg.KITCHEN_UNITS_PER_M
    res = {"step": "VSE streak eval", "run": args.run, "out": out,
           "cameras": {"held": len(cams), "near": sets["near"], "far": sets["far"],
                       "between": [cams[i].image_name for i in mid],
                       "counts": {"near": len(near), "far": len(far), "between": len(mid)},
                       "angles": {c.image_name: {"dir_deg": float(dd[i]), "centre_deg": float(cd[i]),
                                                 "angle_deg": float(ang[i])} for i, c in enumerate(cams)},
                       "pivot": pivot.tolist(),
                       "grid": {k: [c.image_name for c in v] for k, v in grid.items()}},
           "thresholds": {k: getattr(args, k) for k in ("near_deg", "far_deg", "needle_ratio", "needle_px",
                                                        "big_needle_m", "glitter_ratio", "glitter_floor",
                                                        "order_min_rel", "order_pairs", "disc_rel", "birth_extra")},
           "big_needle_units": big_s1, "models": {}}
    tiles = {}
    for name, path in models:
        tm = time.time()
        g, extras = load_model(ctx, s2, name, path)
        n = g.get_xyz.shape[0]
        origin = row_origin(extras, n)
        birth = extras.get(args.birth_extra)
        birth = birth.reshape(-1).long() if birth is not None and birth.shape[0] == n else None
        rows = row_stats(g.get_scaling.detach(), g.get_opacity.detach(), origin, birth, extras.get("vse_locked_geom"),
                         extras.get("vse_locked_color"), args.needle_ratio, big_s1, names)
        per_cam = {}
        for k, cam in enumerate(scored):
            pc, imgs = score_camera(ctx, s2, cam, g, origin, birth, names, ref[cam.image_name], args, k)
            per_cam[cam.image_name] = pc
            if cam.image_name in gnames:
                tiles[(name, cam.image_name)] = imgs
        for cam in [c for v in grid.values() for c in v if c.image_name not in per_cam]:   # grid fillers (between)
            with torch.no_grad():
                rgb = s2.render_np(cam, g, ctx.pipe)[0]
                view = vg.View.from_camera(cam).to(_dev())
                nd = needle_indicator(g.get_scaling, g.get_xyz, view.R, view.t, view.fx, args.needle_ratio,
                                      args.needle_px)
                mn, mb = indicator_render(s2, cam, g, ctx.pipe, [nd, nd & (origin != ORIGINAL).to(nd.device)])
            tiles[(name, cam.image_name)] = (rgb.cpu(), mb.cpu(), (mn - mb).clamp_min(0).cpu())
        res["models"][name] = {"path": path or "ctx.g0 (loaded GW model)", "rows_total": n, "rows": rows,
                               "has_birth_extra": birth is not None,
                               "sets": {k: aggregate(per_cam, v) for k, v in sets.items()},
                               "per_camera": {c: {k: v for k, v in pc.items() if not k.startswith("_")}
                                              for c, pc in per_cam.items()}}
        log(f"{name}: {n} rows, {time.time() - tm:.0f} s; far: " + json.dumps(
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["models"][name]["sets"]["far"].items()
             if not isinstance(v, dict)}))
        if name != "original":
            del g
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # ---- grids
    titles = (["Original GW"] + [nm for nm, _ in models[1:]] +
              [f"needle mass {'original GW' if nm == 'original' else nm} (red: born rows, cyan: original rows)"
               for nm, _ in models])
    for kind, gc in grid.items():
        if not gc:
            continue
        rows_ = []
        for cam in gc:
            rgbs = [_pil(tiles[(nm, cam.image_name)][0]) for nm, _ in models]
            nmt = [_pil(needle_tile(tiles[(nm, cam.image_name)][0], tiles[(nm, cam.image_name)][1],
                                    tiles[(nm, cam.image_name)][2])) for nm, _ in models]
            tag = "far" if cam.image_name in sets["far"] else ("near" if cam.image_name in sets["near"] else "between")
            rows_.append((f"{cam.image_name.split('/')[-1]} {ang_of[cam.image_name]:.0f} deg ({tag})", rgbs + nmt))
        hdr = (f"VSE streak eval, {kind} held-out training cameras (angle to K0 = max(view dir, centre about the "
               f"pivot); near <= {args.near_deg:.0f}, far >= {args.far_deg:.0f} deg; no fit target sees them). Needle "
               f"= s1/s2 > {args.needle_ratio:g} and s1 > {args.needle_px:g} px at the camera")
        save_grid(os.path.join(out, f"grid_{kind}.jpg"), rows_, titles, getattr(args, "grid_width", 360), hdr)
    return res


if __name__ == "__main__":
    main()
