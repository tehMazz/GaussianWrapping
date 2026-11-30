"""Edit lobe: per-Gaussian cone of edit-supervised evidence + the s/e/r per-pixel maps (night analyst reply 19,
items 1-2; GLOSSARY.md section 9). CPU-only build: nothing in vse_s3's steps calls this yet (--k_source, items 3+,
will); with every default the existing pipeline is byte-identical.

Per Gaussian i of a model state (the k1 START state) and edit-target camera v (K0 + the stored fan targets on their
W > 0 pixels + warp-target cameras on their COVERED pixels only - uncovered / w_unc pixels are pre-edit anchors,
never edit supervision):

  W_iv   masked edit-supervised blend mass, by the gradient trick: render a constant per-Gaussian feature c_i = 1
         (colors_precomp) with requires_grad, L = sum_p m(p) C(p) with m = the edit mask, then
         dL/dc_i = sum_p m(p) w_i(p) (w_i(p) = the row's alpha T at pixel p). One forward + backward per camera;
         the residual channel rides in the SAME backward (L += sum_p m(p) res(p) C2(p)), so the per-row residual
         costs no extra render.
  mu_i   mean edit direction: norm(sum_v W_iv d_iv), d_iv = unit vector Gaussian -> camera v.
  rho_i  resultant length |sum_v W_iv d_iv| / sum_v W_iv in [0, 1]: 1 = all evidence from one direction,
         ~0 = opposite directions cancel (a single cone cannot represent it; the rho < rho_min share is reported
         as the trigger for a future SH confidence field).
  theta_i  cone half-angle: the W-weighted q-th percentile (--lobe_q 0.9) of the angle(d_iv, mu_i) over the views.
  c_i(d) directional confidence along a query direction d (Gaussian -> camera):
         clamp((cos(angle(d, mu_i)) - cos(theta_i + margin)) / (cos(theta_i) - cos(theta_i + margin)), 0, 1),
         margin = --lobe_margin_deg (15 deg soft falloff band); c_i = 0 when sum_v W_iv < 1 px (--lobe-internal
         MIN_PX) or rho_i < --lobe_rho_min (0.5).
  r_i    blend-weighted row residual over the edit-target cameras: sum_v sum_p m res w_i / sum_v sum_p m w_i.
  class  U/R/E/N vs the G0 rows through vg_orig_id (vse_s1.fresh_model: id k <-> G0 row k-1, newborns 0):
         N = newborn (no G0 counterpart), U = gate-fixed (vse_fv_train False), and among gate-trainable originals
         E = |dRGB(SH0)| >= --ev_delta_rgb (C0 x max channel |d f_dc|) OR |d alpha| >= --ev_delta_alpha
         (activated opacity), R = the rest. Edited-class rule (night analyst reply 23, item 3; CLS_RULE 2): with a
         wsum (each row's edit-supervised lobe mass), E and N count as edited ONLY when wsum >= 1 px - a
         delta-passing original without edit mass stays R, and a newborn without edit mass inherits the class of
         the row it was cloned / split from (the birth log's "parent"-inherited vg_lineage_id names the G0
         ancestor), falling back to U.

Maps (item 2; rendered through the existing render path, render_geom colors_precomp, bg 0, so each channel is
sum_i w_i(p) col_i and dividing by alpha = sum_i w_i(p) gives the blend-weighted mean):
  s(p) = sum_i w_i c_i(d) [i in E u N] / sum_i w_i   directionally-confident edited evidence
  e(p) = sum_i w_i [i in E u N] / sum_i w_i          edited-weight fraction (U and R rows never contribute)
  r(p) = sum_i w_i r_i / sum_i w_i                   blend-weighted row residual

Cache: save_lobe / load_lobe (vse_s3.k1_lobe keys <run>/k1/lobe.pt by the start-state sha256 + the build flags;
a mismatch returns None and the lobe is rebuilt, as beags.visibility.load_avf).
"""
import math
import os

import torch
import torch.nn.functional as F

from beags import vse_geom as vg

C0SH = 0.28209479177387814      # SH degree-0 constant (utils/sh_utils.C0): SH0 RGB = C0 * f_dc + 0.5

# Defaults = the flag defaults (vse_s3 --lobe_* / --ev_*); MIN_PX is the "sum_v W_iv < 1 px -> no confidence" floor.
MARGIN_DEG = 15.0
Q = 0.9
RHO_MIN = 0.5
MIN_PX = 1.0
EV_DELTA_RGB = 0.10
EV_DELTA_ALPHA = 0.20

# Row classes (int8). U = gate-fixed original, R = gate-trainable original the edit left alone, E = gate-trainable
# original the edit changed (colour or alpha), N = newborn (seed / densify child: no G0 counterpart).
U_CLS, R_CLS, E_CLS, N_CLS = 0, 1, 2, 3
CLASS_NAMES = {U_CLS: "U", R_CLS: "R", E_CLS: "E", N_CLS: "N"}
CLS_RULE = 2    # reply 23 item 3: E/N need edit mass; mass-less newborns inherit the birth parent's class
                # (cache-busting key: vse_s3.k1_lobe writes it into lobe.pt so pre-rule caches rebuild)


# ====================================================================== edit masks (which pixels supervise the edit)
def edit_mask(t):
    """(H, W) bool: the pixels of fit-target dict `t` that are EDIT supervision. Warp targets: the covered mask
    t["K"] = C_E only (their W also carries w_unc on uncovered pre-edit pixels, which are NOT edit supervision);
    every other target: W > 0 (the pixels its fit trains); a key target without a W map (valid everywhere): its K
    mask, else all pixels."""
    kind = t.get("kind") or t.get("group") or ""
    if kind == "warp":
        if t.get("K") is None:
            raise ValueError(f"warp target {t.get('name')!r} has no covered mask K (C_E); its W would count "
                             f"uncovered pre-edit pixels as edit supervision")
        return vg._sq(t["K"]).bool()
    if t.get("W") is not None:
        return vg._sq(t["W"]) > 0
    if t.get("K") is not None:
        return vg._sq(t["K"]).bool()
    cam = t["cam"]
    return torch.ones(int(cam.image_height), int(cam.image_width), dtype=torch.bool)


def entry_of(t):
    """Fit-target dict -> accumulate_edit_masses entry {cam, mask, target, name}."""
    return {"cam": t["cam"], "mask": edit_mask(t), "target": t.get("rgb"),
            "name": t.get("name", t["cam"].image_name)}


# ====================================================================== (a) masses + residuals (gradient trick)
def blend_grad(cam, g, pipe, m, res=None, render=None):
    """One forward + backward of the gradient trick at one camera. m (H, W): the edit mask (float); res (H, W) or
    None: a per-pixel residual to weight the second channel with. Returns (mass (N,), res_mass (N,) or None):
    mass_i = sum_p m(p) w_i(p), res_mass_i = sum_p m(p) res(p) w_i(p), both detached on g's device."""
    render = vg.render_geom if render is None else render
    dev = g._xyz.device
    n = g._xyz.shape[0]
    cols = torch.ones(n, 3, device=dev, requires_grad=True)
    m = vg._sq(m).float().to(dev)
    with torch.enable_grad():
        rgb = render(cam, g, pipe, colors=cols, require_depth=False)["rgb"]
        loss = (rgb[0] * m).sum()
        if res is not None:
            loss = loss + (rgb[1] * (m * vg._sq(res).float().to(dev))).sum()
        gr, = torch.autograd.grad(loss, cols)
    return gr[:, 0].detach(), (gr[:, 1].detach() if res is not None else None)


def accumulate_edit_masses(g, entries, pipe, render=None):
    """Masses over every entry ({cam, mask, target (3, H, W) or None, name}). Per entry with a target, the residual
    map res = mean_c |render(g) - target| (one extra no-grad render) weights the second gradient channel. Returns
    {"W" (N, V) float32 cpu, "centres" (V, 3) cpu, "names" [V], "res" (N,) cpu: the blend-weighted row residual
    over the entries WITH a target (0 where those see no mass)}."""
    render = vg.render_geom if render is None else render
    dev = g._xyz.device
    n = g._xyz.shape[0]
    W = torch.zeros(n, len(entries), dtype=torch.float32)
    res_num = torch.zeros(n, device=dev)
    centres, names, has_t = [], [], []
    for v, e in enumerate(entries):
        cam = e["cam"]
        res = None
        if e.get("target") is not None:
            with torch.no_grad():
                r = render(cam, g, pipe, require_depth=False)["rgb"]
            res = (r - e["target"].float().to(r.device)).abs().mean(0)
        mass, rmass = blend_grad(cam, g, pipe, e["mask"], res=res, render=render)
        W[:, v] = mass.float().cpu()
        if rmass is not None:
            res_num += rmass
        has_t.append(res is not None)
        centres.append(vg.View.from_camera(cam).centre)
        names.append(e.get("name", cam.image_name))
    ht = torch.tensor(has_t)
    den = W[:, ht].sum(1) if bool(ht.any()) else torch.zeros(n)
    res_row = torch.where(den > 0, res_num.float().cpu() / den.clamp_min(1e-12), torch.zeros(n))
    return {"W": W, "centres": torch.stack(centres).float(), "names": names, "res": res_row}


# ====================================================================== (b) per-row lobe statistics
def lobe_stats(W, xyz, centres, q=Q, rho_min=RHO_MIN, min_px=MIN_PX, chunk=32768):
    """Per-row cone from the (N, V) masses: mu (N, 3) mean direction, rho (N,) resultant length, theta (N,) the
    W-weighted q-th percentile angle to mu, wsum (N,), ok (N,) bool (wsum >= min_px AND rho >= rho_min), and
    rho_low_share = among the rows with wsum >= min_px, the share with rho < rho_min (the trigger for a future SH
    confidence field: a single cone cannot hold opposite-direction evidence)."""
    n, v = W.shape
    dev = W.device
    xyz = xyz.detach().float().to(dev)
    centres = centres.float().to(dev)
    if centres.shape[0] != v:
        raise ValueError(f"{v} mass columns but {centres.shape[0]} camera centres")
    mu = torch.zeros(n, 3, device=dev)
    rho = torch.zeros(n, device=dev)
    theta = torch.zeros(n, device=dev)
    wsum = W.sum(1)
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(i0 + chunk, n))
        d = F.normalize(centres[None, :, :] - xyz[sl, None, :], dim=-1)          # (c, V, 3) Gaussian -> camera
        s = (W[sl, :, None] * d).sum(1)                                          # (c, 3)
        mu[sl] = F.normalize(s, dim=-1)
        rho[sl] = s.norm(dim=-1) / wsum[sl].clamp_min(1e-12)
        ang = torch.acos((d * mu[sl][:, None, :]).sum(-1).clamp(-1.0, 1.0))      # (c, V)
        ang_s, order = torch.sort(ang, dim=1)
        cum = torch.gather(W[sl], 1, order).cumsum(1)
        thr = (float(q) * wsum[sl] * (1 - 1e-6))[:, None]
        idx = (cum < thr).sum(1).clamp(max=v - 1)                                # first index with cum >= q * wsum
        theta[sl] = torch.gather(ang_s, 1, idx[:, None])[:, 0]
    seen = wsum >= float(min_px)
    ok = seen & (rho >= float(rho_min))
    low = seen & (rho < float(rho_min))
    rho_low_share = float(low.float().sum() / seen.float().sum().clamp_min(1.0))
    return {"mu": mu, "rho": rho, "theta": theta, "wsum": wsum, "ok": ok, "rho_low_share": rho_low_share}


# ====================================================================== (c) directional confidence
def conf(lobe, dirs, margin_deg=None):
    """(N,) c_i(d) in [0, 1] for per-row unit query directions dirs (N, 3), Gaussian -> camera: 1 inside the cone
    (angle <= theta_i), a linear-in-cosine falloff over the margin band, 0 past theta_i + margin, and 0 wherever
    ok is False (too little mass or rho below the floor) or the cone is degenerate (theta ~ pi: cos(theta) ~
    cos(theta + margin) and c would saturate to 1 in EVERY direction - a bimodal row, e.g. 85/15 opposite masses,
    can reach theta ~ pi while still passing the rho floor, and must not claim confidence toward unseen sides)."""
    m = math.radians(float(lobe["margin_deg"] if margin_deg is None else margin_deg))
    dev = dirs.device
    mu, theta, ok = lobe["mu"].to(dev), lobe["theta"].to(dev), lobe["ok"].to(dev)
    cd = (F.normalize(dirs.float(), dim=-1) * mu).sum(-1).clamp(-1.0, 1.0)
    hi = torch.cos(theta)
    lo = torch.cos((theta + m).clamp(max=math.pi))
    den = hi - lo
    c = ((cd - lo) / den.clamp_min(1e-12)).clamp(0.0, 1.0)
    return torch.where(ok & (den > 1e-6), c, torch.zeros_like(c))


def conf_at(lobe, xyz, campos, margin_deg=None):
    """(N,) c_i along the direction Gaussian -> camera centre `campos` (3,)."""
    d = campos.float().to(xyz.device).reshape(1, 3) - xyz.detach().float()
    return conf(lobe, d, margin_deg=margin_deg)


# ====================================================================== (d) U/R/E/N row classes
@torch.no_grad()
def row_classes(g, g0, gate=None, delta_rgb=EV_DELTA_RGB, delta_alpha=EV_DELTA_ALPHA, wsum=None, min_px=MIN_PX):
    """(cls (N,) int8, counts {U, R, E, N}) of model g's rows vs the G0 rows (g0), matched through the vg_orig_id
    extra (vse_s1.fresh_model: id k <-> g0 row k-1, "zero" inheritance so seeds / densify children carry 0 = N).
    gate: (N,) bool update gate (True = trainable; default g.extras["vse_fv_train"], all-trainable when absent);
    gate-fixed originals are U. Among gate-trainable originals, E = the edit changed the row's base colour
    (C0 x max channel |d f_dc| >= delta_rgb, SH0 RGB units) or its alpha (|d sigmoid| >= delta_alpha), R = rest.
    wsum (reply 23 item 3, CLS_RULE 2): the rows' edit-supervised lobe masses (lobe_stats wsum). With it, E and N
    count as edited ONLY when wsum >= min_px (E additionally keeps the delta thresholds): a delta-passing original
    without edit mass stays R, and a newborn without edit mass inherits the class of the row it was cloned / split
    from (the birth log's "parent"-inherited vg_lineage_id extra names the G0 ancestor: the class of the row still
    carrying that vg_orig_id), falling back to U when the lineage is absent, 0 (seed descent) or the parent is
    gone. wsum None keeps the pre-rule behaviour (the delta thresholds alone)."""
    oid = g.extras.get("vg_orig_id")
    if oid is None:
        raise ValueError("row_classes needs the vg_orig_id extra (vse_s1.fresh_model registers it on every fit "
                         "start state)")
    oid = oid.reshape(-1).long()
    n, n0 = oid.shape[0], g0._xyz.shape[0]
    pos = oid[oid > 0]
    if pos.numel() and int(pos.max()) > n0:
        raise ValueError(f"vg_orig_id max {int(pos.max())} exceeds the {n0} G0 rows")
    if pos.numel() != torch.unique(pos).numel():
        raise ValueError("vg_orig_id has duplicate positive ids (the G0 match would be ambiguous)")
    dev = g._xyz.device
    cls = torch.full((n,), N_CLS, dtype=torch.int8, device=dev)
    m = oid > 0
    if bool(m.any()):
        j = oid[m] - 1
        act = getattr(g, "opacity_activation", torch.sigmoid)
        dc = g._features_dc.detach()[m].reshape(int(m.sum()), -1).float()
        dc0 = g0._features_dc.detach()[j].reshape(int(m.sum()), -1).float().to(dev)
        drgb = C0SH * (dc - dc0).abs().max(1).values
        da = (act(g._opacity.detach()[m].float()) - act(g0._opacity.detach()[j].float().to(dev))).abs().reshape(-1)
        if gate is None:
            gate = g.extras.get("vse_fv_train")
        gate_m = torch.ones(int(m.sum()), dtype=torch.bool, device=dev) if gate is None else \
            gate.reshape(-1).bool().to(dev)[m]
        changed = (drgb >= float(delta_rgb)) | (da >= float(delta_alpha))
        cls[m] = torch.where(~gate_m, torch.full_like(gate_m, U_CLS, dtype=torch.int8),
                             torch.where(changed, torch.full_like(gate_m, E_CLS, dtype=torch.int8),
                                         torch.full_like(gate_m, R_CLS, dtype=torch.int8)))
    if wsum is not None:
        wsum = wsum.reshape(-1).float().to(dev)
        if wsum.shape[0] != n:
            raise ValueError(f"wsum has {wsum.shape[0]} rows, the model {n}")
        has = wsum >= float(min_px)
        cls[(cls == E_CLS) & ~has] = R_CLS            # the deltas alone no longer make an original edited
        nb = (cls == N_CLS) & ~has
        if bool(nb.any()):
            child_cls = torch.full((int(nb.sum()),), U_CLS, dtype=torch.int8, device=dev)
            lin = g.extras.get("vg_lineage_id")
            if lin is not None and bool(m.any()):
                lin = lin.reshape(-1).long().to(dev)
                row_of = torch.full((n0 + 1,), -1, dtype=torch.long, device=dev)
                row_of[oid.to(dev)[m.to(dev)]] = torch.nonzero(m.to(dev), as_tuple=False).reshape(-1)
                li = lin[nb].clamp(0, n0)
                pr = row_of[li]
                okp = (li > 0) & (pr >= 0)
                child_cls[okp] = cls[pr[okp]]         # the parent's FINAL class (its own mass rule already applied)
            cls[nb] = child_cls
    return cls, {CLASS_NAMES[k]: int((cls == k).sum()) for k in CLASS_NAMES}


@torch.no_grad()
def row_deltas(g, g0):
    """(drgb (N,), dalpha (N,), orig (N,) bool): each row's |d SH0 RGB| (C0 x max channel |d f_dc|) and
    |d activated opacity| vs its matched G0 row (vg_orig_id), 0 on newborns (orig False). Reply 23 item 7: the
    row-change histograms of the calibration outputs."""
    oid = g.extras["vg_orig_id"].reshape(-1).long()
    n = oid.shape[0]
    dev = g._xyz.device
    m = oid > 0
    drgb = torch.zeros(n, device=dev)
    da = torch.zeros(n, device=dev)
    if bool(m.any()):
        j = oid[m] - 1
        act = getattr(g, "opacity_activation", torch.sigmoid)
        dc = g._features_dc.detach()[m].reshape(int(m.sum()), -1).float()
        dc0 = g0._features_dc.detach()[j].reshape(int(m.sum()), -1).float().to(dev)
        drgb[m] = C0SH * (dc - dc0).abs().max(1).values
        da[m] = (act(g._opacity.detach()[m].float())
                 - act(g0._opacity.detach()[j].float().to(dev))).abs().reshape(-1)
    return drgb, da, m.to(dev)


def edited_rows(cls):
    """(N,) bool: the rows that carry the edit in the maps (E u N). U and R rows never contribute to s or e."""
    return (cls == E_CLS) | (cls == N_CLS)


# ====================================================================== build (a-d in one call)
def build_lobe(g, g0, targets, pipe, margin_deg=MARGIN_DEG, q=Q, rho_min=RHO_MIN, min_px=MIN_PX,
               delta_rgb=EV_DELTA_RGB, delta_alpha=EV_DELTA_ALPHA, gate=None, render=None, keep_w=False):
    """The whole lobe of model g over fit-target dicts `targets` (K0 + stored fan targets + warp targets;
    entry_of/edit_mask picks each one's edit-supervised pixels). g0: the ORIGINAL GW model (row classes). Returns
    {mu, rho, theta, wsum, ok, res, cls (all per row, on CPU), counts, rho_low_share, e_cameras, centres,
    margin_deg, q, rho_min, min_px, delta_rgb, delta_alpha, n_rows; with keep_w also W (N, V)}."""
    entries = [entry_of(t) for t in targets]
    acc = accumulate_edit_masses(g, entries, pipe, render=render)
    st = lobe_stats(acc["W"], g._xyz.detach().cpu(), acc["centres"], q=q, rho_min=rho_min, min_px=min_px)
    cls, counts = row_classes(g, g0, gate=gate, delta_rgb=delta_rgb, delta_alpha=delta_alpha,
                              wsum=st["wsum"], min_px=min_px)
    lobe = {"mu": st["mu"].cpu(), "rho": st["rho"].cpu(), "theta": st["theta"].cpu(), "wsum": st["wsum"].cpu(),
            "ok": st["ok"].cpu(), "res": acc["res"].cpu(), "cls": cls.cpu(), "counts": counts,
            "rho_low_share": st["rho_low_share"], "e_cameras": list(acc["names"]), "centres": acc["centres"].cpu(),
            "margin_deg": float(margin_deg), "q": float(q), "rho_min": float(rho_min), "min_px": float(min_px),
            "delta_rgb": float(delta_rgb), "delta_alpha": float(delta_alpha), "n_rows": int(g._xyz.shape[0])}
    if keep_w:
        lobe["W"] = acc["W"]
    return lobe


# ====================================================================== (item 2) the s / e / r maps
@torch.no_grad()
def render_maps(cam, g, pipe, lobe, margin_deg=None, render=None, alpha_min=1e-4):
    """The per-pixel maps at one camera, rendered through the existing render path (render_geom colors_precomp,
    bg 0): colors = [c_i [E u N], [E u N], r_i], each rendered channel = sum_i w_i(p) col_i, divided by
    alpha(p) = sum_i w_i(p) (0 where alpha <= alpha_min). -> {"s", "e", "r" (H, W), "alpha" (H, W), "c" (N,)}."""
    render = vg.render_geom if render is None else render
    dev = g._xyz.device
    view = vg.View.from_camera(cam)
    c = conf_at(lobe, g._xyz, view.centre.to(dev), margin_deg=margin_deg)
    eN = edited_rows(lobe["cls"].to(dev)).float()
    cols = torch.stack([c * eN, eN, lobe["res"].to(dev).float()], dim=1)
    out = render(cam, g, pipe, colors=cols, require_depth=False)
    A = out["A"]
    norm = lambda ch: torch.where(A > alpha_min, ch / A.clamp_min(alpha_min), torch.zeros_like(ch))  # noqa: E731
    rgb = out["rgb"]
    return {"s": norm(rgb[0]).clamp(0, 1), "e": norm(rgb[1]).clamp(0, 1), "r": norm(rgb[2]).clamp_min(0),
            "alpha": A, "c": c}


# ====================================================================== (e) cache
def save_lobe(path, lobe, **meta):
    """torch.save the lobe + meta (e.g. start_state_sha256 and the build flags load_lobe will expect)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({**{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in lobe.items()}, **meta}, path)


def load_lobe(path, device="cpu", **expect):
    """The lobe at path, or None when missing or when a stored field differs from expect (stale cache: another
    start state or other build flags). Tensors move to `device`."""
    if not os.path.exists(path):
        return None
    lobe = torch.load(path, map_location="cpu", weights_only=False)
    if any(lobe.get(k) != v for k, v in expect.items()):
        return None
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in lobe.items()}
