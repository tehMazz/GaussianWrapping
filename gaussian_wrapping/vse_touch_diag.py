"""VSE touch diagnosis (reset test, no refit): do Gaussians that the PHOTOMETRIC targets of the fit never see still get
changed by the fit, and is that the far-view glitter? (user hypothesis, docs/handoff/HANDOFF_VSE.md 3d / 3e; voxel spec in the touch
workflow). GPU (one debug job, slurm/vse_touch_diag.sh). Nothing in the run dir is changed; everything goes to --out.

Inputs
  --model  the fitted state (default <run>/fan_fit/state.pt; the r3_unc05 fan state = w1s2 + --warp_uncovered orig)
  --start  the state the fit started from (default <s2_run>/key/state.pt, the S2 key state). Rows are matched by the
           extra vg_orig_id (> 0, unique). The S2 key-born rows (model vse_born_it == -2, vg_orig_id 0: rows of the
           start state) are matched to the start's vg_orig_id-0 rows by an exact, one-to-one xyz match where there is
           one; a model row still without a match is BORN (seed / densify child of the fit, or an unmatched key-born
           row: KEY-BORN rows are never removed by W-reset, they belong to the start).
  --run    the model's S3 run dir: K0, its stored arc targets (targets/<arc>/index.json of the fit arcs),
           fan_fit/metrics.json "warp_targets" (the warp-target training cameras of the fit, used == true) and
           args/fan_fit.json (the fit's warp flags: warp_seen, warp_uncovered, w_unc, unc_margin, unc_exclude_s,
           disc_rel; the CLI value where the record has none).

PHOTOMETRIC targets of the fit and the pixels they train (never a held-out camera; a name in ctx.held is an error):
  K0            valid_key
  arc targets   the stored W > 0
  warp cameras  W > 0 of vse_s3.warp_target_maps rebuilt with the fit's flags: C_E, + the seen-only pixels with
                --warp_seen 1, + the uncovered pixels vse_s3.uncovered_train_mask keeps with --warp_uncovered orig
                (S, D0 edges and the edge margin excluded); checked against the recorded per-camera shares
GEOMETRY cameras of the fit: ctx.prior_cams + ctx.probe_used (every --geom_stride-th): L_fs / L_n0 / L_hole / L_far /
  L_front run there and move xyz, scale, rotation and opacity (never colour) of the rows they see.

Per row (saved to rows.pt):
  evidence (photo)  loss-weighted blend mass: sum over the trained pixels of the photometric targets of alpha T (the
            gradient of sum(mask x R) w.r.t. colors_precomp = 1 through the differentiable rasterizer); --evidence_on
            model (rendered with the fitted model), start (with the start state; unmatched rows keep the model's), max
  evidence (all)    the same over every pixel of those cameras (what vis_stats' blend mass counted)
  evidence (geom)   the blend mass over every pixel of the geometry cameras (fitted model)
  change vs start (matched rows): dc = C0 x max |d f_dc| (RGB units), sh = C1 x max over RGB of ||d f_rest||_2,
            xyz = ||R0^T d xyz / s0|| (own sigmas of the start row), scale = max |d log s|, opacity = |d sigmoid|;
            colour score = max(dc, sh) / unit, geometry score = max(xyz, scale, opacity) / unit, score = the max of
            both (--change_units, default dc 0.02, sh 0.02, xyz 0.5, scale 0.1, opacity 0.05). touched = any
            parameter differs at all (bit-exact); changed = score > --change_min (1).

Variants (all rendered from CPU tensors; nothing is fitted):
  model        the fitted state as it is
  W-reset      matched rows: COLOUR (f_dc, f_rest) back to the start when the colour score > --change_min and the
               photometric evidence < --evidence_max; GEOMETRY (every other attribute + 3D filter) back when the
               geometry score > --change_min and BOTH the photometric and the geometry evidence are low. Born rows (not
               key-born) with low photometric evidence removed; start rows with vg_orig_id > 0, no model counterpart
               (split parents, pruned rows) and low start-state photometric evidence added back
  SH reset     f_rest of every matched row that is not colour-locked back to the start (born rows unchanged)
  DC only      f_rest = 0 on the rows the fit touched or bore (not colour-locked)
  DC only all  f_rest = 0 on every row that is not colour-locked; read against 'original DC only' (the original with
               f_rest = 0, scored as a reference): zeroing f_rest alone already changes the far views that much
  voxel hidden voxel grid (--voxel units) over the model AND the start rows. A voxel is photo-VISIBLE when one of its
               test points (--voxel_points rows: every row in it + its centre) projects into a photometric target on
               a TRAINED pixel and is NOT OCCLUDED there: D0 = 0, or z <= D0 (1 + --vis_tol) (D0 = the ORIGINAL GW
               depth), and with --vis_occluder d0+s also z <= s_enter (1 + --vis_tol) (s_enter: where the pixel ray
               enters the edit support S; the edit object sits there in the targets; points inside S grown by one
               voxel are exempt from it, the S entry cannot hide the object itself). geom-visible: the same over the
               geometry cameras, every pixel. hidden = not photo-visible and (unless --hidden_keep_s 1) not in S grown
               by one voxel. Inside photo-hidden voxels the matched rows' COLOUR goes back to the start; inside voxels
               hidden in both, their geometry too, born rows are removed and (--restore_start 1) start rows with no
               model counterpart are added back
  voxel box    a box behind the bulldozer as seen from K0: S's angular bounds in K0's frame + --box_pad at S's
               median depth, depth from S's MEDIAN depth to its farthest + --box_depth; voxels whose centre is in it,
               not in S (unless --box_keep_s 1) and OCCLUDED in K0 (z > D0_K0 (1 + vis_tol) or z > s_enter_K0 (1 +
               vis_tol)); the box voxels K0 sees are dropped (counted). Whole content back to the start.
               --box x0,y0,z0,x1,y1,z1 overrides it with a world AABB (still K0-occluded only)
  control      --control_seeds random photo-VISIBLE voxels outside S grown (and with --control_uncovered 1 not on
               a covered pixel of a far camera), until their CHANGED model rows reach the changed rows 'voxel hidden'
               resets (its reset rows when that is 0); whole content back to the start. The grid shows seed 0

Scored per variant on the far held-out cameras (>= --far_deg, vse_streak_eval's set), and on far_hull_in /
far_hull_out (vse_coverage.run_coverage's hull recipe: up from every held-out camera + E, hull_split of every held-out
camera, then intersected with far):
  glitter (covered / uncovered / keep px)  vse_coverage.glitter_split of the glitter map vs the ORIGINAL render,
                    as rates of the scored px of each class; keep px = scored, neither covered nor seen-only
  clean_edit_psnr   render vs the warped edit (E = K0 + the fit arcs' stored targets on the ORIGINAL D0) on covered px
  keep_clean_psnr   render vs the ORIGINAL render on keep px
  K0 / targets PSNR K0 vs the aligned key (valid px); --n_targets stored targets vs their image on W > 0 px
Reading: HELPS = keep-px glitter rate down by >= --verdict_rel or keep clean up by >= --verdict_db; COSTS THE EDIT =
clean edit, K0 or targets down by >= --verdict_db. Specificity (hypothesis line): NOT SPECIFIC when the controls' mean
far gain is >= --specific_ratio x that of 'voxel hidden', whatever the edit cost.
Grid (grid_far.jpg, >= 6 far rows, titled columns): Original GW | model | W-reset | SH reset | DC only | voxel hidden |
voxel box | control | rows changed (red; yellow: changed and in a photo-hidden voxel) | |model - voxel hidden|.

    python gaussian_wrapping/vse_touch_diag.py diag -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \\
        --run output/editing/vse/mip360_kitchen/s3/r3/r3_unc05 --s2_run output/editing/vse/mip360_kitchen/s2/depth_warp \\
        --hole depth --k_colour render --key_path output/editing/vace/mip360_kitchen/smoke/path.json \\
        --keyframe output/editing/vace/mip360_kitchen/smoke/keyframe.png --out output/editing/vse/mip360_kitchen/s3/r3/touch_r3_unc05
"""
import copy
import json
import math
import os
import sys
import time
from types import SimpleNamespace

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
import torch
import torch.nn.functional as F

C0 = 0.28209479177387814           # SH degree-0 constant (utils/sh_utils.C0)
C1 = 0.4886025119029199            # SH degree-1 constant (utils/sh_utils.C1)
CHANGE_UNITS = {"dc": 0.02, "sh": 0.02, "xyz": 0.5, "scale": 0.1, "opacity": 0.05}
COLOUR_COMP, GEOM_COMP = ("dc", "sh"), ("xyz", "scale", "opacity")
COLOUR_KEYS = ("_features_dc", "_features_rest")    # the colour attributes; every other one (+ 3D filter) = geometry
KEY_BORN_IT = -2                                     # vse_born_it of the S2 key-born rows (vse_s2.BORN_EARLIER)
EVIDENCE_BINS = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0)
GRID_COLS = ("model", "w_reset", "sh_reset", "dc_only", "voxel_hidden", "voxel_box", "control")
TITLES = {"model": "model (fitted state)",
          "w_reset": "W-reset (changed rows the photometric targets barely see -> start; their born rows removed)",
          "sh_reset": "SH reset (f_rest -> start, non-locked rows)",
          "dc_only": "DC only (f_rest = 0 on rows the fit touched or bore)",
          "voxel_hidden": "voxel hidden (voxels no photometric target sees -> start)",
          "voxel_box": "voxel box (behind the bulldozer, occluded in K0 -> start)",
          "control": "control (random visible voxels, as many changed rows -> start)"}
RED, YELLOW = (1.0, 0.15, 0.1), (1.0, 0.85, 0.1)


def log(msg):
    print(f"[vse_touch_diag] {msg} [{time.strftime('%H:%M:%S')}]", flush=True)


def add_args(p):
    import vse_streak_eval as se
    se.add_args(p)              # vse_s3's flags + --model, --near_deg / --far_deg, --glitter_*, --n_grid, --out
    p.add_argument("--start", default="", help="start state of the fit ('' = <s2_run>/key/state.pt)")
    p.add_argument("--change_min", type=float, default=1.0, help="changed: change score (max component / unit) > this")
    p.add_argument("--change_units", default="", help="override units, e.g. 'dc=0.02,sh=0.02,xyz=0.5,scale=0.1,"
                                                       "opacity=0.05' (dc / sh / opacity: RGB or alpha units; xyz: "
                                                       "own sigmas; scale: log units)")
    p.add_argument("--evidence_max", type=float, default=1.0,
                   help="low evidence: blend mass sum(alpha T) over the trained pixels (pixels) below this")
    p.add_argument("--evidence_on", choices=["model", "start", "max"], default="model",
                   help="photometric evidence rendered with the fitted model, the start state, or the larger")
    p.add_argument("--geom_stride", type=int, default=1, help="every n-th geometry camera (prior cams + probes)")
    p.add_argument("--voxel", type=float, default=0.2, help="voxel edge (scene units; 0.2 ~ 5 cm on kitchen)")
    p.add_argument("--vis_tol", type=float, default=0.02,
                   help="not occluded: z <= D0 (1 + this) (and z <= s_enter (1 + this) with --vis_occluder d0+s)")
    p.add_argument("--vis_occluder", choices=["d0", "d0+s"], default="d0+s",
                   help="occluders of the voxel test: the ORIGINAL surface D0, + the edit support S's entry depth")
    p.add_argument("--voxel_points", choices=["rows", "centre", "centre+centroid"], default="rows",
                   help="test points of a voxel (visible if any passes): every model / start row in it + its centre, "
                        "its centre, or its centre + the centroid of its rows")
    p.add_argument("--hidden_keep_s", type=int, choices=[0, 1], default=0,
                   help="0: voxels in S grown by one voxel are never 'hidden' nor control voxels (counted apart)")
    p.add_argument("--restore_start", type=int, choices=[0, 1], default=1,
                   help="voxel variants: also add back the start rows with no model counterpart in selected voxels")
    p.add_argument("--box", default="", help="world AABB x0,y0,z0,x1,y1,z1 for 'voxel box' ('' = behind S from K0)")
    p.add_argument("--box_depth", type=float, default=1.5, help="box: units behind S's farthest voxel (K0 depth)")
    p.add_argument("--box_pad", type=float, default=0.2, help="box: lateral padding (units at S's median depth)")
    p.add_argument("--box_keep_s", type=int, choices=[0, 1], default=0, help="box: keep voxels inside S")
    p.add_argument("--control_seed", type=int, default=0, help="first control seed")
    p.add_argument("--control_seeds", type=int, default=3, help="control variants (seeds control_seed + 0..n-1)")
    p.add_argument("--control_uncovered", type=int, choices=[0, 1], default=1,
                   help="1: control voxels are not on a covered pixel of a far held-out camera")
    p.add_argument("--n_targets", type=int, default=4, help="stored arc targets scored besides K0")
    p.add_argument("--diff_gain", type=float, default=4.0, help="|model - voxel hidden| tile gain")
    p.add_argument("--verdict_rel", type=float, default=0.10,
                   help="helps: keep-px glitter rate down by >= this fraction (or keep clean up by --verdict_db)")
    p.add_argument("--verdict_db", type=float, default=0.3, help="PSNR change (dB) read as a real effect / cost")
    p.add_argument("--specific_ratio", type=float, default=0.5,
                   help="NOT SPECIFIC: the controls' mean far gain >= this x the gain of 'voxel hidden'")
    p.add_argument("--hull_deg", type=float, default=30.0, help="vse_coverage.hull_split's nearest-E-camera angle")
    p.add_argument("--hull_tol_deg", type=float, default=3.0,
                   help="vse_coverage.hull_split's tolerance outside E's direction hull (when the rule takes one)")


# ====================================================================== pure parts (CPU tests)
def parse_units(spec=""):
    """CHANGE_UNITS updated from 'k=v,k=v' (unknown keys / non-positive values are errors)."""
    u = dict(CHANGE_UNITS)
    for part in [s.strip() for s in spec.split(",") if s.strip()]:
        k, _, v = part.partition("=")
        k = k.strip()
        if k not in u:
            raise ValueError(f"--change_units: unknown component {k!r} (known: {sorted(u)})")
        if not float(v) > 0:
            raise ValueError(f"--change_units: {k} must be > 0, got {v}")
        u[k] = float(v)
    return u


def match_rows(oid_model, oid_start):
    """(N,) long: the start row with the same vg_orig_id (> 0) as each model row, -1 where none (born rows carry 0).
    Duplicate positive ids in either state are an error (the match would be ambiguous)."""
    om, os_ = oid_model.reshape(-1).long().cpu(), oid_start.reshape(-1).long().cpu()
    for nm, v in (("model", om), ("start", os_)):
        pos = v[v > 0]
        if pos.numel() != torch.unique(pos).numel():
            raise ValueError(f"vg_orig_id has duplicate positive ids in the {nm} state")
    rows_s = (os_ > 0).nonzero().squeeze(1)
    idx = torch.full_like(om, -1)
    if rows_s.numel() == 0 or om.numel() == 0:
        return idx
    ids_s = os_[rows_s]
    order = torch.argsort(ids_s)
    ids_sorted, rows_sorted = ids_s[order], rows_s[order]
    pos = torch.searchsorted(ids_sorted, om).clamp(max=ids_sorted.numel() - 1)
    hit = (om > 0) & (ids_sorted[pos] == om)
    idx[hit] = rows_sorted[pos[hit]]
    return idx


def match_exact_xyz(xm, xs):
    """(M,) long: the row of xs with bit-identical xyz to each row of xm, -1 where none; only one-to-one matches (an
    xyz that occurs more than once on either side is ambiguous: -1)."""
    xm, xs = xm.float().contiguous().cpu(), xs.float().contiguous().cpu()
    out = torch.full((xm.shape[0],), -1, dtype=torch.long)
    if not xm.shape[0] or not xs.shape[0]:
        return out
    allk = torch.cat([xm.view(torch.int32), xs.view(torch.int32)])
    _, inv = torch.unique(allk, dim=0, return_inverse=True)
    im, is_ = inv[:xm.shape[0]], inv[xm.shape[0]:]
    U = int(inv.max()) + 1
    cm, cs = torch.bincount(im, minlength=U), torch.bincount(is_, minlength=U)
    where_s = torch.full((U,), -1, dtype=torch.long)
    where_s[is_] = torch.arange(xs.shape[0])
    ok = (cm[im] == 1) & (cs[im] == 1)
    out[ok] = where_s[im[ok]]
    return out


def quat_to_rot(q):
    """(N, 4) GW quaternions (r, x, y, z; normalised here) -> (N, 3, 3) rotations (columns = the local axes)."""
    q = F.normalize(q.float(), dim=-1)
    r, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
                        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
                        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def change_components(mt, st, idx, min_scale=1e-7):
    """Change of every matched model row (idx >= 0) vs its start row. mt / st: {attr: (N, ...) tensor} with _xyz,
    _features_dc (N, 1, 3), _features_rest (N, K, 3), _opacity (N, 1) logits, _scaling (N, 3) log scales, _rotation
    (N, 4). -> {dc, sh, xyz, scale, opacity: (N,) float (NaN on born rows), touched: (N,) bool (any attribute of mt
    that st has differs at all; False on born rows)}."""
    idx = idx.long()
    n = idx.numel()
    m = idx >= 0
    j = idx[m]
    out = {k: torch.full((n,), float("nan")) for k in CHANGE_UNITS}
    touched = torch.zeros(n, dtype=torch.bool)
    if j.numel():
        a = lambda k: mt[k][m].float()                                    # noqa: E731
        b = lambda k: st[k][j].float()                                    # noqa: E731
        out["dc"][m] = C0 * (a("_features_dc") - b("_features_dc")).abs().flatten(1).amax(1)
        if "_features_rest" in mt and mt["_features_rest"].shape[1] > 0:
            out["sh"][m] = C1 * (a("_features_rest") - b("_features_rest")).norm(dim=1).amax(-1)
        else:
            out["sh"][m] = 0.0
        R0 = quat_to_rot(b("_rotation"))
        s0 = torch.exp(b("_scaling")).clamp_min(min_scale)
        local = torch.einsum("ni,nij->nj", a("_xyz") - b("_xyz"), R0)
        out["xyz"][m] = (local / s0).norm(dim=1)
        out["scale"][m] = (a("_scaling") - b("_scaling")).abs().amax(1)
        out["opacity"][m] = (torch.sigmoid(a("_opacity")) - torch.sigmoid(b("_opacity"))).abs().reshape(-1)
        t = torch.zeros(int(m.sum()), dtype=torch.bool)
        for k in mt:
            if k in st:
                t |= (mt[k][m] != st[k][j]).reshape(t.numel(), -1).any(1)
        touched[m] = t
    out["touched"] = touched
    return out


def change_score(comp, units=None, keys=None):
    """(N,) max over the components `keys` (default all) of component / unit (NaN on born rows)."""
    units = units or CHANGE_UNITS
    keys = tuple(keys or CHANGE_UNITS)
    return torch.stack([comp[k] / float(units[k]) for k in keys], 1).amax(1)


def select_w_reset(score_c, score_g, ev_photo, ev_geom, idx, key_born, change_min, evidence_max):
    """W-reset row sets (N,) bool: reset_color = matched, colour score > change_min, photometric evidence low;
    reset_geom = matched, geometry score > change_min, photometric AND geometry evidence low; remove = born (no start
    row), not key-born (vse_born_it -2: rows of the start state), photometric evidence low."""
    matched = idx >= 0
    lowp = ev_photo.float() < float(evidence_max)
    lowg = ev_geom.float() < float(evidence_max)
    sc = torch.nan_to_num(score_c.float(), nan=-1.0)
    sg = torch.nan_to_num(score_g.float(), nan=-1.0)
    return {"reset_color": matched & (sc > float(change_min)) & lowp,
            "reset_geom": matched & (sg > float(change_min)) & lowp & lowg,
            "remove": ~matched & ~key_born.bool() & lowp}


def restore_start_rows(idx, oid_start, ev_start, evidence_max):
    """(Ns,) bool: start rows to add back in W-reset: vg_orig_id > 0 (a key-born start row cannot be told from one that
    moved), no model counterpart (split parents, pruned rows), start-state photometric evidence < evidence_max."""
    has = torch.zeros(oid_start.numel(), dtype=torch.bool)
    has[idx[idx >= 0]] = True
    return (oid_start.reshape(-1).cpu() > 0) & ~has & (ev_start.float().cpu() < float(evidence_max))


def evidence_bins(evidence, mask=None, edges=EVIDENCE_BINS):
    """{'[lo, hi)': rows} histogram of the evidence on mask (last bin open)."""
    e = evidence.float() if mask is None else evidence.float()[mask]
    out = {}
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else float("inf")
        out[f"[{lo:g}, {hi:g})"] = int(((e >= lo) & (e < hi)).sum())
    return out


def quantiles(x, qs=(0.5, 0.9, 0.99)):
    x = x.float()
    x = x[torch.isfinite(x)]
    if not x.numel():
        return {}
    if x.numel() > 1_000_000:                                             # torch.quantile's size limit
        x = x[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(0))[:1_000_000]]
    return {f"q{int(q * 100)}": float(torch.quantile(x, q)) for q in qs}


def voxelize(xyz, voxel):
    """Sparse voxel grid of the points. -> {origin (3,), dims (3,) long, voxel, keys (V,) sorted, inv (N,) voxel id of
    each point, counts (V,), centres (V, 3), centroids (V, 3)}."""
    xyz = xyz.float()
    if xyz.numel() == 0:
        raise ValueError("voxelize: no points")
    origin = torch.floor(xyz.min(0).values / voxel) * voxel
    ijk = torch.floor((xyz - origin) / voxel).long()
    dims = ijk.max(0).values + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    keys, inv, counts = torch.unique(key, return_inverse=True, return_counts=True)
    vi = torch.stack([keys // (dims[1] * dims[2]), (keys // dims[2]) % dims[1], keys % dims[2]], 1)
    centres = origin + (vi.float() + 0.5) * voxel
    cs = torch.zeros(keys.numel(), 3).index_add_(0, inv, xyz)
    return {"origin": origin, "dims": dims, "voxel": float(voxel), "keys": keys, "inv": inv, "counts": counts,
            "centres": centres, "centroids": cs / counts[:, None].float()}


def voxel_lookup(vox, xyz):
    """(M,) voxel id (index into vox["keys"]) of each point, -1 outside every voxel of the grid."""
    ijk = torch.floor((xyz.float() - vox["origin"]) / vox["voxel"]).long()
    dims = vox["dims"]
    inside = ((ijk >= 0) & (ijk < dims)).all(1)
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    keys = vox["keys"]
    out = torch.full((xyz.shape[0],), -1, dtype=torch.long)
    if not keys.numel():
        return out
    pos = torch.searchsorted(keys, key).clamp(max=keys.numel() - 1)
    hit = inside & (keys[pos] == key)
    out[hit] = pos[hit]
    return out


def voxel_test_points(vox, xyz, mode="rows"):
    """[(points (M, 3), voxel ids (M,))] of the voxel test: 'rows' every point voxelized (xyz, ids vox['inv']) + the
    voxel centres; 'centre' the centres; 'centre+centroid' the centres and the centroids of the points."""
    V = vox["keys"].numel()
    ar = torch.arange(V)
    groups = [(vox["centres"], ar)]
    if mode == "rows":
        groups.append((xyz.float(), vox["inv"]))
    elif mode == "centre+centroid":
        groups.append((vox["centroids"], ar))
    elif mode != "centre":
        raise ValueError(f"voxel test points {mode!r}")
    return groups


def _pix(img, row, col, inside, fill=0.0, dtype=None):
    from beags import vse_geom as vg
    img = vg._sq(img).to(row.device)
    out = torch.full(row.shape, fill, dtype=dtype or img.dtype, device=row.device)
    out[inside] = img[row[inside], col[inside]].to(out.dtype)
    return out


def depth_visible(points, view, D0, tol_rel, pix_mask=None, s_enter=None, s_exempt=None):
    """(M,) bool: the point projects into the view (on a pixel of pix_mask when given) and is NOT OCCLUDED there:
    D0 = 0 (no original surface) or z <= D0 (1 + tol_rel), and with s_enter (camera z where the pixel ray enters the
    edit support S, +inf where it does not) also z <= s_enter (1 + tol_rel), except for the s_exempt points ((M,)
    bool: those inside S, the edit object itself, which the S entry cannot occlude). A point in front of the original
    surface is in plain view (rendered and supervised)."""
    from beags import vse_geom as vg
    col, row, z, inside = vg.project(view.to(points.device), points.float())
    d0 = _pix(D0.float(), row, col, inside)
    ok = inside & ((d0 <= 0) | (z <= d0 * (1 + tol_rel)))
    if pix_mask is not None:
        ok &= _pix(pix_mask.bool(), row, col, inside, False, torch.bool)
    if s_enter is not None:
        se_ = _pix(s_enter.float(), row, col, inside, float("inf"))
        behind = z > se_ * (1 + tol_rel)
        if s_exempt is not None:
            behind &= ~s_exempt.bool().to(behind.device)
        ok &= ~behind
    return ok


def depth_on_surface(points, view, D0, tol_rel, pix_mask=None):
    """(M,) bool: the old 'on the original surface' rule: D0 > 0 and |z - D0| <= tol_rel D0 (a statistic only)."""
    from beags import vse_geom as vg
    col, row, z, inside = vg.project(view.to(points.device), points.float())
    d0 = _pix(D0.float(), row, col, inside)
    ok = inside & (d0 > 0) & ((z - d0).abs() <= tol_rel * d0)
    if pix_mask is not None:
        ok &= _pix(pix_mask.bool(), row, col, inside, False, torch.bool)
    return ok


def occluded_in(points, view, D0, tol_rel, s_enter=None):
    """(M,) bool: the point projects into the view and lies behind the original surface (D0 > 0, z > D0 (1 +
    tol_rel)) or behind the S entry (z > s_enter (1 + tol_rel))."""
    from beags import vse_geom as vg
    col, row, z, inside = vg.project(view.to(points.device), points.float())
    d0 = _pix(D0.float(), row, col, inside)
    occ = (d0 > 0) & (z > d0 * (1 + tol_rel))
    if s_enter is not None:
        occ |= z > _pix(s_enter.float(), row, col, inside, float("inf")) * (1 + tol_rel)
    return inside & occ


def visible_voxels(groups, V, cams, tol_rel, rule="visible"):
    """(V,) bool voxels visible in at least one camera and (V,) int number of cameras that see them. groups:
    [(points, ids)] or [(points, ids, s_exempt)] (voxel_test_points' pairs, + the points inside S); cams: iterable of
    (view, D0, pix_mask or None, s_enter or None); rule 'visible' (depth_visible) or 'surface' (depth_on_surface;
    s_enter unused). A voxel is visible in a camera when one of its test points passes."""
    dev = groups[0][0].device
    n = torch.zeros(V, dtype=torch.int32, device=dev)
    for view, D0, pm, s_en in cams:
        v = torch.zeros(V, dtype=torch.bool, device=dev)
        for grp in groups:
            P, ids = grp[0], grp[1]
            ex = grp[2] if len(grp) > 2 else None
            ok = depth_visible(P, view, D0, tol_rel, pm, s_en, ex) if rule == "visible" else \
                depth_on_surface(P, view, D0, tol_rel, pm)
            v[ids.to(dev)[ok]] = True
        n += v.int()
    return n > 0, n


def parse_box(spec):
    """'x0,y0,z0,x1,y1,z1' -> {'kind': 'world', lo (3,), hi (3,)}; lo <= hi per axis."""
    v = [float(x) for x in spec.split(",")]
    if len(v) != 6:
        raise ValueError(f"--box wants x0,y0,z0,x1,y1,z1, got {spec!r}")
    lo, hi = torch.tensor(v[:3]), torch.tensor(v[3:])
    if (lo > hi).any():
        raise ValueError(f"--box: lo {v[:3]} > hi {v[3:]}")
    return {"kind": "world", "lo": lo, "hi": hi}


def box_behind(s_centres, R, t, pad, depth):
    """The box behind the support S as seen from the key camera (x_cam = x @ R + t): angular bounds u = x/z, v = y/z
    of S's occupied voxel centres widened by pad / (S's median depth), z from S's MEDIAN depth (not its nearest
    voxel: the table in front of the bulldozer is not behind it) to its farthest + depth. -> {'kind': 'key_frustum',
    u0, u1, v0, v1, z0, z1, z_median, z_min}."""
    p = s_centres.float() @ R.float() + t.float()
    p = p[p[:, 2] > 1e-6]
    if not p.shape[0]:
        raise ValueError("box_behind: S lies behind the key camera")
    u, v, z = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2], p[:, 2]
    zm = float(z.median())
    du = float(pad) / max(zm, 1e-6)
    return {"kind": "key_frustum", "u0": float(u.min()) - du, "u1": float(u.max()) + du, "v0": float(v.min()) - du,
            "v1": float(v.max()) + du, "z0": zm, "z1": float(z.max()) + float(depth), "z_median": zm,
            "z_min": float(z.min())}


def in_box(points, box, R=None, t=None):
    """(M,) bool: points inside the box (world AABB, or key_frustum in the key camera frame R, t)."""
    if box["kind"] == "world":
        return ((points >= box["lo"].to(points)) & (points <= box["hi"].to(points))).all(1)
    p = points.float() @ R.float().to(points.device) + t.float().to(points.device)
    z = p[:, 2]
    zc = z.clamp_min(1e-6)
    u, v = p[:, 0] / zc, p[:, 1] / zc
    return ((z >= box["z0"]) & (z <= box["z1"]) & (u >= box["u0"]) & (u <= box["u1"]) & (v >= box["v0"])
            & (v <= box["v1"]))


def sample_control(cand, counts, target, seed=0):
    """Random voxels among cand ((V,) bool) until the rows counted inside (counts: e.g. the changed model rows per
    voxel) reach target: a random order of the candidates, the shortest prefix whose count is >= target (all of them
    when they hold fewer). -> ((V,) bool, count)."""
    ids = cand.nonzero().squeeze(1)
    sel = torch.zeros_like(cand)
    if not ids.numel() or target <= 0:
        return sel, 0
    perm = ids[torch.randperm(ids.numel(), generator=torch.Generator().manual_seed(int(seed)))]
    cum = torch.cumsum(counts[perm].long(), 0)
    k = int(torch.searchsorted(cum, torch.tensor(int(target)))) + 1
    k = min(k, perm.numel())
    sel[perm[:k]] = True
    return sel, int(cum[k - 1])


def voxel_rows(sel, inv_model, idx, start_vox, restore=True):
    """Rows a voxel selection touches. sel (V,) bool; inv_model (N,) voxel of each model row; idx (N,) start row of
    each model row (-1 born); start_vox (Ns,) voxel of each start row by its start position (-1 outside the grid).
    -> (reset (N,): matched rows with the model or the start position in a selected voxel; remove (N,): born rows in a
    selected voxel; add (Ns,): start rows with no model counterpart in a selected voxel (restore only))."""
    in_m = sel[inv_model]
    s_in = torch.zeros(start_vox.numel(), dtype=torch.bool)
    ok = start_vox >= 0
    s_in[ok] = sel[start_vox[ok]]
    matched = idx >= 0
    reset = matched & (in_m | s_in[idx.clamp_min(0)])
    remove = ~matched & in_m
    add = torch.zeros_like(s_in)
    if restore:
        has = torch.zeros(start_vox.numel(), dtype=torch.bool)
        has[idx[matched]] = True
        add = s_in & ~has
    return reset, remove, add


def removed_without_replacement(remove, add, inv_model, start_vox):
    """Removed model rows whose voxel gets no start row back (holes the far views may show)."""
    if remove is None or not bool(remove.any()):
        return 0
    rv = inv_model[remove]
    if add is None or not bool(add.any()):
        return int(rv.numel())
    av = start_vox[add]
    return int((~torch.isin(rv, av[av >= 0])).sum())


def apply_variant(mt, mf, st, sf, idx, reset=None, reset_color=None, reset_geom=None, remove=None, add=None,
                  sh_start=None, sh_zero=None):
    """A variant's row tensors from the model's (mt {attr: (N, ...)}, mf (N, 1) 3D filter) and the start's (st, sf):
    reset rows take every attribute + the 3D filter of their start row; reset_color rows the colour attributes
    (COLOUR_KEYS); reset_geom rows every other attribute + the 3D filter; sh_start rows (matched) take the start
    f_rest; sh_zero rows get f_rest = 0; remove rows are dropped; add start rows are appended. Only matched rows are
    reset. -> (tensors, filter, {reset, reset_color, reset_geom, removed, added, sh_start, sh_zero})."""
    n = idx.numel()
    z = torch.zeros(n, dtype=torch.bool)
    m = idx >= 0
    reset = z if reset is None else reset & m
    rc = (z if reset_color is None else reset_color & m) | reset
    rg = (z if reset_geom is None else reset_geom & m) | reset
    sh_start = z if sh_start is None else sh_start & m
    sh_zero = z if sh_zero is None else sh_zero
    out = {k: v.clone() for k, v in mt.items()}
    filt = mf.clone()
    for k in out:
        r = rc if k in COLOUR_KEYS else rg
        if r.any():
            out[k][r] = st[k][idx[r]].to(out[k].dtype)
    if rg.any():
        filt[rg] = sf[idx[rg]].to(filt.dtype)
    if "_features_rest" in out:
        if sh_start.any():
            out["_features_rest"][sh_start] = st["_features_rest"][idx[sh_start]].to(out["_features_rest"].dtype)
        if sh_zero.any():
            out["_features_rest"][sh_zero] = 0
    info = {"reset": int(reset.sum()), "reset_color": int((rc & ~reset).sum()), "reset_geom": int((rg & ~reset).sum()),
            "removed": 0, "added": 0, "sh_start": int(sh_start.sum()), "sh_zero": int(sh_zero.sum())}
    if remove is not None and remove.any():
        keep = ~remove
        out = {k: v[keep] for k, v in out.items()}
        filt = filt[keep]
        info["removed"] = int(remove.sum())
    if add is not None and add.any():
        out = {k: torch.cat([v, st[k][add].to(v.dtype)]) for k, v in out.items()}
        filt = torch.cat([filt, sf[add].to(filt.dtype)])
        info["added"] = int(add.sum())
    return out, filt, info


def pick_targets(arc_names, n=4):
    """Which stored targets to score: [(arc, position)] from {arc: [names]} in arc order: the last (widest) target of
    each arc, then the middle ones, then the first ones, until n (no duplicates)."""
    out = []
    for pick in (lambda L: len(L) - 1, lambda L: len(L) // 2, lambda L: 0):
        for arc, L in arc_names.items():
            if len(out) >= n:
                return out
            if L and (arc, pick(L)) not in out:
                out.append((arc, pick(L)))
    return out[:n]


def fit_train_names(key_name, arc_targets, warp_block, held_names):
    """Photometric targets of the fit: K0 + the stored targets of the fit arcs ({arc: [names]}) + the used warp-target
    cameras (fan_fit/metrics.json "warp_targets" per_camera, used == true). A held-out camera is an error. -> {'key',
    'arc', 'warp': [names]}."""
    warp = [] if not warp_block else [n for n, v in warp_block.get("per_camera", {}).items() if v.get("used")]
    arcs = [nm for L in arc_targets.values() for nm in L]
    bad = sorted(set(warp + arcs + [key_name]) & set(held_names))
    if bad:
        raise ValueError(f"training cameras of the fit {bad} are held-out evaluation cameras")
    return {"key": [key_name], "arc": arcs, "warp": warp}


def fit_flags(args, rec):
    """The fit's warp-target flags: a copy of args with the values of args/fan_fit.json (rec) for vse_s3.WARP_FLAGS,
    UNC_FLAGS and disc_rel (the CLI value where rec has none). -> (namespace, {flag: value used})."""
    keys = ("warp_targets", "warp_stride", "w_warp", "p_warp", "warp_min_cov", "warp_seen", "warp_uncovered", "w_unc",
            "unc_margin", "unc_exclude_s", "disc_rel")
    ns = copy.copy(args)
    for k in keys:
        if k in (rec or {}):
            setattr(ns, k, rec[k])
    return ns, {k: getattr(ns, k, None) for k in keys}


def rel_change(a, b):
    return None if a is None or b is None or a == 0 else (b - a) / a


def far_gains(m, v):
    """Far gain of variant v over the model m: keep_glitter = relative DROP of the keep-px glitter rate (+ = less
    glitter), keep_clean_db = keep clean PSNR change."""
    gr = rel_change(m.get("glitter_rate_keep"), v.get("glitter_rate_keep"))
    dk = None if m.get("keep_clean_psnr") is None or v.get("keep_clean_psnr") is None else \
        v["keep_clean_psnr"] - m["keep_clean_psnr"]
    return {"keep_glitter": None if gr is None else -gr, "keep_clean_db": dk}


def verdict(name, m, v, rel=0.10, db=0.3, ref=None):
    """One line of variant v vs the model m (flat dicts: far set + k0_psnr / targets_psnr / rows): glitter rate on
    covered / uncovered / keep px, keep clean, clean edit, K0, targets, rows; the reading HELPS (keep-px glitter rate
    down by >= rel or keep clean up by >= db), HURTS (the opposite), COSTS THE EDIT (clean edit, K0 or targets down by
    >= db). ref = (original, reference variant) flat dicts: the reference's own keep clean vs the original is
    printed, and 'confounded' is set when it is not above the variant's keep clean by >= db (the change the reference
    alone makes is as large as what is read)."""
    f = lambda x: "n/a" if x is None else f"{x:+.2f}"                     # noqa: E731
    pc = lambda x: "n/a" if x is None else f"{100 * x:.2f}%"              # noqa: E731
    d = lambda k: None if m.get(k) is None or v.get(k) is None else v[k] - m[k]   # noqa: E731
    gr = rel_change(m.get("glitter_rate_keep"), v.get("glitter_rate_keep"))
    dk, dc, d0, dt = d("keep_clean_psnr"), d("clean_edit_psnr"), d("k0_psnr"), d("targets_psnr")
    helps = (gr is not None and gr <= -rel) or (dk is not None and dk >= db)
    hurts = (gr is not None and gr >= rel) or (dk is not None and dk <= -db)
    cost = any(x is not None and x <= -db for x in (d0, dt, dc))
    read = "HELPS" if helps and not hurts else ("HURTS" if hurts and not helps else
                                                ("MIXED" if helps else "NO CLEAR EFFECT"))
    read += ", COSTS THE EDIT" if cost else ", edit kept"
    conf = False
    extra = ""
    if ref is not None:
        rk = ref[1].get("keep_clean_psnr")
        conf = rk is not None and v.get("keep_clean_psnr") is not None and rk < v["keep_clean_psnr"] + db
        extra = (f"; reference {ref[1].get('name', 'ref')}: keep clean {'n/a' if rk is None else f'{rk:.2f}'} dB vs "
                 f"the original, keep-px glitter {pc(ref[1].get('glitter_rate_keep'))}"
                 + (" (CONFOUNDED: the reference alone changes the keep px as much)" if conf else ""))
    rows = v.get("rows", {})
    line = (f"{name}: glitter covered {pc(m.get('glitter_rate_cov'))} -> {pc(v.get('glitter_rate_cov'))}, uncovered "
            f"{pc(m.get('glitter_rate_unc'))} -> {pc(v.get('glitter_rate_unc'))}, keep px "
            f"{pc(m.get('glitter_rate_keep'))} -> {pc(v.get('glitter_rate_keep'))} "
            f"({'n/a' if gr is None else f'{100 * gr:+.0f}%'}); keep clean {f(dk)} dB, clean edit {f(dc)} dB, K0 "
            f"{f(d0)} dB, targets {f(dt)} dB; rows reset {rows.get('reset', 0)} (colour {rows.get('reset_color', 0)}, "
            f"geometry {rows.get('reset_geom', 0)}) / removed {rows.get('removed', 0)} / added {rows.get('added', 0)}"
            f"{extra} -> {read}")
    return line, {"helps": bool(helps), "hurts": bool(hurts), "costs_edit": bool(cost), "confounded": bool(conf)}


def mean_gains(gl):
    """Mean of each gain over a list of far_gains dicts (None ignored) and the spread (min, max)."""
    out = {}
    for k in ("keep_glitter", "keep_clean_db"):
        xs = [g[k] for g in gl if g.get(k) is not None]
        out[k] = float(np.mean(xs)) if xs else None
        out[k + "_range"] = [float(min(xs)), float(max(xs))] if xs else None
    return out


def hypothesis_line(flags, gains=None, ctrl_gains=(), ratio=0.5, rel=0.10, db=0.3):
    """The reading of the user's hypothesis from the verdict flags of voxel_hidden and w_reset and the far gains of
    voxel_hidden vs the controls (far_gains dicts; specificity is judged on the far gains alone, whatever the
    edit cost of the control)."""
    h, w = (flags.get(k, {}) for k in ("voxel_hidden", "w_reset"))
    fix = [k for k, x in (("voxel hidden", h), ("W-reset", w)) if x.get("helps") and not x.get("costs_edit")]
    if not fix:
        return ("HYPOTHESIS NOT SUPPORTED: resetting the rows the photometric targets of the fit do not see (voxel "
                "hidden, W-reset) does not clean the far views without costing the edit; the glitter comes from rows "
                "those targets see")
    if "voxel hidden" in fix and ctrl_gains:
        hg = (gains or {}).get("voxel_hidden", {})
        cm = mean_gains(list(ctrl_gains))
        bar = {"keep_glitter": rel, "keep_clean_db": db}
        ns = [k for k in bar if hg.get(k) is not None and hg[k] >= bar[k] and cm.get(k) is not None
              and cm[k] >= ratio * hg[k]]
        if ns:
            return (f"NOT SPECIFIC: {', '.join(fix)} help, but the random visible-voxel controls (n = "
                    f"{len(ctrl_gains)}) gain >= {ratio:g}x as much on {', '.join(ns)}: the reset helps by undoing "
                    f"the fit in general, not because the photometric targets do not see the rows")
    note = "" if "voxel hidden" in fix else " (W-reset only: the control is matched to 'voxel hidden', not to it)"
    return (f"HYPOTHESIS SUPPORTED: {', '.join(fix)} clean the far views at no edit cost and the controls do not "
            f"match it{note}: rows unseen by the photometric targets of the fit do get changed and make glitter (gate "
            f"their updates: --evidence_gate / --vis_gate / --lambda_keep)")


def changed_tile(base_rgb, m_changed, m_hidden):
    """(3, H, W): the render in dim grey, alpha mass of changed rows red, of changed rows in a hidden voxel yellow."""
    import vse_streak_eval as se
    g = se.grey(base_rgb).clamp(0, 1) * 0.45
    tot = (m_changed + m_hidden).clamp(0, 1)
    out = g[None] * (1 - tot)[None]
    for col, m in ((RED, m_changed), (YELLOW, m_hidden)):
        out = out + torch.tensor(col, dtype=out.dtype, device=out.device)[:, None, None] * m.clamp(0, 1)[None]
    return out.clamp(0, 1)


def diff_tile(a, b, gain=4.0):
    """(3, H, W) grey: mean |a - b| over RGB x gain."""
    d = ((a.float() - b.float().to(a.device)).abs().mean(0) * gain).clamp(0, 1)
    return d[None].repeat(3, 1, 1)


def camera_sums(rgb, c, ratio=2.0, floor=0.02):
    """Per-camera sums of one render vs the camera's cache c {C, seen, rgb_w, r0, L_ref, mask}: vse_streak_eval's
    hf sums, vse_coverage's glitter split (+ glitter on keep px), covered and keep error sums."""
    import vse_streak_eval as se
    import vse_coverage as vc
    d = rgb.device
    C, seen, mask = c["C"].to(d), c["seen"].to(d), c["mask"].to(d)
    L, Lr = se.abs_laplacian(rgb), c["L_ref"].to(d)
    gl = vc.glitter_mask(L, Lr, mask, ratio, floor)
    keep = vc.keep_mask(C, seen, mask)
    return {**se.hf_sums(L, Lr, mask, ratio, floor), **vc.glitter_split(gl, C, seen, mask),
            "glitter_keep": int((gl & keep).sum()),
            **vc.covered_err_sums(rgb, c["rgb_w"].float().to(d), C, mask),
            **vc.keep_err_sums(rgb, c["r0"].float().to(d), C, seen, mask)}


def aggregate(per, names):
    """Set metrics from per-camera sums: glitter share and rates on covered / uncovered / keep px, hf ratio, clean
    edit / keep clean PSNR."""
    import vse_streak_eval as se
    import vse_coverage as vc
    if not names:
        return {"cameras": 0}
    S = lambda k: sum(per[n].get(k, 0) for n in names)                   # noqa: E731
    return {"cameras": len(names), "scored_px": S("n"), "glitter_px": S("glitter"),
            "glitter_share": se.ratio_of(S("glitter"), S("n")), "hf_ratio": se.ratio_of(S("sum"), S("sum_ref")),
            "glitter_cov_px": S("glitter_cov"), "glitter_unc_px": S("glitter_unc"),
            "glitter_seen_only_px": S("glitter_seen_only"), "glitter_keep_px": S("glitter_keep"),
            "scored_cov_px": S("scored_cov"), "scored_unc_px": S("scored_unc"), "keep_px": S("keep_px"),
            "glitter_rate_cov": se.ratio_of(S("glitter_cov"), S("scored_cov")),
            "glitter_rate_unc": se.ratio_of(S("glitter_unc"), S("scored_unc")),
            "glitter_rate_keep": se.ratio_of(S("glitter_keep"), S("keep_px")),
            "clean_edit_psnr": vc.psnr_from(S("se_cov"), S("n_cov")),
            "keep_clean_psnr": vc.psnr_from(S("se_keep"), S("n_keep"))}


def hull_sets(held_views, held_names, far_names, e_views, e_centres, pivot, hull_deg, hull_tol_deg=None):
    """vse_coverage.run_coverage's edit-camera hull recipe: up = camera_up over every held-out camera + E (e_centres[0]
    = K0), hull_split of every held-out camera (with hull_tol_deg when the rule takes one); far_hull_* = the hull sets
    intersected with far. Whatever per-camera fields hull_split returns are kept (the rule lives in vse_coverage).
    -> (sets {hull_in, hull_out, far_hull_in, far_hull_out}, per camera {outside, nearest_edit_deg, + the rule's
    fields}, up)."""
    import inspect
    import vse_coverage as vc
    up = vc.camera_up([v.R.cpu().numpy() for v in list(held_views) + list(e_views)])
    kw = {}
    if hull_tol_deg is not None and "hull_tol_deg" in inspect.signature(vc.hull_split).parameters:
        kw["hull_tol_deg"] = float(hull_tol_deg)
    hs = vc.hull_split(np.stack([v.centre.cpu().numpy() for v in held_views]),
                       np.stack([v.forward.cpu().numpy() for v in held_views]),
                       np.stack([np.asarray(c, float).reshape(3) for c in e_centres]),
                       np.stack([v.forward.cpu().numpy() for v in e_views]), pivot, up, hull_deg, **kw)
    n_ = len(held_names)
    cols = {k: v for k, v in hs.items() if isinstance(v, np.ndarray) and v.shape == (n_,) and k != "nearest"}
    per = {}
    for i, n in enumerate(held_names):
        per[n] = {k: (bool(v[i]) if v.dtype == bool else float(v[i])) for k, v in cols.items()}
        per[n]["nearest_edit_deg"] = float(hs["nearest_deg"][i])
        per[n]["outside"] = bool(hs["outside"][i])
    far = set(far_names)
    sets = {"hull_in": [n for n in held_names if not per[n]["outside"]],
            "hull_out": [n for n in held_names if per[n]["outside"]]}
    sets["far_hull_in"] = [n for n in sets["hull_in"] if n in far]
    sets["far_hull_out"] = [n for n in sets["hull_out"] if n in far]
    return sets, per, up


def jsonable(x):
    """Plain JSON types from tensors / numpy values inside dicts, lists and tuples (non-finite floats -> None)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if torch.is_tensor(x):
        return jsonable(x.item() if x.numel() == 1 and x.dim() == 0 else x.tolist())
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def training_evidence(cams, g, mass_fn):
    """Blend mass over cams [(cam, pixel mask or None)]: mass_fn(cam, g, mask) -> (N, 2) [sum over the masked pixels,
    over all pixels] of alpha T. -> (masked (N,), all (N,), cameras where the masked mass is > 0 (N,))."""
    ev, ea, n = None, None, None
    for cam, mask in cams:
        v = mass_fn(cam, g, mask).float().cpu()
        ev = v[:, 0].clone() if ev is None else ev + v[:, 0]
        ea = v[:, 1].clone() if ea is None else ea + v[:, 1]
        n = (v[:, 0] > 0).int() if n is None else n + (v[:, 0] > 0).int()
    return ev, ea, n


# ====================================================================== GPU parts
def load_tensors(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def blend_mass(cam, g, pipe, mask=None):
    """(N, 2) loss-weighted blend mass of every row in one view: column 0 = sum over the mask pixels of alpha T, column
    1 = over all pixels. The gradient of sum(mask x R) + sum(G) w.r.t. colors_precomp = 1 through the differentiable
    rasterizer (render_ours): d rgb_c(pixel) / d colour_c(row) = alpha T of the row at the pixel."""
    from beags import vse_geom as vg
    dev = g.get_xyz.device
    cols = torch.ones(g.get_xyz.shape[0], 3, device=dev, requires_grad=True)
    with torch.enable_grad():
        rgb = vg.render_geom(cam, g, pipe, colors=cols)["rgb"]
        m = torch.ones_like(rgb[0]) if mask is None else vg._sq(mask).float().to(dev)
        loss = (rgb[0] * m).sum() + rgb[1].sum()
        gr, = torch.autograd.grad(loss, cols)
    return gr[:, :2].detach()


# ====================================================================== the diagnosis (fakeable: CPU dry run)
def run_diag(ctx, args, io, inp):
    """Everything after the inputs are loaded. ctx: key, held, teacher (S set), g0, prior_cams, probe_used,
    pivot_depth (or r_med). io: device, render(cam, g) -> rgb (3, H, W), mass(cam, g, mask) -> (N, 2),
    gpu_model(tensors, filter) -> g, indicator(cam, g, inds) -> [maps], coverage(cam, D0) -> (rgb_w, C, seen),
    save_grid(path, rows, titles, tile_w, header), free(g). inp: model_path, start_path, out, mt, mf, mex, st, sf, sex,
    names ({key, arc, warp}), tcams [(cam, trained-pixel mask)], S (SupportGrid or None), I_key, valid_key, tgts
    [{cam, rgb, W, name}], fit_arcs, e_views, e_centres, e_info, g0_tensors (tensors, filter), fit_flags,
    train_check. -> the metrics dict (also written to out/metrics.json)."""
    import vse_streak_eval as se
    import vse_coverage as vc
    from beags import vse_geom as vg
    from beags import vse_masks as vm
    t0 = time.time()
    d = io.device
    out = inp.out
    units = parse_units(args.change_units)
    mt, mf, st, sf, mex, sex = inp.mt, inp.mf, inp.st, inp.sf, inp.mex, inp.sex
    held_names = {c.image_name for c in ctx.held}

    # ---- rows: match (vg_orig_id, + exact xyz for the S2 key-born rows), change, colour / geometry scores
    idx = match_rows(mex["vg_orig_id"], sex["vg_orig_id"])
    N, Ns = idx.numel(), st["_xyz"].shape[0]
    born_it = mex.get("vse_born_it", torch.full((N,), -1)).reshape(-1).long().cpu()
    key_born = born_it == KEY_BORN_IT
    s_free = (sex["vg_orig_id"].reshape(-1).cpu() <= 0).nonzero().squeeze(1)
    kb_rows = (key_born & (idx < 0)).nonzero().squeeze(1)
    mx = match_exact_xyz(mt["_xyz"][kb_rows], st["_xyz"][s_free]) if kb_rows.numel() and s_free.numel() else \
        torch.zeros(0, dtype=torch.long)
    hitx = mx >= 0
    idx[kb_rows[hitx]] = s_free[mx[hitx]]
    matched = idx >= 0
    comp = change_components(mt, st, idx)
    score = change_score(comp, units)
    score_c = change_score(comp, units, COLOUR_COMP)
    score_g = change_score(comp, units, GEOM_COMP)
    nn_ = lambda x: torch.nan_to_num(x, nan=-1.0)                         # noqa: E731
    changed = matched & (nn_(score) > args.change_min)
    changed_c = matched & (nn_(score_c) > args.change_min)
    changed_g = matched & (nn_(score_g) > args.change_min)
    lock_c = mex.get("vse_locked_color", torch.zeros(N, dtype=torch.bool)).bool().cpu()
    lock_g = mex.get("vse_locked_geom", torch.zeros(N, dtype=torch.bool)).bool().cpu()
    log(f"rows: model {N}, start {Ns}, matched {int(matched.sum())} (key-born by exact xyz {int(hitx.sum())} of "
        f"{kb_rows.numel()}), born {int((~matched).sum())}; touched {int(comp['touched'].sum())}, changed "
        f"{int(changed.sum())} (colour {int(changed_c.sum())}, geometry {int(changed_g.sum())})")

    # ---- evidence: photometric (trained px, model / start), all px, geometry (prior cams + probes)
    g = io.gpu_model(mt, mf)
    te = time.time()
    ev_m, ev_all, nev = training_evidence(inp.tcams, g, io.mass)
    gs_ = io.gpu_model(st, sf)
    ev_s, _, _ = training_evidence(inp.tcams, gs_, io.mass)
    io.free(gs_)
    del gs_
    ev_sm = torch.where(matched, ev_s[idx.clamp_min(0)], ev_m)
    ev = {"model": ev_m, "start": ev_sm, "max": torch.maximum(ev_m, ev_sm)}[args.evidence_on]
    gstride = max(1, int(args.geom_stride))
    gcams = (list(getattr(ctx, "prior_cams", None) or []) + list(getattr(ctx, "probe_used", None) or []))[::gstride]
    bad = sorted({c.image_name for c in gcams} & held_names)
    if bad:
        raise ValueError(f"geometry cameras {bad[:5]} are held-out evaluation cameras")
    _, ev_g, _ = training_evidence([(c, None) for c in gcams], g, io.mass) if gcams else \
        (None, torch.zeros(N), None)
    lowp = ev < args.evidence_max
    lowg = ev_g < args.evidence_max
    log(f"evidence: photometric over {len(inp.tcams)} targets' trained px ({args.evidence_on}), geometry over "
        f"{len(gcams)} cameras, {time.time() - te:.0f} s; photo 0: {int((ev <= 0).sum())}, photo < "
        f"{args.evidence_max}: {int(lowp.sum())}, both low: {int((lowp & lowg).sum())}")

    # ---- cameras: far held-out (vse_streak_eval's set), run_coverage's hull split, grid views, coverage caches
    held = list(ctx.held)
    _, _, ang, pivot = vc.angles_to_key(ctx, held)
    near, far, mid = se.split_by_angle(ang, args.near_deg, args.far_deg)
    far_cams = [held[i] for i in sorted(far, key=lambda i: ang[i])]
    rest = [held[i] for i in sorted(mid + near, key=lambda i: -ang[i])]
    grid_cams = se.pick_grid(far_cams, rest, max(6, args.n_grid))
    ang_of = {c.image_name: float(ang[i]) for i, c in enumerate(held)}
    sets = {"far": [c.image_name for c in far_cams]}
    hull_of, hull_up = {}, None
    if held and inp.e_views:
        hs_sets, hull_of, hull_up = hull_sets([vg.View.from_camera(c) for c in held], [c.image_name for c in held],
                                              sets["far"], inp.e_views, inp.e_centres, pivot, args.hull_deg,
                                              getattr(args, "hull_tol_deg", None))
        sets["far_hull_in"], sets["far_hull_out"] = hs_sets["far_hull_in"], hs_sets["far_hull_out"]
    log(f"far held-out cameras {len(far_cams)} (>= {args.far_deg} deg)" +
        (f": hull in {len(sets['far_hull_in'])}, out {len(sets['far_hull_out'])}" if hull_of else ""))
    cam_need = {c.image_name: c for c in far_cams + grid_cams}
    grid_names = {c.image_name for c in grid_cams}
    cov, tiles = {}, {}
    for nm_c, cam in cam_need.items():
        t = ctx.teacher.get(nm_c, d)
        rgb_w, C, seen = io.coverage(cam, t["D0"])
        r0 = io.render(cam, ctx.g0)
        mask = se.eval_mask(t["D0"], t["A0"], t["s_mask"], args.disc_rel)
        cov[nm_c] = {"C": C.bool().cpu(), "seen": seen.bool().cpu(), "rgb_w": rgb_w.half().cpu(),
                     "r0": r0.float().cpu(), "L_ref": se.abs_laplacian(r0).cpu(), "mask": mask.cpu()}
        if nm_c in grid_names:
            tiles[("original", nm_c)] = r0.cpu()

    # ---- voxels over the model AND the start rows: photo / geometry visibility, S, box, control
    tv = time.time()
    P_all = torch.cat([mt["_xyz"].float(), st["_xyz"].float()])
    vox = voxelize(P_all, args.voxel)
    V = vox["keys"].numel()
    inv_m, start_vox = vox["inv"][:N], vox["inv"][N:]
    counts_m = torch.bincount(inv_m, minlength=V)
    S = inp.S
    s_g = S.grown(1) if S is not None else None
    groups = [(p.to(d), i.to(d), s_g.contains(p.to(s_g.occ.device)).to(d) if s_g is not None else None)
              for p, i in voxel_test_points(vox, P_all, args.voxel_points)]
    occl = args.vis_occluder == "d0+s"

    def cam_iter(cams_masks, use_s=occl):
        for cam, pm in cams_masks:
            t = ctx.teacher.get(cam.image_name, d)
            yield (vg.View.from_camera(cam).to(d), t["D0"], None if pm is None else pm.to(d),
                   t.get("s_enter") if use_s else None)
    vis_p, nvis = visible_voxels(groups, V, cam_iter(inp.tcams), args.vis_tol)
    vis_g, _ = visible_voxels(groups, V, cam_iter([(c, None) for c in gcams]), args.vis_tol) if gcams else \
        (torch.zeros(V, dtype=torch.bool), None)
    surf_p, _ = visible_voxels(groups, V, cam_iter(inp.tcams, False), args.vis_tol, rule="surface")
    vis_p, nvis, vis_g, surf_p = vis_p.cpu(), nvis.cpu(), vis_g.cpu(), surf_p.cpu()
    if S is not None:
        s_occ = S.contains(vox["centres"].to(S.occ.device)).cpu()
        s_grown = s_g.contains(vox["centres"].to(S.occ.device)).cpu()
    else:
        s_occ = s_grown = torch.zeros(V, dtype=torch.bool)
    s_out = torch.ones(V, dtype=torch.bool) if args.hidden_keep_s else ~s_grown
    hid_p = ~vis_p & s_out                          # photo-hidden voxels (colour reset)
    hid_b = hid_p & ~vis_g                          # hidden from the geometry cameras too (geometry reset)
    hid_in_s = ~vis_p & ~s_out
    # box behind S from K0, occluded in K0
    kv = vg.View.from_camera(ctx.key)
    tk = ctx.teacher.get(ctx.key.image_name, d)
    if args.box:
        box = parse_box(args.box)
        in_b = in_box(vox["centres"], box)
    else:
        if S is None:
            raise SystemExit("[vse_touch_diag] no support S in the key state: pass --box")
        occ_idx = S.occ.nonzero().float().cpu()
        s_centres = S.origin.cpu().float() + (occ_idx + 0.5) * S.voxel
        box = box_behind(s_centres, kv.R, kv.t, args.box_pad, args.box_depth)
        in_b = in_box(vox["centres"], box, kv.R, kv.t)
    in_b = in_b & (~s_occ if not args.box_keep_s else torch.ones_like(in_b))
    k_occ = occluded_in(vox["centres"].to(d), kv.to(d), tk["D0"], args.vis_tol, tk.get("s_enter")).cpu()
    box_sel = in_b & k_occ
    box_dropped = in_b & ~k_occ
    # rows of the selections
    rh_c, _, _ = voxel_rows(hid_p, inv_m, idx, start_vox, False)
    rh_g, rm_h, ad_h = voxel_rows(hid_b, inv_m, idx, start_vox, bool(args.restore_start))
    hid_reset = rh_c | rh_g
    target_changed = int((hid_reset & changed).sum())
    ctrl_count = torch.bincount(inv_m[changed], minlength=V) if target_changed > 0 else counts_m
    ctrl_target = target_changed if target_changed > 0 else int(hid_reset.sum())
    cand = vis_p & s_out
    if args.control_uncovered and far_cams:
        cov_far, _ = visible_voxels(groups, V, ((vg.View.from_camera(cam_need[n]).to(d),
                                                 ctx.teacher.get(n, d)["D0"], cov[n]["C"].to(d), None)
                                                for n in sets["far"]), args.vis_tol)
        cand = cand & ~cov_far.cpu()
    ctrl = []
    for k in range(max(1, int(args.control_seeds))):
        cs_, cn_ = sample_control(cand, ctrl_count, ctrl_target, args.control_seed + k)
        ctrl.append((cs_, cn_))
    log(f"voxels ({args.voxel} units, points {args.voxel_points}, occluder {args.vis_occluder}): {V} occupied; photo "
        f"visible {int(vis_p.sum())} (on the surface {int(surf_p.sum())}), photo hidden {int(hid_p.sum())} (in both "
        f"{int(hid_b.sum())}; in S grown, kept {int(hid_in_s.sum())}); box {int(box_sel.sum())} (K0-visible dropped "
        f"{int(box_dropped.sum())}); control candidates {int(cand.sum())}, target {ctrl_target} "
        f"{'changed' if target_changed > 0 else 'reset'} rows; {time.time() - tv:.0f} s")
    in_hidden_row = hid_p[inv_m]

    # ---- row diagnosis block
    def cnt(m):
        return int(m.sum())
    rows_diag = {
        "model_rows": N, "start_rows": Ns, "matched": cnt(matched), "matched_key_born_xyz": int(hitx.sum()),
        "key_born": cnt(key_born), "key_born_unmatched": cnt(key_born & ~matched), "born": cnt(~matched),
        "born_by_origin": {nm: cnt(se.row_origin(mex, N) == o) for o, nm in se.ORIGIN_NAMES.items()},
        "locked_color": cnt(lock_c), "locked_geom": cnt(lock_g),
        "touched": cnt(comp["touched"]), "touched_locked_geom_xyz_max": float(
            torch.nan_to_num(comp["xyz"][lock_g & matched], nan=0.0).max()) if cnt(lock_g & matched) else None,
        "changed": cnt(changed), "changed_colour": cnt(changed_c), "changed_geom": cnt(changed_g),
        "change_min": args.change_min, "change_units": units,
        "changed_by_component": {k: cnt(matched & (torch.nan_to_num(comp[k], nan=0.0) > units[k] * args.change_min))
                                 for k in CHANGE_UNITS},
        "change_quantiles_touched": {k: quantiles(comp[k][comp["touched"]]) for k in CHANGE_UNITS},
        "evidence_bins_all": evidence_bins(ev), "evidence_bins_changed": evidence_bins(ev, changed),
        "evidence_bins_born": evidence_bins(ev, ~matched), "evidence_bins_geom": evidence_bins(ev_g),
        "evidence_all_px_bins": evidence_bins(ev_all),
        "trained_px_share_of_mass": se.ratio_of(float(ev_m.sum()), float(ev_all.sum())),
        "changed_colour_low_photo": cnt(changed_c & lowp), "changed_geom_low_both": cnt(changed_g & lowp & lowg),
        "changed_low_photo_seen_on_untrained_px": cnt(changed & lowp & (ev_all >= args.evidence_max)),
        "born_low_evidence": cnt(~matched & lowp), "touched_zero_evidence": cnt(comp["touched"] & (ev <= 0)),
        "in_hidden_voxels": {"rows": cnt(in_hidden_row), "touched": cnt(in_hidden_row & comp["touched"]),
                             "changed": cnt(in_hidden_row & changed), "born": cnt(in_hidden_row & ~matched)},
        "in_hidden_s_voxels": {"rows": cnt(hid_in_s[inv_m]), "changed": cnt(hid_in_s[inv_m] & changed),
                               "born": cnt(hid_in_s[inv_m] & ~matched)},
        "evidence_max": args.evidence_max, "evidence_on": args.evidence_on}
    torch.save({"idx": idx, "evidence": ev, "evidence_all_px": ev_all, "evidence_geom": ev_g, "cams_seen": nev,
                "score": score, "score_colour": score_c, "score_geom": score_g, "touched": comp["touched"],
                **{k: comp[k].half() for k in CHANGE_UNITS}, "in_hidden_voxel": in_hidden_row,
                "voxel_of_row": inv_m}, os.path.join(out, "rows.pt"))
    log("rows: " + json.dumps({k: v for k, v in rows_diag.items() if not isinstance(v, dict)}))

    # ---- variant row selections
    wr = select_w_reset(score_c, score_g, ev, ev_g, idx, key_born, args.change_min, args.evidence_max)
    wr["add"] = restore_start_rows(idx, sex["vg_orig_id"], ev_s, args.evidence_max)
    sel = {"model": {}, "w_reset": wr, "sh_reset": {"sh_start": matched & ~lock_c},
           "dc_only": {"sh_zero": (comp["touched"] | ~matched) & ~lock_c}, "dc_only_all": {"sh_zero": ~lock_c},
           "voxel_hidden": {"reset_color": rh_c, "reset_geom": rh_g, "remove": rm_h, "add": ad_h}}
    r, rm, ad = voxel_rows(box_sel, inv_m, idx, start_vox, bool(args.restore_start))
    sel["voxel_box"] = {"reset": r, "remove": rm, "add": ad}
    ctrl_names = ["control"] + [f"control_s{k}" for k in range(1, len(ctrl))]
    for nm, (cs_, _) in zip(ctrl_names, ctrl):
        r, rm, ad = voxel_rows(cs_, inv_m, idx, start_vox, bool(args.restore_start))
        sel[nm] = {"reset": r, "remove": rm, "add": ad}
    variants = list(sel)
    sel_info = {}
    for nm, s in sel.items():
        sel_info[nm] = {k: int(v.sum()) for k, v in s.items()}
        rr = s.get("reset", torch.zeros(N, dtype=torch.bool)) | s.get("reset_color", torch.zeros(N, dtype=torch.bool)) \
            | s.get("reset_geom", torch.zeros(N, dtype=torch.bool))
        if nm not in ("model", "sh_reset", "dc_only", "dc_only_all"):
            sel_info[nm].update({"reset_any": cnt(rr), "reset_changed": cnt(rr & changed),
                                 "reset_locked_geom": cnt(rr & lock_g), "reset_score_sum": float(
                                     torch.nan_to_num(score[rr], nan=0.0).sum()),
                                 "removed_without_replacement": removed_without_replacement(
                                     s.get("remove"), s.get("add"), inv_m, start_vox)})

    # K0 + targets: the cost where the edit IS seen
    def score_variant(g_v):
        per = {}
        for nm_c in sets["far"]:
            rgb = io.render(cam_need[nm_c], g_v).to(d)
            per[nm_c] = camera_sums(rgb, cov[nm_c], args.glitter_ratio, args.glitter_floor)
        res_ = {k: aggregate(per, v) for k, v in sets.items()}
        rk = io.render(ctx.key, g_v).cpu()
        res_["k0_psnr"] = vm.psnr_on(rk, inp.I_key, inp.valid_key)
        se_t, n_t, pt = 0.0, 0, {}
        for t in inp.tgts:
            rgb = io.render(t["cam"], g_v).cpu()
            wm = (t.get("W_stored", t["W"]) > 0) if t.get("W") is not None else torch.ones(rgb.shape[1:], dtype=bool)
            s_, n_ = vm.sq_err_sum(rgb, t["rgb"].float(), wm)
            se_t, n_t = se_t + s_, n_t + n_
            pt[t["name"]] = vc.psnr_from(s_, n_)
        res_["targets_psnr"] = vc.psnr_from(se_t, n_t)
        res_["targets_psnr_each"] = pt
        res_["per_camera"] = {k: {"glitter_rate_cov": se.ratio_of(v["glitter_cov"], v["scored_cov"]),
                                  "glitter_rate_unc": se.ratio_of(v["glitter_unc"], v["scored_unc"]),
                                  "glitter_rate_keep": se.ratio_of(v["glitter_keep"], v["keep_px"]),
                                  "clean_edit_psnr": vc.psnr_from(v["se_cov"], v["n_cov"]),
                                  "keep_clean_psnr": vc.psnr_from(v["se_keep"], v["n_keep"]),
                                  "hull_out": hull_of.get(k, {}).get("outside")} for k, v in per.items()}
        return res_

    results = {"original": score_variant(ctx.g0)}
    t0t, f0t = inp.g0_tensors
    t_dc = {k: v.clone() for k, v in t0t.items()}
    if "_features_rest" in t_dc:
        t_dc["_features_rest"].zero_()
    g_odc = io.gpu_model(t_dc, f0t)
    results["original_dc_only"] = score_variant(g_odc)
    results["original_dc_only"]["rows"] = {"sh_zero": int(t_dc["_xyz"].shape[0])}
    io.free(g_odc)
    del g_odc, t_dc
    for nm in variants:
        tvv = time.time()
        if nm == "model":
            g_v, info = g, {"reset": 0, "reset_color": 0, "reset_geom": 0, "removed": 0, "added": 0, "sh_start": 0,
                            "sh_zero": 0}
        else:
            tv_, fv_, info = apply_variant(mt, mf, st, sf, idx, **sel[nm])
            g_v = io.gpu_model(tv_, fv_)
            del tv_, fv_
        r = score_variant(g_v)
        r["rows"] = {**info, "rows_total": int(g_v.get_xyz.shape[0]), "selection": sel_info[nm]}
        results[nm] = r
        if nm in GRID_COLS:
            for cam in grid_cams:
                tiles[(nm, cam.image_name)] = io.render(cam, g_v).cpu()
        if nm == "model":
            for cam in grid_cams:
                mc, mh = io.indicator(cam, g, [(changed | ~matched) & ~in_hidden_row,
                                               (changed | ~matched) & in_hidden_row])
                tiles[("changed", cam.image_name)] = changed_tile(tiles[("model", cam.image_name)], mc.cpu(), mh.cpu())
        else:
            io.free(g_v)
            del g_v
        fs = r["far"]
        log(f"{nm}: {time.time() - tvv:.0f} s; far glitter covered {fs.get('glitter_rate_cov')}, uncovered "
            f"{fs.get('glitter_rate_unc')}, keep px {fs.get('glitter_rate_keep')}; keep clean "
            f"{fs.get('keep_clean_psnr')}, clean edit {fs.get('clean_edit_psnr')}, K0 {r['k0_psnr']}, targets "
            f"{r['targets_psnr']}; rows {json.dumps(r['rows'])}")

    # ---- verdicts
    def flat(r, k="far", name=None):
        return {**r[k], "k0_psnr": r["k0_psnr"], "targets_psnr": r["targets_psnr"], "rows": r.get("rows", {}),
                "name": name}
    lines, flags, gains = {}, {}, {}
    ref_dc = (flat(results["original"]), flat(results["original_dc_only"], name="original DC only"))
    for nm in variants[1:]:
        lines[nm], flags[nm] = verdict(nm, flat(results["model"]), flat(results[nm]), args.verdict_rel,
                                       args.verdict_db, ref=ref_dc if nm == "dc_only_all" else None)
        gains[nm] = far_gains(flat(results["model"]), flat(results[nm]))
        if sets.get("far_hull_out"):
            lines[nm + "@hull_out"], _ = verdict(nm + " (far, outside the edit-camera hull)",
                                                 flat(results["model"], "far_hull_out"),
                                                 flat(results[nm], "far_hull_out"), args.verdict_rel, args.verdict_db)
    ctrl_gains = [gains[nm] for nm in ctrl_names]
    hyp = hypothesis_line(flags, gains, ctrl_gains, args.specific_ratio, args.verdict_rel, args.verdict_db)

    # ---- grid
    cols = ("original",) + GRID_COLS
    titles = (["Original GW"] + [TITLES[c] for c in GRID_COLS] +
              [f"rows changed vs start (red; yellow: in a voxel no photometric target sees; score > "
               f"{args.change_min:g})", f"|model - voxel hidden| x {args.diff_gain:g}"])
    rows_ = []
    for cam in grid_cams:
        n_ = cam.image_name
        ims = [tiles[(c, n_)] for c in cols] + [tiles[("changed", n_)],
                                                 diff_tile(tiles[("model", n_)], tiles[("voxel_hidden", n_)],
                                                           args.diff_gain)]
        tag = "far" if n_ in sets["far"] else "not far"
        hl = "" if n_ not in hull_of else (f", outside hull (nearest edit {hull_of[n_]['nearest_edit_deg']:.0f} deg)"
                                           if hull_of[n_]["outside"] else ", inside hull")
        rows_.append((f"{n_.split('/')[-1]} {ang_of[n_]:.0f} deg ({tag}{hl})", [se._pil(x) for x in ims]))
    hdr = (f"VSE touch diagnosis (no refit) of {inp.model_path} vs start {inp.start_path}: far held-out cameras (>= "
           f"{args.far_deg:.0f} deg from K0). Photometric targets of the fit: K0 + {len(inp.names['arc'])} arc targets "
           f"+ {len(inp.names['warp'])} warp cameras (trained px only); voxel {args.voxel} units, visible = not "
           f"occluded ({args.vis_occluder}, tol {args.vis_tol:g}) on a trained px of one of them")
    io.save_grid(os.path.join(out, "grid_far.jpg"), rows_, titles, getattr(args, "grid_width", 360), hdr)

    res = {"step": "VSE touch diagnosis (reset test)", "model": inp.model_path, "start": inp.start_path,
           "run": getattr(args, "run", ""), "out": out,
           "training_cameras": {k: len(v) for k, v in inp.names.items()}, "training_camera_names": inp.names,
           "geometry_cameras": len(gcams), "fit_flags": getattr(inp, "fit_flags", {}),
           "train_mask_check": getattr(inp, "train_check", {}), "rows": rows_diag,
           "voxels": {"voxel": args.voxel, "vis_tol": args.vis_tol, "points": args.voxel_points,
                      "occluder": args.vis_occluder, "occupied": V, "photo_visible": int(vis_p.sum()),
                      "photo_on_surface": int(surf_p.sum()), "geom_visible": int(vis_g.sum()),
                      "hidden": int(hid_p.sum()), "hidden_both": int(hid_b.sum()),
                      "hidden_in_s_kept": int(hid_in_s.sum()), "hidden_rows": int(counts_m[hid_p].sum()),
                      "box": {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in box.items()},
                      "box_voxels": int(box_sel.sum()), "box_rows": int(counts_m[box_sel].sum()),
                      "box_k0_visible_dropped": int(box_dropped.sum()),
                      "box_k0_visible_dropped_rows": int(counts_m[box_dropped].sum()),
                      "control": {"candidates": int(cand.sum()), "target": ctrl_target,
                                  "matched_on": "changed rows" if target_changed > 0 else "reset rows",
                                  "seeds": [args.control_seed + k for k in range(len(ctrl))],
                                  "voxels": [int(c.sum()) for c, _ in ctrl], "counted": [n for _, n in ctrl]},
                      "cameras_seeing_hist": evidence_bins(nvis.float(), None, (0, 1, 2, 5, 10, 20, 50))},
           "cameras": {"far": sets["far"], "sets": {k: len(v) for k, v in sets.items()},
                       "grid": [c.image_name for c in grid_cams], "angles": ang_of,
                       "hull": {"up": None if hull_up is None else hull_up.tolist(), "hull_deg": args.hull_deg,
                                "hull_tol_deg": getattr(args, "hull_tol_deg", None),
                                "per_camera": hull_of},
                       "targets": [t["name"] for t in inp.tgts]},
           "E": {"sources": (inp.e_info or {}).get("sources"), "arcs": inp.fit_arcs},
           "variants": results, "gains": gains, "control_gains": mean_gains(ctrl_gains),
           "verdicts": {**lines, "hypothesis": hyp},
           "thresholds": {k: getattr(args, k) for k in (
               "change_min", "evidence_max", "evidence_on", "geom_stride", "voxel", "vis_tol", "vis_occluder",
               "voxel_points", "hidden_keep_s", "restore_start", "box", "box_depth", "box_pad", "box_keep_s",
               "control_seed", "control_seeds", "control_uncovered", "far_deg", "glitter_ratio", "glitter_floor",
               "disc_rel", "verdict_rel", "verdict_db", "specific_ratio", "hull_deg", "hull_tol_deg")
               if hasattr(args, k)},
           "seconds": time.time() - t0}
    res = jsonable(res)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    for k, v in lines.items():
        log("VERDICT " + v)
    log(hyp)
    log(f"done in {res['seconds']:.0f} s -> {out}/metrics.json, grid_far.jpg, rows.pt")
    return res


# ====================================================================== GPU job: inputs, then run_diag
def train_masks(ctx, s3, sources, names, by_name, arc_masks, valid_key, fa, ca, fm_warp, device):
    """[(cam, trained-pixel mask (H, W) bool CPU)] of the photometric targets (module doc) and the check of the warp
    masks against the fit's recorded per-camera shares. fa: fit_flags' namespace."""
    from beags import vse_geom as vg
    out = [(ctx.key, valid_key.bool().cpu())]
    for n in names["arc"]:
        out.append((by_name[n], arc_masks[n]))
    unc = s3.unc_config(fa)
    rec = (fm_warp or {}).get("per_camera", {})
    worst = {"trained_share": 0.0, "uncovered_trained_share": 0.0}
    for n in names["warp"]:
        cam = by_name[n]
        te = ctx.teacher.get(n, device)
        uc = None
        if unc is not None:
            uc = {"w": unc["w"], "margin": unc["margin"], "disc_rel": unc["disc_rel"],
                  "s_mask": te["s_mask"] if unc["exclude_s"] else None}
        base = torch.zeros(3, int(cam.image_height), int(cam.image_width), device=device)
        _, W, _, _, cnt = s3.warp_target_maps(sources, te["D0"], vg.View.from_camera(cam).to(device),
                                              ctx.key.image_name, ca, base, seen=bool(fa.warp_seen), unc=uc)
        out.append((cam, (W > 0).cpu()))
        r = rec.get(n, {})
        if "trained_share" in r:
            worst["trained_share"] = max(worst["trained_share"], abs(cnt["trained_px"] / W.numel() -
                                                                     r["trained_share"]))
        if "uncovered_trained_share" in r and "unc_trained_px" in cnt:
            worst["uncovered_trained_share"] = max(worst["uncovered_trained_share"], abs(
                cnt["unc_trained_px"] / max(cnt["d0_px"], 1) - r["uncovered_trained_share"]))
    worst["ok"] = all(v <= 0.01 for k, v in worst.items() if k != "ok")
    return out, worst


def main():
    from beags.common import parse_args
    from beags import vse_geom as vg
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_s3 as s3
    import vse_streak_eval as se
    import vse_coverage as vc
    dataset, pipe, opt, args = parse_args("VSE touch diagnosis (reset test)", add_args)
    args.run = args.run or "output/editing/vse/mip360_kitchen/s3/r3/r3_unc05"
    run = s2.Run(args.run)
    model_path = args.models[0].split("=", 1)[-1] if args.models else run("fan_fit", "state.pt")
    start_path = args.start or os.path.join(args.s2_run, "key", "state.pt")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.run)),
                                   "touch_" + os.path.basename(os.path.normpath(args.run)))
    os.makedirs(out, exist_ok=True)
    s3.seed_all(args)
    ctx = s3.make_s3_ctx(dataset, pipe, opt, args, run)
    _, S, _, kd, I_key, valid_key, _ = s3.key_meta(ctx, ctx.s2run)      # S set in the teacher (s_mask, s_enter)
    d = se._dev()
    fm = json.load(open(run("fan_fit", "metrics.json")))
    rec_p = run("args", "fan_fit.json")
    fa, fflags = fit_flags(args, json.load(open(rec_p)) if os.path.exists(rec_p) else {})
    fit_arcs = fm.get("fit_arcs") or [a for a in ("H+", "H-", "U") if os.path.exists(run("targets", a, "index.json"))]
    arc_targets = {a: [it["name"] for it in json.load(open(run("targets", a, "index.json")))["targets"]]
                   for a in fit_arcs}
    names = fit_train_names(ctx.key.image_name, arc_targets, fm.get("warp_targets"), [c.image_name for c in ctx.held])
    by_name = {c.image_name: c for c in ctx.train}
    by_name.update({c.image_name: c for L in ctx.arcs.values() for c in L})
    by_name[ctx.key.image_name] = ctx.key
    miss = [n for n in names["arc"] + names["warp"] if n not in by_name]
    if miss:
        raise SystemExit(f"[vse_touch_diag] training cameras of the fit without a camera: {miss[:5]}")
    # stored arc targets: trained px (W > 0) and the scored subset
    loaded = {a: s3.load_targets(ctx, run, a) for a in fit_arcs}
    arc_masks = {}
    for a, L in loaded.items():
        for t in L:
            w = t.get("W_stored", t["W"])
            arc_masks[t["name"]] = (w > 0).cpu() if w is not None else \
                torch.ones(int(t["cam"].image_height), int(t["cam"].image_width), dtype=torch.bool)
    tgts = [loaded[a][k] for a, k in pick_targets(arc_targets, args.n_targets)]
    # E (K0 + the fit arcs' stored targets on D0) and the warp cameras' trained px with the fit's flags
    ca = s3.warp_e_args(fa, fit_arcs)
    sources, e_info = vc.build_E(ctx, s2, run("targets"), ca, I_key, valid_key, kd, d)
    tcams, check = train_masks(ctx, s3, sources, names, by_name, arc_masks, valid_key, fa, ca, fm.get("warp_targets"),
                               d)
    log(f"photometric targets of the fit: K0 + {len(names['arc'])} arc targets ({fit_arcs}) + {len(names['warp'])} "
        f"warp cameras (fit flags {json.dumps(fflags)}); warp masks vs the fit record: {json.dumps(check)}")
    if not check["ok"]:
        log("WARNING: the rebuilt warp-target masks differ from the fit's recorded shares by > 1% (flags or E differ)")
    stm, sts = load_tensors(model_path), load_tensors(start_path)
    g0t = ({a: getattr(ctx.g0, a).detach() for a in s1._attrs(ctx.g0)}, ctx.g0.filter_3D.detach())

    def free(g_):
        del g_
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    io = SimpleNamespace(
        device=d, render=lambda cam, g_: s2.render_np(cam, g_, ctx.pipe)[0],
        mass=lambda cam, g_, m: blend_mass(cam, g_, ctx.pipe, m),
        gpu_model=lambda t, f: s1._new_model(ctx.g0, {k: v.to(d) for k, v in t.items()}, f.to(d)),
        indicator=lambda cam, g_, inds: se.indicator_render(s2, cam, g_, ctx.pipe, inds),
        coverage=lambda cam, D0: vc.coverage_at(sources, D0, vg.View.from_camera(cam).to(d), ctx.key.image_name,
                                                ca)[:3],
        save_grid=s1.save_grid, free=free)
    inp = SimpleNamespace(model_path=model_path, start_path=start_path, out=out, mt=stm["tensors"],
                          mf=stm["filter_3D"], mex=stm["extras"], st=sts["tensors"], sf=sts["filter_3D"],
                          sex=sts["extras"], names=names, tcams=tcams, S=S, I_key=I_key, valid_key=valid_key,
                          tgts=tgts, fit_arcs=fit_arcs, e_views=[s["view"].to("cpu") for s in sources],
                          e_centres=[s["centre"] for s in sources], e_info=e_info, g0_tensors=g0t,
                          fit_flags=fflags, train_check=check)
    run_diag(ctx, args, io, inp)


if __name__ == "__main__":
    main()
