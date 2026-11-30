#!/usr/bin/env python
"""Object completion with VoxHammer: the "TRELLIS + 3D (VoxHammer)" arm (ours; VoxHammer env; upstream untouched).

VoxHammer encodes OUR label-k Gaussians (150 renders -> DINOv2 -> TRELLIS latents), inverts both flow stages and
re-samples them, copying the cached latents / keys / values back only for the PRESERVED source voxels (source minus
the delete set). Everything else is free: every 4^3 sparse-structure cell without a preserved voxel (kitchen: 3,649
of 4,096, i.e. all empty space, not only the mask) and the SLat of every non-preserved voxel. The 3D mask only
decides which source voxels lose their latents. For completion the mask is the never-observed space of
completion_prepare.py's grid, the condition is one of our real views UNEDITED, and the SPLICE is what limits the
result: it keeps our observed Gaussians and adds TRELLIS Gaussians only in never-observed voxels, and only ones
decoded from a non-preserved voxel (edit/slat_coords.npy, saved by run).

Frames (both are similarities of the same world C = the GW / COLMAP world):
  object cube  (completion/frame.py, prep/object.json)  x_C = c + s_o R_o p,   p in [-0.5, 0.5]^3, 128^3 grids
  N            (scene_object.py, <rt>/transform.json)    p_N = s R x_C + o,   TRELLIS 64^3 grid, Z up
  Every voxel set goes N -> C -> object cube explicitly (n_to_obj). Grids are always read by pulling a TRELLIS
  point into our grid (frame.lookup), never pushed.

Sets (all on TRELLIS' 64^3 grid, mask/mask_info.json has the counts):
  allowed   our 128^3 voxels that are unknown (not known, free, other or outside) and more than --seam_vox voxels
            from a known one (raw unknown is mostly a thin shell between observed Gaussian centres)
  mask      TRELLIS voxels whose centre is in `allowed` (+ --dilate TRELLIS voxels, minus free / other / outside),
            minus voxels whose centre is more than one TRELLIS voxel below the table plane (transform.json
            table_z_N; --no_table_clip keeps them)
  delete    source voxels VoxHammer may re-sample (render/voxels_delete.ply): mask (with --delete_rule any also every voxel
            with any of its 27 volume-rule samples in `allowed`), plus (--cells closure) every voxel of a 4^3 cell
            that holds one of them. VoxHammer's sparse-structure stage freezes a 4^3 cell as soon as one voxel in it is
            preserved (edit_pipeline.ply_to_ss_mask: .all over the cell), so without the closure most mask voxels
            next to the observed surface get no new geometry. Only delete & source voxels matter to VoxHammer.

Subcommands (outputs flat in --out, e.g. output/complete_voxhammer/mip360_kitchen/k1):
  gs1     CPU   label-k Gaussians without the closure ones (seen.pt) -> gs1/label_<k>_noclosure.ply (what the 150
                feature views show; the grey closure guesses stay out of the preserved latents)
  mask    CPU   prep + <rt>/{transform.json, render/voxels.ply} -> mask/{mask.glb, voxels_delete.ply,
                mask_voxels_N.ply, mask_info.json, mask_preview.jpg}; mask.glb is a set of small cubes on the volume
                rule's sample lattice that upstream's rule turns into exactly the delete set (checked with pysdf)
  check   CPU   upstream's own masking (Blender glTF import + pysdf loop) on mask.glb, compared with ours (~1-2 min)
  cond    CPU   images/{2d_render,2d_edit,2d_mask}.png: render = edit = real prep view (--view, --cond), mask empty
  run     GPU   VoxHammer (adaptation/run_edit.py) with our mask and condition -> edit/ (+ edit/slat_coords.npy);
                first checks that mask/ was built from this rt (same transform, same voxels.ply)
  splice  CPU   splice/{gen_gs_vh.npz (added), gen_gs_all.npz (all decoded), object_vh.ply, splice_info.json,
                splice_preview.jpg}, merge_in/gen_gs.npz (decoded minus the Gaussians of preserved voxels and below
                the table: what completion_gs.py may pick from)
"""
import hashlib
import argparse
import importlib.util
import itertools
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VH_REPO = os.path.dirname(HERE)
BG = os.path.dirname(VH_REPO)
sys.path.insert(0, HERE)
import scene_object as so  # noqa: E402


def _load(name, path):
    """Import a numpy-only GW helper by path (gaussian_wrapping/ itself stays off sys.path)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gwf = _load("gw_frame", os.path.join(BG, "gaussian_wrapping", "completion", "frame.py"))
gwc = _load("gw_cond_views", os.path.join(BG, "gaussian_wrapping", "completion", "cond_views.py"))
gwt = _load("gw_grid_titles", os.path.join(BG, "gaussian_wrapping", "utils", "grid_titles.py"))

RES = 64
H = 1 / 128  # half a TRELLIS voxel: the volume rule samples centre + {-H, 0, H}^3
THRESHOLD = 0.1  # util_voxel_filtering volume rule for voxel_size 1/64: >= 3 of 27 samples inside
CUBE_HALF = H / 4  # mask.glb: cube half-side around each chosen lattice point (neighbours are H away)


def log(*a):
    print("[complete_object]", *a, flush=True)


def sha1(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def table_floor(sim, on=True):
    """z_N below which nothing is masked or added: one TRELLIS voxel under the table plane (None: no plane / off)."""
    z = sim.meta.get("table_z_N")
    return float(z) - 1 / RES if on and z is not None else None


def load_mask_info(out):
    p = os.path.join(out, "mask", "mask_info.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------- frames, grids
def load_inputs(prep, rt):
    frame = gwf.ObjectFrame.load(os.path.join(prep, "object.json"))
    grids = gwf.load_grids(os.path.join(prep, "grids.npz"))
    sim = so.Similarity.load(os.path.join(rt, "transform.json"))
    return frame, grids, sim


def n_to_obj(qN, sim, frame):
    """N -> world (C) -> our object cube."""
    return frame.to_obj(sim.to_C(qN))


def obj_to_n(p, sim, frame):
    return sim.to_N(frame.to_world(p))


def sub_offsets():
    """(27, 3) volume-rule sample offsets, C order of (dx, dy, dz) in {-H, 0, H}; index 13 is the centre."""
    d = np.linspace(-H, H, 3)
    return np.stack(np.meshgrid(d, d, d, indexing="ij"), -1).reshape(-1, 3)


def grid_keys(p):
    """N points -> (n, 3) int TRELLIS voxel indices."""
    return np.floor((np.asarray(p, np.float64) + 0.5) * RES).astype(np.int64)


def keys_to_grid(keys):
    g = np.zeros((RES,) * 3, bool)
    k = np.asarray(keys, np.int64).reshape(-1, 3)
    k = k[np.all((k >= 0) & (k < RES), 1)]
    g[k[:, 0], k[:, 1], k[:, 2]] = True
    return g


def grid_centres(g):
    return (np.argwhere(g) + 0.5) / RES - 0.5


def allowed_grid(grids, seam_vox):
    """our 128^3 never-observed voxels, more than seam_vox voxels away from a known one."""
    return grids["unknown"] & ~gwf.dilate(grids["known"], seam_vox)


def cells_of(g):
    """64^3 -> 16^3: does the 4^3 cell hold a True voxel (the sparse-structure latent cell)."""
    return g.reshape(16, 4, 16, 4, 16, 4).any(axis=(1, 3, 5))


def expand_cells(c):
    return np.repeat(np.repeat(np.repeat(c, 4, 0), 4, 1), 4, 2)


def build_sets(frame, grids, sim, src64, seam_vox=1, dilate_vox=0, delete_rule="centre", cells="closure", zmin=None):
    """-> dict of 64^3 bool grids (mask, any, delete, preserved, frozen_mask) + the 128^3 allowed grid.
    zmin: drop mask / any voxels whose centre z_N is below it (table_floor)."""
    allowed = allowed_grid(grids, seam_vox)
    forbid = grids["free"] | grids["other"] | grids["outside"]
    cen = so.preset_grid64()
    p = n_to_obj(cen, sim, frame)
    mask = gwf.lookup(allowed, p).reshape((RES,) * 3)
    if dilate_vox > 0:  # in TRELLIS voxels; observed-empty / other-object voxels stay out (beyond our cube too)
        mask = gwf.dilate(mask, dilate_vox) & ~gwf.lookup(forbid, p, outside=True).reshape((RES,) * 3)
    hit = np.zeros(len(cen), bool)
    for d in sub_offsets():
        hit |= gwf.lookup(allowed, n_to_obj(cen + d, sim, frame))
    any_ = hit.reshape((RES,) * 3)
    below = np.zeros((RES,) * 3, bool) if zmin is None else (cen[:, 2] < zmin).reshape((RES,) * 3)
    n_below = int((mask & below).sum())
    mask, any_ = mask & ~below, any_ & ~below
    base = mask | any_ if delete_rule == "any" else mask.copy()
    delete = base | expand_cells(cells_of(base)) if cells == "closure" else base
    preserved = src64 & ~delete
    frozen = expand_cells(cells_of(preserved))  # cells VoxHammer copies from the inversion at every step
    return {"allowed128": allowed, "mask": mask, "any": any_, "delete": delete, "preserved": preserved,
            "frozen_mask": mask & frozen, "mask_below_table": n_below}


# ------------------------------------------------------------------------------------- mask.glb on the lattice
def _axis_sharers(a):
    """voxels (one axis) whose volume-rule samples include lattice coordinate a (position a * H - 0.5)."""
    return (a // 2,) if a % 2 else tuple(x for x in (a // 2 - 1, a // 2) if 0 <= x < RES)


def lattice_cover(sel):
    """Choose points of the volume-rule sample lattice (integer a in [0, 128]^3, position a / 128 - 0.5) so that
    every voxel of `sel` has >= 3 of its 27 samples on a chosen point and every other voxel <= 2: then upstream's rule
    (ratio >= 0.1) selects exactly `sel`. Each sel voxel takes its centre (unique to it), then shared samples,
    preferring ones that touch no other voxel and help the most sel voxels. -> ((M, 3) int points, failed voxels)."""
    sel = np.asarray(sel, bool)
    cnt = np.zeros((RES,) * 3, np.int32)
    vox = [tuple(int(x) for x in v) for v in np.argwhere(sel)]
    chosen = {(2 * i + 1, 2 * j + 1, 2 * k + 1) for i, j, k in vox}
    cnt[sel] = 1
    offs = [o for o in itertools.product((-1, 0, 1), repeat=3) if o != (0, 0, 0)]
    failed = []
    for v in vox:
        while cnt[v] < 3:
            best = None
            for o in offs:
                a = (2 * v[0] + 1 + o[0], 2 * v[1] + 1 + o[1], 2 * v[2] + 1 + o[2])
                if a in chosen:
                    continue
                sh = list(itertools.product(*(_axis_sharers(x) for x in a)))
                other = [u for u in sh if not sel[u]]
                if any(cnt[u] >= 2 for u in other):
                    continue
                key = (len(other), -sum(1 for u in sh if sel[u] and cnt[u] < 3))
                if best is None or key < best[0]:
                    best = (key, a, sh)
            if best is None:
                failed.append(v)
                break
            chosen.add(best[1])
            for u in best[2]:
                cnt[u] += 1
    return np.array(sorted(chosen), np.int64).reshape(-1, 3), failed


def lattice_counts(pts):
    """64^3 number of each voxel's 27 volume-rule samples that are chosen lattice points."""
    L = np.zeros((2 * RES + 1,) * 3, bool)
    L[pts[:, 0], pts[:, 1], pts[:, 2]] = True
    cnt = np.zeros((RES,) * 3, np.int32)
    for dx, dy, dz in itertools.product(range(3), repeat=3):
        cnt += L[dx:dx + 2 * RES:2, dy:dy + 2 * RES:2, dz:dz + 2 * RES:2]
    return cnt


def cubes_mesh(pts, half=CUBE_HALF):
    """one closed axis-aligned cube (outward faces) around each lattice point -> (V_N, F)."""
    import trimesh
    box = trimesh.creation.box(extents=(2 * half,) * 3)
    c = pts.astype(np.float64) / (2 * RES) - 0.5
    V = (c[:, None, :] + np.asarray(box.vertices)[None]).reshape(-1, 3)
    F = (np.asarray(box.faces)[None] + len(box.vertices) * np.arange(len(c))[:, None, None]).reshape(-1, 3)
    return V, F


def write_glb(path, V_N, F):
    import trimesh
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    trimesh.Trimesh(vertices=V_N @ so.GLTF_FROM_N.T, faces=F, process=False).export(path, file_type="glb")


def volume_rule_mesh(V_N, F, threshold=THRESHOLD):
    """upstream util_voxel_filtering volume rule (27 samples, pysdf sdf > 0, ratio >= threshold) on the preset 64^3
    grid, vectorized; only voxels near the mesh are tested (others have no sample inside). -> 64^3 bool."""
    from pysdf import SDF
    sdf = SDF(np.asarray(V_N, np.float64), np.asarray(F, np.uint32))
    cen = so.preset_grid64()
    lo, hi = V_N.min(0) - 1 / RES, V_N.max(0) + 1 / RES
    cand = np.flatnonzero(np.all((cen >= lo) & (cen <= hi), 1))
    out = np.zeros(len(cen), bool)
    for i in range(0, len(cand), 50_000):
        c = cand[i:i + 50_000]
        pts = (cen[c][:, None] + sub_offsets()[None]).reshape(-1, 3)
        out[c] = (np.asarray(sdf(pts)) > 0).reshape(len(c), 27).mean(1) >= threshold
    return out.reshape((RES,) * 3)


def glb_volume_rule(path):
    """mask.glb as upstream reads it (glTF Y-up -> N, scene_object.load_mesh_any) -> the voxels it selects."""
    V, F = so.load_mesh_any(path, "glb")
    return volume_rule_mesh(V, F)


# ------------------------------------------------------------------------------------------------ preview
VIEWS = [("front (-y)", (1, 0, 0), (0, 0, 1), (0, -1, 0)), ("right (+x)", (0, 1, 0), (0, 0, 1), (1, 0, 0)),
         ("back (+y)", (-1, 0, 0), (0, 0, 1), (0, 1, 0)), ("left (-x)", (0, -1, 0), (0, 0, 1), (-1, 0, 0)),
         ("top (+z)", (1, 0, 0), (0, 1, 0), (0, 0, 1)), ("bottom (-z)", (1, 0, 0), (0, -1, 0), (0, 0, -1))]
GREY, RED, ORANGE, BLUE = (0.62, 0.62, 0.62), (0.9, 0.1, 0.1), (1.0, 0.55, 0.0), (0.2, 0.4, 0.95)


def paint(layers, view, size=256, psize=5, bg=1.0):
    """orthographic z-buffered splat of N points. layers: [(points (n, 3), colour (3,) or (n, 3))]. Closer = brighter."""
    _, r, u, t = view
    img = np.full((size, size, 3), bg)
    pts = [np.asarray(p, np.float64).reshape(-1, 3) for p, _ in layers]
    if not sum(len(p) for p in pts):
        return (img * 255).astype(np.uint8)
    P = np.concatenate(pts, 0)
    C = np.concatenate([np.broadcast_to(np.asarray(c, np.float64), (len(p), 3)) for p, (_, c) in zip(pts, layers)], 0)
    x, y, d = P @ np.array(r, float), P @ np.array(u, float), P @ np.array(t, float)
    C = np.clip(C * (0.55 + 0.45 * np.clip(d + 0.5, 0, 1))[:, None], 0, 1)
    o = np.argsort(d, kind="stable")  # far first, near painted last
    px = np.floor((x[o] + 0.5) * size).astype(int) - psize // 2
    py = np.floor((0.5 - y[o]) * size).astype(int) - psize // 2
    for dy in range(psize):
        for dx in range(psize):
            xx, yy = px + dx, py + dy
            ok = (xx >= 0) & (xx < size) & (yy >= 0) & (yy < size)
            img[yy[ok], xx[ok]] = C[o][ok]
    return (img * 255).astype(np.uint8)


def figure(rows, row_labels, col_titles, path, title=None, label_w=230):
    """rows of equal-size uint8 cells -> titled grid (column titles over every column, a label left of every row)."""
    from PIL import Image, ImageDraw
    grid = np.concatenate([np.concatenate(r, 1) for r in rows], 0)
    im = gwt.titled(Image.fromarray(grid), col_titles)
    hh = im.height - grid.shape[0]
    top = 34 if title else 0
    canvas = Image.new("RGB", (label_w + im.width, top + im.height), (255, 255, 255))
    canvas.paste(im, (label_w, top))
    d = ImageDraw.Draw(canvas)
    f, fs = gwt._font(16), gwt._font(13)
    if title:
        d.text((8, 8), title, fill=(0, 0, 0), font=f)
    ch = rows[0][0].shape[0]
    for i, lab in enumerate(row_labels):
        y = top + hh + i * ch + 8
        for k, block in enumerate(lab if isinstance(lab, (list, tuple)) else [lab]):
            words, line = block.split(), ""
            for w in words + [None]:
                t = (line + " " + w).strip() if w else line
                if w is not None and d.textlength(t, font=f if k == 0 else fs) <= label_w - 14:
                    line = t
                    continue
                d.text((8, y), line, fill=(0, 0, 0) if k == 0 else (80, 80, 80), font=f if k == 0 else fs)
                y += 20
                line = w or ""
            y += 4
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    canvas.save(path, quality=92)
    return canvas


# ------------------------------------------------------------------------------------------------- commands
def default_paths(a):
    """fill --gs_label / --seen defaults from the prep (object.json -> model dir)."""
    with open(os.path.join(a.prep, "object.json")) as f:
        obj = json.load(f)
    k = a.label if a.label is not None else obj["stats"]["label"]
    model = obj["stats"]["model"]
    if not getattr(a, "gs_label", None):
        a.gs_label = os.path.join(os.path.dirname(model), "export_beags", f"label_{k}.ply")
    a.label = k
    return obj


def load_seen_k(prep, k, n_rows):
    """seen.pt rows of label k, in the order of export_beags/label_k.ply (labels == k, export_3dgs_ply.py)."""
    import torch
    s = torch.load(os.path.join(prep, "seen.pt"), map_location="cpu", weights_only=False)
    lab = s["labels"].numpy() == k
    out = {n: s[n].numpy()[lab].astype(bool) for n in ("observed", "closure")}
    assert lab.sum() == n_rows, f"seen.pt has {lab.sum()} label-{k} rows, the label PLY {n_rows}: other model?"
    out["grey"] = ~out["observed"] & ~out["closure"]
    return out


def cmd_gs1(a):
    default_paths(a)
    g = so.read_gs_ply(a.gs_label)
    s = load_seen_k(a.prep, a.label, so.gs_len(g))
    path = os.path.join(a.out, "gs1", f"label_{a.label}_noclosure.ply")
    so.write_gs_ply(path, so.gs_subset(g, ~s["closure"]))
    info = {"label_ply": os.path.abspath(a.gs_label), "rows": so.gs_len(g), "kept": int((~s["closure"]).sum()),
            "observed": int(s["observed"].sum()), "grey": int(s["grey"].sum()), "closure_dropped": int(s["closure"].sum())}
    with open(os.path.join(a.out, "gs1", "gs1_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    log("gs1:", info, "->", path)


def cmd_mask(a):
    t0 = time.time()
    out = os.path.join(os.path.abspath(a.out), "mask")
    os.makedirs(out, exist_ok=True)
    link = os.path.join(a.out, "prep")
    if not os.path.exists(link) and os.path.abspath(a.prep) != os.path.abspath(link):
        os.symlink(os.path.abspath(a.prep), link)
    frame, grids, sim = load_inputs(a.prep, a.rt)
    vox_ply = os.path.join(a.rt, "render", "voxels.ply")
    src_pts, _ = so.read_mesh_ply(vox_ply)
    src64 = keys_to_grid(grid_keys(src_pts))
    zmin = table_floor(sim, not a.no_table_clip)
    S = build_sets(frame, grids, sim, src64, a.seam_vox, a.dilate, a.delete_rule, a.cells, zmin)
    delete = S["delete"]
    n_src = int(src64.sum())
    # provenance: run refuses a mask built from another rt / transform / voxels.ply
    head = {"prep": os.path.realpath(a.prep), "rt": os.path.realpath(a.rt), "voxels_sha1": sha1(vox_ply),
            "transform_sha1": sha1(os.path.join(a.rt, "transform.json")),
            "params": {"seam_vox": a.seam_vox, "dilate": a.dilate, "delete_rule": a.delete_rule, "cells": a.cells,
                       "table_clip_z_N": zmin}}

    def stop(reason):  # before any GLB / pysdf work (pysdf segfaults on an empty mesh)
        with open(os.path.join(out, "mask_info.json"), "w") as f:
            json.dump({**head, "error": reason, "source_voxels": n_src, "mask_voxels": int(S["mask"].sum()),
                       "delete_voxels": int(delete.sum()), "preserved_source": int(S["preserved"].sum())}, f, indent=1)
        log("mask: STOP:", reason)
        sys.exit(3)

    if not delete.any():
        stop(f"empty mask: no never-observed TRELLIS voxel (seam_vox {a.seam_vox}); nothing to complete")
    if n_src and not S["preserved"].any():
        stop("every source voxel is deleted: VoxHammer would be plain single-view TRELLIS; use a larger --seam_vox")
    if (delete & src64).sum() > 0.9 * n_src:
        log(f"mask: WARNING {int((delete & src64).sum())} of {n_src} source voxels deleted (> 90 %): little context kept")

    # mask.glb: cubes on the sample lattice; checked with the exact count and with pysdf on the written file
    pts, failed = lattice_cover(delete)
    cnt = lattice_counts(pts)
    assert not failed and np.array_equal(cnt >= 3, delete), f"lattice cover failed for {len(failed)} voxels"
    V, F = cubes_mesh(pts)
    glb = os.path.join(out, "mask.glb")
    write_glb(glb, V, F)
    sel = glb_volume_rule(glb) if not a.no_sdf_check else None
    if sel is not None:
        assert np.array_equal(sel, delete), \
            f"mask.glb volume rule: {int((sel & ~delete).sum())} extra, {int((delete & ~sel).sum())} missing voxels"
    so.write_mesh_ply(os.path.join(out, "voxels_delete.ply"), grid_centres(delete))  # what run feeds VoxHammer
    so.write_mesh_ply(os.path.join(out, "mask_voxels_N.ply"), grid_centres(S["mask"]))
    shutil.copyfile(os.path.join(a.rt, "transform.json"), os.path.join(out, "transform_used.json"))  # run checks it

    # unknown voxels of our grid that fall outside TRELLIS' cube (cannot be generated)
    allowed = S["allowed128"]
    pN = obj_to_n(gwf.voxel_centres(allowed.shape[0])[allowed.reshape(-1)], sim, frame)
    raw = grids["unknown"]
    rawN = obj_to_n(gwf.voxel_centres(raw.shape[0])[raw.reshape(-1)], sim, frame)
    variants = {}
    for sv in sorted({0, 1, 2, a.seam_vox}):
        V_ = build_sets(frame, grids, sim, src64, sv, a.dilate, a.delete_rule, a.cells, zmin)
        variants[f"seam_vox={sv}"] = {"mask": int(V_["mask"].sum()), "mask_and_source": int((V_["mask"] & src64).sum()),
                                      "delete_and_source": int((V_["delete"] & src64).sum()),
                                      "regenerated_cells": int(cells_of(V_["delete"] & src64).sum())}
    exact = build_sets(frame, grids, sim, src64, a.seam_vox, a.dilate, a.delete_rule, "exact", zmin)
    pres = S["preserved"]
    hit = np.zeros(int(pres.sum()), bool)  # preserved voxels whose decoded Gaussians may reach `allowed`
    for d in sub_offsets():
        hit |= gwf.lookup(allowed, n_to_obj(grid_centres(pres) + d, sim, frame))
    info = {
        **head,
        "our_grid": {"res": int(raw.shape[0]), "unknown_raw": int(raw.sum()), "allowed": int(allowed.sum()),
                     "unknown_raw_outside_N_cube": int((np.abs(rawN) > 0.5).any(1).sum()),
                     "allowed_outside_N_cube": int((np.abs(pN) > 0.5).any(1).sum())},
        "source_voxels": n_src,
        "mask_voxels": int(S["mask"].sum()),
        "mask_and_source": int((S["mask"] & src64).sum()),
        "mask_source_frac": float((S["mask"] & src64).sum() / max(n_src, 1)),
        "any_rule_voxels": int(S["any"].sum()),
        "delete_voxels": int(delete.sum()),
        "delete_and_source": int((delete & src64).sum()),
        "delete_source_frac": float((delete & src64).sum() / max(n_src, 1)),
        "preserved_source": int(S["preserved"].sum()),
        "preserved_touching_allowed": int(hit.sum()),
        "mask_below_table_dropped": S["mask_below_table"],
        "regenerated_cells": int(cells_of(delete & src64).sum()),
        "ss_cells_free": int(4096 - cells_of(pres).sum()),
        "ss_cells_with_mask": int(cells_of(S["mask"]).sum()),
        "mask_in_frozen_cells": int(S["frozen_mask"].sum()),
        "mask_in_frozen_cells_without_closure": int(exact["frozen_mask"].sum()),
        "glb": {"lattice_points": int(len(pts)), "triangles": int(len(F)), "cube_half": CUBE_HALF,
                "pysdf_volume_rule_equals_delete": None if sel is None else True},
        "variants": variants,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out, "mask_info.json"), "w") as f:
        json.dump(info, f, indent=1)

    src = grid_centres(src64)
    rows = [[paint([(src, GREY), (grid_centres(S["mask"]), RED)], v) for v in VIEWS],
            [paint([(grid_centres(S["preserved"]), GREY), (grid_centres(delete & src64), ORANGE)], v) for v in VIEWS],
            [paint([(grid_centres(S["mask"]), RED)], v) for v in VIEWS]]
    labels = [["source voxels + unseen mask", f"grey: {n_src} source voxels (our label-k mesh); red: {info['mask_voxels']} "
               "mask voxels (never observed, centre rule)"],
              ["source voxels that lose their latents", f"orange: {info['delete_and_source']} deleted source voxels "
               f"({a.cells} cells, {info['regenerated_cells']} cells); grey: preserved (copied back). Empty space is "
               f"free everywhere ({info['ss_cells_free']} of 4096 cells); the splice keeps only never-observed voxels"],
              ["unseen mask alone", f"seam {a.seam_vox} vox, dilate {a.dilate}; {info['mask_and_source']} mask "
               f"voxels hold a source voxel"]]
    figure(rows, labels, [v[0] for v in VIEWS], os.path.join(out, "mask_preview.jpg"),
           title="TRELLIS 64^3 grid, N frame (z up): never-observed mask vs the object's source voxels")
    log("mask:", {k: v for k, v in info.items() if k not in ("prep", "rt", "voxels_sha1", "transform_sha1")}, "->", out)


def cmd_check(a):
    """upstream masking on mask.glb (Blender import, pysdf loop) in a temp render dir; compared with ours."""
    import subprocess
    import tempfile
    out = os.path.join(os.path.abspath(a.out), "mask")
    tmp = tempfile.mkdtemp(prefix="vh_mask_check_", dir=os.environ.get("TMPDIR"))
    code = ("import sys; sys.path.insert(0, '.'); from voxhammer.delete_region_voxel import process_delete_ply; "
            f"process_delete_ply({os.path.join(out, 'mask.glb')!r}, {tmp!r})")
    t0 = time.time()
    subprocess.run([sys.executable, "-c", code], cwd=VH_REPO, check=True)
    up = keys_to_grid(grid_keys(so.read_mesh_ply(os.path.join(tmp, "voxels_delete.ply"))[0]))
    ours = keys_to_grid(grid_keys(so.read_mesh_ply(os.path.join(out, "voxels_delete.ply"))[0]))
    res = {"upstream": int(up.sum()), "ours": int(ours.sum()), "identical": bool(np.array_equal(up, ours)),
           "upstream_only": int((up & ~ours).sum()), "ours_only": int((ours & ~up).sum()),
           "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "mask_check_upstream.json"), "w") as f:
        json.dump(res, f, indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    log("upstream masking of mask.glb:", res)
    if not res["identical"]:
        sys.exit(4)


def crop_like_upstream(rgba_src, rgba_tgt, mask_l):
    """edit_pipeline.preprocess_image after rembg, with the images' own alpha: shared bbox of alpha > 0.8, x1.2
    square crop, 518 px, colour premultiplied by alpha. Inputs: PIL RGBA, RGBA, L. -> PIL RGB, RGB, L."""
    from PIL import Image
    max_size = max(rgba_src.size)
    scale = min(1, 1024 / max_size)
    if scale < 1:
        size = (int(rgba_src.width * scale), int(rgba_src.height * scale))
        rgba_src, rgba_tgt = (im.resize(size, Image.Resampling.LANCZOS) for im in (rgba_src, rgba_tgt))
        mask_l = mask_l.resize(size, Image.Resampling.LANCZOS)
    bs = np.argwhere(np.array(rgba_src)[:, :, 3] > 0.8 * 255)
    bt = np.argwhere(np.array(rgba_tgt)[:, :, 3] > 0.8 * 255)
    bbox = (min(np.min(bs[:, 1]), np.min(bt[:, 1])), min(np.min(bs[:, 0]), np.min(bt[:, 0])),
            max(np.max(bs[:, 1]), np.max(bt[:, 1])), max(np.max(bs[:, 0]), np.max(bt[:, 0])))
    center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    size = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 1.2)
    bbox = (center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2)
    outs = []
    for im in (rgba_src, rgba_tgt):
        x = np.array(im.crop(bbox).resize((518, 518), Image.Resampling.LANCZOS)).astype(np.float32) / 255
        outs.append(Image.fromarray((x[:, :, :3] * x[:, :, 3:4] * 255).astype(np.uint8)))
    return outs[0], outs[1], mask_l.crop(bbox).resize((518, 518), Image.Resampling.LANCZOS)


def preprocess_own_alpha(img_src_path, img_tgt_path, img_mask_path):
    """drop-in for voxhammer.edit_pipeline.preprocess_image: our silhouette instead of rembg on a white flattening."""
    from PIL import Image
    return crop_like_upstream(Image.open(img_src_path).convert("RGBA"), Image.open(img_tgt_path).convert("RGBA"),
                              Image.open(img_mask_path).convert("L"))


def cmd_cond(a):
    from PIL import Image
    d = os.path.join(a.out, "images")
    os.makedirs(d, exist_ok=True)
    rgba = gwc.load_cond_rgba(a.prep, a.view, a.cond)
    assert (rgba[..., 3] > 0.8 * 255).any(), f"view {a.view} ({a.cond}): empty alpha"
    Image.fromarray(rgba).save(os.path.join(d, "2d_render.png"))
    shutil.copyfile(os.path.join(d, "2d_render.png"), os.path.join(d, "2d_edit.png"))  # identical: no 2D edit
    Image.fromarray(np.zeros(rgba.shape[:2], np.uint8)).save(os.path.join(d, "2d_mask.png"))  # same H x W, empty
    src, _, _ = preprocess_own_alpha(*(os.path.join(d, n) for n in ("2d_render.png", "2d_edit.png", "2d_mask.png")))
    src.save(os.path.join(d, "cond_518.png"))
    with open(os.path.join(a.prep, "views", "cams.json")) as f:
        cam = {c["name"]: c for c in json.load(f)}.get(a.view, {})
    info = {"prep": os.path.abspath(a.prep), "view": a.view, "cond": a.cond, "image_name": cam.get("image_name"),
            "size_hw": list(rgba.shape[:2]), "alpha_px": int((rgba[..., 3] > 127).sum()),
            "note": "2d_render == 2d_edit (unedited real view), 2d_mask empty: VoxHammer's 2D K/V mixing is a no-op"}
    with open(os.path.join(d, "cond.json"), "w") as f:
        json.dump(info, f, indent=1)
    log("cond:", info, "->", d)


def mask_problems(out, rt):
    """why mask/ does not belong to this rt and render/voxels.ply ([] = it does)."""
    info = load_mask_info(out)
    if info is None:
        return ["mask/mask_info.json missing"]
    if "error" in info:
        return [f"mask step stopped: {info['error']}"]
    bad = []
    if os.path.realpath(info.get("rt", "")) != os.path.realpath(rt):
        bad.append(f"built from rt {info.get('rt')}, not {os.path.realpath(rt)}")
    with open(os.path.join(rt, "transform.json")) as f:
        T_rt = np.asarray(json.load(f)["matrix_C_to_N"])
    used = os.path.join(out, "mask", "transform_used.json")
    if not os.path.exists(used):
        bad.append("mask/transform_used.json missing")
    else:
        with open(used) as f:
            if not np.allclose(np.asarray(json.load(f)["matrix_C_to_N"]), T_rt, rtol=0, atol=1e-9):
                bad.append("rt/transform.json changed since the mask was built")
    vox = os.path.join(out, "render", "voxels.ply")
    if info.get("voxels_sha1") != sha1(vox):
        bad.append(f"{vox} differs from the voxels.ply the mask was built on")
    return bad


def patch_decode_slat(cls, path):
    """save the decoded structured latent's voxel coords (batch, x, y, z) to path: the Gaussian decoder is
    voxel-major (decoder_gs.to_representation: 32 Gaussians per voxel, in coords order), so the splice can tell which
    voxel each Gaussian comes from."""
    orig = cls.decode_slat

    def decode_slat(self, slat, *args, **kw):
        np.save(path, slat.coords.detach().cpu().numpy().astype(np.int32))
        print(f"[complete_object] slat coords saved: {path} ({slat.coords.shape[0]} voxels)", flush=True)
        return orig(self, slat, *args, **kw)

    cls.decode_slat = decode_slat


def cmd_run(a):
    """VoxHammer through adaptation/run_edit.py, with hooks set from outside: the voxel masking step uses our
    mask (upstream masking of mask.glb, compared with mask/voxels_delete.ply; ours wins on a mismatch), with
    --alpha own the condition crop uses our silhouette instead of rembg, and decode_slat saves the voxel coords."""
    out = os.path.abspath(a.out)
    render = os.path.join(out, "render")
    ours = os.path.join(out, "mask", "voxels_delete.ply")
    for f in ("voxels.ply", "transforms.json", "mesh.ply", "000.png", "149.png"):
        assert os.path.exists(os.path.join(render, f)), f"{render}/{f} missing (sbatch setup step)"
    for f in (ours, os.path.join(out, "mask", "mask.glb"), os.path.join(out, "images", "2d_render.png")):
        assert os.path.exists(f), f"{f} missing: run mask / cond first"
    bad = mask_problems(out, a.rt)
    if bad:
        log("run: mask/ does not match this rt: " + "; ".join(bad) + ". Rerun step mask.")
        sys.exit(2)
    os.makedirs(os.path.join(out, "edit"), exist_ok=True)
    coords_path = os.path.join(out, "edit", "slat_coords.npy")
    if os.path.exists(coords_path):
        os.remove(coords_path)  # never pair old coords with new Gaussians
    os.chdir(VH_REPO)
    sys.path.insert(0, VH_REPO)
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    import inference  # upstream; run_edit.main imports the same module object and wraps these hooks with timing
    import run_edit
    orig_masking = inference.run_voxel_masking

    def masking(mask_glb_path, render_dir, **kw):
        dst = os.path.join(render_dir, "voxels_delete.ply")
        info = {"mode": a.mask_from}
        if a.mask_from == "glb":
            orig_masking(mask_glb_path, render_dir, **kw)
            up = keys_to_grid(grid_keys(so.read_mesh_ply(dst)[0]))
            mine = keys_to_grid(grid_keys(so.read_mesh_ply(ours)[0]))
            info.update({"upstream": int(up.sum()), "ours": int(mine.sum()), "identical": bool(np.array_equal(up, mine))})
            shutil.copyfile(dst, os.path.join(out, "mask", "voxels_delete_upstream.ply"))
        if info.get("identical") is not True:
            shutil.copyfile(ours, dst)
            info["used"] = "ours"
        else:
            info["used"] = "upstream (== ours)"
        with open(os.path.join(out, "mask", "mask_check_run.json"), "w") as f:
            json.dump(info, f, indent=1)
        print(f"[complete_object] voxel mask: {info}", flush=True)
        return {"mask_path": dst}

    inference.run_voxel_masking = masking
    if a.alpha == "own":
        import voxhammer.edit_pipeline as ep
        ep.preprocess_image = preprocess_own_alpha
    from trellis.pipelines import TrellisImageTo3DPipeline  # the class run_edit instantiates
    patch_decode_slat(TrellisImageTo3DPipeline, coords_path)
    sys.argv = ["run_edit.py", "--input_model", a.input_model,
                "--mask_glb", os.path.join(out, "mask", "mask.glb"), "--output_dir", os.path.join(out, "edit"),
                "--render_dir", render, "--image_dir", os.path.join(out, "images"), "--seed", str(a.seed)]
    run_edit.main()


def gen_dict(g):
    """Inria dict (log scale, logit opacity, raw wxyz) in world -> the gen_gs.npz keys (activated)."""
    q = g["rot"].astype(np.float64)
    return {"xyz": g["xyz"].astype(np.float32), "scale": np.exp(g["scale"].astype(np.float64)).astype(np.float32),
            "rotation": (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32),
            "opacity": (1 / (1 + np.exp(-g["opacity"][:, 0].astype(np.float64)))).astype(np.float32),
            "f_dc": g["f_dc"][:, :3].astype(np.float32)}


def parent_voxels(gN, coords, reach=1 / RES):
    """TRELLIS voxel (64^3 index) each decoded Gaussian comes from: Gaussian i <- coords[i // G] (voxel-major,
    G = Gaussians per voxel). Checked: every Gaussian lies within `reach` of its voxel centre (decoder offsets are at
    most 0.75 voxel). -> ((n, 3) int or None, note)."""
    n, m = len(gN["xyz"]), len(coords)
    if m == 0 or n % m:
        return None, f"{n} Gaussians are not a multiple of {m} voxels"
    G = n // m
    par = np.repeat(np.asarray(coords)[:, -3:].astype(np.int64), G, axis=0)
    err = np.abs(gN["xyz"].astype(np.float64) - ((par + 0.5) / RES - 0.5)).max()
    if err > reach + 1e-5:
        return None, f"order check failed: a Gaussian is {err * RES:.2f} voxels from its voxel"
    return par, f"ok: {G} Gaussians per voxel, max offset {err * RES:.2f} voxel"


def splice_select(gC, frame, grids, seam_vox=1, min_opacity=0.05, gN=None, zmin=None, from_preserved=None):
    """TRELLIS Gaussians (world) to take: centre in a never-observed voxel of ours (unknown, > seam_vox from known;
    unknown already excludes free / other / outside), opacity >= min_opacity, not below zmin (z_N, needs gN) and not
    decoded from a preserved voxel. -> take mask, never-to-add mask (below table | from preserved), region counts."""
    p = frame.to_obj(gC["xyz"])
    allowed = allowed_grid(grids, seam_vox)
    opa = 1 / (1 + np.exp(-gC["opacity"][:, 0].astype(np.float64)))
    _, inside = gwf.voxel_index(p, grids["known"].shape[0])
    in_allowed = gwf.lookup(allowed, p)
    below = np.zeros(len(p), bool) if zmin is None else gN["xyz"][:, 2] < zmin
    pres = np.zeros(len(p), bool) if from_preserved is None else from_preserved
    never = below | pres
    take = in_allowed & (opa >= min_opacity) & ~never
    region = {n: int(gwf.lookup(grids[n], p).sum()) for n in ("known", "free", "other", "outside", "unknown")}
    region["seam_band"] = int((gwf.lookup(grids["unknown"], p) & ~in_allowed).sum())
    region["outside_our_cube"] = int((~inside).sum())
    region["allowed_low_opacity"] = int((in_allowed & (opa < min_opacity)).sum())
    region["allowed_below_table"] = int((in_allowed & below).sum())
    region["allowed_from_preserved_voxel"] = int((in_allowed & pres & ~below).sum())
    return take, never, region


def cmd_splice(a):
    t0 = time.time()
    default_paths(a)
    frame, grids, sim = load_inputs(a.prep, a.rt)
    gs_path = a.gs or os.path.join(a.out, "edit", "output_gaussians.ply")
    gN, gC = so.load_decoded(gs_path, a.gs_format, sim)
    # same seam and table clip as the mask (a seam set through MASK_ARGS must also reach splice / merge: SEAM=)
    mi = load_mask_info(a.out)
    mp = (mi or {}).get("params", {})
    if a.seam_vox is None:
        a.seam_vox = mp.get("seam_vox", 1)
    elif mi is not None and mp.get("seam_vox", a.seam_vox) != a.seam_vox:
        log(f"splice: --seam_vox {a.seam_vox} but the mask used {mp['seam_vox']}: set SEAM={mp['seam_vox']} (not "
            f"MASK_ARGS) so mask, splice and merge agree")
        sys.exit(2)
    zmin = mp.get("table_clip_z_N") if mi is not None else table_floor(sim, not a.no_table_clip)
    # Gaussians decoded from preserved source voxels (TRELLIS' copy of our own surface) are never added
    from_pres, parent_note = None, "no edit/slat_coords.npy (old run or --gs): parent filter off"
    cpath = a.coords or os.path.join(a.out, "edit", "slat_coords.npy")
    dpath = os.path.join(a.out, "mask", "voxels_delete.ply")
    if os.path.exists(cpath) and os.path.exists(dpath):
        par, parent_note = parent_voxels(gN, np.load(cpath))
        if par is not None:
            src64 = keys_to_grid(grid_keys(so.read_mesh_ply(os.path.join(a.rt, "render", "voxels.ply"))[0]))
            preserved = src64 & ~keys_to_grid(grid_keys(so.read_mesh_ply(dpath)[0]))
            from_pres = preserved[par[:, 0], par[:, 1], par[:, 2]]
    elif os.path.exists(cpath):
        parent_note = "no mask/voxels_delete.ply: parent filter off"
    log("splice: parent filter:", parent_note)
    take, never, region = splice_select(gC, frame, grids, a.seam_vox, a.min_opacity, gN, zmin, from_pres)
    ours = so.read_gs_ply(a.gs_label)
    s = load_seen_k(a.prep, a.label, so.gs_len(ours))
    keep = ~s["closure"]
    sp = os.path.join(a.out, "splice")
    os.makedirs(sp, exist_ok=True)
    np.savez_compressed(os.path.join(sp, "gen_gs_vh.npz"), **gen_dict(so.gs_subset(gC, take)))
    np.savez_compressed(os.path.join(sp, "gen_gs_all.npz"), **gen_dict(gC))  # all decoded (compare column)
    os.makedirs(os.path.join(a.out, "merge_in"), exist_ok=True)  # completion_gs.py --gen applies the same rule again
    np.savez_compressed(os.path.join(a.out, "merge_in", "gen_gs.npz"), **gen_dict(so.gs_subset(gC, ~never)))
    gen_part = so.gs_subset(gC, take)
    gen_part["f_rest"] = np.zeros((so.gs_len(gen_part), 0), np.float32)
    obj = so.gs_concat([so.gs_subset(ours, keep), gen_part])
    so.write_gs_ply(os.path.join(sp, "object_vh.ply"), obj)
    info = {"label": a.label, "edit_gaussians": os.path.abspath(gs_path), "label_ply": os.path.abspath(a.gs_label),
            "params": {"seam_vox": a.seam_vox, "min_opacity": a.min_opacity, "table_clip_z_N": zmin},
            "parent_filter": parent_note, "merge_in_rows": int((~never).sum()),
            "ours_rows": so.gs_len(ours), "ours_kept": int(keep.sum()), "ours_observed": int(s["observed"].sum()),
            "ours_grey": int(s["grey"].sum()), "closure_dropped": int(s["closure"].sum()),
            "trellis_decoded": so.gs_len(gC), "trellis_added": int(take.sum()), "trellis_dropped": int((~take).sum()),
            "trellis_by_region": region, "object_rows": so.gs_len(obj), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(sp, "splice_info.json"), "w") as f:
        json.dump(info, f, indent=1)

    rgb = lambda g: np.clip(0.5 + so.C0 * g["f_dc"][:, :3], 0, 1)  # noqa: E731
    op = lambda g: 1 / (1 + np.exp(-g["opacity"][:, 0]))  # noqa: E731
    mine = so.gs_subset(ours, keep & (op(ours) >= 0.1))
    gen_vis = so.gs_subset(gen_part, op(gen_part) >= 0.1)
    lay_ours = (sim.to_N(mine["xyz"]), rgb(mine))
    rows = [[paint([lay_ours], v, psize=2) for v in VIEWS],
            [paint([(sim.to_N(gen_vis["xyz"]), rgb(gen_vis))], v, psize=2) for v in VIEWS],
            [paint([lay_ours, (sim.to_N(gen_vis["xyz"]), RED)], v, psize=2) for v in VIEWS]]
    labels = [["ours kept", f"{info['ours_kept']} label-{a.label} Gaussians (observed + grey), closure dropped"],
              ["TRELLIS added", f"{info['trellis_added']} of {info['trellis_decoded']} VoxHammer Gaussians, in "
               f"never-observed voxels"],
              ["spliced", "ours in colour, added ones in red"]]
    figure(rows, labels, [v[0] for v in VIEWS], os.path.join(sp, "splice_preview.jpg"),
           title="Splice in the N frame (opacity >= 0.1 shown)")
    log("splice:", info, "->", sp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["gs1", "mask", "check", "cond", "run", "splice"])
    p.add_argument("--out", required=True, help="output/complete_voxhammer/<scene>/k<k>")
    p.add_argument("--prep", default=None, help="completion_prepare.py dir (default <out>/prep)")
    p.add_argument("--rt", default=None, help="VoxHammer prep dir: transform.json, render/, model.glb (default <out>/rt)")
    p.add_argument("--label", type=int, default=None, help="default: prep object.json")
    p.add_argument("--gs_label", default=None, help="baked label-k PLY (default <model>/../export_beags/label_<k>.ply)")
    # mask
    p.add_argument("--seam_vox", type=int, default=None,
                   help="mask / splice: our voxels this close to a known one are not never-observed (completion_gs.py "
                        "--seam_vox); mask default 1, splice default = the mask's (must match it)")
    p.add_argument("--no_table_clip", action="store_true",
                   help="mask: keep voxels more than one TRELLIS voxel below the table plane (splice follows the mask)")
    p.add_argument("--dilate", type=int, default=0, help="mask: dilation in TRELLIS voxels (free / other stay out)")
    p.add_argument("--delete_rule", choices=["centre", "any"], default="centre",
                   help="mask: a TRELLIS voxel is regenerated when any of its 27 samples / its centre is never-observed")
    p.add_argument("--cells", choices=["closure", "exact"], default="closure",
                   help="mask: regenerate whole 4^3 latent cells that hold a mask voxel (else most are frozen)")
    p.add_argument("--no_sdf_check", action="store_true", help="mask: skip the pysdf check of mask.glb")
    # cond
    p.add_argument("--view", default="00", help="cond: prep view name")
    p.add_argument("--cond", default="gw", choices=list(gwc.CONDS), help="cond: input type (completion/cond_views.py)")
    # run
    p.add_argument("--input_model", default=None, help="run: model.glb (default <rt>/model.glb; only a path)")
    p.add_argument("--mask_from", choices=["glb", "ours"], default="glb",
                   help="run: upstream masking of mask.glb (checked against ours) | write ours directly")
    p.add_argument("--alpha", choices=["own", "rembg"], default="own", help="run: condition crop alpha")
    p.add_argument("--seed", type=int, default=0)
    # splice
    p.add_argument("--gs", default=None, help="splice: decoded Gaussians (default <out>/edit/output_gaussians.ply)")
    p.add_argument("--gs_format", choices=["voxhammer", "N", "colmap"], default="voxhammer")
    p.add_argument("--min_opacity", type=float, default=0.05)
    p.add_argument("--coords", default=None, help="splice: decoded voxel coords (default <out>/edit/slat_coords.npy)")
    a = p.parse_args(argv)
    a.prep = a.prep or os.path.join(a.out, "prep")
    a.rt = a.rt or os.path.join(a.out, "rt")
    a.input_model = os.path.abspath(a.input_model or os.path.join(a.rt, "model.glb"))  # before run's chdir
    if a.seam_vox is None and a.cmd != "splice":
        a.seam_vox = 1
    os.makedirs(a.out, exist_ok=True)
    {"gs1": cmd_gs1, "mask": cmd_mask, "check": cmd_check, "cond": cmd_cond, "run": cmd_run, "splice": cmd_splice}[a.cmd](a)


if __name__ == "__main__":
    main()
