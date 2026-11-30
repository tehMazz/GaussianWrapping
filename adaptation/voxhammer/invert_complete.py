#!/usr/bin/env python
"""Object completion "2b-invert" (inversion completion; ours; VoxHammer env, upstream untouched).

Our INCOMPLETE label-k object (only the observed voxels of the completion prep, closure Gaussians dropped) is encoded
into TRELLIS, pushed part of the way into noise (strength t0, SDEdit: x_t0 = (1 - t0) x0 + (s_min + (1 - s_min) t0)
eps), and denoised by stock TRELLIS with several of our views as the condition (multi-image "multidiffusion"), with
no mask and no K/V copying. TRELLIS returns the object complete; the splice and completion_gs.py then add only
generated Gaussians, our observed ones stay bit-exact. Design and its changes: README_complete.md "Inversion completion".

Frames: N of the existing VoxHammer completion round trip (output/complete_voxhammer/<name>/k<k>/rt: transform.json,
150 renders of gs1 = label k without closure Gaussians); our object cube of the prep (prep/object.json, grids.npz).
complete_object.py's mapping / splice / parent-filter helpers are reused as they are.

Subcommands (outputs flat in --out = output/complete_invert/<name>/k<k>):
  src     CPU  prep `known` (128^3) -> TRELLIS 64^3 source voxels in N (27 sub-samples strictly inside each TRELLIS
               voxel pulled + known centres pushed, table clip), provenance check of rt against the prep (exit 2), own render dir (PNGs symlinked from rt,
               voxels.ply = OUR source voxels) -> src/{voxels_src_N.ply, src_info.json, src_preview.jpg}, render/
  cond    CPU  518 px TRELLIS crops of the prep views with our own alpha -> cond/{cond_<view>.png, cond.json, cond_sheet.jpg}
  run     GPU  DINOv2 features of the 150 renders on the source voxels, encode once (SS latent, structured latent; per
               yaw with --yaw auto), then for every seed and t0: SS SDEdit (or --strength_map) -> occupancy (floaters
               dropped, table clip) -> structured latent on the new occupancy (default --slat_start strength_map:
               every voxel from t = 1, source voxels held at their own latent's marginal down to t0) -> Gaussians
               -> <tag>/{occ_N.ply, slat_coords.npy, gen_gs_N.ply, sample_info.json}, enc/, run_info[_<variant>].json
  splice  CPU  per tag: parent filter (no Gaussian decoded from a source voxel) + table clip ->
               <tag>/{gen_gs_all.npz, merge_in/gen_gs.npz, object_inv.ply, splice_info.json, splice_preview.jpg};
               sweep.json, sweep_preview.jpg (only tags sampled from the current source)
Tags: t<100 t0> (t050, t070, t090, t100), _s<seed> for seeds other than 0, _<variant> with --variant (t070_sm). The merge (completion_gs.py --select
unknown / notknown) and the renders run in the GW env (slurm/gw_complete_invert.sh).
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import complete_object as co  # noqa: E402  (loads gw_frame, gw_cond_views, gw_grid_titles by path)
import invert_core as ic  # noqa: E402
import scene_object as so  # noqa: E402

VH_REPO, BG = co.VH_REPO, co.BG
gwf, gwc = co.gwf, co.gwc
WEIGHTS = os.environ.get("VH_WEIGHTS", "/leonardo_work/IscrC_EditGS/weights")
N_RT_VIEWS = 150


def log(*a):
    print("[invert_complete]", *a, flush=True)


def jload(p):
    with open(p) as f:
        return json.load(f)


def jsave(p, d):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w") as f:
        json.dump(d, f, indent=1)


def rt_pngs(render):
    return sorted(glob.glob(os.path.join(render, "[0-9][0-9][0-9].png")))


def read_grid(ply):
    return co.keys_to_grid(co.grid_keys(so.read_mesh_ply(ply)[0]))


# ------------------------------------------------------------------------------------------------- src
def provenance(prep, rt):
    """why rt was not built from the prep's model ([] = it was): rt/transform.json "mesh" (<run>/mesh/label_k.ply,
    relative to the repo root) and prep object.json stats.model (<run>/beags) must share the run dir, or the mesh lies
    inside this prep (an rt built with MESH=known_mesh: prep/known_mesh.ply, made from this prep; then the gs1 check
    below is required); the gs1 the 150 views show (<rt>/../gs1/gs1_info.json, if present) must be that run's label
    PLY; 150 renders."""
    bad = []
    T = jload(os.path.join(rt, "transform.json"))
    model = jload(os.path.join(prep, "object.json"))["stats"]["model"]
    run_prep = os.path.realpath(os.path.dirname(model))
    mesh = T.get("mesh")
    gi = os.path.join(os.path.dirname(os.path.abspath(rt)), "gs1", "gs1_info.json")
    if mesh is None:
        bad.append("rt/transform.json has no 'mesh' entry")
    else:
        mp = mesh if os.path.isabs(mesh) else os.path.join(BG, mesh)
        if os.path.realpath(mp).startswith(os.path.realpath(prep) + os.sep):
            if not os.path.exists(gi):
                bad.append(f"rt mesh {mesh} is a mesh of this prep, but {gi} (which run the 150 renders show) is "
                           "missing")
        else:
            run_rt = os.path.realpath(os.path.dirname(os.path.dirname(mp)))
            if run_rt != run_prep:
                bad.append(f"rt was made from {run_rt} (mesh {mesh}), the prep from {run_prep}")
    if os.path.exists(gi):
        lp = jload(gi).get("label_ply", "")
        if os.path.realpath(os.path.dirname(os.path.dirname(lp))) != run_prep:
            bad.append(f"rt renders show {lp}, not a label PLY of {run_prep}")
    n = len(rt_pngs(os.path.join(rt, "render")))
    if n != N_RT_VIEWS:
        bad.append(f"rt/render has {n} renders, expected {N_RT_VIEWS}")
    return bad


def resolution_ratio(frame, sim, res):
    """one TRELLIS voxel (1/64 in N) in units of one of our voxels (frame.scale / res, world)."""
    return float((1 / 64 / sim.s) / (frame.scale / res))


def cmd_src(a):
    t0 = time.time()
    out = os.path.abspath(a.out)
    sd, rd = os.path.join(out, "src"), os.path.join(out, "render")
    os.makedirs(sd, exist_ok=True)
    link = os.path.join(out, "prep")
    if not os.path.exists(link) and os.path.abspath(a.prep) != os.path.abspath(link):
        os.symlink(os.path.abspath(a.prep), link)
    head = {"prep": os.path.realpath(a.prep), "rt": os.path.realpath(a.rt)}
    bad = provenance(a.prep, a.rt)
    if bad and not a.skip_provenance:
        jsave(os.path.join(sd, "src_info.json"), {**head, "error": "provenance: " + "; ".join(bad)})
        log("src: STOP (provenance): " + "; ".join(bad))
        sys.exit(2)
    frame, grids, sim = co.load_inputs(a.prep, a.rt)
    known = grids["known"]
    ratio = resolution_ratio(frame, sim, known.shape[0])
    to_obj = lambda q: co.n_to_obj(q, sim, frame)  # noqa: E731
    to_n = lambda p: co.obj_to_n(p, sim, frame)  # noqa: E731
    extra = {}
    if a.src == "grid":
        # interior: the 27 pull sub-samples strictly inside each TRELLIS voxel (+-H/2), so a known sheet does not turn
        # on the TRELLIS voxels on both sides of a shared face (overlap: +-H, on the faces)
        src, pull, push = ic.known_to_n64(known, to_obj, to_n, ic.H / 2 if a.src_rule == "interior" else ic.H)
        if a.src_rule == "push":
            src = push
        extra = {"src_rule": a.src_rule, "pull": int(pull.sum()), "push": int(push.sum()),
                 "push_not_pull": int((push & ~pull).sum())}
    else:  # known_mesh: marching cubes of known (completion/known_mesh.py) voxelised like upstream (a surface shell)
        km = co._load("gw_known_mesh", os.path.join(BG, "gaussian_wrapping", "completion", "known_mesh.py"))
        V, F = km.known_mesh(known, frame, a.mesh_close)
        VN = sim.to_N(V)
        mply = os.path.join(sd, "known_mesh_N.ply")
        so.write_mesh_ply(mply, VN, F)
        tmp = os.path.join(sd, "_voxels_known_mesh.ply")
        idx = so.voxelize_like_upstream(mply, tmp)
        os.remove(tmp)
        src = co.keys_to_grid(idx)
        extra = {"mesh_vertices": int(len(V)), "mesh_faces": int(len(F)), "mesh_close": a.mesh_close,
                 "mesh_vertices_outside_N_cube": int((np.abs(VN) > 0.5).any(1).sum())}
    n_raw = int(src.sum())
    if a.src_close > 0:
        src = ic.close(src, a.src_close)
    zmin = co.table_floor(sim, not a.no_table_clip)
    below = np.zeros_like(src) if zmin is None else (so.preset_grid64()[:, 2] < zmin).reshape(src.shape)
    n_below = int((src & below).sum())
    src = src & ~below
    params = {"src": a.src, "src_close": a.src_close, "table_clip_z_N": zmin}
    if not src.any():
        jsave(os.path.join(sd, "src_info.json"), {**head, "params": params, "error": "empty source: no known voxel "
                                                  "maps into the TRELLIS cube"})
        log("src: STOP: empty source")
        sys.exit(3)
    # own render dir: PNGs symlinked from rt, OUR voxels.ply (the old features.npz is dropped when it changes)
    os.makedirs(rd, exist_ok=True)
    for f in rt_pngs(os.path.join(a.rt, "render")):
        dst = os.path.join(rd, os.path.basename(f))
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.realpath(f), dst)
    for f in ("transforms.json", "mesh.ply"):
        shutil.copyfile(os.path.join(a.rt, "render", f), os.path.join(rd, f))
    vply = os.path.join(rd, "voxels.ply")
    old = co.sha1(vply) if os.path.exists(vply) else None
    so.write_mesh_ply(vply, co.grid_centres(src))
    new_sha = co.sha1(vply)
    feats = os.path.join(rd, "features.npz")
    if old != new_sha and os.path.exists(feats):
        os.remove(feats)
        log("src: voxels.ply changed, old render/features.npz removed")
    so.write_mesh_ply(os.path.join(sd, "voxels_src_N.ply"), co.grid_centres(src))
    rt64 = read_grid(os.path.join(a.rt, "render", "voxels.ply"))
    rt_guess = rt64 & ~ic.dilate(src, 1)
    near_rt = src & ic.dilate(rt64, 2)
    info = {**head, "params": params, "voxels_sha1": new_sha, "transform_sha1": co.sha1(os.path.join(a.rt, "transform.json")),
            "provenance": bad or "ok", "known_voxels_128": int(known.sum()),
            "trellis_voxel_in_our_voxels": round(ratio, 3), "src_raw": n_raw, "src_below_table_dropped": n_below,
            "src": int(src.sum()), **extra, "rt_voxels": int(rt64.sum()), "src_and_rt": int((src & rt64).sum()),
            "rt_guess": int(rt_guess.sum()), "src_within_2_of_rt": float(near_rt.sum() / max(int(src.sum()), 1)),
            "src_cells16": int(ic.cells16(src).sum()), "n_rt_views": len(rt_pngs(rd)),
            "seconds": round(time.time() - t0, 1)}
    if ratio < 0.9:
        log(f"src: WARNING a TRELLIS voxel is only {ratio:.2f} of our voxels: the source is coarser than ours is fine, "
            "finer may leave gaps (the push covers the centres)")
    jsave(os.path.join(sd, "src_info.json"), info)
    gc = co.grid_centres
    rows = [[co.paint([(gc(src), co.GREY)], v) for v in co.VIEWS],
            [co.paint([(gc(rt64), co.BLUE)], v) for v in co.VIEWS],
            [co.paint([(gc(src), co.GREY), (gc(rt_guess), co.RED)], v) for v in co.VIEWS]]
    labels = [["source voxels (ours, observed)", f"{info['src']} TRELLIS voxels from {info['known_voxels_128']} known "
               f"voxels ({a.src}); what 2b-invert encodes"],
              ["GW closed-mesh voxels (rt)", f"{info['rt_voxels']} voxels of rt/render/voxels.ply (not used)"],
              ["GW guess of the hidden side", f"red: {info['rt_guess']} rt voxels > 1 voxel from the source (a proxy "
               "target, not ground truth)"]]
    co.figure(rows, labels, [v[0] for v in co.VIEWS], os.path.join(sd, "src_preview.jpg"),
              title="2b-invert source: our observed voxels on TRELLIS' 64^3 grid (N frame, z up)")
    log("src:", {k: v for k, v in info.items() if k not in ("prep", "rt", "voxels_sha1", "transform_sha1")}, "->", sd)


# ------------------------------------------------------------------------------------------------ cond
def rt_near_views(prep, rt, sim, names):
    """for each prep view, the rt render whose camera direction from the N origin is closest -> list of (name, png)."""
    cams = {c["name"]: c for c in jload(os.path.join(prep, "views", "cams.json"))}
    frames = jload(os.path.join(rt, "render", "transforms.json"))["frames"]
    loc = np.array([np.asarray(f["transform_matrix"], np.float64)[:3, 3] for f in frames])
    loc /= np.linalg.norm(loc, axis=1, keepdims=True)
    out, used = [], set()
    for n in names:
        c = sim.to_N(np.asarray(cams[n]["c2w"], np.float64)[:3, 3][None])[0]
        j = int(np.argmax(loc @ (c / np.linalg.norm(c))))
        if j in used:
            continue
        used.add(j)
        out.append((n, os.path.join(rt, "render", frames[j]["file_path"])))
    return out


def cmd_cond(a):
    from PIL import Image
    d = os.path.join(os.path.abspath(a.out), "cond")
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "cond_*.png")):
        os.remove(f)
    cams = jload(os.path.join(a.prep, "views", "cams.json"))
    names = [c["name"] for c in cams][: a.max_views]
    byname = {c["name"]: c for c in cams}
    if a.cond_src == "prep":
        srcs = [(n, None) for n in names]
    else:
        srcs = rt_near_views(a.prep, a.rt, so.Similarity.load(os.path.join(a.rt, "transform.json")), names)
    views, skipped, cells = [], [], []
    for n, png in srcs:
        rgba = gwc.load_cond_rgba(a.prep, n, a.cond) if png is None else np.asarray(Image.open(png).convert("RGBA"))
        npx = int((rgba[..., 3] > 0.8 * 255).sum())
        if npx < a.min_alpha_px:
            skipped.append({"name": n, "alpha_px": npx})
            continue
        im = Image.fromarray(np.ascontiguousarray(rgba))
        crop, _, _ = co.crop_like_upstream(im, im, Image.fromarray(np.zeros(rgba.shape[:2], np.uint8)))
        f = os.path.join(d, f"cond_{n}.png")
        crop.save(f)
        views.append({"name": n, "file": os.path.basename(f), "image_name": byname[n].get("image_name"),
                      "source": png or f"prep views ({a.cond})", "alpha_px": npx})
        cells.append(np.asarray(crop.resize((256, 256))))
    if not views:
        jsave(os.path.join(d, "cond.json"), {"error": "no view with enough alpha", "skipped": skipped})
        log("cond: STOP: no usable view")
        sys.exit(3)
    info = {"prep": os.path.realpath(a.prep), "cond": a.cond, "cond_src": a.cond_src, "views": views,
            "skipped": skipped, "note": "TRELLIS crop with our own alpha (complete_object.crop_like_upstream), 518 px"}
    jsave(os.path.join(d, "cond.json"), info)
    co.figure([cells], [["condition views", f"{len(views)} views ({a.cond_src}, {a.cond}), as TRELLIS sees them"]],
              [f"{v['name']} {v['image_name'] or ''}".strip() for v in views], os.path.join(d, "cond_sheet.jpg"))
    log("cond:", len(views), "views,", len(skipped), "skipped ->", d)


# ------------------------------------------------------------------------------------------------- run
def src_problems(a, si):
    """why src/src_info.json does not belong to this --rt / --prep ([] = it does)."""
    bad = []
    if os.path.realpath(a.rt) != si.get("rt") or os.path.realpath(a.prep) != si.get("prep"):
        bad.append(f"src was built from rt {si.get('rt')} / prep {si.get('prep')}")
    elif co.sha1(os.path.join(a.rt, "transform.json")) != si.get("transform_sha1"):
        bad.append("rt/transform.json changed since src")
    return bad


def real_backend():
    """the VoxHammer env's TRELLIS copy, DINOv2 from the local hub cache (run_edit.patch_torch_hub)."""
    os.chdir(VH_REPO)
    sys.path.insert(0, VH_REPO)
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPCONV_ALGO", "native")
    from run_edit import patch_torch_hub
    patch_torch_hub()
    from voxhammer.extract_feature import extract_features
    from trellis.pipelines import TrellisImageTo3DPipeline
    import trellis.modules.sparse as sp

    def load(path):
        pipe = TrellisImageTo3DPipeline.from_pretrained(path)
        pipe.cuda()
        return pipe

    return SimpleNamespace(extract_features=lambda d: extract_features(d, model="dinov2_vitl14_reg", batch_size=10),
                           load_pipeline=load, SparseTensor=sp.SparseTensor)


def encode(pipe, B, src64, fpath, yaw_k, enc_dir, key):
    """-> dict: x0_ss (torch, 1 x 8 x 16^3), slat coords (n, 3) / normalised feats (n, 8) (numpy, rotated by yaw_k),
    round-trip stats. Cached in enc/enc.pt (yaw 0) or enc/enc_y<deg>.pt under key (sha1 of voxels.ply and
    features.npz, yaw)."""
    import torch
    cache = os.path.join(enc_dir, "enc.pt" if yaw_k % 4 == 0 else f"enc_y{90 * (yaw_k % 4)}.pt")
    dev = pipe.device
    if os.path.exists(cache):
        E = torch.load(cache, map_location="cpu", weights_only=False)
        if E.get("key") == key:
            E["x0_ss"] = E["x0_ss"].to(dev)
            log("run: encoding from cache", cache)
            return E
    src_r = ic.rot90_z_grid(src64, yaw_k)
    with torch.no_grad():
        vox = torch.zeros(1, 1, 64, 64, 64, dtype=torch.float32, device=dev)
        c = torch.from_numpy(np.argwhere(src_r)).long().to(dev)
        vox[0, 0, c[:, 0], c[:, 1], c[:, 2]] = 1
        x0_ss = pipe.models["sparse_structure_encoder"](vox, sample_posterior=False)
        rec = (pipe.models["sparse_structure_decoder"](x0_ss)[0, 0] > 0).cpu().numpy()
        F = np.load(fpath)
        idx = ic.rot90_z_coords(F["indices"].astype(np.int64), yaw_k)
        assert np.array_equal(np.sort(ic.voxel_key(idx)), np.sort(ic.voxel_key(np.argwhere(src_r)))), \
            "features.npz indices are not the source voxels: rerun src (it drops a stale features.npz)"
        st = B.SparseTensor(feats=torch.from_numpy(F["patchtokens"].astype(np.float32)).to(dev),
                            coords=torch.cat([torch.zeros(len(idx), 1, dtype=torch.int32),
                                              torch.from_numpy(idx).int()], 1).to(dev))
        slat = pipe.models["slat_encoder"](st, sample_posterior=False)
        mean = torch.tensor(pipe.slat_normalization["mean"], device=dev)[None]
        std = torch.tensor(pipe.slat_normalization["std"], device=dev)[None]
        feats_n = ((slat.feats.float() - mean) / std).cpu().numpy().astype(np.float32)
        coords = slat.coords[:, 1:].cpu().numpy().astype(np.int64)
        # SS latent stats (raw encoder means, what SDEdit mixes with eps): inside vs outside the source's 4^3 cells
        z = x0_ss.float()[0].cpu().numpy()  # (C, 16, 16, 16)
        c16 = ic.cells16(src_r)
        ss_stats = {"ss_x0_mean": float(z.mean()), "ss_x0_std": float(z.std()),
                    "ss_x0_std_src_cells": float(z[:, c16].std()) if c16.any() else None,
                    "ss_x0_std_other_cells": float(z[:, ~c16].std()) if (~c16).any() else None,
                    "ss_x0_mean_src_cells": float(z[:, c16].mean()) if c16.any() else None,
                    "ss_x0_mean_other_cells": float(z[:, ~c16].mean()) if (~c16).any() else None}
    rt = {"src": int(src_r.sum()), "ss_rec": int(rec.sum()), "ss_roundtrip_iou": ic.iou(rec, src_r),
          "ss_roundtrip_recall": float((rec & src_r).sum() / max(int(src_r.sum()), 1)),
          "slat_n": int(len(coords)), "slat_feat_mean": float(feats_n.mean()), "slat_feat_std": float(feats_n.std()),
          **ss_stats}
    E = {"key": key, "x0_ss": x0_ss.detach().cpu(), "coords": coords, "feats_n": feats_n, "stats": rt}
    os.makedirs(enc_dir, exist_ok=True)
    torch.save(E, cache)
    E["x0_ss"] = E["x0_ss"].to(dev)
    return E


def occ_metrics(occ, src, rt_guess, frame, sim, grids, seam_vox, enclosed_src=None):
    """counts of a 64^3 occupancy against our source and our grids (centres looked up in the object cube).
    Closedness without GW: `enclosed` = voxels a flood fill from the cube boundary cannot reach through
    ~dilate(occ, 1) (0 for an open relief); `enclosed_src` is the same for the source alone."""
    new = occ & ~src
    pn = co.n_to_obj(co.grid_centres(new), sim, frame)
    res = grids["known"].shape[0]
    _, inside = gwf.voxel_index(pn, res)
    yt = ic.yaw_tolerant(occ, src)
    face = np.zeros_like(occ)
    face[[0, -1]] = face[:, [0, -1]] = face[:, :, [0, -1]] = True
    m = {"occ": int(occ.sum()), "src": int(src.sum()), "src_recall": float((occ & src).sum() / max(int(src.sum()), 1)),
         "src_recall_tol": ic.recall_tol(src, occ), "iou_src": ic.iou(occ, src), "new": int(new.sum()),
         "new_in_allowed": int(gwf.lookup(co.allowed_grid(grids, seam_vox), pn).sum())}
    for n in ("free", "other", "outside", "known"):
        m[f"new_in_{n}"] = int(gwf.lookup(grids[n], pn).sum())
    m["new_outside_our_cube"] = int((~inside).sum())
    m["enclosed"] = ic.enclosed(occ)
    m["enclosed_src"] = ic.enclosed(src) if enclosed_src is None else int(enclosed_src)
    m["rt_guess"] = int(rt_guess.sum())
    m["rt_guess_recall"] = float((occ & rt_guess).sum() / max(int(rt_guess.sum()), 1))
    m["rt_guess_recall_tol"] = ic.recall_tol(rt_guess, occ)
    m["occ_on_cube_faces"] = int((occ & face).sum())
    m["yaw_tol"] = yt  # tolerant recall / precision of occ vs the source turned by 0/90/180/270 (diagnostic)
    m["best_yaw_deg_diag"] = 90 * int(np.argmax([y["recall"] for y in yt]))  # meaningful at t0 = 1 only
    return m


def mv(pipe, name, K, n_steps, mode):
    return pipe.inject_sampler_multi_image(name, K, max(int(n_steps), 1), mode=mode)


def clip_below(occ, zmin):
    """-> (occ without the voxels below the table, n dropped)."""
    if zmin is None:
        return occ, 0
    below = (so.preset_grid64()[:, 2] < zmin).reshape(occ.shape)
    return occ & ~below, int((occ & below).sum())


def ss_occupancy(pipe, E, cond, K, t0, seed, a, ctx, k, start):
    """stage 1 for one (t0, seed) at yaw k: start = sdedit (x0 noised to t0) | strength_map (cells without a source
    voxel from t = 1, source cells reset to t0) | ode (the reverse-ODE trajectory of the source, ctx['ode_traj']).
    -> (occupancy in N before any filter, info dict)."""
    import torch
    dev = pipe.device
    ssp = dict(pipe.sparse_structure_sampler_params)
    i0, t0e = ic.snap_up(t0, ssp["steps"], ssp["rescale_t"])
    x0 = E["x0_ss"]
    eps = torch.from_numpy(ic.ss_noise(seed, x0.shape)).to(dev)
    info = {"t0_req": float(t0), "t0_eff": round(t0e, 6), "i0": i0, "seed": int(seed), "ss_start": start}
    anchor, first = None, i0
    if start == "strength_map":  # hidden cells at full strength, source cells at t0
        cells = torch.from_numpy(ic.cells16(ic.rot90_z_grid(ctx["src"], k)).astype(np.float32))[None, None].to(dev)
        anchor, first = ic.strength_anchor(cells, x0, eps, t0e), 0
        x = eps
    elif start == "ode":
        x = ctx["ode_traj"][i0]
    else:
        x = ic.noise_to(x0, eps, t0e)
    info["n_steps_ss"] = ssp["steps"] - first
    info["n_cfg_steps_ss"] = ic.n_cfg_steps(first, ssp)
    with torch.no_grad():
        with mv(pipe, "sparse_structure_sampler", K, ssp["steps"] - first, a.mv_mode):
            z = ic.denoise_from(pipe.sparse_structure_sampler, pipe.models["sparse_structure_flow_model"], x, first,
                                cond, ssp, anchor)
        occ_r = (pipe.models["sparse_structure_decoder"](z)[0, 0] > a.ss_thresh).cpu().numpy()
    return ic.rot90_z_grid(occ_r, -k), info  # back to N


def ss_start_of(a):
    return "strength_map" if a.strength_map else ("ode" if a.ss_noise == "ode" else "sdedit")


def opacity_by_parent(gN, coords, src, min_opacity):
    """mean opacity and share >= min_opacity of the decoded Gaussians from source voxels and from new voxels (parent
    = voxel-major order of the decoder): a faint, washed-out new side shows up here."""
    par, note = co.parent_voxels(gN, coords)
    if par is None:
        return {"opacity_by_parent": "n/a: " + note}
    from_src = src[par[:, 0], par[:, 1], par[:, 2]]
    opa = 1 / (1 + np.exp(-gN["opacity"][:, 0].astype(np.float64)))
    out = {}
    for name, m in (("src", from_src), ("new", ~from_src)):
        out[f"opa_{name}_n"] = int(m.sum())
        out[f"opa_{name}_mean"] = round(float(opa[m].mean()), 4) if m.any() else None
        out[f"opa_{name}_frac_ge_min"] = round(float((opa[m] >= min_opacity).mean()), 4) if m.any() else None
    return out


def sample_one(pipe, B, E, cond, K, t0, seed, a, ctx):
    """one (t0, seed): SS start (sdedit | strength_map | ode) -> occupancy -> SLat (strength map or SDEdit) ->
    Gaussians (N). -> (outputs dict, sample_info dict)."""
    import torch
    dev = pipe.device
    k = ctx["yaw_k"]
    slp = dict(pipe.slat_sampler_params)
    occ_raw, info = ss_occupancy(pipe, E, cond, K, t0, seed, a, ctx, k, ss_start_of(a))
    info.update({"ss_noise": a.ss_noise, "strength_map": bool(a.strength_map), "mv_mode": a.mv_mode, "n_views": K})
    occ, notes = occ_raw.copy(), []
    src = ctx["src"]
    if a.ss_union_src:
        occ |= src
    info["detached_dropped"] = 0
    if a.ss_filter == "attached":
        kept, nd, nc = ic.attached(occ, src)
        if kept.any():
            occ, info["detached_dropped"], info["detached_components"] = kept, nd, nc
        else:
            notes.append("no occupied component touches the source: floater filter skipped")
    occ, info["below_table_dropped"] = clip_below(occ, ctx["zmin"])
    info["occ_raw"] = int(occ_raw.sum())
    info.update(occ_metrics(occ, src, ctx["rt_guess"], ctx["frame"], ctx["sim"], ctx["grids"], a.seam_vox,
                            ctx.get("enclosed_src")))
    if not occ.any():
        info["error"] = "empty occupancy after the filters"
        return {"occ": occ}, info
    # stage 2: structured latent on the new occupancy (rotated frame), noise indexed by voxel coordinate
    cidx = np.argwhere(ic.rot90_z_grid(occ, k))
    x0s, is_src = ic.slat_x0(cidx, E["coords"], E["feats_n"], a.new_init, seed + 2)
    e2 = ctx["coord_noise"][seed](cidx)
    st = t0 if a.slat_t0 == "same" else float(a.slat_t0)
    j1, t1e = ic.snap_up(st, slp["steps"], slp["rescale_t"])
    sm = a.slat_start == "strength_map"
    j0 = 0 if sm else j1
    info.update({"slat_start": a.slat_start, "slat_t0_eff": round(t1e, 6), "j0": j0, "n_steps_slat": slp["steps"] - j0,
                 "n_cfg_steps_slat": ic.n_cfg_steps(j0, slp),
                 "new_init": "unused (slat_start strength_map: new voxels start from pure noise)" if sm else a.new_init,
                 "slat_coords": int(len(cidx)), "slat_from_src": int(is_src.sum()), "slat_new": int((~is_src).sum())})
    with torch.no_grad():
        coords_t = torch.cat([torch.zeros(len(cidx), 1, dtype=torch.int32), torch.from_numpy(cidx).int()], 1).to(dev)
        if sm:  # every voxel from t = 1; source voxels reset to their own latent's marginal while t >= t1e
            x_init = e2
            anchor = ic.sparse_strength_anchor(torch.from_numpy(is_src.astype(np.float32)[:, None]).to(dev),
                                               torch.from_numpy(x0s).to(dev), torch.from_numpy(e2).to(dev), t1e)
        else:
            x_init, anchor = ic.noise_to(x0s, e2, t1e), None
        xs = B.SparseTensor(feats=torch.from_numpy(np.ascontiguousarray(x_init, np.float32)).to(dev), coords=coords_t)
        with mv(pipe, "slat_sampler", K, slp["steps"] - j0, a.mv_mode):
            s = ic.denoise_from(pipe.slat_sampler, pipe.models["slat_flow_model"], xs, j0, cond, slp, anchor)
        std = torch.tensor(pipe.slat_normalization["std"], device=dev)[None]
        mean = torch.tensor(pipe.slat_normalization["mean"], device=dev)[None]
        slat = s * std + mean
        coords_dec = slat.coords.detach().cpu().numpy().astype(np.int32)  # the decoder is voxel-major in this order
        gs = pipe.decode_slat(slat, ["gaussian"])["gaussian"][0]
        gN = so.trellis_gs_to_dict(gs)
    if k:
        gN = so.gs_apply_similarity(gN, ic.rot90_z_matrix(-k))
        coords_dec = np.c_[coords_dec[:, :1], ic.rot90_z_coords(coords_dec[:, 1:], -k)].astype(np.int32)
    info["gaussians"] = so.gs_len(gN)
    info.update(opacity_by_parent(gN, coords_dec, src, a.min_opacity))
    if notes:
        info["notes"] = notes
    return {"occ": occ, "occ_raw": occ_raw, "coords": coords_dec, "gN": gN}, info


def choose_yaw(pipe, B, src, fpath, enc_dir, key0, cond, K, a, ctx):
    """--yaw auto: for k = 0..3, encode the source turned by k quarter turns and run stage 1 only (plain SDEdit at
    --yaw_probe_t0, first seed). Keep the k with the highest tolerant source recall |src & dilate(occ_k, 1)| / |src|
    (the yaw where TRELLIS keeps our observed side instead of reshaping it), ties (3 decimals) broken by the fewest new
    voxels in free. -> (k, rows)."""
    rows = []
    for k in range(4):
        E = encode(pipe, B, src, fpath, k, enc_dir, {**key0, "yaw_k": k})
        occ, info = ss_occupancy(pipe, E, cond, K, a.yaw_probe_t0, a.seeds[0], a, ctx, k, "sdedit")
        occ, _ = clip_below(occ, ctx["zmin"])
        m = occ_metrics(occ, src, ctx["rt_guess"], ctx["frame"], ctx["sim"], ctx["grids"], a.seam_vox,
                        ctx.get("enclosed_src"))
        rows.append({"yaw_deg": 90 * k, "t0_eff": info["t0_eff"], "src_recall_tol": round(m["src_recall_tol"], 4),
                     "new_in_free": m["new_in_free"], "occ": m["occ"], "new": m["new"], "enclosed": m["enclosed"],
                     "ss_roundtrip_iou": E["stats"]["ss_roundtrip_iou"]})
        log("run yaw auto:", rows[-1])
    best = max(range(4), key=lambda k: (round(rows[k]["src_recall_tol"], 3), -rows[k]["new_in_free"]))
    return best, rows


SPLICE_OUTPUTS = ("gen_gs_all.npz", "object_inv.ply", "splice_info.json", "splice_preview.jpg", "merge_in")


RUN_PARAMS = ("t0", "seeds", "variant", "slat_start", "slat_t0", "mv_mode", "new_init", "ss_thresh", "ss_filter",
              "ss_union_src", "ss_noise", "ode_cfg", "strength_map", "yaw", "yaw_probe_t0", "cond_views", "seam_vox",
              "min_opacity", "no_table_clip", "trellis_dir")


def run_info_name(variant):
    return f"run_info_{variant}.json" if variant else "run_info.json"


def cmd_run(a, backend=None):
    t_start = time.time()
    out = os.path.abspath(a.out)
    render = os.path.join(out, "render")
    si_path = os.path.join(out, "src", "src_info.json")
    si = jload(si_path) if os.path.exists(si_path) else {"error": "src/src_info.json missing: run src first"}
    vply = os.path.join(render, "voxels.ply")
    if "error" in si or not os.path.exists(vply) or co.sha1(vply) != si.get("voxels_sha1"):
        log("run: render/voxels.ply is not the source of src/src_info.json (" + si.get("error", "sha1 differs") +
            "): rerun src")
        sys.exit(2)
    bad = src_problems(a, si)
    if bad:
        log("run: " + "; ".join(bad) + ": rerun src")
        sys.exit(2)
    n_png = len(rt_pngs(render))
    assert n_png == N_RT_VIEWS, f"{render}: {n_png} renders, expected {N_RT_VIEWS} (run src)"
    ci = jload(os.path.join(out, "cond", "cond.json"))
    assert "views" in ci, "cond/cond.json has no views: run cond"
    frame, grids, sim = co.load_inputs(a.prep, a.rt)
    src = read_grid(vply)
    rt64 = read_grid(os.path.join(a.rt, "render", "voxels.ply"))
    ctx = {"src": src, "rt_guess": rt64 & ~ic.dilate(src, 1), "frame": frame, "sim": sim, "grids": grids,
           "zmin": None if a.no_table_clip else si["params"]["table_clip_z_N"], "enclosed_src": ic.enclosed(src)}
    B = backend or real_backend()
    import torch
    stats = {}

    def step(name, t):
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
        stats[name] = {"wall_s": round(time.time() - t, 1),
                       "torch_peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None}
        log(name, stats[name])
        if cuda:
            torch.cuda.reset_peak_memory_stats()

    t = time.time()  # A. DINOv2 features of the 150 renders on OUR voxels
    fpath = os.path.join(render, "features.npz")
    frec = os.path.join(render, "features_voxels.sha1")  # sha1 of the voxels.ply the features were extracted on
    vsha = co.sha1(vply)
    if os.path.exists(fpath):
        if os.path.exists(frec):
            with open(frec) as f:
                stale = f.read().strip() != vsha
        else:  # features from before the record: src rewrites voxels.ply (new mtime) on every call
            stale = os.path.getmtime(fpath) < os.path.getmtime(vply)
        if stale:
            os.remove(fpath)
            log("run: render/features.npz was extracted on other voxels: removed")
    if not os.path.exists(fpath):
        B.extract_features(render)
        if not os.path.exists(fpath):
            raise RuntimeError("extract_features failed (upstream swallows the error: see the log above)")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with open(frec, "w") as f:
        f.write(vsha + "\n")
    step("features", t)
    t = time.time()  # B. pipeline
    pipe = B.load_pipeline(a.trellis_dir)
    step("load_pipeline", t)
    t = time.time()  # C. condition, then encode once (per yaw)
    from PIL import Image
    views = ci["views"][: a.cond_views] if a.cond_views > 0 else ci["views"]
    imgs = [Image.open(os.path.join(out, "cond", v["file"])).convert("RGB") for v in views]
    with torch.no_grad():
        cond = pipe.get_cond(imgs)
    cond["neg_cond"] = cond["neg_cond"][:1]
    K = len(imgs)
    key0 = {"voxels_sha1": vsha, "features_sha1": co.sha1(fpath)}
    yaw_auto = None
    if a.yaw == "auto":
        yaw_k, yaw_auto = choose_yaw(pipe, B, src, fpath, os.path.join(out, "enc"), key0, cond, K, a, ctx)
        log(f"run: yaw auto -> {90 * yaw_k} deg")
    else:
        yaw_k = (int(a.yaw) // 90) % 4
    ctx["yaw_k"] = yaw_k
    key = {**key0, "yaw_k": yaw_k}
    E = encode(pipe, B, src, fpath, yaw_k, os.path.join(out, "enc"), key)
    jsave(os.path.join(out, "enc", "enc_info.json"), {**E["stats"], "key": key, "n_views": K,
                                                       "views": [v["name"] for v in views]})
    step("encode" if yaw_auto is None else "yaw_auto_and_encode", t)
    if a.ss_noise == "ode":  # one reverse pass gives every t0
        t = time.time()
        ssp = pipe.sparse_structure_sampler_params
        with torch.no_grad(), mv(pipe, "sparse_structure_sampler", K, ssp["steps"], a.mv_mode):
            ctx["ode_traj"] = ic.invert_ss(pipe.sparse_structure_sampler, pipe.models["sparse_structure_flow_model"],
                                           E["x0_ss"], cond, ssp, cfg=a.ode_cfg)
        step("ode_inversion", t)
    ctx["coord_noise"] = {s: ic.CoordNoise(s + 1, E["feats_n"].shape[1]) for s in a.seeds}
    params = {k: getattr(a, k) for k in RUN_PARAMS}
    params.update(yaw_deg_used=90 * yaw_k, cond_views_used=[v["name"] for v in views])
    rows = []
    for seed in a.seeds:
        for t0 in a.t0:
            tg = ic.tag(t0, seed, a.variant)
            d = os.path.join(out, tg)
            os.makedirs(d, exist_ok=True)
            # never mix runs: the splice / merge / render outputs of an earlier run of this tag go too
            old = [os.path.join(d, f) for f in SPLICE_OUTPUTS + ("gen_gs_N.ply", "slat_coords.npy", "occ_N.ply",
                                                                 "occ_raw_N.ply", "sample_info.json")]
            old += glob.glob(os.path.join(d, "model_*")) + glob.glob(os.path.join(d, "renders_*"))
            for p in old:
                if os.path.isdir(p) and not os.path.islink(p):
                    shutil.rmtree(p)
                elif os.path.lexists(p):
                    os.remove(p)
            t = time.time()
            res, info = sample_one(pipe, B, E, cond, K, t0, seed, a, ctx)
            info.update(tag=tg, variant=a.variant, yaw_deg=90 * yaw_k, voxels_sha1=vsha, run_params=params)
            so.write_mesh_ply(os.path.join(d, "occ_N.ply"), co.grid_centres(res["occ"]))
            if "gN" in res:
                so.write_mesh_ply(os.path.join(d, "occ_raw_N.ply"), co.grid_centres(res["occ_raw"]))
                np.save(os.path.join(d, "slat_coords.npy"), res["coords"])
                so.write_gs_ply(os.path.join(d, "gen_gs_N.ply"), res["gN"])
            info["seconds"] = round(time.time() - t, 1)
            if torch.cuda.is_available():
                info["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.empty_cache()
            jsave(os.path.join(d, "sample_info.json"), info)
            log(f"run {tg}:", {k: v for k, v in info.items() if k not in ("yaw_tol", "run_params")})
            rows.append(info)
    jsave(os.path.join(out, run_info_name(a.variant)), {
        "params": params, "steps": stats, "enc": E["stats"], "yaw_auto": yaw_auto, "voxels_sha1": vsha,
        "ss_sampler": dict(pipe.sparse_structure_sampler_params), "slat_sampler": dict(pipe.slat_sampler_params),
        "tags": [r["tag"] for r in rows], "seconds": round(time.time() - t_start, 1)})


# ---------------------------------------------------------------------------------------------- splice
def tags_on_disk(out):
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(out, "t[0-9][0-9][0-9]*",
                                                                                         "gen_gs_N.ply")))


def splice_tags(out, req, voxels_sha1):
    """tags to splice -> (tags, skipped [{tag, why}]). Default (req None): every t*/gen_gs_N.ply on disk whose
    sample_info.json records the current source (voxels_sha1); stale tags of an older source and tags without a
    sample_info.json are skipped. Explicit --tags: a tag whose sample_info.json records another source -> exit 2; a tag
    without gen_gs_N.ply (e.g. an empty-occupancy sample) is skipped; no sample_info.json = a stand-in, unchecked."""
    tags, skipped = [], []
    for tg in (req or tags_on_disk(out)):
        d = os.path.join(out, tg)
        sp = os.path.join(d, "sample_info.json")
        sinfo = jload(sp) if os.path.exists(sp) else None
        if not os.path.exists(os.path.join(d, "gen_gs_N.ply")):
            why = (sinfo or {}).get("error", "no gen_gs_N.ply")
            skipped.append({"tag": tg, "why": why})
            continue
        rec = (sinfo or {}).get("voxels_sha1")
        if req is None and rec != voxels_sha1:
            skipped.append({"tag": tg, "why": "made from another source" if sinfo else "no sample_info.json"})
            continue
        if req is not None and rec is not None and rec != voxels_sha1:
            log(f"splice: {tg} was sampled from another source (voxels_sha1 {rec[:10]}, src now {voxels_sha1[:10]}): "
                "rerun run for it")
            sys.exit(2)
        tags.append(tg)
    for s in skipped:
        log(f"splice: skip {s['tag']}: {s['why']}")
    return tags, skipped


def splice_one(a, d, ctx, ours, seen):
    frame, grids, sim, src = ctx["frame"], ctx["grids"], ctx["sim"], ctx["src"]
    gN = so.read_gs_ply(os.path.join(d, "gen_gs_N.ply"))
    gC = sim.gs_to_C(gN)
    from_src, note, n_band = None, "parent filter off (--parent_filter none)", 0
    if a.parent_filter in ("src", "src_band"):
        par, note = co.parent_voxels(gN, np.load(os.path.join(d, "slat_coords.npy")))
        if par is not None:
            from_src = src[par[:, 0], par[:, 1], par[:, 2]]
            if a.parent_filter == "src_band":  # the film TRELLIS redraws one voxel in front of our seen surface
                band = (ic.dilate(src, 1)[par[:, 0], par[:, 1], par[:, 2]] & ~from_src &
                        gwf.lookup(grids["free"], frame.to_obj(gC["xyz"])))
                n_band = int(band.sum())
                from_src = from_src | band
        else:
            note = "parent filter off: " + note
    take, never, region = co.splice_select(gC, frame, grids, a.seam_vox, a.min_opacity, gN, ctx["zmin"], from_src)
    p = frame.to_obj(gC["xyz"])
    opa = 1 / (1 + np.exp(-gC["opacity"][:, 0].astype(np.float64)))
    take_nk = (opa >= a.min_opacity) & gwf.lookup(~gwf.dilate(grids["known"], a.seam_vox) & ~grids["other"], p) & ~never
    np.savez_compressed(os.path.join(d, "gen_gs_all.npz"), **co.gen_dict(gC))
    os.makedirs(os.path.join(d, "merge_in"), exist_ok=True)  # completion_gs.py applies its --select rule again
    np.savez_compressed(os.path.join(d, "merge_in", "gen_gs.npz"), **co.gen_dict(so.gs_subset(gC, ~never)))
    keep = ~seen["closure"]
    part = lambda m: dict(so.gs_subset(gC, m), f_rest=np.zeros((int(m.sum()), 0), np.float32))  # noqa: E731
    obj = so.gs_concat([so.gs_subset(ours, keep), part(take)])
    so.write_gs_ply(os.path.join(d, "object_inv.ply"), obj)
    info = {"tag": os.path.basename(d), "label": a.label, "label_ply": os.path.abspath(a.gs_label),
            "params": {"seam_vox": a.seam_vox, "min_opacity": a.min_opacity, "table_clip_z_N": ctx["zmin"],
                       "parent_filter": a.parent_filter},
            "parent_filter": note, "from_src_dropped": int(from_src.sum()) if from_src is not None else 0,
            "src_band_dropped": n_band,
            "merge_in_rows": int((~never).sum()), "ours_rows": so.gs_len(ours), "ours_kept": int(keep.sum()),
            "closure_dropped": int(seen["closure"].sum()), "trellis_decoded": so.gs_len(gC),
            "take_unknown": int(take.sum()), "take_notknown": int(take_nk.sum()), "trellis_by_region": region,
            "object_rows": so.gs_len(obj)}
    jsave(os.path.join(d, "splice_info.json"), info)
    rgb = lambda g: np.clip(0.5 + so.C0 * g["f_dc"][:, :3], 0, 1)  # noqa: E731
    op = lambda g: 1 / (1 + np.exp(-g["opacity"][:, 0]))  # noqa: E731
    mine = so.gs_subset(ours, keep & (op(ours) >= 0.1))
    lay = (sim.to_N(mine["xyz"]), rgb(mine))
    vis = lambda m: so.gs_subset(gC, m & (op(gC) >= 0.1))  # noqa: E731
    gu, gk = vis(take), vis(take_nk)
    rows = [[co.paint([lay], v, psize=2) for v in co.VIEWS],
            [co.paint([(sim.to_N(gu["xyz"]), rgb(gu))], v, psize=2) for v in co.VIEWS],
            [co.paint([(sim.to_N(gk["xyz"]), rgb(gk))], v, psize=2) for v in co.VIEWS],
            [co.paint([lay, (sim.to_N(gu["xyz"]), co.RED)], v, psize=2) for v in co.VIEWS]]
    labels = [["ours kept", f"{info['ours_kept']} label-{a.label} Gaussians (observed + grey), closure dropped"],
              ["added, rule unknown", f"{info['take_unknown']} of {info['trellis_decoded']} TRELLIS Gaussians in "
               "never-observed voxels (--select unknown)"],
              ["added, rule notknown", f"{info['take_notknown']}: not next to known, not in other (--select notknown)"],
              ["spliced (unknown rule)", "ours in colour, added in red"]]
    co.figure(rows, labels, [v[0] for v in co.VIEWS], os.path.join(d, "splice_preview.jpg"),
              title=f"2b-invert {info['tag']}: splice in the N frame (opacity >= 0.1 shown)")
    return info, gN


def cmd_splice(a):
    t0 = time.time()
    out = os.path.abspath(a.out)
    co.default_paths(a)
    si = jload(os.path.join(out, "src", "src_info.json"))
    bad = [si["error"]] if "error" in si else src_problems(a, si)
    if bad:
        log("splice: " + "; ".join(bad) + ": rerun src")
        sys.exit(2)
    frame, grids, sim = co.load_inputs(a.prep, a.rt)
    src = read_grid(os.path.join(out, "src", "voxels_src_N.ply"))
    ctx = {"frame": frame, "grids": grids, "sim": sim, "src": src, "zmin": si["params"]["table_clip_z_N"]}
    ours = so.read_gs_ply(a.gs_label)
    seen = co.load_seen_k(a.prep, a.label, so.gs_len(ours))
    tags, skipped = splice_tags(out, a.tags, si.get("voxels_sha1"))
    if not tags:
        log("splice: no <tag>/gen_gs_N.ply of the current source: run run first")
        jsave(os.path.join(out, "sweep.json"), {"rows": [], "skipped": skipped, "seconds": round(time.time() - t0, 1)})
        sys.exit(3)
    rows, prev = [], []
    for tg in tags:
        d = os.path.join(out, tg)
        info, gN = splice_one(a, d, ctx, ours, seen)
        sp = os.path.join(d, "sample_info.json")
        rows.append({**(jload(sp) if os.path.exists(sp) else {"tag": tg}),
                     **{k: info[k] for k in ("take_unknown", "take_notknown", "merge_in_rows", "from_src_dropped",
                                             "src_band_dropped")}})
        prev.append((tg, read_grid(os.path.join(d, "occ_N.ply")), gN, rows[-1]))
        log(f"splice {tg}:", {k: info[k] for k in ("trellis_decoded", "take_unknown", "take_notknown", "merge_in_rows",
                                                   "parent_filter")})
    jsave(os.path.join(out, "sweep.json"), {"rows": rows, "skipped": skipped, "seconds": round(time.time() - t0, 1)})
    gc = co.grid_centres
    op = lambda g: 1 / (1 + np.exp(-g["opacity"][:, 0]))  # noqa: E731
    grid_rows = [[co.paint([(gc(src), co.GREY)], v) for v in co.VIEWS]]
    labels = [["source (ours)", f"{int(src.sum())} observed voxels, what TRELLIS starts from; enclosed "
               f"{ic.enclosed(src)} voxels (0 = open)"]]
    for tg, occ, _, r in prev:
        grid_rows.append([co.paint([(gc(occ & src), co.GREY), (gc(occ & ~src), co.RED)], v) for v in co.VIEWS])
        labels.append([f"{tg} occupancy", f"t0 {r.get('t0_eff', '?')} ({r.get('ss_start', '?')}): grey in source, red "
                       f"{r.get('new', '?')} new; enclosed {r.get('enclosed', '?')} voxels; GW-guess recall (1-voxel "
                       f"tolerance) {r.get('rt_guess_recall_tol', float('nan')):.2f}"])
    for tg, _, gN, r in prev:
        g = so.gs_subset(gN, op(gN) >= 0.1)
        grid_rows.append([co.paint([(g["xyz"], np.clip(0.5 + so.C0 * g["f_dc"][:, :3], 0, 1))], v, psize=2)
                          for v in co.VIEWS])
        labels.append([f"{tg} TRELLIS Gaussians", f"all decoded (opacity >= 0.1); merge adds {r['take_unknown']} "
                       f"(unknown) / {r['take_notknown']} (notknown)"])
    co.figure(grid_rows, labels, [v[0] for v in co.VIEWS], os.path.join(out, "sweep_preview.jpg"),
              title="2b-invert t0 sweep: TRELLIS occupancy and Gaussians per strength (N frame, z up)")
    log("splice: sweep ->", os.path.join(out, "sweep.json"))


# ------------------------------------------------------------------------------------------------- CLI
def t0_arg(s):
    v = float(s)
    if not (0.0 < v <= 1.0):
        raise argparse.ArgumentTypeError(f"t0 {s}: must be in (0, 1]")
    return v


def slat_t0_arg(s):
    if s != "same":
        t0_arg(s)
    return s


def variant_arg(s):
    """tag suffix: letters / digits only, not s<digits> (that is the seed part of a tag)."""
    import re
    if s and (not re.fullmatch(r"[A-Za-z0-9]+", s) or re.fullmatch(r"s[0-9]+", s)):
        raise argparse.ArgumentTypeError(f"variant {s!r}: letters and digits only, not s<number>")
    return s


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["src", "cond", "run", "splice"])
    p.add_argument("--out", required=True, help="output/complete_invert/<name>/k<k>")
    p.add_argument("--prep", default=None, help="completion_prepare.py dir (default <out>/prep, linked by src)")
    p.add_argument("--rt", default=None, help="VoxHammer completion rt dir (default output/complete_voxhammer/<name>/"
                                              "k<k>/rt, from --out's last two parts)")
    p.add_argument("--label", type=int, default=None, help="default: prep object.json")
    p.add_argument("--gs_label", default=None, help="splice: label-k PLY (default <model>/../export_beags/label_<k>.ply)")
    # src
    p.add_argument("--src", choices=["grid", "known_mesh"], default="grid",
                   help="src: known grid pulled / pushed onto 64^3 | marching-cubes mesh of known voxelised like upstream")
    p.add_argument("--src_rule", choices=["interior", "overlap", "push"], default="interior",
                   help="src --src grid: a TRELLIS voxel is on when any of its 27 sub-samples strictly inside it "
                        "(centre +- a quarter voxel) is known, or the known centres pushed (interior) | the same with "
                        "the sub-samples on the voxel's faces, shared with the neighbours: about one voxel thicker "
                        "(overlap) | only the pushed known centres (thinner shell, can leave holes where a TRELLIS "
                        "voxel is smaller than ours)")
    p.add_argument("--mesh_close", type=int, default=1, help="src --src known_mesh: known_mesh.py --close")
    p.add_argument("--src_close", type=int, default=0, help="src: binary closing of the source voxels (TRELLIS voxels)")
    p.add_argument("--no_table_clip", action="store_true",
                   help="src: keep source voxels more than one TRELLIS voxel below the table; run: no occupancy clip")
    p.add_argument("--skip_provenance", action="store_true", help="src: do not refuse an rt of another model")
    # cond
    p.add_argument("--cond", default="gw", choices=list(gwc.CONDS), help="cond: input type (completion/cond_views.py)")
    p.add_argument("--cond_src", choices=["prep", "rt_near"], default="prep",
                   help="cond: prep views | for each prep view the nearest rt render (TRELLIS' render domain)")
    p.add_argument("--max_views", type=int, default=8)
    p.add_argument("--min_alpha_px", type=int, default=500)
    # run
    p.add_argument("--t0", type=t0_arg, nargs="+", default=[0.5, 0.7, 0.9, 1.0], help="run: strengths (sweep)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--variant", type=variant_arg, default="",
                   help="run: name appended to the tags (t070_<variant>), so runs with other options sit side by side")
    p.add_argument("--slat_start", choices=["strength_map", "sdedit"], default="strength_map",
                   help="run: structured latent: every voxel from t = 1, source voxels reset to their own latent at "
                        "--slat_t0 while t >= it (new voxels: full strength, observed ones as context) | SDEdit of "
                        "all voxels from --slat_t0, new voxels from --new_init")
    p.add_argument("--slat_t0", type=slat_t0_arg, default="same",
                   help="run: structured-latent strength of the source voxels: same (= t0) | <f>")
    p.add_argument("--mv_mode", choices=["multidiffusion", "stochastic"], default="multidiffusion")
    p.add_argument("--new_init", choices=["zero", "randn", "nn"], default="zero",
                   help="run --slat_start sdedit: clean latent of voxels that are not source voxels")
    p.add_argument("--ss_thresh", type=float, default=0.0, help="run: occupancy = SS decoder logit > this")
    p.add_argument("--ss_filter", choices=["attached", "none"], default="attached",
                   help="run: keep only occupied components touching the source")
    p.add_argument("--ss_union_src", action="store_true", help="run: add the source voxels to the occupancy")
    p.add_argument("--ss_noise", choices=["sdedit", "ode"], default="sdedit",
                   help="run: SS start = fresh noise mixed in (SDEdit) | reverse-ODE trajectory of the source (ablation)")
    p.add_argument("--ode_cfg", type=float, default=0.0, help="run --ss_noise ode: CFG of the reverse pass")
    p.add_argument("--strength_map", action="store_true",
                   help="run: SS cells without a source voxel start from full noise (t = 1), the others at t0")
    p.add_argument("--yaw", choices=["0", "90", "180", "270", "auto"], default="0",
                   help="run: rotate the source (voxels + features) about z before TRELLIS, results rotated back; auto "
                        "= stage 1 alone at --yaw_probe_t0 for each yaw, keep the one that keeps most of the source "
                        "(tolerant recall; scores in run_info.json yaw_auto)")
    p.add_argument("--yaw_probe_t0", type=t0_arg, default=0.9, help="run --yaw auto: probe strength")
    p.add_argument("--cond_views", type=int, default=0,
                   help="run: use only the first N condition views of cond/cond.json (0 = all)")
    p.add_argument("--trellis_dir", default=os.path.join(WEIGHTS, "TRELLIS-image-large"))
    # splice (and run metrics)
    p.add_argument("--seam_vox", type=int, default=1, help="our voxels this close to known are not never-observed")
    p.add_argument("--min_opacity", type=float, default=0.05)
    p.add_argument("--parent_filter", choices=["src", "src_band", "none"], default="src",
                   help="splice: drop Gaussians decoded from a source voxel (TRELLIS' copy of our surface) | also those "
                        "from a voxel next to the source whose centre is in free (a redrawn film just in front of the "
                        "seen surface, which --select notknown would keep) | none")
    p.add_argument("--tags", nargs="+", default=None,
                   help="splice: tag dirs (default: every t*/gen_gs_N.ply sampled from the current source)")
    return p


def main(argv=None, backend=None):
    a = build_parser().parse_args(argv)
    a.out = os.path.abspath(a.out)
    a.prep = os.path.abspath(a.prep or os.path.join(a.out, "prep"))
    if a.rt is None:
        k, name = os.path.basename(a.out), os.path.basename(os.path.dirname(a.out))
        a.rt = os.path.join(BG, "output", "complete_voxhammer", name, k, "rt")
    a.rt = os.path.abspath(a.rt)
    a.trellis_dir = os.path.abspath(a.trellis_dir)
    if a.cmd == "run" and a.strength_map and a.ss_noise == "ode":
        log("run: --strength_map and --ss_noise ode are two different stage-1 starts: pick one")
        sys.exit(2)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "run":
        cmd_run(a, backend)
    else:
        {"src": cmd_src, "cond": cmd_cond, "splice": cmd_splice}[a.cmd](a)


if __name__ == "__main__":
    main()
