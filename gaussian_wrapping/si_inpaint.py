"""Scene inpainting after object removal (SI; docs/handoff/HANDOFF_SCENE_INPAINT.md; GLOSSARY section 10).

Generalises the kitchen-only G5 chain (vse_g5_probe.py, NOT edited: imported and patched at run time) to any
removal scene, and adds the pieces the G5 smoke named as missing. Subcommands:

  clean   (GPU)  U-vote residue pre-clean (beags/unseen_vote.py, AuraFusion360's rule in 3D): non-object Gaussians
                 inside the object's padded 3D box whose projection falls inside the (15 px dilated) photo object
                 mask in > --vote_thr of the in-frame object-visible views were never seen outside the object ->
                 relabelled as the object, so every later stage removes them and treats their pixels as hole.
                 Writes a DERIVED model dir <out>/model (cfg_args, PLY symlink, new labels.pt) +
                 <out>/renders_labels_<it> symlink, the training-resolution masks <out>/masks/<name>.npy
                 ((2, H, W) bool, channel 1 = object), the AuraFusion 2D unseen masks of the ORIGINAL removal state
                 at every training view (<out>/unseen2d/<name>.png), grid_clean.jpg, clean.json.
  g5      (GPU/CPU)  runs one vse_g5_probe.py subcommand with run-time patches from the environment:
                 SI_QWEN_PROMPT (replaces the kitchen PROMPT_A2), SI_RESIDUE (lower | none: the 2D "lower half"
                 residue heuristic of the kitchen probe; none once the 3D clean did the job).
  moge    (CPU, GW env, after `vse_moge.py` ran on the key composite)  arm B of the MoGe test: MoGe(key
                 composite) affine-aligned (vse_moge.fit_affine) on the ring of real pixels around the hole to the
                 removal depth, seeds on that depth in G -> smoke/seeds_moge.pt; depth-error report vs the support
                 plane (moge.json, grid_moge.jpg).
  fit     (GPU)  joint multi-key fit: probe dirs --probes p1,p2,... (each = a vse_g5_probe dir with its key
                 composite + gated VACE arc); p1's composite in the key slot, the others in a 'keys_hold' group
                 (--khold_share, HANDOFF_INPAINT 9 rule), all gated arc frames in 'current', hole-masked
                 removal-state replay, k_obs_hold over every probe's observing photos; seeds = union of the probes'
                 seeds (--seeds plane | moge). FV edit-form bundle as the G5 smoke.
  eval    (GPU)  >= 8 views over 0-180 deg about the object (2 far): photo | removal (original labels) | removal
                 (cleaned) | fitted | hole; PSNR outside the hole; renders saved per view; eval.json.
"""
import json
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vse_g5_probe as g5   # noqa: E402
import vse_s1 as s1         # noqa: E402
import vse_s2 as s2         # noqa: E402
from beags import vse_masks as vm      # noqa: E402
from beags import unseen_vote as uv    # noqa: E402


def _need_gpu(what):
    if not torch.cuda.is_available():
        raise SystemExit(f"[si] {what} needs a GPU: submit through slurm/si_chain.sh")


def _plain(name):
    return name.replace("train/", "").replace("/", "_")


# ====================================================================== clean (GPU)
def cmd_clean(rest):
    _need_gpu("clean")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import load_model, parse_args, labels_path
    from beags import vse_geom as vg

    def add_args(p):
        p.add_argument("--out", required=True)
        p.add_argument("--masks", required=True, help="scene sam2 masks dir (<name>.npy, (C, H, W))")
        p.add_argument("--mask_ch", type=int, default=-1, help="object channel (default = --obj_label)")
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--vote_thr", type=float, default=0.6, help="AuraFusion aggregate threshold")
        p.add_argument("--dil_k", default="auto", help="AuraFusion max-pool kernel (15); auto = 41 when the median "
                       "object mask share < 3 %% (small objects: sam2 masks miss rims/plates), else 15")
        p.add_argument("--min_views", type=int, default=3)
        p.add_argument("--box_pad", type=float, default=0.15, help="object box pad x box diagonal; < 0 = no box")
        p.add_argument("--n_vote", type=int, default=80, help="voting cameras (spread over the list)")
        p.add_argument("--n_show", type=int, default=6)
        p.add_argument("--no_clean", action="store_true", help="derived model = original labels (control)")

    dataset, pipe, opt, a = parse_args("SI clean (U-vote residue pre-clean)", add_args)
    out = os.path.realpath(a.out)
    os.makedirs(out, exist_ok=True)
    model_dir = os.path.realpath(dataset.model_path)
    scene, g = load_model(dataset, a.iteration, with_labels=True)
    it = int(scene.loaded_iter)
    labels = g.labels.reshape(-1)
    obj = labels == a.obj_label
    if not bool(obj.any()):
        raise SystemExit(f"[si] label {a.obj_label} has no rows")
    ch = a.obj_label if a.mask_ch < 0 else a.mask_ch
    train = list(scene.getTrainCameras())

    # ---- training-resolution masks (channel ch -> (2, H, W) [bg, obj]) for every stage downstream
    mdir = os.path.join(out, "masks")
    os.makedirs(mdir, exist_ok=True)
    masks = {}
    for c in train:
        nm = _plain(c.image_name)
        src = os.path.join(a.masks, f"{nm}.npy")
        if not os.path.exists(src):
            raise SystemExit(f"[si] mask {src} missing")
        raw = np.load(src)
        if raw.shape[0] <= ch:
            raise SystemExit(f"[si] {src}: {raw.shape[0]} channels, object channel {ch} missing")
        m = uv.resize_mask(torch.from_numpy(raw[ch] > 0), int(c.image_height), int(c.image_width))
        masks[c.image_name] = m
        np.save(os.path.join(mdir, f"{nm}.npy"), np.stack([~m.numpy(), m.numpy()]))
    print(f"[si] masks: {len(masks)} resized to the training resolution -> {mdir}")

    # ---- label check (largest-mask view): the rendered object vs the photo mask
    big = max(train, key=lambda c: float(masks[c.image_name].float().mean()))
    with torch.no_grad():
        sil = (vg.render_geom(big, g, pipe, mask=obj)["A"] >= 0.5).cpu()
    iou0 = uv.iou(sil, masks[big.image_name])
    print(f"[si] label {a.obj_label} vs photo mask channel {ch} at {big.image_name}: IoU {iou0:.3f}")
    if iou0 < 0.2:
        raise SystemExit(f"[si] IoU {iou0:.3f} < 0.2: label/channel mismatch - refusing")

    shares_ = [float(m.float().mean()) for m in masks.values() if bool(m.any())]
    med_share = float(np.median(shares_)) if shares_ else 0.0
    a.dil_k = (41 if med_share < 0.03 else 15) if str(a.dil_k) == "auto" else int(a.dil_k)
    print(f"[si] vote dilation {a.dil_k} px (median object mask share {med_share:.4f})")
    # ---- U-vote over the non-object rows inside the padded object box
    xyz = g._xyz.detach()
    oxyz = xyz[obj]
    lo, hi = torch.quantile(oxyz, 0.01, dim=0), torch.quantile(oxyz, 0.99, dim=0)
    pad = a.box_pad * float((hi - lo).norm())
    inbox = ((xyz >= lo - pad) & (xyz <= hi + pad)).all(1) & ~obj
    if a.box_pad < 0:                       # no box: every non-object row votes (forward-facing captures, where
        inbox = ~obj                        # the never-seen background behind the object is fog)
    idx = np.unique(np.linspace(0, len(train) - 1, min(a.n_vote, len(train))).round().astype(int))
    vcams = [train[int(i)] for i in idx]
    views = [vg.View.from_camera(c, "cuda") for c in vcams]
    vmasks = [masks[c.image_name].cuda() for c in vcams]
    frac, n_in = uv.point_vote(xyz[inbox], views, vmasks, a.dil_k)
    res_sub = (frac > a.vote_thr) & (n_in >= a.min_views)
    residue = torch.zeros_like(obj)
    residue[torch.nonzero(inbox, as_tuple=True)[0][res_sub]] = True
    if a.no_clean:
        residue[:] = False
    op = g.get_opacity.detach()[:, 0]
    print(f"[si] U-vote: {int(inbox.sum())} non-object rows in the padded box, {int(residue.sum())} residue rows "
          f"(vote > {a.vote_thr}, >= {a.min_views} views; mean opacity "
          f"{float(op[residue].mean()) if residue.any() else 0:.3f}); object rows {int(obj.sum())}")

    # ---- derived model dir
    dm = os.path.join(out, "model")
    pcd = os.path.join(dm, "point_cloud", f"iteration_{it}")
    os.makedirs(pcd, exist_ok=True)
    cfg = open(os.path.join(model_dir, "cfg_args")).read()
    import re
    cfg = re.sub(r"model_path='[^']*'", f"model_path='{dm}'", cfg)
    open(os.path.join(dm, "cfg_args"), "w").write(cfg)
    ply = os.path.join(pcd, "point_cloud.ply")
    if os.path.lexists(ply):
        os.remove(ply)
    os.symlink(os.path.join(model_dir, "point_cloud", f"iteration_{it}", "point_cloud.ply"), ply)
    lab0 = torch.load(labels_path(model_dir, it), map_location="cpu")
    lab1 = lab0.clone()
    lab1.view(-1)[residue.cpu()] = a.obj_label
    torch.save(lab1, os.path.join(pcd, "labels.pt"))
    rl = os.path.join(out, f"renders_labels_{it}")
    if not os.path.lexists(rl):
        os.symlink(os.path.join(os.path.dirname(model_dir), f"renders_labels_{it}"), rl)

    # ---- AuraFusion 2D unseen masks of the ORIGINAL removal state at every training view (literal rule)
    keep0 = ~obj
    udir = os.path.join(out, "unseen2d")
    os.makedirs(udir, exist_ok=True)
    allv = [vg.View.from_camera(c, "cuda") for c in train]
    allm = [masks[c.image_name].cuda() for c in train]
    vstride = max(1, len(train) // 40)
    shares = {}
    for i, c in enumerate(train):
        m = allm[i]
        if not bool(m.any()):
            continue
        with torch.no_grad():
            D = vg.render_geom(c, g, pipe, mask=keep0)["D"]
            so = (vg.render_geom(c, g, pipe, mask=obj)["A"] >= 0.5)
        sel = list(range(0, len(train), vstride))
        un, _ = uv.pixel_unseen(allv[i], D, so, [allv[j] for j in sel], [allm[j] for j in sel],
                                thr=a.vote_thr, dil_k=a.dil_k, exclude=sel.index(i) if i in sel else None)
        s2.save_mask(os.path.join(udir, f"{_plain(c.image_name)}.png"), un.cpu())
        shares[c.image_name] = round(float(un.sum()) / max(float(so.sum()), 1.0), 3)

    # ---- grid: >= 5 views, photo | removal (orig) | removal (cleaned) | residue rows alone | 2D unseen | sil
    vis = sorted([c for c in train if float(masks[c.image_name].float().mean()) > 0.002],
                 key=lambda c: train.index(c))
    pick = [vis[int(i)] for i in np.unique(np.linspace(0, len(vis) - 1, a.n_show).round().astype(int))]
    rows = {"photo": [], "removal (original labels)": [], "removal after U-vote clean": [],
            "residue rows removed (alone)": [], "AuraFusion 2D unseen (white)": []}
    for c in pick:
        with torch.no_grad():
            rows["photo"].append(g5.img_tile(c.original_image[:3]))
            rows["removal (original labels)"].append(g5.img_tile(vg.render_geom(c, g, pipe, mask=keep0)["rgb"]))
            rows["removal after U-vote clean"].append(
                g5.img_tile(vg.render_geom(c, g, pipe, mask=~(obj | residue))["rgb"]))
            rr = vg.render_geom(c, g, pipe, mask=residue)["rgb"] if residue.any() else torch.zeros(3, 8, 8)
            rows["residue rows removed (alone)"].append(g5.img_tile(rr))
        up = os.path.join(udir, f"{_plain(c.image_name)}.png")
        rows["AuraFusion 2D unseen (white)"].append(
            g5.mask_tile(s2.load_mask(up)) if os.path.exists(up) else g5.mask_tile(torch.zeros(8, 8, dtype=torch.bool)))
    s1.save_grid(os.path.join(out, "grid_clean.jpg"), list(rows.items()), [c.image_name for c in pick], 320,
                 header=f"SI clean (U-vote, AuraFusion rule in 3D): {int(residue.sum())} residue rows relabelled as "
                        f"the object (vote > {a.vote_thr}); rows = what each render shows; GLOSSARY section 10")
    s2.dump(os.path.join(out, "clean.json"), {
        "orig_model": model_dir, "model": dm, "iteration": it, "obj_label": a.obj_label, "mask_ch": ch,
        "masks_src": os.path.realpath(a.masks), "masks": mdir, "label_iou": iou0,
        "rows": {"total": int(labels.numel()), "object": int(obj.sum()), "in_box": int(inbox.sum()),
                 "residue": int(residue.sum())},
        "flags": {"vote_thr": a.vote_thr, "dil_k": a.dil_k, "median_mask_share": med_share, "min_views": a.min_views, "box_pad": a.box_pad,
                  "n_vote": len(vcams), "no_clean": bool(a.no_clean)},
        "unseen2d_share_of_silhouette": shares})
    print(f"[si] clean done -> {out} (model {dm})")


# ====================================================================== g5 runner (patched)
def cmd_g5(rest):
    p = os.environ.get("SI_QWEN_PROMPT", "")
    if p:
        g5.PROMPT_A2 = p
    if os.environ.get("SI_RESIDUE", "lower") == "none":
        g5.residue_lower = lambda sil, dilate_px=12: torch.zeros_like(sil.bool())
    return g5.main(rest)


# ====================================================================== moge arm B (CPU)
def poisson_log_depth(D, M, G):
    """Arm B2 (pure, CPU): depth inside G from MoGe's SHAPE. Solve the discrete Poisson equation in log-depth,
    lap(f) = lap(log M) on the unknowns p in G, with f = log D fixed on 4-neighbours outside G that have D > 0
    (Dirichlet; neighbours outside G with D <= 0 or M <= 0 are dropped = Neumann). Unknown pixels with M <= 0 take
    no guidance from that edge. -> (H, W) depth, D outside G, 0 where G had no pinned support at all."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    H, W = D.shape
    G = G.bool() & (M > 0)
    idx = -torch.ones(H, W, dtype=torch.long)
    ys, xs = torch.nonzero(G, as_tuple=True)
    n = ys.numel()
    out = D.clone()
    if n == 0:
        return out
    idx[ys, xs] = torch.arange(n)
    lD = torch.log(D.clamp_min(1e-6))
    lM = torch.log(M.clamp_min(1e-6))
    rows, cols, vals = [], [], []
    b = torch.zeros(n, dtype=torch.float64)
    diag = torch.zeros(n, dtype=torch.float64)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        qy, qx = ys + dy, xs + dx
        ok = (qy >= 0) & (qy < H) & (qx >= 0) & (qx < W)
        p = torch.nonzero(ok, as_tuple=True)[0]
        qy, qx = qy[ok], qx[ok]
        inq = G[qy, qx]
        pin = ~inq & (D[qy, qx] > 0)
        use = inq | pin
        p, qy, qx, inq, pin = p[use], qy[use], qx[use], inq[use], pin[use]
        guide = (lM[ys[p], xs[p]] - lM[qy, qx]).double()
        guide = torch.where(M[qy, qx] > 0, guide, torch.zeros_like(guide))
        diag.index_add_(0, p, torch.ones_like(guide))
        b.index_add_(0, p, guide)
        b.index_add_(0, p[pin], lD[qy[pin], qx[pin]].double())
        rows.append(p[inq])
        cols.append(idx[qy[inq], qx[inq]])
        vals.append(-torch.ones(int(inq.sum()), dtype=torch.float64))
    r = torch.cat(rows + [torch.arange(n)]).numpy()
    c = torch.cat(cols + [torch.arange(n)]).numpy()
    v = torch.cat(vals + [diag]).numpy()
    A = sp.csr_matrix((v, (r, c)), shape=(n, n))
    f, info = spl.cg(A, b.numpy(), x0=np.full(n, float(lD[D > 0].median())), maxiter=4000, rtol=1e-8) \
        if "rtol" in spl.cg.__code__.co_varnames else spl.cg(A, b.numpy(), maxiter=4000, tol=1e-8)
    out[ys, xs] = torch.exp(torch.from_numpy(f).float())
    return out


def cmd_moge(rest):
    import argparse
    import vse_moge as vmo
    from beags import vse_geom as vg
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="probe dir")
    ap.add_argument("--ring_lo", type=int, default=8)
    ap.add_argument("--ring_hi", type=int, default=40)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--mode", default="request", help="request | seeds")
    a = ap.parse_args(rest)
    out = os.path.realpath(a.out)
    sd = os.path.join(out, "smoke")
    comp_p = os.path.join(out, "compose", "comp_qg5a2.png")
    mdir = os.path.join(sd, "moge")
    if a.mode == "request":
        path = json.load(open(os.path.join(sd, "path.json")))
        os.makedirs(mdir, exist_ok=True)
        vm.write_request(os.path.join(mdir, "moge_request.json"), "moge",
                         {"items": [{"image": comp_p, "out": os.path.join(mdir, "comp.npy"),
                                     "fov_x_deg": float(np.degrees(path["fovx"]))},
                                    {"image": os.path.join(out, "key_photo.png"),
                                     "out": os.path.join(mdir, "photo.npy"),
                                     "fov_x_deg": float(np.degrees(path["fovx"]))}],
                          "done": os.path.join(mdir, "done.json")})
        print(f"[si] moge request -> {mdir}/moge_request.json")
        return
    path = json.load(open(os.path.join(sd, "path.json")))
    sp = json.load(open(os.path.join(sd, "smoke_prep.json")))
    W, H = int(path["width"]), int(path["height"])
    view = vg.View.from_w2c(np.array(path["frames"][0]["w2c"]), path["fovx"], path["fovy"], W, H)
    D = torch.from_numpy(np.load(os.path.join(sd, "frames_depth", "00000.npy"))).float()
    hole = s2.load_mask(os.path.join(out, "hole.png"))
    gm = s2.load_mask(os.path.join(out, "g_mask.png"))
    comp = s2.load_img(comp_p)
    res = {}
    for nm in ("comp", "photo"):
        M = torch.from_numpy(np.load(os.path.join(mdir, f"{nm}.npy"))).float()
        if tuple(M.shape) != (H, W):
            M = torch.nn.functional.interpolate(M[None, None], size=(H, W), mode="nearest")[0, 0]
        ring = vm.dilate(hole, a.ring_hi) & ~vm.dilate(hole, a.ring_lo) & (D > 0) & (M > 0)
        s, b = vmo.fit_affine(M[ring], D[ring])
        Da = (s * M + b) * (M > 0)
        rel = ((Da - D).abs() / D.clamp_min(1e-6))[ring]
        res[nm] = {"s": float(s), "b": float(b), "ring_px": int(ring.sum()),
                   "ring_rel_err_median": float(rel.median()), "ring_rel_err_p90": float(rel.quantile(0.9)),
                   "D": Da}
    n_pl, d_pl = torch.tensor(sp["plane"]["n"]).float(), float(sp["plane"]["d"])
    dirs, o = vg.pixel_rays(view)
    t_pl = g5.plane_ray_depth(o, dirs, n_pl, d_pl)
    Db = res["comp"]["D"]
    g_ok = gm & (Db > 0) & (t_pl > 0)
    relg = ((Db - t_pl) / t_pl.clamp_min(1e-6))[g_ok]
    rep = {k: {kk: vv for kk, vv in v.items() if kk != "D"} for k, v in res.items()}
    rep["G_vs_plane"] = {"px": int(g_ok.sum()), "median_signed_rel": float(relg.median()),
                         "median_abs_rel": float(relg.abs().median()), "p90_abs_rel": float(relg.abs().quantile(0.9)),
                         "share_in_front_of_plane_2pct": float((relg < -0.02).float().mean())}
    # arm B2: MoGe for SHAPE only — Poisson in log-depth inside G (guidance = log MoGe(composite) gradients),
    # Dirichlet = the removal depth on every valid pixel outside G (IMFine-style gradient matching, pinned outside)
    Mc = torch.from_numpy(np.load(os.path.join(mdir, "comp.npy"))).float()
    if tuple(Mc.shape) != (H, W):
        Mc = torch.nn.functional.interpolate(Mc[None, None], size=(H, W), mode="nearest")[0, 0]
    Dp = poisson_log_depth(D, Mc, gm)
    gp = gm & (Dp > 0) & (t_pl > 0)
    relp = ((Dp - t_pl) / t_pl.clamp_min(1e-6))[gp]
    rep["G_vs_plane_poisson"] = {"px": int(gp.sum()), "median_signed_rel": float(relp.median()),
                                 "median_abs_rel": float(relp.abs().median()),
                                 "p90_abs_rel": float(relp.abs().quantile(0.9)),
                                 "share_in_front_of_plane_2pct": float((relp < -0.02).float().mean())}

    # seeds on the aligned MoGe depth (B) / the Poisson depth (B2) in G (every stride-th G pixel)
    def _seeds(Dx, kind):
        m = gm.clone()
        sub = torch.zeros_like(m)
        sub[::a.stride, ::a.stride] = True
        m &= sub & (Dx > 0)
        return {"xyz": o + Dx[m][:, None] * dirs[m], "rgb": comp[:, m].T.clamp(0, 1),
                "spacing": Dx[m] * a.stride / float(view.fx), "stride": a.stride, "kind": kind}, int(m.sum())
    seeds, rep["n_seeds"] = _seeds(Db, "moge_aligned_ring")
    torch.save(seeds, os.path.join(sd, "seeds_moge.pt"))
    seeds_p, rep["n_seeds_poisson"] = _seeds(Dp, "moge_poisson_logdepth")
    torch.save(seeds_p, os.path.join(sd, "seeds_mogep.pt"))
    errp = torch.zeros(H, W)
    errp[gp] = ((Dp - t_pl).abs() / t_pl.clamp_min(1e-6))[gp]

    def dimg(x, lo, hi):
        y = ((x - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
        return g5.map_tile(torch.where(x > 0, y, torch.zeros_like(y)))
    lo_, hi_ = float(D[D > 0].quantile(0.02)), float(D[D > 0].quantile(0.98))
    errm = torch.zeros(H, W)
    errm[g_ok] = ((Db - t_pl).abs() / t_pl.clamp_min(1e-6))[g_ok]
    s1.save_grid(os.path.join(mdir, "grid_moge.jpg"),
                 [("key", [g5.img_tile(comp), dimg(torch.where(gm, t_pl, D), lo_, hi_), dimg(torch.where(gm, Db, D), lo_, hi_),
                           dimg(torch.where(gm, Dp, D), lo_, hi_), dimg(res["photo"]["D"], lo_, hi_),
                           g5.map_tile(errm / 0.1), g5.map_tile(errp / 0.1)])],
                 ["key composite (Qwen + keep)", "arm A: support plane in G", "arm B: MoGe(composite) aligned on ring",
                  "arm B2: MoGe shape, Poisson, border pinned", "MoGe(original photo) aligned (object present)",
                  "|B - A| / A in G (white = 10 %)", "|B2 - A| / A in G (white = 10 %)"], 300,
                 header="SI MoGe test at the key (depth maps, near = dark); numbers in moge.json")
    s2.dump(os.path.join(mdir, "moge.json"), rep)
    print(f"[si] moge: {json.dumps(rep)}")


# ====================================================================== arcprep (GPU): smoke_prep with B2 depth
def cmd_arcprep(rest):
    """vse_g5_probe.cmd_smoke_prep with the fill depth chosen by --depth: plane (= the smoke) or mogep (arm B2:
    Poisson log-depth inside U = G | dead hole pixels, guidance = MoGe(key composite) from <out>/moge0/comp.npy,
    pinned to the removal depth outside U; per arc frame the same solve without guidance). Writes the same
    <out>/smoke/ layout (seeds.pt = the chosen depth's seeds; the plane is still fitted and recorded).
    SI-plain (opt-in, GLOSSARY section 10): --reproj none = nothing is reprojected into the arc: frame 0 = the key
    composite, fully kept (mask 0); every later frame = the removal render with its WHOLE hole (dilated object
    silhouette | projected key hole) marked generate. --key_comp PATH = the key composite to use (e.g. the INP2D
    Qwen-CN comp) instead of compose/comp_qg5a2.png; the compose same-view gate is then not read. Defaults (removal,
    no --key_comp) = the frozen v5 path, unchanged."""
    _need_gpu("arcprep")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import load_model, parse_args
    from beags import vse_geom as vg
    import make_camera_path as mcp
    from PIL import Image

    def add_args(p):
        p.add_argument("--out", required=True)
        p.add_argument("--masks", required=True)
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--arc_frames", type=int, default=41)
        p.add_argument("--az_deg", type=float, default=25.0)
        p.add_argument("--el_deg", type=float, default=3.75)
        p.add_argument("--radius_scale", type=float, default=1.0625)
        p.add_argument("--ring_lo", type=int, default=8)
        p.add_argument("--ring_hi", type=int, default=40)
        p.add_argument("--plane_rel", type=float, default=0.02)
        p.add_argument("--trust_deg", type=float, default=g5.TRUST_DEG)
        p.add_argument("--hole_dilate", type=int, default=8)
        p.add_argument("--g5_seed_stride", type=int, default=2)
        p.add_argument("--bg_erode", type=int, default=4)
        p.add_argument("--depth", default="mogep", help="plane | mogep")
        p.add_argument("--traj", default="arc", help="arc (synthetic orbit about the pivot) | train (real poses)")
        p.add_argument("--reproj", default="removal",
                       help="removal (v1) | splat (key fill surface z-buffer) | none (SI-plain: no reprojection, "
                            "whole hole generated in every arc frame, frame 0 fully kept)")
        p.add_argument("--key_comp", default="",
                       help="key composite image (default: <out>/compose/comp_qg5a2.png + its same-view gate)")

    dataset, pipe, opt, a = parse_args("SI arcprep", add_args)
    if a.reproj not in ("removal", "splat", "none"):
        raise SystemExit(f"[si] --reproj {a.reproj!r}: removal | splat | none")
    plain = a.reproj == "none"
    out = os.path.realpath(a.out)
    prep = g5.load_prep(out)
    if a.key_comp:
        comp_p = os.path.realpath(a.key_comp)
        if not os.path.exists(comp_p):
            raise SystemExit(f"[si] --key_comp {comp_p} missing")
        print(f"[si] arcprep: key composite = {comp_p} (--key_comp; the compose same-view gate is not read)")
    else:
        comp_p = os.path.join(out, "compose", "comp_qg5a2.png")
        gate = json.load(open(os.path.join(out, "compose", "metrics.json")))["forms"].get("G5-A2", {}).get("gate", {})
        if not gate.get("pass", False):
            raise SystemExit(f"[si] key composite failed its same-view gate ({gate}) - refusing")
    sdir = os.path.join(out, g5.SMOKE)
    os.makedirs(sdir, exist_ok=True)
    scene, g = load_model(dataset, a.iteration, with_labels=True)
    labels = g.labels.reshape(-1)
    obj_rows = labels == a.obj_label
    keep_rows = ~obj_rows
    train = list(scene.getTrainCameras())
    key_cam = [c for c in train if c.image_name == prep["key"]][0]
    H, W = int(key_cam.image_height), int(key_cam.image_width)
    hole = s2.load_mask(os.path.join(out, "hole.png"))
    kobs = s2.load_mask(os.path.join(out, "kobs.png"))
    g_mask = s2.load_mask(os.path.join(out, "g_mask.png"))
    keep_rgb = s2.load_img(os.path.join(out, "keep_rgb.png"))
    comp = s2.load_img(comp_p)
    key_view = vg.View.from_camera(key_cam, "cuda")
    with torch.no_grad():
        rm = vg.render_geom(key_cam, g, pipe, mask=keep_rows)
    D_rm = rm["D"]
    ring = (vm.dilate(hole, a.ring_hi) & ~vm.dilate(hole, a.ring_lo)).cuda() & (D_rm > 0)
    pts, _, _ = vg.backproject(key_view, torch.where(ring, D_rm, torch.zeros_like(D_rm)))
    med = float(D_rm[ring].median())
    n, d, inl = g5.fit_plane(pts, thresh=a.plane_rel * med, ref=key_view.centre)
    inl_share = float(inl.float().mean())
    dirs, org = vg.pixel_rays(key_view, "cuda")
    t_plane = g5.plane_ray_depth(org, dirs, n.cuda(), d)
    hole_c, gm_c = hole.cuda(), g_mask.cuda()
    U = gm_c | (hole_c & (D_rm <= 0))
    if a.depth == "mogep":
        mp = os.path.join(out, "moge0", "comp.npy")
        if not os.path.exists(mp):
            raise SystemExit(f"[si] {mp} missing: run the moge0 stage first")
        Mc = torch.from_numpy(np.load(mp)).float()
        if tuple(Mc.shape) != (H, W):
            Mc = torch.nn.functional.interpolate(Mc[None, None], size=(H, W), mode="nearest")[0, 0]
        Dp = poisson_log_depth(D_rm.cpu(), Mc, U.cpu()).cuda()
        t_key = torch.where(U, Dp, D_rm)
        t_key = torch.where(t_key > 0, t_key, t_plane)
    else:
        t_key = torch.where(U, t_plane, D_rm)
    rel = ((t_key - t_plane) / t_plane.clamp_min(1e-6))[gm_c & (t_plane > 0)]
    print(f"[si] arcprep depth {a.depth}: plane inliers {inl_share:.2f}; fill vs plane in G: median |rel| "
          f"{float(rel.abs().median()) if rel.numel() else -1:.4f}")
    # seeds at t_key on every stride-th G pixel, colours = the composite
    sm = gm_c.clone()
    sub = torch.zeros_like(sm)
    sub[::a.g5_seed_stride, ::a.g5_seed_stride] = True
    sm &= sub & (t_key > 0)
    xyz = org + t_key[sm][:, None] * dirs[sm]
    torch.save({"xyz": xyz.cpu(), "rgb": comp.cuda()[:, sm].T.clamp(0, 1).cpu(),
                "spacing": (t_key[sm] * a.g5_seed_stride / float(key_view.fx)).cpu(), "plane_n": n, "plane_d": d,
                "stride": a.g5_seed_stride, "depth": a.depth}, os.path.join(sdir, "seeds.pt"))
    n_seeds = int(sm.sum())
    D_fill = torch.where(U, t_key, D_rm)
    pivot_depth = float(t_key[H // 2, W // 2])
    if pivot_depth <= 0:
        pivot_depth = float(t_key[hole_c & (t_key > 0)].median())
    Rc2w = np.stack([np.asarray(c.R) for c in train])
    up = -Rc2w[:, :, 1].mean(0)
    up = up / np.linalg.norm(up)
    frames, pivot, meta = mcp.arc_frames(g5.w2c_of(key_cam), pivot_depth, up, a.az_deg, a.el_deg, a.radius_scale,
                                         a.arc_frames)
    if a.traj == "train":
        # forward-facing captures: the "video" runs through REAL training poses (renders stay inside the captured
        # frustum). Greedy nearest-neighbour chain from the key over the cameras that see the object, by centre
        # distance; arc_frames is lowered to the largest 4k+1 the camera count allows.
        def _cen(c):
            return -np.asarray(c.R) @ np.asarray(c.T)
        pool = []
        for c in train:
            if c.image_name == key_cam.image_name:
                continue
            with torch.no_grad():
                sh = float((vg.render_geom(c, g, pipe, mask=obj_rows)["A"] >= 0.5).float().mean())
            if sh > 0.002:
                pool.append(c)
        # monotone sweep: project the camera centres on their main axis (PCA), keep the side of the key that
        # has more cameras, order by distance along the axis (a nearest-neighbour chain zigzags on LLFF grids)
        P = np.stack([_cen(c) for c in pool])
        ck = _cen(key_cam)
        u = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
        sv = (P - ck) @ u
        side = 1.0 if (sv > 0).sum() >= (sv < 0).sum() else -1.0
        order = [int(i) for i in np.argsort(side * sv) if side * sv[i] > 0]
        nf = min(a.arc_frames, (len(order) // 4) * 4 + 1)
        if nf < 5:
            order = list(np.argsort(np.abs(sv)))
            nf = min(a.arc_frames, (len(order) // 4) * 4 + 1)
        pick_i = np.unique(np.linspace(0, len(order) - 1, nf - 1).round().astype(int))
        chain = [key_cam] + [pool[order[i]] for i in pick_i]
        chain = chain[:(len(chain) - 1) // 4 * 4 + 1]
        frames = [g5.w2c_of(c) for c in chain]
        meta = [{"az_deg": float(np.degrees(np.arccos(np.clip(
            np.dot(_cen(c) - np.asarray(pivot), _cen(key_cam) - np.asarray(pivot)) /
            max(np.linalg.norm(_cen(c) - np.asarray(pivot)) * np.linalg.norm(_cen(key_cam) - np.asarray(pivot)), 1e-9),
            -1, 1)))), "train_cam": c.image_name} for c in chain]
        a.arc_frames = len(frames)
        print(f"[si] trajectory through {len(frames)} real training poses: {[c.image_name for c in chain]}")
    path = {"fovx": float(key_cam.FoVx), "fovy": float(key_cam.FoVy), "width": W, "height": H,
            "frames": [{"w2c": np.asarray(f).tolist(), **m} for f, m in zip(frames, meta)]}
    json.dump(path, open(os.path.join(sdir, "path.json"), "w"))
    hp = hole_c & (t_key > 0)
    hole_pts = (org + t_key[hp][:, None] * dirs[hp])[::4]
    hf = hole_c & (D_fill > 0)
    fill_pts = org + D_fill[hf][:, None] * dirs[hf]          # the key's whole hole surface (splat target depth)

    def photo_mask(name):
        return torch.from_numpy(np.load(os.path.join(a.masks, f"{name}.npy"))[1] > 0)
    by_name = {c.image_name: c for c in train}
    odir = os.path.join(sdir, "obs_masks")
    os.makedirs(odir, exist_ok=True)
    obs_info = {}
    for nm in prep["sources"]:
        cam = by_name[nm]
        v = vg.View.from_camera(cam, "cuda")
        with torch.no_grad():
            D0s = vg.render_geom(cam, g, pipe)["D"]
        col, row, z, inside = vg.project(v, hole_pts)
        seen = inside.clone()
        dz = torch.zeros_like(z)
        dz[inside] = D0s[row[inside], col[inside]]
        seen &= (dz > 0) & ((z - dz).abs() <= 0.05 * z.clamp_min(1e-6))
        m = torch.zeros(v.H, v.W, dtype=torch.bool, device="cuda")
        m[row[seen], col[seen]] = True
        m = vm.dilate(m.cpu(), 2) & ~vm.dilate(photo_mask(nm), a.bg_erode)
        s2.save_mask(os.path.join(odir, f"{nm}.png"), m)
        obs_info[nm] = int(m.sum())
    dirs_out = {k: os.path.join(sdir, f"frames_{k}") for k in ("rgb", "mask", "cls", "depth", "hole")}
    for p_ in dirs_out.values():
        os.makedirs(p_, exist_ok=True)
    src_kobs = {"rgb": keep_rgb.cuda(), "D": D_fill, "view": key_view, "valid": kobs.cuda(), "name": "key_kobs"}
    src_comp = {"rgb": comp.cuda(), "D": D_fill, "view": key_view, "valid": hole_c, "name": "key_comp"}
    pivot_t = torch.from_numpy(np.asarray(pivot)).float()
    u_key = torch.nn.functional.normalize(key_view.centre.cpu() - pivot_t, dim=0)
    stats, tiles = [], {"removal": [], "hole": [], "cls": [], "vace input rgb": []}
    for k in range(a.arc_frames):
        cam_k = key_cam if k == 0 else vg.make_camera(frames[k], float(key_cam.FoVx), float(key_cam.FoVy), W, H,
                                                       f"g5arc/{k:02d}", 23000 + k)
        view_k = vg.View.from_camera(cam_k, "cuda")
        with torch.no_grad():
            rm_k = vg.render_geom(cam_k, g, pipe, mask=keep_rows)
            sil_k = (vg.render_geom(cam_k, g, pipe, mask=obj_rows)["A"] >= 0.5).cpu()
        ang = float(torch.rad2deg(torch.acos((torch.nn.functional.normalize(view_k.centre.cpu() - pivot_t, dim=0)
                                              * u_key).sum().clamp(-1, 1))))
        if k == 0:
            hole_k, G_k, rgb_k, D_k = hole, g_mask, comp, D_fill
            if plain:                           # SI-plain: the key composite is kept whole (nothing to generate)
                G_k = torch.zeros(H, W, dtype=torch.bool)
            cls = torch.zeros(H, W, dtype=torch.int8)
        else:
            col, row, z, inside = vg.project(view_k, hole_pts)
            foot = torch.zeros(H, W, dtype=torch.bool, device="cuda")
            foot[row[inside], col[inside]] = True
            hole_k = vm.dilate(sil_k, a.hole_dilate) | vm.dilate(foot.cpu(), 4)
            if plain:
                # SI-plain: no K-obs warp, no key reprojection: the whole hole is generated, the rest of the frame
                # is the removal render (frame_keep with empty validity maps -> K_in empty, G = hole, B ring)
                z_ = torch.zeros(H, W, dtype=torch.bool)
                K_in, G_k, cls = g5.frame_keep(hole_k, z_, z_)
                rgb_k = rm_k["rgb"].cpu().clone()
            else:
                # target depth for the reprojection: "removal" (v1, default) = the removal render's depth; "splat" =
                # the key's own fill surface (every hole pixel of the key at D_fill) splatted into frame k with a
                # z-buffer (3x3 min-pool closes gaps), unless an opaque real surface (A >= 0.5) is in front. splat
                # copies ~90 % of the hole from the key (v1: ~15-50 %), but the VACE slivers left between came out
                # dark on spinnerf_7 / skull-like on horns (v3/v4), so it stays an option.
                D_t, A_t = rm_k["D"], rm_k["A"]
                if a.reproj == "splat":
                    hk_c = hole_k.cuda()
                    col_, row_, z_, in_ = vg.project(view_k, fill_pts)
                    zb = torch.full((H * W,), float("inf"), device="cuda")
                    zb.scatter_reduce_(0, (row_[in_] * W + col_[in_]), z_[in_], reduce="amin")
                    zb = zb.view(H, W)
                    zb = -torch.nn.functional.max_pool2d(-zb[None, None], 3, 1, 1)[0, 0]
                    front = (rm_k["A"] >= 0.5) & (rm_k["D"] > 0) & (rm_k["D"] < zb * (1 - g5.Z_TOL_REL))
                    use_fill = hk_c & torch.isfinite(zb) & ~front
                    D_t = torch.where(use_fill, zb, rm_k["D"])
                    A_t = torch.where(use_fill, torch.ones_like(rm_k["A"]), rm_k["A"])
                with torch.no_grad():
                    w1, v1, _, _ = vm.warp_multi([src_kobs], D_t, A_t, view_k, z_tol_rel=g5.Z_TOL_REL, **g5.WARP)
                    if ang <= a.trust_deg:
                        w2, v2, _, _ = vm.warp_multi([src_comp], D_t, A_t, view_k, z_tol_rel=g5.Z_TOL_REL,
                                                     **g5.WARP)
                    else:
                        w2, v2 = torch.zeros_like(w1), torch.zeros_like(v1)
                K_in, G_k, cls = g5.frame_keep(hole_k, v1.cpu(), v2.cpu())
                rgb_k = rm_k["rgb"].cpu().clone()
                rgb_k = torch.where((K_in.cuda() & v1).cpu()[None], w1.float().cpu(), rgb_k)
                rgb_k = torch.where((K_in.cuda() & v2 & ~v1).cpu()[None], w2.float().cpu(), rgb_k)
            Uk = G_k.cuda() | ((rm_k["D"] <= 0) & hole_k.cuda())
            if a.depth == "mogep":
                Dk_fill = poisson_log_depth(rm_k["D"].cpu(), torch.ones(H, W), Uk.cpu()).cuda()
            else:
                dk, ok_ = vg.pixel_rays(view_k, "cuda")
                Dk_fill = g5.plane_ray_depth(ok_, dk, n.cuda(), d)
            D_k = torch.where(Uk, Dk_fill, rm_k["D"])
        s2.save_png(os.path.join(dirs_out["rgb"], f"{k:05d}.png"), rgb_k)
        s2.save_mask(os.path.join(dirs_out["mask"], f"{k:05d}.png"), G_k)
        Image.fromarray(cls.numpy().astype(np.uint8), mode="L").save(os.path.join(dirs_out["cls"], f"{k:05d}.png"))
        np.save(os.path.join(dirs_out["depth"], f"{k:05d}.npy"), D_k.detach().float().cpu().numpy())
        s2.save_mask(os.path.join(dirs_out["hole"], f"{k:05d}.png"), hole_k)
        stats.append({"k": k, "angle_deg": round(ang, 2), "hole_px": int(hole_k.sum()), "g_px": int(G_k.sum()),
                      "k_share_of_hole": round(1 - float(G_k.sum()) / max(float(hole_k.sum()), 1), 3)})
        if k % max(1, a.arc_frames // 5) == 0 or k == a.arc_frames - 1:
            tiles["removal"].append(g5.img_tile(rm_k["rgb"]))
            tiles["hole"].append(g5.mask_tile(hole_k))
            tiles["cls"].append(g5.map_tile(torch.from_numpy(cls.numpy().astype(np.float32)) / 2))
            tiles["vace input rgb"].append(g5.img_tile(rgb_k))
    W16, H16 = W // 16 * 16, H // 16 * 16
    req = vm.vace_request(a.arc_frames, 1, W16, H16, dirs_out["rgb"], dirs_out["mask"], dirs_out["depth"],
                          comp_p, "depth", os.path.join(sdir, "vace"), list(range(1, a.arc_frames)))
    req["cls_dir"] = os.path.realpath(dirs_out["cls"])
    rq = os.path.join(sdir, "vace_request.json")
    vm.write_request(rq, "vace", req)
    s1.save_grid(os.path.join(sdir, "grid_smoke_prep.jpg"), list(tiles.items()),
                 [f"frame {s_['k']} ({s_['angle_deg']} deg)" for s_ in stats
                  if s_["k"] % max(1, a.arc_frames // 5) == 0 or s_["k"] == a.arc_frames - 1], 320,
                 header=f"SI arcprep ({a.depth} depth{', SI-plain: no reprojection' if plain else ''}): "
                        f"{a.arc_frames}-frame arc about the key composite; plane inliers {inl_share:.2f}")
    s2.dump(os.path.join(sdir, "smoke_prep.json"), {
        "out": out, "comp": comp_p, "key": prep["key"], "arc_frames": a.arc_frames, "depth": a.depth,
        "plane": {"n": n.tolist(), "d": d, "inlier_share": inl_share, "ring_px": int(ring.sum()),
                  "thresh": a.plane_rel * med},
        "pivot_depth": pivot_depth, "up": up.tolist(), "n_seeds": n_seeds, "seed_stride": a.g5_seed_stride,
        "trust_deg": a.trust_deg, "frames": stats, "request": rq, "request_size": [W16, H16], "obs_masks": obs_info,
        "sources": prep["sources"], "path": os.path.join(sdir, "path.json"),
        **({"reproj": a.reproj, "key_comp": comp_p} if (plain or a.key_comp) else {})})
    print(f"[si] arcprep done -> {sdir} ({n_seeds} seeds, depth {a.depth}{', reproj none' if plain else ''})")


def cmd_ctransfer(rest):
    """Undo Qwen's global colour drift before compositing: Qwen regenerates the WHOLE image, so outside the hole
    its output should equal the photo. Per RGB channel, mean/std of the edit are matched to the photo's on the ring
    dilate(hole, 80) \\ dilate(hole, 8) (moment matching: robust to the small misalignment of regenerated texture,
    unlike a regression), and applied to the whole edit. Keeps qwen/qg5a2/edit_raw.png; idempotent (always from
    the raw edit). CPU."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ring_lo", type=int, default=8)
    ap.add_argument("--ring_hi", type=int, default=80)
    a = ap.parse_args(rest)
    out = os.path.realpath(a.out)
    prep = g5.load_prep(out)
    ep = os.path.join(out, "qwen", "qg5a2", "edit.png")
    rp = os.path.join(out, "qwen", "qg5a2", "edit_raw.png")
    if not os.path.exists(rp):
        shutil.copy(ep, rp)
    from PIL import Image as _I
    raw = _I.open(rp)
    e = s2.load_img(rp, (int(prep["W"]), int(prep["H"])))
    p = s2.load_img(os.path.join(out, "key_photo.png"))
    h = s2.load_mask(os.path.join(out, "hole.png"))
    ring = vm.dilate(h, a.ring_hi) & ~vm.dilate(h, a.ring_lo)
    rep = {}
    o = e.clone()
    for c in range(3):
        me, se = float(e[c][ring].mean()), float(e[c][ring].std())
        mp, sp_ = float(p[c][ring].mean()), float(p[c][ring].std())
        sc = 1.0                      # mean shift only: std matching stretched the (softer) Qwen texture
        o[c] = ((e[c] - me) * sc + mp).clamp(0, 1)
        rep["rgb"[c]] = {"scale": sc, "mean_edit": me, "mean_photo": mp}
    rep["psnr_ring_before"] = vm.psnr_on(e, p, ring)
    rep["psnr_ring_after"] = vm.psnr_on(o, p, ring)
    o_img = _I.fromarray((o.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    if o_img.size != raw.size:
        o_img = o_img.resize(raw.size, _I.BICUBIC)
    o_img.save(ep)
    s2.dump(os.path.join(out, "qwen", "qg5a2", "ctransfer.json"), rep)
    print(f"[si] ctransfer: ring PSNR {rep['psnr_ring_before']:.2f} -> {rep['psnr_ring_after']:.2f} dB; "
          f"{ {k: round(v['scale'], 3) for k, v in rep.items() if k in 'rgb'} }")


def cmd_moge0(rest):
    """Write the MoGe request for the key composite BEFORE arcprep (no fov: MoGe estimates it; only the shape is
    used, through the Poisson solve)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--comp", default="", help="key composite (default <out>/compose/comp_qg5a2.png; SI-plain: the "
                                               "INP2D Qwen-CN comp)")
    a = ap.parse_args(rest)
    out = os.path.realpath(a.out)
    md = os.path.join(out, "moge0")
    os.makedirs(md, exist_ok=True)
    vm.write_request(os.path.join(md, "moge_request.json"), "moge",
                     {"items": [{"image": os.path.realpath(a.comp) if a.comp else
                                           os.path.join(out, "compose", "comp_qg5a2.png"),
                                 "out": os.path.join(md, "comp.npy"), "fov_x_deg": None}],
                      "done": os.path.join(md, "done.json")})


# ====================================================================== joint multi-key fit (GPU)
def cmd_fit(rest):
    _need_gpu("fit")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import parse_args, labels_path
    from beags import vse_geom as vg
    import vse_fewview as fv
    import vse_video as vv

    def add_args(p):
        s1.add_args(p)
        p.add_argument("--probes", required=True, help="comma list of probe dirs (first = key slot)")
        p.add_argument("--fit_dir", required=True)
        p.add_argument("--seeds", default="plane", help="plane | moge | mogep | none")
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--smoke_iters", type=int, default=1500)
        p.add_argument("--gate_bar", type=float, default=g5.GATE_BAR)
        p.add_argument("--hold_share", type=float, default=0.05)
        p.add_argument("--khold_share", type=float, default=0.05)
        p.add_argument("--paste_keep", type=int, default=1, help="paste kept pixels back into the VACE frames")
        p.add_argument("--arc_g_weight", type=float, default=1.0, help="weight of VACE-generated pixels in arc targets")
        p.add_argument("--cur_share", type=float, default=0.55)
        p.add_argument("--replay_stride", type=int, default=2)
        p.add_argument("--smoke_record", type=int, default=10)
        p.add_argument("--smoke_fps", type=int, default=8)
        p.add_argument("--progress_every", type=int, default=150)

    dataset, pipe, opt, a = parse_args("SI joint multi-key fit", add_args)
    probes = [os.path.realpath(p) for p in a.probes.split(",") if p]
    preps = [g5.load_prep(p) for p in probes]
    sps = [g5.load_smoke_prep(p) for p in probes]
    cli = {x.split("=", 1)[0][2:] for x in rest if x.startswith("--")}
    bundle = {"fv_gate_tau": 1.0, "fv_gate_signal": "w", "fv_step_scale": 10.0, "trust_xyz_voxels": 0.5,
              "trust_scale_ratio": 1.5, "trust_opa_delta": 1.0, "trust_scale_shrink": 1.5, "ledger": 1}
    for k, v in bundle.items():
        if k not in cli:
            setattr(a, k, v)
    # fv.FORCED zeroes lambda_keep / vis_gate; SI-plain arms opt in: given on the command line they stay (VSE
    # section 3e: keep loss = vse_anchor.AnchorState.keep_loss, VisibleAdam = vse_s1.fit's phi_t gate). Not given:
    # forced to 0 as before (= their s1.add_args default), so the frozen fit is unchanged.
    opt_in = {"lambda_keep", "vis_gate"} & cli
    for k, v in fv.FORCED.items():
        if k != "densify_every" and k not in opt_in:
            setattr(a, k, v)
    if opt_in:
        print(f"[si] fit opt-in: lambda_keep {a.lambda_keep} ({a.keep_norm}), vis_gate {a.vis_gate}")
    a.key_path = sps[0]["path"]
    a.key_index = 0
    fdir = os.path.realpath(a.fit_dir)
    if not a.ledger_out:
        a.ledger_out = os.path.join(fdir, "ledger")
    run = s2.Run(fdir)
    run.mk()
    ctx = fv.make_fv_ctx(dataset, pipe, opt, a)
    labels = torch.load(labels_path(os.path.realpath(dataset.model_path), int(ctx.scene.loaded_iter)),
                        map_location="cuda").int().reshape(-1)
    obj_rows = labels == a.obj_label
    keep_rows = ~obj_rows
    n_keep = int(keep_rows.sum())
    by_name = {c.image_name.replace("train/", ""): c for c in ctx.train}

    @torch.no_grad()
    def obj_sil(cam):
        return (vg.render_geom(cam, ctx.g0, pipe, mask=obj_rows)["A"] >= 0.5).cpu()

    # ---- per probe: gated arc frames, arc cameras, composite
    W, H = int(preps[0]["W"]), int(preps[0]["H"])
    targets, hole_cams, cur, kh, gate_info, sources = [], [], [], [], {}, []
    seed_list = []
    for pi, (pdir, prep, sp) in enumerate(zip(probes, preps, sps)):
        sdir = os.path.join(pdir, g5.SMOKE)
        comp = s2.load_img(sp["comp"])
        path = json.load(open(sp["path"]))
        ratios, frames, gws = {}, {}, {}
        for k in range(1, sp["arc_frames"]):
            base = s2.load_img(os.path.join(sdir, "frames_rgb", f"{k:05d}.png"))
            vout = s2.load_img(os.path.join(sdir, "vace", "frames", f"{k:05d}.png"), (W, H))
            hk = s2.load_mask(os.path.join(sdir, "frames_hole", f"{k:05d}.png"))
            ratios[k] = g5.ecorr(vout, base, ~hk) / max(g5.ecorr(base, base, ~hk), 1e-9)
            # paste the KEPT pixels back (the hooked VACE path does not: kept pixels come back at ~22 dB and thin
            # generate slivers let it repaint the whole hole): VACE only on the generate mask, 6 px feather
            gk = s2.load_mask(os.path.join(sdir, "frames_mask", f"{k:05d}.png"))
            if a.paste_keep:
                vout = g5.band_blend(vout, base, ~gk, 6)[0]
            frames[k] = vout
            gws[k] = None if a.arc_g_weight >= 1.0 else torch.where(gk, torch.full(gk.shape, a.arc_g_weight),
                                                                     torch.ones(gk.shape))
        kept, dropped = g5.gate_frames(ratios, a.gate_bar, always=())
        print(f"[si] probe {pi} ({prep['key']}): {len(kept)}/{len(ratios)} arc frames pass the same-view gate "
              f"(dropped {dropped})")
        gate_info[prep["key"]] = {"ratios": {str(k): v for k, v in ratios.items()}, "kept": kept, "dropped": dropped}
        cams = {k: vg.make_camera(np.array(path["frames"][k]["w2c"]), path["fovx"], path["fovy"], path["width"],
                                  path["height"], f"si{pi}arc/{k:02d}", 23000 + 100 * pi + k)
                for k in range(1, sp["arc_frames"])}
        key_cam = ctx.key if pi == 0 else vg.scaled_camera(by_name[prep["key"]], 1.0, name=f"key{pi}/{prep['key']}")
        hole_cams += [key_cam] + [cams[k] for k in cams]
        key_cam.original_image = comp.float().cpu()
        if pi == 0:
            targets.append({"cam": key_cam, "rgb": comp.half().cpu(), "name": key_cam.image_name, "kind": "key"})
        else:
            kh.append({"cam": key_cam, "rgb": comp.half().cpu(), "name": key_cam.image_name, "kind": "train",
                       "group": "keys_hold"})
        for k in kept:
            cams[k].original_image = frames[k].float().cpu()
            cur.append({"cam": cams[k], "rgb": frames[k].half().cpu(), "name": f"si{pi}arc/{k:02d}",
                        "kind": "train", "group": "current", **({"W": gws[k]} if gws.get(k) is not None else {})})
        for nm in sp["sources"]:
            if nm not in [s for s, _ in sources]:
                sources.append((nm, os.path.join(sdir, "obs_masks", f"{nm}.png")))
        if a.seeds != "none":
            sf = os.path.join(sdir, {"plane": "seeds.pt", "moge": "seeds_moge.pt", "mogep": "seeds_mogep.pt"}[a.seeds])
            sd_ = torch.load(sf, map_location="cpu", weights_only=False)
            seed_list.append({k: sd_[k].float() for k in ("xyz", "rgb", "spacing")})
    targets += cur + kh

    # ---- removal-state model + seeds (union over probes; a later probe's seed dropped when it lies within one
    # spacing of an earlier probe's seed — the keep rule: already-seeded surface is not seeded twice)
    seed = None
    if seed_list:
        seed = seed_list[0]
        for sl in seed_list[1:]:
            d = torch.cdist(sl["xyz"].cuda(), seed["xyz"].cuda()).min(1).values.cpu() if seed["xyz"].shape[0] else \
                torch.full((sl["xyz"].shape[0],), 1e9)
            new = d > sl["spacing"]
            seed = {k: torch.cat([seed[k], sl[k][new]]) for k in seed}
            print(f"[si] seeds: +{int(new.sum())}/{sl['xyz'].shape[0]} from a later probe (rest already seeded)")
    g0 = ctx.g0
    tensors = {attr: getattr(g0, attr).detach()[keep_rows] for attr in s1._attrs(g0)}
    # some base models carry opacity exactly 1 -> logit +inf (spinnerf_7: 197 rows); rendering tolerates it but the
    # first gradient step turns those rows' xyz/scale/rotation into NaN and the rasterizer then crashes
    for k_, v_ in tensors.items():
        bad = ~torch.isfinite(v_)
        if bool(bad.any()):
            print(f"[si] sanitise {k_}: {int(bad.sum())} non-finite values clamped (+-9)")
            tensors[k_] = torch.nan_to_num(v_, nan=0.0, posinf=9.0, neginf=-9.0)
    filt = g0.filter_3D.detach()[keep_rows]
    m = 0
    if seed is not None:
        tensors, filt, m = s1.with_seed_rows(ctx, tensors, filt, seed)
    g = s1._new_model(g0, tensors, filt)
    s1.fix_position_lr(g, ctx.extent)
    g.training_setup(ctx.opt_ft)
    anc = s1.AnchorState(g)
    n = g._xyz.shape[0]
    new = torch.zeros(n, dtype=torch.bool, device=g._xyz.device)
    new[n - m:] = m > 0
    if m:
        anc.born_it[new] = 0
        anc.mark_birth(new, s1.BIRTH_SEED)
        anc.compute_3D_filter(ctx.filter_cams, rows=new)
    pad = torch.zeros(m, dtype=torch.bool, device=g._xyz.device)
    g.register_extra("vg_base_front", torch.cat([ctx.base_front[keep_rows], pad]), "parent")
    g.register_extra("vg_base_prune", torch.cat([ctx.base_prune[keep_rows], pad]), "parent")
    g.register_extra("vg_orig_id", torch.cat([torch.arange(1, n_keep + 1, device=g._xyz.device),
                                              torch.zeros(m, dtype=torch.int64, device=g._xyz.device)]), "zero")
    g.register_extra("vg_lineage_id", g.extras["vg_orig_id"].clone(), "parent")
    print(f"[si] model: {n_keep} removal rows + {m} seeds ({a.seeds})")

    hole_cams += [by_name[nm] for nm, _ in sources]
    w, _ = vg.accumulate_blend_masses(g, hole_cams, pipe)
    newborn = anc.born_it == 0
    gate_mask = (w >= a.fv_gate_tau) | newborn
    anc.set_fv_train(gate_mask)
    s = (w / a.fv_step_scale).clamp(0.0, 1.0)
    s[newborn] = 1.0
    anc.set_fv_step_scale(s)
    anc.fv_struct = True
    anc.prune_newborn_only = True
    anc.split_newborn_only = True
    print(f"[si] FV gate over {len(hole_cams)} hole-seeing cameras: {int(gate_mask.sum())} trainable rows")

    src_names = {nm for nm, _ in sources} | {p["key"] for p in preps}
    replay_cams = [c for c in ctx.train if c.image_name.replace("train/", "") not in src_names][::a.replay_stride]
    n_rep = 0
    for c in replay_cams:
        cam = vg.scaled_camera(c, 1.0, name="replay/" + c.image_name)
        with torch.no_grad():
            rgb = vg.render_geom(cam, g, pipe)["rgb"].clamp(0, 1)
        sil = obj_sil(cam)
        Wm = g5.replay_weight(sil, grow=8)
        g5.assert_replay_masked(Wm, sil, grow=8, name=cam.image_name)
        cam.original_image = rgb.float().cpu()
        t = {"cam": cam, "rgb": rgb.half().cpu(), "name": cam.image_name, "kind": "train", "group": "replay"}
        if bool(sil.any()):
            t["W"] = Wm.cpu()
            n_rep += 1
        targets.append(t)
    for nm, omp in sources:
        c = by_name[nm]
        cam = vg.scaled_camera(c, 1.0, name="hold/" + c.image_name)
        gt = c.original_image.detach().float().cpu().clamp(0, 1)
        cam.original_image = gt
        om = s2.load_mask(omp)
        targets.append({"cam": cam, "rgb": gt.half(), "name": cam.image_name, "kind": "train",
                        "group": "k_obs_hold", "W": om.float()})
    groups = {"current": a.cur_share, "k_obs_hold": a.hold_share}
    if kh:
        groups["keys_hold"] = a.khold_share
    groups["replay"] = max(0.0, 1.0 - sum(groups.values()))
    print(f"[si] targets: {len(cur)} arc frames, {len(kh)} held keys, {len(replay_cams)} replay ({n_rep} masked), "
          f"{len(sources)} k_obs_hold; groups {groups}; p_key {a.p_key}")

    seen = [(c, obj_sil(c)) for c in ctx.train]
    hs = [c for c, sl in seen if float(sl.float().mean()) > 0.001]
    pick = np.unique(np.linspace(0, len(hs) - 1, max(1, a.smoke_record - 1)).round().astype(int))
    views = [("key K0", ctx.key)] + [(f"train {hs[i].image_name}", hs[i]) for i in pick]
    writer = vv.Writer(run.mk("video"), f"fit_si_{len(views)}views")

    if os.environ.get("SI_DEBUG"):
        for t in targets:
            with torch.no_grad():
                o_ = vg.render_geom(t["cam"], g, pipe)
            torch.cuda.synchronize()
            print(f"[si dbg] render ok {t['name']} {tuple(o_['rgb'].shape)} target {tuple(t['rgb'].shape)} "
                  f"W {None if t.get('W') is None else tuple(t['W'].shape)} cam {t['cam'].image_width}x"
                  f"{t['cam'].image_height}", flush=True)

    @torch.no_grad()
    def diag(gm_, it=None):
        if os.environ.get("SI_DEBUG"):
            torch.cuda.synchronize()
            for nm_ in ("_xyz", "_scaling", "_rotation", "_opacity", "_features_dc"):
                tt = getattr(gm_, nm_)
                print(f"[si dbg] it {it} {nm_} nonfinite {int((~torch.isfinite(tt)).sum())} absmax "
                      f"{float(tt[torch.isfinite(tt)].abs().max()):.3g}", flush=True)
            return {}
        tiles = [vv.fit_w(vv.to_pil(s2.render_np(cam, gm_, pipe)[0]), 320) for _, cam in views]
        rows_, ct = vv.grid_rows(tiles, [t for t, _ in views])
        writer.add(vv.compose(rows_, ct, f"SI fit: iteration {it if it is not None else '?'}/{a.smoke_iters}, "
                                         f"rows {gm_._xyz.shape[0]}"))
        return {}
    diag.wants_it = True
    diag(g, 0)
    prev = s1.TRACE_EVERY
    s1.TRACE_EVERY = a.progress_every
    try:
        stats = s1.fit(ctx, g, anc, targets, a.smoke_iters, priors=False, support=None, xyz_lr0=a.xyz_lr0,
                       xyz_decay=a.xyz_lr_decay, p_key=a.p_key, tag="[si fit]", diag=diag, groups=groups,
                       final_prune=True)
    finally:
        s1.TRACE_EVERY = prev
        writer.close(a.smoke_fps)
    s2.save_state(run("state.pt"), g, anc, {"si": "joint fit", "probes": probes, "iters": stats["iterations"]})
    with open(run("fit_stats.json"), "w") as f:
        json.dump(s2._jsonable(stats), f, indent=1)
    s2.dump(run("fit.json"), {"probes": probes, "seeds": a.seeds, "gate": gate_info, "groups": groups,
                              "rows": {"removal": n_keep, "seeds": m, "end": int(g._xyz.shape[0])},
                              "replay": {"cams": len(replay_cams), "masked": n_rep}, "sources": [s for s, _ in sources],
                              "key_path": sps[0]["path"],
                              **({"opt_in": {"lambda_keep": a.lambda_keep, "keep_norm": a.keep_norm,
                                             "vis_gate": a.vis_gate}} if opt_in else {})})
    print(f"[si] fit done -> {fdir}")


# ====================================================================== eval (GPU)
def cmd_eval(rest):
    _need_gpu("eval")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import parse_args, labels_path
    from beags import vse_geom as vg
    import vse_fewview as fv

    def add_args(p):
        s1.add_args(p)
        p.add_argument("--fit_dir", required=True)
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--n_views", type=int, default=8)
        p.add_argument("--views", default="", help="comma list of image-name substrings (overrides auto)")
        p.add_argument("--tag", default="eval")
        p.add_argument("--orbit_frames", type=int, default=90)
        p.add_argument("--orbit_fps", type=int, default=10)

    dataset, pipe, opt, a = parse_args("SI eval", add_args)
    fdir = os.path.realpath(a.fit_dir)
    fj = json.load(open(os.path.join(fdir, "fit.json")))
    a.key_path = fj["key_path"]
    a.key_index = 0
    ctx = fv.make_fv_ctx(dataset, pipe, opt, a)
    it = int(ctx.scene.loaded_iter)
    mp = os.path.realpath(dataset.model_path)
    labels = torch.load(labels_path(mp, it), map_location="cuda").int().reshape(-1)
    obj_rows = labels == a.obj_label
    cj = os.path.join(os.path.dirname(mp), "clean.json")
    orig_obj = obj_rows
    if os.path.exists(cj):
        ol = torch.load(labels_path(json.load(open(cj))["orig_model"], it), map_location="cuda").int().reshape(-1)
        orig_obj = ol == a.obj_label
    gfit, _, _ = s2.load_state(ctx, os.path.join(fdir, "state.pt"))
    preps = [g5.load_prep(p) for p in fj["probes"]]

    obj_c = ctx.g0._xyz.detach()[obj_rows].mean(0).cpu()
    kv = vg.View.from_camera(ctx.key)
    kd = torch.nn.functional.normalize((kv.centre - obj_c).reshape(1, 3), dim=-1)[0]
    cams = []
    for c in ctx.train:
        with torch.no_grad():
            sh = float((vg.render_geom(c, ctx.g0, pipe, mask=obj_rows)["A"] >= 0.5).float().mean())
        if sh > 0.001:
            cams.append((g5.obj_angle(vg.View.from_camera(c).centre, obj_c, kd), c))
    cams.sort(key=lambda t: t[0])
    if a.views:
        ev = [t for t in cams if any(s in t[1].image_name for s in a.views.split(","))]
    else:
        far = cams[-2:]
        rest_c = cams[:-2]
        pk = np.unique(np.linspace(0, len(rest_c) - 1, max(1, a.n_views - 2)).round().astype(int))
        ev = sorted([rest_c[i] for i in pk] + far, key=lambda t: t[0])
    edir = os.path.join(fdir, a.tag)
    os.makedirs(os.path.join(edir, "renders"), exist_ok=True)
    rows = {"photo": [], "removal (original labels)": [], "removal (U-vote cleaned)": [], "fitted (ours)": [],
            "hole (W=0 in replay)": []}
    titles, per = [], {}
    for ang, c in ev:
        with torch.no_grad():
            r0 = vg.render_geom(c, ctx.g0, pipe, mask=~orig_obj)["rgb"].clamp(0, 1).cpu()
            r1 = vg.render_geom(c, ctx.g0, pipe, mask=~obj_rows)["rgb"].clamp(0, 1).cpu()
            rf = vg.render_geom(c, gfit, pipe)["rgb"].clamp(0, 1).cpu()
            sil = (vg.render_geom(c, ctx.g0, pipe, mask=obj_rows)["A"] >= 0.5).cpu()
        hole = vm.dilate(sil, 8)
        ph = c.original_image.detach().float().cpu().clamp(0, 1)
        nm = _plain(c.image_name)
        s2.save_png(os.path.join(edir, "renders", f"{nm}_fit.png"), rf)
        s2.save_png(os.path.join(edir, "renders", f"{nm}_removal.png"), r0)
        per[nm] = {"angle_deg": round(float(ang), 1),
                   "psnr_fit_vs_photo_outside": vm.psnr_on(rf, ph, ~hole),
                   "psnr_removal_vs_photo_outside": vm.psnr_on(r0, ph, ~hole)}
        for k, t in (("photo", ph), ("removal (original labels)", r0), ("removal (U-vote cleaned)", r1),
                     ("fitted (ours)", rf)):
            rows[k].append(g5.img_tile(t))
        rows["hole (W=0 in replay)"].append(g5.mask_tile(hole))
        keys = [p["key"] for p in preps]
        titles.append(f"{nm} ({ang:.0f} deg{', KEY' if nm in keys else ''})")
    # orbit video through the REAL hole-seeing training cameras sorted by angle: removal | ours, side by side
    import vse_video as vv
    from PIL import Image as _I, ImageDraw as _D
    oc = cams[::max(1, len(cams) // a.orbit_frames)]
    wr = vv.Writer(edir, "orbit_removal_vs_ours")
    for ang, c in oc:
        with torch.no_grad():
            r0 = vv.fit_w(vv.to_pil(vg.render_geom(c, ctx.g0, pipe, mask=~orig_obj)["rgb"].clamp(0, 1)), 480)
            rf = vv.fit_w(vv.to_pil(vg.render_geom(c, gfit, pipe)["rgb"].clamp(0, 1)), 480)
        fr = _I.new("RGB", (r0.width * 2 + (r0.width * 2) % 2, r0.height + 22 + r0.height % 2), (255, 255, 255))
        fr.paste(r0, (0, 22))
        fr.paste(rf, (r0.width, 22))
        dr = _D.Draw(fr)
        dr.text((6, 5), f"removal state (original labels)   {_plain(c.image_name)}  {ang:.0f} deg", fill=(0, 0, 0))
        dr.text((r0.width + 6, 5), f"ours ({os.path.basename(fdir)})", fill=(0, 0, 0))
        wr.add(fr)
    wr.close(a.orbit_fps)
    d = [v["psnr_fit_vs_photo_outside"] - v["psnr_removal_vs_photo_outside"] for v in per.values()]
    s1.save_grid(os.path.join(edir, "grid_eval.jpg"), list(rows.items()), titles, 320,
                 header=f"SI eval ({os.path.basename(fdir)}): {len(ev)} views by angle from key 1 (last 2 = farthest); "
                        f"outside-hole PSNR delta vs removal {np.mean(d):+.2f} dB; judge by eye first")
    s2.dump(os.path.join(edir, "eval.json"), {"views": per, "mean_delta_outside_db": float(np.mean(d)),
                                              "keys": [p["key"] for p in preps]})
    print(f"[si] eval -> {edir}; outside-hole delta {np.mean(d):+.2f} dB")


# ====================================================================== key plan (CPU)
def cmd_keys(rest):
    """CPU key plan for a scene (no GPU): object centre = mean of the label rows of the PLY, camera centres from
    the COLMAP of the model's source_path, mask areas from the scene sam2 masks (channel = obj label). key 1 =
    largest mask; spread = max angle (about the object centre) of the object-visible cameras from key 1; extra keys
    at 0.5 / 0.9 x spread (spread >= 90 deg: 3 keys), 0.8 x spread (45-90: 2 keys), none below 45 deg (1 key; the
    trajectory then runs through real training poses). Each extra key = the camera within +-12 deg of its target
    angle with the largest mask. Prints one JSON line: {"keys": [...], "traj": "arc|train", "spread": deg}."""
    import argparse
    from plyfile import PlyData
    from scene.colmap_loader import read_extrinsics_binary, read_extrinsics_text, qvec2rotmat
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--obj_label", type=int, default=1)
    ap.add_argument("--iteration", type=int, default=33000)
    ap.add_argument("--mode", default="spread", help="spread (frozen v5: 0.5/0.9 x spread) | fps")
    ap.add_argument("--n_keys", type=int, default=0, help="fps: number of keys (0 = auto)")
    a = ap.parse_args(rest)
    cfg = open(os.path.join(a.model, "cfg_args")).read()
    src = cfg.split("source_path='")[1].split("'")[0]
    cands = [os.path.join(src, x) for x in ("sparse/0/images.bin", "sparse/images.bin")]
    hit = [c for c in cands if os.path.exists(c)]
    ex = read_extrinsics_binary(hit[0]) if hit else read_extrinsics_text(
        [os.path.join(src, x) for x in ("sparse/0/images.txt", "sparse/images.txt")
         if os.path.exists(os.path.join(src, x))][0])
    v = PlyData.read(os.path.join(a.model, "point_cloud", f"iteration_{a.iteration}", "point_cloud.ply"))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1)
    lab = torch.load(os.path.join(a.model, "point_cloud", f"iteration_{a.iteration}", "labels.pt"),
                     map_location="cpu").reshape(-1).numpy()
    oc = xyz[lab == a.obj_label].mean(0)
    C, area = {}, {}
    for e in ex.values():
        stem = os.path.splitext(e.name)[0]
        f = os.path.join(a.masks, stem + ".npy")
        if not os.path.exists(f):
            continue
        C[stem] = -qvec2rotmat(e.qvec).T @ e.tvec
        m = np.load(f, mmap_mode="r")
        area[stem] = float((m[a.obj_label] > 0).mean())
    # keep only the model's TRAINING cameras (beags/splits.split_cameras, the rule the model was trained with)
    from types import SimpleNamespace
    from beags.splits import split_cameras
    ev = "eval=True" in cfg
    llff = int(cfg.split("llff=")[1].split(",")[0].split(")")[0]) if "llff=" in cfg else 8
    tr, _ = split_cameras([SimpleNamespace(image_name=n) for n in sorted(C)], src, ev, llff)
    trn = {c.image_name for c in tr}
    C = {n: c for n, c in C.items() if n in trn}
    area = {n: v for n, v in area.items() if n in trn}
    k1 = max(area, key=area.get)
    d1 = (C[k1] - oc) / np.linalg.norm(C[k1] - oc)
    ang = {n: float(np.degrees(np.arccos(np.clip((c - oc) / np.linalg.norm(c - oc) @ d1, -1, 1)))) for n, c in C.items()}
    vis = [n for n in area if area[n] > 0.001]
    spread = max(ang[n] for n in vis)
    fr = [0.5, 0.9] if spread >= 90 else ([0.8] if spread >= 45 else [])
    keys = [k1]
    if a.mode == "fps" and fr:
        # farthest-point sampling over the camera DIRECTIONS about the object (azimuth and elevation together):
        # each next key = the well-framed camera (mask >= half the median of the visible ones) whose smallest angle
        # to the keys so far is largest; stop at --n_keys (auto: 4 for spread >= 120 deg, 3 >= 90, 2 >= 45)
        nk = a.n_keys or (4 if spread >= 120 else (3 if spread >= 90 else 2))
        med = float(np.median([area[n] for n in vis]))
        pool = [n for n in vis if area[n] >= 0.5 * med]
        U = {n: (C[n] - oc) / np.linalg.norm(C[n] - oc) for n in pool}
        while len(keys) < nk:
            def mind(n):
                return min(np.degrees(np.arccos(np.clip(U[n] @ ((C[k] - oc) / np.linalg.norm(C[k] - oc)), -1, 1)))
                           for k in keys)
            cand = [n for n in pool if n not in keys]
            if not cand:
                break
            keys.append(max(cand, key=mind))
    else:
        for f_ in fr:
            t = f_ * spread
            pool = [n for n in vis if abs(ang[n] - t) <= 12 and n not in keys]
            if pool:
                keys.append(max(pool, key=lambda n: area[n]))
    print(json.dumps({"keys": keys, "angles": [round(ang[k], 1) for k in keys], "traj": "arc" if fr else "train",
                      "spread": round(spread, 1), "areas": [round(area[k], 4) for k in keys], "mode": a.mode}))


# ====================================================================== benchmark renders (GPU)
IP = "/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper"


def cmd_bench(rest):
    """Render the fitted state at the benchmark GT test cameras (same COLMAP frame as the removal scenes: identity,
    checked 2026-11-29). Test cameras are READ from $IP/Omni3DEdit/data/bench/<DS>/<s>/recon_test (GT test poses,
    PINHOLE at the eval size; read-only). Writes $IP/benchmark/results/<DS>/<s>/<method>/renders/<stem>.png +
    meta.json (CONTRACT.md section 2)."""
    _need_gpu("bench")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import parse_args
    from beags import vse_geom as vg
    import vse_fewview as fv
    from argparse import Namespace
    from scene.dataset_readers import readColmapCameras
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
    from utils.camera_utils import cameraList_from_camInfos

    def add_args(p):
        s1.add_args(p)
        p.add_argument("--fit_dir", required=True)
        p.add_argument("--bench_ds", required=True, help="SPIn-NeRF | 360-USID")
        p.add_argument("--bench_scene", required=True, help="benchmark scene name (7, carton, ...)")
        p.add_argument("--method", default="gwsi")
        p.add_argument("--note", default="")

    dataset, pipe, opt, a = parse_args("SI benchmark renders", add_args)
    fdir = os.path.realpath(a.fit_dir)
    fj = json.load(open(os.path.join(fdir, "fit.json")))
    a.key_path = fj["key_path"]
    a.key_index = 0
    ctx = fv.make_fv_ctx(dataset, pipe, opt, a)
    gfit, _, _ = s2.load_state(ctx, os.path.join(fdir, "state.pt"))
    td = os.path.join(IP, "Omni3DEdit", "data", "bench", a.bench_ds, a.bench_scene, "recon_test")
    infos = readColmapCameras(read_extrinsics_text(os.path.join(td, "sparse/0/images.txt")),
                              read_intrinsics_text(os.path.join(td, "sparse/0/cameras.txt")),
                              os.path.join(td, "images"))
    infos = sorted(infos, key=lambda c: c.image_name)
    cargs = Namespace(resolution=-1, data_device="cpu", camera_zfar=getattr(dataset, "camera_zfar", 100.0))
    for k_ in vars(dataset):
        if not hasattr(cargs, k_):
            setattr(cargs, k_, getattr(dataset, k_))
    cams = cameraList_from_camInfos(infos, 1.0, cargs)
    od = os.path.join(IP, "benchmark", "results", a.bench_ds, a.bench_scene, a.method, "renders")
    os.makedirs(od, exist_ok=True)
    sizes = set()
    for c in cams:
        with torch.no_grad():
            rgb = vg.render_geom(c, gfit, pipe)["rgb"].clamp(0, 1).cpu()
        stem = os.path.splitext(os.path.basename(c.image_name))[0]
        s2.save_png(os.path.join(od, f"{stem}.png"), rgb)
        sizes.add((int(c.image_width), int(c.image_height)))
    import datetime
    s2.dump(os.path.join(os.path.dirname(od), "meta.json"), {
        "method": a.method, "commit": "BEA-GS_GWrap beags branch (uncommitted tree), snapshot in fit.json probes",
        "steps": ["gw_beags_final removal state", "U-vote clean", "Qwen single-image key(s)", "VACE-1.3B arcs",
                  "joint 3DGS fit (FV bundle, hole-masked replay)", "render"],
        "gpu_hours": None, "slurm_jobs": [int(os.environ.get("SLURM_JOB_ID", 0))],
        "native_resolution": sorted(sizes)[0] if sizes else None, "reference": "own (Qwen-Image-Edit-2511)",
        "deviations": ["object masks: the removal_scenes sam2 masks (index.json), not the dataset masks",
                       "trained on the removal_scenes train split (llff=8 hold-out inside it)"] +
                      ([a.note] if a.note else []),
        "fit_dir": fdir, "finished": datetime.datetime.now().isoformat(timespec="minutes")})
    print(f"[si] bench: {len(cams)} test renders -> {od} (sizes {sizes})")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = {"clean": cmd_clean, "g5": cmd_g5, "moge": cmd_moge, "moge0": cmd_moge0, "ctransfer": cmd_ctransfer, "arcprep": cmd_arcprep,
            "fit": cmd_fit, "eval": cmd_eval, "bench": cmd_bench, "keys": cmd_keys}
    if not argv or argv[0] not in cmds:
        raise SystemExit(f"[si] usage: si_inpaint.py {{{'|'.join(cmds)}}} ...")
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
