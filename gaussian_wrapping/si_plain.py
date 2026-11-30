"""SI-plain (GLOSSARY section 10): single-key scene inpainting with PLAIN VACE, four fit arms.

The user's experiment (2026-11-30): one key image edited by Qwen-CN (INP2D qwencn photo mode: model output inside
hole.png, photo bit-exact outside); VACE-1.3B started from that single image with no reprojection of any kind
(si_inpaint.py arcprep --reproj none --key_comp: frame 0 = the key composite kept whole, every later arc frame =
the removal render with its whole hole marked generate; unhooked diffusers VACE call); the frames fit into the
removal-state 3DGS (si_inpaint.py fit, unchanged joint-fit recipe: key slot, gated arc frames, hole-masked removal
replay outside the hole, k_obs_hold) in four arms that differ only in how hard the fit is kept from touching what
the frames do not need: plain_base, plain_vadam (VisibleAdam --vis_gate 0.1), plain_keep (--lambda_keep 1
--keep_norm l1), plain_vadam_keep (both). Launcher slurm/si_plain.sh. Subcommands (this file only glues; the
pipeline is si_inpaint.py):

  setup    (CPU)  new run folder <wdir>/<probe> from an existing key dir: COPIES the key inputs (prep.json, key photo,
                  hole, K-obs, g_mask, keep_rgb, reference, removal render, silhouette) and the chosen key composite
                  (-> key_comp.png); <wdir>/model and <wdir>/masks are symlinks to the source run's (U-vote cleaned)
                  model and masks. Never writes into the source run.
  vacevid  (CPU)  the VACE input / mask / raw output / fit target (paste-back) of every arc frame as an mp4 + a
                  6-frame grid (smoke/vace_inspect/).
  compare  (GPU)  one grid, rows = views (key + spread + the 2 farthest object-visible training cameras), columns =
                  photo | removal (fit start) | key Qwen-CN (key row) | every arm; PSNR outside the hole vs the
                  photo and vs the removal render per arm (compare.json); side-by-side orbit video of the arms.
"""
import json
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

KEY_FILES = ("prep.json", "key_photo.png", "keep_rgb.png", "reference.png", "hole.png", "kobs.png", "g_mask.png")
EXTRA_FILES = ("removal_render.png", "silhouette.png", "g0_render.png")
ARMS = ("plain_base", "plain_vadam", "plain_keep", "plain_vadam_keep")


def log(msg):
    print(f"[si_plain] {msg}", flush=True)


def _real(p):
    return os.path.realpath(p)


# ====================================================================== setup (CPU)
def setup_run(src_key, wdir, probe, key_comp):
    """Copy the key inputs into <wdir>/<probe>, link model + masks. Returns the info dict (also setup.json)."""
    src_key, wdir = _real(src_key), os.path.abspath(wdir)
    src_wdir = os.path.dirname(src_key)
    dst = os.path.join(wdir, probe)
    if os.path.islink(dst) or os.path.islink(wdir):
        raise SystemExit(f"[si_plain] {dst} (or {wdir}) is a symlink: refusing (outputs must not land in another run)")
    if _real(dst) == src_key or _real(wdir) == _real(src_wdir):
        raise SystemExit(f"[si_plain] destination {dst} is the source run: refusing")
    for f in KEY_FILES:
        if not os.path.exists(os.path.join(src_key, f)):
            raise SystemExit(f"[si_plain] {src_key}/{f} missing")
    kc = _real(key_comp)
    if not os.path.exists(kc):
        raise SystemExit(f"[si_plain] key composite {kc} missing")
    os.makedirs(dst, exist_ok=True)
    copied = []
    for f in KEY_FILES + EXTRA_FILES:
        s = os.path.join(src_key, f)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(dst, f))
            copied.append(f)
    shutil.copyfile(kc, os.path.join(dst, "key_comp.png"))
    st = os.path.join(os.path.dirname(kc), "stats.json")
    if os.path.exists(st):
        shutil.copyfile(st, os.path.join(dst, "key_comp_stats.json"))
    links = {}
    for name in ("model", "masks"):
        s = _real(os.path.join(src_wdir, name))
        if not os.path.isdir(s):
            raise SystemExit(f"[si_plain] {s} missing (the source run's {name})")
        d = os.path.join(wdir, name)
        if os.path.islink(d):
            if os.readlink(d) != s:
                os.remove(d)
        elif os.path.exists(d):
            raise SystemExit(f"[si_plain] {d} exists and is not a symlink: refusing")
        if not os.path.islink(d):
            os.symlink(s, d)
        links[name] = s
    # the key composite must match the key photo's size (arcprep loads it unresized)
    from PIL import Image
    ks, cs = Image.open(os.path.join(dst, "key_photo.png")).size, Image.open(os.path.join(dst, "key_comp.png")).size
    if ks != cs:
        raise SystemExit(f"[si_plain] key composite size {cs} != key photo {ks}")
    info = {"src_key": src_key, "key_comp_src": kc, "key_comp": os.path.join(dst, "key_comp.png"), "copied": copied,
            "links": links, "key": json.load(open(os.path.join(dst, "prep.json")))["key"]}
    json.dump(info, open(os.path.join(dst, "setup.json"), "w"), indent=1)
    log(f"setup -> {dst}: copied {len(copied)} key files + key_comp.png, linked {sorted(links)}")
    return info


def cmd_setup(rest):
    import argparse
    ap = argparse.ArgumentParser(prog="si_plain.py setup")
    ap.add_argument("--src_key", required=True, help="existing key dir (e.g. .../g5_inpaint/fps/k1)")
    ap.add_argument("--wdir", required=True, help="new run folder (e.g. .../g5_inpaint/plain)")
    ap.add_argument("--probe", default="k1")
    ap.add_argument("--key_comp", default="", help="key composite (default <src_key>/inp2d/qwencn_photo/comp.png)")
    a = ap.parse_args(rest)
    setup_run(a.src_key, a.wdir, a.probe, a.key_comp or os.path.join(a.src_key, "inp2d", "qwencn_photo", "comp.png"))


# ====================================================================== vacevid (CPU)
def cmd_vacevid(rest):
    import argparse
    ap = argparse.ArgumentParser(prog="si_plain.py vacevid")
    ap.add_argument("--out", required=True, help="probe dir (with smoke/ and smoke/vace/)")
    ap.add_argument("--tile_w", type=int, default=384)
    ap.add_argument("--fps", type=int, default=8)
    a = ap.parse_args(rest)
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_g5_probe as g5
    import vse_video as vv
    from PIL import Image
    sdir = os.path.join(_real(a.out), "smoke")
    sp = json.load(open(os.path.join(sdir, "smoke_prep.json")))
    n = int(sp["arc_frames"])
    W, H = Image.open(os.path.join(sdir, "frames_rgb", "00000.png")).size
    odir = os.path.join(sdir, "vace_inspect")
    os.makedirs(odir, exist_ok=True)
    titles = ["VACE input (removal render; hole = depth image)", "generate mask (white)", "VACE output (raw)",
              "fit target (VACE in the hole, removal render outside, 6 px feather)"]
    wr = vv.Writer(odir, "vace_input_output")
    pick = set(np.linspace(0, n - 1, 6).round().astype(int).tolist())
    grid_rows = []
    for k in range(n):
        vin = s2.load_img(os.path.join(sdir, "vace", "input", f"{k:05d}.png"), (W, H))
        vout = s2.load_img(os.path.join(sdir, "vace", "frames", f"{k:05d}.png"), (W, H))
        base = s2.load_img(os.path.join(sdir, "frames_rgb", f"{k:05d}.png"))
        gk = s2.load_mask(os.path.join(sdir, "frames_mask", f"{k:05d}.png"))
        tgt = g5.band_blend(vout, base, ~gk, 6)[0] if k > 0 else base   # frame 0 = the key composite itself
        tiles = [vv.fit_w(t, a.tile_w) for t in (g5.img_tile(vin), g5.mask_tile(gk), g5.img_tile(vout),
                                                  g5.img_tile(tgt))]
        ang = sp["frames"][k]["angle_deg"] if k < len(sp.get("frames", [])) else 0.0
        wr.add(vv.compose([tiles], titles, f"SI-plain VACE arc: frame {k}/{n - 1} ({ang:.1f} deg from the key)"))
        if k in pick:
            grid_rows.append((f"frame {k} ({ang:.0f} deg)", tiles))
    wr.close(a.fps)
    s1.save_grid(os.path.join(odir, "grid_vace.jpg"), grid_rows, titles, a.tile_w,
                 header="SI-plain: plain VACE from the single Qwen-CN key (frame 0 kept whole, every other frame "
                        "= removal render with the whole hole generated)")
    log(f"vacevid -> {odir}")


# ====================================================================== compare (GPU)
def pick_views(cams_by_angle, key_name, n_views):
    """cams_by_angle: [(angle, name)] sorted by angle. -> names: the key, (n_views - 3) spread over the rest, the 2
    farthest. Pure (unit-tested on CPU)."""
    names = [nm for _, nm in cams_by_angle]
    far = names[-2:]
    rest = [nm for nm in names[:-2] if nm != key_name]
    k = max(0, n_views - 3)
    mid = [rest[i] for i in np.unique(np.linspace(0, len(rest) - 1, k).round().astype(int))] if rest and k else []
    out = [key_name] + [nm for nm in mid if nm not in far] + [nm for nm in far if nm != key_name]
    order = {nm: i for i, nm in enumerate(names)}
    return [out[0]] + sorted(dict.fromkeys(out[1:]), key=lambda nm: order.get(nm, 0))


def cmd_compare(rest):
    if not torch.cuda.is_available():
        raise SystemExit("[si_plain] compare needs a GPU: submit through slurm/si_plain.sh")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import parse_args, labels_path
    from beags import vse_geom as vg
    from beags import vse_masks as vm
    import vse_s1 as s1
    import vse_s2 as s2
    import vse_g5_probe as g5
    import vse_fewview as fv
    import vse_video as vv
    from PIL import Image

    def add_args(p):
        s1.add_args(p)
        p.add_argument("--fit_dirs", required=True, help="comma list of fit dirs (one column each, in this order)")
        p.add_argument("--out", required=True, help="output dir of the comparison")
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--n_views", type=int, default=8, help="rows: key + (n - 3) spread + 2 farthest")
        p.add_argument("--tile_w", type=int, default=320)
        p.add_argument("--orbit_frames", type=int, default=90)
        p.add_argument("--orbit_fps", type=int, default=10)
        p.add_argument("--orbit_tile_w", type=int, default=400)

    dataset, pipe, opt, a = parse_args("SI-plain compare", add_args)
    fdirs = [_real(p) for p in a.fit_dirs.split(",") if p]
    fj = json.load(open(os.path.join(fdirs[0], "fit.json")))
    a.key_path = fj["key_path"]
    a.key_index = 0
    ctx = fv.make_fv_ctx(dataset, pipe, opt, a)
    it = int(ctx.scene.loaded_iter)
    labels = torch.load(labels_path(_real(dataset.model_path), it), map_location="cuda").int().reshape(-1)
    obj_rows = labels == a.obj_label
    probe = fj["probes"][0]
    prep = g5.load_prep(probe)
    comp = s2.load_img(json.load(open(os.path.join(probe, g5.SMOKE, "smoke_prep.json")))["comp"])
    models = {}
    for fd in fdirs:
        models[os.path.basename(fd)], _, _ = s2.load_state(ctx, os.path.join(fd, "state.pt"))
    by_name = {c.image_name.replace("train/", ""): c for c in ctx.train}
    key_cam = by_name[prep["key"]]
    obj_c = ctx.g0._xyz.detach()[obj_rows].mean(0).cpu()
    kd = torch.nn.functional.normalize((vg.View.from_camera(key_cam).centre - obj_c).reshape(1, 3), dim=-1)[0]
    cams = []
    for nm, c in by_name.items():
        with torch.no_grad():
            sh = float((vg.render_geom(c, ctx.g0, pipe, mask=obj_rows)["A"] >= 0.5).float().mean())
        if sh > 0.001 or nm == prep["key"]:
            cams.append((g5.obj_angle(vg.View.from_camera(c).centre, obj_c, kd), nm))
    cams.sort(key=lambda t: t[0])
    ang_of = {nm: ang for ang, nm in cams}
    views = pick_views(cams, prep["key"], a.n_views)
    os.makedirs(os.path.join(a.out, "renders"), exist_ok=True)
    titles = ["photo", "removal render (fit start, U-vote cleaned labels)", "key Qwen-CN composite (key view only)"] + \
             [f"{nm} (fitted)" for nm in models]
    rows, per = [], {}
    tw = a.tile_w
    blank = vv.fit_w(Image.new("RGB", (int(key_cam.image_width), int(key_cam.image_height)), (235, 235, 235)), tw)
    for nm in views:
        c = by_name[nm]
        with torch.no_grad():
            r0 = vg.render_geom(c, ctx.g0, pipe, mask=~obj_rows)["rgb"].clamp(0, 1).cpu()
            sil = (vg.render_geom(c, ctx.g0, pipe, mask=obj_rows)["A"] >= 0.5).cpu()
            rfs = {m: vg.render_geom(c, g, pipe)["rgb"].clamp(0, 1).cpu() for m, g in models.items()}
        hole = vm.dilate(sil, 8)
        ph = c.original_image.detach().float().cpu().clamp(0, 1)
        pv = {"angle_deg": round(float(ang_of[nm]), 1),
              "removal_psnr_vs_photo_outside": vm.psnr_on(r0, ph, ~hole)}
        tiles = [vv.fit_w(g5.img_tile(t), tw) for t in (ph, r0)] + \
                [vv.fit_w(g5.img_tile(comp), tw) if nm == prep["key"] else blank]
        for m, rf in rfs.items():
            s2.save_png(os.path.join(a.out, "renders", f"{nm}_{m}.png"), rf)
            p_ph, p_rm = vm.psnr_on(rf, ph, ~hole), vm.psnr_on(rf, r0, ~hole)
            pv[m] = {"psnr_vs_photo_outside": p_ph, "psnr_vs_removal_outside": p_rm}
            tiles.append(vv.mark(vv.fit_w(g5.img_tile(rf), tw), (255, 255, 255), f"out of hole vs photo {p_ph:.2f}"))
        s2.save_png(os.path.join(a.out, "renders", f"{nm}_removal.png"), r0)
        per[nm] = pv
        rows.append((f"{nm} ({ang_of[nm]:.0f} deg{', KEY' if nm == prep['key'] else ''})", tiles))
    mean = {m: {k: float(np.mean([per[v][m][k] for v in views])) for k in ("psnr_vs_photo_outside",
                                                                            "psnr_vs_removal_outside")}
            for m in models}
    s1.save_grid(os.path.join(a.out, "grid_compare.jpg"), rows, titles, tw,
                 header=f"SI-plain ({prep['key']}): rows = key, spread and the 2 farthest object-visible training "
                        f"views (angle from the key); per arm mean out-of-hole PSNR vs photo: "
                        + ", ".join(f"{m} {v['psnr_vs_photo_outside']:.2f}" for m, v in mean.items())
                        + " dB; judge by eye first")
    s2.dump(os.path.join(a.out, "compare.json"), {"views": per, "mean": mean, "fit_dirs": fdirs,
                                                  "key": prep["key"], "probe": probe})
    # orbit: every object-visible training camera by angle, photo | removal | arms, 2 rows of 3
    oc = [nm for _, nm in cams][::max(1, len(cams) // a.orbit_frames)]
    wr = vv.Writer(a.out, "orbit_arms")
    names = ["photo", "removal (fit start)"] + list(models)
    for nm in oc:
        c = by_name[nm]
        with torch.no_grad():
            ims = [c.original_image.detach().float().clamp(0, 1),
                   vg.render_geom(c, ctx.g0, pipe, mask=~obj_rows)["rgb"].clamp(0, 1)] + \
                  [vg.render_geom(c, g, pipe)["rgb"].clamp(0, 1) for g in models.values()]
        tiles = [vv.mark(vv.fit_w(vv.to_pil(t), a.orbit_tile_w), (255, 255, 255), lab) for t, lab in zip(ims, names)]
        tiles += [Image.new("RGB", tiles[0].size, (255, 255, 255))] * ((-len(tiles)) % 3)
        wr.add(vv.compose([tiles[i:i + 3] for i in range(0, len(tiles), 3)], [""] * 3,
                          f"SI-plain orbit: {nm} ({ang_of[nm]:.0f} deg from the key)"))
    wr.close(a.orbit_fps)
    log(f"compare -> {a.out}; mean out-of-hole PSNR vs photo "
        + ", ".join(f"{m} {v['psnr_vs_photo_outside']:.2f}" for m, v in mean.items()))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = {"setup": cmd_setup, "vacevid": cmd_vacevid, "compare": cmd_compare}
    if not argv or argv[0] not in cmds:
        raise SystemExit(f"[si_plain] usage: si_plain.py {{{'|'.join(cmds)}}} ...")
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
