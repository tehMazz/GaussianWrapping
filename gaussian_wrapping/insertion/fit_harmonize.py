"""INS arms QF / VF, step 2: fit harmonized 2D targets back into the composite 3DGS, constrained (GW env, GPU).

    python gaussian_wrapping/insertion/fit_harmonize.py --place <pair>/place --base_ply <composite.ply> \
        --cams <renders>/cameras.json --kind views --aux <renders>/aux --targets <qwen dir> --out <pair>/qf
        [--kind orbit --frames 0:80 --targets <vace>/frames]     (VACE frames: names = orbit cam names or %05d)

Edit region per target view E = object silhouette (object-alone alpha > 0.03, dilated --dilate px) U shadow band
(scene-depth pixels whose 3D point is within --shadow_radius x footprint radius of the object base and near the
support plane), feathered. Target = harmonized image inside E, the starting composite's own render outside E (so the
fit only explains what changed inside E). Same-view gate: a target whose PSNR against the starting render OUTSIDE E
is below --gate_db is dropped (the editor moved the camera / repainted the scene).

Trainable rows: the object's Gaussians and the scene Gaussians in the shadow band (the same band as PB); all other
rows get no gradient. Trust region (no colour-only fit, HANDOFF rules): colour free; position within
--trust_xyz x object height of its start, log-scale within log(--trust_scale), opacity logit within --trust_opa
(band rows: half of each). Loss L1 + 0.2 D-SSIM over the full image. Records a 10-view replay video of the fit
(fit_replay.mp4) and writes composite_fit.ply + fit.json (per-view gate, losses).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402


def dilate(m, r):
    from scipy.ndimage import binary_dilation
    if r <= 0:
        return m
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return binary_dilation(m, structure=(x * x + y * y) <= r * r)


def backproject(c, z):
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W]
    x = (u + 0.5 - c["cx"]) / c["fx"] * z
    y = (v + 0.5 - c["cy"]) / c["fy"] * z
    Xc = np.stack([x, y, z], -1).reshape(-1, 3)
    c2w = np.linalg.inv(np.asarray(c["w2c"]))
    return (Xc @ c2w[:3, :3].T + c2w[:3, 3]).reshape(H, W, 3)


def edit_region(c, objalpha, scene_depth, P, a, obj_depth=None):
    n = np.array(P["plane"]["n"])
    base = np.array(P["base"])
    rf = P["footprint_radius"]
    Ht = P["height_target_units"]
    vis = objalpha > 0.03
    if obj_depth is not None:  # only where the object is in front of the scene (an occluder stays untouched)
        vis &= (scene_depth <= 0) | (obj_depth <= 0) | (obj_depth < scene_depth * 1.01)
    obj = dilate(vis, a.dilate)
    X = backproject(c, scene_depth)
    rel = X - base
    h = rel @ n
    hor = np.linalg.norm(rel - h[..., None] * n, axis=-1)
    sh = (scene_depth > 0) & (hor < a.shadow_radius * rf) & (np.abs(h) < 0.1 * Ht)
    E = obj | sh
    from scipy.ndimage import gaussian_filter
    w = np.clip(gaussian_filter(E.astype(np.float32), a.feather), 0, 1)
    w = np.maximum(w, E.astype(np.float32))  # full weight inside E, feather only outside
    return E, w


def band_rows(g, P, a, n_obj):
    n = np.array(P["plane"]["n"])
    base = np.array(P["base"])
    rel = g["xyz"].astype(np.float64) - base
    h = rel @ n
    hor = np.linalg.norm(rel - np.outer(h, n), axis=1)
    Ht = P["height_target_units"]
    m = (hor < a.shadow_radius * P["footprint_radius"]) & (h > -0.15 * Ht) & (h < 0.12 * Ht)
    m[len(m) - n_obj:] = False
    return m


def psnr(x, y, m=None):
    d = (x - y) ** 2
    if m is not None:
        d = d[m]
    return float(10 * np.log10(1.0 / max(d.mean(), 1e-12)))


def main(a):
    import torch
    from utils.loss_utils import ssim
    P = json.load(open(os.path.join(a.place, "placement.json")))
    camj = json.load(open(a.cams))[a.kind]
    if a.frames:
        s0, s1 = [int(v) for v in a.frames.split(":")]
        camj = camj[s0:s1]
    os.makedirs(a.out, exist_ok=True)
    g = C.read_gs_ply(a.base_ply)
    # some assets carry +inf opacity logits (a baked opacity of exactly 1): finite logits keep the trust clamp sane
    g["opacity"] = np.clip(np.nan_to_num(g["opacity"], nan=0.0, posinf=15.0, neginf=-15.0), -15.0, 15.0)
    N = C.gs_len(g)
    n_obj = P["n_object"]
    obj_rows = np.zeros(N, bool)
    obj_rows[N - n_obj:] = True
    bnd = band_rows(g, P, a, n_obj)
    train = obj_rows | bnd
    m = C.gw_model(g, requires_grad=True)
    Ht = P["height_target_units"]
    # ---- targets
    views = []
    off = int(a.frames.split(":")[0]) if a.frames else 0
    sets = [(a.kind, a.targets, camj, off)]
    if a.targets2:  # a second target set (e.g. Qwen edits of orbit frames next to the training views): fit jointly
        sets.append((a.kind2, a.targets2, json.load(open(a.cams))[a.kind2], 0))
    for kind, targets, camj_s, off_s in sets:
      for k, cj in enumerate(camj_s):
          c = dict(cj, w2c=np.array(cj["w2c"]))
          name = cj["name"]
          tp = None
          for cand in (os.path.join(targets, name + ".png"), os.path.join(targets, f"{k + off_s:05d}.png")):
              if os.path.exists(cand):
                  tp = cand
                  break
          if tp is None:
              continue
          r0 = C.render(m, c)["rgb"].permute(1, 2, 0).cpu().numpy()
          Q = C.load_rgb(tp, (c["W"], c["H"])).astype(np.float32) / 255
          oa = C.load_rgb(os.path.join(a.aux, kind, name + "_objalpha.png"))[..., 0].astype(np.float32) / 255 \
              if os.path.exists(os.path.join(a.aux, kind, name + "_objalpha.png")) else None
          if oa is None:
              from PIL import Image
              oa = np.asarray(Image.open(os.path.join(a.aux, kind, name + "_objalpha.png")))
          zs = np.load(os.path.join(a.aux, kind, name + "_scene_depth.npy"))
          zo_p = os.path.join(a.aux, kind, name + "_obj_depth.npy")
          E, w = edit_region(c, oa, zs, P, a, np.load(zo_p) if os.path.exists(zo_p) else None)
          outside = ~dilate(E, 2 * a.dilate)
          Q_raw = Q
          if a.colour_match:  # remove the editor's global re-toning: per-channel affine Q -> r0 fitted outside E
              Q = np.empty_like(Q_raw)
              for ch in range(3):
                  A_ = np.stack([Q_raw[..., ch][outside], np.ones(int(outside.sum()))], 1)
                  coef = np.linalg.lstsq(A_, r0[..., ch][outside], rcond=None)[0]
                  Q[..., ch] = Q_raw[..., ch] * coef[0] + coef[1]
              Q = np.clip(Q, 0, 1)
          from scipy.ndimage import gaussian_filter as _gf
          blur = lambda x: np.stack([_gf(x[..., ch], a.gate_blur) for ch in range(3)], -1)
          gate = psnr(blur(Q), blur(r0), outside)
          ok = gate >= a.gate_db
          T = w[..., None] * Q + (1 - w[..., None]) * r0
          views.append({"name": name, "cam": c, "T": torch.tensor(T, device="cuda").permute(2, 0, 1).float(),
                        "gate_db": gate, "ok": ok, "E_frac": float(E.mean()), "r0": r0, "Q": Q, "Q_raw": Q_raw, "E": E})
          C.log(f"target {name}: gate {gate:.1f} dB ({'ok' if ok else 'DROPPED'}), edit region {E.mean():.3f}")
    good = [v for v in views if v["ok"]]
    if not good:
        raise SystemExit("[fit] every target failed the same-view gate")
    # target sheet
    C.titled_grid([[C.to_u8(v["r0"]), C.to_u8(v["Q_raw"]), C.to_u8(v["Q"]), C.to_u8(np.where(v["E"][..., None], v["Q"], v["r0"] * 0.4)),
                    C.to_u8(v["T"].permute(1, 2, 0).cpu().numpy())] for v in views[:: max(1, len(views) // 8)]],
                  ["start render", "editor output", "colour-matched outside E", "edit region", "fit target"], os.path.join(a.out, "targets.jpg"),
                  width=300, row_titles=[f"{v['name']} {v['gate_db']:.0f}dB" for v in views[:: max(1, len(views) // 8)]])
    # ---- optimisation setup
    rows_t = torch.tensor(train, device="cuda")
    obj_t = torch.tensor(obj_rows, device="cuda")
    x0 = m._xyz.detach().clone()
    s0 = m._scaling.detach().clone()
    o0 = m._opacity.detach().clone()
    lowdim = a.colour_model in ("lowdim", "light")
    light = a.colour_model == "light"
    geo_t = obj_t if a.freeze_band_geo else rows_t  # band rows: shading only, their surface stays put
    for p in (m._xyz, m._scaling, m._opacity):
        p.register_hook(lambda gr: torch.nan_to_num(gr, 0.0, 0.0, 0.0) * geo_t.view(-1, *([1] * (gr.dim() - 1))).to(gr.dtype))
    if not lowdim:
        m._features_dc.register_hook(lambda gr: torch.nan_to_num(gr, 0.0, 0.0, 0.0) * rows_t.view(-1, 1, 1).to(gr.dtype))
    m._features_rest.requires_grad_(False)
    m._rotation.requires_grad_(False)
    groups = [{"params": [m._xyz], "lr": a.lr_xyz * Ht}, {"params": [m._scaling], "lr": a.lr_scale},
              {"params": [m._opacity], "lr": a.lr_opa}]
    if lowdim:
        # object: colour_lin = start_lin * exp(SH2(normal) . w) (27 numbers, a smooth relighting gain over normals);
        # shadow band: colour_lin *= 1 - sigmoid(grid(u, v)), one 2D darkening map on the support plane.
        from insertion.relight_pb import gaussian_normals, sh9
        m._features_dc.requires_grad_(False)
        dc0 = m._features_dc.detach().clone()
        oi = torch.tensor(np.where(obj_rows)[0], device="cuda")
        bi = torch.tensor(np.where(bnd)[0], device="cuda")
        nrm = gaussian_normals(C.gs_subset(g, obj_rows), np.array(P["orbit"]["centre"]))
        Y = torch.tensor(sh9(nrm), dtype=torch.float32, device="cuda")
        w_sh = torch.zeros(9, 3, device="cuda", requires_grad=True)
        n_, e1_, e2_ = (np.array(P["plane"][k]) for k in ("n", "e1", "e2"))
        relb = g["xyz"][bnd].astype(np.float64) - np.array(P["base"])
        Rg = a.shadow_radius * P["footprint_radius"]
        uvb = torch.tensor(np.stack([relb @ e1_, relb @ e2_], 1) / Rg, dtype=torch.float32, device="cuda")
        grid = torch.full((1, 1, a.grid_res, a.grid_res), -6.0, device="cuda", requires_grad=True)

        def s2l(x):
            x = x.clamp(0, 1)
            return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

        def l2s(x):
            x = x.clamp(min=1e-8)
            return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)

        def shade(gain, dc_rows):
            raw = dc_rows * C.SH_C0 + 0.5
            cl = raw.clamp(0, 1)
            return (l2s(s2l(cl) * gain) + (raw - cl) - 0.5) / C.SH_C0

        if light:
            # 3D light fitted to the edits: shadow on the band = k_amb * AO(x) + k_sun * (1 - T_sun(x, d)), the
            # occlusion ray-marched through the object's opacity grid (same shape in every view)
            from insertion.relight_pb import occupancy_grid, blocked_fraction
            Gt, lo_g, hi_g = occupancy_grid(C.gs_subset(g, obj_rows))
            Pb_np = g["xyz"][bnd].astype(np.float64)
            k_f = np.arange(256) + 0.5
            ph, ct = np.pi * (1 + 5 ** 0.5) * k_f, k_f / 256  # Fibonacci hemisphere, cos-weighted below
            st = np.sqrt(1 - ct ** 2)
            Dh = np.stack([st * np.cos(ph), st * np.sin(ph), ct], 1) @ np.stack([e1_, e2_, n_], 0)
            ao = torch.tensor(blocked_fraction(Pb_np, n_, Dh, ct, Gt, lo_g, hi_g), dtype=torch.float32, device="cuda")
            Pb = torch.tensor(Pb_np, dtype=torch.float32, device="cuda")
            lo_t = torch.tensor(lo_g, dtype=torch.float32, device="cuda")
            hi_t = torch.tensor(hi_g, dtype=torch.float32, device="cuda")
            B_t = torch.tensor(np.stack([e1_, e2_, n_], 1), dtype=torch.float32, device="cuda")
            tmax = float(np.linalg.norm(hi_g - lo_g)) * 1.5
            ts = torch.linspace(0.0, tmax, 64, device="cuda")[1:]
            jit = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float32, device="cuda")
            ang = torch.zeros(2, device="cuda", requires_grad=True)       # (elevation, azimuth) in radians
            kk = torch.tensor([-1.0, -1.0], device="cuda", requires_grad=True)  # softplus -> (k_sun, k_amb)

            def sun_dir(an):
                el, az = an[0], an[1]
                return B_t @ torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)])

            def sun_trans(an):
                Tsum = 0
                for j in jit:  # soft sun: 5 directions within ~2.5 degrees
                    d = sun_dir(an + 0.045 * j)
                    X = Pb[:, None, :] + d[None, None, :] * ts[None, :, None]
                    u = (X - lo_t) / (hi_t - lo_t) * 2 - 1
                    occ = torch.nn.functional.grid_sample(Gt, u[..., [2, 1, 0]].reshape(1, -1, 1, 1, 3),
                                                          align_corners=False).reshape(X.shape[:2])
                    Tsum = Tsum + torch.prod(1 - occ.clamp(0, 0.95) * (1 - math.exp(-1.0)), 1)
                return Tsum / len(jit)

            horb = np.linalg.norm(np.stack([relb @ e1_, relb @ e2_], 1), axis=1)
            fade = torch.tensor(np.clip((Rg - horb) / (0.3 * Rg), 0, 1), dtype=torch.float32, device="cuda")

            def band_factor(an, k):  # shadow faded over the outer 30 % of the band radius
                ks, ka = torch.nn.functional.softplus(k[0]), torch.nn.functional.softplus(k[1])
                return (1 - fade * (ka * ao + ks * (1 - sun_trans(an)))).clamp(0.05, 1)
        def colour_dc():
            dc = dc0.clone()
            gain_o = torch.exp(Y @ w_sh)[:, None, :]
            dc[oi] = shade(gain_o, dc0[oi])
            if light:
                fac = band_factor(ang, kk)
                dc[bi] = shade(fac[:, None, None], dc0[bi])
                return dc, 1 - fac
            sh = torch.sigmoid(torch.nn.functional.grid_sample(grid, uvb[None, :, None, :], align_corners=False,
                                                               padding_mode="border")
                               ).reshape(-1)
            dc[bi] = shade((1 - sh)[:, None, None], dc0[bi])
            return dc, sh
        groups += [{"params": [w_sh], "lr": a.lr_lowdim}]
        if light:
            groups += [{"params": [kk], "lr": 0.03}]
            if not a.fix_sun:
                groups += [{"params": [ang], "lr": 0.01}]
        else:
            groups += [{"params": [grid], "lr": 5 * a.lr_lowdim}]
    else:
        groups.append({"params": [m._features_dc], "lr": a.lr_dc})
    opt = torch.optim.Adam(groups, eps=1e-15)
    lim_x = torch.where(obj_t, a.trust_xyz * Ht, 0.5 * a.trust_xyz * Ht)[:, None]
    lim_s = torch.where(obj_t, math.log(a.trust_scale), 0.5 * math.log(a.trust_scale))[:, None]
    lim_o = torch.where(obj_t, a.trust_opa, 0.5 * a.trust_opa)[:, None]
    if lowdim and light and a.fix_sun:  # QL-P: the sun direction comes from the target light probe (pb.json)
        pj = json.load(open(a.fix_sun))
        el_f = max(math.radians(pj["dominant_elevation_deg"]), math.radians(a.min_sun_el))
        ang.data[:] = torch.tensor([el_f, math.radians(pj["dominant_azimuth_deg"])], device="cuda")
        kk.data[:] = torch.tensor([0.0, -0.5], device="cuda")
        C.log(f"sun direction fixed from the probe: elevation {math.degrees(el_f):.1f} (probe "
              f"{pj['dominant_elevation_deg']:.1f}), azimuth {pj['dominant_azimuth_deg']:.1f}")
    if lowdim and light and not a.fix_sun:
        E_t = {v["name"]: torch.tensor(v["E"], device="cuda") for v in good}
        best = None
        with torch.no_grad():
            kk.data[:] = torch.tensor([0.0, -0.5], device="cuda")  # k_sun ~0.69, k_amb ~0.47 for the search
            sv = good[:: max(1, len(good) // a.search_views)][: a.search_views]
            for el in (20, 35, 50, 65, 80):
                for az in range(0, 360, 30):
                    ang.data[:] = torch.tensor([math.radians(el), math.radians(az)], device="cuda")
                    m._features_dc = colour_dc()[0]
                    err = 0.0
                    for v in sv:
                        out = C.render(m, v["cam"])["rgb"]
                        err += float(((out - v["T"]).abs().mean(0))[E_t[v["name"]]].mean())
                    if best is None or err < best[0]:
                        best = (err, el, az)
            ang.data[:] = torch.tensor([math.radians(best[1]), math.radians(best[2])], device="cuda")
        C.log(f"sun search: best elevation {best[1]} deg, azimuth {best[2]} deg (E-region L1 {best[0]:.4f})")
    rec = (good + [v for v in views if not v["ok"]])[:10]
    replay = []
    rng = np.random.default_rng(0)
    losses = []
    nan_rows = [0]
    for it in range(a.iters + 1):
        if it % a.record_every == 0:
            with torch.no_grad():
                if lowdim:
                    m._features_dc = colour_dc()[0].detach()
                tiles = [C.to_u8(C.render(m, v["cam"])["rgb"]) for v in rec]
            from PIL import Image
            tiles = [np.asarray(Image.fromarray(t).resize((320, 184))) for t in tiles]  # one size: views and orbit frames differ
            rows_ = [np.concatenate(tiles[i:i + 5] + [np.zeros_like(tiles[0])] * (5 - len(tiles[i:i + 5])), 1)
                     for i in range(0, len(tiles), 5)]
            replay.append(np.concatenate(rows_, 0))
        if it == a.iters:
            break
        v = good[rng.integers(len(good))]
        if lowdim:
            dc, sh = colour_dc()
            m._features_dc = dc
        out = C.render(m, v["cam"], grad=True)["rgb"]
        l1 = (out - v["T"]).abs().mean()
        loss = l1 + 0.2 * (1 - ssim(out[None], v["T"][None]))
        if lowdim and not light:
            tv = (grid[..., 1:, :] - grid[..., :-1, :]).abs().mean() + (grid[..., :, 1:] - grid[..., :, :-1]).abs().mean()
            loss = loss + a.w_tv * tv
        if lowdim:
            loss = loss + 1e-3 * (w_sh ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p_, p0_ in ((m._xyz, x0), (m._scaling, s0), (m._opacity, o0)):  # a non-finite row returns to start
                bad = ~torch.isfinite(p_.data).all(1)
                if bad.any():
                    p_.data[bad] = p0_[bad]
                    nan_rows[0] += int(bad.sum())
            m._xyz.data = x0 + (m._xyz.data - x0).clamp(-lim_x, lim_x)
            m._scaling.data = s0 + (m._scaling.data - s0).clamp(-lim_s, lim_s)
            m._opacity.data = o0 + (m._opacity.data - o0).clamp(-lim_o, lim_o)
        losses.append(float(l1))
        if it % 100 == 0:
            C.log(f"it {it}: L1 {np.mean(losses[-100:]):.4f}")
    C.write_video(replay, os.path.join(a.out, "fit_replay.mp4"), fps=4)
    if lowdim:
        with torch.no_grad():
            dc, sh = colour_dc()
            m._features_dc = torch.nn.Parameter(dc.detach())
            np.save(os.path.join(a.out, "gain_sh.npy"), w_sh.detach().cpu().numpy())
            if light:
                ks, ka = torch.nn.functional.softplus(kk).tolist()
                C.json_dump({"sun_elevation_deg": math.degrees(float(ang[0])), "sun_azimuth_deg":
                             math.degrees(float(ang[1])) % 360, "k_sun": ks, "k_amb": ka,
                             "sun_dir_world": sun_dir(ang).cpu().numpy()}, os.path.join(a.out, "light.json"))
                C.log(f"light: elevation {math.degrees(float(ang[0])):.1f}, azimuth "
                      f"{math.degrees(float(ang[1])) % 360:.1f}, k_sun {ks:.3f}, k_amb {ka:.3f}")
            else:
                np.save(os.path.join(a.out, "shadow_grid.npy"), torch.sigmoid(grid).detach().cpu().numpy()[0, 0])
                C.save_png(os.path.join(a.out, "shadow_map.png"),
                           C.to_u8(1 - torch.sigmoid(grid).detach().cpu().numpy()[0, 0][::-1]))
    gf = C.gw_dict(m)
    C.write_gs_ply(os.path.join(a.out, "composite_fit.ply"), gf)
    # final per-view agreement with the targets inside E (advisory)
    stats = []
    for v in views:
        r = C.render(m, v["cam"])["rgb"].permute(1, 2, 0).cpu().numpy()
        stats.append({"name": v["name"], "gate_db": v["gate_db"], "used": bool(v["ok"]), "E_frac": v["E_frac"],
                      "psnr_E_start": psnr(v["r0"], v["Q"], v["E"]), "psnr_E_fit": psnr(r, v["Q"], v["E"]),
                      "psnr_out_vs_start": psnr(r, v["r0"], ~v["E"])})
    dx = (m._xyz.detach() - x0).norm(dim=1)[obj_t].cpu().numpy()
    C.json_dump({"views": stats, "n_train_rows": int(train.sum()), "n_band": int(bnd.sum()), "n_object": int(n_obj),
                 "obj_dx_mean_over_height": float(dx.mean() / Ht), "nan_row_resets": nan_rows[0], "loss_last100": float(np.mean(losses[-100:])),
                 "args": vars(a)}, os.path.join(a.out, "fit.json"))
    C.log("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", required=True)
    ap.add_argument("--base_ply", required=True)
    ap.add_argument("--cams", required=True)
    ap.add_argument("--kind", default="views", choices=["views", "orbit"])
    ap.add_argument("--frames", default="")
    ap.add_argument("--aux", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--feather", type=float, default=2.0)
    ap.add_argument("--shadow_radius", type=float, default=2.0)
    ap.add_argument("--gate_db", type=float, default=22.0)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--record_every", type=int, default=75)
    ap.add_argument("--lr_dc", type=float, default=0.005)
    ap.add_argument("--lr_xyz", type=float, default=0.00005)
    ap.add_argument("--lr_scale", type=float, default=0.0002)
    ap.add_argument("--lr_opa", type=float, default=0.001)
    ap.add_argument("--trust_xyz", type=float, default=0.004)
    ap.add_argument("--trust_scale", type=float, default=1.08)
    ap.add_argument("--trust_opa", type=float, default=0.25)
    ap.add_argument("--colour_model", choices=["lowdim", "light", "free"], default="lowdim")
    ap.add_argument("--freeze_band_geo", type=int, default=1)
    ap.add_argument("--search_views", type=int, default=8)
    ap.add_argument("--targets2", default="", help="second target dir (fit jointly)")
    ap.add_argument("--kind2", default="orbit", choices=["views", "orbit"])
    ap.add_argument("--fix_sun", default=None, help="relight_pb.py pb.json: sun direction = the probe's dominant light")
    ap.add_argument("--min_sun_el", type=float, default=15.0)
    ap.add_argument("--gate_blur", type=float, default=2.0)
    ap.add_argument("--lr_lowdim", type=float, default=0.01)
    ap.add_argument("--grid_res", type=int, default=48)
    ap.add_argument("--w_tv", type=float, default=0.02)
    ap.add_argument("--colour_match", type=int, default=1)
    main(ap.parse_args())
