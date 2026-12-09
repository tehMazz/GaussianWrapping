"""RL (relighting study, docs/handoff/HANDOFF_RELIGHT.md): agreement weights of a generated clip, and arm comparison.

    # how well do the generated frames agree with each other in 3D? (GW env; GPU optional)
    python gaussian_wrapping/insertion/rl_eval.py weights --clip <clip> --frames <clip>/gen/<name>/frames \
        --out <clip>/gen/<name>/weights
    # numbers table + side-by-side sheets of several fits (CPU)
    python gaussian_wrapping/insertion/rl_eval.py table --clip <clip> --arm "title=<fit dir>" ... --out <dir>

weights: every frame k is compared with frames k - step and k + step, warped into k with the clip's own depth and
cameras (pixels hidden in the neighbour are skipped; a neighbour that rl_fit.py holds out is replaced by the next
frame outwards, so held-out frames never shape a loss weight). diff = mean absolute colour difference, blurred over
the seen pixels only; weight = exp(-(max(diff - floor, 0) / tau)^2), 0.5 where no neighbour sees the pixel. floor =
the same blurred diff of the start renders (--floor <dir of a weights run on <clip>/rgb>): without it the weight is
low on fine texture (the inserted object) even when the clip is perfectly consistent. Writes %05d.npy (float16 HxW),
diff_%05d.npy, weights.jpg and stats.json (agreement_255 = mean diff on the 0-255 scale).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insertion import common as C  # noqa: E402


def neighbours(k, n, step, closed, every=0, phase=0):
    """indices of the frames compared with frame k. every > 0: a neighbour with j % every == phase (held out by
    rl_fit.py) is replaced by the next frame outwards."""
    out = []
    for sgn in (-1, 1):
        j = k + sgn * step
        jj = j % n if closed else j
        if every > 0 and jj % every == phase:
            j += sgn
        if closed:
            out.append(j % n)
        elif 0 <= j < n:
            out.append(j)
    return out


def warp_into(cam_k, z_k, cam_j, z_j, img_j, tol=0.05):
    """img_j (H,W,3 float) seen from camera k through depth z_k -> (warped (H,W,3), valid (H,W) bool). torch."""
    import torch
    import torch.nn.functional as F
    dev = z_k.device
    H, W = z_k.shape
    v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                          torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    x = (u + 0.5 - cam_k["cx"]) / cam_k["fx"] * z_k
    y = (v + 0.5 - cam_k["cy"]) / cam_k["fy"] * z_k
    Xc = torch.stack([x, y, z_k], -1).reshape(-1, 3)
    c2w = torch.tensor(np.linalg.inv(np.asarray(cam_k["w2c"])), dtype=torch.float32, device=dev)
    w2c = torch.tensor(np.asarray(cam_j["w2c"]), dtype=torch.float32, device=dev)
    Xw = Xc @ c2w[:3, :3].T + c2w[:3, 3]
    Xj = Xw @ w2c[:3, :3].T + w2c[:3, 3]
    zj = Xj[:, 2]
    zs = zj.clamp(min=1e-6)
    uj = cam_j["fx"] * Xj[:, 0] / zs + cam_j["cx"]
    vj = cam_j["fy"] * Xj[:, 1] / zs + cam_j["cy"]
    grid = torch.stack([uj / W * 2 - 1, vj / H * 2 - 1], -1).reshape(1, H, W, 2)
    samp = F.grid_sample(img_j.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    zsamp = F.grid_sample(z_j[None, None], grid, mode="nearest", align_corners=False)[0, 0]
    zj = zj.reshape(H, W)
    ok = ((z_k > 0) & (zj > 0.01) & (grid[0, ..., 0].abs() < 1) & (grid[0, ..., 1].abs() < 1) & (zsamp > 0)
          & ((zj - zsamp).abs() < tol * zj))
    return samp, ok


def cmd_weights(a):
    import torch
    from scipy.ndimage import gaussian_filter
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cj = json.load(open(os.path.join(a.clip, "cameras.json")))
    cams, closed = cj["orbit"], cj["closed"]
    n = len(cams)
    W, H = cams[0]["W"], cams[0]["H"]
    T = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
    img = [T(C.load_rgb(os.path.join(a.frames, f"{k:05d}.png"), (W, H)).astype(np.float32) / 255) for k in range(n)]
    dep = [T(np.load(os.path.join(a.clip, "depth", f"{k:05d}.npy")).astype(np.float32)) for k in range(n)]
    os.makedirs(a.out, exist_ok=True)
    stats, tiles = [], []
    for k in range(n):
        acc = torch.zeros(H, W, device=dev)
        cnt = torch.zeros(H, W, device=dev)
        for j in neighbours(k, n, a.step, closed, a.holdout_every, a.holdout_phase):
            wj, ok = warp_into(cams[k], dep[k], cams[j], dep[j], img[j])
            acc += (img[k] - wj).abs().mean(-1) * ok
            cnt += ok
        seen = (cnt > 0).cpu().numpy()
        diff = (acc / cnt.clamp(min=1)).cpu().numpy()
        sv = seen.astype(np.float32)                                    # blur over the seen pixels only
        db = gaussian_filter(diff * sv, a.blur) / np.maximum(gaussian_filter(sv, a.blur), 1e-4)
        np.save(os.path.join(a.out, f"diff_{k:05d}.npy"), db.astype(np.float16))
        if a.floor:
            db = np.maximum(db - np.load(os.path.join(a.floor, f"diff_{k:05d}.npy")).astype(np.float32), 0)
        w = np.exp(-(db / a.tau) ** 2).astype(np.float32)
        w[~seen] = 0.5
        np.save(os.path.join(a.out, f"{k:05d}.npy"), w.astype(np.float16))
        stats.append({"frame": k, "agreement_255": float(diff[seen].mean() * 255) if seen.any() else None,
                      "seen_share": float(seen.mean()), "weight_mean": float(w.mean())})
        if k % max(1, n // 6) == 0 and len(tiles) < 6:
            tiles.append([C.to_u8(img[k].cpu().numpy()), C.to_u8(np.repeat(w[..., None], 3, -1))])
    ag = [s["agreement_255"] for s in stats if s["agreement_255"] is not None]
    C.titled_grid(tiles, ["frame", "agreement weight (white = neighbours agree)"], os.path.join(a.out, "weights.jpg"),
                  width=360, row_titles=[f"{k:05d}" for k in range(0, n, max(1, n // 6))][:len(tiles)])
    C.json_dump({"frames_dir": os.path.abspath(a.frames), "step": a.step, "tau": a.tau, "floor": a.floor,
                 "agreement_255": float(np.mean(ag)) if ag else None,
                 "weight_mean": float(np.mean([s["weight_mean"] for s in stats])), "per_frame": stats},
                os.path.join(a.out, "stats.json"))
    C.log(f"weights {a.out}: agreement {np.mean(ag):.2f} / 255, mean weight "
          f"{np.mean([s['weight_mean'] for s in stats]):.3f}")


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def accepted_held_out(fj, key):
    """(mean of `key` over the held-out frames whose generated frame passed the gate, how many held-out frames were
    rejected). Works on fit.json files written before rl_fit.py stored gate_ok."""
    A = fj["args"]
    thr = A["gate_ecorr"] if A["mode"] == "B" else A["gate_db"]
    held = [f for f in fj["frames"] if f["held_out"]]
    ok = [f for f in held if f.get("gate_ok", f["gate"] >= thr)]
    vals = [f[key] for f in ok if f.get(key) is not None]
    return (float(np.mean(vals)) if vals else None), len(held) - len(ok)


def cmd_table(a):
    arms = [v.split("=", 1) for v in a.arm]
    rows, fits = [], {}
    for title, d in arms:
        fj = json.load(open(os.path.join(d, "fit.json")))
        fits[title] = (d, fj)
        s = fj["summary"]
        ho = s["held_out"] if s["frames_held_out"] else s["supervised"]
        share_ok, held_rej = accepted_held_out(fj, "local_light_share")
        rows.append({"arm": title, "mode": s["mode"], "frames": s["frames_supervised"], "held": s["frames_held_out"],
                     "held_rejected": held_rej, "local_share_accepted": share_ok,
                     "edge_fit_target": ho.get("edge_corr_fit_vs_target"),
                     "dropped": s["frames_dropped"], "sup_lpips_start": s["supervised"]["lpips_start"],
                     "sup_lpips_fit": s["supervised"]["lpips_fit"], "held_lpips_start": ho["lpips_start"],
                     "held_lpips_fit": ho["lpips_fit"], "held_tone_transfer": ho["tone_transfer"],
                     "edge_corr": ho["edge_corr_fit_vs_start"], "depth_drift": ho["depth_drift"],
                     "local_gen": ho.get("local_light_gen_255"), "local_target": ho.get("local_light_255"),
                     "local_share": ho.get("local_light_share"),
                     "at_bound_xyz": s["rows_at_trust_bound"]["xyz"], "unrelit_share": s["unrelit_share_of_seen_rows"],
                     "code_gain": (None if not s["frame_code"] else
                                   [s["frame_code"]["gain_min"], s["frame_code"]["gain_max"]]),
                     "outside_change_255": s["outside_change_255"], "it_per_s": s["it_per_s"]})
    os.makedirs(a.out, exist_ok=True)
    C.json_dump(rows, os.path.join(a.out, "table.json"))
    head = ["arm", "frames fitted / held out (of these rejected) / rejected in all",
            "LPIPS to target, fitted frames (start -> fit)",
            "LPIPS to target, held-out frames (start -> fit)", "share of the tone shift reached (held out)",
            "local light in the generated frames / in the fit target (0-255)",
            "share of the target's local light reached: all held-out frames / accepted ones only",
            "edge match: fit vs start / fit vs target", "depth drift", "rows at position bound", "rows left unrelit",
            "frame-code gain range", "change outside region (0-255)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cg = "-" if r["code_gain"] is None else f"{r['code_gain'][0]:.3f} to {r['code_gain'][1]:.3f}"
        lines.append("| " + " | ".join([
            r["arm"], f"{r['frames']} / {r['held']} ({r['held_rejected']}) / {r['dropped']}",
            f"{fmt(r['sup_lpips_start'])} -> {fmt(r['sup_lpips_fit'])}",
            f"{fmt(r['held_lpips_start'])} -> {fmt(r['held_lpips_fit'])}", fmt(r["held_tone_transfer"], 2),
            f"{fmt(r['local_gen'], 1)} / {fmt(r['local_target'], 1)}",
            f"{fmt(r['local_share'], 2)} / {fmt(r['local_share_accepted'], 2)}",
            f"{fmt(r['edge_corr'], 2)} / {fmt(r['edge_fit_target'], 2)}", fmt(r["depth_drift"], 4), fmt(r["at_bound_xyz"], 3), fmt(r["unrelit_share"], 3), cg,
            fmt(r["outside_change_255"], 2)]) + " |")
    lines += ["", "Held-out columns use the fitted frames when an arm holds none out (mode A).",
              "Local light: what is left of the relight after the best single colour change is removed (shadows, "
              "pools of light). 0 = the relight is only a global colour change.",
              "The share is relative to the arm's own fit target (second number of the column before it), not to the "
              "generated clip.",
              "Frames: 'rejected' = the generated frame failed the structure check and was not fitted. Rejected "
              "held-out frames still count in every held-out column (the end-to-end number); the 'accepted ones only' "
              "share leaves them out (the fit's own quality).",
              "LPIPS: lower = closer to the arm's own target. Edge match fit vs start: 1 = same structure as the start "
              "render, but it cannot exceed the target's own edge match, so a strong relight lowers it. Fit vs target "
              "is what the fit lost ('-' for fits made before 2026-12-09)."]
    open(os.path.join(a.out, "table.md"), "w").write("\n".join(lines) + "\n")
    # sheets: rows = frames, columns = start | every arm's fit
    d0, f0 = fits[arms[0][0]]
    names = [f["name"] for f in f0["frames"] if f["held_out"]] or [f["name"] for f in f0["frames"]][::16]
    names = names[:: max(1, len(names) // 6)][:6]
    grid = [[C.load_rgb(os.path.join(a.clip, "src", nm + ".png"))]
            + [C.load_rgb(os.path.join(d, "renders", "orbit", nm + ".png")) for _, d in arms] for nm in names]
    C.titled_grid(grid, ["start render"] + [t for t, _ in arms], os.path.join(a.out, "orbit_compare.jpg"), width=320,
                  row_titles=names)
    vd = os.path.join(d0, "renders", "views")
    if a.views_src and os.path.isdir(vd):
        vn = sorted(os.path.splitext(f)[0] for f in os.listdir(vd))
        grid = [[C.load_rgb(os.path.join(a.views_src, nm + ".png"))]
                + [C.load_rgb(os.path.join(d, "renders", "views", nm + ".png")) for _, d in arms] for nm in vn]
        C.titled_grid(grid, ["start render (training view)"] + [t for t, _ in arms],
                      os.path.join(a.out, "views_compare.jpg"), width=320, row_titles=vn)
    print("\n".join(lines))
    C.log("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weights")
    w.add_argument("--clip", required=True)
    w.add_argument("--frames", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--step", type=int, default=4)
    w.add_argument("--tau", type=float, default=0.08)
    w.add_argument("--blur", type=float, default=3.0)
    w.add_argument("--floor", default="", help="weights dir of the start renders: its diff maps are subtracted")
    w.add_argument("--holdout_every", type=int, default=8, help="as rl_fit.py: these frames are never a neighbour")
    w.add_argument("--holdout_phase", type=int, default=4)
    t = sub.add_parser("table")
    t.add_argument("--clip", required=True)
    t.add_argument("--arm", action="append", required=True, help='"title=fit dir"')
    t.add_argument("--out", required=True)
    t.add_argument("--views_src", default="", help="dir of <view>.png start renders of the training views")
    a = ap.parse_args()
    {"weights": cmd_weights, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
