"""FV study eval (docs/vse/fewview_plan.md section 2 metrics) of one finished vse_fewview.py arm run.

    python gaussian_wrapping/fv_eval.py -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \
        --run output/editing/fv/mip360_kitchen/fv0 --key_path output/editing/vace/mip360_kitchen/smoke/path.json
    (GPU; slurm/vse_fewview.sh runs it right after each arm's fit)

Reads the run dir (<run> = <fv_out>/<arm>): split.json, masses.pt, fv_before.pt / fv_after.pt (param_snapshot) and
the fitted model state.pt; renders every camera of the four sets (V_train / V_near / V_unseen-train / test) with
the fitted model AND with G0 and reports, per set, PSNR/SSIM/LPIPS both vs GT and vs the G0 render (preservation
is "vs G0"; dPSNR = PSNR-vs-GT of the arm minus PSNR-vs-GT of G0, per camera), with per-bin (near/mid/far angle)
aggregates. Per-Gaussian drift is stratified by the V_train contribution cmax_train into the buckets High (cmax >=
5 tau) / Med [tau, 5 tau) / Grazing [floor, tau) / Zero (< floor) - the direct replication of the gsplat-multiview
mechanism (expect Grazing to dominate unseen damage via opacity). Error attribution on the 5 worst V_unseen
cameras (by dPSNR-vs-G0): per bucket, revert that bucket's rows to their pre-fit values and measure how much
PSNR-vs-G0 the revert recovers - the bucket whose revert recovers the most carries the error.

Outputs: <run>/metrics.json (headline keys per plan section 3: sets.<unseen>.vs_g0.dpsnr_mean/worst and
sets.train.vs_gt.psnr_mean), <run>/report.md (markdown tables), <run>/grid_{train,near,unseen}.jpg (>= --grid_views
views per set, every column titled).
"""
import json
import math
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
import torch

import vse_s1 as s1
import vse_s2 as s2
import vse_s3 as s3
import vse_fewview as fv
import vse_video as vv
from beags.vse_masks import psnr_on

BUCKET_ORDER = ("high", "med", "grazing", "zero")
# param_snapshot key -> GaussianModel attribute (fv_before.pt / fv_after.pt; see vse_fewview.param_snapshot)
SNAP_ATTRS = {"xyz": "_xyz", "scaling": "_scaling", "opacity": "_opacity",
              "f_dc": "_features_dc", "f_rest": "_features_rest", "rotation": "_rotation"}


def log(msg):
    print(f"[fv_eval] {msg}", flush=True)


def add_args(parser):
    s1.add_args(parser)          # model/key/fit flags incl. --grid_width (tile width of the grids)
    parser.add_argument("--run", required=True, help="the arm run dir (<fv_out>/<arm>) holding state.pt etc.")
    parser.add_argument("--fv_bucket_floor", type=float, default=0.0,
                        help="drift buckets: Zero below this; 0 = per signal (cmax: 0.001, w: 0.01 px)")
    parser.add_argument("--fv_bucket_tau", type=float, default=0.0,
                        help="drift buckets: Grazing/Med boundary; 0 = the run's recorded fv_gate_tau, "
                             "else per signal (cmax: 0.1, w: 1.0 px)")
    parser.add_argument("--fv_bucket_signal", choices=["auto", "cmax", "w"], default="auto",
                        help="bucket signal: auto = the run's recorded fv_gate_signal, else w (blend mass in pixels; "
                             "cmax tops out ~0.15 on kitchen, see the 2026-11-27 recalibration)")
    parser.add_argument("--grid_views", type=int, default=5, help="views per set in the grids (>= 5, user rule)")
    parser.add_argument("--grid_cams", default="",
                        help="comma list of image names for an extra grid_worst.jpg; empty = auto (the 5 "
                             "attribution cameras + the 2 worst test cameras by dPSNR-vs-G0)")


def _dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====================================================================== rendering + metrics
@torch.no_grad()
def render_set(ctx, g, cams):
    """{image_name: {"rgb": f16 cpu (3, H, W), "D": f16 cpu (H, W)}} via s2.render_np (depth 0 where A < 0.5)."""
    out = {}
    for cam in cams:
        rgb, D, _ = s2.render_np(cam, g, ctx.pipe)
        out[cam.image_name] = {"rgb": rgb.detach().half().cpu(), "D": D.detach().half().cpu()}
    return out


@torch.no_grad()
def view_metrics(renders, refs, names):
    """Per-camera {"psnr", "ssim", "lpips"} of renders[name]["rgb"] vs refs[name]. psnr: beags.vse_masks.psnr_on;
    ssim: vse_s3.ssim_map(x, y).mean(); lpips: lpipsPyTorch vgg, exactly as gaussian_wrapping/metrics.py."""
    from lpipsPyTorch import lpips
    d = _dev()
    out = {}
    for nm in names:
        x = renders[nm]["rgb"].float().to(d)
        y = refs[nm].float().to(d)
        out[nm] = {"psnr": psnr_on(x, y), "ssim": float(s3.ssim_map(x, y).mean()),
                   "lpips": float(lpips(x[None], y[None], net_type="vgg"))}
    return out


def _agg(per_cam, extra=None):
    ps = [v["psnr"] for v in per_cam.values()]
    blk = {"psnr_mean": round(float(np.mean(ps)), 3), "psnr_min": round(float(np.min(ps)), 3),
           "ssim_mean": round(float(np.mean([v["ssim"] for v in per_cam.values()])), 4),
           "lpips_mean": round(float(np.mean([v["lpips"] for v in per_cam.values()])), 4),
           "per_cam": {nm: {k: round(float(x), 3) for k, x in v.items()} for nm, v in per_cam.items()}}
    if extra:
        blk.update(extra)
    return blk


@torch.no_grad()
def set_block(ctx, g, g0_renders, cams, gts, bins=None, renders=None):
    """vs-GT and vs-G0 metrics of one camera set + per-bin aggregates. renders: {name: {"rgb", "D"}} of the fitted
    model (rendered here when None). dPSNR per camera = PSNR-vs-GT of the arm minus PSNR-vs-GT of G0 (the prior
    studies' preservation number); "vs_g0" similarity metrics say how far the fit pulled the view from G0."""
    names = [c.image_name for c in cams]
    if renders is None:
        renders = render_set(ctx, g, cams)
    vs_gt = view_metrics(renders, gts, names)
    g0_rgb = {nm: g0_renders[nm]["rgb"] for nm in names}
    vs_g0 = view_metrics(renders, g0_rgb, names)
    g0_gt_psnr = {nm: psnr_on(g0_renders[nm]["rgb"].float(), gts[nm].float()) for nm in names}
    dpsnr = {nm: vs_gt[nm]["psnr"] - g0_gt_psnr[nm] for nm in names}
    blk = {"vs_gt": _agg(vs_gt),
           "vs_g0": _agg(vs_g0, extra={"dpsnr_mean": round(float(np.mean(list(dpsnr.values()))), 3),
                                       "dpsnr_worst": round(float(np.min(list(dpsnr.values()))), 3),
                                       "dpsnr_per_cam": {nm: round(float(v), 3) for nm, v in dpsnr.items()}})}
    if bins:
        per_bin = {}
        for b in ("near", "mid", "far"):
            sel = [nm for nm in names if bins.get(nm) == b]
            if not sel:
                continue
            per_bin[b] = {"n": len(sel),
                          "vs_gt_psnr_mean": round(float(np.mean([vs_gt[nm]["psnr"] for nm in sel])), 3),
                          "vs_g0_psnr_mean": round(float(np.mean([vs_g0[nm]["psnr"] for nm in sel])), 3),
                          "dpsnr_mean": round(float(np.mean([dpsnr[nm] for nm in sel])), 3),
                          "dpsnr_worst": round(float(np.min([dpsnr[nm] for nm in sel])), 3)}
        blk["per_bin"] = per_bin
    return blk


# ====================================================================== drift buckets
def bucket_masks(cmax_train, tau, floor):
    """{"high": cmax >= 5 tau, "med": [tau, 5 tau), "grazing": [floor, tau), "zero": < floor} - thresholds tied to
    the gate tau and the update-gate floor; the four masks partition the rows (asserted)."""
    if not 0 < floor < tau:
        raise ValueError(f"need 0 < floor ({floor}) < tau ({tau})")
    c = cmax_train.float()
    m = {"high": c >= 5 * tau, "med": (c >= tau) & (c < 5 * tau),
         "grazing": (c >= floor) & (c < tau), "zero": c < floor}
    assert sum(int(v.sum()) for v in m.values()) == c.shape[0], "buckets are not a partition"
    return m


def drift_table(before, after, buckets):
    """Per bucket: count, mean+max of |dmu| (euclid, xyz), |ds| (per-axis max |d log-scaling|), |dalpha_raw|,
    |dSH0| (|d f_dc| euclid over 3) and |dSH>0| (|d f_rest| / sqrt(K*3)), from the fv_before/fv_after snapshots."""
    n = before["xyz"].shape[0]
    K = max(1, before["f_rest"].shape[1])
    d = {"dmu": (after["xyz"].float() - before["xyz"].float()).norm(dim=1),
         "ds": (after["scaling"].float() - before["scaling"].float()).abs().max(dim=1).values,
         "dalpha_raw": (after["opacity"].float() - before["opacity"].float()).abs().reshape(n),
         "dSH0": (after["f_dc"].float() - before["f_dc"].float()).reshape(n, -1).norm(dim=1),
         "dSH>0": (after["f_rest"].float() - before["f_rest"].float()).reshape(n, -1).norm(dim=1)
                  / math.sqrt(K * 3)}
    out = {}
    for name, mask in buckets.items():
        mask = mask.cpu()
        row = {"count": int(mask.sum())}
        for k, v in d.items():
            sel = v[mask]
            row[k] = ({"mean": round(float(sel.mean()), 6), "max": round(float(sel.max()), 6)}
                      if sel.numel() else {"mean": 0.0, "max": 0.0})
        out[name] = row
    return out


# ====================================================================== attribution
@torch.no_grad()
def attribution(ctx, g, before, buckets, worst, g0_renders, gts):
    """For each of the 5 worst V_unseen cameras (by dPSNR-vs-G0) and each bucket: a hybrid model (s1._new_model on
    G0's class params) where the bucket's rows take the BEFORE (pre-fit) values and every other row the AFTER
    (fitted) values; render the camera and report psnr_vs_g0 (hybrid vs the G0 render) and recovery_db =
    psnr_hybrid - psnr_after. The bucket whose revert recovers the most carries the error."""
    dev = ctx.g0._xyz.device
    base = {attr: getattr(g, attr).detach() for attr in s1._attrs(ctx.g0)}   # AFTER values (the fitted model)
    out = []
    for cam, ang, dp in worst:
        nm = cam.image_name
        g0_rgb = g0_renders[nm]["rgb"].float()
        after_rgb = s2.render_np(cam, g, ctx.pipe)[0].float().cpu()
        psnr_after = psnr_on(after_rgb, g0_rgb)
        rec = {"cam": nm, "angle_deg": round(float(ang), 2), "dpsnr_vs_g0": round(float(dp), 3),
               "psnr_after_vs_g0": round(float(psnr_after), 3), "psnr_vs_g0": {}, "recovery_db": {}}
        for bname, mask in buckets.items():
            mask = mask.to(dev)
            tensors = {k: v.clone() for k, v in base.items()}
            for snap_k, attr in SNAP_ATTRS.items():
                if attr in tensors:
                    tensors[attr][mask] = before[snap_k].to(dev)[mask].to(tensors[attr].dtype)
            hy = s1._new_model(ctx.g0, tensors, g.filter_3D)
            p = psnr_on(s2.render_np(cam, hy, ctx.pipe)[0].float().cpu(), g0_rgb)
            rec["psnr_vs_g0"][bname] = round(float(p), 3)
            rec["recovery_db"][bname] = round(float(p - psnr_after), 3)
            del hy, tensors
        out.append(rec)
        log(f"attribution {nm} ({ang:.0f} deg, dPSNR {dp:+.2f} dB): " +
            ", ".join(f"{b} {rec['recovery_db'][b]:+.2f}" for b in BUCKET_ORDER if b in rec["recovery_db"]))
    return out


# ====================================================================== report
def _md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def write_report(run, metrics):
    """<run>/metrics.json + <run>/report.md (markdown tables: headline, per-bin, drift, attribution)."""
    with open(run("metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1, sort_keys=True)
    arm = metrics["arm"]
    lines = [f"# FV eval: arm {arm}", "",
             f"{metrics.get('iters')} iterations; buckets tau {metrics['buckets']['tau']} floor "
             f"{metrics['buckets']['floor']}; dPSNR = PSNR-vs-GT of the arm minus PSNR-vs-GT of G0 per camera "
             f"(preservation; plan section 3 ranks sets.unseen_*.vs_g0.dpsnr_mean/worst and "
             f"sets.train.vs_gt.psnr_mean).", "", "## Headline (per view set)", ""]
    rows = []
    for sname, blk in metrics["sets"].items():
        rows.append([sname, blk["vs_gt"]["psnr_mean"], blk["vs_gt"]["psnr_min"],
                     blk["vs_g0"]["dpsnr_mean"], blk["vs_g0"]["dpsnr_worst"],
                     blk["vs_gt"]["ssim_mean"], blk["vs_gt"]["lpips_mean"]])
    lines += [_md_table(["set", "PSNR vs GT (mean)", "PSNR vs GT (min)", "dPSNR vs G0 (mean)",
                         "dPSNR vs G0 (worst)", "SSIM vs GT", "LPIPS vs GT"], rows), "",
              "## Per angle bin (near < 25 deg, mid < 45, far >= 45)", ""]
    rows = []
    for sname, blk in metrics["sets"].items():
        for b, pb in blk.get("per_bin", {}).items():
            rows.append([sname, b, pb["n"], pb["vs_gt_psnr_mean"], pb["dpsnr_mean"], pb["dpsnr_worst"]])
    lines += [_md_table(["set", "bin", "cams", "PSNR vs GT", "dPSNR mean", "dPSNR worst"], rows), "",
              "## Per-Gaussian drift by V_train contribution bucket", ""]
    rows = []
    for b in BUCKET_ORDER:
        r = metrics["drift"][b]
        rows.append([b, r["count"]] + [f"{r[k]['mean']:.2e} / {r[k]['max']:.2e}"
                                       for k in ("dmu", "ds", "dalpha_raw", "dSH0", "dSH>0")])
    lines += [_md_table(["bucket", "rows", "|dmu| mean/max", "|ds| mean/max", "|dalpha_raw| mean/max",
                         "|dSH0| mean/max", "|dSH>0| mean/max"], rows), "",
              "## Error attribution (5 worst V_unseen cameras; recovery_db = PSNR-vs-G0 gained by reverting "
              "the bucket to its pre-fit values)", ""]
    rows = []
    for rec in metrics["attribution"]:
        rows.append([rec["cam"], rec["angle_deg"], rec["dpsnr_vs_g0"]] +
                    [rec["recovery_db"].get(b, "") for b in BUCKET_ORDER])
    lines += [_md_table(["camera", "angle (deg)", "dPSNR vs G0"] + [f"revert {b}" for b in BUCKET_ORDER], rows)]
    for extra in ("gate", "frozen"):
        if metrics.get(extra):
            lines += ["", f"## {extra}", "", "```json", json.dumps(metrics[extra], indent=1), "```"]
    with open(run("report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"metrics.json + report.md -> {run.root}")


# ====================================================================== grids
def _spread(names, angles_deg, k):
    """k names spread evenly over angle (np.linspace + unique on the rounded indices, the spread_views rule)."""
    order = sorted(names, key=lambda nm: angles_deg[nm])
    if len(order) <= k:
        return order
    idx = np.unique(np.linspace(0, len(order) - 1, k).round().astype(int))
    return [order[i] for i in idx]


@torch.no_grad()
def grids(ctx, run, g, g0_renders, gts, split, renders=None, arm="", n_views=5, tile_w=360, worst_cams=None):
    """<run>/grid_{train,near,unseen}.jpg: >= n_views views per set spread by angle; one row per view, columns
    composed with vse_video.compose, every column titled (user rule). Depth tiles via s1._pil_cmap with the G0
    2-98% depth range of that view (red = near). worst_cams: image names for an extra grid_worst.jpg, rendered
    exactly in the given order (the G1 gate's visual check of the worst cameras)."""
    a = ctx.args
    titles = ["GT photo", "G0 render (before fit)", f"{arm} render (after fit)",
              "|arm - G0| x5 (where the fit changed this view)", "depth G0 (red = near)", f"depth {arm}"]
    by_name = {c.image_name: c for c in list(ctx.train) + list(ctx.test)}
    sets = {"train": split["train"], "near": split["near"], "unseen": split["unseen_train"] + split["test"]}
    if worst_cams:
        sets["worst"] = [nm for nm in worst_cams if nm in by_name]
    for sname, names in sets.items():
        picked = names if sname == "worst" else _spread(names, split["angles_deg"], max(5, int(n_views)))
        rows, labels = [], []
        for nm in picked:
            rr = renders[nm] if renders else render_set(ctx, g, [by_name[nm]])[nm]
            rgb, D = rr["rgb"].float(), rr["D"].float()
            g0_rgb, D0 = g0_renders[nm]["rgb"].float(), g0_renders[nm]["D"].float()
            err = ((rgb - g0_rgb).abs() * 5).clamp(0, 1)
            v0 = D0[D0 > 0]
            lo, hi = (float(torch.quantile(v0, 0.02)), float(torch.quantile(v0, 0.98))) if v0.numel() else (0.0, 1.0)
            tiles = [vv.to_pil(gts[nm]), vv.to_pil(g0_rgb), vv.to_pil(rgb), vv.to_pil(err),
                     s1._pil_cmap(D0, lo, hi, valid=D0 > 0), s1._pil_cmap(D, lo, hi, valid=D > 0)]
            rows.append([vv.fit_w(t, tile_w) for t in tiles])
            labels.append(f"{nm} ({split['angles_deg'][nm]:.0f} deg)")
        canvas = vv.compose(rows, titles, f"FV {arm}: {sname} set, {len(rows)} views sorted by angle to K0; "
                                          f"bins near < {split['bin_edges_deg'][0]:.0f}, mid < "
                                          f"{split['bin_edges_deg'][1]:.0f}, far >= that (deg)", row_labels=labels)
        canvas.save(run(f"grid_{sname}.jpg"), quality=92)
        log(f"grid_{sname}.jpg: {len(rows)} views")


# ====================================================================== main
def main():
    from beags.common import parse_args
    dataset, pipe, opt, args = parse_args("FV eval", add_args)
    t0 = time.time()
    run = s2.Run(args.run)
    split = json.load(open(run("split.json")))
    masses = torch.load(run("masses.pt"), map_location="cpu", weights_only=False)
    before = torch.load(run("fv_before.pt"), map_location="cpu", weights_only=False)
    after = torch.load(run("fv_after.pt"), map_location="cpu", weights_only=False)
    rec = json.load(open(run("args", "fv.json"))) if os.path.exists(run("args", "fv.json")) else {}

    ctx = fv.make_fv_ctx(dataset, pipe, opt, args)
    g, anc, st = s2.load_state(ctx, run("state.pt"))
    arm = st["meta"].get("arm") or rec.get("fv_arm") or os.path.basename(os.path.normpath(args.run))
    fv_sh = st["meta"].get("fv_sh") or rec.get("fv_sh") or "free"
    eval_sh_degree = None
    if fv_sh == "dc_render":
        # the arm fitted at SH degree 0 (vse_fewview restores the full degree before save_state): evaluating at
        # the restored degree would measure the arc-mean f_rest offset the degree-0 fit baked into f_dc, not the
        # SH-control effect, so the arm AND G0 (and the attribution hybrids, which copy ctx.g0's degree via
        # s1._new_model) all render at degree 0 here
        eval_sh_degree = 0
        g.active_sh_degree = 0
        ctx.g0.active_sh_degree = 0
        log("fv_sh dc_render: evaluating the arm and G0 at SH degree 0 (the degree the fit optimised)")
    n = g._xyz.shape[0]
    if not (n == before["xyz"].shape[0] == after["xyz"].shape[0] == masses["n"]):
        raise RuntimeError(f"row counts differ: model {n}, before {before['xyz'].shape[0]}, "
                           f"after {after['xyz'].shape[0]}, masses {masses['n']}")
    sig = args.fv_bucket_signal if args.fv_bucket_signal != "auto" else (rec.get("fv_gate_signal") or "w")
    tau = float(args.fv_bucket_tau) or float(rec.get("fv_gate_tau") or 0.0) or (0.1 if sig == "cmax" else 1.0)
    floor = float(args.fv_bucket_floor) or (0.001 if sig == "cmax" else 0.01)
    log(f"arm {arm}: {n} rows, bucket signal {sig}, tau {tau}, floor {floor}")

    by_name = {c.image_name: c for c in list(ctx.train) + list(ctx.test)}
    sets = {"train": split["train"], "near": split["near"],
            "unseen_train": split["unseen_train"], "test": split["test"]}
    all_names = [nm for names in sets.values() for nm in names]
    all_cams = [by_name[nm] for nm in all_names]
    gts = {nm: by_name[nm].original_image.float().cpu() for nm in all_names}
    t = time.time()
    g0_renders = render_set(ctx, ctx.g0, all_cams)
    renders = render_set(ctx, g, all_cams)
    log(f"{len(all_cams)} cameras rendered with G0 and {arm}, {time.time() - t:.1f} s")

    metrics = {"arm": arm, "iters": st["meta"].get("iters"), "eval_sh_degree": eval_sh_degree, "sets": {}}
    for sname, names in sets.items():
        cams = [by_name[nm] for nm in names]
        metrics["sets"][sname] = set_block(ctx, g, g0_renders, cams, gts,
                                           bins=None if sname == "train" else split["bins"], renders=renders)
        blk = metrics["sets"][sname]
        log(f"{sname}: PSNR-vs-GT {blk['vs_gt']['psnr_mean']:.2f} dB, dPSNR-vs-G0 "
            f"{blk['vs_g0']['dpsnr_mean']:+.2f} mean / {blk['vs_g0']['dpsnr_worst']:+.2f} worst")

    buckets = bucket_masks(masses["w_train" if sig == "w" else "cmax_train"], tau, floor)
    metrics["buckets"] = {"signal": sig, "tau": tau, "floor": floor,
                          "counts": {b: int(m.sum()) for b, m in buckets.items()}}
    metrics["drift"] = drift_table(before, after, buckets)

    # 5 worst V_unseen cameras by dPSNR-vs-G0 (unseen training cameras + test cameras)
    pool = []
    for sname in ("unseen_train", "test"):
        for nm, dp in metrics["sets"][sname]["vs_g0"]["dpsnr_per_cam"].items():
            pool.append((by_name[nm], split["angles_deg"][nm], dp))
    worst = sorted(pool, key=lambda x: x[2])[:5]
    metrics["attribution"] = attribution(ctx, g, before, buckets, worst, g0_renders, gts)

    for extra, fname in (("gate", "gate.pt"), ("frozen", "frozen.pt")):
        metrics[extra] = None
        if os.path.exists(run(fname)):
            d = torch.load(run(fname), map_location="cpu", weights_only=False)
            metrics[extra] = {k: (v if isinstance(v, str) else float(v) if not torch.is_tensor(v)
                                  else int(v.sum()) if v.dtype == torch.bool
                                  else float(v.float().mean())) for k, v in d.items()}
    write_report(run, metrics)
    if args.grid_cams:
        worst_cams = [nm.strip() for nm in args.grid_cams.split(",") if nm.strip()]
    else:
        test_worst = sorted(metrics["sets"]["test"]["vs_g0"]["dpsnr_per_cam"].items(), key=lambda kv: kv[1])[:2]
        worst_cams = [c.image_name for c, _, _ in worst] + [nm for nm, _ in test_worst]
    grids(ctx, run, g, g0_renders, gts, split, renders=renders, arm=arm, n_views=args.grid_views,
          tile_w=args.grid_width, worst_cams=worst_cams)
    log(f"done in {time.time() - t0:.0f} s -> {run.root}")


if __name__ == "__main__":
    main()
