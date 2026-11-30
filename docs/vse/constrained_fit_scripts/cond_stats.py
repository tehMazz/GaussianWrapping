"""CPU: per-row anisotropy by origin class + edited-view conditioning (angular spread) on S2 key / S3 fan / chain states."""
import json, math, os, sys, glob
import numpy as np, torch
R = "/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/output"
RUN = f"{R}/vse/mip360_kitchen/s3/x1/render_x0eval"
S2 = f"{R}/vse/mip360_kitchen/s2/depth_warp"
torch.set_num_threads(8)
P = json.load(open(f"{R}/vace/mip360_kitchen/smoke/path.json"))
fovx, fovy, W, H = P["fovx"], P["fovy"], P["width"], P["height"]
fx, fy = W / (2 * math.tan(fovx / 2)), H / (2 * math.tan(fovy / 2))
ACC = list(range(1, 62, 4))

def view(w2c):
    w2c = torch.tensor(np.asarray(w2c), dtype=torch.float32)
    Rm = w2c[:3, :3].T.contiguous(); t = w2c[:3, 3].clone()
    return Rm, t, -t @ Rm.T

def views_of(stage):
    out = [("K0", P["frames"][0]["w2c"], np.load(f"{S2}/prep/key_D0.npy"))]
    arcs = {"H+": f"{S2}/arc", "H-": f"{RUN}/arcs/H-", "U": f"{RUN}/arcs/U"}
    if stage == "chain":
        arcs["C1"] = f"{RUN}/arcs/C1"
    for n, d in arcs.items():
        cams = json.load(open(f"{d}/cams.json"))["frames"]
        acc = [it["frame"] for it in json.load(open(f"{RUN}/targets/{n}/index.json"))["targets"]]
        for k in acc:
            out.append((f"{n}/{k}", cams[k]["w2c"], np.load(f"{d}/D0/{k:05d}.npy")))
    return out

def load(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    T, ex = st["tensors"], st["extras"]
    s = torch.exp(T["_scaling"].float())
    f3 = st["filter_3D"].float().reshape(-1, 1)
    s_eff = torch.sqrt(s ** 2 + f3 ** 2)
    return T["_xyz"].float(), s, s_eff, torch.sigmoid(T["_opacity"].float()[:, 0]), ex

def classes(ex, stage):
    oid = ex["vg_orig_id"]; born = ex["vse_born_it"]; lg = ex["vse_locked_geom"].bool()
    c = {}
    c["orig_locked"] = (oid > 0) & lg
    c["orig_free"] = (oid > 0) & ~lg
    if stage == "key":
        c["key_born"] = (oid == 0) & (born >= 0)
    elif stage == "fan":
        c["key_born"] = (oid == 0) & (born == -2)
        c["fan_born"] = (oid == 0) & (born >= 0)
    else:
        c["earlier_born(key+fan)"] = (oid == 0) & (born == -2)
        c["chain_born"] = (oid == 0) & (born >= 0)
    c["new_locked"] = (oid == 0) & lg
    return c

def cond(xyz, vs, tol=0.03):
    """per row: n edited views whose D0 surface it sits on (|z - D0| <= tol z) and angular spread (deg) of those."""
    n = xyz.shape[0]
    cnt = torch.zeros(n, dtype=torch.int32)
    dsum = torch.zeros(n, 3)
    dirs = []
    for name, w2c, D0 in vs:
        Rm, t, C = view(w2c)
        p = xyz @ Rm + t
        z = p[:, 2]; zc = z.clamp_min(1e-6)
        col = torch.floor(p[:, 0] / zc * fx + W / 2).long(); row = torch.floor(p[:, 1] / zc * fy + H / 2).long()
        ins = (z > 1e-3) & (col >= 0) & (col < W) & (row >= 0) & (row < H)
        D = torch.from_numpy(D0).float().reshape(-1)
        d = torch.zeros(n); idx = (row.clamp(0, H - 1) * W + col.clamp(0, W - 1))
        d = D[idx]
        vis = ins & (d > 0) & ((z - d).abs() <= tol * z + 0.08)
        u = torch.nn.functional.normalize(C[None] - xyz, dim=1)
        cnt += vis.int()
        dsum += u * vis[:, None]
        dirs.append((u, vis))
    mean = torch.nn.functional.normalize(dsum, dim=1)
    half = torch.zeros(n)
    for u, vis in dirs:
        a = torch.rad2deg(torch.acos((u * mean).sum(1).clamp(-1, 1)))
        half = torch.where(vis, torch.maximum(half, a), half)
    return cnt, 2 * half   # spread ~ 2 x max angle to the mean ray

def q(x, ps=(50, 90, 99)):
    if x.numel() == 0: return None
    x = x.float()
    if x.numel() > 2_000_000: x = x[torch.randperm(x.numel())[:2_000_000]]
    return [round(float(torch.quantile(x, p / 100)), 2) for p in ps]

res = {}
for stage, path in [("key", f"{S2}/key/state.pt"), ("fan", f"{RUN}/fan_fit/state.pt"), ("chain", f"{RUN}/chain_fit/state.pt")]:
    xyz, s, se, op, ex = load(path)
    ss, _ = se.sort(1)
    an = ss[:, 2] / ss[:, 1].clamp_min(1e-9)      # longest / middle (needle-ness)
    flat = ss[:, 1] / ss[:, 0].clamp_min(1e-9)
    vs = views_of(stage if stage != "key" else "key")[:1] if stage == "key" else views_of(stage)
    cnt, spread = cond(xyz, vs)
    out = {"rows": int(xyz.shape[0]), "edited_views": len(vs)}
    for cname, m in classes(ex, stage).items():
        if not bool(m.any()):
            out[cname] = {"n": 0}; continue
        smax = ss[m, 2]
        needle = (an[m] > 6) & (op[m] > 0.2)
        e = {"n": int(m.sum()), "long/mid p50,90,99": q(an[m]), "share long/mid>6 & op>0.2": round(float(needle.float().mean()), 4),
             "smax p50,90,99": q(smax), "opacity p50": q(op[m], (50,)),
             "n_edited_views_on_surface p50,90": q(cnt[m].float(), (50, 90)),
             "share seen by 0 edited views": round(float((cnt[m] == 0).float().mean()), 3)}
        if stage != "key":
            sv = m & (cnt >= 2)
            e["spread_deg p10,50,90 (rows seen by >=2)"] = q(spread[sv], (10, 50, 90))
            e["share spread<10deg among seen>=1"] = round(float(((spread < 10) & (cnt >= 1))[m].float().sum() / max(int((m & (cnt >= 1)).sum()), 1)), 3)
            # needle share split by conditioning
            lo = m & (cnt >= 1) & (spread < 10); hi = m & (cnt >= 1) & (spread >= 10)
            e["needle share | spread<10"] = round(float(((an > 6) & (op > 0.2))[lo].float().mean()), 4) if lo.any() else None
            e["needle share | spread>=10"] = round(float(((an > 6) & (op > 0.2))[hi].float().mean()), 4) if hi.any() else None
            e["needle share | 0 views"] = round(float(((an > 6) & (op > 0.2))[m & (cnt == 0)].float().mean()), 4) if (m & (cnt == 0)).any() else None
        out[cname] = e
    res[stage] = out
    print(stage, json.dumps(out, indent=1), flush=True)
json.dump(res, open(os.path.join(os.path.dirname(__file__), "cond_stats.json"), "w"), indent=1)
