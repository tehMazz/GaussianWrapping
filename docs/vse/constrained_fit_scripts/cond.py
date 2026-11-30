"""Per-row view conditioning from edited cameras (frustum only, NO occlusion), for key/fan/chain/orig rows."""
import numpy as np, torch, sys, time, math
torch.set_num_threads(1)
t0 = time.time()
S = sys.argv[1]
C = np.load(S + "/cams.npz")
names = list(C["names"]); W = C["w2c"]
fx, fy = math.tan(float(C["fovx"]) / 2), math.tan(float(C["fovy"]) / 2)
res = np.load(S + "/rows.npy", allow_pickle=True).item()
sets = {"fan": [i for i, n in enumerate(names) if not n.startswith("C1")], "chain": list(range(len(names)))}
Wt = torch.tensor(W, dtype=torch.float64)
Rw, tw = Wt[:, :3, :3], Wt[:, :3, 3]
cen = -(Rw.transpose(1, 2) @ tw[:, :, None])[:, :, 0]           # (V,3)
TW = torch.tensor(C["train_w2c"], dtype=torch.float64); TR, Tt = TW[:, :3, :3], TW[:, :3, 3]
tfx = torch.tan(torch.tensor(C["train_fovx"]) / 2); tfy = torch.tan(torch.tensor(C["train_fovy"]) / 2)
k0 = names.index("K0")
def vis(x, Rm, t, ax, ay):
    pc = torch.einsum("vij,nj->nvi", Rm, x) + t[None]
    z = pc[..., 2]
    return (z > 0.05) & ((pc[..., 0] / z).abs() <= ax) & ((pc[..., 1] / z).abs() <= ay), z
out = {}
for st in [sys.argv[2]]:
    x_all = torch.tensor(res[st]["xyz"], dtype=torch.float64)
    long_all = torch.tensor(res[st]["long"], dtype=torch.float64)
    N = len(x_all)
    if st == "orig":
        k = res["key"]; need = np.zeros(N, bool); need[k["oid"][(k["label"] == 0) & ~k["lg"]] - 1] = True
    else:
        need = ~res[st]["lg"]
    need_t = torch.tensor(need)
    cnt_f = np.zeros(N, np.int16); cnt_c = np.zeros(N, np.int16); ang_f = np.full(N, np.nan, np.float32); ang_c = np.full(N, np.nan, np.float32)
    ink0 = np.zeros(N, bool); ntrain = np.zeros(N, np.int16); cosk0 = np.zeros(N, np.float32); cosmean = np.zeros(N, np.float32)
    depth_k0 = np.zeros(N, np.float32)
    B = 20000
    for b in range(0, N, B):
        x = x_all[b:b + B]
        v, z = vis(x, Rw, tw, fx, fy)                                   # (n,V)
        d = cen[None] - x[:, None]                                       # (n,V,3) rays point->cam
        d = d / d.norm(dim=-1, keepdim=True)
        nb = need_t[b:b + B]
        df = d[nb].float(); vn = v[nb]
        G = torch.einsum("nvi,nwi->nvw", df, df)                         # cos between rays at the point
        for key, idx, cnt, ang in [("fan", sets["fan"], cnt_f, ang_f), ("chain", sets["chain"], cnt_c, ang_c)]:
            vi = v[:, idx]; cnt[b:b + B] = vi.sum(1).numpy()
            vin = vn[:, idx]; Gi = G[:, idx][:, :, idx]
            pair = vin[:, :, None] & vin[:, None, :]
            mn = torch.where(pair, Gi, torch.ones_like(Gi)).flatten(1).min(1).values
            tmp = np.full(len(x), np.nan, np.float32); tmp[nb.numpy()] = torch.rad2deg(torch.acos(mn.clamp(-1, 1))).numpy()
            ang[b:b + B] = tmp
        ink0[b:b + B] = v[:, k0].numpy(); depth_k0[b:b + B] = z[:, k0].numpy()
        la = long_all[b:b + B]
        cosk0[b:b + B] = (la * d[:, k0]).sum(-1).abs().numpy()
        vf = v[:, sets["fan"]].double()
        md = (d[:, sets["fan"]] * vf[..., None]).sum(1); md = md / md.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cosmean[b:b + B] = (la * md).sum(-1).abs().numpy()
        vt, _ = vis(x, TR, Tt, tfx, tfy); ntrain[b:b + B] = vt.sum(1).numpy()
    out[st] = dict(cnt_fan=cnt_f, ang_fan=ang_f, cnt_chain=cnt_c, ang_chain=ang_c, in_k0=ink0, ntrain=ntrain,
                   cos_long_k0=cosk0, cos_long_fanmean=cosmean, z_k0=depth_k0)
    print(st, N, "done", time.time() - t0, flush=True)
np.save(S + f"/cond_{sys.argv[2]}.npy", out[sys.argv[2]], allow_pickle=True)
