import sys
p = sys.argv[1]; s = open(p).read()
rep = [("torch.set_num_threads(2)", "torch.set_num_threads(1)"),
 ('for st in ["orig", "key", "fan", "chain"]:', 'for st in [sys.argv[2]]:'),
 ('np.save(S + "/cond.npy", out, allow_pickle=True)', 'np.save(S + f"/cond_{sys.argv[2]}.npy", out[sys.argv[2]], allow_pickle=True)'),
 ('''    N = len(x_all)\n''', '''    N = len(x_all)
    if st == "orig":
        k = res["key"]; need = np.zeros(N, bool); need[k["oid"][(k["label"] == 0) & ~k["lg"]] - 1] = True
    else:
        need = ~res[st]["lg"]
    need_t = torch.tensor(need)
'''),
 ('''        G = torch.einsum("nvi,nwi->nvw", d, d)                           # cos between rays at the point
        for key, idx, cnt, ang in [("fan", sets["fan"], cnt_f, ang_f), ("chain", sets["chain"], cnt_c, ang_c)]:
            vi = v[:, idx]; Gi = G[:, idx][:, :, idx]
            pair = vi[:, :, None] & vi[:, None, :]
            mn = torch.where(pair, Gi, torch.ones_like(Gi)).flatten(1).min(1).values
            cnt[b:b + B] = vi.sum(1).numpy(); ang[b:b + B] = torch.rad2deg(torch.acos(mn.clamp(-1, 1))).numpy()''',
'''        nb = need_t[b:b + B]
        df = d[nb].float(); vn = v[nb]
        G = torch.einsum("nvi,nwi->nvw", df, df)                         # cos between rays at the point
        for key, idx, cnt, ang in [("fan", sets["fan"], cnt_f, ang_f), ("chain", sets["chain"], cnt_c, ang_c)]:
            vi = v[:, idx]; cnt[b:b + B] = vi.sum(1).numpy()
            vin = vn[:, idx]; Gi = G[:, idx][:, :, idx]
            pair = vin[:, :, None] & vin[:, None, :]
            mn = torch.where(pair, Gi, torch.ones_like(Gi)).flatten(1).min(1).values
            tmp = np.full(len(x), np.nan, np.float32); tmp[nb.numpy()] = torch.rad2deg(torch.acos(mn.clamp(-1, 1))).numpy()
            ang[b:b + B] = tmp'''),
 ("ang_f = np.zeros(N, np.float32)", "ang_f = np.full(N, np.nan, np.float32)"),
 ("ang_c = np.zeros(N, np.float32)", "ang_c = np.full(N, np.nan, np.float32)")]
for a, b in rep:
    assert a in s, a[:60]
    s = s.replace(a, b)
open(p, "w").write(s)
