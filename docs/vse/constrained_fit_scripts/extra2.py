import numpy as np, sys, torch
S = sys.argv[1]; CM = 100 / 4.03
res = np.load(S + "/rows.npy", allow_pickle=True).item()
bk = torch.load("output/editing/vse/mip360_kitchen/s2/depth_warp/key/state.pt", map_location="cpu", weights_only=False)["extras"]["vse_born_it"].numpy()
for st in ["fan", "chain"]:
    r = res[st]; s = r["s"]; nd = s[:, 0] / s[:, 1]
    big = (nd > 5) & (s[:, 0] * CM > 2) & (r["opa"] > 0.5) & ~r["lg"]
    kb = big & (r["label"] == 1); ki = r["key_idx"][kb]
    print(st, "big needles key-born:", kb.sum(), "from key seeds", int((bk[ki] == 0).sum()), "from key densify", int((bk[ki] > 0).sum()))
    # how did key-born rows' shape evolve: needle in key state vs now
    m = (r["label"] == 1) & ~r["lg"]; ki = r["key_idx"][m]; sk = res["key"]["s"][ki]
    print(f"  key-born free: needle>5 in key state {(sk[:,0]/sk[:,1]>5).mean()*100:.1f}% -> {st} {(nd[m]>5).mean()*100:.1f}%; s1>2cm {(sk[:,0]*CM>2).mean()*100:.1f}% -> {(s[m][:,0]*CM>2).mean()*100:.1f}%")
# key fit densify children: born iteration distribution of needles
k = res["key"]; s = k["s"]; nd = s[:, 0] / s[:, 1]
for lo, hi in [(1, 1000), (1000, 2000), (2000, 3001)]:
    m = (bk >= lo) & (bk < hi)
    print(f"key children born it [{lo},{hi}): n={m.sum()} needle>5 {(nd[m]>5).mean()*100:.1f}% s1 p90 {np.percentile(s[m][:,0],90)*CM:.2f} cm")
