import numpy as np, sys
S = sys.argv[1]
res = np.load(S + "/rows.npy", allow_pickle=True).item()
cond = {st: np.load(S + f"/cond_{st}.npy", allow_pickle=True).item() for st in ["orig", "key", "fan", "chain"]}
CM = 100 / 4.03                       # cm per unit
LAB = {0: "orig", 1: "key-born", 2: "fan-born", 3: "chain-born"}
def q(a, p): return np.percentile(a, p) if len(a) else np.nan
def rowstats(st, m, tag):
    r = res[st]; s = r["s"][m]; c = cond[st]
    nd = s[:, 0] / np.maximum(s[:, 1], 1e-12); an = s[:, 0] / np.maximum(s[:, 2], 1e-12); mx = s[:, 0] * CM
    ndl = nd > 5
    print(f"{st:5s} {tag:22s} n={m.sum():7d} | s1/s2 p50 {q(nd,50):5.2f} p90 {q(nd,90):6.2f} p99 {q(nd,99):7.1f} >5 {ndl.mean()*100:5.1f}% >10 {(nd>10).mean()*100:5.1f}%"
          f" | s1/s3 p50 {q(an,50):6.1f} p99 {q(an,99):8.0f} | max s cm p50 {q(mx,50):5.2f} p90 {q(mx,90):5.2f} p99 {q(mx,99):6.2f} >2cm {(mx>2).mean()*100:5.1f}%"
          f" | opa>0.5 {(r['opa'][m]>0.5).mean()*100:5.1f}% | |cos(long,K0ray)|>0.9: all {(c['cos_long_k0'][m]>0.9).mean()*100:5.1f}% needles {(c['cos_long_k0'][m][ndl]>0.9).mean()*100 if ndl.any() else np.nan:5.1f}%"
          f" | inK0 {c['in_k0'][m].mean()*100:5.1f}%")
print("=== (1) per-row shape; s sorted s1>=s2>=s3 (activated, no 3D filter); needle = s1/s2; cm = units*24.8")
o = res["orig"]; k = res["key"]
key_free_oid = k["oid"][(k["label"] == 0) & ~k["lg"]] - 1
key_lock_oid = k["oid"][(k["label"] == 0) & k["lg"]] - 1
N0 = len(o["xyz"]); mfree0 = np.zeros(N0, bool); mfree0[key_free_oid] = True; mlock0 = np.zeros(N0, bool); mlock0[key_lock_oid] = True
rowstats("orig", np.ones(N0, bool), "all")
rowstats("orig", mlock0, "rows locked in key")
rowstats("orig", mfree0, "rows free in key")
rowstats("orig", mfree0 & cond["orig"]["in_k0"], "free in key & in K0")
for st in ["key", "fan", "chain"]:
    r = res[st]
    for l in range(4):
        for lk, nm in [(True, "locked"), (False, "free")]:
            m = (r["label"] == l) & (r["lg"] == lk)
            if m.sum() > 0: rowstats(st, m, f"{LAB[l]} {nm}")
    newm = r["label"] > 0
    rowstats(st, newm & cond[st]["in_k0"], "all born, in K0")
# ---------------------------------------------------------------- (2) key-fit change of original rows
print("\n=== (2) KEY FIT change of original rows (matched by vg_orig_id), free rows only unless noted")
ko = (k["label"] == 0); idx = k["oid"][ko] - 1
x0, x1 = o["xyz"][idx], k["xyz"][ko]
dx = x1 - x0; dn = np.linalg.norm(dx, axis=1) * CM
C = np.load(S + "/cams.npz"); W = C["w2c"]; names = list(C["names"]); K0 = W[names.index("K0")]
camc = -K0[:3, :3].T @ K0[:3, 3]
ray = x0 - camc; ray /= np.linalg.norm(ray, axis=1, keepdims=True)
dpar = np.abs((dx * ray).sum(1)) * CM; dperp = np.sqrt(np.maximum(dn ** 2 - dpar ** 2, 0))
ls = np.log(k["s"][ko][:, 0] / o["s"][idx][:, 0])
nd0 = o["s"][idx][:, 0] / o["s"][idx][:, 1]; nd1 = k["s"][ko][:, 0] / k["s"][ko][:, 1]
rot = np.degrees(np.arccos(np.clip(np.abs((o["long"][idx] * k["long"][ko]).sum(1)), 0, 1)))
lg = k["lg"][ko]
co = cond["orig"]; cf = co["cnt_fan"][idx]; ink0 = co["in_k0"][idx]
print(f"locked rows: max |dxyz| {dn[lg].max():.2e} cm, max |dlog s1| {np.abs(ls[lg]).max():.2e}  (expect 0)")
def chg(m, tag):
    print(f"  {tag:34s} n={m.sum():7d} | |dxyz| cm p50 {q(dn[m],50):5.2f} p90 {q(dn[m],90):5.2f} p99 {q(dn[m],99):6.2f} >1cm {(dn[m]>1).mean()*100:5.1f}%"
          f" | along K0 ray share (sum) {dpar[m].sum()/max(dn[m].sum(),1e-9)*100 if m.any() else np.nan:5.1f}% (p50 |par|/|d| {q(dpar[m]/np.maximum(dn[m],1e-9),50):4.2f})"
          f" | dlog s1 p10 {q(ls[m],10):+5.2f} p50 {q(ls[m],50):+5.2f} p90 {q(ls[m],90):+5.2f} p99 {q(ls[m],99):+5.2f}"
          f" | long-axis turn p50 {q(rot[m],50):4.1f} p90 {q(rot[m],90):4.1f} deg | needle new (s1/s2 <3 -> >5) {((nd0[m]<3)&(nd1[m]>5)).mean()*100:5.2f}% | needles >5 before {(nd0[m]>5).mean()*100:4.1f}% after {(nd1[m]>5).mean()*100:4.1f}%")
fr = ~lg
chg(fr, "free (all)")
chg(fr & ~ink0, "free, NOT in K0 frustum")
chg(fr & ink0 & (cf == 1), "free, in K0 only (no arc cam)")
chg(fr & ink0 & (cf > 1) & (cf <= 16), "free, K0 + 1-15 arc cams")
chg(fr & ink0 & (cf > 16), "free, K0 + >15 arc cams")
for lo, hi in [(0, 3), (3, 5), (5, 8), (8, 12), (12, 20)]:
    a = co["ang_fan"][idx]
    chg(fr & ink0 & (a >= lo) & (a < hi), f"free, in K0, fan max angle [{lo},{hi})")
# where are the top movers
top = fr & (dn > q(dn[fr], 99))
print(f"  top-1% movers (|dxyz| > {q(dn[fr],99):.2f} cm): in K0 {ink0[top].mean()*100:.1f}%, cnt_fan median {np.median(cf[top]):.0f}, "
      f"ang_fan median {np.median(co['ang_fan'][idx][top]):.1f} deg vs all free {np.median(co['ang_fan'][idx][fr]):.1f}; "
      f"z(K0) median {np.median(co['z_k0'][idx][top]):.2f} vs {np.median(co['z_k0'][idx][fr & ink0]):.2f} units")
# Q0 vs not
q0 = k["q0"][ko]
chg(fr & q0, "free & Q0 (colour-locked, K0-defined)")
chg(fr & ~q0 & ink0, "free & not Q0, in K0")
np.save(S + "/keychg.npy", dict(idx=idx, dn=dn, ls=ls, nd1=nd1, nd0=nd0, lg=lg), allow_pickle=True)
# ---------------------------------------------------------------- (3) conditioning vs shape and change (fan, chain)
print("\n=== (3) conditioning (edited cams whose frustum holds the centre; NO occlusion) vs shape / change in that fit")
korig = {int(i): j for j, i in enumerate(k["oid"]) if i > 0}
for st, cset in [("fan", "fan"), ("chain", "chain")]:
    r = res[st]; c = cond[st]
    prev = res["key"] if st == "fan" else res["fan"]
    # reference row at the start of this fit
    n = len(r["xyz"]); ref_xyz = np.full((n, 3), np.nan, np.float32); ref_s1 = np.full(n, np.nan, np.float32)
    if st == "fan":
        m0 = r["label"] == 0; j = np.array([korig.get(int(i), -1) for i in r["oid"][m0]])
        ref_xyz[np.where(m0)[0]] = k["xyz"][j]; ref_s1[np.where(m0)[0]] = k["s"][j][:, 0]
        m1 = r["label"] == 1; ref_xyz[m1] = k["xyz"][r["key_idx"][m1]]; ref_s1[m1] = k["s"][r["key_idx"][m1]][:, 0]
        mb = r["label"] == 2
    else:
        f = res["fan"]; fmap = {kk.tobytes(): j for j, kk in enumerate(f["snapxyz"])}
        mm = r["label"] < 3
        j = np.array([fmap.get(kk.tobytes(), -1) for kk in r["snapxyz"][mm]])
        ok = j >= 0; w = np.where(mm)[0][ok]
        ref_xyz[w] = f["xyz"][j[ok]]; ref_s1[w] = f["s"][j[ok]][:, 0]
        print(f"chain rows matched to fan rows by snapshot: {ok.sum()} / {mm.sum()}")
        mb = r["label"] == 3
    ref_xyz[mb] = r["snapxyz"][mb]; ref_s1[mb] = r["snapscale"][mb]
    dn = np.linalg.norm(r["xyz"] - ref_xyz, axis=1) * CM; dls = np.log(r["s"][:, 0] / ref_s1)
    nd = r["s"][:, 0] / r["s"][:, 1]; mx = r["s"][:, 0] * CM
    cnt, ang = c["cnt_" + cset], c["ang_" + cset]
    print(f"--- {st} state ({cset} cams: {'49' if cset=='fan' else '65'}); change = vs the row at the start of the {st} fit (born rows: vs birth snapshot)")
    for grp, gm in [("free original", (r["label"] == 0) & ~r["lg"]), ("key-born", r["label"] == 1),
                    ("fan-born", r["label"] == 2), ("chain-born", r["label"] == 3)]:
        if gm.sum() == 0: continue
        for lo, hi in [(-1, 0.001), (0.001, 4), (4, 8), (8, 12), (12, 16), (16, 25), (25, 40)]:
            m = gm & (ang >= lo) & (ang < hi)
            if lo < 0: m = gm & (cnt <= 1)
            if m.sum() < 30: continue
            lbl = "cnt<=1" if lo < 0 else f"ang[{lo:.0f},{hi:.0f})"
            print(f"  {grp:13s} {lbl:11s} n={m.sum():7d} cnt med {np.median(cnt[m]):4.0f} | s1/s2 p50 {q(nd[m],50):5.2f} p90 {q(nd[m],90):6.2f} >5 {(nd[m]>5).mean()*100:5.1f}% >10 {(nd[m]>10).mean()*100:5.1f}%"
                  f" | max s cm p90 {q(mx[m],90):5.2f} p99 {q(mx[m],99):6.2f} | |dxyz| cm p50 {q(dn[m],50):5.2f} p90 {q(dn[m],90):5.2f} >1cm {(dn[m]>1).mean()*100:5.1f}%"
                  f" | dlog s1 p50 {q(dls[m],50):+5.2f} p90 {q(dls[m],90):+5.2f} | long||K0ray {(c['cos_long_k0'][m]>0.9).mean()*100:4.1f}%")
    from scipy.stats import spearmanr
    for grp, gm in [("free original", (r["label"] == 0) & ~r["lg"]), ("born (all)", r["label"] > 0)]:
        m = gm & (cnt >= 2) & np.isfinite(dn)
        print(f"  Spearman over {grp} with cnt>=2 (n={m.sum()}): ang~needle {spearmanr(ang[m], nd[m])[0]:+.3f}, ang~|dxyz| {spearmanr(ang[m], dn[m])[0]:+.3f}, "
              f"ang~dlog s1 {spearmanr(ang[m], dls[m])[0]:+.3f}, cnt~needle {spearmanr(cnt[m], nd[m])[0]:+.3f}, cnt~|dxyz| {spearmanr(cnt[m], dn[m])[0]:+.3f}")
    # needles: where do they sit
    nm_ = (nd > 5) & ~r["lg"]
    print(f"  free needles (s1/s2>5): n={nm_.sum()}, by label {[int((nm_ & (r['label']==l)).sum()) for l in range(4)]}, "
          f"ang med {np.median(ang[nm_]):.1f} vs non-needle free {np.median(ang[~nm_ & ~r['lg']]):.1f} deg, "
          f"cnt<=1 share {(cnt[nm_]<=1).mean()*100:.1f}% vs {(cnt[~nm_ & ~r['lg']]<=1).mean()*100:.1f}%, long||K0ray {(c['cos_long_k0'][nm_]>0.9).mean()*100:.1f}%, long||mean fan ray {(c['cos_long_fanmean'][nm_]>0.9).mean()*100:.1f}%")
    big = nm_ & (mx > 2) & (r["opa"] > 0.5)
    print(f"  big opaque free needles (s1/s2>5, s1>2cm, opa>0.5): n={big.sum()}, by label {[int((big & (r['label']==l)).sum()) for l in range(4)]}, "
          f"ang med {np.median(ang[big]) if big.any() else np.nan:.1f}, long||K0ray {(c['cos_long_k0'][big]>0.9).mean()*100 if big.any() else np.nan:.1f}%, ntrain med {np.median(c['ntrain'][big]) if big.any() else np.nan:.0f}")
