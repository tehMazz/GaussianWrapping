import numpy as np, sys, torch, math
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
S = sys.argv[1]; CM = 100 / 4.03
res = np.load(S + "/rows.npy", allow_pickle=True).item()
cond = {st: np.load(S + f"/cond_{st}.npy", allow_pickle=True).item() for st in ["orig", "key", "fan", "chain"]}
C = np.load(S + "/cams.npz"); pix = 2 * math.tan(float(C["fovx"]) / 2) / 768      # K0 rad per pixel
R = "output/editing/vse/mip360_kitchen/"
born = {"key": torch.load(R + "s2/depth_warp/key/state.pt", map_location="cpu", weights_only=False)["extras"]["vse_born_it"].numpy()}
for nm, p in [("fan", "fan_fit"), ("chain", "chain_fit")]:
    born[nm] = torch.load(R + f"s3/x1/render_x0eval/{p}/state.pt", map_location="cpu", weights_only=False)["extras"]["vse_born_it"].numpy()
o, k = res["orig"], res["key"]
# (a) locked rows: locked at the start (lockout) vs at the end (Q0 outside S)
ko = k["label"] == 0; idx = k["oid"][ko] - 1
dn = np.linalg.norm(k["xyz"][ko] - o["xyz"][idx], axis=1) * CM
lg = k["lg"][ko]
moved = dn > 0
print(f"(a) key-state original locked rows {lg.sum()}: unchanged {(lg & ~moved).sum()}, moved (locked at key END: Q0 & outside S) {(lg & moved).sum()}, "
      f"of which q0 {(lg & moved & k['q0'][ko]).sum()}; their |dxyz| p50 {np.median(dn[lg & moved]):.2f} p99 {np.percentile(dn[lg & moved],99):.2f} cm")
print(f"    original rows pruned in the key fit: {len(o['xyz']) - ko.sum()} ({(len(o['xyz']) - ko.sum())/len(o['xyz'])*100:.2f}%)")
tree = cKDTree(o["xyz"].astype(np.float64))
def surf(st, m):
    r = res[st]; d, j = tree.query(r["xyz"][m].astype(np.float64), k=1)
    nal = np.abs((r["short"][m] * o["short"][j]).sum(1))
    lal = np.abs((r["long"][m] * o["short"][j]).sum(1))            # long axis vs surface normal
    return d * CM, nal, lal
def line(st, m, tag):
    r = res[st]; s = r["s"][m]; nd = s[:, 0] / s[:, 1]; z = np.maximum(cond[st]["z_k0"][m], 0.05)
    px = s[:, 0] / (z * pix); d, nal, lal = surf(st, m)
    print(f"  {st:5s} {tag:26s} n={m.sum():6d} | needle>5 {(nd>5).mean()*100:5.1f}% | s1 in K0 px p50 {np.median(px):5.1f} p90 {np.percentile(px,90):6.1f} | opa p50 {np.median(r['opa'][m]):.2f}"
          f" | dist to orig centre cm p50 {np.median(d):5.2f} p90 {np.percentile(d,90):5.2f} >2cm {(d>2).mean()*100:5.1f}% | normal agrees (|cos|>0.9) {(nal>0.9).mean()*100:5.1f}% | long axis off-surface (|cos(long,n)|>0.5) {(lal>0.5).mean()*100:5.1f}%")
print("(b,c) birth mechanism, size in K0 pixels, distance to the original surface (nearest original centre), normal agreement")
mf0 = np.zeros(len(o["xyz"]), bool); mf0[idx[~lg]] = True
# for orig self-distance use 2nd neighbour
d2, j2 = tree.query(o["xyz"][mf0].astype(np.float64), k=2)
print(f"  orig  free-in-key rows: nn distance to another original centre p50 {np.median(d2[:,1])*CM:.2f} p90 {np.percentile(d2[:,1],90)*CM:.2f} cm")
r = k; line("key", (r["label"] == 0) & ~r["lg"], "orig free")
line("key", (r["label"] == 1) & (born["key"] == 0), "key seeds")
line("key", (r["label"] == 1) & (born["key"] > 0), "key densify children")
r = res["fan"]; b = born["fan"]
line("fan", (r["label"] == 0) & ~r["lg"], "orig free")
line("fan", (r["label"] == 1) & ~r["lg"], "key-born free")
line("fan", (r["label"] == 2) & (b == 0), "fan seeds")
line("fan", (r["label"] == 2) & (b > 0), "fan densify children")
r = res["chain"]; b = born["chain"]
line("chain", (r["label"] == 3) & (b == 0), "chain seeds")
line("chain", (r["label"] == 3) & (b > 0), "chain densify children")
# big opaque needles of fan state by mechanism and surface distance
r = res["fan"]; b = born["fan"]; s = r["s"]; nd = s[:, 0] / s[:, 1]; big = (nd > 5) & (s[:, 0] * CM > 2) & (r["opa"] > 0.5) & ~r["lg"]
d, nal, lal = surf("fan", big)
lab = r["label"][big]; bb = b[big]
print(f"(d) fan big opaque free needles n={big.sum()}: orig {(lab==0).sum()}, key-born {(lab==1).sum()}, fan seeds {((lab==2)&(bb==0)).sum()}, fan densify {((lab==2)&(bb>0)).sum()};"
      f" dist to orig centre p50 {np.median(d):.2f} cm, >2cm {(d>2).mean()*100:.1f}%, long axis off-surface {(lal>0.5).mean()*100:.1f}%")
# Spearman for born rows with finite angle
for st in ["fan", "chain"]:
    r = res[st]; c = cond[st]; a = c["ang_" + st]; m = (r["label"] > 0) & ~r["lg"] & np.isfinite(a) & (c["cnt_" + st] >= 2)
    nd = r["s"][m][:, 0] / r["s"][m][:, 1]
    print(f"(e) {st} born free rows n={m.sum()}: Spearman ang~needle {spearmanr(a[m], nd)[0]:+.3f}, ang~s1 {spearmanr(a[m], r['s'][m][:,0])[0]:+.3f}, "
          f"z_K0~s1 {spearmanr(c['z_k0'][m], r['s'][m][:,0])[0]:+.3f}; cnt median {np.median(c['cnt_'+st][m]):.0f}, ang p10/p50/p90 {np.percentile(a[m],10):.1f}/{np.median(a[m]):.1f}/{np.percentile(a[m],90):.1f}")
    mo = (r["label"] == 0) & ~r["lg"]
    print(f"    {st} free original rows: cnt median {np.median(c['cnt_'+st][mo]):.0f}, share with all cams {(c['cnt_'+st][mo] == c['cnt_'+st].max()).mean()*100:.1f}%, ang p10/p50/p90 {np.nanpercentile(c['ang_'+st][mo],10):.1f}/{np.nanmedian(c['ang_'+st][mo]):.1f}/{np.nanpercentile(c['ang_'+st][mo],90):.1f}")
