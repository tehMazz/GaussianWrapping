import numpy as np, sys
res = np.load(sys.argv[1], allow_pickle=True).item()
thr = 0.01*4.95
for nm, lab in [("key",1),("fan",2),("chain",3)]:
    g = res[nm]; m = (g["label"]==lab)&(~g["lg"].astype(bool))&(g["snapscale"]>0)
    s = g["s"][m]; snap = g["snapscale"][m]
    amb = (snap > thr/1.6) & (snap <= thr)       # clone child (copy of parent <= thr) or split child: ambiguous band
    big = (s[:,0] > 0.02/0.248)
    print(f"{nm}: ambiguous-band share {amb.mean():.1%}; rows with s1>2cm whose snap<=thr (could be clone) {(snap[big]<=thr).mean():.1%}; snap>thr {(snap>thr).mean():.1%}")
print({k: list(res["fan"].keys()) for k in ["fan"]})
