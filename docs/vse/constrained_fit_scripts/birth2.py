import numpy as np, sys
res = np.load(sys.argv[1], allow_pickle=True).item()
thr = 0.01 * 4.95   # percent_dense x extent: clone if birth max scale <= thr (radegs clone/split rule)
for nm, lab in [("key", 1), ("fan", 2), ("chain", 3)]:
    g = res[nm]
    m = (g["label"] == lab) & (~g["lg"].astype(bool)) & (g["snapscale"] > 0)
    s = g["s"][m]; nd = s[:, 0] / np.maximum(s[:, 1], 1e-12) > 5
    split = g["snapscale"][m] > thr / 1.6   # split children are born at parent/1.6, parent > thr
    big = (s[:, 0] > 0.02 / 0.248) & nd & (g["opa"][m] > 0.5)
    print(f"{nm}: born free n={m.sum()} | split-born {split.mean():.1%} | needle share split {nd[split].mean():.1%} clone {nd[~split].mean():.1%} | big opaque needles from split {split[big].mean():.1%} (n={big.sum()})")
