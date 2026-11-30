import numpy as np, sys, torch
res = np.load(sys.argv[1], allow_pickle=True).item()
for nm, lab_born in [("key", 1), ("fan", 2), ("chain", 3)]:
    g = res[nm]
    st = torch.load({"key":"output/editing/vse/mip360_kitchen/s2/depth_warp/key/state.pt","fan":"output/editing/vse/mip360_kitchen/s3/x1/render_x0eval/fan_fit/state.pt","chain":"output/editing/vse/mip360_kitchen/s3/x1/render_x0eval/chain_fit/state.pt"}[nm], map_location="cpu", weights_only=False)
    born = st["extras"]["vse_born_it"].numpy(); del st
    m = (g["label"] == lab_born) & (born > 0) & (~g["lg"].astype(bool))
    s = g["s"][m]; ratio = s[:, 0] / np.maximum(s[:, 1], 1e-12); needle = ratio > 5
    grow = s[:, 0] / np.maximum(g["snapscale"][m], 1e-12)
    print(nm, "densify children free n", int(m.sum()), "needle", f"{needle.mean():.1%}")
    for name, sel in [("needles", needle), ("non-needles", ~needle)]:
        q = np.percentile(grow[sel], [10, 50, 90])
        print(f"  {name:11s} s1_now/s1_birth p10/p50/p90 {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}  grew>1.5x {np.mean(grow[sel]>1.5):.1%}  shrank<0.67x {np.mean(grow[sel]<0.67):.1%}")
