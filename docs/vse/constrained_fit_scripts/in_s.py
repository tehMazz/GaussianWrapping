import json, torch
from beags import vse_geom as vg
R = "/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/output/editing/vse/mip360_kitchen"
for stage, path in [("key", f"{R}/s2/depth_warp/key/state.pt"), ("fan", f"{R}/s3/x1/render_x0eval/fan_fit/state.pt"),
                    ("chain", f"{R}/s3/x1/render_x0eval/chain_fit/state.pt")]:
    st = torch.load(path, map_location="cpu", weights_only=False)
    m = st["meta"]["S"]
    S = vg.SupportGrid(m["occ"], m["origin"], m["voxel"])
    T, ex = st["tensors"], st["extras"]
    xyz = T["_xyz"].float()
    s = torch.sqrt(torch.exp(T["_scaling"].float()) ** 2 + st["filter_3D"].float().reshape(-1, 1) ** 2).sort(1).values
    op = torch.sigmoid(T["_opacity"].float()[:, 0])
    needle = (s[:, 2] / s[:, 1] > 6) & (op > 0.2)
    inS, inG = S.contains(xyz), S.grown(2).contains(xyz)
    oid, born, lg = ex["vg_orig_id"], ex["vse_born_it"], ex["vse_locked_geom"].bool()
    new = (oid == 0)
    out = {}
    for name, c in [("new_all", new), ("new_free", new & ~lg), ("orig_free", (oid > 0) & ~lg)]:
        n = int(c.sum())
        out[name] = {"n": n, "in_S": round(float((c & inS).sum()) / n, 3), "in_S_grown2": round(float((c & inG).sum()) / n, 3),
                     "needle_in_S": round(float((c & inS & needle).sum()) / max(int((c & inS).sum()), 1), 3),
                     "needle_out_S_grown2": round(float((c & ~inG & needle).sum()) / max(int((c & ~inG).sum()), 1), 3)}
    print(stage, json.dumps(out), "voxel", m["voxel"], flush=True)
