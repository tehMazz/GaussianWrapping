"""Per-row geometry of original PLY, S2 key, S3 fan, S3 chain; origin labels and matches. CPU only."""
import numpy as np, torch, sys, time
torch.set_num_threads(2)
t0 = time.time()
OUT = sys.argv[1]
R = "output/editing/vse/mip360_kitchen/"
P = {"key": R + "s2/depth_warp/key/state.pt", "fan": R + "s3/x1/render_x0eval/fan_fit/state.pt",
     "chain": R + "s3/x1/render_x0eval/chain_fit/state.pt"}

def quat_R(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)

def geom(xyz, logs, rot, opa_logit, f3d):
    s = np.exp(logs.astype(np.float64))
    o = np.argsort(-s, axis=1)
    ss = np.take_along_axis(s, o, 1)
    Rm = quat_R(rot.astype(np.float64))
    long_ax = np.take_along_axis(Rm, o[:, None, :1].repeat(3, 1), 2)[:, :, 0]
    short_ax = np.take_along_axis(Rm, o[:, None, 2:3].repeat(3, 1), 2)[:, :, 0]
    se = np.sqrt(ss ** 2 + f3d.astype(np.float64)[:, None] ** 2)
    return dict(xyz=xyz.astype(np.float32), s=ss.astype(np.float32), se=se.astype(np.float32),
                long=long_ax.astype(np.float32), short=short_ax.astype(np.float32),
                opa=(1 / (1 + np.exp(-opa_logit.astype(np.float64).reshape(-1)))).astype(np.float32))

from plyfile import PlyData
v = PlyData.read("output/recon/gw_beags/mip360_kitchen/train/point_cloud/iteration_30000/point_cloud.ply")["vertex"].data
xyz = np.stack([v["x"], v["y"], v["z"]], 1)
logs = np.stack([v[f"scale_{i}"] for i in range(3)], 1); rot = np.stack([v[f"rot_{i}"] for i in range(4)], 1)
res = {"orig": geom(xyz, logs, rot, v["opacity"], v["filter_3D"])}
res["orig"]["label"] = np.zeros(len(xyz), np.int8)
print("orig rows", len(xyz), time.time() - t0, flush=True)
# labels: 0 original, 1 key-born, 2 fan-born, 3 chain-born
snapmap = {}
for nm in ["key", "fan", "chain"]:
    st = torch.load(P[nm], map_location="cpu", weights_only=False)
    T, E = st["tensors"], st["extras"]
    g = geom(T["_xyz"].numpy(), T["_scaling"].numpy(), T["_rotation"].numpy(), T["_opacity"].numpy(),
             st["filter_3D"].numpy().reshape(-1))
    born = E["vse_born_it"].numpy(); oid = E["vg_orig_id"].numpy()
    lab = np.zeros(len(born), np.int8)
    snap = E["vse_snap_xyz"].numpy().astype(np.float32)
    keys = [r.tobytes() for r in snap]
    if nm == "key":
        lab[born >= 0] = 1
    elif nm == "fan":
        lab[born == -2] = 1; lab[born >= 0] = 2
    else:
        fanmap = snapmap["fan"]
        m2 = np.where(born == -2)[0]
        miss = 0
        for i in m2:
            l = fanmap.get(keys[i])
            if l is None: miss += 1; l = 1
            lab[i] = l
        lab[born >= 0] = 3
        print("chain -2 rows", len(m2), "unmatched to fan snap", miss)
    snapmap[nm] = {k: int(l) for k, l in zip(keys, lab)}
    # check original <=> oid>0
    print(nm, "rows", len(born), "born_it uniq", np.unique(born[born < 0]), "oid>0 & born!=-1:",
          int(((oid > 0) & (born != -1)).sum()), "oid==0 & born==-1:", int(((oid == 0) & (born == -1)).sum()))
    g.update(label=lab, oid=oid.astype(np.int64), lg=E["vse_locked_geom"].numpy(), lc=E["vse_locked_color"].numpy(),
             snapxyz=snap, snapscale=E["vse_snap_scale"].numpy().astype(np.float32),
             q0=E["s2_q0"].numpy(), lockid=E["s2_lock_id"].numpy())
    # key-born matching to key state rows (for fan/chain): index into key rows by snap
    if nm != "key":
        kidx = {k: i for i, k in enumerate(keyrows_keys)}
        g["key_idx"] = np.array([kidx.get(k, -1) if l == 1 else -1 for k, l in zip(keys, lab)], np.int64)
        print(nm, "key-born rows", int((lab == 1).sum()), "matched to key state", int((g["key_idx"] >= 0).sum()))
    else:
        keyrows_keys = keys
        print("key snap unique", len(set(keys)), "of", len(keys))
    res[nm] = g
    print(nm, {l: int((lab == l).sum()) for l in range(4)}, "locked_geom", int(g["lg"].sum()), time.time() - t0, flush=True)
    del st
np.save(OUT, res, allow_pickle=True)
print("saved", time.time() - t0)
