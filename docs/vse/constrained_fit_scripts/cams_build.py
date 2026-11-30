import json, numpy as np, math, sys
sys.path.insert(0, "gaussian_wrapping")
import make_camera_path as mcp
R3 = "output/editing/vse/mip360_kitchen/s3/x1/render_x0eval/"
ACC = list(range(1, 62, 4))
cj = json.load(open("output/recon/gw_beags/mip360_kitchen/train/cameras.json"))
Rc2w = np.array([c["rotation"] for c in cj]); up = -Rc2w[:, :, 1].mean(0); up /= np.linalg.norm(up)
print("up", up)
Hm = json.load(open(R3 + "arcs/H-/cams.json"))
fr = {f["name"]: np.array(f["w2c"]) for f in Hm["frames"]}
print(list(fr)[:3], len(fr))
K0 = fr["key/K0"]
def cen(w): R = w[:3, :3].T; return -R @ w[:3, 3], R[:, 2]
C0, d0 = cen(K0)
# pivot: closest point on K0 axis to the axis of the last H- frame
last = [n for n in fr if n != "key/K0"][-1]
C1_, d1 = cen(fr[last])
# solve min |C0+s d0 - C1 - t d1|
A = np.array([[d0 @ d0, -d0 @ d1], [d0 @ d1, -d1 @ d1]]); b = np.array([(C1_ - C0) @ d0, (C1_ - C0) @ d1])
s, t = np.linalg.solve(A, b); print("pivot depth", s, "last", last)
ARCS = {"H+": (25.0, 3.75, 1.0625), "U": (6.25, 20.0, 1.25)}; ARCS["H-"] = (-25.0, 3.75, 1.0625)
out = {"K0": K0}
for nm, (az, el, rs) in ARCS.items():
    frames, pv, _ = mcp.arc_frames(K0, s, up, az, el, rs, 81)
    for k in ACC: out[f"{nm}/{k:02d}"] = frames[k]
    if nm != "H+":
        cjn = json.load(open(R3 + f"arcs/{nm}/cams.json"))
        ff = {f["name"]: np.array(f["w2c"]) for f in cjn["frames"]}
        err = max(np.abs(ff[f"arc_{nm}/{k:02d}"] - frames[k]).max() for k in ACC)
        print(nm, "max abs diff vs cams.json", err)
c1 = json.load(open(R3 + "arcs/C1/cams.json")); ff = {f["name"]: np.array(f["w2c"]) for f in c1["frames"]}
print("C1 names", list(ff)[:3], len(ff))
for k in ACC: out[f"C1/{k:02d}"] = ff[f"arc_C1/{k:02d}"]
names = list(out); W = np.stack([out[n] for n in names])
# angles from K0 axis about the pivot
pv = C0 + s * d0
for n in ["H+/61", "H-/61", "U/61", "C1/01", "C1/61"]:
    C, _ = cen(out[n]); a = math.degrees(math.acos(np.clip((C - pv) @ (C0 - pv) / np.linalg.norm(C - pv) / np.linalg.norm(C0 - pv), -1, 1)))
    print(n, "angle at pivot vs K0 %.1f deg" % a)
# train cams w2c
TW = []
for c in cj:
    R = np.array(c["rotation"]); C = np.array(c["position"]); w = np.eye(4); w[:3, :3] = R.T; w[:3, 3] = -R.T @ C; TW.append(w)
tf = [2 * math.atan(c["width"] / 2 / c["fx"]) for c in cj]; tfy = [2 * math.atan(c["height"] / 2 / c["fy"]) for c in cj]
np.savez(sys.argv[1], names=np.array(names), w2c=W, fovx=Hm["fovx"], fovy=Hm["fovy"], up=up, pivot=pv, pivot_depth=s,
         train_w2c=np.stack(TW), train_fovx=np.array(tf), train_fovy=np.array(tfy), train_names=np.array([c["img_name"] for c in cj]))
print(len(names), "edited cams saved")
