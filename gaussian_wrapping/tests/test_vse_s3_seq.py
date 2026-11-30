"""CPU tests of VSE S3, sequential variant (docs/vse/VSE_PLAN.md section 6, row S3; gaussian_wrapping/vse_s3_seq.py): arc parameters of
H- / U, the chain start rule, the multi-source warp (a non-key source), L_gen weights of key-visible B pixels, the
replay-drop table, the VACE worker loop, the slurm chain, and a dry run of the whole S3 sequence (S2 key on the toy
scene -> prep -> H+ -> H- -> U -> C+ -> eval, fake renderer, fake VACE / MoGe), with resume and flag checks.

GW env:
    cd <repo> && source slurm/common.sh
    OMP_NUM_THREADS=2 PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider -rs gaussian_wrapping/tests/test_vse_s3_seq.py
"""
import json
import math
import os
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from beags import vse_masks as vm  # noqa: E402

try:                                    # plyfile: GW env only (the qwenedit env runs the VACE worker test)
    import make_camera_path as mcp  # noqa: E402
except ImportError:
    mcp = None
try:
    from scene.gaussian_model import GaussianModel
    import vse_s3_seq as vse_s3
except Exception:  # qwenedit env, or simple_knn without the cuda/gcc modules
    GaussianModel = None
    vse_s3 = None

needs_model = pytest.mark.skipif(GaussianModel is None, reason="GaussianModel / vse_s3_seq not importable (GW env only)")


# ====================================================================== pure pieces
def _angles(w2c_key, w2c, pivot, up):
    """Azimuth about up and elevation change (deg) and radius ratio of camera w2c vs the key, about the pivot."""
    def centre(w):
        w = np.asarray(w)
        return -w[:3, :3].T @ w[:3, 3]
    up = np.asarray(up) / np.linalg.norm(up)
    v0, v1 = centre(w2c_key) - pivot, centre(w2c) - pivot
    h0, h1 = v0 - (v0 @ up) * up, v1 - (v1 @ up) * up
    az = math.degrees(math.atan2(np.cross(h0, h1) @ up, h0 @ h1))
    el = math.degrees(math.asin(v1 @ up / np.linalg.norm(v1))) - math.degrees(math.asin(v0 @ up / np.linalg.norm(v0)))
    return az, el, np.linalg.norm(v1) / np.linalg.norm(v0)


@needs_model
def test_arc_params_hm_u_and_halving():
    a = Namespace(arc_hp="25,3.75,1.0625", arc_hm="-25,3.75,1.0625", arc_u="6.25,20,1.25", chain_arc="25,0,1")
    assert vse_s3.arc_params(a, "hm") == (-25.0, 3.75, 1.0625) and vse_s3.arc_params(a, "u") == (6.25, 20.0, 1.25)
    assert vse_s3.halve((-25.0, 3.75, 1.0625)) == (-12.5, 1.875, 1.03125)
    up = np.array([0, 0, 1.0])
    key = mcp.look_at_w2c(np.array([4.0, 0.0, 1.5]), np.zeros(3), up)
    pd = float(np.linalg.norm([4.0, 0.0, 1.5]))
    out = {}
    for x in ("hp", "hm", "u"):
        fr, pivot, meta = mcp.arc_frames(key, pd, up, *vse_s3.arc_params(a, x), 81)
        out[x] = _angles(key, fr[80], pivot, up)
        assert np.allclose(fr[0], key) and abs(meta[80]["t"] - 1.0) < 1e-12
        k64 = _angles(key, fr[64], pivot, up)                      # kept part = 0.8 of the frame-80 values
        assert abs(k64[0] - 0.8 * out[x][0]) < 1e-6 * 100
    assert abs(out["hp"][0] - 25) < 1e-6 and abs(out["hm"][0] + 25) < 1e-6           # H- mirrors H+
    assert abs(out["hp"][1] - out["hm"][1]) < 1e-9 and abs(out["hm"][2] - 1.0625) < 1e-9
    assert abs(out["u"][0] - 6.25) < 1e-6 and abs(out["u"][1] - 20.0) < 1e-6 and abs(out["u"][2] - 1.25) < 1e-9


@needs_model
def test_chain_start_rule():
    keep = 65
    K = [1.0] + [0.9 - 0.005 * k for k in range(1, 81)]                             # K share falls along the arc
    acc = list(range(1, 62, 4))
    c, tried = vse_s3.chain_start(acc, K, 0.6, lambda c: 0.9, keep)
    assert c == 57 and tried[0]["frame"] == 61 and "parent group" in tried[0]["reason"]   # 61: mean(.595 ...) < .6
    assert abs(tried[-1]["parent_group_k_share"] - np.mean(K[57:61])) < 1e-12 and tried[-1]["chosen"]
    c, tried = vse_s3.chain_start(acc, K, 0.6, lambda c: 0.5 if c > 40 else 0.7, keep)   # chained first group too
    assert c == 37 and all("chained first group" in t["reason"] for t in tried if t["frame"] > 40 and
                           t["parent_group_k_share"] >= 0.6)
    assert vse_s3.chain_start(acc, K, 0.99, lambda c: 1.0, keep)[0] is None
    assert vse_s3.chain_start([61], [0.7] * 81, 0.6, lambda c: 1.0, keep)[1][0]["parent_group_frames"] == [61, 62, 63,
                                                                                                         64]


@needs_model
def test_replay_drops_table():
    psnr = {"key": {"key": 38.5, "hp": 38.3, "hm": 38.1, "u": 37.9, "cp": 38.2},
            "hp": {"hp": 30.0, "hm": 29.8, "u": 29.0, "cp": 29.9}, "hm": {"hm": 31.0, "u": 31.2, "cp": 30.9},
            "u": {"u": 28.0, "cp": 27.9}, "cp": {"cp": 29.0}}
    d, worst = vse_s3.replay_drops(psnr)
    assert abs(d["key"]["u"] - 0.6) < 1e-9 and abs(d["hp"]["u"] - 1.0) < 1e-9 and abs(d["hm"]["u"] + 0.2) < 1e-9
    assert d["cp"] == {} and abs(worst - 1.0) < 1e-9
    assert vse_s3.replay_drops({"key": {"key": 1.0}})[1] is None


@needs_model
def test_weight_map_key_visible_b():
    cls = torch.tensor([[vm.K_CLS, vm.B_CLS, vm.B_CLS, vm.G_CLS, vm.G_CLS]], dtype=torch.int8)
    valid = torch.tensor([[True, True, False, False, False]])
    U = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5]])
    D_hat = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
    w = vse_s3.weight_map(cls, valid, U, D_hat, w_b=0.25, w_k=0.25, w_b_valid=0.0)
    assert torch.allclose(w, torch.tensor([[0.25, 0.0, 0.25, 0.4, 1.0]]))
    w2 = vse_s3.weight_map(cls, valid, U, D_hat, w_b=0.25, w_k=0.25)              # S2 weights (no key-visible rule)
    assert torch.allclose(w2, torch.tensor([[0.25, 0.25, 0.25, 0.4, 1.0]]))
    assert torch.allclose(vse_s3.weight_map(cls, valid), torch.tensor([[0.25, 0.25, 0.25, 1.0, 1.0]]))


@needs_model
def test_warp_sources_second_source_fills_the_disocclusion():
    """warp_key generalised: a second source at another camera (the chain start) adds the pixels the key cannot see;
    where both see the same surface the key (first) wins; one source = warp_key."""
    import test_vse_s2 as t2
    src, tgt = t2._warp_scene()
    I, Ds, _, _ = t2._raycast(src)
    It, Dt, Xt, occ_t = t2._raycast(tgt)
    ang = math.radians(10)
    C2 = np.array([2.2 * math.sin(ang), -2.2 * math.cos(ang), 2.6]) + np.array([0.15, 0.0, 0.0])
    s2v = t2._pinhole(t2._look_at(C2, [0.15, 0, 0]))
    I2, D2, _, _ = t2._raycast(s2v)
    A = torch.ones_like(Dt)
    r1, v1, _ = vm.warp_key(I, Ds, src, Dt, A, tgt)
    r2, v2, _ = vm.warp_key(I2, D2, s2v, Dt, A, tgt)
    srcs = [{"rgb": I, "D": Ds, "view": src, "name": "key"}, {"rgb": I2, "D": D2, "view": s2v, "name": "chain_start"}]
    rgb, valid, own, info = vse_s3.warp_sources(srcs, Dt, A, tgt)
    assert bool((valid == (v1 | v2)).all()) and int((v2 & ~v1).sum()) > 50       # the second source adds pixels
    assert bool((own[v1 & v2] == 0).all()) and bool((own[v2 & ~v1] == 1).all()) and bool((own[~valid] == -1).all())
    assert float((rgb - It).abs()[:, valid].mean()) < 0.01                       # both give the right colours
    r_one, v_one, own_one, _ = vse_s3.warp_sources(srcs[:1], Dt, A, tgt)
    assert torch.equal(v_one, v1) and torch.allclose(r_one, r1) and bool((own_one[v1] == 0).all())
    assert set(info["per_source"]) == {"key", "chain_start"} and info["per_source"]["chain_start"]["used"] > 0
    assert abs(info["group_valid"]["chain_start"] - float(v2.sum()) / v2.numel()) < 1e-12   # per-group union validity
    srcs[1]["group"] = "hp"
    assert set(vse_s3.warp_sources(srcs, Dt, A, tgt)[3]["group_valid"]) == {"key", "hp"}


@needs_model
def test_fit_groups_overlap_and_floor():
    """Plan section 3: replay sampled by overlap with the current arc, the previous (and the parent) arc >= 10%."""
    assert vse_s3.fit_groups("hp", [1, 5], [], 0.4) == {"hp": 1.0}
    assert vse_s3.fit_groups("hp", [], [], 0.4) is None
    g = vse_s3.fit_groups("hm", [1], ["hp"], 0.4, {"hp": 0.0}, {"hp"}, 0.1)
    assert abs(g["hm"] - 0.6) < 1e-12 and abs(g["hp"] - 0.4) < 1e-12
    ov = {"hp": 0.30, "hm": 0.0, "u": 0.10}
    g = vse_s3.fit_groups("cp", [1], ["hp", "hm", "u"], 0.4, ov, {"u", "hp"}, 0.1, smooth=0.02)
    assert abs(sum(g.values()) - 1.0) < 1e-12 and abs(g["cp"] - 0.6) < 1e-12
    w = {b: v + 0.02 for b, v in ov.items()}
    sw = sum(w.values())
    assert abs(g["hp"] - (0.1 + 0.2 * w["hp"] / sw)) < 1e-12 and abs(g["hm"] - 0.2 * w["hm"] / sw) < 1e-12
    assert g["hp"] > g["u"] > g["hm"] > 0 and g["u"] >= 0.1                        # parent / previous floored
    g = vse_s3.fit_groups("cp", [1], ["hp", "hm", "u"], 0.4)                      # no overlap: even (old split)
    assert all(abs(g[b] - 0.4 / 3) < 1e-12 for b in ("hp", "hm", "u"))
    g = vse_s3.fit_groups("u", [], ["hp", "hm"], 0.4, {"hp": 1.0, "hm": 0.0}, {"hm"}, 0.1)   # no current target
    assert "u" not in g and abs(sum(g.values()) - 1.0) < 1e-12 and g["hm"] >= 0.1


@needs_model
def test_pick_prior_nearest_per_arc():
    pool = [{"arc": b, "centre": np.array([float(i), 0.0, 0.0]), "name": f"{b}/{i}"}
            for b, xs in (("hp", (1, 2, 5)), ("hm", (-3, -1))) for i in xs]
    out = vse_s3.pick_prior(pool, np.array([0.0, 0.0, 0.0]), 2)
    assert [s["name"] for s in out] == ["hp/1", "hm/-1", "hp/2", "hm/-3"]          # 2 per arc, nearest first
    assert vse_s3.pick_prior(pool, np.zeros(3), 0) == [] and vse_s3.pick_prior([], np.zeros(3), 2) == []
    cam = __import__("test_vse").\
        _FakeCam(mcp.look_at_w2c(np.array([1.0, 2.0, 3.0]), np.zeros(3), np.array([0, 0, 1.0])), 1.0, 1.0, 8, 6, "c")
    assert np.allclose(vse_s3.cam_centre(cam), [1.0, 2.0, 3.0])


@needs_model
def test_flag_ownership_max_eval_train_is_prep():
    p = ArgumentParser()
    vse_s3.add_args(p)
    a = p.parse_args(["eval"])
    assert "max_eval_train" in vse_s3.step_args(a, "prep") and "max_eval_train" not in vse_s3.step_args(a, "eval")
    assert "s3_prior_per_arc" in vse_s3.step_args(a, "render_hm") and "s3_replay_floor" in vse_s3.step_args(a, "fit_u")
    assert a.key_weight == 2.0                                                      # S2c / plan "2 L_key"


def test_vace_worker_loop(tmp_path):
    import vace_worker as vace_edit
    q = tmp_path / "queue"
    q.mkdir()
    done = []

    def process(request, out):
        if "bad" in request:
            raise RuntimeError("boom")
        os.makedirs(out, exist_ok=True)
        json.dump({"ok": True}, open(os.path.join(out, "stats.json"), "w"))
        done.append(request)
    json.dump({"pid": 1}, open(q / "READY.json", "w"))
    json.dump({"request": "r_hp.json", "out": str(tmp_path / "hp")}, open(q / "hp.json", "w"))
    json.dump({"request": "bad.json"}, open(q / "hm.json", "w"))
    open(q / ".u.tmp", "w").write("{")                                          # a half-written entry: ignored
    assert [os.path.basename(p) for p in vace_edit.queue_items(str(q))] == ["hm.json", "hp.json"]
    polls = []

    def sleep(s):
        polls.append(s)
        (q / "STOP").write_text("")
    a = Namespace(queue=str(q), poll_s=0.0, idle_s=0.0, parent_pid=0)
    log = vace_edit.serve_loop(a, process, sleep=sleep)
    assert log == [("hm", "failed"), ("hp", "done")] and done == ["r_hp.json"]
    assert (q / "hm.err").exists() and "boom" in (q / "hm.err").read_text()
    assert (q / "done" / "hp.json").exists() and (q / "failed" / "hm.json").exists() and len(polls) == 1
    assert (tmp_path / "hp" / "stats.json").exists()
    a2 = Namespace(queue=str(q), poll_s=0.0, idle_s=5.0, parent_pid=0)            # idle exit without STOP
    os.remove(q / "STOP")
    t = [0.0]

    def now():
        t[0] += 3.0
        return t[0]
    assert vace_edit.serve_loop(a2, process, now=now, sleep=lambda s: None) == []
    a3 = Namespace(queue=str(q), poll_s=0.0, idle_s=0.0, parent_pid=2 ** 22 + 12345)   # parent gone
    assert vace_edit.serve_loop(a3, process, sleep=lambda s: None) == []


@needs_model
def test_slurm_chain_matches_python():
    sh = (ROOT / "slurm" / "vse_s3_seq.sh").read_text()
    block = sh[sh.index("ARCS=(hp hm u cp)"):sh.index("NAMES+=(eval)") + len("NAMES+=(eval)")]
    out = subprocess.run(["bash", "-c", block + '\nprintf "%s\\n" "${CHAIN[@]}"; echo ---; printf "%s\\n" "${NAMES[@]}"'],
                         capture_output=True, text=True, check=True).stdout.split("---\n")
    assert out[0].split() == vse_s3.CHAIN and out[1].split() == vse_s3.CHAIN_NAMES
    assert subprocess.run(["bash", "-n", str(ROOT / "slurm" / "vse_s3_seq.sh")]).returncode == 0
    assert len(vse_s3.CHAIN) == len(vse_s3.CHAIN_NAMES) == 18
    assert all(vse_s3.DONE[s] in vse_s3.CHAIN for s in vse_s3.STEPS)


# ====================================================================== dry run (CPU, fake renderer)
def _dry_env(tmp_path, monkeypatch):
    """The monkeypatches and toy scene of test_vse_s2's dry run -> (ctx factory, grids dict)."""
    import test_vse as tv
    import vse_s1
    import vse_s2
    import scene.gaussian_model as gaussian_model
    from beags import vse_geom as vg
    from PIL import Image

    def build_rotation(r):
        r, x, y, z = torch.nn.functional.normalize(r, dim=-1).unbind(-1)
        return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
                            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
                            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)
    monkeypatch.setattr(gaussian_model, "build_rotation", build_rotation)
    monkeypatch.setattr(vse_s1, "DEV", "cpu")
    monkeypatch.setattr(vg, "render_geom", tv._fake_render_geom)
    monkeypatch.setattr(vg, "make_camera", lambda w2c, fx, fy, W, H, name, uid=0, image=None:
                        tv._FakeCam(w2c, fx, fy, W, H, name, uid, image))
    monkeypatch.setattr(vg, "scaled_camera", lambda cam, f=0.5, name=None: tv._FakeCam(
        np.block([[cam.R.T, cam.T[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]), cam.FoVx, cam.FoVy,
        round(cam.image_width * f), round(cam.image_height * f), name or cam.image_name, cam.uid))
    monkeypatch.setattr(vg, "depth_normal_loss", lambda cam, pkg: pkg["median_depth"].sum() * 0)
    monkeypatch.setattr(vg, "probe_gate", lambda D0, A0, radius, **kw: (True, {"coverage": 0.7, "min_depth": 1.0}))
    monkeypatch.setattr(vse_s1, "photo_loss", lambda img, gt, lambda_dssim=0.2: (img - gt).abs().mean())
    monkeypatch.setattr(vse_s1, "weighted_photo_loss",
                        lambda img, gt, w, lambda_dssim=0.2: (w[None] * (img - gt).abs()).mean())
    grids = {}
    save_grid0 = vse_s1.save_grid

    def save_grid(path, rows, titles, tile_w, header=""):
        assert all(len(r[1]) == len(titles) for r in rows), path       # a title on every column
        grids[os.path.relpath(path, tmp_path)] = (len(rows), list(titles))
        save_grid0(path, rows, titles, tile_w, header)
    monkeypatch.setattr(vse_s1, "save_grid", save_grid)

    def fake_vis(cam, g, pipe):
        v = vg.View.from_camera(cam)
        _, _, _, inside = vg.project(v, g.get_xyz.detach())
        op = g.get_opacity.detach()[:, 0] * inside
        return torch.stack([inside.float(), inside.float(), 4.0 * inside.float(), torch.zeros_like(op), op], 1)
    monkeypatch.setattr(vse_s2, "vis_stats", fake_vis)
    setup0 = GaussianModel.training_setup

    def setup_dense(self, args):
        setup0(self, args)
        groups = [{"params": grp["params"], "lr": grp["lr"], "name": grp["name"]} for grp in self.optimizer.param_groups]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
    monkeypatch.setattr(GaussianModel, "training_setup", setup_dense)
    W, H = 64, 48
    up = np.array([0, 0, 1.0])
    fov = 2 * math.atan(W / (2 * 50.0)), 2 * math.atan(H / (2 * 50.0))
    ring = [mcp.look_at_w2c(np.array([4 * math.cos(t), 4 * math.sin(t), 2.5]), np.zeros(3), up)
            for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    cams = [tv._FakeCam(w, *fov, W, H, f"img{k:02d}", k) for k, w in enumerate(ring)]

    class Scene:
        cameras_extent, loaded_iter = 4.95, 30000

        def getTrainCameras(self):
            return cams[:14]

        def getTestCameras(self):
            return cams[14:]
    key = mcp.look_at_w2c(np.array([4 * math.cos(0.3), 4 * math.sin(0.3), 2.5]), np.zeros(3), up)
    kp = tmp_path / "path.json"
    json.dump({"fovx": fov[0], "fovy": fov[1], "width": W, "height": H, "frames": [{"w2c": key.tolist()}]}, open(kp, "w"))
    g0 = tv._toy_scene_model()
    for p in (g0._xyz, g0._features_dc, g0._features_rest, g0._opacity, g0._scaling, g0._rotation):
        p.requires_grad_(False)
    kcam = tv._FakeCam(key, *fov, W, H, "k")
    with torch.no_grad():
        rgb = tv._fake_render_geom(kcam, g0, None)["rgb"]
    kf = tmp_path / "keyframe.png"
    Image.fromarray(((rgb * 0.5 + 0.45).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(kf)
    return Scene(), g0, kp, kf, grids


def _fake_moge(req, depth_of):
    for it in req["items"]:
        os.makedirs(os.path.dirname(it["out"]), exist_ok=True)
        np.save(it["out"], depth_of(it).astype(np.float32))
    json.dump({"fake": True}, open(req["done"], "w"))


def _fake_vace(run, x):
    from PIL import Image
    os.makedirs(run(x, "vace", "frames"), exist_ok=True)
    for k in range(81):
        im = np.asarray(Image.open(run(x, "arc", "rgb_anchor", f"{k:05d}.png"))).astype(np.float32)
        m = np.asarray(Image.open(run(x, "arc", "mask", f"{k:05d}.png")))[..., None] >= 128
        Image.fromarray(np.clip(np.where(m, im * 0.8 + 20, im + 1), 0, 255).astype(np.uint8)).save(
            run(x, "vace", "frames", f"{k:05d}.png"))
    json.dump({"fake": True}, open(run(x, "vace", "stats.json"), "w"))
    req = vm.read_request(run(x, "arc", "moge_request.json"), "moge")

    def depth_of(it):
        k = int(os.path.basename(it["out"])[2:7])
        return np.load(run(x, "arc", "D0", f"{k:05d}.npy")).astype(np.float32) / 4.0
    _fake_moge(req, depth_of)


COMMON = ["--key_path", None, "--keyframe", None, "--key_iters", "8", "--arc_iters", "8", "--densify_every", "4",
          "--densify_from", "4", "--newborn_grace", "2", "--n_probes", "6", "--front_cams", "4", "--free_every", "2",
          "--lambda_mv", "0", "--grid_width", "96", "--n_sigma", "4", "--sigma", "0.01", "--cg_min_px", "3",
          "--hole_px", "2", "--ring_px", "2", "--g_dilate", "2", "--feather_px", "2", "--accept_k_share", "0.0",
          "--arc_seed_frames", "33,61", "--q0_train_stride", "4", "--gate", "0", "--key_plateau", "0"]


@needs_model
def test_vse_s3_dry_run_cpu(tmp_path, monkeypatch):
    import vse_s1
    import vse_s2
    from arguments import OptimizationParams as OP
    scene, g0, kp, kf, grids = _dry_env(tmp_path, monkeypatch)
    common = [str(kp) if v is None and COMMON[i - 1] == "--key_path" else
              str(kf) if v is None else v for i, v in enumerate(COMMON)]
    # --- the S2c key (vse_s2 key_prep -> fake MoGe -> key) in tmp/s2
    p2 = ArgumentParser()
    vse_s2.add_args(p2)
    a2 = p2.parse_args(["key", "--run", str(tmp_path / "s2")] + common)
    ctx = vse_s1.Ctx(scene=scene, g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=a2,
                     t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
    vse_s2.init_ctx(ctx, teacher=True)
    r2 = vse_s2.Run(a2.run)
    vse_s2.run_steps(ctx, r2, ["key_prep"])
    D0k = np.load(r2("prep", "key_D0.npy"))

    def key_depth_of(it):
        name = os.path.basename(it["out"])
        if name == "keyframe.npy":
            De = D0k.copy()
            De[18:26, 20:40] -= 0.3
            return np.where(D0k > 0, De / 4.0 * 1.04, 0)
        if name == "key_orig.npy":
            return D0k / 4.0
        i = int(name.split("_")[1][:2])
        return np.load(r2("prep", "sigma", f"{i:02d}_D0.npy")) / 4.0
    _fake_moge(vm.read_request(r2("prep", "moge_request.json"), "moge"), key_depth_of)
    vse_s2.run_steps(ctx, r2, ["key"])
    # --- S3 on the same context (same camera / probe flags)
    p3 = ArgumentParser()
    vse_s3.add_args(p3)
    a3 = p3.parse_args(["eval", "--run", str(tmp_path / "s3"), "--reuse_from", str(tmp_path / "s2"),
                        "--chain_k_share", "0.0"] + common)
    assert a3.key_weight == 2.0 and a3.arc_time_s == 240.0 and a3.w_b_valid == 0.0
    ctx.args = a3
    run = vse_s2.Run(a3.run)
    vse_s3.init_s3(ctx, run)
    with pytest.raises(SystemExit, match="needs"):                    # the chain: render_hp needs prep
        vse_s3.run_steps(ctx, run, ["render_hp"])
    a_bad = Namespace(**vars(a3))
    a_bad.sigma_k = 2.0                                               # a key flag the source key was not made with
    ctx.args = a_bad
    with pytest.raises(SystemExit, match="other key flags"):
        vse_s3.run_steps(ctx, run, ["prep"])
    ctx.args = a3
    vse_s3.run_steps(ctx, run, ["prep", "render_hp"])
    pm = json.load(open(run("prep", "s3_prep.json")))
    assert abs(pm["psnr_key_render"] - pm["psnr_key_recorded"]) <= a3.reuse_psnr_tol
    assert pm["locked_rows_check"]["all_equal"] and os.path.exists(run("prep", "key_meta.pt"))
    ev0 = pm["heldout_original"]
    assert ev0["train"]["fs_violation_share"] == 0.0 and ev0["probe"]["fs_violation_share"] == 0.0   # D = D0
    assert vse_s3.excesses(ev0, ev0)["probe_alpha_excess"] == 0.0
    st = json.load(open(run("hp", "arc", "stats.json")))
    assert st["frames"] == 81 and st["per_frame"][0]["K"] == 1.0 and st["chain"] is None
    if st["halvings"]:                                                # plan 1b: G share too high -> A halved once
        assert st["params_frame80"] == list(vse_s3.halve(tuple(st["params_requested"])))
    vreq = vm.read_request(run("hp", "arc", "vace_request.json"), "vace")
    assert vreq["keyframe"].endswith(os.path.join("key", "keyframe_aligned.png")) and vreq["kept"] == 65
    with pytest.raises(SystemExit, match="needs"):                    # fit needs VACE + MoGe of its arc
        vse_s3.run_steps(ctx, run, ["fit_hp"])
    _fake_vace(run, "hp")
    vse_s3.run_steps(ctx, run, ["fit_hp", "render_hm"])
    f_hp = json.load(open(run("hp", "arc_fit", "metrics.json")))
    assert f_hp["fit"]["row_budget"] == int(a3.budget_frac * g0._xyz.shape[0]) and f_hp["rows_original"] == \
        g0._xyz.shape[0]
    assert all(v["psnr_G"] is not None for s, v in f_hp["replay"].items() if s == "hp") and \
        f_hp["replay"]["key"]["psnr_G"] is None
    assert f_hp["replayed_targets"] == 0 and f_hp["groups"] == {"hp": 1.0} and f_hp["locked_rows_check"]["all_equal"]
    assert set(f_hp["replay"]) == {"key", "hp"} and len(f_hp["accepted"]) == 16
    assert set(f_hp["fit"]["group_draws"]) == {"hp"} and f_hp["fit"]["group_draws"]["hp"] <= f_hp["fit"]["iterations"]
    assert {"fs_violation_share", "probe_alpha_excess", "unchanged_outliers_excess"} <= set(f_hp["excess"])
    for k in f_hp["accepted"]:                                        # every K pixel of a target is the K source
        cls = np.asarray(__import__("PIL").Image.open(run("hp", "arc", "cls", f"{k:05d}.png"))) == vm.K_CLS
        tg = np.asarray(__import__("PIL").Image.open(run("hp", "arc_fit", "targets", f"{k:05d}.png")))
        an = np.asarray(__import__("PIL").Image.open(run("hp", "arc", "rgb_anchor", f"{k:05d}.png")))
        assert np.array_equal(tg[cls], an[cls]), k
        w = np.load(run("hp", "arc_fit", "weight", f"{k:05d}.npy"))
        cl = np.asarray(__import__("PIL").Image.open(run("hp", "arc", "cls", f"{k:05d}.png")))
        val = np.asarray(__import__("PIL").Image.open(run("hp", "arc", "wvalid", f"{k:05d}.png"))) > 0
        assert np.all(w[(cl == vm.B_CLS) & val] == 0) and np.all(w[(cl == vm.B_CLS) & ~val] == np.float16(0.25))
    # resume: done steps are skipped
    assert vse_s3.run_steps(ctx, run, ["prep", "render_hp", "fit_hp", "render_hm"]) == {}
    _fake_vace(run, "hm")
    vse_s3.run_steps(ctx, run, ["fit_hm", "render_u"])
    f_hm = json.load(open(run("hm", "arc_fit", "metrics.json")))
    assert f_hm["replayed_arcs"] == ["hp"] and f_hm["replayed_targets"] == len(f_hp["accepted"])
    assert abs(f_hm["groups"]["hm"] - 0.6) < 1e-9 and abs(f_hm["groups"]["hp"] - 0.4) < 1e-9
    assert set(f_hm["replay_overlap"]) == {"hp"} and f_hm["fit"]["row_budget"] == f_hp["fit"]["row_budget"]
    # H-'s K source: the key, then the nearest H+ targets (owner code 3 where only an H+ target sees the point)
    st_hm = json.load(open(run("hm", "arc", "stats.json")))
    assert all(set(p["K_by_owner"]) == set(vse_s3.OWNER_CODE) and set(p["overlap"]) <= {"hp"}
               for p in st_hm["per_frame"])
    assert any(n.startswith("hp/") for p in st_hm["per_frame"][1:] for n in p["warp"]["per_source"])
    # a stale fit file of an earlier run is removed when fit_hm reruns (here: a fake extra dhat)
    np.save(run("hm", "arc_fit", "dhat", "00099.npy"), np.zeros(2, np.float32))
    a_re = Namespace(**vars(a3))
    a_re.force = True
    ctx.args = a_re
    vse_s3.run_steps(ctx, run, ["fit_hm"])
    ctx.args = a3
    assert not os.path.exists(run("hm", "arc_fit", "dhat", "00099.npy"))
    vse_s3.run_steps(ctx, run, ["render_u"])                         # the forced fit_hm invalidated render_u
    assert "s3_prior_per_arc" not in vse_s3.step_args(a3, "render_hp")
    assert set(f_hm["replay"]) == {"key", "hp", "hm"} and f_hm["locked_rows_check"]["all_equal"]
    assert set(f_hm["fit"]["group_draws"]) == {"hm", "hp"}
    cams_hm = json.load(open(run("hm", "arc", "cams.json")))
    assert cams_hm["params"][0] < 0                                   # H- turns the other way
    # a new process (resume per arc): init_s3 registers every rendered arc from its cams.json
    ctx2_arcs = dict(ctx.arcs)
    vse_s3.init_s3(ctx, run)
    assert set(ctx.s3_cams) == {"hp", "hm", "u"} and "s3_H-" in ctx.arcs and len(ctx.arcs) == len(ctx2_arcs)
    assert all(ctx.s3_cams["hm"][k].image_name in ctx.teacher.entries for k in vse_s3.accepted_frames(ctx))
    mr = run("u", "arc", "moge_request.json")                       # an invalidated render: its old poses stay out
    os.rename(mr, mr + ".off")
    vse_s3.init_s3(ctx, run)
    assert set(ctx.s3_cams) == {"hp", "hm"}
    os.rename(mr + ".off", mr)
    vse_s3.init_s3(ctx, run)
    # a re-rendered arc replaces its teacher entries / filter cameras (fresh), no duplicates
    n_f = len(ctx.filter_cams)
    vse_s3.register_arc(ctx, run, "u", fresh=True)
    assert len(ctx.filter_cams) == n_f and len({c.image_name for c in ctx.filter_cams}) == n_f
    _fake_vace(run, "u")
    with pytest.raises(SystemExit, match="chain start"):              # nothing passes a K share of 1.01
        ctx.args.chain_k_share = 1.01
        vse_s3.run_steps(ctx, run, ["fit_u", "render_cp"])
    ctx.args.chain_k_share = 0.0
    assert os.path.exists(run("u", "arc_fit", "metrics.json"))        # fit_u ran before the gate stopped render_cp
    vse_s3.run_steps(ctx, run, ["render_cp"])
    cj = json.load(open(run("cp", "arc", "cams.json")))
    hp_acc = f_hp["accepted"]
    assert cj["chain"]["start_frame"] == max(hp_acc) and cj["chain"]["tried"][0]["chosen"]
    assert cj["frames"][0]["name"] == f"s3_H+/{max(hp_acc):02d}"
    hp_w2c = json.load(open(run("hp", "arc", "cams.json")))["frames"][max(hp_acc)]["w2c"]
    assert np.allclose(cj["frames"][0]["w2c"], hp_w2c)                # frame 0 = the chain-start camera
    import PIL.Image as PI
    cp0 = np.asarray(PI.open(run("cp", "arc", "rgb_anchor", "00000.png")))
    own = np.asarray(PI.open(run("cp", "arc", "owner", "00010.png")))
    assert cp0.shape == (48, 64, 3) and set(np.unique(own)) <= set(range(6))
    st_cp = json.load(open(run("cp", "arc", "stats.json")))
    assert all(set(p["overlap"]) <= {"hp", "hm", "u"} for p in st_cp["per_frame"])
    assert all("hp" in p["overlap"] for p in st_cp["per_frame"][1:])             # chain start counts for H+
    _fake_vace(run, "cp")
    vse_s3.run_steps(ctx, run, ["fit_cp", "eval"])
    f_cp = json.load(open(run("cp", "arc_fit", "metrics.json")))
    assert f_cp["replayed_arcs"] == ["hp", "hm", "u"] and set(f_cp["replay"]) == set(vse_s3.SETS)
    assert abs(sum(f_cp["groups"].values()) - 1.0) < 1e-9 and abs(f_cp["groups"]["cp"] - 0.6) < 1e-9
    assert f_cp["groups"]["hp"] >= 0.1 - 1e-12 and f_cp["groups"]["u"] >= 0.1 - 1e-12   # parent + previous floors
    m = json.load(open(run("metrics.json")))
    assert set(m["arcs"]) == set(vse_s3.ARC_IDS) and m["replay_drop_max_db"] is not None
    assert set(m["replay_drop_db"]) == set(vse_s3.SETS) and set(m["replay_drop_db"]["key"]) == set(vse_s3.ARC_IDS)
    assert set(m["pass"]) == {"replay_drop_le_0.5", "fs_violation_le_1pct", "probe_alpha_excess_le_2pct",
                              "vace_kept_psnr_ge_30_all_arcs", "seam_le_1.0_all_arcs", "g_share_in_band_all_arcs",
                              "locked_rows_bit_identical_all_arcs", "unchanged_outliers_excess_le_3pct_all_arcs",
                              "floater_mass_excess_le_1pct_all_arcs"}
    assert m["pass"]["locked_rows_bit_identical_all_arcs"] and m["arcs"]["hp"]["vace_kept_psnr_db"] > 40
    assert m["s2_key_drop_first_arc_db"] is not None and m["key_drop_settings"]["key_weight"] == 2.0
    assert set(m["replay_drop_G_db"]) <= set(vse_s3.ARC_IDS) and "hp" in m["replay_drop_G_db"]
    for x in vse_s3.ARC_IDS:
        for name, nc in ((os.path.join("s3", x, "arc", "grid_masks.jpg"), len(vse_s3.MASK_TITLES)),
                         (os.path.join("s3", x, "arc_fit", "grid_targets.jpg"), len(vse_s3.TARGET_TITLES)),
                         (os.path.join("s3", x, "arc_fit", "grid_arc.jpg"), len(vse_s3.ARC_TITLES)),
                         (os.path.join("s3", x, "arc_fit", "grid_views.jpg"), len(vse_s3.VIEW_TITLES))):
            assert name in grids and grids[name][0] >= 5 and len(grids[name][1]) == nc, name
        assert len(os.listdir(run(x, "arc_fit", "heldout"))) >= 5
    assert grids[os.path.join("s3", "grid_fan.jpg")][0] == 5
    assert grids[os.path.join("s3", "grid_progress.jpg")][0] >= 5
    assert grids[os.path.join("s3", "grid_progress.jpg")][1][0] == "Original GW" and \
        len(grids[os.path.join("s3", "grid_progress.jpg")][1]) == 6
    # everything done -> nothing runs; flag records per step
    assert vse_s3.run_steps(ctx, run, list(vse_s3.STEPS)) == {}
    assert vse_s3.stale_step(run, ctx.args) == (None, {})
    for flag, val, step in (("arc_iters", 9, "fit_hp"), ("chain_arc", "20,0,1", "render_cp"),
                            ("arc_u", "6,20,1.25", "render_u"), ("pass_replay_drop", 0.4, "eval"),
                            ("w_b_valid", 0.1, "fit_hp"), ("sigma_k", 2.5, "prep"), ("lambda_fs", 0.4, "fit_hp"),
                            ("max_eval_train", 7, "prep"), ("s3_prior_per_arc", 1, "render_hm"),
                            ("s3_replay_floor", 0.2, "fit_hp")):
        a_f = Namespace(**vars(ctx.args))
        setattr(a_f, flag, val)
        assert vse_s3.stale_step(run, a_f)[0] == step, flag
    # a rerun step deletes the done-files after its own
    gone = vse_s3.invalidate_after(run, "fit_u")
    assert set(gone) == {"cp/arc/moge_request.json", "cp/vace/stats.json", "cp/moge_arc/done.json",
                         "cp/arc_fit/metrics.json", "metrics.json"}
    assert os.path.exists(run("u", "arc_fit", "metrics.json"))
    # free-space metrics: rows put in front of a held-out probe's surface violate L_fs and add alpha
    probe = ctx.probe_held[0]
    t = ctx.teacher.get(probe.image_name, "cpu")
    from beags import vse_geom as vg
    v = vg.View.from_camera(probe)
    ys, xs = torch.nonzero(t["D0"] > 0, as_tuple=True)
    sel = torch.arange(0, ys.numel(), 3)
    Dm = t["D0"][ys[sel], xs[sel]] * 0.5
    d_, o_ = vm._rays(v, "cpu")
    pts = o_ + d_[ys[sel], xs[sel]] * Dm[:, None]
    seed = {"xyz": pts, "rgb": torch.full((pts.shape[0], 3), 0.5), "spacing": torch.full((pts.shape[0],), 0.01)}
    g_f, _, _ = vse_s2.load_state(ctx, run("key", "state.pt"), seed=seed)
    fm = vse_s3.free_space_metrics(ctx, g_f, [probe], None)
    f0 = vse_s3.free_space_metrics(ctx, g0, [probe], None)
    assert fm["fs_violation_share"] > 0.05 and f0["fs_violation_share"] == 0.0
    assert fm["alpha_excess"] >= fm["alpha_front"] > 10 * f0["alpha_front"]     # the excess over the original counts
    assert f0["alpha_excess_relu"] == 0.0


@needs_model
def test_growth_flags_are_shared_fit_flags(tmp_path):
    """The vse_s1 growth flags are fit flags: every fit step owns them (not prep), a source key made with other growth
    values is reported as shared (no refusal), and a fit record made before them is not stale under the defaults."""
    p = ArgumentParser()
    vse_s3.add_args(p)
    args = p.parse_args(["prep", "--run", str(tmp_path)])
    g = set(__import__("vse_s2").GROWTH_DEFAULTS)
    assert g <= set(vse_s3.step_args(args, "fit_hp")) and not g & set(vse_s3.step_args(args, "prep"))
    src = {"birth_ratio_max": 0.0, "lambda_aniso": 0.0}
    bad, shared = vse_s3.key_flag_diff(src, Namespace(**{**vars(args), "birth_ratio_max": 5.0}))
    assert bad == {} and shared == {"birth_ratio_max": [0.0, 5.0]}
    run = __import__("vse_s2").Run(str(tmp_path))
    for c in ("prep", "fit_hp"):
        os.makedirs(os.path.dirname(run(vse_s3.DONE[c])), exist_ok=True)
        open(run(vse_s3.DONE[c]), "w").write("{}")
        vse_s3.write_step_args(run, args, c)
    rec = json.load(open(run("args", "fit_hp.json")))
    json.dump({k: v for k, v in rec.items() if k not in g}, open(run("args", "fit_hp.json"), "w"))
    assert vse_s3.stale_step(run, args) == (None, {})
    assert vse_s3.stale_step(run, Namespace(**{**vars(args), "resplit_grace": 50})) == \
        ("fit_hp", {"resplit_grace": [0, 50]})
