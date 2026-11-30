"""S0 CPU tests of the VSE plan (docs/vse/VSE_PLAN.md section 6): camera arcs/probes and the anchor bookkeeping.

    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \
        timeout 550 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/test_vse.py

CPU only (the *_cuda test skips without a GPU). The anchor tests build a tiny GaussianModel on the CPU, as
tests/test_extras.py does: f_dc holds an identity code (code i for Gaussian i) so rows can be tracked through
densify and prune.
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
from torch import nn

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

import make_camera_path as mcp  # noqa: E402

try:
    from scene.gaussian_model import GaussianModel
    from arguments import OptimizationParams
    from beags.vse_anchor import (AnchorState, fix_position_lr, rows_with_grad, group_visibility, COLOR_GROUPS,
                                  GEOM_GROUPS)
except ImportError as e:  # simple_knn needs the cuda/gcc modules for its libstdc++
    GaussianModel = None
    _IMPORT_ERROR = str(e)

CUDA = torch.cuda.is_available()
needs_model = pytest.mark.skipif(GaussianModel is None, reason="GaussianModel is not importable")
KITCHEN = ROOT / "output" / "recon" / "gw_beags" / "mip360_kitchen" / "train"
N, SH_DEGREE, N_VIEWS = 12, 1, 2


# ====================================================================== camera paths
def _key_w2c(seed=0):
    """A random rigid w2c with its camera ~5 units from the origin, looking roughly at it."""
    rng = np.random.default_rng(seed)
    eye = rng.normal(size=3)
    eye = 5 * eye / np.linalg.norm(eye)
    eye[2] = abs(eye[2]) * 0.3 + 0.5        # above the horizon of up = +z
    w2c = mcp.look_at_w2c(eye, rng.normal(size=3) * 0.2, np.array([0, 0, 1.0]))
    # add a small roll so "same roll" is a real check
    roll = mcp.rotation_about(np.array([0, 0, 1.0]), 0.07)
    w2c[:3, :3] = roll @ w2c[:3, :3]
    w2c[:3, 3] = roll @ w2c[:3, 3]
    return w2c


def _centre(w2c):
    return -w2c[:3, :3].T @ w2c[:3, 3]


def _rot_angle(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(np.clip(c, -1, 1)))


@pytest.mark.parametrize("exact_key", [True, False])
def test_arc_frame0_is_the_key(exact_key):
    """Frame 0 equals the key w2c (atol 1e-9) both verbatim and from the general formula."""
    key = _key_w2c(1)
    frames, pivot, meta = mcp.arc_frames(key, 3.0, [0, 0, 1], az_deg=25, el_deg=16, radius_scale=1.2, frames=81,
                                         exact_key=exact_key)
    assert len(frames) == 81
    np.testing.assert_allclose(frames[0], key, atol=1e-9, rtol=0)
    if exact_key:
        assert np.array_equal(frames[0], key)
    assert meta[0]["az_deg"] == 0 and meta[0]["radius_scale"] == 1.0


def test_arc_constant_step_and_pivot_on_centre_ray():
    """Azimuth only: equal geodesic angle per frame. Az + el + radius: measured azimuth/elevation of the camera about
    the pivot and its distance change linearly, and the pivot stays on every centre ray."""
    key = _key_w2c(2)
    up = np.array([0, 0, 1.0])
    frames, pivot, _ = mcp.arc_frames(key, 3.0, up, az_deg=25, frames=81)
    steps = [_rot_angle(frames[k][:3, :3], frames[k + 1][:3, :3]) for k in range(80)]
    np.testing.assert_allclose(steps, 25 / 80, atol=1e-6)

    frames, pivot, _ = mcp.arc_frames(key, 3.0, up, az_deg=-20, el_deg=12, radius_scale=1.3, frames=65)
    rel = np.array([_centre(f) - pivot for f in frames])
    dist = np.linalg.norm(rel, axis=1)
    el = np.degrees(np.arcsin(rel @ up / dist))
    az = np.degrees(np.unwrap(np.arctan2(rel[:, 1], rel[:, 0])))
    t = np.arange(65) / 64
    np.testing.assert_allclose(az - az[0], -20 * t, atol=1e-6)
    np.testing.assert_allclose(el - el[0], 12 * t, atol=1e-6)
    np.testing.assert_allclose(dist / dist[0], 1 + 0.3 * t, atol=1e-9)
    for f in frames:                                     # pivot at the image centre, in front of the camera
        p = f[:3, :3] @ pivot + f[:3, 3]
        assert p[2] > 0 and abs(p[0]) < 1e-9 * p[2] + 1e-9 and abs(p[1]) < 1e-9 * p[2] + 1e-9
        np.testing.assert_allclose(f[:3, :3] @ f[:3, :3].T, np.eye(3), atol=1e-12)


def test_arc_keeps_roll_relative_to_rigid_motion():
    """The arc is a rigid motion: every frame's rotation is Rk @ R_key, so the key roll is carried along."""
    key = _key_w2c(3)
    frames, _, _ = mcp.arc_frames(key, 2.0, [0, 0, 1], az_deg=10, frames=5)
    R0 = key[:3, :3].T
    for f in frames[1:]:
        Rk = f[:3, :3].T @ R0.T                           # c2w_k = Rk @ c2w_key
        axis_ok = np.allclose(Rk @ np.array([0, 0, 1.0]), [0, 0, 1.0], atol=1e-12)
        assert axis_ok                                    # azimuth-only: a pure rotation about up


def test_probe_count_seed_and_ranges():
    focus, up = np.array([0.1, -0.2, 0.3]), np.array([0, 0, 1.0])
    a, ma = mcp.probe_frames(focus, 4.0, 30.0, up, 32, seed=7)
    b, mb = mcp.probe_frames(focus, 4.0, 30.0, up, 32, seed=7)
    c, _ = mcp.probe_frames(focus, 4.0, 30.0, up, 32, seed=8)
    assert len(a) == 32 and len(ma) == 32
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and ma == mb
    assert not all(np.allclose(x, y) for x, y in zip(a, c))
    assert sum(m["holdout"] for m in ma) == 16
    for f, m in zip(a, ma):
        rel = _centre(f) - focus
        r = np.linalg.norm(rel)
        assert 1.2 * 4.0 - 1e-9 <= r <= 1.5 * 4.0 + 1e-9
        el = math.degrees(math.asin(rel @ up / r))
        assert 40 - 1e-6 <= el <= 60 + 1e-6
        p = f[:3, :3] @ focus + f[:3, 3]                  # looks at the focus
        assert p[2] > 0 and abs(p[0]) < 1e-9 and abs(p[1]) < 1e-9
    az = sorted(m["az_deg"] % 360 for m in ma)            # stratified: one probe per 360/32 deg bin
    assert len({int(x // (360 / 32)) for x in az}) == 32


@pytest.mark.skipif(not (KITCHEN / "cameras.json").exists(), reason="kitchen model not on disk")
def test_arc_cli_on_kitchen(tmp_path):
    """End to end: --mode arc from cameras.json key 3; frame 0 equals that camera's w2c, 81 frames by default."""
    out = tmp_path / "arc.json"
    subprocess.run([sys.executable, str(GW / "make_camera_path.py"), "-m", str(KITCHEN), "--mode", "arc",
                    "--key_index", "3", "--pivot_depth", "3.5", "--out", str(out), "--width", "768",
                    "--height", "512"], check=True, capture_output=True)
    P = json.load(open(out))
    cams = sorted(json.load(open(KITCHEN / "cameras.json")), key=lambda c: c["img_name"])
    c = cams[3]
    key = mcp.w2c_from_c2w(np.array(c["rotation"]), np.array(c["position"]))
    assert len(P["frames"]) == 81 and P["mode"] == "arc" and P["pivot_depth"] == 3.5
    np.testing.assert_allclose(np.array(P["frames"][0]["w2c"]), key, atol=1e-9, rtol=0)
    assert math.isclose(P["fovx"], 2 * math.atan(c["width"] / (2 * c["fx"])))


# ====================================================================== anchor bookkeeping
@pytest.fixture(autouse=True)
def device_agnostic_build_rotation(monkeypatch):
    """utils.general_utils.build_rotation allocates on cuda; the RaDe-GS clone/split use it on CPU tensors here."""
    if GaussianModel is None:
        return
    import scene.gaussian_model as gaussian_model

    def build_rotation(r):
        r, x, y, z = torch.nn.functional.normalize(r, dim=-1).unbind(-1)
        return torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).view(-1, 3, 3)

    monkeypatch.setattr(gaussian_model, "build_rotation", build_rotation)


def make_model(n=N, device="cpu", dense_adam=True):
    """n Gaussians with identity code i in f_dc; even ones small (clone), odd ones large (split) for
    percent_dense * extent = 0.01. dense_adam swaps in torch Adam (SparseGaussianAdam.step needs CUDA)."""
    g = GaussianModel(SH_DEGREE, use_mip_filter=True, use_radegs_densification=True, n_gaussian_features=4)
    gen = torch.Generator().manual_seed(0)
    code = torch.arange(n, dtype=torch.float32)
    scaling = torch.where((torch.arange(n) % 2 == 0)[:, None], torch.full((n, 3), math.log(1e-3)),
                          torch.full((n, 3), math.log(1e-1)))
    scaling = scaling + 0.1 * torch.randn(n, 3, generator=gen)
    g._xyz = nn.Parameter(torch.randn(n, 3, generator=gen).to(device))
    g._features_dc = nn.Parameter(code.view(n, 1, 1).repeat(1, 1, 3).to(device))
    g._features_rest = nn.Parameter(torch.randn(n, (SH_DEGREE + 1) ** 2 - 1, 3, generator=gen).to(device))
    g._opacity = nn.Parameter(torch.randn(n, 1, generator=gen).to(device))
    g._scaling = nn.Parameter(scaling.to(device))
    g._rotation = nn.Parameter(torch.nn.functional.normalize(torch.randn(n, 4, generator=gen), dim=-1).to(device))
    g._gaussian_features = nn.Parameter(torch.randn(n, 4, generator=gen).to(device))
    g.max_radii2D = torch.zeros(n, device=device)
    g.filter_3D = (0.01 + 0.05 * torch.rand(n, 1, generator=gen)).to(device)
    g._culling = torch.zeros(n, N_VIEWS, dtype=torch.bool, device=device)
    g.factor_culling = torch.ones(n, 1, device=device)
    fix_position_lr(g, 1.0)
    opt = OptimizationParams(ArgumentParser())
    g.training_setup(opt)
    if dense_adam:
        groups = [{"params": grp["params"], "lr": max(grp["lr"], 1e-2), "name": grp["name"]}
                  for grp in g.optimizer.param_groups]
        g.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
    return g


def code_of(g):
    return g._features_dc[:, 0, 0].detach().round().long()


def set_grad_stats(g, value=1.0):
    n = g._xyz.shape[0]
    g.xyz_gradient_accum = torch.full((n, 1), value)
    g.xyz_gradient_accum_abs = torch.full((n, 1), value)
    g.xyz_gradient_accum_abs_max = torch.full((n, 1), value)
    g.denom = torch.ones(n, 1)


def random_grads(g, seed=0):
    gen = torch.Generator().manual_seed(seed)
    for grp in g.optimizer.param_groups:
        p = grp["params"][0]
        p.grad = torch.randn(p.shape, generator=gen)


@needs_model
def test_fix_position_lr():
    g = GaussianModel(SH_DEGREE, use_radegs_densification=True)
    assert g.spatial_lr_scale == 0
    g = make_model()
    assert g.spatial_lr_scale == 1.0
    with pytest.raises(RuntimeError):
        fix_position_lr(g, 4.95)                          # optimizer already built
    g2 = GaussianModel(SH_DEGREE, use_radegs_densification=True)
    g2._xyz = nn.Parameter(torch.zeros(3, 3))
    fix_position_lr(g2, 4.95)
    for attr in ("_features_dc", "_opacity", "_scaling", "_rotation"):
        setattr(g2, attr, nn.Parameter(torch.zeros(3, 1)))
    g2._features_rest = nn.Parameter(torch.zeros(3, 3, 3))
    opt = OptimizationParams(ArgumentParser())
    g2.training_setup(opt)
    lr = [grp["lr"] for grp in g2.optimizer.param_groups if grp["name"] == "xyz"][0]
    assert math.isclose(lr, opt.position_lr_init * 4.95)


@needs_model
def test_split_clone_of_mature_rows_give_mature_children_with_own_snapshot():
    g = make_model()
    anc = AnchorState(g)
    anc.make_mature(torch.ones(N, dtype=torch.bool), window=2)
    with torch.no_grad():                                 # parents move away from their snapshots
        g._xyz += 0.5
        g._opacity += 0.3
    set_grad_stats(g)
    res = anc.densify(0.0, 1.0, iteration=123, clone_opacity=0.05)
    n = g._xyz.shape[0]
    # 6 small rows clone (+6), 6 large rows split into 2 children each and are deleted (+12 new, net +6)
    assert res["clone"] == N // 2 and res["split"] == N // 2 and res["new"] == N // 2 + 2 * (N // 2)
    born = anc.born_it == 123
    assert int(born.sum()) == res["new"] and n == N + res["clone"] + res["split"]
    assert bool(anc.mature.all()) and bool((anc.win == 2).all())
    # children: snapshot = their own birth values, not the parent's snapshot
    assert torch.equal(g.extras["vse_snap_xyz"][born], g._xyz.detach()[born])
    assert torch.equal(g.extras["vse_snap_opacity"][born], g._opacity.detach()[born])
    assert torch.equal(g.extras["vse_snap_dc"][born], g._features_dc.detach()[born])
    # parents that stay (clone parents) keep their maturity snapshot (taken before the +0.5 move)
    old = ~born
    assert torch.allclose(g._xyz.detach()[old] - g.extras["vse_snap_xyz"][old], torch.full_like(g._xyz[old], 0.5))
    # clone children start at opacity 0.05, split children keep the parent's opacity
    codes = code_of(g)
    clone_child = born & (codes % 2 == 0)
    assert torch.allclose(g.get_opacity[clone_child], torch.full_like(g.get_opacity[clone_child], 0.05))
    # the split parents (odd codes) are gone from the original rows, the clone parents (even) remain
    assert set(codes[old].tolist()) == set(range(0, N, 2))


@needs_model
def test_locked_rows_survive_zero_threshold_bit_identical():
    g = make_model()
    anc = AnchorState(g)
    locked = torch.zeros(N, dtype=torch.bool)
    locked[[0, 1, 4, 7]] = True                           # clone (even) and split (odd) candidates alike
    anc.lock(locked, color=True, geom=True)
    ref = {k: getattr(g, a).detach()[locked].clone() for k, a in
           (("xyz", "_xyz"), ("scaling", "_scaling"), ("rotation", "_rotation"), ("opacity", "_opacity"),
            ("dc", "_features_dc"), ("rest", "_features_rest"))}
    set_grad_stats(g, 1.0)
    res = anc.densify(0.0, 1.0, iteration=5)              # zero threshold: every free row is selected
    assert res["new"] > 0
    lg = anc.locked_geom
    assert int(lg.sum()) == 4 and sorted(code_of(g)[lg].tolist()) == [0, 1, 4, 7]
    for k, a in (("xyz", "_xyz"), ("scaling", "_scaling"), ("rotation", "_rotation"), ("opacity", "_opacity"),
                 ("dc", "_features_dc"), ("rest", "_features_rest")):
        assert torch.equal(getattr(g, a).detach()[lg], ref[k]), k
    # no child of a locked row: every child's code is a free row's code
    assert not set(code_of(g)[anc.born_it == 5].tolist()) & {0, 1, 4, 7}
    anc.assert_locked_intact()
    # also with abs-grad-only selection and a budget
    set_grad_stats(g, 1.0)
    anc.densify(None, 1.0, iteration=6, abs_top_frac=1.0, budget=g._xyz.shape[0] + 3)
    assert int(anc.locked_geom.sum()) == 4
    anc.assert_locked_intact()


@needs_model
def test_candidates_restrict_densify():
    g = make_model()
    anc = AnchorState(g)
    cand = torch.zeros(N, dtype=torch.bool)
    cand[[2, 3]] = True
    set_grad_stats(g)
    res = anc.densify(0.0, 1.0, iteration=1, candidates=cand)
    assert res["clone"] == 1 and res["split"] == 1
    assert sorted(code_of(g)[anc.born_it == 1].tolist()) == [2, 3, 3]


@needs_model
def test_prune_never_removes_locked_rows_and_spares_newborns():
    g = make_model()
    anc = AnchorState(g)
    locked = torch.zeros(N, dtype=torch.bool)
    locked[[1, 5]] = True
    anc.lock(locked, color=True, geom=False)              # colour-only lock: protected by default
    anc.lock(torch.tensor([i == 8 for i in range(N)]), color=False, geom=True)
    removed = anc.prune(torch.ones(N, dtype=torch.bool))
    assert removed == N - 3 and sorted(code_of(g).tolist()) == [1, 5, 8]
    anc.assert_locked_intact()

    g = make_model()
    anc = AnchorState(g)
    set_grad_stats(g)
    anc.densify(0.0, 1.0, iteration=100)
    n_new = int((anc.born_it == 100).sum())
    anc.prune(torch.ones(g._xyz.shape[0], dtype=torch.bool), iteration=250, newborn_grace=200)
    assert g._xyz.shape[0] == n_new                      # only newborns (age 150 < 200) survive
    anc.prune(torch.ones(g._xyz.shape[0], dtype=torch.bool), iteration=300, newborn_grace=200)
    assert g._xyz.shape[0] == 0


@needs_model
def test_optimizer_masking_keeps_locked_params_exact():
    g = make_model()
    anc = AnchorState(g)
    both, col, geo = torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool)
    both[0] = col[1] = geo[2] = True
    anc.lock(both, color=True, geom=True)
    anc.lock(col, color=True, geom=False)
    anc.lock(geo, color=False, geom=True)
    before = {grp["name"]: grp["params"][0].detach().clone() for grp in g.optimizer.param_groups}
    for step in range(3):
        random_grads(g, step)
        anc.optimizer_step(torch.ones(N, dtype=torch.bool))
        g.optimizer.zero_grad(set_to_none=True)
    after = {grp["name"]: grp["params"][0].detach() for grp in g.optimizer.param_groups}
    for name in after:
        if name in COLOR_GROUPS:
            frozen, free = [0, 1], [2, 3]
        elif name in GEOM_GROUPS:
            frozen, free = [0, 2], [1, 3]
        else:
            continue
        assert torch.equal(after[name][frozen], before[name][frozen]), name
        assert not torch.equal(after[name][free], before[name][free]), name
    # Adam moments of locked rows never drift away from zero
    for grp in g.optimizer.param_groups:
        st = g.optimizer.state[grp["params"][0]]
        rows = [0, 1] if grp["name"] in COLOR_GROUPS else [0, 2] if grp["name"] in GEOM_GROUPS else []
        for k in ("exp_avg", "exp_avg_sq"):
            assert torch.count_nonzero(st[k][rows]) == 0, (grp["name"], k)
    anc.assert_locked_intact()


@needs_model
@pytest.mark.skipif(not CUDA, reason="SparseGaussianAdam (adamUpdate) needs CUDA")
def test_sparse_adam_masking_cuda():
    g = make_model(device="cuda", dense_adam=False)
    assert type(g.optimizer).__name__ == "SparseGaussianAdam"
    anc = AnchorState(g)
    both = torch.zeros(N, dtype=torch.bool, device="cuda")
    col = both.clone()
    both[0] = True
    col[1] = True
    anc.lock(both)
    anc.lock(col, color=True, geom=False)
    before = {grp["name"]: grp["params"][0].detach().clone() for grp in g.optimizer.param_groups}
    for grp in g.optimizer.param_groups:
        grp["lr"] = 1e-2
        grp["params"][0].grad = torch.randn_like(grp["params"][0])
    anc.restore_locked()
    snap = {grp["name"]: grp["params"][0].detach().clone() for grp in g.optimizer.param_groups}
    anc.optimizer_step(torch.ones(N, dtype=torch.bool, device="cuda"))
    for grp in g.optimizer.param_groups:
        name, p = grp["name"], grp["params"][0].detach()
        frozen = [0, 1] if name in COLOR_GROUPS else [0] if name in GEOM_GROUPS else []
        assert torch.equal(p[frozen], snap[name][frozen]), name
        st = g.optimizer.state[grp["params"][0]]
        assert torch.count_nonzero(st["exp_avg"][frozen]) == 0, name   # kernel skipped them: no moment drift
        assert not torch.equal(p[3], before[name][3]), name


@needs_model
def test_anchor_loss_moves_invisible_mature_row_toward_snapshot():
    g = make_model()
    anc = AnchorState(g)
    m = torch.zeros(N, dtype=torch.bool)
    m[3] = True
    anc.make_mature(m, window=0)
    with torch.no_grad():
        g._xyz[3] += torch.tensor([0.3, -0.2, 0.1])
        g._opacity[3] += 1.0
        g._features_dc[3] += 0.5
    snap = g.extras["vse_snap_xyz"][3].clone()
    d0 = (g._xyz[3] - snap).norm().item()
    loss = anc.anchor_loss(window=4)                      # a = min(10, 0.1 * 2^4) = 1.6
    loss.backward()
    grad = g._xyz.grad[3]
    assert torch.dot(grad, g._xyz.detach()[3] - snap) > 0  # gradient points away from the snapshot
    assert torch.count_nonzero(g._xyz.grad[torch.arange(N) != 3]) == 0
    visible = torch.zeros(N, dtype=torch.bool)            # no camera sees row 3 ...
    visible |= rows_with_grad(g)                          # ... but its L_anc grad makes it updatable
    assert visible.tolist() == [i == 3 for i in range(N)]
    anc.optimizer_step(visible)
    assert (g._xyz.detach()[3] - snap).norm().item() < d0
    # weight: window = win gives a0, saturates at a_max; non-mature rows get 0; locked geometry is excluded
    w = anc.anchor_weight(0)
    assert math.isclose(w[3].item(), 0.1, rel_tol=1e-6) and w[torch.arange(N) != 3].abs().sum() == 0
    assert math.isclose(anc.anchor_weight(20)[3].item(), 10.0, rel_tol=1e-6)
    anc.lock(m, color=False, geom=True)
    assert anc.anchor_loss(window=4).item() == 0.0


@needs_model
def test_compute_3D_filter_restores_locked_rows():
    class Cam:
        def __init__(self, z):
            self.R, self.T = np.eye(3), np.array([0, 0, z])
            self.FoVx = self.FoVy = 1.0
            self.image_width = self.image_height = 64

    g = make_model()
    anc = AnchorState(g)
    locked = torch.zeros(N, dtype=torch.bool)
    locked[[0, 5]] = True
    anc.lock(locked, color=False, geom=True)
    ref = g.filter_3D[locked].clone()
    anc.compute_3D_filter([Cam(6.0), Cam(9.0)])
    assert torch.equal(g.filter_3D[locked], ref)
    assert not torch.equal(g.filter_3D[~locked], g.extras["vse_lock_filter_3D"][~locked])
    anc.assert_locked_intact()


@needs_model
def test_save_load_roundtrip(tmp_path):
    g = make_model()
    anc = AnchorState(g)
    anc.lock(torch.tensor([i < 3 for i in range(N)]))
    anc.make_mature(torch.tensor([i % 2 == 0 for i in range(N)]), window=1)
    anc.save(tmp_path / "anchor.pt")
    g2 = make_model()
    anc2 = AnchorState.load(g2, tmp_path / "anchor.pt")
    assert anc2.summary() == anc.summary()
    assert g2._extras_default["vse_locked_geom"] == "zero" and g2._extras_default["vse_mature"] == "parent"
    assert g2._extras_default["vse_locked_color"] == "zero"


@needs_model
def test_colour_locked_rows_are_never_densified():
    """Q0 rows (colour hard-locked, geometry soft) must not be cloned or split (split deletes the parent)."""
    g = make_model()
    anc = AnchorState(g)
    q0 = torch.tensor([i < 4 for i in range(N)])          # 2 clone-sized (0, 2) and 2 split-sized (1, 3) rows
    anc.lock(q0, color=True, geom=False)
    ref_dc = g._features_dc.detach()[q0].clone()
    ref_rest = g._features_rest.detach()[q0].clone()
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=100, abs_top_frac=1.0)
    assert res["new"] > 0
    lc = anc.locked_color
    assert int(lc.sum()) == 4 and sorted(code_of(g)[lc].tolist()) == [0, 1, 2, 3]
    assert torch.equal(g._features_dc.detach()[lc], ref_dc) and torch.equal(g._features_rest.detach()[lc], ref_rest)
    assert not set(code_of(g)[anc.born_it == 100].tolist()) & {0, 1, 2, 3}
    assert not bool((lc & (anc.born_it >= 0)).any())       # no colour-locked newborn
    assert g._extras_default["vse_locked_color"] == "zero"  # children of other densifiers start free
    # a prune of everything keeps only the 4 Q0 rows (no colour-locked descendants to shield floaters)
    anc.prune(torch.ones(g._xyz.shape[0], dtype=torch.bool), iteration=10000, newborn_grace=200)
    assert sorted(code_of(g).tolist()) == [0, 1, 2, 3]
    anc.assert_locked_intact()


@needs_model
def test_group_visibility_masks_per_group():
    g = make_model()
    for grp in g.optimizer.param_groups:
        grp["params"][0].grad = torch.zeros_like(grp["params"][0])
    g._xyz.grad[5] = 1.0                                   # e.g. L_front: xyz and opacity only
    g._opacity.grad[5] = 1.0
    g._features_rest.grad[7] = 1.0                         # e.g. the f_rest pull
    base = torch.zeros(N, dtype=torch.bool)
    base[2] = True                                         # seen by the photometric render
    vis = group_visibility(g, base)
    rows = {k: v.nonzero().squeeze(1).tolist() for k, v in vis.items()}
    assert rows["xyz"] == [2, 5] and rows["opacity"] == [2, 5] and rows["f_rest"] == [2, 7]
    assert rows["f_dc"] == [2] and rows["scaling"] == [2] and rows["rotation"] == [2]
    assert rows_with_grad(g).nonzero().squeeze(1).tolist() == [5, 7]


class SparseGaussianAdam(torch.optim.Adam):
    """CPU stand-in for diff_gaussian_rasterization_ms.SparseGaussianAdam (same name, so AnchorState takes its
    sparse path): adamUpdate in torch, rows outside `visibility` keep param, exp_avg and exp_avg_sq."""

    @torch.no_grad()
    def step(self, visibility, N):
        for group in self.param_groups:
            p = group["params"][0]
            if p.grad is None:
                continue
            st = self.state[p]
            if not st:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
            st["step"] += 1
            v = visibility
            gr, m, s2, pd = (t.view(N, -1) for t in (p.grad, st["exp_avg"], st["exp_avg_sq"], p.data))
            m[v] = 0.9 * m[v] + 0.1 * gr[v]
            s2[v] = 0.999 * s2[v] + 0.001 * gr[v] ** 2
            pd[v] -= group["lr"] * m[v] / (s2[v].sqrt() + group["eps"])


@needs_model
def test_sparse_step_per_group_masks_no_stale_momentum_cpu():
    """A row that only a per-centre loss touches (xyz grad) moves in xyz only: its colour / shape get no step from
    momentum left by earlier views. Locks still hold under per-group masks."""
    def run(per_group):
        g = make_model(dense_adam=False)
        g.optimizer = SparseGaussianAdam([{"params": grp["params"], "lr": 1e-2, "name": grp["name"]}
                                          for grp in g.optimizer.param_groups], lr=0.0, eps=1e-15)
        anc = AnchorState(g)
        anc.lock(torch.tensor([i == 0 for i in range(N)]), color=True, geom=False)
        random_grads(g, 0)                                 # step 1: every row seen, momentum everywhere
        anc.optimizer_step(group_visibility(g, torch.ones(N, dtype=torch.bool)))
        g.optimizer.zero_grad(set_to_none=False)
        before = {grp["name"]: grp["params"][0].detach().clone() for grp in g.optimizer.param_groups}
        g._xyz.grad[5] = 1.0                               # step 2: nothing seen; only row 5 has an xyz grad
        g._xyz.grad[0] = 1.0
        base = torch.zeros(N, dtype=torch.bool)
        anc.optimizer_step(group_visibility(g, base) if per_group else (base | rows_with_grad(g)))
        after = {grp["name"]: grp["params"][0].detach() for grp in g.optimizer.param_groups}
        anc.assert_locked_intact()
        return before, after

    before, after = run(True)
    assert not torch.equal(after["xyz"][5], before["xyz"][5]) and not torch.equal(after["xyz"][0], before["xyz"][0])
    for name in ("f_dc", "f_rest", "opacity", "scaling", "rotation", "gaussian_features"):
        assert torch.equal(after[name], before[name]), name            # no stale-momentum step anywhere
    assert torch.equal(after["xyz"][torch.arange(N) > 5], before["xyz"][torch.arange(N) > 5])
    before, after = run(False)                                         # one mask for all groups: f_dc of row 5 drifts
    assert not torch.equal(after["f_dc"][5], before["f_dc"][5])
    assert torch.equal(after["f_dc"][0], before["f_dc"][0])            # ... but the colour lock still holds


@needs_model
def test_compute_3D_filter_rows_only():
    class Cam:
        def __init__(self, z):
            self.R, self.T = np.eye(3), np.array([0, 0, z])
            self.FoVx = self.FoVy = 1.0
            self.image_width = self.image_height = 64

    g = make_model()
    anc = AnchorState(g)
    rows = torch.tensor([i % 3 == 0 for i in range(N)])
    ref = g.filter_3D.clone()
    anc.compute_3D_filter([Cam(6.0), Cam(9.0)], rows=rows)
    assert torch.equal(g.filter_3D[~rows], ref[~rows])
    assert not torch.equal(g.filter_3D[rows], ref[rows])


# ====================================================================== geometry prior (beags/vse_geom.py), S1 support
from beags import vse_geom as vg  # noqa: E402  (pure torch; no CUDA needed)


def _cam(W=40, H=30, f=30.0, w2c=None):
    """Toy pinhole looking along +z from the origin (identity w2c): x_cam = x."""
    w2c = np.eye(4) if w2c is None else w2c
    return vg.View.from_w2c(w2c, 2 * math.atan(W / (2 * f)), 2 * math.atan(H / (2 * f)), W, H, "toy")


def test_view_projection_matches_free_space_convention():
    v = _cam()
    col, row, z, inside = vg.project(v, torch.tensor([[0.0, 0.0, 4.0], [1.0, 0.5, 2.0], [0.0, 0.0, -1.0]]))
    assert inside.tolist() == [True, True, False]
    assert (col[0].item(), row[0].item()) == (20, 15)                 # floor(0 * f + W/2), floor(0 * f + H/2)
    assert (col[1].item(), row[1].item()) == (math.floor(0.5 * 30 + 20), math.floor(0.25 * 30 + 15))
    assert torch.allclose(v.centre, torch.zeros(3)) and torch.allclose(v.forward, torch.tensor([0, 0, 1.0]))
    # back-projection of a constant depth lands on that depth and projects back to its own pixel
    D = torch.full((30, 40), 3.0)
    x, rows, cols = vg.backproject(v, D)
    c2, r2, z2, _ = vg.project(v, x)
    assert torch.allclose(z2, torch.full_like(z2, 3.0)) and torch.equal(c2, cols) and torch.equal(r2, rows)
    # a rotated look-at camera: its centre is the eye, the target projects to the image centre
    w2c = mcp.look_at_w2c(np.array([3.0, 1.0, -2.0]), np.array([0.2, 0.1, 0.3]), np.array([0, 0, 1.0]))
    v2 = _cam(w2c=w2c)
    assert torch.allclose(v2.centre, torch.tensor([3.0, 1.0, -2.0]), atol=1e-5)
    c, r, _, ok = vg.project(v2, torch.tensor([[0.2, 0.1, 0.3]]))
    assert ok.item() and (c.item(), r.item()) == (20, 15)


def test_fs_loss_outside_and_inside_support():
    H, W = 4, 5
    D0, A0 = torch.full((H, W), 2.0), torch.ones(H, W)
    loss, st = vg.fs_loss(D0.clone(), D0, A0)
    assert loss.item() == 0 and st["valid"] == H * W
    # in front by 0.1 beyond tau_add on every pixel: (2 - 0.08 - 1.82 ... ) -> 0.1 / 2
    D = torch.full((H, W), 2.0 - 0.08 - 0.1, requires_grad=True)
    loss, st = vg.fs_loss(D, D0, A0)
    assert math.isclose(loss.item(), 0.05, rel_tol=1e-5) and st["front_viol"] == 1.0
    loss.backward()
    assert (D.grad < 0).all()                                         # descent pushes the surface back
    # behind by 0.02 + tau_rm (0.01 D0 = 0.02): w_back * 0.02 / 2
    loss, _ = vg.fs_loss(torch.full((H, W), 2.04), D0, A0)
    assert math.isclose(loss.item(), 0.25 * 0.02 / 2, rel_tol=1e-4)
    # within tau_add in front, or within tau_rm behind: free
    assert vg.fs_loss(torch.full((H, W), 1.95), D0, A0)[0].item() == 0
    assert vg.fs_loss(torch.full((H, W), 2.015), D0, A0)[0].item() == 0
    # invalid pixels (A0 <= 0.5, D0 = 0 or D = 0) do not count
    A0b = A0.clone()
    A0b[0] = 0.2
    Db = torch.full((H, W), 1.0)
    Db[1] = 0.0
    l, st = vg.fs_loss(Db, D0, A0b)
    assert st["valid"] == (H - 2) * W and math.isclose(l.item(), (2 - 0.08 - 1.0) / 2, rel_tol=1e-5)
    # inside S: one-sided against the S entry depth; a surface between the entry and D0 is free
    sm = torch.zeros(H, W, dtype=torch.bool)
    sm[:, :2] = True
    enter = torch.where(sm, torch.full((H, W), 1.5), torch.full((H, W), float("inf")))
    D = torch.full((H, W), 1.6)
    l, st = vg.fs_loss(D, D0, A0, sm, s_enter=enter)
    out_term = (2 - 0.08 - 1.6) / 2
    assert st["in_S"] == 2 * H and math.isclose(l.item(), out_term * 3 / 5, rel_tol=1e-5)
    l2, _ = vg.fs_loss(torch.full((H, W), 1.3), D0, A0, sm, s_enter=enter)   # in front of the S entry: penalised
    assert math.isclose(l2.item(), ((1.5 - 1.3) / 2 * 2 + (2 - 0.08 - 1.3) / 2 * 3) / 5, rel_tol=1e-5)
    # the plan's cap instead of an entry depth: at most `cap` units in front of D0
    l3, _ = vg.fs_loss(torch.full((H, W), 1.7), D0, A0, sm, cap=0.4)
    assert math.isclose(l3.item(), ((1.6 - 1.7 > 0) * 0 + (2 - 0.08 - 1.7) / 2 * 3) / 5, rel_tol=1e-5)
    # inside S with a depth estimate: two-sided with a 2 sigma tolerance
    DS = torch.where(sm, torch.full((H, W), 1.8), torch.zeros(H, W))
    l4, _ = vg.fs_loss(torch.where(sm, torch.full((H, W), 1.5), D0), D0, A0, sm, D_S=DS, sigma_S=0.05)
    assert math.isclose(l4.item(), (0.3 - 0.1) / 1.8 * 2 * H / (H * W), rel_tol=1e-5)


def test_alpha_order_normal_and_far_terms():
    H, W = 16, 16
    A0 = torch.full((H, W), 0.6)
    A = torch.full((H, W), 0.9)
    assert math.isclose(vg.alpha_excess(A, A0).item(), 0.25, rel_tol=1e-5)
    sm = torch.ones(H, W, dtype=torch.bool)
    assert vg.alpha_excess(A, A0, sm).item() == 0
    torch.manual_seed(0)
    D0 = 1 + torch.arange(H * W, dtype=torch.float32).reshape(H, W) / (H * W)  # monotone ramp
    assert vg.order_loss(D0.clone(), D0).item() == 0                  # same order: no loss
    torch.manual_seed(0)
    assert vg.order_loss(3 - D0, D0).item() > 0                       # reversed order is penalised
    N0 = torch.zeros(3, H, W)
    N0[2] = -1
    A1 = torch.ones(H, W)
    assert vg.normal_teacher_loss(N0.clone(), N0, A1).item() == 0
    assert math.isclose(vg.normal_teacher_loss(-N0, N0, A1).item(), 2.0, rel_tol=1e-6)
    sm = torch.zeros(H, W, dtype=torch.bool)
    sm[:, :8] = True
    assert math.isclose(vg.normal_teacher_loss(torch.where(sm, -N0, N0), N0, A1, sm).item(), 0.0, abs_tol=1e-7)
    # L_far = weight x (L_fs + 0.5 alpha excess + 0.1 order)
    D = torch.full((H, W), 1.0)
    D0c = torch.full((H, W), 1.5)
    A0c = torch.ones(H, W)
    f1, st = vg.far_loss(D, torch.ones(H, W), D0c, A0c, weight=1.0, w_order=0.0)
    f2, _ = vg.far_loss(D, torch.ones(H, W), D0c, A0c, weight=0.5, w_order=0.0)
    assert math.isclose(f1.item(), (1.5 - 0.08 - 1.0) / 1.5, rel_tol=1e-5) and math.isclose(f2.item(), f1.item() / 2)
    assert st["alpha_excess"] == 0 and st["alpha_deficit"] == 0


def test_hole_term_and_order_partner_inside_s():
    """alpha_deficit penalises a vanished surface that L_fs cannot see (D = 0 there); the order term ignores pairs
    whose shifted partner lies inside S (the edit there must not be pulled back to D0's order)."""
    H, W = 16, 16
    A0 = torch.ones(H, W)
    D0 = torch.full((H, W), 2.0)
    A = torch.ones(H, W)
    A[:, :4] = 0.2                                                    # a hole: no T = 0.5 crossing, D = 0
    D = torch.where(A > 0.5, D0, torch.zeros_like(D0))
    assert vg.fs_loss(D, D0, A0)[0].item() == 0                       # L_fs alone is blind to it
    assert math.isclose(vg.alpha_deficit(A, A0).item(), (1 - 0.05 - 0.2) * 4 / 16, rel_tol=1e-5)
    sm = torch.zeros(H, W, dtype=torch.bool)
    sm[:, :4] = True
    assert vg.alpha_deficit(A, A0, sm).item() == 0                    # inside S the edit may remove surface
    assert vg.alpha_deficit(A, torch.zeros(H, W)).item() == 0         # no teacher surface: nothing to keep
    f, st = vg.far_loss(D, A, D0, A0, w_order=0.0)
    assert math.isclose(f.item(), 0.5 * st["alpha_deficit"], rel_tol=1e-5) and st["alpha_deficit"] > 0
    # order: D = D0 outside S, the edit 0.5 closer inside S; valid = outside S -> no loss, no grad on S pixels
    sm = torch.zeros(H, W, dtype=torch.bool)
    sm[4:12, 4:12] = True
    D0r = 1 + torch.arange(H * W, dtype=torch.float32).reshape(H, W) / (H * W)
    Dr = torch.where(sm, D0r - 0.5, D0r).requires_grad_(True)
    torch.manual_seed(0)
    lo = vg.order_loss(Dr, D0r, ~sm, extent=1.0, max_pixel_shift_ratio=0.3)
    assert lo.item() == 0
    lo.backward()
    assert Dr.grad is None or Dr.grad[sm].abs().sum() == 0


def _wall(H=30, W=40, z=4.0):
    return torch.full((H, W), z), torch.ones(H, W)


def test_front_terms_loss_and_veto():
    v = _cam()
    D0, A0 = _wall()
    xyz = torch.tensor([[0.0, 0.0, 3.0],      # 1 unit in front of the wall: violates
                        [0.0, 0.0, 3.95],     # within tau_add: fine
                        [0.1, 0.1, 5.0],      # behind the wall: fine
                        [5.0, 0.0, 3.0]],     # outside the image: not valid
                       requires_grad=True)
    viol, valid = vg.front_terms(xyz, v, D0, A0)
    assert valid.tolist() == [True, True, True, False]
    assert math.isclose(viol[0].item(), (4 - 0.08 - 3) / 4, rel_tol=1e-5) and viol[1:].abs().sum() == 0
    op = torch.tensor([0.5, 1.0, 1.0, 1.0], requires_grad=True)
    loss, nv = vg.front_loss(xyz, op, [v], [D0], [A0])
    assert nv == 1 and math.isclose(loss.item(), 0.5 * (4 - 0.08 - 3) / 4, rel_tol=1e-5)
    loss.backward()
    assert xyz.grad[0, 2] < 0 and xyz.grad[1:].abs().sum() == 0      # pushes the floater back, others untouched
    assert op.grad[0] > 0                                            # and fades it
    ex = torch.tensor([True, False, False, False])
    assert vg.front_loss(xyz, op, [v], [D0], [A0], exempt=ex)[1] == 0
    # S mask at the floater's pixel exempts it as well
    sm = torch.zeros(30, 40, dtype=torch.bool)
    sm[15, 20] = True
    assert vg.front_terms(xyz, v, D0, A0, sm)[0][0].item() == 0
    # veto: in front in >= 2 views; a second view from the side sees the same floater in front of its wall
    w2c = mcp.look_at_w2c(np.array([1.0, 0, 0]), np.array([0, 0, 3.0]), np.array([0, -1.0, 0]))
    v2 = _cam(w2c=w2c)
    D0b, A0b = _wall(z=float(np.linalg.norm([1.0, 0, -3.0])) + 1.0)
    veto = vg.veto_mask(xyz.detach(), [v, v2], [D0, D0b], [A0, A0b])
    assert veto.tolist() == [True, False, False, False]
    assert vg.veto_mask(xyz.detach(), [v], [D0], [A0]).sum() == 0                 # one view is not enough
    assert vg.veto_mask(xyz.detach(), [v, v2], [D0, D0b], [A0, A0b], exempt=ex).sum() == 0


def test_minpool_spares_silhouette_centres():
    """A centre on a foreground edge projects next to the background: raw D0 flags it, the min-pooled D0 does not."""
    v = _cam()
    D0, A0 = _wall(z=8.0)
    D0[:, :21] = 3.0                                                   # foreground plate on the left half
    edge = torch.tensor([[(21.2 - 20) / 30 * 3.0, 0.0, 3.0]])          # projects to column 21 (background)
    assert vg.front_terms(edge, v, D0, A0)[0].item() > 0
    D0m = vg.minpool_depth(D0, 5)
    assert vg.front_terms(edge, v, D0m, A0)[0].item() == 0
    assert vg.minpool_depth(torch.zeros(4, 4), 3).abs().sum() == 0     # no valid depth -> 0


def test_probe_gate_and_agreement():
    D0, A0 = _wall()
    A0[:, :8] = 0.0                                                   # 80% coverage
    D0 = torch.where(A0 > 0.5, D0, torch.zeros_like(D0))
    ok, info = vg.probe_gate(D0, A0, radius=10.0)
    assert ok and math.isclose(info["coverage"], 0.8, rel_tol=1e-6)
    assert not vg.probe_gate(D0, A0, radius=50.0)[0]                  # min depth 4 < 0.1 x 50
    # full coverage (an enclosed 360 scene: kitchen 1.00 on all 32 probes) passes by default ...
    ok, info = vg.probe_gate(torch.full_like(D0, 4.0), torch.ones_like(A0), radius=10.0)
    assert ok and info["coverage"] == 1.0 and info["min_depth"] == 4.0
    # ... and is rejected only with the plan's old upper bound
    assert not vg.probe_gate(torch.full_like(D0, 4.0), torch.ones_like(A0), radius=10.0, cov_range=(0.5, 0.98))[0]
    A0c = torch.zeros_like(A0)
    A0c[:, :12] = 1.0                                                 # 30% coverage < 0.5: rejected
    assert not vg.probe_gate(torch.where(A0c > 0.5, D0, torch.zeros_like(D0)), A0c, radius=10.0)[0]
    # kitchen values (job 65308116): robust min D0 4.0-5.4 at radius 5.2-6.5 (~0.77 r) passes the 0.1 r rule
    assert vg.probe_gate(torch.full_like(D0, 4.01), torch.ones_like(A0), radius=5.26)[0]
    assert not vg.probe_gate(torch.full_like(D0, 4.01), torch.ones_like(A0), radius=5.26, min_depth_frac=0.8)[0]
    # agreement: a probe and a training view looking at the same plane z = 4
    vp = _cam()
    w2c = mcp.look_at_w2c(np.array([0.3, 0, 0]), np.array([0.3, 0, 4.0]), np.array([0, -1.0, 0]))
    vt = _cam(w2c=w2c)
    plane = torch.full((30, 40), 4.0)
    agree, cnt = vg.probe_agreement(plane, vp, [plane], [vt], stride=2)
    assert agree == 1.0 and cnt["agree"] > 0 and cnt["disagree"] == 0
    # the training view sees through the probe's surface (its D0 is farther): disagreement
    agree, cnt = vg.probe_agreement(plane, vp, [torch.full((30, 40), 6.0)], [vt], stride=2)
    assert agree == 0.0 and cnt["disagree"] > 0
    # the training view sees something nearer (probe point occluded there): not testable -> 1.0
    agree, cnt = vg.probe_agreement(plane, vp, [torch.full((30, 40), 2.0)], [vt], stride=2)
    assert agree == 1.0 and cnt["agree"] == 0 and cnt["disagree"] == 0
    assert vg.nearest_views(vp, [vt, _cam(w2c=mcp.look_at_w2c(np.array([5.0, 0, 0]), np.zeros(3) + [0, 0, 4],
                                                              np.array([0, -1.0, 0])))], 1) == [0]


def test_simulated_mono_depth_and_mask():
    H, W = 24, 32
    D0 = torch.full((H, W), 4.0)
    Dg = D0.clone()
    Dg[8:16, 10:20] = 3.5                                             # the edit comes 0.5 forward
    Dg[0, 0] = 0.0                                                    # no GT surface
    D0[0, 1] = 0.0                                                    # no teacher surface
    Dh = vg.simulate_mono_depth(D0, Dg)
    assert torch.allclose(Dh[Dg * D0 > 0], Dg[Dg * D0 > 0]) and Dh[0, 0] == 0 and Dh[0, 1] == 0
    Dh = vg.simulate_mono_depth(D0, Dg, eps_s=0.1)                    # scale error of the change only
    assert math.isclose(Dh[10, 12].item(), 4.0 - 1.1 * 0.5, rel_tol=1e-6) and Dh[20, 25].item() == 4.0
    with pytest.raises(ValueError):
        vg.simulate_mono_depth(D0, Dg, sigma_rel=0.01)
    g1 = torch.Generator().manual_seed(5)
    n1 = vg.smooth_noise(H, W, 3.0, g1)
    n2 = vg.smooth_noise(H, W, 3.0, torch.Generator().manual_seed(5))
    assert torch.equal(n1, n2)                                        # deterministic seed
    assert abs(n1.mean().item()) < 1e-5 and math.isclose(n1.std().item(), 1.0, rel_tol=1e-4)
    white = vg.smooth_noise(H, W, 0.0, torch.Generator().manual_seed(5))

    def lag1(x):
        return float(torch.corrcoef(torch.stack([x[:, :-1].reshape(-1), x[:, 1:].reshape(-1)]))[0, 1])
    assert lag1(n1) > 0.8 and abs(lag1(white)) < 0.3                  # spatially smooth vs white
    big = vg.smooth_noise(64, 48, 16.0, torch.Generator().manual_seed(0))   # kernel wider than the image: still ok
    assert big.shape == (64, 48) and torch.isfinite(big).all()
    Dh = vg.simulate_mono_depth(D0, Dg, sigma_rel=0.01, noise=n1)
    ok = Dg * D0 > 0
    assert torch.allclose((Dh - Dg)[ok], (0.01 * Dg * n1)[ok], atol=1e-5)   # noise relative to depth
    # L_d pixels: the edit moved the surface, or the ray meets S; both depths needed
    sm = torch.zeros(H, W, dtype=torch.bool)
    sm[20:, :4] = True
    m = vg.depth_edit_mask(D0, Dg, sm, thresh=0.02)
    assert m[8:16, 10:20].all() and m[20:, :4].all() and not m[2, 25] and not m[0, 0] and not m[0, 1]
    assert int(m.sum()) == 80 + 16
    assert not vg.depth_edit_mask(D0, Dg, None, thresh=0.6).any()


def test_depth_target_loss_weights_and_grad():
    H, W = 6, 8
    Dh = torch.full((H, W), 2.0)
    mask = torch.zeros(H, W, dtype=torch.bool)
    mask[:, :4] = True
    D = torch.full((H, W), 2.2, requires_grad=True)
    loss, st = vg.depth_target_loss(D, Dh, mask)
    assert st["px"] == 24 and math.isclose(loss.item(), 0.1, rel_tol=1e-5)
    loss.backward()
    assert (D.grad[:, :4] > 0).all() and D.grad[:, 4:].abs().sum() == 0   # pulls D toward D_hat, only on the mask
    U = torch.full((H, W), 0.5)                                        # a uniform U leaves L_d unchanged (sum-U mean)
    lu, stu = vg.depth_target_loss(D, Dh, mask, U)
    assert math.isclose(lu.item(), 0.1, rel_tol=1e-5) and math.isclose(stu["u_sum"], 12.0, rel_tol=1e-6)
    D3 = D.detach().clone()
    D3[:, 2:4] = 2.4                                                   # two columns off by 0.2, two by 0.1
    U3 = torch.ones(H, W)
    U3[:, 2:4] = 0.0                                                   # ... and U drops the worse ones
    assert math.isclose(vg.depth_target_loss(D3, Dh, mask, U3)[0].item(), 0.1, rel_tol=1e-5)
    assert math.isclose(vg.depth_target_loss(D3, Dh, mask)[0].item(), 0.15, rel_tol=1e-5)
    Ut = torch.full((H, W), 0.01)                                      # sum(U) < 1: clamped, weight shrinks
    assert math.isclose(vg.depth_target_loss(D, Dh, mask, Ut)[0].item(), 0.1 * 0.24, rel_tol=1e-4)
    D2 = D.detach().clone()
    D2[0, :4] = 0.0                                                    # no crossing: not counted
    l2, st2 = vg.depth_target_loss(D2, Dh, mask)
    assert st2["px"] == 20 and math.isclose(l2.item(), 0.1, rel_tol=1e-5)
    assert vg.depth_target_loss(D, Dh, torch.zeros_like(mask))[0].item() == 0


def test_seed_points_in_front_only():
    v = _cam()                                                         # 40 x 30, f 30, looking along +z
    D0 = torch.full((30, 40), 4.0)
    Dh = D0.clone()
    Dh[10:20, 10:20] = 3.0                                             # a box 1.0 in front
    Dh[0:5, 30:40] = 3.97                                              # 0.03 in front: below the gap
    Dh[25:, :5] = 3.9                                                  # 0.1 in front: seeded only without rel_gap
    mask = torch.ones(30, 40, dtype=torch.bool)
    mask[15:20, 10:20] = False                                         # lower half of the box not a target pixel
    rgb = torch.zeros(3, 30, 40)
    rgb[0] = 0.8
    x, col, sp = vg.seed_points(v, Dh, D0, mask, rgb, stride=1, gap=0.05)
    assert x.shape[0] == 50 + 25 and torch.allclose(col[:, 0], torch.full((75,), 0.8))
    assert torch.allclose(x[:, 2].sort().values, torch.tensor([3.0] * 50 + [3.9] * 25), atol=1e-5)
    assert torch.allclose(sp[x[:, 2] < 3.5], torch.full((50,), 3.0 / 30.0))   # one pixel at depth 3, f 30
    x2, _, sp2 = vg.seed_points(v, Dh, D0, mask, rgb, stride=2, gap=0.05, rel_gap=0.03)   # 0.1 < 0.05 + 0.03 x 3.9
    assert x2.shape[0] == 15 and torch.allclose(sp2, torch.full((15,), 2 * 3.0 / 30.0))   # rows 10-14, cols 10-18
    Dz = D0.clone()
    Dz[:, :] = 0.0                                                     # no current surface: every target pixel seeds
    assert vg.seed_points(v, Dh, Dz, mask, rgb, stride=1)[0].shape[0] == int(mask.sum())


@needs_model
def test_s_xyz_mult_scales_only_rows_in_s():
    import vse_s1
    x_before = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    step = torch.tensor([[0.1, 0, 0], [0.0, -0.2, 0], [0.05, 0.05, 0]])
    inside = torch.tensor([True, False, True])
    for mult in (3.0, 1.0):
        xyz = x_before + step
        vse_s1.apply_s_xyz_mult(xyz, x_before, inside, mult)
        d = xyz - x_before
        assert torch.allclose(d[inside], mult * step[inside]) and torch.allclose(d[~inside], step[~inside])
    xyz = x_before.clone()                                             # a locked row (no step) stays put
    vse_s1.apply_s_xyz_mult(xyz, x_before, inside, 3.0)
    assert torch.equal(xyz, x_before)


def test_reproject_consistency_and_seen_by():
    vi = _cam()
    w2c = mcp.look_at_w2c(np.array([0.3, 0, 0]), np.array([0.3, 0, 4.0]), np.array([0, -1.0, 0]))
    vj = _cam(w2c=w2c)
    plane = torch.full((30, 40), 4.0)
    U, T = vg.reproject_consistency(plane, vi, [plane], [vj])
    assert T.float().mean() > 0.7 and (U[T] > 0.99).all() and (U[~T] == 1).all()
    U2, T2 = vg.reproject_consistency(plane, vi, [plane * 1.02], [vj])            # neighbour 2% farther
    assert torch.allclose(U2[T2], torch.full_like(U2[T2], math.exp(-2.0)), rtol=0.02)
    U3, T3 = vg.reproject_consistency(plane, vi, [plane * 0.5], [vj])             # neighbour sees an occluder
    assert not T3.any() and (U3 == 1).all()
    U4, _ = vg.reproject_consistency(plane, vi, [plane * 1.02, plane], [vj, vj])  # best neighbour counts
    assert (U4[T] > 0.99).all()
    Dz = plane.clone()
    Dz[0] = 0
    assert (vg.reproject_consistency(Dz, vi, [plane], [vj])[0][0] == 0).all()     # no depth: weight 0
    mask = torch.ones(30, 40, dtype=torch.bool)
    seen = vg.seen_by(vi, plane, mask, [vj], [plane])
    assert seen.float().mean() > 0.7 and not seen[:, 0].any() and seen[:, -1].all()   # vj (shifted right) misses the left edge
    assert not vg.seen_by(vi, plane, mask, [vj], [plane * 0.5]).any()             # hidden behind an occluder
    sub = torch.zeros_like(mask)
    sub[10:20, 5:15] = True
    s2 = vg.seen_by(vi, plane, sub, [vj], [plane])
    assert s2[10:20, 5:15].all() and not s2[~sub].any()


def test_support_grid_points_votes_and_rays():
    pts = torch.tensor([[0.0, 0.0, 3.0], [0.1, 0.0, 3.0]])
    S = vg.SupportGrid.from_points(pts, voxel=0.05, dilate=1)
    assert S.contains(pts).all()
    assert S.contains(torch.tensor([[0.0, 0.0, 3.045]])).item()       # less than 1 voxel away: in the dilation
    assert not S.contains(torch.tensor([[0.0, 0.0, 3.3], [5.0, 5.0, 5.0]])).any()
    # votes: a voxel joins only where >= 2 sources agree
    a = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    b = torch.tensor([[0.01, 0.01, 0.01], [0.0, 1.0, 0.0]])
    V = vg.SupportGrid.from_votes([a, b], voxel=0.1, min_votes=2)
    assert V.contains(torch.tensor([[0.02, 0.02, 0.02]])).item()
    assert not V.contains(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])).any()
    # a vote grid dilates as far as a point grid does (the box must not cut the dilation)
    p = torch.zeros(1, 3)
    P3 = vg.SupportGrid.from_points(p, voxel=0.1, dilate=3)
    V3 = vg.SupportGrid.from_votes([p, p], voxel=0.1, min_votes=2, dilate=3)
    assert int(V3.occ.sum()) == int(P3.occ.sum()) == 7 ** 3
    probe = torch.tensor([[0.15, 0.05, 0.05], [0.25, 0.05, 0.05], [0.35, 0.05, 0.05]])
    assert V3.contains(probe).all() and P3.contains(probe).all()
    # rays: a small S block at z ~ 2.0-2.2 on the axis, the teacher wall at z = 4
    blk = torch.stack(torch.meshgrid(torch.linspace(-0.1, 0.1, 5), torch.linspace(-0.1, 0.1, 5),
                                     torch.linspace(2.0, 2.2, 5), indexing="ij"), -1).reshape(-1, 3)
    S = vg.SupportGrid.from_points(blk, voxel=0.05, dilate=0)
    v = _cam()
    D0 = torch.full((30, 40), 4.0)
    m, enter = S.ray_mask(v, D0)
    assert m[15, 20] and not m[0, 0] and not m[15, 0]
    assert 1.94 <= enter[15, 20].item() <= 2.06                      # first sample in S: the block's front face
    assert torch.isinf(enter[~m]).all()
    # S hidden behind the teacher surface (wall at z = 1): the ray stops at D0 + margin -> not in S
    m2, _ = S.ray_mask(v, torch.full((30, 40), 1.0))
    assert not m2.any()
    # no teacher surface (D0 = 0): the ray runs to the box exit
    m3, _ = S.ray_mask(v, torch.zeros(30, 40))
    assert m3[15, 20]


def test_fs_loss_two_sided_equal_weight():
    """fs2 arms: outside S relu(|D - D0| / D0 - tau) on both sides; inside S unchanged."""
    H, W = 3, 4
    D0, A0 = torch.full((H, W), 2.0), torch.ones(H, W)
    behind, front = torch.full((H, W), 2.2), torch.full((H, W), 1.8)          # 10% behind / in front
    assert math.isclose(vg.fs_loss(behind, D0, A0)[0].item(), 0.25 * (0.2 - 0.02) / 2, rel_tol=1e-5)
    assert math.isclose(vg.fs_loss(behind, D0, A0, two_sided_tau=0.01)[0].item(), 0.09, rel_tol=1e-5)
    assert math.isclose(vg.fs_loss(front, D0, A0, two_sided_tau=0.01)[0].item(), 0.09, rel_tol=1e-5)
    assert vg.fs_loss(torch.full((H, W), 2.015), D0, A0, two_sided_tau=0.01)[0].item() == 0    # within tau
    sm = torch.zeros(H, W, dtype=torch.bool)
    sm[:, 0] = True
    enter = torch.where(sm, torch.full((H, W), 1.5), torch.full((H, W), float("inf")))
    a = vg.fs_loss(front, D0, A0, sm, s_enter=enter, two_sided_tau=0.01)[0].item()
    assert math.isclose(a, 0.09 * (W - 1) / W, rel_tol=1e-5)                 # S pixels: free between entry and D0


def test_support_grid_grown_reaches_past_the_box():
    p = torch.zeros(1, 3)
    S = vg.SupportGrid.from_points(p, voxel=0.1, dilate=1)                     # box: point +- 2 voxels
    far = torch.tensor([[0.35, 0.05, 0.05]])                                   # 3 voxels from the point's voxel
    assert not S.contains(far).item() and not S.dilated(2).contains(far).item()   # dilated() is cut by the box
    G = S.grown(2)
    assert G.contains(far).item() and G.contains(p).item()
    assert int(G.occ.sum()) == 7 ** 3 and S.grown(0) is S
    assert not G.contains(torch.tensor([[0.55, 0.05, 0.05]])).item()


def test_tolerant_rel_err_discontinuity_and_distance():
    H, W = 10, 20
    D0 = torch.full((H, W), 4.0)
    D0[:, :10] = 2.0                                                           # silhouette between columns 9 and 10
    D = torch.full((H, W), 4.0)
    D[:, :11] = 2.0                                                            # shifted right by one pixel
    plain = (D - D0).abs() / D0
    tol = vg.tolerant_rel_err(D, D0, 1)
    assert plain[:, 10].min() == 0.5 and tol.max() == 0                        # the 1 px shift is no outlier
    assert torch.allclose(vg.tolerant_rel_err(D, D0, 0), plain)
    D2 = D0.clone()
    D2[5, 15] = 4.4                                                            # a real 10% change in a flat area
    D2[2, 3] = 0.0                                                             # no surface
    t2 = vg.tolerant_rel_err(D2, D0, 1)
    assert math.isclose(t2[5, 15].item(), 0.1, rel_tol=1e-5) and t2[2, 3] == 1.0
    assert (t2 > 0.05).sum() == 2
    D3 = D0.clone()
    D3[5, 12] = 2.0                                                            # 2 px from the edge: still an outlier
    assert vg.tolerant_rel_err(D3, D0, 1)[5, 12] == 0.5
    # a hole: an outlier in a full area, forgiven where it is a 1 px shrink of a silhouette against no surface
    D0s = torch.zeros(H, W)
    D0s[:, :10] = 2.0                                                          # object, empty space right of it
    Ds = D0s.clone()
    Ds[:, 9] = 0.0                                                             # silhouette shrank by one pixel
    ts = vg.tolerant_rel_err(Ds, D0s, 1)
    assert ts[:, 9].max() == 0 and ts[:, :9].max() == 0
    Ds2 = D0s.clone()
    Ds2[:, 8] = 0.0                                                            # 2 px inside: still an outlier
    assert vg.tolerant_rel_err(Ds2, D0s, 1)[:, 8].min() == 1.0
    assert vg.tolerant_rel_err(Ds, D0s, 0)[:, 9].min() == 1.0                  # no tolerance: plain
    Db = D0.clone()
    Db[0, 0] = 0.0                                                             # image border is not "no surface"
    assert vg.tolerant_rel_err(Db, D0, 1)[0, 0] == 1.0
    disc = vg.depth_discontinuity(D0, 0.05)
    assert disc[:, 9:11].all() and not disc[:, :9].any() and not disc[:, 11:].any()
    D0h = D0.clone()
    D0h[0, 0] = 0.0                                                            # a hole in D0: its neighbours too
    assert vg.depth_discontinuity(D0h)[1, 1] and not vg.depth_discontinuity(D0h)[3, 3]
    m = torch.zeros(H, W, dtype=torch.bool)
    m[5, 5] = True
    w = vg.within_px(m, 3)
    assert w[2, 8] and w[8, 2] and not w[5, 9] and int(w.sum()) == 7 * 7


def test_outlier_breakdown_bins_partition():
    H, W = 8, 60
    D0 = torch.full((H, W), 4.0)
    A0 = torch.ones(H, W)
    A0[:, 50:] = 0.7
    D = D0.clone()
    D[0, 5] = 3.0                      # front, 5 px from the edit (column 0)
    D[0, 30] = 5.0                     # behind, 30 px away
    D[0, 55] = 0.0                     # hole, 55 px away, A0 < 0.9
    edit = torch.zeros(H, W, dtype=torch.bool)
    edit[:, 0] = True
    region = ~edit
    out = region & (vg.tolerant_rel_err(D, D0, 0) > 0.05)
    lab = torch.zeros(H, W, dtype=torch.int8)
    lab[:, 25:] = 1
    lab[:, 58:] = -1
    disc = torch.zeros(H, W, dtype=torch.bool)
    disc[0, 30] = True
    c = vg.outlier_breakdown(D, D0, A0, region, out, edit, lab, disc, a0_hi=0.9)
    assert c["sign"]["hole"] == [1, 1] and c["sign"]["front"] == [1, 1]
    assert [v[0] for v in c["sign"].values()] == [1, 1, 1]
    assert [v[0] for v in c["dist"].values()] == [1, 1, 1]
    assert c["disc"]["on_disc"] == [1, 1] and c["alpha"]["A0_lt_0.9"] == [1, 10 * H]
    assert c["label"]["label0"][0] == 1 and c["label"]["label1"][0] == 2 and c["label"]["label_other"] == [0, 2 * H]
    for cat in c.values():                                     # every category partitions the region
        assert sum(v[1] for v in cat.values()) == int(region.sum()) and sum(v[0] for v in cat.values()) == 3
    acc = vg.add_breakdown(vg.add_breakdown({}, c), c)
    sh = vg.breakdown_shares(acc)
    assert sh["n_outlier"] == 6 and sh["n_region"] == 2 * int(region.sum())
    assert math.isclose(sh["sign"]["front"]["share"], 1 / 3) and math.isclose(sh["disc"]["on_disc"]["rate"], 1.0)
    # no labels, no edit region: no label category, everything is "far"
    c2 = vg.outlier_breakdown(D, D0, A0, region, out)
    assert "label" not in c2 and c2["dist"]["gt40px"][0] == 3


@needs_model
def test_lockout_rows_spare_s_and_new_rows():
    import vse_s1
    S = vg.SupportGrid.from_points(torch.zeros(1, 3), voxel=0.1, dilate=0)
    xyz = torch.tensor([[0.05, 0.05, 0.05], [0.25, 0.05, 0.05], [0.45, 0.05, 0.05], [3.0, 3.0, 3.0], [3.0, 3.0, 3.0]])
    g = Namespace(_xyz=xyz, extras={"vg_orig_id": torch.tensor([1, 2, 3, 4, 0])})
    # S grown by 2 voxels covers the first two; the far original row is locked, the new row (id 0) never
    assert vse_s1.lockout_rows(g, S, 2).tolist() == [False, False, True, True, False]
    assert vse_s1.lockout_rows(g, S, 0).tolist() == [False, True, True, True, False]


def test_fit_plane_ransac_finds_tilted_table():
    gen = torch.Generator().manual_seed(0)
    n_true = torch.nn.functional.normalize(torch.tensor([0.1, -0.05, 1.0]), dim=0)
    e1 = torch.nn.functional.normalize(torch.linalg.cross(n_true, torch.tensor([1.0, 0, 0])), dim=0)
    e2 = torch.linalg.cross(n_true, e1)
    uv = torch.rand(3000, 2, generator=gen) * 2 - 1
    plane = 0.7 * n_true + uv[:, :1] * e1 + uv[:, 1:] * e2 + 0.003 * torch.randn(3000, 1, generator=gen) * n_true
    wall = torch.cat([torch.rand(1500, 1, generator=gen) * 2 - 1, torch.full((1500, 1), 1.2),
                      torch.rand(1500, 1, generator=gen) * 2], 1)        # a vertical wall: normal ~ y, rejected
    clutter = torch.rand(800, 3, generator=gen) * 2 - 1
    pts = torch.cat([plane, wall, clutter])
    n, d, inl = vg.fit_plane_ransac(pts, up=[0, 0, 1.0], max_angle_deg=20, thresh=0.02, iters=300)
    assert float(n @ n_true) > 0.999 and abs(d - 0.7) < 0.01
    assert inl[:3000].float().mean() > 0.95 and inl[3000:4500].float().mean() < 0.05
    n2, _, _ = vg.fit_plane_ransac(pts, up=[0, 0, -1.0])
    assert float(n2 @ n_true) < -0.999                                # oriented along the given up


# ====================================================================== vse_s1.py dry run (CPU, fake renderer)
class _FakeCam:
    """The Camera fields vse_s1 / vse_geom / compute_3D_filter / march_free_space read, without CUDA."""

    def __init__(self, w2c, fovx, fovy, W, H, name, uid=0, image=None):
        from utils.graphics_utils import getWorld2View2
        w2c = np.asarray(w2c, dtype=np.float64)
        self.R, self.T = w2c[:3, :3].T.copy(), w2c[:3, 3].copy()
        self.FoVx, self.FoVy = fovx, fovy
        self.image_width, self.image_height = int(W), int(H)
        self.image_name, self.uid, self.colmap_id, self.zfar = name, uid, uid, 100.0
        self.original_image = torch.zeros(3, int(H), int(W)) if image is None else image
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T)).T.float()


def _fake_render_geom(cam, g, pipe, bg=None, mask=None, colors=None, require_depth=True):
    """Point-splat stand-in for render_ours: each centre adds its opacity to its pixel; differentiable in xyz
    (depth), opacity and dc; viewspace_points gets a gradient for the densify statistics."""
    v = vg.View.from_camera(cam)
    H, W = v.H, v.W
    vs = torch.zeros_like(g.get_xyz, requires_grad=True)
    vs.retain_grad()
    x = g.get_xyz + vs
    col, row, z, inside = vg.project(v, x)
    sel = inside if mask is None else inside & mask
    o = g.get_opacity[:, 0] * sel
    idx = row.clamp(0, H - 1) * W + col.clamp(0, W - 1)
    wsum = torch.zeros(H * W).scatter_add(0, idx, o)
    dsum = torch.zeros(H * W).scatter_add(0, idx, o * z)
    c = colors if colors is not None else (0.5 + 0.28209479 * g._features_dc[:, 0, :])
    csum = torch.zeros(H * W, 3).index_add(0, idx, o[:, None] * c)
    A = 1 - torch.exp(-3 * wsum)
    D = torch.where(wsum > 0, dsum / wsum.clamp_min(1e-6), torch.zeros_like(wsum))
    rgb = (csum / wsum.clamp_min(1e-6)[:, None] * A[:, None]).T.reshape(3, H, W)
    N = torch.tensor([0, 0, -1.0]).view(3, 1, 1).expand(3, H, W)
    pkg = {"render": rgb, "median_depth": D.reshape(1, H, W), "alpha": A.reshape(1, H, W), "normal": N,
           "radii": sel.int(), "visibility_filter": sel, "viewspace_points": vs}
    return {"rgb": rgb, "D": D.reshape(H, W), "A": A.reshape(H, W), "N": N, "pkg": pkg}


def _toy_scene_model():
    """Table z = 0 (flat Gaussians on a 0.1 grid, +-1.5), a blob on it, a wall and a floor; up = +z."""
    gen = torch.Generator().manual_seed(1)
    ta = torch.arange(-1.5, 1.51, 0.1)
    tx, ty = torch.meshgrid(ta, ta, indexing="ij")
    table = torch.stack([tx.reshape(-1), ty.reshape(-1), torch.zeros(tx.numel())], 1)
    blob = torch.rand(120, 3, generator=gen) * torch.tensor([0.4, 0.4, 0.35]) + torch.tensor([-0.2, -0.2, 0.05])
    wall = torch.stack([torch.rand(300, generator=gen) * 6 - 3, torch.full((300,), 3.0),
                        torch.rand(300, generator=gen) * 3 - 2], 1)
    floor = torch.cat([torch.rand(300, 2, generator=gen) * 6 - 3, torch.full((300, 1), -2.0)], 1)
    xyz = torch.cat([table, blob, wall, floor])
    n = xyz.shape[0]
    flat = torch.tensor([math.log(0.05), math.log(0.05), math.log(0.005)])
    scal = torch.cat([flat.expand(table.shape[0], 3), torch.full((n - table.shape[0], 3), math.log(0.05))])
    g = GaussianModel(SH_DEGREE, use_mip_filter=True, use_radegs_densification=True, n_gaussian_features=4)
    g._xyz = nn.Parameter(xyz)
    g._features_dc = nn.Parameter(torch.rand(n, 1, 3, generator=gen) - 0.5)
    g._features_rest = nn.Parameter(torch.zeros(n, (SH_DEGREE + 1) ** 2 - 1, 3))
    g._opacity = nn.Parameter(torch.full((n, 1), 3.0))
    g._scaling = nn.Parameter(scal.clone())
    rot = torch.zeros(n, 4)
    rot[:, 0] = 1
    g._rotation = nn.Parameter(rot)
    g._gaussian_features = nn.Parameter(torch.zeros(n, 4))
    g.filter_3D = torch.full((n, 1), 0.002)
    g.active_sh_degree = SH_DEGREE
    return g


@needs_model
def test_vse_s1_dry_run_cpu(tmp_path, monkeypatch):
    """setup + S1 + S1b of vse_s1.py end to end on a toy scene with a fake renderer (plumbing only: losses,
    AnchorState densify/prune, teacher/S masks, table selection, edited GT, evaluation, grids, metrics JSON)."""
    import vse_s1
    from arguments import OptimizationParams as OP

    monkeypatch.setattr(vse_s1, "DEV", "cpu")
    monkeypatch.setattr(vg, "render_geom", _fake_render_geom)
    monkeypatch.setattr(vg, "make_camera", lambda w2c, fx, fy, W, H, name, uid=0, image=None:
                        _FakeCam(w2c, fx, fy, W, H, name, uid, image))
    monkeypatch.setattr(vg, "scaled_camera", lambda cam, f=0.5, name=None: _FakeCam(
        np.block([[cam.R.T, cam.T[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]), cam.FoVx, cam.FoVy,
        round(cam.image_width * f), round(cam.image_height * f), name or cam.image_name, cam.uid))
    monkeypatch.setattr(vg, "depth_normal_loss", lambda cam, pkg: pkg["median_depth"].sum() * 0)
    gate_calls = []
    gate0 = vg.probe_gate

    def gate(D0, A0, radius, **kw):                    # probes 0 (used) and 1 (held out) pass: 1 held-out probe only
        gate_calls.append(kw)
        ok, info = gate0(D0, A0, radius, **kw)         # the real gate runs with vse_s1's kwargs (signature check)
        assert "coverage" in info and set(kw) >= {"min_depth_frac", "cov_range"}
        return len(gate_calls) <= 2, {**info, "coverage": 0.7, "min_depth": 1.0}
    monkeypatch.setattr(vg, "probe_gate", gate)
    mult_calls = []
    mult0 = vse_s1.apply_s_xyz_mult

    def mult_spy(xyz, x_before, inside, mult):
        mult_calls.append((mult, int(inside.sum()), int(inside.numel())))
        return mult0(xyz, x_before, inside, mult)
    monkeypatch.setattr(vse_s1, "apply_s_xyz_mult", mult_spy)
    grids = {}
    save_grid0 = vse_s1.save_grid

    def save_grid(path, rows, titles, tile_w, header=""):
        assert all(len(r[1]) == len(titles) for r in rows)           # a title on every column
        grids[os.path.basename(path)] = (len(rows), header, list(titles))
        save_grid0(path, rows, titles, tile_w, header)
    monkeypatch.setattr(vse_s1, "save_grid", save_grid)
    monkeypatch.setattr(vse_s1, "photo_loss", lambda img, gt, lambda_dssim=0.2: (img - gt).abs().mean())
    setup0 = GaussianModel.training_setup

    def setup_dense(self, args):                       # SparseGaussianAdam.step needs CUDA: plain Adam here
        setup0(self, args)
        groups = [{"params": grp["params"], "lr": grp["lr"], "name": grp["name"]} for grp in self.optimizer.param_groups]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
    monkeypatch.setattr(GaussianModel, "training_setup", setup_dense)

    up = np.array([0, 0, 1.0])
    fov = 2 * math.atan(64 / (2 * 50.0)), 2 * math.atan(48 / (2 * 50.0))
    ring = [mcp.look_at_w2c(np.array([4 * math.cos(a), 4 * math.sin(a), 2.5]), np.zeros(3), up)
            for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    cams = [_FakeCam(w, *fov, 64, 48, f"img{k:02d}", k) for k, w in enumerate(ring)]

    class Scene:
        cameras_extent, loaded_iter = 4.95, 30000

        def getTrainCameras(self):
            return cams[:14]

        def getTestCameras(self):
            return cams[14:]

    key = mcp.look_at_w2c(np.array([4 * math.cos(0.3), 4 * math.sin(0.3), 2.5]), np.zeros(3), up)
    kp = tmp_path / "path.json"
    json.dump({"fovx": fov[0], "fovy": fov[1], "width": 64, "height": 48, "frames": [{"w2c": key.tolist()}]}, open(kp, "w"))
    parser = ArgumentParser()
    vse_s1.add_args(parser)
    args = parser.parse_args(["--out", str(tmp_path / "vse"), "--key_path", str(kp), "--s1_iters", "12",
                              "--s1b_iters", "12", "--densify_every", "4", "--densify_from", "4", "--newborn_grace",
                              "2", "--n_probes", "6", "--front_cams", "4", "--free_every", "2", "--lambda_mv", "0",
                              "--grid_width", "96", "--max_eval_train", "6", "--edit_share_min", "0.0",
                              "--s1b_arms", ",".join(vse_s1.S1B_ARMS)])
    g0 = _toy_scene_model()
    nt = 31 * 31                                       # toy rows: table, blob (label 1), wall, floor
    g0.labels = torch.cat([torch.zeros(nt), torch.ones(120), torch.zeros(600)]).int()
    for p in (g0._xyz, g0._features_dc, g0._features_rest, g0._opacity, g0._scaling, g0._rotation):
        p.requires_grad_(False)
    ctx = vse_s1.Ctx(scene=Scene(), g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=args,
                     t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
    vse_s1.setup(ctx)
    assert len(ctx.teacher.names("train")) == 14 and len(ctx.teacher.names("probe")) == 6
    assert gate_calls and gate_calls[0]["cov_range"] == (0.5, 1.0) and gate_calls[0]["min_depth_frac"] == 0.1
    assert len(ctx.probe_held) == 1 and len(ctx.probe_used) == 1
    assert len(ctx.arcs["H+"]) == 17 and ctx.arcs["U"][0] is ctx.key
    g, _ = vse_s1.fresh_model(ctx)
    assert g._extras_default["vg_base_front"] == "parent" and g._extras_default["vg_base_prune"] == "parent"
    assert math.isclose(vse_s1.xyz_lr_base(ctx, g), 1.6e-4 * 4.95, rel_tol=1e-6)
    g.spatial_lr_scale = 0.0                               # load_ply's value: the fit refuses to start
    with pytest.raises(RuntimeError):
        vse_s1.xyz_lr_base(ctx, g)
    del g
    r1 = vse_s1.run_s1(ctx, 3)
    assert r1["fit"]["iterations"] == 12 and r1["depth_only_check"]["pass"]
    assert r1["depth_only_check"]["lr_from_spatial_scale_ok"]
    assert math.isclose(r1["depth_only_check"]["xyz_lr"], 1.6e-4 * 4.95, rel_tol=1e-6)
    assert set(r1["pass"]) == {"psnr_ge_35", "median_rel_depth_le_0.5pct", "xyz_moves_depth_only", "xyz_moves_full_fit"}
    assert (tmp_path / "vse" / "s1" / "metrics.json").exists() and (tmp_path / "vse" / "s1" / "grid.jpg").exists()
    assert grids["grid.jpg"][0] == 6 and "4 training cameras, 1 held-out probes" in grids["grid.jpg"][1]
    assert r1["depth_only_check"]["gap_closed"] >= 0.1
    r2 = vse_s1.run_s1b(ctx, len(vse_s1.S1B_ARMS))
    assert r2["table"]["table_rows"] > 500 and r2["table"]["normal_angle_to_up_deg"] < 1.0
    assert r2["table"]["patch_border_share"] < 0.05 and r2["table"]["search_radius"] == 5.0
    assert "key_cube_visible_share" in r2["table"] and r2["table"]["cube_candidates"]
    # held-out training cameras are not prior cameras; the prior's own cameras are reported apart
    assert r2["train_see_edit"] == 14 and len(r2["heldout_train"]) == 2 and r2["prior_train_cameras"] == 12
    assert not set(r2["heldout_train"]) & set(r2["train_prior_fit_cameras"])
    assert "train_prior_fit" in r2["priors_on"]
    assert r2["S"]["voxels"] > 0 and len(r2["targets"]) == 33
    assert r2["arms"] == list(vse_s1.S1B_ARMS)
    # metric audit: the original model has no outliers under either definition, its diagnostic is empty
    od = r2["original_model"]["outlier_diag_train_probe"]
    assert od["old"]["n_outlier"] == 0 and od["tol"]["n_outlier"] == 0 and od["old"]["n_region"] > 0
    assert r2["original_model"]["mean_train_probe"]["outlier_share_5pct_unchanged_tol"] == 0.0
    assert r2["unchanged_metric"]["tol_px"] == 1 and ctx.label_cache          # teacher labels were rendered
    assert set(int(v) for lab in ctx.label_cache.values() for v in lab.unique()) <= {-1, 0, 1, 2}
    for arm in vse_s1.S1B_ARMS:
        assert r2[arm]["fit"]["iterations"] == 12
        assert (tmp_path / "vse" / "s1b" / f"grid_{arm}.jpg").exists()
        assert grids[f"grid_{arm}.jpg"][0] >= 6                    # >= 5 views + the arc frame despite 1 probe
        assert set(r2[arm]["pass"]) == {"cube_err_le_1cm", "table_err_le_1cm", "unchanged_outliers_le_3pct",
                                        "in_S_unedited_outliers_le_3pct", "floater_mass_le_1pct",
                                        "probe_metrics_non_empty"}
        assert r2[arm]["mean_train_probe"]["outlier_share_5pct_in_S_unedited"] is not None
        seeded = vse_s1.S1B_ARMS[arm][3]
        assert r2[arm]["config"]["seed_from_depth"] is seeded and (r2[arm]["seeds"] is not None) is seeded
        if seeded:
            assert r2[arm]["seeds"]["seeds"] > 0 and r2[arm]["fit"]["rows_start"] == g0._xyz.shape[0] + \
                r2[arm]["seeds"]["seeds"]
        else:
            assert r2[arm]["fit"]["rows_start"] == g0._xyz.shape[0]
        tr = r2[arm]["fit"]["trace"]                                # K0 cube trace: it 1 + the final value
        assert tr[0]["it"] == 1 and tr[-1].get("final") and "k0_cube_err_cm" in tr[-1]
        assert ("k0_cube_err_vs_dhat_cm" in tr[-1]) is (vse_s1.S1B_ARMS[arm][1] is not None)
        assert r2[arm]["pass"]["probe_metrics_non_empty"] is (r2[arm]["probe_heldout"]["edit_median_err_cm"] is not None)
        assert "densify_new_in_S" in r2[arm]["fit"] and r2[arm]["config"]["s_xyz_mult"] == 3.0
        has_d = "d" in r2[arm]["fit"]["final_losses"]
        assert has_d == (vse_s1.S1B_ARMS[arm][1] is not None), arm  # L_d only in the depth arms
        assert r2[arm]["mean_train_probe"]["edit_cov_share"] is not None
        # fixed and old unchanged-outlier metrics, the pooled breakdown (bins partition the outliers), the grid column
        mt = r2[arm]["mean_train_probe"]
        assert mt["outlier_share_5pct_unchanged_tol"] is not None and mt["outlier_share_5pct_unchanged"] is not None
        assert set(r2[arm]["pass_old_metric"]) == {"unchanged_outliers_le_3pct", "in_S_unedited_outliers_le_3pct"}
        for kind in ("old", "tol"):
            d = r2[arm]["outlier_diag_train_probe"][kind]
            assert set(d) >= {"sign", "dist", "disc", "label", "alpha", "n_outlier", "n_region"}
            for c in vg.OUTLIER_BINS:
                assert sum(v["base"] or 0 for v in d[c].values()) == pytest.approx(1.0)
                if d["n_outlier"]:
                    assert sum(v["share"] for v in d[c].values()) == pytest.approx(1.0)
        assert grids[f"grid_{arm}.jpg"][2][-1] == vse_s1.OUTLIER_TITLE
        assert len(grids[f"grid_{arm}.jpg"][2]) == len(vse_s1.GRID_TITLES) + len(vse_s1.S1B_EXTRA_TITLES) + 1
        spec = vse_s1.S1B_ARMS[arm]
        lock = r2[arm]["config"]["lockout"]
        assert (lock is not None) is spec.lockout
        if spec.lockout:                                # original rows far from the edit are locked, seeds are free
            assert 0 < lock["locked_rows"] < g0._xyz.shape[0] and lock["free_new_rows"] == r2[arm]["seeds"]["seeds"]
            assert lock["free_original_rows"] > 0
        assert r2[arm]["config"]["fs_cams"] == (3 if spec.fs2 else 1)
        assert r2[arm]["config"]["fs_two_sided_tau"] == (0.01 if spec.fs2 else None)
    assert r2["priors_on_depth_strong"]["config"]["lambda_d"] == 1.0 and r2["priors_on_depth"]["config"]["lambda_d"] == 0.2
    assert r2["priors_on_depth_noisy"]["config"]["eps_s"] == 0.1 and r2["priors_on_depth_noisy"]["config"]["sigma_rel"] == 0.01
    # the noisy arm's bars include its own target error; clean arms keep 1 cm
    assert r2["priors_on_depth"]["pass_bars_cm"] == {"cube": 1.0, "table": 1.0}
    nz = r2["depth_targets"]["noisy"]
    assert r2["priors_on_depth_noisy"]["pass_bars_cm"]["cube"] == max(1.0, (nz["dhat_cube_median_err_cm"] or 0) + 0.5)
    assert r2["priors_on_depth_noisy"]["seeds"]["rel_gap"] == 3.0 * 0.01
    # the S xyz multiplier ran in every S1b fit, with the S test on the pre-step centres (a subset of the rows)
    assert mult_calls and all(m == 3.0 for m, _, _ in mult_calls) and any(0 < k < n for _, k, n in mult_calls)
    # clean target = the GT depth on its pixels; the noisy one is off by the noise
    assert r2["depth_targets"]["clean"]["dhat_median_err_cm"] < 1e-3
    assert r2["depth_targets"]["noisy"]["dhat_median_err_cm"] > r2["depth_targets"]["clean"]["dhat_median_err_cm"]
    assert 0 < r2["depth_targets"]["clean"]["mask_share_mean"] <= 1
    for d in ("clean", "noisy"):
        assert (tmp_path / "vse" / "s1b" / f"depth_targets_{d}.jpg").exists() and grids[f"depth_targets_{d}.jpg"][0] >= 5
    assert "priors_off_clearly_worse" in r2["pass"] and set(r2["pass"]["per_arm"]) == set(vse_s1.S1B_ARMS)
    m = json.load(open(tmp_path / "vse" / "s1b" / "metrics.json"))
    assert m["units_per_m_verified"] is False and m["gt_cube_rows"]["rows"] == 512
    cmp_ = json.load(open(tmp_path / "vse" / "s1b" / "comparison.json"))
    assert set(cmp_["rows"]) == {"original", *vse_s1.S1B_ARMS} and cmp_["rows"]["original"]["iters"] is None
    assert cmp_["rows"]["priors_on_depth_noisy"]["U_mean_on_mask"] is not None and cmp_["rows"]["priors_on"]["seeds"] is None
    assert set(cmp_["k0_cube_trace"]) == set(vse_s1.S1B_ARMS)
    assert set(cmp_["outlier_diag"]) == {"original", *vse_s1.S1B_ARMS} and set(cmp_["pass_old_metric"]) == set(vse_s1.S1B_ARMS)
    assert cmp_["rows"]["priors_on_depth_lockout"]["locked_rows"] > 0 and cmp_["rows"]["priors_on_depth"]["locked_rows"] is None
    assert "unch_out_tol" in cmp_["rows"]["original"] and "old_out_on_disc" in cmp_["rows"]["priors_on"]
    assert {"gtch_out", "gtch_out_probe", "in_S_gt_differs"} <= set(cmp_["rows"]["priors_on"])
    assert "outlier_share_5pct_gt_changed_unedited" in r2["priors_on"]["mean_train_probe"]
    assert "outlier_share_5pct_train_tol" in r1
    # an arm subset runs only those fits; an unknown arm stops the script
    args.s1b_arms = "priors_on_depth"
    r3 = vse_s1.run_s1b(ctx, 1)
    assert r3["arms"] == ["priors_on_depth"] and "priors_off_clearly_worse" not in r3["pass"]
    args.s1b_arms = "priors_on+priors_off_depth"                    # '+' joins arms too (sbatch --export)
    assert vse_s1.s1b_arms(args) == ["priors_on", "priors_off_depth"]
    args.s1b_arms = "priors_on,nope"
    with pytest.raises(SystemExit):
        vse_s1.s1b_arms(args)
    # a model whose wall moved: unchanged outliers under both metrics, the outlier map marks them
    g, _ = vse_s1.fresh_model(ctx)
    with torch.no_grad():
        g._xyz[g._xyz[:, 1] > 2.9, 1] += 0.5
    names = {c.image_name for c in ctx.train}
    ev, mp = vse_s1.evaluate(ctx, g, ctx.train, {}, keep_maps=names)
    assert ev["outlier_share_5pct_unchanged_tol"] > 0 and ev["outlier_share_5pct_unchanged"] >= \
        ev["outlier_share_5pct_unchanged_tol"]
    assert sum(v["share"] or 0 for v in ev["outlier_diag"]["tol"]["sign"].values()) == pytest.approx(1.0)
    codes = torch.cat([mp[n]["outl"].flatten() for n in names])
    assert ((codes == vse_s1.OUTL_FRONT) | (codes == vse_s1.OUTL_BEHIND)).any() and (codes == vse_s1.OUTL_UNCH).any()
    assert vse_s1.outlier_tile(mp[ctx.train[0].image_name]["outl"]).size == (64, 48)
    # GT changed outside the edit mask (S1b review): dropped from the unchanged metric, scored against D_gt instead;
    # the original model keeps D0 there, so most of the changed patch is an outlier against D_gt
    refs_g = {}
    for c in ctx.train:
        D0c = ctx.teacher.get(c.image_name, "cpu")["D0"].clone()
        D0c[10:30, 10:40] *= 1.5
        refs_g[c.image_name] = {"D": D0c, "edit": torch.zeros_like(D0c, dtype=torch.bool)}
    ev0, mp0 = vse_s1.evaluate(ctx, ctx.g0, ctx.train, refs_g, keep_maps=names)
    assert ev0["gt_changed_unedited_px"] > 0 and ev0["outlier_share_5pct_gt_changed_unedited"] > 0.5
    assert ev0["outlier_share_5pct_unchanged_tol"] == 0.0 and ev0["unchanged_gt_differs_share"] > 0
    codes0 = torch.cat([mp0[n]["outl"].flatten() for n in names])
    assert (codes0 == vse_s1.OUTL_GTCH_OUT).any() and not ((codes0 == vse_s1.OUTL_FRONT) | (codes0 == vse_s1.OUTL_BEHIND)).any()
    ev1, _ = vse_s1.evaluate(ctx, ctx.g0, ctx.train, {})
    assert ev1["outlier_share_5pct_gt_changed_unedited"] is None and ev1["gt_changed_unedited_px"] == 0
    # default arms: the five of the outlier follow-up (all others stay selectable)
    p2 = ArgumentParser()
    vse_s1.add_args(p2)
    assert vse_s1.s1b_arms(p2.parse_args([])) == vse_s1.S1B_DEFAULT == [
        "priors_on_depth", "priors_on_depth_noisy", "priors_on_depth_lockout", "priors_on_depth_noisy_lockout",
        "priors_on_depth_fs2"]
    assert set(vse_s1.S1B_DEFAULT) <= set(vse_s1.S1B_ARMS)


# ====================================================================== growth arms: birth log, needle cap, L_aniso
def _elongated_model(ratio=10.0):
    """make_model with every row's axes (s, s / ratio, s / (2 ratio)) along random permutations of x, y, z (even rows
    small: clone; odd rows large: split), so the largest axis is not always axis 0."""
    g = make_model()
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for i in range(N):
            s1 = 1e-3 if i % 2 == 0 else 1e-1
            perm = torch.randperm(3, generator=gen)
            g._scaling[i, perm] = torch.log(torch.tensor([s1, s1 / ratio, s1 / (2 * ratio)]))
    return g


def _ratio(g):
    s = g.get_scaling.detach().topk(2, dim=1).values
    return s[:, 0] / s[:, 1]


@needs_model
def test_birth_log_after_densify_and_prune():
    from beags.vse_anchor import BIRTH_CLONE, BIRTH_ORIGINAL, BIRTH_SPLIT
    g = make_model()
    anc = AnchorState(g)
    assert g.extras["vg_birth"].dtype == torch.int8 and g._extras_default["vg_birth"] == "zero"
    assert bool((anc.birth == BIRTH_ORIGINAL).all()) and torch.equal(anc.birth_scale, g.get_scaling.detach())
    scale0 = {int(c): g.get_scaling.detach()[i].clone() for i, c in enumerate(code_of(g))}
    set_grad_stats(g)
    res = anc.densify(0.0, 1.0, iteration=7)
    assert res["clamped"] == 0
    born, codes = anc.born_it == 7, code_of(g)
    # even codes cloned (small), odd codes split (large): the birth type follows the densifier, not the size
    assert bool((anc.birth[born & (codes % 2 == 0)] == BIRTH_CLONE).all())
    assert bool((anc.birth[born & (codes % 2 == 1)] == BIRTH_SPLIT).all())
    assert int((anc.birth == BIRTH_CLONE).sum()) == res["clone"] == N // 2
    assert int((anc.birth == BIRTH_SPLIT).sum()) == res["new"] - res["clone"] == 2 * (N // 2)
    assert bool((anc.birth[~born] == BIRTH_ORIGINAL).all())
    # birth scale: all 3 axes at birth (clone = the parent's, split = the parent's / 1.6); originals keep theirs
    assert torch.equal(anc.birth_scale[born], g.get_scaling.detach()[born])
    for i in torch.nonzero(born & (codes % 2 == 1)).squeeze(1).tolist():
        assert torch.allclose(anc.birth_scale[i], scale0[int(codes[i])] / 1.6, rtol=1e-5)
    for i in torch.nonzero(~born).squeeze(1).tolist():
        assert torch.equal(anc.birth_scale[i], scale0[int(codes[i])])
    # prune keeps every row's log aligned with the row (code, birth type, birth scale travel together)
    from collections import Counter
    rows = lambda: [(int(c), int(b), tuple(s.tolist())) for c, b, s in zip(code_of(g), anc.birth, anc.birth_scale)]
    before = rows()
    drop = torch.zeros(g._xyz.shape[0], dtype=torch.bool)
    drop[::3] = True
    anc.prune(drop)
    after = rows()
    assert Counter(after) == Counter(r for r, d in zip(before, drop.tolist()) if not d)
    assert len(after) == g._xyz.shape[0] == anc.birth.shape[0] == anc.birth_scale.shape[0]


@needs_model
def test_densify_defaults_equal_raw_gw_clone_split():
    """Default densify (no birth cap) = GW's own clone + split on the same rows and random stream, bit for bit: the
    birth log only adds extras."""
    ga, gb = make_model(), make_model()
    anc = AnchorState(ga)
    set_grad_stats(ga)
    set_grad_stats(gb)
    torch.manual_seed(11)
    anc.densify(0.0, 1.0, iteration=3)
    torch.manual_seed(11)
    p0 = gb._xyz.shape[0]
    grads = gb.xyz_gradient_accum / gb.denom
    grads_abs = gb.xyz_gradient_accum_abs / gb.denom
    q = torch.quantile(grads_abs.reshape(-1), torch.tensor(0.0))
    gb.densify_and_clone_radegs(grads, 0.0, grads_abs, q, 1.0)
    p1 = gb._xyz.shape[0]
    gb._opacity.data[p0:p1] = gb.inverse_opacity_activation(torch.full((p1 - p0, 1), 0.05))
    gb.densify_and_split_radegs(grads, 0.0, grads_abs, q, 1.0)
    for attr in ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation", "_gaussian_features"):
        assert torch.equal(getattr(ga, attr), getattr(gb, attr)), attr
    assert torch.equal(ga.filter_3D, gb.filter_3D)


@needs_model
def test_birth_ratio_clamp_caps_children_only():
    from beags.vse_anchor import clamp_axis_ratio
    g = _elongated_model(10.0)
    anc = AnchorState(g)
    locked = torch.zeros(N, dtype=torch.bool)
    locked[[0, 3]] = True
    anc.lock(locked, color=True, geom=True)
    set_grad_stats(g)
    torch.manual_seed(0)
    res = anc.densify(0.0, 1.0, iteration=9, birth_ratio_max=3.0)
    born = anc.born_it == 9
    assert res["new"] > 0 and res["clamped"] == res["new"]         # every child had ratio 10 (clone and split keep it)
    r = _ratio(g)
    assert bool((r[born] <= 3.0 * (1 + 1e-5)).all()) and torch.allclose(r[born], torch.full_like(r[born], 3.0))
    assert torch.allclose(r[~born], torch.full_like(r[~born], 10.0), rtol=1e-4)     # parents untouched
    anc.assert_locked_intact()
    # the middle and short axes are kept; the snapshot, lock reference and birth scale are the clamped values
    s = g.get_scaling.detach()[born]
    srt = s.sort(dim=1, descending=True).values
    codes = code_of(g)[born]
    for k, c in enumerate(codes.tolist()):
        s1 = 1e-3 if c % 2 == 0 else 1e-1 / 1.6
        assert torch.allclose(srt[k, 1:], torch.tensor([s1 / 10, s1 / 20]), rtol=1e-4)
    assert torch.equal(anc.birth_scale[born], s)
    assert torch.equal(g.extras["vse_snap_scale"][born], s.max(dim=1).values)
    assert torch.equal(g.extras["vse_lock_scaling"][born], g._scaling.detach()[born])
    # the parameter is still the optimizer's (in-place edit): a step runs
    assert any(grp["params"][0] is g._scaling for grp in g.optimizer.param_groups)
    random_grads(g)
    anc.optimizer_step(torch.ones(g._xyz.shape[0], dtype=torch.bool))
    anc.assert_locked_intact()
    with pytest.raises(ValueError):
        anc.densify(0.0, 1.0, iteration=10, birth_ratio_max=0.5)
    assert clamp_axis_ratio(g, torch.zeros(g._xyz.shape[0], dtype=torch.bool), 2.0) == 0


@needs_model
def test_aniso_loss_value_and_gradient():
    from beags.vse_anchor import log_axis_ratio
    g = make_model()
    with torch.no_grad():
        g._scaling.copy_(torch.log(torch.tensor([0.1, 0.1, 0.05])).expand(N, 3))       # ratio 1 everywhere
        g._scaling[0] = torch.log(torch.tensor([0.01, 0.1, 0.001]))                     # original row, ratio 10
        g._scaling[1] = torch.log(torch.tensor([0.1, 0.01, 0.005]))                     # born in the fit, ratio 10
        g._scaling[2] = torch.log(torch.tensor([0.2, 0.01, 0.005]))                     # locked geometry, ratio 20
    anc = AnchorState(g)
    anc.lock(torch.tensor([i == 2 for i in range(N)]), color=False, geom=True)
    anc.born_it[1] = 0
    anc.begin_aniso(5.0)
    assert torch.allclose(log_axis_ratio(g)[:3], torch.log(torch.tensor([10.0, 10.0, 20.0])))
    loss = anc.aniso_loss(5.0)
    # row 0 keeps its own start ratio 10 (no loss), row 1 pays log(10 / 5), row 2 is locked: mean over 11 free rows
    assert math.isclose(float(loss), math.log(2.0) / (N - 1), rel_tol=1e-5)
    loss.backward()
    gr = g._scaling.grad
    assert gr[1, 0] > 0 and gr[1, 1] < 0 and gr[1, 2] == 0     # descent shrinks s1 and grows s2
    assert bool((gr[[0, 2]] == 0).all()) and bool((gr[3:] == 0).all())
    # an original row stretched past its own start ratio pays the excess only
    g._scaling.grad = None
    with torch.no_grad():
        g._scaling[0, 0] = math.log(0.2)                       # ratio 10 -> 20 (s1 = 0.2 on axis 0, s2 = 0.01)
        g._scaling[0, 1] = math.log(0.01)
    assert math.isclose(float(anc.aniso_loss(5.0)), (math.log(2.0) + math.log(2.0)) / (N - 1), rel_tol=1e-5)
    anc.end_aniso()
    assert "vse_aniso_logr0" not in g.extras and "vse_aniso_logr0" not in g._extras_default
    # without the start ratios every free row uses the plain ratio
    assert math.isclose(float(anc.aniso_loss(5.0)), (math.log(4.0) + math.log(2.0)) / (N - 1), rel_tol=1e-5)


@needs_model
def test_aniso_prune_mask_born_old_needles_only():
    g = make_model()
    with torch.no_grad():
        g._scaling.copy_(torch.log(torch.tensor([0.1, 0.1, 0.05])).expand(N, 3))
        for i in range(6):
            g._scaling[i] = torch.log(torch.tensor([0.2, 0.01, 0.005]))     # ratio 20 > 2 x 5
        g._scaling[6] = torch.log(torch.tensor([0.08, 0.01, 0.005]))        # ratio 8 < 10
    anc = AnchorState(g)
    anc.born_it[[0, 1, 3, 4, 6]] = torch.tensor([0, 250, 0, 0, 0], dtype=torch.int32)
    anc.lock(torch.tensor([i == 3 for i in range(N)]), color=False, geom=True)   # locked geometry
    anc.lock(torch.tensor([i == 4 for i in range(N)]), color=True, geom=False)   # locked colour
    # 0: born, old, needle -> pruned; 1: too young; 2, 5: original rows; 3, 4: locked; 6: below 2 r
    m = anc.aniso_prune_mask(300, 10.0, newborn_grace=200)
    assert m.tolist() == [i == 0 for i in range(N)]
    codes = code_of(g)
    assert anc.prune(m, 300, newborn_grace=200) == 1 and 0 not in code_of(g).tolist()
    assert sorted(code_of(g).tolist()) == sorted(codes[1:].tolist())


@needs_model
def test_old_state_without_birth_log_loads(tmp_path, monkeypatch):
    """vse_s2.load_state on a state saved before the birth log: BIRTH_ORIGINAL + current scales on the saved rows,
    BIRTH_SEED on seed rows; a new state keeps its log (clone / split children) through save / load."""
    import vse_s1
    import vse_s2
    from beags.vse_anchor import BIRTH_CLONE, BIRTH_ORIGINAL, BIRTH_SEED, BIRTH_SPLIT
    ctx = _growth_ctx(monkeypatch)
    g, anc = vse_s1.fresh_model(ctx)
    assert bool((anc.birth == BIRTH_ORIGINAL).all())
    with torch.no_grad():
        g._scaling[:20] = math.log(0.01)                     # small rows clone, the rest (0.05 > 0.0495) split
    set_grad_stats(g, 0.0)
    g.xyz_gradient_accum_abs[:40] = 1.0
    res = anc.densify(None, ctx.extent, 5, abs_top_frac=0.02)
    assert res["new"] > 0
    path = str(tmp_path / "state.pt")
    vse_s2.save_state(path, g, anc, {})
    st = torch.load(path, weights_only=False)
    assert st["extras"]["vg_birth"].dtype == torch.int8 and st["extras"]["vg_birth_scale"].shape == (g._xyz.shape[0], 3)
    seed = {"xyz": torch.randn(5, 3) * 0.1, "rgb": torch.rand(5, 3), "spacing": torch.full((5,), 0.02)}
    g2, anc2, _ = vse_s2.load_state(ctx, path, seed=seed)
    n0 = g._xyz.shape[0]
    assert torch.equal(anc2.birth[:n0], anc.birth) and torch.equal(anc2.birth_scale[:n0], anc.birth_scale)
    assert bool((anc2.birth[n0:] == BIRTH_SEED).all()) and set(anc2.birth[:n0].tolist()) >= {BIRTH_CLONE, BIRTH_SPLIT}
    assert torch.allclose(anc2.birth_scale[n0:], torch.full((5, 3), 0.6 * 0.02))
    # the same state without the log (saved before it existed)
    for k in ("vg_birth", "vg_birth_scale"):
        st["extras"].pop(k)
        st["extras_default"].pop(k)
    torch.save(st, path)
    g3, anc3, _ = vse_s2.load_state(ctx, path, seed=seed)
    assert bool((anc3.birth[:n0] == BIRTH_ORIGINAL).all()) and bool((anc3.birth[n0:] == BIRTH_SEED).all())
    assert torch.equal(anc3.birth_scale, g3.get_scaling.detach())
    for attr in ("_xyz", "_scaling", "_opacity", "_features_dc"):
        assert torch.equal(getattr(g3, attr), getattr(g2, attr)), attr
    anc3.assert_locked_intact()
    # fresh_model's seed rows are logged too
    g4, anc4 = vse_s1.fresh_model(ctx, seed=seed)
    assert bool((anc4.birth[-5:] == BIRTH_SEED).all()) and bool((anc4.birth[:-5] == BIRTH_ORIGINAL).all())


def _growth_ctx(monkeypatch, **flags):
    """Minimal vse_s1 context for fit() on the toy scene, CPU, fake renderer, priors off (no teacher needed)."""
    import vse_s1
    from arguments import OptimizationParams as OP
    monkeypatch.setattr(vse_s1, "DEV", "cpu")
    monkeypatch.setattr(vg, "render_geom", _fake_render_geom)
    monkeypatch.setattr(vg, "depth_normal_loss", lambda cam, pkg: pkg["median_depth"].sum() * 0)
    monkeypatch.setattr(vse_s1, "photo_loss", lambda img, gt, lambda_dssim=0.2: (img - gt).abs().mean())
    setup0 = GaussianModel.training_setup

    def setup_dense(self, args):
        setup0(self, args)
        groups = [{"params": grp["params"], "lr": grp["lr"], "name": grp["name"]}
                  for grp in self.optimizer.param_groups]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
    monkeypatch.setattr(GaussianModel, "training_setup", setup_dense)
    parser = ArgumentParser()
    vse_s1.add_args(parser)
    argv = ["--densify_every", "4", "--densify_from", "4", "--newborn_grace", "2", "--lambda_mv", "0",
            "--densify_top", "0.05"]
    for k, v in flags.items():
        argv += [f"--{k}", str(v)]
    args = parser.parse_args(argv)
    g0 = _toy_scene_model()
    for p in (g0._xyz, g0._features_dc, g0._features_rest, g0._opacity, g0._scaling, g0._rotation):
        p.requires_grad_(False)
    up = np.array([0, 0, 1.0])
    fov = 2 * math.atan(64 / (2 * 50.0)), 2 * math.atan(48 / (2 * 50.0))
    ring = [mcp.look_at_w2c(np.array([4 * math.cos(a), 4 * math.sin(a), 2.5]), np.zeros(3), up)
            for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    cams = [_FakeCam(w, *fov, 64, 48, f"img{k:02d}", k) for k, w in enumerate(ring)]
    n = g0._xyz.shape[0]
    opt = OP(ArgumentParser())
    ctx = vse_s1.Ctx(g0=g0, args=args, extent=4.95, opt_ft=opt, filter_cams=cams, train=cams,
                     pipe=Namespace(debug=False), base_front=torch.zeros(n, dtype=torch.bool), base_prune=torch.zeros(n, dtype=torch.bool),
                     arcs={}, teacher=None, probe_used=[])
    return ctx


def _growth_fit(ctx, n_iters=12, prune_until=None, seed=0):
    """fresh_model + fit on recoloured targets of the toy scene (photometric only); returns (g, anc, stats)."""
    import vse_s1
    torch.manual_seed(seed)
    g, anc = vse_s1.fresh_model(ctx)
    gen = torch.Generator().manual_seed(5)
    targets = []
    for cam in ctx.train:
        out = _fake_render_geom(cam, ctx.g0, None, colors=torch.rand(ctx.g0._xyz.shape[0], 3, generator=gen))
        targets.append({"cam": cam, "rgb": out["rgb"].detach().half(), "name": cam.image_name, "kind": "arc"})
    st = vse_s1.fit(ctx, g, anc, targets, n_iters, priors=False, prune_until=prune_until)
    return g, anc, st


@needs_model
def test_fit_growth_flags_default_off(monkeypatch):
    """Default flags: no flag counters, no L_aniso history, no per-fit extra left; explicitly-off values give the
    same model bit for bit (the flags are read from args, 0 = off)."""
    ga, anca, sa = _growth_fit(_growth_ctx(monkeypatch))
    assert sa["densify_new"] > 0 and sa["densify_clone"] + sa["densify_split"] == sa["densify_new"]
    assert not {"birth_clamped", "resplit_blocked", "aniso_pruned"} & set(sa)
    assert "aniso" not in sa["final_losses"] and "vse_aniso_logr0" not in ga.extras
    gb, ancb, sb = _growth_fit(_growth_ctx(monkeypatch, birth_ratio_max=0, resplit_grace=0, lambda_aniso=0,
                                           aniso_prune=0, aniso_ratio=7))
    for attr in ("_xyz", "_features_dc", "_opacity", "_scaling", "_rotation"):
        assert torch.equal(getattr(ga, attr), getattr(gb, attr)), attr
    assert torch.equal(anca.birth, ancb.birth)


@needs_model
def test_fit_resplit_grace_excludes_young_rows(monkeypatch):
    seen = []
    densify0 = AnchorState.densify

    def spy(self, max_grad, extent, iteration, candidates=None, **kw):
        young = (self.born_it >= 0) & (iteration - self.born_it < 6)
        seen.append((iteration, int((candidates & young).sum()), int(young.sum())))
        return densify0(self, max_grad, extent, iteration, candidates=candidates, **kw)
    monkeypatch.setattr(AnchorState, "densify", spy)
    _, _, st = _growth_fit(_growth_ctx(monkeypatch, resplit_grace=6))
    assert st["resplit_blocked"] > 0
    assert all(c == 0 for _, c, _ in seen) and any(y > 0 for _, _, y in seen)
    seen.clear()
    _growth_fit(_growth_ctx(monkeypatch))                       # default: young rows stay candidates
    assert any(c > 0 for _, c, _ in seen)


@needs_model
def test_fit_aniso_loss_logged_and_prune_before_final_only(monkeypatch):
    calls = []
    mask0 = AnchorState.aniso_prune_mask

    def spy(self, iteration, ratio, newborn_grace=200):
        calls.append((iteration, ratio, newborn_grace))
        return mask0(self, iteration, ratio, newborn_grace)
    monkeypatch.setattr(AnchorState, "aniso_prune_mask", spy)
    g, anc, st = _growth_fit(_growth_ctx(monkeypatch, lambda_aniso=0.1, aniso_ratio=4, aniso_prune=1))
    assert "aniso" in st["final_losses"] and "aniso_pruned" in st and "vse_aniso_logr0" not in g.extras
    assert [c[0] for c in calls] == [4, 8] and all(c[1] == 8.0 and c[2] == 2 for c in calls)   # not at 12 (final)
    calls.clear()
    _growth_fit(_growth_ctx(monkeypatch, aniso_prune=1), n_iters=12, prune_until=8)
    assert [c[0] for c in calls] == [4]                          # never at or after prune_until
    # the birth cap in a fit: every child's ratio <= the cap
    g, anc, st = _growth_fit(_growth_ctx(monkeypatch, birth_ratio_max=1.5))
    assert "birth_clamped" in st
    born = anc.born_it >= 0
    assert bool(born.any()) and bool((anc.birth_scale[born].topk(2, dim=1).values[:, 0] <=
                 1.5 * (1 + 1e-5) * anc.birth_scale[born].topk(2, dim=1).values[:, 1]).all())


@needs_model
def test_keep_loss_pulls_back_changed_rows_only():
    """L_keep (--lambda_keep): zero at the fit start; a moved original row pays (in its own sigma units) and its
    gradient points back; locked rows and rows born in the fit pay nothing; end_keep drops the start state."""
    g = make_model()
    anc = AnchorState(g)
    anc.lock(torch.tensor([i == 2 for i in range(N)]), color=True, geom=True)
    anc.born_it[3] = 0
    anc.begin_keep()
    assert float(anc.keep_loss("l1")) == 0.0
    with torch.no_grad():
        for r in (0, 2, 3):                                   # move an original, a locked and a born row
            g._xyz[r] += 0.5
            g._features_dc[r] += 0.3
    loss = anc.keep_loss("l1")
    assert float(loss) > 0
    loss.backward()
    assert bool((g._xyz.grad[0] > 0).all()) and bool((g._features_dc.grad[0] > 0).all())   # descent moves it back
    assert bool((g._xyz.grad[[2, 3]] == 0).all()) and bool((g._features_dc.grad[[2, 3]] == 0).all())
    assert float(anc.keep_loss("l2")) > 0
    anc.end_keep()
    assert not any(k.startswith("vse_keep_") for k in g.extras)
