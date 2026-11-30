#!/usr/bin/env python
"""CPU tests of the 2b-invert arm (adaptation/invert_core.py, adaptation/invert_complete.py), VoxHammer env, no GPU, no
trellis import (a toy sampler / toy pipeline stands in; test_invert_complete_trellis.py checks the real sampler).
Run one file, one thread:
    OMP_NUM_THREADS=1 python adaptation/tests/test_invert_complete.py          (pytest also collects test_*)"""
import contextlib
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPT = os.path.dirname(HERE)
sys.path.insert(0, ADAPT)
import complete_object as co  # noqa: E402
import invert_complete as inv  # noqa: E402
import invert_core as ic  # noqa: E402
import scene_object as so  # noqa: E402

gwf = co.gwf
PARAMS = {"steps": 25, "cfg_strength": 5.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0}


def rand_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def toy_frames(rng, s_n=0.53):
    c = np.array([0.3, -1.2, 2.0])
    frame = gwf.ObjectFrame(c, rand_rot(rng), 2.9)
    R = rand_rot(rng)
    sim = so.Similarity(R, s_n, -s_n * R @ c + [0.02, -0.01, 0.01])
    return frame, sim


# ---------------------------------------------------------------------------------------- toy sampler / pipeline
class ToySampler:
    """FlowEulerGuidanceIntervalSampler's formulas (flow_euler.py, guidance_interval_mixin.py), torch only."""

    def __init__(self, sigma_min=1e-5):
        self.sigma_min = sigma_min
        self.calls = 0

    def _base(self, model, x_t, t, cond=None, **kw):
        import torch
        self.calls += 1
        return model(x_t, torch.tensor([1000 * t] * x_t.shape[0], dtype=torch.float32), cond)

    def _inference_model(self, model, x_t, t, cond, neg_cond, cfg_strength, cfg_interval, **kw):
        if cfg_interval[0] <= t <= cfg_interval[1]:
            return (1 + cfg_strength) * self._base(model, x_t, t, cond) - cfg_strength * self._base(model, x_t, t, neg_cond)
        return self._base(model, x_t, t, cond)

    def sample_once(self, model, x_t, t, t_prev, cond=None, **kw):
        v = self._inference_model(model, x_t, t, cond, **kw)
        return SimpleNamespace(pred_x_prev=x_t - (t - t_prev) * v)

    def sample(self, model, noise, cond, neg_cond, steps, rescale_t, cfg_strength, cfg_interval, verbose=False):
        x = noise
        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        for i in range(steps):
            x = self.sample_once(model, x, t_seq[i], t_seq[i + 1], cond, neg_cond=neg_cond, cfg_strength=cfg_strength,
                                 cfg_interval=cfg_interval).pred_x_prev
        return SimpleNamespace(samples=x)


@contextlib.contextmanager
def toy_inject(sampler, num_images, num_steps, mode):
    """TrellisImageTo3DPipeline.inject_sampler_multi_image (trellis_image_to_3d.py:313-392) on the toy sampler."""
    old = sampler._inference_model
    if mode == "stochastic":
        idx = (np.arange(num_steps) % num_images).tolist()

        def f(model, x_t, t, cond, **kw):
            i = idx.pop(0)
            return old(model, x_t, t, cond[i:i + 1], **kw)
    else:
        def f(model, x_t, t, cond, neg_cond, cfg_strength, cfg_interval, **kw):
            pred = sum(sampler._base(model, x_t, t, cond[i:i + 1]) for i in range(len(cond))) / len(cond)
            if cfg_interval[0] <= t <= cfg_interval[1]:
                return (1 + cfg_strength) * pred - cfg_strength * sampler._base(model, x_t, t, neg_cond)
            return pred
    sampler._inference_model = f
    yield
    sampler._inference_model = old


class FakeSparse:
    """the SparseTensor arithmetic the samplers use: feats op feats / tensor / scalar, same coords."""

    def __init__(self, feats, coords):
        self.feats, self.coords = feats, coords

    @property
    def shape(self):
        import torch
        return torch.Size([1, self.feats.shape[1]])

    def _op(self, o, f):
        return FakeSparse(f(self.feats, o.feats if isinstance(o, FakeSparse) else o), self.coords)

    __add__ = lambda s, o: s._op(o, lambda a, b: a + b)  # noqa: E731
    __radd__ = __add__
    __sub__ = lambda s, o: s._op(o, lambda a, b: a - b)  # noqa: E731
    __mul__ = lambda s, o: s._op(o, lambda a, b: a * b)  # noqa: E731
    __rmul__ = __mul__
    __truediv__ = lambda s, o: s._op(o, lambda a, b: a / b)  # noqa: E731

    def replace(self, feats):
        return FakeSparse(feats, self.coords)


def target_flow(target_fn, sigma_min=1e-5):
    """a flow model that knows x0 = target_fn(x_t): v = (1 - s) eps - x0 with eps from x_t (straight path)."""
    def model(x, tt, cond):
        t = float(tt[0]) / 1000
        T = target_fn(x)
        return (1 - sigma_min) * (x - (1 - t) * T) / (sigma_min + (1 - sigma_min) * t) - T
    return model


class FakeGS:
    def __init__(self, coords):
        import torch
        c = coords[:, 1:].float()
        off = torch.linspace(-0.4, 0.4, 32)[:, None].repeat(1, 3) / 64
        self._xyz = ((c[:, None, :] + 0.5) / 64 - 0.5 + off[None]).reshape(-1, 3)
        n = self._xyz.shape[0]
        self.get_xyz = self._xyz
        self._features_dc = torch.linspace(-1, 1, n)[:, None, None].repeat(1, 1, 3)
        self.get_opacity = torch.full((n, 1), 0.9)
        self.get_scaling = torch.full((n, 3), 0.004)
        self._rotation = torch.zeros(n, 4)
        self.rots_bias = torch.tensor([1.0, 0, 0, 0])


def fake_backend(n_feat=1024):
    import torch
    ss_x0 = {}

    def enc(vox, sample_posterior=False):
        z = torch.nn.functional.max_pool3d(vox, 4) * 2 - 1
        ss_x0["T"] = z.repeat(1, 8, 1, 1, 1)
        return ss_x0["T"].clone()

    W = torch.from_numpy(np.random.default_rng(0).normal(size=(n_feat, 8)).astype(np.float32) / 30)
    sampler_ss, sampler_slat = ToySampler(), ToySampler()
    pipe = SimpleNamespace(device=torch.device("cpu"), sparse_structure_sampler=sampler_ss, slat_sampler=sampler_slat,
                           sparse_structure_sampler_params=dict(PARAMS), slat_sampler_params=dict(PARAMS),
                           slat_normalization={"mean": [0.5] * 8, "std": [2.0] * 8})
    pipe.models = {
        "sparse_structure_encoder": enc,
        "sparse_structure_decoder": lambda z: z[:, :1].repeat_interleave(4, 2).repeat_interleave(4, 3).repeat_interleave(4, 4),
        "sparse_structure_flow_model": target_flow(lambda x: ss_x0["T"]),
        "slat_encoder": lambda st, sample_posterior=False: FakeSparse(st.feats @ W, st.coords),
        "slat_flow_model": target_flow(lambda x: x * 0),
    }
    pipe.get_cond = lambda imgs: {"cond": torch.randn(len(imgs), 5, 4), "neg_cond": torch.zeros(len(imgs), 5, 4)}
    pipe.inject_sampler_multi_image = lambda name, K, n, mode="stochastic": toy_inject(getattr(pipe, name), K, n, mode)
    pipe.decode_slat = lambda slat, formats: {"gaussian": [FakeGS(slat.coords)]}

    def extract(render):
        V, _ = so.read_mesh_ply(os.path.join(render, "voxels.ply"))
        idx = ((V.astype(np.float32) + 0.5) * 64).astype(np.int64)
        np.savez_compressed(os.path.join(render, "features.npz"), indices=idx.astype(np.uint8),
                            patchtokens=np.random.default_rng(1).normal(size=(len(idx), n_feat)).astype(np.float16))
    return SimpleNamespace(extract_features=extract, load_pipeline=lambda p: pipe, SparseTensor=FakeSparse), pipe


# ------------------------------------------------------------------------------------------------- tests
def test_snap_up_schedule():
    ts = ic.schedule(25, 3.0)
    ref = np.linspace(1, 0, 26)
    assert np.allclose(ts, 3 * ref / (1 + 2 * ref)) and ts[0] == 1 and ts[-1] == 0
    assert ic.snap_up(1.0) == (0, 1.0)
    for t0, (i, te) in {0.7: (14, 0.7021), 0.5: (18, 0.5385), 0.9: (6, 0.9048)}.items():
        i0, t_eff = ic.snap_up(t0)
        assert i0 == i and abs(t_eff - te) < 1e-4 and t_eff >= t0
    for t0 in np.linspace(0.01, 1, 57):
        i0, t_eff = ic.snap_up(t0)
        assert t_eff >= t0 - 1e-12 and (i0 == 25 or ts[i0 + 1] < t0)  # smallest grid t >= t0
    for bad in (0.0, -0.1, 1.2):
        try:
            ic.snap_up(bad)
            assert False, bad
        except ValueError:
            pass
    # VoxHammer skip_step = i (edit_pipeline.py:379-387): t_seq[skip_step:] starts at our t_seq[i]
    for i in range(25):
        t_seq = np.linspace(1, 0, 26)
        t_seq = (3.0 * t_seq / (1 + 2.0 * t_seq))[i:]
        assert ic.snap_up(t_seq[0])[0] == i
    assert ic.n_cfg_steps(0, PARAMS) == 19 and ic.n_cfg_steps(18, PARAMS) == 1 and ic.n_cfg_steps(19, PARAMS) == 0


def test_noise_to_matches_flow_parametrisation():
    rng = np.random.default_rng(0)
    s = ic.SIGMA_MIN
    for t in rng.uniform(0.01, 0.99, 20):
        x0, eps = rng.normal(size=(5, 8)), rng.normal(size=(5, 8))
        xt = ic.noise_to(x0, eps, t)
        v = (1 - s) * eps - x0  # the straight-path velocity
        # flow_euler.py _v_to_xstart_eps
        eps_r = (1 - t) * v + xt
        x0_r = (1 - s) * xt - (s + (1 - s) * t) * v
        assert np.allclose(eps_r, eps) and np.allclose(x0_r, x0)
    x0, eps = rng.normal(size=8), rng.normal(size=8)
    assert np.allclose(ic.noise_to(x0, eps, 1.0), eps) and np.allclose(ic.noise_to(x0, eps, 0.0), x0 + s * eps)


def test_denoise_from_equals_reference_and_counts():
    import torch
    torch.manual_seed(0)
    A = torch.randn(6, 6) * 0.1

    def model(x, tt, cond):  # linear, condition-dependent
        return x @ A + cond.mean() * 0.3 + tt[:, None] * 1e-4

    cond = {"cond": torch.randn(4, 3), "neg_cond": torch.zeros(1, 3)}
    x = torch.randn(1, 6)
    s = ToySampler()
    ref = s.sample(model, x, cond["cond"][:1], cond["neg_cond"], 25, 3.0, 5.0, [0.5, 1.0]).samples
    got = ic.denoise_from(s, model, x, 0, {"cond": cond["cond"][:1], "neg_cond": cond["neg_cond"]}, PARAMS)
    assert torch.allclose(got, ref, atol=0)
    # from index k == the reference loop continued from the state at ts[k]
    ts = ic.schedule(25, 3.0)
    for k in (6, 14, 18, 24):
        y = x.clone()
        for i in range(k, 25):
            y = s.sample_once(model, y, ts[i], ts[i + 1], cond["cond"][:1], neg_cond=cond["neg_cond"], cfg_strength=5.0,
                              cfg_interval=[0.5, 1.0]).pred_x_prev
        assert torch.allclose(ic.denoise_from(s, model, x, k, {"cond": cond["cond"][:1], "neg_cond": cond["neg_cond"]},
                                              PARAMS), y)
    # multidiffusion: steps x K conditional calls + one negative per CFG step
    for k0 in (0, 14, 18):
        s.calls = 0
        with toy_inject(s, 4, 25 - k0, "multidiffusion"):
            ic.denoise_from(s, model, x, k0, cond, PARAMS)
        assert s.calls == (25 - k0) * 4 + ic.n_cfg_steps(k0, PARAMS)
        assert s._inference_model == ToySampler._inference_model.__get__(s)  # injection removed
    # stochastic: one view per step, the view list is consumed exactly
    with toy_inject(s, 4, 11, "stochastic"):
        ic.denoise_from(s, model, x, 14, cond, PARAMS)
    # strength anchor: cells in the mask follow noise_to until t_eff, the others start from noise
    x0, eps = torch.randn(1, 2, 4, 4, 4), torch.randn(1, 2, 4, 4, 4)
    m = torch.zeros(1, 1, 4, 4, 4)
    m[..., :2] = 1
    i0, te = ic.snap_up(0.7)
    an = ic.strength_anchor(m, x0, eps, te)
    y = an(torch.randn(1, 2, 4, 4, 4), te)
    assert torch.allclose(y[..., :2], ic.noise_to(x0, eps, te)[..., :2])
    z = torch.randn(1, 2, 4, 4, 4)
    assert torch.equal(an(z, ts[i0 + 1]), z)
    # reverse ODE: one state per grid t, x0 at t = 0; a straight-path model started at its own x0 stays on the
    # path x_t = (1 - t) x0 (its eps estimate is 0); a general model == the reverse Euler loop written out
    T = torch.randn(1, 6)
    c1 = {"cond": cond["cond"][:1], "neg_cond": cond["neg_cond"]}
    traj = ic.invert_ss(s, target_flow(lambda x: T), T, c1, PARAMS, cfg=0.0)
    assert len(traj) == 26 and torch.equal(traj[25], T)
    for i in range(26):
        assert torch.allclose(traj[i], (1 - ts[i]) * T, atol=1e-4)
    traj = ic.invert_ss(s, model, x, c1, PARAMS, cfg=2.0)
    y = x.clone()
    for i in range(25, 0, -1):
        y = s.sample_once(model, y, ts[i], ts[i - 1], c1["cond"], neg_cond=c1["neg_cond"], cfg_strength=2.0,
                          cfg_interval=[0.5, 1.0]).pred_x_prev
        assert torch.allclose(traj[i - 1], y)


def test_known_to_n64_toy_and_frame_roundtrip():
    rng = np.random.default_rng(1)
    frame, sim = toy_frames(rng)
    q = rng.uniform(-0.5, 0.5, (500, 3))
    assert np.allclose(co.obj_to_n(co.n_to_obj(q, sim, frame), sim, frame), q, atol=1e-12)
    res, r_obj, w = 128, 0.3, 1.0 / 128
    p = gwf.voxel_centres(res)
    known = (np.abs(np.linalg.norm(p, axis=1) - r_obj) < w).reshape((res,) * 3)
    to_obj = lambda x: co.n_to_obj(x, sim, frame)  # noqa: E731
    to_n = lambda x: co.obj_to_n(x, sim, frame)  # noqa: E731
    src, pull, push = ic.known_to_n64(known, to_obj, to_n)
    assert src.sum() > 500
    # every known centre lands in a source voxel (push)
    kN = to_n(p[known.ravel()])
    assert src[tuple(ic.grid_keys(kN).T)].all()
    # source voxel centres within one TRELLIS voxel of the analytic shell (radius in N = r_obj * scale * s)
    rN = r_obj * frame.scale * sim.s
    cN = ic.grid_centres(src)
    centre_N = to_n(np.zeros((1, 3)))[0]
    dist = np.abs(np.linalg.norm(cN - centre_N, axis=1) - rN)
    assert dist.max() <= np.sqrt(3) / 64 + frame.scale * sim.s * 2 * w
    # empty known -> empty source
    e, _, _ = ic.known_to_n64(np.zeros_like(known), to_obj, to_n)
    assert not e.any()


def test_slat_x0_and_coord_noise():
    rng = np.random.default_rng(2)
    src = np.unique(rng.integers(0, 64, (300, 3)), axis=0)
    feats = rng.normal(size=(len(src), 8)).astype(np.float32)
    perm = rng.permutation(len(src))
    new = np.unique(rng.integers(0, 64, (100, 3)), axis=0)
    new = new[~np.isin(ic.voxel_key(new), ic.voxel_key(src))]
    coords = np.concatenate([src[:150], new])
    coords = coords[rng.permutation(len(coords))]
    for mode in ("zero", "randn", "nn"):
        x0, is_src = ic.slat_x0(coords, src[perm], feats[perm], mode, seed=3)
        lut = {tuple(c): f for c, f in zip(src, feats)}
        assert is_src.sum() == 150 and x0.shape == (len(coords), 8)
        for c, f, s in zip(coords, x0, is_src):
            if s:
                assert np.array_equal(f, lut[tuple(c)])
        if mode == "zero":
            assert not x0[~is_src].any()
        elif mode == "randn":
            assert abs(x0[~is_src].std() - 1) < 0.2
        else:  # nearest source voxel's latent
            from scipy.spatial import cKDTree
            _, j = cKDTree(src.astype(float)).query(coords[~is_src].astype(float))
            assert np.array_equal(x0[~is_src], feats[j])
    try:
        ic.slat_x0(coords, src, feats, "bad")
        assert False
    except ValueError:
        pass
    # coord noise: same voxel -> same row, in two coord sets; another seed -> other noise
    a, b = ic.coord_noise(5, coords), ic.coord_noise(5, coords[::-1])
    assert np.array_equal(a, b[::-1])
    cn = ic.CoordNoise(5)
    k = {tuple(c): r for c, r in zip(coords, a)}
    sub = coords[:20]
    assert all(np.array_equal(cn(sub)[i], k[tuple(c)]) for i, c in enumerate(sub))
    assert not np.allclose(ic.coord_noise(6, coords), a)
    assert np.array_equal(ic.ss_noise(4, (1, 8, 16, 16, 16)), ic.ss_noise(4, (1, 8, 16, 16, 16)))


def test_attached_rot90_yaw():
    g = np.zeros((64,) * 3, bool)
    g[10:20, 10:20, 10:20] = True  # touches the source
    g[40:44, 40:44, 40:44] = True  # floater
    src = np.zeros_like(g)
    src[9, 15, 15] = True  # one voxel next to the blob
    kept, nd, nc = ic.attached(g, src)
    assert kept[15, 15, 15] and not kept[41, 41, 41] and nd == 64 and nc == 1
    # rotation of voxel indices == Rz(90 k) of the voxel centres (exact), and == np.rot90 of the grid
    rng = np.random.default_rng(3)
    c = rng.integers(0, 64, (200, 3))
    for k in range(4):
        cr = ic.rot90_z_coords(c, k)
        cen = (c + 0.5) / 64 - 0.5
        assert np.allclose((cr + 0.5) / 64 - 0.5, cen @ ic.rot90_z_matrix(k).T, atol=1e-12)
        grid = ic.keys_to_grid(c)
        assert np.array_equal(ic.rot90_z_grid(grid, k), ic.keys_to_grid(cr))
        assert np.array_equal(ic.rot90_z_coords(cr, -k), c)
    # a voxel seen by a camera == the rotated voxel seen by the rotated camera (features per voxel unchanged)
    X = rng.uniform(-0.5, 0.5, (50, 3))
    c2w = np.eye(4)
    c2w[:3, :3] = rand_rot(rng)
    c2w[:3, 3] = [0.3, -2.0, 0.5]
    Rz = np.eye(4)
    Rz[:3, :3] = ic.rot90_z_matrix(1)

    def proj(c2w_, X_):
        Xc = (X_ - c2w_[:3, 3]) @ c2w_[:3, :3]
        return Xc[:, :2] / Xc[:, 2:3]
    assert np.allclose(proj(c2w, X), proj(Rz @ c2w, X @ Rz[:3, :3].T))
    # Gaussians rotated back by Rz(-90 k) after a Rz(90 k): identity (positions, rotations)
    gN = {"xyz": X.astype(np.float32), "f_dc": np.zeros((50, 3), np.float32), "f_rest": np.zeros((50, 0), np.float32),
          "opacity": np.zeros((50, 1), np.float32), "scale": np.full((50, 3), -4, np.float32),
          "rot": rng.normal(size=(50, 4)).astype(np.float32)}
    back = so.gs_apply_similarity(so.gs_apply_similarity(gN, ic.rot90_z_matrix(1)), ic.rot90_z_matrix(-1))
    assert np.allclose(back["xyz"], gN["xyz"], atol=1e-6)
    q0 = gN["rot"] / np.linalg.norm(gN["rot"], axis=1, keepdims=True)
    q1 = back["rot"] / np.linalg.norm(back["rot"], axis=1, keepdims=True)
    assert np.allclose(np.abs((q0 * q1).sum(1)), 1, atol=1e-5)
    # yaw detection
    shape = np.zeros((64,) * 3, bool)
    shape[20:44, 28:36, 10:30] = True
    shape[20:24, 36:50, 10:30] = True
    y = ic.yaw_ious(ic.rot90_z_grid(shape, 3), shape)
    assert int(np.argmax(y)) == 3 and y[3] == 1.0
    yt = ic.yaw_tolerant(ic.rot90_z_grid(shape, 3), shape)
    assert int(np.argmax([r["recall"] for r in yt])) == 3 and yt[3] == {"recall": 1.0, "precision": 1.0}


def test_interior_pull_sheet_recall_tol_enclosed():
    # a one-voxel sheet of our 128^3 grid on a TRELLIS face: overlap turns on both sides, interior / push only one
    k = np.zeros((128,) * 3, bool)
    k[64, 40:80, 40:80] = True
    ident = lambda q: q  # noqa: E731
    ov, _, _ = ic.known_to_n64(k, ident, ident)
    it, pull, push = ic.known_to_n64(k, ident, ident, ic.H / 2)
    assert np.unique(np.argwhere(ov)[:, 0]).tolist() == [31, 32]
    assert np.unique(np.argwhere(it)[:, 0]).tolist() == [32] and np.array_equal(it, pull | push)
    assert np.allclose(np.abs(ic.sub_offsets(ic.H / 2)).max(), ic.H / 2) and np.allclose(ic.sub_offsets(), co.sub_offsets())
    # tolerant recall: a one-voxel offset is not a miss
    a = np.zeros((64,) * 3, bool)
    a[20:40, 20:40, 30] = True
    b = np.roll(a, 1, axis=2)
    assert ic.iou(a, b) == 0 and ic.recall_tol(a, b) == 1.0 and ic.recall_tol(a, np.zeros_like(a)) == 0.0
    assert ic.recall_tol(np.zeros_like(a), a) == 1.0
    # closedness: a closed box shell encloses its inside, an open box (one face missing) and a relief enclose nothing
    box = np.zeros((64,) * 3, bool)
    box[10:30, 10:30, 10:30] = True
    box[12:28, 12:28, 12:28] = False
    assert ic.enclosed(box) == 14 ** 3  # inside 16^3 minus the 1-voxel dilation of the shell
    opened = box.copy()
    opened[12:28, 12:28, 28:30] = False  # a 16 x 16 hole in the top face
    assert ic.enclosed(opened) == 0 and ic.enclosed(a) == 0
    full = np.ones((64,) * 3, bool)  # touches every face: nothing to enclose
    assert ic.enclosed(full) == 0


def test_sparse_strength_anchor_is_sdedit_on_source_rows_and_full_noise_on_new():
    import torch
    rng = np.random.default_rng(4)
    n, C = 12, 8
    T = torch.from_numpy(rng.normal(size=(n, C)).astype(np.float32))  # per-row clean target, rows independent
    x0 = torch.from_numpy(rng.normal(size=(n, C)).astype(np.float32))
    eps = torch.from_numpy(rng.normal(size=(n, C)).astype(np.float32))
    is_src = torch.zeros(n, 1)
    is_src[:5] = 1
    model = target_flow(lambda x: T)

    def flow(x, tt, cond):  # the straight-path model on FakeSparse rows
        return FakeSparse(model(x.feats, tt, cond), x.coords)

    s = ToySampler()
    c1 = {"cond": torch.zeros(1, 3), "neg_cond": torch.zeros(1, 3)}
    j1, te = ic.snap_up(0.7)
    an = ic.sparse_strength_anchor(is_src, x0, eps, te)
    got = ic.denoise_from(s, flow, FakeSparse(eps.clone(), None), 0, c1, PARAMS, an).feats
    sd = ic.denoise_from(s, flow, FakeSparse(ic.noise_to(x0, eps, te), None), j1, c1, PARAMS).feats
    full = ic.denoise_from(s, flow, FakeSparse(eps.clone(), None), 0, c1, PARAMS).feats
    assert torch.allclose(got[:5], sd[:5], atol=1e-5)  # source rows: SDEdit from their own latent at t_eff
    assert torch.allclose(got[5:], full[5:], atol=1e-5)  # new rows: plain generation from t = 1
    y = an(FakeSparse(torch.zeros(n, C), None), te)
    assert torch.allclose(y.feats[:5], ic.noise_to(x0, eps, te)[:5]) and not y.feats[5:].any()
    z = FakeSparse(torch.ones(n, C), None)
    assert an(z, ic.schedule()[j1 + 1]) is z


def test_cli_tags_and_parser():
    assert ic.tag(0.5) == "t050" and ic.tag(0.7) == "t070" and ic.tag(1.0) == "t100" and ic.tag(0.9, 2) == "t090_s2"
    assert ic.tag(0.7, 0, "sm") == "t070_sm" and ic.tag(0.7, 1, "sm") == "t070_s1_sm" and ic.tag(0.7, 0, "") == "t070"
    a = inv.build_parser().parse_args(["run", "--out", "x"])
    assert a.t0 == [0.5, 0.7, 0.9, 1.0] and a.seeds == [0] and a.slat_t0 == "same" and a.mv_mode == "multidiffusion"
    assert a.new_init == "zero" and a.ss_filter == "attached" and a.ss_noise == "sdedit" and a.parent_filter == "src"
    assert a.slat_start == "strength_map" and a.src_rule == "interior" and a.yaw == "0" and a.variant == ""
    assert a.cond_views == 0 and a.yaw_probe_t0 == 0.9
    p = inv.build_parser().parse_args(["run", "--out", "x", "--yaw", "auto", "--variant", "sm2", "--parent_filter",
                                       "src_band"])
    assert p.yaw == "auto" and p.variant == "sm2" and p.parent_filter == "src_band"
    for bad in (["--t0", "0"], ["--t0", "1.2"], ["--slat_t0", "2"], ["--yaw", "45"], ["--variant", "s1"],
                ["--variant", "a_b"], ["--slat_start", "x"]):
        try:
            inv.build_parser().parse_args(["run", "--out", "x"] + bad)
            assert False, bad
        except SystemExit:
            pass
    assert inv.build_parser().parse_args(["run", "--out", "x", "--slat_t0", "1.0"]).slat_t0 == "1.0"


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"{name}: ok ({time.time() - t:.1f} s)", flush=True)
