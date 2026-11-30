"""FV study CPU tests (docs/vse/fewview_plan.md section 2 "checks before GPU"): split determinism, trust-box
projection, graded-anchor decoupling, the FV2 hard gate, the FV4 freeze, the importance normalisation and the
fv_eval drift buckets.

    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \
        timeout 550 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/test_fv.py

CPU only. The optimizer tests use test_vse.make_model(dense_adam=True) (torch Adam; SparseGaussianAdam needs CUDA).
"""
import math
import sys
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from test_vse import make_model, code_of, set_grad_stats, random_grads, needs_model, N  # noqa: E402,F401

try:
    from beags.vse_anchor import AnchorState, group_visibility, _row_params
except Exception as e:  # simple_knn needs the cuda/gcc modules for its libstdc++
    AnchorState = None
    _ANCHOR_ERROR = str(e)
try:
    import vse_fewview as fv  # split_indices / importance_from_masses / FV_ARMS / add_args are CPU-importable
except Exception as e:
    fv = None
    _FV_ERROR = str(e)

try:
    import fv_eval as fe  # bucket_masks / drift_table are CPU-importable
except Exception as e:
    fe = None
    _FE_ERROR = str(e)

needs_fv = pytest.mark.skipif(fv is None, reason="vse_fewview is not importable")
needs_fe = pytest.mark.skipif(fe is None, reason="fv_eval is not importable")


# Copied verbatim from test_vse.py (autouse fixtures do not cross modules).
@pytest.fixture(autouse=True)
def device_agnostic_build_rotation(monkeypatch):
    """utils.general_utils.build_rotation allocates on cuda; the RaDe-GS clone/split use it on CPU tensors here."""
    if make_model is None or AnchorState is None:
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


# ====================================================================== 1. split
@needs_fv
def test_split_deterministic_and_clamped():
    rng = np.random.default_rng(0)
    T = 40
    angles = rng.uniform(0, 90, T)
    c = int(np.argmin(angles))
    a1 = fv.split_indices(angles, c)
    a2 = fv.split_indices(angles, c)
    assert a1 == a2                                       # deterministic
    tr, nr, un = a1
    assert len(tr) == 8 and tr == list(range(tr[0], tr[0] + 8))        # contiguous window of 8
    lo = tr[0]
    expect_near = [i for i in list(range(lo - 4, lo)) + list(range(lo + 8, lo + 12)) if 0 <= i < T]
    assert nr == sorted(set(expect_near) - set(tr))       # 4 each side, clipped, disjoint from train
    assert set(nr).isdisjoint(tr)
    assert sorted(tr + nr + un) == list(range(T))         # a partition of range(T)
    # centre at the ends: window clamped inside [0, T)
    tr0, nr0, un0 = fv.split_indices(angles, 0)
    assert tr0 == list(range(0, 8)) and nr0 == list(range(8, 12))
    assert sorted(tr0 + nr0 + un0) == list(range(T))
    trT, nrT, unT = fv.split_indices(angles, T - 1)
    assert trT == list(range(T - 8, T)) and nrT == list(range(T - 12, T - 8))
    assert sorted(trT + nrT + unT) == list(range(T))
    trm, nrm, unm = fv.split_indices(angles, T // 2)
    assert trm[0] == T // 2 - 4 and sorted(trm + nrm + unm) == list(range(T))


# ====================================================================== 2-3. trust box
@needs_model
def test_trust_box_projection_maths():
    g = make_model()
    anc = AnchorState(g)
    r = 0.1
    anc.begin_trust(r, 1.5, 0.5)
    ref_xyz = g.extras["vse_fv0_xyz"].clone()
    ref_s = g.extras["vse_fv0_scaling"].clone()
    ref_op = g.extras["vse_fv0_opacity"].clone()
    with torch.no_grad():
        g._xyz[0] += 2 * r
        g._xyz[1] -= 2 * r
        g._xyz[2] += r / 2
        g._scaling[0] += 2 * math.log(1.5)
        g._scaling[1] -= 3.0
        g._opacity[0] += 1.0
        g._opacity[1] -= 1.0
    inside = g._xyz.detach()[2].clone()
    shrunk = g._scaling.detach()[1].clone()
    anc.trust_project()
    # xyz: clamped into ref +/- r elementwise; the row perturbed by r/2 is bit-unchanged
    assert bool((g._xyz.detach() <= ref_xyz + r).all()) and bool((g._xyz.detach() >= ref_xyz - r).all())
    assert torch.equal(g._xyz.detach()[0], ref_xyz[0] + r)
    assert torch.equal(g._xyz.detach()[1], ref_xyz[1] - r)
    assert torch.equal(g._xyz.detach()[2], inside)
    # log-scale: growth capped at ref + log(1.5); the shrunk row keeps its shrunk value exactly (shrinking free)
    assert torch.equal(g._scaling.detach()[0], ref_s[0] + math.log(1.5))
    assert torch.equal(g._scaling.detach()[1], shrunk)
    # raw opacity: ref +/- 0.5
    assert bool((g._opacity.detach() <= ref_op + 0.5).all()) and bool((g._opacity.detach() >= ref_op - 0.5).all())
    assert torch.equal(g._opacity.detach()[0], ref_op[0] + 0.5)
    assert torch.equal(g._opacity.detach()[1], ref_op[1] - 0.5)
    # 0 < scale_ratio <= 1 would silently disable the scale cap (log(ratio) <= 0): refused loudly
    for bad in (0.5, 1.0):
        with pytest.raises(ValueError):
            anc.begin_trust(r, bad, 0.5)


@needs_model
def test_trust_box_newborns_measured_from_birth():
    g = make_model()
    anc = AnchorState(g)
    r = 0.05
    anc.begin_trust(r, 1.5, 0.5)
    parent_ref = g.extras["vse_fv0_xyz"].clone()
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.5)
    assert res["new"] > 0 and res["split"] > 0
    kids = (anc.born_it == 10).nonzero(as_tuple=True)[0]
    birth_xyz = g._xyz.detach()[kids].clone()
    # every child's reference is its own birth position ...
    assert torch.equal(g.extras["vse_fv0_xyz"][kids], birth_xyz)
    # ... and at least one (split) child sits at a genuinely new position, not on any pre-densify ref row
    diffs = (birth_xyz[:, None, :] - parent_ref[None, :, :]).abs().sum(-1)
    assert bool((diffs.min(dim=1).values > 0).any())
    # perturb one child past the box FROM BIRTH; the projection clamps it to birth +/- r
    kid = int(kids[-1])
    ref_kid = g.extras["vse_fv0_xyz"][kid].clone()
    with torch.no_grad():
        g._xyz[kid] = ref_kid + 2 * r
    anc.trust_project()
    assert torch.equal(g._xyz.detach()[kid], ref_kid + r)


@needs_model
def test_trust_scale_shrink_off_byte_identical():
    """--trust_scale_shrink 0 (the default): begin_trust accepts the extra argument and the projection is
    byte-identical to the pre-flag behaviour (shrinking stays free) on identical perturbations."""
    outs = []
    for kw in ({}, {"scale_shrink": 0.0}):
        g = make_model()
        anc = AnchorState(g)
        anc.begin_trust(0.1, 1.5, 0.5, **kw)
        with torch.no_grad():
            g._xyz[0] += 1.0
            g._scaling[0] += 2.0
            g._scaling[1] -= 3.0                 # deep shrink: must stay exactly where it is with the flag off
            g._opacity[0] += 1.0
        anc.trust_project()
        outs.append({"xyz": g._xyz.detach().clone(), "scaling": g._scaling.detach().clone(),
                     "opacity": g._opacity.detach().clone()})
    for k in outs[0]:
        assert torch.equal(outs[0][k], outs[1][k]), k


@needs_model
def test_trust_scale_shrink_floor_and_growth_cap():
    """--trust_scale_shrink R: after the projection no row's log-scale is below log(theta0) - log(R) on any axis
    (scale floor theta0 / R), the growth cap is unaffected, a row inside the box is bit-unchanged, and
    0 < R <= 1 is refused like the growth ratio."""
    g = make_model()
    anc = AnchorState(g)
    R = 1.5
    anc.begin_trust(0.0, 1.5, 0.0, scale_shrink=R)
    ref_s = g.extras["vse_fv0_scaling"].clone()
    with torch.no_grad():
        g._scaling[0] -= 3.0                     # far below the floor on all axes
        g._scaling[1, 0] -= 3.0                  # one axis only: the floor is per axis
        g._scaling[2] += 2.0                     # past the growth cap: the cap must be unaffected
        g._scaling[3] -= math.log(R) / 2         # inside the box
    inside = g._scaling.detach()[3].clone()
    anc.trust_project()
    s = g._scaling.detach()
    assert bool((s >= ref_s - math.log(R)).all())               # no row below theta0 / R on any axis
    assert torch.equal(s[0], ref_s[0] - math.log(R))            # clamped exactly to the floor
    assert torch.equal(s[1, 0], ref_s[1, 0] - math.log(R))      # the shrunk axis clamped ...
    assert torch.equal(s[1, 1:], ref_s[1, 1:])                  # ... the untouched axes bit-unchanged
    assert torch.equal(s[2], ref_s[2] + math.log(1.5))          # growth cap exactly as before
    assert torch.equal(s[3], inside)                            # inside the box: bit-unchanged
    # shrink-only arming (every other trust axis off) still projects
    g2 = make_model()
    anc2 = AnchorState(g2)
    anc2.begin_trust(0.0, 0.0, 0.0, scale_shrink=R)
    ref2 = g2.extras["vse_fv0_scaling"].clone()
    with torch.no_grad():
        g2._scaling[0] -= 3.0
        g2._scaling[1] += 5.0                    # no growth cap armed: growth stays free
    grown = g2._scaling.detach()[1].clone()
    anc2.trust_project()
    assert torch.equal(g2._scaling.detach()[0], ref2[0] - math.log(R))
    assert torch.equal(g2._scaling.detach()[1], grown)
    # 0 < R <= 1 would silently mean NO shrink cap: refused loudly, mirroring the growth ratio
    for bad in (0.5, 1.0):
        with pytest.raises(ValueError, match="scale_shrink"):
            anc.begin_trust(0.1, 1.5, 0.5, scale_shrink=bad)


@needs_model
def test_trust_scale_shrink_newborn_from_birth():
    """Children and newborns are measured from their birth state, exactly like the growth cap: a child's floor
    is its own birth log-scale - log(R), not the parent's start value."""
    g = make_model()
    anc = AnchorState(g)
    R = 1.5
    anc.begin_trust(0.0, 0.0, 0.0, scale_shrink=R)
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.5)
    assert res["new"] > 0 and res["split"] > 0
    kids = (anc.born_it == 10).nonzero(as_tuple=True)[0]
    kid = int(kids[-1])
    ref_kid = g.extras["vse_fv0_scaling"][kid].clone()
    assert torch.equal(ref_kid, g._scaling.detach()[kid])       # the reference IS the birth state
    with torch.no_grad():
        g._scaling[kid] = ref_kid - 3.0
    anc.trust_project()
    assert torch.equal(g._scaling.detach()[kid], ref_kid - math.log(R))


# ====================================================================== 4. graded anchor
@needs_model
def test_graded_anchor_is_decoupled():
    gA, gB = make_model(), make_model()                   # same seed: bit-identical models
    ancA, ancB = AnchorState(gA), AnchorState(gB)
    n = gA._xyz.shape[0]
    visible = torch.ones(n, dtype=torch.bool)
    ancB.begin_fv_ref()                                   # theta0 = the start state, BEFORE the step
    theta0 = {grp["name"]: grp["params"][0].detach().clone() for grp in gB.optimizer.param_groups
              if grp["params"][0].shape[0] == n}
    random_grads(gA, seed=3)
    random_grads(gB, seed=3)
    ancA.optimizer_step(visible)
    ancB.optimizer_step(visible)
    I = torch.tensor([0.0, 0.5, 1.0]).repeat(n // 3 + 1)[:n]
    lam = 0.7
    ancB.set_fv_importance(I)
    ancB.fv_anchor_step(lam)
    zero_rows = I == 0
    for grpA, grpB in zip(gA.optimizer.param_groups, gB.optimizer.param_groups):
        assert grpA["name"] == grpB["name"]
        pA, pB = grpA["params"][0], grpB["params"][0]
        stA, stB = gA.optimizer.state[pA], gB.optimizer.state[pB]
        assert torch.equal(stA["exp_avg"], stB["exp_avg"])            # moments untouched by the anchor
        assert torch.equal(stA["exp_avg_sq"], stB["exp_avg_sq"])
        if pA.shape[0] != n or grpA["name"] not in theta0:
            continue
        assert torch.equal(pB.detach()[zero_rows], pA.detach()[zero_rows])   # I = 0: bit-equal
        exp = pA.detach() - grpA["lr"] * lam * I.view(n, *([1] * (pA.dim() - 1))) * (pA.detach()
                                                                                     - theta0[grpA["name"]])
        assert torch.allclose(pB.detach(), exp, atol=1e-6), grpA["name"]
    # without set_fv_importance the anchor step refuses with a clear error (not a bare KeyError), so a fit with
    # --fv_anchor_lambda > 0 but no importance wiring cannot run
    with pytest.raises(RuntimeError, match="set_fv_importance"):
        ancA.fv_anchor_step(lam)


# ====================================================================== 5. hard gate
@needs_model
def test_gate_leaves_rows_and_moments_bit_identical():
    g = make_model()
    anc = AnchorState(g)
    n = g._xyz.shape[0]
    gate = torch.arange(n) % 2 == 0                       # gate False on odd rows
    out = ~gate
    start = {grp["name"]: grp["params"][0].detach().clone() for grp in g.optimizer.param_groups}
    for s in range(3):
        random_grads(g, seed=10 + s)
        gv = group_visibility(g, torch.ones(n, dtype=torch.bool))
        anc.optimizer_step(gv, gate=gate)
    for grp in g.optimizer.param_groups:
        p = grp["params"][0]
        if p.shape[0] != n:
            continue
        assert torch.equal(p.detach()[out], start[grp["name"]][out])         # params of gated-out rows: bit-equal
        assert not torch.equal(p.detach()[gate], start[grp["name"]][gate])   # gated-in rows changed
        for k, v in g.optimizer.state.get(p, {}).items():
            if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n:
                assert torch.equal(v[out], torch.zeros_like(v[out])), k      # state stayed at its start (none)
    # gate=None: the default path still updates the odd rows
    before = {grp["name"]: grp["params"][0].detach().clone() for grp in g.optimizer.param_groups}
    random_grads(g, seed=99)
    gv = group_visibility(g, torch.ones(n, dtype=torch.bool))
    anc.optimizer_step(gv)
    for grp in g.optimizer.param_groups:
        p = grp["params"][0]
        if p.shape[0] == n:
            assert not torch.equal(p.detach()[out], before[grp["name"]][out])


@needs_model
def test_dense_popped_group_not_stepped():
    """A group left out of the per-group visibility dict (fv_sh freeze_rest/dc_render pops f_rest, vse_s1.py) is
    not stepped and its Adam moments stay untouched under a DENSE optimizer too (make_model uses torch Adam; the
    dict branch used to collapse the masks to one OR mask the dense step ignored)."""
    g = make_model()
    anc = AnchorState(g)
    n = g._xyz.shape[0]
    p_rest = next(grp["params"][0] for grp in g.optimizer.param_groups if grp["name"] == "f_rest")
    p_dc = next(grp["params"][0] for grp in g.optimizer.param_groups if grp["name"] == "f_dc")
    start_rest, start_dc = p_rest.detach().clone(), p_dc.detach().clone()
    for s in range(3):
        random_grads(g, seed=20 + s)
        gv = group_visibility(g, torch.ones(n, dtype=torch.bool))
        gv.pop("f_rest")
        anc.optimizer_step(gv)
    assert torch.equal(p_rest.detach(), start_rest)                   # popped group: params bit-equal
    assert not torch.equal(p_dc.detach(), start_dc)                   # a group in the masks trained
    for k, v in g.optimizer.state.get(p_rest, {}).items():            # per-row moments never accumulated
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n:
            assert torch.equal(v, torch.zeros_like(v)), k


# ====================================================================== 6. fv4 freeze
@needs_model
def test_fv4_freeze_equals_lock():
    g = make_model()
    anc = AnchorState(g)
    n = g._xyz.shape[0]
    mask = torch.zeros(n, dtype=torch.bool)
    mask[::3] = True
    pre = {name: p.detach().clone() for name, p in _row_params(g).items()}
    anc.lock(mask, color=True, geom=True)
    random_grads(g, seed=5)
    gv = group_visibility(g, torch.ones(n, dtype=torch.bool))
    anc.optimizer_step(gv)
    anc.assert_locked_intact()
    for name, p in _row_params(g).items():
        assert torch.equal(p.detach()[mask], pre[name][mask])        # locked rows bit-equal their pre-lock values
        assert not torch.equal(p.detach()[~mask], pre[name][~mask])  # free rows trained


@needs_model
@needs_fv
def test_fv4_frozen_builder(monkeypatch):
    """fv4_frozen (the mask main() passes to lock) really is cmax of accumulate_masses over EXACTLY the cameras
    it is given, thresholded at tau: a camera left out contributes nothing, and the mask is not inverted."""
    g = make_model()
    n = g._xyz.shape[0]
    ctx = SimpleNamespace(g0=g, pipe=None)
    va = torch.zeros(n)
    va[0], va[1] = 0.5, 0.009                                # row 1: below tau in cam a alone
    vb = torch.zeros(n)
    vb[1], vb[2] = 0.02, 0.0099                              # row 1 crosses tau only through cam b; row 2 never
    vis_by = {"a": va, "b": vb}

    def fake_render_geom(cam, g0, pipe, vis=False):
        assert vis and g0 is g
        v = torch.zeros(n, 5)
        v[:, 1] = 1.0                                        # footprint pixels -> c_v = blend mass
        v[:, 4] = vis_by[cam]
        return {"pkg": {"vis": v}}
    monkeypatch.setattr(fv.vg, "render_geom", fake_render_geom)
    frozen, cmax = fv.fv4_frozen(ctx, ["a", "b"], 0.01)
    assert torch.allclose(cmax, torch.maximum(va, vb))       # max over the passed views
    assert frozen.dtype == torch.bool and frozen.nonzero().flatten().tolist() == [0, 1]
    frozen_a, cmax_a = fv.fv4_frozen(ctx, ["a"], 0.01)       # camera-subset sensitivity (the non-arc filter)
    assert torch.allclose(cmax_a, va)
    assert frozen_a.nonzero().flatten().tolist() == [0]
    # the non-arc filter main() feeds fv4_frozen (and the FV5 replay pool): V_train cameras out, order kept
    cams = [SimpleNamespace(image_name=nm) for nm in ("a", "b", "c", "d", "e")]
    assert [c.image_name for c in fv.non_arc_cams(cams, {"train": ["b", "d"]})] == ["a", "c", "e"]


# ====================================================================== 7-8. driver pieces
@needs_fv
def test_arm_bundles_defaults_off():
    assert fv.FV_ARMS["fv0"] == {}
    parser = ArgumentParser()
    fv.add_args(parser)
    ns = parser.parse_known_args(["--fv_arm", "fv0"])[0]  # --fv_arm is required
    off = {"fv_sh": "free", "fv_gate_signal": "cmax"}  # signal choice is inert while fv_gate_tau is 0
    for arm, bundle in fv.FV_ARMS.items():
        for k, v in bundle.items():
            assert hasattr(ns, k), f"{arm}: {k} is not a parser flag"
            assert parser.get_default(k) == off.get(k, 0.0), f"{arm}: {k} does not default OFF"
            assert v != parser.get_default(k), f"{arm}: {k} bundle value is the OFF value"


@needs_fv
def test_importance_normalisation():
    gen = torch.Generator().manual_seed(0)
    w_all = torch.rand(1000, generator=gen) * 10
    w_train = torch.zeros(1000)
    I = fv.importance_from_masses(w_all, w_train)
    assert float(I.min()) >= 0 and float(I.max()) <= 1
    top = torch.argsort(w_all, descending=True)[:10]      # the largest unseen support saturates at 1
    assert bool((I[top] == 1).all())
    I10 = fv.importance_from_masses(10 * w_all, 10 * w_train)
    assert torch.allclose(I, I10, atol=1e-6)              # invariant under scaling both inputs
    z = fv.importance_from_masses(w_all, w_all)
    assert torch.equal(z, torch.zeros(1000))              # w_all == w_train -> zeros
    small = torch.zeros(50)
    small[:10] = torch.arange(10, dtype=torch.float32)    # < 100 positives: I.max() fallback
    Is = fv.importance_from_masses(small, torch.zeros(50))
    assert float(Is.max()) == 1.0 and float(Is.min()) >= 0


# ====================================================================== 9. fv_eval buckets + drift
@needs_fe
def test_bucket_masks_partition_and_drift_table():
    cmax = torch.tensor([0.0, 0.0005, 0.001, 0.05, 0.1, 0.49, 0.5, 0.9])
    m = fe.bucket_masks(cmax, 0.1, 0.001)                 # high >= 5 tau, med [tau, 5 tau), grazing [floor, tau)
    assert m["zero"].nonzero().flatten().tolist() == [0, 1]
    assert m["grazing"].nonzero().flatten().tolist() == [2, 3]
    assert m["med"].nonzero().flatten().tolist() == [4, 5]
    assert m["high"].nonzero().flatten().tolist() == [6, 7]
    assert bool((torch.stack(list(m.values())).int().sum(0) == 1).all())   # a partition
    with pytest.raises(ValueError):
        fe.bucket_masks(cmax, 0.1, 0.2)                   # needs 0 < floor < tau
    n, K = 4, 3
    before = {"xyz": torch.zeros(n, 3), "scaling": torch.zeros(n, 3), "opacity": torch.zeros(n, 1),
              "f_dc": torch.zeros(n, 1, 3), "f_rest": torch.zeros(n, K, 3), "rotation": torch.zeros(n, 4)}
    after = {k: v.clone() for k, v in before.items()}
    after["xyz"][0] = torch.tensor([3.0, 4.0, 0.0])       # |dmu| = 5
    after["scaling"][1] = torch.tensor([0.5, -2.0, 0.0])  # per-axis max |ds| = 2
    after["opacity"][2] = 1.5
    after["f_dc"][3] = torch.tensor([[1.0, 2.0, 2.0]])    # |dSH0| = 3
    after["f_rest"][0] += 1.0                             # norm 3 / sqrt(K * 3) = 1
    buckets = {"a": torch.tensor([True, True, False, False]), "b": torch.tensor([False, False, True, True])}
    t = fe.drift_table(before, after, buckets)
    assert t["a"]["count"] == 2 and t["b"]["count"] == 2
    assert t["a"]["dmu"] == {"mean": 2.5, "max": 5.0}
    assert t["a"]["ds"] == {"mean": 1.0, "max": 2.0}
    assert t["a"]["dSH>0"] == {"mean": 0.5, "max": 1.0}
    assert t["b"]["dalpha_raw"] == {"mean": 0.75, "max": 1.5}
    assert t["b"]["dSH0"] == {"mean": 1.5, "max": 3.0}
    assert t["b"]["dmu"] == {"mean": 0.0, "max": 0.0}


# ====================================================================== 10. FV7 step scale
@needs_fv
def test_fv7_step_scale_scales_deltas():
    """FV7: with a per-row scale s, the applied delta equals s x the unscaled run's delta, rowwise; s=0 rows are
    bit-identical, s=1 rows match the unscaled run. Moments are NOT scaled (documented approximation), so with
    identical grads the raw step is identical across the two models and the lerp makes the relation exact."""
    gA, gB = make_model(), make_model()
    ancA, ancB = AnchorState(gA), AnchorState(gB)
    n = gA._xyz.shape[0]
    for grpA, grpB in zip(gA.optimizer.param_groups, gB.optimizer.param_groups):
        assert torch.equal(grpA["params"][0].detach(), grpB["params"][0].detach()), "make_model not deterministic"
    s = torch.linspace(0.0, 1.0, n)
    ancB.set_fv_step_scale(s)
    start = {grp["name"]: grp["params"][0].detach().clone() for grp in gA.optimizer.param_groups
             if grp["params"][0].shape[0] == n}
    for step in range(2):
        random_grads(gA, seed=50 + step)
        random_grads(gB, seed=50 + step)
        pre = ancB.fv_step_pre()
        assert pre is not None
        ancA.optimizer_step(group_visibility(gA, torch.ones(n, dtype=torch.bool)))
        ancB.optimizer_step(group_visibility(gB, torch.ones(n, dtype=torch.bool)))
        ancB.fv_step_scale_apply(pre)
    pB = {grp["name"]: grp["params"][0].detach() for grp in gB.optimizer.param_groups
          if grp["params"][0].shape[0] == n}
    for grp in gA.optimizer.param_groups:
        p = grp["params"][0]
        if p.shape[0] != n:
            continue
        name = grp["name"]
        dA, dB = p.detach() - start[name], pB[name] - start[name]
        sv = s.view(n, *([1] * (dA.dim() - 1)))
        assert torch.allclose(dB, sv * dA, atol=1e-6, rtol=1e-4), f"{name}: delta not scaled by s"
        assert torch.equal(pB[name][0], start[name][0]), f"{name}: s=0 row moved"
        assert torch.allclose(pB[name][-1], p.detach()[-1], atol=1e-6), f"{name}: s=1 row differs from unscaled"
    # fv_step_pre is None when the scale is unset -> apply is a no-op path
    assert ancA.fv_step_pre() is None
    ancA.fv_step_scale_apply(None)
