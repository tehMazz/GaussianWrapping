"""G2 wiring CPU tests (docs/vse/fewview_plan.md section 4.1, GLOSSARY.md section 9: vse_s3.py --g2_fv, the FV gate /
step scale in place of the key lockout): (1) defaults-off identity (no FV flag -> gate None, step scale None, the
lockout path untouched, no stale record), (2) the gate signal comes from the E cameras alone (warp / test cameras
excluded), (3) lockout and FV gate are mutually exclusive (flag level and on the built model; the chain fit refuses
--g2_fv), (4) seed rows (rows beyond G0's) are ungated at full step, densify children handled by the existing
newborn machinery (vse_anchor end_growth; its birth-state boxing is tested in test_fv.py), (5) the structure
protection flags --g2_fv_struct (gate-fixed rows untouchable by densify / prune) and --g2_prune_newborn_only
(rows present at fit start never pruned), both off by default (byte-identical to before them), (6)
--g2_split_newborn_only (densify SPLIT candidates limited to rows born in the fit: a split never deletes an
original row, clones of originals stay allowed) and the densify_split {split_originals, split_newborns} stats.

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider -rs gaussian_wrapping/tests/test_g2.py
"""
import json
import os
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.insert(0, str(GW / "tests"))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from test_vse import code_of, make_model, set_grad_stats, needs_model  # noqa: E402,F401

try:
    import vse_s2
    import vse_s3
    from beags.vse_anchor import AnchorState
except Exception:  # qwenedit env, or simple_knn without the cuda/gcc modules
    vse_s2 = vse_s3 = AnchorState = None

needs_s3 = pytest.mark.skipif(vse_s3 is None, reason="vse_s3 not importable (GW env only)")


# Copied verbatim from test_vse.py (autouse fixtures do not cross modules); needed by the densify check in (4).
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


def _args(extra=()):
    p = ArgumentParser()
    vse_s3.add_args(p)
    return p.parse_args(["fan", "--run", "x"] + list(extra))


# ====================================================================== 1. defaults-off identity
@needs_s3
def test_defaults_off_identity(tmp_path):
    """No FV flag -> no behavioural change: g2_fv_mode 'lockout', g2_fv_rows (None, None) so s1.fit runs its
    pre-G2 path (fv_gate None, fv_step_pre None), orig_start applies the lockout by default, and a fan_fit record
    made BEFORE the flags is not stale under the off defaults (an s3_orig dir stays valid)."""
    a = _args()
    assert a.g2_fv == 0 and a.fv_gate_tau == 0.0 and a.fv_step_scale == 0.0 and a.fv_lr_warmup == 0
    assert vse_s3.g2_fv_mode(a) == "lockout"
    gate, scale = vse_s3.g2_fv_rows(torch.rand(10), torch.rand(10), 0.0, "w", 0.0, 10)
    assert gate is None and scale is None
    import inspect
    assert inspect.signature(vse_s3.orig_start).parameters["lockout"].default is True   # lockout path untouched
    # the off default changes nothing, so it is NOT a LEGACY flag (no old record is invalidated by it) ...
    assert "g2_fv" not in vse_s3.LEGACY_FLAGS["fan_fit"]
    # ... and an s3_orig args record from before the flags is not stale under today's defaults
    run = vse_s2.Run(str(tmp_path))
    for f in vse_s3.DONE["fan_fit"]:
        os.makedirs(os.path.dirname(run(f)), exist_ok=True)
        open(run(f), "w").write("{}")
    vse_s3.write_step_args(run, a, "fan_fit")
    rec = json.load(open(run("args", "fan_fit.json")))
    assert rec.get("g2_fv") == 0                              # recorded for new runs (fan_fit owns unnamed flags)
    for k in ("g2_fv", "fv_gate_tau", "fv_step_scale", "fv_gate_signal", "fv_lr_warmup"):
        rec.pop(k, None)
    json.dump(rec, open(run("args", "fan_fit.json"), "w"))
    assert vse_s3.stale_step(run, a) == (None, {})


# ====================================================================== 2. gate from E cameras only
@needs_model
@needs_s3
def test_gate_from_e_cameras_only(tmp_path, monkeypatch):
    """The gate mask / step scale come from the G0 blend masses over EXACTLY the E cameras (K0 + the fan targets):
    no warp-target or test camera is ever rendered (a warp target in E is refused loudly), and a camera whose vis
    would flip a row (test1) contributes nothing because it is simply never passed."""
    g = make_model()
    n = g._xyz.shape[0]
    anc = AnchorState(g)
    vis_by = {"K0": torch.zeros(n), "H+/00001": torch.zeros(n), "test1": torch.zeros(n)}
    vis_by["K0"][0], vis_by["K0"][1] = 0.6, 0.6
    vis_by["H+/00001"][1], vis_by["H+/00001"][2] = 0.6, 2.0
    vis_by["test1"][3] = 5.0                                 # would gate row 3 in, IF it were rendered
    rendered = []

    def fake_render_geom(cam, g0, pipe, vis=False):
        assert vis and g0 is g
        rendered.append(cam.image_name)
        v = torch.zeros(n, 5)
        v[:, 1] = 1.0                                        # footprint pixels -> c_v = blend mass
        v[:, 4] = vis_by[cam.image_name]
        return {"pkg": {"vis": v}}
    monkeypatch.setattr(vse_s3.vg, "render_geom", fake_render_geom)
    a = _args(["--g2_fv", "1", "--fan_start", "orig", "--fv_gate_tau", "1.0", "--fv_gate_signal", "w",
               "--fv_step_scale", "2.0"])
    cams = {nm: SimpleNamespace(image_name=nm) for nm in vis_by}
    targets = [{"cam": cams["K0"], "name": "K0", "kind": "key"},
               {"cam": cams["H+/00001"], "name": "H+/00001", "kind": "arc", "group": "rest"}]
    e = vse_s3.g2_e_cams(targets)
    assert [c.image_name for c in e] == ["K0", "H+/00001"]
    with pytest.raises(ValueError, match="warp"):            # a warp target must never reach E
        vse_s3.g2_e_cams(targets + [{"cam": cams["test1"], "name": "warp/x", "kind": vse_s3.WARP_GROUP,
                                     "group": vse_s3.WARP_GROUP}])
    run = vse_s2.Run(str(tmp_path))
    info = vse_s3.apply_g2_fv(SimpleNamespace(args=a, g0=g, pipe=None), run, g, anc, e, "fan_fit")
    assert rendered == ["K0", "H+/00001"]                    # masses from E alone: no warp / test camera rendered
    w = vis_by["K0"] + vis_by["H+/00001"]                    # row 1: 1.2, row 2: 2.0 (gated in); rows 0, 3: out
    assert anc.fv_train is not None and anc.fv_train.nonzero().flatten().tolist() == [1, 2]
    assert torch.equal(anc.fv_train.cpu(), w >= 1.0)
    assert torch.allclose(anc.fv_step_scale.cpu(), (w / 2.0).clamp(0, 1))
    assert info["gated_out"] == n - 2 and info["seed_rows_ungated"] == 0
    assert os.path.exists(run("fan_fit", "g2_fv.pt"))
    saved = torch.load(run("fan_fit", "g2_fv.pt"), map_location="cpu", weights_only=False)
    assert saved["e_cameras"] == ["K0", "H+/00001"] and torch.equal(saved["gate"], anc.fv_train.cpu())


# ====================================================================== 3. lockout XOR gate
@needs_model
@needs_s3
def test_lockout_and_gate_mutually_exclusive(tmp_path, monkeypatch):
    base = vars(_args())
    on = Namespace(**{**base, "g2_fv": 1, "fan_start": "orig", "fv_gate_tau": 1.0, "fv_gate_signal": "w"})
    assert vse_s3.g2_fv_mode(on) == "fv"
    with pytest.raises(SystemExit, match="fan_start orig"):   # the key start carries the S2 key fit's lockout
        vse_s3.g2_fv_mode(Namespace(**{**base, "g2_fv": 1, "fv_gate_tau": 1.0}))
    with pytest.raises(SystemExit, match="g2_fv 1"):          # an FV flag without --g2_fv never runs silently
        vse_s3.g2_fv_mode(Namespace(**{**base, "fv_gate_tau": 1.0}))
    with pytest.raises(SystemExit, match="g2_fv 1"):          # lr warm-up included: it reaches run_fit in both modes
        vse_s3.g2_fv_mode(Namespace(**{**base, "fv_lr_warmup": 150}))
    with pytest.raises(SystemExit, match="fv_gate_tau"):      # --g2_fv with no mechanism at all
        vse_s3.g2_fv_mode(Namespace(**{**base, "g2_fv": 1, "fan_start": "orig"}))
    # runtime re-check on the built model: locked rows (the key lockout) refuse the gate, BEFORE any mass render
    g = make_model()
    anc = AnchorState(g)
    mask = torch.zeros(g._xyz.shape[0], dtype=torch.bool)
    mask[:3] = True
    anc.lock(mask, color=False, geom=True)

    def no_render(*a_, **k_):
        raise AssertionError("rendered masses before the lockout check")
    monkeypatch.setattr(vse_s3.vg, "render_geom", no_render)
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        vse_s3.apply_g2_fv(SimpleNamespace(args=on, g0=g, pipe=None), vse_s2.Run(str(tmp_path)), g, anc, [],
                           "fan_fit")
    # the chain fit is not wired for G2: it refuses --g2_fv before touching anything
    with pytest.raises(SystemExit, match="chain"):
        vse_s3.step_chain_fit(SimpleNamespace(args=on), None)


# ====================================================================== 4. seed rows ungated, full step
@needs_model
@needs_s3
def test_seed_rows_ungated_full_step(tmp_path, monkeypatch):
    """Rows the fit model has beyond G0's (the seed rows, appended last by fresh_model) are NOT gated and take
    full steps; G0 rows keep the mass-derived gate / scale. Densify children then go through the existing newborn
    machinery (end_growth: step scale 1, gate inherited; birth-state trust refs tested in test_fv.py)."""
    w = torch.tensor([0.0, 0.5, 2.0])
    cmax = torch.tensor([0.0, 0.1, 0.9])
    gate, scale = vse_s3.g2_fv_rows(w, cmax, 1.0, "w", 2.0, 5)          # 3 G0 rows + 2 seed rows
    assert gate.tolist() == [False, False, True, True, True]
    assert scale.tolist() == [0.0, 0.25, 1.0, 1.0, 1.0]
    g_, s_ = vse_s3.g2_fv_rows(w, cmax, 0.5, "cmax", 0.0, 3)            # cmax signal, no scale, no seeds
    assert g_.tolist() == [False, False, True] and s_ is None
    with pytest.raises(ValueError):
        vse_s3.g2_fv_rows(w, cmax, 1.0, "w", 2.0, 2)                    # fewer fit rows than G0 masses
    # through apply_g2_fv: the fit model has 4 rows more than its "G0" (seed rows) -> ungated, scale 1
    g = make_model()
    n = g._xyz.shape[0]
    anc = AnchorState(g)
    n0 = n - 4
    g0 = SimpleNamespace(_xyz=torch.zeros(n0, 3))

    def fake_render_geom(cam, gm, pipe, vis=False):
        assert vis and gm is g0
        v = torch.zeros(n0, 5)
        v[:, 1] = 1.0
        v[:, 4] = torch.linspace(0.0, 3.0, n0)
        return {"pkg": {"vis": v}}
    monkeypatch.setattr(vse_s3.vg, "render_geom", fake_render_geom)
    a = _args(["--g2_fv", "1", "--fan_start", "orig", "--fv_gate_tau", "1.0", "--fv_gate_signal", "w",
               "--fv_step_scale", "3.0"])
    info = vse_s3.apply_g2_fv(SimpleNamespace(args=a, g0=g0, pipe=None), vse_s2.Run(str(tmp_path)), g, anc,
                              [SimpleNamespace(image_name="K0")], "fan_fit")
    assert info["seed_rows_ungated"] == 4 and info["g0_rows"] == n0
    assert bool(anc.fv_train[-4:].all()) and bool(anc.fv_step_scale[-4:].eq(1.0).all())
    assert not bool(anc.fv_train[:n0].all())                            # some G0 rows really are gated out
    assert torch.allclose(anc.fv_step_scale[:n0], (torch.linspace(0.0, 3.0, n0) / 3.0).clamp(0, 1))
    # densify children: the registered extras stay row-aligned and newborns take full steps (end_growth, verified
    # here, implemented in vse_anchor - not reimplemented by the G2 wiring)
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.5)
    assert res["new"] > 0
    kids = anc.born_it == 10
    assert anc.fv_train.shape[0] == g._xyz.shape[0] == anc.fv_step_scale.shape[0]
    assert bool(anc.fv_step_scale[kids].eq(1.0).all())


# ====================================================================== 5. structure protection flags
def _row_values(g):
    return {"xyz": g._xyz, "scaling": g._scaling, "rotation": g._rotation, "opacity": g._opacity,
            "f_dc": g._features_dc, "f_rest": g._features_rest, "gaussian_features": g._gaussian_features}


@needs_model
@needs_s3
def test_struct_gate_fixed_rows_bit_identical():
    """(a) --g2_fv_struct on with an FV gate set: gate-fixed rows (fv_train False) are bit-identical through a
    densify + prune cycle - never cloned, never split away (a split deletes its parent), never pruned: positions,
    scales, rotation, opacity, SH and features unchanged, and every one of them survives."""
    g = make_model()
    n = g._xyz.shape[0]
    anc = AnchorState(g)
    gate = torch.zeros(n, dtype=torch.bool)
    gate[n // 2:] = True                     # first half gate-fixed: covers small (clone) and large (split) rows
    anc.set_fv_train(gate)
    anc.fv_struct = True
    fixed_before = {nm: p.detach()[~gate].clone() for nm, p in _row_values(g).items()}
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.9)
    assert res["new"] > 0                    # the gated-in half really densified
    assert bool(anc.fv_train[anc.born_it == 10].all())   # children inherit gate True
    anc.prune(torch.ones(g._xyz.shape[0], dtype=torch.bool), iteration=None)   # prune everything prunable
    fixed = ~anc.fv_train                    # live view: prune/densify keep it row-aligned
    assert int(fixed.sum()) == n - n // 2    # NOT deleted: every gate-fixed row is still there
    for nm, p in _row_values(g).items():
        assert torch.equal(p.detach()[fixed], fixed_before[nm]), f"gate-fixed rows changed in '{nm}'"


@needs_model
@needs_s3
def test_struct_gated_in_and_newborn_paths_unchanged():
    """(b) With struct on, the gated-in / newborn paths are unchanged: gated-in rows densify as before, their
    children inherit gate True, and newborns are still prunable (the protection covers gate-fixed rows alone)."""
    g = make_model()
    n = g._xyz.shape[0]
    anc = AnchorState(g)
    gate = torch.ones(n, dtype=torch.bool)
    gate[0] = False
    anc.set_fv_train(gate)
    anc.fv_struct = True
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.9)
    assert res["new"] > 0
    kids = anc.born_it == 10
    assert bool(anc.fv_train[kids].all())    # gated-in parents: children gated in ("parent" inheritance)
    pruned = anc.prune(kids.clone(), iteration=1000, newborn_grace=0)
    assert pruned == int(kids.sum())         # newborns still prunable under struct


@needs_model
@needs_s3
def test_struct_flags_off_byte_identical():
    """(c) Both flags at their off defaults: a fresh AnchorState has them off, the parser defaults them to 0,
    setting either without --g2_fv refuses loudly, and with a gate registered but the flags off a densify + prune
    cycle is bit-identical to the same cycle without any gate (the gate stays an update gate only)."""
    a = _args()
    assert a.g2_fv_struct == 0 and a.g2_prune_newborn_only == 0
    with pytest.raises(SystemExit, match="g2_fv 1"):
        vse_s3.g2_fv_mode(Namespace(**{**vars(a), "g2_fv_struct": 1}))
    with pytest.raises(SystemExit, match="g2_fv 1"):
        vse_s3.g2_fv_mode(Namespace(**{**vars(a), "g2_prune_newborn_only": 1}))
    # struct on a step-scale-only arm (no gate -> fv_train never set, nothing protectable): refused loudly,
    # never accepted with the log / metrics saying 'struct on' while zero-step rows stay clonable and prunable
    with pytest.raises(SystemExit, match="g2_fv_struct 1 needs --fv_gate_tau"):
        vse_s3.g2_fv_mode(Namespace(**{**vars(a), "g2_fv": 1, "fan_start": "orig", "fv_step_scale": 2.0,
                                       "g2_fv_struct": 1}))
    # the same arm with a gate as well is legal (the protection has rows to fix)
    assert vse_s3.g2_fv_mode(Namespace(**{**vars(a), "g2_fv": 1, "fan_start": "orig", "fv_gate_tau": 1.0,
                                          "fv_step_scale": 2.0, "g2_fv_struct": 1})) == "fv"
    outs = []
    for set_gate in (True, False):
        g = make_model()
        anc = AnchorState(g)
        assert anc.fv_struct is False and anc.prune_newborn_only is False
        if set_gate:
            gate = torch.zeros(g._xyz.shape[0], dtype=torch.bool)
            gate[::2] = True
            anc.set_fv_train(gate)
        set_grad_stats(g)
        torch.manual_seed(0)                 # split samples from the global RNG
        anc.densify(None, 1.0, iteration=10, abs_top_frac=0.9)
        anc.prune(anc.standard_prune_mask(0.6), iteration=None)
        outs.append({nm: p.detach().clone() for nm, p in _row_values(g).items()})
    assert outs[0].keys() == outs[1].keys()
    for nm in outs[0]:
        assert torch.equal(outs[0][nm], outs[1][nm]), f"flags-off cycle differs in '{nm}'"


@needs_model
@needs_s3
def test_prune_newborn_only():
    """(d) --g2_prune_newborn_only: a prune that flags every row spares all rows present at fit start
    (born_it < 0) that it would otherwise remove, while rows born in the fit (densify children) are still
    pruned."""
    g = make_model()
    anc = AnchorState(g)
    anc.prune_newborn_only = True
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.9)
    assert res["new"] > 0
    pre = anc.born_it < 0                    # after densify: split deleted some pre-existing parents already
    n_pre, n_new = int(pre.sum()), int((~pre).sum())
    assert n_pre > 0 and n_new > 0
    pruned = anc.prune(torch.ones(g._xyz.shape[0], dtype=torch.bool), iteration=1000, newborn_grace=0)
    assert pruned == n_new                   # every newborn went ...
    assert g._xyz.shape[0] == n_pre          # ... every pre-existing row survived
    assert bool((anc.born_it < 0).all())


@needs_model
@needs_s3
def test_g2_fix_identity_stats(tmp_path, monkeypatch):
    """(e) The fit-end identity line: apply_g2_fv records the gate-fixed rows' start state (vse_fv_fix_id +
    g2_fix_ref over xyz, scale, rotation, opacity, f_dc AND f_rest — scale / rotation / SH included, not only
    xyz / opacity / base colour), and g2_fix_identity reports n fixed, n survived, n changed and max |d| per
    parameter: 0 changed rows through a struct-protected densify + prune cycle, exact deltas when a fixed row
    moves, and id-matched (not index-matched) after a prune reorders the rows."""
    g = make_model()
    n = g._xyz.shape[0]
    anc = AnchorState(g)

    def fake_render_geom(cam, gm, pipe, vis=False):
        v = torch.zeros(n, 5)
        v[:, 1] = 1.0
        v[:, 4] = (torch.arange(n) >= n // 2).float() * 2.0   # first half gate-fixed
        return {"pkg": {"vis": v}}
    monkeypatch.setattr(vse_s3.vg, "render_geom", fake_render_geom)
    a = _args(["--g2_fv", "1", "--fan_start", "orig", "--fv_gate_tau", "1.0", "--fv_gate_signal", "w",
               "--g2_fv_struct", "1"])
    vse_s3.apply_g2_fv(SimpleNamespace(args=a, g0=g, pipe=None), vse_s2.Run(str(tmp_path)), g, anc,
                       [SimpleNamespace(image_name="K0")], "fan_fit")
    k = n // 2
    ref = anc.g2_fix_start
    assert set(ref) == set(vse_s3.G2_FIX_ATTRS) == {"xyz", "scale", "rotation", "opacity", "f_dc", "f_rest"}
    assert ref["xyz"].shape[0] == k
    ids = g.extras["vse_fv_fix_id"]
    assert ids[:k].tolist() == list(range(1, k + 1)) and bool(ids[k:].eq(0).all())
    # toy fit cycle (struct on: gate-fixed rows protected) -> the package shows 0 changed rows explicitly
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.9)
    assert res["new"] > 0
    assert bool(g.extras["vse_fv_fix_id"][anc.born_it == 10].eq(0).all())   # children never count as fixed
    anc.prune(torch.ones(g._xyz.shape[0], dtype=torch.bool), iteration=None)
    ident = vse_s3.g2_fix_identity(g, ref)
    assert ident == {"fixed_rows": k, "survived": k, "changed_rows": 0,
                     "max_abs_d": {nm: 0.0 for nm in vse_s3.G2_FIX_ATTRS}}
    # a moved fixed row is reported with its exact delta, in the right parameter only
    with torch.no_grad():
        g._scaling[0] += 0.25                   # row 0 is gate-fixed (id 1)
    ident2 = vse_s3.g2_fix_identity(g, ref)
    assert ident2["survived"] == k and ident2["changed_rows"] == 1
    assert ident2["max_abs_d"]["scale"] == pytest.approx(0.25)
    assert all(ident2["max_abs_d"][nm] == 0.0 for nm in vse_s3.G2_FIX_ATTRS if nm != "scale")
    # survivors are matched by id: pruning fixed row 0 (struct off) shifts every later row's index
    anc.fv_struct = False
    drop = torch.zeros(g._xyz.shape[0], dtype=torch.bool)
    drop[0] = True
    assert anc.prune(drop, iteration=None, newborn_grace=0) == 1
    ident3 = vse_s3.g2_fix_identity(g, ref)
    assert ident3 == {"fixed_rows": k, "survived": k - 1, "changed_rows": 0,
                      "max_abs_d": {nm: 0.0 for nm in vse_s3.G2_FIX_ATTRS}}


@needs_model
@needs_s3
def test_apply_g2_fv_arms_struct_flags(tmp_path, monkeypatch):
    """apply_g2_fv arms both anchor flags from the args and records them in the info block (defaults off are
    recorded as 0 by the existing write_step_args path, test 1)."""
    g = make_model()
    n = g._xyz.shape[0]
    anc = AnchorState(g)

    def fake_render_geom(cam, gm, pipe, vis=False):
        v = torch.zeros(n, 5)
        v[:, 1] = 1.0
        v[:, 4] = 1.0
        return {"pkg": {"vis": v}}
    monkeypatch.setattr(vse_s3.vg, "render_geom", fake_render_geom)
    a = _args(["--g2_fv", "1", "--fan_start", "orig", "--fv_gate_tau", "0.5", "--g2_fv_struct", "1",
               "--g2_prune_newborn_only", "1", "--g2_split_newborn_only", "1"])
    assert vse_s3.g2_fv_mode(a) == "fv"
    info = vse_s3.apply_g2_fv(SimpleNamespace(args=a, g0=g, pipe=None), vse_s2.Run(str(tmp_path)), g, anc,
                              [SimpleNamespace(image_name="K0")], "fan_fit")
    assert anc.fv_struct is True and anc.prune_newborn_only is True and anc.split_newborn_only is True
    assert info["fv_struct"] == 1 and info["prune_newborn_only"] == 1 and info["split_newborn_only"] == 1


# ====================================================================== 6. --g2_split_newborn_only
@needs_model
@needs_s3
def test_split_newborn_only_protects_originals():
    """(a) Flag on: through a densify + prune cycle no original row (born_it < 0) ever disappears or changes —
    a split never deletes an original parent — while newborn rows still split and original rows still clone
    (clone children of original parents exist, and every densify child of an original is a clone)."""
    from beags.vse_anchor import BIRTH_CLONE
    g = make_model()
    n = g._xyz.shape[0]
    anc = AnchorState(g)
    anc.split_newborn_only = True
    newborn = torch.zeros(n, dtype=torch.bool)
    newborn[n // 2:] = True                  # second half "born in this fit": covers small (clone) and large (split)
    anc.born_it[newborn] = 5
    n_orig = n - int(newborn.sum())
    orig_before = {nm: p.detach()[~newborn].clone() for nm, p in _row_values(g).items()}
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.9)
    assert res["new"] > 0
    assert anc.densify_split["split_originals"] == 0        # no original was split away ...
    assert anc.densify_split["split_newborns"] > 0          # ... while newborns still split
    kids = anc.born_it == 10
    from_orig = code_of(g)[kids] < n // 2                   # make_model codes: an original parent's code < n // 2
    assert bool(from_orig.any())                            # originals still clone ...
    assert bool((anc.birth[kids][from_orig] == BIRTH_CLONE).all())   # ... and their children are clones only
    pruned = anc.prune(anc.born_it >= 0, iteration=1000, newborn_grace=0)
    assert pruned > 0
    pre = anc.born_it < 0
    assert int(pre.sum()) == n_orig                         # every original survived the densify + prune cycle ...
    for nm, p in _row_values(g).items():
        assert torch.equal(p.detach()[pre], orig_before[nm]), f"original rows changed in '{nm}'"   # ... bit-identical


@needs_model
@needs_s3
def test_split_newborn_only_off_byte_identical():
    """(b) Flag off (the parser default; a fresh AnchorState has it off): densify + prune are bit-identical
    whether rows are marked as fit-born or not — born_it feeds nothing in densify with the flag off, so the
    pre-flag behaviour is unchanged, and originals are still split away as before (the split stats see them)."""
    a = _args()
    assert a.g2_split_newborn_only == 0
    outs, stats = [], []
    for mark in (True, False):
        g = make_model()
        anc = AnchorState(g)
        assert anc.split_newborn_only is False
        if mark:
            nb = torch.zeros(g._xyz.shape[0], dtype=torch.bool)
            nb[g._xyz.shape[0] // 2:] = True
            anc.born_it[nb] = 5
        set_grad_stats(g)
        torch.manual_seed(0)                 # split samples from the global RNG
        anc.densify(None, 1.0, iteration=10, abs_top_frac=0.9)
        anc.prune(anc.standard_prune_mask(0.6), iteration=None)
        outs.append({nm: p.detach().clone() for nm, p in _row_values(g).items()})
        stats.append(dict(anc.densify_split))
    assert outs[0].keys() == outs[1].keys()
    for nm in outs[0]:
        assert torch.equal(outs[0][nm], outs[1][nm]), f"flag-off cycle differs in '{nm}'"
    assert stats[0]["split_originals"] > 0   # flag off: originals still split away (behaviour unchanged)
    assert stats[1]["split_newborns"] == 0   # nothing marked: every split parent counted as original
    assert stats[0]["split_originals"] + stats[0]["split_newborns"] == stats[1]["split_originals"]


@needs_model
@needs_s3
def test_split_stats_counts():
    """(c) The densify_split stats on a toy cycle: split parents counted by birth status, cross-checked against
    the surviving born_it values (only split deletes rows in densify), consistent with the returned net split
    count (N = 2: one parent out, two children in), and accumulated over several densify calls (the whole fit)."""
    g = make_model()
    n = g._xyz.shape[0]
    anc = AnchorState(g)
    assert anc.densify_split == {"split_originals": 0, "split_newborns": 0}
    nb = torch.zeros(n, dtype=torch.bool)
    nb[n // 2:] = True
    anc.born_it[nb] = 5
    n_orig, n_newb = n - int(nb.sum()), int(nb.sum())
    set_grad_stats(g)
    res = anc.densify(None, 1.0, iteration=10, abs_top_frac=0.9)
    ds = dict(anc.densify_split)
    assert ds["split_originals"] > 0 and ds["split_newborns"] > 0
    assert ds["split_originals"] == n_orig - int((anc.born_it < 0).sum())
    assert ds["split_newborns"] == n_newb - int((anc.born_it == 5).sum())
    assert ds["split_originals"] + ds["split_newborns"] == res["split"]
    set_grad_stats(g)
    anc.densify(None, 1.0, iteration=20, abs_top_frac=0.9)   # children of it 10 split again: counters accumulate
    assert anc.densify_split["split_newborns"] > ds["split_newborns"]
    assert anc.densify_split["split_originals"] == n_orig - int((anc.born_it < 0).sum())   # still cumulative-exact


@needs_s3
def test_split_newborn_only_needs_g2_fv():
    """(d) --g2_split_newborn_only without --g2_fv 1 is refused loudly (the same combination rule as
    --g2_prune_newborn_only); with --g2_fv it needs no gate (a step-scale-only arm may use it)."""
    a = _args()
    assert a.g2_split_newborn_only == 0
    with pytest.raises(SystemExit, match="g2_fv 1"):
        vse_s3.g2_fv_mode(Namespace(**{**vars(a), "g2_split_newborn_only": 1}))
    assert vse_s3.g2_fv_mode(Namespace(**{**vars(a), "g2_fv": 1, "fan_start": "orig", "fv_step_scale": 2.0,
                                          "g2_split_newborn_only": 1})) == "fv"
