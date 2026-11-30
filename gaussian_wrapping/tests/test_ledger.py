"""Passive reliability ledger CPU tests (analyst reply 34, beags/ledger.py + the vse_s1.fit hooks).

    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \
        timeout 550 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/test_ledger.py

CPU only. The toy fit reuses test_vse's fake renderer (the real rasterizer and its vis buffer are CUDA-only,
reply 34 risk note), extended here with a deterministic (P, 5) vis buffer, so the vis=True byte-identity and the
per-bucket mass sums are tested against that fake buffer, never the CUDA one.
"""
import json
import math
import sys
from pathlib import Path

import pytest
import torch

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from test_vse import make_model, needs_model, N  # noqa: E402,F401
import test_vse as tv  # noqa: E402

try:
    from beags.vse_anchor import AnchorState
    from beags import ledger as lg
    from beags import edit_lobe as el
    from beags import vse_geom as vg
except Exception as e:  # simple_knn needs the cuda/gcc modules for its libstdc++
    AnchorState = lg = el = vg = None
    _IMPORT_ERROR = str(e)

needs_ledger = pytest.mark.skipif(lg is None, reason="beags.ledger is not importable")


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


def _vis_render(cam, g, pipe, bg=None, mask=None, colors=None, require_depth=True, vis=False):
    """test_vse's fake renderer + a deterministic (P, 5) vis buffer (channel 4 = opacity x in-view, 'blend mass')
    so --ledger 1 can run on the CPU. vis never changes the returned image (as the real rasterizer's extra no-grad
    output buffer, reply 34 correction / risk note)."""
    out = tv._fake_render_geom(cam, g, pipe, bg, mask=mask, colors=colors, require_depth=require_depth)
    if vis:
        n = g._xyz.shape[0]
        v = torch.zeros(n, 5)
        v[:, 1] = 1.0
        v[:, 4] = g.get_opacity.detach()[:, 0] * out["pkg"]["radii"].float()
        out["pkg"]["vis"] = v
    return out


def _params(g):
    return {a: getattr(g, a).detach().clone()
            for a in ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")}


def _assert_same_model(ga, gb):
    for a, (ta, tb) in ((a, (ta, getattr(gb, a).detach())) for a, ta in _params(ga).items()):
        assert torch.equal(ta, tb), a
    assert sorted(ga.extras) == sorted(gb.extras)
    for k in ga.extras:
        assert torch.equal(ga.extras[k], gb.extras[k]), k


def _unit_setup(tmp_path, n=N, **kw):
    g = make_model(n)
    anc = AnchorState(g)
    led = lg.Ledger(g, anc, extent=1.0, tag="unit", out_dir=str(tmp_path), n_iters=10, log=lambda m: None, **kw)
    return g, anc, led


# ====================================================================== 1. defaults off = byte-identical
@needs_ledger
def test_defaults_off_byte_identical(monkeypatch, tmp_path):
    """--ledger 0 and a missing attribute give the same fit bit for bit; no ldg_ extra, no file, no Ledger import
    side effect. The seeded toy fit is deterministic, so state dicts compare exactly."""
    monkeypatch.setattr(vg, "render_geom", _vis_render)  # after _growth_ctx's own patch: one renderer for all runs

    def run(ledger_attrs):
        ctx = tv._growth_ctx(monkeypatch)
        monkeypatch.setattr(vg, "render_geom", _vis_render)
        for k, v in ledger_attrs.items():
            if v is None:
                delattr(ctx.args, k)
            else:
                setattr(ctx.args, k, v)
        return tv._growth_fit(ctx)

    ga, anca, sa = run({})                                 # parsed defaults: ledger=0
    gb, ancb, sb = run({"ledger": None, "ledger_out": None})   # attribute absent entirely
    _assert_same_model(ga, gb)
    assert not any(k.startswith(lg.PREFIX) for k in ga.extras)
    assert "ledger" not in sa and "ledger" not in sb
    assert list(tmp_path.glob("ledger_*")) == []


@needs_model
@needs_ledger
def test_ledger_on_fit_outputs_unchanged_and_package(monkeypatch, tmp_path):
    """--ledger 1 changes NO fit output (params and extras bit-identical to --ledger 0), pops every ldg_ extra
    before fit returns (state.pt stays byte-identical), and writes a package whose uid/births/prunes/masses are
    consistent with the fit's stats."""
    import vse_s2
    monkeypatch.setattr(vg, "render_geom", _vis_render)

    def run(on):
        ctx = tv._growth_ctx(monkeypatch)
        monkeypatch.setattr(vg, "render_geom", _vis_render)
        ctx.args.ledger = 1 if on else 0
        ctx.args.ledger_out = str(tmp_path / "led")
        return tv._growth_fit(ctx, n_iters=12)

    g0r, anc0, s0 = run(False)
    g1r, anc1, s1 = run(True)
    _assert_same_model(g0r, g1r)
    assert not any(k.startswith(lg.PREFIX) for k in g1r.extras)
    assert not any(k.startswith(lg.PREFIX) for k in g1r._extras_default)
    # state.pt bytes: same keys, same tensors (reply 34 correction: save_state keeps all non-vse_lock_ extras)
    p0, p1 = tmp_path / "s0.pt", tmp_path / "s1.pt"
    vse_s2.save_state(str(p0), g0r, anc0, {})
    vse_s2.save_state(str(p1), g1r, anc1, {})
    st0, st1 = torch.load(p0, weights_only=False), torch.load(p1, weights_only=False)
    assert sorted(st0["extras"]) == sorted(st1["extras"])
    for k in st0["extras"]:
        assert torch.equal(st0["extras"][k], st1["extras"][k]), k
    # the package
    led = s1["ledger"]
    assert led.get("error") is None
    pkg = torch.load(led["path"], weights_only=False)
    n = g1r._xyz.shape[0]
    assert pkg["n_rows_end"] == n and pkg["uid"].numel() == n
    assert pkg["uid"].unique().numel() == n                      # reply 34 correction: uids ARE unique
    # births match the fit's densify counts; every child has a recorded parent uid
    assert pkg["births"]["child_uid"].numel() == s1["densify_new"]
    if s1["densify_new"]:
        assert bool((pkg["births"]["parent_uid"] > 0).all())
    # every prune went through the choke point; the toy fit prunes without priors, so reasons are opacity/scale
    assert pkg["pruned"]["uid"].numel() == s1["pruned"] + s1["vetoed"]
    assert set(pkg["pruned"]["reason"]) <= {"opacity", "scale"}
    # all toy targets are untagged arcs -> bucket "current"; the other step buckets stay empty
    assert float(pkg["mass_step"]["current"].sum()) > 0
    for b in ("key_K0", "key_K1", "replay", "warp", "train"):
        assert float(pkg["mass_step"][b].sum()) == 0
    # per-row per-step mass equals the sum of the fake vis buffers over the draws is checked in test 3 (unit);
    # here: total draws recorded = iterations
    assert sum(pkg["draws"].values()) == s1["iterations"]
    assert float(pkg["edit_mass"].sum()) > 0                     # masked pass ran (fake render, gradient trick)
    assert pkg["cls"] is not None and sum(pkg["cls_counts"].values()) == n
    # net <= cumulative on every group (reply 34 cross-check)
    assert all(v == 0 for v in pkg["net_le_cum_violations"].values()), pkg["net_le_cum_violations"]
    assert pkg["at_risk"].dtype == torch.bool and pkg["ledger_E"].dtype == torch.bool
    assert (tmp_path / "led").exists() and Path(led["path"]).with_suffix(".json").exists()


# ====================================================================== 2. applied update + clamps (unit)
@needs_model
@needs_ledger
def test_applied_update_and_clamp_counts(tmp_path):
    """The accumulators equal the summed |delta| ACTUALLY applied - measured after the trust-box projection - and
    the clamp count flags exactly the rows the projection changed (reply 34 corrections 7-8)."""
    g, anc, led = _unit_setup(tmp_path)
    anc.begin_trust(0.05, 0, 0)                   # xyz box only
    snap = led.pre_step()
    with torch.no_grad():
        g._xyz[0] += 0.2                          # clamped back to +0.05 per axis
        g._xyz[1] += 0.01                         # inside the box
        g._scaling[2] += 0.3
        g._opacity[3] -= 0.5
        g._features_dc[4] += 1.0
        g._features_rest[5] += 0.25
    anc.trust_project()                           # the anchor hook counts the violation BEFORE the clamp
    led.post_step(snap)
    du = lambda name: g.extras[lg.PREFIX + "du_" + name]
    assert math.isclose(float(du("xyz")[0]), 0.05 * math.sqrt(3), rel_tol=1e-5)   # the APPLIED delta, post-clamp
    assert math.isclose(float(du("xyz")[1]), 0.01 * math.sqrt(3), rel_tol=1e-5)
    assert math.isclose(float(du("scale")[2]), 0.9, rel_tol=1e-5)                 # 0.3 x 3 axes, L1
    assert math.isclose(float(du("opa")[3]), 0.5, rel_tol=1e-5)
    assert math.isclose(float(du("dc")[4]), el.C0SH * 3.0, rel_tol=1e-5)
    rest_coeffs = g._features_rest[5].numel()
    assert math.isclose(float(du("rest")[5]), 0.25 * rest_coeffs, rel_tol=1e-5)
    clamps = g.extras[lg.PREFIX + "clamps"]
    assert clamps.tolist() == [1] + [0] * (N - 1)                                 # only row 0 left the box
    steps = g.extras[lg.PREFIX + "steps"]
    assert steps.tolist() == [1] * 6 + [0] * (N - 6)
    # a second window with no change leaves everything untouched
    snap = led.pre_step()
    anc.trust_project()
    led.post_step(snap)
    assert steps.tolist() == [1] * 6 + [0] * (N - 6) and clamps.sum() == 1
    # a pinned row: pushed out again from the box edge, the clamp restores it BITWISE to its pre-step value -
    # it still counts as a step, so clamps can never exceed steps (reply 34 defect fix: the stability stat must
    # not silently omit exactly the most-pinned rows)
    snap = led.pre_step()
    with torch.no_grad():
        g._xyz[0] += 0.2                          # from ref+0.05 out; min(p, ref+0.05) == pre-step value exactly
    anc.trust_project()
    led.post_step(snap)
    assert math.isclose(float(du("xyz")[0]), 0.05 * math.sqrt(3), rel_tol=1e-5)   # applied delta really 0
    assert int(clamps[0]) == 2 and int(steps[0]) == 2
    assert bool((clamps <= steps).all())
    anc.end_trust()


# ====================================================================== 3. per-bucket mass (faked vis buffer)
@needs_model
@needs_ledger
def test_mass_buckets_sum_to_total_vis_mass(tmp_path):
    """bucket_of maps the reply-34 group rules, and the per-bucket accumulators sum exactly to the total vis mass
    of the drawn targets (faked (P, 5) buffer: the CUDA rasterizer cannot run here, reply 34 risk note)."""
    g, anc, led = _unit_setup(tmp_path)
    targets = [({"name": "key/K0", "kind": "key", "arc": "K0"}, "key_K0"),
               ({"name": "kt0", "kind": "key", "arc": "K0", "group": "replay"}, "key_K0"),  # G3 kt0: never 'replay'
               ({"name": "k1", "kind": "key", "arc": "K1", "group": "current"}, "key_K1"),
               ({"name": "arc_H+/05", "kind": "arc", "group": "current"}, "current"),
               ({"name": "arc_U/09", "kind": "arc"}, "current"),                 # FAN fit: untagged arcs
               ({"name": "arc_H+/01", "kind": "arc", "group": "rest"}, "current"),
               ({"name": "fan_H+/05", "kind": "arc", "group": "replay"}, "replay"),
               ({"name": "warp/img03", "kind": "warp", "arc": "warp", "group": "warp"}, "warp"),
               ({"name": "DSC_0001", "kind": "train"}, "train")]   # plain recon view: NEVER edit mass (defect fix)
    gen = torch.Generator().manual_seed(3)
    total = torch.zeros(N)
    per_bucket = {}
    for k, (t, b) in enumerate(targets):
        assert lg.bucket_of(t) == b, t["name"]
        for _ in range(k + 1):                    # k+1 draws of target k
            vis = torch.zeros(N, 5)
            vis[:, 4] = torch.rand(N, generator=gen)
            led.on_draw(t, vis)
            total += vis[:, 4]
            per_bucket[b] = per_bucket.get(b, torch.zeros(N)) + vis[:, 4]
    summed = torch.zeros(N)
    for b in lg.BUCKETS_STEP:
        acc = g.extras[lg.PREFIX + "mass_" + b]
        summed += acc
        if b in per_bucket:
            assert torch.allclose(acc, per_bucket[b], atol=1e-6), b
        else:
            assert float(acc.sum()) == 0, b
    assert torch.allclose(summed, total, atol=1e-6)
    assert led.draws["key/K0"] == 1 and led.draws["warp/img03"] == 8
    # the accounting asks for the buffer it requested: vis None is a loud error
    with pytest.raises(RuntimeError, match="vis buffer"):
        led.on_draw(targets[0][0], None)


# ====================================================================== 4. prune reasons + split parents (unit)
@needs_model
@needs_ledger
def test_prune_reasons_and_split_parent_map(tmp_path):
    """Pruned rows land in the side list BEFORE they disappear, 'std' split into opacity/scale by re-computing the
    fused conditions, None -> 'external' (vse_s3's post-fit extent veto path); densify children get fresh unique
    uids and a parent->child map that survives the split deleting the parent row."""
    g, anc, led = _unit_setup(tmp_path, n=N)
    with torch.no_grad():
        g._opacity[0] = -5.0                      # sigmoid ~ 0.007 < 0.05 -> reason 'opacity'
        g._opacity[1] = 5.0                       # big scale row -> reason 'scale'
    mask = torch.zeros(N, dtype=torch.bool)
    mask[[0, 1]] = True
    assert anc.prune(mask, 5, newborn_grace=0, reason="std") == 2
    assert led.pruned["uid"][0].tolist() == [1, 2] and led.pruned["reason"] == ["opacity", "scale"]
    mask = torch.zeros(N - 2, dtype=torch.bool)
    mask[0] = True
    assert anc.prune(mask, None) == 1            # the vse_s3 extent-veto call shape: no reason, no iteration
    assert led.pruned["reason"][-1] == "external" and int(led.pruned["it"][-1][0]) == -1
    mask = torch.zeros(N - 3, dtype=torch.bool)
    mask[0] = True
    anc.prune(mask, 7, newborn_grace=0, reason="guard")
    assert led.pruned["reason"][-1] == "guard"
    # densify: clone + split children carry the parent uid until post_densify hands them fresh ones
    tv.set_grad_stats(g, 1.0)
    uid_before = g.extras[lg.PREFIX + "uid"].clone()
    led.pre_densify()
    res = anc.densify(None, 1.0, 9, abs_top_frac=0.5)
    led.post_densify(9)
    assert res["new"] > 0
    uid = g.extras[lg.PREFIX + "uid"]
    assert uid.unique().numel() == uid.numel()   # fresh uids, no duplicates left
    assert led.births["child_uid"][0].numel() == res["new"]
    parents = led.births["parent_uid"][0]
    assert bool((parents > 0).all()) and bool((parents <= uid_before.max()).all())
    kinds = set(led.births["kind"][0].tolist())
    from beags.vse_anchor import BIRTH_CLONE, BIRTH_SPLIT
    assert kinds <= {BIRTH_CLONE, BIRTH_SPLIT} and kinds


# ====================================================================== 4b. low-mem CPU store
@needs_model
@needs_ledger
def test_low_mem_cpu_store_keeps_exact_totals(tmp_path):
    """Forced low_mem: the extras are only a staging buffer (flushed every 10 steps and before every prune into a
    CPU store keyed by uid), and the totals stay exact - including for a row that dies between flushes (the prune
    choke point flushes first, reply 34 risk note)."""
    g, anc, led = _unit_setup(tmp_path, low_mem=True)
    vis = torch.zeros(N, 5)
    vis[:, 4] = torch.arange(N).float() + 1
    t = {"name": "a", "kind": "arc"}
    for _ in range(12):                           # crosses the 10-step flush once
        led.on_draw(t, vis)
        snap = led.pre_step()
        with torch.no_grad():
            g._xyz += 1e-3                        # a real "step" in every window
        led.post_step(snap)
    assert float(g.extras[lg.PREFIX + "mass_current"].sum()) < float((12 * vis[:, 4]).sum())  # some flushed away
    assert torch.allclose(led._total("mass_current"), 12 * vis[:, 4], atol=1e-4)
    mask = torch.zeros(N, dtype=torch.bool)
    mask[0] = True
    anc.prune(mask, 5, newborn_grace=0, reason="std")
    assert led.pruned["uid"][0].tolist() == [1]
    assert torch.allclose(led._total("mass_current"), (12 * vis[:, 4])[1:], atol=1e-4)
    assert torch.allclose(led._total("steps"), torch.full((N - 1,), 12.0), atol=1e-6)


# ====================================================================== 5. tripwire (monkeypatched time)
@needs_model
@needs_ledger
def test_tripwire_disables_slow_accounting(tmp_path, monkeypatch):
    """An artificially slowed accounting section (each time.time() call advances the fake clock 100 s) pushes the
    ledger's share over 10% at the check iteration: per-step accounting off, partial flagged, loud log line."""
    logs = []
    g = make_model(N)
    anc = AnchorState(g)
    led = lg.Ledger(g, anc, extent=1.0, tag="trip", out_dir=str(tmp_path), n_iters=400, log=logs.append,
                    check_at=200)

    class FakeTime:
        t = 0.0

        @classmethod
        def time(cls):
            cls.t += 100.0
            return cls.t

    monkeypatch.setattr(lg, "time", FakeTime)
    for _ in range(2):
        led.post_step(led.pre_step())            # each section "takes" ~100 s on the fake clock
    assert led.t_acc > 0
    led.maybe_tripwire(199, t_start=0.0)         # not the check iteration: nothing happens
    assert led.enabled
    led.maybe_tripwire(200, t_start=0.0)
    assert not led.enabled and led.partial and led.disabled_at == 200
    assert any("disabled at it 200" in m and "overhead" in m for m in logs)
    assert led.pre_step() is None                # per-step accounting is off now
    before = g.extras[lg.PREFIX + "mass_current"].clone()
    led.on_draw({"name": "x", "kind": "arc"}, None)   # records the draw, accumulates nothing, needs no vis
    assert torch.equal(before, g.extras[lg.PREFIX + "mass_current"])
    # a fast ledger at the same iteration stays enabled (real clock restored)
    import time as real_time
    monkeypatch.setattr(lg, "time", real_time)
    g2 = make_model(N)
    led2 = lg.Ledger(g2, AnchorState(g2), extent=1.0, tag="fast", out_dir=str(tmp_path), n_iters=400,
                     log=logs.append, check_at=200)
    led2.maybe_tripwire(200, t_start=real_time.time() - 10.0)
    assert led2.enabled and led2.overhead_share < 0.01
    # the share is honest on a GPU-bound ledger (reply 34 defect fix): the summed CUDA event time of the ledger's
    # own sections trips the wire even when the CPU dispatch time is tiny (faked here: no CUDA on the login node)
    g3 = make_model(N)
    led3 = lg.Ledger(g3, AnchorState(g3), extent=1.0, tag="gpu", out_dir=str(tmp_path), n_iters=400,
                     log=logs.append, check_at=200)
    monkeypatch.setattr(led3, "_gpu_seconds", lambda: 30.0)
    assert led3.t_acc < 0.1                      # the CPU side alone would NOT trip
    led3.maybe_tripwire(200, t_start=real_time.time() - 100.0)
    assert not led3.enabled and led3.partial and led3.disabled_at == 200
    assert 0.2 < led3.overhead_share < 0.4 and led3.t_gpu_events == 30.0
    assert any("gpu events" in m for m in logs)


# ====================================================================== 6. post-fit external prune appends
@needs_model
@needs_ledger
def test_post_fit_prune_appended_to_package(monkeypatch, tmp_path):
    """vse_s3.run_fit's extent veto fires AFTER fit() returned (reply 34 correction): the ledger stays attached to
    the AnchorState and appends those rows to the already-written package."""
    monkeypatch.setattr(vg, "render_geom", _vis_render)
    ctx = tv._growth_ctx(monkeypatch)
    monkeypatch.setattr(vg, "render_geom", _vis_render)
    ctx.args.ledger, ctx.args.ledger_out = 1, str(tmp_path / "led")
    g, anc, st = tv._growth_fit(ctx, n_iters=8)
    path = st["ledger"]["path"]
    before = torch.load(path, weights_only=False)
    n = g._xyz.shape[0]
    mask = torch.zeros(n, dtype=torch.bool)
    mask[:3] = True
    pruned = anc.prune(mask, None, newborn_grace=0)          # exactly vse_s3.run_fit's call shape
    assert pruned > 0
    after = torch.load(path, weights_only=False)
    assert after["post_fit_pruned"] == pruned
    assert after["pruned"]["uid"].numel() == before["pruned"]["uid"].numel() + pruned
    assert after["pruned"]["reason"][-pruned:] == ["external"] * pruned
    assert not any(k.startswith(lg.PREFIX) for k in g.extras)   # still clean after the post-fit append


# ====================================================================== 7. report CLI (CPU parts)
@needs_model
@needs_ledger
def test_report_builds_json_and_figures(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(vg, "render_geom", _vis_render)
    ctx = tv._growth_ctx(monkeypatch)
    monkeypatch.setattr(vg, "render_geom", _vis_render)
    ctx.args.ledger, ctx.args.ledger_out = 1, str(tmp_path / "run" / "fan_fit")
    g, anc, st = tv._growth_fit(ctx, n_iters=8)
    path = st["ledger"]["path"]
    out = tmp_path / "report"
    lg.main(["report", "--ledger", path, "--out", str(out)])
    rep = json.load(open(out / "report.json"))
    assert rep["cls_counts"] is not None and rep["confusion"] is not None
    assert rep["pruned_by_reason"].keys() <= {"opacity", "scale", "veto", "guard", "aniso", "external"}
    assert (out / "hist_classes.png").exists() and (out / "confusion_er.png").exists()
    assert rep["renders"] and "skipped" in rep["renders"][0]    # loud skip, never silent (no --state / no CUDA)
    assert rep["stability"] is not None
