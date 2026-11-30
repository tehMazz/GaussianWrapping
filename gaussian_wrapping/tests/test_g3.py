"""G3 multi-key (K1) CPU tests (GLOSSARY.md section 9, vse_s3.py K1_STEPS; the spec's test list):
(1) flags off -> byte-identical to today: all G3 parser defaults off, the k1 steps registered without touching the
    fan / chain graph, the K1 flags never in a pre-G3 step's record (an existing fan record is not stale), and every
    generalized call site keeps its old default (key_source cam, key_target cam, apply_g2_fv base, g2_fv_mode stage,
    render_arc keep_k, add_arc first_cam, unc_config start_ok, fit_warp_targets / warp_eval_block roots / extra_keys,
    build_E, spread_views include, Recorder tag / arcs / include);
(2) keep rule: K pixels bit-identical in the K1 composite (paste_back unit + the dry run's hard check, with a
    tampered paste refused loudly) and in every K1-arc VACE input (the generate mask never covers a K pixel);
(3) the k1 FV gate's masses come from the START state over EXACTLY E1 = K1 + the accepted K1-arc cameras (never K0,
    fan, warp or held cameras; apply_g2_fv base= unit + the dry run's recorded call);
(4) E0 sources unchanged by k1_*: the k1 steps never write a byte into the --g2_run or S2 run dirs;
(5) --k_new refuses a held-out camera (and ambiguity / no match / empty), unit + on the dry run's real ctx.
Plus a full CPU dry run of the k1 stage (k1_keep -> fake Qwen -> k1_edit -> fake MoGe -> k1_render -> fake VACE /
MoGe -> k1_fit -> k1_eval) on the toy scene of tests/test_vse.py, on top of a G2 fan dry run (--g2_fv, unlocked
start state), with resume, grids, the orbit video and the slurm k1 summary.
Plus the edit-lobe section (reply 19 items 1-2, beags/edit_lobe.py): flags default-off identity, the c_i-gradient
mass vs the renderer's own blend mass (m == 1), lobe statistics / directional confidence, U/R/E/N row classes
(U rows never contribute to e), the s/e/r map renders, the edit masks and the lobe.pt cache (vse_s3.k1_lobe).

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider -rs gaussian_wrapping/tests/test_g3.py
"""
import inspect
import json
import math
import os
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.insert(0, str(GW / "tests"))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from beags import edit_lobe as el  # noqa: E402
from beags import vse_masks as vm  # noqa: E402

from test_vse import make_model, needs_model  # noqa: E402,F401

try:
    import vse_s2
    import vse_s3
    from beags.vse_anchor import AnchorState
except Exception:  # qwenedit env, or simple_knn without the cuda/gcc modules
    vse_s2 = vse_s3 = AnchorState = None

needs_s3 = pytest.mark.skipif(vse_s3 is None, reason="vse_s3 not importable (GW env only)")

K1_ARCS = ("K1H+", "K1H-", "K1U")


# Copied verbatim from test_vse.py (autouse fixtures do not cross modules); the dry run's fit densifies on CPU.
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


def _sig(f):
    return inspect.signature(f).parameters


# ====================================================================== 1. defaults off = byte-identical to today
@needs_s3
def test_defaults_off_identity(tmp_path):
    """Every G3 flag defaults off, the k1 nodes join the graph without giving any fan / chain node a new dependent,
    the K1 flags are named (K1_NEW_FLAGS) so no pre-G3 step's record carries them and an existing fan_fit record is
    not stale, and every generalized function keeps its old default."""
    a = _args()
    assert a.k_new == "" and a.k_new_ref == "" and a.start_state == "" and a.g2_run == ""
    assert a.k_it == 1 and a.k_new_arcs == vse_s3.K1_DEFAULT_ARCS == "H+,H-,U"
    assert a.warp_uncovered == ""
    assert _args(["--warp_uncovered", "start"]).warp_uncovered == "start"       # the new choice parses
    # graph registration: the five GW steps + the env nodes, and no old node gained a k1 dependent
    assert vse_s3.K1_STEPS == ("k1_keep", "k1_edit", "k1_render", "k1_fit", "k1_eval")
    assert vse_s3.STAGES["k1"] == list(vse_s3.K1_STEPS)
    for c in vse_s3.K1_STEPS:
        assert c in vse_s3.STEPS and c in vse_s3.FUNCS and c in vse_s3.DONE and c in vse_s3.DEPS
    for n in ("qwen_k1", "vace_k1", "moge_k1", "moge_k1_arcs"):
        assert n in vse_s3.DONE and n in vse_s3.DEPS and n in vse_s3.NODE_ORDER
    k1_nodes = {"k1_keep", "qwen_k1", "k1_edit", "moge_k1", "k1_render", "vace_k1", "moge_k1_arcs", "k1_fit",
                "k1_eval"}
    for n in vse_s3.NODE_ORDER:
        if n not in k1_nodes:
            assert not set(vse_s3.dependents(n)) & k1_nodes, n              # fan / chain invalidation unchanged
    assert vse_s3.dependents("k1_keep") == ["qwen_k1", "k1_edit", "moge_k1", "k1_render", "vace_k1",
                                            "moge_k1_arcs", "k1_fit", "k1_eval"]
    assert vse_s3.parse_cmds("fan") == ["fan_render", "fan_fit", "fan_eval", "diag"]
    assert vse_s3.parse_cmds("chain") == ["chain_render", "chain_fit", "chain_eval", "diag"]
    assert vse_s3.parse_cmds("k1") == list(vse_s3.K1_STEPS)
    with pytest.raises(SystemExit):                                         # in-call dependency order still checked
        vse_s3.parse_cmds("fan_eval,fan_fit")
    assert "k_it" in vse_s3.FP_IGNORE                                       # the iteration number is not behaviour
    assert vse_s3.UID["K1H+"] == 21400 and vse_s3.UID["K1H-"] == 21500 and vse_s3.UID["K1U"] == 21600
    assert vse_s3.DONE["vace_k1"] == ["vace/K1H+/stats.json", "vace/K1H-/stats.json", "vace/K1U/stats.json"]
    # records: the K1 flags are named, so no pre-G3 step's record carries them, and each k1 step records its own
    # (k1_compose, item 6, is a G3 step too: it sits in STEPS but outside K1_STEPS / the k1 stage)
    for c in vse_s3.STEPS:
        rec = vse_s3.step_args(a, c)
        if c in vse_s3.K1_STEPS + ("k1_compose",):
            assert set(rec) & set(vse_s3.K1_NEW_FLAGS), c
        else:
            assert not set(vse_s3.K1_NEW_FLAGS) & set(rec), c
    # a fan_fit record from before G3 (no K1 flag in it) is not stale under today's defaults
    run = vse_s2.Run(str(tmp_path))
    for f in vse_s3.DONE["fan_fit"]:
        os.makedirs(os.path.dirname(run(f)), exist_ok=True)
        open(run(f), "w").write("{}")
    vse_s3.write_step_args(run, a, "fan_fit")
    assert not set(vse_s3.K1_NEW_FLAGS) & set(json.load(open(run("args", "fan_fit.json"))))
    assert vse_s3.stale_step(run, a) == (None, {})
    # generalized call sites keep their old defaults (byte-identical when the new parameter is not passed)
    import vse_coverage as vc
    import vse_video as vv
    assert _sig(vse_s3.key_source)["cam"].default is None
    assert _sig(vse_s2.key_target)["cam"].default is None
    assert _sig(vse_s3.apply_g2_fv)["base"].default is None
    assert _sig(vse_s3.g2_fv_mode)["stage"].default == "fan"
    assert _sig(vse_s3.render_arc)["keep_k"].default is False
    assert _sig(vse_s3.add_arc)["first_cam"].default is None
    assert _sig(vse_s3.unc_config)["start_ok"].default is False
    p = _sig(vse_s3.fit_warp_targets)
    assert p["roots"].default is None and p["extra_keys"].default == () and p["unc_base"].default is None
    p = _sig(vse_s3.warp_eval_block)
    assert p["roots"].default is None and p["extra_keys"].default == () and p["base_model"].default is None
    p = _sig(vc.build_E)
    assert p["roots"].default is None and p["extra_keys"].default == ()
    assert _sig(vv.spread_views)["include"].default == ()
    p = _sig(vse_s3.Recorder.__init__)
    assert p["tag"].default == "fan" and p["arcs"].default == ("H+", "U") and p["include"].default == ()


@needs_s3
def test_k1_step_records():
    """The k1 steps' flag records: the new flags + the shared flags each step reads, with the same conditional
    stripping as fan_fit (X1 sub-flags only while X1 is on, warp / unc flags only while warp targets are on,
    warp_eval only when the block runs); fan_fit keeps owning the shared fv / fan flags for its own record."""
    a = _args(["--k_new", "DSCF0881", "--g2_run", "g2"])
    rec = vse_s3.step_args(a, "k1_fit")
    assert {"k_new", "g2_run", "start_state", "fan_iters", "chain_p_cur", "chain_p_replay", "replay_k_drop",
            "g2_fv", "fv_gate_tau", "fv_step_scale", "trust_xyz_voxels", "extent_veto_sigma"} <= set(rec)
    assert not set(vse_s3.X1_SUBFLAGS) & set(rec)                   # X1 off: sub-flags not recorded
    assert not (set(vse_s3.WARP_FLAGS) | set(vse_s3.UNC_FLAGS)) & set(rec)   # warp targets off
    aw = _args(["--k_new", "DSCF0881", "--g2_run", "g2", "--warp_targets", "train"])
    rec = vse_s3.step_args(aw, "k1_fit")
    assert set(vse_s3.WARP_FLAGS) <= set(rec) and "warp_uncovered" in rec
    assert not set(vse_s3.UNC_SUBFLAGS) & set(rec)                  # uncovered off: its sub-flags change nothing
    au = _args(["--k_new", "DSCF0881", "--g2_run", "g2", "--warp_targets", "train", "--warp_uncovered", "start"])
    assert set(vse_s3.UNC_SUBFLAGS) <= set(vse_s3.step_args(au, "k1_fit"))
    assert "warp_eval" not in vse_s3.step_args(a, "k1_eval")        # off: not recorded (as fan_eval)
    assert vse_s3.step_args(aw, "k1_eval").get("warp_eval") == 1
    for c in ("k1_keep", "k1_render"):
        assert {"k_new", "g2_run", "start_state", "k_colour", "cov_depth", "chain_max_sources"} <= \
            set(vse_s3.step_args(a, c))
    assert set(vse_s3.step_args(a, "k1_edit")) == {"k_new", "ring_px", "feather_px", "k1_paste_a_range"}
    # k_new_ref is baked into the Qwen request k1_keep writes, so k1_keep owns it (a change reruns qwen_k1 too)
    assert "k_new_ref" in vse_s3.step_args(a, "k1_keep")
    # the shared it-dir flags no fan step records there are on the k1 steps that read them
    assert set(vse_s3.K1_WARP_SHARED) | {"s2_run"} <= set(vse_s3.step_args(a, "k1_keep"))
    assert set(vse_s3.K1_DEPTH_SHARED) | {"ring_px", "warp_tol", "gate", "s2_run"} <= \
        set(vse_s3.step_args(a, "k1_render"))
    assert set(vse_s3.K1_DEPTH_SHARED) | {"s2_run"} <= set(vse_s3.step_args(a, "k1_fit"))
    assert set(vse_s3.K1_DEPTH_SHARED) | {"s2_run"} <= set(vse_s3.step_args(a, "k1_eval"))
    # fan_fit still owns the shared flags it owned before (the k1 steps never widen the named set past the new
    # ones); flags another step names (chain_fit's chain_p_cur) stay out of fan_fit's record as before
    fan = vse_s3.step_args(a, "fan_fit")
    assert {"fan_iters", "g2_fv", "fv_gate_tau", "fv_step_scale"} <= set(fan)
    assert "chain_p_cur" not in fan
    assert not set(vse_s3.K1_NEW_FLAGS) & set(fan)


@needs_s3
def test_unc_config_start():
    """--warp_uncovered start is refused unless the caller resolved a start state (k1_fit passes unc_base; the fan /
    chain fits never do); '' and 'orig' behave as before."""
    a = _args()
    assert vse_s3.unc_config(a) is None
    assert vse_s3.unc_config(Namespace(**{**vars(a), "warp_uncovered": "orig"}))["mode"] == "orig"
    a_s = Namespace(**{**vars(a), "warp_uncovered": "start"})
    with pytest.raises(SystemExit, match="start state"):
        vse_s3.unc_config(a_s)
    cfg = vse_s3.unc_config(a_s, start_ok=True)
    assert cfg["mode"] == "start" and cfg["w"] == a.w_unc


# ====================================================================== 5. --k_new resolution and refusals
@needs_s3
def test_resolve_k_new_refusals():
    """--k_new: exact match first, unique-suffix fallback, 2+ matches refused as ambiguous, no match refused, a
    warp-eval held-out camera (ctx.held) refused, empty refused; plus start_state_of and k1_arcs."""
    cams = [SimpleNamespace(image_name=n) for n in ("DSCF0885", "DSCF0913", "DSCF0881", "IMG0881")]
    ctx = SimpleNamespace(args=Namespace(k_new="DSCF0913"), train=cams, held=[cams[0]])
    assert vse_s3.resolve_k_new(ctx) is cams[1]                      # exact
    assert vse_s3.resolve_k_new(ctx, name="0913") is cams[1]         # unique suffix
    with pytest.raises(SystemExit, match="ambiguous"):
        vse_s3.resolve_k_new(ctx, name="0881")                       # DSCF0881 and IMG0881
    with pytest.raises(SystemExit, match="no training camera"):
        vse_s3.resolve_k_new(ctx, name="XXXX")
    with pytest.raises(SystemExit, match="held"):
        vse_s3.resolve_k_new(ctx, name="DSCF0885")                   # the held set grades the edit
    with pytest.raises(SystemExit, match="required"):
        vse_s3.resolve_k_new(ctx, name="")
    a = Namespace(start_state="", g2_run="g2dir")
    assert vse_s3.start_state_of(a) == os.path.join("g2dir", "fan_fit", "state.pt")
    assert vse_s3.start_state_of(Namespace(start_state="s.pt", g2_run="g2dir")) == "s.pt"
    assert vse_s3.start_state_of(Namespace(start_state="", g2_run="")) == ""
    assert vse_s3.k1_arcs(Namespace(k_new_arcs="H+,H-,U")) == list(K1_ARCS)
    # only the pinned --k_new_arcs default is wired (DONE['vace_k1'] is static): anything else is refused loudly
    with pytest.raises(SystemExit, match="k_new_arcs"):
        vse_s3.step_k1_render(SimpleNamespace(args=_args(["--k_new_arcs", "H+"])), None)


@needs_s3
def test_g2_fv_mode_k1_stage():
    """g2_fv_mode stage 'k1': the fan_start check is replaced by 'a start state is resolvable'; without one it
    refuses; --g2_fv 0 stays 'lockout' (k1_fit then refuses on its own); the chain fit keeps refusing --g2_fv."""
    base = vars(_args())
    on = Namespace(**{**base, "g2_fv": 1, "fv_gate_tau": 1.0, "fv_gate_signal": "w", "g2_run": "g2dir"})
    assert vse_s3.g2_fv_mode(on, stage="k1") == "fv"                 # fan_start 'key' is fine for k1
    with pytest.raises(SystemExit, match="start state"):
        vse_s3.g2_fv_mode(Namespace(**{**base, "g2_fv": 1, "fv_gate_tau": 1.0}), stage="k1")
    assert vse_s3.g2_fv_mode(Namespace(**base), stage="k1") == "lockout"
    with pytest.raises(SystemExit, match="fan_start orig"):          # the fan check is untouched
        vse_s3.g2_fv_mode(Namespace(**{**base, "g2_fv": 1, "fv_gate_tau": 1.0}))
    with pytest.raises(SystemExit, match="chain"):                   # chain_* stays refused under --g2_fv
        vse_s3.step_chain_fit(SimpleNamespace(args=Namespace(**{**base, "g2_fv": 1, "fan_start": "orig",
                                                                "fv_gate_tau": 1.0})), None)
    # k1_fit itself refuses without the FV gate (the start state is unlocked; nothing may run ungated AND unlocked)
    with pytest.raises(SystemExit, match="g2_fv 1"):
        vse_s3.step_k1_fit(SimpleNamespace(args=Namespace(**{**base, "g2_run": "g2dir"})), None)


# ====================================================================== 3. gate masses: base model and E cameras
@needs_model
@needs_s3
def test_apply_g2_fv_base_model(tmp_path, monkeypatch):
    """apply_g2_fv base= (G3 k1_fit): the blend masses are rendered from the PASSED base model (the start state),
    not ctx.g0, over exactly the passed E cameras; default base=None keeps ctx.g0 (byte-identical for the fan)."""
    g = make_model()
    n = g._xyz.shape[0]
    calls = []

    def fake_masses(gm, cams, pipe):
        calls.append({"g": gm, "names": [c.image_name for c in cams]})
        k = gm._xyz.shape[0]
        return torch.linspace(0.0, 2.0, k), torch.linspace(0.0, 1.0, k)
    monkeypatch.setattr(vse_s3.vg, "accumulate_blend_masses", fake_masses)
    a = _args(["--g2_fv", "1", "--fan_start", "orig", "--fv_gate_tau", "1.0", "--fv_gate_signal", "w",
               "--fv_step_scale", "2.0"])
    g0 = SimpleNamespace(_xyz=torch.zeros(n, 3))
    start = SimpleNamespace(_xyz=torch.zeros(n - 2, 3))              # the "start state" (2 fewer rows than the fit)
    ctx = SimpleNamespace(args=a, g0=g0, pipe=None)
    run = vse_s2.Run(str(tmp_path))
    e1 = [SimpleNamespace(image_name="DSCF0881"), SimpleNamespace(image_name="arc_K1H+/13")]
    info = vse_s3.apply_g2_fv(ctx, run, g, AnchorState(g), e1, "k1_fit", base=start)
    assert calls[-1]["g"] is start and calls[-1]["g"] is not g0      # masses from the START state
    assert calls[-1]["names"] == ["DSCF0881", "arc_K1H+/13"]         # over exactly E1
    assert info["base"] == "start_state" and info["seed_rows_ungated"] == 2
    assert os.path.exists(run("k1_fit", "g2_fv.pt"))
    saved = torch.load(run("k1_fit", "g2_fv.pt"), map_location="cpu", weights_only=False)
    assert saved["e_cameras"] == ["DSCF0881", "arc_K1H+/13"]
    g2 = make_model()
    info = vse_s3.apply_g2_fv(ctx, run, g2, AnchorState(g2), [SimpleNamespace(image_name="K0")], "fan_fit")
    assert calls[-1]["g"] is g0 and info["base"] == "g0"             # default: byte-identical (the fan)


# ====================================================================== 2. keep rule (unit)
@needs_s3
def test_paste_back_keeps_non_gen_bit_identical():
    """The compositing primitive of k1_edit: paste_back blends the (aligned) Qwen edit into keep_rgb on the generate
    mask only — every pixel outside it (every K pixel) is bit-identical to keep_rgb, whatever ring match and feather
    do inside."""
    torch.manual_seed(0)
    keep = torch.rand(3, 24, 32)
    qwen = torch.rand(3, 24, 32)
    G = torch.zeros(24, 32, dtype=torch.bool)
    G[6:18, 8:24] = True
    comp, info = vm.paste_back(qwen, keep, G, ring_px=2, feather_px=2)
    assert torch.equal(comp[:, ~G], keep[:, ~G])                     # K (and B) pixels: final, bit for bit
    assert not torch.equal(comp[:, G], keep[:, G])                   # the edit really landed inside G
    assert info["generate_share"] == pytest.approx(G.float().mean().item())


def _dilution_ring_images(seed=1):
    """A paste where least squares dilutes the gain: near-white, nearly constant keep ring (tiny variance,
    uncorrelated with the Qwen colours), so the raw per-channel a collapses towards 0."""
    torch.manual_seed(seed)
    keep = (torch.full((3, 24, 32), 0.95) + 0.01 * torch.randn(3, 24, 32)).clamp(0, 1)
    qwen = torch.rand(3, 24, 32)
    G = torch.zeros(24, 32, dtype=torch.bool)
    G[6:18, 8:24] = True
    return qwen, keep, G


@needs_s3
def test_k1_paste_gain_clamp():
    """--k1_paste_a_range: on a regression-diluted ring the gain is clamped into the range and the offset is REFIT
    with the clamped a (b = ring_mean(keep) - a * ring_mean(qwen)); the flag parses / refuses as documented and is
    carried by the k1_edit record, K1_NEW_FLAGS and the legacy-staleness entry."""
    qwen, keep, G = _dilution_ring_images()
    ring = vm.dilate(G, 2) & ~G
    a_raw, _ = vm.ring_colour_match(qwen, keep, ring)                  # helper default (1/3, 3)
    assert (a_raw <= 1 / 3 + 1e-6).all()                               # dilution really shrank the gain to the floor
    lo, hi = vse_s3.parse_a_range("0.8,1.25")
    assert (lo, hi) == (0.8, 1.25)
    a, b = vm.ring_colour_match(qwen, keep, ring, a_range=(lo, hi))
    assert (a >= np.float32(lo) - 1e-7).all() and (a <= np.float32(hi) + 1e-7).all()
    assert torch.allclose(a, torch.full((3,), np.float32(lo)))         # tiny raw gain -> clamped to lo exactly
    x, y = qwen[:, ring].float(), keep[:, ring].float()
    assert torch.allclose(b, y.mean(1) - a * x.mean(1), atol=1e-5)     # offset refit with the clamped a fixed
    comp, info = vm.paste_back(qwen, keep, G, ring_px=2, feather_px=2, a_range=(lo, hi))
    assert torch.equal(comp[:, ~G], keep[:, ~G])                       # keep rule survives the clamp
    lo32, hi32 = float(np.float32(lo)), float(np.float32(hi))
    assert all(lo32 - 1e-7 <= g <= hi32 + 1e-7 for g in info["a"])
    assert any(g <= lo32 or g >= hi32 for g in info["a"])              # step_k1_edit records this as clamped: true
    # offset-only fallback (no usable ring): a = 1, b = ring mean difference, whatever the range says
    a1, b1 = vm.ring_colour_match(qwen, keep, ring & False, a_range=(lo, hi))
    assert torch.equal(a1, torch.ones(3)) and torch.equal(b1, torch.zeros(3))
    tiny = torch.zeros(24, 32, dtype=torch.bool)
    tiny[0, :4] = True                                                 # 4 px < min_px
    a2, b2 = vm.ring_colour_match(qwen, keep, tiny, a_range=(lo, hi))
    assert torch.equal(a2, torch.ones(3))
    assert torch.allclose(b2, (keep[:, tiny] - qwen[:, tiny]).float().mean(1))
    # flag parsing refusals + the record / staleness plumbing
    for bad in ("0.8", "a,b", "0,1.25", "1.3,0.8", "-1,2"):
        with pytest.raises(SystemExit):
            vse_s3.parse_a_range(bad)
    args = _args(["--k_new", "DSCF0881", "--g2_run", "g2"])
    assert args.k1_paste_a_range == "0.8,1.25"
    assert vse_s3.step_args(args, "k1_edit")["k1_paste_a_range"] == "0.8,1.25"
    assert "k1_paste_a_range" in vse_s3.K1_NEW_FLAGS
    assert vse_s3.LEGACY_FLAGS["k1_edit"]["k1_paste_a_range"] == vse_s3.K1_PASTE_A_RANGE_LEGACY != "0.8,1.25"
    assert vse_s3.parse_a_range(vse_s3.K1_PASTE_A_RANGE_LEGACY) == (1 / 3, 3.0)   # the pre-flag helper default


@needs_s3
def test_k1_paste_defaults_off_identity():
    """Every other paste_back caller is untouched: the helper keeps its old default a_range (1/3, 3), a call
    without the kwarg is byte-identical to one with the old range spelled out, and only the k1 range changes the
    engineered paste."""
    assert _sig(vm.paste_back)["a_range"].default == (1 / 3, 3.0)
    assert _sig(vm.ring_colour_match)["a_range"].default == (1 / 3, 3.0)
    qwen, keep, G = _dilution_ring_images(seed=2)
    comp0, i0 = vm.paste_back(qwen, keep, G, ring_px=2, feather_px=2)
    comp1, i1 = vm.paste_back(qwen, keep, G, ring_px=2, feather_px=2, a_range=(1 / 3, 3.0))
    assert torch.equal(comp0, comp1) and i0["a"] == i1["a"] and i0["b"] == i1["b"]
    comp2, _ = vm.paste_back(qwen, keep, G, ring_px=2, feather_px=2, a_range=(0.8, 1.25))
    assert not torch.equal(comp2, comp0)                               # the k1 range really bites here


@needs_s3
def test_support_union():
    """S1 = S u S(K1): the union grid holds both grids' occupied centres; None behaves as the empty set."""
    from beags import vse_geom as vg
    A = vg.SupportGrid.from_points(torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), 0.5, dilate=0)
    B = vg.SupportGrid.from_points(torch.tensor([[0.0, 2.0, 0.0]]), 0.5, dilate=0)
    U = vse_s3.support_union(A, B, 0.5)
    assert int(U.occ.sum()) == int(A.occ.sum()) + int(B.occ.sum())
    assert vse_s3.support_union(A, None, 0.5) is A and vse_s3.support_union(None, B, 0.5) is B
    assert vse_s3.support_union(None, None, 0.5) is None


# ====================================================================== k1 dry run (CPU, fake renderer)
@needs_model
@needs_s3
def test_k1_dry_run_cpu(tmp_path, monkeypatch):
    """The whole k1 stage on the toy scene (one torch thread: the login node's CPU limit): G2 fan dry run with
    --g2_fv (unlocked start state), then k1_keep -> fake Qwen -> k1_edit (keep rule hard check, tamper refused) ->
    fake MoGe -> k1_render (VACE masks keep K) -> fake VACE / MoGe -> k1_fit (gate from the start state over E1) ->
    k1_eval (forgetting table, grids, orbit video), with the G2 and S2 run dirs byte-identical afterwards."""
    n0 = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _k1_dry_run_body(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(n0)


def _k1_dry_run_body(tmp_path, monkeypatch):
    import vse_s1
    from arguments import OptimizationParams as OP
    from beags import vse_geom as vg
    from test_vse_s3 import (_dry_env, _s2_run, _fake_vace_frames, _moge_from_d0, _fake_moge, _files_bytes,
                             _slurm_summary, COMMON)
    scene, g0, kp, kf, grids = _dry_env(tmp_path, monkeypatch)
    r2 = _s2_run(tmp_path, scene, g0, kp, kf)
    calls = []                                   # every blend-mass pass: which model, which cameras

    def fake_masses(g, cams, pipe):
        n = g._xyz.shape[0]
        w = torch.zeros(n)
        for cam in cams:
            v = vg.View.from_camera(cam)
            _, _, _, inside = vg.project(v, g._xyz.detach())
            w = w + inside.float() * 2.0
        calls.append({"is_g0": g is g0, "rows": n, "names": [c.image_name for c in cams]})
        return w, (w > 0).float()
    monkeypatch.setattr(vse_s3.vg, "accumulate_blend_masses", fake_masses)
    FV = ["--g2_fv", "1", "--fv_gate_tau", "1.0", "--fv_gate_signal", "w", "--fv_step_scale", "10"]
    p3 = ArgumentParser()
    vse_s3.add_args(p3)

    def make_ctx(a, run):
        ctx = vse_s1.Ctx(scene=scene, g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=a,
                         t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
        vse_s2.init_ctx(ctx, teacher=True)
        ctx.s2run = vse_s2.Run(r2.root)
        vse_s3.init_s3(ctx, run)
        return ctx
    # ---------------- the G2 fan run the iteration builds on (--g2_fv: FV gate, no lockout -> unlocked start state)
    g2dir = tmp_path / "g2"
    a2 = p3.parse_args(["fan", "--run", str(g2dir), "--s2_run", r2.root, "--key_path", str(kp), "--keyframe",
                        str(kf), "--fan_start", "orig", "--fan_iters_orig", "10", "--fan_iters", "8"] + FV + COMMON)
    g2run = vse_s2.Run(str(g2dir))
    ctx2 = make_ctx(a2, g2run)
    vse_s3.run_steps(ctx2, g2run, ["fan_render"])
    for name in ("H-", "U"):
        _fake_vace_frames(g2run("arcs", name, "rgb_anchor"), g2run("arcs", name, "mask"), g2run("vace", name))
    _moge_from_d0(vm.read_request(g2run("moge", "fan_request.json"), "moge"))
    vse_s3.run_steps(ctx2, g2run, ["fan_fit"])
    fm = json.load(open(g2run("fan_fit", "metrics.json")))
    gfv = fm["fit"]["start"]["g2_fv"]
    assert gfv["base"] == "g0" and calls[-1]["is_g0"]                 # the fan gate: masses from G0 (as before G3)
    held_names = {c.image_name for c in ctx2.held}
    assert calls[-1]["names"][0] == ctx2.key.image_name
    assert all(n.startswith("arc_") for n in calls[-1]["names"][1:])  # E0 only: no held / warp / test camera
    assert not held_names & set(calls[-1]["names"])
    assert not set(vse_s3.K1_NEW_FLAGS) & set(json.load(open(g2run("args", "fan_fit.json"))))
    # ---------------- the k1 iteration dir and context (--k_new img01: nearest the key, NOT held out)
    it1 = tmp_path / "it1"
    a3 = p3.parse_args(["k1", "--run", str(it1), "--s2_run", r2.root, "--key_path", str(kp), "--keyframe", str(kf),
                        "--g2_run", str(g2dir), "--k_new", "img01", "--fan_iters", "8",
                        "--chain_max_sources", "8"] + FV + COMMON)
    assert vse_s3.g2_fv_mode(a3, "k1") == "fv"
    run = vse_s2.Run(str(it1))
    os.makedirs(run.root, exist_ok=True)
    ctx = make_ctx(a3, run)
    assert not any(n.startswith("K1") for n in ctx.arcs)              # nothing stored yet
    with pytest.raises(SystemExit, match="held"):                     # --k_new refuses a held-out camera (real ctx)
        vse_s3.resolve_k_new(ctx, name=ctx.held[0].image_name)
    cam_k1 = vse_s3.resolve_k_new(ctx)
    kname = cam_k1.image_name                                         # "train/img01" (--k_new by unique suffix)
    assert kname.endswith("img01") and kname not in held_names
    bytes_g2 = _files_bytes(g2run.root)                               # (4) E0 sources: byte snapshot before k1_*
    bytes_s2 = _files_bytes(r2.root)
    # ---------------- k1_keep
    vse_s3.run_steps(ctx, run, ["k1_keep"])
    sp = g2run("fan_fit", "state.pt")
    keep = json.load(open(run("k1", "keep.json")))
    assert keep["k_new"] == kname and keep["sources"] == 1 + 48       # K0 + the 3 x 16 accepted fan targets
    assert keep["start_state_sha256"] == vse_s3._sha256(sp)
    assert os.path.abspath(keep["g2_run"]) == os.path.abspath(g2run.root)
    cls = np.asarray(Image.open(run("k1", "cls.png")))
    K = cls == vm.K_CLS
    krgb = np.asarray(Image.open(run("k1", "keep_rgb.png")))
    warp = np.asarray(Image.open(run("k1", "warp.png")))
    rsta = np.asarray(Image.open(run("k1", "start_render.png")))
    # keep_rgb = the WARPED sources on every valid pixel (whatever --k_colour says), the start render elsewhere;
    # K is valid up to the speck-fill of warp_classes (hole_px), so every pixel matches one of the two, and the
    # K pixels overwhelmingly carry the warp
    eq_w, eq_r = (krgb == warp).all(-1), (krgb == rsta).all(-1)
    assert K.any() and (eq_w | eq_r).all()
    assert eq_w[K].astype(np.float64).mean() > 0.5
    req = vm.read_request(run("qwen", "k1_request.json"), "qwen")
    assert req["image"] == os.path.realpath(run("k1", "orig.png"))
    assert req["reference"] == os.path.realpath(os.path.join(r2.root, "key", "keyframe_aligned.png"))
    # (G3 fix) k1/orig.png = K1's REAL training photo: non-constant and byte-identical to the fixture's on-disk
    # image (NOT cam_k1.original_image, the zero stand-in of the shared scaled train camera)
    orig = np.asarray(Image.open(run("k1", "orig.png")))
    assert orig.mean() > 2 and orig.std() > 2
    assert np.array_equal(orig, np.asarray(Image.open(tmp_path / "photos" / "img01.png")))
    # (G3 same-view gate) a wrong-view (shuffled) Qwen output is refused with a reason file, before the MoGe
    # request or the composite exist
    os.makedirs(os.path.dirname(req["out"]), exist_ok=True)
    rng = np.random.default_rng(0)
    shuf = krgb.reshape(-1, 3)[rng.permutation(krgb.shape[0] * krgb.shape[1])].reshape(krgb.shape)
    Image.fromarray(shuf).save(req["out"])
    json.dump({"fake": True}, open(req["done"], "w"))
    with pytest.raises(SystemExit, match="SAME-VIEW"):
        vse_s3.step_k1_edit(ctx, run)
    assert os.path.exists(run("k1", "same_view_fail.json"))
    assert not os.path.exists(run("moge", "k1_request.json")) and not os.path.exists(run("k1", "keyframe.png"))
    # ---------------- fake Qwen: an edit everywhere (inverted keep_rgb); k1_edit may use it on G only
    Image.fromarray((255 - krgb).astype(np.uint8)).save(req["out"])
    # (2, negative) a paste that touches one K pixel is refused loudly, before anything is written
    paste0 = vm.paste_back
    ky, kx = (int(v) for v in np.argwhere(K)[0])

    def bad_paste(vace, render, gen, *args, **kw):
        out, info = paste0(vace, render, gen, *args, **kw)
        out = out.clone()
        out[:, ky, kx] = (out[:, ky, kx] + 0.5) % 1.0
        return out, info
    with monkeypatch.context() as mp:
        mp.setattr(vse_s3.vm, "paste_back", bad_paste)
        with pytest.raises(RuntimeError, match="KEEP RULE"):
            vse_s3.step_k1_edit(ctx, run)
    assert not os.path.exists(run("k1", "keyframe.png"))
    # ---------------- k1_edit (real): the composite keep rule, bit for bit; the stale reason file is cleared
    vse_s3.run_steps(ctx, run, ["k1_edit"])
    assert not os.path.exists(run("k1", "same_view_fail.json"))
    assert json.load(open(run("k1", "align.json")))["same_view_gate"]["pass"]
    comp = np.asarray(Image.open(run("k1", "keyframe.png")))
    assert np.array_equal(comp[K], krgb[K])                           # (2) K pixels of the composite = keep_rgb
    G = cls == vm.G_CLS
    if G.any():                                                       # Qwen fills G (the inverted colours landed)
        assert not np.array_equal(comp[G], krgb[G])
    # ---------------- fake MoGe for kd1 (the S2 key fake's differential recipe at K1)
    D0k1 = vse_s2.render_np(cam_k1, g0, ctx.pipe)[1].numpy()

    def k1_depth_of(it):
        if os.path.basename(it["out"]) == "e.npy":
            De = D0k1.copy()
            De[18:26, 20:40] -= 0.3
            return np.where(D0k1 > 0, De / 4.0 * 1.04, 0)
        return D0k1 / 4.0
    _fake_moge(vm.read_request(run("moge", "k1_request.json"), "moge"), k1_depth_of)
    # ---------------- k1_render: the K1 arcs, VACE masks keeping K
    vse_s3.run_steps(ctx, run, ["k1_render"])
    kr = json.load(open(run("arcs", "k1_render.json")))
    assert set(kr["arcs"]) == set(K1_ARCS) and kr["k_new"] == kname and kr["sources"] == 1 + 48 + 1
    assert os.path.exists(run("k1", "depth.pt"))                      # kd1 cached
    for name in K1_ARCS:
        f0 = np.asarray(Image.open(run("arcs", name, "rgb_anchor", "00000.png")))
        assert np.array_equal(f0, comp)                               # frame 0 = the composite (native size here)
        assert (np.asarray(Image.open(run("arcs", name, "cls", "00000.png"))) == vm.K_CLS).all()   # ... all K
        assert not (np.asarray(Image.open(run("arcs", name, "mask", "00000.png"))) >= 128).any()
        for k in (1, 17, 33, 61):                                     # (2) the generate mask NEVER covers a K pixel
            ck = np.asarray(Image.open(run("arcs", name, "cls", f"{k:05d}.png")))
            mk = np.asarray(Image.open(run("arcs", name, "mask", f"{k:05d}.png"))) >= 128
            assert not (mk & (ck == vm.K_CLS)).any(), (name, k)
        vr = vm.read_request(run("arcs", name, "vace_request.json"), "vace")
        assert vr["keyframe"] == os.path.realpath(run("k1", "keyframe.png"))
        _fake_vace_frames(run("arcs", name, "rgb_anchor"), run("arcs", name, "mask"), run("vace", name))
    cj = json.load(open(run("arcs", "K1H+", "cams.json")))
    assert cj["frames"][0]["name"] == kname                           # native size: frame 0 IS the K1 train camera
    _moge_from_d0(vm.read_request(run("moge", "k1_arcs_request.json"), "moge"))
    # ---------------- k1_fit + k1_eval on a FRESH context (each slurm step is its own process; init_s3 re-adds
    # the stored K1 arcs through k1_first_cam)
    ctx = make_ctx(a3, run)
    assert set(K1_ARCS) <= set(ctx.arcs) and ctx.arcs["K1H+"][0].image_name == kname
    n_calls = len(calls)
    vse_s3.run_steps(ctx, run, ["k1_fit"])
    m = json.load(open(run("k1_fit", "metrics.json")))
    gfv = m["fit"]["start"]["g2_fv"]
    assert gfv["base"] == "start_state"
    assert len(calls) == n_calls + 1 and not calls[-1]["is_g0"]       # (3) masses from the START state, not G0
    e1 = calls[-1]["names"]
    assert e1 == gfv["e_cameras"] and e1[0] == kname                  # (3) over exactly E1 = K1 + its arc targets
    assert all(n.startswith("arc_K1") for n in e1[1:]) and len(e1) == m["targets"]["current"]
    assert not held_names & set(e1) and ctx.key.image_name not in e1  # never K0, fan, warp or held cameras
    assert m["targets"]["replay"] == 1 + 48 and m["locked_rows"] == 0
    assert set(m["forgetting_vs_start_state"]) >= {"K0", "H+", "H-", "U"}
    assert os.path.exists(run("k1_fit", "state.pt")) and os.path.exists(run("k1_fit", "g2_fv.pt"))
    ref = json.load(open(run("k1_fit", "replay_ref.json")))
    k0 = next(k for k, v in ref.items() if v["arc"] == "K0")
    assert ref[k0]["own_fit"] == "start state (G2 fan fit)"           # the forgetting reference: this iteration's
    assert any(v["own_fit"] == "k1 fit" for v in ref.values())        # damage (the K1 rows ride with their own fit)
    # ---------------- k1_eval
    vse_s3.run_steps(ctx, run, ["k1_eval"])
    mk = json.load(open(run("metrics_k1.json")))
    # the forgetting table: the K1 rows ride in the same table, the BAR pools K0 + the fan arcs only
    assert set(mk["forgetting"]["per_arc"]) == {"K0", "H+", "H-", "U", "K1"} | set(K1_ARCS)
    assert {"K0", "H+", "H-", "U"} <= set(mk["forgetting"]["per_arc"])
    assert "start state" in mk["forgetting"]["reference"] and mk["forgetting"]["bar_db"] == a3.pass_replay_drop
    assert set(mk["replay"]["per_arc"]) == {"K0", "H+", "H-", "U", "K1"} | set(K1_ARCS)
    assert {"replay_drop_le_0.5_per_arc", "lfs_violations_le_1pct", "probe_alpha_excess_le_2pct",
            "K1H+_vace_kept_psnr_ge_30", "K1U_seam_le_1.0"} <= set(mk["pass"])
    assert mk["pass"]["locked_rows"].startswith("n/a")                # the start state is unlocked by design
    assert mk["pass"]["K1H+_vace_kept_psnr_ge_30"]                    # fake VACE: +1/255 on kept pixels
    assert "warp_eval" not in mk                                      # defaults off: no warp-eval block
    for nm, ncols in (("it1/k1/grid_keep.jpg", 6), ("it1/grid_views_k1.jpg", 4), ("it1/grid_arc_K1H+.jpg", 11),
                      ("it1/arcs/K1U/grid_masks.jpg", 10)):
        assert nm in grids and len(grids[nm][1]) == ncols, (nm, grids.get(nm))
    assert os.path.exists(run("replay_k1.jpg")) and os.path.exists(run("video", "orbit_k1.mp4"))
    # (4) E0 sources unchanged by k1_*: not one byte of the G2 or S2 run dirs moved
    assert _files_bytes(g2run.root) == bytes_g2
    assert _files_bytes(r2.root) == bytes_s2
    # resumable: the whole stage done -> nothing runs
    assert vse_s3.run_steps(ctx, run, vse_s3.parse_cmds("k1")) == {}
    # the slurm summary's k1 branch (forgetting table + gate info)
    out = _slurm_summary(run, "k1")
    assert "forgetting" in out and "k1 gate" in out
    # spread_views include (the k1 Recorder's forced sector-A views): forced in, a no-match refused loudly
    import vse_video as vv
    inc = ctx.held[-1].image_name
    views = vv.spread_views(ctx, run, 5, ["K1H+"], include=(inc,))
    assert any(inc in t for t, _, _ in views)
    with pytest.raises(SystemExit, match="matches"):
        vv.spread_views(ctx, run, 5, ["K1H+"], include=("no_such_cam",))


# ====================================================================== black-image guard (G3 it1 attempt 1 fix)
@needs_s3
def test_black_image_guard(tmp_path):
    """A black / constant image (mean or std < 2 on 0-255) raises, naming the file, at each of the three guard
    points: k1_photo (step_k1_keep's photo loader), vace_edit.qwen_inputs (the qwen handler's input loader) and
    write_k1_moge_request (the MoGe request writer); a live image passes each."""
    import vace_edit
    import vse_s2
    # 1. step_k1_keep's loader: the matching Scene camera carries a zero original_image
    cam = SimpleNamespace(image_name="train/img01", image_width=8, image_height=6)
    src = SimpleNamespace(image_name="img01", original_image=torch.zeros(3, 6, 8))
    ctx = SimpleNamespace(train=[cam], train_full=[src])
    with pytest.raises(ValueError, match="img01"):
        vse_s3.k1_photo(ctx, cam)
    torch.manual_seed(0)
    src.original_image = torch.rand(3, 6, 8)
    img = vse_s3.k1_photo(ctx, cam)                                  # live photo: passes, at the camera's size
    assert img.shape == (3, 6, 8) and torch.allclose(img, src.original_image)
    with pytest.raises(SystemExit, match="Scene camera"):            # a camera outside ctx.train is refused
        vse_s3.k1_photo(ctx, SimpleNamespace(image_name="train/x", image_width=8, image_height=6))
    # 2. the qwen handler: a zero request image / reference
    zero, live = tmp_path / "zero.png", tmp_path / "live.png"
    Image.fromarray(np.zeros((6, 8, 3), np.uint8)).save(zero)
    Image.fromarray((np.random.default_rng(0).random((6, 8, 3)) * 255).astype(np.uint8)).save(live)
    with pytest.raises(ValueError, match="zero.png"):
        vace_edit.qwen_inputs({"image": str(zero), "reference": str(live)})
    with pytest.raises(ValueError, match="zero.png"):
        vace_edit.qwen_inputs({"image": str(live), "reference": str(zero)})
    s, r = vace_edit.qwen_inputs({"image": str(live), "reference": ""})
    assert s.size == (8, 6) and r is None
    # 3. the MoGe request writer: a zero composite / photo on disk
    run = vse_s2.Run(str(tmp_path / "run"))
    run.mk("k1")
    Image.fromarray(np.zeros((6, 8, 3), np.uint8)).save(run("k1", "keyframe.png"))
    Image.fromarray((np.random.default_rng(1).random((6, 8, 3)) * 255).astype(np.uint8)).save(run("k1", "orig.png"))
    with pytest.raises(ValueError, match="keyframe.png"):
        vse_s3.write_k1_moge_request(run, 60.0)
    assert not os.path.exists(run("moge", "k1_request.json"))
    Image.fromarray((np.random.default_rng(2).random((6, 8, 3)) * 255).astype(np.uint8)).save(run("k1", "keyframe.png"))
    vse_s3.write_k1_moge_request(run, 60.0)
    req = vm.read_request(run("moge", "k1_request.json"), "moge")
    assert [os.path.basename(i["image"]) for i in req["items"]] == ["keyframe.png", "orig.png"]
    # the shared guard itself: a constant (non-zero) image is as dead as a black one
    with pytest.raises(ValueError, match="flat"):
        vm.check_live_image(torch.full((3, 6, 8), 0.5), "flat")


# ====================================================================== same-view gate (unit)
@needs_s3
def test_same_view_gate():
    """k1_same_view_gate blocks a wrong-view (shuffled) aligned output and passes the identical image; the K0
    reference correlation of two same-view images is high, so the 0.5x bar is meaningful."""
    torch.manual_seed(0)
    H, W = 48, 64
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    photo = torch.stack([xx, yy, (xx + yy) / 2])
    photo[:, 10:30, 20:50] = 0.9
    photo[:, 15:25, 8:18] = 0.1
    ref = vse_s3.edge_corr(photo, photo * 0.8 + 0.1)                 # a same-view "edit": corr ~1 (edge maps match)
    assert ref > 0.9
    al, _, ainfo = vm.align_key(photo, photo.clone())                # identical image: identity alignment
    assert not ainfo["applied"]
    ok, info = vse_s3.k1_same_view_gate(al, photo, ainfo, ref)
    assert ok and info["pass"] and not info["reasons"]
    flat = photo.reshape(3, -1)
    shuffled = flat[:, torch.randperm(flat.shape[1])].reshape(photo.shape)   # wrong view: no shared structure
    al2, _, ainfo2 = vm.align_key(photo, shuffled)
    ok2, info2 = vse_s3.k1_same_view_gate(al2, photo, ainfo2, ref)
    assert not ok2 and info2["reasons"] and info2["edge_corr"] < 0.5 * ref


# ====================================================================== STOP_AFTER (slurm/vse_s3.sh k1 node loop)
def test_stop_after_k1(tmp_path):
    """slurm/vse_s3.sh STOP_AFTER: the k1 node loop stops right after the named node completes, and a resubmit
    without STOP_AFTER continues from the next node (the done-files skip what ran). The node loop is extracted
    verbatim from the script (the '# ---- k1 nodes' block) and run with stub step helpers that honour the done-file
    skip rule."""
    txt = (ROOT / "slurm" / "vse_s3.sh").read_text()
    assert "# ---- k1 nodes" in txt and "# ---- end k1 nodes" in txt
    assert "STOP_AFTER stop the k1 step loop" in txt                 # documented in the header
    chunk = txt.split("# ---- k1 nodes", 1)[1].split("\n", 1)[1].split("# ---- end k1 nodes", 1)[0]
    stubs = """
set -eu
RUN="$1"; LOG="$RUN/log.txt"
mark() { local n=$1; shift; local all=1 f
  for f in "$@"; do [ -f "$RUN/$f" ] || all=0; done
  if [ "$all" = 1 ]; then echo "skip $n" >> "$LOG"; else echo "run $n" >> "$LOG"
    for f in "$@"; do mkdir -p "$RUN/$(dirname "$f")"; : > "$RUN/$f"; done; fi; }
gw_step() { local s=$1; shift; mark "$s" "$@"; }
qwen_step() { mark "$1" "$2"; }
moge_step() { mark "$1" "$3"; }
vace_step() { local n=$1; shift; local a fs=(); for a in "$@"; do fs+=("vace/$a/stats.json"); done; mark "$n" "${fs[@]}"; }
"""
    runner = stubs + chunk + '\nK1_STOPPED=0\nrun_k1_nodes\necho "stopped=$K1_STOPPED" >> "$LOG"\n'

    def go(stop_after):
        env = {**os.environ, "STOP_AFTER": stop_after}
        r = subprocess.run(["bash", "-c", runner, "bash", str(tmp_path)], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return (tmp_path / "log.txt").read_text().splitlines()
    log1 = go("k1_edit")
    assert log1 == ["run k1_keep", "run qwen_k1", "run k1_edit", "stopped=1"]        # nothing after k1_edit ran
    log2 = go("")
    assert log2[len(log1):] == ["skip k1_keep", "skip qwen_k1", "skip k1_edit", "run moge_k1", "run k1_render",
                                "run vace_k1", "run moge_k1_arcs", "run k1_fit,k1_eval", "stopped=0"]


# ====================================================================== edit lobe (reply 19 items 1-2)
def _lobe_cam(W=8, H=8):
    """Identity-pose fake camera with fx = fy = W/2: col = floor(x/z * 4 + 4) (vg.project)."""
    from test_vse import _FakeCam
    fov = 2 * np.arctan(1.0)                       # fx = W / (2 tan(fov/2)) = W/2
    return _FakeCam(np.eye(4), fov, fov, W, H, "lobe_cam")


def _lobe_rows():
    """4 rows at z = 2 on distinct pixels of the 8x8 _lobe_cam image (row 4, cols 1/3/4/6)."""
    return torch.tensor([[-1.25, 0.0, 2.0], [-0.25, 0.0, 2.0], [0.25, 0.0, 2.0], [1.25, 0.0, 2.0]])


@needs_model
@needs_s3
def test_lobe_flags_defaults_off():
    """The lobe / evidence flags parse with the spec defaults, are named (LOBE_FLAGS) so NO step's record carries
    them (fan_fit's catch-all included: an existing record is not stale, a new one is byte-identical), and the
    module constants equal the flag defaults."""
    a = _args()
    assert (a.lobe_margin_deg, a.lobe_q, a.lobe_rho_min) == (15.0, 0.9, 0.5)
    assert (a.ev_hi, a.ev_lo, a.ev_delta_rgb, a.ev_delta_alpha) == (0.7, 0.3, 0.10, 0.20)
    assert set(vse_s3.LOBE_BUILD_FLAGS) < set(vse_s3.LOBE_FLAGS)
    assert set(vse_s3.LOBE_FLAGS) == {"lobe_margin_deg", "lobe_q", "lobe_rho_min", "ev_hi", "ev_lo",
                                      "ev_delta_rgb", "ev_delta_alpha"}
    for c in vse_s3.STEPS:
        assert not set(vse_s3.LOBE_FLAGS) & set(vse_s3.step_args(a, c)), c
    assert (el.MARGIN_DEG, el.Q, el.RHO_MIN) == (a.lobe_margin_deg, a.lobe_q, a.lobe_rho_min)
    assert (el.EV_DELTA_RGB, el.EV_DELTA_ALPHA) == (a.ev_delta_rgb, a.ev_delta_alpha)
    assert el.MIN_PX == 1.0                        # "sum_v W_iv < 1 px -> no confidence"
    # build_lobe / render_maps / conf keep the flag defaults as their own
    assert _sig(el.build_lobe)["margin_deg"].default == el.MARGIN_DEG
    assert _sig(el.build_lobe)["q"].default == el.Q
    assert _sig(el.row_classes)["delta_rgb"].default == el.EV_DELTA_RGB


@needs_model
@needs_s3
def test_lobe_gradient_mass():
    """(9) the c_i-gradient mass equals the renderer's own blend mass when m == 1: with the fake point-splat each
    row alone on its pixel has blend mass A(p_i) (= the vis-buffer value of that renderer), and the gradient trick
    returns exactly that; a mask zeroes exactly the rows whose pixels it excludes, and the residual channel rides
    in the same backward (a constant-offset target gives every seen row residual = the offset)."""
    from test_vse import _fake_render_geom
    from beags import vse_geom as vg
    cam = _lobe_cam()
    g = make_model(n=4)
    with torch.no_grad():
        g._xyz.data = _lobe_rows()
        g._opacity.data = torch.tensor([[-1.0], [0.0], [0.5], [1.5]])
    out = _fake_render_geom(cam, g, None)
    col, row, _, inside = vg.project(vg.View.from_camera(cam), g._xyz.detach())
    assert bool(inside.all()) and len(set(zip(row.tolist(), col.tolist()))) == 4   # distinct pixels
    expect = out["A"][row, col]                                                   # sum alpha T at the row's pixel
    m1 = torch.ones(8, 8)
    mass, rmass = el.blend_grad(cam, g, None, m1, render=_fake_render_geom)
    assert rmass is None
    assert torch.allclose(mass, expect, atol=1e-6)
    # a mask keeps only what it covers (uncovered pixels are NOT edit supervision)
    m = torch.zeros(8, 8)
    m[int(row[2]), int(col[2])] = 1.0
    mass_m, _ = el.blend_grad(cam, g, None, m, render=_fake_render_geom)
    assert torch.allclose(mass_m[2], expect[2]) and mass_m[[0, 1, 3]].abs().max() == 0
    # residual channel: target = render + 0.1 -> blend-weighted row residual 0.1 for every seen row
    target = (out["rgb"] + 0.1).detach()
    acc = el.accumulate_edit_masses(g, [{"cam": cam, "mask": m1, "target": target, "name": "t"}], None,
                                    render=_fake_render_geom)
    assert torch.allclose(acc["W"][:, 0], expect, atol=1e-6)
    assert torch.allclose(acc["res"], torch.full((4,), 0.1), atol=1e-5)
    assert acc["names"] == ["t"] and acc["centres"].shape == (1, 3)
    # a target identical to the render -> residual 0
    acc0 = el.accumulate_edit_masses(g, [{"cam": cam, "mask": m1, "target": out["rgb"].detach(), "name": "t"}],
                                     None, render=_fake_render_geom)
    assert acc0["res"].abs().max() == 0


@needs_s3
def test_lobe_stats_and_conf():
    """(b, c) mu / rho / theta from synthetic masses: a tight cone gives mu at its centre, rho ~ 1 and full
    confidence inside / zero past theta + margin; opposite directions cancel (rho < 0.5 -> no confidence,
    reported in rho_low_share); a row under 1 px of mass gets none either."""
    xyz = torch.zeros(3, 3)
    centres = torch.tensor([[0.2, 0, 1.0], [-0.2, 0, 1.0], [0, 0.2, 1.0], [0, -0.2, 1.0], [0, 0, -1.0]])
    W = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0],      # tight cone about +z
                      [1.0, 0.0, 0.0, 0.0, 1.0],      # opposite directions
                      [0.4, 0.0, 0.0, 0.0, 0.0]])     # under the 1 px floor
    st = el.lobe_stats(W, xyz, centres, q=0.9, rho_min=0.5, min_px=1.0)
    tilt = math.atan2(0.2, 1.0)                        # 11.3 deg: every cone view's angle to +z
    assert torch.allclose(st["mu"][0], torch.tensor([0.0, 0.0, 1.0]), atol=1e-5)
    assert st["rho"][0] > 0.95 and abs(float(st["theta"][0]) - tilt) < 1e-4
    assert st["ok"].tolist() == [True, False, False]
    assert st["rho"][1] < 0.5 and st["wsum"][2] == pytest.approx(0.4)
    assert st["rho_low_share"] == pytest.approx(0.5)   # of the 2 rows with >= 1 px, one failed the rho floor
    lobe = {**st, "margin_deg": 15.0}
    z = torch.tensor([[0.0, 0.0, 1.0]]).expand(3, 3)
    c = el.conf(lobe, z)
    assert c[0] == pytest.approx(1.0) and c[1] == 0 and c[2] == 0     # no-ok rows: 0 everywhere
    far = math.radians(45.0)                           # past theta + 15 deg margin
    c_far = el.conf(lobe, torch.tensor([[math.sin(far), 0.0, math.cos(far)]]).expand(3, 3))
    assert c_far.abs().max() == 0
    mid = float(st["theta"][0]) + math.radians(7.5)    # middle of the falloff band
    c_mid = el.conf(lobe, torch.tensor([[math.sin(mid), 0.0, math.cos(mid)]]).expand(3, 3))
    assert 0.0 < float(c_mid[0]) < 1.0
    # conf_at queries along Gaussian -> camera; theta grows with q
    assert torch.allclose(el.conf_at(lobe, xyz, torch.tensor([0.0, 0.0, 5.0])), c)
    st5 = el.lobe_stats(W, xyz, centres, q=0.5, rho_min=0.5, min_px=1.0)
    assert float(st5["theta"][0]) <= float(st["theta"][0]) + 1e-6


@needs_model
@needs_s3
def test_lobe_row_classes():
    """(d) U/R/E/N vs the G0 rows through vg_orig_id: E needs a base-colour or alpha change past the deltas among
    gate-trainable originals, gate-fixed rows are U whatever changed, newborns are N; the default gate is the
    vse_fv_train extra; duplicate / out-of-range ids and a missing extra are refused."""
    g0 = make_model(n=5)
    g = make_model(n=6)
    with torch.no_grad():
        g0._features_dc.data = torch.zeros(5, 1, 3)
        g0._opacity.data = torch.zeros(5, 1)
        g._features_dc.data = torch.zeros(6, 1, 3)
        g._opacity.data = torch.zeros(6, 1)
        g._features_dc.data[1] += 0.5             # dRGB = C0 * 0.5 = 0.14 >= 0.10 -> E
        g._opacity.data[2] = 2.0                  # |sigmoid(2) - 0.5| = 0.38 >= 0.20 -> E
        g._features_dc.data[4] += 5.0             # changed, but gate-fixed -> U
    g.register_extra("vg_orig_id", torch.tensor([1, 2, 3, 4, 5, 0]), "zero")
    gate = torch.tensor([True, True, True, False, False, True])
    cls, counts = el.row_classes(g, g0, gate=gate)
    assert cls.tolist() == [el.R_CLS, el.E_CLS, el.E_CLS, el.U_CLS, el.U_CLS, el.N_CLS]
    assert counts == {"U": 2, "R": 1, "E": 2, "N": 1}
    assert el.edited_rows(cls).tolist() == [False, True, True, False, False, True]   # U and R never "edited"
    # default gate = the vse_fv_train extra; without any gate nothing is U
    g.register_extra("vse_fv_train", gate, "parent")
    cls2, _ = el.row_classes(g, g0)
    assert torch.equal(cls2, cls)
    del g.extras["vse_fv_train"]
    cls3, counts3 = el.row_classes(g, g0)
    assert counts3["U"] == 0 and cls3.tolist() == [el.R_CLS, el.E_CLS, el.E_CLS, el.R_CLS, el.E_CLS, el.N_CLS]
    # refusals: duplicate positive ids, id beyond the G0 rows, missing extra
    g.extras["vg_orig_id"] = torch.tensor([1, 1, 3, 4, 5, 0])
    with pytest.raises(ValueError, match="duplicate"):
        el.row_classes(g, g0)
    g.extras["vg_orig_id"] = torch.tensor([1, 2, 3, 4, 6, 0])
    with pytest.raises(ValueError, match="exceeds"):
        el.row_classes(g, g0)
    g2 = make_model(n=2)
    with pytest.raises(ValueError, match="vg_orig_id"):
        el.row_classes(g2, g0)


@needs_model
@needs_s3
def test_lobe_maps():
    """(2) s/e/r rendered through the render path: one row per pixel, classes E/N/U/R -> e = 1 exactly on the
    E and N pixels (U rows never contribute to e, R rows neither), s = c_i there (0 where the lobe says no
    confidence), r = the row's residual on every covered pixel, and empty pixels are 0."""
    from test_vse import _fake_render_geom
    from beags import vse_geom as vg
    cam = _lobe_cam()
    g = make_model(n=4)
    with torch.no_grad():
        g._xyz.data = _lobe_rows()
        g._opacity.data = torch.full((4, 1), 1.0)
    col, row, _, _ = vg.project(vg.View.from_camera(cam), g._xyz.detach())
    xyz = g._xyz.detach()
    lobe = {"mu": torch.nn.functional.normalize(-xyz, dim=-1),        # camera centre = origin: dirs row -> cam
            "theta": torch.full((4,), 0.1), "ok": torch.tensor([True, True, True, True]),
            "margin_deg": 15.0, "cls": torch.tensor([el.E_CLS, el.N_CLS, el.U_CLS, el.R_CLS], dtype=torch.int8),
            "res": torch.tensor([0.3, 0.2, 0.9, 0.5])}
    maps = el.render_maps(cam, g, None, lobe, render=_fake_render_geom)
    px = lambda t, i: float(t[int(row[i]), int(col[i])])              # noqa: E731
    assert torch.allclose(maps["c"], torch.ones(4), atol=1e-5)        # every row seen along its mu
    assert px(maps["e"], 0) == pytest.approx(1.0) and px(maps["e"], 1) == pytest.approx(1.0)
    assert px(maps["e"], 2) == 0 and px(maps["e"], 3) == 0            # (9) U rows never contribute to e
    assert px(maps["s"], 0) == pytest.approx(1.0) and px(maps["s"], 2) == 0
    for i in range(4):
        assert px(maps["r"], i) == pytest.approx(float(lobe["res"][i]), abs=1e-5)
    assert float(maps["e"][0, 0]) == 0 and float(maps["s"][0, 0]) == 0 and float(maps["r"][0, 0]) == 0
    # a row the lobe rejects (ok False) loses s but keeps e (evidence of editing without directional confidence)
    lobe2 = {**lobe, "ok": torch.tensor([False, True, True, True])}
    maps2 = el.render_maps(cam, g, None, lobe2, render=_fake_render_geom)
    assert px(maps2["s"], 0) == 0 and px(maps2["e"], 0) == pytest.approx(1.0)


@needs_model
@needs_s3
def test_lobe_cache_and_k1_lobe(tmp_path, monkeypatch):
    """(e) lobe.pt: save/load roundtrip, a stale cache (other sha or build flag) returns None; vse_s3.k1_lobe
    builds once, hits the cache on the second call and rebuilds when a build flag or the start state changes."""
    lobe = {"mu": torch.randn(3, 3), "counts": {"U": 1}, "margin_deg": 15.0, "rho_low_share": 0.0,
            "e_cameras": ["K0"]}
    p = str(tmp_path / "lobe.pt")
    el.save_lobe(p, lobe, start_state_sha256="abc", lobe_q=0.9)
    back = el.load_lobe(p, start_state_sha256="abc", lobe_q=0.9)
    assert torch.equal(back["mu"], lobe["mu"]) and back["counts"] == {"U": 1}
    assert el.load_lobe(p, start_state_sha256="abc", lobe_q=0.8) is None          # stale flags
    assert el.load_lobe(p, start_state_sha256="zzz", lobe_q=0.9) is None          # another start state
    assert el.load_lobe(str(tmp_path / "missing.pt")) is None
    # k1_lobe: cache keyed by the start-state sha + LOBE_BUILD_FLAGS
    sp = tmp_path / "state.pt"
    sp.write_bytes(b"state-1")
    run = vse_s2.Run(str(tmp_path / "it1"))
    os.makedirs(run.root, exist_ok=True)
    a = _args()
    ctx = SimpleNamespace(args=a, g0=None, pipe=None)
    calls = []

    def fake_build(g, g0, targets, pipe, **kw):
        calls.append(kw)
        return {"mu": torch.zeros(2, 3), "counts": {"U": 0, "R": 2, "E": 0, "N": 0}, "rho_low_share": 0.25,
                "e_cameras": ["K0"], "margin_deg": kw["margin_deg"], "q": kw["q"]}
    monkeypatch.setattr(el, "build_lobe", fake_build)
    lb1 = vse_s3.k1_lobe(ctx, run, None, str(sp), [])
    assert len(calls) == 1 and os.path.exists(run("k1", "lobe.pt"))
    assert calls[0]["q"] == a.lobe_q and calls[0]["margin_deg"] == a.lobe_margin_deg
    lb2 = vse_s3.k1_lobe(ctx, run, None, str(sp), [])
    assert len(calls) == 1 and torch.equal(lb2["mu"], lb1["mu"])                  # cache hit, no rebuild
    ctx.args = Namespace(**{**vars(a), "lobe_q": 0.8})
    vse_s3.k1_lobe(ctx, run, None, str(sp), [])
    assert len(calls) == 2 and calls[1]["q"] == 0.8                               # a build flag change rebuilds
    sp.write_bytes(b"state-2")
    vse_s3.k1_lobe(ctx, run, None, str(sp), [])
    assert len(calls) == 3                                                        # a start-state change rebuilds


@needs_s3
def test_lobe_edit_masks():
    """edit_mask: warp targets supervise on their covered mask K only (W would count the w_unc pre-edit pixels),
    arc targets on W > 0, a key target without W on its K mask; a warp target without K is refused."""
    W = torch.tensor([[0.0, 1.0], [0.5, 0.0]])
    K = torch.tensor([[False, True], [False, False]])
    warp = {"kind": "warp", "W": W, "K": K, "name": "warp/c"}
    assert torch.equal(el.edit_mask(warp), K)                         # covered only, never the w_unc pixels
    arc = {"kind": "arc", "W": W, "K": K}
    assert torch.equal(el.edit_mask(arc), W > 0)
    key = {"kind": "key", "K": K}
    assert torch.equal(el.edit_mask(key), K)
    with pytest.raises(ValueError, match="covered"):
        el.edit_mask({"kind": "warp", "W": W, "name": "warp/x"})
    cam = SimpleNamespace(image_width=2, image_height=2)
    assert el.edit_mask({"kind": "key", "cam": cam}).all()            # a key valid everywhere trains everywhere


# ====================================================================== reply 23 (corrections after Job A)
def test_seam_score_generated_side_step():
    """Reply 23 item 1: a composite with a visible step on the GENERATED side of the paste (beyond the B ring)
    scores on the new KEEP/GENERATED-boundary seam metric while the old K-edge score (seam_kb_edge) misses it
    entirely - the old band never touched a Qwen pixel, the B ring sits between."""
    from beags import composite_metrics as cmet
    ramp = (0.1 + 0.5 * torch.arange(64).float() / 63.0).expand(48, 64)
    ref = ramp.unsqueeze(0).repeat(3, 1, 1)            # gentle real texture: a horizontal ramp
    K = torch.zeros(48, 64, dtype=torch.bool)
    K[:, :16] = True                                   # keep
    G = torch.zeros(48, 64, dtype=torch.bool)
    G[:, 24:] = True                                   # generated (Qwen); cols 16-23 = the B ring between
    comp = ref.clone()
    comp[:, :, 24:] = (comp[:, :, 24:] + 0.3).clamp(0, 1)              # a visible generated-side step at col 24
    old = cmet.seam_kb_edge(comp, ref, K)              # band = cols 14-17: all keep texture, the step is invisible
    new = cmet.seam_score(comp, ref, G)                # band = cols 20-27: straddles the generated edge
    assert old == pytest.approx(1.0, abs=0.01)
    assert new is not None and new > 2.0 and new > old + 1.0


@needs_s3
def test_variant_arc_masks_rules_differ(tmp_path, monkeypatch):
    """Reply 23 item 2: k1_compose recomputes the K1-arc frames' classes under EACH variant's K rule - a warp-rule
    variant (C1) and a strict directional one (C6) report different g_share_arcs / temporal IoU from the same
    stored arc files (Job A copied one top-level number into every variant)."""
    from beags import vse_geom as vg
    from test_vse import _FakeCam
    monkeypatch.setattr(vg, "make_camera",
                        lambda w2c, fx, fy, W, H, name, uid=0, image=None: _FakeCam(w2c, fx, fy, W, H, name, uid,
                                                                                    image))
    run = vse_s2.Run(str(tmp_path))
    name = "K1T"
    run.mk("arcs", name, "wvalid")
    fov = 2 * math.atan(1.0)
    frames = []
    valid = torch.zeros(16, 16, dtype=torch.bool)
    valid[:, :8] = True
    for k in range(3):
        vse_s2.save_mask(run("arcs", name, "wvalid", f"{k:05d}.png"), valid)
        frames.append({"w2c": np.eye(4).tolist(), "name": f"arc_{name}/{k:02d}"})
    json.dump({"fovx": fov, "fovy": fov, "width": 16, "height": 16, "frames": frames},
              open(run("arcs", name, "cams.json"), "w"))
    s = torch.zeros(16, 16)
    s[:, :4] = 0.6                                     # part of the warp region: above ev_lo, below ev_hi + band

    class FakeKS:
        def maps(self, cam):
            return {"s": s, "e": torch.ones(16, 16), "r": torch.zeros(16, 16), "alpha": torch.ones(16, 16)}
    ctx = SimpleNamespace(args=_args())
    out = vse_s3.variant_arc_masks(ctx, run, ["C1", "C6"], {"ksrc": FakeKS()})
    assert set(out) == {"C1", "C6"} and out["C1"]["frames"] == 3
    # C1 (warp rule): K = the stored validity, stable across frames; G = the invalid half
    assert out["C1"]["g_share_arcs"] == pytest.approx(0.5, abs=1e-6)
    assert out["C1"]["k_temporal_iou"] == pytest.approx(1.0)
    # C6 (pole_b): s never reaches ev_hi + band -> K empty, everything demoted; only the s >= ev_lo strip is B
    assert out["C6"]["k_temporal_iou"] is None and out["C6"]["raggedness"]["k_cells"] == 0
    assert out["C6"]["g_share_arcs"] == pytest.approx(0.75, abs=1e-6)
    assert out["C6"]["g_share_arcs"] != out["C1"]["g_share_arcs"]      # rules differ -> per-variant numbers differ
    # nothing to recompute without a directional context or stored arcs
    assert vse_s3.variant_arc_masks(ctx, run, ["C1"], None) is None
    assert vse_s3.variant_arc_masks(ctx, vse_s2.Run(str(tmp_path / "empty")), ["C1"], {"ksrc": FakeKS()}) is None


@needs_model
@needs_s3
def test_row_classes_mass_rule_and_lineage():
    """Reply 23 item 3: with wsum, E and N are edited only with >= 1 px of edit-supervised lobe mass; a cloned row
    whose parent is U and that received no edit mass is NOT edited (even though born_it >= 0 for it); a mass-less
    newborn without a usable lineage falls back to U; an edited parent passes E on."""
    g0 = make_model(n=3)
    g = make_model(n=7)
    with torch.no_grad():
        g0._features_dc.data = torch.zeros(3, 1, 3)
        g0._opacity.data = torch.zeros(3, 1)
        g._features_dc.data = torch.zeros(7, 1, 3)
        g._opacity.data = torch.zeros(7, 1)
        g._features_dc.data[0] += 0.5             # oid 1, changed, mass -> E
        g._features_dc.data[1] += 0.5             # oid 2, changed, NO mass -> R (deltas alone no longer suffice)
    g.register_extra("vg_orig_id", torch.tensor([1, 2, 3, 0, 0, 0, 0]), "zero")
    # lineage ("parent"-inherited vg_orig_id copy): row 3 cloned from the U original (oid 3), row 4 from the E
    # original (oid 1), row 5 seed descent (0), row 6 seed descent with its own edit mass
    g.register_extra("vg_lineage_id", torch.tensor([1, 2, 3, 3, 1, 0, 0]), "parent")
    gate = torch.tensor([True, True, False, True, True, True, True])
    wsum = torch.tensor([5.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
    cls, counts = el.row_classes(g, g0, gate=gate, wsum=wsum)
    assert cls.tolist() == [el.E_CLS, el.R_CLS, el.U_CLS,
                            el.U_CLS,         # THE spec test: clone of a U parent, no edit mass -> not edited
                            el.E_CLS,         # clone of the edited original: inherits E
                            el.U_CLS,         # seed descent, no mass, no usable lineage -> U fallback
                            el.N_CLS]         # newborn WITH edit mass stays N (edited)
    assert counts == {"U": 3, "R": 1, "E": 2, "N": 1}
    assert el.edited_rows(cls).tolist() == [True, False, False, False, True, False, True]
    # without the lineage extra every mass-less newborn falls back to U
    del g.extras["vg_lineage_id"]
    cls2, _ = el.row_classes(g, g0, gate=gate, wsum=wsum)
    assert cls2.tolist()[3:6] == [el.U_CLS, el.U_CLS, el.U_CLS]
    # wsum None keeps the pre-rule behaviour (test_lobe_row_classes pins it in full)
    cls3, _ = el.row_classes(g, g0, gate=gate)
    assert cls3.tolist() == [el.E_CLS, el.E_CLS, el.U_CLS, el.N_CLS, el.N_CLS, el.N_CLS, el.N_CLS]


@needs_s3
def test_compose_variant_own_paste_state():
    """Reply 23 item 4: each directional variant composites from ITS OWN K mask - injecting distinct masks per
    mode yields distinct composites and distinct paste stats (in Job A, C6's paste state equalled C5's although
    its K was empty), and an empty K pastes Qwen everywhere."""
    torch.manual_seed(0)
    H = W = 32
    qwen = torch.rand(3, H, W)
    keep = torch.rand(3, H, W)
    valid = torch.zeros(H, W, dtype=torch.bool)
    valid[:, :16] = True
    rgb_w = torch.rand(3, H, W)
    r_start = torch.rand(3, H, W)
    K5 = torch.zeros(H, W, dtype=torch.bool)
    K5[:, :16] = True                                  # hybrid keeps the warp half
    K6 = torch.zeros(H, W, dtype=torch.bool)           # pole_b keeps nothing (the Job A C6 situation)

    class FakeKS:
        def classes(self, cam, valid, alpha, D=None, src=None, centres=None, mode=None):
            K = {"hybrid": K5, "pole_b": K6}[mode]
            cls = torch.full((H, W), vm.G_CLS, dtype=torch.int8)
            cls[K] = vm.K_CLS
            return cls, K, {"mode": mode, "k_px": int(K.sum())}, {"s": torch.zeros(H, W)}
    dird = {"ksrc": FakeKS(), "valid": valid, "rgb_w": rgb_w, "r_start": r_start,
            "Dt": torch.ones(H, W), "At": torch.ones(H, W), "srcm": torch.zeros(H, W, dtype=torch.int64),
            "centres": [np.zeros(3)]}
    ctx = SimpleNamespace(args=_args())
    cls0 = torch.full((H, W), vm.G_CLS, dtype=torch.int8)
    c5, _, K5_, gen5, _, led5 = vse_s3.compose_variant(ctx, "C5", qwen, None, None, keep, cls0, (0.8, 1.25),
                                                       dird, None)
    c6, _, K6_, gen6, _, led6 = vse_s3.compose_variant(ctx, "C6", qwen, None, None, keep, cls0, (0.8, 1.25),
                                                       dird, None)
    keep_v = torch.where(valid[None], rgb_w, r_start)
    assert torch.equal(c5[:, K5_], keep_v[:, K5_])                     # the hard keep check holds
    assert torch.equal(gen5, ~K5) and torch.equal(gen6, ~K6)           # the paste mask IS the variant's own ~K
    assert not torch.equal(c5, c6)                                     # distinct masks -> distinct composites
    assert led5["paste"] != led6["paste"]                              # ... and distinct paste stats
    assert led5["paste"]["generate_share"] == pytest.approx(float((~K5).float().mean()))
    assert led6["paste"]["generate_share"] == pytest.approx(1.0)       # empty K: Qwen everywhere
