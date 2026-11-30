"""G3-P2 CPU tests (analyst replies 38/39/43/44; GLOSSARY "G3-P2" / "P2 steps"): the V8 polish round on the G3
state.

(1) REQUIRED hook matrix (reply 39, must pass before any GPU job): install_sdedit + install_x0_pin together on the
    REAL Wan UniPC schedule at init_sigma 0.70, 0.62 and 1.0 (the 1.0 case = the V5 regression): the pin fires on
    EVERY remaining step of the SLICED schedule and only those; pinned latent cells stay on the (1 - s) z + s eps
    path and end at z (max |d| < 1e-4, the latent-level bit-exactness - recon correction: pixel bit-exactness
    after the VAE decode does not hold); unpinned cells start from the noised guide at exactly sigma. Modelled on
    tests/test_vace_hooks.py's stubs (vace_hooks is importable without the GPU pipeline; the scheduler tests skip
    in the GW env, where diffusers is absent - run them in the qwenedit env as test_vace_hooks documents).
    NOTE (recon correction 5): run_arm installs the SDEdit hook only for init_sigma < 1.0 STRICTLY
    (vace_probe.py); the direct install_sdedit(sched, 1.0) call here slices at index 0 (the full schedule) and
    does NOT mirror run_arm's 1.0 behaviour (full schedule, NO hook, pure-noise latents) - that routing rule is
    asserted separately through hooks_requested.
(2) step registration: the p2 steps sit OUTSIDE the k1 chain (DEPS edges only among p2 nodes, p2_render DEPS [] =
    the k1_compose pattern), no old node gains a dependent, defaults-off byte-identity of the records (the new
    --p2_* flags never enter a pre-P2 step's record, fan_fit's catch-all included), per-tag records and done-files
    (apply_p2_tag), the control-arm wiring (DEPS/p2_scope), the gsi pin-source refusal.
(3) the bridge path: both endpoints exact, pivot on every generated frame's centre ray, the shared pivot = K0's.
(4) photometric-only targets: p2_weights (K at w_k, generated at --p2_w) and D_hat / D_mask / U None by
    construction (no L_d on generated pixels, reply 39).
(4b) the FRAME-0 LEAD-IN rule (defect fix 2026-11-28): the pixels job's --mask_mode group rebuild hardwires
    frame0_keep=True (vace_probe.group_masks -> vace_hooks.generate_masks_group, read-only peer code), so frame 0
    of every P2 window is KEPT, never generated. p2_masks must therefore PASS the reply-31 fail-fast on a
    part-K/part-G frame 0 (the old check raised on every real window), keep frames 1+ exactly ~K, and
    p2_target_frames / p2_accepted must exclude frame 0 (nothing trains on VACE's guide-reproduced fit-render
    fill at --p2_w).
(5) slurm/vse_s3.sh: bash -n, the STAGE guard, and the '# ---- p2 nodes' block extracted verbatim and run with
    stub steps (STOP_AFTER + the P2c control skip), the test_g3 k1-block pattern (the peer's fan / chain test
    sections in test_vse_s3.py are untouched).

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider -rs gaussian_wrapping/tests/test_p2.py
qwenedit env (no pytest there; the scheduler tests run, the vse_s3 ones skip):
    OMP_NUM_THREADS=2 timeout 550 /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python \\
        gaussian_wrapping/tests/test_p2.py
"""
import json
import os
import subprocess
import sys
import traceback
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.insert(0, str(GW / "tests"))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from beags import vace_hooks as vh  # noqa: E402
from beags import vse_masks as vm  # noqa: E402

try:
    import pytest
except Exception:  # qwenedit env: no pytest; the __main__ runner below takes over
    pytest = None

try:
    import make_camera_path as mcp
    import vse_s3
except Exception:  # qwenedit env, or simple_knn without the cuda/gcc modules
    mcp = vse_s3 = None

try:
    import vace_probe as vp  # importable in both envs (no diffusers at module level)
except Exception:
    vp = None


class _Skip(Exception):
    pass


def _skip(msg):
    if pytest is not None:
        pytest.skip(msg)
    raise _Skip(msg)


if pytest is not None:
    needs_s3 = pytest.mark.skipif(vse_s3 is None, reason="vse_s3 not importable (GW env only)")
else:
    def needs_s3(f):                           # qwenedit env (no pytest): the __main__ runner reports the skip
        import functools

        @functools.wraps(f)
        def wrap(*a, **k):
            if vse_s3 is None:
                raise _Skip("vse_s3 not importable (GW env only)")
            return f(*a, **k)
        return wrap

WAN_SCHED = "/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers/scheduler/scheduler_config.json"
FLOW_SHIFT = 3.0
SHAPE = (1, 16, 4, 4, 6)               # one reference slot + L = 3 latents (9 frames), 32 x 48 px (the toy stubs)


def _unipc():
    try:
        import diffusers  # noqa: F401
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    except Exception as e:  # GW env
        _skip(f"diffusers not importable: {e}")
    if not os.path.exists(WAN_SCHED):
        _skip(f"missing {WAN_SCHED}")
    return UniPCMultistepScheduler.from_config(json.load(open(WAN_SCHED)), flow_shift=FLOW_SHIFT)


def _toy(seed=0, n_ref=1):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn((1, 16, SHAPE[2] - n_ref) + SHAPE[3:], generator=g)
    x = torch.randn(SHAPE, generator=g)
    outs = [torch.randn(SHAPE, generator=g) for _ in range(30)]
    cells = torch.rand((1, 1) + SHAPE[2:], generator=g) > 0.5
    cells[:, :, :n_ref] = False
    return z, x, outs, cells


def _path_dev(sigmas, traj, x_init, z_full, cells, upto=None):
    s = [float(v) for v in sigmas]
    eps = (x_init - (1 - s[0]) * z_full) / s[0]
    c = cells.expand_as(x_init)
    dev = 0.0
    for i, x in enumerate(traj[:upto]):
        p = (1 - s[i + 1]) * z_full + s[i + 1] * eps
        dev = max(dev, float((x - p)[c].abs().max()))
    return dev


def _args(extra=()):
    p = ArgumentParser()
    vse_s3.add_args(p)
    return p.parse_args(["fan", "--run", "x"] + list(extra))


# ====================================================================== 1. the hook matrix (REQUIRED, reply 39)
def test_sdedit_pin_matrix():
    """install_sdedit + install_x0_pin together at init_sigma 0.70 / 0.62 / 1.0 on the real 30-step Wan UniPC
    schedule: the pin fires on every remaining step of the sliced schedule and only those, pinned cells end at z
    (max |d| < 1e-4 in LATENT space) and stay on the (1 - s) z + s eps path, unpinned cells start from the noised
    guide at exactly s0 = the sliced schedule's first sigma. The 1.0 row slices at index 0 (the full schedule);
    run_arm would NOT install the hook there (strict < 1.0, asserted in test_run_arm_sigma_one_routing)."""
    for sigma in (0.70, 0.62, 1.0):
        sched = _unipc()
        s0, undo = vh.install_sdedit(sched, sigma, steps=30)
        try:
            ref = _unipc()
            ref.set_timesteps(30)
            k0 = vh._start_index(ref.sigmas, sigma)
            assert (k0 == 0) == (sigma == 1.0), (sigma, k0)          # 0.70 / 0.62 really slice; 1.0 = full
            if sigma < 1.0:
                assert abs(s0 - sigma) < 0.05, (sigma, s0)           # the nearest schedule sigma
            sched.set_timesteps(30)
            n = len(sched.timesteps)
            assert n == 30 - k0 and len(sched.sigmas) == n + 1
            assert float(sched.sigmas[0]) == s0 and float(sched.sigmas[-1]) == 0.0
            z, _, outs, cells = _toy(3)
            noise = torch.randn(SHAPE, generator=torch.Generator().manual_seed(7))
            x = vh.sdedit_latents(z, noise, s0)
            zf = vh._pad_front(z, SHAPE[2])
            # unpinned cells (and all cells) start from the noised guide at exactly sigma s0
            assert torch.allclose(x, (1.0 - s0) * zf + s0 * noise, atol=0, rtol=0)
            pin = vh.install_x0_pin(sched, z, cells)
            try:
                traj, xx = [], x
                for i, t in enumerate(sched.timesteps):
                    xx = sched.step(outs[i], t, xx, return_dict=False)[0]
                    traj.append(xx.clone())
            finally:
                pin()
            # the pin fired on EVERY remaining step of the sliced schedule and only those
            assert {e["step"] for e in pin.log} == set(range(n)), sigma
            assert all(e["pinned"] for e in pin.log), sigma
            c = cells.expand_as(x)
            assert float((traj[-1] - zf)[c].abs().max()) < 1e-4, sigma   # pinned cells end AT z (latent level)
            assert _path_dev(sched.sigmas, traj, x, zf, cells) < 1e-4, sigma
            assert "step" not in sched.__dict__ and "convert_model_output" not in sched.__dict__
        finally:
            undo()
        sched.set_timesteps(30)
        assert len(sched.timesteps) == 30 and "set_timesteps" not in sched.__dict__


def test_run_arm_sigma_one_routing():
    """Recon correction 5: run_arm installs the SDEdit hook only for init_sigma < 1.0 STRICTLY - at 1.0 with every
    other hook at its default, the pixels path stays byte-identical (hooks_requested False: full schedule, no
    hook, pure-noise latents); 0.70 / 0.62 (and the P2 pin flags) route through run_arm."""
    if vp is None:
        _skip("vace_probe not importable")
    base = {k: v for k, v in vp.HOOK_DEFAULTS.items()}
    assert base["init_sigma"] == 1.0 and base["pin"] == "off" and base["pin_release_sigma"] == 0.0
    a0 = Namespace(**base, scheduler="unipc")
    assert not vp.hooks_requested(a0, {})                            # 1.0 = the byte-identical pixels path
    for sigma in (0.70, 0.62):
        assert vp.hooks_requested(Namespace(**{**base, "init_sigma": sigma}, scheduler="unipc"), {})
    p2 = Namespace(**{**base, "pin": "x0", "pin_cells": "group", "mask_mode": "group", "init_sigma": 0.70},
                   scheduler="unipc")
    assert vp.hooks_requested(p2, {})                                # the vace_p2 invocation routes to run_arm


# ====================================================================== 2. registration + byte-identity
@needs_s3
def test_p2_registration_outside_k1_chain():
    """The p2 steps join the graph without giving ANY old node a dependent: DEPS edges stay inside the p2 set,
    p2_render has DEPS [] (the k1_compose pattern for the edge INTO the k1 chain: runtime input checks)."""
    assert vse_s3.P2_STEPS == ("p2_render", "p2_fit", "p2_eval")
    assert vse_s3.STAGES["p2"] == list(vse_s3.P2_STEPS)
    for c in vse_s3.P2_STEPS:
        assert c in vse_s3.STEPS and c in vse_s3.FUNCS and c in vse_s3.DONE and c in vse_s3.DEPS
    assert "vace_p2" in vse_s3.DONE and "vace_p2" in vse_s3.DEPS and "vace_p2" in vse_s3.NODE_ORDER
    assert vse_s3.DEPS["p2_render"] == []
    p2_nodes = set(vse_s3.P2_NODES)
    for n in vse_s3.NODE_ORDER:
        if n not in p2_nodes:
            assert not set(vse_s3.dependents(n)) & p2_nodes, n       # no old node gained a p2 dependent
    assert vse_s3.dependents("p2_render") == ["vace_p2", "p2_fit", "p2_eval"]
    for dep_list in (vse_s3.DEPS[c] for c in vse_s3.P2_NODES):
        assert set(dep_list) <= p2_nodes                             # never an edge onto a k1 / fan / chain node
    assert "p2_render" not in vse_s3.dependents("k1_fit")            # k1_fit's dependents unchanged
    assert vse_s3.parse_cmds("p2") == list(vse_s3.P2_STEPS)
    assert vse_s3.K1_STEPS == ("k1_keep", "k1_edit", "k1_render", "k1_fit", "k1_eval")   # untouched


@needs_s3
def test_p2_defaults_and_byte_identity():
    """Every --p2_* flag defaults to the spec value, and with the defaults NO pre-P2 step's record carries them
    (fan_fit's owns-every-unnamed-flag catch-all included), so existing records never go stale and new ones are
    byte-identical; the p2 steps' own records DO carry them, per tag."""
    a = _args()
    assert (a.p2_tag, a.p2_sigma, a.p2_iters, a.p2_control) == ("r1", 0.70, 2000, 0)
    assert (a.p2_pin_source, a.p2_start, a.p2_pin_s) == ("ewarp", "", 0.35)
    assert (a.p2_paths, a.p2_w, a.p2_stride) == ("orbit,k1hm,bridge", 0.5, 4)
    assert (a.p2_gate_cover, a.p2_k0_floor) == (0.90, 0.0)
    assert "p2_tag" in vse_s3.FP_IGNORE                              # dir-selecting, like k_it
    pre = [c for c in vse_s3.STEPS if c not in vse_s3.P2_STEPS] + ["refit_all_fit"]
    for c in pre:
        rec = vse_s3.step_args(a, c)
        assert not set(vse_s3.P2_NEW_FLAGS) & set(rec), (c, sorted(set(vse_s3.P2_NEW_FLAGS) & set(rec)))
        assert "p2_tag" not in rec, c
    own_union = set()
    for c in vse_s3.P2_STEPS:
        own_union |= set(vse_s3.step_args(a, c))
    for k in vse_s3.P2_NEW_FLAGS:
        assert k in own_union, k                                     # every new flag is owned by a p2 step
    assert vse_s3.record_name(a, "p2_fit") == "p2_fit_r1"
    assert vse_s3.record_name(_args(["--p2_tag", "p2a"]), "p2_fit") == "p2_fit_p2a"
    assert vse_s3.record_name(a, "fan_fit") == "fan_fit"             # pre-P2 names untouched


@needs_s3
def test_p2_stale_scope_isolation():
    """A non-p2 job's stale scope never contains a p2 step (it can neither compare nor delete p2 records /
    outputs), and a p2 job's scope contains ONLY the p2 steps (it never deletes fan / chain / k1 work)."""
    a = _args()
    for cmds in (["fan_render"], ["chain_fit"], list(vse_s3.K1_STEPS), []):
        sc = vse_s3.stale_scope(a, cmds)
        assert not set(sc) & set(vse_s3.P2_STEPS), cmds
    a_p2 = _args()
    a_p2.cmd = "p2_fit,p2_eval"
    assert tuple(vse_s3.stale_scope(a_p2, ["p2_fit", "p2_eval"])) == vse_s3.P2_STEPS
    assert vse_s3.p2_active(a_p2) and not vse_s3.p2_active(a)
    a_ca = _args()
    a_ca.cmd = "check_args:p2"
    assert vse_s3.p2_active(a_ca)                                    # the sh job's first GW call
    ctrl = _args(["--p2_control", "1"])
    ctrl.cmd = "p2_fit"
    assert tuple(vse_s3.stale_scope(ctrl, ["p2_fit"])) == ("p2_fit", "p2_eval")


@needs_s3
def test_apply_p2_tag_and_control_wiring():
    """apply_p2_tag rebinds the (static) DONE strings to p2/<tag>/ per --p2_paths (the apply_compose_tag pattern)
    and gives the P2c control arm DEPS["p2_fit"] = [] (fit without render / VACE; runtime input checks)."""
    try:
        vse_s3.apply_p2_tag(_args(["--p2_tag", "p2a", "--p2_paths", "orbit,bridge"]))
        assert vse_s3.DONE["p2_render"] == ["p2/p2a/render.json"]
        assert vse_s3.DONE["vace_p2"] == ["p2/p2a/vace/orbit/stats.json", "p2/p2a/vace/bridge/stats.json"]
        assert vse_s3.DONE["p2_fit"] == ["p2/p2a/p2_fit/metrics.json"]
        assert vse_s3.DONE["p2_eval"] == ["p2/p2a/metrics_p2.json"]
        assert vse_s3.DEPS["p2_fit"] == ["vace_p2"]
        vse_s3.apply_p2_tag(_args(["--p2_control", "1"]))
        assert vse_s3.DEPS["p2_fit"] == []                           # the control fit has no vace edge
        # even in control mode no old node gains a dependent
        for n in vse_s3.NODE_ORDER:
            if n not in vse_s3.P2_NODES:
                assert not set(vse_s3.dependents(n)) & set(vse_s3.P2_NODES), n
    finally:
        vse_s3.apply_p2_tag(_args())                                 # restore the default r1 binding
    assert vse_s3.DONE["vace_p2"] == [f"p2/r1/vace/{n}/stats.json" for n in vse_s3.P2_PATHS]
    assert vse_s3.DEPS["p2_fit"] == ["vace_p2"]


@needs_s3
def test_p2_validate_refusals():
    """Loud refusals: --p2_pin_source gsi (interface reservation for the peer's snap_gsi), a bad tag, a bad path
    set, sigma / pin bars out of range."""
    with pytest.raises(SystemExit, match="GSI not yet ported"):
        vse_s3.validate_p2(_args(["--p2_pin_source", "gsi"]))
    with pytest.raises(SystemExit):
        vse_s3.validate_p2(_args(["--p2_tag", "a/b"]))
    with pytest.raises(SystemExit):
        vse_s3.p2_paths_of(_args(["--p2_paths", "orbit,nope"]))
    with pytest.raises(SystemExit):
        vse_s3.validate_p2(_args(["--p2_sigma", "0"]))
    with pytest.raises(SystemExit):
        vse_s3.validate_p2(_args(["--p2_pin_s", "1.5"]))
    vse_s3.validate_p2(_args())                                      # the defaults pass
    assert vse_s3.p2_paths_of(_args(["--p2_paths", "bridge,orbit"])) == ("orbit", "bridge")   # canonical order


# ====================================================================== 3. the bridge path
@needs_s3
def test_bridge_endpoints_exact():
    """Both endpoints exact: frame 0 = K0's w2c (exact_key), frame -1 = K1's w2c FORCED (mcp.arc_frames'
    exact_key covers frame 0 only - recon correction 8); the shared pivot = K0's (pivot_depth on K0's centre ray),
    and the pivot stays on every generated frame's centre ray. A K1 that genuinely lies on an arc about that pivot
    is recovered with a tiny pre-force endpoint error; a K1 off the arc still gets exact endpoints, with its
    pivot_off_axis measured and reported, never assumed zero."""
    up = np.array([0.0, 1.0, 0.0])
    w2c_k0 = np.eye(4)                                               # camera at the origin looking +z
    pd = 2.0
    for az, el, rs in ((30.0, 5.0, 1.1), (-25.0, -7.0, 0.9)):
        w2c_k1 = mcp.arc_frames(w2c_k0, pd, up, az, el, rs, frames=2, exact_key=True)[0][1]
        w2cs, pivot, info = vse_s3.p2_bridge_w2cs(w2c_k0, pd, up, w2c_k1, frames=41)
        assert len(w2cs) == 41
        assert np.array_equal(w2cs[0], w2c_k0)                       # exact_key
        assert np.array_equal(w2cs[-1], w2c_k1)                      # forced far endpoint
        assert np.allclose(pivot, [0.0, 0.0, 2.0])
        assert info["end_centre_err"] < 1e-9, info                   # recovered az/el/rs before the forcing
        assert abs(info["az_deg"] - az) < 1e-6 and abs(info["radius_scale"] - rs) < 1e-9
        for w in w2cs:                                               # the arc invariant on every frame
            z, off = vse_s3.pivot_on_ray(w, pivot)
            assert off < 1e-9 and z > 0, (off, z)
    # a K1 NOT looking at the shared pivot: endpoints still exact, off-axis measured and reported
    w2c_k1b = mcp.arc_frames(w2c_k0, pd, up, 20.0, 0.0, 1.0, frames=2)[0][1].copy()
    w2c_k1b[:3, 3] += np.array([0.05, 0.0, 0.0])                     # nudge the pose off the arc
    w2cs, pivot, info = vse_s3.p2_bridge_w2cs(w2c_k0, pd, up, w2c_k1b, frames=41)
    assert np.array_equal(w2cs[-1], w2c_k1b) and np.array_equal(w2cs[0], w2c_k0)
    assert info["pivot_off_axis_k1"] > 1e-4                          # honest: the invariant fails AT K1, reported
    assert len(w2cs) == 41 and (vse_s3.P2_FRAMES["bridge"] - 1) % 4 == 0


@needs_s3
def test_p2_window_sizes_are_vace_legal():
    """61 / 81 / 41 frames all satisfy the 4k+1 VACE window rule (and the request builder accepts them at a
    16-multiple size) - the arc machinery's 81/65 hardwiring is bypassed by p2's own stats / requests."""
    for name, n in vse_s3.P2_FRAMES.items():
        assert (n - 1) % 4 == 0, (name, n)
        assert vh.latent_frames(n) == (n - 1) // 4 + 1
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for n in (61, 41, 81):
            req = vm.vace_request(n, n, 768, 512, td, td, td, os.path.join(td, "k.png"), "depth",
                                  os.path.join(td, "out"), list(range(n)))
            assert req["frames"] == n and req["kept"] == n and req["accepted"] == list(range(n))


# ====================================================================== 4. photometric-only targets (reply 39)
@needs_s3
def test_photometric_weights_and_no_depth_supervision():
    """p2_weights: pinned (K) pixels at w_k, everything else at --p2_w; and a p2 target carries NO depth
    supervision by construction (D_hat / D_mask / U all None -> L_d never reaches generated pixels)."""
    cls = torch.full((6, 8), int(vm.G_CLS), dtype=torch.int8)
    cls[0, :3] = vm.K_CLS
    cls[2, 4] = vm.B_CLS                                             # a stray B pixel counts as generated
    W = vse_s3.p2_weights(cls, 0.5, 0.25)
    assert W.dtype == torch.float32 and W.shape == (6, 8)
    assert torch.all(W[cls == vm.K_CLS] == 0.25)
    assert torch.all(W[cls != vm.K_CLS] == 0.5)
    cam = SimpleNamespace(image_name="p2_orbit/112")
    t = vse_s3.make_target(cam, torch.rand(3, 6, 8), W, None, None, None, cls == vm.K_CLS, "orbit")
    assert t["D_hat"] is None and t["D_mask"] is None and t["U"] is None
    assert t["arc"] == "orbit" and t["kind"] == "arc"
    # make_target stores the rgb as fp16 (save_targets' precision) and keeps the full-precision original_image
    assert torch.allclose(cam.original_image, t["rgb"].float(), atol=1e-3)


# ====================================================================== 4b. the frame-0 lead-in (defect fix)
@needs_s3
def test_p2_masks_frame0_lead_in():
    """Defect fix 2026-11-28 (the reply-31 mirror, lead-in form): a part-K/part-G frame 0 - what EVERY real P2
    window has, since no polish path starts on a composite key - must PASS p2_masks with frame 0 all-keep and
    frames 1+ exactly ~K. The old check demanded (M | K).all() with no frame-0 carve-out and raised on every
    p2_render path (vm.generate_masks and the pixels job's rebuilt mask both hardwire frame0_keep=True)."""
    T, H, W = 9, 16, 24
    cls = torch.full((T, H, W), int(vm.G_CLS), dtype=torch.int8)
    cls[:, :, :8] = vm.K_CLS                                         # part K / part G on EVERY frame, 0 included
    cls[3, 2:5, 10:20] = vm.K_CLS                                    # some per-frame structure
    Km = cls == vm.K_CLS
    M = vse_s3.p2_masks(cls, 2)
    assert M.shape == (T, H, W) and M.dtype == torch.bool
    assert not bool(M[0].any())                                      # frame 0: the all-keep lead-in
    assert torch.equal(M[1:], ~Km[1:])                               # frames 1+: generate EXACTLY ~K
    assert not bool((M | Km).all())                                  # the OLD carve-out-free check would have died
    assert not bool(vh.generate_masks_group(cls, 2)[0].any())        # the pixels job keeps frame 0 too (hardwired)
    cls0 = cls.clone()
    cls0[0] = vm.K_CLS                                               # an all-K frame 0 passes as well: the lead-in
    assert not bool(vse_s3.p2_masks(cls0, 2)[0].any())               # carve-out is a superset of render_arc's
    bad = cls.clone()
    bad[4, 0, 9] = vm.K_CLS                                          # an isolated K px: dilated G overlaps it, the
    M2 = vse_s3.p2_masks(bad, 2)                                     # & ~K clip keeps the invariant (never raises
    assert torch.equal(M2[1:], ~(bad == vm.K_CLS)[1:])               # on a legal cls map)


@needs_s3
def test_p2_lead_in_excluded_from_targets_and_accepted():
    """p2_target_frames drops frame 0 on every path length / stride (the fit never sees the lead-in frame), keeps
    the far orbit endpoint at the default stride, and p2_accepted = all frames but 0 (metrics side). The control
    arm's gate cameras are built from the SAME indices (asserted on the source to stay render-free)."""
    assert vse_s3.p2_target_frames(61, 4) == list(range(4, 61, 4))   # orbit: 4..60, endpoint 160 kept
    assert vse_s3.p2_target_frames(61, 4)[-1] == 60
    assert vse_s3.p2_target_frames(81, 4) == list(range(4, 81, 4))
    assert vse_s3.p2_target_frames(41, 1) == list(range(1, 41))      # stride 1 still excludes only frame 0
    for n, s in ((61, 4), (81, 4), (41, 1), (41, 5)):
        assert 0 not in vse_s3.p2_target_frames(n, s), (n, s)
    assert vse_s3.p2_accepted(5) == [1, 2, 3, 4]
    import inspect
    src = inspect.getsource(vse_s3.step_p2_fit)
    assert "p2_target_frames" in src                                 # the control arm's e_cams use the same frames
    src_r = inspect.getsource(vse_s3.step_p2_render)
    assert "p2_accepted" in src_r and "list(range(len(cams)))" not in src_r
    src_t = inspect.getsource(vse_s3.p2_build_targets)
    assert "p2_target_frames" in src_t and "range(0," not in src_t


# ====================================================================== 5. the slurm block
def _sh_text():
    return (ROOT / "slurm" / "vse_s3.sh").read_text()


def test_slurm_p2_parses_and_guards():
    sh = ROOT / "slurm" / "vse_s3.sh"
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    txt = _sh_text()
    assert "# ---- p2 nodes" in txt and "# ---- end p2 nodes" in txt
    # the STAGE guard admits p2 while the peer-test-anchored literal case line stays byte-identical
    assert '[ "$STAGE" != p2 ]' in txt and 'case "$STAGE" in fan|chain|k1|refit_all)' in txt
    assert "refit_all or p2" in txt
    assert "--pin x0 --pin_cells group --mask_mode group --init_sigma $P2_SIGMA" in txt
    assert "--account=IscrC_P2R-GS" in txt and "--qos=boost_qos_dbg" in txt   # untouched job header
    # the shared end-of-job summary reads metrics_${STAGE}.json with k1-shaped keys: the p2 branch exits before it
    p2_branch = txt.split('elif [ "$STAGE" = p2 ]; then', 2)[2].split("elif ", 1)[0]
    assert "exit 0" in p2_branch and "metrics_k1.json" in p2_branch


def test_stop_after_p2(tmp_path):
    """The p2 node loop extracted verbatim (the test_g3 k1-block pattern) and run with stub steps: STOP_AFTER
    stops right after the named node, a resubmit continues from the done-files, and P2_CONTROL=1 (the P2c arm)
    skips p2_render / vace_p2."""
    txt = _sh_text()
    chunk = txt.split("# ---- p2 nodes", 1)[1].split("\n", 1)[1].split("# ---- end p2 nodes", 1)[0]
    stubs = """
set -eu
RUN="$1"; LOG="$RUN/log.txt"; P2_TAG="${P2_TAG:-r1}"
mark() { local n=$1; shift; local all=1 f
  for f in "$@"; do [ -f "$RUN/$f" ] || all=0; done
  if [ "$all" = 1 ]; then echo "skip $n" >> "$LOG"; else echo "run $n" >> "$LOG"
    for f in "$@"; do mkdir -p "$RUN/$(dirname "$f")"; : > "$RUN/$f"; done; fi; }
gw_step() { local s=$1; shift; mark "$s" "$@"; }
p2_vace_step() { mark vace_p2 "p2/$P2_TAG/vace/orbit/stats.json" "p2/$P2_TAG/vace/k1hm/stats.json" \\
                 "p2/$P2_TAG/vace/bridge/stats.json"; }
"""
    runner = stubs + chunk + '\nP2_STOPPED=0\nrun_p2_nodes\necho "stopped=$P2_STOPPED" >> "$LOG"\n'

    def go(d, stop_after="", control="0"):
        env = {**os.environ, "STOP_AFTER": stop_after, "P2_CONTROL": control, "P2_TAG": "r1"}
        r = subprocess.run(["bash", "-c", runner, "bash", str(d)], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return (d / "log.txt").read_text().splitlines()

    d1 = tmp_path / "a"
    d1.mkdir()
    log1 = go(d1, stop_after="vace_p2")
    assert log1 == ["run p2_render", "run vace_p2", "stopped=1"]     # nothing after vace_p2 ran
    log2 = go(d1)
    assert log2[len(log1):] == ["skip p2_render", "skip vace_p2", "run p2_fit", "run p2_eval", "stopped=0"]
    d2 = tmp_path / "ctrl"
    d2.mkdir()
    log3 = go(d2, control="1")                                       # P2c: no render, no VACE, fit + eval only
    assert "run p2_render" not in log3 and "run vace_p2" not in log3
    assert log3[-3:] == ["run p2_fit", "run p2_eval", "stopped=0"]


# ====================================================================== 6. odds and ends
@needs_s3
def test_p2_run_dir_and_start_default(tmp_path):
    import vse_s2 as s2
    a = _args(["--p2_tag", "p2b"])
    run = s2.Run(str(tmp_path))
    prun = vse_s3.p2_run(run, a)
    assert prun.root == os.path.join(str(tmp_path), "p2", "p2b")
    assert vse_s3.p2_start_path(a, run) == run("k1_fit", "state.pt")
    a2 = _args(["--p2_start", "/x/state.pt"])
    assert vse_s3.p2_start_path(a2, run) == "/x/state.pt"            # the peer's refit_all parametrisation


@needs_s3
def test_g2_fv_mode_p2_detection():
    """main() validates the FV flags before the step dispatch with stage 'fan' for anything that is not a k1
    command; the rebind routes p2 invocations through the k1 validation (start state resolvable), so the p2 job's
    --g2_fv 1 bundle is not refused over --fan_start (recon correction 12)."""
    a = _args(["--g2_fv", "1", "--fv_gate_tau", "1.0", "--g2_run", "g2dir"])
    a.cmd = "p2_fit"
    assert vse_s3.g2_fv_mode(a, "fan") == "fv"                       # p2_active -> the k1 path
    a_fan = _args(["--g2_fv", "1", "--fv_gate_tau", "1.0", "--g2_run", "g2dir"])
    a_fan.cmd = "fan"
    with pytest.raises(SystemExit):                                  # a real fan job keeps its own refusal
        vse_s3.g2_fv_mode(a_fan, "fan")


# ====================================================================== plain-script runner (qwenedit env)
if __name__ == "__main__":
    fails = skips = runs = 0
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_") and callable(v)}.items()):
        import inspect
        import tempfile
        kwargs = {}
        if "tmp_path" in inspect.signature(fn).parameters:
            kwargs["tmp_path"] = Path(tempfile.mkdtemp())
        try:
            if getattr(fn, "pytestmark", None):
                marks = fn.pytestmark if isinstance(fn.pytestmark, list) else [fn.pytestmark]
                if any(getattr(m, "name", "") == "skipif" and m.args and m.args[0] for m in marks):
                    print(f"SKIP {name} (vse_s3 not importable)")
                    skips += 1
                    continue
            fn(**kwargs)
            runs += 1
            print(f"ok   {name}")
        except _Skip as e:
            skips += 1
            print(f"SKIP {name} ({e})")
        except Exception:
            fails += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{runs} passed, {skips} skipped, {fails} failed")
    sys.exit(1 if fails else 0)

@needs_s3
def test_p2_fit_record_from_before_hold_flags_is_stale(tmp_path):
    """Daylight fix (reply 55 list): p2_p_polish / p2_k0_hold were added between P2 rounds with
    behaviour-changing defaults (own polish group at 0.25; the K0 hold group at 0.05), so a p2_fit record
    from before them (the rounds-1/2 assembly) must count as STALE under today's defaults instead of
    resuming on old outputs (round 3 needed a manual FROM=p2_fit). A record written by today's code with
    the legacy values spelled out stays not-stale (the LEGACY_FLAGS fill compares values, both sides)."""
    import vse_s2
    a = _args(["--p2_tag", "p2a"])
    run = vse_s2.Run(str(tmp_path))
    try:
        vse_s3.apply_p2_tag(a)
        for f in vse_s3.DONE["p2_fit"]:
            os.makedirs(os.path.dirname(run(f)), exist_ok=True)
            open(run(f), "w").write("{}")
        rec = vse_s3.step_args(a, "p2_fit")
        assert rec["p2_p_polish"] == 0.25 and rec["p2_k0_hold"] == 0.05   # today's defaults, recorded
        old = {k: v for k, v in rec.items() if k not in ("p2_p_polish", "p2_k0_hold")}
        os.makedirs(run("args"), exist_ok=True)
        with open(run("args", "p2_fit_p2a.json"), "w") as f:
            json.dump(old, f)
        c, diff = vse_s3.stale_step(run, a, steps=vse_s3.P2_STEPS)
        assert c == "p2_fit" and set(diff) == {"p2_p_polish", "p2_k0_hold"}, (c, diff)
        assert diff["p2_k0_hold"] == [0.0, 0.05] and diff["p2_p_polish"] == [0.0, 0.25]
        vse_s3.write_step_args(run, a, "p2_fit")                          # today's record: not stale
        assert vse_s3.stale_step(run, a, steps=vse_s3.P2_STEPS) == (None, {})
        legacy = _args(["--p2_tag", "p2a", "--p2_p_polish", "0.0", "--p2_k0_hold", "0.0"])
        assert vse_s3.stale_step(run, legacy, steps=vse_s3.P2_STEPS)[0] == "p2_fit"
    finally:
        vse_s3.apply_p2_tag(_args())                                      # restore the default r1 binding
