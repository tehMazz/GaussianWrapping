"""CPU tests of the VSE v2 VACE hooks (gaussian_wrapping/beags/vace_hooks.py, docs/vse/vse_v2_plan.md V1 / V1dn / V2 /
V5): pin cells, group masks, x0-pin on the REAL Wan UniPC schedule (and the Euler fallback), the layout-start slice,
the latent normalisation and the pipeline noise.

qwenedit env (diffusers 0.39.0; pytest is not installed there, so the file runs as a plain script: every test_*
function in order, skips reported, exit code 1 on a failure):
    cd <repo> && module load profile/deeplrn cuda/12.2 gcc/12.2.0
    OMP_NUM_THREADS=2 timeout 550 /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python \\
        gaussian_wrapping/tests/test_vace_hooks.py
GW env (the diffusers tests skip):
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw timeout 550 \\
        /leonardo_scratch/fast/IscrC_EditGS/envs/gaussian_wrapping/bin/python -m pytest -q -p no:cacheprovider -rs \\
        gaussian_wrapping/tests/test_vace_hooks.py
"""
import json
import os
import sys
import traceback
from pathlib import Path
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from beags import vace_hooks as vh  # noqa: E402
from beags import vse_masks as vm  # noqa: E402

try:
    import pytest
except Exception:  # qwenedit env: no pytest (pygments missing); the __main__ runner below takes over
    pytest = None

WAN_SCHED = "/leonardo_work/IscrC_EditGS/weights/Wan2.1-VACE-1.3B-diffusers/scheduler/scheduler_config.json"
FLOW_SHIFT = 3.0                       # vace_edit.load_pipe: UniPC.from_config(..., flow_shift=a.flow_shift), default 3


class _Skip(Exception):
    pass


def _skip(msg):
    if pytest is not None:
        pytest.skip(msg)
    raise _Skip(msg)


def _diffusers():
    try:
        import diffusers  # noqa: F401
        from diffusers.pipelines.wan.pipeline_wan_vace import WanVACEPipeline
        return WanVACEPipeline
    except Exception as e:  # GW env
        _skip(f"diffusers not importable: {e}")


def _unipc():
    _diffusers()
    if not os.path.exists(WAN_SCHED):
        _skip(f"missing {WAN_SCHED}")
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    return UniPCMultistepScheduler.from_config(json.load(open(WAN_SCHED)), flow_shift=FLOW_SHIFT)


def _euler():
    _diffusers()
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=FLOW_SHIFT)


# ====================================================================== toy sampler loop
SHAPE = (1, 16, 4, 4, 6)               # one reference slot + L = 3 latents (9 frames), 32 x 48 px


def _toy(seed=0, n_ref=1):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn((1, 16, SHAPE[2] - n_ref) + SHAPE[3:], generator=g)
    x = torch.randn(SHAPE, generator=g)
    outs = [torch.randn(SHAPE, generator=g) for _ in range(30)]          # random "model" velocities
    cells = torch.rand((1, 1) + SHAPE[2:], generator=g) > 0.5
    cells[:, :, :n_ref] = False
    return z, x, outs, cells


def _run(sched, x, outs, steps=30):
    """The pipeline's loop: set_timesteps, then scheduler.step(model_output, t, latents) per timestep."""
    sched.set_timesteps(steps)
    traj = []
    for i, t in enumerate(sched.timesteps):
        x = sched.step(outs[i], t, x, return_dict=False)[0]
        traj.append(x.clone())
    return traj


def _path_dev(sched, traj, x_init, z_full, cells, upto=None):
    """Max |x_i - ((1 - s) z + s eps)| over pinned cells, x_i at sigma index i + 1, eps implied by the start."""
    s = [float(v) for v in sched.sigmas]
    eps = (x_init - (1 - s[0]) * z_full) / s[0]
    c = cells.expand_as(x_init)
    dev = 0.0
    for i, x in enumerate(traj[:upto]):
        p = (1 - s[i + 1]) * z_full + s[i + 1] * eps
        dev = max(dev, float((x - p)[c].abs().max()))
    return dev


def _full(z, T):
    return vh._pad_front(z, T)


# ====================================================================== latent bookkeeping
def test_latent_shape_and_frames():
    assert vh.latent_frames(81) == 21 and vh.latent_frames(9) == 3
    assert vh.latent_shape(81, 512, 768, n_ref=1) == (1, 16, 22, 64, 96)          # plan V5's noise shape
    assert vh.latent_shape(81, 512, 768, n_ref=0) == (1, 16, 21, 64, 96)
    assert [vh.frame_latent(f) for f in (0, 1, 4, 5, 8, 9, 80)] == [0, 1, 1, 2, 2, 3, 20]
    try:
        vh.latent_frames(80)
        raise AssertionError("80 frames accepted")
    except ValueError:
        pass


def _toy_masks(T=9, H=32, W=32):
    return torch.zeros((T, H, W), dtype=torch.uint8)                      # 0 = keep everywhere


def test_pin_cells_hand_count():
    """Hand count on a 9-frame 32 x 32 toy (3 latents x 4 x 4 cells), one reference slot."""
    m = _toy_masks()
    m[2, 5, 13] = 255                   # frame 2 (latent 1), cell (0, 1)
    m[8, 31, 31] = 255                  # frame 8 (latent 2, last frame of its group), cell (3, 3)
    c0 = vh.pin_cells(m, n_ref=1, erode=0)
    assert c0.shape == (1, 1, 4, 4, 4) and c0.dtype == torch.bool
    cnt = c0[0, 0].sum((1, 2)).tolist()
    assert cnt == [0, 16, 15, 15], cnt                                       # ref slot never pinned
    assert not bool(c0[0, 0, 2, 0, 1]) and not bool(c0[0, 0, 3, 3, 3])
    c1 = vh.pin_cells(m, n_ref=1, erode=1)
    cnt = c1[0, 0].sum((1, 2)).tolist()
    # latent 1: cell (0,1) + its 8-neighbours inside the grid (0,0) (0,2) (1,0) (1,1) (1,2) -> 16 - 6 = 10;
    # latent 2: (3,3) + (2,2) (2,3) (3,2) -> 16 - 4 = 12; latent 0 untouched (border is not an edge)
    assert cnt == [0, 16, 10, 12], cnt
    assert vh.cell_shares(c1, 1) == [1.0, 10 / 16, 12 / 16]


def test_pin_cells_latent0_and_group_boundaries():
    """Latent 0 = frame 0 alone; latent k = frames 4k-3..4k (no nearest-exact leak into the next group)."""
    for frame, lat in ((0, 0), (1, 1), (4, 1), (5, 2), (8, 2)):
        m = _toy_masks()
        m[frame, 0, 0] = 255
        c = vh.pin_cells(m, n_ref=0, erode=0)[0, 0]
        free = [k for k in range(3) if not bool(c[k, 0, 0])]
        assert free == [lat], (frame, free)
        assert int((~c).sum()) == 1
    # bool masks (True = generate) and lists of PIL images give the same cells
    m = _toy_masks()
    m[3, 9, 17] = 255
    a = vh.pin_cells(m, 1)
    b = vh.pin_cells(m >= 128, 1)
    c = vh.pin_cells([Image.fromarray(x.numpy()) for x in m], 1)
    assert torch.equal(a, b) and torch.equal(a, c)


def test_pin_cells_group_mode_uses_cls():
    cls = torch.zeros((9, 32, 32), dtype=torch.int8)                        # all K
    cls[6, 20, 3] = vm.B_CLS                                                # latent 2, cell (2, 0)
    masks = torch.full((9, 32, 32), 255, dtype=torch.uint8)                 # the chain mask is ignored in group mode
    c = vh.pin_cells(masks, n_ref=0, erode=0, mode="group", cls=cls)[0, 0]
    assert int((~c).sum()) == 1 and not bool(c[2, 2, 0])
    try:
        vh.pin_cells(masks, 0, mode="group")
        raise AssertionError("group mode without cls accepted")
    except ValueError:
        pass


def test_cells_to_pixels():
    m = _toy_masks()
    m[6, 9, 9] = 255
    c = vh.pin_cells(m, n_ref=1, erode=0)
    px = vh.cells_to_pixels(c, 1, 9)
    assert px.shape == (9, 32, 32)
    for f in range(5, 9):                                                   # latent 2 = frames 5-8, cell (1, 1)
        assert not bool(px[f, 8:16, 8:16].any()) and bool(px[f, :8].all())
    assert bool(px[:5].all())


def test_pin_channel_conflict_latent0_reads_frame1():
    """Stock mask channel: latent 0 (frame 0, all keep, pinned) reads frame 1's mask; the group channel reads its own
    group. A generate cell in frame 1 is a conflict on latent 0 with chain masks only."""
    m = _toy_masks()
    m[1, 9:12, 17:20] = 255                                                  # frame 1 (latent 1), cell (1, 2)
    assert vm.latent_sample_frames(9)[0] == 1
    ch = vh.mask_channel_cells(m, "chain")
    assert ch.shape == (3, 4, 4) and bool(ch[0, 1, 2]) and int(ch[0].sum()) == 1
    assert not bool(vh.mask_channel_cells(m, "group")[0].any())
    cells = vh.pin_cells(m, n_ref=1, erode=0)
    c = vh.pin_channel_conflict(cells, 1, m, "chain")
    assert c["cells"] == 1 and c["latents"] == [0] and c["per_latent"][0] == 1 / 16
    assert vh.pin_channel_conflict(cells, 1, m, "group")["cells"] == 0


# ====================================================================== V2 group masks
def _toy_cls(T=81, H=32, W=32):
    return torch.zeros((T, H, W), dtype=torch.int8)


def test_generate_masks_group_equals_chain_without_later_g():
    """G only in group 10 (frames 37-40; latents 9-10 sample their own frames 36 / 40): no chain, masks equal."""
    cls = _toy_cls()
    cls[37:41, 10:14, 10:14] = vm.G_CLS
    cls[38, 20:22, 3:5] = vm.B_CLS
    a = vm.generate_masks(cls, g_dilate=2)
    b = vh.generate_masks_group(cls, g_dilate=2)
    assert torch.equal(a, b)


def test_generate_masks_group_is_own_group_or():
    """G only in group 3 (frames 9-12): the chain spreads it back to frames 1-8 (latents 1-2 sample frames 5 / 9);
    group mode keeps it in frames 9-12, each frame = the OR over its own group."""
    cls = _toy_cls()
    cls[10, 4:8, 4:8] = vm.G_CLS
    cls[12, 20:24, 20:24] = vm.G_CLS
    chain = vm.generate_masks(cls, g_dilate=2)
    grp = vh.generate_masks_group(cls, g_dilate=2)
    gen = (cls != vm.K_CLS) | vm.dilate(cls == vm.G_CLS, 2)
    own = gen[9:13].any(0)
    for f in range(81):
        exp = own if 9 <= f <= 12 else torch.zeros_like(own)
        assert torch.equal(grp[f], exp), f
    assert bool((chain | ~grp).all())                                        # chain is a superset
    assert torch.equal(chain[9:13], grp[9:13])
    assert bool(chain[1:9].any()) and not bool(grp[1:9].any())
    assert not bool(grp[0].any()) and not bool(chain[0].any())


# ====================================================================== V2 patched prepare_masks
def _fake_mask_pipe():
    return SimpleNamespace(vae_scale_factor_temporal=4, vae_scale_factor_spatial=8, transformer_2=None,
                           transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))))


def _px(out, H, W):
    n_lat = out.shape[1]
    return out.view(8, 8, n_lat, H // 8, W // 8).permute(2, 3, 0, 4, 1).reshape(n_lat, H, W)


def test_patch_group_masks_constant_mask_equals_original():
    WanVACEPipeline = _diffusers()
    g = torch.Generator().manual_seed(1)
    H, W, T = 32, 48, 9
    frame = (torch.rand((H, W), generator=g) > 0.5).float()
    x = frame[None, None, None].expand(1, 3, T, H, W).contiguous()
    fake = _fake_mask_pipe()
    ref = torch.zeros(3, H, W)
    for refs in ([[]], [[ref]]):
        orig = WanVACEPipeline.prepare_masks(fake, x, reference_images=refs)
        undo = vh.patch_group_masks(fake)
        try:
            new = fake.prepare_masks(x, refs, None)
        finally:
            undo()
        assert "prepare_masks" not in fake.__dict__
        assert new.shape == orig.shape and torch.equal(new, orig), refs


def test_patch_group_masks_is_group_max():
    WanVACEPipeline = _diffusers()
    g = torch.Generator().manual_seed(2)
    H, W, T = 32, 48, 9
    m = (torch.rand((T, H, W), generator=g) > 0.8).float()
    x = m[None, None].expand(1, 3, T, H, W).contiguous()
    fake = _fake_mask_pipe()
    undo = vh.patch_group_masks(fake)
    try:
        new = fake.prepare_masks(x, [[torch.zeros(3, H, W)]], None)[0]     # one reference slot
    finally:
        undo()
    assert not bool(new[:, 0].any())                                         # reference slot: zeros, as diffusers
    px = _px(new[:, 1:], H, W)
    exp = torch.stack([m[0], m[1:5].amax(0), m[5:9].amax(0)])
    assert torch.equal(px, exp)
    orig = _px(WanVACEPipeline.prepare_masks(fake, x, reference_images=[[]])[0], H, W)
    assert not torch.equal(orig, exp)                                        # nearest-exact differs on this toy


# ====================================================================== V1 x0-pin on the real schedule
def test_x0_pin_follows_path_and_ends_at_z():
    z, x, outs, cells = _toy()
    sched = _unipc()
    undo = vh.install_x0_pin(sched, z, cells)
    try:
        traj = _run(sched, x, outs)
    finally:
        undo()
    zf = _full(z, SHAPE[2])
    c = cells.expand_as(x)
    assert float((traj[-1] - zf)[c].abs().max()) < 1e-4
    dev = _path_dev(sched, traj, x, zf, cells)
    assert dev < 1e-4, dev
    assert len(undo.log) == 30 and all(r["pinned"] for r in undo.log)
    assert "convert_model_output" not in sched.__dict__


def test_x0_pin_off_and_zero_cells_bit_identical():
    """No hook == hook with zero cells (base0's wiring check) == hook installed then undone, bit for bit."""
    z, x, outs, cells = _toy(3)
    ref = _run(_unipc(), x, outs)
    s = _unipc()
    undo = vh.install_x0_pin(s, z, torch.zeros_like(cells))
    try:
        zero = _run(s, x, outs)
    finally:
        undo()
    s2 = _unipc()
    vh.install_x0_pin(s2, z, cells)()                                         # install + undo at once
    again = _run(s2, x, outs)
    for a, b, c in zip(ref, zero, again):
        assert torch.equal(a, b) and torch.equal(a, c)


def test_x0_pin_leaves_reference_slots_and_free_cells_untouched():
    z, x, outs, cells = _toy(4)
    ref = _run(_unipc(), x, outs)
    s = _unipc()
    undo = vh.install_x0_pin(s, z, cells)
    try:
        pin = _run(s, x, outs)
    finally:
        undo()
    free = (~cells).expand_as(x)
    for a, b in zip(ref, pin):
        assert torch.equal(a[free], b[free])
        assert torch.equal(a[:, :, 0], b[:, :, 0])                           # the reference slot
    assert not torch.equal(ref[-1][~free], pin[-1][~free])


def test_x0_pin_release_datenerf():
    """V1dn: release at sigma 0.775 -> pinned while sigma > 0.775 (steps 0-13; step 14 has sigma 0.77452), on the path
    up to sigma index 14, then the cells evolve with the model and end away from z; the release step restarts the
    multistep warm-up once (log "restart")."""
    z, x, outs, cells = _toy(5)
    sched = _unipc()
    undo = vh.install_x0_pin(sched, z, cells, release_sigma=0.775)
    try:
        traj = _run(sched, x, outs)
    finally:
        undo()
    pinned = [r["step"] for r in undo.log if r["pinned"]]
    assert pinned == list(range(14)), pinned
    assert abs(undo.log[14]["sigma"] - 0.77452) < 1e-4
    assert [r["step"] for r in undo.log if r.get("restart")] == [14]         # one multistep restart, at the release
    zf = _full(z, SHAPE[2])
    assert _path_dev(sched, traj, x, zf, cells, upto=14) < 1e-4
    c = cells.expand_as(x)
    assert float((traj[-1] - zf)[c].abs().mean()) > 0.1                       # released cells follow the model


def test_x0_pin_release_restarts_the_multistep_predictor():
    """At the first released step the history still holds z on the pinned cells: the predictor of that step must be
    first order (this_order 1; order 2 would read the z -> model-x0 jump as a slope), the next one order 2 again, and
    the corrector of the release step (built with the previous order) is unchanged."""
    z, x, outs, cells = _toy(5)
    orders = {}
    for name, rel in (("V1", 0.0), ("V1dn", 0.775)):
        sched = _unipc()
        undo = vh.install_x0_pin(sched, z, cells, release_sigma=rel)
        try:
            sched.set_timesteps(30)
            xx, seen = x, []
            for i, t in enumerate(sched.timesteps):
                xx = sched.step(outs[i], t, xx, return_dict=False)[0]
                seen.append(int(sched.this_order))
        finally:
            undo()
        orders[name] = seen
    assert orders["V1"][1:29] == [2] * 28, orders["V1"]
    assert orders["V1dn"][:14] == orders["V1"][:14]
    assert orders["V1dn"][14] == 1 and orders["V1dn"][15] == 2, orders["V1dn"]
    # the restart changes the step-14 predictor only: release without it = the stock order-2 extrapolation
    s_ref = _unipc()
    undo = vh.install_x0_pin(s_ref, z, cells, release_sigma=0.775)
    inner = s_ref.__dict__["convert_model_output"]

    def no_restart(mo, *args, sample=None, **kw):
        keep = s_ref.lower_order_nums
        out = inner(mo, *args, sample=sample, **kw)
        s_ref.lower_order_nums = keep
        return out
    s_ref.convert_model_output = no_restart
    try:
        stock = _run(s_ref, x, outs)
    finally:
        s_ref.__dict__.pop("convert_model_output", None)
        undo()
    s_new = _unipc()
    undo = vh.install_x0_pin(s_new, z, cells, release_sigma=0.775)
    try:
        new = _run(s_new, x, outs)
    finally:
        undo()
    for i in range(14):
        assert torch.equal(stock[i], new[i]), i
    assert not torch.equal(stock[14], new[14])


def test_x0_pin_dtypes():
    """bf16 model outputs (the transformer's) and a half-precision z: x0 is fp32, the pin still ends at z."""
    z, x, outs, cells = _toy(6)
    z = z.half()
    sched = _unipc()
    undo = vh.install_x0_pin(sched, z, cells)
    try:
        traj = _run(sched, x, [o.bfloat16() for o in outs])
    finally:
        undo()
    assert traj[-1].dtype == torch.float32
    c = cells.expand_as(x)
    assert float((traj[-1] - _full(z.float(), SHAPE[2]))[c].abs().max()) < 1e-4


def test_x0_pin_euler_fallback():
    z, x, outs, cells = _toy(7)
    sched = _euler()
    undo = vh.install_x0_pin(sched, z, cells)
    try:
        traj = _run(sched, x, [o.float() for o in outs])
    finally:
        undo()
    zf = _full(z, SHAPE[2])
    c = cells.expand_as(x)
    assert float((traj[-1] - zf)[c].abs().max()) < 1e-4
    assert _path_dev(sched, traj, x, zf, cells) < 1e-4
    assert "step" not in sched.__dict__


# ====================================================================== V5 layout start
def test_sdedit_slice_and_pin_from_the_composite():
    sched = _unipc()
    s0, undo = vh.install_sdedit(sched, 0.923, steps=30)
    try:
        assert abs(s0 - 0.92317) < 1e-4, s0                                  # step 6 of 30 (plan section 1)
        sched.set_timesteps(30)
        assert len(sched.timesteps) == 24 and len(sched.sigmas) == 25
        assert float(sched.sigmas[0]) == s0 and float(sched.sigmas[-1]) == 0.0
        assert undo.log[-1] == {"start_index": 6, "s0": s0, "steps_run": 24}
        z, _, outs, cells = _toy(8)
        noise = torch.randn(SHAPE, generator=torch.Generator().manual_seed(9))
        x = vh.sdedit_latents(z, noise, s0)
        pin = vh.install_x0_pin(sched, z, cells)
        try:
            traj = []
            xx = x
            for i, t in enumerate(sched.timesteps):
                xx = sched.step(outs[i], t, xx, return_dict=False)[0]
                traj.append(xx.clone())
        finally:
            pin()
        zf = _full(z, SHAPE[2])
        assert _path_dev(sched, traj, x, zf, cells) < 1e-4
        assert float((traj[-1] - zf)[cells.expand_as(x)].abs().max()) < 1e-4
        try:
            sched.set_timesteps(20)
            raise AssertionError("a different step count was accepted")
        except ValueError:
            pass
    finally:
        undo()
    sched.set_timesteps(30)
    assert len(sched.timesteps) == 30 and "set_timesteps" not in sched.__dict__
    s_rel = vh._start_index(sched.sigmas, 0.775)
    assert s_rel == 14


def test_sdedit_start_is_the_nearest_sigma():
    """The plan's shorthand 0.92 is step 6 (0.92317), as 0.923 is; a '<=' rule would give step 7 (0.908)."""
    sched = _unipc()
    sched.set_timesteps(30)
    sg = [float(v) for v in sched.sigmas]
    assert abs(sg[6] - 0.92317) < 1e-4 and abs(sg[7] - 0.908) < 1e-3
    assert vh._start_index(sched.sigmas, 0.92) == 6 and vh._start_index(sched.sigmas, 0.923) == 6
    for s0 in (0.97, 0.838, 0.775, 0.635, 0.5):
        k = vh._start_index(sched.sigmas, s0)
        assert k == min(range(30), key=lambda j: abs(sg[j] - s0)), (s0, k)
    assert vh._start_index(sched.sigmas, 0.0) == 29                          # the end sigma is never a start
    s0, undo = vh.install_sdedit(_unipc(), 0.92, steps=30)
    undo()
    assert abs(s0 - 0.92317) < 1e-4


# ====================================================================== latent normalisation / noise
class _FakeVAE(torch.nn.Module):
    """Wan-VAE stand-in: frame 0 alone + groups of 4 (causal), 8 x 8 average pool, a fixed 3 -> 16 linear map."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(11)
        self.w = torch.nn.Parameter(torch.randn(16, 3, generator=g), requires_grad=False)
        self.config = SimpleNamespace(z_dim=16, latents_mean=(torch.randn(16, generator=g) * 0.3).tolist(),
                                      latents_std=(torch.rand(16, generator=g) * 2 + 0.5).tolist())
        self.decoded = None

    @property
    def dtype(self):
        return torch.float32

    def encode(self, x):
        Fr = x.shape[2]
        grp = [x[:, :, :1].mean(2)] + [x[:, :, 1 + 4 * i:5 + 4 * i].mean(2) for i in range((Fr - 1) // 4)]
        y = torch.stack([F.avg_pool2d(t, 8) for t in grp], 2)                # (1, 3, L, h, w)
        z = torch.einsum("oc,bcthw->bothw", self.w, y)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z))

    def decode(self, z, return_dict=False):
        self.decoded = z.clone()
        L = z.shape[2]
        v = z[:, :3].repeat_interleave(8, 3).repeat_interleave(8, 4).tanh()
        v = torch.cat([v[:, :, :1]] + [v[:, :, k:k + 1].expand(-1, -1, 4, -1, -1) for k in range(1, L)], 2)
        return (v,)


def _fake_vae_pipe():
    _diffusers()
    from diffusers.video_processor import VideoProcessor
    return SimpleNamespace(vae=_FakeVAE(), video_processor=VideoProcessor(vae_scale_factor=8),
                           _execution_device=torch.device("cpu"), vae_scale_factor_temporal=4,
                           vae_scale_factor_spatial=8)


def _frames(n, H=32, W=48, seed=12):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 256, (H, W, 3), dtype=np.uint8)) for _ in range(n)]


def test_encode_norm_matches_prepare_video_latents():
    WanVACEPipeline = _diffusers()
    pipe = _fake_vae_pipe()
    frames = _frames(9)
    z = vh.encode_norm(pipe, frames, 32, 48)
    assert z.shape == (1, 16, 3, 4, 6)
    video = pipe.video_processor.preprocess_video(frames, 32, 48)
    zero = torch.zeros_like(video)                                           # mask 0: inactive = the video itself
    lat = WanVACEPipeline.prepare_video_latents(pipe, video, zero, reference_images=[[]], generator=None,
                                                device="cpu")
    assert torch.equal(lat[:, :16], z)
    # dividing by vae.config.latents_std is right; multiplying by it (the gavis (iv) slip) is not
    raw = pipe.vae.encode(video).latent_dist.mode()
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, 16, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std).view(1, 16, 1, 1, 1)
    assert torch.allclose(z, (raw - mean) / std, atol=1e-6)
    assert not torch.allclose(z, (raw - mean) * std, atol=1e-3)
    # the reference slot: one frame, exactly the pipeline's prepended reference latent
    key = frames[0]
    ref_t = pipe.video_processor.preprocess(key, None, None)[0]
    lat_r = WanVACEPipeline.prepare_video_latents(pipe, video, zero, reference_images=[[ref_t]], generator=None,
                                                  device="cpu")
    assert lat_r.shape[2] == 4 and torch.equal(lat_r[:, :16, :1], vh.encode_norm(pipe, [key], 32, 48))
    assert torch.equal(lat_r[:, :16, 1:], z)


def test_decode_norm_inverts_the_normalisation():
    pipe = _fake_vae_pipe()
    z = vh.encode_norm(pipe, _frames(9), 32, 48)
    out = vh.decode_norm(pipe, z)
    assert len(out) == 9 and out[0].size == (48, 32)
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, 16, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std).view(1, 16, 1, 1, 1)
    assert torch.allclose(pipe.vae.decoded, z * std + mean, atol=1e-6)


def test_pipeline_noise_matches_prepare_latents():
    WanVACEPipeline = _diffusers()
    fake = SimpleNamespace(vae_scale_factor_temporal=4, vae_scale_factor_spatial=8)
    for n_ref in (0, 1):
        exp = WanVACEPipeline.prepare_latents(fake, 1, 16, 32, 48, 9 + 4 * n_ref, torch.float32, "cpu",
                                              torch.Generator().manual_seed(3), None)
        got = vh.pipeline_noise(vh.latent_shape(9, 32, 48, n_ref), 3, "cpu")
        assert got.shape == exp.shape and torch.equal(got, exp)
    # a given latents tensor is used as is (prepare_latents returns it), so the V5 start reaches the sampler
    lat = torch.ones(1, 16, 4, 4, 6)
    assert torch.equal(WanVACEPipeline.prepare_latents(fake, 1, 16, 32, 48, 13, torch.float32, "cpu", None, lat), lat)


# ====================================================================== vace_probe.run_arm on a fake pipe
class _FakePipe:
    """WanVACEPipeline stand-in for the probe plumbing: the real UniPC (Wan config) and prepare_masks, the fake VAE,
    a random bf16 "transformer"; records the final latents, the mask channel and the steps run of every call."""

    def __init__(self):
        self._W = _diffusers()
        from diffusers.video_processor import VideoProcessor
        self.vae, self.video_processor = _FakeVAE(), VideoProcessor(vae_scale_factor=8)
        self._execution_device = torch.device("cpu")
        self.vae_scale_factor_temporal, self.vae_scale_factor_spatial = 4, 8
        self.transformer, self.transformer_2 = SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))), None
        self.scheduler = _unipc()
        self.calls = []

    def prepare_masks(self, mask, reference_images=None, generator=None):
        return self._W.prepare_masks(self, mask, reference_images, generator)

    def __call__(self, video, mask, reference_images, height, width, num_frames, num_inference_steps, generator,
                 latents=None, **kw):
        from diffusers.utils.torch_utils import randn_tensor
        n_ref = 0 if reference_images is None else len(reference_images)
        m = torch.clamp((self.video_processor.preprocess_video(mask, height, width) + 1) / 2, 0, 1)
        mlat = self.prepare_masks(m, [[torch.zeros(3, height, width)] * n_ref], generator)
        self.scheduler.set_timesteps(num_inference_steps, device="cpu")
        shape = vh.latent_shape(num_frames, height, width, n_ref)
        x = latents if latents is not None else randn_tensor(shape, generator=generator, device=torch.device("cpu"),
                                                             dtype=torch.float32)
        g = torch.Generator().manual_seed(77)
        for t in self.scheduler.timesteps:
            x = self.scheduler.step(torch.randn(shape, generator=g).bfloat16(), t, x, return_dict=False)[0]
        self.calls.append({"latents": x.clone(), "mask": mlat, "steps": len(self.scheduler.timesteps)})
        return SimpleNamespace(frames=[vh.decode_norm(self, x[:, :, n_ref:])])


def _toy_request(root, T=9, H=64, W=96):
    """A 9-frame pixels request on disk (rgb, mask, D0, cls siblings, keyframe) as vse_s3.render_arc writes one."""
    rng = np.random.default_rng(5)
    arc = os.path.join(root, "arc")
    for sub in ("rgb_anchor", "mask", "D0", "cls"):
        os.makedirs(os.path.join(arc, sub), exist_ok=True)
    for k in range(T):
        Image.fromarray(rng.integers(0, 256, (H, W, 3), dtype=np.uint8)).save(f"{arc}/rgb_anchor/{k:05d}.png")
        cls = np.zeros((H, W), np.uint8)
        if k > 0:
            cls[8:16, 16:32] = vm.G_CLS
            cls[6:18, 14:34][cls[6:18, 14:34] == 0] = vm.B_CLS
        Image.fromarray(cls).save(f"{arc}/cls/{k:05d}.png")
        np.save(f"{arc}/D0/{k:05d}.npy", (rng.random((H, W)) * 3 + 1).astype(np.float16))
    cls_seq = torch.stack([torch.from_numpy(np.asarray(Image.open(f"{arc}/cls/{k:05d}.png")).astype(np.int8))
                           for k in range(T)])
    M = vm.generate_masks(cls_seq, g_dilate=2)
    for k in range(T):
        Image.fromarray(M[k].numpy().astype(np.uint8) * 255).save(f"{arc}/mask/{k:05d}.png")
    req = vm.vace_request(T, T, W, H, f"{arc}/rgb_anchor", f"{arc}/mask", f"{arc}/D0", f"{arc}/rgb_anchor/00000.png",
                          "depth", os.path.join(root, "vace"), [0, 1, 5])
    path = os.path.join(arc, "vace_request.json")
    vm.write_request(path, "vace", req)
    return path


def _probe_ns(**kw):
    import vace_probe as vp
    a = Namespace(model="fake", prompt="snow", hole=None, no_reference=False, steps=30, cfg=5.0, cond_scale=1.0,
                  flow_shift=3.0, seed=0, offload=False, scheduler="unipc", kind="vace", repro_dir="", request="",
                  **vp.HOOK_DEFAULTS)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_run_arm_plumbing_on_a_fake_pipe():
    _diffusers()
    import shutil
    import tempfile
    import vace_probe as vp
    root = tempfile.mkdtemp(prefix="vace_probe_test_")
    try:
        req = _toy_request(root)
        pipe = _FakePipe()
        st0 = vp.run_arm(pipe, _probe_ns(), req, "plain", os.path.join(root, "plain"))
        st_b = vp.run_arm(pipe, _probe_ns(pin="x0", pin_cells="none", repro_dir=os.path.join(root, "plain")), req,
                          "base0", os.path.join(root, "base0"))
        assert st_b["repro_identical_frames"] == 9 and st_b["pinned_cells"] == 0
        assert torch.equal(pipe.calls[0]["latents"], pipe.calls[1]["latents"])
        for k in ("kept_psnr_Kclass_raw", "ring_psnr_db", "k_drift", "kept_psnr_reqmask_pooled", "ring_gain_a"):
            assert st0[k] is not None, k
        # V1: pinned cells end at the encoded input
        cache = {}
        st1 = vp.run_arm(pipe, _probe_ns(pin="x0"), req, "V1", os.path.join(root, "V1"), cache=cache)
        assert st1["encode_seconds"] > 0 and st1["encode_seconds_uncached"] == st1["encode_seconds"]
        assert st0["encode_seconds_uncached"] == 0.0 and st_b["encode_seconds_uncached"] == 0.0
        assert 0 in st1["pin_channel_conflict"]["latents"]                  # latent 0's channel reads frame 1
        cells = torch.from_numpy(np.load(os.path.join(root, "V1", "pin_cells.npy")))[None, None]
        assert st1["pinned_cells"] == int(cells.sum()) > 0 and not bool(cells[0, 0, 0].any())
        rgb = [vp.ve.load_rgb(os.path.join(root, "arc", "rgb_anchor", f"{k:05d}.png"), (96, 64)) for k in range(9)]
        zf = _full(vh.encode_norm(pipe, rgb, 64, 96), 4)
        lat = pipe.calls[-1]["latents"]
        assert float((lat - zf)[cells.expand_as(lat)].abs().max()) < 1e-4
        assert st1["k_drift_own"] is not None and st1["hook_log"]["pin"][-1][2] is True
        # V1dn: released at sigma 0.775, the cells leave z
        st_dn = vp.run_arm(pipe, _probe_ns(pin="x0", pin_release_sigma=0.775), req, "V1dn", os.path.join(root, "V1dn"),
                           cache=cache)
        assert st_dn["encode_seconds"] == 0.0                               # cache hit ...
        assert st_dn["encode_seconds_uncached"] == st1["encode_seconds_uncached"]   # ... but the cost is still counted
        assert [r[0] for r in st_dn["hook_log"]["pin"] if r[3:] == ["restart"]] == [14]
        lat = pipe.calls[-1]["latents"]
        assert float((lat - zf)[cells.expand_as(lat)].abs().mean()) > 0.05
        # V2: own-group masks saved, prepare_masks patched for the call only, pin cells from cls
        st2 = vp.run_arm(pipe, _probe_ns(pin="x0", mask_mode="group", g_dilate=2), req, "V2", os.path.join(root, "V2"))
        assert st2["hooks"]["pin_cells"] == "group" and "prepare_masks" not in pipe.__dict__
        assert st2["pin_channel_conflict"]["cells"] == 0
        assert len(os.listdir(os.path.join(root, "V2", "mask_used"))) == 9
        used = torch.stack([torch.from_numpy(np.asarray(Image.open(os.path.join(root, "V2", "mask_used",
                                                                                 f"{k:05d}.png"))) >= 128)
                            for k in range(9)])
        px = _px(pipe.calls[-1]["mask"][0][:, 1:], 64, 96)
        assert torch.equal(px.bool(), torch.stack([used[0], used[1:5].any(0), used[5:9].any(0)]))
        # V5: 24 of 30 steps from the noised encoded input
        st5 = vp.run_arm(pipe, _probe_ns(pin="x0", init_sigma=0.923), req, "V5", os.path.join(root, "V5"))
        assert pipe.calls[-1]["steps"] == 24 and abs(st5["hooks"]["init_sigma_actual"] - 0.92317) < 1e-4
        assert "set_timesteps" not in pipe.scheduler.__dict__ and "convert_model_output" not in pipe.scheduler.__dict__
        # ceiling: no sampler call
        n_calls = len(pipe.calls)
        stc = vp.run_arm(pipe, _probe_ns(kind="ceiling"), req, "ceiling", os.path.join(root, "ceiling"))
        assert len(pipe.calls) == n_calls and stc["kept_psnr_Kclass_raw"] is not None
        for k in (0, 8):                                                     # input/ = what went through the VAE
            a_ = np.asarray(Image.open(os.path.join(root, "ceiling", "input", f"{k:05d}.png")))
            b_ = np.asarray(Image.open(os.path.join(root, "arc", "rgb_anchor", f"{k:05d}.png")))
            assert np.array_equal(a_, b_), k
        for arm in ("plain", "base0", "V1", "V1dn", "V2", "V5", "ceiling"):
            for f in ("stats.json", "grid.jpg", "edit.mp4", "frames/00008.png", "input/00008.png"):
                assert os.path.exists(os.path.join(root, arm, f)), (arm, f)
        # the probe loop: skip done arms, stop on the time limit
        cfg = {"A": {"seed": 1}, "B": {"pin": "x0"}, "C": {"kind": "ceiling"}}
        json.dump(cfg, open(os.path.join(root, "cfg.json"), "w"))
        pa = _probe_ns(arms="A:B:C", arm_cfg=os.path.join(root, "cfg.json"), out_root=os.path.join(root, "P"),
                       request=req, limit_s=1e9, arm_budget_s=190.0, force=False)
        prog = vp.cmd_probe(pa, loader=lambda _a: pipe)
        assert prog["ran"] == ["A", "B", "C"]
        assert json.load(open(os.path.join(root, "P", "A", "stats.json")))["seed"] == 1
        prog = vp.cmd_probe(pa, loader=lambda _a: (_ for _ in ()).throw(AssertionError("loaded with nothing to do")))
        assert prog["done"] == ["A", "B", "C"] and prog["ran"] == []
        pa.force, pa.limit_s = True, 0.0
        prog = vp.cmd_probe(pa, loader=lambda _a: pipe)
        assert prog["ran"] == [] and prog["not_started"] == ["A", "B", "C"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ====================================================================== vse_v2_probe bars / vse_xarc depth
def test_bars_v2_holds_the_v1_bars_and_time_counts_the_encode():
    import vse_v2_probe as v2
    base = {"kept_psnr_reqmask_pooled": 34.0, "ring_psnr_db": 23.0, "g_edit_strength": 0.9, "seconds": 172.0,
            "encode_seconds_uncached": 0.0, "kept_psnr_Kclass_raw": 29.0, "repro_psnr_db": 45.0}
    arm = {"kept_psnr_reqmask_pooled": 36.0, "ring_psnr_db": 25.0, "g_edit_strength": 0.92, "seconds": 175.0,
           "encode_seconds": 0.0, "encode_seconds_uncached": 20.0, "kept_psnr_Kclass_raw": 31.0}
    res = {"arms": {"base0": base, "ceiling": {"kept_psnr_reqmask_pooled": 36.5, "kept_psnr_Kclass_raw": 35.0},
                    "V1": dict(arm), "V2": dict(arm, encode_seconds_uncached=5.0)}}
    b = v2.bars(res)
    for a_ in ("V1", "V2"):
        for k in ("kept_ge_min(C-1,base0+1)", "ring_ge_base0+1", "g_edit_0.85-1.15x", "time_le_1.1x"):
            assert f"{a_}_{k}" in b, (a_, k, sorted(b))
    assert b["V1_time_le_1.1x"]["pass"] is False                            # 175 + 20 > 1.1 x 172 = 189.2
    assert b["V2_time_le_1.1x"]["pass"] is True                             # 175 + 5 <= 189.2
    assert "V2_Kclass_ge_V1+1_or_C-1.5" in b
    assert v2.arm_seconds(None) is None and v2.arm_seconds({"seconds": 3.0}) == 3.0


def test_xarc_read_target_depth_modes():
    import shutil
    import tempfile
    import vse_xarc as xa
    root = tempfile.mkdtemp(prefix="xarc_test_")
    try:
        H, W = 8, 12
        for sub in ("rgb", "w", "K", "dhat", "dmask"):
            os.makedirs(os.path.join(root, sub))
        Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(f"{root}/rgb/00000.png")
        np.save(f"{root}/w/00000.npy", np.ones((H, W), np.float32))
        Image.fromarray(np.zeros((H, W), np.uint8)).save(f"{root}/K/00000.png")
        np.save(f"{root}/dhat/00000.npy", np.full((H, W), 5.0, np.float32))
        dm = np.zeros((H, W), np.uint8)
        dm[:, :6] = 255
        Image.fromarray(dm).save(f"{root}/dmask/00000.png")
        D0 = torch.full((H, W), 2.0)
        D = xa.read_target(root, 0, D0)[3]
        assert torch.equal(D[:, :6], torch.full((H, 6), 5.0)) and torch.equal(D[:, 6:], torch.full((H, 6), 2.0))
        assert torch.equal(xa.read_target(root, 0, D0, "d0")[3], D0)
        try:
            xa.read_target(root, 0, D0, "zbuf")
            raise AssertionError("unknown depth mode accepted")
        except ValueError:
            pass
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ====================================================================== plain-script runner (qwenedit env)
def _main():
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: getattr(kv[1], "__code__", None)
                                      and kv[1].__code__.co_firstlineno or 0)
             if n.startswith("test_") and callable(f)]
    failed, skipped = [], []
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}", flush=True)
        except _Skip as e:
            skipped.append(n)
            print(f"SKIP {n}: {e}", flush=True)
        except Exception:
            failed.append(n)
            print(f"FAIL {n}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - len(failed) - len(skipped)} passed, {len(skipped)} skipped, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
