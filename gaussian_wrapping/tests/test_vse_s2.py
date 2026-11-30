"""CPU tests of VSE S2 (docs/vse/VSE_PLAN.md section 6): masks, latent groups, paste-back, differential depth, request
files, the VACE pixel inputs, and a vse_s2.py dry run (key_prep -> key -> arc_render -> arc_fit -> eval on a toy
scene with a fake renderer and fake VACE / MoGe outputs).

GW env (all tests but the diffusers one, which skips):
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider -rs gaussian_wrapping/tests/test_vse_s2.py
qwenedit env (runs the latent-mask tests against diffusers' own WanVACEPipeline.prepare_masks; the GW-only tests skip):
    OMP_NUM_THREADS=2 PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw timeout 550 \\
        /leonardo_scratch/fast/IscrC_EditGS/envs/qwenedit/bin/python -m pytest -q -p no:cacheprovider -rs \\
        gaussian_wrapping/tests/test_vse_s2.py
"""
import json
import math
import os
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from beags import vse_masks as vm  # noqa: E402
import vse_moge as vmo  # noqa: E402

try:
    from diffusers.pipelines.wan.pipeline_wan_vace import WanVACEPipeline
except Exception as e:  # GW / artifixer env: no diffusers
    WanVACEPipeline = None
    _DIFFUSERS_ERR = str(e)

try:
    from scene.gaussian_model import GaussianModel
except Exception:  # qwenedit env, or simple_knn without the cuda/gcc modules
    GaussianModel = None

needs_diffusers = pytest.mark.skipif(WanVACEPipeline is None, reason="diffusers' WanVACEPipeline is not importable")
needs_model = pytest.mark.skipif(GaussianModel is None, reason="GaussianModel is not importable (GW env only)")


# ====================================================================== latent groups
def test_latent_sample_frames_documented_values():
    """docs/vse/vace_mask_mechanics.md section 1 (CPU check of diffusers 0.39.0 prepare_masks, lines 614-625)."""
    assert vm.latent_sample_frames(81) == [1, 5, 9, 13, 17, 21, 25, 28, 32, 36, 40, 44, 48, 52, 55, 59, 63, 67, 71, 75, 79]
    assert vm.latent_sample_frames(33) == [1, 5, 9, 12, 16, 20, 23, 27, 31]
    assert vm.latent_sample_frames(17) == [1, 5, 8, 11, 15]
    g = vm.latent_groups(81)
    assert len(g) == 21 and g[0] == [0] and g[1] == [1, 2, 3, 4] and g[-1] == [77, 78, 79, 80]
    with pytest.raises(ValueError):
        vm.latent_groups(80)


def _diffusers_mask_channel(M, temporal=4, spatial=8, patch=2):
    """Run diffusers' own WanVACEPipeline.prepare_masks on a (T, H, W) mask -> (n_lat, H, W) per-pixel mask channel."""
    fake = SimpleNamespace(vae_scale_factor_temporal=temporal, vae_scale_factor_spatial=spatial,
                           transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, patch, patch))),
                           transformer_2=None)
    T, H, W = M.shape
    x = M.float()[None, None].repeat(1, 3, 1, 1, 1)                    # (B=1, C=3, T, H, W) as preprocess gives
    # reference_images as __call__ passes them after preprocess_conditions: one list per video, here empty (with
    # reference_images=None prepare_masks would count [None] as one reference and prepend a zero frame)
    out = WanVACEPipeline.prepare_masks(fake, x, reference_images=[[]])[0]   # (64, n_lat, H/8, W/8)
    n_lat = out.shape[1]
    h, w = H // spatial, W // spatial
    px = out.view(spatial, spatial, n_lat, h, w).permute(2, 3, 0, 4, 1).reshape(n_lat, H, W)
    return px


@needs_diffusers
def test_latent_sample_frames_match_diffusers():
    T, H, W = 81, 32, 48
    ramp = torch.arange(T, dtype=torch.float32)[:, None, None].expand(T, H, W) / 100.0
    ch = _diffusers_mask_channel(ramp)
    got = [int(round(float(ch[k, 0, 0]) * 100)) for k in range(ch.shape[0])]
    assert got == vm.latent_sample_frames(T)
    for T in (17, 33):
        ramp = torch.arange(T, dtype=torch.float32)[:, None, None].expand(T, H, W) / 100.0
        ch = _diffusers_mask_channel(ramp)
        assert [int(round(float(ch[k, 0, 0]) * 100)) for k in range(ch.shape[0])] == vm.latent_sample_frames(T)


def _random_cls(T=81, H=32, W=48, seed=0):
    """K everywhere, plus a G blob that grows along the arc and B specks; frame 0 all K."""
    gen = torch.Generator().manual_seed(seed)
    cls = torch.full((T, H, W), vm.K_CLS, dtype=torch.int8)
    for t in range(1, T):
        r = 2 + t // 8
        cls[t, :r, W - r:] = vm.G_CLS
        y, x = torch.randint(0, H, (1,), generator=gen).item(), torch.randint(0, W, (1,), generator=gen).item()
        cls[t, y, x] = vm.B_CLS
    return cls


def _check_group_properties(cls, M):
    T = cls.shape[0]
    gen = (cls != vm.K_CLS)
    assert not M[0].any()                                      # frame 0 (the key) kept everywhere
    feeds = vm.latent_feeds(T)
    samples = vm.latent_sample_frames(T)
    for k, fk in enumerate(feeds):
        union = torch.stack([gen[f] for f in fk]).any(0)
        for f in fk:                                           # a frame kept only where no frame of the latent generates
            if f != 0:
                assert not (union & ~M[f]).any(), (k, f)
        if k > 0:                                              # the mask channel (sampled frame) covers the group
            grp = torch.stack([gen[f] for f in vm.latent_groups(T)[k]]).any(0)
            assert not (grp & ~M[samples[k]]).any(), k
            for f in fk:                                       # kept in a frame of latent k -> kept in its channel
                assert not (~M[f] & M[samples[k]]).any(), (k, f)
    assert (M[1:] | ~gen[1:]).all()                            # every generated pixel is generate


def test_group_generate_properties_pure():
    cls = _random_cls()
    M = vm.generate_masks(cls, g_dilate=0)
    _check_group_properties(cls, M)
    # G dilation: generate reaches g_dilate px past G
    M16 = vm.generate_masks(cls, g_dilate=4)
    t = 40
    G = cls[t] == vm.G_CLS
    assert (M16[t] | ~vm.dilate(G, 4)).all()
    assert M16[t].sum() > M[t].sum()


@needs_diffusers
def test_group_generate_against_diffusers_mask_channel():
    """Every pixel any frame of latent group k >= 1 generates is 'generate' in diffusers' mask channel of latent k, and
    every kept pixel of those frames is kept there. Latent 0 is the documented exception: its channel samples frame
    1's mask while frame 0 (the key) is fully kept, so it reads 'generate' wherever frame 1 does."""
    T, H, W = 81, 32, 48
    cls = _random_cls(T, H, W, seed=3)
    M = vm.generate_masks(cls, g_dilate=0)
    ch = _diffusers_mask_channel(M) > 0.5
    gen = cls != vm.K_CLS
    groups = vm.latent_groups(T)
    for k in range(1, len(groups)):
        grp = torch.stack([gen[f] for f in groups[k]]).any(0)
        assert not (grp & ~ch[k]).any(), k
        for f in groups[k]:                                    # kept pixels of the group's frames: kept in the channel
            assert not ((~M[f]) & ch[k]).any(), (k, f)
    assert not M[0].any() and torch.equal(ch[0], M[vm.latent_sample_frames(T)[0]])    # latent 0: frame 1's mask


# ====================================================================== classes and paste-back
def test_kgb_classes_ring_holes_specks():
    H, W = 60, 80
    cov = torch.ones(H, W)
    alpha = torch.ones(H, W)
    cov[20:40, 50:70] = 0.0                    # G block
    cov[5:8, 20:23] = 0.5                      # 9 px hole inside K: filled (hole_px 16)
    cov[:, :2] = 0.5                           # a thin B strip
    alpha[45:60, 0:30] = 0.2                   # low alpha: not K (cov 1)
    cls = vm.kgb_classes(cov, alpha, ring_px=8, hole_px=16)
    assert (cls[20:40, 50:70] == vm.G_CLS).all()
    assert (cls[6, 21] == vm.K_CLS)            # the tiny hole is K, and no ring around it
    assert (cls[6, 15] == vm.K_CLS) and (cls[6, 6] == vm.B_CLS)       # x = 6: the ring of the B strip
    # 8 px ring of B around G, inside the former K
    assert (cls[20:40, 42:50] == vm.B_CLS).all() and (cls[20:40, 41] == vm.K_CLS).all()
    assert (cls[50, 10] == vm.B_CLS) and (cls[45 - 9, 10] == vm.K_CLS)
    sh = vm.class_shares(cls)
    assert abs(sum(sh.values()) - 1) < 1e-9 and sh["G"] == 400 / (H * W)
    # coverage
    c = vm.coverage(torch.tensor([[0.5, 0.0, 0.2]]), torch.tensor([[1.0, 0.0, 0.4]]))
    assert torch.allclose(c, torch.tensor([[0.5, 0.0, 0.5]]))


def test_paste_back_ring_match_and_exact_k():
    gen_ = torch.Generator().manual_seed(0)
    H, W = 48, 64
    render = torch.rand(3, H, W, generator=gen_) * 0.6 + 0.2
    a_true = torch.tensor([0.5, 2.0, 1.0])
    b_true = torch.tensor([0.1, -0.2, 0.05])
    vace = (render - b_true[:, None, None]) / a_true[:, None, None]     # render = a * vace + b everywhere
    M = torch.zeros(H, W, dtype=torch.bool)
    M[10:30, 20:50] = True
    tgt, info = vm.paste_back(vace, render, M, ring_px=4, feather_px=1)
    assert torch.allclose(torch.tensor(info["a"]), a_true, atol=1e-4)
    assert torch.allclose(torch.tensor(info["b"]), b_true, atol=1e-4)
    assert torch.equal(tgt[:, ~M], render[:, ~M])                         # kept pixels: the render, bit for bit
    assert torch.allclose(tgt[:, M], render[:, M], atol=1e-4)             # colour-matched VACE inside
    # blend region smaller than the generate mask (S2: blend = M & non-K): everything outside it is the render
    nonk = torch.zeros(H, W, dtype=torch.bool)
    nonk[15:25, 30:45] = True
    garbage = torch.rand(3, H, W, generator=gen_)
    tgt_b, info_b = vm.paste_back(garbage, render, M, ring_px=4, feather_px=2, blend=M & nonk)
    assert torch.equal(tgt_b[:, ~nonk], render[:, ~nonk]) and not torch.equal(tgt_b[:, nonk], render[:, nonk])
    assert info_b["generate_not_blended_px"] == int((M & ~nonk).sum()) and info_b["ring_px"] > 0
    # clamp of a, and the inward feather (render weight on the generate border only)
    vace2 = render * 0.05
    _, info2 = vm.paste_back(vace2, render, M, ring_px=4)
    assert max(info2["a"]) <= 3.0 + 1e-6
    w = vm.inward_feather(M, 4)
    assert w[~M].eq(0).all() and math.isclose(float(w[10, 20]), 0.25) and float(w[20, 35]) == 1.0
    # seams: identical sequences -> ratio 1
    seq = [render, render * 0.9, render * 0.8]
    assert all(abs(r - 1) < 1e-6 for r in vm.seam_ratios(seq, seq))
    assert vm.psnr_on(render, render, M) > 100 and vm.psnr_on(render, vace, torch.zeros(H, W, dtype=torch.bool)) is None


# ====================================================================== differential depth
def test_paste_back_keeps_k_inside_latent_group_mask():
    """H+-like sequence (G strip on the right edge growing to 60/192 px at frame 80): the latent-group mask M of frame
    1 covers K pixels (early groups generate the next groups' G); paste-back with blend = M & non-K leaves every K
    pixel the render, while a plain paste over M would not."""
    T, H, W = 81, 24, 192
    cls = torch.full((T, H, W), vm.K_CLS, dtype=torch.int8)
    for t in range(1, T):
        g = round(60 * t / 80)
        if g:
            cls[t, :, W - g:] = vm.G_CLS
            cls[t, :, max(0, W - g - 2):W - g] = vm.B_CLS
    M = vm.generate_masks(cls, g_dilate=16)
    K1 = cls[1] == vm.K_CLS
    assert int((K1 & M[1]).sum()) > 0                                    # the superset the review found
    gen_ = torch.Generator().manual_seed(5)
    render, vace = torch.rand(3, H, W, generator=gen_), torch.rand(3, H, W, generator=gen_)
    tgt, info = vm.paste_back(vace, render, M[1], ring_px=8, feather_px=8, blend=M[1] & ~K1)
    assert torch.equal(tgt[:, K1], render[:, K1])
    plain, _ = vm.paste_back(vace, render, M[1], ring_px=8, feather_px=8)
    assert not torch.equal(plain[:, K1], render[:, K1])


def test_fit_affine_robust():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(5000, generator=g) * 4 + 1
    y = 4.03 * x + 0.3 + 0.01 * torch.randn(5000, generator=g)
    y[:500] += 5.0                                               # 10% gross outliers
    s, b = vmo.fit_affine(x, y)
    assert abs(s - 4.03) < 0.01 and abs(b - 0.3) < 0.03


def test_mono_sigma_recovers_noise_level():
    g = torch.Generator().manual_seed(2)
    pairs = []
    for i in range(5):
        D0 = torch.rand(60, 80, generator=g) * 8 + 4
        M = (D0 * (1 + 0.02 * torch.randn(60, 80, generator=g)) - 0.5) / 4.0
        pairs.append((M, D0))
    sigma, per = vmo.mono_sigma(pairs, min_px=100)
    assert 0.017 < sigma < 0.023 and len(per) == 5 and abs(per[0]["s"] - 4.0) < 0.1


def test_key_depth_cg_components():
    H, W = 60, 80
    D0 = torch.rand(H, W, generator=torch.Generator().manual_seed(4)) * 4 + 8
    D0[:, :5] = 0                                                # no teacher surface
    s0, b0 = 4.0, 1.0
    M_o = (D0 - b0) / s0
    D_true = D0.clone()
    D_true[10:40, 10:40] -= 0.8                                  # 900 px, 8% closer
    D_true[50:55, 60:65] -= 0.8                                  # 25 px: dropped by min_px
    M_e = (D_true - b0) / s0
    M_o[:, :5] = 1.0
    M_e[:, :5] = 1.0
    D_key, Cg, info = vmo.key_depth(M_e, M_o, D0, sigma=0.01, k=3.0, min_px=400)
    assert Cg[10:40, 10:40].all() and not Cg[50:55, 60:65].any() and int(Cg.sum()) == 900
    assert torch.allclose(D_key[D0 > 0], D_true[D0 > 0], atol=1e-3)
    assert (D_key[:, :5] == 0).all() and abs(info["s"] - 4.0) < 1e-3 and info["cg_raw_px"] == 925


def test_key_depth_global_drift_no_geometry_change():
    """MoGe(I_key) = (1 + drift) x MoGe(R_orig), appearance-only edit: after the alignment Cg is empty for 3-10%
    drift (without it a 5% drift turns all of K0 into Cg)."""
    g = torch.Generator().manual_seed(7)
    H, W = 60, 80
    D0 = torch.linspace(2, 12, W).repeat(H, 1)
    M_o = D0 / 4.03 * (1 + 0.01 * torch.randn(H, W, generator=g))
    for drift in (0.0, 0.03, -0.05, 0.10):
        M_k = M_o * (1 + drift)
        D_key, Cg, info = vmo.key_depth(M_k, M_o, D0, sigma=0.01, k=3.0, min_px=400)
        assert int(Cg.sum()) == 0, drift
        assert float(((D_key - D0).abs() / D0).max()) < 1e-3 and abs(info["align_a"] - 1 / (1 + drift)) < 1e-3
    _, Cg_raw, _ = vmo.key_depth(M_o * 0.95, M_o, D0, sigma=0.01, k=3.0, min_px=400, align=False)
    assert float(Cg_raw.float().mean()) > 0.9                              # the failure the alignment removes
    # a real geometry change on a minority of pixels survives the alignment
    M_k = M_o.clone() * 1.04
    M_k[10:40, 10:40] -= 0.8 / 4.03 * 1.04
    _, Cg2, info2 = vmo.key_depth(M_k, M_o, D0, sigma=0.01, k=3.0, min_px=400)
    assert Cg2[12:38, 12:38].all() and int(Cg2[:, 45:].sum()) == 0


def _arc_frames(n=4, change_on_k=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    H, W = 40, 60
    s0, b0 = 4.0, 0.5
    out, truth = [], []
    for i in range(n):
        D0 = torch.rand(H, W, generator=g) * 4 + 6
        Dt = D0.clone()
        Dt[5:25, 5:25] -= 0.6                                    # snow on K pixels (anchored by the key fit)
        Dt[25:40, 40:60] -= 0.9                                  # new geometry in the G region
        K = torch.zeros(H, W, dtype=torch.bool)
        K[:, :40] = True
        D_anc = torch.where(K, Dt if change_on_k else D0, D0)
        M_o = (D0 - b0) / s0 + 0.002 * torch.randn(H, W, generator=g)
        M_e = (Dt - b0) / s0 + 0.002 * torch.randn(H, W, generator=g) + 0.07    # MoGe offset between the two
        out.append({"M_e": M_e, "M_o": M_o, "D0": D0, "D_anc": D_anc, "K": K})
        truth.append(Dt)
    return out, truth


def test_arc_depth_alignment_on_synthetic():
    frames, truth = _arc_frames()
    D_hat, info = vmo.arc_depth(frames, sigma=0.01, k=3.0, min_change_px=400)
    assert info["mode"] == "fit_on_K" and info["gate_pass"] and abs(info["s"] - 4.0) < 0.05
    for Dh, Dt, f in zip(D_hat, truth, frames):
        G = ~f["K"]
        err = (Dh - Dt).abs()[G]
        assert float(err.median()) < 0.02                         # the G change is recovered
        unchanged = G.clone()
        unchanged[25:40, 40:60] = False
        assert torch.equal(Dh[unchanged], f["D0"][unchanged])     # below 3 sigma: appearance-only, D_hat = D0
    # no geometry change on K: falls back to the global MoGe scale, still recovers the G change
    frames2, truth2 = _arc_frames(change_on_k=False, seed=1)
    D2, info2 = vmo.arc_depth(frames2, sigma=0.01)
    assert info2["mode"] == "global_scale" and abs(info2["s"] - 4.0) < 0.05
    assert float((D2[0] - truth2[0]).abs()[25:40, 40:60].median()) < 0.02
    # garbage MoGe on the edited frames: the K-residual gate drops the arc
    for f in frames2:
        f["M_e"] = torch.rand_like(f["M_e"]) * 3
    D3, info3 = vmo.arc_depth(frames2, sigma=0.01)
    assert not info3["gate_pass"] and all(d is None for d in D3)


def test_arc_depth_per_frame_drift_and_fit_pixels():
    """Per-frame MoGe scale drift (+-3%, +-6%) with no geometry change: D_hat == D0 everywhere and the gate passes.
    K pixels inside the generate mask M, and rejected frames, do not enter the (s, b) fit or the gate."""
    g = torch.Generator().manual_seed(9)
    H, W = 40, 60
    for amp in (0.03, 0.06):
        frames = []
        for i in range(4):
            D0 = torch.rand(H, W, generator=g) * 4 + 6
            M_o = (D0 - 0.5) / 4.0 + 0.002 * torch.randn(H, W, generator=g)
            K = torch.zeros(H, W, dtype=torch.bool)
            K[:, :40] = True
            frames.append({"M_e": M_o * (1 + amp * (-1) ** i), "M_o": M_o, "D0": D0, "D_anc": D0.clone(), "K": K})
        D_hat, info = vmo.arc_depth(frames, sigma=0.01)
        assert info["gate_pass"], amp
        assert all(torch.equal(Dh, f["D0"].clamp_min(1e-3)) for Dh, f in zip(D_hat, frames)), amp
    # K pixels inside M carry VACE content that disagrees with the anchored depth: ignored by the fit and the gate
    frames, truth = _arc_frames(seed=2)
    for i, f in enumerate(frames):
        M = torch.zeros(H, W, dtype=torch.bool)
        M[:, 20:] = True                                                 # K columns 20-39 are generated by VACE
        f["M"] = M
        f["M_e"] = torch.where(M & f["K"], f["M_e"] - 1.0, f["M_e"])      # VACE moved them 4 units closer
        f["accepted"] = i != 3
    frames[3]["M_e"] = torch.rand_like(frames[3]["M_e"]) * 3             # a rejected frame with garbage MoGe
    D_hat, info = vmo.arc_depth(frames, sigma=0.01, min_align_px=200)   # toy frames: ~500 aligning px each
    assert info["gate_pass"] and info["mode"] == "fit_on_K" and abs(info["s"] - 4.0) < 0.05
    assert info["k_px"] == 3 * 40 * 20 and info["per_frame"][3]["fit_px"] == 0
    assert all("M_e_al" in f for f in frames)


# ====================================================================== request files and VACE inputs
def test_request_round_trip(tmp_path):
    r = vm.vace_request(81, 65, 768, 512, tmp_path / "rgb", tmp_path / "mask", tmp_path / "D0", tmp_path / "k.png",
                        "depth", tmp_path / "vace", [0, 1, 5])
    vm.write_request(tmp_path / "req.json", "vace", r)
    back = vm.read_request(tmp_path / "req.json", "vace")
    assert back["kind"] == "vace" and back["frames"] == 81 and back["latent_sample_frames"][:3] == [1, 5, 9]
    assert back["rgb_dir"] == str(tmp_path / "rgb") and back["accepted"] == [0, 1, 5]
    with pytest.raises(ValueError):
        vm.read_request(tmp_path / "req.json", "moge")
    with pytest.raises(ValueError):
        vm.vace_request(80, 65, 768, 512, "a", "b", "c", "d", "grey", "e", [0])
    with pytest.raises(ValueError):
        vm.vace_request(81, 65, 770, 512, "a", "b", "c", "d", "grey", "e", [0])
    m = vm.moge_request([{"image": "a.png", "out": "a.npy", "fov_x_deg": 51.5}], tmp_path / "done.json")
    vm.write_request(tmp_path / "m.json", "moge", m)
    mb = vm.read_request(tmp_path / "m.json", "moge")
    assert mb["items"][0]["out"] == os.path.abspath("a.npy") and mb["done"] == str(tmp_path / "done.json")
    with pytest.raises(ValueError):
        vm.moge_request([{"image": "a.png"}], "d.json")


def test_vace_pixel_inputs_and_kept_psnr(tmp_path):
    import vace_edit
    from PIL import Image
    W, H, n = 32, 16, 5
    for sub in ("rgb", "mask", "D0"):
        (tmp_path / sub).mkdir()
    for k in range(n):
        Image.fromarray(np.full((H, W, 3), 200, np.uint8)).save(tmp_path / "rgb" / f"{k:05d}.png")
        m = np.zeros((H, W), np.uint8)
        m[:, :8] = 255
        Image.fromarray(m).save(tmp_path / "mask" / f"{k:05d}.png")
        z = np.full((H, W), 2.0 + k, np.float16)
        np.save(tmp_path / "D0" / f"{k:05d}.npy", z)
    req = vm.vace_request(n, 5, W, H, tmp_path / "rgb", tmp_path / "mask", tmp_path / "D0", tmp_path / "rgb" /
                          "00000.png", "grey", tmp_path / "out", [0])
    rgb, mask, holes, video = vace_edit.pixel_inputs(req)
    v = np.asarray(video[2])
    assert (v[:, :8] == 128).all() and (v[:, 8:] == 200).all()
    _, _, holes_d, video_d = vace_edit.pixel_inputs(req, "depth")
    vd = np.asarray(video_d[0])
    assert (vd[:, 8:] == 200).all() and vd[:, :8].std() == 0 and vd[0, 0, 0] != 128
    per, pooled = vace_edit.kept_psnr(rgb, rgb, mask, 5)
    assert all(p > 50 for p in per.values()) and pooled > 50
    bad0 = [Image.new("RGB", (W, H), (0, 0, 0))] + list(rgb[1:])        # frame 0 is left out of the pool
    per0, pooled0 = vace_edit.kept_psnr(rgb, bad0, mask, 5)
    assert per0[0] < 20 and pooled0 > 50


def test_moge_stale(tmp_path):
    im, out = tmp_path / "a.png", tmp_path / "a.npy"
    im.write_bytes(b"x")
    assert vmo.stale(str(im), str(out))
    out.write_bytes(b"y")
    os.utime(im, (1000, 1000))
    os.utime(out, (2000, 2000))
    assert not vmo.stale(str(im), str(out))
    os.utime(im, (3000, 3000))                                          # the image was rewritten upstream
    assert vmo.stale(str(im), str(out))


# ====================================================================== S2b: key alignment, warp K, gate, sigma
def _texture(H=192, W=288, seed=0):
    """Random 6 px cells (sharp edges, as the edge maps of a real render), lightly blurred."""
    g = torch.Generator().manual_seed(seed)
    cells = torch.rand(3, 1, H // 6 + 1, W // 6 + 1, generator=g)
    img = F.interpolate(cells, scale_factor=6, mode="nearest")[:, 0, :H, :W]
    return F.avg_pool2d(img[None], 3, 1, 1, count_include_pad=False)[0]


def test_align_key_identity_and_synthetic():
    img = _texture()
    out, valid, info = vm.align_key(img, img.clone())
    assert not info["applied"] and torch.equal(out, img) and bool(valid.all())       # aligned -> identity, bit-exact
    assert abs(info["s"] - 1) < 1e-3 and abs(info["tx"]) < 0.25 and abs(info["ty"]) < 0.25
    mov, _ = vm.similarity_warp(img, 0.985, 1.5, -1.0)                               # mov = A(img): A^-1 aligns it
    s, tx, ty, _ = vm.estimate_similarity(img, mov)
    assert abs(s - 1 / 0.985) < 2e-3 and abs(tx + 1.5 / 0.985) < 0.4 and abs(ty - 1.0 / 0.985) < 0.4
    al, valid, info = vm.align_key(img, mov)
    assert info["applied"] and info["border_px"] > 2
    inner = vm.erode(valid, 4) & vm.erode(vm.similarity_warp(torch.ones(1, *img.shape[1:]), 0.985, 1.5, -1.0)[1], 4)
    assert float((al - img).abs()[:, inner].mean()) < 0.03 < float((mov - img).abs()[:, inner].mean())
    # S2c: a key that must shrink (the kitchen key: s 0.991) leaves an uncovered strip; it holds the nearest border
    # pixels, not black (VACE reference / frame 0 / warp source)
    mov, _ = vm.similarity_warp(img, 1.012, 0.0, 0.0, fill="border")
    al, valid, info = vm.align_key(img, mov)
    assert info["applied"] and info["s"] < 1 and bool((~valid).any()) and float(al[:, ~valid].mean()) > 0.2
    zero, v0 = vm.similarity_warp(mov, info["s"], info["tx"], info["ty"])          # default fill: zero
    assert torch.equal(v0, valid) and torch.equal(zero[:, valid], al[:, valid]) and float(zero[:, ~valid].abs().max()) == 0


def _look_at(C, target, up=(0.0, 0.0, 1.0)):
    """OpenCV w2c (x right, y down, z forward) of a camera at C looking at target."""
    C, target, up = (np.asarray(v, dtype=np.float64) for v in (C, target, up))
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    w2c = np.eye(4)
    w2c[:3, :3] = np.stack([x, y, z])
    w2c[:3, 3] = -w2c[:3, :3] @ C
    return w2c


def _pinhole(w2c, W=96, H=72, f=80.0):
    w2c = torch.as_tensor(w2c, dtype=torch.float32)
    return SimpleNamespace(R=w2c[:3, :3].T.contiguous(), t=w2c[:3, 3].clone(), fx=f, fy=f, W=W, H=H)


def _raycast(view, h=0.6, half=0.3):
    """Ground plane z = 0 (smooth texture) + an occluder square at z = h, |x|, |y| <= half (another texture).
    -> rgb (3, H, W), z-depth (H, W), world points (H, W, 3), occluder hit (H, W)."""
    d, o = vm._rays(view, "cpu")
    s_g = (0 - o[2]) / d[..., 2]
    s_o = (h - o[2]) / d[..., 2]
    Xo = o + d * s_o[..., None]
    occ = (s_o > 0) & (Xo[..., 0].abs() <= half) & (Xo[..., 1].abs() <= half)
    D = torch.where(occ, s_o, s_g)
    X = o + d * D[..., None]
    x, y = X[..., 0], X[..., 1]
    ground = torch.stack([0.5 + 0.35 * torch.sin(4 * x) * torch.cos(3 * y), 0.5 + 0.3 * torch.cos(5 * x + 1),
                          0.5 + 0.3 * torch.sin(3 * y - 0.5)])
    box = torch.stack([0.85 + 0.1 * torch.sin(9 * x), 0.2 + 0.1 * torch.cos(8 * y), 0.2 + 0 * x])
    return torch.where(occ[None], box, ground), D, X, occ


def _warp_scene():
    src = _pinhole(_look_at([0.0, -2.2, 2.6], [0, 0, 0]))
    ang = math.radians(14)
    C = np.array([2.2 * math.sin(ang), -2.2 * math.cos(ang), 2.6])
    tgt = _pinhole(_look_at(C + np.array([0.15, 0.0, 0.0]), [0.15, 0, 0]))
    return src, tgt


def test_warp_key_identity_at_the_key():
    src, _ = _warp_scene()
    I, D, _, _ = _raycast(src)
    rgb, valid, info = vm.warp_key(I, D, src, D, torch.ones_like(D), src)
    assert info["valid"] > 0.99 and info["outside_key_frustum"] == 0.0
    assert float((rgb - I).abs()[:, valid].max()) < 1e-4                          # bilinear at pixel centres
    edges = vm.depth_edges(D, 0.03)
    assert bool(edges.any()) and bool((valid | edges).all())                      # invalid only on a depth edge
    _, valid_e, _ = vm.warp_key(I, D, src, D, torch.ones_like(D), src, edge_px=1)  # optional edge exclusion
    assert not bool((valid_e & edges).any())


def test_warp_key_parallax_occlusion_frustum():
    src, tgt = _warp_scene()
    I, Ds, _, _ = _raycast(src)
    It, Dt, Xt, occ_t = _raycast(tgt)
    rgb, valid, info = vm.warp_key(I, Ds, src, Dt, torch.ones_like(Dt), tgt)
    # ground truth visibility of every target pixel's surface point in the key
    u, v, z = vm._project_cont(src, Xt.reshape(-1, 3))
    u, v, z = u.view(Dt.shape), v.view(Dt.shape), z.view(Dt.shape)
    inside = (u >= 0) & (u < src.W) & (v >= 0) & (v < src.H)
    ds = Ds[torch.floor(v).long().clamp(0, src.H - 1), torch.floor(u).long().clamp(0, src.W - 1)]
    hidden = inside & (ds < z * (1 - 0.05))                                       # behind the occluder in the key
    outside = ~inside
    assert int(hidden.sum()) > 50 and int(outside.sum()) > 50                       # the toy has both cases
    assert not bool((valid & vm.erode(hidden, 1)).any())                            # disocclusion -> invalid
    assert not bool((valid & outside).any())                                        # outside the key frustum
    assert 0.5 < info["valid"] < 0.97 and bool((valid & occ_t).any())               # parallax: occluder still K
    assert float((rgb - It).abs()[:, valid].mean()) < 0.01                          # correct parallax colours
    assert float((rgb - It).abs()[:, valid].max()) < 0.1
    # classes: K = valid (morphology aside), G = invalid; frame-0 style forcing is the caller's
    cls = vm.warp_classes(valid, torch.ones_like(Dt), ring_px=2, hole_px=2)
    assert bool((cls[vm.erode(hidden, 3)] == vm.G_CLS).all()) and bool((cls[vm.erode(outside, 3)] == vm.G_CLS).all())


def test_warp_key_one_pixel_occluder():
    """S2c: a bar 1 px wide in the key differs from both neighbours, so the uncapped one-pixel slack was the whole
    depth step and the background it hides passed as valid with the bar's colour (review: 45/45 hidden pixels)."""
    def ray(view, hx=0.003, h=0.6, hy=0.3):
        d, o = vm._rays(view, "cpu")
        s_g, s_o = (0 - o[2]) / d[..., 2], (h - o[2]) / d[..., 2]
        Xo = o + d * s_o[..., None]
        occ = (s_o > 0) & ((Xo[..., 0] - 0.0035).abs() <= hx) & (Xo[..., 1].abs() <= hy)
        D = torch.where(occ, s_o, s_g)
        X = o + d * D[..., None]
        x, y = X[..., 0], X[..., 1]
        ground = torch.stack([0.5 + 0.35 * torch.sin(4 * x) * torch.cos(3 * y), 0.5 + 0.3 * torch.cos(5 * x + 1),
                              0.5 + 0.3 * torch.sin(3 * y - 0.5)])
        bar = torch.stack([0.95 + 0 * x, 0.05 + 0 * x, 0.05 + 0 * x])
        return torch.where(occ[None], bar, ground), D, X, occ
    src = _pinhole(_look_at([0.0, -2.2, 2.6], [0, 0, 0]), 384, 288, 320.0)
    ang = math.radians(6)
    tgt = _pinhole(_look_at([2.2 * math.sin(ang), -2.2 * math.cos(ang), 2.6], [0.0, 0, 0]), 384, 288, 320.0)
    I, Ds, _, occ_s = ray(src)
    It, Dt, Xt, occ_t = ray(tgt)
    assert int(occ_s.sum(1).max()) == 1                                             # the bar is 1 px wide in the key
    rgb, valid, _ = vm.warp_key(I, Ds, src, Dt, torch.ones_like(Dt), tgt)
    u, v, z = vm._project_cont(src, Xt.reshape(-1, 3))
    u, v, z = u.view(Dt.shape), v.view(Dt.shape), z.view(Dt.shape)
    inside = (u >= 0) & (u < src.W) & (v >= 0) & (v < src.H)
    ds = Ds[torch.floor(v).long().clamp(0, src.H - 1), torch.floor(u).long().clamp(0, src.W - 1)]
    hidden = inside & (ds < z * (1 - 0.05)) & ~occ_t
    assert int(hidden.sum()) > 20 and int((valid & hidden).sum()) <= 2
    assert float((rgb - It).abs().amax(0)[valid].max()) < 0.15
    D = torch.full((5, 5), 2.0)
    D[:, 2] = 1.0                                                                   # a 1-px column 1 unit nearer
    assert float(vm._slack(D)[2, 2]) == 1.0 and abs(float(vm._slack(D, 0.03)[2, 2]) - 0.03) < 1e-6


def test_mask_gate():
    per = [{"K": 1.0, "G": 0.0}] + [{"K": 0.9 - 0.01 * k, "G": 0.002 * k} for k in range(1, 65)]
    ok, info = vm.mask_gate(per, 64)
    assert ok and info["pass"] and not info["reasons"]
    per[1]["K"] = 0.0                                                               # the first S2 run: K empty
    ok, info = vm.mask_gate(per, 64)
    assert not ok and "frame 1" in info["reasons"][0]
    per[1]["K"], per[64]["G"] = 0.9, 0.7
    ok, info = vm.mask_gate(per, 64, 0.5, (0.01, 0.6))
    assert not ok and "frame 64" in info["reasons"][0]


def test_mono_sigma_near_range():
    """Far pixels (windows / background) with a large MoGe error must not set sigma once near_max is given."""
    g = torch.Generator().manual_seed(3)
    pairs = []
    for i in range(5):
        D0 = torch.cat([torch.full((40, 64), 2.0), torch.full((24, 64), 20.0)]) * (1 + 0.1 * torch.rand(64, 64,
                                                                                                    generator=g))
        noise = torch.randn(64, 64, generator=g) * torch.where(D0 < 5, 0.01, 0.3)
        pairs.append(((D0 * (1 + noise)) / 4.03, D0))
    s_all, _ = vmo.mono_sigma(pairs)
    s_near, per = vmo.mono_sigma(pairs, near_max=5.0)
    assert abs(s_near - 0.01) < 0.004 and s_all > 1.5 * s_near
    assert all(p["px"] == 40 * 64 for p in per)


def _bias_scene(H=96, W=128, seed=0):
    """Teacher depth: near floor (bottom) to far wall (top), 1..8 units; MoGe of the original render = D0 / 4."""
    g = torch.Generator().manual_seed(seed)
    D0 = torch.linspace(8.0, 1.0, H)[:, None].expand(H, W).clone() * (1 + 0.01 * torch.rand(H, W, generator=g))
    return D0, D0 / 4.0


def test_band_sigma_and_sigma_bands():
    g = torch.Generator().manual_seed(1)
    pairs = []
    for i in range(6):
        D0, _ = _bias_scene(seed=i)
        noise = torch.randn(D0.shape, generator=g) * torch.where(D0 < 4.0, 0.01, 0.05)
        pairs.append(((D0 * (1 + noise)) / 4.0, D0))
    sb, info = vmo.band_sigma(pairs, [2.0, 4.0], near_max=4.0, min_px=200)
    assert abs(sb.sigmas[0] - 0.01) < 0.004 and abs(sb.sigmas[1] - 0.01) < 0.004 and abs(sb.sigmas[2] - 0.05) < 0.015
    assert all(i_["renders"] == 6 for i_ in info)
    sbf, _ = vmo.band_sigma(pairs, [2.0, 4.0], near_max=4.0, min_px=200, floor=0.02, scalar=0.01)
    assert sbf.sigmas[0] == 0.02 and sbf.sigmas[2] > 0.03 and float(sbf) == 0.01
    px = vmo.sigma_px(sbf, torch.tensor([1.0, 2.0, 3.0, 5.0]))                     # D0 = edge -> the lower band
    assert torch.allclose(px, torch.tensor([0.02, 0.02, 0.02, sbf.sigmas[2]]))
    rt = vmo.SigmaBands.from_dict(json.loads(json.dumps(sbf.to_dict())))
    assert rt.sigmas == sbf.sigmas and rt.edges == sbf.edges and float(rt) == 0.01
    assert torch.equal(vmo.sigma_px(0.03, px), torch.full_like(px, 0.03))
    part = vmo.SigmaBands([1.0, 2.0], [None, 0.02, None])                           # unmeasured bands: nearest
    assert part.sigmas == [0.02, 0.02, 0.02] and part.measured == [False, True, False]


def test_key_depth_detrend_and_near_range():
    """S2c: a smooth depth-dependent MoGe bias between the edited and the original image (no geometry in it) must
    leave Cg empty; a local block that comes forward survives the detrend; far pixels never enter Cg."""
    D0, M_o = _bias_scene()
    rel = D0 / 4.5
    bend = 0.07 * torch.cos(math.pi * rel) - 0.02 * rel                             # +7% near ... -9% far, smooth
    M_k = M_o * (1 + bend)
    sb = vmo.SigmaBands([2.0, 4.0, 6.0], [0.01, 0.01, 0.012, 0.05], floor=0.01)
    edges = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    _, Cg_raw, _ = vmo.key_depth(M_k, M_o, D0, sb, 3.0, 50)
    assert int(Cg_raw.sum()) > 500                                                  # the bend alone makes Cg
    _, Cg, info = vmo.key_depth(M_k, M_o, D0, sb, 3.0, 50, near_max=8.0, detrend_edges=edges, detrend_min_px=100)
    assert int(Cg.sum()) == 0 and len(info["detrend_points_D0_rel_px"]) >= 5
    M_e = M_k.clone()
    M_e[60:76, 40:80] *= 0.85                                                       # an edit 15% closer at D0 ~ 2.6
    _, Cg2, info2 = vmo.key_depth(M_e, M_o, D0, sb, 3.0, 50, near_max=8.0, detrend_edges=edges, detrend_min_px=100)
    blk = torch.zeros_like(Cg2)
    blk[60:76, 40:80] = True
    assert int((Cg2 & blk).sum()) > 0.9 * int(blk.sum()) and int((Cg2 & ~blk).sum()) < 0.05 * int(blk.sum())
    M_f = M_o.clone()
    M_f[4:20, 40:80] *= 0.7                                                         # 30% closer, but D0 ~ 7.5
    _, Cg3, info3 = vmo.key_depth(M_f, M_o, D0, sb, 3.0, 50, near_max=6.0)
    assert int(Cg3.sum()) == 0 and info3["near_max"] == 6.0
    _, Cg4, _ = vmo.key_depth(M_f, M_o, D0, sb, 3.0, 50)
    assert int(Cg4.sum()) > 0                                                       # without near_max it is Cg


def test_arc_depth_sigma_bands_match_constant():
    """A SigmaBands with one value everywhere gives the float-sigma result (gate in sigma units = old gate)."""
    D0, M_o = _bias_scene()
    frames = []
    for i in range(3):
        K = torch.ones_like(D0, dtype=torch.bool)
        frames.append({"M_e": M_o * 1.02, "M_o": M_o.clone(), "D0": D0.clone(), "D_anc": D0.clone(), "K": K})
    import copy
    f2 = copy.deepcopy(frames)
    D1, i1 = vmo.arc_depth(frames, 0.01, min_align_px=100)
    D2, i2 = vmo.arc_depth(f2, vmo.SigmaBands([3.0], [0.01, 0.01]), min_align_px=100)
    assert i1["gate_pass"] == i2["gate_pass"] and abs(i1["gate_bar_rel"] - i2["gate_bar_rel"]) < 1e-9
    assert all(torch.equal(a, b) for a, b in zip(D1, D2))
    f3 = copy.deepcopy(frames)
    for f in f3:
        f["M_e"] = f["M_o"].clone()
        f["M_e"][4:20, 40:80] *= 0.7                                                # far change: beyond near_max
        f["K"][4:20, 40:80] = False
    D3, _ = vmo.arc_depth(f3, 0.01, min_align_px=100, near_max=6.0)
    assert all(torch.equal(d[4:20, 40:80], f["D0"][4:20, 40:80]) for d, f in zip(D3, f3))


@needs_model
def test_plateau_due_after_final_prune():
    """S2c: a plateau check right after the final prune compared pre-prune windows and stopped the fit with zero
    repair; now the repair is judged on two post-prune windows only."""
    import vse_s1
    pl = (200, 0.002, 0.3)
    assert not vse_s1.plateau_due(400, 3000, pl)                                    # before min_frac x n
    assert vse_s1.plateau_due(1001, 3000, pl) and not vse_s1.plateau_due(1002, 3000, pl)
    assert not vse_s1.plateau_due(2401, 3000, pl, final_prune_it=2400)              # pre-prune windows
    assert not vse_s1.plateau_due(2601, 3000, pl, final_prune_it=2400)              # one post-prune window
    assert vse_s1.plateau_due(2801, 3000, pl, final_prune_it=2400)                  # two post-prune windows
    assert not vse_s1.plateau_due(9, 10, (4, 0.002, 0.3), final_prune_it=8)         # the review's case


# ====================================================================== vse_s2.py dry run (CPU, fake renderer)
@needs_model
def test_vse_s2_dry_run_cpu(tmp_path, monkeypatch):
    """key_prep -> (fake MoGe) -> key -> arc_render -> (fake VACE, fake MoGe) -> arc_fit -> eval end to end on the
    toy scene of tests/test_vse.py with its fake renderer (plumbing only: files, locks, masks, metrics, grids)."""
    import test_vse as tv
    import vse_s1
    import vse_s2
    import scene.gaussian_model as gaussian_model
    from beags import vse_geom as vg
    from arguments import OptimizationParams as OP
    from PIL import Image
    import make_camera_path as mcp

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
        assert all(len(r[1]) == len(titles) for r in rows)           # a title on every column
        grids[os.path.relpath(path, tmp_path / "s2")] = (len(rows), list(titles))
        save_grid0(path, rows, titles, tile_w, header)
    monkeypatch.setattr(vse_s1, "save_grid", save_grid)

    def fake_vis(cam, g, pipe):                                      # every centre in the image: alphaT = opacity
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
    # keyframe: the original render at K0, tinted (a "winter" edit)
    kcam = tv._FakeCam(key, *fov, W, H, "k")
    with torch.no_grad():
        rgb = tv._fake_render_geom(kcam, g0, None)["rgb"]
    kf = tmp_path / "keyframe.png"
    Image.fromarray(((rgb * 0.5 + 0.45).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(kf)
    run_dir = tmp_path / "s2"
    parser = ArgumentParser()
    vse_s2.add_args(parser)
    args = parser.parse_args(["eval", "--run", str(run_dir), "--hole", "depth", "--key_path", str(kp),
                              "--keyframe", str(kf), "--key_iters", "8", "--arc_iters", "8", "--densify_every", "4",
                              "--densify_from", "4", "--newborn_grace", "2", "--n_probes", "6", "--front_cams", "4",
                              "--free_every", "2", "--lambda_mv", "0", "--grid_width", "96", "--n_sigma", "4",
                              "--sigma", "0.01", "--cg_min_px", "3", "--hole_px", "2", "--ring_px", "2",
                              "--g_dilate", "2", "--feather_px", "2", "--accept_k_share", "0.0",
                              "--arc_seed_frames", "33,61", "--q0_train_stride", "4", "--gate_k1", "1.01",
                              "--key_plateau", "2", "--key_plateau_rel", "10"])
    ctx = vse_s1.Ctx(scene=Scene(), g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=args,
                     t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
    vse_s2.init_ctx(ctx, teacher=True)
    run = vse_s2.Run(str(run_dir))
    with pytest.raises(SystemExit):                                  # key needs the MoGe outputs
        vse_s2.run_steps(ctx, run, ["key"])
    vse_s2.run_steps(ctx, run, ["key_prep"])
    req = vm.read_request(run("prep", "moge_request.json"), "moge")
    assert len(req["items"]) == 2 + 4 and all(abs(it["fov_x_deg"] - math.degrees(fov[0])) < 1e-6 for it in req["items"])

    def fake_moge(req, depth_of):
        for it in req["items"]:
            os.makedirs(os.path.dirname(it["out"]), exist_ok=True)
            np.save(it["out"], depth_of(it).astype(np.float32))
        json.dump({"fake": True}, open(req["done"], "w"))

    D0k = np.load(run("prep", "key_D0.npy"))

    def key_depth_of(it):
        name = os.path.basename(it["out"])
        if name == "keyframe.npy":                                   # the edit: a central block 0.3 units closer
            De = D0k.copy()                                          # (a local edit: a uniform shift of the whole
            De[18:26, 20:40] -= 0.3                                  # image is absorbed by the MoGe alignment)
            return np.where(D0k > 0, De / 4.0 * 1.04, 0)             # + a 4% MoGe scale drift
        if name == "key_orig.npy":
            return D0k / 4.0
        i = int(name.split("_")[1][:2])
        return np.load(run("prep", "sigma", f"{i:02d}_D0.npy")) / 4.0
    fake_moge(req, key_depth_of)
    # reuse (S2b): prep/ + moge_key/ copied into a second run dir, validated
    args2 = parser.parse_args(["reuse", "--run", str(tmp_path / "s2r"), "--key_path", str(kp), "--keyframe", str(kf),
                               "--n_sigma", "4", "--reuse_from", str(run_dir)])
    run2 = vse_s2.Run(args2.run)
    with pytest.raises(SystemExit, match="cannot check"):                           # S2c: fail closed without a render
        vse_s2.reuse_prep(args2, run2)
    rinfo = vse_s2.reuse_prep(args2, run2, ctx)                                     # K0 render check
    assert rinfo["items"] == 6 and os.path.exists(run2("moge_key", "done.json")) and rinfo["check"].startswith("render")
    assert json.load(open(run2("prep", "info.json")))["key_path"] == os.path.abspath(str(kp))
    assert os.path.exists(run2("args", "key_prep.json"))
    req2 = vm.read_request(run2("prep", "moge_request.json"), "moge")
    assert all(it["out"].startswith(os.path.abspath(run2.root)) and os.path.exists(it["out"]) for it in req2["items"])
    args2.n_sigma = 5
    with pytest.raises(SystemExit):                                  # made for another number of sigma renders
        vse_s2.reuse_prep(args2, run2, ctx)
    vse_s2.run_steps(ctx, run, ["key"])
    km = json.load(open(run("key", "metrics.json")))
    assert km["align"]["enabled"] and not km["align"]["applied"]     # the tinted render is aligned: identity
    assert np.array_equal(np.asarray(Image.open(run("key", "keyframe_aligned.png"))),
                          np.asarray(Image.open(run("prep", "keyframe.png"))))
    assert "sigma_all_pixels" in km and "psnr_key_after_key_fit_raw_keyframe" in km
    # plateau (rel 10: always) at iteration 4 < prune_until 0.8 x 8 = 6: final prune at 5, one window (2) of repair
    assert km["fit"]["stop"] == "plateau" and km["fit"]["final_prune_at"] == 5 and km["fit"]["iterations"] == 7
    assert km["fit"]["final_prune_trigger"] == "plateau" and km["fit"]["repair_iterations"] == 2
    assert km["psnr_key_dc_only"] is not None and km["key_fit_lrs"]["f_rest"] == 0.0
    assert km["S_key_grid_cells"] > 0 and km["key_depth"]["near_max"] is not None
    # f_rest frozen in the key fit: every original row (and its densify children) keeps the original f_rest
    st0 = torch.load(run("key", "state.pt"), weights_only=False)
    oid = st0["extras"]["vg_orig_id"]
    o = oid > 0
    assert torch.equal(st0["tensors"]["_features_rest"][o], g0._features_rest.detach()[oid[o] - 1])
    # flags recorded per step: a changed key flag makes key stale, an arc_fit flag only arc_fit (once it ran)
    assert vse_s2.stale_step(run, ctx.args) == (None, {})
    a_k = Namespace(**vars(ctx.args))
    a_k.key_iters = 9
    c, diff = vse_s2.stale_step(run, a_k)
    assert c == "key" and diff == {"key_iters": [8, 9]}
    assert "key_iters" in vse_s2.step_args(ctx.args, "key") and "arc_iters" not in vse_s2.step_args(ctx.args, "key")
    # fail-fast gate: K share at frame 1 must reach --gate_k1 (1.01 here: cannot) -> no VACE request, exit
    with pytest.raises(SystemExit, match="FAIL-FAST GATE"):
        vse_s2.run_steps(ctx, run, ["arc_render"])
    gst = json.load(open(run("arc", "stats.json")))
    assert not gst["gate"]["pass"] and os.path.exists(run("arc", "grid_masks.jpg"))
    assert not os.path.exists(run("arc", "moge_request.json")) and not os.path.exists(run("arc", "vace_request.json"))
    # warp K source (default): the aligned key forward-warped (the fake point renderer's sparse depth leaves most
    # pixels invalid: plumbing only here; tests above check the warp itself)
    ctx.args.gate = 0
    vse_s2.run_steps(ctx, run, ["arc_render"])
    wst = json.load(open(run("arc", "stats.json")))
    assert wst["k_source"] == "warp" and {"cov_mean_seen_rows", "cov_mean_q0_rows", "warp"} <= set(wst["per_frame"][1])
    vreq = vm.read_request(run("arc", "vace_request.json"), "vace")
    assert vreq["keyframe"].endswith(os.path.join("key", "keyframe_aligned.png"))
    assert np.array_equal(np.asarray(Image.open(run("arc", "rgb_anchor", "00000.png"))),
                          np.asarray(Image.open(run("key", "keyframe_aligned.png"))))
    for k in (1, 33):                                                # every warp-valid pixel of the VACE base (K and
        ok = np.asarray(Image.open(run("arc", "wvalid", f"{k:05d}.png"))) > 0   # the B ring) comes from the warp
        assert np.array_equal(np.asarray(Image.open(run("arc", "rgb_anchor", f"{k:05d}.png")))[ok],
                              np.asarray(Image.open(run("arc", "rgb_warp", f"{k:05d}.png")))[ok])
    # anchor K source (the rest of the chain: the toy renderer gives it kept pixels): coverage over the rows seen at
    # K0, both coverages reported
    ctx.args.k_source = "anchor"
    os.remove(run("arc", "moge_request.json"))
    out = vse_s2.run_steps(ctx, run, ["arc_render"])
    assert km["key_depth"]["cg_px"] > 0 and km["S_key_voxels"] > 0 and km["q0"]["q0"] > 0
    assert km["anchor"]["locked_color"] == km["q0"]["q0"]
    st = torch.load(run("key", "state.pt"), weights_only=False)
    assert int((st["extras"]["s2_lock_id"] > 0).sum()) == int((st["extras"]["vse_locked_color"] |
                                                               st["extras"]["vse_locked_geom"]).sum())
    astats = json.load(open(run("arc", "stats.json")))
    assert astats["frames"] == 81 and astats["per_frame"][0]["K"] == 1.0 and "g_share_in_band" in astats
    assert astats["k_source"] == "anchor" and astats["seen_rows_at_key"] > 0
    vreq = vm.read_request(run("arc", "vace_request.json"), "vace")
    assert vreq["hole"] == "depth" and vreq["accepted"] == [0] + list(range(1, 62, 4)) and vreq["kept"] == 65
    assert np.asarray(Image.open(run("arc", "mask", "00000.png"))).max() == 0          # frame 0 kept
    # fake VACE: the anchored render, shifted inside the generate mask
    os.makedirs(run("vace", "frames"))
    for k in range(81):
        im = np.asarray(Image.open(run("arc", "rgb_anchor", f"{k:05d}.png"))).astype(np.float32)
        m = np.asarray(Image.open(run("arc", "mask", f"{k:05d}.png")))[..., None] >= 128
        Image.fromarray(np.clip(np.where(m, im * 0.8 + 20, im + 1), 0, 255).astype(np.uint8)).save(
            run("vace", "frames", f"{k:05d}.png"))
    json.dump({"fake": True}, open(run("vace", "stats.json"), "w"))
    areq = vm.read_request(run("arc", "moge_request.json"), "moge")
    assert len(areq["items"]) == 2 * 16

    def arc_depth_of(it):
        k = int(os.path.basename(it["out"])[2:7])
        D0 = np.load(run("arc", "D0", f"{k:05d}.npy")).astype(np.float32)
        return D0 / 4.0
    fake_moge(areq, arc_depth_of)
    vse_s2.run_steps(ctx, run, ["arc_fit", "eval"])
    fm = json.load(open(run("arc_fit", "metrics.json")))
    assert fm["locked_rows_check"]["all_equal"] and fm["locked_rows_check"]["same_ids"]
    for k in fm["accepted"]:                                         # every K pixel of a target is the anchored render
        cls = np.asarray(Image.open(run("arc", "cls", f"{k:05d}.png"))) == vm.K_CLS
        tg = np.asarray(Image.open(run("arc_fit", "targets", f"{k:05d}.png")))
        an = np.asarray(Image.open(run("arc", "rgb_anchor", f"{k:05d}.png")))
        assert np.array_equal(tg[cls], an[cls]), k
    assert "per_frame" in fm["arc_depth"] and all("k_in_generate_mask_share_of_K" in p for p in fm["frames"])
    assert len(fm["accepted"]) == 16 and fm["fit"]["iterations"] == 8
    m = json.load(open(run("metrics.json")))
    assert set(m["pass"]) == {"vace_kept_psnr_ge_30", "key_drop_le_0.3", "locked_rows_bit_identical", "seam_le_1.0",
                              "g_share_in_band", "unchanged_outliers_excess_le_3pct", "floater_mass_excess_le_1pct"}
    assert m["pass"]["locked_rows_bit_identical"] and m["vace_kept_psnr_db"] > 40      # fake VACE: +1/255 on kept px
    assert m["vace_kept_psnr_frames"] == [1, 64] and m["vace_kept_psnr_frame0_db"] is not None
    assert "latent0_channel_generate_share" in astats
    assert len(m["seam_ratio_accepted"]) == 16
    for name, ncols in (("grid_arc.jpg", len(vse_s2.ARC_TITLES)), ("grid_views.jpg", len(vse_s2.VIEW_TITLES)),
                        (os.path.join("arc", "grid_masks.jpg"), len(vse_s2.MASK_TITLES)),
                        (os.path.join("key", "grid_key.jpg"), 8),
                        (os.path.join("arc_fit", "grid_targets.jpg"), 9), (os.path.join("key", "key_depth.jpg"), 9)):
        assert name in grids and grids[name][0] >= 5 and len(grids[name][1]) == ncols, name
    assert json.load(open(run("timing.json"))).keys() >= {"key_prep", "key", "arc_render", "arc_fit", "eval"}
    # resumable: everything done -> nothing runs
    assert vse_s2.run_steps(ctx, run, list(vse_s2.STEPS)) == {}
    a_f = Namespace(**vars(ctx.args))
    a_f.arc_iters = 9
    assert vse_s2.stale_step(run, a_f)[0] == "arc_fit"
    a_f.arc_iters, a_f.pass_seam = ctx.args.arc_iters, 2.0
    assert vse_s2.stale_step(run, a_f)[0] == "eval"
    os.remove(run("args", "eval.json"))                              # an unrecorded finished step is stale too
    assert vse_s2.stale_step(run, ctx.args)[0] == "eval"
    assert vse_s2.invalidate_stale(run, ctx.args)[0] == "eval" and not os.path.exists(run("metrics.json"))
    assert os.path.exists(run("arc_fit", "metrics.json"))
    vse_s2.write_step_args(run, ctx.args, "eval")
    json.dump({"restored": True}, open(run("metrics.json"), "w"))
    # a model state round trip keeps every row and extra
    g, anc, st2 = vse_s2.load_state(ctx, run("arc_fit", "state.pt"))
    assert g._xyz.shape[0] == st2["tensors"]["_xyz"].shape[0]
    assert torch.equal(g.extras["vse_locked_geom"].cpu(), st2["extras"]["vse_locked_geom"])
    born_saved = st2["extras"]["vse_born_it"]
    assert bool((born_saved >= 0).any())                             # the saved fit had newborns (seeds / children)
    assert not bool((anc.born_it >= 0).any())                        # loaded: all mature (BORN_EARLIER or -1)
    assert torch.equal(anc.born_it.cpu()[born_saved < 0], born_saved[born_saved < 0])
    # a rerun step deletes the done-files after its own
    gone = vse_s2.invalidate_after(run, "arc_render")
    assert set(gone) == {"vace/stats.json", "moge_arc/done.json", "arc_fit/metrics.json", "metrics.json"}
    assert os.path.exists(run("arc", "moge_request.json")) and os.path.exists(run("key", "metrics.json"))


@needs_model
def test_stale_step_growth_flags_added_later(tmp_path):
    """Records made before the growth flags existed (S2 runs of 2026-11-26) are not stale under their defaults
    (intersection compare + LEGACY_FLAGS), and a non-default growth flag on such a record still makes the key stale."""
    import vse_s2
    run = vse_s2.Run(str(tmp_path))
    p = ArgumentParser()
    vse_s2.add_args(p)
    args = p.parse_args(["key", "--run", str(tmp_path)])
    for c in vse_s2.STEPS:
        os.makedirs(os.path.dirname(run(vse_s2.DONE[c])), exist_ok=True)
        open(run(vse_s2.DONE[c]), "w").write("{}")
        vse_s2.write_step_args(run, args, c)
    rec = json.load(open(run("args", "key.json")))
    assert set(vse_s2.GROWTH_DEFAULTS) <= set(rec)
    json.dump({k: v for k, v in rec.items() if k not in vse_s2.GROWTH_DEFAULTS}, open(run("args", "key.json"), "w"))
    assert vse_s2.stale_step(run, args) == (None, {})
    assert vse_s2.stale_step(run, Namespace(**{**vars(args), "some_new_flag": 1})) == (None, {})
    assert vse_s2.stale_step(run, Namespace(**{**vars(args), "birth_ratio_max": 5.0})) == \
        ("key", {"birth_ratio_max": [0.0, 5.0]})
    assert vse_s2.stale_step(run, Namespace(**{**vars(args), "key_iters": args.key_iters + 1}))[0] == "key"
