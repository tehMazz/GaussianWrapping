"""CPU tests of VSE S3 (docs/vse/VSE_PLAN.md section 6, row S3; gaussian_wrapping/vse_s3.py): the multi-source warp
(two sources: z-buffer, priority, union, seen map), the geometry-driven targets (backward-sampled edited colour of
seen pixels, --seen_colour; forward splat, the dense edit depth (a target that magnifies the edit) and the d0 target
depth with the edit depth inside S, --cov_depth), the
chained-arc start rule, the replay-drop table, the L_gen weights of seen B / G pixels, the L_fs violation / probe
alpha metrics, the diag arm names, the robust COLMAP loader (beags/vse_io.py), vace_edit.py pixels with several
requests (one load), and a CPU dry run of both S3 stages (fan: fan_render -> fake VACE / MoGe -> fan_fit -> fan_eval ->
diag; chain: chain_render -> fake VACE / MoGe -> chain_fit -> chain_eval) on the toy scene of tests/test_vse.py with a
fake renderer, on top of a vse_s2 dry run, with resume and flag checks, then the same with --cov_depth d0
--seen_colour edited --k_colour warp in a second run dir.

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider -rs gaussian_wrapping/tests/test_vse_s3.py
"""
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

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.insert(0, str(GW / "tests"))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from beags import vse_masks as vm  # noqa: E402

try:
    from scene.gaussian_model import GaussianModel
    import vse_s3
except Exception:  # qwenedit env, or simple_knn without the cuda/gcc modules
    GaussianModel = None
    vse_s3 = None

needs_model = pytest.mark.skipif(GaussianModel is None, reason="GaussianModel / vse_s3 not importable (GW env only)")


# ====================================================================== multi-source warp
def _look_at(C, target, up=(0.0, 0.0, 1.0)):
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
    """Textured ground z = 0 + an occluder square at z = h (|x|, |y| <= half) -> rgb, z-depth, world points, occ."""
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


def _cam_at(deg, r=2.2, h=2.6, shift=0.0):
    a = math.radians(deg)
    C = np.array([r * math.sin(a) + shift, -r * math.cos(a), h])
    return _pinhole(_look_at(C, [shift, 0, 0]))


def test_combine_sources_zbuffer_priority_union():
    """Pure selection rule: z-buffer first (a nearer valid splat wins over a higher-priority one behind it), then
    priority among the splats on the nearest surface, union of the valid sets, -1 where none is valid."""
    H, W = 2, 3
    inf = float("inf")
    r0, r1 = torch.zeros(3, H, W), torch.ones(3, H, W)
    v0 = torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    v1 = torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.bool)
    z0 = torch.tensor([[2.0, 2.0, 2.0], [1.0, inf, inf]])
    z1 = torch.tensor([[2.005, 1.0, inf], [3.0, 1.0, inf]])
    rgb, valid, src = vm.combine_sources([r0, r1], [v0, v1], [z0, z1], z_tol_rel=0.01)
    # (0,0): both on the same surface (within 1%) -> priority 0; (0,1): source 1 is nearer -> 1 (source 0 occluded);
    # (0,2): only 0; (1,0): 0 nearer; (1,1): only 1; (1,2): none
    assert src.tolist() == [[0, 1, 0], [0, 1, -1]]
    assert valid.tolist() == [[True, True, True], [True, True, False]]
    assert float(rgb[:, 0, 1].min()) == 1.0 and float(rgb[:, 0, 0].max()) == 0.0 and float(rgb[:, 1, 2].abs().max()) == 0
    # an invalid splat never occludes: source 1 nearer at (0,2) but invalid there
    z1b = z1.clone()
    z1b[0, 2] = 0.5
    _, _, src_b = vm.combine_sources([r0, r1], [v0, v1], [z0, z1b])
    assert int(src_b[0, 2]) == 0
    with pytest.raises(ValueError):
        vm.combine_sources([], [], [])


def test_warp_multi_two_sources_priority_occlusion():
    """Two real sources (the key at 0 deg, a second view at 28 deg) into a target at 14 deg (+ a side shift): one
    source = warp_key exactly; with both, the key's colour wins wherever the key is valid, the second source fills
    what only it sees (disocclusions of the key behind the occluder), every chosen pixel has the right colour, no
    pixel hidden from both is valid, and the seen map is the OR of the two backward tests."""
    key, other, tgt = _cam_at(0.0), _cam_at(28.0), _cam_at(14.0, shift=0.15)
    Ik, Dk, _, _ = _raycast(key)
    Io, Do, _, _ = _raycast(other)
    It, Dt, Xt, occ_t = _raycast(tgt)
    A = torch.ones_like(Dt)
    tint = torch.tensor([0.0, 0.0, 0.3]).view(3, 1, 1)             # the second source is tinted: colour tells who won
    sk = {"rgb": Ik, "D": Dk, "view": key, "name": "K0"}
    so = {"rgb": (Io + tint).clamp(0, 1), "D": Do, "view": other, "name": "arc/28"}
    rgb1, val1, inf1 = vm.warp_key(Ik, Dk, key, Dt, A, tgt)
    rgbm, valm, srcm, infm = vm.warp_multi([sk], Dt, A, tgt)
    assert torch.equal(val1, valm) and torch.equal(rgb1, rgbm) and bool((srcm[valm] == 0).all())
    rgb, valid, src, info = vm.warp_multi([sk, so], Dt, A, tgt)
    _, vo, _ = vm.warp_key(so["rgb"], Do, other, Dt, A, tgt)
    assert torch.equal(valid, val1 | vo)                                       # union
    assert bool((src[val1] == 0).all())                                         # key priority where the key is valid
    only_o = vo & ~val1
    assert int(only_o.sum()) > 30 and bool((src[only_o] == 1).all())           # the second source fills the rest
    assert float((rgb - It).abs()[:, src == 0].mean()) < 0.01
    assert float((rgb - (It + tint).clamp(0, 1)).abs()[:, src == 1].mean()) < 0.02
    # occlusion: target pixels whose surface point is hidden from BOTH sources (behind the occluder) are never valid
    hidden = torch.ones_like(valid)
    for v, Ds in ((key, Dk), (other, Do)):
        u, vv, z = vm._project_cont(v, Xt.reshape(-1, 3))
        u, vv, z = u.view(Dt.shape), vv.view(Dt.shape), z.view(Dt.shape)
        inside = (u >= 0) & (u < v.W) & (vv >= 0) & (vv < v.H)
        ds = Ds[torch.floor(vv).long().clamp(0, v.H - 1), torch.floor(u).long().clamp(0, v.W - 1)]
        hidden &= ~inside | (ds < z * (1 - 0.05))
    assert int(hidden.sum()) > 20 and not bool((valid & vm.erode(hidden, 1)).any())
    # seen map: OR of the per-source backward tests, a superset of valid
    _, _, _, m1 = vm.warp_key(Ik, Dk, key, Dt, A, tgt, return_maps=True)
    _, _, _, m2 = vm.warp_key(so["rgb"], Do, other, Dt, A, tgt, return_maps=True)
    assert torch.equal(info["seen_map"], m1["seen"] | m2["seen"]) and bool((info["seen_map"] | ~valid).all())
    assert info["chosen_share"]["K0"] > info["chosen_share"]["arc/28"] > 0
    # priority order: the other source first -> it wins on the pixels both see validly
    _, _, src2, _ = vm.warp_multi([sk, so], Dt, A, tgt, order=[1, 0])
    assert bool((src2[vo] == 1).all())


def test_gen_weight_map_seen():
    cls = torch.tensor([[vm.K_CLS, vm.B_CLS, vm.B_CLS, vm.G_CLS, vm.G_CLS, vm.G_CLS]], dtype=torch.int8)
    seen = torch.tensor([[1, 1, 0, 1, 0, 0]], dtype=torch.bool)
    U = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    D_hat = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0]])
    w_s2 = vm.gen_weight_map(cls, seen, U, D_hat, w_b=0.25, w_k=0.25, w_seen=None)
    assert torch.allclose(w_s2, torch.tensor([[0.25, 0.25, 0.25, 0.4, 0.5, 1.0]]))      # the S2 weights
    w = vm.gen_weight_map(cls, seen, U, D_hat, w_b=0.25, w_k=0.25, w_seen=0.0)
    assert torch.allclose(w, torch.tensor([[0.25, 0.0, 0.25, 0.0, 0.5, 1.0]]))         # seen B / G -> 0, K kept
    assert torch.allclose(vm.gen_weight_map(cls), torch.tensor([[0.25, 0.25, 0.25, 1.0, 1.0, 1.0]]))
    # --seen_colour edited: the seen B / G pixels carry an edited image's colour -> w_k (w_seen applies to none)
    we = vm.gen_weight_map(cls, seen, U, D_hat, w_b=0.25, w_k=0.3, w_seen=0.0, seen_colour="edited")
    assert torch.allclose(we, torch.tensor([[0.3, 0.3, 0.25, 0.3, 0.5, 1.0]]))
    assert torch.equal(vm.gen_weight_map(cls, seen, U, D_hat, w_seen=0.0, seen_colour="anchor"), w)
    with pytest.raises(ValueError):
        vm.gen_weight_map(cls, seen, seen_colour="vace")


def test_backward_sample_seen_colour():
    """--seen_colour edited (vse_masks.backward_sample / warp_multi(seen_colour=True)): a target camera much closer to
    the scene than the key magnifies the key's splats, so many pixels the key SEES are rejected by the forward warp
    (stretched); the backward sample still gives them the key's colour of that point (the true scene colour), seen =
    warp_key's seen map, 0 where unseen. Two sources: the first in priority order that sees a pixel gives its colour
    (seen_src); the warp's own outputs do not change with seen_colour."""
    key, tgt = _cam_at(0.0), _cam_at(10.0, r=1.0, h=1.2, shift=0.1)
    Ik, Dk, _, _ = _raycast(key)
    It, Dt, _, _ = _raycast(tgt)
    A = torch.ones_like(Dt)
    rgb_s, seen = vm.backward_sample(Ik, Dk, key, Dt, tgt)
    rgb_w, valid, info, mp = vm.warp_key(Ik, Dk, key, Dt, A, tgt, return_maps=True)
    assert torch.equal(seen, mp["seen"]) and torch.equal(rgb_s, mp["rgb_seen"])
    assert float(rgb_s[:, ~seen].abs().max()) == 0.0 and bool((valid & ~seen).sum() == 0)
    assert torch.equal(rgb_s[:, valid], rgb_w[:, valid])                       # K colour = the same sample
    rejected = seen & ~valid
    assert info["stretched"] > 0.05 and int(rejected.sum()) > 200              # seen, but the warp said no
    assert float((rgb_s - It).abs()[:, rejected].mean()) < 0.02                # ... and the sample is the right colour
    assert float((rgb_s - It).abs()[:, seen].mean()) < 0.02
    # valid_src: a source pixel left out is never sampled
    vs = torch.ones_like(Dk, dtype=torch.bool)
    vs[:, : Dk.shape[1] // 2] = False
    _, seen_h = vm.backward_sample(Ik, Dk, key, Dt, tgt, valid_src=vs)
    assert bool((seen_h & ~seen).sum() == 0) and int(seen_h.sum()) < int(seen.sum())
    # two sources: priority decides who colours a pixel both see; the other fills what only it sees
    other = _cam_at(28.0)
    Io, Do, _, _ = _raycast(other)
    tint = torch.tensor([0.0, 0.0, 0.3]).view(3, 1, 1)
    sk = {"rgb": Ik, "D": Dk, "view": key, "name": "K0"}
    so = {"rgb": (Io + tint).clamp(0, 1), "D": Do, "view": other, "name": "arc/28"}
    tgt2 = _cam_at(14.0, shift=0.15)
    It2, Dt2, _, _ = _raycast(tgt2)
    A2 = torch.ones_like(Dt2)
    plain = vm.warp_multi([sk, so], Dt2, A2, tgt2)
    rgb, valid2, src, inf2 = vm.warp_multi([sk, so], Dt2, A2, tgt2, seen_colour=True)
    assert torch.equal(rgb, plain[0]) and torch.equal(valid2, plain[1]) and torch.equal(src, plain[2])
    assert torch.equal(inf2["seen_map"], plain[3]["seen_map"])
    s_k = vm.backward_sample(Ik, Dk, key, Dt2, tgt2)[1]
    s_o = vm.backward_sample(so["rgb"], Do, other, Dt2, tgt2)[1]
    ss = inf2["seen_src"]
    assert bool((ss[s_k] == 0).all()) and bool((ss[s_o & ~s_k] == 1).all()) and bool((ss[~(s_k | s_o)] == -1).all())
    assert int((s_o & ~s_k).sum()) > 30
    assert float((inf2["seen_rgb"] - It2).abs()[:, ss == 0].mean()) < 0.02
    assert float((inf2["seen_rgb"] - (It2 + tint).clamp(0, 1)).abs()[:, ss == 1].mean()) < 0.03
    _, _, _, inf3 = vm.warp_multi([sk, so], Dt2, A2, tgt2, order=[1, 0], seen_colour=True)
    assert bool((inf3["seen_src"][s_o] == 1).all())                            # the other source first


def test_forward_depth_and_d0_target_depth():
    """--cov_depth d0 on a synthetic edit: the ORIGINAL scene is the textured ground alone, the edit ADDS a floating
    square (z = 0.6). The key source depth is D0 off the edit and the edit depth (the stand-in for D_key on Cg) on the
    square. In the target, D0 (the original's depth) knows nothing of the square, so a warp tested against D0 rejects
    every square pixel; edit_target_depth puts the key's edited points (forward_depth) in place of D0 inside the
    frame's S mask, and the same warp then keeps the square (K) with its edited colour, while outside the S mask the
    depth stays D0 bit for bit. A splat behind D0 (removed material) is not used; no S mask / no edits = D0."""
    key, tgt = _cam_at(0.0), _cam_at(14.0, shift=0.15)
    Ik_e, Dk_e, _, occ_k = _raycast(key)                    # edited scene at the key (the edited key image + depth)
    _, Dk_0, _, _ = _raycast(key, half=-1.0)                # original scene: ground only
    It_e, Dt_e, _, occ_t = _raycast(tgt)
    _, Dt_0, _, _ = _raycast(tgt, half=-1.0)
    A0 = torch.ones_like(Dt_0)
    # forward_depth = warp_key's z-buffer
    zf = vm.forward_depth(Dk_e, key, tgt)
    _, _, _, mp = vm.warp_key(Ik_e, Dk_e, key, Dt_e, A0, tgt, return_maps=True)
    assert torch.equal(zf, mp["z"])
    edit = occ_k                                            # the key pixels whose depth is the edit depth
    D_src = torch.where(edit, Dk_e, Dk_0)
    s_mask = vm.dilate(occ_t, 3)                            # stand-in for S.ray_mask: rays through the edit
    D, A, used = vm.edit_target_depth(Dt_0, A0, s_mask, [(D_src, key, edit)], tgt)
    core = vm.erode(occ_t, 2)
    assert int(core.sum()) > 50 and bool(used[core].all()) and not bool((used & ~s_mask).any())
    assert float(((D - Dt_e).abs() / Dt_e)[core].max()) < 0.02                # the edited surface, from the key
    assert torch.equal(D[~s_mask], Dt_0[~s_mask]) and torch.equal(A[~used], A0[~used])
    assert bool((A[used] == 1).all())
    _, v_d0, _ = vm.warp_key(Ik_e, D_src, key, Dt_0, A0, tgt)             # tested against D0 alone
    rgb, v_ed, _ = vm.warp_key(Ik_e, D_src, key, D, A, tgt)               # tested against the d0 target depth
    assert not bool(v_d0[core].any())
    assert float(v_ed[core].float().mean()) > 0.9
    assert float((rgb - It_e).abs()[:, core & v_ed].mean()) < 0.02
    # the ground away from the square: K either way, same colour (outside S nothing changed)
    far = ~vm.dilate(occ_t, 12)
    assert torch.equal(v_d0[far], v_ed[far])
    # a splat BEHIND D0 (material removed) keeps D0; no S mask or no edits -> D0
    D_b, _, used_b = vm.edit_target_depth(Dt_0, A0, s_mask, [(torch.where(edit, Dk_0 * 1.2, Dk_0), key, edit)], tgt)
    assert not bool(used_b.any()) and torch.equal(D_b, Dt_0)
    for sm, ed in ((None, [(D_src, key, edit)]), (s_mask, []), (s_mask, [(D_src, key, None)])):
        D_n, A_n, u_n = vm.edit_target_depth(Dt_0, A0, sm, ed, tgt)
        assert torch.equal(D_n, Dt_0) and torch.equal(A_n, A0) and not bool(u_n.any())
    # a target that MAGNIFIES the edit (the regime of --seen_colour edited): one splat per key point
    # (forward_depth) leaves most square pixels empty, and at D0 there (the ground HIDDEN behind the square, which the
    # key sees beside the square: parallax) they would be K / seen with the ground colour. The dense edit depth
    # (forward_depth_dense: same-surface cells rasterized) covers the square with its true depth, and no core pixel is
    # K or seen with a wrong colour; with the raster capped (cap_px 1: every magnified cell left out) the core pixels
    # the footprints miss are holes (D = 0, A = 0: neither K nor seen, so G), never D0
    src = {"rgb": Ik_e, "D": D_src, "view": key, "name": "K0"}
    for tgt_m in (_cam_at(10.0, r=1.0, h=1.2, shift=0.1), _cam_at(5.0, r=0.8, h=1.0)):
        It_m, Dt_m, _, occ_m = _raycast(tgt_m)
        _, Dm_0, _, _ = _raycast(tgt_m, half=-1.0)
        Am = torch.ones_like(Dm_0)
        sm_m = vm.dilate(occ_m, 3)
        core_m = vm.erode(occ_m, 2)
        assert int(core_m.sum()) > 500
        zs = vm.forward_depth(D_src, key, tgt_m, valid_src=edit)
        assert float(torch.isfinite(zs)[core_m].float().mean()) < 0.5         # the sparse splat: mostly holes
        zd = vm.forward_depth_dense(D_src, key, tgt_m, valid_src=edit)
        assert bool(torch.isfinite(zd)[core_m].all())
        assert float(((zd - Dt_m).abs() / Dt_m)[core_m].median()) < 1e-4      # planar cells: exact depth
        for cap in (8, 1):
            D_m, A_m, used_m = vm.edit_target_depth(Dm_0, Am, sm_m, [(D_src, key, edit)], tgt_m, cap_px=cap)
            hole = (D_m <= 0) & (Dm_0 > 0)
            assert not bool((hole & ~sm_m).any()) and not bool((hole & used_m).any())
            assert bool((A_m[hole] == 0).all()) and torch.equal(D_m[~sm_m], Dm_0[~sm_m])
            if cap == 8:
                assert float(used_m[core_m].float().mean()) > 0.9
                rel = ((D_m - Dt_m).abs() / Dt_m)[core_m & used_m]          # footprints (constant depth) at the
                assert float(rel.quantile(0.95)) < 0.02 and float(rel.max()) < 0.06    # core's edge: a few %
            else:
                assert bool((used_m | hole)[core_m].all())                    # never D0 on the square
            rgb_m, v_m, _, inf_m = vm.warp_multi([src], D_m, A_m, tgt_m, seen_colour=True)
            seen_m = inf_m["seen_map"]
            e_k = (rgb_m - It_m).abs().max(0).values
            e_s = (inf_m["seen_rgb"] - It_m).abs().max(0).values
            assert not bool((core_m & v_m & (e_k >= 0.05)).any())
            assert not bool((core_m & seen_m & (e_s >= 0.05)).any())
            assert not bool(((v_m | seen_m) & hole).any())
            if cap == 8:
                assert float(seen_m[core_m].float().mean()) > 0.95


# ====================================================================== pure S3 helpers
@needs_model
def test_chain_start_rule():
    shares = {61: 0.4, 57: 0.55, 53: 0.65, 49: 0.9, 1: 0.99}
    calls = []

    def k_share_of(k):
        calls.append(k)
        return shares.get(k, 0.0)
    start, tried = vse_s3.chain_start([1, 49, 53, 57, 61], k_share_of, 0.6)
    assert start == 53 and calls == [61, 57, 53] and tried == {61: 0.4, 57: 0.55, 53: 0.65}   # last frame first
    assert vse_s3.chain_start([61], lambda k: 0.6, 0.6)[0] == 61                          # >= (inclusive)
    assert vse_s3.chain_start([1, 5], lambda k: 0.1, 0.6) == (None, {5: 0.1, 1: 0.1})


@needs_model
def test_replay_table():
    def e(arc, psnr_all, psnr_k, n=1000, own="x"):
        return {"arc": arc, "se_all": n * 10 ** (-psnr_all / 10), "n_all": n, "se_K": n * 10 ** (-psnr_k / 10),
                "n_K": n, "own_fit": own}
    ref = {"K0": e("K0", 38.5, 38.5), "h/1": e("H+", 30.0, 35.0), "h/5": e("H+", 30.0, 35.0), "u/1": e("U", 28.0, 33.0)}
    now = {"K0": e("K0", 38.2, 38.2), "h/1": e("H+", 29.0, 34.0), "h/5": e("H+", 30.0, 35.0)}
    rt = vse_s3.replay_table(ref, now, 0.5)
    assert abs(rt["per_arc"]["K0"]["drop_db"] - 0.3) < 1e-9
    assert abs(rt["per_target"]["h/1"]["drop_db"] - 1.0) < 1e-9 and abs(rt["per_target"]["h/5"]["drop_db"]) < 1e-9
    # pooled over the arc's targets (MSE sums), not the mean of the dB drops
    pooled = 10 * math.log10(0.5 * (10 ** 0.1 + 1))                  # 0.53 dB, not the mean drop 0.5
    assert abs(rt["per_arc"]["H+"]["drop_db"] - pooled) < 1e-9
    assert abs(rt["per_arc"]["H+"]["max_target_drop_db"] - 1.0) < 1e-9
    assert rt["missing"] == ["u/1"] and "U" not in rt["per_arc"]                         # not scored
    assert not rt["pass"] and abs(rt["max_arc_drop_db"] - pooled) < 1e-9               # 0.53 > 0.5
    assert vse_s3.replay_table(ref, now, 0.6)["pass"]
    now["h/5"] = e("H+", 29.0, 35.0)
    rt2 = vse_s3.replay_table(ref, now, 0.5)
    assert not rt2["pass"] and abs(rt2["per_arc"]["H+"]["drop_db"] - 1.0) < 1e-9
    assert abs(rt2["per_arc"]["H+"]["drop_K_db"] - 10 * math.log10(0.5 * (10 ** 0.1 + 1))) < 1e-9


@needs_model
def test_lfs_violations_and_probe_alpha():
    D0 = torch.full((4, 5), 4.0)
    A0 = torch.ones(4, 5)
    D = D0.clone()
    D[0, 0] = 4.0 - 0.081                 # in front by more than tau_add (0.08)
    D[0, 1] = 4.0 - 0.079                 # in front, within tau_add
    D[1, 0] = 4.0 * 1.011                 # behind by more than 1%
    D[1, 1] = 4.0 * 1.009
    D[2, 0] = 0.0                         # hole
    A0[3, 0] = 0.3                        # not teacher-valid
    D[3, 0] = 1.0
    sm = torch.zeros(4, 5, dtype=torch.bool)
    sm[3, 4] = True
    D[3, 4] = 1.0                         # inside S: exempt
    c = vse_s3.lfs_violations(D, D0, A0, sm)
    assert c == {"valid": 18, "with_depth": 17, "front": 1, "behind": 1, "hole": 1}
    A = torch.full((4, 5), 0.5)
    A0p = torch.full((4, 5), 0.5)
    A[0, :2] = 0.6                        # +0.10 > margin 0.05
    A[1, 0] = 0.54                        # within margin
    ae, share = vse_s3.probe_alpha_stats(A, A0p)
    assert abs(share - 2 / 20) < 1e-9 and abs(ae - 2 * 0.05 / 20) < 1e-6


@needs_model
def test_diag_arm_names():
    def kw(arm):
        d = vse_s3.diag_arm(arm)
        return d["k_colour"], d["w_seen"], d["guard"], d["anchor_colour"], d["seeds"], d["mv0"], d["seed"], d["warmup"]
    assert kw("s2") == ("warp", None, False, False, True, False, None, 0)              # S2's fit, no guard
    assert kw("warp_seen0") == ("warp", 0.0, True, True, True, False, None, 0)
    assert kw("render_seen0.1")[:2] == ("render", 0.1) and kw("render")[:2] == ("render", None)
    assert kw("render_seen0+old") == ("render", 0.0, False, False, True, False, None, 0)  # the fan fit before review
    assert kw("render_seen0+noseed+mv0") == ("render", 0.0, True, True, False, True, None, 0)
    assert kw("s2+seed1")[-2] == 1 and kw("render_seen0+warm200")[-1] == 200
    for arm in vse_s3.DIAG_ARMS.split(","):
        vse_s3.diag_arm(arm)
    for bad in ("warp_seen", "blur_seen0", "x", "s2+nope", "render+seedx", "render+warm0"):
        with pytest.raises(ValueError):
            vse_s3.diag_arm(bad)


@needs_model
def test_replay_table_scores_trained_pixels():
    """With W > 0 records the pass is on the trained pixels; weight-0 pixels (VACE colour no fit trains) neither
    hide a K regression nor fake a drop. Old records (no se_W) keep the all-pixel score."""
    def e(arc, p_all, p_k, p_w, n=1000):
        return {"arc": arc, "se_all": n * 10 ** (-p_all / 10), "n_all": n, "se_K": n * 10 ** (-p_k / 10), "n_K": n,
                "se_W": n * 10 ** (-p_w / 10), "n_W": n}
    ref = {"K0": e("K0", 38.5, 38.5, 38.5), "h/1": e("H+", 26.6, 45.0, 30.0)}
    now = {"K0": e("K0", 38.4, 38.4, 38.4), "h/1": e("H+", 26.5, 42.0, 29.0)}   # all px hide the 1 dB W drop
    rt = vse_s3.replay_table(ref, now, 0.5)
    assert rt["per_arc"]["H+"]["scored_on"] == "W>0" and abs(rt["per_arc"]["H+"]["drop_db"] - 1.0) < 1e-9
    assert abs(rt["per_arc"]["H+"]["drop_all_db"] - 0.1) < 1e-9 and not rt["pass"]
    old = {k: {kk: vv for kk, vv in v.items() if kk not in ("se_W", "n_W")} for k, v in ref.items()}
    rt_old = vse_s3.replay_table(old, now, 0.5)
    assert rt_old["per_arc"]["H+"]["scored_on"] == "all" and rt_old["pass"]


@needs_model
def test_loao_scores_g_pixels_only():
    """LOAO scores read G pixels only (W > 0, not K): a wrong K pixel (the warped key leaks there) or a weight-0 pixel
    changes nothing; a wrong G pixel does. Depth: median |D - D_hat| / D_hat on D_mask, a hole counts as 1; pooled
    PSNR from summed errors, SSIM weighted by G pixels, the raw errors not dumped."""
    H, W = 24, 32
    torch.manual_seed(0)
    tgt = torch.rand(3, H, W)
    K = torch.zeros(H, W, dtype=torch.bool)
    K[:, :10] = True
    Wm = torch.ones(H, W)
    Wm[:, 28:] = 0.0                                                    # weight-0 (seen) pixels
    Dh = torch.full((H, W), 2.0)
    dmask = ~K & (Wm > 0)
    t = {"name": "arc_U/33", "rgb": tgt.half(), "W": Wm, "K": K, "D_hat": Dh, "D_mask": dmask}
    tg = t["rgb"].float()
    rgb = tg.clone()
    rgb[:, K] = 1 - rgb[:, K]                                           # K and weight-0 pixels wrong, G exact
    rgb[:, :, 28:] = 0.0
    D = Dh * 1.1
    D[0, 12] = 0.0                                                      # one hole on D_mask
    s = vse_s3.loao_frame_scores(rgb, D, t)
    assert s["frame"] == 33 and s["G_px"] == int((~K & (Wm > 0)).sum()) and s["psnr_G"] > 100
    assert abs(s["depth_rel_err_median"] - 0.1) < 1e-5 and abs(s["depth_hole_share"] - 1 / s["D_px"]) < 1e-9
    assert s["ssim_G"] > 0.5                                            # the map's window also sees the wrong K / w0 px
    assert abs(float(vse_s3.ssim_map(tg, tg).mean()) - 1.0) < 1e-5
    rgb2 = rgb.clone()
    rgb2[:, 5:15, 12:20] = 0.5                                          # wrong G pixels
    s2_ = vse_s3.loao_frame_scores(rgb2, D, t)
    assert s2_["psnr_G"] < 40 and s2_["ssim_G"] < s["ssim_G"]
    p = vse_s3.loao_pool([s, s2_])
    assert abs(p["psnr_G"] - vse_s3.psnr_from(s["se_G"] + s2_["se_G"], s["n_G"] + s2_["n_G"])) < 1e-9
    assert abs(p["ssim_G"] - (s["ssim_G"] + s2_["ssim_G"]) / 2) < 1e-6 and p["D_px"] == 2 * s["D_px"]
    assert len(p["per_frame"]) == 2 and all("_err" not in f for f in p["per_frame"])
    json.dumps(p)                                                       # dumpable (no tensors)
    no_d = vse_s3.loao_frame_scores(rgb, D, {**t, "D_hat": None, "D_mask": None})
    assert no_d["depth_rel_err_median"] is None and no_d["D_px"] == 0


@needs_model
def test_free_space_teacher_seed_filter_and_guard():
    """A K0-like teacher at z = 4 (alpha 1): a point 0.5 in front of its surface is in its free space (dropped as a
    seed, vetoed as a newborn), one on the surface / behind it is not; rows from before the fit on the surface are kept
    out of the standard prune, rows elsewhere are not."""
    from beags import vse_geom as vg
    import make_camera_path as mcp
    W, H = 32, 24
    w2c = mcp.look_at_w2c(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
    v = vg.View.from_w2c(w2c, 1.0, 0.8, W, H)
    D = torch.full((H, W), 4.0)
    A = torch.ones(H, W)
    D[:, :4] = 0.0                                        # an uncovered strip: no evidence there
    A[:, :4] = 0.2
    t = vse_s3.teacher_of(v, D, A, "K0")
    ray = vg.pixel_rays(v)
    d, o = ray
    pts = torch.stack([o + d[12, 16] * 3.5, o + d[12, 16] * 4.0, o + d[12, 16] * 5.0, o + d[12, 1] * 1.0])
    assert vse_s3.front_of_teachers(pts, [t], 0.08).tolist() == [1, 0, 0, 0]
    sd = {"xyz": pts, "rgb": torch.zeros(4, 3), "spacing": torch.ones(4)}
    kept, dropped = vse_s3.filter_seeds(sd, [t], 0.08)
    assert dropped == 1 and kept["xyz"].shape[0] == 3 and vse_s3.filter_seeds(sd, [], 0.08)[1] == 0
    assert vse_s3.on_teacher_surface(pts, t, 0.08).tolist() == [False, True, False, False]

    class G_:
        _xyz = pts.clone()

    class Anc:
        born_it = torch.tensor([0, -1, -2, 5])           # row 0 seeded in this fit, 1-2 from before, 3 a child
        locked_geom = torch.tensor([False, False, False, False])
    guard = vse_s3.FreeSpaceGuard([t], [t], 0.08)
    std = torch.tensor([True, True, True, True])
    assert guard.filter_standard(G_, Anc, std).tolist() == [True, False, True, True]   # the surface row stays
    assert guard.extra_veto(G_, Anc).tolist() == [True, False, False, False]           # the newborn in front
    Anc.locked_geom = torch.tensor([True, False, False, False])
    assert guard.extra_veto(G_, Anc).tolist() == [False, False, False, False]          # locked rows never
    assert guard.counts["std_prune_protected"] == 1 and guard.counts["newborn_veto_candidates"] == 1


@needs_model
def test_extent_veto_needle():
    """X1: two training views look down +z at a wall z = 4 (alpha 1). A needle whose centre sits ON the wall and whose
    long axis points at the cameras (s = 0.3 along z) reaches 0.6 in front at 2 sigma: the extent veto prunes it, the
    centre veto (k = 0, the old rule) does not. Not vetoed: the same needle geometry-locked, a disc lying in the wall,
    a teacher-accepted original row, a row inside S, a needle seen by one view only (>= 2 views). A densify child that
    inherited vg_base_front (vg_orig_id 0) is vetoed. Off (sigma 0 / no train views): no extent veto, as before."""
    from beags import vse_geom as vg
    import make_camera_path as mcp
    W, H = 32, 24
    views = []
    for x in (0.0, 0.3):
        w2c = mcp.look_at_w2c(np.array([x, 0.0, 0.0]), np.array([x, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
        views.append(vg.View.from_w2c(w2c, 1.0, 0.8, W, H))
    D = torch.full((H, W), 4.0)
    A = torch.ones(H, W)
    d0m = [vg.minpool_depth(D, 5)] * 2
    a0 = [A] * 2
    ident = torch.tensor([1.0, 0.0, 0.0, 0.0])
    needle = torch.tensor([0.001, 0.01, 0.3])               # long axis = local z = world z (identity rotation)
    disc = torch.tensor([0.2, 0.2, 0.001])                  # flat in z: lies in the wall
    #       0 needle  1 locked needle  2 disc  3 base-front orig  4 needle in S  5 child w/ inherited base_front
    #       6 needle seen by view 0 only (its front tip at x = -1.6, z = 3.4 is outside view 1)
    xyz = torch.tensor([[0.1, 0.0, 4.0], [0.1, 0.1, 4.0], [0.1, 0.0, 4.0], [0.1, -0.1, 4.0], [0.6, 0.0, 4.0],
                        [0.1, 0.05, 4.0], [-1.6, 0.0, 4.0]])
    scal = torch.stack([needle, needle, disc, needle, needle, needle, needle])
    rot = ident.expand(7, 4).clone()
    n_pts = vg.extent_points(xyz, scal, rot, 2.0)
    assert n_pts.shape == (7, 5, 3) and torch.allclose(n_pts[0, -1], torch.tensor([0.1, 0.0, 3.4]))
    assert vg.extent_front_counts(xyz, scal, rot, views, d0m, a0, k=0.0).tolist() == \
        vg.front_counts(xyz, views, d0m, a0).tolist() == [0] * 7       # centres on the wall: the old rule sees nothing
    cnt = vg.extent_front_counts(xyz, scal, rot, views, d0m, a0, k=2.0)
    assert cnt.tolist() == [2, 2, 0, 2, 2, 2, 1]

    S = vg.SupportGrid(torch.ones(2, 2, 2, dtype=torch.bool), torch.tensor([0.5, -0.1, 3.9]), 0.1)

    class G_:
        _xyz = xyz.clone()
        _rotation = rot.clone()
        get_scaling = scal.clone()
        extras = {"vg_base_front": torch.tensor([False, False, False, True, False, True, False]),
                  "vg_orig_id": torch.tensor([0, 5, 6, 7, 8, 0, 0])}

    class Anc:
        born_it = torch.tensor([300, -1, -1, -1, -1, 400, 500])
        locked_geom = torch.tensor([False, True, False, False, False, False, False])

    guard = vse_s3.FreeSpaceGuard([], [], 0.08, train=(views, d0m, a0, None), support=S, extent_sigma=2.0,
                                  extent_views=2, extent_final=True)
    want = [True, False, False, False, False, True, False]
    assert guard.extent_mask(G_, Anc).tolist() == want
    assert guard.extra_veto(G_, Anc).tolist() == want and guard.counts["extent_veto_candidates"] == 2
    assert guard.final_mask(G_, Anc).tolist() == want
    assert vse_s3.FreeSpaceGuard([], [], 0.08, train=(views, d0m, a0, None), support=S, extent_sigma=2.0,
                                 extent_views=2).final_mask(G_, Anc) is None                  # extent_final off
    for off in (vse_s3.FreeSpaceGuard([], [], 0.08), vse_s3.FreeSpaceGuard([], [], 0.08, train=(views, d0m, a0, None),
                                                                           extent_sigma=0.0)):
        assert off.extra_veto(G_, Anc) is None and off.final_mask(G_, Anc) is None
        assert "extent_veto_candidates" not in off.counts                       # stats as before when off
    # an S mask on the teacher pixels the needle covers removes the evidence (pixels outside S only)
    sm = [torch.ones(H, W, dtype=torch.bool)] * 2
    assert vg.extent_front_counts(xyz, scal, rot, views, d0m, a0, sm, k=2.0).tolist() == [0] * 7


def _wall_views(xs, W=32, H=24):
    """Cameras at (x, 0, 0) looking down +z (camera z = world z), as test_extent_veto_needle."""
    from beags import vse_geom as vg
    import make_camera_path as mcp
    return [vg.View.from_w2c(mcp.look_at_w2c(np.array([x, 0.0, 0.0]), np.array([x, 0.0, 1.0]),
                                             np.array([0.0, 1.0, 0.0])), 1.0, 0.8, W, H) for x in xs]


def _snow_depth(view, snow_z=3.7, half=0.5, wall=4.0, bump=None):
    """Depth of a wall z = 4 with a snow slab z = snow_z over |x| <= half; bump = (x0, half_w, z): a thin spike in
    front (what the anchor has but an edited view does not show)."""
    from beags import vse_geom as vg
    d, o = vg.pixel_rays(view)
    Xs = o + d * snow_z
    D = torch.where(Xs[..., 0].abs() <= half, torch.full_like(Xs[..., 0], snow_z), torch.full_like(Xs[..., 0], wall))
    if bump is not None:
        x0, hw, zb = bump
        Xb = o + d * zb
        D = torch.where((Xb[..., 0] - x0).abs() <= hw, torch.full_like(D, zb), D)
    return D


def test_edit_aware_depth():
    """--x1_teacher edit: D0 is a wall at z = 4; the edit (key + anchor) adds a snow slab at z = 3.7 over |x| <= 0.5.
    Where the key sees the anchor's snow the teacher drops to 3.7; a spike only the anchor has (z = 3.0, the key shows
    the snow there) stays at D0; D0 = 0 pixels stay 0; the teacher is never deeper than D0; no edited view = D0."""
    from beags import vse_geom as vg
    train, key = _wall_views([0.3, 0.0])
    D0 = torch.full((train.H, train.W), 4.0)
    D0[:, :2] = 0.0                                                     # teacher-invalid strip
    Da = _snow_depth(train, bump=(0.2, 0.15, 3.0))
    Dk = _snow_depth(key)
    Dt, seen = vg.edit_aware_depth(train, D0, Da, [key], [Dk], 0.02)
    snow = (Da == 3.7) & (D0 > 0)
    spike = Da == 3.0
    assert bool(spike.any()) and bool(snow.any())
    assert bool(seen[snow].all()) and torch.all(Dt[snow] == 3.7)      # (the wall the key sees is seen too: Dt 4)
    assert not bool(seen[spike].any()) and torch.all(Dt[spike] == 4.0) and torch.all(Dt[:, :2] == 0.0)
    assert torch.all(Dt <= D0) and torch.equal(Dt[~snow], D0[~snow])
    Dt0, seen0 = vg.edit_aware_depth(train, D0, Da, [], [], 0.02)
    assert torch.equal(Dt0, D0) and not bool(seen0.any())
    # the anchor deeper than D0 where the key sees it (an edit that removes material): D0 stays (min)
    Dt2, _ = vg.edit_aware_depth(train, torch.full_like(D0, 3.5), Da, [key], [Dk], 0.02)
    assert torch.all(Dt2 <= 3.5)


@needs_model
def test_extent_veto_edit_teacher_spares_seen_snow():
    """X1 with the edit-aware teacher: a snow disc at z = 3.7 (in front of D0 = 4, on the surface the key shows) is
    vetoed under the D0 teacher but spared under the edit teacher; a needle standing on the snow (2-sigma tip at 3.1)
    is vetoed under both. train_ref counts what D0 would have flagged."""
    from beags import vse_geom as vg
    views = _wall_views([0.0, 0.3])
    key = _wall_views([0.15])[0]
    H, W = views[0].H, views[0].W
    D0 = torch.full((H, W), 4.0)
    A = torch.ones(H, W)
    Dk = _snow_depth(key)
    Dts = [vg.edit_aware_depth(v, D0, _snow_depth(v), [key], [Dk], 0.02)[0] for v in views]
    ref = (views, [vg.minpool_depth(D0, 5)] * 2, [A] * 2, None)
    edit = (views, [vg.minpool_depth(d, 5) for d in Dts], [A] * 2, None)
    ident = torch.tensor([1.0, 0.0, 0.0, 0.0])
    xyz = torch.tensor([[0.1, 0.0, 3.7], [0.1, 0.05, 3.7]])
    scal = torch.stack([torch.tensor([0.2, 0.2, 0.001]), torch.tensor([0.001, 0.01, 0.3])])
    rot = ident.expand(2, 4).clone()
    assert vg.extent_front_counts(xyz, scal, rot, *ref[:3], k=2.0).tolist() == [2, 2]
    assert vg.extent_front_counts(xyz, scal, rot, *edit[:3], k=2.0).tolist() == [0, 2]

    class G_:
        _xyz = xyz.clone()
        _rotation = rot.clone()
        get_scaling = scal.clone()
        extras = {}

    class Anc:
        born_it = torch.tensor([300, 300])
        locked_geom = torch.tensor([False, False])

    g_d0 = vse_s3.FreeSpaceGuard([], [], 0.08, train=ref, extent_sigma=2.0, extent_views=2)
    assert g_d0.extent_mask(G_, Anc).tolist() == [True, True]
    g_ed = vse_s3.FreeSpaceGuard([], [], 0.08, train=edit, extent_sigma=2.0, extent_views=2, train_ref=ref,
                                 train_info={"seen_share": 0.5})
    assert g_ed.extra_veto(G_, Anc).tolist() == [False, True]
    assert g_ed.counts["extent_veto_candidates"] == 1 and g_ed.counts["extent_veto_candidates_d0_teacher"] == 2
    assert g_ed.counts["x1_teacher"] == {"seen_share": 0.5}
    assert "extent_veto_candidates_d0_teacher" not in g_d0.counts
    # --x1_key_mass: a row the key needs (K0 blend mass >= the bar) is exempt; no vis rasterizer = no exemption
    g_km = vse_s3.FreeSpaceGuard([], [], 0.08, train=ref, extent_sigma=2.0, extent_views=2,
                                 key_mass=lambda g: torch.tensor([0.1, 3.0]), key_mass_min=1.0)
    assert g_km.extent_mask(G_, Anc).tolist() == [True, False] and g_km.counts["x1_key_mass_exempt"] == 1
    g_na = vse_s3.FreeSpaceGuard([], [], 0.08, train=ref, extent_sigma=2.0, extent_views=2,
                                 key_mass=lambda g: None, key_mass_min=1.0)
    assert g_na.extent_mask(G_, Anc).tolist() == [True, True] and g_na.counts["x1_key_mass_unavailable"] == 1


@needs_model
def test_extent_veto_prunes_in_fit_and_after_fit(monkeypatch):
    """X1 through the real prune paths on a GaussianModel + AnchorState (CPU): vse_s1.prune_step with the guard as hook
    spares the born needle inside the newborn grace and prunes it after (guard_veto_pruned counts the rows removed);
    run_fit's post-fit X1 prune (stub _fit) removes a needle that appeared after the last prune, rows_end follows,
    the fit trace gets an after_extent_final entry, and the geometry-locked needle stays bit-identical."""
    import test_vse as tv
    import vse_s1
    from beags import vse_geom as vg
    from beags.vse_anchor import AnchorState
    import make_camera_path as mcp
    W, H = 32, 24
    views = [vg.View.from_w2c(mcp.look_at_w2c(np.array([x, 0.0, 0.0]), np.array([x, 0.0, 1.0]),
                                              np.array([0.0, 1.0, 0.0])), 1.0, 0.8, W, H) for x in (0.0, 0.3)]
    d0m, a0 = [vg.minpool_depth(torch.full((H, W), 4.0), 5)] * 2, [torch.ones(H, W)] * 2
    g = tv.make_model(4)
    needle, disc = torch.tensor([0.001, 0.01, 0.3]), torch.tensor([0.2, 0.2, 0.001])
    #       0 born needle  1 locked needle  2 disc in the wall  3 original row, a disc (stretched into a needle later)
    with torch.no_grad():
        g._xyz.copy_(torch.tensor([[0.1, 0.0, 4.0], [0.1, 0.1, 4.0], [0.1, 0.0, 4.0], [0.1, -0.1, 4.0]]))
        g._scaling.copy_(torch.log(torch.stack([needle, needle, disc, disc])))
        g._rotation.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(4, 4))
        g._opacity.fill_(2.0)                                      # no standard prune
    g.register_extra("vg_base_front", torch.zeros(4, dtype=torch.bool), "parent")
    g.register_extra("vg_base_prune", torch.zeros(4, dtype=torch.bool), "parent")
    g.register_extra("vg_orig_id", torch.tensor([0, 2, 3, 4]), "parent")
    anc = AnchorState(g, iteration=-1)
    anc.born_it[0] = 300
    lockm = torch.tensor([False, True, False, False])
    anc.lock(lockm, color=True, geom=True)
    ref = {a: getattr(g, a).detach()[1].clone() for a in ("_xyz", "_scaling", "_rotation", "_opacity",
                                                            "_features_dc")}
    S = vg.SupportGrid(torch.ones(2, 2, 2, dtype=torch.bool), torch.tensor([0.5, -0.1, 3.9]), 0.1)
    guard = vse_s3.FreeSpaceGuard([], [], 0.08, train=(views, d0m, a0, None), support=S, extent_sigma=2.0,
                                  extent_views=2, extent_final=True)
    ctx = SimpleNamespace(extent=100.0, args=SimpleNamespace(tau_add=0.08))
    assert vse_s1.prune_step(ctx, g, anc, False, None, 350, 200, hook=guard) == (0, 0)      # newborn grace
    assert g._xyz.shape[0] == 4 and guard.counts["extent_veto_candidates"] == 1
    assert guard.counts["guard_veto_pruned"] == 0
    assert vse_s1.prune_step(ctx, g, anc, False, None, 600, 200, hook=guard) == (0, 1)      # past the grace
    assert g._xyz.shape[0] == 3 and guard.counts["guard_veto_pruned"] == 1
    anc.assert_locked_intact()

    def fake_fit(ctx, g, anc, *a, **k):                     # the repair iterations stretch row 3 into a needle
        with torch.no_grad():
            g._scaling[2] = torch.log(needle)
        return {"iterations": 10, "rows_end": int(g._xyz.shape[0]), "trace": [{"it": 10, "final": True, "n": 3}]}
    monkeypatch.setattr(vse_s3, "_fit", fake_fit)
    st = vse_s3.run_fit(ctx, g, anc, [], 10, None, "[t]", S, diag=lambda g: {"n": int(g._xyz.shape[0])},
                        prune_hook=guard)
    assert st["free_space_guard"]["extent_final_pruned"] == 1 and st["rows_end"] == 2 == g._xyz.shape[0]
    assert [t.get("n") for t in st["trace"]] == [3, 3, 2] and st["trace"][-1]["after_extent_final"]
    assert st["trace"][-1]["extent_final_pruned"] == 1 and st["trace"][-2]["final"]
    lg = anc.locked_geom
    assert int(lg.sum()) == 1
    for a, v in ref.items():
        assert torch.equal(getattr(g, a).detach()[lg][0], v), a
    anc.assert_locked_intact()
    assert g.extras["vg_orig_id"].tolist() == [2, 3]                       # the locked needle and the disc remain


@needs_model
def test_stale_step_new_flags_and_chain_keeps_fan(tmp_path):
    """A flag added to the code after the outputs were made is not a change; a real change of a fan_fit flag
    invalidates the fan outputs from a fan job, but the chain job (check_args:chain) stops with the diff instead."""
    run = __import__("vse_s2").Run(str(tmp_path))
    p = ArgumentParser()
    vse_s3.add_args(p)
    args = p.parse_args(["fan", "--run", str(tmp_path), "--extent_veto_sigma", "2"])     # an X1 run
    for c in ("fan_render", "fan_fit", "fan_eval"):
        for f in vse_s3.DONE[c]:
            os.makedirs(os.path.dirname(run(f)), exist_ok=True)
            open(run(f), "w").write("{}")
        vse_s3.write_step_args(run, args, c)
    a_new = Namespace(**vars(args), some_new_flag=1)
    assert vse_s3.stale_step(run, a_new) == (None, {})
    # target semantics (--cov_depth / --seen_colour): owned by both render steps, not by the fits; a fan_render record
    # from before the flags means today's targets, so only a non-default value is a change (from fan_render on)
    rec = json.load(open(run("args", "fan_render.json")))
    assert rec["cov_depth"] == "fitted" and rec["seen_colour"] == "anchor"
    assert not set(vse_s3.TARGET_FLAGS) & set(vse_s3.step_args(args, "fan_fit"))
    assert set(vse_s3.TARGET_FLAGS) <= set(vse_s3.step_args(args, "chain_render"))
    for k in vse_s3.TARGET_FLAGS:
        rec.pop(k)
    json.dump(rec, open(run("args", "fan_render.json"), "w"))
    assert vse_s3.stale_step(run, args) == (None, {})
    geo = Namespace(**{**vars(args), "cov_depth": "d0", "seen_colour": "edited"})
    assert vse_s3.stale_step(run, geo) == ("fan_render", {"cov_depth": ["fitted", "d0"],
                                                          "seen_colour": ["anchor", "edited"]})
    with pytest.raises(SystemExit):                                       # the chain job never reruns the fan
        vse_s3.invalidate_stale(run, geo, keep=vse_s3.FAN_NODES)
    vse_s3.write_step_args(run, args, "fan_render")
    # a fan_fit record from before X1 (no extent_veto_sigma) is stale under the X1 default (LEGACY_FLAGS), not
    # under --extent_veto_sigma 0
    rec = json.load(open(run("args", "fan_fit.json")))
    rec.pop("extent_veto_sigma")
    json.dump(rec, open(run("args", "fan_fit.json"), "w"))
    assert vse_s3.stale_step(run, args) == ("fan_fit", {"extent_veto_sigma": [0.0, 2.0]})
    with pytest.raises(SystemExit):
        vse_s3.invalidate_stale(run, args, keep=vse_s3.FAN_NODES)            # the chain job stops with the diff
    assert vse_s3.stale_step(run, Namespace(**{**vars(args), "extent_veto_sigma": 0.0})) == (None, {})
    # X1 off (the default since 2026-11-27): its sub-flags are not recorded, so they never make a step stale
    off = p.parse_args(["fan", "--run", str(tmp_path)])
    assert off.extent_veto_sigma == 0.0 and "x1_teacher" not in vse_s3.step_args(off, "fan_fit")
    assert "x1_teacher" in vse_s3.step_args(args, "fan_fit")
    assert vse_s3.stale_step(run, Namespace(**{**vars(off), "x1_teacher": "d0", "x1_key_mass": 3.0})) == (None, {})
    # an eval record from before the edit-aware L_fs bar (no pass_lfs_teacher) is stale under the new default
    vse_s3.write_step_args(run, off, "fan_fit")
    rec = json.load(open(run("args", "fan_eval.json")))
    rec.pop("pass_lfs_teacher")
    json.dump(rec, open(run("args", "fan_eval.json"), "w"))
    assert vse_s3.stale_step(run, off) == ("fan_eval", {"pass_lfs_teacher": ["d0", "edit"]})
    vse_s3.write_step_args(run, args, "fan_eval")
    vse_s3.write_step_args(run, args, "fan_fit")
    a_chg = Namespace(**vars(args))
    a_chg.w_seen = 0.1
    assert vse_s3.stale_step(run, a_chg)[0] == "fan_fit"
    with pytest.raises(SystemExit):
        vse_s3.invalidate_stale(run, a_chg, keep=vse_s3.FAN_NODES)
    assert os.path.exists(run("fan_fit", "metrics.json"))                 # not deleted by the chain job
    assert vse_s3.keep_nodes(["chain_render"]) == vse_s3.FAN_NODES and vse_s3.keep_nodes(["fan_fit", "diag"]) == ()
    vse_s3.invalidate_stale(run, a_chg)
    assert not os.path.exists(run("fan_fit", "metrics.json")) and not os.path.exists(run("metrics_fan.json"))


@needs_model
def test_stale_step_warp_flags(tmp_path):
    """--warp_targets (fan_fit's) / --warp_eval (fan_eval's and chain_eval's): off (the defaults) none of them is
    recorded, so a default run's records are as before and the sub-flags change nothing while off; turning one on
    over a record made without it is a change of the step that owns it (LEGACY_FLAGS), from a fan job it reruns from
    there, the chain job stops with the diff; once on, a sub-flag change is a change of fan_fit; turning one OFF over
    a record made with it is a change too (LEGACY_FLAGS filled into the args), the chain job stops (it never fits C1
    without warp targets on a fan fitted with them)."""
    run = __import__("vse_s2").Run(str(tmp_path))
    p = ArgumentParser()
    vse_s3.add_args(p)
    off = p.parse_args(["fan", "--run", str(tmp_path)])
    assert (off.warp_targets, off.warp_stride, off.w_warp, off.p_warp, off.warp_min_cov, off.warp_seen,
            off.warp_eval) == ("", 4, 0.25, 0.2, 0.05, 0, 0)
    for c in vse_s3.STEPS:
        assert not set(vse_s3.WARP_FLAGS + ("warp_eval",)) & set(vse_s3.step_args(off, c)), c
    for c in ("fan_render", "fan_fit", "fan_eval", "chain_render", "chain_fit", "chain_eval"):
        for f in vse_s3.DONE[c]:
            os.makedirs(os.path.dirname(run(f)), exist_ok=True)
            open(run(f), "w").write("{}")
        vse_s3.write_step_args(run, off, c)
    assert vse_s3.stale_step(run, off) == (None, {})
    sub = Namespace(**{**vars(off), "warp_stride": 2, "w_warp": 0.5, "p_warp": 0.4, "warp_seen": 1})
    assert vse_s3.stale_step(run, sub) == (None, {})                     # sub-flags while off: nothing
    on = Namespace(**{**vars(off), "warp_targets": "train"})
    rec = vse_s3.step_args(on, "fan_fit")
    assert {k: rec[k] for k in vse_s3.WARP_FLAGS} == {"warp_targets": "train", "warp_stride": 4, "w_warp": 0.25,
                                                       "p_warp": 0.2, "warp_min_cov": 0.05, "warp_seen": 0}
    assert not set(vse_s3.WARP_FLAGS) & set(vse_s3.step_args(on, "chain_fit"))   # fan_fit owns them
    assert vse_s3.stale_step(run, on) == ("fan_fit", {"warp_targets": ["", "train"]})
    with pytest.raises(SystemExit):                                       # the chain job never reruns the fan
        vse_s3.invalidate_stale(run, on, keep=vse_s3.FAN_NODES)
    assert os.path.exists(run("fan_fit", "metrics.json"))
    vse_s3.write_step_args(run, on, "fan_fit")                            # a fan fit made with warp targets
    # --warp_targets runs the eval's warp_eval block whatever --warp_eval says: recorded as its effective value 1
    assert vse_s3.step_args(on, "fan_eval")["warp_eval"] == 1 and vse_s3.step_args(on, "chain_eval")["warp_eval"] == 1
    assert vse_s3.stale_step(run, on) == ("fan_eval", {"warp_eval": [0, 1]})
    assert vse_s3.stale_step(run, Namespace(**{**vars(on), "w_warp": 0.5})) == ("fan_fit", {"w_warp": [0.25, 0.5]})
    assert "warp_targets" not in vse_s3.step_args(off, "fan_fit")         # off: still not recorded ...
    assert vse_s3.stale_step(run, off) == ("fan_fit", {"warp_targets": ["train", ""]})   # ... but off over on: stale
    with pytest.raises(SystemExit, match="warp_targets"):                 # the chain job (no EXTRA) stops
        vse_s3.invalidate_stale(run, off, keep=vse_s3.FAN_NODES)
    assert os.path.exists(run("fan_fit", "metrics.json")) and os.path.exists(run("metrics_chain.json"))
    # off over on with off's sub-flags changed too: the diff names only the switch (sub-flags are not filled in)
    assert vse_s3.stale_step(run, sub) == ("fan_fit", {"warp_targets": ["train", ""]})
    rec = json.load(open(run("args", "fan_fit.json")))
    assert rec["warp_targets"] == "train"
    # --warp_eval 1 over an eval record without it: the eval reruns (fan job), the chain job stops at fan_eval
    ev = Namespace(**{**vars(on), "warp_eval": 1})
    assert vse_s3.step_args(ev, "fan_eval")["warp_eval"] == 1 and vse_s3.step_args(ev, "chain_eval")["warp_eval"] == 1
    assert vse_s3.stale_step(run, ev) == ("fan_eval", {"warp_eval": [0, 1]})
    with pytest.raises(SystemExit):
        vse_s3.invalidate_stale(run, ev, keep=vse_s3.FAN_NODES)
    vse_s3.invalidate_stale(run, ev)
    assert not os.path.exists(run("metrics_fan.json")) and os.path.exists(run("fan_fit", "metrics.json"))
    open(run("metrics_fan.json"), "w").write("{}")                       # fan_eval rerun with warp_eval
    vse_s3.write_step_args(run, ev, "fan_eval")
    assert vse_s3.stale_step(run, ev) == ("chain_eval", {"warp_eval": [0, 1]})   # its own record, its own rerun
    # --warp_eval 0 over eval records made with 1, warp targets still on: the same eval, no change
    vse_s3.write_step_args(run, ev, "chain_eval")
    assert vse_s3.stale_step(run, ev) == (None, {}) and vse_s3.stale_step(run, on) == (None, {})
    # both off over records made with both on: fan_fit (the first stale step) names the switch
    assert vse_s3.stale_step(run, off) == ("fan_fit", {"warp_targets": ["train", ""]})
    # --warp_eval 0 over eval records made with --warp_eval 1 (warp targets off): stale at fan_eval, the chain job
    # stops; once fan_eval is rerun, chain_eval is
    eo = Namespace(**{**vars(off), "warp_eval": 1})
    for c in ("fan_fit", "fan_eval", "chain_eval"):
        vse_s3.write_step_args(run, eo, c)
    assert vse_s3.stale_step(run, eo) == (None, {})
    assert vse_s3.stale_step(run, off) == ("fan_eval", {"warp_eval": [1, 0]})
    with pytest.raises(SystemExit, match="warp_eval"):
        vse_s3.invalidate_stale(run, off, keep=vse_s3.FAN_NODES)
    vse_s3.write_step_args(run, off, "fan_eval")
    assert vse_s3.stale_step(run, off) == ("chain_eval", {"warp_eval": [1, 0]})
    vse_s3.write_step_args(run, on, "fan_fit")
    assert vse_s3.stale_step(run, off) == ("fan_fit", {"warp_targets": ["train", ""]})
    vse_s3.invalidate_stale(run, off)                                     # the fan job: reruns from fan_fit
    assert not os.path.exists(run("fan_fit", "metrics.json")) and not os.path.exists(run("metrics_chain.json"))
    # X1 sub-flags are not filled into the args: an X1 record against X1 off differs only in the switch
    x1 = Namespace(**{**vars(off), "extent_veto_sigma": 2.0, "x1_teacher": "edit"})
    vse_s3.write_step_args(run, x1, "fan_fit")
    for f in vse_s3.DONE["fan_fit"]:
        os.makedirs(os.path.dirname(run(f)), exist_ok=True)
        open(run(f), "w").write("{}")
    assert vse_s3.stale_step(run, off) == ("fan_fit", {"extent_veto_sigma": [2.0, 0.0]})


@needs_model
def test_parse_cmds_order():
    assert vse_s3.parse_cmds("chain") == ["chain_render", "chain_fit", "chain_eval", "diag"]
    assert vse_s3.parse_cmds("fan_fit,fan_eval,diag") == ["fan_fit", "fan_eval", "diag"]
    with pytest.raises(SystemExit):
        vse_s3.parse_cmds("fan_eval,fan_fit")                       # a step before the step it needs
    with pytest.raises(SystemExit):
        vse_s3.parse_cmds("nope")


def test_slurm_script_parses():
    sh = ROOT / "slurm" / "vse_s3.sh"
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    txt = sh.read_text()
    assert "--account=IscrC_P2R-GS" in txt and "--qos=boost_qos_dbg" in txt and "--time=00:30:00" in txt
    assert "logs/%x_%j.out" in txt and "--dependency=afterok:" in txt


# ====================================================================== vace_edit.py pixels: several requests
# ====================================================================== warp targets (--warp_targets, rung 2)
_EDIT_TINT = torch.tensor([0.0, 0.0, 0.25]).view(3, 1, 1)          # the synthetic "edit": a blue tint


def _gw_cam(deg, name, r=2.2, h=2.6, shift=0.0, W=96, H=72, f=80.0):
    """A fake GW camera (the fields vse_geom.View.from_camera reads) at the _cam_at pose."""
    a = math.radians(deg)
    w2c = _look_at([r * math.sin(a) + shift, -r * math.cos(a), h], [shift, 0, 0])
    return SimpleNamespace(R=w2c[:3, :3].T.copy(), T=w2c[:3, 3].copy(), FoVx=2 * math.atan(W / (2 * f)),
                           FoVy=2 * math.atan(H / (2 * f)), image_width=W, image_height=H, image_name=name,
                           original_image=torch.zeros(3, H, W))


@needs_model
def test_exclude_dropped():
    """The chain fit's replay K-drop masks leave E: a source named in drop loses those pixels as a colour source (its
    other pixels and the other sources stay); None / {} change nothing; the count is of pixels valid before."""
    v = torch.zeros(4, 5, dtype=torch.bool)
    v[:, :3] = True
    src = [{"name": "key/K0", "valid": v.clone()}, {"name": "arc_H+/05", "valid": v.clone()}]
    assert vse_s3.exclude_dropped(src, None) == 0 and vse_s3.exclude_dropped(src, {}) == 0
    assert all(torch.equal(s["valid"], v) for s in src)
    m = torch.zeros(4, 5, dtype=torch.bool)
    m[0, 1:] = True                                                 # 2 valid + 2 invalid pixels
    assert vse_s3.exclude_dropped(src, {"arc_H+/05": m, "arc_U/09": m}) == 2
    assert torch.equal(src[0]["valid"], v) and torch.equal(src[1]["valid"], v & ~m)
    assert not bool((src[1]["valid"] & m).any())


@needs_model
def test_warp_targets_builder(monkeypatch):
    """--warp_targets: on the synthetic warp scene (textured ground + occluder; E = an edited key + a second edited
    view, the edit a blue tint) a warp target is exactly vse_coverage's C_E / warped colour on the camera's D0: covered
    pixels get the warped (edited) colour (W = 1), every other pixel the anchor render (W = 0), the target weight
    w_warp (so it scales L1 and D-SSIM alike in vse_s1.fit); no D_hat; the
    camera is a copy (the shared training camera keeps its image); held-out cameras are never used (warp_cams
    refuses them); a camera covered below min_cov (here: no D0) gets none; --warp_seen 1 adds the seen-only pixels
    with the backward-sampled edited colour; the group shares of warp_groups."""
    import vse_coverage as vc
    import vse_s1
    from beags import vse_geom as vg
    monkeypatch.setattr(vse_s1, "DEV", "cpu")

    def scene(cam):
        rgb, D, _, _ = _raycast(vg.View.from_camera(cam))
        return rgb, D
    key, other = _gw_cam(0.0, "key/K0"), _gw_cam(28.0, "arc_H+/05")
    sources = []
    for cam, arc in ((key, "K0"), (other, "H+")):
        rgb, D = scene(cam)
        v = vg.View.from_camera(cam)
        valid = torch.ones_like(D, dtype=torch.bool)
        if arc != "K0":
            valid[:10] = False                                      # stored weight 0 there: no colour source
        sources.append({"rgb": (rgb + _EDIT_TINT).clamp(0, 1), "D": D, "view": v, "valid": valid,
                        "name": cam.image_name, "arc": arc, "centre": v.centre.numpy()})
    degs = [-40, -20, -10, 5, 12, 20, 35, 50, 70, 90]
    train = [_gw_cam(d, f"train/{i:02d}") for i, d in enumerate(degs)]
    train.append(_gw_cam(10.0, "train/mag", r=1.0, h=1.2, shift=0.1))   # magnifies E: seen-only pixels
    held = train[::4]
    hn = {c.image_name for c in held}
    prior = [c for c in train if c.image_name not in hn]
    T = vg.TeacherCache()
    for c in train:
        _, D0 = scene(c)
        if c.image_name == "train/05":
            D0 = torch.zeros_like(D0)                               # no D0: nothing to cover -> no target
        T.entries[c.image_name] = {"D0": D0, "A0": torch.ones_like(D0).half(), "kind": "train", "meta": {}}
        T.cams[c.image_name] = c
    ctx = SimpleNamespace(train=train, held=held, prior_cams=prior, teacher=T)
    cams = vse_s3.warp_cams(ctx, 1)
    assert [c.image_name for c in cams] == [c.image_name for c in prior]
    assert not {c.image_name for c in cams} & {c.image_name for c in held}
    assert [c.image_name for c in vse_s3.warp_cams(ctx, 2)] == [c.image_name for c in prior[::2]]
    with pytest.raises(ValueError):                                 # a held-out camera among the pool: refused
        vse_s3.warp_cams(SimpleNamespace(train=train, held=held, prior_cams=train), 1)
    with pytest.raises(ValueError):
        vse_s3.warp_cams(ctx, 0)
    anchor = {c.image_name: scene(c)[0] * 0.9 for c in train}       # the anchor model's render (unedited, darker)
    ca = vc.coverage_args(None)
    w = 0.25
    imgs0 = {c.image_name: c.original_image.clone() for c in train}
    tg, info = vse_s3.build_warp_targets(ctx, sources, cams, lambda c: anchor[c.image_name], "key/K0", ca, w, 0.05)
    assert info["cameras"] == len(cams) and info["skipped_low_coverage"] == ["train/05"]
    assert len(tg) == len(cams) - 1 and not info["per_camera"]["train/05"]["used"]
    assert all(c.original_image.equal(imgs0[c.image_name]) for c in train)      # shared cameras untouched
    by = {t["name"]: t for t in tg}
    n_cov = 0
    for cam in cams:
        if cam.image_name == "train/05":
            continue
        t = by[f"warp/{cam.image_name}"]
        assert (t["kind"], t["group"], t["arc"]) == ("warp", "warp", "warp") and t["D_hat"] is None
        assert t["D_mask"] is None and t["U"] is None and t["cam"] is not cam
        assert t["cam"].image_name == cam.image_name and torch.equal(t["cam"].original_image, t["rgb"].float())
        D0 = T.entries[cam.image_name]["D0"]
        rgb_w, C, _, _, _ = vc.coverage_at(sources, D0, vg.View.from_camera(cam), "key/K0", ca)
        C = C & (D0 > 0)
        assert torch.equal(t["K"], C) and torch.equal(t["W"] > 0, C) and t["weight"] == w
        assert bool((t["W"][C] == 1).all()) and bool((t["W"][~C] == 0).all())
        r = t["rgb"].float()
        assert float((r - rgb_w).abs()[:, C].amax().nan_to_num(0) if int(C.sum()) else 0) <= 1e-3   # warped edit
        assert float((r - anchor[cam.image_name]).abs()[:, ~C].amax()) <= 1e-3           # the anchor render
        gt = (scene(cam)[0] + _EDIT_TINT).clamp(0, 1)
        if int(C.sum()):
            assert float((r - gt).abs()[:, C].mean()) < 0.02                # ... which is the edited scene
        sh = info["per_camera"][cam.image_name]["covered_share"]
        assert abs(sh - int(C.sum()) / int((D0 > 0).sum())) < 1e-9
        n_cov += int(C.sum())
    assert n_cov > 1000
    json.dumps(info)
    assert vse_s3.build_warp_targets(ctx, sources, cams, lambda c: anchor[c.image_name], "key/K0", ca, w,
                                     0.999)[0] == []                       # min_cov above every share: none
    # --warp_seen 1: the magnifying camera has seen-only pixels; they take the backward-sampled edited colour at w
    mag = [c for c in cams if c.image_name == "train/mag"]
    tgs, infs = vse_s3.build_warp_targets(ctx, sources, mag, lambda c: anchor[c.image_name], "key/K0", ca, w, 0.05,
                                          seen=True)
    t, t0 = tgs[0], by["warp/train/mag"]
    D0 = T.entries["train/mag"]["D0"]
    _, C, seen, _, inf = vc.coverage_at(sources, D0, vg.View.from_camera(mag[0]), "key/K0", ca, seen_colour=True)
    so = seen & ~C & (D0 > 0)
    assert int(so.sum()) > 100 and infs["per_camera"]["train/mag"]["seen_only_share"] > 0
    assert torch.equal(t["W"] > 0, C | so) and torch.equal(t["K"], C) and bool((t["W"][so] == 1).all())
    assert t["weight"] == w
    assert float((t["rgb"].float() - inf["seen_rgb"]).abs()[:, so].max()) <= 1e-3
    gt = (scene(mag[0])[0] + _EDIT_TINT).clamp(0, 1)
    assert float((t["rgb"].float() - gt).abs()[:, so].mean()) < 0.03
    assert torch.equal(t["rgb"][:, C], t0["rgb"][:, C]) and bool((t0["W"][so] == 0).all())
    # group shares: the other groups keep their proportions in 1 - p_warp
    gs = vse_s3.warp_groups(SimpleNamespace(p_warp=0.2), {"current": 0.6, "replay": 0.4})
    assert set(gs) == {"current", "replay", "warp"} and abs(gs["warp"] - 0.2) < 1e-12
    assert abs(gs["current"] - 0.48) < 1e-12 and abs(gs["replay"] - 0.32) < 1e-12
    assert vse_s3.warp_groups(SimpleNamespace(p_warp=0.25), {"rest": 1.0}) == {"rest": 0.75, "warp": 0.25}
    for p in (0.0, 1.0):
        with pytest.raises(ValueError):
            vse_s3.warp_groups(SimpleNamespace(p_warp=p), {"rest": 1.0})


def test_vace_pixels_several_requests_one_load(tmp_path, monkeypatch):
    """One load, both windows run in order; a window whose stats.json exists is skipped (resume); --out with several
    requests is refused. Fake pipe (no diffusers needed) and a fake diffusers.utils.export_to_video."""
    import vace_edit
    from PIL import Image
    fake_utils = SimpleNamespace(export_to_video=lambda frames, path, fps=16: open(path, "wb").close())
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(utils=fake_utils))
    monkeypatch.setitem(sys.modules, "diffusers.utils", fake_utils)
    W, H, n = 32, 16, 5
    reqs = []
    for name in ("H-", "U"):
        d = tmp_path / "arcs" / name
        for sub in ("rgb", "mask", "D0"):
            (d / sub).mkdir(parents=True)
        for k in range(n):
            Image.fromarray(np.full((H, W, 3), 40 * k, np.uint8)).save(d / "rgb" / f"{k:05d}.png")
            m = np.zeros((H, W), np.uint8)
            m[:, W // 2:] = 255 if k else 0
            Image.fromarray(m).save(d / "mask" / f"{k:05d}.png")
            np.save(d / "D0" / f"{k:05d}.npy", np.full((H, W), 2.0 + k, np.float32))
        Image.fromarray(np.full((H, W, 3), 200, np.uint8)).save(d / "key.png")
        p = d / "vace_request.json"
        vm.write_request(str(p), "vace", vm.vace_request(n, n, W, H, d / "rgb", d / "mask", d / "D0", d / "key.png",
                                                         "depth", tmp_path / "vace" / name, [0, 1]))
        reqs.append(str(p))
    loads, calls = [], []

    class Pipe:
        def __call__(self, video, mask, reference_images, num_frames, **kw):
            calls.append(len(video))
            return SimpleNamespace(frames=[[im.copy() for im in video]])
    monkeypatch.setattr(vace_edit, "load_pipe", lambda a: loads.append(1) or Pipe())
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    ap_args = ["pixels", "--request", *reqs, "--model", "m", "--prompt", "p"]
    monkeypatch.setattr(sys, "argv", ["vace_edit.py"] + ap_args)
    vace_edit.main()
    assert loads == [1] and calls == [n, n]
    st = [json.load(open(tmp_path / "vace" / a / "stats.json")) for a in ("H-", "U")]
    assert st[0]["load_seconds"] >= 0 and st[1]["load_seconds"] == 0.0 and st[0]["batched"]
    assert st[0]["kept_psnr_db_pooled"] > 90                         # the fake pipe returns its input
    os.remove(tmp_path / "vace" / "U" / "stats.json")
    vace_edit.main()                                                 # resume: only U runs
    assert loads == [1, 1] and calls == [n, n, n]
    vace_edit.main()                                                 # all done: no load
    assert loads == [1, 1]
    monkeypatch.setattr(sys, "argv", ["vace_edit.py"] + ap_args + ["--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        vace_edit.main()
# ====================================================================== loader robustness (beags/vse_io.py)
def _pts(n=50, seed=0):
    r = np.random.default_rng(seed)
    return r.normal(size=(n, 3)), r.integers(0, 256, size=(n, 3)).astype(np.uint8)


@needs_model
def test_store_ply_safe_skip_rewrite_atomic(tmp_path):
    from beags import vse_io
    from scene.dataset_readers import storePly, fetchPly
    p = str(tmp_path / "points3D.ply")
    xyz, rgb = _pts()
    assert vse_io.store_ply_safe(p, xyz, rgb) == "written" and vse_io.ply_matches(p, xyz, rgb)
    m0 = os.stat(p).st_mtime_ns
    assert vse_io.store_ply_safe(p, xyz, rgb) == "skipped" and os.stat(p).st_mtime_ns == m0   # complete: untouched
    pc = fetchPly(p)
    assert np.allclose(pc.points, xyz.astype(np.float32)) and np.allclose(pc.colors * 255, rgb)
    # a half-written file (what job 65317674 read) is not "complete": it is replaced, never read as is
    data = open(p, "rb").read()
    open(p, "wb").write(data[:len(data) // 2])
    assert not vse_io.ply_matches(p, xyz, rgb)
    assert vse_io.store_ply_safe(p, xyz, rgb) == "written" and vse_io.ply_matches(p, xyz, rgb)
    # other points -> rewritten; the same bytes as the original storePly
    xyz2, rgb2 = _pts(seed=1)
    assert vse_io.store_ply_safe(p, xyz2, rgb2) == "written"
    q = str(tmp_path / "ref.ply")
    storePly(q, xyz2, rgb2)
    assert open(p, "rb").read() == open(q, "rb").read()
    # atomic: while the writer works, the target still holds the old complete file; no temp file is left
    seen = []

    def slow_store(path, x, c):
        storePly(path, x, c)
        seen.append(vse_io.ply_matches(p, xyz2, rgb2))           # the target during the write: still the old file
    vse_io.store_ply_safe(p, xyz, rgb, store=slow_store)
    assert seen == [True] and vse_io.ply_matches(p, xyz, rgb)
    assert [f for f in os.listdir(tmp_path) if ".tmp" in f] == []

    def broken(path, x, c):
        open(path, "wb").write(b"ply\n")
        raise OSError("disk full")
    with pytest.raises(OSError):
        vse_io.store_ply_safe(p, xyz2, rgb2, store=broken)
    assert vse_io.ply_matches(p, xyz, rgb) and [f for f in os.listdir(tmp_path) if ".tmp" in f] == []


def test_with_retry():
    from beags import vse_io
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("Could not find Colmap scene info")
        return "ok"
    assert vse_io.with_retry(flaky, retries=5, wait_s=0.5, sleep=waits.append) == "ok"
    assert len(calls) == 3 and waits == [0.5, 0.5]
    with pytest.raises(ValueError):
        vse_io.with_retry(lambda: (_ for _ in ()).throw(ValueError("x")), retries=2, wait_s=0, sleep=waits.append)
    with pytest.raises(KeyError):                                   # other exception types are not retried
        vse_io.with_retry(lambda: {}["a"], retries=3, exc=ValueError, sleep=waits.append)


@needs_model
def test_robust_colmap_io_patches_and_restores(tmp_path, monkeypatch):
    """Inside the context the Colmap loader uses the safe store / retrying fetch / retrying loader; outside, the
    original functions (training of other pipelines unchanged). The loader is driven through a fake COLMAP reader
    whose first call fails as a concurrent half-written PLY made readColmapSceneInfo fail."""
    from beags import vse_io
    import scene.dataset_readers as dr
    store0, fetch0, colmap0 = dr.storePly, dr.fetchPly, dr.sceneLoadTypeCallbacks["Colmap"]
    xyz, rgb = _pts()
    p = str(tmp_path / "points3D.ply")
    store0(p, xyz, rgb)
    tries = []

    def fake_colmap(path, images, eval_, llffhold=8):      # what readColmapSceneInfo does with the PLY
        tries.append(1)
        if len(tries) == 1:
            raise ValueError(f"Could not find Colmap scene info in {path}")
        dr.storePly(p, xyz, rgb)
        return dr.fetchPly(p)
    monkeypatch.setitem(dr.sceneLoadTypeCallbacks, "Colmap", fake_colmap)
    colmap0 = fake_colmap
    m0 = os.stat(p).st_mtime_ns
    with vse_io.robust_colmap_io(retries=2, wait_s=0, sleep=lambda s: None):
        assert dr.storePly is not store0 and dr.fetchPly is not fetch0
        from scene import sceneLoadTypeCallbacks as cb                          # the dict scene/__init__ uses
        pc = cb["Colmap"](str(tmp_path), None, True)
    assert len(tries) == 2 and np.allclose(pc.points, xyz.astype(np.float32))
    assert os.stat(p).st_mtime_ns == m0                                         # complete PLY: not rewritten
    assert dr.storePly is store0 and dr.fetchPly is fetch0 and dr.sceneLoadTypeCallbacks["Colmap"] is colmap0


# ====================================================================== dry run of both S3 stages (CPU, fake renderer)
def _dry_env(tmp_path, monkeypatch):
    """The monkeypatches and the toy scene of test_vse_s2's dry run -> (scene, g0, path.json, keyframe, grids)."""
    import test_vse as tv
    import vse_s1
    import vse_s2
    import make_camera_path as mcp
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
        assert all(isinstance(t, str) and t.strip() for t in titles), path
        grids[os.path.relpath(path, tmp_path)] = (len(rows), list(titles), [r[0] for r in rows])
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
    json.dump({"fovx": fov[0], "fovy": fov[1], "width": W, "height": H, "frames": [{"w2c": key.tolist()}]},
              open(kp, "w"))
    g0 = tv._toy_scene_model()
    for p in (g0._xyz, g0._features_dc, g0._features_rest, g0._opacity, g0._scaling, g0._rotation):
        p.requires_grad_(False)
    kcam = tv._FakeCam(key, *fov, W, H, "k")
    with torch.no_grad():
        rgb = tv._fake_render_geom(kcam, g0, None)["rgb"]
    kf = tmp_path / "keyframe.png"
    Image.fromarray(((rgb * 0.5 + 0.45).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(kf)
    # every train camera gets a real on-disk photo (tmp/photos/<name>.png, a brightness-shifted g0 render) in
    # original_image, as the real Scene loader does: G3's k1_photo reads it (a zero image is refused loudly there)
    pdir = tmp_path / "photos"
    pdir.mkdir(exist_ok=True)
    for c in cams[:14]:
        with torch.no_grad():
            r = tv._fake_render_geom(c, g0, None)["rgb"]
        pp = pdir / f"{c.image_name}.png"
        Image.fromarray(((r * 0.7 + 0.2).clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(pp)
        c.original_image = torch.from_numpy(np.asarray(Image.open(pp)).copy()).permute(2, 0, 1).float() / 255.0
    return Scene(), g0, kp, kf, grids


def cm_guard_ok(run):
    """chain fit: free-space teachers K0 + every accepted fan target; guard counts recorded (X1 off by default)."""
    cm = json.load(open(run("chain_fit", "metrics.json")))
    return ("free_space_guard" in cm["fit"] and cm["fit"]["trace"][0]["it"] == 0
            and "extent_veto_candidates" not in cm["fit"]["free_space_guard"])


def _fake_moge(req, depth_of):
    for it in req["items"]:
        os.makedirs(os.path.dirname(it["out"]), exist_ok=True)
        np.save(it["out"], depth_of(it).astype(np.float32))
    json.dump({"fake": True}, open(req["done"], "w"))


def _fake_vace_frames(rgb_dir, mask_dir, out_dir, n=81):
    """The VACE input base, shifted inside the generate mask (+1/255 on the kept pixels), + stats.json."""
    from PIL import Image
    os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
    for k in range(n):
        im = np.asarray(Image.open(os.path.join(rgb_dir, f"{k:05d}.png"))).astype(np.float32)
        m = np.asarray(Image.open(os.path.join(mask_dir, f"{k:05d}.png")))[..., None] >= 128
        Image.fromarray(np.clip(np.where(m, im * 0.8 + 20, im + 1), 0, 255).astype(np.uint8)).save(
            os.path.join(out_dir, "frames", f"{k:05d}.png"))
    json.dump({"fake": True}, open(os.path.join(out_dir, "stats.json"), "w"))


def _moge_from_d0(req):
    """Fake MoGe on an arc request: e_k and o_k = the arc's teacher depth D0 / 4 (no geometry change); the D0 dir
    sits next to the rgb_orig dir of the o_k item."""
    d0 = {}
    for it in req["items"]:
        if os.sep + "rgb_orig" + os.sep in it["image"]:
            k = int(os.path.basename(it["out"])[2:7])
            arc = os.path.dirname(os.path.dirname(it["image"]))
            d0[(os.path.dirname(it["out"]), k)] = np.load(os.path.join(arc, "D0", f"{k:05d}.npy")).astype(np.float32)
    for it in req["items"]:
        os.makedirs(os.path.dirname(it["out"]), exist_ok=True)
        np.save(it["out"], d0[(os.path.dirname(it["out"]), int(os.path.basename(it["out"])[2:7]))] / 4.0)
    json.dump({"fake": True}, open(req["done"], "w"))


COMMON = ["--key_iters", "8", "--arc_iters", "8", "--densify_every", "4", "--densify_from", "4",
          "--newborn_grace", "2", "--n_probes", "6", "--front_cams", "4", "--free_every", "2", "--lambda_mv", "0",
          "--grid_width", "96", "--n_sigma", "4", "--sigma", "0.01", "--cg_min_px", "3", "--hole_px", "2",
          "--ring_px", "2", "--g_dilate", "2", "--feather_px", "2", "--accept_k_share", "0.0",
          "--arc_seed_frames", "33,61", "--q0_train_stride", "4", "--gate", "0", "--key_plateau", "0"]


def _s2_run(tmp_path, scene, g0, kp, kf):
    """vse_s2 key_prep -> fake MoGe -> key -> arc_render (warp K) -> fake VACE / MoGe -> arc_fit in tmp/s2."""
    import vse_s1
    import vse_s2
    from arguments import OptimizationParams as OP
    p2 = ArgumentParser()
    vse_s2.add_args(p2)
    a2 = p2.parse_args(["key", "--run", str(tmp_path / "s2"), "--key_path", str(kp), "--keyframe", str(kf)] + COMMON)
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
    vse_s2.run_steps(ctx, r2, ["key", "arc_render"])
    _fake_vace_frames(r2("arc", "rgb_anchor"), r2("arc", "mask"), r2("vace"))
    _moge_from_d0(vm.read_request(r2("arc", "moge_request.json"), "moge"))
    vse_s2.run_steps(ctx, r2, ["arc_fit"])
    return r2


def _slurm_summary(run, stage):
    """The python summary heredoc of slurm/vse_s3.sh run on a run dir -> its stdout."""
    txt = (ROOT / "slurm" / "vse_s3.sh").read_text()
    code = txt.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]
    out = subprocess.run([sys.executable, "-c", code, run.root, stage], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout


def _files_bytes(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            out[os.path.relpath(os.path.join(dp, f), root)] = open(os.path.join(dp, f), "rb").read()
    return out


def _loao_dry_run(ctx, run, r2, a3, monkeypatch, grids):
    """--hold_arc U on the dry-run dir (after both stages, as FROM=fan_fit EXTRA="--hold_arc U" on a run copy): the
    default records have hold_arc '' and no loao block; a record from before the flag is stale only under U; the dir
    still holds the chain stage and the default fan fit, so the LOAO fan is refused before anything is deleted, until
    the done-files the message names are removed (the prepared copy); the LOAO fit gets no U target and no U seed,
    U's targets are stored byte-identical to the default run's, the replay reference / table leave U out,
    metrics_fan.json has the loao block (fan state + key state, 16 frames), U's arc checks still run, grid_fan says U
    was held out, the slurm summary prints it, and the chain stage refuses the LOAO fan."""
    import vse_s2
    fm0 = json.load(open(run("fan_fit", "metrics.json")))
    mf0 = json.load(open(run("metrics_fan.json")))
    assert fm0["hold_arc"] == "" and fm0["fit_arcs"] == vse_s3.FAN and "loao" not in mf0
    assert not any("held_out" in fm0["arcs"][n] for n in vse_s3.FAN)       # default: metrics as before (+2 keys)
    assert "LOAO" not in _slurm_summary(run, "fan")
    rec = json.load(open(run("args", "fan_fit.json")))
    assert rec["hold_arc"] == ""
    rec.pop("hold_arc")                                                    # a record made before --hold_arc
    json.dump(rec, open(run("args", "fan_fit.json"), "w"))
    assert vse_s3.stale_step(run, a3) == (None, {})                         # default '': not a change
    u_before = _files_bytes(run("targets", "U"))
    a3.hold_arc = "U"
    assert vse_s3.stale_step(run, a3) == ("fan_fit", {"hold_arc": ["", "U"]})
    assert vse_s3.step_args(a3, "fan_fit")["hold_arc"] == "U"
    gf0 = grids["s3/grid_fan.jpg"]                                         # default: today's titles, no HELD OUT
    assert gf0[1][4] == "after fan fit (key + H+ H- U)" and "U frame 33 (target)" in gf0[2]
    assert not any("HELD OUT" in t for t in gf0[1] + gf0[2])
    # the refusal: chain work + the default fan fit in the dir -> nothing deleted, nothing overwritten
    keep = ["fan_fit/state.pt", "fan_fit/replay_ref.json", "fan_fit/metrics.json", "metrics_fan.json",
            "metrics_chain.json", "chain_fit/metrics.json", "moge/chain_request.json"]
    snap = {p: open(run(p), "rb").read() for p in keep}
    with pytest.raises(SystemExit, match="cp -r") as ex:
        vse_s3.run_steps(ctx, run, ["fan_fit"])
    assert "chain work" in str(ex.value) and "hold_arc ''" in str(ex.value) and "metrics_chain.json" in str(ex.value)
    assert {p: open(run(p), "rb").read() for p in keep} == snap
    for n in ("chain_render", "vace_chain", "moge_chain", "chain_fit", "chain_eval"):   # chain removed: the default
        vse_s3.remove_done(run, n)                                                     # fan fit still refuses
    with pytest.raises(SystemExit, match="hold_arc ''") as ex:
        vse_s3.run_steps(ctx, run, ["fan_fit", "fan_eval"])
    assert "chain work" not in str(ex.value)
    assert open(run("fan_fit", "state.pt"), "rb").read() == snap["fan_fit/state.pt"]
    for n in ("fan_fit", "fan_eval"):                                     # the prepared copy (the message's rm)
        vse_s3.remove_done(run, n)
    spy = {}
    run_fit0 = vse_s3.run_fit

    def run_fit(ctx_, g, anc, targets, *args, **kw):
        if not spy:                                                        # the fan fit (fan_eval fits nothing)
            spy.update(arcs=[t["arc"] for t in targets], rows0=int(g._xyz.shape[0]))
        return run_fit0(ctx_, g, anc, targets, *args, **kw)
    monkeypatch.setattr(vse_s3, "run_fit", run_fit)
    bat0 = vse_s3.build_arc_targets

    def build_arc_targets(ctx_, run_, files, name, *args, **kw):          # the toy U arc has no seeds: give it 7
        out = list(bat0(ctx_, run_, files, name, *args, **kw))
        if name == "U":
            assert out[3] is None
            out[3] = {"xyz": torch.zeros(7, 3), "rgb": torch.full((7, 3), 0.5), "spacing": torch.full((7,), 0.01)}
        return tuple(out)
    monkeypatch.setattr(vse_s3, "build_arc_targets", build_arc_targets)
    vse_s3.run_steps(ctx, run, ["fan_fit", "fan_eval"])
    assert not os.path.exists(run("metrics_chain.json"))
    vse_s3.refuse_loao_overwrite(run, a3)                                 # same hold_arc: a resubmitted job may rerun
    assert "U" not in spy["arcs"] and spy["arcs"].count("H+") == 16 and spy["arcs"].count("H-") == 16
    assert spy["arcs"].count("K0") == 1 and len(spy["arcs"]) == 33
    fl = json.load(open(run("fan_fit", "metrics.json")))
    assert fl["hold_arc"] == "U" and fl["fit_arcs"] == ["H+", "H-"] and fl["targets"] == 33
    assert fl["arcs"]["U"]["held_out"] and not fl["arcs"]["H-"]["held_out"] and fl["arcs"]["U"]["seed_rows_used"] == 0
    g_key, _, _ = vse_s2.load_state(ctx, r2("key", "state.pt"))
    # the fit starts from the key state + the seeds of H+ and H- only (U's 7 injected seed rows are not added)
    assert spy["rows0"] == int(g_key._xyz.shape[0]) + fl["arcs"]["H+"]["seed_rows_used"] + \
        fl["arcs"]["H-"]["seed_rows_used"]
    assert fl["arcs"]["U"]["seeds"] == fm0["arcs"]["U"]["seeds"]          # U's seed info built as before
    assert fl["locked_rows_check"]["all_equal"]
    assert _files_bytes(run("targets", "U")) == u_before                   # stored exactly as in the default run
    assert vse_s3.stored_frames(run, "U") == fm0["arcs"]["U"]["accepted"]
    ref = json.load(open(run("fan_fit", "replay_ref.json")))
    assert len(ref) == 1 + 32 and not any(v["arc"] == "U" for v in ref.values())
    ml = json.load(open(run("metrics_fan.json")))
    assert set(ml["replay"]["per_arc"]) == {"K0", "H+", "H-"} and "U" not in ml["replay"]["missing"]
    assert {"U_seam_le_1.0", "U_vace_kept_psnr_ge_30", "U_g_share_in_band"} <= set(ml["pass"])   # arc checks run
    lo = ml["loao"]
    assert lo["arc"] == "U" and lo["frames"] == fm0["arcs"]["U"]["accepted"] and {"fan", "key_state"} <= set(lo)
    for tag in ("fan", "key_state"):
        assert len(lo[tag]["per_frame"]) == 16 and lo[tag]["psnr_G"] is not None and 0 < lo[tag]["ssim_G"] <= 1
        assert lo[tag]["G_px"] > 0 and all("_err" not in f for f in lo[tag]["per_frame"])
    gf = grids["s3/grid_fan.jpg"]                                         # the figure says U was not fitted
    assert gf[1][4] == "after fan fit (key + H+ H-); U HELD OUT" and len(gf[1]) == len(gf0[1]) and gf[0] == gf0[0]
    assert "U frame 33 (stored target, HELD OUT of the fit)" in gf[2] and "H- frame 33 (target)" in gf[2]
    assert "U frame 33 (target)" not in gf[2]
    a3.hold_arc = "H-"                                                    # another arc over the U fan: refused
    with pytest.raises(SystemExit, match="hold_arc 'U'"):
        vse_s3.refuse_loao_overwrite(run, a3)
    a3.hold_arc = "U"
    assert "LOAO: arc U held out" in _slurm_summary(run, "fan")
    with pytest.raises(SystemExit):                                       # the chain does not build on a LOAO fan
        vse_s3.run_steps(ctx, run, ["chain_render"])
    with pytest.raises(SystemExit):
        vse_s3.step_chain_fit(ctx, run)
    # LOAO + --warp_targets train (a fan job on the prepared copy): E of the fit and of warp_eval is K0 + the FITTED
    # arcs only, so the held arc's content never reaches the fit through warp targets at nearby training cameras
    a3.warp_targets = "train"
    assert vse_s3.stale_step(run, a3) == ("fan_fit", {"warp_targets": ["", "train"]})
    fw = []
    fwt0 = vse_s3.fit_warp_targets

    def fit_warp_targets(ctx_, run_, arcs, *args, **kw):
        fw.append(list(arcs))
        return fwt0(ctx_, run_, arcs, *args, **kw)
    monkeypatch.setattr(vse_s3, "fit_warp_targets", fit_warp_targets)
    try:
        vse_s3.run_steps(ctx, run, ["fan_fit", "fan_eval"])
    finally:
        monkeypatch.setattr(vse_s3, "fit_warp_targets", fwt0)
        a3.warp_targets = ""
    assert fw == [["H+", "H-"]]
    fw_m = json.load(open(run("fan_fit", "metrics.json")))
    assert fw_m["hold_arc"] == "U" and fw_m["fit_arcs"] == ["H+", "H-"] and fw_m["targets"] == 33
    wt = fw_m["warp_targets"]
    assert wt["E"]["arcs"] == {"H+": 16, "H-": 16} and wt["E"]["sources"] == 1 + 32 and wt["targets"] >= 1
    mw = json.load(open(run("metrics_fan.json")))
    assert mw["warp_eval"]["E"]["arcs"] == {"H+": 16, "H-": 16} and mw["warp_eval"]["E"]["sources"] == 1 + 32
    assert mw["loao"]["arc"] == "U"
    a3.hold_arc = ""


def _warp_dry_run(tmp_path, scene, g0, r2, kp, kf, run0, a3, grids, monkeypatch):
    """_warp_dry_run_body on one torch thread (the login node's CPU limit, as _geo_dry_run)."""
    n0 = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _warp_dry_run_body(tmp_path, scene, g0, r2, kp, kf, run0, a3, grids, monkeypatch)
    finally:
        torch.set_num_threads(n0)


def _warp_dry_run_body(tmp_path, scene, g0, r2, kp, kf, run0, a3, grids, monkeypatch):
    """--warp_targets train --warp_stride 2 --warp_seen 1 (--p_warp 0.5, 16 its: warp draws in a short fit) in a COPY of the default dry-run dir (both stages done; as
    FROM=fan_fit EXTRA=... on a run copy): the default records make fan_fit stale on warp_targets only, the chain job
    refuses to rerun the fan; fan_fit + fan_eval: E = K0 + the 48 fan targets, one target per covered camera of
    every 2nd prior camera (never a held-out one), kind / group 'warp', W 0 / 1 and weight w_warp, no D_hat, on camera
    copies; the fit draws them as the 'warp' group (p_warp of the non-key draws), the replay reference and the stored
    targets do not include them; metrics_fan.json has the same pass checks + the 'warp_eval' block (fan model, grids
    in warp_eval_fan/); chain_fit + chain_eval (the chain inputs of the copy): E = K0 + fan + C1 targets (65),
    groups current / replay / warp, the replay K pixels the chain's K-drop rule zeroes are no source of E,
    metrics_chain.json 'warp_eval'; the slurm summary prints both."""
    import shutil
    import vse_s1
    import vse_s2
    from arguments import OptimizationParams as OP
    root = tmp_path / "s3_warp"
    shutil.copytree(run0.root, root)
    mf0 = json.load(open(run0("metrics_fan.json")))
    mc0 = json.load(open(run0("metrics_chain.json")))
    p3 = ArgumentParser()
    vse_s3.add_args(p3)
    aw = p3.parse_args(["fan", "--run", str(root), "--s2_run", r2.root, "--key_path", str(kp), "--keyframe", str(kf),
                        "--fan_iters", "16", "--chain_iters", "16", "--chain_k_min", "0.0", "--diag_arms",
                        a3.diag_arms, "--warp_targets", "train", "--warp_stride", "2", "--warp_seen", "1",
                        "--p_warp", "0.5"] + COMMON)
    run = vse_s2.Run(aw.run)
    ctx = vse_s1.Ctx(scene=scene, g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=aw,
                     t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
    vse_s2.init_ctx(ctx, teacher=True)
    ctx.s2run = vse_s2.Run(r2.root)
    vse_s3.init_s3(ctx, run)
    a8 = Namespace(**{**vars(aw), "fan_iters": 8, "chain_iters": 8})     # the default run's iterations
    assert vse_s3.stale_step(run, a8) == ("fan_fit", {"warp_targets": ["", "train"]})
    with pytest.raises(SystemExit):                                       # the chain job never reruns the fan
        vse_s3.invalidate_stale(run, a8, keep=vse_s3.FAN_NODES)
    chain_done = {p: open(run(p), "rb").read() for n in ("chain_render", "vace_chain", "moge_chain")
                  for p in vse_s3.DONE[n]}
    spy = []
    run_fit0 = vse_s3.run_fit

    def run_fit(ctx_, g, anc, targets, *args, **kw):
        spy.append({"targets": list(targets), "groups": kw.get("groups")})
        return run_fit0(ctx_, g, anc, targets, *args, **kw)
    monkeypatch.setattr(vse_s3, "run_fit", run_fit)
    cam_ids = {id(c) for c in ctx.train}
    vse_s3.run_steps(ctx, run, ["fan_fit", "fan_eval"])
    assert not os.path.exists(run("metrics_chain.json"))                  # fan_fit reran: the chain is stale
    fm = json.load(open(run("fan_fit", "metrics.json")))
    wt = fm["warp_targets"]
    pc = [c.image_name for c in ctx.prior_cams[::2]]
    held = {c.image_name for c in ctx.held}
    assert held and list(wt["per_camera"]) == pc and not set(pc) & held and wt["cameras"] == len(pc)
    assert wt["E"]["sources"] == 1 + 48 and wt["E"]["arcs"] == {"H+": 16, "H-": 16, "U": 16}
    assert wt["targets"] >= 1 and wt["targets"] == sum(v["used"] for v in wt["per_camera"].values())
    assert (wt["mode"], wt["stride"], wt["seen"], wt["w_warp"], wt["p_warp"]) == ("train", 2, 1, 0.25, 0.5)
    assert "D-SSIM" in wt["w_warp_scales"] and "replay_k_dropped_px" not in wt["E"]    # the fan drops nothing
    assert all(v["covered_share"] >= aw.warp_min_cov for v in wt["per_camera"].values() if v["used"])
    assert fm["targets"] == 1 + 48 and fm["locked_rows_check"]["all_equal"]
    tf = spy[0]["targets"]
    warp = [t for t in tf if t["kind"] == "warp"]
    assert len(warp) == wt["targets"] and len(tf) == 1 + 48 + len(warp)
    for t in warp:
        assert t["group"] == "warp" and t["D_hat"] is None and t["D_mask"] is None and id(t["cam"]) not in cam_ids
        assert t["name"].startswith("warp/") and t["cam"].image_name in pc
        assert set(torch.unique(t["W"]).tolist()) <= {0.0, 1.0} and bool((t["W"] > 0).any()) and t["weight"] == 0.25
        assert torch.equal(t["cam"].original_image, t["rgb"].float())
    assert spy[0]["groups"] == {"rest": 0.5, "warp": 0.5}
    gd = fm["fit"]["group_draws"]
    assert set(gd) == {"rest", "warp"} and gd["warp"] > 0
    ref = json.load(open(run("fan_fit", "replay_ref.json")))
    assert len(ref) == 1 + 48 and not any(k.startswith("warp") or v["arc"] == "warp" for k, v in ref.items())
    assert sorted(os.listdir(run("targets"))) == ["C1", "H+", "H-", "U"]   # no warp target is stored (no source)
    assert "warp_targets" in json.load(open(run("args", "fan_fit.json")))
    mf = json.load(open(run("metrics_fan.json")))
    assert set(mf["pass"]) == set(mf0["pass"]) and set(mf["replay"]["per_arc"]) == {"K0", "H+", "H-", "U"}
    we = mf["warp_eval"]
    assert set(we["models"]) == {"original", "fan"} and we["E"]["sources"] == 1 + 48 and we["dir"] == "warp_eval_fan"
    assert {"near", "far"} <= set(we["coverage"]) and we["coverage"]["near"]["cameras"] + \
        we["coverage"]["far"]["cameras"] >= 1
    json.dumps(we)
    wm = json.load(open(run("warp_eval_fan", "metrics.json")))
    assert set(wm["cameras"]["sets"]["near"] + wm["cameras"]["sets"]["far"]) <= held      # held-out cameras only
    assert any(k.startswith(os.path.join("s3_warp", "warp_eval_fan", "grid_")) for k in grids)
    # chain: the copy's C1 inputs (chain_render / VACE / MoGe of the default run) under the new fan state
    for p, b in chain_done.items():
        os.makedirs(os.path.dirname(run(p)), exist_ok=True)
        open(run(p), "wb").write(b)
    exd = []
    exclude0 = vse_s3.exclude_dropped

    def exclude_dropped(sources, drop):                                  # the chain fit's E, before / after
        before = {s_["name"]: s_["valid"].clone() for s_ in sources}
        n = exclude0(sources, drop)
        exd.append({"drop": None if drop is None else {k: v.clone() for k, v in drop.items()}, "n": n,
                    "before": before, "after": {s_["name"]: s_["valid"].clone() for s_ in sources}})
        return n
    monkeypatch.setattr(vse_s3, "exclude_dropped", exclude_dropped)
    aw.replay_k_drop = 0.005                     # chain_fit's flag (not done in the copy): the toy fan drops none at 0.08
    vse_s3.run_steps(ctx, run, ["chain_fit", "chain_eval"])
    monkeypatch.setattr(vse_s3, "exclude_dropped", exclude0)
    cm = json.load(open(run("chain_fit", "metrics.json")))
    wc = cm["warp_targets"]
    assert len(exd) == 1 and exd[0]["drop"] is not None                  # the chain fit's E (warp_eval: none)
    dr = exd[0]["drop"]
    assert set(dr) == {c.image_name for n in vse_s3.FAN for c in ctx.arcs[n][1:]
                       if int(c.image_name.split("/")[-1]) in vse_s3.stored_frames(run, n)}
    n_ex = 0
    for name, m in dr.items():                                           # a dropped K pixel is no source of E
        assert not bool((exd[0]["after"][name] & m.to(exd[0]["after"][name].device)).any())
        assert torch.equal(exd[0]["after"][name], exd[0]["before"][name] & ~m.to(exd[0]["before"][name].device))
        n_ex += int((exd[0]["before"][name] & m.to(exd[0]["before"][name].device)).sum())
    assert all(torch.equal(exd[0]["after"][k], v) for k, v in exd[0]["before"].items() if k not in dr)
    assert wc["E"]["replay_k_dropped_px"] == exd[0]["n"] == n_ex
    assert n_ex > 0, cm["replay_k_drop"]                                  # the toy fan drops some K pixels
    assert wc["E"]["sources"] == 1 + 64 and wc["E"]["arcs"] == {"H+": 16, "H-": 16, "U": 16, "C1": 16}
    assert list(wc["per_camera"]) == pc and wc["targets"] >= 1
    gs = spy[-1]["groups"]
    assert set(gs) == {"current", "replay", "warp"} and abs(gs["warp"] - 0.5) < 1e-12
    assert abs(gs["current"] - 0.3) < 1e-12 and abs(gs["replay"] - 0.2) < 1e-12
    assert set(cm["fit"]["group_draws"]) == {"current", "replay", "warp"} and cm["fit"]["group_draws"]["warp"] > 0
    assert len([t for t in spy[-1]["targets"] if t["kind"] == "warp"]) == wc["targets"]
    cref = json.load(open(run("chain_fit", "replay_ref.json")))
    assert len(cref) == 16 and all(v["arc"] == "C1" for v in cref.values())
    mc = json.load(open(run("metrics_chain.json")))
    assert set(mc["pass"]) == set(mc0["pass"]) and set(mc["warp_eval"]["models"]) == {"original", "chain"}
    assert mc["warp_eval"]["E"]["sources"] == 1 + 64 and os.path.exists(run("warp_eval_chain", "metrics.json"))
    summ = _slurm_summary(run, "chain")
    assert "warp targets (train, every 2th prior camera" in summ and "warp_eval far" in summ
    assert f"minus {wc['E']['replay_k_dropped_px']} K-dropped replay px" in summ and "D-SSIM" in summ
    assert "warp_eval near" in _slurm_summary(run, "fan")
    monkeypatch.setattr(vse_s3, "run_fit", run_fit0)


def _stored_seen_check(run, name, cls_dir, w_k, frames=(1, 33)):
    """--seen_colour edited, stored targets of an arc: seen B / G pixels have weight w_k and the stored seen_rgb
    colour; returns the number of such pixels checked."""
    from PIL import Image
    n = 0
    for k in frames:
        w = np.load(run("targets", name, "w", f"{k:05d}.npy")).astype(np.float32)
        tgt = np.asarray(Image.open(run("targets", name, "rgb", f"{k:05d}.png"))).astype(int)
        seen = np.asarray(Image.open(run("arcs", name, "seen", f"{k:05d}.png"))) >= 128
        srgb = np.asarray(Image.open(run("arcs", name, "seen_rgb", f"{k:05d}.png"))).astype(int)
        cls = np.asarray(Image.open(os.path.join(cls_dir, "cls", f"{k:05d}.png")))
        sg = seen & ((cls == vm.G_CLS) | (cls == vm.B_CLS))
        assert np.allclose(w[sg], np.float16(w_k)) and np.abs(tgt - srgb)[sg].max(initial=0) <= 1
        assert np.abs(srgb)[~seen].max(initial=0) == 0                         # no colour where nothing sees
        n += int(sg.sum())
    return n


def _geo_dry_run(tmp_path, scene, g0, r2, kp, kf):
    """_geo_dry_run_body on one torch thread: the login node's 600 s CPU limit counts every thread, and on the toy
    scene the thread pool costs ~5x the CPU time of one thread for the same wall time."""
    n0 = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _geo_dry_run_body(tmp_path, scene, g0, r2, kp, kf)
    finally:
        torch.set_num_threads(n0)


def _geo_dry_run_body(tmp_path, scene, g0, r2, kp, kf):
    """Geometry-driven targets (--cov_depth d0 --seen_colour edited, with --k_colour warp) in a fresh run dir on the
    same S2 run, fan_render -> fan_fit -> chain_render -> chain_fit: the key source depth is D0 off Cg and D_key on
    Cg; a fan target as a chain source is at D0 outside its S mask, and H+ (S2's classes, fitted depth) as one is no
    colour source where it stays at D0 inside S; the render steps record the flags and store the
    seen colours (seen_rgb/ + info.json); the warp K colour is the d0 warp's; the stored targets of every arc (H+ with
    S2's classes) put the edited colour at weight w_k on their seen B / G pixels; a job with the default flags on
    this dir reruns from fan_render, and the chain job stops instead."""
    import vse_s1
    import vse_s2
    from arguments import OptimizationParams as OP
    from beags import vse_geom as vg
    from PIL import Image
    p3 = ArgumentParser()
    vse_s3.add_args(p3)
    ag = p3.parse_args(["fan", "--run", str(tmp_path / "s3_geo"), "--s2_run", r2.root, "--key_path", str(kp),
                        "--keyframe", str(kf), "--fan_iters", "8", "--chain_iters", "8", "--chain_k_min", "0.0",
                        "--chain_max_sources", "2",                # K0 + 2 nearest per frame: the CPU budget
                        "--cov_depth", "d0", "--seen_colour", "edited", "--k_colour", "warp"] + COMMON)
    run = vse_s2.Run(ag.run)
    ctx = vse_s1.Ctx(scene=scene, g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=ag,
                     t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
    vse_s2.init_ctx(ctx, teacher=True)
    ctx.s2run = vse_s2.Run(r2.root)
    vse_s3.init_s3(ctx, run)
    vse_s3.run_steps(ctx, run, ["fan_render"])
    rec = json.load(open(run("args", "fan_render.json")))
    assert rec["cov_depth"] == "d0" and rec["seen_colour"] == "edited"
    assert json.load(open(run("arcs", "fan_render.json")))["cov_depth"] == "d0"
    # the key source: D0 off Cg, the MoGe differential D_key on Cg (never the key state's depth)
    _, S, _, kd, I_key, _, _ = vse_s3.key_meta(ctx, ctx.s2run)
    g_key, _, _ = vse_s2.load_state(ctx, r2("key", "state.pt"))
    ks = vse_s3.key_source(ctx, I_key, kd, g_key)
    D0k = vse_s3.depth_of(ctx, ctx.key, g0)
    Cg = kd["Cg"].bool() & (kd["D_key"] > 0)
    assert int(Cg.sum()) > 0 and torch.equal(ks["edit"], Cg)
    assert torch.equal(ks["D"][~Cg], D0k[~Cg]) and torch.equal(ks["D"][Cg], kd["D_key"].float()[Cg])
    edit_share = []
    for name in vse_s3.FAN:
        assert json.load(open(run("arcs", name, "seen_rgb", "info.json")))["seen_colour"] == "edited"
        assert vse_s3.ArcFiles(run, ctx.s2run, name).seen_colour() == "edited"
    for name in vse_s3.FAN_NEW:
        st = json.load(open(run("arcs", name, "stats.json")))
        assert st["cov_depth"] == "d0" and st["seen_colour"] == "edited" and st["k_colour"] == "warp"
        edit_share += [p["cov_depth_edit_share"] for p in st["per_frame"]]
        for k in (1, 33):                                # warp K colour: the d0 warp on K, the render elsewhere
            im = {sub: np.asarray(Image.open(run("arcs", name, sub, f"{k:05d}.png"))).astype(int)
                  for sub in ("rgb_anchor", "rgb_warp", "rgb_render")}
            wv = np.asarray(Image.open(run("arcs", name, "wvalid", f"{k:05d}.png"))) >= 128
            assert wv.any() and np.abs(im["rgb_anchor"] - np.where(wv[..., None], im["rgb_warp"],
                                                                     im["rgb_render"])).max() <= 1
    assert max(edit_share) > 0                     # some arc pixels are tested against the key's edit depth, not D0
    for name in vse_s3.FAN_NEW:
        _fake_vace_frames(run("arcs", name, "rgb_anchor"), run("arcs", name, "mask"), run("vace", name))
    _moge_from_d0(vm.read_request(run("moge", "fan_request.json"), "moge"))
    vse_s3.run_steps(ctx, run, ["fan_fit"])
    fm = json.load(open(run("fan_fit", "metrics.json")))
    assert fm["locked_rows_check"]["all_equal"] and fm["targets"] == 1 + 3 * 16
    n_seen = 0
    for name in vse_s3.FAN:
        assert all(p["seen_colour"] == "edited" for p in fm["arcs"][name]["frames"])
        n_seen += _stored_seen_check(run, name, os.path.join(r2.root, "arc") if name == "H+" else run("arcs", name),
                                     ag.w_k)
    assert n_seen > 0
    assert "cov_depth" not in json.load(open(run("args", "fan_fit.json")))      # the fit only reads the render's files
    # chain: sources at D0 (+ edit depths inside S), C1 rendered and fitted under the same flags
    t0 = vse_s3.load_targets(ctx, run, "H-")[0]
    g_fan, _, _ = vse_s2.load_state(ctx, run("fan_fit", "state.pt"))
    ts = vse_s3.target_source(ctx, t0, g_fan, ks, S)
    _, D0t, _ = vse_s2.render_np(t0["cam"], g0, ctx.pipe)
    sm = S.ray_mask(vg.View.from_camera(t0["cam"]), D0t)[0]
    assert torch.equal(ts["D"][~sm], D0t[~sm]) and not bool((ts["edit"] & ~sm).any())
    assert torch.equal(ts["valid"], (t0["W"] > 0).to(ts["valid"].device))     # H-: classified on this depth
    # H+ as a chain source: its classes were decided on S2's fitted depth, so its pixels inside S still at D0 are no
    # colour source (the stored edit colour would be lifted at the original surface behind the edit)
    th = vse_s3.load_targets(ctx, run, "H+")[0]
    tsh = vse_s3.target_source(ctx, th, g_fan, ks, S)
    _, D0h, _ = vse_s2.render_np(th["cam"], g0, ctx.pipe)
    smh = S.ray_mask(vg.View.from_camera(th["cam"]), D0h)[0].to(tsh["valid"].device)
    at_d0 = smh & ~tsh["edit"]
    assert bool(((th["W"] > 0).to(at_d0.device) & at_d0).any()) and not bool((tsh["valid"] & at_d0).any())
    assert torch.equal(tsh["valid"], (th["W"] > 0).to(at_d0.device) & ~at_d0)
    vse_s3.run_steps(ctx, run, ["chain_render"])
    cst = json.load(open(run("arcs", "C1", "stats.json")))
    assert cst["cov_depth"] == "d0" and cst["seen_colour"] == "edited" and cst["sources"] == 1 + 48
    assert json.load(open(run("args", "chain_render.json")))["cov_depth"] == "d0"
    _fake_vace_frames(run("arcs", "C1", "rgb_anchor"), run("arcs", "C1", "mask"), run("vace", "C1"))
    _moge_from_d0(vm.read_request(run("moge", "chain_request.json"), "moge"))
    vse_s3.run_steps(ctx, run, ["chain_fit"])
    cm = json.load(open(run("chain_fit", "metrics.json")))
    assert cm["locked_rows_check"]["all_equal"] and all(p["seen_colour"] == "edited" for p in cm["frames"])
    _stored_seen_check(run, "C1", run("arcs", "C1"), ag.w_k, frames=(1, 61))
    # the flags belong to the render steps: the default flags on this dir rerun from fan_render (fan job) and stop
    # the chain job
    a_def = Namespace(**{**vars(ag), **vse_s3.TARGET_FLAGS})
    assert vse_s3.stale_step(run, a_def) == ("fan_render", {"cov_depth": ["d0", "fitted"],
                                                            "seen_colour": ["edited", "anchor"]})
    with pytest.raises(SystemExit):
        vse_s3.invalidate_stale(run, a_def, keep=vse_s3.FAN_NODES)


@needs_model
def test_vse_s3_dry_run_cpu(tmp_path, monkeypatch):
    import vse_s1
    import vse_s2
    from arguments import OptimizationParams as OP
    from PIL import Image
    scene, g0, kp, kf, grids = _dry_env(tmp_path, monkeypatch)
    r2 = _s2_run(tmp_path, scene, g0, kp, kf)
    # ---------------- S3 context (as vse_s3.make_s3_ctx, without the model load)
    p3 = ArgumentParser()
    vse_s3.add_args(p3)
    run_dir = tmp_path / "s3"
    a3 = p3.parse_args(["fan", "--run", str(run_dir), "--s2_run", r2.root, "--key_path", str(kp), "--keyframe",
                        str(kf), "--fan_iters", "8", "--chain_iters", "8", "--chain_k_min", "0.0"] + COMMON)
    assert a3.k_colour == "render" and a3.w_seen == 0.0 and a3.diag_arms == vse_s3.DIAG_ARMS
    a3.diag_arms = "render_seen0,render_seen0+old,s2+noseed+mv0+warm3"    # fewer arms on the CPU, every modifier kind

    def make_ctx():
        ctx = vse_s1.Ctx(scene=scene, g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=a3,
                         t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
        vse_s2.init_ctx(ctx, teacher=True)
        ctx.s2run = vse_s2.Run(r2.root)
        vse_s3.init_s3(ctx, run)
        return ctx
    run = vse_s2.Run(str(run_dir))
    ctx = make_ctx()
    assert "H-" in ctx.arcs and len(ctx.arcs["H-"]) == 17 and "arc_H-/61" in ctx.teacher.entries
    # H- is the mirror of H+: same pivot, opposite azimuth
    assert vse_s3.ARC_PARAMS["H-"][0] == -vse_s3.ARC_PARAMS["H+"][0]
    with pytest.raises(SystemExit):                                    # fan_fit needs the VACE / MoGe outputs
        vse_s3.run_steps(ctx, run, ["fan_fit"])
    # ---------------- job A: fan
    vse_s3.run_steps(ctx, run, ["fan_render"])
    fr = json.load(open(run("arcs", "fan_render.json")))
    assert set(fr["arcs"]) == {"H-", "U"} and min(fr["h_plus_cls_repro"].values()) == 1.0    # S2's classes reproduced
    for k in vse_s1.ACCEPTED[1:]:
        assert os.path.exists(run("arcs", "H+", "seen", f"{k:05d}.png"))
    for name in ("H-", "U"):
        req = vm.read_request(run("arcs", name, "vace_request.json"), "vace")
        assert req["frames"] == 81 and req["out_dir"] == os.path.realpath(run("vace", name))
        assert req["keyframe"].endswith(os.path.join("key", "keyframe_aligned.png"))
        assert np.array_equal(np.asarray(Image.open(run("arcs", name, "rgb_anchor", "00000.png"))),
                              np.asarray(Image.open(os.path.join(r2.root, "key", "keyframe_aligned.png"))))
        for k in (1, 33):                                           # render K colour: the base IS the anchor render
            assert np.array_equal(np.asarray(Image.open(run("arcs", name, "rgb_anchor", f"{k:05d}.png"))),
                                  np.asarray(Image.open(run("arcs", name, "rgb_render", f"{k:05d}.png"))))
        st = json.load(open(run("arcs", name, "stats.json")))
        assert "seen_share_of_G_B" in st["per_frame"][1] and st["per_frame"][0]["K"] == 1.0
        # default target semantics: today's files, nothing new
        assert "cov_depth" not in st and "cov_depth_edit_share" not in st["per_frame"][1]
    assert not any(os.path.exists(run("arcs", n, "seen_rgb")) for n in vse_s3.FAN) and "cov_depth" not in fr
    assert json.load(open(run("args", "fan_render.json")))["cov_depth"] == "fitted"
    mreq = vm.read_request(run("moge", "fan_request.json"), "moge")
    assert len(mreq["items"]) == 2 * 2 * 16                          # ONE MoGe request for both new arcs
    for name in ("H-", "U"):
        _fake_vace_frames(run("arcs", name, "rgb_anchor"), run("arcs", name, "mask"), run("vace", name))
    _moge_from_d0(mreq)
    out = vse_s3.run_steps(ctx, run, ["fan_fit", "fan_eval", "diag"])
    fm = json.load(open(run("fan_fit", "metrics.json")))
    assert fm["locked_rows_check"]["all_equal"] and fm["targets"] == 1 + 3 * 16
    for name in vse_s3.FAN:
        per = fm["arcs"][name]["frames"]
        assert all(p["w_seen"] == 0.0 and "seen_G_B_share" in p for p in per)
        # seen B / G pixels get weight 0 in the stored targets
        for k in (1, 33):
            w = np.load(run("targets", name, "w", f"{k:05d}.npy"))
            seen = np.asarray(Image.open(run("arcs", name, "seen", f"{k:05d}.png"))) >= 128
            cls = np.asarray(Image.open((os.path.join(r2.root, "arc") if name == "H+" else run("arcs", name)) +
                                        f"/cls/{k:05d}.png"))
            gb = (cls == vm.G_CLS) | (cls == vm.B_CLS)
            assert np.all(w[seen & gb] == 0) and np.allclose(w[cls == vm.K_CLS], a3.w_k)
    ref = json.load(open(run("fan_fit", "replay_ref.json")))
    assert len(ref) == 1 + 48 and ref["key/K0"]["own_fit"] == "key fit (S2)"
    mf = json.load(open(run("metrics_fan.json")))
    assert {"replay_drop_le_0.5_per_arc", "lfs_violations_le_1pct", "probe_alpha_excess_le_2pct",
            "locked_rows_bit_identical", "unchanged_outliers_excess_le_3pct", "floater_mass_excess_le_1pct",
            "H-_vace_kept_psnr_ge_30", "U_seam_le_1.0", "H+_g_share_in_band"} <= set(mf["pass"])
    assert mf["pass"]["locked_rows_bit_identical"] and set(mf["replay"]["per_arc"]) == {"K0", "H+", "H-", "U"}
    assert abs(mf["replay"]["per_arc"]["H-"]["drop_db"]) < 1e-6                 # the fan arcs' own fit is this fit
    assert mf["arc_checks"]["H-"]["vace_kept_psnr_db"] > 40                      # fake VACE: +1/255 on kept pixels
    dm = json.load(open(run("diag", "metrics.json")))
    assert set(dm["ab"]) == {"render_seen0", "render_seen0+old", "s2+noseed+mv0+warm3"}
    assert dm["ab"]["s2+noseed+mv0+warm3"]["w_seen"] is None and dm["ab"]["s2+noseed+mv0+warm3"]["seeds"] == "none"
    assert all("key_drop_db" in v and v["key_psnr_trace"][0][0] == 0 for v in dm["ab"].values())   # it 0 = seeded
    assert "free_space_guard" in dm["ab"]["render_seen0"]["fit"] and dm["ab"]["render_seen0+old"]["fit"].get(
        "free_space_guard") is None
    assert set(dm["ab"]["render_seen0"]["arc_cost"]) == {"psnr_W", "psnr_G_unseen", "psnr_K"}
    assert {"s2_arc", "colour_reset", "geometry_reset", "both_reset"} <= set(dm["hybrids"])
    # weight-0 pixels of the stored targets carry the anchor colour (the VACE input base), not VACE's
    for k in (1, 33):
        w = np.load(run("targets", "H-", "w", f"{k:05d}.npy"))
        tgt = np.asarray(Image.open(run("targets", "H-", "rgb", f"{k:05d}.png"))).astype(int)
        base = np.asarray(Image.open(run("arcs", "H-", "rgb_anchor", f"{k:05d}.png"))).astype(int)
        assert np.abs(tgt - base)[w == 0].max(initial=0) <= 1
    assert "seeds" in fm["arcs"]["H+"] and "free_space_guard" in fm["fit"] and fm["fit"]["trace"][0]["it"] == 0
    fsg = fm["fit"]["free_space_guard"]                  # X1 off by default since 2026-11-27 (docs/handoff/HANDOFF_VSE.md 3)
    assert not {"extent_veto_candidates", "guard_veto_pruned", "extent_final_pruned"} & set(fsg)
    ge = mf["geometry"]["now"]["heldout_train_edit"]     # the L_fs bar: front vs the edit-aware teacher + behind vs D0
    assert ge["behind"] == mf["geometry"]["now"]["heldout_train"]["behind"] and "edit_teacher" in mf["geometry"]
    assert ge["front"] <= mf["geometry"]["now"]["heldout_train"]["front"]
    assert fm["locked_rows_check"]["all_equal"]
    # --warp_targets / --warp_eval off (the defaults): no new key, file or record entry, the fit's one shuffled stack
    assert "warp_targets" not in fm and "group_draws" not in fm["fit"] and "warp_eval" not in mf
    assert not os.path.exists(run("warp_eval_fan")) and sorted(os.listdir(run("targets"))) == ["H+", "H-", "U"]
    assert not set(vse_s3.WARP_FLAGS) & set(json.load(open(run("args", "fan_fit.json"))))
    assert "warp_eval" not in json.load(open(run("args", "fan_eval.json")))
    assert "extent_veto_candidates" not in dm["ab"]["render_seen0"]["fit"]["free_space_guard"]   # diag arms: as before
    ref_all = json.load(open(run("fan_fit", "replay_ref.json")))
    assert all("se_W" in v for v in ref_all.values()) and mf["replay"]["per_arc"]["H-"]["scored_on"] == "W>0"
    for name, ncols in (("s3/grid_fan.jpg", 6), ("s3/grid_views_fan.jpg", 6), ("s3/grid_arc_H-.jpg", 11),
                        ("s3/grid_arc_H+.jpg", 11), ("s3/arcs/U/grid_masks.jpg", 10), ("s3/diag/grid_keydrop.jpg", 11)):
        assert name in grids and grids[name][0] >= 5 and len(grids[name][1]) == ncols, (name, grids.get(name))
    assert os.path.exists(run("replay_fan.jpg")) and os.path.exists(run("replay_fan.json"))
    # resumable: everything of the fan stage done -> nothing runs; a fan_fit flag change -> fan_fit and dependents
    assert vse_s3.run_steps(ctx, run, vse_s3.parse_cmds("fan")) == {}
    a_f = Namespace(**vars(a3))
    a_f.w_seen = 0.1
    assert vse_s3.stale_step(run, a_f)[0] == "fan_fit"
    # diag arms left out for time in the fan job run in the next diag run (the chain job); the done-file only then
    vse_s3.remove_done(run, "diag")
    a3.stop_at = __import__("time").time() + 5                           # no arm fits before --stop_at
    vse_s3.run_steps(ctx, run, ["diag"])
    part = json.load(open(run("diag", "partial.json")))
    assert not os.path.exists(run("diag", "metrics.json")) and all("skipped" in v for v in part["ab"].values())
    a3.stop_at = 0.0
    # ---------------- job B: chain (a fresh process: new context)
    a3.cmd = "chain"
    ctx = make_ctx()
    vse_s3.run_steps(ctx, run, ["chain_render"])
    cs = json.load(open(run("arcs", "chain_start.json")))
    assert cs["start"] == 61 and [int(k) for k in cs["tried"]] == [61]           # chain_k_min 0: the last frame
    cst = json.load(open(run("arcs", "C1", "stats.json")))
    assert cst["sources"] == 1 + 48 and cst["start_frame"] == 61
    cams = json.load(open(run("arcs", "C1", "cams.json")))["frames"]
    hp61 = vse_s3.arc_w2cs(ctx, "H+")[61]
    assert np.allclose(np.asarray(cams[0]["w2c"]), hp61, atol=1e-9)              # frame 0 = the start camera
    f0 = np.asarray(Image.open(run("arcs", "C1", "rgb_anchor", "00000.png")))    # = the fan-fitted render there
    g_fan, _, _ = vse_s2.load_state(ctx, run("fan_fit", "state.pt"))
    r_fan = vse_s2.render_np(vse_s3.arc_cams(ctx, "C1", run)[0], g_fan, ctx.pipe)[0]
    assert np.abs(f0.astype(int) - (r_fan.permute(1, 2, 0).numpy() * 255).round().astype(int)).max() <= 1
    _fake_vace_frames(run("arcs", "C1", "rgb_anchor"), run("arcs", "C1", "mask"), run("vace", "C1"))
    _moge_from_d0(vm.read_request(run("moge", "chain_request.json"), "moge"))
    vse_s3.run_steps(ctx, run, ["chain_fit", "chain_eval", "diag"])            # diag: the arms left by the fan job
    dm = json.load(open(run("diag", "metrics.json")))
    assert all("key_drop_db" in v for v in dm["ab"].values()) and len(dm["ab"]) == 3
    assert vse_s3.run_steps(ctx, run, ["diag"]) == {}                          # now done -> skip
    assert cm_guard_ok(run)
    cm = json.load(open(run("chain_fit", "metrics.json")))
    assert cm["locked_rows_check"]["all_equal"] and len(cm["accepted"]) == 16
    assert set(cm["fit"]["group_draws"]) == {"current", "replay"}
    mc = json.load(open(run("metrics_chain.json")))
    assert set(mc["replay"]["per_arc"]) == {"K0", "H+", "H-", "U", "C1"} and "replay_drop_le_0.5_per_arc" in mc["pass"]
    assert mc["replay"]["per_arc"]["H+"]["own_fit"] == "fan fit"
    for name, ncols in (("s3/grid_views.jpg", 7), ("s3/grid_arc_C1.jpg", 11), ("s3/arcs/C1/grid_masks.jpg", 10)):
        assert name in grids and grids[name][0] >= 5 and len(grids[name][1]) == ncols, (name, grids.get(name))
    assert grids["s3/grid_views.jpg"][1][:4] == ["Original GW", "after S2 (H+ arc fit)", "after fan fit",
                                                 "after chain fit"]
    assert vse_s3.run_steps(ctx, run, vse_s3.parse_cmds("chain")) == {}
    assert "warp_targets" not in cm and "warp_eval" not in mc and not os.path.exists(run("warp_eval_chain"))
    summ = _slurm_summary(run, "chain")
    assert "warp targets" not in summ and "warp_eval" not in summ
    _warp_dry_run(tmp_path, scene, g0, r2, kp, kf, run, a3, grids, monkeypatch)
    _loao_dry_run(ctx, run, r2, a3, monkeypatch, grids)
    _geo_dry_run(tmp_path, scene, g0, r2, kp, kf)
    # a rerun fan_render invalidates everything downstream (VACE outputs included), not the S2 run
    gone = vse_s3.invalidate_after(run, "fan_render")
    assert os.path.join("vace", "H-", "stats.json") in [os.path.normpath(g) for g in gone]
    assert not os.path.exists(run("metrics_chain.json")) and os.path.exists(os.path.join(r2.root, "arc_fit",
                                                                                         "metrics.json"))


def test_fan_start_orig_dry_run_cpu(tmp_path, monkeypatch):
    """--fan_start orig: the fan fit starts from the ORIGINAL model + key seeds + fan seeds (no S2 key state rows),
    the key lockout holds bit for bit against fan_fit/lock_ref.pt (fan_fit and fan_eval), the orig budget flags are
    recorded only with orig, and --record_views writes the fit video starting with the original GW."""
    import vse_s1
    import vse_s2
    from arguments import OptimizationParams as OP
    scene, g0, kp, kf, grids = _dry_env(tmp_path, monkeypatch)
    r2 = _s2_run(tmp_path, scene, g0, kp, kf)
    p3 = ArgumentParser()
    vse_s3.add_args(p3)
    run_dir = tmp_path / "s3o"
    a3 = p3.parse_args(["fan", "--run", str(run_dir), "--s2_run", r2.root, "--key_path", str(kp), "--keyframe",
                        str(kf), "--fan_iters", "8", "--fan_start", "orig", "--fan_iters_orig", "10",
                        "--record_views", "6", "--record_every", "4"] + COMMON)
    assert vse_s3.step_args(a3, "fan_fit")["fan_iters_orig"] == 10
    a_key = p3.parse_args(["fan", "--run", str(run_dir)] + COMMON)
    assert "fan_iters_orig" not in vse_s3.step_args(a_key, "fan_fit")
    assert vse_s3.step_args(a_key, "fan_fit")["fan_start"] == "key"
    assert "record_views" not in vse_s3.step_args(a3, "fan_fit")
    a3.diag_arms = "render_seen0"
    run = vse_s2.Run(str(run_dir))
    ctx = vse_s1.Ctx(scene=scene, g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=a3,
                     t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
    vse_s2.init_ctx(ctx, teacher=True)
    ctx.s2run = vse_s2.Run(r2.root)
    vse_s3.init_s3(ctx, run)
    vse_s3.run_steps(ctx, run, ["fan_render"])
    mreq = vm.read_request(run("moge", "fan_request.json"), "moge")
    for name in ("H-", "U"):
        _fake_vace_frames(run("arcs", name, "rgb_anchor"), run("arcs", name, "mask"), run("vace", name))
    _moge_from_d0(mreq)
    vse_s3.run_steps(ctx, run, ["fan_fit", "fan_eval"])
    fm = json.load(open(run("fan_fit", "metrics.json")))
    assert fm["fan_start"] == "orig" and fm["fit"]["start"]["fan_start"] == "orig"
    assert fm["fit"]["start"]["q0_lock"] is False and fm["fit"]["start"]["lockout_rows"] > 0
    assert fm["fit"]["planned"] == 10
    assert fm["locked_rows_check"]["all_equal"]
    assert os.path.exists(run("fan_fit", "lock_ref.pt"))
    ev = json.load(open(run("metrics_fan.json")))
    lk = ev.get("locked_rows_check") or next(v["locked_rows_check"] for v in ev.values()
                                             if isinstance(v, dict) and "locked_rows_check" in v)
    assert lk["all_equal"]
    st = torch.load(run("fan_fit", "state.pt"), map_location="cpu", weights_only=False)
    key_st = torch.load(os.path.join(r2.root, "key", "state.pt"), map_location="cpu", weights_only=False)
    assert "s2_q0" not in st["extras"] and "s2_q0" in key_st["extras"]     # no S2 key rows / Q0 in the start
    vd = [n for n in os.listdir(run("video", "frames")) if n.startswith("fit_fan_")]
    assert len(vd) == 1 and os.path.exists(run("video", vd[0] + ".mp4"))        # <= 6 views on the tiny scene
    frames = os.listdir(run("video", "frames", vd[0]))
    assert len(frames) >= 3 + 1 + 10 // 4                                   # 3 original + it 0 + every 4 its
    assert vse_s1.TRACE_EVERY == 100                                        # restored after the fit


# ====================================================================== V3 seqK (--fan_sources seq --fan_seq U)
def _seq_args(extra=(), run="/tmp/none"):
    p = ArgumentParser()
    vse_s3.add_args(p)
    return p.parse_args(["fan", "--run", str(run)] + list(extra))


SEQ_ON = ["--fan_sources", "seq", "--fan_seq", "U", "--cov_depth", "d0", "--k_colour", "warp"]


@needs_model
def test_fan_seq_flags_default_and_legacy(tmp_path):
    """--fan_sources k0 / --fan_seq U by default; a default run's records carry neither (nor the seq-only source /
    warp flags), so a record made before the flags (e.g. c_unc2_pkey05_it8k's) is not stale under the defaults;
    seq over it is a change from fan_render on (LEGACY_FLAGS fan_sources k0), k0 over a seq record is one too, and
    under seq the flags that shape H+'s targets as U's sources (and the multi-source warp knobs) are fan_render's."""
    run = __import__("vse_s2").Run(str(tmp_path))
    off = _seq_args(run=tmp_path)
    assert off.fan_sources == "k0" and off.fan_seq == "U"
    assert vse_s3.fan_seq_arcs(off) == []
    seq_only = set(vse_s3.FAN_SEQ_FLAGS) | set(vse_s3.SEQ_SOURCE_FLAGS) | set(vse_s3.SEQ_WARP_FLAGS)
    rec_r = vse_s3.step_args(off, "fan_render")
    assert not seq_only & set(rec_r)
    old_own = (__import__("vse_s2").FP_PREP | __import__("vse_s2").FP_ARC_RENDER
               | {"s2_run", "k_colour", "cov_depth", "seen_colour"})
    assert set(rec_r) == old_own                                          # the pre-V3 fan_render record, exactly
    for c in vse_s3.STEPS:                                                # no other step records the switches
        assert not set(vse_s3.FAN_SEQ_FLAGS) & set(vse_s3.step_args(off, c)), c
    for c in ("fan_render", "fan_fit", "fan_eval"):
        for f in vse_s3.DONE[c]:
            os.makedirs(os.path.dirname(run(f)), exist_ok=True)
            open(run(f), "w").write("{}")
        vse_s3.write_step_args(run, off, c)
    assert vse_s3.stale_step(run, off) == (None, {})                      # old record + new defaults: valid
    on = _seq_args(SEQ_ON, run=tmp_path)
    assert vse_s3.fan_seq_arcs(on) == ["U"]
    rec_s = vse_s3.step_args(on, "fan_render")
    assert rec_s["fan_sources"] == "seq" and rec_s["fan_seq"] == "U"
    assert set(vse_s3.SEQ_SOURCE_FLAGS) | set(vse_s3.SEQ_WARP_FLAGS) <= set(rec_s)
    assert not set(vse_s3.FAN_SEQ_FLAGS) & set(vse_s3.step_args(on, "fan_fit"))    # fan_fit's record unchanged
    assert vse_s3.step_args(on, "fan_fit") == vse_s3.step_args(
        Namespace(**{**vars(on), "fan_sources": "k0"}), "fan_fit")
    d0 = Namespace(**{**vars(off), "cov_depth": "d0", "k_colour": "warp"})        # the control arm's flags
    vse_s3.write_step_args(run, d0, "fan_render")
    assert vse_s3.stale_step(run, d0) == (None, {})
    assert vse_s3.stale_step(run, on) == ("fan_render", {"fan_sources": ["k0", "seq"]})
    vse_s3.write_step_args(run, on, "fan_render")                         # a seq record
    assert vse_s3.stale_step(run, on) == (None, {})
    assert vse_s3.stale_step(run, d0) == ("fan_render", {"fan_sources": ["seq", "k0"]})
    for k, v in (("w_b", 0.5), ("accept_k_share", 0.9), ("z_tol_rel", 0.1), ("chain_max_sources", 4)):
        assert vse_s3.stale_step(run, Namespace(**{**vars(on), k: v}))[0] == "fan_render", k
    # under k0 the multi-source knobs mean nothing for the fan (K0 alone): no fan step goes stale on them
    vse_s3.write_step_args(run, d0, "fan_render")
    assert vse_s3.stale_step(run, Namespace(**{**vars(d0), "z_tol_rel": 0.1, "chain_max_sources": 4})) == (None, {})


@needs_model
def test_fan_seq_refusals():
    """seq needs --cov_depth d0 and --k_colour warp, refuses --hold_arc H+, and only --fan_seq U is implemented;
    a non-default --fan_seq without seq is refused too."""
    assert vse_s3.fan_seq_arcs(_seq_args(SEQ_ON)) == ["U"]
    with pytest.raises(SystemExit, match="cov_depth d0"):
        vse_s3.fan_seq_arcs(_seq_args(["--fan_sources", "seq", "--k_colour", "warp"]))          # fitted (default)
    with pytest.raises(SystemExit, match="cov_depth d0"):
        vse_s3.fan_seq_arcs(_seq_args(["--fan_sources", "seq", "--k_colour", "warp", "--cov_depth", "fitted"]))
    with pytest.raises(SystemExit, match="k_colour warp"):
        vse_s3.fan_seq_arcs(_seq_args(["--fan_sources", "seq", "--cov_depth", "d0"]))          # render (default)
    with pytest.raises(SystemExit, match="only 'U'"):
        vse_s3.fan_seq_arcs(_seq_args(SEQ_ON + ["--fan_seq", "U,H-"]))
    with pytest.raises(SystemExit, match="hold_arc H\\+"):
        vse_s3.fan_seq_arcs(_seq_args(SEQ_ON + ["--hold_arc", "H+"]))
    assert vse_s3.fan_seq_arcs(_seq_args(SEQ_ON + ["--hold_arc", "U"])) == ["U"]
    with pytest.raises(SystemExit, match="needs --fan_sources seq"):
        vse_s3.fan_seq_arcs(_seq_args(["--fan_seq", "U,H-"]))
    with pytest.raises(SystemExit):
        _seq_args(["--fan_sources", "chain"])                             # argparse choices


def _toy_target(name, k, H=6, W=8, seed=0):
    g = torch.Generator().manual_seed(seed + k)
    rgb = ((torch.rand(3, H, W, generator=g) * 255).round() / 255).half()       # as load_targets returns it
    Wm = (torch.rand(H, W, generator=g) > 0.3).float()
    D = torch.rand(H, W, generator=g) + 1.0
    return {"name": f"{name}/{k:05d}", "rgb": rgb, "W": Wm, "K": Wm > 0.5, "D_hat": D, "D_mask": D > 1.5}


@needs_model
def test_seq_sources_check_and_as_stored():
    """as_stored quantizes like save_targets / load_targets; seq_sources_check: exact -> identical; 1/255 noise on
    a few pixels -> consistent, not identical; other frames or a real mask change -> refused."""
    prev = [_toy_target("H+", k) for k in (1, 5, 9)]
    raw = [{**t, "rgb": (t["rgb"].float() + 0.3 / 255).half(), "K": t["K"].clone()} for t in prev]   # pre-storage
    now = [vse_s3.as_stored(t) for t in raw]
    assert all(torch.equal(a["rgb"], b["rgb"]) for a, b in zip(prev, now))
    c = vse_s3.seq_sources_check(prev, now)
    assert c["identical"] and c["consistent"] and c["rgb_mismatch_px"] == 0 and c["pixels"] == 3 * 48
    noisy = [dict(t) for t in now]
    noisy[1]["rgb"] = noisy[1]["rgb"].clone()
    noisy[1]["rgb"][0, 0, 0] = noisy[1]["rgb"][0, 0, 0].float() + (1.0 / 255 if noisy[1]["rgb"][0, 0, 0] < 0.5
                                                                    else -1.0 / 255)
    c = vse_s3.seq_sources_check(prev, noisy)
    assert not c["identical"] and c["consistent"] and c["rgb_mismatch_px"] == 1
    c = vse_s3.seq_sources_check(prev, now[:2])
    assert not c["identical"] and not c["consistent"]
    bad = [dict(t) for t in now]
    bad[0]["K"] = ~bad[0]["K"]
    c = vse_s3.seq_sources_check(prev, bad)
    assert not c["consistent"] and c["k_mismatch_px"] == 48
    gone = [dict(t) for t in now]
    gone[2]["D_hat"], gone[2]["D_mask"] = None, None
    assert not vse_s3.seq_sources_check(prev, gone)["consistent"]



@needs_model
def test_fan_seq_dhat_u_owned_by_render(tmp_path):
    """--dhat_u / --dhat_u_tol shape H+'s U and through it W (> 0 = target_source's valid pixels): under seq a change
    of either is stale at fan_render (U's K changes), not at fan_fit alone (which would then refuse after its slot is
    spent); under k0 they stay fan_fit's only (the control's records and c_unc2's are unchanged)."""
    run = __import__("vse_s2").Run(str(tmp_path))
    assert {"dhat_u", "dhat_u_tol"} <= set(vse_s3.SEQ_SOURCE_FLAGS)
    on = _seq_args(SEQ_ON, run=tmp_path)
    d0 = Namespace(**{**vars(_seq_args(run=tmp_path)), "cov_depth": "d0", "k_colour": "warp"})
    assert on.dhat_u == "warp" and on.dhat_u_tol == 0.01                  # today's defaults
    assert not {"dhat_u", "dhat_u_tol"} & set(vse_s3.step_args(d0, "fan_render"))
    assert {"dhat_u", "dhat_u_tol"} <= set(vse_s3.step_args(d0, "fan_fit"))
    assert {"dhat_u", "dhat_u_tol"} <= set(vse_s3.step_args(on, "fan_fit"))   # fan_fit keeps recording them
    for c in ("fan_render", "fan_fit"):
        for f in vse_s3.DONE[c]:
            os.makedirs(os.path.dirname(run(f)), exist_ok=True)
            open(run(f), "w").write("{}")
    for args in (on, d0):
        vse_s3.write_step_args(run, args, "fan_render")
        vse_s3.write_step_args(run, args, "fan_fit")
        assert vse_s3.stale_step(run, args) == (None, {})
    vse_s3.write_step_args(run, on, "fan_render")
    vse_s3.write_step_args(run, on, "fan_fit")
    for k, v in (("dhat_u", "none"), ("dhat_u_tol", 0.0101)):
        assert vse_s3.stale_step(run, Namespace(**{**vars(on), k: v})) == ("fan_render", {k: [getattr(on, k), v]})
    vse_s3.write_step_args(run, d0, "fan_render")
    vse_s3.write_step_args(run, d0, "fan_fit")
    for k, v in (("dhat_u", "none"), ("dhat_u_tol", 0.0101)):
        assert vse_s3.stale_step(run, Namespace(**{**vars(d0), k: v})) == ("fan_fit", {k: [getattr(d0, k), v]})


@needs_model
def test_seq_sources_check_w_and_u():
    """seq_sources_check also compares the W values and U the fit reads: a W change that keeps W > 0 (U from another
    --dhat_u_tol) is not identical, beyond the tolerance not consistent; U present on other frames is refused;
    as_stored rounds U to fp16 like save_targets."""
    g = torch.Generator().manual_seed(7)
    prev = []
    for k in (1, 5, 9):
        t = _toy_target("H+", k)
        t["U"] = torch.rand(6, 8, generator=g).half().float()
        t["W"] = (t["W"] * (0.5 + t["U"])).half().float()                 # graded W, as gen_weight_map with U
        prev.append(t)
    raw = [{**t, "U": t["U"] * (1 + 1e-5)} for t in prev]                 # fp32 build: rounds back to the stored
    now = [vse_s3.as_stored(t) for t in raw]
    assert all(torch.equal(a["U"], b["U"]) for a, b in zip(prev, now))
    c = vse_s3.seq_sources_check(prev, now)
    assert c["identical"] and c["consistent"] and c["w_max_abs_diff"] == 0.0 and c["u_max_abs_diff"] == 0.0
    small = [dict(t) for t in now]
    small[1]["W"] = torch.where(small[1]["W"] > 0, small[1]["W"] + 0.004, small[1]["W"])
    small[1]["U"] = small[1]["U"] + 0.004
    c = vse_s3.seq_sources_check(prev, small)
    assert c["w_pos_mismatch_px"] == 0 and c["w_max_abs_diff"] > 0 and c["u_max_abs_diff"] > 0
    assert not c["identical"] and c["consistent"]
    big = [dict(t) for t in now]
    big[0]["W"] = torch.where(big[0]["W"] > 0, big[0]["W"] * 0.5 + 1e-3, big[0]["W"])   # same sign, other values
    c = vse_s3.seq_sources_check(prev, big)
    assert c["w_pos_mismatch_px"] == 0 and not c["identical"] and not c["consistent"]
    bigu = [dict(t) for t in now]
    bigu[2]["U"] = bigu[2]["U"] * 0.5
    c = vse_s3.seq_sources_check(prev, bigu)
    assert c["w_max_abs_diff"] == 0.0 and not c["identical"] and not c["consistent"]
    nou = [dict(t) for t in now]
    nou[0]["U"] = None
    c = vse_s3.seq_sources_check(prev, nou)
    assert c["u_presence_mismatch"] == 1 and not c["consistent"]
    assert vse_s3.as_stored({**prev[0], "U": None})["U"] is None
    assert "U" not in _toy_target("H+", 1) and vse_s3.seq_sources_check(
        [_toy_target("H+", 1)], [vse_s3.as_stored(_toy_target("H+", 1))])["identical"]   # targets without U

@needs_model
def test_k_by_owner(tmp_path):
    """K share per owner from the stored src (index + 1, 0 = none) and cls maps: K0 / H+ / none (K by hole filling)."""
    from PIL import Image
    import vse_s2
    run = vse_s2.Run(str(tmp_path))
    src = np.zeros((4, 5), np.uint8)
    src[0, :] = 1                      # source 0 = K0
    src[1, :] = 2                      # source 1 = H+ target
    src[2, :] = 3                      # source 2 = H+ target
    cls = np.full((4, 5), vm.G_CLS, np.uint8)
    cls[0:2, :] = vm.K_CLS
    cls[2, :2] = vm.K_CLS              # K from source 2
    cls[3, :1] = vm.K_CLS              # K with no source (hole filling)
    for sub, arr in (("src", src), ("cls", cls)):
        os.makedirs(run("arcs", "U", sub))
        Image.fromarray(arr).save(run("arcs", "U", sub, "00001.png"))
    per = [{"frame": 1}]
    labels = vse_s3.k_by_owner(run, "U", per, ["K0", "H+", "H+"])
    assert labels == ["K0", "H+", "none"]
    sh = per[0]["K_by_owner"]
    assert sh == pytest.approx({"K0": 5 / 20, "H+": 7 / 20, "none": 1 / 20})
    assert sum(sh.values()) == pytest.approx(float((cls == vm.K_CLS).mean()))
    assert vse_s3.k_owner_mean(per, labels, 1) == pytest.approx(sh)
    assert vse_s3.k_owner_mean(per, labels, 0) == {"K0": None, "H+": None, "none": None}


def test_fan_seq_dry_run_cpu(tmp_path, monkeypatch):
    """--fan_sources seq --fan_seq U (V3 smoke scope) on the toy scene, next to its d0 control (k0): fan_render builds
    and stores H+'s 16 targets with fan_fit's own call, U warps K0 + those targets (17 sources, K by owner recorded),
    H- is rendered exactly as in the control (byte-identical files); fan_fit rebuilds H+, finds the stored ones
    identical and fits them; a changed targets/H+/ file makes fan_fit refuse; the slurm summary prints the seq line."""
    import vse_s1
    import vse_s2
    from arguments import OptimizationParams as OP
    from PIL import Image
    n0 = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        scene, g0, kp, kf, grids = _dry_env(tmp_path, monkeypatch)
        r2 = _s2_run(tmp_path, scene, g0, kp, kf)
        p3 = ArgumentParser()
        vse_s3.add_args(p3)

        def setup(sub, extra):
            a = p3.parse_args(["fan", "--run", str(tmp_path / sub), "--s2_run", r2.root, "--key_path", str(kp),
                               "--keyframe", str(kf), "--fan_iters", "8", "--cov_depth", "d0", "--k_colour", "warp",
                               "--chain_max_sources", "3"] + extra + COMMON)
            a.diag_arms = "render_seen0"
            run = vse_s2.Run(a.run)
            ctx = vse_s1.Ctx(scene=scene, g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=a,
                             t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
            vse_s2.init_ctx(ctx, teacher=True)
            ctx.s2run = vse_s2.Run(r2.root)
            vse_s3.init_s3(ctx, run)
            return a, run, ctx
        ac, runc, ctxc = setup("s3_ctrl", [])
        vse_s3.run_steps(ctxc, runc, ["fan_render"])
        assert not os.path.exists(runc("targets", "H+"))                  # k0: fan_render builds no target
        assert "seq" not in json.load(open(runc("arcs", "fan_render.json")))
        a, run, ctx = setup("s3_seq", ["--fan_sources", "seq", "--fan_seq", "U"])
        vse_s3.run_steps(ctx, run, ["fan_render"])
        fr = json.load(open(run("arcs", "fan_render.json")))
        sq = fr["seq"]
        assert fr["fan_sources"] == "seq" and sq["arcs"] == ["U"]
        acc = vse_s2.accepted_frames(ctx)
        assert sq["sources"] == 1 + len(acc) == 17 and len(sq["h_plus_targets"]) == 16
        assert vse_s3.stored_frames(run, "H+") == acc
        assert sq["h_plus_targets_digest"] == vse_s3.dir_digest(run("targets", "H+"))
        rec = json.load(open(run("args", "fan_render.json")))
        assert rec["fan_sources"] == "seq" and rec["chain_max_sources"] == 3
        st = json.load(open(run("arcs", "U", "stats.json")))
        assert st["fan_sources"] == "seq" and st["source_names"][0] == ctx.key.image_name
        assert st["source_names"][1:] == sq["h_plus_targets"] and len(st["source_names"]) == 17   # acceptance order
        for p in st["per_frame"][1:]:
            assert sum(p["K_by_owner"].values()) == pytest.approx(p["K"], abs=1e-6)
            assert p["warp"]["sources"] == 1 + 3                          # K0 + --chain_max_sources nearest
        km = st["k_by_owner_mean_kept"]
        assert set(km) == {"K0", "H+", "none"} and km == sq["k_by_owner_mean_kept"]["U"]
        print("seqK toy K share by owner (U, kept mean):", km)
        sh = json.load(open(run("arcs", "H-", "stats.json")))
        assert sh["sources"] == "K0 only" and "K_by_owner" not in sh["per_frame"][1]
        bc, bs = _files_bytes(runc("arcs", "H-")), _files_bytes(run("arcs", "H-"))
        assert set(bc) == set(bs)
        # H-: K0 only, exactly as the control (the request differs only in the run dir it names)
        assert [f for f in bc if f not in ("stats.json", "vace_request.json") and bc[f] != bs[f]] == []
        assert bc["vace_request.json"].replace(runc.root.encode(), b"R") == \
            bs["vace_request.json"].replace(run.root.encode(), b"R")
        assert json.load(open(runc("arcs", "H-", "stats.json")))["per_frame"] == sh["per_frame"]
        srcU = np.stack([np.asarray(Image.open(run("arcs", "U", "src", f"{k:05d}.png"))) for k in range(1, 62, 4)])
        assert srcU.max() <= 17
        assert km["H+"] > 0.0                  # some of U's K is copied from H+ (toy scene: small, U sees little)
        for name in ("H-", "U"):
            _fake_vace_frames(run("arcs", name, "rgb_anchor"), run("arcs", name, "mask"), run("vace", name))
        _moge_from_d0(vm.read_request(run("moge", "fan_request.json"), "moge"))
        dig0 = vse_s3.dir_digest(run("targets", "H+"))
        vse_s3.run_steps(ctx, run, ["fan_fit", "fan_eval"])
        assert vse_s3.dir_digest(run("targets", "H+")) == dig0             # the stored files U copied: untouched
        fm = json.load(open(run("fan_fit", "metrics.json")))
        chk = fm["arcs"]["H+"]["seq_sources_check"]
        assert chk["identical"] and chk["consistent"] and chk["files_unchanged"]
        assert fm["seq"]["h_plus_targets_identical"] and fm["seq"]["arcs"] == ["U"]
        assert fm["targets"] == 1 + 3 * 16
        out = _slurm_summary(run, "fan")
        assert "seqK: arcs ['U']" in out and "identical to the sources: True" in out
        # a targets/H+/ file changed after fan_render: fan_fit refuses (U was warped from the old one)
        p0 = run("targets", "H+", "rgb", f"{acc[0]:05d}.png")
        im = np.asarray(Image.open(p0)).copy()
        im[0, 0] = 255 - im[0, 0]
        Image.fromarray(im).save(p0)
        vse_s3.remove_done(run, "fan_fit")
        with pytest.raises(SystemExit, match="fan_sources seq"):
            vse_s3.run_steps(ctx, run, ["fan_fit"])
    finally:
        torch.set_num_threads(n0)


def test_stop_after_fan(tmp_path):
    """slurm/vse_s3.sh STOP_AFTER for STAGE=fan: the fan node loop stops right after the named node (job A
    STOP_AFTER=moge_fan = render + VACE + MoGe), and a resubmit without STOP_AFTER runs only the fit node (job B).
    The block is extracted verbatim from the script and run with stub step helpers (as test_g3's k1 block test)."""
    txt = (ROOT / "slurm" / "vse_s3.sh").read_text()
    assert "# ---- fan nodes" in txt and "# ---- end fan nodes" in txt
    # the block's own header line (the script header also names '# ---- fan nodes' in a comment)
    chunk = txt.split("\n# ---- fan nodes (", 1)[1].split("\n", 1)[1].split("# ---- end fan nodes", 1)[0]
    stubs = """
set -eu
RUN="$1"; LOG="$RUN/log.txt"
mark() { local n=$1; shift; local all=1 f
  for f in "$@"; do [ -f "$RUN/$f" ] || all=0; done
  if [ "$all" = 1 ]; then echo "skip $n" >> "$LOG"; else echo "run $n" >> "$LOG"
    for f in "$@"; do mkdir -p "$RUN/$(dirname "$f")"; : > "$RUN/$f"; done; fi; }
gw_step() { local s=$1; shift; mark "$s" "$@"; }
moge_step() { mark "$1" "$3"; }
vace_step() { local n=$1; shift; local a fs=(); for a in "$@"; do fs+=("vace/$a/stats.json"); done; mark "$n" "${fs[@]}"; }
"""
    runner = stubs + chunk + '\nFAN_STOPPED=0\nrun_fan_nodes\necho "stopped=$FAN_STOPPED" >> "$LOG"\n'

    def go(stop_after):
        r = subprocess.run(["bash", "-c", runner, "bash", str(tmp_path)], env={**os.environ, "STOP_AFTER": stop_after},
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return (tmp_path / "log.txt").read_text().splitlines()
    log1 = go("moge_fan")
    assert log1 == ["run fan_render", "run vace_fan", "run moge_fan", "stopped=1"]
    log2 = go("")
    assert log2[len(log1):] == ["skip fan_render", "skip vace_fan", "skip moge_fan", "run fan_fit,fan_eval,diag",
                                "stopped=0"]
    # the guard outside the block: STAGE=fan accepts only its own stop nodes, k1 keeps K1_NODE_ORDER
    assert 'FAN_STOP_NODES="fan_render vace_fan moge_fan"' in txt
    assert ('K1_NODE_ORDER="k1_keep qwen_k1 k1_edit moge_k1 k1_render vace_k1 moge_k1_arcs k1_fit k1_compose '
            'qwen_k1_s2 k1_compose2"') in txt


# ====================================================================== V6: far chain windows + refit_all
@pytest.fixture
def chain_reset():
    """DONE / PARTIAL / CHAIN / SOURCE_RANK are module state (as apply_compose_tag's): back to C1 after a V6 test."""
    yield
    if vse_s3 is not None:
        vse_s3.apply_chain_arc(None)


def _v6_args(extra=(), run="/tmp/none"):
    p = ArgumentParser()
    vse_s3.add_args(p)
    return p.parse_args(["fan", "--run", str(run)] + list(extra))


V6_ON = ["--cov_depth", "d0", "--k_colour", "warp", "--chain_frame0", "target", "--chain_priority", "hop"]


def _touch(run, rel, obj=None):
    os.makedirs(os.path.dirname(run(rel)), exist_ok=True)
    json.dump({} if obj is None else obj, open(run(rel), "w"))


@needs_model
def test_chain_registry(chain_reset):
    """The V6 names, parents, ancestors, uids (disjoint from every other uid base and from each other), registry
    motions, hops, and the stale scope (a C1 / fan / k1 job never compares the refit's records)."""
    s3 = vse_s3
    assert s3.CHAIN_ORDER[:5] == ["C1", "C1m", "C2", "C2m", "C3"] and len(s3.CHAIN_ORDER) == 18
    assert [s3.chain_parent_of(x) for x in ("C1", "C1m", "C2", "C3m")] == ["H+", "H-", "C1", "C2m"]
    assert s3.chain_ancestors("C3") == ["C1", "C2"] and s3.chain_ancestors("C1m") == []
    assert s3.chain_descendants("C1")[:2] == ["C2", "C3"] and "C2m" not in s3.chain_descendants("C1")
    for bad in ("C0", "C10", "K1H+", "H+", "C1mm"):
        assert not s3.is_chain(bad)
        with pytest.raises(SystemExit):
            s3.chain_parent_of(bad)
    assert s3.UID["C1"] == 21300 and s3.UID["C2"] == 22000 and s3.UID["C9"] == 22700 and s3.UID["C1m"] == 24000
    used = set(range(20000, 21200)) | set(range(21200, 21281)) | set(range(21390, 21700)) | set(range(21900, 21981)) \
        | set(range(23000, 23260)) | set(range(23900, 23981)) | set(range(29000, 29006)) | set(range(30000, 40000))
    seen = set()
    for x in s3.CHAIN_ORDER:
        r = set(range(s3.UID[x], s3.UID[x] + 81))
        assert not r & seen, x
        if x != "C1":
            assert not r & used, x
        seen |= r
    assert s3.chain_motion_of("C1") == tuple(s3.ARC_PARAMS["H+"])
    assert s3.chain_motion_of("C1m") == (-25.0, 0.0, 1.0) and s3.chain_motion_of("C2") == (25.0, 0.0, 1.0)
    assert s3.chain_motion_of("C2", "parent") == tuple(s3.ARC_PARAMS["H+"])          # C1's registry motion
    assert s3.chain_motion_of("C1m", "parent") == tuple(s3.ARC_PARAMS["H-"])
    assert s3.chain_motion_of("C2m", "parent") == (-25.0, 0.0, 1.0)
    assert s3.chain_motion_of("C3", "32.8,0,1") == (32.8, 0.0, 1.0)
    for bad in ("25,0", "25,0,0", "a,b,c"):
        with pytest.raises(SystemExit):
            s3.chain_motion_of("C2", bad)
    assert [s3.chain_hop(x) for x in ("K0", "H+", "U", "C1", "C1m", "C2m", "C9")] == [0, 1, 1, 2, 2, 3, 10]
    # stale scope: a C1 / fan / k1 job never compares the refit's records; a window job its own; a refit job its own
    a = _v6_args()
    for cmds in (["chain_render"], ["fan_fit", "fan_eval"], ["k1_keep"], []):
        sc = s3.stale_scope(a, cmds)
        assert not set(sc) & set(s3.REFIT_STEPS) and "chain_render" in sc and "k1_keep" in sc
    assert s3.stale_scope(a, ["refit_all_fit"]) == s3.FAN_NODES + ("diag",) + s3.REFIT_STEPS
    assert s3.stale_scope(_v6_args(["--chain_arc", "C2"] + V6_ON), ["chain_render"]) == \
        s3.FAN_NODES + ("diag",) + s3.CHAIN_STEPS


@needs_model
def test_chain_config_refusals(chain_reset):
    s3 = vse_s3
    cfg = s3.chain_config(_v6_args())
    assert cfg == {"arc": "C1", "parent": "H+", "motion": tuple(s3.ARC_PARAMS["H+"]), "uid0": 21300, "v6": False}
    with pytest.raises(SystemExit, match="chain_parent"):
        s3.chain_config(_v6_args(["--chain_parent", "H-"]))
    assert s3.chain_config(_v6_args(["--chain_parent", "C1", "--chain_arc", "C2"] + V6_ON))["parent"] == "C1"
    for bad in (["--chain_frame0", "target"], ["--chain_frame0", "target", "--cov_depth", "d0"],
                ["--chain_priority", "hop", "--k_colour", "warp"], ["--chain_arc", "C1m"]):
        with pytest.raises(SystemExit, match="cov_depth d0"):
            s3.chain_config(_v6_args(bad))
    with pytest.raises(SystemExit, match="hold_arc"):
        s3.chain_config(_v6_args(V6_ON + ["--hold_arc", "U"]))
    with pytest.raises(SystemExit):
        s3.chain_config(_v6_args(["--chain_arc", "C10"] + V6_ON))
    assert s3.chain_config(_v6_args(["--chain_arc", "C2m"] + V6_ON))["motion"] == (-25.0, 0.0, 1.0)


@needs_model
def test_chain_records_default_and_legacy(tmp_path, chain_reset):
    """Defaults: chain_render's record is the pre-V6 key set, no V6 / refit flag lands in any other record and
    fan_fit's record does not move with them; per-arc record names; an old C1 record is not stale at the defaults
    and stale under a V6 flag; a V6 record is stale under the defaults (reverse fill); refit_all_fit = fan_fit's
    record + the refit flags; a refit record made with other refit flags is never stale in a C1 job."""
    s3 = vse_s3
    run = __import__("vse_s2").Run(str(tmp_path))
    a = _v6_args(run=tmp_path)
    assert sorted(s3.step_args(a, "chain_render")) == ["chain_k_min", "chain_max_sources", "cov_depth",
                                                       "seen_colour", "z_tol_rel"]
    new = set(s3.CHAIN_V6_FLAGS) | set(s3.REFIT_NEW_FLAGS) | {"chain_parent"}
    for c in s3.STEPS:
        rec = s3.step_args(a, c)
        if c == "refit_all_fit":
            assert set(s3.REFIT_NEW_FLAGS) <= set(rec) and not set(s3.CHAIN_V6_FLAGS) & set(rec)
        else:
            assert not new & set(rec), c
    same = _v6_args(["--chain_frame0", "target", "--chain_priority", "hop", "--chain_sources", "fan",
                     "--chain_motion", "parent", "--refit_iters_orig", "12000", "--refit_time_s_orig", "9.0",
                     "--refit_arcs", "C1", "--refit_chain_seeds", "0", "--chain_parent", "H+"], run=tmp_path)
    for c in s3.STEPS:                                 # only chain_render / refit_all_fit records move with them
        if c not in ("chain_render", "refit_all_fit"):
            assert s3.step_args(same, c) == s3.step_args(a, c), c
    av = _v6_args(V6_ON + ["--refit_iters_orig", "12000", "--refit_arcs", "C1", "--chain_parent", "H+"], run=tmp_path)
    assert s3.step_args(av, "refit_all_fit") == {**s3.step_args(av, "fan_fit"),
                                                 **{k: getattr(av, k) for k in s3.REFIT_NEW_FLAGS}}
    rv = s3.step_args(av, "chain_render")
    assert {k: rv[k] for k in s3.CHAIN_V6_FLAGS} == {"chain_arc": "C1", "chain_frame0": "target", "chain_sources": "all",
                                                     "chain_motion": "", "chain_priority": "hop"}
    assert "chain_parent" not in rv and "chain_parent" in s3.FP_IGNORE
    a2 = _v6_args(["--chain_arc", "C2"] + V6_ON)
    assert s3.record_name(a, "chain_render") == "chain_render" and s3.record_name(a2, "chain_render") == \
        "chain_render_C2"
    assert s3.record_name(a2, "chain_targets") == "chain_targets_C2" and s3.record_name(a2, "k1_compose") == \
        "k1_compose" and s3.record_name(a2, "fan_fit") == "fan_fit"
    assert s3.step_args(a2, "chain_targets") == {}
    # an old C1 chain_render record: not stale at the defaults, stale under --chain_frame0 target
    _touch(run, "moge/chain_request.json")
    s3.write_step_args(run, a, "chain_render")
    assert s3.stale_step(run, a) == (None, {})
    av2 = _v6_args(["--chain_frame0", "target", "--cov_depth", "d0", "--k_colour", "warp"], run=tmp_path)
    c, diff = s3.stale_step(run, av2)
    assert c == "chain_render" and diff["chain_frame0"] == ["fit", "target"]
    s3.write_step_args(run, av2, "chain_render")                       # a V6 record ...
    c, diff = s3.stale_step(run, Namespace(**{**vars(av2), "chain_frame0": "fit"}))   # ... under the defaults
    assert c == "chain_render" and diff == {"chain_frame0": ["target", "fit"]}
    # a refit record made with --refit_iters_orig 12000: never stale (never deleted) in a C1 job, stale in its own
    for f in s3.DONE["refit_all_fit"]:
        _touch(run, f)
    s3.write_step_args(run, av2, "chain_render")
    s3.write_step_args(run, Namespace(**{**vars(av2), "refit_iters_orig": 12000}), "refit_all_fit")
    assert s3.stale_step(run, av2, steps=s3.stale_scope(av2, ["chain_render"])) == (None, {})
    assert s3.stale_step(run, av2, steps=s3.stale_scope(av2, ["refit_all_fit"])) == \
        ("refit_all_fit", {"refit_iters_orig": [12000, 0]})
    s3.invalidate_stale(run, av2, s3.FAN_NODES, steps=s3.stale_scope(av2, ["chain_render"]))
    assert os.path.exists(run("refit_all_fit", "metrics.json"))


@needs_model
def test_apply_chain_arc_done_files(chain_reset):
    s3 = vse_s3
    legacy = {"chain_render": ["moge/chain_request.json"], "vace_chain": ["vace/C1/stats.json"],
              "moge_chain": ["moge/chain_done.json"], "chain_targets": ["chain_targets/C1.json"],
              "chain_fit": ["chain_fit/metrics.json"], "chain_eval": ["metrics_chain.json"]}
    assert {n: s3.DONE[n] for n in s3.CHAIN_NODES} == legacy
    assert s3.PARTIAL["chain_targets"] == ["targets/C1/index.json"]
    cfg = s3.apply_chain_arc(_v6_args(["--chain_arc", "C2"] + V6_ON))
    assert cfg["v6"] and (s3.CHAIN, s3.PARENT, s3.CHAIN_MOTION) == ("C2", "C1", (25.0, 0.0, 1.0))
    assert s3.DONE["chain_render"] == ["moge/chain_C2_request.json"] and s3.DONE["vace_chain"] == ["vace/C2/stats.json"]
    assert s3.DONE["moge_chain"] == ["moge/chain_C2_done.json"] and s3.DONE["chain_targets"] == ["chain_targets/C2.json"]
    assert s3.PARTIAL["chain_targets"] == ["targets/C2/index.json"] and s3.SOURCE_RANK is not None
    s3.apply_chain_arc(None)
    assert {n: s3.DONE[n] for n in s3.CHAIN_NODES} == legacy and (s3.CHAIN, s3.PARENT) == ("C1", "H+")
    assert s3.SOURCE_RANK is None and s3.PARTIAL["chain_targets"] == ["targets/C1/index.json"]
    s3.apply_chain_arc(_v6_args())                                         # defaults: C1, nearest
    assert s3.SOURCE_RANK is None and {n: s3.DONE[n] for n in s3.CHAIN_NODES} == legacy
    # graph: the new nodes sit after their inputs; the k1 chain and the chain stage are unchanged
    no = s3.NODE_ORDER
    assert no.index("chain_targets") == no.index("moge_chain") + 1
    assert no[no.index("chain_eval") + 1:no.index("chain_eval") + 3] == ["refit_all_fit", "refit_all_eval"]
    assert s3.dependents("k1_keep") == ["qwen_k1", "k1_edit", "moge_k1", "k1_render", "vace_k1", "moge_k1_arcs",
                                        "k1_fit", "k1_eval"]
    assert {"chain_targets", "refit_all_fit", "refit_all_eval"} <= set(s3.dependents("fan_fit"))
    assert s3.dependents("chain_targets") == [] and "chain_fit" in s3.dependents("moge_chain")
    assert s3.parse_cmds("chain") == ["chain_render", "chain_fit", "chain_eval", "diag"]
    assert s3.parse_cmds("refit_all") == ["refit_all_fit", "refit_all_eval"]
    assert s3.FUNCS["chain_targets"] is s3.step_chain_targets and s3.FUNCS["refit_all_eval"] is s3.step_refit_all_eval


def _fake_window(run, x, src=(), digests=None):
    """Files only: the done-files of window x (chain_render .. chain_eval), its stored-target index + one target file,
    arcs/<x>/stats.json with the recorded source_arcs / source_digests."""
    s3 = vse_s3
    for n in s3.CHAIN_NODES:
        for f in s3.chain_done(x)[n] + s3.chain_partial(x).get(n, []):
            _touch(run, f)
    os.makedirs(run("targets", x, "rgb"), exist_ok=True)
    open(run("targets", x, "rgb", "00001.png"), "wb").write(x.encode())
    _touch(run, f"arcs/{x}/stats.json", {"source_arcs": list(s3.FAN) + list(src),
                                         "source_digests": digests or {}})


@needs_model
def test_chain_sources_order(tmp_path, chain_reset):
    """Fixed order (no cycles): a window takes sources only from arcs EARLIER in CHAIN_ORDER whose chain_targets is
    done; a list naming a later or not-done arc is refused."""
    s3 = vse_s3
    run = __import__("vse_s2").Run(str(tmp_path))
    for spec in ("all", "fan", "ancestors"):
        assert s3.chain_sources_of(run, "C1", spec) == []
    _fake_window(run, "C1")
    _fake_window(run, "C1m", ["C1"])
    assert s3.chain_sources_of(run, "C1", "all") == []                     # C1m is done but later than C1
    assert s3.chain_sources_of(run, "C1m", "all") == ["C1"]
    assert s3.chain_sources_of(run, "C2", "all") == ["C1", "C1m"]
    assert s3.chain_sources_of(run, "C2", "ancestors") == ["C1"] and s3.chain_sources_of(run, "C2", "fan") == []
    assert s3.chain_sources_of(run, "C2", "C1m,C1") == ["C1", "C1m"]          # returned in CHAIN_ORDER
    for arc, spec in (("C1", "C1m"), ("C1m", "C2"), ("C3", "C2m"), ("C2", "U")):
        with pytest.raises(SystemExit, match="chain_sources"):
            s3.chain_sources_of(run, arc, spec)


@needs_model
def test_chain_users_and_invalidation(tmp_path, chain_reset):
    """Files only. C1, C1m (warped from C1), C2 (child of C1, warped from C1 + C1m) and a refit over the three: a C1
    chain_render rerun removes C1m (a source user), C2 (a descendant) and the refit; C1's chain_fit / chain_eval /
    diag reruns and a verify-mode chain_targets remove nothing of the others; fan_fit removes every window;
    check_chain_sources refuses after a C1 target file changes."""
    s3 = vse_s3
    run = __import__("vse_s2").Run(str(tmp_path))

    def build():
        _fake_window(run, "C1")
        _fake_window(run, "C1m", ["C1"], {"C1": s3.dir_digest(run("targets", "C1"))})
        _fake_window(run, "C2", ["C1", "C1m"], {"C1": s3.dir_digest(run("targets", "C1")),
                                                "C1m": s3.dir_digest(run("targets", "C1m"))})
        for n in ("fan_render", "vace_fan", "moge_fan", "fan_fit", "fan_eval", "refit_all_eval"):
            for f in s3.DONE[n]:
                _touch(run, f)
        _touch(run, "refit_all_fit/metrics.json", {"chain_arcs": ["C1", "C1m", "C2"]})

    def alive(x):
        return all(os.path.exists(run(f)) for n in s3.CHAIN_NODES for f in s3.chain_done(x)[n])
    refit = lambda: os.path.exists(run("refit_all_fit", "metrics.json"))      # noqa: E731
    build()
    s3.apply_chain_arc(_v6_args(V6_ON))
    # users of C1: C1m (warped from it) and C2 (its child) + theirs; of C2: its descendants only (no one copied it)
    assert {"C1m", "C2"} <= set(s3.chain_users(run, "C1")) and "C1" not in s3.chain_users(run, "C1")
    assert s3.chain_users(run, "C2") == s3.chain_descendants("C2") and "C2m" in s3.chain_users(run, "C1m")
    for node in ("chain_fit", "chain_eval", "diag"):
        s3.invalidate_after(run, node)
        assert alive("C1m") and alive("C2") and refit(), node
    for n in ("chain_fit", "chain_eval"):
        for f in s3.DONE[n]:
            _touch(run, f)
    assert s3.invalidate_after(run, "chain_targets") == [] and alive("C1m") and alive("C2") and refit()   # verify
    s3.check_chain_sources(run, ["C1m", "C2"])
    open(run("targets", "C1", "rgb", "00001.png"), "wb").write(b"changed")
    with pytest.raises(SystemExit, match="older targets"):
        s3.check_chain_sources(run, ["C2"])
    gone = s3.invalidate_after(run, "chain_render")
    assert not alive("C1m") and not alive("C2") and not refit() and not os.path.exists(run("metrics_refit_all.json"))
    assert not os.path.exists(run("targets", "C2", "index.json")) and "vace/C1m/stats.json" in gone
    # C1m's VACE reruns: its users (C2, warped from C1m) and the refit go, C1 stays
    build()
    s3.apply_chain_arc(_v6_args(["--chain_arc", "C1m"] + V6_ON))
    s3.remove_done(run, "vace_chain")
    s3.invalidate_after(run, "vace_chain")
    assert alive("C1") and not alive("C2") and not refit()
    assert not os.path.exists(run("moge", "chain_C1m_done.json"))           # its own DEPS
    # a fan node: every window's files (the configured one's through DEPS)
    build()
    s3.apply_chain_arc(_v6_args(V6_ON))
    s3.invalidate_after(run, "fan_fit")
    assert not any(os.path.exists(run(f)) for x in ("C1", "C1m", "C2") for n in s3.CHAIN_NODES
                   for f in s3.chain_done(x)[n]) and not refit()


@needs_model
def test_source_order_hop(chain_reset):
    """SOURCE_RANK None = today's order (key first, then nearest) exactly; hop = key first, then fewest hops, nearest
    within a hop; nearest_priority (the fit / eval steps) resets it; k1_warp's call is the None path."""
    s3 = vse_s3
    names = ["key/K0", "arc_C2/05", "arc_C1/05", "arc_H+/05", "arc_U/09", "arc_C1m/61"]
    centres = [np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([2.0, 0, 0]), np.array([3.0, 0, 0]),
               np.array([4.0, 0, 0]), np.array([1.5, 0, 0])]
    tc = np.array([0.0, 0, 0])
    assert s3.SOURCE_RANK is None
    near = s3.source_order(names, centres, tc, "key/K0")
    assert near == [0, 1, 5, 2, 3, 4]
    s3.apply_chain_arc(_v6_args(V6_ON))
    hop = s3.source_order(names, centres, tc, "key/K0")
    assert hop == [0, 3, 4, 5, 2, 1]                     # K0; H+, U (hop 1); C1m, C1 (hop 2, nearest first); C2
    s3.nearest_priority()
    assert s3.source_order(names, centres, tc, "key/K0") == near
    s3.apply_chain_arc(_v6_args(["--chain_priority", "nearest", "--cov_depth", "d0", "--k_colour", "warp"]))
    assert s3.SOURCE_RANK is None and s3.source_order(names, centres, tc, "key/K0") == near


@needs_model
def test_target_source_chain_arc_keeps_s_pixels(monkeypatch):
    """--cov_depth d0: a chain arc's stored target as a warp source keeps its S pixels at D0 (classified on this very
    d0 depth, as H- / U); S2's H+ loses them (classified on fitted depth); H- unchanged."""
    s3 = vse_s3
    monkeypatch.setattr(s3.s1, "DEV", "cpu")
    H, W = 6, 8
    sm = torch.zeros(H, W, dtype=torch.bool)
    sm[2:4, 2:6] = True
    used = torch.zeros(H, W, dtype=torch.bool)
    used[2, 2] = True                                    # one S pixel carries an edit depth
    monkeypatch.setattr(s3.s2, "render_np", lambda cam, g, pipe: (torch.zeros(3, H, W), torch.ones(H, W),
                                                                  torch.ones(H, W)))
    monkeypatch.setattr(s3, "d0_target", lambda ctx, cam, D0, A0, srcs, S, Dh, Dm, with_mask=False:
                        (torch.ones(H, W), torch.ones(H, W), used, sm))
    ctx = SimpleNamespace(args=SimpleNamespace(cov_depth="d0"), g0=None, pipe=None)
    for arc, keep in (("C1", True), ("C2m", True), ("H-", True), ("H+", False)):
        t = {"cam": _gw_cam(0.0, f"arc_{arc}/05", W=W, H=H), "rgb": torch.zeros(3, H, W), "W": torch.ones(H, W),
             "name": f"arc_{arc}/05", "D_hat": None, "D_mask": None, "arc": arc}
        v = s3.target_source(ctx, t, None, {}, object())["valid"]
        assert bool(v[sm & ~used].all()) == keep and bool(v[~sm].all()) and bool(v[2, 2]), arc


@needs_model
def test_target_source_edit_srcs_forwarded(monkeypatch):
    """--cov_depth d0: target_source tests a stored target against [key_src] by default (fan arcs, byte-identical)
    and against edit_srcs when given (a chain window: the edit set it was classified on)."""
    s3 = vse_s3
    monkeypatch.setattr(s3.s1, "DEV", "cpu")
    H, W = 6, 8
    seen = []
    monkeypatch.setattr(s3.s2, "render_np", lambda cam, g, pipe: (torch.zeros(3, H, W), torch.ones(H, W),
                                                                  torch.ones(H, W)))

    def fake_d0(ctx, cam, D0, A0, srcs, S, Dh, Dm, with_mask=False):
        seen.append(srcs)
        return torch.ones(H, W), torch.ones(H, W), torch.zeros(H, W, dtype=torch.bool), None
    monkeypatch.setattr(s3, "d0_target", fake_d0)
    ctx = SimpleNamespace(args=SimpleNamespace(cov_depth="d0"), g0=None, pipe=None)
    t = {"cam": _gw_cam(0.0, "arc_C2/05", W=W, H=H), "rgb": torch.zeros(3, H, W), "W": torch.ones(H, W),
         "name": "arc_C2/05", "D_hat": None, "D_mask": None, "arc": "C2"}
    key, e1, e2 = {"k": 0}, {"e": 1}, {"e": 2}
    s3.target_source(ctx, t, None, key, object())
    s3.target_source(ctx, t, None, key, object(), edit_srcs=[key, e1, e2])
    assert seen[0] == [key] and seen[1] == [key, e1, e2]


@needs_model
def test_chain_source_list_edit_sets(tmp_path, monkeypatch, chain_reset):
    """chain_source_list: fan targets get edit_srcs None (as before); a chain window gets K0 + the targets of its
    recorded source_arcs (legacy C1 stats without them: the fan), built recursively even when src_arcs leaves the
    window's own source out (C1m warped from C1, C2 run with C1m only); owners / order follow src_arcs."""
    s3 = vse_s3
    run = __import__("vse_s2").Run(str(tmp_path))
    _touch(run, "arcs/C1/stats.json", {"parent": "H+"})                  # legacy C1: no source_arcs
    _touch(run, "arcs/C1m/stats.json", {"source_arcs": list(s3.FAN) + ["C1"]})
    n_t = {"H+": 2, "H-": 1, "U": 1, "C1": 2, "C1m": 1}
    monkeypatch.setattr(s3, "load_targets", lambda ctx, run, name: [f"{name}/{i}" for i in range(n_t[name])])
    calls = {}

    def fake_ts(ctx, t, g, key_src, S, edit_srcs=None):
        calls[t] = None if edit_srcs is None else [s if isinstance(s, str) else "K0" for s in edit_srcs]
        return t
    monkeypatch.setattr(s3, "target_source", fake_ts)
    key = {"name": "K0"}
    srcs, owners = s3.chain_source_list(None, run, list(s3.FAN) + ["C1m"], None, key, None)
    fan_t = [f"{n}/{i}" for n in s3.FAN for i in range(n_t[n])]
    assert srcs == [key] + fan_t + ["C1m/0"]
    assert owners == ["K0"] + [t.split("/")[0] for t in fan_t] + ["C1m"]
    assert all(calls[t] is None for t in fan_t)
    assert calls["C1/0"] == ["K0"] + fan_t                                  # C1 built for C1m's edit set only
    assert calls["C1m/0"] == ["K0"] + fan_t + ["C1/0", "C1/1"]


def _v6_env(tmp_path, monkeypatch, sub, extra=()):
    """The V6 toy setup: S2 dry run, then a d0 / warp-K / warp-target fan from the ORIGINAL (--fan_start orig, 8 its,
    --warp_uncovered orig --w_unc 2) with the V6 window flags (--chain_frame0 target --chain_priority hop), fan
    render -> fake VACE / MoGe -> fan_fit + fan_eval. -> dict(a, run, mk(args) -> ctx, grids, r2)."""
    import vse_s1
    import vse_s2
    from arguments import OptimizationParams as OP
    scene, g0, kp, kf, grids = _dry_env(tmp_path, monkeypatch)
    r2 = _s2_run(tmp_path, scene, g0, kp, kf)
    p3 = ArgumentParser()
    vse_s3.add_args(p3)
    a = p3.parse_args(["fan", "--run", str(tmp_path / sub), "--s2_run", r2.root, "--key_path", str(kp), "--keyframe",
                       str(kf), "--fan_iters", "8", "--fan_start", "orig", "--fan_iters_orig", "8", "--cov_depth", "d0",
                       "--k_colour", "warp", "--warp_targets", "train", "--warp_stride", "4", "--warp_uncovered",
                       "orig", "--w_unc", "2", "--chain_k_min", "0.0", "--chain_frame0", "target",
                       "--chain_priority", "hop", "--diag_arms", "render_seen0"] + list(extra) + COMMON)
    run = vse_s2.Run(a.run)

    def mk(args):
        ctx = vse_s1.Ctx(scene=scene, g0=g0, pipe=Namespace(debug=False), opt=OP(ArgumentParser()), args=args,
                         t0=__import__("time").time(), deadline=27 * 60, extent=4.95, it_per_s=None)
        vse_s2.init_ctx(ctx, teacher=True)
        ctx.s2run = vse_s2.Run(r2.root)
        vse_s3.init_s3(ctx, run)
        return ctx
    vse_s3.apply_chain_arc(a)
    ctx = mk(a)
    vse_s3.run_steps(ctx, run, ["fan_render"])
    for name in ("H-", "U"):
        _fake_vace_frames(run("arcs", name, "rgb_anchor"), run("arcs", name, "mask"), run("vace", name))
    _moge_from_d0(vm.read_request(run("moge", "fan_request.json"), "moge"))
    vse_s3.run_steps(ctx, run, ["fan_fit", "fan_eval"])
    return {"a": a, "run": run, "mk": mk, "grids": grids, "r2": r2}


def _v6_window(env, arc):
    """One V6 window job (STAGE=chain CHAIN_ARC=<arc> STOP_AFTER=chain_targets) with fake VACE / MoGe."""
    run = env["run"]
    a = Namespace(**{**vars(env["a"]), "chain_arc": arc})
    vse_s3.apply_chain_arc(a)
    ctx = env["mk"](a)
    vse_s3.run_steps(ctx, run, ["chain_render"])
    _fake_vace_frames(run("arcs", arc, "rgb_anchor"), run("arcs", arc, "mask"), run("vace", arc))
    _moge_from_d0(vm.read_request(run(vse_s3.DONE["chain_render"][0]), "moge"))
    vse_s3.run_steps(ctx, run, ["chain_targets"])
    return a, ctx


def test_chain_v6_windows_dry_run_cpu(tmp_path, monkeypatch, chain_reset):
    """V6 windows on the toy scene: C1 (frame 0 = H+'s stored target, hop priority), C1m (continues H-, sideways),
    C2 (continues C1, sideways, warps K0 + fan + C1 + C1m = 81 sources); every window stores its 16 targets
    (chain_targets, titled grid_window_<arc>.jpg), per-arc records; C1's targets never change; a V6 window has no
    own fit; the 255-source cap refuses before anything is written."""
    from PIL import Image
    n0 = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        env = _v6_env(tmp_path, monkeypatch, "s3v6")
        run, grids = env["run"], env["grids"]
        # ---- C1
        a1, ctx1 = _v6_window(env, "C1")
        assert vse_s3.SOURCE_RANK is not None                  # hop configured (chain_render's warp order)
        cs =json.load(open(run("arcs", "chain_start.json")))
        s1 = cs["start"]
        assert s1 == 61
        f0 = np.asarray(Image.open(run("arcs", "C1", "rgb_anchor", "00000.png")))
        assert np.array_equal(f0, np.asarray(Image.open(run("targets", "H+", "rgb", f"{s1:05d}.png"))))
        st1 = json.load(open(run("arcs", "C1", "stats.json")))
        assert st1["sources"] == 1 + 48 and st1["frame0"] == "target" and st1["priority"] == "hop"
        assert st1["source_arcs"] == ["H+", "H-", "U"] and st1["source_digests"] == {}
        assert len(st1["source_names"]) == len(st1["source_owners"]) == 49 and st1["source_owners"][0] == "K0"
        assert set(st1["k_by_owner_mean_kept"]) <= {"K0", "H+", "H-", "U", "none"}
        assert 0.0 <= st1["k_hop_mean_kept"] <= 1.0 and 0.0 <= st1["g_far_share_kept"] <= 1.0
        assert st1["arc_params_frame80"] == list(vse_s3.ARC_PARAMS["H+"]) == st1["motion"]
        ct1 = json.load(open(run("chain_targets", "C1.json")))
        assert ct1["stored_by"] == "chain_targets" and len(ct1["accepted"]) == 16 and ct1["check"] is None
        assert vse_s3.stored_frames(run, "C1") == ct1["accepted"] and ct1["digest"] == vse_s3.dir_digest(
            run("targets", "C1"))
        rec1 = json.load(open(run("args", "chain_render.json")))
        assert rec1["chain_frame0"] == "target" and rec1["chain_arc"] == "C1"
        assert json.load(open(run("args", "chain_targets.json"))) == {}
        g = grids["s3v6/grid_window_C1.jpg"]
        assert g[0] == 5 and len(g[1]) == 8 and g[1][4].startswith("K owner")
        dig1 = vse_s3.dir_digest(run("targets", "C1"))
        # ---- C1m: continues H- (frame 0 = H-'s camera at its start), sideways, + C1's 16 targets
        a1m, ctx1m = _v6_window(env, "C1m")
        st = json.load(open(run("arcs", "C1m", "stats.json")))
        cm = json.load(open(run("arcs", "C1m", "cams.json")))["frames"]
        start = st["start_frame"]
        assert np.allclose(np.asarray(cm[0]["w2c"]), vse_s3.arc_w2cs(ctx1m, "H-")[start], atol=1e-9)
        assert st["sources"] == 65 and st["source_arcs"] == ["H+", "H-", "U", "C1"] and st["motion"] == [-25, 0, 1]
        assert set(st["source_digests"]) == {"C1"} and os.path.exists(run("arcs", "C1m", "chain_start.json"))
        assert os.path.exists(run("args", "chain_render_C1m.json")) and os.path.exists(run("moge",
                                                                                           "chain_C1m_done.json"))
        assert json.load(open(run("args", "chain_render_C1m.json")))["chain_arc"] == "C1m"
        assert np.array_equal(np.asarray(Image.open(run("arcs", "C1m", "rgb_anchor", "00000.png"))),
                              np.asarray(Image.open(run("targets", "H-", "rgb", f"{start:05d}.png"))))
        # ---- C2: continues C1 (its stored cameras), sources K0 + fan + C1 + C1m
        a2, ctx2 = _v6_window(env, "C2")
        st = json.load(open(run("arcs", "C2", "stats.json")))
        c2 = json.load(open(run("arcs", "C2", "cams.json")))["frames"]
        c1 = json.load(open(run("arcs", "C1", "cams.json")))["frames"]
        assert st["sources"] == 1 + 48 + 16 + 16 and st["source_arcs"] == ["H+", "H-", "U", "C1", "C1m"]
        assert np.allclose(np.asarray(c2[0]["w2c"]), np.asarray(c1[st["start_frame"]]["w2c"]), atol=1e-9)
        assert st["motion"] == [25, 0, 1] and st["arc_params_frame80"] == [25, 0, 1]
        assert set(st["k_by_owner_mean_kept"]) <= {"K0", "H+", "H-", "U", "C1", "C1m", "none"}
        assert 0.0 <= st["k_hop_mean_kept"] <= 2.0
        assert os.path.exists(run("args", "chain_render_C2.json")) and os.path.exists(run("chain_targets", "C2.json"))
        assert json.load(open(run("args", "chain_targets_C2.json"))) == {} and len(vse_s3.stored_frames(run, "C2")) == 16
        assert "s3v6/grid_window_C2.jpg" in grids and vse_s3.dir_digest(run("targets", "C1")) == dig1
        print("V6 toy windows: K by owner C2", st["k_by_owner_mean_kept"], "hop mean", st["k_hop_mean_kept"])
        # every window's stale check passes in its own scope; the window job keeps the fan outputs
        for a in (a1, a1m, a2):
            assert vse_s3.stale_step(run, a, steps=vse_s3.stale_scope(a, ["chain_render"])) == (None, {})
        # a V6 window has no own fit / eval; the source cap refuses before anything is written
        with pytest.raises(SystemExit, match="no own fit"):
            vse_s3.step_chain_fit(ctx2, run)
        with pytest.raises(SystemExit, match="no own fit"):
            vse_s3.step_chain_eval(ctx2, run)
        monkeypatch.setattr(vse_s3, "SRC_MAX", 70)
        before = _files_bytes(run("arcs", "C2"))
        with pytest.raises(SystemExit, match="--chain_sources"):
            vse_s3.step_chain_render(ctx2, run)
        assert _files_bytes(run("arcs", "C2")) == before
        # a window whose parent has no stored targets (C3m: C2m never ran) is refused before anything is written
        vse_s3.apply_chain_arc(Namespace(**{**vars(env["a"]), "chain_arc": "C3m"}))
        with pytest.raises(SystemExit, match="STOP_AFTER=chain_targets first"):
            vse_s3.step_chain_render(ctx2, run)
    finally:
        torch.set_num_threads(n0)


def test_refit_all_dry_run_cpu(tmp_path, monkeypatch, chain_reset):
    """refit_all on the toy scene (fan + C1): ONE fit from the original over K0 + 48 fan + 16 C1 targets + warp
    targets from E_new; its own lock reference (the fan's lock_ref.pt untouched); eval with the fan model on E_new
    (4 arcs) and E_old (3 arcs), titled grids under their own names (the fan's grid_arc_H+.jpg unchanged), the
    uncovered_vs_fan block, the far bands / in-S alpha deficit keys, the slurm summary's E_old lines; a finished
    refit is refused by check_args:refit_all once a new window exists and passes after invalidate:refit_all_fit; a
    changed stored C1 target makes the refit refuse."""
    from PIL import Image
    n0 = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        env = _v6_env(tmp_path, monkeypatch, "s3r", ["--refit_iters_orig", "8", "--record_views", "4",
                                                      "--record_every", "4"])
        run, grids = env["run"], env["grids"]
        _v6_window(env, "C1")
        a = env["a"]
        vse_s3.apply_chain_arc(a)
        ctx = env["mk"](a)
        lock0 = open(run("fan_fit", "lock_ref.pt"), "rb").read()
        gh0 = open(run("grid_arc_H+.jpg"), "rb").read()
        assert "C1" in ctx.arcs
        vse_s3.run_steps(ctx, run, vse_s3.parse_cmds("refit_all"))
        assert vse_s3.SOURCE_RANK is None                      # the fit / eval warp keeps the fan's nearest order
        fm = json.load(open(run("refit_all_fit", "metrics.json")))
        assert fm["chain_arcs"] == ["C1"] and fm["targets"] == 1 + 48 + 16 and fm["iters"] == 8
        assert fm["warp_targets"]["E"]["arcs"] == {"H+": 16, "H-": 16, "U": 16, "C1": 16}
        assert fm["locked_rows_check"]["all_equal"] and fm["arcs"]["C1"]["consistent"]
        assert set(fm["arcs"]) == {"H+", "H-", "U", "C1"} and fm["fit"]["planned"] == 8
        assert {"all", "far_prior", "cameras", "cameras_far"} <= set(fm["uncovered_vs_fan"])
        assert open(run("fan_fit", "lock_ref.pt"), "rb").read() == lock0
        assert os.path.exists(run("refit_all_fit", "lock_ref.pt")) and os.path.exists(run("refit_all_fit", "state.pt"))
        assert any(n.startswith("fit_refit_all_") for n in os.listdir(run("video", "frames")))
        rec = json.load(open(run("args", "refit_all_fit.json")))
        assert rec["refit_iters_orig"] == 8 and rec["fan_iters_orig"] == 8 and "chain_frame0" not in rec
        mr = json.load(open(run("metrics_refit_all.json")))
        assert set(mr["warp_eval"]["E"]["arcs"]) == {"H+", "H-", "U", "C1"} and mr["warp_eval"]["dir"] == \
            "warp_eval_refit_all"
        assert set(mr["warp_eval_Eold"]["E"]["arcs"]) == {"H+", "H-", "U"} and mr["warp_eval_Eold"]["dir"] == \
            "warp_eval_refit_all_Eold"
        for blk in (mr["warp_eval"], mr["warp_eval_Eold"]):
            assert set(blk["models"]) == {"original", "fan", "refit_all"}
            assert {"far_bands", "s_alpha_deficit"} <= set(blk["models"]["refit_all"]["far"])
        assert set(mr["replay"]["per_arc"]) == {"K0", "H+", "H-", "U", "C1"} and "fan" in mr["replay_other_models"]
        assert mr["replay"]["per_arc"]["C1"]["own_fit"] == "refit_all fit"
        assert mr["locked_rows_check"]["all_equal"] and "C1_vace_kept_psnr_ge_30" in mr["pass"]
        gv = grids["s3r/grid_views_refit_all.jpg"]
        assert gv[0] >= 5 and gv[1][:4] == ["Original GW", "after S2 (H+ arc fit)", "after fan fit",
                                            "after refit_all fit"]
        assert "s3r/grid_arc_C1_refit_all.jpg" in grids and "s3r/grid_arc_H+_refit_all.jpg" in grids
        assert open(run("grid_arc_H+.jpg"), "rb").read() == gh0 and os.path.exists(run("replay_refit_all.jpg"))
        cov = json.load(open(run("warp_eval_refit_all", "metrics.json")))
        for m_ in cov["models"].values():
            if cov["cameras"]["sets"]["far"]:
                assert set(m_["far_bands"]) == {"45-70", "70-100", "100-133"}
        out = _slurm_summary(run, "refit_all")
        assert "warp_eval E_old far" in out and "fan model on the same E" in out and "uncovered (held" in out
        print("refit_all toy summary:\n" + out)
        # resumable: nothing to do; a new window -> check_args:refit_all refuses; FROM=refit_all_fit passes
        assert vse_s3.run_steps(ctx, run, vse_s3.parse_cmds("refit_all")) == {}
        ac = Namespace(**{**vars(a), "cmd": "check_args:refit_all"})
        assert vse_s3.check_args_job(run, ac) is None
        _touch(run, "chain_targets/C1m.json")
        with pytest.raises(SystemExit, match="FROM=refit_all_fit"):
            vse_s3.check_args_job(run, ac)
        assert os.path.exists(run("refit_all_fit", "metrics.json"))          # refused, never deleted
        vse_s3.remove_done(run, "refit_all_fit")                             # FROM=refit_all_fit (invalidate:)
        vse_s3.invalidate_after(run, "refit_all_fit")
        assert not os.path.exists(run("metrics_refit_all.json"))
        assert vse_s3.check_args_job(run, ac) is None
        os.remove(run("chain_targets", "C1m.json"))
        # a stored C1 target changed after it was stored: the refit refuses (the rebuilt one differs)
        p0 = run("targets", "C1", "rgb", "00033.png")
        im = np.asarray(Image.open(p0)).copy()
        im[0, 0] = 255 - im[0, 0]
        Image.fromarray(im).save(p0)
        with pytest.raises(SystemExit, match="rebuilt targets differ"):
            vse_s3.step_refit_all_fit(ctx, run)
    finally:
        torch.set_num_threads(n0)


def test_from_chain_node_needs_stage_chain():
    """slurm/vse_s3.sh FROM guard (extracted verbatim): a chain node with CHAIN_ARC != C1 is refused outside
    STAGE=chain (it would clear window C1 there); C1 / STAGE=chain / non-chain nodes pass."""
    txt = (ROOT / "slurm" / "vse_s3.sh").read_text()
    guard = "  case \" chain_render" + txt.split('if [ -n "${FROM:-}" ]; then\n  case " chain_render', 1)[1].split(
        "\n  esac\n", 1)[0] + "\n  esac\n"
    runner = "set -eu\n" + guard + "echo pass\n"

    def go(stage, arc, frm):
        return subprocess.run(["bash", "-c", runner], capture_output=True, text=True,
                              env={**os.environ, "STAGE": stage, "CHAIN_ARC": arc, "FROM": frm})
    for stage, arc, frm, ok in (("refit_all", "C2", "chain_targets", False), ("fan", "C1m", "chain_render", False),
                                ("chain", "C2", "chain_targets", True), ("refit_all", "C1", "chain_targets", True),
                                ("refit_all", "C2", "refit_all_fit", True), ("fan", "C2", "fan_fit", True)):
        r = go(stage, arc, frm)
        assert (r.returncode == 0 and "pass" in r.stdout) == ok, (stage, arc, frm, r.stdout, r.stderr)
        if not ok:
            assert r.returncode == 2 and "needs STAGE=chain" in r.stdout


@needs_model
def test_ev_b_as_g_not_in_fan_fit_record():
    """reply 31's --ev_b_as_g is k1_fit's flag: fan_fit's catch-all (and so refit_all_fit's record) never owns it."""
    for extra in ((), ("--ev_b_as_g", "1")):
        a = _v6_args(extra)
        assert "ev_b_as_g" not in vse_s3.step_args(a, "fan_fit")
        assert "ev_b_as_g" not in vse_s3.step_args(a, "refit_all_fit")


def test_stop_after_chain(tmp_path):
    """slurm/vse_s3.sh chain nodes (extracted verbatim with the CHAIN_ARC lines, stub steps): C1 STOP_AFTER=
    chain_targets runs render / VACE / MoGe / targets and stops; a C1 resubmit runs only chain_fit,chain_eval,diag;
    C2 uses its own done-files, gets --chain_arc and stops after chain_targets with "no own fit"; a legacy C1 dir
    (chain_fit done, no chain_targets) skips chain_targets; CHAIN_ARC only tags STAGE=chain."""
    txt = (ROOT / "slurm" / "vse_s3.sh").read_text()
    chunk = txt.split("\n# ---- chain nodes (", 1)[1].split("\n", 1)[1].split("# ---- end chain nodes", 1)[0]
    arcs = "CHAIN_ARC=${CHAIN_ARC:-C1}\n" + txt.split("\nCHAIN_ARC=${CHAIN_ARC:-C1}\n", 1)[1].split(
        '\nif [ "$STAGE" = k1 ]; then\n  RUN=', 1)[0]
    stubs = """
set -eu
RUN="$1"; LOG="$RUN/log.txt"
mark() { local n=$1; shift; local all=1 f
  for f in "$@"; do [ -f "$RUN/$f" ] || all=0; done
  if [ "$all" = 1 ]; then echo "skip $n" >> "$LOG"; else echo "run $n $*" >> "$LOG"
    for f in "$@"; do mkdir -p "$RUN/$(dirname "$f")"; : > "$RUN/$f"; done; fi; }
done_all() { local f; for f in "$@"; do [ -f "$RUN/$f" ] || return 1; done; }
gw_step() { local s=$1; shift; mark "$s" "$@"; }
moge_step() { mark "$1" "$3"; }
vace_step() { local n=$1; shift; local a fs=(); for a in "$@"; do fs+=("vace/$a/stats.json"); done; mark "$n" "${fs[@]}"; }
"""
    runner = (stubs + arcs + "\n" + chunk + '\necho "flags=${CHAIN_FLAGS[*]:-} vtag=${VTAG:-}" >> "$LOG"\n'
              'CHAIN_STOPPED=0\nrun_chain_nodes\necho "stopped=$CHAIN_STOPPED" >> "$LOG"\n')

    def go(d, arc, stop="", stage="chain"):
        d.mkdir(exist_ok=True)
        r = subprocess.run(["bash", "-c", runner, "bash", str(d)], capture_output=True, text=True,
                           env={**os.environ, "STOP_AFTER": stop, "CHAIN_ARC": arc, "STAGE": stage})
        return r, ((d / "log.txt").read_text().splitlines() if (d / "log.txt").exists() else [])
    a = tmp_path / "c1"
    r, log1 = go(a, "C1", "chain_targets")
    assert r.returncode == 0, r.stderr
    assert log1 == ["flags= vtag=", "run chain_render moge/chain_request.json", "run vace_chain vace/C1/stats.json",
                    "run moge_chain moge/chain_done.json", "run chain_targets chain_targets/C1.json", "stopped=1"]
    r, log2 = go(a, "C1")
    assert log2[len(log1):] == ["flags= vtag=", "skip chain_render", "skip vace_chain", "skip moge_chain",
                                "skip chain_targets",
                                "run chain_fit,chain_eval,diag chain_fit/metrics.json metrics_chain.json "
                                "diag/metrics.json", "stopped=0"]
    b = tmp_path / "c2"
    r, log3 = go(b, "C2")
    assert r.returncode == 0 and "no own fit" in r.stdout
    assert log3 == ["flags=--chain_arc C2 vtag=_C2", "run chain_render moge/chain_C2_request.json",
                    "run vace_chain vace/C2/stats.json", "run moge_chain moge/chain_C2_done.json",
                    "run chain_targets chain_targets/C2.json", "stopped=1"]
    c = tmp_path / "legacy"
    c.mkdir()
    for f in ("moge/chain_request.json", "vace/C1/stats.json", "moge/chain_done.json", "chain_fit/metrics.json",
              "metrics_chain.json", "diag/metrics.json"):
        (c / f).parent.mkdir(parents=True, exist_ok=True)
        (c / f).write_text("")
    r, log4 = go(c, "C1")
    assert r.returncode == 0 and "legacy C1 dir" in r.stdout and not (c / "chain_targets").exists()
    assert log4[1:] == ["skip chain_render", "skip vace_chain", "skip moge_chain", "skip chain_fit,chain_eval,diag",
                        "stopped=0"]
    r, log5 = go(tmp_path / "fan", "C2", stage="fan")                    # CHAIN_ARC tags STAGE=chain only
    assert log5[0] == "flags= vtag="
    r, _ = go(tmp_path / "bad", "C10")
    assert r.returncode == 2 and "CHAIN_ARC must be" in r.stdout
    assert 'CHAIN_STOP_NODES="chain_render vace_chain moge_chain chain_targets"' in txt
    assert 'case "$STAGE" in fan|chain|k1|refit_all)' in txt and '[ "$STOP_AFTER" = refit_all_fit ]' in txt
    assert 'local fp="$RUN/args/vace_${node}${VTAG:-}.txt"' in txt and '"${CHAIN_FLAGS[@]}" ${EXTRA:-})' in txt
