"""CPU tests of the VSE streak metrics (gaussian_wrapping/vse_streak_eval.py): Laplacian detail ratio, glitter share,
the scored-pixel mask, the per-camera needle indicator, the camera split by angle to K0, the depth-order flip share,
row origins / row statistics and the birth split, the aggregation, the depth-order term with an edit inside S, a
fake-renderer run of score_camera (one camera, every metric) and a fake-renderer dry run of run_eval (main's body
after the context: camera split, grid fillers, both grids, metrics.json).

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/test_streak_eval.py
"""
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

import vse_streak_eval as se  # noqa: E402
from beags import vse_geom as vg  # noqa: E402


def textured(H=64, W=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    base = 0.3 + 0.2 * torch.sin(6 * xx) * torch.cos(4 * yy) + 0.05 * torch.rand(H, W, generator=g)
    return base[None].repeat(3, 1, 1).clamp(0, 1)


# ---------------------------------------------------------------- detail ratio / glitter
def test_laplacian_ratio_identity_and_streak():
    ref = textured()
    full = torch.ones(ref.shape[1:], dtype=torch.bool)
    assert se.laplacian_ratio(ref, ref, full) == pytest.approx(1.0)
    img = ref.clone()
    img[:, 20:22, :] = 1.0                                   # a bright 2-px streak across the image
    r = se.laplacian_ratio(img, ref, full)
    assert r > 1.2
    off = full.clone()
    off[17:25] = False                                       # the streak rows (and their Laplacian ring) not scored
    assert se.laplacian_ratio(img, ref, off) == pytest.approx(1.0)
    blur = torch.nn.functional.avg_pool2d(ref[None], 3, 1, 1, count_include_pad=False)[0]
    assert se.laplacian_ratio(blur, ref, full) < 1.0       # a blur lowers it: not a one-sided score
    assert se.laplacian_ratio(ref, torch.full_like(ref, 0.5), full) is None   # flat reference: undefined


def test_glitter_share_counts_spikes_with_floor():
    ref = torch.full((3, 40, 40), 0.5)
    img = ref.clone()
    img[:, 10, 10] = 1.0                                     # one spike: itself + 4 neighbours exceed 2x and the floor
    m = torch.ones(40, 40, dtype=torch.bool)
    assert se.glitter_share(img, ref, m) == pytest.approx(5 / 1600)
    noise = ref + 0.001 * torch.randn(1, 40, 40, generator=torch.Generator().manual_seed(1))
    assert se.glitter_share(noise, ref, m) == 0.0            # sensor-level noise stays under the floor
    assert se.glitter_share(noise, ref, m, floor=0.0) > 0.5   # ... which is why the floor exists
    assert se.glitter_share(ref, ref, m) == 0.0


def test_hf_sums_aggregate_by_sum():
    ref = textured()
    img = ref.clone()
    img[:, 30, :] = 0.0
    m = torch.ones(ref.shape[1:], dtype=torch.bool)
    a = se.hf_sums(se.abs_laplacian(img), se.abs_laplacian(ref), m)
    assert a["n"] == m.numel() and a["sum"] > a["sum_ref"] > 0
    assert se.ratio_of(a["sum"], a["sum_ref"]) == pytest.approx(se.laplacian_ratio(img, ref, m))


def test_eval_mask_excludes_alpha_s_and_discontinuities():
    D0 = torch.full((20, 30), 2.0)
    D0[:, 15:] = 4.0                                          # a depth step at column 15
    A0 = torch.ones(20, 30)
    A0[:3] = 0.2                                              # no teacher surface in the top rows
    S = torch.zeros(20, 30, dtype=torch.bool)
    S[10:, :5] = True
    m = se.eval_mask(D0, A0, S, 0.05)
    assert not m[:3].any() and not m[10:, :5].any()
    assert not m[5, 14] and not m[5, 15]                      # on the step
    assert m[5, 8] and m[5, 25]


# ---------------------------------------------------------------- needle indicator
def test_needle_indicator():
    R, t, fx = torch.eye(3), torch.zeros(3), 500.0
    scales = torch.tensor([[0.10, 0.01, 0.001],      # needle, 0.1 x 500 / 2 = 25 px  -> yes
                           [0.10, 0.01, 0.001],      # same shape at z = 100: 0.5 px  -> no (too small on screen)
                           [0.05, 0.04, 0.001],      # disc                           -> no
                           [0.10, 0.01, 0.001],      # behind the camera              -> no
                           [0.001, 0.10, 0.01]])     # needle with the long axis not first -> yes (sorted)
    xyz = torch.tensor([[0, 0, 2.0], [0, 0, 100.0], [0, 0, 2.0], [0, 0, -2.0], [0.1, 0, 2.0]])
    nd = se.needle_indicator(scales, xyz, R, t, fx, 5.0, 3.0)
    assert nd.tolist() == [True, False, False, False, True]
    assert se.shape_needle(scales).tolist() == [True, True, False, True, True]
    # the camera transform is applied (x_cam = x @ R + t): moving the camera far away kills the on-screen length
    assert not se.needle_indicator(scales[:1], xyz[:1], R, torch.tensor([0, 0, 200.0]), fx).any()


# ---------------------------------------------------------------- camera split
def orbit_cam(deg, pivot=np.zeros(3), r=4.0, look_off_deg=0.0):
    """Centre on a circle about the pivot (y up), looking at the pivot, turned in place by look_off_deg."""
    th = math.radians(deg)
    c = pivot + r * np.array([math.sin(th), 0.0, -math.cos(th)])
    f = pivot - c
    f /= np.linalg.norm(f)
    ph = math.radians(look_off_deg)
    Ry = np.array([[math.cos(ph), 0, math.sin(ph)], [0, 1, 0], [-math.sin(ph), 0, math.cos(ph)]])
    return Ry @ f, c


def test_view_angles_and_split():
    pivot = np.zeros(3)
    f0, c0 = orbit_cam(0)
    degs = [0, 10, 24.9, 30, 44, 45.1, 60, 120]
    F_, C_ = zip(*[orbit_cam(d) for d in degs])
    dd, cd, ang = se.view_angles(np.stack(F_), np.stack(C_), f0, c0, pivot)
    np.testing.assert_allclose(cd, degs, atol=1e-6)
    np.testing.assert_allclose(dd, degs, atol=1e-6)          # looking at the pivot: both angles agree
    near, far, mid = se.split_by_angle(ang, 25, 45)
    assert near == [0, 1, 2] and far == [5, 6, 7] and mid == [3, 4]
    # same centre as K0, turned 50 deg in place: the centre angle is 0 but the view is far
    f1, c1 = orbit_cam(0, look_off_deg=50)
    dd, cd, ang = se.view_angles(f1[None], c1[None], f0, c0, pivot)
    assert cd[0] == pytest.approx(0, abs=1e-6) and dd[0] == pytest.approx(50) and se.split_by_angle(ang)[1] == [0]


def test_pick_grid():
    far = list("abcdefgh")
    g = se.pick_grid(far, [], 5)
    assert g[0] == "a" and g[-1] == "h" and len(set(g)) == 5
    assert se.pick_grid(["a", "b"], ["x", "y", "z", "w"], 5) == ["a", "b", "x", "y", "z"]


# ---------------------------------------------------------------- depth order
def test_order_flip_counts():
    H, W = 40, 50
    yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    D0 = 2.0 + 0.05 * xx + 0.03 * yy
    m = torch.ones(H, W, dtype=torch.bool)
    f, p = se.order_flip_counts(D0, D0, m, seed=3)
    assert f == 0 and p > 0
    f, p = se.order_flip_counts(D0 * 2 + 1, D0, m, seed=3)   # monotone map keeps every order
    assert f == 0
    f, p = se.order_flip_counts(10.0 - D0, D0, m, seed=3)     # reversed depth: every clear pair flips
    assert f == p > 0
    # a streak in front of the surface on 10 columns: flips only from pairs touching it
    D = D0.clone()
    D[:, 20:30] = 0.5
    f, p = se.order_flip_counts(D, D0, m, seed=3)
    assert 0 < f < p
    mm = m.clone()
    mm[:, 18:32] = False
    f2, p2 = se.order_flip_counts(D, D0, mm, seed=3)
    assert f2 == 0 and p2 > 0                                  # masked out -> no flips
    # holes (D = 0) are not pairs; the seed makes it deterministic
    D[:5] = 0
    assert se.order_flip_counts(D, D0, m, seed=4) == se.order_flip_counts(D, D0, m, seed=4)
    assert se.order_flip_counts(D0, D0, torch.zeros_like(m)) == (0, 0)


def ramp_D0(H, W):
    yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    return 2.0 + 0.04 * xx + 0.03 * yy                        # a clear order everywhere, no discontinuity


def test_depth_order_edit_only_inside_S_is_zero():
    """D = D0 on every scored pixel, D = 1.0 inside a 20 x 20 S block: the scored pixels next to S must not pair with
    the edit inside S (it would add an edit-dependent offset to every edited arm, 0 for 'original')."""
    from regularization.depth.depth_order import compute_depth_order_loss
    H, W = 60, 80
    D0 = ramp_D0(H, W)
    S = torch.zeros(H, W, dtype=torch.bool)
    S[20:40, 30:50] = True
    mask = se.eval_mask(D0, torch.ones(H, W), S, 0.05)
    D = D0.clone()
    D[S] = 1.0
    s, n = se.depth_order_sums(D, D0, mask, 5.0, seed=0)
    assert s == 0.0 and 0 < n <= int(mask.sum())
    assert float(vg.order_loss(D, D0, valid=mask, extent=5.0)) == 0.0
    assert se.order_flip_counts(D, D0, mask, seed=0)[0] == 0
    # the unmasked prior (the old term) pairs scored pixels with S partners: nonzero on the same input
    torch.manual_seed(0)
    old = compute_depth_order_loss(torch.where(D > 0, D, D0)[None], D0[None], scene_extent=5.0, reduction="none")
    assert float(vg._sq(old)[mask].sum()) > 0
    # a streak OUTSIDE S still counts; holes are filled with D0 (no order loss from a hole alone)
    D2 = D.clone()
    D2[5:7, :] = 0.5
    assert se.depth_order_sums(D2, D0, mask, 5.0, seed=0)[0] > 0
    D3 = D.clone()
    D3[50:55, 5:15] = 0.0
    assert se.depth_order_sums(D3, D0, mask, 5.0, seed=0)[0] == 0.0
    assert se.depth_order_sums(D2, D0, mask, 5.0, seed=1) == se.depth_order_sums(D2, D0, mask, 5.0, seed=1)


def test_rel_depth_errors():
    D0 = torch.full((4, 4), 2.0)
    D = D0.clone()
    D[0, 0] = 2.2
    D[1, 1] = 0.0
    rel, holes = se.rel_depth_errors(D, D0, torch.ones(4, 4, dtype=torch.bool))
    assert holes == 1 and rel.numel() == 15 and float(rel.max()) == pytest.approx(0.1)


# ---------------------------------------------------------------- rows
def test_row_origin_and_stats():
    n = 6
    ex = {"vg_orig_id": torch.tensor([1, 2, 0, 0, 0, 3]), "vse_born_it": torch.tensor([-1, -1, -2, 0, 150, -1])}
    lab = se.row_origin(ex, n)
    assert lab.tolist() == [0, 0, 1, 2, 2, 0]
    assert se.row_origin({}, 3).tolist() == [0, 0, 0]
    assert se.row_origin({"vse_born_it": torch.tensor([-1, -2, 5])}, 3).tolist() == [0, 1, 2]
    scales = torch.tensor([[0.2, 0.01, 0.001]] * 3 + [[0.01, 0.01, 0.001]] + [[0.2, 0.02, 0.001]] * 2)
    opa = torch.tensor([0.9, 0.1, 0.9, 0.9, 0.9, 0.9])
    birth = torch.tensor([0, 0, 2, 1, 2, 0])
    st = se.row_stats(scales, opa, lab, birth, torch.tensor([1, 0, 0, 0, 0, 0]).bool(), torch.zeros(n).bool(),
                      5.0, 0.08, {0: "original", 1: "seed", 2: "split"})
    assert set(st["by_birth"]) == {"seed", "split"} and st["original_rows_with_birth_code"] == 0
    assert st["all"]["rows"] == 6 and st["all"]["needles"] == 5
    assert st["by_origin"]["original"] == {"rows": 3, "needles": 3, "needle_share": 1.0, "big_needles": 2}
    assert st["by_origin"]["born_this_fit"]["needles"] == 1
    assert st["big_needle_share_born"] == pytest.approx(2 / 4)
    assert st["by_birth"]["split"]["rows"] == 2 and st["by_birth"]["seed"]["needles"] == 0
    assert st["locked_geom"]["rows"] == 1 and st["free_original"]["rows"] == 2
    assert se.birth_label(7, {}) == "birth=7"


def test_birth_names_from_anchor_constants():
    """vse_anchor defines BIRTH_* ints and no BIRTH_NAMES: the names come from the constants (not 'birth=<code>')."""
    from beags import vse_anchor as va
    names = se.birth_names()
    assert names == {va.BIRTH_ORIGINAL: "original", va.BIRTH_CLONE: "clone", va.BIRTH_SPLIT: "split",
                     va.BIRTH_SEED: "seed"}
    assert se.BIRTH_UNLOGGED == va.BIRTH_ORIGINAL


def test_birth_split_born_rows_only():
    """A fan state started from the S2 key state (saved before the log): the key-born rows carry BIRTH_ORIGINAL like
    the ~900k GW rows. The split must keep them apart: originals out, key-born rows 'unlogged'."""
    names = {0: "original", 1: "clone", 2: "split", 3: "seed"}
    origin = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2], dtype=torch.int8)    # 3 GW rows, 2 key-born, 3 born in this fit
    birth = torch.tensor([0, 0, 0, 0, 0, 2, 1, 3])
    groups = dict(se.birth_groups(birth, origin, names))
    assert set(groups) == {"unlogged", "split", "clone", "seed"}
    assert groups["unlogged"].tolist() == [False] * 3 + [True, True] + [False] * 3
    assert not any(m[:3].any() for m in groups.values())
    scales = torch.tensor([[0.2, 0.01, 0.001]] * 8)
    st = se.row_stats(scales, torch.ones(8), origin, birth, names=names)
    assert st["by_birth"]["unlogged"]["rows"] == 2 and "original" not in st["by_birth"]
    assert sum(b["rows"] for b in st["by_birth"].values()) == 5
    assert st["original_rows_with_birth_code"] == 0
    bad = birth.clone()
    bad[0] = 2                                                # an original row with a born code: reported
    assert se.row_stats(scales, torch.ones(8), origin, bad, names=names)["original_rows_with_birth_code"] == 1


def test_parse_models():
    assert se.parse_models(["a=x/state.pt", "b = y.pt"]) == [("a", "x/state.pt"), ("b", "y.pt")]
    for bad in (["nopath"], ["original=x.pt"], ["a=x", "a=y"], ["=x"]):
        with pytest.raises(ValueError):
            se.parse_models(bad)


def test_needle_tile_colours():
    base = torch.full((3, 4, 4), 0.5)
    mb, mo = torch.zeros(4, 4), torch.zeros(4, 4)
    mb[0, 0], mo[1, 1] = 1.0, 1.0
    t = se.needle_tile(base, mb, mo)
    assert t[:, 0, 0].tolist() == pytest.approx(list(se.RED))
    assert t[:, 1, 1].tolist() == pytest.approx(list(se.CYAN))
    assert t[0, 2, 2] == pytest.approx(0.5 * 0.45) and t.max() <= 1


# ---------------------------------------------------------------- one camera end to end (fake renderer)
class FakeG:
    def __init__(self, xyz, scales):
        self.get_xyz, self.get_scaling = xyz, scales


def fake_s2(H, W, rgb_img, D_img, A_img, row_px):
    """render_np stand-in: rgb = the given image, or with colors: per channel the sum of the colours of the rows
    'covering' each pixel (row_px: row -> list of flat pixel indices, alpha 1 / overlap count)."""
    def render_np(cam, g, pipe, colors=None):
        if colors is None:
            return rgb_img, D_img, A_img
        out = torch.zeros(3, H * W)
        for r, px in row_px.items():
            out[:, px] += colors[r][:, None].float() / len(row_px)
        return out.view(3, H, W).clamp(0, 1), D_img, A_img
    return SimpleNamespace(render_np=render_np)


def test_score_camera_and_aggregate_fake(monkeypatch):
    H, W = 60, 80
    # the fields vse_geom.View.from_camera reads (scene.cameras.Camera needs CUDA)
    cam = SimpleNamespace(R=np.eye(3), T=np.zeros(3), FoVx=1.0, FoVy=0.8, image_width=W, image_height=H,
                          image_name="train/x")
    ref = textured(H, W)
    rgb = ref.clone()
    rgb[:, 12:14, :] = 1.0
    D0 = 3.0 + 0.02 * torch.arange(W).float()[None].repeat(H, 1)   # a clear order along x (flat D0 has none)
    D = D0.clone()
    D[12:14, :] = 1.0
    A = torch.ones(H, W)
    T = vg.TeacherCache()
    T.entries["train/x"] = {"D0": D0, "A0": torch.ones(H, W).half(), "N0": torch.zeros(3, H, W).half(),
                            "kind": "train", "meta": {}}
    ctx = SimpleNamespace(teacher=T, pipe=None, extent=5.0)
    xyz = torch.tensor([[0.0, 0.0, 3.0], [0.1, 0.0, 3.0], [0.0, 0.1, 3.0]])
    scales = torch.tensor([[0.3, 0.01, 0.001], [0.05, 0.05, 0.001], [0.3, 0.02, 0.001]])
    origin = torch.tensor([0, 2, 2], dtype=torch.int8)
    birth = torch.tensor([0, 1, 2])
    row_px = {0: list(range(0, 100)), 1: list(range(100, 300)), 2: list(range(300, 400))}
    s2 = fake_s2(H, W, rgb, D, A, row_px)
    a = SimpleNamespace(disc_rel=0.05, glitter_ratio=2.0, glitter_floor=0.02, order_min_rel=0.01, order_pairs=50000,
                        seed=0, needle_ratio=5.0, needle_px=3.0)
    g = FakeG(xyz, scales)
    pc, imgs = se.score_camera(ctx, s2, cam, g, origin, birth, {1: "seed", 2: "split"},
                               {"L": se.abs_laplacian(ref)}, a, 0)
    assert pc["hf_ratio"] > 1 and pc["hf_glitter"] > 0
    assert pc["flips"] > 0 and pc["do_sum"] > 0
    assert pc["needle_rows_in_view"] == 2
    # 3 rows split the colour evenly (1/3 each, fake): needle rows 0 and 2 -> mass on 200 px, born needle row 2 only
    assert pc["nm_needle"] == pytest.approx(200 / 3, rel=1e-4)
    assert pc["nm_needle_born"] == pytest.approx(100 / 3, rel=1e-4)
    assert pc["nm_born"] == pytest.approx(300 / 3, rel=1e-4)
    assert set(pc["nm_birth"]) == {"seed", "split"}            # born rows only: row 0 is an original row
    assert pc["nm_birth"]["split"][0] == pytest.approx(100 / 3, rel=1e-4)
    agg = se.aggregate({"train/x": pc}, ["train/x"])
    assert agg["cameras"] == 1 and agg["hf_ratio"] == pytest.approx(pc["hf_ratio"])
    assert agg["needle_mass_share"] == pytest.approx((200 / 3) / (H * W), rel=1e-4)
    assert agg["needle_mass_share_original"] == pytest.approx((100 / 3) / (H * W), rel=1e-4)
    assert agg["needle_mass_share_by_birth"]["split"] == pytest.approx((100 / 3) / (H * W), rel=1e-4)
    assert agg["depth_rel_median"] == pytest.approx(0.0)
    assert se.aggregate({}, []) == {"cameras": 0}
    assert len(imgs) == 3 and imgs[0].shape == (3, H, W)



# ---------------------------------------------------------------- main's body (run_eval) end to end (fake renderer)
def look_cam(deg, H, W, name, r=4.0):
    """Fake GW camera on a circle about the origin (y up) looking at it: R = c2w rotation, T = -c @ R
    (vse_geom.View: x_cam = x @ R + T)."""
    f, c = orbit_cam(deg, r=r)
    x = np.cross(np.array([0.0, 1.0, 0.0]), f)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(f, x), f], axis=1)
    return SimpleNamespace(R=R, T=-c @ R, FoVx=1.0, FoVy=0.8, image_width=W, image_height=H, image_name=name)


class FakeModel:
    """GaussianModel stand-in for run_eval: rows, extras, and what the fake renderer draws (rgb, D, row pixels)."""
    def __init__(self, xyz, scales, opacity, rgb, D, row_px, extras=None):
        self.get_xyz, self.get_scaling, self.get_opacity = xyz, scales, opacity
        self.rgb, self.D, self.row_px, self.extras = rgb, D, row_px, extras or {}


def test_run_eval_dry_run(tmp_path):
    import vse_s1 as s1
    from PIL import Image
    H, W = 30, 40
    D0 = ramp_D0(H, W)
    S = torch.zeros(H, W, dtype=torch.bool)
    S[10:20, 15:25] = True
    degs = {"train/k": 0, "train/a": 10, "train/b": 20, "train/c": 30, "train/d": 40, "train/e": 50, "train/f": 70}
    held = [look_cam(d, H, W, n) for n, d in degs.items()]
    T = vg.TeacherCache()
    for c in held:
        T.entries[c.image_name] = {"D0": D0, "A0": torch.ones(H, W).half(), "N0": torch.zeros(3, H, W).half(),
                                   "s_mask": S, "kind": "train", "meta": {}}
    ref = textured(H, W)
    xyz = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.1, 0.0]])
    disc, needle = [0.05, 0.05, 0.001], [0.6, 0.01, 0.001]     # needle: 0.6 x 36.6 / 4 = 5.5 px on screen
    g0 = FakeModel(xyz[:2], torch.tensor([disc, disc]), torch.ones(2, 1), ref, D0,
                   {0: list(range(0, 300)), 1: list(range(300, 600))})
    # the fan: 2 GW rows, 1 key-born row (S2 key state, no log: vg_birth 0), 1 split row of this fit; the edit
    # (streak + depth change) only inside S
    rgb = ref.clone()
    rgb[:, S] = 1.0
    D = torch.where(S, torch.ones_like(D0), D0)
    fan = FakeModel(xyz, torch.tensor([disc, disc, needle, needle]), torch.ones(4, 1), rgb, D,
                    {0: list(range(0, 300)), 1: list(range(300, 600)), 2: list(range(600, 700)),
                     3: list(range(700, 800))},
                    {"vg_orig_id": torch.tensor([1, 2, 0, 0]), "vse_born_it": torch.tensor([-1, -1, -2, 40]),
                     "vg_birth": torch.tensor([0, 0, 0, 2], dtype=torch.int8),
                     "vse_locked_geom": torch.tensor([True, False, False, False])})

    def render_np(cam, g, pipe, colors=None):
        A = torch.ones(H, W)
        if colors is None:
            return g.rgb, g.D, A
        out = torch.zeros(3, H * W)
        for r, px in g.row_px.items():
            out[:, px] += colors[r][:, None].float()
        return out.view(3, H, W).clamp(0, 1), g.D, A

    def load_state(ctx, path):
        assert path == "x/fan_state.pt"
        return fan, None, {"extras": fan.extras}

    s2 = SimpleNamespace(render_np=render_np, load_state=load_state)
    ctx = SimpleNamespace(key=held[0], held=held, teacher=T, pipe=None, g0=g0, extent=5.0, pivot_depth=4.0)
    args = SimpleNamespace(run="fake/run", near_deg=25.0, far_deg=45.0, n_grid=5, needle_ratio=5.0, needle_px=3.0,
                           big_needle_m=0.02, glitter_ratio=2.0, glitter_floor=0.02, order_min_rel=0.01,
                           order_pairs=20000, disc_rel=0.05, birth_extra="vg_birth", seed=0, grid_width=40)
    models = [("original", None)] + se.parse_models(["fan=x/fan_state.pt"])
    calls = []

    def save_grid(path, rows, titles, tile_w, header=""):
        calls.append((os.path.basename(path), rows, titles))
        s1.save_grid(path, rows, titles, tile_w, header)

    res = se.run_eval(ctx, s2, args, models, str(tmp_path), save_grid)
    with open(tmp_path / "metrics.json", "w") as f:                       # what main does with it
        json.dump(res, f, indent=1)
    back = json.loads((tmp_path / "metrics.json").read_text())
    cams = back["cameras"]
    assert cams["counts"] == {"near": 3, "far": 2, "between": 2}
    assert cams["far"] == ["train/e", "train/f"]
    assert cams["grid"]["far"] == ["train/e", "train/f", "train/d", "train/c", "train/b"]    # 3 fillers, largest first
    for name in ("original", "fan"):
        m = back["models"][name]
        assert m["sets"]["far"]["cameras"] == 2 and m["sets"]["near"]["cameras"] == 3
        assert m["sets"]["far"]["depth_order_loss"] == 0.0          # the edit is only inside S
        assert m["sets"]["far"]["order_flip_share"] == 0.0
    o, f = back["models"]["original"], back["models"]["fan"]
    assert o["sets"]["far"]["hf_ratio"] == pytest.approx(1.0) and not o["has_birth_extra"]
    assert f["has_birth_extra"] and set(f["rows"]["by_birth"]) == {"unlogged", "split"}
    assert f["rows"]["by_origin"]["born_earlier_fit"]["rows"] == 1 and f["rows"]["locked_geom"]["rows"] == 1
    assert set(f["sets"]["far"]["needle_mass_share_by_birth"]) == {"unlogged", "split"}
    assert f["sets"]["far"]["needle_mass_share_born"] == pytest.approx(200 / (H * W))
    # both grids: >= 5 rows, 2 x len(models) titled columns, every row with that many tiles
    assert [c[0] for c in calls] == ["grid_far.jpg", "grid_near.jpg"]
    for fname, rows, titles in calls:
        assert len(titles) == 2 * len(models) and all(len(t) == 2 * len(models) for _, t in rows)
        assert Image.open(tmp_path / fname).size[0] == 40 * 2 * len(models)
    assert len(calls[0][1]) >= 5 and len(calls[1][1]) == 3
    assert "between" in calls[0][1][2][0]
