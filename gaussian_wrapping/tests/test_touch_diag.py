"""CPU tests of the VSE touch diagnosis (gaussian_wrapping/vse_touch_diag.py, the no-refit reset test): row matching
by vg_orig_id and by exact xyz (key-born rows), the change components vs the start (own-sigma position, bit-exact
'touched'), the colour / geometry split of the W-reset selection (key-born rows never removed, pruned start rows added
back), the training-camera list (never a held-out camera), the fit flags, the evidence sums, the sparse voxel grid over
model + start rows (a start-only voxel can be selected and restored), the 'not occluded' visibility (in front of D0 and
D0 = 0 are visible; trained-pixel mask; S entry as occluder), the box behind S (from S's median depth, K0-occluded),
the control sampling, the voxel row sets, the variant tensors (colour / geometry resets), the target pick, the far
sums (glitter on covered / uncovered / keep px), the verdict and hypothesis lines (specificity on the far gains only),
the hull recipe of run_coverage, JSON safety, a fake-renderer dry run of run_diag end to end, and the slurm script.

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/test_touch_diag.py
"""
import json
import math
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

import vse_touch_diag as td  # noqa: E402
from beags import vse_geom as vg  # noqa: E402


def rows(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g)
    return {"_xyz": torch.randn(n, 3, generator=g), "_features_dc": torch.randn(n, 1, 3, generator=g),
            "_features_rest": torch.randn(n, 15, 3, generator=g), "_opacity": torch.randn(n, 1, generator=g),
            "_scaling": torch.log(torch.rand(n, 3, generator=g) * 0.1 + 0.01),
            "_rotation": q / q.norm(dim=1, keepdim=True),
            "_gaussian_features": torch.randn(n, 4, generator=g)}


# ---------------------------------------------------------------- matching, changes, W-reset
def test_parse_units():
    u = td.parse_units("dc=0.05, xyz=1")
    assert u["dc"] == 0.05 and u["xyz"] == 1.0 and u["sh"] == td.CHANGE_UNITS["sh"]
    with pytest.raises(ValueError):
        td.parse_units("foo=1")
    with pytest.raises(ValueError):
        td.parse_units("dc=0")


def test_match_rows():
    om = torch.tensor([5, 0, 3, 9, 0, 1])
    os_ = torch.tensor([1, 2, 3, 0, 5, 7])
    idx = td.match_rows(om, os_)
    assert idx.tolist() == [4, -1, 2, -1, -1, 0]          # 9 is not in the start, 0 = born
    with pytest.raises(ValueError):
        td.match_rows(torch.tensor([1, 1]), os_)
    with pytest.raises(ValueError):
        td.match_rows(om, torch.tensor([2, 2, 0]))
    assert td.match_rows(om, torch.zeros(3, dtype=torch.long)).tolist() == [-1] * 6


def test_match_exact_xyz():
    xs = torch.tensor([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [5.0, 5.0, 5.0], [5.0, 5.0, 5.0], [7.0, 0.0, 0.0]])
    xm = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 1.0 + 1e-6], [5.0, 5.0, 5.0], [7.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    # exact hit, near miss (not bit-identical), ambiguous on the start side, ambiguous on the model side
    assert td.match_exact_xyz(xm, xs).tolist() == [1, -1, -1, -1, -1]
    assert td.match_exact_xyz(xm[:0], xs).numel() == 0
    assert td.match_exact_xyz(xm, xs[:0]).tolist() == [-1] * 5


def test_change_components_and_score():
    st = rows(6)
    mt = {k: v.clone() for k, v in st.items()}
    idx = torch.tensor([0, 1, 2, 3, 4, -1])
    R = td.quat_to_rot(st["_rotation"][1:2])[0]
    s = torch.exp(st["_scaling"][1])
    mt["_xyz"][1] += 2.0 * s[1] * R[:, 1]                   # row 1: 2 sigmas along its own second axis
    mt["_features_dc"][2, 0, 1] += 0.1 / td.C0              # row 2: DC + 0.1 RGB
    st["_opacity"][3] = 0.0
    mt["_opacity"][3] = math.log(0.6 / 0.4)                 # row 3: opacity 0.5 -> 0.6
    mt["_gaussian_features"][4] += 1.0                      # row 4: touched, score 0
    c = td.change_components(mt, st, idx)
    assert c["xyz"][1] == pytest.approx(2.0, rel=1e-4)
    assert c["xyz"][0] == 0 and c["dc"][0] == 0 and not c["touched"][0]
    assert c["dc"][2] == pytest.approx(0.1, rel=1e-4)
    assert c["opacity"][3] == pytest.approx(0.1, abs=1e-5)
    assert c["touched"].tolist() == [False, True, True, True, True, False]
    assert all(math.isnan(float(c[k][5])) for k in td.CHANGE_UNITS)
    sc = td.change_score(c)
    assert sc[1] == pytest.approx(2.0 / td.CHANGE_UNITS["xyz"], rel=1e-4)
    assert sc[2] == pytest.approx(0.1 / td.CHANGE_UNITS["dc"], rel=1e-4)
    assert sc[4] == 0 and math.isnan(float(sc[5]))
    scc, scg = td.change_score(c, None, td.COLOUR_COMP), td.change_score(c, None, td.GEOM_COMP)
    assert scc[1] == 0 and scg[1] == pytest.approx(4.0, rel=1e-4)          # a move is geometry only
    assert scg[2] == 0 and scc[2] == pytest.approx(5.0, rel=1e-4)          # a DC change is colour only
    mt2 = {k: v.clone() for k, v in st.items()}
    mt2["_features_rest"][0, :, 2] += 0.2 / td.C1 / math.sqrt(15)
    assert td.change_components(mt2, st, idx)["sh"][0] == pytest.approx(0.2, rel=1e-4)


def test_select_w_reset_and_restore():
    nan = float("nan")
    sc = torch.tensor([5.0, 5.0, 0.0, 0.0, nan, nan, nan])            # colour score
    sg = torch.tensor([0.0, 0.0, 5.0, 5.0, nan, nan, nan])            # geometry score
    evp = torch.tensor([0.0, 50.0, 0.0, 0.0, 0.2, 30.0, 0.0])
    evg = torch.tensor([0.0, 0.0, 0.0, 99.0, 0.0, 0.0, 0.0])
    idx = torch.tensor([0, 1, 2, 3, -1, -1, -1])
    kb = torch.tensor([False, False, False, False, False, False, True])
    s = td.select_w_reset(sc, sg, evp, evg, idx, kb, 1.0, 1.0)
    assert s["reset_color"].tolist() == [True, False, False, False, False, False, False]   # colour unseen
    assert s["reset_geom"].tolist() == [False, False, True, False, False, False, False]    # row 3: the probes see it
    assert s["remove"].tolist() == [False, False, False, False, True, False, False]        # key-born never removed
    # start rows: 0..3 matched; 4 pruned (low start evidence) -> back; 5 pruned, seen; 6 key-born (oid 0)
    add = td.restore_start_rows(idx, torch.tensor([1, 2, 3, 4, 5, 6, 0]), torch.tensor([0, 0, 0, 0, 0.5, 9.0, 0.0]),
                                1.0)
    assert add.tolist() == [False, False, False, False, True, False, False]


def test_evidence_bins_and_quantiles():
    e = torch.tensor([0.0, 0.05, 0.5, 5.0, 50.0, 5000.0])
    b = td.evidence_bins(e)
    assert sum(b.values()) == 6 and b["[0, 0.1)"] == 2 and b["[1000, inf)"] == 1
    assert td.evidence_bins(e, e > 1)["[0, 0.1)"] == 0
    q = td.quantiles(torch.tensor([1.0, 2.0, 3.0, float("nan")]))
    assert q["q50"] == pytest.approx(2.0)
    assert td.quantiles(torch.tensor([float("nan")])) == {}


def test_fit_train_names_and_flags():
    wb = {"per_camera": {"train/a": {"used": True}, "train/b": {"used": False}, "train/c": {"used": True}}}
    n = td.fit_train_names("key/K0", {"H+": ["arc_H+/01"], "U": ["arc_U/05"]}, wb, ["train/z"])
    assert n == {"key": ["key/K0"], "arc": ["arc_H+/01", "arc_U/05"], "warp": ["train/a", "train/c"]}
    assert td.fit_train_names("key/K0", {}, None, [])["warp"] == []
    with pytest.raises(ValueError):
        td.fit_train_names("key/K0", {}, wb, ["train/c"])
    a = Namespace(warp_seen=0, warp_uncovered="", w_unc=1.0, disc_rel=0.05, other=3)
    ns, used = td.fit_flags(a, {"warp_seen": 1, "warp_uncovered": "orig", "w_unc": 0.5, "lfs_prior_cams": 9})
    assert (ns.warp_seen, ns.warp_uncovered, ns.w_unc, ns.disc_rel, ns.other) == (1, "orig", 0.5, 0.05, 3)
    assert a.warp_seen == 0 and used["warp_seen"] == 1 and used["unc_margin"] is None


def test_training_evidence():
    def mass_fn(cam, g, mask):
        v = torch.zeros(3, 2)
        v[:, 0] = torch.tensor(cam) * (1.0 if mask is None else 0.5)
        v[:, 1] = torch.tensor(cam)
        return v
    ev, ea, n = td.training_evidence([([1.0, 0.0, 0.0], None), ([2.0, 0.0, 4.0], "m")], None, mass_fn)
    assert ev.tolist() == [2.0, 0.0, 2.0] and ea.tolist() == [3.0, 0.0, 4.0] and n.tolist() == [2, 0, 1]


# ---------------------------------------------------------------- voxels
def test_voxelize_and_lookup():
    xyz = torch.tensor([[0.01, 0.01, 0.01], [0.05, 0.15, 0.02], [0.25, 0.0, 0.0], [0.27, 0.03, 0.01], [-0.3, 0, 0]])
    v = td.voxelize(xyz, 0.2)
    assert v["keys"].numel() == 3 and int(v["counts"].sum()) == 5
    assert v["inv"][0] == v["inv"][1] and v["inv"][2] == v["inv"][3] and v["inv"][0] != v["inv"][2]
    c = v["centres"][v["inv"][0]]
    assert ((xyz[0] >= c - 0.1) & (xyz[0] < c + 0.1)).all()
    assert torch.allclose(v["centroids"][v["inv"][2]], xyz[2:4].mean(0))
    look = td.voxel_lookup(v, torch.cat([xyz, torch.tensor([[5.0, 5.0, 5.0], [0.0, 0.3, 0.0]])]))
    assert look[:5].tolist() == v["inv"].tolist()
    assert look[5] == -1 and look[6] == -1
    g = td.voxel_test_points(v, xyz, "rows")
    assert len(g) == 2 and g[1][1].tolist() == v["inv"].tolist() and len(td.voxel_test_points(v, xyz, "centre")) == 1
    with pytest.raises(ValueError):
        td.voxel_test_points(v, xyz, "foo")


def _view():
    return vg.View(torch.eye(3), torch.zeros(3), 50.0, 50.0, 64, 48)


def test_depth_visible_occlusion_rule():
    view = _view()
    D0 = torch.full((48, 64), 4.0)
    D0[:, :8] = 0.0                                          # no surface on the left strip
    P = torch.tensor([[0.0, 0.0, 4.05],                      # on the surface (1.25 %)
                      [0.0, 0.0, 4.5],                       # hidden behind it
                      [0.0, 0.0, 3.0],                       # in front of it (free space): in plain view
                      [-2.2, 0.0, 4.0],                      # column 4: D0 = 0, nothing occludes it
                      [10.0, 0.0, 4.0],                      # outside the image
                      [0.0, 0.0, -4.0]])                     # behind the camera
    assert td.depth_visible(P, view, D0, 0.02).tolist() == [True, False, True, True, False, False]
    assert td.depth_on_surface(P, view, D0, 0.02).tolist() == [True, False, False, False, False, False]
    pm = torch.zeros(48, 64, dtype=torch.bool)
    pm[:, :8] = True                                         # only the left strip is trained
    assert td.depth_visible(P, view, D0, 0.02, pm).tolist() == [False, False, False, True, False, False]
    s_en = torch.full((48, 64), float("inf"))
    s_en[20:28, 28:36] = 3.5                                 # the edit support starts at z = 3.5 on the centre
    assert td.depth_visible(P, view, D0, 0.02, None, s_en).tolist() == [False, False, True, True, False, False]
    ex = torch.tensor([True, False, False, False, False, False])          # point 0 lies inside S: the entry cannot hide it
    assert td.depth_visible(P, view, D0, 0.02, None, s_en, ex).tolist() == [True, False, True, True, False, False]
    assert td.occluded_in(P, view, D0, 0.02).tolist() == [False, True, False, False, False, False]
    assert td.occluded_in(P, view, D0, 0.02, s_en).tolist() == [True, True, False, False, False, False]


def test_visible_voxels():
    view = _view()
    D0 = torch.full((48, 64), 4.0)
    P = torch.tensor([[0.0, 0.0, 4.0], [0.0, 0.0, 4.5], [0.0, 0.0, 6.0]])
    ids = torch.tensor([0, 1, 1])                            # voxel 1 holds a hidden and a hidden row
    view2 = vg.View(torch.eye(3), torch.tensor([0.0, 0.0, -0.5]), 50.0, 50.0, 64, 48)   # sees z = 4.5 at depth 4
    vis, n = td.visible_voxels([(P, ids)], 2, [(view, D0, None, None), (view2, D0, None, None)], 0.02)
    assert vis.tolist() == [True, True] and n.tolist() == [2, 1]
    vis, n = td.visible_voxels([(P, ids)], 2, [(view, D0, None, None)], 0.02)
    assert vis.tolist() == [True, False]
    # any row of a voxel rescues it (the centre may sit behind the surface it holds)
    vis, _ = td.visible_voxels([(P[1:2], torch.tensor([0])), (P[0:1], torch.tensor([0]))], 1,
                               [(view, D0, None, None)], 0.02)
    assert vis.tolist() == [True]
    vis, _ = td.visible_voxels([(P, ids)], 2, [(view, D0, None, None)], 0.02, rule="surface")
    assert vis.tolist() == [True, False]


def test_box_behind_and_in_box():
    R, t = torch.eye(3), torch.zeros(3)
    S = torch.tensor([[-0.5, -0.5, 5.0], [0.5, 0.5, 5.0], [0.0, 0.0, 6.0]])
    box = td.box_behind(S, R, t, pad=0.0, depth=1.0)
    assert box["z0"] == pytest.approx(5.0) and box["z1"] == pytest.approx(7.0) and box["z_min"] == pytest.approx(5.0)
    S2 = torch.tensor([[0.0, 0.0, 4.0], [0.0, 0.0, 5.0], [0.0, 0.0, 6.0]])
    assert td.box_behind(S2, R, t, 0.0, 1.0)["z0"] == pytest.approx(5.0)   # the median, not the nearest voxel
    assert box["u0"] == pytest.approx(-0.1) and box["u1"] == pytest.approx(0.1)
    P = torch.tensor([[0.0, 0.0, 6.5], [0.0, 0.0, 4.0], [0.0, 0.0, 7.5], [3.0, 0.0, 6.5]])
    assert td.in_box(P, box, R, t).tolist() == [True, False, False, False]
    wide = td.box_behind(S, R, t, pad=0.5, depth=1.0)
    assert wide["u1"] == pytest.approx(0.1 + 0.5 / 5.0)
    wb = td.parse_box("0,0,0,1,1,1")
    assert td.in_box(torch.tensor([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]), wb).tolist() == [True, False]
    with pytest.raises(ValueError):
        td.parse_box("0,0,0,1,1")
    with pytest.raises(ValueError):
        td.parse_box("1,0,0,0,1,1")
    with pytest.raises(ValueError):
        td.box_behind(-S, R, t, 0.0, 1.0)


def test_sample_control():
    cand = torch.tensor([True, False, True, True, True, False])
    counts = torch.tensor([10, 100, 5, 7, 3, 100])
    sel, n = td.sample_control(cand, counts, 12, seed=1)
    assert not (sel & ~cand).any()
    assert n >= 12 and n == int(counts[sel].sum())
    assert n < 12 + int(counts[sel].max())
    sel2, n2 = td.sample_control(cand, counts, 12, seed=1)
    assert torch.equal(sel, sel2) and n == n2
    sel3, n3 = td.sample_control(cand, counts, 1000, seed=0)
    assert torch.equal(sel3, cand) and n3 == 25
    assert td.sample_control(cand, counts, 0)[1] == 0


def test_voxel_rows():
    sel = torch.tensor([True, False])
    inv = torch.tensor([0, 0, 1, 1, 0])
    idx = torch.tensor([0, -1, 1, 2, -1])
    start_vox = torch.tensor([0, 0, 1, 0, 1])
    reset, remove, add = td.voxel_rows(sel, inv, idx, start_vox, restore=True)
    assert reset.tolist() == [True, False, True, False, False]
    assert remove.tolist() == [False, True, False, False, True]
    assert add.tolist() == [False, False, False, True, False]
    assert not td.voxel_rows(sel, inv, idx, start_vox, restore=False)[2].any()
    assert td.removed_without_replacement(remove, add, inv, start_vox) == 0     # voxel 0 gets start row 3 back
    assert td.removed_without_replacement(remove, torch.zeros(5, dtype=torch.bool), inv, start_vox) == 2


def test_start_only_voxel_is_restored():
    """The grid covers the start rows too: a voxel the fit emptied (pruned all its rows) can be selected and its start
    rows come back."""
    xm = torch.tensor([[0.05, 0.05, 0.05], [1.05, 0.05, 0.05]])
    xs = torch.tensor([[0.05, 0.05, 0.05], [1.05, 0.05, 0.05], [2.05, 0.05, 0.05]])      # start row 2: pruned
    vox = td.voxelize(torch.cat([xm, xs]), 0.2)
    inv_m, start_vox = vox["inv"][:2], vox["inv"][2:]
    assert vox["keys"].numel() == 3 and int(start_vox[2]) not in inv_m.tolist()
    sel = torch.zeros(3, dtype=torch.bool)
    sel[start_vox[2]] = True
    idx = torch.tensor([0, 1])
    reset, remove, add = td.voxel_rows(sel, inv_m, idx, start_vox)
    assert add.tolist() == [False, False, True] and not reset.any() and not remove.any()


def test_apply_variant():
    st = rows(4, seed=1)
    sf = torch.rand(4, 1)
    mt = rows(5, seed=2)
    mf = torch.rand(5, 1)
    keep_mt = {k: v.clone() for k, v in mt.items()}
    idx = torch.tensor([2, -1, 0, 1, -1])
    out, f, info = td.apply_variant(mt, mf, st, sf, idx, reset=torch.tensor([True, True, False, False, False]),
                                    remove=torch.tensor([False, False, False, False, True]),
                                    add=torch.tensor([False, False, False, True]))
    assert info == {"reset": 1, "reset_color": 0, "reset_geom": 0, "removed": 1, "added": 1, "sh_start": 0,
                    "sh_zero": 0}
    for k in mt:
        assert torch.equal(mt[k], keep_mt[k])
        assert out[k].shape[0] == 5
        assert torch.equal(out[k][0], st[k][2])
        assert torch.equal(out[k][1], mt[k][1]) and torch.equal(out[k][3], mt[k][3])
        assert torch.equal(out[k][4], st[k][3])
    assert f[0] == sf[2] and f[4] == sf[3]
    # colour-only and geometry-only resets
    oc, fc, ic = td.apply_variant(mt, mf, st, sf, idx, reset_color=torch.tensor([False, False, True, False, False]),
                                  reset_geom=torch.tensor([False, False, False, True, True]))
    assert ic["reset_color"] == 1 and ic["reset_geom"] == 1                    # born row 4 is never reset
    for k in mt:
        if k in td.COLOUR_KEYS:
            assert torch.equal(oc[k][2], st[k][0]) and torch.equal(oc[k][3], mt[k][3])
        else:
            assert torch.equal(oc[k][2], mt[k][2]) and torch.equal(oc[k][3], st[k][1])
        assert torch.equal(oc[k][4], mt[k][4])
    assert fc[2] == mf[2] and fc[3] == sf[1]
    o2, _, i2 = td.apply_variant(mt, mf, st, sf, idx, sh_start=torch.tensor([True, True, True, False, False]))
    assert i2["sh_start"] == 2
    assert torch.equal(o2["_features_rest"][0], st["_features_rest"][2])
    assert torch.equal(o2["_features_rest"][1], mt["_features_rest"][1])
    assert torch.equal(o2["_features_dc"], mt["_features_dc"])
    o3, _, i3 = td.apply_variant(mt, mf, st, sf, idx, sh_zero=torch.tensor([True, True, False, False, False]))
    assert i3["sh_zero"] == 2 and o3["_features_rest"][:2].abs().sum() == 0 and o3["_features_rest"][2:].abs().sum() > 0


# ---------------------------------------------------------------- targets, sums, verdicts, tiles, hull, json
def test_pick_targets():
    arcs = {"H+": [f"h{i}" for i in range(16)], "H-": [f"m{i}" for i in range(16)], "U": [f"u{i}" for i in range(16)]}
    assert td.pick_targets(arcs, 4) == [("H+", 15), ("H-", 15), ("U", 15), ("H+", 8)]
    assert td.pick_targets({"H+": ["a"]}, 4) == [("H+", 0)]
    assert td.pick_targets(arcs, 0) == []


def test_camera_sums_and_aggregate():
    H, W = 20, 30
    base = torch.linspace(0, 1, W).repeat(3, H, 1) * 0.5 + 0.2
    C = torch.zeros(H, W, dtype=torch.bool)
    C[:, :10] = True
    seen = torch.zeros(H, W, dtype=torch.bool)
    seen[:, 10:15] = True
    mask = torch.ones(H, W, dtype=torch.bool)
    c = {"C": C, "seen": seen, "rgb_w": base + 0.1, "r0": base, "L_ref": __import__("vse_streak_eval").abs_laplacian(
        base), "mask": mask}
    rgb = base.clone()
    rgb[:, 5, 5] = 1.0                                     # glitter on a covered px
    rgb[:, 5, 12] = 1.0                                    # on a seen-only px
    rgb[:, 5, 25] = 1.0                                    # on a keep px
    s = td.camera_sums(rgb, c)
    assert s["glitter_cov"] >= 1 and s["glitter_keep"] >= 1 and s["glitter_unc"] >= s["glitter_keep"] + 1
    assert s["keep_px"] == H * 15 and s["scored_cov"] == H * 10
    a = td.aggregate({"x": s, "y": s}, ["x", "y"])
    assert a["keep_px"] == 2 * H * 15 and a["glitter_rate_keep"] == pytest.approx(s["glitter_keep"] / (H * 15))
    assert a["glitter_rate_cov"] == pytest.approx(s["glitter_cov"] / (H * 10))
    assert a["clean_edit_psnr"] < 30 and a["keep_clean_psnr"] > 20
    assert td.aggregate({}, []) == {"cameras": 0}


def test_verdicts_and_hypothesis():
    m = {"glitter_rate_keep": 0.04, "glitter_rate_cov": 0.02, "glitter_rate_unc": 0.05, "keep_clean_psnr": 25.0,
         "clean_edit_psnr": 27.0, "k0_psnr": 36.0, "targets_psnr": 30.0}
    good = {**m, "glitter_rate_keep": 0.02, "keep_clean_psnr": 26.0, "rows": {"reset": 10, "removed": 2}}
    line, fl = td.verdict("voxel_hidden", m, good)
    assert fl["helps"] and not fl["hurts"] and not fl["costs_edit"] and "HELPS" in line and "-50%" in line
    assert "covered 2.00%" in line and "uncovered 5.00%" in line
    assert td.verdict("x", m, {**good, "k0_psnr": 34.0})[1]["costs_edit"]
    assert td.verdict("x", m, {**good, "clean_edit_psnr": 26.0})[1]["costs_edit"]
    # covered glitter going down alone (e.g. the edit undone) is not 'helps'
    assert "NO CLEAR EFFECT" in td.verdict("x", m, {**m, "glitter_rate_cov": 0.0})[0]
    assert td.verdict("x", m, {**m, "glitter_rate_keep": 0.06})[1]["hurts"]
    assert "n/a" in td.verdict("x", {}, {})[0]
    ref = (m, {**m, "keep_clean_psnr": 26.1, "name": "original DC only"})
    l2, f2 = td.verdict("dc_only_all", m, good, ref=ref)
    assert f2["confounded"] and "CONFOUNDED" in l2 and "original DC only" in l2
    assert not td.verdict("dc_only_all", m, good, ref=(m, {**m, "keep_clean_psnr": 40.0}))[1]["confounded"]
    g = td.far_gains(m, good)
    assert g["keep_glitter"] == pytest.approx(0.5) and g["keep_clean_db"] == pytest.approx(1.0)
    h = {"helps": True, "hurts": False, "costs_edit": False}
    no = {"helps": False, "hurts": False, "costs_edit": False}
    costly = {"helps": True, "hurts": False, "costs_edit": True}
    gains = {"voxel_hidden": g}
    weak = [{"keep_glitter": 0.05, "keep_clean_db": 0.1}] * 3
    strong = [{"keep_glitter": 0.4, "keep_clean_db": 0.2}, {"keep_glitter": 0.3, "keep_clean_db": 0.0},
              {"keep_glitter": 0.2, "keep_clean_db": None}]
    assert td.hypothesis_line({"voxel_hidden": h, "w_reset": no}, gains, weak).startswith("HYPOTHESIS SUPPORTED")
    # the controls gain as much on the far views: NOT SPECIFIC, even though they cost the edit
    assert td.hypothesis_line({"voxel_hidden": h, "w_reset": no, "control": costly}, gains,
                              strong).startswith("NOT SPECIFIC")
    assert td.hypothesis_line({"voxel_hidden": no, "w_reset": no}, gains, weak).startswith("HYPOTHESIS NOT")
    assert "W-reset only" in td.hypothesis_line({"voxel_hidden": no, "w_reset": h}, gains, strong)
    mg = td.mean_gains(strong)
    assert mg["keep_glitter"] == pytest.approx(0.3) and mg["keep_glitter_range"] == [0.2, 0.4]
    assert mg["keep_clean_db"] == pytest.approx(0.1)


def test_tiles():
    base = torch.rand(3, 8, 10)
    mc, mh = torch.zeros(8, 10), torch.zeros(8, 10)
    mc[0, 0], mh[1, 1] = 1.0, 1.0
    t = td.changed_tile(base, mc, mh)
    assert t.shape == (3, 8, 10) and torch.allclose(t[:, 0, 0], torch.tensor(td.RED))
    assert torch.allclose(t[:, 1, 1], torch.tensor(td.YELLOW))
    d = td.diff_tile(base, base + 0.1, gain=4.0)
    assert d.shape == (3, 8, 10) and torch.allclose(d, torch.full_like(d, 0.4), atol=1e-5)


def test_hull_sets_is_run_coverage_recipe():
    """up from every held-out camera + E, hull_split over every held-out camera, far sets = intersection."""
    import vse_coverage as vc
    held = [_orbit("train/a", 5.0), _orbit("train/b", 60.0), _orbit("train/c", -80.0), _orbit("train/d", 20.0)]
    E = [_orbit("key/K0", 0.0), _orbit("arc_H+/05", 15.0), _orbit("arc_H-/05", -15.0)]
    hv, ev = [vg.View.from_camera(c) for c in held], [vg.View.from_camera(c) for c in E]
    ec = [v.centre.numpy() for v in ev]
    pivot = np.array([0.0, 0.0, 4.0])
    names = [c.image_name for c in held]
    sets, per, up = td.hull_sets(hv, names, ["train/b", "train/c"], ev, ec, pivot, 30.0, 3.0)
    up_ref = vc.camera_up([v.R.numpy() for v in hv + ev])
    assert np.allclose(up, up_ref)
    hs = vc.hull_split(np.stack([v.centre.numpy() for v in hv]), np.stack([v.forward.numpy() for v in hv]),
                       np.stack(ec), np.stack([v.forward.numpy() for v in ev]), pivot, up_ref, 30.0)
    assert [per[n]["outside"] for n in names] == [bool(x) for x in hs["outside"]]
    assert [per[n]["nearest_edit_deg"] for n in names] == pytest.approx([float(x) for x in hs["nearest_deg"]])
    assert sets["hull_out"] == [n for n, o in zip(names, hs["outside"]) if o]
    assert set(sets["far_hull_out"]) | set(sets["far_hull_in"]) == {"train/b", "train/c"}
    assert "train/b" in sets["far_hull_out"] and "train/a" in sets["hull_in"]
    json.dumps(td.jsonable(per))


def test_train_masks_with_fit_flags():
    """K0: valid_key; arc targets: their stored W > 0; warp cameras: W > 0 of warp_target_maps with the fit's
    warp_seen / uncovered flags (the S mask passed when unc_exclude_s); the check against the recorded shares."""
    key, arc, w0 = _cam("key/K0", (0, 0, 0)), _cam("arc_H+/00", (0.3, 0, 0)), _cam("train/w0", (-0.3, 0, 0))
    T = vg.TeacherCache()
    for c in (key, arc, w0):
        T.entries[c.image_name] = {"D0": torch.full((H_, W_), 4.0), "A0": torch.ones(H_, W_).half(),
                                   "N0": torch.zeros(3, H_, W_).half(), "s_mask": torch.zeros(H_, W_, dtype=torch.bool),
                                   "kind": "train", "meta": {}}
    seen_calls = []

    def warp_target_maps(sources, D0, view, key_name, ca, base, seen=False, unc=None):
        seen_calls.append((seen, unc))
        W = torch.zeros(H_, W_)
        W[:, :8] = 1.0
        W[:, 8:12] = unc["w"] if unc is not None else 0.0
        return base, W, W > 0.9, W < 0, {"trained_px": 8 * H_, "unc_trained_px": 4 * H_, "d0_px": H_ * W_}
    import vse_s3
    fake_s3 = SimpleNamespace(unc_config=vse_s3.unc_config, warp_target_maps=warp_target_maps)
    ctx = SimpleNamespace(key=key, teacher=T)
    fa = Namespace(warp_seen=1, warp_uncovered="orig", w_unc=0.5, unc_margin=4, unc_exclude_s=1, disc_rel=0.05)
    names = {"key": ["key/K0"], "arc": ["arc_H+/00"], "warp": ["train/w0"]}
    am = {"arc_H+/00": torch.zeros(H_, W_, dtype=torch.bool)}
    rec = {"per_camera": {"train/w0": {"trained_share": 8 / W_, "uncovered_trained_share": 4 / W_}}}
    vk = torch.ones(H_, W_, dtype=torch.bool)
    out, chk = td.train_masks(ctx, fake_s3, [], names, {"arc_H+/00": arc, "train/w0": w0}, am, vk, fa, None, rec,
                              "cpu")
    assert [c.image_name for c, _ in out] == ["key/K0", "arc_H+/00", "train/w0"]
    assert bool(out[0][1].all()) and not bool(out[1][1].any()) and int(out[2][1].sum()) == 12 * H_
    assert seen_calls[0][0] is True and seen_calls[0][1]["w"] == 0.5 and seen_calls[0][1]["s_mask"] is not None
    assert chk["ok"]
    rec["per_camera"]["train/w0"]["trained_share"] = 0.9
    assert not td.train_masks(ctx, fake_s3, [], names, {"arc_H+/00": arc, "train/w0": w0}, am, vk, fa, None, rec,
                              "cpu")[1]["ok"]


def test_jsonable():
    x = {"a": torch.tensor(3), "b": np.float32(0.5), "c": np.array([1, 2]), "d": (np.bool_(True), float("inf")),
         "e": torch.tensor([1.0, 2.0]), 1: np.int64(4)}
    y = td.jsonable(x)
    assert json.loads(json.dumps(y)) == {"a": 3, "b": 0.5, "c": [1, 2], "d": [True, None], "e": [1.0, 2.0], "1": 4}


# ---------------------------------------------------------------- the fake-renderer dry run of run_diag
H_, W_, F_ = 24, 32, 20.0


def _rot_about(theta_deg, C, pivot):
    """c2w rotation of a camera at C looking at pivot (camera y = world +y side, as the identity camera)."""
    z = np.asarray(pivot, float) - np.asarray(C, float)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1).astype(np.float32)


def _cam(name, C, R=None):
    R = np.eye(3, dtype=np.float32) if R is None else R
    C = np.asarray(C, np.float32)
    fov = 2 * math.atan(W_ / (2 * F_))
    fovy = 2 * math.atan(H_ / (2 * F_))
    return SimpleNamespace(image_name=name, R=R, T=-(C @ R), FoVx=fov, FoVy=fovy, image_width=W_, image_height=H_)


def _orbit(name, deg, pivot=(0.0, 0.0, 4.0), r=4.0):
    th = math.radians(deg)
    C = np.array(pivot) + r * np.array([math.sin(th), 0.0, -math.cos(th)])
    return _cam(name, C, _rot_about(deg, C, pivot))


class FakeG:
    def __init__(self, t, f, kind="fit"):
        self.t, self.f, self.kind = t, f, kind

    @property
    def get_xyz(self):
        return self.t["_xyz"]


def _state(xyz, dc, oid, born=None):
    n = xyz.shape[0]
    t = {"_xyz": xyz.float(), "_features_dc": dc.view(n, 1, 3).float(), "_features_rest": torch.zeros(n, 15, 3),
         "_opacity": torch.zeros(n, 1), "_scaling": torch.full((n, 3), math.log(0.05)),
         "_rotation": torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1)}
    ex = {"vg_orig_id": oid.long(), "vse_locked_color": torch.zeros(n, dtype=torch.bool),
          "vse_locked_geom": torch.zeros(n, dtype=torch.bool)}
    if born is not None:
        ex["vse_born_it"] = born.int()
    return t, torch.full((n, 1), 0.01), ex


def _dry_scene(tmp_path):
    """K0 at the origin looking at a wall z = 4 (D0 = 4 for every photometric / geometry camera); the edit support S a
    small box at z ~ 3 (the 'bulldozer'); a cluster of rows at z = 6 behind the wall that the fit recoloured (DC + 10:
    the fake render draws glitter on the keep px of the far cameras while one of them keeps that colour); key-born
    rows in S (3 of 5 at the start's exact xyz), born rows of the fit (one hidden), a start row pruned in the hidden
    cluster and one in a voxel the fit emptied."""
    pivot = (0.0, 0.0, 4.0)
    key = _cam("key/K0", (0.0, 0.0, 0.0))
    arc = _cam("arc_H+/00", (0.3, 0.0, 0.0))
    warp = _cam("train/w0", (-0.3, 0.0, 0.0))
    prior2 = _cam("train/p1", (0.0, 0.3, 0.0))
    held = [_orbit("train/h_near", 5.0), _orbit("train/h_mid", 35.0), _orbit("train/h_far", 60.0),
            _orbit("train/h_far2", -70.0)]
    T = vg.TeacherCache()
    for c in [key, arc, warp, prior2] + held:
        D0 = torch.full((H_, W_), 4.0 if c in (key, arc, warp, prior2) else 50.0)
        T.entries[c.image_name] = {"D0": D0, "A0": torch.ones(H_, W_).half(), "N0": torch.zeros(3, H_, W_).half(),
                                   "kind": "train", "meta": {}}
        T.views[c.image_name] = vg.View.from_camera(c)
        T.cams[c.image_name] = c
    occ = torch.ones(2, 2, 2, dtype=torch.bool)
    S = vg.SupportGrid(occ, torch.tensor([-0.2, -0.2, 2.8]), 0.2)
    T.set_support(S)
    # rows
    gx = torch.linspace(-1.0, 1.0, 9)
    wall = torch.stack(torch.meshgrid(gx, gx, indexing="ij"), -1).reshape(-1, 2)
    wall = torch.cat([wall, torch.full((wall.shape[0], 1), 4.0)], 1)                   # 81 rows
    hid = torch.tensor([[x, y, 6.0] for x in (-0.05, 0.05) for y in (-0.05, 0.05)] +
                       [[x, y, 6.1] for x in (-0.05, 0.05) for y in (-0.05, 0.05)])    # 8 rows behind the wall
    kb_s = torch.tensor([[0.0, 0.0, 3.0], [0.1, 0.0, 3.0], [-0.1, 0.0, 3.0], [0.0, 0.1, 3.0], [0.0, -0.1, 3.0]])
    kb_m = kb_s.clone()
    kb_m[3:] += 0.01                                                                   # 2 key-born rows moved
    born_vis = torch.tensor([[0.5, 0.5, 4.0], [-0.5, 0.5, 4.0]])
    born_hid = torch.tensor([[0.0, 0.0, 6.05]])
    n_w, n_h = wall.shape[0], hid.shape[0]
    oid_w, oid_h = torch.arange(1, n_w + 1), torch.arange(n_w + 1, n_w + n_h + 1)
    # start: wall, hidden (DC 0), key-born (oid 0), a row of the hidden cluster the fit pruned, a row at z = 7
    xs = torch.cat([wall, hid, kb_s, torch.tensor([[0.05, 0.05, 6.05]]), torch.tensor([[0.0, 0.0, 7.0]])])
    oid_s = torch.cat([oid_w, oid_h, torch.zeros(5, dtype=torch.long), torch.tensor([500, 501])])
    st, sf, sex = _state(xs, torch.zeros(xs.shape[0], 3), oid_s)
    # model: wall (a few rows recoloured slightly, seen), hidden (DC + 10), key-born, born rows
    xm = torch.cat([wall, hid, kb_m, born_vis, born_hid])
    dcm = torch.zeros(xm.shape[0], 3)
    dcm[:5, 0] = 0.5                                                                   # changed, seen
    dcm[n_w:n_w + n_h, 0] = 10.0                                                       # changed, hidden: glitter
    oid_m = torch.cat([oid_w, oid_h, torch.zeros(5 + 3, dtype=torch.long)])
    born = torch.cat([torch.full((n_w + n_h,), -1), torch.full((5,), td.KEY_BORN_IT), torch.full((3,), 7)])
    mt, mf, mex = _state(xm, dcm, oid_m, born)
    g0 = FakeG(st, sf, "original")

    tint = torch.tensor([0.0, 0.0, 0.2]).view(3, 1, 1)
    Cmask = torch.zeros(H_, W_, dtype=torch.bool)
    Cmask[:, :W_ // 3] = True
    spikes = torch.zeros(H_, W_, dtype=torch.bool)
    spikes[4::5, W_ // 2 + 2::4] = True                                                # keep px of the far cameras

    def base(cam):
        k = sum(ord(ch) for ch in cam.image_name) % 7
        return (torch.linspace(0.2, 0.6, W_).repeat(3, H_, 1) + 0.02 * k).clamp(0, 1)

    I_key = base(key)
    far_names = {"train/h_far", "train/h_far2"}

    def render(cam, g):
        if cam.image_name == "key/K0":
            return I_key.clone()
        rgb = base(cam)
        if g.kind == "original" or cam.image_name not in far_names:
            return rgb
        rgb = torch.where(Cmask[None], (rgb + tint).clamp(0, 1), rgb)                 # the edit on covered px
        if bool((g.t["_features_dc"][:, 0, 0] > 5).any()):
            rgb = torch.where(spikes[None], torch.ones_like(rgb), rgb)
        return rgb

    def mass(cam, g, m):
        te = T.get(cam.image_name, "cpu")
        v = vg.View.from_camera(cam)
        vis_all = td.depth_visible(g.t["_xyz"], v, te["D0"], 0.02).float()
        vis_m = vis_all if m is None else td.depth_visible(g.t["_xyz"], v, te["D0"], 0.02, m).float()
        return torch.stack([10 * vis_m, 10 * vis_all], 1)

    def coverage(cam, D0):
        return (base(cam) + tint).clamp(0, 1), Cmask.clone(), torch.zeros(H_, W_, dtype=torch.bool)

    calls = []

    def save_grid(path, rows_, titles, tile_w, header=""):
        import vse_s1 as s1
        calls.append((path, rows_, titles))
        s1.save_grid(path, rows_, titles, tile_w, header)

    io = SimpleNamespace(device="cpu", render=render, mass=mass, gpu_model=lambda t, f: FakeG(t, f),
                         indicator=lambda cam, g, inds: [torch.zeros(H_, W_) for _ in inds], coverage=coverage,
                         save_grid=save_grid, free=lambda g: None)
    ctx = SimpleNamespace(key=key, held=held, teacher=T, g0=g0, prior_cams=[warp, prior2], probe_used=[],
                          pivot_depth=4.0)
    tmask = torch.ones(H_, W_, dtype=torch.bool)
    inp = SimpleNamespace(model_path="model.pt", start_path="start.pt", out=str(tmp_path), mt=mt, mf=mf, mex=mex,
                          st=st, sf=sf, sex=sex,
                          names={"key": ["key/K0"], "arc": ["arc_H+/00"], "warp": ["train/w0"]},
                          tcams=[(key, tmask), (arc, tmask), (warp, tmask)], S=S, I_key=I_key,
                          valid_key=torch.ones(H_, W_, dtype=torch.bool),
                          tgts=[{"cam": arc, "rgb": base(arc).half(), "W": torch.ones(H_, W_), "name": "arc_H+/00"}],
                          fit_arcs=["H+"], e_views=[vg.View.from_camera(key), vg.View.from_camera(arc)],
                          e_centres=[np.zeros(3), np.array([0.3, 0.0, 0.0])], e_info={"sources": 2},
                          g0_tensors=(st, sf), fit_flags={"warp_seen": 1}, train_check={"ok": True})
    return ctx, io, inp, calls, {"n_w": n_w, "n_h": n_h}


def _args(**over):
    """The flags run_diag reads, at add_args' defaults (add_args itself pulls in every vse_s3 flag)."""
    d = {"change_units": "", "change_min": 1.0, "evidence_max": 1.0, "evidence_on": "model", "geom_stride": 1,
         "voxel": 0.2, "vis_tol": 0.02, "vis_occluder": "d0+s", "voxel_points": "rows", "hidden_keep_s": 0,
         "restore_start": 1, "box": "", "box_depth": 1.5, "box_pad": 0.2, "box_keep_s": 0, "control_seed": 0,
         "control_seeds": 3, "control_uncovered": 1, "n_targets": 4, "diff_gain": 4.0, "verdict_rel": 0.10,
         "verdict_db": 0.3, "specific_ratio": 0.5, "hull_deg": 30.0, "near_deg": 25.0, "far_deg": 45.0,
         "glitter_ratio": 2.0, "glitter_floor": 0.02, "disc_rel": 0.05, "n_grid": 6, "grid_width": 40, "run": "r",
         "hull_tol_deg": 3.0}
    d.update(over)
    return Namespace(**d)


def test_run_diag_dry_run(tmp_path):
    from PIL import Image
    ctx, io, inp, calls, info = _dry_scene(tmp_path)
    res = td.run_diag(ctx, _args(), io, inp)
    back = json.loads((tmp_path / "metrics.json").read_text())              # serialisable, written
    assert back["verdicts"]["hypothesis"] == res["verdicts"]["hypothesis"]
    assert (tmp_path / "rows.pt").exists()
    r = back["rows"]
    assert r["key_born"] == 5 and r["matched_key_born_xyz"] == 3 and r["key_born_unmatched"] == 2
    assert r["changed_colour"] == 5 + info["n_h"] and r["changed_colour_low_photo"] == info["n_h"]
    assert r["in_hidden_s_voxels"]["rows"] == 0                    # the S voxels hold the key-born rows K0 sees
    v = back["variants"]
    assert set(v) >= {"original", "original_dc_only", "model", "w_reset", "sh_reset", "dc_only", "dc_only_all",
                      "voxel_hidden", "voxel_box", "control", "control_s1", "control_s2"}
    # cameras: far = the two orbit cameras at 60 / 70 deg; both outside the edit-camera hull
    assert back["cameras"]["sets"]["far"] == 2 and back["cameras"]["sets"]["far_hull_out"] == 2
    assert back["cameras"]["hull"]["per_camera"]["train/h_far"]["nearest_edit_deg"] > 30
    # the hidden cluster: W-reset recolours it (zero photometric evidence), removes only the hidden born row (never
    # the key-born ones) and adds back the pruned start row of the cluster (the start row at z = 7 has no evidence
    # either: it comes back too)
    w = v["w_reset"]["rows"]
    assert w["reset_color"] == info["n_h"] and w["removed"] == 1 and w["added"] == 2
    # voxel hidden: the cluster voxels and the voxel the fit emptied (z = 7) are hidden; their start rows come back
    vh = v["voxel_hidden"]["rows"]
    assert vh["reset_color"] + vh["reset_geom"] + vh["reset"] >= info["n_h"] and vh["added"] == 2
    assert vh["removed"] == 1
    assert back["voxels"]["hidden"] >= 2 and back["voxels"]["photo_visible"] > 0
    # hidden model rows: the cluster, the hidden born row and the wall row right behind S (occluded by the S entry
    # in every photometric target: the placemat behind the bulldozer)
    assert r["in_hidden_voxels"]["rows"] == info["n_h"] + 2
    # the box behind S: only voxels K0 cannot see (behind the S entry); the wall voxels in front are visible
    assert back["voxels"]["box_voxels"] >= 1
    # far metrics: glitter on the keep px of the model, none once the cluster is reset; the edit stays
    fm, fh, fw = v["model"]["far"], v["voxel_hidden"]["far"], v["w_reset"]["far"]
    # (what is left is the tint edge next to the covered columns: the fake edit is not smooth across C's border)
    assert fm["glitter_rate_keep"] > 0 and fh["glitter_rate_keep"] < 0.5 * fm["glitter_rate_keep"]
    assert fw["glitter_rate_keep"] == pytest.approx(fh["glitter_rate_keep"])
    assert fh["keep_clean_psnr"] > fm["keep_clean_psnr"] + 10
    assert fh["clean_edit_psnr"] == pytest.approx(fm["clean_edit_psnr"])
    fc = v["control"]["far"]
    assert fc["glitter_rate_keep"] == pytest.approx(fm["glitter_rate_keep"])
    assert back["voxels"]["control"]["matched_on"] == "changed rows"
    assert back["voxels"]["control"]["target"] == v["voxel_hidden"]["rows"]["selection"]["reset_changed"]
    assert back["verdicts"]["hypothesis"].startswith("HYPOTHESIS SUPPORTED")
    assert "voxel_hidden@hull_out" in back["verdicts"] and "HELPS" in back["verdicts"]["voxel_hidden"]
    assert "reference original DC only" in back["verdicts"]["dc_only_all"]
    # the grid: one call, 10 titles, 10 tiles per row, >= the far cameras
    assert len(calls) == 1
    path, rows_, titles = calls[0]
    assert len(titles) == 10 and titles[0] == "Original GW" and all(len(t) == 10 for _, t in rows_)
    assert len(rows_) == 4 and any("outside hull" in lab for lab, _ in rows_)
    assert Image.open(path).size[0] == 40 * 10


def test_run_diag_occluder_and_seeds(tmp_path):
    """--vis_occluder d0: only the original surface occludes, so the wall row behind S is visible again (one hidden
    row less); one control seed gives one control variant."""
    ctx, io, inp, _, info = _dry_scene(tmp_path)
    a = td.run_diag(ctx, _args(control_seeds=1, vis_occluder="d0"), io, inp)
    assert a["rows"]["in_hidden_voxels"]["rows"] == info["n_h"] + 1
    assert len(a["voxels"]["control"]["seeds"]) == 1 and "control_s1" not in a["variants"]
    assert a["thresholds"]["hidden_keep_s"] == 0 and a["voxels"]["occluder"] == "d0"


def test_slurm_script():
    p = ROOT / "slurm" / "vse_touch_diag.sh"
    txt = p.read_text()
    assert "IscrC_P2R-GS" in txt and "boost_qos_dbg" in txt
    for v in ("MODEL", "START", "RUN", "OUT"):
        assert f"{v}=${{{v}:-" in txt
    assert "vse_touch_diag.py diag" in txt
    subprocess.run(["bash", "-n", str(p)], check=True)
