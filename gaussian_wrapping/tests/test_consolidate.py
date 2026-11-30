"""CPU tests of the G3 consolidation tools (analyst reply 33; gaussian_wrapping/vse_consolidate.py + the vse_s1
target_draws counter), synthetic tensors only:
(1) the region split masks (bulldozer / table_snow / background) partition the frame;
(2) the violation-map colouring classifies front / behind exactly as vse_s3.lfs_violations (the self-check helper is
    exercised too), with the edit-aware front teacher honoured and behind always against D0;
(3) arc_audit's worst-first sorting and the T5 drop flagging (> 2 dB below the arc median);
(4) lfs_split's domain masks are disjoint and cover the S1 projection (a small boundary stray of S past S1 - the
    union grid is re-origined by vse_s3.support_union - is clipped to S1; a stray share past the tolerance refuses
    loudly); the --vs eval-flag mismatch refusal;
(5) the vse_s1 draw counter accumulates correctly on a real (stub-rendered) fit loop: every draw counted by target
    name, per-group sums equal group_draws, deterministic under the seed, and the fit's model is unchanged by the
    recording (record only);
(6) vtest's pure parts (analyst reply 36): the row-matching rule on synthetic raw states (permuted vg_orig_id +
    newborns -> the exact correspondence; missing / duplicate ids and a newborn with a positive match refuse
    loudly), the drift components, V2's revert predicate (gate-fixed rows never reverted, every threshold
    honoured), the cloned-variant isolation (the input state tensors are never mutated), the per-row gate-fixed
    zero-drift re-assert, and the crop helpers (track-snow = a documented choice, see track_snow_bbox);
(7) the vtest orbit-teacher label (reply 36 review fix): vse_s3.edit_teacher_maps builds an edit-aware entry for
    EVERY requested camera name (orbit poses included), so view_maps' D0 fallback never triggers at orbit poses and
    the vtest.json label must say the held-out and orbit front teachers are the SAME (the old 'D0 fallback /
    DIFFERENT teachers' label was false);
(8) vtest's V5 attribution variants (analyst reply 42), pure parts: the selection predicate on synthetic masses
    (the >= 1 px floor and the 0.8 ratio threshold both honoured), the originals/newborns split by matched start
    row (idx >= 0, never raw vse_born_it alone), V5r through vtest_variant (selected originals reverted to start,
    the set's newborns pruned, nothing else touched), and the plume mask = front ∧ background on synthetic maps
    (table-edge snow excluded - the reason the analyst rejected a box);
(9) the V5 warp-rebuild mirror (reply 42 review fixes): disc_rel is among the adopted V5_WARP_KEYS;
    v5_warp_mirror_check refuses a differing camera set, a flipped per-camera 'used' flag (the disc_rel-drift
    scenario covered_share cannot catch), a differing target count and an out-of-tolerance covered_share; and an
    UNVERIFIABLE rebuild (k1_fit/metrics.json without warp_targets.per_camera) ships no warp columns -
    vtest_warp_targets returns included=False with mirror_checked=False and a recorded reason, never unverified
    masses with included=True.

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider -rs gaussian_wrapping/tests/test_consolidate.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.insert(0, str(GW / "tests"))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from beags import vse_geom as vg  # noqa: E402

import vse_consolidate as vc  # noqa: E402

try:
    import vse_s1
    import vse_s3
except Exception:  # qwenedit env, or simple_knn without the cuda/gcc modules
    vse_s1 = vse_s3 = None

try:
    from test_vse import make_model, _growth_ctx, _fake_render_geom  # noqa: F401
except Exception:
    make_model = _growth_ctx = _fake_render_geom = None

needs_s1 = pytest.mark.skipif(vse_s1 is None or _growth_ctx is None,
                              reason="vse_s1 / the test_vse toy harness not importable (GW env only)")
needs_s3 = pytest.mark.skipif(vse_s3 is None, reason="vse_s3 not importable (GW env only)")


# Copied verbatim from test_vse.py (autouse fixtures do not cross modules); the stub fit densifies on CPU.
@pytest.fixture(autouse=True)
def device_agnostic_build_rotation(monkeypatch):
    if vse_s1 is None or make_model is None:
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


# ====================================================================== (1) region masks partition the frame
def test_region_masks_partition():
    rgb = torch.full((3, 24, 32), 0.4)                                   # mid-grey: neither snow nor yellow
    rgb[:, :6, :6] = torch.tensor([0.9, 0.8, 0.1]).view(3, 1, 1)         # a yellow (bulldozer) patch
    rgb[:, 12:, 12:] = 0.97                                              # a snow patch
    m = vc.region_masks(rgb, dilate_px=2)
    assert set(m) == set(vc.REGIONS)
    total = torch.zeros(24, 32, dtype=torch.int32)
    for v in m.values():
        assert v.shape == (24, 32) and v.dtype == torch.bool
        total += v.int()
    assert bool((total == 1).all())                                      # a partition: each pixel in exactly one
    assert bool(m["bulldozer"][2, 2]) and bool(m["table_snow"][20, 20]) and bool(m["background"][2, 30])
    # the dilation grows the bulldozer region
    m0 = vc.region_masks(rgb, dilate_px=0)
    assert int(m["bulldozer"].sum()) > int(m0["bulldozer"].sum())


def test_region_shares_pooling():
    maps = {"with_depth": torch.ones(4, 4, dtype=torch.bool), "front": torch.zeros(4, 4, dtype=torch.bool),
            "behind": torch.zeros(4, 4, dtype=torch.bool)}
    maps["front"][0, 0] = True
    maps["behind"][3, 3] = True
    regions = {"bulldozer": torch.zeros(4, 4, dtype=torch.bool), "table_snow": torch.zeros(4, 4, dtype=torch.bool),
               "background": torch.ones(4, 4, dtype=torch.bool)}
    regions["bulldozer"][0, 0] = True
    regions["background"][0, 0] = False
    sh = vc.region_shares(maps, regions)
    assert sh["bulldozer"] == {"with_depth": 1, "front": 1, "behind": 0, "front_share": 1.0, "behind_share": 0.0}
    assert sh["background"]["behind"] == 1 and sh["background"]["front"] == 0
    pooled = vc.pool_region_shares([sh, sh])
    assert pooled["bulldozer"]["front"] == 2 and pooled["bulldozer"]["front_share"] == 1.0


# ====================================================================== (2) violation maps + colouring
def _toy_depths():
    H, W = 6, 8
    D0 = torch.full((H, W), 5.0)
    A0 = torch.ones(H, W)
    D = D0.clone()
    D[0, 0] = 5.0 - vg.TAU_ADD - 0.05                                    # front of D0
    D[1, 1] = 5.0 * (1 + vg.TAU_RM_REL) + 0.05                           # behind D0
    D[2, 2] = 0.0                                                        # hole
    s = torch.zeros(H, W, dtype=torch.bool)
    s[3, 3] = True                                                       # in the support projection: never scored
    D[3, 3] = 1.0
    return D, D0, A0, s


def test_violation_maps_classification():
    D, D0, A0, s = _toy_depths()
    m = vc.violation_maps(D, D0, A0, s_mask=s)
    assert int(m["front"].sum()) == 1 and bool(m["front"][0, 0])
    assert int(m["behind"].sum()) == 1 and bool(m["behind"][1, 1])
    assert int(m["hole"].sum()) == 1 and bool(m["hole"][2, 2])
    assert not bool(m["valid"][3, 3])                                    # the s_mask pixel is excluded
    assert int(m["valid"].sum()) == 6 * 8 - 1 and int(m["with_depth"].sum()) == 6 * 8 - 2
    # edit-aware teacher: front against Dt (nearer), behind stays against D0
    Dt = D0.clone()
    Dt[0, 0] = D[0, 0] - 0.01                                            # the edit teacher says there IS content here
    me = vc.violation_maps(D, D0, A0, s_mask=s, Dt=Dt)
    assert int(me["front"].sum()) == 0 and int(me["behind"].sum()) == 1


@needs_s3
def test_violation_maps_match_vse_s3_aggregate():
    D, D0, A0, s = _toy_depths()
    m = vc.violation_maps(D, D0, A0, s_mask=s)
    vc.check_maps_vs_aggregate(m, D, D0, A0, s, None, vg.TAU_ADD)        # raises on any mismatch
    c = vse_s3.lfs_violations(D, D0, A0, s)
    assert {k: int(m[k].sum()) for k in c} == c
    # a tampered map is refused loudly
    m["front"][5, 5] = True
    with pytest.raises(SystemExit):
        vc.check_maps_vs_aggregate(m, D, D0, A0, s, None, vg.TAU_ADD)


def test_violation_overlay_colours():
    rgb = torch.full((3, 4, 4), 0.5)
    front = torch.zeros(4, 4, dtype=torch.bool)
    behind = torch.zeros(4, 4, dtype=torch.bool)
    front[0, 0], behind[1, 1] = True, True
    out = vc.violation_overlay(rgb, front, behind)
    assert torch.allclose(out[:, 0, 0], torch.tensor([1.0, 0.0, 0.0]))   # front = red
    assert torch.allclose(out[:, 1, 1], torch.tensor([0.0, 0.3, 1.0]))   # behind = blue
    assert torch.allclose(out[:, 2, 2], torch.tensor([0.2, 0.2, 0.2]))   # elsewhere: the render at 40%


# ====================================================================== (3) arc_audit sorting + T5 flags
def test_flag_drop_candidates_sorting_and_flags():
    entries = [{"name": f"t{i}", "psnr_W": v} for i, v in enumerate([30.0, 29.0, 28.0, 27.0, 20.0])]
    rows, med = vc.flag_drop_candidates(entries)
    assert med == 28.0
    assert [e["name"] for e in rows] == ["t4", "t3", "t2", "t1", "t0"]   # worst first
    assert [e["t5_drop_candidate"] for e in rows] == [True, False, False, False, False]
    # a frame with no scored pixels sorts last and is never flagged
    rows2, _ = vc.flag_drop_candidates(entries + [{"name": "none", "psnr_W": None}])
    assert rows2[0]["name"] == "t4" and rows2[-1]["name"] == "none" and not rows2[-1]["t5_drop_candidate"]


def test_orbit_frame_ids():
    ids = vc.orbit_frame_ids(260)
    assert ids == sorted(set(ids))                                       # sorted, unique
    assert set(range(0, 260, 8)) <= set(ids) and set(range(120, 137)) <= set(ids)
    assert vc.orbit_frame_ids(100)[-1] <= 99                             # the dense band clips to the path


# ====================================================================== (4) lfs_split domains
def test_split_domains_disjoint_and_cover_s1():
    m_s1 = torch.zeros(20, 20, dtype=torch.bool)
    m_s1[2:18, 2:18] = True
    m_s = torch.zeros(20, 20, dtype=torch.bool)
    m_s[4:16, 4:16] = True                                               # 144 px, all inside S1
    d_s, d_rest = vc.split_domains(m_s, m_s1)
    assert bool((d_s == m_s).all())
    assert not bool((d_s & d_rest).any())                                # disjoint
    assert bool(((d_s | d_rest) == m_s1).all())                          # together they ARE the S1 projection


def test_split_domains_boundary_stray_clipped_large_stray_refused():
    # the union grid is re-origined (vse_s3.support_union), so a few silhouette-edge px of S may poke past S1:
    # those are clipped to S1, not refused (the clipped domains still partition S1)
    m_s1 = torch.zeros(20, 20, dtype=torch.bool)
    m_s1[2:18, 2:18] = True
    m_s = torch.zeros(20, 20, dtype=torch.bool)
    m_s[4:16, 4:16] = True
    edge = m_s.clone()
    edge[1, 4] = True                                                    # 1/145 px outside S1: boundary offset
    d_s, d_rest = vc.split_domains(edge, m_s1)
    assert bool((d_s == m_s).all())                                      # the stray px was clipped off
    assert not bool((d_s & ~m_s1).any())
    assert not bool((d_s & d_rest).any()) and bool(((d_s | d_rest) == m_s1).all())
    # a large stray share = the union grid genuinely lost S voxels: loud refusal
    bad = m_s.clone()
    bad[0, :] = True                                                     # 20/164 px outside: far past the tolerance
    with pytest.raises(SystemExit):
        vc.split_domains(bad, m_s1)
    with pytest.raises(SystemExit):                                      # tolerance 0 restores the strict behaviour
        vc.split_domains(edge, m_s1, stray_tol=0.0)


def test_check_vs_eval_args_mismatch_refused(tmp_path):
    import argparse
    import json as _json
    args = argparse.Namespace(**{k: f"v_{k}" for k in vc.ADOPT_KEYS})
    vs = tmp_path / "it_other"
    (vs / "args").mkdir(parents=True)
    # no record at all: refused (the comparison run has no finished eval to share the context)
    with pytest.raises(SystemExit):
        vc.check_vs_eval_args(args, str(vs))
    rec = {k: f"v_{k}" for k in vc.ADOPT_KEYS}
    (vs / "args" / "k1_eval.json").write_text(_json.dumps(rec))
    vc.check_vs_eval_args(args, str(vs))                                 # identical flags: fine
    rec["k_new"] = "something_else"                                      # a differing teacher-relevant flag: refused
    (vs / "args" / "k1_eval.json").write_text(_json.dumps(rec))
    with pytest.raises(SystemExit):
        vc.check_vs_eval_args(args, str(vs))


# ====================================================================== (5) the vse_s1 target_draws counter
def _draw_fit(monkeypatch, groups=None, p_key=0.0, n_iters=24, seed=0):
    ctx = _growth_ctx(monkeypatch)
    torch.manual_seed(seed)
    g, anc = vse_s1.fresh_model(ctx)
    gen = torch.Generator().manual_seed(5)
    targets, by_group = [], {"a": set(), "b": set()}
    for i, cam in enumerate(ctx.train):
        out = _fake_render_geom(cam, ctx.g0, None, colors=torch.rand(ctx.g0._xyz.shape[0], 3, generator=gen))
        t = {"cam": cam, "rgb": out["rgb"].detach().half(), "name": cam.image_name, "kind": "arc"}
        if groups:
            t["group"] = "a" if i % 2 == 0 else "b"
            by_group[t["group"]].add(t["name"])
        targets.append(t)
    if p_key > 0:
        targets.insert(0, {"cam": ctx.train[0], "rgb": targets[0]["rgb"], "name": "key/K0", "kind": "key"})
    st = vse_s1.fit(ctx, g, anc, targets, n_iters, priors=False, p_key=p_key, groups=groups)
    return g, st, by_group


@needs_s1
def test_target_draws_accumulates_and_matches_group_draws(monkeypatch):
    groups = {"a": 0.6, "b": 0.4}
    _, st, by_group = _draw_fit(monkeypatch, groups=groups, p_key=0.25)
    td = st["target_draws"]
    assert sum(td.values()) == st["iterations"]                          # every draw of the loop is counted once
    for gname in ("a", "b"):                                             # per-target names split the group counts
        assert sum(v for n, v in td.items() if n in by_group[gname]) == st["group_draws"][gname]
    assert td.get("key/K0", 0) == st["iterations"] - sum(st["group_draws"].values())


@needs_s1
def test_target_draws_without_groups(monkeypatch):
    _, st, _ = _draw_fit(monkeypatch)
    td = st["target_draws"]
    assert "group_draws" not in st and sum(td.values()) == st["iterations"]
    assert all(n.startswith("img") for n in td)


@needs_s1
def test_target_draws_deterministic_and_record_only(monkeypatch):
    ga, sa, _ = _draw_fit(monkeypatch, groups={"a": 0.5, "b": 0.5}, p_key=0.1, seed=3)
    gb, sb, _ = _draw_fit(monkeypatch, groups={"a": 0.5, "b": 0.5}, p_key=0.1, seed=3)
    assert sa["target_draws"] == sb["target_draws"]                      # same seed, same counts
    for attr in ("_xyz", "_features_dc", "_opacity", "_scaling", "_rotation"):
        assert torch.equal(getattr(ga, attr), getattr(gb, attr)), attr   # the counter records, never steers


# ====================================================================== (6) vtest (reply 36): pure CPU parts
def _vt_state(oid, born, seed=0):
    """Synthetic RAW state dict (the torch.load(state.pt) shape vtest reads): row tensors + the two matching extras."""
    n = len(oid)
    g = torch.Generator().manual_seed(seed)
    t = {"_xyz": torch.randn(n, 3, generator=g), "_features_dc": torch.randn(n, 1, 3, generator=g),
         "_features_rest": torch.randn(n, 2, 3, generator=g), "_opacity": torch.randn(n, 1, generator=g),
         "_scaling": torch.randn(n, 3, generator=g), "_rotation": torch.randn(n, 4, generator=g)}
    return {"tensors": t, "filter_3D": torch.rand(n, 1, generator=g), "active_sh_degree": 2,
            "extras": {"vg_orig_id": torch.tensor(oid, dtype=torch.int64),
                       "vse_born_it": torch.tensor(born, dtype=torch.int64)}}


def test_vtest_match_permuted_ids_and_newborns():
    st_s = _vt_state([1, 2, 3, 4, 0, 0], [-1, -1, -1, -1, 10, 20], seed=1)       # start: 4 originals + 2 own newborns
    st_m = _vt_state([3, 1, 4, 2, 0, 0, 0, 0], [-1, -1, -1, -1, -2, -2, 3, 7], seed=2)
    st_m["tensors"]["_xyz"][4] = st_s["tensors"]["_xyz"][5]                      # unmoved born-earlier row: matches
    # model row 5 keeps a random xyz: a MOVED born-earlier row has no defined drift and stays unmatched
    m = vc.vtest_match(st_m, st_s)
    assert m["idx"].tolist() == [2, 0, 3, 1, 5, -1, -1, -1]                      # ids permuted -> exact id match
    assert m["newborn"].tolist() == [False] * 6 + [True, True]                   # raw born_it >= 0 only
    assert m["born_earlier"].tolist() == [False] * 4 + [True, True, False, False]
    assert m["orig"].tolist() == [True] * 4 + [False] * 4
    c = m["counts"]
    assert c["originals_id_matched"] == 4 and c["originals_unmatched"] == 0
    assert c["born_earlier_xyz_matched"] == 1 and c["born_earlier_unmatched_moved"] == 1
    assert c["fit_newborns"] == 2


def test_vtest_match_refusals():
    st_s = _vt_state([1, 2], [-1, -1])
    st_m = _vt_state([1, 2], [-1, -1])
    bad = _vt_state([1, 2], [-1, -1])
    del bad["extras"]["vg_orig_id"]                                              # missing ids: loud refusal
    with pytest.raises(SystemExit):
        vc.vtest_match(bad, st_s)
    with pytest.raises(SystemExit):
        vc.vtest_match(st_m, bad)
    dup = _vt_state([1, 1], [-1, -1])                                            # ambiguous ids: loud refusal
    with pytest.raises(SystemExit):
        vc.vtest_match(dup, st_s)
    inc = _vt_state([5, 0], [5, -1])                                             # a newborn with a positive id match
    st_s5 = _vt_state([5, 6], [-1, -1])
    with pytest.raises(SystemExit):
        vc.vtest_match(inc, st_s5)


def test_vtest_drift_values_and_nan():
    from beags import edit_lobe as el
    st = _vt_state([1, 2, 3], [-1, -1, -1], seed=3)
    mt = {k: v.clone() for k, v in st["tensors"].items()}
    mt["_features_dc"][0, 0, 1] += 0.2 / el.C0SH                                 # dRGB = 0.2 on row 0
    mt["_opacity"][1] = 4.0
    st["tensors"]["_opacity"][1] = 0.0                                           # dAlpha = sigmoid(4) - 0.5
    mt["_xyz"][2] = st["tensors"]["_xyz"][2] + torch.tensor([0.6, 0.8, 0.0])     # |dxyz| = 1.0 -> 0.5 voxel
    idx = torch.tensor([0, 1, 2, -1])                                            # a 4th, unmatched row
    for k in mt:
        mt[k] = torch.cat([mt[k], mt[k][:1]])
    d = vc.vtest_drift(mt, st["tensors"], idx, voxel=2.0)
    assert abs(float(d["drgb"][0]) - 0.2) < 1e-5 and float(d["drgb"][1]) < 1e-6
    assert abs(float(d["dalpha"][1]) - (torch.sigmoid(torch.tensor(4.0)).item() - 0.5)) < 1e-6
    assert abs(float(d["dxyz_vox"][2]) - 0.5) < 1e-5
    assert d["defined"].tolist() == [True, True, True, False]
    assert bool(torch.isnan(d["drgb"][3]))                                       # drift undefined without a match
    with pytest.raises(ValueError):
        vc.vtest_drift(mt, st["tensors"], idx, voxel=0.0)


def test_vtest_v2_predicate_thresholds_and_gate():
    nan = float("nan")
    drift = {"drgb": torch.tensor([0.20, 0.20, 0.00, 0.05, 0.50, nan]),
             "dalpha": torch.tensor([0.00, 0.00, 0.00, 0.10, 0.00, nan]),
             "dxyz_vox": torch.tensor([0.00, 0.00, 0.60, 0.20, 0.00, nan]),
             "defined": torch.tensor([True, True, True, True, True, False])}
    trainable = torch.tensor([True, True, True, True, False, True])              # row 4 = gate-fixed
    wsum = torch.tensor([0.1, 10.0, 10.0, 0.0, 0.0, 0.0])
    theta = torch.tensor([1.0, 1.0, 0.10, 1.0, 1.0, 1.0])                        # 0.10 rad < 20 deg
    sel = vc.vtest_v2_mask(trainable, drift, wsum, theta)
    # row 0: moved + no mass -> in; row 1: moved but well-supervised from a wide cone -> out;
    # row 2: moved + narrow cone -> in; row 3: under every drift bar -> out;
    # row 4: gate-fixed is NEVER reverted however far it drifted; row 5: drift undefined -> out
    assert sel.tolist() == [True, False, True, False, False, False]
    # each drift bar alone is honoured (mass low everywhere)
    lo = torch.zeros(3)
    d2 = {"drgb": torch.tensor([0.10, 0.0, 0.0]), "dalpha": torch.tensor([0.0, 0.20, 0.0]),
          "dxyz_vox": torch.tensor([0.0, 0.0, 0.50]), "defined": torch.ones(3, dtype=torch.bool)}
    assert vc.vtest_v2_mask(torch.ones(3, dtype=torch.bool), d2, lo, torch.ones(3)).tolist() == [True, True, True]


def test_vtest_variant_cloned_isolation():
    st = _vt_state([1, 2, 3, 4], [-1, -1, -1, -1], seed=4)
    stm = _vt_state([1, 2, 3, 4, 0], [-1, -1, -1, -1, 2], seed=5)
    mt, mf = stm["tensors"], stm["filter_3D"]
    keep = {k: v.clone() for k, v in mt.items()}
    keep_f = mf.clone()
    idx = torch.tensor([0, 1, 2, 3, -1])
    prune = torch.tensor([False, False, False, False, True])
    revert = torch.tensor([True, False, True, False, False])
    inv_op = lambda t: torch.log(t / (1 - t))                                    # noqa: E731
    out, filt, touched = vc.vtest_variant(mt, mf, prune=prune, revert=revert, st=st["tensors"],
                                          sf=st["filter_3D"], idx=idx, inv_opacity=inv_op)
    for k in mt:                                                                 # the inputs are NEVER mutated
        assert torch.equal(mt[k], keep[k]), k
    assert torch.equal(mf, keep_f)
    for k in out:                                                                # reverted rows = the start rows
        if k in st["tensors"]:
            assert torch.equal(out[k][revert], st["tensors"][k][idx[revert]].to(out[k].dtype)), k
            assert torch.equal(out[k][~revert & ~prune], mt[k][~revert & ~prune]), k
    assert torch.equal(filt[revert], st["filter_3D"][idx[revert]])
    assert float(torch.sigmoid(out["_opacity"][prune]).max()) <= 1e-5            # pruned rows render invisible
    assert touched.tolist() == (revert | prune).tolist()
    with pytest.raises(ValueError):                                              # an unmatched revert row is loud
        vc.vtest_variant(mt, mf, revert=torch.tensor([False] * 4 + [True]), st=st["tensors"],
                         sf=st["filter_3D"], idx=idx)
    with pytest.raises(ValueError):                                              # prune needs the activation
        vc.vtest_variant(mt, mf, prune=prune)


def test_vtest_gate_fixed_check():
    st = _vt_state([1, 2, 3], [-1, -1, -1], seed=6)
    mt = {k: v.clone() for k, v in st["tensors"].items()}
    idx = torch.tensor([0, 1, -1])
    fixed = torch.tensor([True, True, True])
    r = vc.vtest_gate_fixed_check(mt, st["tensors"], fixed, idx)
    assert r == {"fixed_rows": 3, "checked": 2, "unmatched": 1, "changed_rows": 0, "max_abs_d": 0.0}
    mt["_scaling"][1, 0] += 1e-3                                                 # any bit of drift on a fixed row
    r2 = vc.vtest_gate_fixed_check(mt, st["tensors"], fixed, idx)
    assert r2["changed_rows"] == 1 and r2["max_abs_d"] > 0


def test_vtest_crops():
    m = torch.zeros(128, 128, dtype=torch.bool)
    assert vc.crop_bbox(m) == (0, 128, 0, 128)                                   # empty mask: the full frame
    m[90:100, 30:40] = True
    y0, y1, x0, x1 = vc.crop_bbox(m, pad=12, min_side=64)
    assert y0 <= 90 - 12 and y1 >= 100 + 12 and x0 <= 30 - 12 and x1 >= 40 + 12
    assert y1 - y0 >= 64 and x1 - x0 >= 64 and 0 <= y0 and y1 <= 128 and 0 <= x0 and x1 <= 128
    rgb = torch.full((3, 128, 128), 0.4)
    assert vc.track_snow_bbox(rgb) == (64, 128, 32, 96)                          # no snow: lower-centre quarter
    rgb[:, 90:100, 30:40] = 0.97                                                 # a snow patch on the track area
    rgb[:, 5:15, 30:40] = 0.97                                                   # upper-half snow is IGNORED
    b = vc.track_snow_bbox(rgb)
    assert b[0] >= 64 - 12 and b[0] <= 90 and b[1] >= 100 and b[2] <= 30 and b[3] >= 40
    tile = vc.crop_tile(rgb, b)
    assert tile.shape == (3, b[1] - b[0], b[3] - b[2])


# ====================================================================== (8) vtest V5 (reply 42): pure CPU parts
def test_vtest_v5_selection_predicate():
    # reply 42 step 4: plume_mass >= 1 px AND plume/(plume+edit) >= 0.8
    plume = torch.tensor([5.0, 0.5, 4.0, 0.0, 1.0, 9.0])
    edit = torch.tensor([1.0, 0.0, 1.1, 0.0, 0.0, 0.5])
    sel = vc.vtest_v5_mask(plume, edit)
    # row 0: 5/6 = 0.833 in; row 1: ratio 1.0 but < 1 px -> OUT (the floor); row 2: 4/5.1 = 0.784 < 0.8 -> OUT
    # (ratio honoured); row 3: no mass at all -> out; row 4: 1 px, zero edit mass -> ratio 1 -> in; row 5: in
    assert sel.tolist() == [True, False, False, False, True, True]
    # the ratio bar is a parameter (boundary checked at an exactly-representable 0.5: plume == edit passes)
    assert vc.vtest_v5_mask(torch.tensor([2.0]), torch.tensor([2.0]), ratio=0.5).tolist() == [True]
    assert vc.vtest_v5_mask(torch.tensor([2.0]), torch.tensor([2.1]), ratio=0.5).tolist() == [False]
    # the px floor is a parameter too
    assert vc.vtest_v5_mask(plume, edit, min_px=6.0).tolist() == [False, False, False, False, False, True]
    with pytest.raises(ValueError):                                              # row-count mismatch is loud
        vc.vtest_v5_mask(torch.ones(3), torch.ones(4))
    with pytest.raises(ValueError):                                              # a negative "mass" is loud
        vc.vtest_v5_mask(torch.tensor([-1.0]), torch.tensor([1.0]))


def test_vtest_v5_split_by_matched_start_row():
    # reply 42 step 5 + review correction: originals = idx >= 0 (a MATCHED born-earlier row counts), newborns = the
    # rest of the set (fit newborns + unmatched moved born-earlier rows) - never raw vse_born_it alone
    sel = torch.tensor([True, True, False, True, True])
    idx = torch.tensor([3, -1, 2, 0, -1])
    rv, pr = vc.vtest_v5_split(sel, idx)
    assert rv.tolist() == [True, False, False, True, False]
    assert pr.tolist() == [False, True, False, False, True]
    assert not bool((rv & pr).any()) and bool(((rv | pr) == sel).all())          # disjoint, exactly the selection
    with pytest.raises(ValueError):
        vc.vtest_v5_split(sel, torch.tensor([0, 1, 2]))


def test_vtest_v5r_reverts_originals_prunes_newborns():
    # V5r on a synthetic state through vtest_variant: the selected matched rows go back to start, the selected
    # unmatched (newborn) rows become invisible, every unselected row is untouched
    st = _vt_state([1, 2, 3], [-1, -1, -1], seed=7)
    stm = _vt_state([1, 2, 3, 0, 0], [-1, -1, -1, 4, 9], seed=8)
    mt, mf = stm["tensors"], stm["filter_3D"]
    idx = torch.tensor([0, 1, 2, -1, -1])
    sel = torch.tensor([True, False, True, True, False])                         # 2 originals + 1 newborn selected
    rv, pr = vc.vtest_v5_split(sel, idx)
    inv_op = lambda t: torch.log(t / (1 - t))                                    # noqa: E731
    out, filt, touched = vc.vtest_variant(mt, mf, prune=pr, revert=rv, st=st["tensors"],
                                          sf=st["filter_3D"], idx=idx, inv_opacity=inv_op)
    assert touched.tolist() == sel.tolist()                                      # touched = exactly the selection
    for k in out:
        if k in st["tensors"]:
            assert torch.equal(out[k][rv], st["tensors"][k][idx[rv]].to(out[k].dtype)), k    # originals reverted
        assert torch.equal(out[k][~sel], mt[k][~sel]), k                         # unselected rows untouched
    assert float(torch.sigmoid(out["_opacity"][pr]).max()) <= 1e-5               # the set's newborns pruned
    assert not torch.equal(out["_opacity"][1], inv_op(torch.tensor([1e-6])))     # unselected newborn-free row kept
    # the whole-set prune (V5p) needs no match at all
    outp, _, tp = vc.vtest_variant(mt, mf, prune=sel, inv_opacity=inv_op)
    assert tp.tolist() == sel.tolist()
    assert float(torch.sigmoid(outp["_opacity"][sel]).max()) <= 1e-5


def test_v5_plume_mask_front_and_background():
    # reply 42 step 1: plume pixels = front violations ∧ the frame's BACKGROUND region (front ∧ snow is excluded -
    # the table-edge snow a box would have caught)
    front = torch.zeros(24, 32, dtype=torch.bool)
    front[2, 30] = True                                                          # front violation over background
    front[20, 20] = True                                                         # front violation over table snow
    front[2, 2] = True                                                           # front violation over the bulldozer
    rgb = torch.full((3, 24, 32), 0.4)                                           # the synthetic V0 render of (1)
    rgb[:, :6, :6] = torch.tensor([0.9, 0.8, 0.1]).view(3, 1, 1)                 # yellow (bulldozer) patch
    rgb[:, 12:, 12:] = 0.97                                                      # snow patch
    regions = vc.region_masks(rgb, dilate_px=2)
    m = vc.v5_plume_mask(front, regions["background"])
    assert m.shape == (24, 32) and m.dtype == torch.bool and not m.is_cuda
    assert bool(m[2, 30])                                                        # background front px kept
    assert not bool(m[20, 20]) and not bool(m[2, 2])                             # snow / bulldozer px excluded
    assert int(m.sum()) == 1
    assert int(vc.v5_plume_mask(torch.zeros(4, 4, dtype=torch.bool), torch.ones(4, 4, dtype=torch.bool)).sum()) == 0


# ====================================================================== (9) vtest V5 warp mirror (reply 42 review)
def test_v5_warp_keys_cover_disc_rel():
    # reply 42 review fix: unc_config reads --disc_rel when --warp_uncovered is on; a rebuild with the CLI default
    # instead of the fit's recorded value could flip a camera's use = trained+unc_trained > 0 decision, so the key
    # must be among the adopted ones (and the used-flag mirror guards records too old to carry it)
    assert "disc_rel" in vc.V5_WARP_KEYS
    for k in ("warp_uncovered", "w_unc", "unc_margin", "unc_exclude_s", "replay_k_drop"):
        assert k in vc.V5_WARP_KEYS, k


def _mirror_dicts():
    per = {"camA": {"covered_share": 0.5, "used": True}, "camB": {"covered_share": 0.2, "used": False}}
    rec_w = {"per_camera": {k: dict(v) for k, v in per.items()}, "targets": 1}
    winfo = {"per_camera": {k: dict(v) for k, v in per.items()}, "targets": 1}
    return rec_w, winfo


def test_v5_warp_mirror_check_passes_and_refuses():
    rec_w, winfo = _mirror_dicts()
    assert vc.v5_warp_mirror_check(rec_w, winfo, "m.json") == 0.0                 # exact mirror passes
    winfo["per_camera"]["camA"]["covered_share"] += 5e-4                          # within tolerance: passes, delta
    assert 0 < vc.v5_warp_mirror_check(rec_w, winfo, "m.json") <= vc.V5_WARP_SHARE_TOL
    winfo["per_camera"]["camA"]["covered_share"] = 0.6                            # past it: loud refusal
    with pytest.raises(SystemExit):
        vc.v5_warp_mirror_check(rec_w, winfo, "m.json")
    rec_w2, winfo2 = _mirror_dicts()                                              # a differing camera NAME SET
    del winfo2["per_camera"]["camB"]
    with pytest.raises(SystemExit):
        vc.v5_warp_mirror_check(rec_w2, winfo2, "m.json")
    # a flipped per-camera 'used' flag refuses even with identical covered shares - the disc_rel drift scenario:
    # the uncovered exclusions flip use = trained+unc_trained > 0 without moving covered_share at all
    rec_w3, winfo3 = _mirror_dicts()
    winfo3["per_camera"]["camB"]["used"] = True
    winfo3["targets"] = 2
    with pytest.raises(SystemExit):
        vc.v5_warp_mirror_check(rec_w3, winfo3, "m.json")
    rec_w4, winfo4 = _mirror_dicts()                                              # a differing shipped target count
    winfo4["targets"] = 2
    with pytest.raises(SystemExit):
        vc.v5_warp_mirror_check(rec_w4, winfo4, "m.json")


@needs_s3
def test_vtest_warp_targets_unverifiable_rebuild_omitted(tmp_path):
    """reply 42 review fix: without k1_fit/metrics.json's warp_targets.per_camera record the rebuild is UNVERIFIABLE,
    so vtest_warp_targets ships NO warp columns (included=False, mirror_checked=False, reason recorded for
    vtest.json's V5.edit_mass.warp) instead of unverified masses - and never reaches the rebuild itself (co / I_k1 /
    fan_targets are None here and would blow up)."""
    import json as _json
    from types import SimpleNamespace

    class Run:
        root = str(tmp_path)

        def __call__(self, *p):
            return str(Path(self.root).joinpath(*p))

    run = Run()
    ctx = SimpleNamespace(args=SimpleNamespace())
    tg, info = vc.vtest_warp_targets(ctx, run, None, None, None)                  # no args/k1_fit.json at all
    assert tg is None and info["included"] is False and "unrecorded" in info["reason"]
    (tmp_path / "args").mkdir()
    (tmp_path / "args" / "k1_fit.json").write_text(_json.dumps({"warp_targets": ""}))
    tg, info = vc.vtest_warp_targets(ctx, run, None, None, None)                  # a fit without warp targets
    assert tg is None and info["included"] is False and "no warp targets" in info["reason"]
    (tmp_path / "args" / "k1_fit.json").write_text(_json.dumps({"warp_targets": "fan"}))
    tg, info = vc.vtest_warp_targets(ctx, run, None, None, None)                  # flags on, metrics.json missing
    assert tg is None and info["included"] is False and info["mirror_checked"] is False
    assert "per_camera" in info["reason"]
    (tmp_path / "k1_fit").mkdir()
    (tmp_path / "k1_fit" / "metrics.json").write_text(_json.dumps({"warp_targets": {"cameras": 3}}))
    tg, info = vc.vtest_warp_targets(ctx, run, None, None, None)                  # record without per_camera
    assert tg is None and info["included"] is False and info["mirror_checked"] is False
    assert "per_camera" in info["reason"]


# ====================================================================== (7) the orbit front teacher label (reply 36
# review fix): the old vtest.json label claimed the orbit front falls back to D0 - false, because edit_teacher_maps
# builds an edit-aware entry for EVERY requested camera name once its teacher cache entry exists
def test_vtest_orbit_teacher_note_truthful():
    note = vc.VT_ORBIT_TEACHER_NOTE
    assert "edit-aware" in note and "SAME" in note                               # states the truth
    assert "no edit-teacher entry exists" not in note                            # the false claim must not come back
    assert "DIFFERENT front teachers" not in note


@needs_s3
def test_edit_teacher_maps_covers_every_requested_name(monkeypatch):
    """The contract the vtest label now relies on: edit_teacher_maps returns an entry for EVERY name in `names`
    (orbit names included) - there is no name for which view_maps' Dts.get() would come back None."""
    from types import SimpleNamespace
    monkeypatch.setattr(vse_s1, "DEV", "cpu")                                    # dev() = vse_s1.DEV
    H, W = 4, 5
    names = ["train/DSCF0001", "orbit/128"]                                      # a held-out-style + an orbit name

    class Teach:                                                                 # the TeacherCache surface used
        cams = {n: n for n in names}
        views = {n: torch.zeros(3) for n in names}

        def get(self, n, d):
            return {"D0": torch.full((H, W), 5.0)}

    def fake_render_np(cam, anchor, pipe):
        return None, torch.full((H, W), 4.0), None                               # the anchor's depth

    def fake_edit_aware_depth(view, D0, Da, ve, de, tol_rel):
        Dt, seen = D0.clone(), torch.zeros(H, W, dtype=torch.bool)
        Dt[0, 0], seen[0, 0] = D0[0, 0] - 1.0, True                              # one lowered pixel: stats exercised
        return Dt, seen

    monkeypatch.setattr(vse_s3, "s2", SimpleNamespace(render_np=fake_render_np))
    monkeypatch.setattr(vse_s3, "vg", SimpleNamespace(edit_aware_depth=fake_edit_aware_depth))
    ctx = SimpleNamespace(teacher=Teach(), pipe=None)
    Dts, info = vse_s3.edit_teacher_maps(ctx, anchor=None, teachers=[], names=names, tol_rel=0.05)
    assert set(Dts) == set(names)                                                # EVERY name, orbit included
    assert all(not v.is_cuda for v in Dts.values())
    assert info["views"] == 2 and info["lowered_share"] > 0
    assert abs(info["lowered_mean_dz"] - 1.0) < 1e-6
