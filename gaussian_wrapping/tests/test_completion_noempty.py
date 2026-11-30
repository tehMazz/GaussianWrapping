"""CPU tests of arm 2a-noempty (TRELLIS + 3D pinned without the proven-empty-space rule, GLOSSARY.md section 8):
trellis_complete.py --no_empty (forbid set, violation score) and completion_gs.py --select notknown.

    python -m pytest -q gaussian_wrapping/tests/test_completion_noempty.py      (gaussian_wrapping env, no GPU)

No TRELLIS import: trellis_complete.py imports TRELLIS only inside load_models; completion_gs.py's GPU-only imports
(fused_ssim, the renderer, the model loader) are stubbed to load select_generated.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from completion.frame import lookup, voxel_centres  # noqa: E402

RES = 128


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tc():
    return load("trellis_complete", GW / "completion" / "trellis_complete.py")


@pytest.fixture
def cg(monkeypatch):
    """completion_gs.py with its GPU-only imports stubbed (only select_generated is used)."""
    stubs = {"fused_ssim": {"fused_ssim": None},
             "beags.common": {"load_model": None, "parse_args": None},
             "gaussian_renderer.beags_api": {"render_labels": None},
             "utils.general_utils": {"inverse_sigmoid": None},
             "completion.gw_utils": {n: None for n in ("PARAMS", "append_rows", "keep_rows", "orbit_cameras",
                                                       "rgb_to_sh0", "save_model", "sh0_to_rgb")}}
    for name, attrs in stubs.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    return load("completion_gs_under_test", GW / "completion_gs.py")


def synthetic_grids():
    """128^3 grids over the object cube, axis (i, j, k) = (x, y, z): known slab on -x, other block on +y, free block
    on +x, outside block on -y, the rest unknown."""
    z = np.zeros((RES,) * 3, bool)
    g = {n: z.copy() for n in ("known", "free", "other", "outside")}
    g["known"][20:40, 40:88, 40:88] = True
    g["free"][90:120, 40:88, 40:88] = True
    g["other"][50:80, 100:120, 40:88] = True
    g["outside"][50:80, 5:25, 40:88] = True
    g["unknown"] = ~(g["known"] | g["free"] | g["other"] | g["outside"])
    return g


def centre(i, j, k):
    return (np.array([[i, j, k]], dtype=np.float64) + 0.5) / RES - 0.5


# ---------------------------------------------------------------- generation: forbid set and violation


def test_forbid_grid_default_is_free_other_outside(tc):
    g = synthetic_grids()
    assert np.array_equal(tc.forbid_grid(g), g["free"] | g["other"] | g["outside"])
    assert np.array_equal(tc.forbid_grid(g, no_empty=False), g["free"] | g["other"] | g["outside"])


def test_forbid_grid_no_empty_is_other_only(tc):
    g = synthetic_grids()
    f = tc.forbid_grid(g, no_empty=True)
    assert np.array_equal(f, g["other"])
    assert not (f & g["free"]).any() and not (f & g["outside"]).any()
    f[:] = True  # a copy: the caller's grid is not aliased
    assert not g["other"].all()


def test_grids_64_no_empty_frees_proven_empty_but_keeps_other_and_known(tc):
    g = synthetic_grids()
    k_def, f_def = (a.numpy() for a in tc.grids_64(g, 0, device="cpu"))
    k_ne, f_ne = (a.numpy() for a in tc.grids_64(g, 0, device="cpu", no_empty=True))
    assert np.array_equal(k_def, k_ne) and k_ne.any()        # known pinned the same way
    p = voxel_centres(64)                                     # yaw 0: TRELLIS cube = object cube
    in_free = lookup(g["free"], p).reshape((64,) * 3)
    in_out = lookup(g["outside"], p).reshape((64,) * 3)
    in_other = lookup(g["other"], p).reshape((64,) * 3)
    assert f_def[in_free].all() and f_def[in_out].all() and f_def[in_other].all()
    assert not f_ne[in_free].any() and not f_ne[in_out].any()  # proven empty: left to TRELLIS
    assert f_ne[in_other].all()                                # other objects stay forbidden
    assert not (f_ne & k_ne).any() and not (f_def & k_def).any()
    assert np.array_equal(f_ne, f_def & in_other)


def test_grids_64_no_empty_follows_the_yaw(tc):
    g = synthetic_grids()
    for yaw in (0, 90, 180, 270):
        _, f = tc.grids_64(g, yaw, device="cpu", no_empty=True)
        q = (np.argwhere(f.numpy()) + 0.5) / 64 - 0.5
        p = q @ tc.rot_z(yaw)                                  # p = Rz(yaw)^T q
        assert len(q) > 0 and lookup(g["other"], p).all()


def test_violation_counts_only_the_forbid_set_and_missed_known(tc):
    g = synthetic_grids()
    known = g["known"]
    occ = known.copy()
    occ[20:25] = False                                         # miss 5 of 20 known x-slices
    occ |= g["free"]                                           # predicted voxels in proven-empty space
    occ[60:70, 105:115, 50:60] = True                          # and some inside another object
    n_known = int(known.sum())
    missed = int((known & ~occ).sum())
    in_other = int((occ & g["other"]).sum())
    in_free = int((occ & g["free"]).sum())
    assert missed > 0 and in_other > 0 and in_free > 0
    v_def = tc.violation(occ, known, tc.forbid_grid(g), n_known)
    v_ne = tc.violation(occ, known, tc.forbid_grid(g, no_empty=True), n_known)
    assert np.isclose(v_def, (missed + in_other + in_free) / n_known)
    assert np.isclose(v_ne, (missed + in_other) / n_known)


def test_violation_matches_the_torch_expression(tc):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    occ, known, forbid = (torch.from_numpy(rng.random((16,) * 3) < q) for q in (0.3, 0.2, 0.4))
    n_known = max(int(known.sum()), 1)
    expect = float(((occ & forbid).sum() + (known & ~occ).sum()) / n_known)  # the pre-refactor inline score
    assert tc.violation(occ, known, forbid, n_known) == expect


def test_no_empty_with_free_is_rejected(tc, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["trellis_complete.py", "--prep", "x", "--out", "y", "--free", "--no_empty"])
    with pytest.raises(SystemExit) as e:
        tc.main()
    assert e.value.code == 2


def test_yaw_score_strict_with_free_is_rejected(tc, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["trellis_complete.py", "--prep", "x", "--out", "y", "--free", "--yaw_score",
                                      "strict"])
    with pytest.raises(SystemExit) as e:
        tc.main()
    assert e.value.code == 2


def test_spill_grids_64_are_the_forbid_parts(tc):
    g = synthetic_grids()
    for yaw in (0, 90):
        known, f_def = tc.grids_64(g, yaw, device="cpu")
        sp = tc.spill_grids_64(g, yaw, known, device="cpu")
        assert set(sp) == {"spill_free", "spill_outside", "spill_other"}
        assert all(v.any() for v in sp.values())
        union = sp["spill_free"] | sp["spill_outside"] | sp["spill_other"]
        assert np.array_equal(union.numpy(), f_def.numpy())   # the default forbid set, split by region


class _TorchOnCPU:
    """torch with device="cuda" requests served on the CPU (pinned_ss asks for a cuda generator / randn / full)."""

    def __init__(self, torch):
        self._t = torch

    def __getattr__(self, n):
        return getattr(self._t, n)

    def Generator(self, device=None):
        return self._t.Generator()

    def randn(self, *a, device=None, generator=None, **kw):
        return self._t.randn(*a, generator=generator, **kw)

    def full(self, *a, device=None, **kw):
        return self._t.full(*a, **kw)


def test_pinned_ss_score_forbid_and_parts_leave_the_occupancy_unchanged(tc, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(tc, "torch", _TorchOnCPU(torch))

    class Flow:
        resolution, in_channels = 16, 1

        def __call__(self, x, tt, cond):
            return 0.3 * x + 0.05 * torch.sin(tt[:, None, None, None, None] / 100) + cond.mean() * 0.01

    def dec(x0):
        return x0.repeat_interleave(4, 2).repeat_interleave(4, 3).repeat_interleave(4, 4)

    def enc(v, sample_posterior=False):
        return torch.nn.functional.avg_pool3d(v, 4) * 2 - 1

    m = {"ss_flow": Flow(), "ss_dec": dec, "ss_enc": enc}
    g = synthetic_grids()
    known, f_ne = tc.grids_64(g, 0, device="cpu", no_empty=True)
    _, f_def = tc.grids_64(g, 0, device="cpu")
    cond, neg = torch.randn(3, 5, 4), torch.zeros(1, 5, 4)
    params = {"steps": 6, "rescale_t": 3.0, "cfg_strength": 2.0, "cfg_interval": [0.5, 1.0]}
    occ0, s0 = tc.pinned_ss(m, cond, neg, params, known, f_ne, 0)
    plog = {"grids": tc.spill_grids_64(g, 0, known, device="cpu")}
    occ1, s1 = tc.pinned_ss(m, cond, neg, params, known, f_ne, 0, f_def, plog)
    assert torch.equal(occ0, occ1)                              # the score never steers the sampling
    pm = plog["mean"]
    assert set(pm) == {"spill_free", "spill_outside", "spill_other", "known_missed"}
    assert np.isclose(s0, pm["spill_other"] + pm["known_missed"])             # noempty score: other + missed
    assert np.isclose(s1, pm["spill_other"] + pm["spill_free"] + pm["spill_outside"] + pm["known_missed"])


# ---------------------------------------------------------------- merge: --select notknown


def gen_at(points, opacity):
    p = np.concatenate(points, 0)
    return {"opacity": np.asarray(opacity, dtype=np.float32)}, p


def test_select_notknown_keeps_free_and_outside_vetoes_known_and_other(cg):
    g = synthetic_grids()
    pts = [centre(30, 60, 60),    # 0 known (i = 20..39)
           centre(41, 60, 60),    # 1 unknown, just past the seam (dilate(known, 1) ends at i = 40)
           centre(60, 60, 60),    # 2 unknown, far from known
           centre(100, 60, 60),   # 3 free (proven empty)
           centre(60, 15, 60),    # 4 outside (outside the silhouette)
           centre(60, 110, 60),   # 5 other object
           centre(100, 60, 60),   # 6 free, low opacity
           np.array([[0.7, 0.0, 0.0]]),  # 7 beyond the object cube
           centre(40, 60, 60)]    # 8 unknown, inside the seam (dilate(known, 1) reaches i = 40)
    gen, p = gen_at(pts, [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.01, 0.9, 0.9])
    sel = cg.select_generated(gen, p, g, "notknown", seam_vox=1, min_opacity=0.05)
    assert sel.tolist() == [False, True, True, True, True, False, False, False, False]
    # today's default: free / outside also veto
    sel_u = cg.select_generated(gen, p, g, "unknown", seam_vox=1, min_opacity=0.05)
    assert sel_u.tolist() == [False, True, True, False, False, False, False, False, False]
    # notknown is a superset of unknown
    assert not (sel_u & ~sel).any()


def test_select_notknown_seam_width(cg):
    g = synthetic_grids()
    gen, p = gen_at([centre(41, 60, 60), centre(42, 60, 60), centre(43, 60, 60)], [1.0, 1.0, 1.0])
    assert cg.select_generated(gen, p, g, "notknown", seam_vox=0).tolist() == [True, True, True]
    assert cg.select_generated(gen, p, g, "notknown", seam_vox=2).tolist() == [False, True, True]
    assert cg.select_generated(gen, p, g, "notknown", seam_vox=3).tolist() == [False, False, True]


def test_select_notknown_matches_its_grid_rule_on_random_points(cg):
    g = synthetic_grids()
    rng = np.random.default_rng(1)
    p = rng.uniform(-0.5, 0.5, size=(5000, 3))
    gen = {"opacity": rng.uniform(0, 1, size=5000).astype(np.float32)}
    from completion.frame import dilate
    expect = (gen["opacity"] >= 0.05) & lookup(~dilate(g["known"], 1) & ~g["other"], p)
    assert np.array_equal(cg.select_generated(gen, p, g, "notknown"), expect)
    # given / unknown unchanged
    assert np.array_equal(cg.select_generated(gen, p, g, "given"), gen["opacity"] >= 0.05)
    assert np.array_equal(cg.select_generated(gen, p, g),
                          (gen["opacity"] >= 0.05) & lookup(g["unknown"] & ~dilate(g["known"], 1), p))


def test_select_rejects_an_unknown_mode(cg):
    g = synthetic_grids()
    gen, p = gen_at([centre(60, 60, 60)], [1.0])
    with pytest.raises(ValueError):
        cg.select_generated(gen, p, g, "everything")
