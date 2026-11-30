"""CPU tests of the VSE coverage tool, rung 0 (gaussian_wrapping/vse_coverage.py): the source depth of E (D0, MoGe
depth only on its region: Cg for the key, S & D_mask for an arc target), the stored-arc listing, the glitter map (same
rule as vse_streak_eval), the covered / uncovered glitter split (seen-only = fixable without a generator), its
aggregation and the decision text / line, C_E on a synthetic warp scene (as tests/test_vse_s3.py: textured ground
+ occluder, the key and a second edited view; no alpha gate, D0 = 0 never covered, nothing hidden from E is covered,
the warped colour is the edited colour, --max_sources keeps the key + the nearest), the orbit cameras, E built from a
stored-target dir, and a fake-renderer dry run of run_coverage (camera sets incl. orbit, glitter planted on
covered / unseen pixels, covered PSNR, the grids, the decision line; an empty near set), the gate (keep clean = PSNR vs
the original render on uncovered pixels; the edit-camera hull rule: 2D convex hull in the plane orthogonal to up,
nearest-edit angle: (azimuth, elevation) convex hull of E's directions about the pivot + tolerance, radius ignored;
keep margin / bad shares / worst camera; the arc set arc_in / arc_out; the gate block / line with camera counts;
repeatable --ref_model), plus the slurm script.

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/test_coverage.py
"""
import json
import math
import os
import subprocess
import sys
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

import vse_coverage as vc  # noqa: E402
import vse_streak_eval as se  # noqa: E402
from beags import vse_geom as vg  # noqa: E402
from beags import vse_masks as vm  # noqa: E402

TINT = torch.tensor([0.0, 0.0, 0.25]).view(3, 1, 1)       # the "edit": a blue tint over the whole scene
W_, H_, F_ = 96, 72, 80.0


# ---------------------------------------------------------------- synthetic scene (as tests/test_vse_s3.py)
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


def cam_at(deg, name, r=2.2, h=2.6, shift=0.0, W=W_, H=H_, f=F_):
    """Fake GW camera (the fields vse_geom.View.from_camera reads) on a circle about the origin, looking at it."""
    a = math.radians(deg)
    w2c = _look_at([r * math.sin(a) + shift, -r * math.cos(a), h], [shift, 0, 0])
    fov_x, fov_y = 2 * math.atan(W / (2 * f)), 2 * math.atan(H / (2 * f))
    return SimpleNamespace(R=w2c[:3, :3].T.copy(), T=w2c[:3, 3].copy(), FoVx=fov_x, FoVy=fov_y, image_width=W,
                           image_height=H, image_name=name)


def raycast(cam, h=0.6, half=0.3):
    """Textured ground z = 0 + an occluder square at z = h -> rgb, z-depth, world points."""
    view = vg.View.from_camera(cam)
    d, o = vm._rays(view, "cpu")
    s_g = (0 - o[2]) / d[..., 2]
    s_o = (h - o[2]) / d[..., 2]
    Xo = o + d * s_o[..., None]
    occ = (s_o > 0) & (Xo[..., 0].abs() <= half) & (Xo[..., 1].abs() <= half)
    D = torch.where(occ, s_o, s_g)
    X = o + d * D[..., None]
    x, y = X[..., 0], X[..., 1]
    ground = torch.stack([0.5 + 0.35 * torch.sin(4 * x) * torch.cos(3 * y), 0.5 + 0.3 * torch.cos(5 * x + 1),
                          0.4 + 0.2 * torch.sin(3 * y - 0.5)])
    box = torch.stack([0.85 + 0.1 * torch.sin(9 * x), 0.2 + 0.1 * torch.cos(8 * y), 0.2 + 0 * x])
    return torch.where(occ[None], box, ground), D, X


def edited(rgb):
    return (rgb + TINT).clamp(0, 1)


def source_of(cam, arc, D=None):
    rgb, D0, _ = raycast(cam)
    v = vg.View.from_camera(cam)
    return {"rgb": edited(rgb), "D": D0 if D is None else D, "view": v, "valid": torch.ones_like(D0, dtype=torch.bool),
            "name": cam.image_name, "arc": arc, "centre": v.centre.numpy()}


def cov_args(**kw):
    a = dict(near_deg=25.0, far_deg=45.0, n_grid=5, glitter_ratio=2.0, glitter_floor=0.02, disc_rel=0.05,
             warp_tol=0.02, warp_edge_rel=0.03, warp_stretch_px=2.0, z_tol_rel=0.05, max_sources=0,
             key_s_depth="dkey_cg", arc_s_depth="d0", orbit_stride=0, decision_bar=0.5, grid_width=40, run="fake/run",
             arcs="", hull_deg=30.0, hull_tol_deg=3.0, keep_margin=-1, ref_model=[])
    a.update(kw)
    return SimpleNamespace(**a)


# ---------------------------------------------------------------- pure parts
def test_source_depth_only_inside_s():
    D0 = torch.full((6, 8), 3.0)
    D0[0, 0] = 0.0
    Dk = torch.full((6, 8), 2.5)
    Dk[2, 3] = 0.0                                            # MoGe has no depth there: D0 stays
    S = torch.zeros(6, 8, dtype=torch.bool)
    S[1:4, 2:6] = True
    D, info = vc.source_depth(D0, Dk, S)
    assert torch.equal(D[~S], D0[~S])                         # outside S: D0, never the MoGe / fitted depth
    assert float(D[1, 2]) == 2.5 and float(D[2, 3]) == 3.0
    assert info == {"region_px": 12, "replaced_px": 11}
    D2, info2 = vc.source_depth(D0, None, S)
    assert torch.equal(D2, D0) and info2["replaced_px"] == 0
    assert torch.equal(vc.source_depth(D0, Dk, None)[0], D0)
    with pytest.raises(ValueError):
        vc.source_depth(D0, torch.ones(3, 3), S)
    with pytest.raises(ValueError):
        vc.source_depth(D0, Dk, torch.ones(3, 3, dtype=torch.bool))
    kd = {"D_key": Dk, "Cg": S}
    assert vc.key_region(kd, ~S, "dkey_cg")[1] is S and vc.key_region(kd, ~S, "dkey_s")[1] is not S
    assert vc.key_region(kd, S, "d0")[:2] == (None, None) and vc.key_region(None, S, "dkey_cg")[:2] == (None, None)


def test_stored_arcs(tmp_path):
    for a in ("U", "C1", "H+", "X2", "H-"):
        (tmp_path / a).mkdir()
        (tmp_path / a / "index.json").write_text("{}")
    (tmp_path / "empty").mkdir()                              # no index.json: not an arc with stored targets
    assert vc.stored_arcs(str(tmp_path)) == ["H+", "H-", "U", "C1", "X2"]
    assert vc.stored_arcs(str(tmp_path), "C1, H+") == ["H+", "C1"]
    with pytest.raises(ValueError):
        vc.stored_arcs(str(tmp_path), "H+,empty")
    assert vc.stored_arcs(str(tmp_path / "none")) == []


def test_glitter_mask_is_streak_eval_rule():
    g = torch.Generator().manual_seed(3)
    ref = torch.rand(3, 40, 50, generator=g) * 0.2 + 0.4
    img = ref + 0.3 * (torch.rand(3, 40, 50, generator=g) > 0.97).float()
    m = torch.rand(40, 50, generator=g) > 0.2
    L, Lr = se.abs_laplacian(img), se.abs_laplacian(ref)
    gl = vc.glitter_mask(L, Lr, m, 2.0, 0.02)
    assert int(gl.sum()) == se.hf_sums(L, Lr, m, 2.0, 0.02)["glitter"] > 0
    assert not bool((gl & ~m).any())


def test_glitter_split_aggregate_decision():
    gl = torch.zeros(4, 5, dtype=torch.bool)
    gl[0, :4] = True                                          # 4 glitter pixels
    C = torch.zeros(4, 5, dtype=torch.bool)
    C[0, :1] = True                                           # 1 of them covered
    seen = C.clone()
    seen[0, 1] = True                                         # 1 seen-only (uncovered)
    scored = torch.ones(4, 5, dtype=torch.bool)
    scored[3] = False
    C[1, :] = True                                            # covered, no glitter
    s = vc.glitter_split(gl, C, seen, scored)
    assert s == {"glitter": 4, "glitter_cov": 1, "glitter_seen_only": 1, "glitter_unc": 3, "scored": 15,
                 "scored_cov": 6, "scored_unc": 9}
    rgb, rgb_w = torch.zeros(3, 4, 5), torch.full((3, 4, 5), 0.1)
    e = vc.covered_err_sums(rgb, rgb_w, C, scored)
    assert e["n_cov"] == 3 * 6 and e["se_cov"] == pytest.approx(0.01 * 18)
    per = {"a": {**s, **e}, "b": {**s, **e}}
    agg = vc.aggregate_model(per, ["a", "b"])
    assert agg["glitter_px"] == 8 and agg["glitter_covered_share"] == pytest.approx(0.25)
    assert agg["glitter_seen_only_share"] == pytest.approx(0.25)
    assert agg["glitter_seen_share"] == pytest.approx(0.5)                    # covered + seen-only
    assert agg["glitter_rate_covered"] == pytest.approx(1 / 6) and agg["glitter_rate_uncovered"] == pytest.approx(3 / 9)
    assert agg["psnr_covered"] == pytest.approx(20.0)
    assert vc.aggregate_model(per, []) == {"cameras": 0}
    D0 = torch.ones(4, 5)
    D0[2, 0] = 0
    cc = vc.coverage_counts(C, seen, D0, scored == 0)
    assert cc == {"d0_px": 19, "covered_px": 6, "seen_only_px": 1, "d0_px_out_s": 14, "covered_px_out_s": 6}
    pc = {"a": {**cc, "chosen_by_arc": {"K0": 4, "H+": 2}}, "b": {**cc, "chosen_by_arc": {"K0": 6}}}
    ac = vc.aggregate_coverage(pc, ["a", "b"])
    assert ac["covered_share"] == pytest.approx(12 / 38) and ac["colour_source_share"] == {"K0": 10 / 12, "H+": 2 / 12}
    assert "COVERED" in vc.decision_text(0.5) and "UNCOVERED" in vc.decision_text(0.49)
    assert "undecided" in vc.decision_text(None)
    assert "--seen_colour edited" in vc.decision_text(0.6, seen=True)
    assert "UNCOVERED" in vc.decision_text(0.4, seen=True)
    src = torch.tensor([[0, 1, 2, -1]])
    assert vc.chosen_by_arc(src, [{"name": "k", "arc": "K0"}, {"name": "a", "arc": "H+"}, {"name": "b", "arc": "H+"}]) \
        == {"K0": 1, "H+": 2}


def test_tiles():
    C = torch.tensor([[True, False, False]])
    D0 = torch.tensor([[1.0, 1.0, 0.0]])
    t = vc.coverage_tile(C, D0)
    assert t[:, 0, 0].tolist() == [1.0, 1.0, 1.0] and t[:, 0, 1].tolist() == [0.0, 0.0, 0.0]
    assert t[:, 0, 2].tolist() == [0.5, 0.5, 0.5]
    gl = torch.tensor([[True, True, False]])
    gt = vc.glitter_tile(torch.full((3, 1, 3), 0.5), gl, C)
    assert gt[:, 0, 0].tolist() == pytest.approx(list(vc.GREEN)) and gt[:, 0, 1].tolist() == pytest.approx(list(vc.RED))
    assert gt[0, 0, 2] == pytest.approx(gt[1, 0, 2])          # no glitter: grey
    gs = vc.glitter_tile(torch.full((3, 1, 3), 0.5), gl, C, torch.tensor([[True, True, True]]))
    assert gs[:, 0, 0].tolist() == pytest.approx(list(vc.GREEN))
    assert gs[:, 0, 1].tolist() == pytest.approx(list(vc.YELLOW))           # seen-only glitter


def test_default_models(tmp_path):
    (tmp_path / "fan_fit").mkdir()
    (tmp_path / "fan_fit" / "state.pt").write_bytes(b"x")
    assert vc.default_models(str(tmp_path)) == [f"fan={tmp_path / 'fan_fit' / 'state.pt'}"]


# ---------------------------------------------------------------- C_E on the synthetic warp scene
def test_coverage_at_geometry_no_alpha_gate():
    """E = the key (0 deg) + an edited view at 28 deg; target at 14 deg with a side shift. C_E is warp_multi onto D0
    with A = 1 (no alpha gate: a camera whose rendered alpha would be 0.3 everywhere is still covered); a pixel with
    D0 = 0 is never covered; a pixel whose point is hidden from both sources is never covered; the warped colour is
    the EDITED colour; a far camera (150 deg) is covered less."""
    key, other = cam_at(0.0, "key/K0"), cam_at(28.0, "arc_H+/05")
    E = [source_of(key, "K0"), source_of(other, "H+")]
    tgt = cam_at(14.0, "train/t", shift=0.15)
    It, Dt, Xt = raycast(tgt)
    Dt = Dt.clone()
    Dt[30:36, 40:50] = 0.0                                    # no original surface there (A0 < 0.5 in the teacher)
    a = cov_args()
    view = vg.View.from_camera(tgt)
    rgb, C, seen, src, info = vc.coverage_at(E, Dt, view, "key/K0", a)
    ref = vm.warp_multi(E, Dt, torch.ones_like(Dt), view, order=[0, 1], z_tol_rel=0.05, tol_rel=0.02, edge_rel=0.03,
                        stretch_px=2.0)
    assert torch.equal(C, ref[1]) and torch.equal(src, ref[2])
    gated = vm.warp_multi(E, Dt, torch.full_like(Dt, 0.3), view, order=[0, 1])[1]
    assert not bool(gated.any()) and float(C.float().mean()) > 0.5          # an alpha gate would drop everything
    assert not bool(C[30:36, 40:50].any())
    hidden = torch.ones_like(C)
    for s in E:
        v = s["view"]
        u, vv, z = vm._project_cont(v, Xt.reshape(-1, 3))
        u, vv, z = u.view(Dt.shape), vv.view(Dt.shape), z.view(Dt.shape)
        inside = (u >= 0) & (u < v.W) & (vv >= 0) & (vv < v.H)
        ds = s["D"][torch.floor(vv).long().clamp(0, v.H - 1), torch.floor(u).long().clamp(0, v.W - 1)]
        hidden &= ~inside | (ds < z * (1 - 0.05))
    assert int(hidden.sum()) > 20 and not bool((C & vm.erode(hidden, 1)).any())
    assert float((rgb - edited(It)).abs()[:, C].mean()) < 0.02
    assert bool((seen | ~C).all()) and set(vc.chosen_by_arc(src, E)) == {"K0", "H+"}
    far = cam_at(150.0, "train/far")
    _, Df, _ = raycast(far)
    _, Cf, _, _, _ = vc.coverage_at(E, Df, vg.View.from_camera(far), "key/K0", a)
    assert float(Cf.float().mean()) < float(C.float().mean())
    _, Ck, _, srck, _ = vc.coverage_at(E[:1], Dt, view, "key/K0", a)
    assert bool((C | ~Ck).all()) and int(C.sum()) > int(Ck.sum())       # the second image adds coverage


def test_coverage_at_seen_colour_and_coverage_args():
    """coverage_at(seen_colour=True) (vse_s3 --warp_seen): C_E, the warped colour, seen and src are unchanged, info
    adds the backward-sampled edited colour of the seen pixels (0 elsewhere); coverage_args = the CLI defaults
    (COVERAGE_DEFAULTS, the values of this tool's / vse_streak_eval's flags), overridden by another step's args
    where it has the flag, then by keywords."""
    key, other = cam_at(0.0, "key/K0"), cam_at(28.0, "arc_H+/05")
    E = [source_of(key, "K0"), source_of(other, "H+")]
    tgt = cam_at(10.0, "train/mag", r=1.0, h=1.2, shift=0.1)            # magnifies E: seen pixels the warp rejects
    It, Dt, _ = raycast(tgt)
    view = vg.View.from_camera(tgt)
    a = cov_args()
    plain = vc.coverage_at(E, Dt, view, "key/K0", a)
    rgb, C, seen, src, info = vc.coverage_at(E, Dt, view, "key/K0", a, seen_colour=True)
    for x, y in zip((rgb, C, seen, src), plain[:4]):
        assert torch.equal(x, y)
    assert "seen_rgb" not in plain[4] and "seen_rgb" in info
    so = seen & ~C
    assert int(so.sum()) > 100 and float(info["seen_rgb"][:, ~seen].abs().max()) == 0.0
    assert float((info["seen_rgb"] - edited(It)).abs()[:, so].mean()) < 0.03
    d = vc.coverage_args()
    assert vars(d) == vc.COVERAGE_DEFAULTS
    o = vc.coverage_args(SimpleNamespace(warp_tol=0.03, near_deg=10.0, unrelated=1), arcs="H+,H-")
    assert (o.warp_tol, o.near_deg, o.arcs, o.z_tol_rel) == (0.03, 10.0, "H+,H-", 0.05) and not hasattr(o, "unrelated")


def test_coverage_at_max_sources():
    """--max_sources 1 with three images: the key + the image nearest the camera only; the third never supplies a
    pixel, the result equals warp_multi with order [key, nearest]; 0 = all of E."""
    key = cam_at(0.0, "key/K0")
    E = [source_of(cam_at(-30.0, "arc_H-/05"), "H-"), source_of(key, "K0"), source_of(cam_at(30.0, "arc_H+/05"), "H+")]
    tgt = cam_at(45.0, "train/t")
    _, Dt, _ = raycast(tgt)
    view = vg.View.from_camera(tgt)
    _, C1, _, src1, _ = vc.coverage_at(E, Dt, view, "key/K0", cov_args(max_sources=1))
    ref = vm.warp_multi(E, Dt, torch.ones_like(Dt), view, order=[1, 2], z_tol_rel=0.05, tol_rel=0.02, edge_rel=0.03,
                        stretch_px=2.0, a_min=0.0)
    assert torch.equal(C1, ref[1]) and torch.equal(src1, ref[2])
    assert not bool((src1 == 0).any()) and set(vc.chosen_by_arc(src1, E)) == {"K0", "H+"}
    _, Ca, _, srca, _ = vc.coverage_at(E, Dt, view, "key/K0", cov_args(max_sources=0))
    assert bool((Ca | ~C1).all()) and bool((srca == 0).any())                # all of E: H- supplies some pixels


def test_orbit_cameras(tmp_path, monkeypatch):
    """Every stride-th frame of path.json as 'orbit/<k>': frame k's OpenCV w2c (centre = -R^T t), the path's size and
    FoV. vg.make_camera builds a CUDA Camera, so it is replaced by a namespace with the same fields."""
    frames = [cam_at(d, "x") for d in (0.0, 20.0, 40.0, 60.0, 80.0)]
    w2cs = []
    for c in frames:
        w = np.eye(4)
        w[:3, :3], w[:3, 3] = c.R.T, c.T
        w2cs.append(w)
    P = {"width": 64, "height": 40, "fovx": 0.9, "fovy": 0.6, "frames": [{"w2c": w.tolist()} for w in w2cs]}
    (tmp_path / "path.json").write_text(json.dumps(P))

    def fake_make_camera(w2c, fovx, fovy, W, H, name, uid=0, image=None):
        w2c = np.asarray(w2c, dtype=np.float64)
        return SimpleNamespace(R=w2c[:3, :3].T.copy(), T=w2c[:3, 3].copy(), FoVx=fovx, FoVy=fovy, image_width=int(W),
                               image_height=int(H), image_name=name, uid=uid)
    monkeypatch.setattr(vc.vg, "make_camera", fake_make_camera)
    cams = vc.orbit_cameras(None, str(tmp_path / "path.json"), 2)
    assert [c.image_name for c in cams] == ["orbit/000", "orbit/002", "orbit/004"]
    assert [c.uid for c in cams] == [30000, 30002, 30004]
    for c, k in zip(cams, (0, 2, 4)):
        v = vg.View.from_camera(c)
        R, t = w2cs[k][:3, :3], w2cs[k][:3, 3]
        assert np.allclose(v.centre.numpy(), -R.T @ t, atol=1e-5)
        assert np.allclose(v.centre.numpy(), vg.View.from_camera(frames[k]).centre.numpy(), atol=1e-5)
        assert (c.image_width, c.image_height, c.FoVx, c.FoVy) == (64, 40, 0.9, 0.6)


# ---------------------------------------------------------------- E from a stored-target dir
def test_build_E(tmp_path):
    import vse_s2 as s2
    key = cam_at(0.0, "key/K0")
    arc = [cam_at(10.0, "arc_H+/01"), cam_at(20.0, "arc_H+/05")]
    T = vg.TeacherCache()
    S = torch.zeros(H_, W_, dtype=torch.bool)
    S[20:40, 30:60] = True
    for c in [key] + arc:
        _, D0, _ = raycast(c)
        T.entries[c.image_name] = {"D0": D0, "A0": torch.ones(H_, W_).half(), "N0": torch.zeros(3, H_, W_).half(),
                                   "s_mask": S, "kind": "arc", "meta": {}}
        T.cams[c.image_name] = c
    root = tmp_path / "targets" / "H+"
    idx = []
    dmask = torch.zeros(H_, W_, dtype=torch.bool)
    dmask[25:35, 35:50] = True                                # D_hat is the trained depth there only (subset of S)
    dmask[0:5, 0:5] = True                                    # outside S: never replaced
    for k, c in zip((1, 5), arc):
        rgb, _, _ = raycast(c)
        s2.save_mask(str(root / "dmask" / f"{k:05d}.png"), dmask)
        s2.save_png(str(root / "rgb" / f"{k:05d}.png"), edited(rgb))
        w = np.full((H_, W_), 0.25, dtype=np.float16)
        w[:10] = 0                                            # weight 0: anchor colour, not edited content
        os.makedirs(root / "w", exist_ok=True)
        np.save(root / "w" / f"{k:05d}.npy", w)
        os.makedirs(root / "dhat", exist_ok=True)
        np.save(root / "dhat" / f"{k:05d}.npy", np.full((H_, W_), 1.0, dtype=np.float32))
        idx.append({"frame": k, "name": c.image_name})
    (root / "index.json").write_text(json.dumps({"arc": "H+", "targets": idx}))
    ctx = SimpleNamespace(key=key, teacher=T)
    I_key = edited(raycast(key)[0])
    valid_key = torch.ones(H_, W_, dtype=torch.bool)
    valid_key[:, :4] = False
    D0k = T.entries["key/K0"]["D0"]
    D_key = D0k * (1 + 0.04 * torch.sin(torch.arange(W_).float())[None])   # dense: MoGe noise everywhere off Cg
    D_key[22, 35] = 0.0                                                     # no MoGe depth: D0 stays
    Cg = torch.zeros(H_, W_, dtype=torch.bool)
    Cg[22:30, 32:44] = True                                                 # Cg inside S, much smaller than S
    kd = {"D_key": D_key, "Cg": Cg}
    src, info = vc.build_E(ctx, s2, str(tmp_path / "targets"), cov_args(), I_key, valid_key, kd, "cpu")
    assert [s["name"] for s in src] == ["key/K0", "arc_H+/01", "arc_H+/05"] and info["sources"] == 3
    rep = Cg & (D_key > 0)
    assert torch.equal(src[0]["D"][rep], D_key[rep]) and torch.equal(src[0]["D"][~rep], D0k[~rep])   # S & ~Cg: D0
    assert info["key"]["replaced_px"] == int(Cg.sum()) - 1 and info["key"]["region_px"] == int(Cg.sum())
    assert info["key"]["key_s_depth"] == "dkey_cg" and "Cg" in info["key"]["depth"] and info["arc_s_depth"] == "d0"
    assert not bool(src[0]["valid"][:, :4].any())
    src_s, info_s = vc.build_E(ctx, s2, str(tmp_path / "targets"), cov_args(key_s_depth="dkey_s"), I_key, valid_key,
                               kd, "cpu")
    rs = S & (D_key > 0)
    assert torch.equal(src_s[0]["D"][rs], D_key[rs]) and torch.equal(src_s[0]["D"][~S], D0k[~S])
    assert info_s["key"]["replaced_px"] == int(S.sum()) - 1
    assert not bool(src[1]["valid"][:10].any()) and bool(src[1]["valid"][10:].all())
    assert torch.equal(src[1]["D"], T.entries["arc_H+/01"]["D0"])        # --arc_s_depth d0: D0 even inside S
    assert info["arcs"]["H+"]["frames"] == [1, 5] and info["arcs"]["H+"]["replaced_px"] == 0
    assert float((src[1]["rgb"] - edited(raycast(arc[0])[0])).abs().max()) < 1 / 255 + 1e-6
    src_d0, info_d0 = vc.build_E(ctx, s2, str(tmp_path / "targets"), cov_args(key_s_depth="d0", arc_s_depth="dhat"),
                                 I_key, valid_key, kd, "cpu")
    own = S & dmask                                           # vse_s3.d0_target's own-depth pixels
    assert torch.equal(src_d0[0]["D"], D0k) and info_d0["arcs"]["H+"]["replaced_px"] == 2 * int(own.sum())
    D0a = T.entries["arc_H+/05"]["D0"]
    assert bool((src_d0[2]["D"][own] == 1.0).all()) and torch.equal(src_d0[2]["D"][~own], D0a[~own])
    assert int(own.sum()) < int(S.sum())
    ctx.teacher.cams.pop("arc_H+/05")
    with pytest.raises(SystemExit):
        vc.build_E(ctx, s2, str(tmp_path / "targets"), cov_args(), I_key, valid_key, None, "cpu")


# ---------------------------------------------------------------- run_coverage end to end (fake renderer)
class FakeModel:
    def __init__(self, kind, spikes=None):
        self.kind, self.spikes, self.extras = kind, spikes or {}, {}


def _dry_scene(with_clean=False):
    """The fake-renderer scene of the run_coverage dry runs: E = K0 (0 deg) + H+ (28) + H- (-28) on the r = 2.2
    circle; held-out cameras at 0..180 deg; two orbit cameras; models exact (edited everywhere), fan_cov / fan_unc
    (edited + white spikes on covered / unseen pixels) and, with_clean, 'clean' (edited on covered or seen pixels, the
    ORIGINAL colour elsewhere: a perfect keep-clean model). Teacher entries also for five non-target arc frames.
    -> (ctx, s2, models, E, held, orbit, Cs, seens, arcs)."""
    key = cam_at(0.0, "key/K0")
    E = [source_of(key, "K0"), source_of(cam_at(28.0, "arc_H+/05"), "H+"), source_of(cam_at(-28.0, "arc_H-/05"), "H-")]
    # angle to K0 about the pivot (the origin) is < the azimuth: 0/15/30 near, 60 between, 90..180 far
    degs = {"train/a": 0, "train/b": 15, "train/c": 30, "train/d": 60, "train/e": 90, "train/f": 110,
            "train/g": 130, "train/h": 150, "train/i": 180}
    held = [cam_at(d, n) for n, d in degs.items()]
    orbit = [cam_at(5.0, "orbit/000"), cam_at(100.0, "orbit/010")]
    # non-target arc frames: 3 between E's cameras (inside), 2 past its ends (outside the direction hull)
    arcs = [cam_at(7.0, "arc_H+/02"), cam_at(14.0, "arc_H+/03"), cam_at(-14.0, "arc_H-/03"),
            cam_at(45.0, "arc_H+/80"), cam_at(-50.0, "arc_H-/80")]
    T = vg.TeacherCache()
    a = cov_args()
    spikes_cov, spikes_unc, Cs, seens = {}, {}, {}, {}
    grid6 = torch.zeros(H_, W_, dtype=torch.bool)
    grid6[3::6, 3::6] = True
    for c in held + orbit + arcs:
        _, D0, _ = raycast(c)
        if c.image_name == "train/e":
            D0 = D0.clone()
            D0[:8, :8] = 0.0
        T.entries[c.image_name] = {"D0": D0, "A0": torch.ones(H_, W_).half(), "N0": torch.zeros(3, H_, W_).half(),
                                   "kind": "train", "meta": {}}
        T.cams[c.image_name] = c
        _, C, seen, _, _ = vc.coverage_at(E, D0, vg.View.from_camera(c), "key/K0", a)
        Cs[c.image_name], seens[c.image_name] = C, seen
        spikes_cov[c.image_name] = grid6 & vm.erode(C, 2)
        spikes_unc[c.image_name] = grid6 & ~vm.dilate(C | seen, 2) & (D0 > 0)         # unseen by every image of E
    g0 = FakeModel("original")
    models_ = {"exact": FakeModel("edit"), "fan_cov": FakeModel("edit", spikes_cov),
               "fan_unc": FakeModel("edit", spikes_unc)}
    if with_clean:
        models_["clean"] = FakeModel("clean")

    def render_np(cam, g, pipe, colors=None):
        rgb, D, _ = raycast(cam)
        if g.kind == "edit":
            rgb = edited(rgb)
            sp = g.spikes.get(cam.image_name)
            if sp is not None:
                rgb = torch.where(sp[None], torch.ones_like(rgb), rgb)
        elif g.kind == "clean":
            m = Cs[cam.image_name] | seens[cam.image_name]
            rgb = torch.where(m[None], edited(rgb), rgb)
        return rgb, D, torch.ones_like(D)

    def load_state(ctx, path):
        return models_[path], None, {"extras": {}}

    s2 = SimpleNamespace(render_np=render_np, load_state=load_state)
    ctx = SimpleNamespace(key=key, held=held, teacher=T, pipe=None, g0=g0,
                          pivot_depth=float(math.hypot(2.2, 2.6)))
    models = [("original", None)] + se.parse_models([f"{n}={n}" for n in models_])
    return ctx, s2, models, E, held, orbit, Cs, seens, arcs


def test_run_coverage_dry_run(tmp_path):
    import vse_s1 as s1
    from PIL import Image
    ctx, s2, models, E, held, orbit, Cs, seens, _ = _dry_scene()
    a = cov_args()
    calls = []

    def save_grid(path, rows, titles, tile_w, header=""):
        calls.append((os.path.basename(path), rows, titles))
        s1.save_grid(path, rows, titles, tile_w, header)

    res = vc.run_coverage(ctx, s2, a, models, E, str(tmp_path), save_grid, orbit, {"sources": len(E)})
    back = json.loads(json.dumps(res))
    cams = back["cameras"]
    assert {k: cams["counts"][k] for k in ("near", "far", "orbit_near", "orbit_far")} == \
        {"near": 3, "far": 5, "orbit_near": 1, "orbit_far": 1}
    assert cams["counts"]["hull_in"] + cams["counts"]["hull_out"] == len(held)        # the hull split: every camera
    assert cams["between"] == ["train/d"] and len(cams["grid"]["far"]) == 5
    cv = back["coverage"]
    assert cv["near"]["covered_share"] > cv["far"]["covered_share"] > 0
    assert cv["near"]["colour_source_share"]["K0"] > 0.5
    assert back["coverage_per_camera"]["train/e"]["d0_px"] == H_ * W_ - 64           # D0 = 0: not a D0 pixel
    assert back["coverage_per_camera"]["train/e"]["covered_px"] == int(Cs["train/e"].sum())
    m = back["models"]
    for s in ("near", "far"):
        assert m["original"]["sets"][s]["glitter_px"] == 0 and m["exact"]["sets"][s]["glitter_px"] == 0
    assert m["exact"]["sets"]["far"]["psnr_covered"] > 30 > 20 > m["original"]["sets"]["far"]["psnr_covered"]
    fc, fu = m["fan_cov"]["sets"]["far"], m["fan_unc"]["sets"]["far"]
    assert fc["glitter_px"] > 50 and fc["glitter_covered_share"] == 1.0 and fc["glitter_uncovered_px"] == 0
    assert fu["glitter_px"] > 50 and fu["glitter_covered_share"] == 0.0 and fu["glitter_covered_px"] == 0
    assert fu["glitter_seen_share"] == 0.0 and fc["glitter_seen_share"] == 1.0
    assert m["fan_unc"]["sets"]["orbit_far"]["glitter_px"] > 0
    assert fc["psnr_covered"] < m["exact"]["sets"]["far"]["psnr_covered"]          # the glitter is on covered pixels
    dec = back["decision"]["models"]
    assert set(dec) == {"exact", "fan_cov", "fan_unc"}
    assert "UNCOVERED" not in dec["fan_cov"]["reading"] and "UNCOVERED" in dec["fan_unc"]["reading"]
    assert "UNCOVERED" in dec["fan_unc"]["reading_strict"] and dec["fan_cov"]["far_glitter_seen_share"] == 1.0
    assert "undecided" in dec["exact"]["reading"]
    line = vc.decision_line(res)
    assert "fan_cov covered 100.0% (+ seen-only 0.0% = fixable without a generator 100.0%)" in line
    assert "fan_unc covered 0.0%" in line and line.startswith("DECISION")
    # grids: far / near / orbit / hull_out, titled columns: original, 3 renders, C_E, warped colour, 3 glitter maps,
    # 3 'uncovered: |render - original|' maps
    assert [c[0] for c in calls] == ["grid_far.jpg", "grid_near.jpg", "grid_orbit.jpg", "grid_hull_out.jpg"]
    for fname, rows, titles in calls:
        assert len(titles) == 1 + 3 + 2 + 3 + 3 and all(len(t) == len(titles) for _, t in rows)
        assert titles[0] == "Original GW" and titles[4].startswith("C_E") and titles[6].startswith("glitter exact")
        assert titles[9].startswith("uncovered: |render - original| exact")
        assert Image.open(tmp_path / fname).size[0] == 40 * len(titles)
    assert len(calls[0][1]) == 5 and len(calls[1][1]) == 3 and len(calls[2][1]) == 2      # all 2 orbit cameras
    assert len(calls[3][1]) == 5 and all("hull out" in lab for lab, _ in calls[3][1])
    assert "(near)" in calls[1][1][0][0] and "hull in" in calls[1][1][0][0]               # train/a: K0's own pose
    # an empty camera set (near_deg below every held-out angle but train/a's 0: drop train/a; no orbit) runs through
    ctx.held = [c for c in held if c.image_name != "train/a"]
    calls.clear()
    (tmp_path / "empty").mkdir()                              # main makes --out
    res2 = vc.run_coverage(ctx, s2, cov_args(near_deg=1.0), models, E, str(tmp_path / "empty"), save_grid, (),
                           {"sources": len(E)})
    assert res2["cameras"]["counts"]["near"] == 0 and res2["coverage"]["near"] == {"cameras": 0}
    assert res2["models"]["fan_unc"]["sets"]["near"] == {"cameras": 0} and res2["coverage"]["far"]["cameras"] == 5
    assert vc.decision_line(res2).startswith("DECISION")
    assert [c[0] for c in calls] == ["grid_far.jpg", "grid_hull_out.jpg"]                  # no near grid


def test_decision_line_seen_only():
    """The reading is on covered + seen-only (fixable without a generator); the strict covered reading is kept."""
    res = {"decision": {"far_covered_share_of_D0": 0.4, "bar": 0.5, "models": {"fan": {
        "far_glitter_covered_share": 0.2, "far_glitter_seen_share": 0.7, "far_glitter_px": 100, "far_psnr_covered": 20,
        "reading": vc.decision_text(0.7, 0.5, seen=True), "reading_strict": vc.decision_text(0.2, 0.5)}}}}
    line = vc.decision_line(res)
    assert "fan covered 20.0% (+ seen-only 50.0% = fixable without a generator 70.0%) of 100 px" in line
    assert "mostly COVERED" in line and "C_E covers 40.0%" in line


# ---------------------------------------------------------------- the gate: keep clean + edit-camera hull
def test_convex_hull_2d_and_distance():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2], [1, 1], [1, 0], [0.5, 1.5]], float)    # + interior / edge points
    H = vc.convex_hull_2d(sq)
    assert len(H) == 4 and {tuple(p) for p in H} == {(0, 0), (2, 0), (2, 2), (0, 2)}
    area2 = sum(H[i, 0] * H[(i + 1) % 4, 1] - H[(i + 1) % 4, 0] * H[i, 1] for i in range(4))
    assert area2 > 0                                                         # counter-clockwise
    assert vc.hull_outside_dist([1, 1], H) == 0.0 and vc.hull_outside_dist([2, 1], H) == 0.0   # inside, on an edge
    assert vc.hull_outside_dist([3, 1], H) == pytest.approx(1.0)
    assert vc.hull_outside_dist([3, 3], H) == pytest.approx(math.sqrt(2))
    line = vc.convex_hull_2d([[0, 0], [1, 1], [2, 2], [0.5, 0.5]])                # collinear: the two ends
    assert len(line) == 2 and vc.hull_outside_dist([1, 1], line) == 0.0
    assert vc.hull_outside_dist([1, 0], line) == pytest.approx(math.sqrt(0.5))
    pt = vc.convex_hull_2d([[1, 1], [1, 1]])
    assert len(pt) == 1 and vc.hull_outside_dist([1, 2], pt) == pytest.approx(1.0)


def test_camera_up_and_plane_coords():
    cams = [cam_at(d, f"c{d}") for d in (0.0, 40.0, 130.0)]
    up = vc.camera_up([vg.View.from_camera(c).R.numpy() for c in cams])
    assert np.allclose(up, [0, 0, 1], atol=1e-6)                             # look_at with z up
    X = np.array([[1.0, 2.0, 5.0], [1.0, 2.0, -3.0], [0.0, 0.0, 0.0]])
    P = vc.plane_coords(X, np.zeros(3), up)
    assert np.allclose(P[0], P[1]) and np.allclose(P[2], 0)                  # height dropped
    assert np.linalg.norm(P[0]) == pytest.approx(math.sqrt(5))
    tilted = [vg.View.from_camera(cam_at(d, "t", h=4.0)).R.numpy() for d in (10.0, 30.0)]   # a partial arc
    assert np.allclose(vc.camera_up(tilted), [0, 0, 1], atol=1e-6)        # the mean of tilted ups would lean in
    one = vc.camera_up([np.eye(3)])                                          # one azimuth: the mean camera up
    assert np.allclose(one, [0, -1, 0])
    with pytest.raises(ValueError):
        vc.camera_up([np.eye(3), -np.eye(3)])


def _hull_args(E, held):
    ev, hv = [vg.View.from_camera(c) for c in E], [vg.View.from_camera(c) for c in held]
    st = lambda vs, f: np.stack([f(v).numpy() for v in vs])                             # noqa: E731
    up = vc.camera_up([v.R.numpy() for v in ev + hv])
    return (st(hv, lambda v: v.centre), st(hv, lambda v: v.forward), st(ev, lambda v: v.centre),
            st(ev, lambda v: v.forward), np.zeros(3), up)


def test_az_el():
    up = np.array([0.0, 0.0, 1.0])
    ref = np.array([0.0, -2.0, 0.0])                                         # K0 at azimuth 0
    A = vc.az_el(np.array([[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, -1.0, 1.0], [0.0, -5.0, 5.0], [0.0, 2.0, 0.0]]),
                 np.zeros(3), up, ref)
    assert A[0] == pytest.approx([0.0, 0.0]) and abs(A[1, 0]) == pytest.approx(90.0) and A[1, 1] == pytest.approx(0)
    assert A[2] == pytest.approx([0.0, 45.0]) and A[3] == pytest.approx([0.0, 45.0])      # radius does not matter
    assert abs(A[4, 0]) == pytest.approx(180.0)
    top = vc.az_el(np.array([[1.0, 0.0, 0.0]]), np.zeros(3), up, np.array([0.0, 0.0, 3.0]))   # ref straight above
    assert np.isfinite(top).all()


def test_hull_split_rule():
    """E = K0 (0 deg), H+ / H- (+-40 deg) on the r = 2.2, h = 2.6 circle about the pivot (the origin) and U (0 deg,
    higher): a triangle of directions (azimuth, elevation). Held-out cameras: (circle) on the circle at 20 deg: on the
    hull's lower edge, inside (a POSITION hull called it outside: the arc bulges past the chord); (back) at 10 deg,
    1.3 x farther in the same direction: inside (radius is not part of the rule, reported as radius_ratio); (mid) at 10
    deg between the circle and U's height: inside; (edge) 2 deg past H+: inside within the 3 deg tolerance, outside
    at 1 deg; (high) above U by ~8 deg: outside by the hull clause alone (< 30 deg from U); (angle) on the circle at
    0 deg but looking away: inside the hull, outside by angle; (both) at 120 deg. outside = hull OR angle."""
    E = [cam_at(0.0, "key/K0"), cam_at(40.0, "H+"), cam_at(-40.0, "H-"), cam_at(0.0, "U", h=3.6)]
    away = SimpleNamespace(**vars(cam_at(0.0, "angle")))
    w2c = _look_at([0, -2.2, 2.6], [3.0, -8.0, 1.5])                         # looks back: far from every camera of E
    away.R, away.T = w2c[:3, :3].T.copy(), w2c[:3, 3].copy()
    held = [cam_at(20.0, "circle"), cam_at(10.0, "back", r=2.2 * 1.3, h=2.6 * 1.3), cam_at(10.0, "mid", h=3.0),
            cam_at(42.0, "edge"), cam_at(0.0, "high", h=5.0), away, cam_at(120.0, "both")]
    args = _hull_args(E, held)
    h = vc.hull_split(*args, hull_deg=30.0, hull_tol_deg=3.0)
    assert h["hull_vertices"] in (3, 4)                                     # 4: K0 on the lower edge, float
    assert h["in_dir_hull"].tolist() == [True, True, True, True, False, True, False]
    assert (h["nearest_deg"] > 30).tolist() == [False, False, False, False, False, True, True]
    assert h["outside"].tolist() == [False, False, False, False, True, True, True]
    assert h["hull_dist_deg"][0] == pytest.approx(0.0, abs=1e-4) and h["hull_dist_deg"][2] == 0.0
    assert 1.5 < h["hull_dist_deg"][3] < 2.5 and h["hull_dist_deg"][4] > 5
    assert h["radius_ratio"][1] == pytest.approx(1.3, rel=0.03) and h["radius_ratio"][0] == pytest.approx(1.0, rel=0.03)
    assert h["az_deg"][1] == pytest.approx(h["az_deg"][0] / 2, abs=0.5)                # same direction as 10 deg
    assert h["nearest"][4] == 3 and h["nearest"][6] == 1                             # high: nearest U; 120: H+
    assert h["e_az_range"] == pytest.approx([-40.0, 40.0], abs=0.5)
    strict = vc.hull_split(*args, hull_deg=30.0, hull_tol_deg=1.0)
    assert strict["outside"].tolist() == [False, False, False, True, True, True, True]
    loose = vc.hull_split(*args, hull_deg=180.0, hull_tol_deg=3.0)                 # the hull clause alone
    assert loose["outside"].tolist() == [False, False, False, False, True, False, True]
    seg = vc.hull_split(*_hull_args(E[:3], held[:1] + held[3:4]), hull_deg=30.0)  # E on one circle: a segment
    assert seg["hull_vertices"] in (2, 3) and seg["outside"].tolist() == [False, False]   # 3: float collinearity
    empty = vc.hull_split(np.zeros((0, 3)), np.zeros((0, 3)), *args[2:], hull_deg=30.0)
    assert len(empty["outside"]) == 0 and empty["hull_vertices"] == h["hull_vertices"]
    with pytest.raises(ValueError):
        vc.hull_split(*args[:2], np.zeros((0, 3)), np.zeros((0, 3)), args[4], args[5])


def test_arc_eval_cameras():
    """--arc_stride: every stride-th NON-target frame k > 0 of each arc of E; 0 = none."""
    e_info = {"arcs": {"H+": {"frames": [1, 5, 9]}, "U": {"frames": [1, 4]}}}
    fake = lambda arc: [f"{arc}/{k}" for k in range(11)]                    # noqa: E731
    assert vc.arc_eval_cameras(e_info, 0, fake) == []
    assert vc.arc_eval_cameras(e_info, 2, fake) == ["H+/2", "H+/4", "H+/6", "H+/8", "H+/10", "U/2", "U/6", "U/8",
                                                    "U/10"]
    assert vc.arc_eval_cameras(e_info, 5, fake) == ["H+/10", "U/5", "U/10"]      # H+/5 is a target


def test_keep_pixels_and_psnr():
    """KEEP CLEAN pixels = scored & ~covered & ~seen-only; PSNR vs the original render there; the original itself is
    identical (120 dB, psnr_from's MSE floor); aggregate_model pools it per set (None without keep sums)."""
    H, W = 6, 8
    scored = torch.ones(H, W, dtype=torch.bool)
    scored[0] = False                                                        # S / D0 edge / no D0
    C = torch.zeros(H, W, dtype=torch.bool)
    C[1:3] = True
    seen = C.clone()
    seen[3, :4] = True                                                       # seen-only: not a keep pixel
    k = vc.keep_mask(C, seen, scored)
    assert int(k.sum()) == 2 * W + 4 and not bool((k & (C | seen | ~scored)).any())
    g = torch.Generator().manual_seed(0)
    r0 = torch.rand(3, H, W, generator=g)
    rgb = r0.clone()
    rgb[:, C] += 0.3                                                         # the edit: only on covered pixels
    rgb[:, 0] = 0.0                                                          # unscored rows do not count
    e = vc.keep_err_sums(rgb, r0, C, seen, scored)
    assert {k: e[k] for k in ("se_keep", "n_keep", "keep_px", "keep_bad_px", "keep_bad_px_lo")} == \
        {"se_keep": 0.0, "n_keep": 3 * (2 * W + 4), "keep_px": 2 * W + 4, "keep_bad_px": 0, "keep_bad_px_lo": 0}
    assert vc.psnr_from(e["se_keep"], e["n_keep"]) == pytest.approx(120.0)
    rgb2 = rgb.clone()
    rgb2[:, k] += 0.1                                                        # leaks onto the keep pixels
    e2 = vc.keep_err_sums(rgb2, r0, C, seen, scored)
    assert vc.psnr_from(e2["se_keep"], e2["n_keep"]) == pytest.approx(20.0, abs=1e-4)
    assert e2["keep_bad_px"] == 0 and e2["keep_bad_px_lo"] == e2["keep_px"]             # 0.1: > 0.05, < 0.2
    base = {"glitter": 0, "glitter_cov": 0, "glitter_seen_only": 0, "glitter_unc": 0, "scored": 1, "scored_cov": 0,
            "scored_unc": 1, "se_cov": 0.0, "n_cov": 0, "se_cov_scored": 0.0, "n_cov_scored": 0}
    agg = vc.aggregate_model({"a": {**base, **e}, "b": {**base, **e2}}, ["a", "b"])
    assert agg["keep_px"] == 2 * (2 * W + 4) and agg["psnr_keep_uncovered"] == pytest.approx(23.0103, abs=1e-3)
    assert agg["keep_bad_share"] == 0.0 and agg["keep_bad_share_lo"] == pytest.approx(0.5)
    assert agg["keep_psnr_worst"] == pytest.approx(20.0, abs=1e-4) and agg["keep_worst_camera"] == "b"
    old = vc.aggregate_model({"a": base}, ["a"])                             # no keep sums: the key exists, None
    assert old["psnr_keep_uncovered"] is None and old["keep_px"] == 0
    assert old["keep_psnr_worst"] is None and old["keep_bad_share"] is None
    t = vc.keep_diff_tile(rgb2, r0, k)
    assert t.shape == (3, H, W) and float(t[:, k].min()) == pytest.approx(min(1.0, 0.1 * vc.KEEP_GAIN))
    assert torch.allclose(t[0, ~k], t[0, ~k] * 0 + t[0, ~k]) and bool((t[2, ~k] > t[0, ~k]).all())   # blue tint


def test_keep_margin_and_bad_pixels():
    """keep_mask_margin drops the keep pixels within `margin` px of covered / seen-only / S pixels; a render that
    differs from the original only in that band scores < 120 dB on the plain keep pixels and 120 dB on the margin
    ones (the boundary share of the leak); a few strongly changed pixels far from the edit are counted as bad
    (> KEEP_BAD) although the pooled PSNR stays high; resolve_keep_margin follows --keep_margin, else --unc_margin,
    else KEEP_MARGIN."""
    H, W = 30, 40
    scored = torch.ones(H, W, dtype=torch.bool)
    C = torch.zeros(H, W, dtype=torch.bool)
    C[:, :10] = True                                                         # covered: columns 0-9
    seen = C.clone()
    S = torch.zeros(H, W, dtype=torch.bool)
    S[:5, 30:] = True                                                        # the edit region (not scored)
    scored &= ~S
    k = vc.keep_mask(C, seen, scored)
    km = vc.keep_mask_margin(C, seen, scored, S, 3)
    assert not bool((km & ~k).any()) and not bool(km[:, 10:13].any()) and bool(km[10:, 13:].all())
    assert not bool(km[5:8, 27:].any()) and bool(km[8:, 30:].all())          # 3 px below S: margin too
    assert torch.equal(vc.keep_mask_margin(C, seen, scored, None, 0), k)
    g = torch.Generator().manual_seed(1)
    r0 = torch.rand(3, H, W, generator=g) * 0.5
    halo = r0.clone()
    halo[:, :, 10:12] += 0.3                                                 # the boundary band only
    e = vc.keep_err_sums(halo, r0, C, seen, scored, S, 3)
    assert vc.psnr_from(e["se_keep"], e["n_keep"]) < 25
    assert vc.psnr_from(e["se_keep_m"], e["n_keep_m"]) == pytest.approx(120.0)
    assert e["keep_px_margin"] == int(km.sum()) and e["keep_bad_px_margin"] == 0 and e["keep_bad_px"] == 2 * H
    spots = r0.clone()
    spots[:, 20, 20:24] += 0.4                                               # 4 px of glitter far from the edit
    es = vc.keep_err_sums(spots, r0, C, seen, scored, S, 3)
    assert vc.psnr_from(es["se_keep"], es["n_keep"]) > 30                    # pooled: reads 'clean'
    assert es["keep_bad_px"] == 4 and es["keep_bad_px_margin"] == 4 and es["keep_bad_px_lo"] == 4
    assert vc.resolve_keep_margin(SimpleNamespace(keep_margin=2, unc_margin=6)) == 2
    assert vc.resolve_keep_margin(SimpleNamespace(keep_margin=-1, unc_margin=6)) == 6
    assert vc.resolve_keep_margin(SimpleNamespace()) == vc.KEEP_MARGIN
    assert vc.coverage_args(SimpleNamespace(unc_margin=7)).keep_margin == 7
    assert vc.coverage_args(SimpleNamespace(unc_margin=7, keep_margin=1)).keep_margin == 1


def test_gate_entry_and_ref_names():
    s = {"cameras": 2, "clean_edit_psnr": 30.0, "keep_clean_psnr": 40.0}
    assert vc.gate_entry("hull_in", s) == "hull_in (2 cam) too few cameras"
    s.update(cameras=12, keep_clean_psnr_margin=42.5, keep_bad_share=0.012, keep_bad_share_lo=0.05,
             keep_worst_psnr=31.0)
    assert vc.gate_entry("far", s) == "far (12 cam) 30.00 / 40.00 (margin 42.50, bad 1.20% / 5.00%, worst 31.00)"
    assert vc.ref_names(["start=a/b.pt", " w1s2 = c.pt"]) == ["start", "w1s2"]
    assert vc.ref_names("x=y") == ["x"] and vc.ref_names("") == [] and vc.ref_names(None) == []


def test_run_coverage_gate_and_hull(tmp_path):
    """Dry run with a 'clean' model (edited where E covers or sees, original elsewhere) and five non-target arc
    cameras: keep clean = identical (120 dB, also on the margin keep px, no bad px) for it and for 'original', low for
    'exact' (edited everywhere) and lower still for fan_unc (spikes on unseen pixels); clean edit unchanged; hull sets
    partition the held-out cameras by HULL_RULE (E's directions: a segment from -28 to 28 deg; 15 and 30 deg are
    inside); arc_in / arc_out; the gate block (two --ref_model entries) and the GATE line with camera counts and
    'too few cameras'."""
    import vse_s1 as s1
    ctx, s2, models, E, held, orbit, Cs, seens, arcs = _dry_scene(with_clean=True)
    models = models + [("start", "exact")]                    # a second reference (the fit's start state)
    calls = []

    def save_grid(path, rows, titles, tile_w, header=""):
        calls.append((os.path.basename(path), rows, header))
        s1.save_grid(path, rows, titles, tile_w, header)
    res = vc.run_coverage(ctx, s2, cov_args(ref_model=["fan_cov=fan_cov", "start=exact"]), models, E, str(tmp_path),
                          save_grid, (), {"sources": len(E)}, arcs)
    res = json.loads(json.dumps(res))
    hull = res["cameras"]["hull"]
    sets = res["cameras"]["sets"]
    assert hull["hull_deg"] == 30.0 and hull["hull_tol_deg"] == 3.0 and hull["edit_cameras"] == 3
    assert "convex hull of E's directions" in hull["rule"] and "not part of the rule" in hull["rule"]
    assert sorted(sets["hull_in"] + sets["hull_out"]) == sorted(c.image_name for c in held)
    for n, h in hull["per_camera"].items():
        assert h["outside"] == (h["hull_dist_deg"] > 3.0 or h["nearest_edit_deg"] > 30.0)
        assert h["in_dir_hull"] == (h["hull_dist_deg"] <= 3.0)
    assert sets["hull_in"] == ["train/a", "train/b", "train/c"]               # 0 / 15 / 30 (2 deg past H+) deg
    assert hull["per_camera"]["train/b"]["hull_dist_deg"] == pytest.approx(0.0, abs=1e-4)
    assert hull["per_camera"]["train/d"]["hull_dist_deg"] == pytest.approx(32.0, abs=0.5)
    assert sets["far_hull_out"] == sets["far"] and sets["far_hull_in"] == []
    assert res["coverage"]["hull_out"]["cameras"] == 6 and hull["outside_by_dir_hull"] == 6
    assert sets["arc_in"] == ["arc_H+/02", "arc_H+/03", "arc_H-/03"] and sets["arc_out"] == ["arc_H+/80", "arc_H-/80"]
    assert hull["arc_cameras"] == [c.image_name for c in arcs]
    assert not set(sets["near"] + sets["far"] + sets["hull_in"] + sets["hull_out"]) & set(sets["arc_in"])
    m = res["models"]
    far = {k: m[k]["sets"]["far"] for k in m}
    assert far["original"]["psnr_keep_uncovered"] == pytest.approx(120.0)            # tautology: r0 is its render
    assert far["clean"]["psnr_keep_uncovered"] == pytest.approx(120.0) and far["clean"]["keep_px"] > 500
    assert far["clean"]["psnr_keep_uncovered_margin"] == pytest.approx(120.0)
    assert 0 < far["clean"]["keep_px_margin"] < far["clean"]["keep_px"] and far["clean"]["keep_bad_share"] == 0.0
    assert far["exact"]["psnr_keep_uncovered"] < 25 and far["exact"]["keep_px"] == far["clean"]["keep_px"]
    assert far["exact"]["keep_bad_share_lo"] > 0.9 and far["exact"]["keep_bad_share"] < 0.1   # tint 0.25 / 3 = 0.083
    assert far["exact"]["keep_psnr_worst"] <= far["exact"]["psnr_keep_uncovered"] + 1e-6
    assert far["exact"]["keep_worst_camera"] in sets["far"]
    assert far["fan_unc"]["psnr_keep_uncovered"] < far["exact"]["psnr_keep_uncovered"]
    assert far["fan_unc"]["keep_bad_share"] > far["exact"]["keep_bad_share"]       # white spikes: > 0.2
    assert far["fan_cov"]["psnr_keep_uncovered"] == pytest.approx(far["exact"]["psnr_keep_uncovered"])
    assert far["clean"]["psnr_covered"] == pytest.approx(far["exact"]["psnr_covered"]) and far["exact"]["psnr_covered"] > 30
    for k in ("hull_out", "far_hull_out", "arc_in", "arc_out"):
        assert m["clean"]["sets"][k]["psnr_keep_uncovered"] == pytest.approx(120.0)
    assert m["clean"]["sets"]["arc_in"]["psnr_covered"] > 30                   # the arc frames are scored
    # the keep pixels of a camera = its scored pixels minus covered / seen-only (per-camera counts)
    pc = m["clean"]["per_camera"]["train/h"]
    t = ctx.teacher.entries["train/h"]
    sc = se.eval_mask(t["D0"], t["A0"], None, 0.05)                         # D0 > 0, A0 > 0.5, off D0 edges (no S)
    keep = sc & ~(Cs["train/h"] | seens["train/h"])
    assert pc["keep_px"] == int(keep.sum()) > 0
    assert pc["keep_px_margin"] == int((keep & ~vg.within_px(Cs["train/h"] | seens["train/h"], vc.KEEP_MARGIN)).sum())
    assert res["keep_margin"] == vc.KEEP_MARGIN                              # keep_margin -1, no --unc_margin
    g = res["gate"]
    assert g["models"]["original"]["role"] == "original" and g["models"]["fan_cov"]["role"] == "reference"
    assert g["models"]["start"]["role"] == "reference" and g["models"]["clean"]["role"] == "model"
    assert g["definition"]["min_cameras"] == vc.MIN_GATE_CAMS and g["definition"]["keep_margin"] == vc.KEEP_MARGIN
    gf = g["models"]["clean"]["sets"]["far"]
    assert gf["keep_clean_psnr"] == pytest.approx(120.0) and gf["clean_edit_psnr"] == far["clean"]["psnr_covered"]
    assert gf["keep_clean_psnr_margin"] == pytest.approx(120.0) and gf["keep_bad_share"] == 0.0
    assert gf["covered_share"] == res["coverage"]["far"]["covered_share"] and gf["cameras"] == 5
    assert set(g["models"]["exact"]["sets"]) >= {"near", "far", "hull_in", "hull_out", "far_hull_in", "far_hull_out",
                                                 "arc_in", "arc_out"}
    line = vc.gate_line(res)
    assert line.startswith("GATE") and "clean: far (5 cam) " in line and "120.00" in line
    assert "fan_cov (reference)" in line and "start (reference)" in line
    ex = line.split("exact:")[1].split(";")[0]
    assert "hull_in (3 cam) " in ex and "hull_out (6 cam) " in ex and "arc_in (3 cam) " in ex
    assert "arc_out (2 cam) too few cameras" in ex and "far_hull" not in line
    assert "margin " in ex and "bad " in ex and "worst " in ex
    names = [c[0] for c in calls]
    assert names == ["grid_far.jpg", "grid_near.jpg", "grid_hull_out.jpg", "grid_arc.jpg"]
    arc_rows = calls[3][1]
    assert len(arc_rows) == 5 and [lab.split()[0] for lab, _ in arc_rows][-2:] == ["80", "80"]
    assert all("(arc_in)" in lab and "hull in" in lab for lab, _ in arc_rows[:3])
    assert all("(arc_out)" in lab and "hull out" in lab for lab, _ in arc_rows[3:])
    assert "non-target frames" in calls[3][2]


def test_slurm_script_parses():
    sh = ROOT / "slurm" / "vse_coverage.sh"
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    txt = sh.read_text()
    assert "--account=IscrC_P2R-GS" in txt and "--qos=boost_qos_dbg" in txt and "--time=00:30:00" in txt
    assert "logs/%x_%j.out" in txt and "gaussian_wrapping/vse_coverage.py coverage" in txt


def test_add_args_defaults():
    from argparse import ArgumentParser
    p = ArgumentParser()
    vc.add_args(p)
    a = p.parse_args(["coverage"])
    assert (a.key_s_depth, a.arc_s_depth, a.max_sources, a.orbit_stride, a.arcs) == ("dkey_cg", "d0", 0, 0, "")
    assert (a.near_deg, a.far_deg, a.glitter_ratio, a.glitter_floor) == (25.0, 45.0, 2.0, 0.02)
    assert a.models == [] and a.decision_bar == 0.5 and a.hull_deg == 30.0 and a.ref_model == []
    assert (a.hull_tol_deg, a.arc_stride, a.keep_margin) == (3.0, 0, -1)
    b = p.parse_args(["coverage", "--ref_model", "start=s.pt", "--ref_model", "w1s2=w.pt"])
    assert b.ref_model == ["start=s.pt", "w1s2=w.pt"]
    # COVERAGE_DEFAULTS (coverage_args, for vse_s3 --warp_targets / --warp_eval) = this CLI's defaults
    for k, v in vc.COVERAGE_DEFAULTS.items():
        if k not in ("run", "grid_width", "n_grid"):         # run: per call; grid_width / n_grid: vse_s1 / streak eval's
            assert getattr(a, k) == v, k
