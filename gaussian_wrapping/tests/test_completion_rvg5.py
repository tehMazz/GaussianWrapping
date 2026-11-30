"""CPU tests of the gen7 ReconViaGen v0.5 arm (completion/rvg5_complete.py): everything that needs no model.

    python -m pytest -q gaussian_wrapping/tests/test_completion_rvg5.py      (gaussian_wrapping env, no GPU)

View selection, the voxel rotation our cube -> generator cube, the two p3 input layouts, the glb axis change, the
mesh -> Gaussians -> world round trip and the p3 skip. ReconViaGen / TRELLIS.2 are imported only inside RVG5 and
check(), so the module loads here without them.
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from completion.frame import ObjectFrame, quat_to_mat, rot_z  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def r5():
    return load("rvg5_complete", GW / "completion" / "rvg5_complete.py")


FRAME = ObjectFrame([1.0, -2.0, 0.5], rot_z(25.0) @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]), 3.0)


def cam(name, az, px):
    """a camera 2 cube edges from the object centre at azimuth az (object frame), visible_px = px."""
    c2w = np.eye(4)
    c2w[:3, 3] = FRAME.to_world(2.0 * np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.2]))
    return {"name": name, "c2w": c2w.tolist(), "visible_px": px}


# ------------------------------------------------------------------------------------------------- inputs
def test_azimuth(r5):
    for az in (-170.0, -30.0, 0.0, 45.0, 120.0):
        assert r5.azimuth_deg(FRAME, cam("a", az, 1)["c2w"]) == pytest.approx(az, abs=1e-6)


def test_select_views_all_sorted(r5):
    cams = [cam("00", 0, 10), cam("01", 90, 500), cam("02", 180, 30)]
    assert [c["name"] for c in r5.select_views(cams, FRAME, 8)] == ["01", "02", "00"]


def test_select_views_capped_spread(r5):
    # four large views bunched at 0..15 deg, three smaller ones spread around
    cams = [cam("00", 0, 1000), cam("01", 5, 990), cam("02", 10, 980), cam("03", 15, 970),
            cam("04", 120, 600), cam("05", 240, 500), cam("06", 180, 400)]
    got = r5.select_views(cams, FRAME, 4)
    names = [c["name"] for c in got]
    assert names[0] == "00"                                   # the largest first
    assert {"04", "05"} <= set(names)                         # the spread views beat the bunched ones
    assert [c["visible_px"] for c in got] == sorted((c["visible_px"] for c in got), reverse=True)
    assert len(names) == len(set(names)) == 4


def make_prep(tmp, sizes=(12, 12, 2)):
    """prep dir with len(sizes) 40 x 30 views: photo green, vis = a size x size square, render blue with the same alpha."""
    v = tmp / "views"
    v.mkdir(parents=True)
    cams = []
    for i, s in enumerate(sizes):
        a = np.zeros((30, 40), np.uint8)
        a[5:5 + s, 5:5 + s] = 255
        Image.fromarray(np.dstack([np.zeros((30, 40, 2), np.uint8), np.full((30, 40), 255, np.uint8), a])).save(
            v / f"render_{i:02d}.png")
        Image.fromarray(np.dstack([np.full((30, 40), 255, np.uint8), np.zeros((30, 40, 2), np.uint8), a])).save(
            v / f"rgba_{i:02d}.png")
        Image.fromarray(np.dstack([np.zeros((30, 40), np.uint8), np.full((30, 40), 255, np.uint8),
                                   np.zeros((30, 40), np.uint8)])).save(v / f"photo_{i:02d}.png")
        Image.fromarray(a).save(v / f"vis_{i:02d}.png")
        cams.append({**cam(f"{i:02d}", 40 * i, int(s * s)), "K": np.eye(3).tolist(), "W": 40, "H": 30})
    (v / "cams.json").write_text(json.dumps(cams))
    (tmp / "object.json").write_text(json.dumps(FRAME.to_dict()))
    return cams


def test_load_inputs_kinds_and_drop(r5, tmp_path):
    cams = make_prep(tmp_path)
    kept, dropped = r5.load_inputs(str(tmp_path), cams, "photo_vis", min_px=64)
    assert [s["name"] for s in kept] == ["00", "01"] and [d["name"] for d in dropped] == ["02"]
    assert kept[0]["rgba"].shape == (30, 40, 4) and kept[0]["opaque_px"] == 144
    assert tuple(kept[0]["rgba"][6, 6]) == (0, 255, 0, 255)            # the photo inside the visible mask
    kept, _ = r5.load_inputs(str(tmp_path), cams, "gw_render", min_px=1)
    assert len(kept) == 3 and tuple(kept[0]["rgba"][6, 6]) == (0, 0, 255, 255)


# -------------------------------------------------------------------------------------------------- voxels
def blob(seed=0, n=400, res=64):
    rng = np.random.default_rng(seed)
    return np.unique(rng.integers(8, res - 8, (n, 3)), axis=0)


def centres(c, res=64):
    return (np.asarray(c) + 0.5) / res - 0.5


def test_rotate_coords_quarter_turns_exact(r5):
    c = blob()
    assert np.array_equal(r5.rotate_coords(c, 0.0), c)                 # blob() is unique and sorted
    for yaw in (90.0, 180.0, 270.0, -90.0, 360.0):
        q = r5.rotate_coords(c, yaw)
        want = np.floor((centres(c) @ rot_z(yaw).T + 0.5) * 64 + 1e-9).astype(int)
        assert len(q) == len(c)
        assert np.array_equal(q, np.unique(want, axis=0))
        assert np.array_equal(r5.rotate_coords(q, -yaw), c)            # and back
    # q = Rz(90) p: +x of our cube becomes +y of the generator's
    assert np.array_equal(r5.rotate_coords([[63, 32, 5]], 90.0), [[31, 63, 5]])


def test_rotate_coords_general_yaw(r5):
    from scipy.spatial import cKDTree
    i = np.arange(20, 44)
    c = np.stack(np.meshgrid(i, i, np.arange(30, 34), indexing="ij"), -1).reshape(-1, 3)  # a solid slab
    q = r5.rotate_coords(c, 30.0)
    assert np.array_equal(np.unique(q[:, 2]), np.arange(30, 34))       # a yaw keeps the layers
    want = centres(c) @ rot_z(30.0).T
    d_in = cKDTree(centres(q)).query(want)[0]                          # every rotated voxel is covered ...
    d_out = cKDTree(want).query(centres(q))[0]                         # ... and nothing lands far away
    assert d_in.max() <= 1.0 / 64 and d_out.max() <= 1.3 / 64
    assert 0.9 < len(q) / len(c) < 1.35                                # no holes, a thin rim at most
    assert len(r5.rotate_coords([[0, 0, 0]], 45.0)) == 0               # a corner leaves the cube: dropped


def test_coords_to_res(r5):
    c = np.array([[0, 0, 0], [1, 1, 1], [2, 0, 0], [63, 63, 63]])
    assert np.array_equal(r5.coords_to_res(c, 64, 32), [[0, 0, 0], [1, 0, 0], [31, 31, 31]])
    assert np.array_equal(r5.coords_to_res(c, 64, 64), c)
    with pytest.raises(ValueError):
        r5.coords_to_res(c, 64, 48)


def test_load_p3_coords_layouts(r5, tmp_path):
    c = blob(1)
    assert r5.load_p3_coords(str(tmp_path)) is None
    # layout 2: reconviagen_complete's gen_gs.npz, coords already in the generator cube at yaw
    a = tmp_path / "a"
    a.mkdir()
    np.savez(a / "gen_gs.npz", xyz=np.zeros((1, 3)), coords64=c.astype(np.int32), yaw=np.float64(90.0))
    got, yaw, src = r5.load_p3_coords(str(a))
    assert np.array_equal(got, c) and yaw == 90.0 and "generator cube" in src
    # layout 1: coords64.npy in our cube + yaw.json -> rotated; it wins over gen_gs.npz
    np.save(a / "coords64.npy", c)
    (a / "yaw.json").write_text(json.dumps({"yaw_deg": 180.0}))
    got, yaw, src = r5.load_p3_coords(str(a))
    assert np.array_equal(got, r5.rotate_coords(c, 180.0)) and yaw == 180.0 and "our cube" in src
    (a / "yaw.json").unlink()
    got, yaw, _ = r5.load_p3_coords(str(a))
    assert np.array_equal(got, c) and yaw == 0.0
    # a gen_gs.npz without coords64 is not a source; bad coords raise
    b = tmp_path / "b"
    b.mkdir()
    np.savez(b / "gen_gs.npz", xyz=np.zeros((1, 3)))
    assert r5.load_p3_coords(str(b)) is None
    np.save(b / "coords64.npy", np.array([[0, 0, 64]]))
    with pytest.raises(ValueError):
        r5.load_p3_coords(str(b))
    np.save(b / "coords64.npy", np.zeros((3, 3), np.float32))
    with pytest.raises(ValueError):
        r5.load_p3_coords(str(b))


# ------------------------------------------------------------------------------------------------- outputs
def test_glb_to_cube_inverts_to_glb(r5):
    q = np.random.default_rng(0).normal(size=(50, 3))
    g = q.copy()
    g[:, 1], g[:, 2] = g[:, 2], -g[:, 1]                               # the line of o_voxel's to_glb, verbatim
    assert np.allclose(r5.glb_to_cube(g), q)
    assert np.allclose(r5.glb_to_cube([[0.0, 1.0, 0.0]]), [[0.0, 0.0, 1.0]])   # glb up (+y) -> cube up (+z)
    assert np.linalg.det(r5.GLB_TO_CUBE) == pytest.approx(1.0)         # a rotation: face winding is kept


def box_glb(extents=(0.2, 0.3, 0.6), colour=(200, 40, 40, 255)):
    import trimesh
    m = trimesh.creation.box(extents=extents)                          # y is the long axis after the swap below
    m.visual.vertex_colors = np.tile(np.array(colour, np.uint8), (len(m.vertices), 1))
    return m


def test_mesh_gaussians_zup_and_raw_file(r5, tmp_path):
    import completion.gen_io as gen_io
    glb = box_glb(extents=(0.2, 0.6, 0.3))                             # glb: tall along y (up)
    g = r5.mesh_gaussians(glb, n=4000, seed=0)
    ext = g["xyz"].max(0) - g["xyz"].min(0)
    assert np.allclose(ext, [0.2, 0.3, 0.6], atol=0.02)                # cube: tall along z
    assert g["up"] == [0.0, 0.0, 1.0]
    assert np.allclose(g["rgb"], np.array([200, 40, 40]) / 255.0, atol=1e-6)
    out = gen_io.save_raw(str(tmp_path / "gen_gs_raw.npz"), **g)
    assert out["xyz"].shape == (4000, 3) and np.allclose(out["up"], [0, 0, 1])
    assert np.allclose(gen_io.f_dc_to_rgb(out["f_dc"]), np.array([200, 40, 40]) / 255.0, atol=1e-5)
    # the discs lie on the faces: the local z axis of every Gaussian is an axis of the box
    n = quat_to_mat(out["rotation"])[:, :, 2]
    assert np.allclose(np.abs(n).max(1), 1.0, atol=1e-5)
    # outward normals: the winding survived the axis change
    assert (np.sum(n * out["xyz"], 1) > 0).all()


def test_cube_to_world_undoes_yaw(r5):
    rng = np.random.default_rng(3)
    p = rng.uniform(-0.4, 0.4, (200, 3))                               # points in OUR cube
    yaw = 90.0
    q = p @ rot_z(yaw).T                                               # the generator cube: q = Rz(yaw) p
    quat = rng.normal(size=(200, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    g = {"xyz": q, "scale": np.full((200, 3), 0.01), "rotation": quat, "opacity": np.full(200, 0.9),
         "rgb": np.full((200, 3), 0.25)}
    w = r5.cube_to_world(g, FRAME, yaw)
    assert set(w) == {"xyz", "scale", "rotation", "opacity", "f_dc"}
    assert np.allclose(w["xyz"], FRAME.to_world(p), atol=1e-5)
    assert np.allclose(w["scale"], 0.01 * FRAME.scale)
    assert np.allclose(0.5 + 0.28209479 * w["f_dc"], 0.25, atol=1e-6)
    want = (FRAME.R @ rot_z(yaw).T) @ quat_to_mat(quat)                # axes of the Gaussians in the world
    assert np.allclose(quat_to_mat(w["rotation"]), want, atol=1e-5)


def test_p3_voxels_to_world_round_trip(r5):
    """voxels of our cube -> rotate_coords -> (a generator that returns the voxel centres) -> cube_to_world = the
    voxel centres of our cube in the world: the yaw fed is the yaw undone."""
    c = blob(2, n=100)
    for yaw in (0.0, 90.0, 180.0, 270.0):
        q = r5.rotate_coords(c, yaw)
        g = {"xyz": centres(q), "scale": np.full((len(q), 3), 0.01), "rotation": np.tile([1.0, 0, 0, 0], (len(q), 1)),
             "opacity": np.ones(len(q)), "rgb": np.full((len(q), 3), 0.5)}
        w = r5.cube_to_world(g, FRAME, yaw)["xyz"]
        want = FRAME.to_world(centres(c))
        key = lambda a: a[np.lexsort(np.round(a, 4).T)]                # noqa: E731
        assert np.allclose(key(w), key(want), atol=1e-4)


# ---------------------------------------------------------------------------------------------- run logic
class FakeTorch:
    class cuda:
        synchronize = staticmethod(lambda: None)
        reset_peak_memory_stats = staticmethod(lambda: None)
        max_memory_allocated = staticmethod(lambda: 2 ** 30)
        empty_cache = staticmethod(lambda: None)


class FakeRVG:
    """stands in for RVG5: preprocess = alpha crop, generate records what it was fed and returns a box."""
    torch, load_seconds = FakeTorch, 1.0

    def __init__(self):
        self.calls = []

    def preprocess(self, kept):
        return [Image.fromarray(s["rgba"][..., :3]) for s in kept]

    def generate(self, images, seed, coords=None):
        self.calls.append({"n": len(images), "coords": coords})
        return "mesh", 1024, (np.zeros((5, 3), np.int64) if coords is None else coords)

    def to_glb(self, mesh, res, faces, texture):
        return box_glb(extents=(0.2, 0.6, 0.3))


def args_for(tmp, r5, **kw):
    a = r5.build_parser().parse_args(["--prep", str(tmp / "prep"), "--out", str(tmp / "out"), "--gaussians", "500"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_run_variant_p1_writes_raw(r5, tmp_path):
    cams = make_prep(tmp_path / "prep", sizes=(12, 14, 2))
    rvg, args = FakeRVG(), args_for(tmp_path, r5)
    r5.run_variant(rvg, "p1", args, FRAME, cams)
    run = tmp_path / "out" / "rvg5_p1"
    info = json.loads((run / "info.json").read_text())
    assert info["views"] == ["01", "00"] and info["views_dropped"] == ["02"]      # the largest first, tiny dropped
    assert info["cond"] == "photo_vis" and info["output"] == "gen_gs_raw.npz" and info["gaussians"] == 500
    assert info["ss_sampler"] == r5.SS and info["shape_slat_sampler"] == r5.SHAPE and info["peak_gb"] == 1.0
    assert sorted(p.name for p in (run / "inputs").iterdir()) == ["00.png", "01.png"]
    assert (run / "mesh.glb").exists() and (run / "ss_coords.npy").exists() and not (run / "gen_gs.npz").exists()
    with np.load(run / "gen_gs_raw.npz") as z:
        assert set(z.files) == {"xyz", "scale", "rotation", "opacity", "f_dc", "up"}
        assert np.allclose(z["up"], [0, 0, 1]) and np.ptp(z["xyz"][:, 2]) > 0.5   # z up
    assert rvg.calls == [{"n": 2, "coords": None}]


def test_run_variant_p3_world_and_skip(r5, tmp_path):
    cams = make_prep(tmp_path / "prep", sizes=(12, 14))
    rvg, args = FakeRVG(), args_for(tmp_path, r5)
    with pytest.raises(r5.Skip):                                       # no rvg_p3 run: skipped, not failed
        r5.run_variant(rvg, "p3", args, FRAME, cams)
    run = tmp_path / "out" / "rvg5_p3"
    assert "coords64.npy" in json.loads((run / "skipped.json").read_text())["reason"]
    assert not (run / "failed.json").exists() and rvg.calls == []
    src = tmp_path / "out" / "rvg_p3"
    src.mkdir()
    c = blob(4, n=50)
    np.savez(src / "gen_gs.npz", coords64=c, yaw=np.float64(90.0))
    r5.run_variant(rvg, "p3", args, FRAME, cams)
    info = json.loads((run / "info.json").read_text())
    assert info["output"] == "gen_gs.npz" and info["frame"] == "world" and info["yaw"] == 90.0
    assert info["cond"] == "gw_render" and info["ss_sampler"] is None and info["voxels"] == len(c)
    assert not (run / "skipped.json").exists()
    assert np.array_equal(rvg.calls[0]["coords"], c)                   # 1024: fed at 64^3 as stored
    with np.load(run / "gen_gs.npz") as z:
        assert set(z.files) == {"xyz", "scale", "rotation", "opacity", "f_dc"}
        p = FRAME.to_obj(z["xyz"]) @ rot_z(90.0).T                     # back in the generator cube
        assert np.allclose(p.max(0) - p.min(0), [0.2, 0.3, 0.6], atol=0.03)
    args32 = args_for(tmp_path, r5, pipeline_type="1024_cascade")
    r5.run_variant(rvg, "p3", args32, FRAME, cams)
    assert np.array_equal(rvg.calls[1]["coords"], r5.coords_to_res(c, 64, 32))


def test_main_continues_after_a_failure(r5, tmp_path, monkeypatch):
    make_prep(tmp_path / "prep", sizes=(12, 14))

    class Boom(FakeRVG):
        def __init__(self, *a, **k):
            super().__init__()

        def generate(self, images, seed, coords=None):
            if len(self.calls) == 0:
                self.calls.append("boom")
                raise RuntimeError("boom")
            return super().generate(images, seed, coords)
    monkeypatch.setattr(r5, "RVG5", Boom)
    with pytest.raises(SystemExit) as e:
        r5.main(["--prep", str(tmp_path / "prep"), "--out", str(tmp_path / "out"), "--variants", "p1", "p2", "p3",
                 "--gaussians", "300"])
    assert e.value.code == 1
    out = tmp_path / "out"
    assert "boom" in json.loads((out / "rvg5_p1" / "failed.json").read_text())["error"]
    assert (out / "rvg5_p2" / "info.json").exists() and (out / "rvg5_p2" / "gen_gs_raw.npz").exists()
    assert (out / "rvg5_p3" / "skipped.json").exists()


def test_constants_match_the_app(r5):
    """the sampler defaults and the call of app_v05.py (checked against the clone when it is there)."""
    app = Path(r5.RVG5_ROOT) / "app_v05.py"
    if not app.exists():
        pytest.skip("no ReconViaGen v0.5 clone")
    s = app.read_text()
    import re

    def slider(block, label):
        seg = s[s.index(block):]
        return float(re.search(label + r'[^)]*?value=([0-9.]+)', seg, re.S).group(1))
    for block, d, key in (("Stage 1 · Sparse Structure", r5.SS, "cfg_strength"),
                          ("Stage 3 · Shape SLat", r5.SHAPE, "guidance_strength"),
                          ("Stage 4 · Texture SLat", r5.TEX, "guidance_strength")):
        assert slider(block, "Guidance Strength") == d[key]
        assert slider(block, "Guidance Rescale") == d["guidance_rescale"]
        assert slider(block, "Sampling Steps") == d["steps"]
        assert slider(block, "Rescale T") == d["rescale_t"]
    assert f'value="{r5.STRATEGY}"' in s
    assert set(r5.SS_RES) == set(r5.T2_MODELS) == {"512", "1024", "1024_cascade", "1536_cascade"}
    assert SimpleNamespace(**r5.VARIANTS).p1 == "photo_vis" and r5.VARIANTS["p2"] == "gw_render"
