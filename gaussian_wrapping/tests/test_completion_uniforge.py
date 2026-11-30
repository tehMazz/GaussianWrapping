"""CPU tests of the gen7 UniForge3D arm (completion/uniforge_complete.py): everything that needs no model.

    python -m pytest -q gaussian_wrapping/tests/test_completion_uniforge.py      (gaussian_wrapping env, no GPU)

View order and capping, the input files, the yaw from the anchor camera, our structure moved into the model cube
(exact for quarter turns, hole-free otherwise), the 32^3 cells, the frame chain back to the world and the GLB axes.
UniForge3D itself is imported only inside import_uniforge, so the module loads here without it.
"""
import importlib.util
import json
import sys
from pathlib import Path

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
def uc():
    return load("uniforge_complete", GW / "completion" / "uniforge_complete.py")


@pytest.fixture
def frame():
    return ObjectFrame([1.0, -2.0, 0.5], rot_z(25.0) @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]), 3.0)


def cam(frame, name, az, visible, elev=20.0, r=2.0):
    """a camera on the object cube's circle at azimuth az (deg), cams.json style (only the centre matters here)."""
    a, e = np.deg2rad(az), np.deg2rad(elev)
    c2w = np.eye(4)
    c2w[:3, 3] = frame.to_world(r * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]))
    return {"name": name, "c2w": c2w.tolist(), "visible_px": visible}


def blob(seed=0, n=400):
    """an asymmetric 64^3 structure: a box shell plus an off-centre arm."""
    rng = np.random.default_rng(seed)
    occ = np.zeros((64,) * 3, bool)
    occ[20:44, 24:40, 10:50] = True
    occ[21:43, 25:39, 11:49] = False
    occ[44:56, 30:33, 20:23] = True
    extra = rng.integers(22, 42, (n, 3))
    occ[extra[:, 0], extra[:, 1], extra[:, 2]] = True
    return np.argwhere(occ)


def test_camera_azimuth_and_anchor_yaw(uc, frame):
    for az in (-170.0, -90.0, 0.0, 33.0, 120.0):
        c = cam(frame, "00", az, 1)
        assert uc.camera_azimuth(c["c2w"], frame) == pytest.approx(az, abs=1e-9)
        for off in (0.0, 90.0, 270.0):
            yaw = uc.anchor_yaw(az, off)
            q = rot_z(yaw) @ frame.to_obj(np.asarray(c["c2w"])[:3, 3])  # the anchor camera in the model frame
            got = np.degrees(np.arctan2(q[1], q[0]))
            assert (got - (uc.MODEL_ANCHOR_AZ + off) + 180) % 360 - 180 == pytest.approx(0.0, abs=1e-9)
    assert uc.anchor_yaw(-90.0) == pytest.approx(0.0)  # a camera on -y is already the model's anchor


def test_order_views_all_and_capped(uc, frame):
    cams = [cam(frame, f"{i:02d}", az, v) for i, (az, v) in enumerate(
        [(0, 500), (5, 900), (10, 800), (90, 700), (180, 600), (270, 100), (185, 650), (95, 50)])]
    full = uc.order_views(cams, frame, 8)
    assert [c["name"] for c in full] == ["01", "02", "03", "06", "04", "00", "05", "07"]  # visible_px, largest first
    cap = uc.order_views(cams, frame, 3)
    assert cap[0]["name"] == "01"  # the anchor
    assert {c["name"] for c in cap} == {"01", "06", "03"}  # 185 deg is the farthest from 5, then 90 (270 is too small)
    assert [c["visible_px"] for c in cap] == sorted((c["visible_px"] for c in cap), reverse=True)
    few = uc.order_views(cams, frame, 7)  # only 6 views pass min_frac: every view is a candidate
    assert len(few) == 7 and few[0]["name"] == "01"


def test_write_inputs(uc, tmp_path, frame):
    views = tmp_path / "prep" / "views"
    views.mkdir(parents=True)
    rng = np.random.default_rng(0)
    cams = []
    for i, px in enumerate((40, 30, 4)):
        name = f"{i:02d}"
        photo = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        vis = np.zeros((64, 64), np.uint8)
        vis[:px, :px] = 255
        rgba = np.dstack([photo, np.full((64, 64), 5, np.uint8)])  # a faint halo everywhere
        rgba[:px, :px, 3] = 255
        Image.fromarray(photo).save(views / f"photo_{name}.png")
        Image.fromarray(vis).save(views / f"vis_{name}.png")
        Image.fromarray(rgba).save(views / f"rgba_{name}.png")
        cams.append({"name": name, "visible_px": px * px})
    prep, out = str(tmp_path / "prep"), tmp_path / "inputs"
    out.mkdir()
    assert uc.input_kind(prep, cams, "p1") == "photo_vis"
    assert uc.input_kind(prep, cams, "p2") == "gw" and uc.input_kind(prep, cams, "p3") == "gw"  # no render_<i>.png
    paths, kept, dropped = uc.write_inputs(prep, cams, "gw", str(out))
    assert [Path(p).name for p in paths] == ["00_00.png", "01_01.png"] and dropped == ["02"]
    assert sorted(paths) == paths and [c["name"] for c in kept] == ["00", "01"]
    a = np.asarray(Image.open(paths[0]))
    assert a.shape == (64, 64, 4) and set(np.unique(a[..., 3])) == {0, 255}  # the halo is gone
    assert int((a[..., 3] == 255).sum()) == 1600
    for c in cams:
        Image.fromarray(np.asarray(Image.open(views / f"rgba_{c['name']}.png"))).save(views / f"render_{c['name']}.png")
    assert uc.input_kind(prep, cams, "p2") == "gw_render"
    Image.fromarray(np.full((64, 64, 4), 255, np.uint8)).save(views / "rgba_00.png")
    with pytest.raises(ValueError, match="opaque"):
        uc.write_inputs(prep, cams, "gw", str(out))


def test_resample_identity_and_quarter_turns(uc):
    c = blob()
    same = uc.resample_structure(c, uc.similarity())
    assert np.array_equal(same, c)  # argwhere order kept
    for k in range(4):
        got = uc.resample_structure(c, uc.model_from_obj(c, 90.0 * k, fill=0))
        centres = ((c + 0.5) / 64 - 0.5) @ rot_z(90.0 * k).T
        want = np.unique(np.floor((centres + 0.5) * 64 + 1e-6).astype(int), axis=0)
        assert len(got) == len(c) and np.array_equal(got, want)
    back = uc.resample_structure(uc.resample_structure(c, uc.similarity(1.0, rot_z(90.0))), uc.similarity(1.0, rot_z(-90.0)))
    assert np.array_equal(back, c)


def test_model_from_obj_fills_the_cube(uc):
    c = blob()
    for yaw in (0.0, 37.0, 90.0, -120.0):
        M = uc.model_from_obj(c, yaw, fill=0.97)
        s, R, t = uc.decompose(M)
        assert np.allclose(R, rot_z(yaw), atol=1e-12) and s > 1.0
        out = uc.resample_structure(c, M)
        lo, hi = out.min(0) / 64 - 0.5, (out.max(0) + 1) / 64 - 0.5
        assert out.min() >= 0 and out.max() <= 63
        assert (hi - lo).max() == pytest.approx(0.97, abs=2.5 / 64)  # the box, up to the voxel grid
        assert np.abs((lo + hi) / 2).max() <= 1.5 / 64  # centred
        # every source voxel centre lands in an occupied model voxel: nothing of ours is lost
        q = ((c + 0.5) / 64 - 0.5) @ (s * R).T + t
        occ = np.zeros((64,) * 3, bool)
        occ[tuple(out.T)] = True
        assert occ[tuple(np.floor((q + 0.5) * 64).astype(int).T)].all()
        # and nothing far from ours appears: every model voxel centre maps within one source voxel of ours
        src = np.zeros((66,) * 3, bool)
        src[tuple((c + 1).T)] = True
        from scipy.ndimage import binary_dilation
        src = binary_dilation(src, np.ones((3, 3, 3), bool))
        p = (((out + 0.5) / 64 - 0.5) - t) @ R / s
        assert src[tuple((np.floor((p + 0.5) * 64).astype(int) + 1).T)].all()


def test_a_tilted_plane_has_no_holes(uc):
    """a one-voxel-thick wall stays 6-connected-closed after 30 deg: every (y', z) column of the rotated wall's
    footprint that the forward map hits is occupied."""
    occ = np.zeros((64,) * 3, bool)
    occ[32, 12:52, 12:52] = True
    c = np.argwhere(occ)
    out = uc.resample_structure(c, uc.similarity(1.0, rot_z(30.0)))
    grid = np.zeros((64,) * 3, bool)
    grid[tuple(out.T)] = True
    q = ((c + 0.5) / 64 - 0.5) @ rot_z(30.0).T
    idx = np.floor((q + 0.5) * 64).astype(int)
    assert grid[tuple(idx.T)].all()
    assert len(out) < 2.2 * len(c)  # thicker by a fraction of a voxel, not a slab


def test_coords32_and_batch(uc):
    c = blob()
    c32 = uc.coords32_from_64(c)
    occ = np.zeros((64,) * 3, bool)
    occ[tuple(c.T)] = True
    want = np.argwhere(occ.reshape(32, 2, 32, 2, 32, 2).any((1, 3, 5)))
    assert np.array_equal(c32, want) and c32.dtype == np.int32
    b = uc.batch_coords(c32)
    assert b.shape == (len(c32), 4) and b.dtype == np.int32 and (b[:, 0] == 0).all() and np.array_equal(b[:, 1:], c32)


def test_world_chain_round_trip(uc, frame):
    """a point of our cube -> model cube -> upstream's normalisation -> back = frame.to_world of the point."""
    c = blob()
    M = uc.model_from_obj(c, 63.0, fill=0.9)
    N = uc.similarity(1.37, None, [0.01, -0.02, 0.03])  # normalize_to_cube: scale and shift, no rotation
    p = np.random.default_rng(0).uniform(-0.4, 0.4, (50, 3))
    q_final = (np.c_[p, np.ones(50)] @ (N @ M).T)[:, :3]
    Wf = uc.world_from_final(frame, M, N)
    assert np.allclose((np.c_[q_final, np.ones(50)] @ Wf.T)[:, :3], frame.to_world(p), atol=1e-9)
    s, R, _ = uc.decompose(Wf)
    assert s == pytest.approx(frame.scale / (uc.decompose(M)[0] * 1.37))
    assert np.allclose(R, frame.R @ rot_z(63.0).T, atol=1e-9)


def test_move_gaussians(uc, frame):
    n = 20
    rng = np.random.default_rng(1)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    g = {"xyz": rng.normal(size=(n, 3)), "scale": rng.uniform(0.1, 1, (n, 3)), "rotation": q,
         "opacity": np.full(n, 0.9), "rgb": rng.uniform(0, 1, (n, 3))}
    M = uc.similarity(2.5, frame.R @ rot_z(40.0), [3.0, 1.0, -2.0])
    out = uc.move_gaussians(g, M)
    assert np.allclose(out["xyz"], g["xyz"] @ (2.5 * frame.R @ rot_z(40.0)).T + [3.0, 1.0, -2.0])
    assert np.allclose(out["scale"], 2.5 * g["scale"])
    assert np.allclose(quat_to_mat(out["rotation"]), (frame.R @ rot_z(40.0)) @ quat_to_mat(q), atol=1e-9)
    assert out["rgb"] is g["rgb"] and out["opacity"] is g["opacity"]


def test_glb_axes_and_files(uc, tmp_path, frame):
    """upstream writes (x, y, z)_model -> (x, z, -y)_glb: a model-frame mesh exported that way comes back in the
    model frame, upright, and the two output files have the fixed keys."""
    trimesh = pytest.importorskip("trimesh")
    box = trimesh.creation.box(extents=[0.2, 0.4, 0.8])  # tall along z = up
    box.apply_translation([0.1, -0.05, 0.0])
    v = np.asarray(box.vertices)
    glb_v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    assert np.allclose(glb_v @ uc.GLB_TO_MODEL.T, v)
    colours = np.tile([[200, 50, 50, 255]], (len(v), 1)).astype(np.uint8)
    path = tmp_path / "prediction.glb"
    trimesh.Trimesh(glb_v, box.faces, vertex_colors=colours, process=False).export(path)
    g = uc.glb_gaussians(str(path), 3000)
    assert np.allclose(g["xyz"].min(0), v.min(0), atol=0.02) and np.allclose(g["xyz"].max(0), v.max(0), atol=0.02)
    normal = quat_to_mat(g["rotation"])[:, :, 2]  # local z = the face normal, in the model frame
    centre = v.mean(0)
    assert ((normal * (g["xyz"] - centre)).sum(1) > 0).mean() > 0.99  # outward: a proper rotation, no mirror
    assert np.allclose(g["rgb"], [200 / 255, 50 / 255, 50 / 255], atol=1e-6)

    raw = uc.save_raw(str(tmp_path / "gen_gs_raw.npz"), up=[0.0, 0.0, 1.0], **g)
    assert set(raw) == {"xyz", "scale", "rotation", "opacity", "f_dc", "up"} and np.allclose(raw["up"], [0, 0, 1])
    M = uc.model_from_obj(blob(), 15.0, 0.97)
    Wf = uc.world_from_final(frame, M, np.eye(4))
    n = uc.save_world(str(tmp_path / "gen_gs.npz"), uc.move_gaussians(g, Wf), yaw=np.float64(15.0))
    with np.load(tmp_path / "gen_gs.npz") as z:
        assert n == 3000 and {"xyz", "scale", "rotation", "opacity", "f_dc", "yaw"} == set(z.files)
        assert np.allclose(0.5 + 0.28209479 * z["f_dc"], g["rgb"], atol=1e-5)
        assert np.allclose(np.linalg.norm(z["rotation"], axis=1), 1.0, atol=1e-5)
        back = uc.move_gaussians({"xyz": z["xyz"], "scale": z["scale"], "rotation": z["rotation"]}, np.linalg.inv(Wf))
        assert np.allclose(back["xyz"], g["xyz"], atol=1e-4)
        up_world = quat_to_mat(z["rotation"])[:, :, 2]
        assert np.allclose(up_world, normal @ (frame.R @ rot_z(15.0).T).T, atol=1e-4)


def test_load_our_structure(uc, tmp_path):
    c = blob()
    got, why = uc.load_our_structure(str(tmp_path))
    assert got is None and "missing" in why
    (tmp_path / "rvg_p3").mkdir()
    # fallback: gen_gs.npz holds the structure in the generator cube at `yaw` (q = Rz(yaw) p)
    q = uc.resample_structure(c, uc.similarity(1.0, rot_z(90.0)))
    np.savez(tmp_path / "rvg_p3" / "gen_gs.npz", coords64=q, yaw=np.float64(90.0))
    got, src = uc.load_our_structure(str(tmp_path))
    assert src == "rvg_p3/gen_gs.npz" and np.array_equal(got, c)
    np.save(tmp_path / "rvg_p3" / "coords64.npy", c[::-1].astype(np.int32))
    got, src = uc.load_our_structure(str(tmp_path))
    assert src == "rvg_p3/coords64.npy" and np.array_equal(got, c)
    np.save(tmp_path / "rvg_p3" / "coords64.npy", uc.batch_coords(c))  # [batch, x, y, z] is accepted
    assert np.array_equal(uc.load_our_structure(str(tmp_path))[0], c)
    np.save(tmp_path / "rvg_p3" / "coords64.npy", c + 40)
    assert uc.load_our_structure(str(tmp_path))[0] is None


def test_weight_files_lists_every_checkpoint(uc, tmp_path):
    cfg_path = Path(uc.UNIFORGE) / "uniforge3d" / "configs" / "pipeline.json"
    if not cfg_path.exists():
        pytest.skip("no UniForge3D clone")
    pytest.importorskip("huggingface_hub")
    config = json.loads(cfg_path.read_text())
    files = uc.weight_files(config, str(tmp_path))  # an empty snapshot: the 9 local .pt are reported missing
    local = [k for k, _ in files if k.startswith("uniforge3d/")]
    assert len(local) == 9 and len(set(local)) == 9
    assert all(p is None for k, p in files if k.startswith("uniforge3d/"))
    hub = [k for k, _ in files if ":" in k]
    assert "microsoft/TRELLIS.2-4B:ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors" in hub
    assert "microsoft/TRELLIS-image-large:ckpts/ss_dec_conv3d_16l8_fp16.safetensors" in hub
    assert sum(k.endswith(".json") for k in hub) == 5  # ss_dec, shape_dec x3 references, tex_dec


def test_run_variant_with_a_fake_pipeline(uc, tmp_path, frame, monkeypatch):
    """the GPU path's plumbing on a stand-in pipeline: stage 1 replaced by our structure (p3), upstream's
    normalisation captured, the GLB brought back to the world; p1 keeps the generator frame; the files of a run."""
    torch = pytest.importorskip("torch")
    trimesh = pytest.importorskip("trimesh")
    from collections import namedtuple
    from types import SimpleNamespace
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 0)

    def normalize_to_cube(vertices, target):  # upstream utils/mesh.py: AABB centre, longest side -> target
        lo, hi = vertices.min(0), vertices.max(0)
        s = target / (hi - lo).max()
        T = np.eye(4)
        T[:3, :3] *= s
        T[:3, 3] = -(lo + hi) / 2 * s
        return (vertices - (lo + hi) / 2) * s, {"model_to_normalized_4x4": T.tolist()}

    U = SimpleNamespace(normalize_to_cube=normalize_to_cube, SparseStructure=namedtuple("S", "coords32 coords64"))
    gen = np.argwhere(np.ones((10, 20, 30), bool)) + [5, 6, 7]  # what "stage 1" generates for p1

    class Pipe:
        config = {k: {"sampler": {"params": {"steps": 1}}} for k in
                  ("sparse_structure", "structured_latent_512", "structured_latent_1024", "texture")}
        device = "cpu"
        seen = None

        def _preprocess_images(self, paths):
            return SimpleNamespace()

        def _generate_structure(self, batch, feats):
            return U.SparseStructure(torch.from_numpy(uc.batch_coords(uc.coords32_from_64(gen))),
                                     torch.from_numpy(uc.batch_coords(gen)))

        def run(self, images, output, seed=None, overwrite=False):
            s = self._generate_structure(None, None)
            Pipe.seen = (list(images), s)
            c = s.coords64[:, 1:].numpy()
            lo, hi = c.min(0) / 64 - 0.5, (c.max(0) + 1) / 64 - 0.5  # the structure's box, model frame
            box = trimesh.creation.box(extents=hi - lo)
            v, _ = U.normalize_to_cube(np.asarray(box.vertices) + (lo + hi) / 2, 0.9998)
            trimesh.Trimesh(np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1), box.faces, process=False,
                            vertex_colors=np.tile([[10, 20, 30, 255]], (8, 1)).astype(np.uint8)).export(output)

    prep, obj = tmp_path / "prep", tmp_path / "obj"
    (prep / "views").mkdir(parents=True)
    cams = [cam(frame, "00", 40.0, 100), cam(frame, "01", 0.0, 900), cam(frame, "02", 200.0, 500)]
    (prep / "views" / "cams.json").write_text(json.dumps(cams))
    for c in cams:
        rgba = np.zeros((48, 48, 4), np.uint8)
        rgba[8:40, 8:40] = 255
        for stem in ("rgba", "render"):
            Image.fromarray(rgba).save(prep / "views" / f"{stem}_{c['name']}.png")
        Image.fromarray(rgba[..., :3]).save(prep / "views" / f"photo_{c['name']}.png")
        Image.fromarray(rgba[..., 3]).save(prep / "views" / f"vis_{c['name']}.png")
    args = SimpleNamespace(max_views=8, seed=3, high_vram=False, yaw_offset="auto", p3_fill=0.97, gaussians=4000)
    pipe = Pipe()

    uc.run_variant(U, pipe, "p1", str(prep), str(obj), frame, args)
    out = obj / "uniforge_p1"
    info = json.loads((out / "info.json").read_text())
    assert info["views"] == ["01", "02", "00"] and info["anchor"] == "01" and info["kind"] == "photo_vis"
    assert [Path(p).name for p in Pipe.seen[0]] == ["00_01.png", "01_02.png", "02_00.png"]
    assert sorted(p.name for p in (out / "inputs").iterdir()) == ["00_01.png", "01_02.png", "02_00.png"]
    assert info["voxels"] == len(gen) and np.array_equal(np.load(out / "coords64_gen.npy"), gen)
    raw = np.load(out / "gen_gs_raw.npz")
    assert np.allclose(raw["up"], [0, 0, 1]) and not (out / "gen_gs.npz").exists()
    ext = raw["xyz"].max(0) - raw["xyz"].min(0)
    assert np.allclose(ext / ext[2], [10 / 30, 20 / 30, 1.0], atol=0.02) and ext[2] == pytest.approx(0.9998, abs=0.01)
    assert "_generate_structure" not in vars(pipe) and U.normalize_to_cube is normalize_to_cube  # patches undone

    with pytest.raises(FileNotFoundError, match="p3 skipped"):
        uc.run_variant(U, pipe, "p3", str(prep), str(obj), frame, args)
    ours = blob()
    (obj / "rvg_p3").mkdir()
    np.save(obj / "rvg_p3" / "coords64.npy", ours)
    box_lo, box_hi = ours.min(0) / 64 - 0.5, (ours.max(0) + 1) / 64 - 0.5
    for off, expect in (("auto", 0.0), ("90", 90.0)):  # the probe fails on the stand-in: auto falls back to 0
        args.yaw_offset = off
        uc.run_variant(U, pipe, "p3", str(prep), str(obj), frame, args)
        out = obj / "uniforge_p3"
        info = json.loads((out / "info.json").read_text())
        assert info["kind"] == "gw_render" and info["anchor_azimuth_deg"] == pytest.approx(0.0, abs=1e-6)
        assert info["yaw_offset"] == expect and info["yaw_deg"] == pytest.approx(-90.0 + expect)
        fed32, fed64 = Pipe.seen[1].coords32.numpy(), Pipe.seen[1].coords64.numpy()
        assert fed64.dtype == np.int32 and (fed64[:, 0] == 0).all()
        assert np.array_equal(fed64[:, 1:], np.load(out / "coords64_gen.npy"))
        assert np.array_equal(fed32[:, 1:], uc.coords32_from_64(fed64[:, 1:]))
        ext = (fed64[:, 1:].max(0) + 1 - fed64[:, 1:].min(0)) / 64
        assert ext.max() == pytest.approx(0.97, abs=2.5 / 64)
        z = np.load(out / "gen_gs.npz")
        p = frame.to_obj(z["xyz"])  # the stand-in mesh = the fed structure's box: back on OUR structure's box
        assert np.allclose(p.min(0), box_lo, atol=1.6 / 64) and np.allclose(p.max(0), box_hi, atol=1.6 / 64)
        assert not (out / "gen_gs_raw.npz").exists() and info["frame"] == "world"
        s_tot = uc.decompose(np.asarray(info["world_from_final"]))[0]
        assert np.allclose(z["scale"].max(), s_tot * np.sqrt(0.9998 ** 2 * 2 * (ext[0] * ext[1] + ext[1] * ext[2] + ext[0] * ext[2])
                                                           / ext.max() ** 2 / 4000), rtol=0.1)
