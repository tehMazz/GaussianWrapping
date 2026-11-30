"""CPU tests of the gen7 ReconViaGen v0.5 arm (completion/reconviagen5_complete.py): the parts that need no model.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_reconviagen5.py

Input selection, the GLB axes <-> Z-up cube round trip, the cube -> world placement of a run generated in our frame
or in the v0.2 model's own cube (rvg5_p3it: the similarity of rvg_p3it's file),
the mesh -> structure voxelisation (against dense sampling and against open3d, the authors' call), the structure of
rvg5_p3 from a pinned run's file (coords64 + yaw) and from our grids, and the local TRELLIS.2 pipeline dir.
"""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import reconviagen5_complete as r5  # noqa: E402
from frame import ObjectFrame, quat_to_mat, rot_z, voxel_centres  # noqa: E402

FRAME = ObjectFrame([1.0, -2.0, 0.5], rot_z(25.0) @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]), 3.0)


# ------------------------------------------------------------------------------------------------- inputs
def make_prep(tmp, sizes=(20, 18, 4), render=True):
    """prep dir with len(sizes) 60 x 40 views: photo green, visible mask = a size x size square, rgba red and render
    blue with a (size + 4)^2 silhouette (the object alone covers more than its visible part)."""
    v = tmp / "views"
    v.mkdir(parents=True)
    cams = []
    for i, s in enumerate(sizes):
        vis, sil = np.zeros((40, 60), np.uint8), np.zeros((40, 60), np.uint8)
        vis[5:5 + s, 5:5 + s] = 255
        sil[5:9 + s, 5:9 + s] = 255
        z, o = np.zeros((40, 60), np.uint8), np.full((40, 60), 255, np.uint8)
        if render:
            Image.fromarray(np.dstack([z, z, o, sil])).save(v / f"render_{i:02d}.png")
        Image.fromarray(np.dstack([o, z, z, sil])).save(v / f"rgba_{i:02d}.png")
        Image.fromarray(np.dstack([z, o, z])).save(v / f"photo_{i:02d}.png")
        Image.fromarray(vis).save(v / f"vis_{i:02d}.png")
        cams.append({"name": f"{i:02d}", "c2w": np.eye(4).tolist(), "K": np.eye(3).tolist(), "W": 60, "H": 40})
    (v / "cams.json").write_text(json.dumps(cams))
    return str(tmp)


def test_select_inputs_kinds(tmp_path):
    prep = make_prep(tmp_path)
    kept, dropped, kind = r5.select_inputs(prep, "rvg5_p1", min_px=64)
    assert kind == "photo_vis" and [v["name"] for v in kept] == ["00", "01"]
    assert dropped == [{"name": "02", "opaque_px": 16}]                      # 4 x 4 visible pixels: not fed
    assert kept[0]["rgba"].shape == (40, 60, 4) and kept[0]["opaque_px"] == 400
    assert tuple(kept[0]["rgba"][6, 6]) == (0, 255, 0, 255)                  # the photo inside the visible mask
    assert kept[0]["rgba"][26, 26, 3] == 0                                   # silhouette but not visible: cut
    for run in ("rvg5_p2", "rvg5_p3"):
        kept, dropped, kind = r5.select_inputs(prep, run, min_px=64)
        assert kind == "gw_render" and len(kept) == 3 and not dropped        # 8 x 8 silhouette = 64 px: kept
        assert tuple(kept[0]["rgba"][26, 26]) == (0, 0, 255, 255)            # our render, hidden part included
    assert [v["name"] for v in r5.select_inputs(prep, "rvg5_p2", max_views=2)[0]] == ["00", "01"]
    with pytest.raises(ValueError):
        r5.select_inputs(prep, "rvg_p1")


def test_select_inputs_render_missing_falls_back(tmp_path):
    prep = make_prep(tmp_path, render=False)
    kept, _, kind = r5.select_inputs(prep, "rvg5_p2", min_px=64)
    assert kind == "gw" and tuple(kept[0]["rgba"][6, 6]) == (255, 0, 0, 255)
    assert r5.select_inputs(prep, "rvg5_p1", min_px=64)[2] == "photo_vis"    # p1 never reads the renders


def app_preprocess(rgba):
    """TrellisHybridPipeline.preprocess_image for an image with real alpha (PIL / numpy part, copied to check precrop)."""
    image = Image.fromarray(np.ascontiguousarray(rgba))
    scale = min(1, 1024 / max(image.size))
    if scale < 1:
        image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
    alpha = np.array(image)[:, :, 3]
    bbox = np.argwhere(alpha > 0.8 * 255)
    bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
    center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    size = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
    out = np.array(image.crop((center[0] - size // 2, center[1] - size // 2, center[0] + size // 2,
                               center[1] + size // 2))).astype(np.float32) / 255
    return (out[:, :, :3] * out[:, :, 3:4] * 255).astype(np.uint8)


def test_precrop_keeps_the_framing_and_the_resolution():
    rng = np.random.default_rng(0)
    rgba = np.zeros((300, 400, 4), np.uint8)
    rgba[..., :3] = rng.integers(0, 255, (300, 400, 3))
    rgba[100:220, 150:230, 3] = 255                                           # a 120 x 80 object
    rgba[97:100, 150:230, 3] = 100                                            # soft rim: below the threshold
    cut = r5.precrop(rgba, margin=8)
    assert cut.shape == (136, 96, 4) and np.array_equal(cut, rgba[92:228, 142:238])
    assert np.array_equal(app_preprocess(cut), app_preprocess(rgba))          # no shrink: the very same crop
    assert r5.precrop(rgba[95:, 150:], margin=8).shape == (133, 88, 4)        # cut at the image border
    # a 1600 px photo: the app alone shrinks the object to 0.64 of its pixels, with precrop it keeps them
    big = np.zeros((1200, 1600, 4), np.uint8)
    big[300:900, 500:1100] = 255
    assert abs(app_preprocess(big).shape[0] - 384) <= 4 and app_preprocess(r5.precrop(big)).shape[0] == 598


# ------------------------------------------------------------------------------------------------- frames
def test_glb_axes_round_trip():
    q = np.random.default_rng(0).uniform(-0.5, 0.5, (50, 3))
    g = q.copy()  # o_voxel/postprocess.py to_glb: "vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]"
    g[:, 1], g[:, 2] = q[:, 2], -q[:, 1]
    assert np.allclose(r5.cube_to_glb(q), g)
    assert np.allclose(r5.glb_to_cube(g), q)
    assert np.allclose(r5.glb_to_cube([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])     # GLB +y (up) is the cube's +z
    assert np.isclose(np.linalg.det(r5.GLB_TO_CUBE), 1.0)


def box_mesh(lo, hi):
    import trimesh
    m = trimesh.creation.box(extents=np.subtract(hi, lo))
    m.apply_translation((np.add(lo, hi)) / 2)
    return m


def test_glb_to_raw_in_cube():
    import trimesh
    lo, hi = np.array([-0.2, -0.1, -0.3]), np.array([0.25, 0.15, 0.1])       # the object in the Z-up cube
    cube = box_mesh(lo, hi)
    colours = np.tile([[200, 50, 25, 255]], (len(cube.vertices), 1)).astype(np.uint8)
    glb = trimesh.Trimesh(r5.cube_to_glb(cube.vertices), cube.faces, vertex_colors=colours, process=False)
    raw = r5.glb_to_raw(glb, n=4000, seed=0)
    assert raw["up"] == [0.0, 0.0, 1.0]
    p = raw["xyz"]
    assert np.allclose(p.min(0), lo, atol=0.01) and np.allclose(p.max(0), hi, atol=0.01)
    on_face = np.isclose(p, lo, atol=1e-9) | np.isclose(p, hi, atol=1e-9)
    assert on_face.any(1).all()
    normal = quat_to_mat(raw["rotation"])[:, :, 2]                           # the surfel's thin axis
    axis = np.abs(normal).argmax(1)
    assert np.allclose(np.abs(normal[np.arange(len(p)), axis]), 1.0, atol=1e-6)
    assert on_face[np.arange(len(p)), axis].all()                            # ... is the normal of the face it lies on
    assert np.allclose(raw["rgb"], [200 / 255, 50 / 255, 25 / 255], atol=1e-6)
    assert np.allclose(raw["scale"][:, 2], 0.15 * raw["scale"][:, 0])


def test_cube_to_world_matches_frame():
    rng = np.random.default_rng(1)
    yaw = 90.0
    g = {"xyz": rng.uniform(-0.4, 0.4, (30, 3)), "scale": rng.uniform(0.01, 0.02, (30, 3)),
         "rotation": np.tile([1.0, 0, 0, 0], (30, 1)), "opacity": np.full(30, 0.9), "f_dc": rng.normal(size=(30, 3))}
    w = r5.cube_to_world(g, FRAME, yaw)
    p = g["xyz"] @ rot_z(yaw)                                                # p = Rz(yaw)^T q
    assert np.allclose(w["xyz"], FRAME.to_world(p), atol=1e-5)
    assert np.allclose(w["scale"], FRAME.scale * g["scale"], atol=1e-6)
    assert np.allclose(quat_to_mat(w["rotation"]), FRAME.R @ rot_z(yaw).T, atol=1e-6)
    # q = Rz(90) p: the generator's +y is our cube's +x
    one = r5.cube_to_world(dict(g, xyz=np.array([[0.0, 0.3, 0.0]] * 30)), FRAME, 90.0)
    assert np.allclose(one["xyz"][0], FRAME.to_world([0.3, 0.0, 0.0]), atol=1e-5)
    assert all(w[k].dtype == np.float32 for k in w)


def tilted_similarity():
    """a similarity as register.py finds them: scale 0.64, a rotation off the vertical, a shift."""
    a, b = np.radians(160.8), np.radians(9.0)
    Rx = np.array([[1.0, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return 0.636, rot_z(np.degrees(a)) @ Rx, np.array([0.02, -0.05, -0.03])


def test_cube_to_world_through_a_similarity():
    """rvg5_p3it: p_obj = s R q + t, written as reconviagen_complete.save_world writes the v0.2 two-pass runs."""
    rng = np.random.default_rng(3)
    s, R, t = tilted_similarity()
    g = {"xyz": rng.uniform(-0.45, 0.45, (40, 3)), "scale": rng.uniform(0.01, 0.02, (40, 3)),
         "rotation": np.tile([1.0, 0, 0, 0], (40, 1)), "opacity": np.full(40, 0.9), "f_dc": rng.normal(size=(40, 3))}
    w = r5.cube_to_world(g, FRAME, (s, R, t))
    assert np.allclose(w["xyz"], FRAME.to_world(s * g["xyz"] @ R.T + t), atol=1e-5)     # save_world's xyz
    assert np.allclose(w["scale"], FRAME.scale * s * g["scale"], atol=1e-6)             # save_world's scale
    assert np.allclose(quat_to_mat(w["rotation"]), FRAME.R @ R, atol=1e-6)              # Rq2w = frame.R @ R
    assert np.allclose(FRAME.to_obj(w["xyz"]), s * g["xyz"] @ R.T + t, atol=1e-5)
    # distances scale by s x the object frame's scale; the pinned case is the same function
    d_q = np.linalg.norm(g["xyz"][0] - g["xyz"][1])
    assert np.isclose(np.linalg.norm(w["xyz"][0] - w["xyz"][1]), FRAME.scale * s * d_q, rtol=1e-4)
    for yaw in (0.0, 90.0, 270.0):
        a, b = r5.cube_to_world(g, FRAME, yaw), r5.cube_to_world(g, FRAME, r5.yaw_similarity(yaw))
        assert all(np.array_equal(a[k], b[k]) for k in a)
    sy, Ry, ty = r5.yaw_similarity(90.0)
    assert sy == 1.0 and np.allclose(Ry, rot_z(90.0).T) and not ty.any()


def test_similarity_from_file(tmp_path):
    s, R, t = tilted_similarity()
    path = str(tmp_path / "gen_gs.npz")
    np.savez(path, coords64=np.array([[1, 2, 3]]), yaw=np.float64(160.8), sim_s=np.float64(s), sim_R=R, sim_t=t)
    got = r5.similarity_from_file(path)                                      # the two-pass file: sim_* win over yaw
    assert got[0] == s and np.array_equal(got[1], R) and np.array_equal(got[2], t)
    np.savez(path, coords64=np.array([[1, 2, 3]]), yaw=np.float64(270.0))    # a pinned file: our cube turned by yaw
    got = r5.similarity_from_file(path)
    assert got[0] == 1.0 and np.allclose(got[1], rot_z(270.0).T) and not got[2].any()
    np.savez(path, xyz=np.zeros((2, 3)))
    assert r5.similarity_from_file(path) is None
    for bad_R, bad_s in ((np.diag([1.0, 1.0, -1.0]), s), (2 * R, s), (R, 0.0)):  # a mirror, not a rotation, no scale
        np.savez(path, coords64=np.array([[1, 2, 3]]), yaw=0.0, sim_s=np.float64(bad_s), sim_R=bad_R, sim_t=t)
        with pytest.raises(ValueError):
            r5.similarity_from_file(path)


def test_p3it_structure_lands_on_our_voxels(tmp_path):
    """rvg_p3it's coords64 live in the model's cube; through sim_* their centres come back to our object cube."""
    from types import SimpleNamespace
    s, R, t = tilted_similarity()
    ax = [np.arange(-h, h, 0.004) for h in (0.2, 0.12, 0.16)]                 # a solid box in OUR cube, sampled densely
    blob = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)      # (4 mm steps, a model voxel is ~10 mm)
    q = (blob - t) @ R / s                                                   # q = R^T (p - t) / s: it fills the model's cube
    assert np.abs(q).max() < 0.5 and np.ptp(q, 0).max() > 1.4 * np.ptp(blob, 0).max()
    coords64 = np.unique(np.floor((q + 0.5) * 64).astype(int), axis=0)
    stray = np.array([[1, 1, 1], [62, 2, 60]])                               # two voxels far from the object
    (tmp_path / "rvg_p3it").mkdir()
    np.savez(str(tmp_path / "rvg_p3it" / "gen_gs.npz"), coords64=np.concatenate([coords64, stray]),
             yaw=np.float64(160.8), sim_s=np.float64(s), sim_R=R, sim_t=t)
    args = SimpleNamespace(out=str(tmp_path), prep=str(tmp_path), structure="", structure_it="", reg_mode="free")
    coords, sim, info = r5.p3_structure(args, FRAME, "p3it")
    assert np.array_equal(coords, coords64) and info["small_component_voxels_dropped"] == 2
    assert info["source"] == os.path.join("rvg_p3it", "gen_gs.npz") and info["yaw"] == 160.8 and info["sim_scale"] == s
    assert "model" in info["cube"] and json.dumps(info)                      # goes into rvg5.json
    centres = r5.coords_to_points(coords, 64)
    g = {"xyz": centres, "scale": np.full((len(centres), 3), 0.01), "rotation": np.tile([1.0, 0, 0, 0], (len(centres), 1)),
         "opacity": np.ones(len(centres)), "f_dc": np.zeros((len(centres), 3))}
    back = FRAME.to_obj(r5.cube_to_world(g, FRAME, sim)["xyz"])              # our object cube again
    from scipy.spatial import cKDTree
    d, _ = cKDTree(blob).query(back)
    assert d.max() <= s * np.sqrt(3) / 64 + 1e-6                             # within one voxel (of the model's cube, x s)
    assert np.allclose(back.min(0), blob.min(0), atol=s / 64 + 1e-6) and np.allclose(back.max(0), blob.max(0), atol=s / 64 + 1e-6)
    # the 32^3 structure TRELLIS.2 runs on holds every one of those voxels
    pooled = r5.coords_to_points(r5.pool_coords(coords, 64, 32), 32)
    assert all(np.abs(pooled - c).max(1).min() <= 1 / 64 + 1e-12 for c in centres[::200])
    with pytest.raises(FileNotFoundError):
        r5.p3_structure(SimpleNamespace(out=str(tmp_path / "none"), prep="", structure="", structure_it="", reg_mode="free"),
                        FRAME, "p3it")


# ---------------------------------------------------------------------------------------------- structure
def sphere(sub=3, radius=0.37, centre=(0.03, -0.05, 0.02)):
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=sub, radius=radius)
    m.apply_translation(centre)
    return m


def dense_samples(m, n=400000, seed=0):
    import trimesh
    p, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.asarray(p)


@pytest.mark.parametrize("res", [32, 64])
def test_voxelize_triangles_against_dense_sampling(res):
    m = sphere()
    c = r5.voxelize_triangles(m.vertices, m.faces, res)
    assert c.dtype == np.int32 and c.min() >= 0 and c.max() < res
    assert np.array_equal(c, np.unique(c, axis=0))                           # unique, sorted by (x, y, z)
    occ = np.zeros((res,) * 3, bool)
    occ[tuple(c.T)] = True
    s = (dense_samples(m, n=300 * res * res) + 0.5) * res                    # voxel units, ~170 samples per voxel face
    idx = np.floor(s).astype(int)
    assert occ[tuple(idx.T)].all()                                           # every surface point lies in a voxel
    # and every voxel is touched by the surface: a sample within its box grown by 0.2 voxel
    from scipy.spatial import cKDTree
    d, _ = cKDTree(s).query(c + 0.5, p=np.inf)
    assert (d <= 0.7).all()
    assert 0.9 * 4 * np.pi * (0.37 * res) ** 2 < len(c) < 2.5 * 4 * np.pi * (0.37 * res) ** 2  # a shell, not a ball


@pytest.mark.parametrize("res", [32, 64])
def test_voxelize_triangles_equals_open3d(res):
    o3d = pytest.importorskip("open3d")
    m = sphere(sub=2, radius=0.41, centre=(-0.02, 0.04, 0.01))
    om = o3d.geometry.TriangleMesh()
    om.vertices = o3d.utility.Vector3dVector(np.asarray(m.vertices, np.float64))
    om.triangles = o3d.utility.Vector3iVector(np.asarray(m.faces).astype(np.int32))
    vg = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(  # TrellisHybridPipeline._mesh_to_surface_coords
        om, voxel_size=1.0 / res, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    ref = np.array(sorted(tuple(v.grid_index) for v in vg.get_voxels()))
    assert np.array_equal(r5.voxelize_triangles(m.vertices, m.faces, res), ref)


def test_voxelize_triangles_big_and_degenerate():
    # one triangle across the whole cube in the plane z = 0.26 (voxel layer 6 of 8), cut by the grid
    v = np.array([[-2.0, -2.0, 0.26], [2.0, -2.0, 0.26], [0.0, 3.0, 0.26]])
    c = r5.voxelize_triangles(v, [[0, 1, 2]], 8, max_pairs=100)
    assert len(c) == 64 and (c[:, 2] == 6).all()
    # a sliver along x through voxel row (y 3, z 3), chunked: only that row
    v = np.array([[-0.49, -0.06, -0.06], [0.49, -0.06, -0.06], [0.49, -0.06, -0.06]])
    c = r5.voxelize_triangles(v, [[0, 1, 2], [0, 1, 2]], 8, max_pairs=3)
    assert np.array_equal(c, np.stack([np.arange(8), np.full(8, 3), np.full(8, 3)], 1))
    assert r5.voxelize_triangles(v + 5.0, [[0, 1, 2]], 8).shape == (0, 3)    # outside the cube
    assert r5.voxelize_triangles(v, np.zeros((0, 3), int), 8).shape == (0, 3)


def test_pool_coords():
    c = np.array([[0, 0, 0], [1, 1, 1], [2, 0, 63], [63, 63, 63], [62, 63, 62]])
    assert np.array_equal(r5.pool_coords(c, 64, 32), [[0, 0, 0], [1, 0, 31], [31, 31, 31]])
    assert np.array_equal(r5.pool_coords(c, 64, 64), np.unique(c, axis=0))
    assert r5.pool_coords(c, 64, 32).dtype == np.int32
    with pytest.raises(ValueError):
        r5.pool_coords(c, 64, 48)
    with pytest.raises(ValueError):
        r5.pool_coords([[0, 0, 64]], 64, 32)
    # pooled voxels hold the fine voxels' centres
    fine, coarse = r5.coords_to_points(c, 64), r5.coords_to_points(r5.pool_coords(c, 64, 32), 32)
    assert all(np.abs(coarse - f).max(1).min() <= 1 / 64 + 1e-12 for f in fine)


def test_drop_small_components():
    occ = np.zeros((64,) * 3, bool)
    occ[10:30, 10:30, 10:30] = True                                          # 8000 voxels
    occ[30, 30, 30] = True                                                   # touches the block by a corner: same component
    occ[40:46, 40:46, 40:46] = True                                          # 216 voxels = 2.7%: kept
    occ[60, 5, 5] = occ[5, 60, 61] = occ[5, 60, 62] = True                   # strays
    kept, dropped = r5.drop_small_components(np.argwhere(occ)[::-1], 64)
    assert dropped == 3 and len(kept) == 8000 + 1 + 216 and kept.dtype == np.int32
    assert np.array_equal(kept, np.unique(kept, axis=0)) and (kept == [30, 30, 30]).all(1).any()
    assert not (kept == [60, 5, 5]).all(1).any()
    one = np.argwhere(occ[:35, :35, :35])
    assert r5.drop_small_components(one, 64) == (pytest.approx(one), 0)


def test_structure_from_file(tmp_path):
    rng = np.random.default_rng(2)
    c = np.unique(rng.integers(5, 60, (300, 3)), axis=0)
    path = str(tmp_path / "gen_gs.npz")
    np.savez(path, xyz=np.zeros((4, 3)), coords64=c[::-1], yaw=np.float64(270.0))   # as trellis_complete.py writes it
    coords, yaw = r5.structure_from_file(path)
    assert yaw == 270.0 and coords.dtype == np.int32 and np.array_equal(coords, c)
    np.savez(path, coords64=np.concatenate([np.zeros((len(c), 1), int), c], 1), yaw=90.0)  # [batch, x, y, z]
    assert np.array_equal(r5.structure_from_file(path)[0], c)
    np.savez(path, xyz=np.zeros((4, 3)))                                     # a registered views-only run: no structure
    assert r5.structure_from_file(path) is None
    np.savez(path, coords64=np.array([[0, 0, 64]]), yaw=0.0)
    with pytest.raises(ValueError):
        r5.structure_from_file(path)


def test_given_structure_lands_on_our_voxels():
    """a pinned run's coords64 (generator cube, q = Rz(yaw) p) -> voxel centres -> world = our known voxels' place."""
    known_p = np.array([[0.20, 0.05, -0.10], [0.21, 0.05, -0.10], [-0.30, 0.10, 0.25]])  # our object cube
    for yaw in (0.0, 90.0, 180.0, 270.0):
        q = known_p @ rot_z(yaw).T
        coords64 = np.floor((q + 0.5) * 64).astype(int)
        centres = r5.coords_to_points(coords64, 64)
        g = {"xyz": centres, "scale": np.full((3, 3), 0.01), "rotation": np.tile([1.0, 0, 0, 0], (3, 1)),
             "opacity": np.ones(3), "f_dc": np.zeros((3, 3))}
        back = FRAME.to_obj(r5.cube_to_world(g, FRAME, yaw)["xyz"])
        assert np.abs(back - known_p).max() <= 0.5 / 64 + 1e-6               # within the voxel that held the point
        pooled = r5.coords_to_points(r5.pool_coords(coords64, 64, 32), 32)
        assert all(np.abs(pooled - c).max(1).min() <= 1 / 64 + 1e-12 for c in centres)


def test_structure_from_grids():
    res = 128
    known, free = np.zeros((res,) * 3, bool), np.zeros((res,) * 3, bool)
    known[40:44, 60, 60] = True                                              # children of 64^3 voxels (20, 30, 30), (21, 30, 30)
    known[101, 3, 7] = True                                                  # -> (50, 1, 3)
    free[:, :, 100:] = True                                                  # the top of the cube is proven empty
    grids = {"known": known, "free": free, "other": np.zeros_like(known), "outside": np.zeros_like(known)}
    grids["unknown"] = ~(known | free)
    coords, counts = r5.structure_from_grids(grids, FRAME)
    assert np.array_equal(coords, [[20, 30, 30], [21, 30, 30], [50, 1, 3]]) and counts["known_voxels"] == 3
    # generated points: one in never-observed space, one in free space, one in a known voxel, one outside the cube
    p = np.array([[-0.3, 0.2, -0.2], [0.0, 0.0, 0.4], voxel_centres(res).reshape(res, res, res, 3)[41, 60, 60],
                  [0.7, 0.0, 0.0]])
    coords, counts = r5.structure_from_grids(grids, FRAME, FRAME.to_world(p))
    new = np.floor((p[0] + 0.5) * 64).astype(int)
    assert counts == {"known_voxels": 3, "generated_voxels_in_unknown": 1}
    assert len(coords) == 4 and (coords == new).all(1).any()
    assert not (coords[:, 2] >= 50).any()                                    # nothing in the proven-empty top


# ------------------------------------------------------------------------------------------- model files
def test_t2_pipeline_dir(tmp_path):
    snap, t1, dino = tmp_path / "t2", tmp_path / "t1" / "ckpts", tmp_path / "dinov3"
    (snap / "ckpts").mkdir(parents=True)
    t1.mkdir(parents=True)
    dino.mkdir()
    models = {"sparse_structure_decoder": "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16",
              "shape_slat_decoder": "ckpts/shape_dec", "tex_slat_flow_model_1024": "ckpts/tex_flow"}
    for name in ("shape_dec", "tex_flow"):
        for ext in (".json", ".safetensors"):
            (snap / "ckpts" / (name + ext)).write_text(name + ext)
    for ext in (".json", ".safetensors"):
        (t1 / ("ss_dec_conv3d_16l8_fp16" + ext)).write_text("ss" + ext)
    cfg = {"name": "Trellis2ImageTo3DPipeline", "args": {
        "models": models, "image_cond_model": {"name": "DinoV3FeatureExtractor", "args": {"model_name": r5.DINOV3_GATED}},
        "rembg_model": {"name": "BiRefNet", "args": {"model_name": "briaai/RMBG-2.0"}}, "shape_slat_normalization": {"mean": [0.5]}}}
    (snap / "pipeline.json").write_text(json.dumps(cfg))
    out = r5.t2_pipeline_dir(str(snap), str(t1 / "ss_dec_conv3d_16l8_fp16"), str(dino), str(tmp_path / "local"))
    got = json.loads((tmp_path / "local" / "pipeline.json").read_text())
    assert got["args"]["models"] == {"sparse_structure_decoder": "ckpts/ss_dec_conv3d_16l8_fp16",
                                     "shape_slat_decoder": "ckpts/shape_dec", "tex_slat_flow_model_1024": "ckpts/tex_flow"}
    assert got["args"]["image_cond_model"]["args"]["model_name"] == str(dino)   # never the gated id
    assert got["args"]["shape_slat_normalization"] == {"mean": [0.5]} and got["name"] == cfg["name"]
    for key, rel in got["args"]["models"].items():                           # what Pipeline.from_pretrained opens
        assert os.path.exists(os.path.join(out, rel + ".json")) and os.path.exists(os.path.join(out, rel + ".safetensors"))
    assert (tmp_path / "local" / "ckpts" / "ss_dec_conv3d_16l8_fp16.json").read_text() == "ss.json"
    assert (tmp_path / "local" / "ckpts" / "tex_flow.safetensors").read_text() == "tex_flow.safetensors"
    r5.t2_pipeline_dir(str(snap), str(t1 / "ss_dec_conv3d_16l8_fp16"), str(dino), str(tmp_path / "local"))  # idempotent
    cfg["args"]["models"]["x"] = "someone/else/ckpts/x"
    (snap / "pipeline.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        r5.t2_pipeline_dir(str(snap), str(t1 / "ss_dec_conv3d_16l8_fp16"), str(dino), str(tmp_path / "local2"))


def test_settings_are_the_app_defaults():
    assert r5.SS_RES == {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}
    assert r5.SS["steps"] == r5.SLAT["steps"] == r5.SHAPE["steps"] == r5.TEX["steps"] == 12
    assert r5.SS["cfg_strength"] == 7.5 and r5.SHAPE["guidance_strength"] == 7.5 and r5.TEX["guidance_strength"] == 1.0
    assert set(r5.RUNS) == {"rvg5_p1", "rvg5_p2", "rvg5_p3", "rvg5_p3u", "rvg5_p3it"}
    assert r5.RUNS["rvg5_p3"]["structure"] == "pinned" and r5.RUNS["rvg5_p3u"]["structure"] == "union"
    assert r5.RUNS["rvg5_p3it"] == {"kind": "gw_render", "frame": "model", "structure": "p3it"}
    assert all("structure" not in r5.RUNS[r] for r in ("rvg5_p1", "rvg5_p2"))  # these two are registered
    assert [r5.RUNS[r]["frame"] for r in ("rvg5_p1", "rvg5_p2", "rvg5_p3")] == ["generator", "generator", "ours"]
