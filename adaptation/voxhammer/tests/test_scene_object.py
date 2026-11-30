#!/usr/bin/env python
"""CPU tests for adaptation/scene_object.py (no torch, no bpy). Plain asserts; run with
    OMP_NUM_THREADS=2 python adaptation/tests/test_scene_object.py
(pytest also collects the test_* functions)."""
import ast
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPT = os.path.dirname(HERE)
VH = os.path.dirname(ADAPT)
sys.path.insert(0, ADAPT)
import scene_object as so  # noqa: E402

EXAMPLE_TF = os.path.join(os.path.dirname(VH), "output/voxhammer/example/smoke_image/render/transforms.json")


def rand_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def rand_gs(rng, n=50, n_rest=0):
    return {"xyz": rng.normal(size=(n, 3)).astype(np.float32), "f_dc": rng.normal(size=(n, 3)).astype(np.float32),
            "f_rest": rng.normal(size=(n, n_rest)).astype(np.float32),
            "opacity": rng.normal(size=(n, 1)).astype(np.float32),
            "scale": rng.normal(-3, 1, size=(n, 3)).astype(np.float32),
            "rot": rng.normal(size=(n, 4)).astype(np.float32)}


def cov(g):
    R = so.quat_to_mat(g["rot"].astype(np.float64))
    S = np.exp(g["scale"].astype(np.float64))
    return R @ (S[:, :, None] ** 2 * np.eye(3)) @ np.transpose(R, (0, 2, 1))


def test_quaternions():
    rng = np.random.default_rng(0)
    for _ in range(20):
        A = rand_rot(rng)
        assert np.allclose(so.quat_to_mat(so.mat_to_quat(A)), A, atol=1e-12)
    q1, q2 = so.unit(rng.normal(size=(10, 4))), so.unit(rng.normal(size=(10, 4)))
    assert np.allclose(so.quat_to_mat(so.quat_mul(q1, q2)), so.quat_to_mat(q1) @ so.quat_to_mat(q2), atol=1e-12)


def test_similarity_points_and_matrix():
    rng = np.random.default_rng(1)
    sim = so.Similarity(rand_rot(rng), 0.37, rng.normal(size=3))
    p = rng.normal(size=(100, 3))
    pn = sim.to_N(p)
    assert np.allclose(sim.to_C(pn), p, atol=1e-12)
    ph = np.c_[p, np.ones(len(p))]
    assert np.allclose(ph @ sim.matrix.T, np.c_[pn, np.ones(len(p))], atol=1e-12)
    assert np.allclose(sim.matrix @ sim.inverse_matrix, np.eye(4), atol=1e-12)
    with tempfile.TemporaryDirectory() as d:
        json.dump(sim.to_dict(), open(os.path.join(d, "t.json"), "w"))
        s2 = so.Similarity.load(os.path.join(d, "t.json"))
        assert np.allclose(s2.matrix, sim.matrix)


def test_gaussian_similarity():
    """centres, covariances (s^2 A Sigma A^T), opacity/colour unchanged; to_N then to_C is the identity."""
    rng = np.random.default_rng(2)
    sim = so.Similarity(rand_rot(rng), 0.53, rng.normal(size=3))
    g = rand_gs(rng)
    gn = sim.gs_to_N(g)
    assert np.allclose(gn["xyz"], sim.to_N(g["xyz"]), atol=1e-5)
    A = sim.s * sim.R
    assert np.allclose(cov(gn), A @ cov(g) @ A.T, rtol=1e-4, atol=1e-9)
    assert np.array_equal(gn["opacity"], g["opacity"]) and np.array_equal(gn["f_dc"], g["f_dc"])
    gc = sim.gs_to_C(gn)
    assert np.allclose(gc["xyz"], g["xyz"], atol=1e-5)
    assert np.allclose(gc["scale"], g["scale"], atol=1e-5)
    assert np.allclose(cov(gc), cov(g), rtol=1e-4, atol=1e-9)
    # SH > 0 is refused (needs an SH rotation) unless dropped
    g3 = rand_gs(rng, n_rest=45)
    try:
        sim.gs_to_N(g3)
        raise AssertionError("expected ValueError for SH>0")
    except ValueError:
        pass
    assert sim.gs_to_N(g3, drop_sh_rest=True)["f_rest"].shape == (50, 0)


def test_voxhammer_ply_inverse():
    """Gaussian.save_ply writes xyz @ T^T and T @ R(q); load_decoded(fmt='voxhammer') undoes it."""
    rng = np.random.default_rng(3)
    gN = rand_gs(rng)
    T = so.VHPLY_FROM_N
    ply = dict(gN)
    ply["xyz"] = (gN["xyz"] @ T.T).astype(np.float32)
    ply["rot"] = np.stack([so.mat_to_quat(T @ R) for R in so.quat_to_mat(gN["rot"])]).astype(np.float32)
    sim = so.Similarity(np.eye(3), 1.0, np.zeros(3))
    with tempfile.TemporaryDirectory() as d:
        so.write_gs_ply(os.path.join(d, "p.ply"), ply)
        back, _ = so.load_decoded(os.path.join(d, "p.ply"), "voxhammer", sim)
    assert np.allclose(back["xyz"], gN["xyz"], atol=1e-5)
    assert np.allclose(cov(back), cov(gN), rtol=1e-4, atol=1e-9)


def test_inria_ply_roundtrip_and_padding():
    rng = np.random.default_rng(4)
    g = rand_gs(rng, n=30, n_rest=45)
    with tempfile.TemporaryDirectory() as d:
        so.write_gs_ply(os.path.join(d, "g.ply"), g)
        r = so.read_gs_ply(os.path.join(d, "g.ply"))
        from plyfile import PlyData
        names = [p.name for p in PlyData.read(os.path.join(d, "g.ply"))["vertex"].properties]
    assert names[:9] == ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    assert names[9:54] == [f"f_rest_{i}" for i in range(45)] and names[54:] == [
        "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    for k in g:
        assert np.array_equal(r[k], g[k]), k
    g0 = rand_gs(rng, n=5, n_rest=0)
    p = so.gs_pad_rest(g0, 45)
    assert p["f_rest"].shape == (5, 45) and not p["f_rest"].any()
    g1 = rand_gs(rng, n=5, n_rest=9)  # SH1 (3 coeffs per channel) -> SH3: channel blocks stay in place
    p1 = so.gs_pad_rest(g1, 45)["f_rest"].reshape(5, 3, 15)
    assert np.array_equal(p1[:, :, :3], g1["f_rest"].reshape(5, 3, 3)) and not p1[:, :, 3:].any()
    assert so.gs_len(so.gs_concat([g, g0])) == 35


def test_mesh_ply_roundtrip():
    rng = np.random.default_rng(5)
    V, F = rng.normal(size=(20, 3)), rng.integers(0, 20, size=(30, 3))
    with tempfile.TemporaryDirectory() as d:
        so.write_mesh_ply(os.path.join(d, "m.ply"), V, F)
        V2, F2 = so.read_mesh_ply(os.path.join(d, "m.ply"))
        import open3d as o3d  # what extract_feature.voxelize_mesh reads it with
        m = o3d.io.read_triangle_mesh(os.path.join(d, "m.ply"))
    assert np.allclose(V2, V, atol=1e-6) and np.array_equal(F2, F)
    assert np.allclose(np.asarray(m.vertices), V, atol=1e-6) and np.array_equal(np.asarray(m.triangles), F)


def _upstream_fn(path, name):
    src = open(path).read()
    node = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name][0]
    ns = {"np": np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    return ns[name]


def test_hammersley_matches_upstream():
    up = _upstream_fn(os.path.join(VH, "voxhammer/bpy_render.py"), "sphere_hammersley_sequence")
    for off in [(0, 0), (0.3, 0.7), so.upstream_offset(0)]:
        for i in range(150):
            assert np.allclose(up(i, 150, off), so.sphere_hammersley_sequence(i, 150, off), atol=0, rtol=0)


def test_transforms_match_blender_example():
    """Recover upstream's random offset from a real Blender transforms.json and regenerate all 150 cameras."""
    if not os.path.exists(EXAMPLE_TF):
        print("  (skip: no example render)")
        return
    ex = json.load(open(EXAMPLE_TF))
    M0 = np.array(ex["frames"][0]["transform_matrix"])
    loc = M0[:3, 3]
    pitch = np.arcsin(loc[2] / np.linalg.norm(loc))
    u = (1 - np.cos(pitch + np.pi / 2)) / 2  # pitch = arccos(1 - 2u) - pi/2
    off0 = (u / 2) * 150  # frame 0: u_raw = off0/150 < 0.25 -> u = 2 u_raw
    off1 = (np.arctan2(loc[1], loc[0]) / (2 * np.pi)) % 1.0  # frame 0: v = 0 + off1
    ours = so.upstream_transforms((off0, off1))
    assert set(ours) == set(ex) == {"aabb", "scale", "offset", "frames"}
    assert ours["aabb"] == ex["aabb"] and len(ours["frames"]) == len(ex["frames"]) == 150
    err = 0
    for a, b in zip(ours["frames"], ex["frames"]):
        assert set(a) == set(b) == {"file_path", "camera_angle_x", "transform_matrix"}
        assert a["file_path"] == b["file_path"] and abs(a["camera_angle_x"] - b["camera_angle_x"]) < 1e-12
        err = max(err, np.abs(np.array(a["transform_matrix"]) - np.array(b["transform_matrix"])).max())
    print(f"  max |ours - blender| over 150 c2w: {err:.2e} (offset {off0:.4f}, {off1:.4f})")
    assert err < 1e-5


def test_canonical_cameras_and_mapping():
    """extract_feature's camera use (c2w[:3,1:3] *= -1, normalized intrinsics) looks at the origin; mapping the
    camera N -> C keeps every pixel."""
    tf = so.upstream_transforms(so.upstream_offset(0))
    rng = np.random.default_rng(6)
    sim = so.Similarity(rand_rot(rng), 0.53, rng.normal(size=3) * 0.1)
    P = rng.uniform(-0.5, 0.5, size=(200, 3))
    for fr in tf["frames"][::10]:
        c2w = np.array(fr["transform_matrix"])
        c2w_cv = c2w.copy()
        c2w_cv[:3, 1:3] *= -1  # extract_feature.get_data
        assert np.allclose(c2w_cv, so.gl_to_cv(c2w))
        cam = so.pinhole(c2w_cv, fr["camera_angle_x"], so.VH_RES)
        uv, z = so.project(cam, np.zeros((1, 3)))
        assert np.allclose(uv, so.VH_RES / 2, atol=1e-9) and z[0] > 0
        uvN, zN = so.project(cam, P)
        uvC, zC = so.project(so.cam_N_to_C(sim, cam), sim.to_C(P))
        assert np.allclose(uvN, uvC, atol=1e-8) and np.allclose(zN, sim.s * zC, atol=1e-10)
        assert np.all(zN > 1.0)  # radius 2 vs the unit cube: far beyond the rasterizer's 0.2 near cull
    c2w, fov = so.cond_camera(-90)
    assert np.allclose(c2w[:3, 3], 1.8 * np.array([0, -np.cos(np.deg2rad(15)), np.sin(np.deg2rad(15))]), atol=1e-12)
    assert abs(fov - 2 * np.arctan(16 / 35)) < 1e-12


def test_gltf_axes_and_model_glb():
    """p_gltf = (x, z, -y)_N; Blender's glTF import (x, y, z)_gltf -> (x, -z, y) gives back N; trimesh keeps it."""
    rng = np.random.default_rng(7)
    VN = rng.uniform(-0.5, 0.5, size=(10, 3))
    g = VN @ so.GLTF_FROM_N.T
    assert np.allclose(g, np.c_[VN[:, 0], VN[:, 2], -VN[:, 1]])
    assert np.allclose(np.c_[g[:, 0], -g[:, 2], g[:, 1]], VN)
    F = np.array([[0, 1, 2], [2, 3, 4], [5, 6, 7], [7, 8, 9]])
    with tempfile.TemporaryDirectory() as d:
        so.write_model_glb(os.path.join(d, "m.glb"), VN, F, np.full((10, 4), 200, np.uint8))
        V2, F2 = so.load_mesh_any(os.path.join(d, "m.glb"), "glb")
    assert np.allclose(V2, VN, atol=1e-6) and np.array_equal(F2, F)


def test_similarity_from_mesh_is_normalize_scene():
    rng = np.random.default_rng(8)
    V = rng.normal(size=(500, 3)) * [3, 1, 0.5] + [10, -2, 4]
    sim = so.similarity_from_mesh(V, rand_rot(rng))
    VN = sim.to_N(V)
    ext = VN.max(0) - VN.min(0)
    assert abs(ext.max() - 1) < 1e-12 and np.allclose(VN.max(0) + VN.min(0), 0, atol=1e-12)
    sc, off = so.blender_renormalization(VN)
    assert abs(sc - 1) < 1e-6 and np.all(np.abs(off) < 1e-6)


def test_box_and_volume_rule():
    """volume_rule_voxels == upstream check_voxels_with_volume_intersection (27 samples, ratio >= 0.1) on the
    64^3 preset grid, here with an exact inside test, and == SPEC A's AABB formula."""
    lo, hi = np.array([0.1, -0.2, -0.05]), np.array([0.33, 0.07, 0.21])
    cs = so.box_corners({"lo": lo.tolist(), "hi": hi.tolist()})
    assert cs.shape == (8, 3) and np.allclose(cs.min(0), lo) and np.allclose(cs.max(0), hi)
    ours = so.volume_rule_voxels(cs)
    c = so.preset_grid64()
    d = np.stack(np.meshgrid(*[[-1 / 128, 0, 1 / 128]] * 3, indexing="ij"), -1).reshape(-1, 3)
    pts = c[:, None] + d
    spec = c[(((pts >= lo) & (pts <= hi)).all(-1).sum(1) >= 3)]
    # upstream loop, verbatim logic, restricted to the voxels near the box (others have ratio 0)
    near = c[np.all((c > lo - 0.05) & (c < hi + 0.05), axis=1)]
    sdf = lambda s: np.where(np.all((s >= lo) & (s <= hi), axis=1), 1.0, -1.0)
    ups = []
    for center in near:
        samples = np.array([center + np.array([x, y, z]) for x in np.linspace(-1 / 128, 1 / 128, 3)
                            for y in np.linspace(-1 / 128, 1 / 128, 3) for z in np.linspace(-1 / 128, 1 / 128, 3)])
        if np.mean(sdf(samples) > 0) >= 0.1:
            ups.append(center)
    key = lambda a: set(map(tuple, np.round((np.asarray(a) + 0.5) * 64 - 0.5).astype(int)))
    assert key(ours) == key(spec) == key(ups), (len(ours), len(spec), len(ups))
    # oriented box: centre/axes/half_extents and the hull inside test
    rng = np.random.default_rng(9)
    A = rand_rot(rng).T
    box = {"center": [0.1, 0.2, 0.3], "axes": A.tolist(), "half_extents": [0.2, 0.1, 0.05]}
    cs = so.box_corners(box)
    P = rng.uniform(-0.5, 0.8, size=(5000, 3))
    loc = (P - box["center"]) @ A.T
    assert np.array_equal(so.inside_hull(cs, P), np.all(np.abs(loc) <= np.array(box["half_extents"]) + 1e-9, 1))


def test_table_plane_and_axis():
    rng = np.random.default_rng(10)
    R = rand_rot(rng)  # world = R @ local, local z = up
    up = R[:, 2]
    # object: a long box (x 2, y 0.6, z 0.8) standing on a table plane at local z = 0, with a thin "tail" at -x
    body = rng.uniform([-0.5, -0.3, 0.0], [1.0, 0.3, 0.8], size=(4000, 3))
    tail = rng.uniform([-1.0, -0.1, 0.0], [-0.5, 0.1, 0.1], size=(400, 3))
    Vl = np.r_[body, tail]
    table = np.c_[rng.uniform(-3, 3, size=(20000, 2)), rng.normal(0, 0.002, 20000)]
    V, T = Vl @ R.T + 5, table @ R.T + 5
    n, d, info = so.estimate_table_plane(T, np.full((len(T), 1), 3.0), V, so.unit(up + [0.05, -0.03, 0.02]))
    assert np.degrees(np.arccos(np.clip(n @ up, -1, 1))) < 0.5, info
    assert abs(d - up @ np.array([5, 5, 5.0])) < 0.01
    # principal axis from triangles (tiny triangles at the points)
    F = np.arange(len(V) * 3).reshape(-1, 3)
    VV = np.repeat(V, 3, 0) + rng.normal(0, 1e-3, size=(len(V) * 3, 3))
    ax, skew, eig, m = so.principal_horizontal_axis(VV, F, up)
    assert abs(abs(ax @ R[:, 0]) - 1) < 0.02
    front = np.sign(skew) * ax  # the long-tail end, as estimate_transform does
    assert front @ R[:, 0] < 0, "front must point to the tail (-x)"
    Rn = so.build_rotation(up, front)
    assert np.allclose(Rn @ Rn.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(Rn) - 1) < 1e-12
    assert np.allclose(Rn[2], up) and Rn[1] @ front < -0.99


def test_mask2d_box_voxels_dilate():
    cam = so.pinhole(so.gl_to_cv(so.lookat_c2w_gl([0.0, -2.0, 0.5])), np.deg2rad(40), 256)
    corners = so.box_corners({"lo": [-0.1, -0.1, -0.1], "hi": [0.1, 0.1, 0.1]})
    b = so.mask2d_at_cam(cam, corners, None, "box")
    assert b.dtype == np.uint8 and 0.01 < (b > 0).mean() < 0.2
    # voxels filling the box: union of cube silhouettes ~ the box silhouette
    c = (np.arange(-0.1 + 1 / 128, 0.1, 1 / 64))
    vox = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    v = so.mask2d_at_cam(cam, corners, vox, "voxels")
    iou = ((b > 0) & (v > 0)).sum() / ((b > 0) | (v > 0)).sum()
    assert iou > 0.9, iou
    u = so.mask2d_at_cam(cam, corners, vox, "union")
    assert np.all(u >= b) and np.all(u >= v)
    d = so.mask2d_at_cam(cam, corners, None, "box", dilate_px=5)
    assert np.all(d >= b) and (d > 0).sum() > (b > 0).sum()
    behind = corners + np.array([0, -3.0, 0])  # all corners behind the camera (camera at y = -2 looking +y)
    assert so.box_mask2d(cam, behind) is None
    assert so.voxels_mask2d(cam, np.zeros((0, 3))).sum() == 0


def test_new_geometry_and_mesh_subset():
    src = (np.array([[32, 32, 32], [33, 32, 32]]) + 0.5) / 64 - 0.5
    pts = (np.array([[32, 32, 32], [34, 32, 32], [36, 32, 32], [10, 10, 10]]) + 0.5) / 64 - 0.5
    pts = np.vstack([pts, [[0.7, 0, 0]]])  # outside the grid: new
    assert so.new_geometry_mask(pts, src, 0).tolist() == [False, True, True, True, True]
    assert so.new_geometry_mask(pts, src, 1).tolist() == [False, False, True, True, True]
    V = np.arange(15, dtype=np.float64).reshape(5, 3)
    F = np.array([[0, 1, 2], [2, 3, 4], [0, 3, 4]])
    V2, F2 = so.mesh_subset(V, F, np.array([False, True, False]))
    assert np.allclose(V2[F2], V[F[1:2]]) and len(V2) == 3
    Vc, Fc = so.mesh_concat([(V, F), (V2, F2)])
    assert np.allclose(Vc[Fc], np.concatenate([V[F], V2[F2]]))


def test_edit_presets():
    import shlex
    import subprocess
    for name in ("plow", "claw", None):
        p = so.load_edit_preset(name)
        assert os.path.isfile(p["box"]) and p["prompt"] and p["mask2d"] in so.MASK2D_MODES
        env = dict(shlex.split(line)[0].split("=", 1) for line in so.preset_shell(p).splitlines())
        assert env["PROMPT"] == p["prompt"] and env["EDIT"] == p["name"]
    assert so.load_edit_preset()["name"] == "plow"
    assert so.load_edit_preset("claw")["prompt"] == "a large mechanical claw grabber"
    try:
        so.load_edit_preset("nope")
        raise AssertionError("unknown preset accepted")
    except KeyError:
        pass
    # the shell output survives bash eval (quotes, spaces)
    out = subprocess.run(["bash", "-c", 'eval "$1"; printf "%s|%s" "$PROMPT" "$CLIP_TEXT"', "_",
                          so.preset_shell(so.load_edit_preset("plow"))], capture_output=True, text=True, check=True)
    assert out.stdout == "a wide flat snow plow blade|a yellow LEGO bulldozer with a wide flat snow plow blade"


def test_mean_tree_and_clip_report():
    m = so.mean_tree([{"a": 1.0, "n": "x", "b": {"c": 2.0, "d": float("nan")}, "f": True},
                      {"a": 3.0, "n": "y", "b": {"c": 4.0, "d": 1.0}, "f": False}])
    assert m == {"a": 2.0, "b": {"c": 3.0, "d": 1.0}}
    rng = np.random.default_rng(0)
    T = so.unit(rng.normal(size=(3, 8)))
    E_o = so.unit(rng.normal(size=(5, 8)))
    E_e = so.unit(E_o + 3 * (T[1] - T[2]))  # moved toward clip_text, away from source_text
    r = so.clip_report(E_o, E_e, T, ["prompt", "clip_text", "source_text"])
    assert r["directional_clip_text_vs_source"] > 0.5
    assert r["edited_minus_original"]["clip_text"] > 0 > r["edited_minus_original"]["source_text"]


def main():
    tests =[(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for k, f in tests:
        f()
        print(f"ok  {k}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
