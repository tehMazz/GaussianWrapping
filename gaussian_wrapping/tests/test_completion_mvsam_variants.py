"""CPU tests of the MV-SAM3D arms of the gen7 study (completion/mvsam3d_variants.py): no model is loaded.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_mvsam_variants.py
"""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import gen_io  # noqa: E402
import mvsam3d_variants as mc  # noqa: E402
from frame import quat_to_mat  # noqa: E402

H, W, N = 40, 60, 4
F = 50.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
PLANE_N, PLANE_D = np.array([0.1, -0.2, 1.0]), 6.0  # world plane n . X = d, in front of every camera


def _rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else q[:, ::-1]


def _small_rot(rng, deg=10.0):
    a = rng.normal(size=3)
    a = a / np.linalg.norm(a) * np.radians(deg) * rng.uniform(0.3, 1.0)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.linalg.norm(a)
    return np.eye(3) + np.sin(th) / th * k + (1 - np.cos(th)) / th ** 2 * k @ k


def _c2w(rng):
    """Cameras near the origin looking along +z with a small tilt (the plane is in front of all of them)."""
    out = []
    for _ in range(N):
        T = np.eye(4)
        T[:3, :3] = _small_rot(rng)
        T[:3, 3] = rng.uniform(-0.5, 0.5, 3)
        out.append(T)
    return np.stack(out)


def _plane_depth(c2w):
    """z-depth of the world plane at every pixel centre (u + 0.5, v + 0.5)."""
    v, u = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    ray = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones_like(u)], -1) @ c2w[:3, :3].T  # world, per unit z
    return ((PLANE_D - PLANE_N @ c2w[:3, 3]) / (ray @ PLANE_N)).astype(np.float32)


def _mask(x0, x1, y0=5, y1=35):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


@pytest.fixture
def prep(tmp_path):
    rng = np.random.default_rng(0)
    v = tmp_path / "views"
    v.mkdir()
    c2w = _c2w(rng)
    cams = [{"name": f"{i:02d}", "c2w": c2w[i].tolist(), "K": K.tolist(), "W": W, "H": H} for i in range(N)]
    (v / "cams.json").write_text(json.dumps(cams))
    for i in range(N):
        n = f"{i:02d}"
        Image.fromarray(np.full((H, W, 3), 10 + i, np.uint8)).save(v / f"photo_{n}.png")
        Image.fromarray(np.where(_mask(10, 30), 255, 0).astype(np.uint8)).save(v / f"vis_{n}.png")
        alpha = np.where(_mask(12, 48), 255, 0).astype(np.uint8)
        rgb = np.where(alpha[..., None] > 0, 90 + i, 0).astype(np.uint8).repeat(3, -1)  # black where alpha is 0
        Image.fromarray(np.dstack([rgb, alpha])).save(v / f"render_{n}.png")
        depth = _plane_depth(c2w[i])
        depth[:3] = 0.0  # no surface in the top rows
        np.save(v / f"depth_{n}.npy", depth)
        rdepth = np.where(_mask(12, 48), depth - 1.0, 0.0).astype(np.float32)  # the object alone: 1 unit nearer
        rdepth[:, 40:] = 0.0
        np.save(v / f"rdepth_{n}.npy", rdepth)
    return str(tmp_path)


# ------------------------------------------------------------------------------------------------- inputs
def test_variant_view_images_and_masks(prep):
    rgb, mask = mc.variant_view(prep, "01", "p1")
    assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8 and (rgb == 11).all()  # the photo, untouched
    assert mask.dtype == bool and (mask == _mask(10, 30)).all()
    for v in ("p2", "p3"):
        rgb, mask = mc.variant_view(prep, "01", v)
        assert (mask == _mask(12, 48)).all()
        assert (rgb[mask] == 91).all() and (rgb[~mask] == 255).all()  # white where the alpha is off
    with pytest.raises(ValueError):
        mc.variant_view(prep, "01", "p9")
    os.remove(os.path.join(prep, "views", "render_02.png"))
    with pytest.raises(FileNotFoundError, match="completion_extra_views"):
        mc.variant_view(prep, "02", "p2")


def test_write_inputs_layout(prep, tmp_path):
    views = [mc.variant_view(prep, f"{i:02d}", "p2") for i in range(N)]
    inputs = str(tmp_path / "run" / "inputs")
    files = mc.write_inputs(inputs, views)
    assert sorted(os.listdir(inputs)) == ["images", "object"]
    assert sorted(os.listdir(os.path.join(inputs, "images"))) == [f"{j}.png" for j in range(N)]
    assert sorted(os.listdir(os.path.join(inputs, "object"))) == [f"{j}.png" for j in range(N)]
    assert files == [os.path.join(inputs, "images", f"{j}.png") for j in range(N)] and all(os.path.isabs(f) for f in files)
    for j, (rgb, mask) in enumerate(views):
        img = Image.open(files[j])
        assert img.mode == "RGB" and (np.asarray(img) == rgb).all()
        obj = Image.open(os.path.join(inputs, "object", f"{j}.png"))
        assert obj.mode == "RGBA"  # load_mask_from_rgba takes alpha > 0 of an RGBA file
        a = np.asarray(obj)
        assert ((a[..., 3] > 0) == mask).all() and set(np.unique(a[..., 3])) == {0, 255} and (a[..., :3] == rgb).all()
    with pytest.raises(ValueError, match="empty object mask"):
        mc.write_inputs(str(tmp_path / "bad"), [(views[0][0], np.zeros((H, W), bool))])


def test_relative_w2c_is_view0_frame():
    rng = np.random.default_rng(1)
    c2w = _c2w(rng)
    c2w[:, :3, :3] = np.stack([_rot(rng) for _ in range(N)])
    E = mc.relative_w2c(c2w)
    assert E.shape == (N, 4, 4) and np.allclose(E[0], np.eye(4), atol=1e-12)
    p0 = np.append(rng.normal(size=3), 1.0)  # a point in view 0's camera
    world = c2w[0] @ p0
    for i in range(N):
        assert np.allclose(E[i] @ p0, np.linalg.inv(c2w[i]) @ world, atol=1e-10)
        assert np.allclose(E[i][:3, :3] @ E[i][:3, :3].T, np.eye(3), atol=1e-10)


def test_depth_to_pointmap_frame_and_nan():
    rng = np.random.default_rng(2)
    depth = rng.uniform(1.0, 5.0, (H, W)).astype(np.float32)
    depth[0, :5], depth[7, 9], depth[8, 9] = 0.0, np.nan, -1.0
    Kc = np.array([[55.0, 0, 31.0], [0, 45.0, 18.5], [0, 0, 1.0]])
    pm = mc.depth_to_pointmap(depth, Kc)
    assert pm.shape == (3, H, W) and pm.dtype == np.float32
    bad = ~(np.isfinite(depth) & (depth > 0))
    assert bad.sum() == 7 and np.isnan(pm[:, bad]).all() and np.isfinite(pm[:, ~bad]).all()
    assert np.allclose(pm[2][~bad], depth[~bad])  # z forward = the depth
    uv = np.einsum("ij,jhw->ihw", Kc, pm.astype(np.float64)) / pm[2]  # OpenCV projection gives the pixel centre back
    v, u = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    assert np.allclose(uv[0][~bad], u[~bad], atol=1e-3) and np.allclose(uv[1][~bad], v[~bad], atol=1e-3)
    assert pm[0, 20, W - 1] > 0 > pm[0, 20, 0] and pm[1, H - 1, 30] > 0 > pm[1, 0, 30]  # x right, y down


def test_p3_depth_modes(prep):
    mask = _mask(12, 48)
    raw = np.load(os.path.join(prep, "views", "depth_00.npy"))
    scene = mc.p3_depth(prep, "00", mask, "scene")
    assert (scene == raw).all() and (scene[:3] == 0).all() and (scene[3:] > 0).all()  # the full frame
    obj = mc.p3_depth(prep, "00", mask, "object")
    assert (obj[~mask] == 0).all() and (obj[mask] == raw[mask]).all()
    both = mc.p3_depth(prep, "00", mask, "scene_obj")
    own = mask & (np.arange(W)[None] < 40)  # where rdepth exists
    assert np.allclose(both[own], raw[own] - 1.0) and (both[~own] == raw[~own]).all()
    os.remove(os.path.join(prep, "views", "rdepth_00.npy"))
    assert (mc.p3_depth(prep, "00", mask, "scene_obj") == raw).all()  # no rdepth: the scene depth
    with pytest.raises(ValueError):
        mc.p3_depth(prep, "00", mask, "nope")
    with pytest.raises(ValueError, match="differ"):
        mc.p3_depth(prep, "00", mask[:, :-1], "scene")


def test_p3_npz_layout_frames_and_nan(prep, tmp_path):
    cams = mc.load_cams(prep)
    run = str(tmp_path / "run")
    res = mc.prepare_variant(prep, run, "p3", cams, "scene")
    assert res["dropped"] == [] and [c["name"] for c in res["cams"]] == [f"{i:02d}" for i in range(N)]
    assert sorted(os.listdir(os.path.join(run, "inputs"))) == ["da3_output.npz", "images", "object"]
    z = np.load(res["da3"])
    assert {"pointmaps_sam3d", "extrinsics", "intrinsics", "image_files", "depth", "process_res"} <= set(z.files)
    pm, E = z["pointmaps_sam3d"], z["extrinsics"]
    assert pm.shape == (N, 3, H, W) and pm.dtype == np.float32  # the image size: compute_pointmap does not resize
    assert E.shape == (N, 3, 4) and E.dtype == np.float32 and z["intrinsics"].shape == (N, 3, 3)
    assert np.allclose(z["intrinsics"], K) and z["depth"].shape == (N, H, W)
    # run_inference_weighted matches the pointmaps to the images by file stem, in the loader's numeric order
    stems = [os.path.splitext(os.path.basename(str(f)))[0] for f in z["image_files"]]
    assert stems == [str(j) for j in range(N)]
    assert stems == sorted((os.path.splitext(f)[0] for f in os.listdir(os.path.join(run, "inputs", "images"))), key=int)
    # NaN exactly where our depth is 0 (the top rows), finite on the whole rest of the frame, mask or not
    assert np.isnan(pm[:, :, :3]).all() and np.isfinite(pm[:, :, 3:]).all()
    assert res["geometry"]["mask_pixels_with_depth"] == [1.0] * N
    assert np.allclose(E[0], np.eye(4)[:3], atol=1e-6)  # view 0 is the world
    c2w = np.array([c["c2w"] for c in cams])
    n0 = PLANE_N @ c2w[0][:3, :3]  # the world plane in view 0's camera: n0 . x = d0
    d0 = PLANE_D - PLANE_N @ c2w[0][:3, 3]
    for i in range(N):
        p = pm[i, :, 3:].reshape(3, -1).T.astype(np.float64)  # OpenCV camera i
        world = p @ c2w[i][:3, :3].T + c2w[i][:3, 3]
        assert np.allclose(world @ PLANE_N, PLANE_D, atol=2e-4)  # our camera's back-projection lies on the surface
        Ei = np.vstack([E[i].astype(np.float64), [0, 0, 0, 1]])
        in0 = (p - Ei[:3, 3]) @ Ei[:3, :3]  # inverse of the stored w2c: camera i -> view 0's frame
        assert np.allclose(in0 @ n0, d0, atol=2e-4)


def test_p3_default_depth_and_mask_without_depth(prep, tmp_path):
    cams = mc.load_cams(prep)
    res = mc.prepare_variant(prep, str(tmp_path / "a"), "p3", cams)  # scene_obj
    pm = np.load(res["da3"])["pointmaps_sam3d"]
    raw = np.load(os.path.join(prep, "views", "depth_01.npy"))
    assert np.allclose(pm[1, 2, 20, 20], raw[20, 20] - 1.0) and np.allclose(pm[1, 2, 20, 45], raw[20, 45])  # in the mask
    assert np.allclose(pm[1, 2, 20, 5], raw[20, 5])  # outside the mask: the scene
    res = mc.prepare_variant(prep, str(tmp_path / "b"), "p3", cams, "object")
    pm = np.load(res["da3"])["pointmaps_sam3d"]
    assert np.isnan(pm[:, :, ~_mask(12, 48)]).all() and np.isfinite(pm[:, :, _mask(12, 48)]).all()
    np.save(os.path.join(prep, "views", "depth_02.npy"), np.zeros((H, W), np.float32))
    os.remove(os.path.join(prep, "views", "rdepth_02.npy"))
    with pytest.raises(ValueError, match="view 2: no valid depth"):
        mc.prepare_variant(prep, str(tmp_path / "c"), "p3", cams, "scene")


def test_prepare_p1_p2_and_small_masks(prep, tmp_path):
    cams = mc.load_cams(prep)
    for v, grey, mask in (("p1", 10, _mask(10, 30)), ("p2", 90, _mask(12, 48))):
        run = str(tmp_path / v)
        res = mc.prepare_variant(prep, run, v, cams)
        assert not os.path.exists(res["da3"]) and "geometry" not in res  # Depth-Anything-3 writes it on the GPU
        a = np.asarray(Image.open(os.path.join(run, "inputs", "object", "3.png")))
        assert ((a[..., 3] > 0) == mask).all() and (a[..., :3][mask] == grey + 3).all()
        assert res["c2w"].shape == (N, 4, 4) and res["K"].shape == (N, 3, 3) and len(res["files"]) == N
    # view 00 sees 9 px of the object: left out, view 01 becomes the reference (file 0.png)
    tiny = np.zeros((H, W), np.uint8)
    tiny[10:13, 10:13] = 255
    Image.fromarray(tiny).save(os.path.join(prep, "views", "vis_00.png"))
    res = mc.prepare_variant(prep, str(tmp_path / "drop"), "p1", cams)
    assert res["dropped"] == ["00"] and [c["name"] for c in res["cams"]] == ["01", "02", "03"]
    assert (np.asarray(Image.open(res["files"][0])) == 11).all() and len(res["files"]) == 3
    assert np.allclose(res["c2w"][0], cams[1]["c2w"])
    assert mc.prepare_variant(prep, str(tmp_path / "keep"), "p1", cams, min_mask_px=1)["dropped"] == []
    with pytest.raises(ValueError, match="needs 2"):
        mc.prepare_variant(prep, str(tmp_path / "none"), "p1", cams, min_mask_px=10 ** 6)


# ------------------------------------------------------------------------------------------------- outputs
def _pose(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    c2w0 = np.eye(4)
    c2w0[:3, :3], c2w0[:3, 3] = _rot(rng), rng.normal(size=3)
    return q, rng.normal(size=3), 0.37, c2w0


def _canonical(rng, n=200):
    q = rng.normal(size=(n, 4))
    return {"xyz": rng.uniform(-0.5, 0.5, (n, 3)), "scale": np.exp(rng.normal(-4, 0.5, (n, 3))), "rotation": 3.0 * q,
            "opacity": rng.uniform(0, 1, n), "f_dc": rng.normal(size=(n, 3))}


def test_world_mapping_matches_the_pose_chain():
    """gen_object.py's chain, step by step: PyTorch3D Transform3d (row vectors: x_cam = s x R + t), the flip to the
    OpenCV camera (-x, -y, z), then view 0's c2w."""
    rng = np.random.default_rng(3)
    q, trans, s, c2w0 = _pose(rng)
    can = _canonical(rng)
    sc, M, t = mc.pose_similarity(q[None], trans[None], np.full((1, 3), s), c2w0)
    assert sc == pytest.approx(s) and np.allclose(M @ M.T, np.eye(3), atol=1e-12) and np.linalg.det(M) == pytest.approx(1)
    world = mc.world_gaussians(can, sc, M, t)
    assert all(world[k].dtype == np.float32 for k in mc.WORLD_KEYS) and set(world) == set(mc.WORLD_KEYS)
    R = quat_to_mat(q[None])[0]
    cam_p3d = s * can["xyz"] @ R + trans
    cam_cv = cam_p3d * np.array([-1.0, -1.0, 1.0])
    expect = cam_cv @ c2w0[:3, :3].T + c2w0[:3, 3]
    assert np.allclose(world["xyz"], expect, atol=1e-5)
    assert np.allclose(mc.similarity_matrix(sc, M, t) @ np.append(can["xyz"][0], 1), np.append(expect[0], 1), atol=1e-9)
    # the Gaussians' covariances follow the same similarity: Sigma_world = (s M) Sigma (s M)^T
    assert np.allclose(np.linalg.norm(world["rotation"], axis=1), 1.0, atol=1e-6)
    assert np.allclose(world["scale"], s * can["scale"], rtol=1e-6)

    def cov(rot, scale):
        Rg = quat_to_mat(rot)
        return np.einsum("nij,nj,nkj->nik", Rg, np.asarray(scale, np.float64) ** 2, Rg)
    want = np.einsum("ij,njk,lk->nil", s * M, cov(can["rotation"], can["scale"]), s * M)
    got = cov(world["rotation"], world["scale"])
    assert np.allclose(got, want, rtol=1e-4, atol=1e-12)
    assert np.allclose(world["opacity"], can["opacity"], atol=1e-7) and np.allclose(world["f_dc"], can["f_dc"], atol=1e-6)


def test_world_mapping_identity_and_errors():
    can = _canonical(np.random.default_rng(4), 20)
    # identity pose, identity camera: only the PyTorch3D -> OpenCV flip (a half turn about z) is left
    s, M, t = mc.pose_similarity([1, 0, 0, 0], [0, 0, 0], [1, 1, 1], np.eye(4))
    assert s == 1.0 and np.allclose(M, np.diag([-1, -1, 1])) and np.allclose(t, 0)
    world = mc.world_gaussians(can, s, M, t)
    assert np.allclose(world["xyz"], can["xyz"] * [-1, -1, 1], atol=1e-6)
    # a point 2 in front of view 0 (PyTorch3D z forward) ends 2 along the camera's viewing direction
    c2w0 = np.eye(4)
    c2w0[:3, :3] = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])  # the camera looks along world +x
    c2w0[:3, 3] = [5, 6, 7]
    s, M, t = mc.pose_similarity([1, 0, 0, 0], [0, 0, 2], [3, 3, 3], c2w0)
    assert np.allclose(t, [7, 6, 7]) and s == 3.0
    with pytest.raises(ValueError, match="anisotropic"):
        mc.pose_similarity([1, 0, 0, 0], [0, 0, 0], [1, 1, 2], np.eye(4))
    bad = np.eye(4)
    bad[:3, :3] *= 2
    with pytest.raises(ValueError, match="rigid"):
        mc.pose_similarity([1, 0, 0, 0], [0, 0, 0], [1, 1, 1], bad)


def test_finite_only():
    can = _canonical(np.random.default_rng(5), 10)
    can["xyz"][1, 0], can["scale"][2, 1], can["rotation"][3], can["opacity"][4] = np.nan, 0.0, 0.0, np.inf
    out, bad = mc.finite_only(can)
    assert bad == 4 and len(out["xyz"]) == 6 and all(len(out[k]) == 6 for k in mc.WORLD_KEYS)
    assert np.allclose(out["xyz"], can["xyz"][[0, 5, 6, 7, 8, 9]])


def test_centres_in_mask():
    c2w = np.eye(4)
    xyz = np.array([[0, 0, 5.0], [0.5, 0, 5.0], [0, 0, -5.0], [100, 0, 5.0]])  # centre, right of it, behind, off-image
    mask = np.zeros((H, W), bool)
    mask[H // 2, W // 2] = True  # the principal point's pixel
    assert mc.centres_in_mask(xyz, c2w, K, mask) == pytest.approx(0.25)
    mask[H // 2, W // 2 + 5] = True  # 0.5 / 5 * 50 px = 5 px to the right
    assert mc.centres_in_mask(xyz, c2w, K, mask) == pytest.approx(0.5)
    assert mc.centres_in_mask(xyz, c2w, K, np.ones((H, W), bool)) == pytest.approx(0.5)


def _write_work(run, can, q, trans, s):
    plyfile = pytest.importorskip("plyfile")
    work = os.path.join(run, "work")
    os.makedirs(work)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]  # GaussianModel.save_ply's attributes
    n = len(can["xyz"])
    cols = np.concatenate([can["xyz"], np.zeros((n, 3)), can["f_dc"], np.log(can["opacity"] / (1 - can["opacity"]))[:, None],
                           np.log(can["scale"]), can["rotation"]], 1)
    el = np.empty(n, dtype=[(a, "f4") for a in names])
    el[:] = list(map(tuple, cols))
    plyfile.PlyData([plyfile.PlyElement.describe(el, "vertex")]).write(os.path.join(work, "result.ply"))
    np.savez(os.path.join(work, "params.npz"), rotation=q[None].astype(np.float32), translation=trans[None].astype(np.float32),
             scale=np.full((1, 3), s, np.float32), pointmap_scale=np.full((1, 3), 2.0, np.float32),
             pointmap_shift=np.zeros((1, 3), np.float32), coords=np.zeros((5, 4), np.int32))


def test_export_variant_files(prep, tmp_path):
    rng = np.random.default_rng(6)
    cams = mc.load_cams(prep)
    can = _canonical(rng, 300)
    can["opacity"] = np.clip(can["opacity"], 0.05, 0.95)
    q = np.array([1.0, 0, 0, 0])
    trans, s = np.array([0.0, 0.0, 5.0]), 0.5  # a cube of side 0.5, 5 in front of view 0
    run, reg = mc.run_dirs(str(tmp_path / "out"), "p1", "_t")
    assert os.path.basename(run) == "mvsam_p1_t" and os.path.basename(reg) == "mvsam_p1_treg"
    mc.clean_run(run, reg)
    _write_work(run, can, q, trans, s)
    masks = [np.ones((H, W), bool)] + [np.zeros((H, W), bool)] * (N - 1)
    world_info, raw_info = mc.export_variant(run, reg, cams, masks, "z")
    g = np.load(os.path.join(run, "gen_gs.npz"))
    assert set(g.files) == set(mc.WORLD_KEYS) and all(g[k].dtype == np.float32 for k in g.files)
    assert g["xyz"].shape == (300, 3) and g["scale"].shape == (300, 3) and g["rotation"].shape == (300, 4)
    assert g["opacity"].shape == (300,) and g["f_dc"].shape == (300, 3)
    assert g["opacity"].min() >= 0 and g["opacity"].max() <= 1 and (g["scale"] > 0).all()  # activated
    assert np.allclose(g["opacity"], can["opacity"], atol=1e-5) and np.allclose(g["scale"], s * can["scale"], rtol=1e-4)
    assert np.allclose(g["f_dc"], can["f_dc"], atol=1e-5)  # raw SH0, untouched
    c2w0 = np.array(cams[0]["c2w"])
    expect = (s * can["xyz"] + trans) * [-1, -1, 1] @ c2w0[:3, :3].T + c2w0[:3, 3]
    assert np.allclose(g["xyz"], expect, atol=1e-4)
    assert world_info["centres_in_mask"][0] == 1.0 and world_info["centres_in_mask"][1:] == [0.0] * (N - 1)
    assert world_info["gaussians"] == 300 and world_info["gaussians_dropped_non_finite"] == 0
    T = np.array(world_info["normalisation"]["world_from_canonical"])
    assert np.allclose(T[:3, :3] @ can["xyz"][7] + T[:3, 3], expect[7], atol=1e-5)
    assert world_info["normalisation"]["pointmap_scale"] == [2.0, 2.0, 2.0]
    json.dumps([world_info, raw_info])  # both go into info.json
    raw = gen_io.load_raw(os.path.join(reg, "gen_gs_raw.npz"))  # the canonical frame, for register.py
    assert np.allclose(raw["xyz"], can["xyz"], atol=1e-6) and np.allclose(raw["scale"], can["scale"], rtol=1e-4)
    assert np.allclose(raw["up"], [0, 0, 1]) and "cam_c2w" not in raw
    assert np.allclose(np.linalg.norm(raw["rotation"], axis=1), 1, atol=1e-6)
    mc.export_variant(run, reg, cams, masks, "none")
    assert "up" not in gen_io.load_raw(os.path.join(reg, "gen_gs_raw.npz"))


def test_clean_run_removes_stale_results(tmp_path):
    run, reg = mc.run_dirs(str(tmp_path), "p3")
    assert (os.path.basename(run), os.path.basename(reg)) == ("mvsam_p3", "mvsam_p3reg")
    for d, f in ((run, "gen_gs.npz"), (run, "failed.json"), (reg, "gen_gs_raw.npz"), (reg, "info.json")):
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, f), "w").close()
    os.makedirs(os.path.join(run, "work", "x"))
    os.makedirs(os.path.join(run, "inputs"))
    mc.clean_run(run, reg)
    assert os.listdir(run) == [] and os.listdir(reg) == []


def test_link_workdir(tmp_path):
    root = tmp_path / "repo"
    for d in ("checkpoints", "notebook", "scripts", "sam3d_objects", "visualization", "da3_outputs", "__pycache__", ".git"):
        (root / d).mkdir(parents=True)
    (root / "run_inference_weighted.py").write_text("x = 1\n")
    work = mc.link_workdir(str(root), str(tmp_path / "cwd"))
    assert sorted(os.listdir(work)) == ["checkpoints", "notebook", "run_inference_weighted.py", "sam3d_objects", "scripts"]
    assert all(os.path.islink(os.path.join(work, n)) for n in os.listdir(work))
    assert os.path.realpath(os.path.join(work, "checkpoints")) == os.path.realpath(str(root / "checkpoints"))
    mc.link_workdir(str(root), work)  # idempotent
    (tmp_path / "bare").mkdir()
    with pytest.raises(FileNotFoundError):
        mc.link_workdir(str(tmp_path / "bare"), str(tmp_path / "cwd2"))
