"""CPU tests of the gen7 MV-SAM3D adapter (completion/mvsam3d_complete.py): prepare, pointmaps, poses, inversion.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_mvsam3d.py
"""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import mvsam3d_complete as mv  # noqa: E402
from frame import ObjectFrame, mat_to_quat, quat_to_mat, rot_z  # noqa: E402

W, H, F = 64, 48, 60.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
CENTRE = np.array([1.0, -2.0, 5.0])


def look_at(eye, target, up=(0, 0, 1.0)):
    """OpenCV c2w (x right, y down, z forward) looking from eye at target."""
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    c2w[:3, 3] = eye
    return c2w


def cams(n=4, dist=4.0):
    return np.stack([look_at(CENTRE + dist * (1 + 0.1 * j) * np.array([np.cos(a), np.sin(a), 0.3]), CENTRE)
                     for j, a in enumerate(np.linspace(0, 1.5, n))])


def make_prep(tmp_path, n=4, render=True, rdepth=True):
    """synthetic prep dir: a disc of the object per view, a 'photo' with a coloured background."""
    prep = tmp_path / "prep"
    (prep / "views").mkdir(parents=True)
    frame = ObjectFrame(CENTRE, rot_z(20.0), 2.0)
    json.dump(dict(frame.to_dict(), sphere_centre=CENTRE.tolist(), sphere_radius=0.9), open(prep / "object.json", "w"))
    c2w = cams(n)
    yy, xx = np.mgrid[:H, :W]
    meta = []
    for j in range(n):
        name = f"{j:02d}"
        sil = (xx - W / 2 - j) ** 2 + (yy - H / 2) ** 2 < 12 ** 2   # the object alone
        occ = sil & (xx > W / 2 + 6)                                 # its right part is hidden by another object
        vis = sil & ~occ
        photo = np.zeros((H, W, 3), np.uint8)
        photo[...] = (10 + j, 60, 200)
        photo[vis] = (200, 100 + j, 50)
        photo[occ] = (5, 5, 5)                                       # the occluder's pixels
        obj_rgb = np.full((H, W, 3), 77, np.uint8)                   # junk outside the alpha: must not leak
        obj_rgb[sil] = (190, 110, 40)
        alpha = (sil * 255).astype(np.uint8)
        v = prep / "views"
        Image.fromarray(photo).save(v / f"photo_{name}.png")
        Image.fromarray((vis * 255).astype(np.uint8)).save(v / f"vis_{name}.png")
        Image.fromarray((occ * 255).astype(np.uint8)).save(v / f"occ_{name}.png")
        Image.fromarray(np.dstack([np.where(vis[..., None], photo, obj_rgb), alpha])).save(v / f"rgba_{name}.png")
        if render:
            Image.fromarray(np.dstack([obj_rgb, alpha])).save(v / f"render_{name}.png")
        d_obj = np.where(sil, 4.0 + 0.01 * xx, 0.0).astype(np.float32)
        if rdepth:
            np.save(v / f"rdepth_{name}.npy", d_obj)
        np.save(v / f"depth_{name}.npy", np.where(occ, 2.0, np.where(sil, d_obj, 9.0)).astype(np.float32))
        meta.append({"name": name, "image_name": f"img{j}", "c2w": c2w[j].tolist(), "K": K.tolist(), "W": W, "H": H})
    json.dump(meta, open(prep / "views" / "cams.json", "w"))
    return str(prep), c2w


def test_parse_run():
    assert mv.parse_run("mvsam_p1") == ("p1", None)
    assert mv.parse_run("mvsam_p3i") == ("p3", "blend")
    assert mv.parse_run("mvsam_p3is") == ("p3", "sdedit")
    assert mv.parse_run("mvsam_p2_seed1") == ("p2", None)
    assert mv.parse_run("mvsam_p3i_t07") == ("p3", "blend")
    assert mv.parse_run("mvsam_p3s") == ("p3s", None) and mv.parse_run("mvsam_p3si") == ("p3s", "blend")
    assert mv.parse_run("mvsam2_p1") == ("p1", None) and mv.parse_run("mvsam2_p3is") == ("p3", "sdedit")
    assert mv.parse_run("mvsam_p3ie") == ("p3", "blend_empty")
    for bad in ("mvsam_p4", "rvg_p1", "mvsam_p1x", "mvsam3_p1", "mvsam_p1reg"):
        with pytest.raises(ValueError):
            mv.parse_run(bad)


def test_norm_round_trip():
    c2w = cams(5)
    norm = mv.Norm.from_cams(c2w, CENTRE)
    n = norm.cams(c2w)
    assert np.allclose(n[:, :3, 3].mean(0), 0, atol=1e-12)                       # mean camera at the origin
    assert np.isclose(np.median(np.linalg.norm(n[:, :3, 3] - norm.apply(CENTRE), axis=1)), 1.0)
    assert np.allclose(n[:, :3, :3], c2w[:, :3, :3]) and np.allclose(c2w[0], cams(5)[0])  # no rotation, input untouched
    x = np.random.default_rng(0).normal(size=(20, 3))
    assert np.allclose(norm.invert(norm.apply(x)), x)
    M = norm.world_from_norm()
    assert np.allclose(norm.apply(x) @ M[:3, :3].T + M[:3, 3], x)
    again = mv.Norm(**{k: norm.to_dict()[k] for k in ("centre", "scale")})
    assert np.allclose(again.apply(x), norm.apply(x))


def test_prepare_p1_layout(tmp_path):
    prep, c2w = make_prep(tmp_path)
    run = str(tmp_path / "mvsam_p1")
    info = mv.prepare(prep, "p1", run)
    unit = os.path.join(run, "inputs")
    assert sorted(os.listdir(unit)) == ["poses.json", "prepare.json", "rgbs", "segmentations"]
    names = [f"{j:05d}.png" for j in range(4)]
    assert sorted(os.listdir(os.path.join(unit, "rgbs"))) == names
    assert sorted(os.listdir(os.path.join(unit, "segmentations"))) == names
    for j in range(4):
        seg = Image.open(os.path.join(unit, "segmentations", names[j]))
        rgb = Image.open(os.path.join(unit, "rgbs", names[j]))
        assert seg.mode == "L" and rgb.mode == "RGB" and seg.size == rgb.size == (W, H)
        s = np.asarray(seg)
        assert s.dtype == np.uint8 and set(np.unique(s)) == {0, 1}                # strictly 0 / 1
        vis = np.asarray(Image.open(os.path.join(prep, "views", f"vis_{j:02d}.png"))) > 127
        assert np.array_equal(s == 1, vis)                                         # the VISIBLE mask
        assert np.array_equal(np.asarray(rgb), np.asarray(Image.open(os.path.join(prep, "views", f"photo_{j:02d}.png"))))
    poses = json.load(open(os.path.join(unit, "poses.json")))["cameras"]
    assert [p["frame"] for p in poses] == [0, 1, 2, 3] == [p["view"] for p in poses]
    norm = mv.Norm(info["norm"]["centre"], info["norm"]["scale"])
    got = np.array([p["c2w"] for p in poses])
    assert np.allclose(got, norm.cams(c2w)) and np.allclose(norm.invert(got[:, :3, 3]), c2w[:, :3, 3])
    assert np.allclose([p["K"] for p in poses], K)
    pj = json.load(open(os.path.join(unit, "prepare.json")))
    assert pj["mvsam3d_pose_opt"] is False and pj["kind"] == "p1" and pj["views"] == ["00", "01", "02", "03"]
    assert pj["pointmaps"] == "da3" and pj["image_source"] == ["photo+vis"]


def test_prepare_p2_white_background(tmp_path):
    prep, _ = make_prep(tmp_path)
    run = str(tmp_path / "mvsam_p2")
    info = mv.prepare(prep, "p2", run)
    assert info["image_source"] == ["render"] and not os.path.exists(os.path.join(run, "inputs", "pointmaps.npz"))
    rgb = np.asarray(Image.open(os.path.join(run, "inputs", "rgbs", "00001.png")))
    seg = np.asarray(Image.open(os.path.join(run, "inputs", "segmentations", "00001.png")))
    alpha = np.asarray(Image.open(os.path.join(prep, "views", "render_01.png")))[..., 3] > 127
    assert np.array_equal(seg == 1, alpha) and set(np.unique(seg)) == {0, 1}      # the whole silhouette
    assert (rgb[~alpha] == 255).all() and (rgb[alpha] == (190, 110, 40)).all()    # white outside, render inside


def test_prepare_p2_falls_back_to_rgba(tmp_path):
    prep, _ = make_prep(tmp_path, render=False)
    info = mv.prepare(prep, "p2", str(tmp_path / "r"))
    assert info["image_source"] == ["rgba_fallback"]


def test_depth_to_pointmap_hand_case():
    Kh = np.array([[100.0, 0, 2.0], [0, 50.0, 1.0], [0, 0, 1]])
    depth = np.array([[2.0, 2.0, 4.0, 0.0], [1.0, 3.0, 5.0, 2.0]])
    pm = mv.depth_to_pointmap(depth, Kh, depth > 0)
    assert pm.shape == (2, 4, 3)
    # pixel (row 1, col 2): centre (2.5, 1.5) -> x = (2.5 - 2) / 100 * 5, y = (1.5 - 1) / 50 * 5, z = 5
    assert np.allclose(pm[1, 2], [0.025, 0.05, 5.0])
    # pixel (row 0, col 0): centre (0.5, 0.5) -> x = -1.5 / 100 * 2, y = -0.5 / 50 * 2 (x right, y down, z forward)
    assert np.allclose(pm[0, 0], [-0.03, -0.02, 2.0])
    assert np.isnan(pm[0, 3]).all() and np.isfinite(pm[~np.isnan(pm[..., 0])]).all()


def test_resample_pointmap_keeps_exact_rays():
    depth = np.arange(1, 1 + H * W, dtype=np.float64).reshape(H, W) / 100
    valid = np.ones((H, W), bool)
    valid[:, :10] = False
    pm, d, Kl = mv.resample_pointmap(depth, valid, K, long_side=16)
    assert pm.shape == (12, 16, 3) and d.shape == (12, 16)
    assert np.allclose(Kl, np.diag([0.25, 0.25, 1]) @ K)
    full = mv.depth_to_pointmap(depth, K, valid)
    # output pixel (i, j) = the source pixel under its centre: row floor((i + .5) * 4), col floor((j + .5) * 4)
    assert np.allclose(pm[5, 9], full[22, 38]) and np.isclose(d[5, 9], depth[22, 38])
    assert np.isnan(pm[:, :2]).all() and np.isnan(d[:, :2]).all() and np.isfinite(pm[:, 3:]).all()
    same, _, Ks = mv.resample_pointmap(depth, valid, K, long_side=0)
    assert same.shape == (H, W, 3) and np.allclose(Ks, K) and np.allclose(same[valid], full[valid])


def test_prepare_p3_pointmaps_in_view0_frame(tmp_path):
    """A world point seen at a pixel of view j: its pointmap entry (camera j's frame, normalised units), taken back
    through extrinsics[j] = inv(c2w_j) c2w_0, is the point in view 0's camera frame."""
    prep, c2w = make_prep(tmp_path)
    X = CENTRE + np.array([0.1, -0.05, 0.08])
    pix = []
    for j in range(4):                                   # put X's exact z-depth at the pixel it projects to
        xc = np.linalg.inv(c2w[j]) @ np.append(X, 1)
        u, v = int(np.floor(K[0, 0] * xc[0] / xc[2] + K[0, 2])), int(np.floor(K[1, 1] * xc[1] / xc[2] + K[1, 2]))
        d = np.load(os.path.join(prep, "views", f"rdepth_{j:02d}.npy"))
        assert d[v, u] > 0, "the test point must project inside the object"
        d[v, u] = xc[2]
        np.save(os.path.join(prep, "views", f"rdepth_{j:02d}.npy"), d)
        pix.append((v, u))
    run = str(tmp_path / "mvsam_p3")
    info = mv.prepare(prep, "p3", run, pm_res=0)
    z = np.load(os.path.join(run, "inputs", "pointmaps.npz"))
    assert set(z.files) >= {"depth", "pointmaps", "pointmaps_sam3d", "extrinsics", "intrinsics", "image_files"}
    assert z["pointmaps"].shape == (4, H, W, 3) and z["pointmaps_sam3d"].shape == (4, 3, H, W)
    assert np.array_equal(z["pointmaps_sam3d"], z["pointmaps"].transpose(0, 3, 1, 2), equal_nan=True)
    assert [os.path.splitext(str(f))[0] for f in z["image_files"]] == ["0", "1", "2", "3"]   # mv/images/<j>.png stems
    assert np.allclose(z["extrinsics"][0], np.eye(4), atol=1e-6) and info["depth_source"] == ["rdepth"]
    norm = mv.Norm(info["norm"]["centre"], info["norm"]["scale"])
    x0 = norm.scale * (np.linalg.inv(c2w[0]) @ np.append(X, 1))[:3]                # X in view 0's camera, normalised
    tol = 2 * norm.scale * 4.5 / F                                                 # a pixel's footprint at that depth
    for j, (v, u) in enumerate(pix):
        p = z["pointmaps"][j, v, u].astype(np.float64)
        assert np.isclose(p[2], z["depth"][j, v, u]) and p[2] > 0                  # z forward = the depth
        back = np.linalg.inv(z["extrinsics"][j].astype(np.float64)) @ np.append(p, 1)
        assert np.allclose(back[:3], x0, atol=tol), (j, back[:3], x0)
    for j in range(4):                                                             # NaN exactly outside the object
        sil = np.asarray(Image.open(os.path.join(prep, "views", f"render_{j:02d}.png")))[..., 3] > 127
        assert np.array_equal(np.isfinite(z["pointmaps"][j]).all(-1), sil)
        assert np.array_equal(np.isfinite(z["depth"][j]), sil)
        assert np.allclose(z["depth"][j][sil], norm.scale * np.load(os.path.join(prep, "views", f"rdepth_{j:02d}.npy"))[sil])
    assert info["mask_covered_by_depth"] == [1.0] * 4
    seg = np.asarray(Image.open(os.path.join(run, "inputs", "segmentations", "00002.png")))
    assert set(np.unique(seg)) == {0, 1}


def test_prepare_p3_depth_fallback_skips_hidden_part(tmp_path):
    prep, _ = make_prep(tmp_path, rdepth=False)
    run = str(tmp_path / "mvsam_p3")
    info = mv.prepare(prep, "p3", run, pm_res=0)
    assert info["depth_source"] == ["depth_visible_fallback"]
    z = np.load(os.path.join(run, "inputs", "pointmaps.npz"))
    vis = np.asarray(Image.open(os.path.join(prep, "views", "vis_00.png"))) > 127
    assert np.array_equal(np.isfinite(z["depth"][0]), vis)       # the occluder's depth is never read as the object's
    assert 0 < info["mask_covered_by_depth"][0] < 1


def test_prepare_p3s_scene_depth_around_object_depth(tmp_path):
    prep, _ = make_prep(tmp_path)
    run = str(tmp_path / "mvsam_p3s")
    info = mv.prepare(prep, "p3s", run, pm_res=0)
    assert info["depth_source"] == ["rdepth+scene_depth"] and info["pointmaps"] == "gw_scene"
    z = np.load(os.path.join(run, "inputs", "pointmaps.npz"))
    norm = mv.Norm(info["norm"]["centre"], info["norm"]["scale"])
    sil = np.asarray(Image.open(os.path.join(prep, "views", "render_00.png")))[..., 3] > 127
    occ = np.asarray(Image.open(os.path.join(prep, "views", "occ_00.png"))) > 127
    full = np.load(os.path.join(prep, "views", "depth_00.npy"))
    own = np.load(os.path.join(prep, "views", "rdepth_00.npy"))
    assert np.isfinite(z["depth"][0]).all()                                       # the scene has a depth everywhere
    assert np.allclose(z["depth"][0][~sil], norm.scale * full[~sil])              # around the object: the scene
    assert np.allclose(z["depth"][0][sil], norm.scale * own[sil])                 # on the object: the object, also
    assert occ.any() and not np.allclose(own[occ], full[occ])                     # where an occluder hides it
    assert info["mask_covered_by_depth"] == [1.0] * 4


def test_foreign_entries(tmp_path):
    prep, _ = make_prep(tmp_path)
    run = str(tmp_path / "mvsam_p1")
    assert mv.foreign_entries(run) == []                                          # no dir yet
    mv.prepare(prep, "p1", run)
    for f in ("gen_gs.npz", "register.json", "mvsam.json"):
        open(os.path.join(run, f), "w").close()
    os.makedirs(os.path.join(run, "select"))
    assert mv.foreign_entries(run) == []                                          # ours + the shared chain's
    open(os.path.join(run, "info.json"), "w").close()
    assert mv.foreign_entries(run) == ["info.json"]
    other = tmp_path / "mvsam_p2"
    (other / "inputs" / "images").mkdir(parents=True)                             # another writer's inputs layout
    assert mv.foreign_entries(str(other)) == ["inputs/ (no prepare.json of ours)"]


def test_prepare_p3_default_size(tmp_path):
    prep, _ = make_prep(tmp_path)
    info = mv.prepare(prep, "p3", str(tmp_path / "r"), pm_res=32)
    assert info["pointmap_size"] == [24, 32]


def test_own_similarity_hand_case():
    # identity object rotation, view 0 = world: PyTorch3D camera (x left, y up) -> OpenCV flips x and y
    T = mv.own_similarity([2.0, 2.0, 2.0], [1.0, 0, 0, 0], [0.1, 0.2, 3.0], np.eye(4))
    assert np.allclose(T @ [0.5, -0.25, 0.125, 1], [-(2 * 0.5 + 0.1), -(2 * -0.25 + 0.2), 2 * 0.125 + 3.0, 1])
    # general case against the row-vector formula x_cam = s x R + t
    rng = np.random.default_rng(1)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    R = quat_to_mat(q[None])[0]
    c2w0 = look_at(np.array([3.0, 1.0, 2.0]), CENTRE)
    x = rng.normal(size=(6, 3))
    cam_p3d = 0.7 * x @ R + np.array([0.3, -0.1, 2.0])
    world = (cam_p3d * [-1, -1, 1]) @ c2w0[:3, :3].T + c2w0[:3, 3]
    T = mv.own_similarity([0.7] * 3, q, [0.3, -0.1, 2.0], c2w0)
    assert np.allclose(x @ T[:3, :3].T + T[:3, 3], world)
    s, Rm, _ = mv.sim_parts(T)
    assert np.isclose(s, 0.7) and np.allclose(Rm @ Rm.T, np.eye(3)) and np.isclose(np.linalg.det(Rm), 1)
    with pytest.raises(ValueError):
        mv.own_similarity([1.0, 1.0, 2.0], q, [0, 0, 0], c2w0)


def test_apply_sim_moves_covariances():
    rng = np.random.default_rng(2)
    g = {"xyz": rng.normal(size=(8, 3)), "scale": rng.uniform(0.1, 0.3, (8, 3)), "rotation": 2 * rng.normal(size=(8, 4)),
         "opacity": rng.uniform(size=8), "f_dc": rng.normal(size=(8, 3))}
    R = rot_z(40.0) @ quat_to_mat(np.array([[0.9, 0.1, 0.3, 0.2]]))[0]
    T = mv.sim_matrix(1.7, R, [0.5, -1.0, 2.0])
    out = mv.apply_sim(g, T)
    assert np.allclose(out["xyz"], 1.7 * g["xyz"] @ R.T + [0.5, -1.0, 2.0])
    cov = lambda q, s: np.einsum("nij,nj,nkj->nik", quat_to_mat(q), s ** 2, quat_to_mat(q))  # noqa: E731
    assert np.allclose(cov(out["rotation"], out["scale"]), 1.7 ** 2 * R @ cov(g["rotation"], g["scale"]) @ R.T)
    assert np.allclose(np.linalg.norm(out["rotation"], axis=1), 1) and np.allclose(out["f_dc"], g["f_dc"])


def test_cube_from_world_matches_frame():
    frame = ObjectFrame(CENTRE, rot_z(33.0), 2.5)
    x = np.random.default_rng(3).normal(size=(5, 3))
    M = mv.cube_from_world(frame)
    assert np.allclose(x @ M[:3, :3].T + M[:3, 3], frame.to_obj(x))


def test_similarity_gap():
    rng = np.random.default_rng(4)
    src = rng.normal(size=(200, 3))
    R = rot_z(25.0)
    dst = 1.3 * src @ R.T + [0.2, 0.0, -0.1]
    gap = mv.similarity_gap(src, dst, radius=2.0)
    assert np.isclose(gap["rotation_deg"], 25.0) and np.isclose(gap["scale_ratio"], 1.3)
    assert np.isclose(gap["translation_over_radius"], np.linalg.norm(dst.mean(0) - src.mean(0)) / 2.0)
    same = mv.similarity_gap(src, src.copy(), 1.0)
    assert same["rotation_deg"] < 1e-4 and np.isclose(same["scale_ratio"], 1) and same["translation_over_radius"] < 1e-9


def test_in_mask():
    mask = np.zeros((H, W), bool)
    mask[:, W // 2:] = True
    pts = np.array([[0.5, 0.0, 4.0], [-0.5, 0.0, 4.0], [0.5, 0.0, -4.0], [50.0, 0.0, 4.0]])  # right, left, behind, out
    assert mv.in_mask(pts, np.eye(4), K, mask) == 0.25


# ---------------------------------------------------------------- export on a synthetic MV-SAM3D output

def write_ply(path, xyz, rng):
    from plyfile import PlyData, PlyElement
    n = len(xyz)
    cols = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "nx": np.zeros(n), "ny": np.zeros(n), "nz": np.zeros(n)}
    cols.update({f"f_dc_{i}": rng.normal(size=n) for i in range(3)})
    cols["opacity"] = rng.normal(size=n) + 3
    cols.update({f"scale_{i}": np.log(rng.uniform(0.005, 0.02, n)) for i in range(3)})
    cols.update({f"rot_{i}": rng.normal(size=n) for i in range(4)})
    el = np.empty(n, dtype=[(k, "f4") for k in cols])
    for k, v in cols.items():
        el[k] = v
    PlyData([PlyElement.describe(el, "vertex")]).write(path)


def fake_output(tmp_path, c2w, wrong=False):
    """A canonical blob whose pose puts it exactly on the prep object (or 0.5 away, turned by 40 deg, 1.2x)."""
    prep = str(tmp_path / "prep")
    run = str(tmp_path / "mvsam_p2")
    info = mv.prepare(prep, "p2", run)
    norm = mv.Norm(info["norm"]["centre"], info["norm"]["scale"])
    rng = np.random.default_rng(5)
    coords = np.argwhere(np.linalg.norm(np.mgrid[:64, :64, :64].transpose(1, 2, 3, 0) - 31.5, axis=-1) < 10)
    xyz = (coords + rng.uniform(0.2, 0.8, coords.shape)) / 64 - 0.5
    write_ply(os.path.join(run, "result.ply"), xyz, rng)
    # pose: canonical -> view 0's PyTorch3D camera (normalised units), x_cam = s x R + t
    s_world, Rw = 0.6 * (1.2 if wrong else 1.0), rot_z(40.0 if wrong else 0.0)
    centre = CENTRE + (np.array([0.5, 0, 0]) if wrong else 0)
    c2w0 = norm.cams(c2w)[0]
    M = mv.P3D_TO_CV @ c2w0[:3, :3].T @ Rw                   # canonical axes -> camera (column convention)
    t = mv.P3D_TO_CV @ c2w0[:3, :3].T @ (norm.apply(centre) - c2w0[:3, 3])
    np.savez(os.path.join(run, "params.npz"), scale=np.full((1, 3), s_world * norm.scale), rotation=mat_to_quat(M.T)[None],
             translation=t[None], coords=np.concatenate([np.zeros((len(coords), 1), int), coords], 1), downsample_factor=1.0)
    return prep, run, xyz, (s_world, Rw, centre)


def test_export_places_output_in_world_and_cube(tmp_path):
    prep, c2w = make_prep(tmp_path)
    prep, run, xyz, (s, Rw, centre) = fake_output(tmp_path, c2w)
    res = mv.export_run(run, prep)
    own, raw = np.load(os.path.join(run, "gen_gs_own.npz")), np.load(os.path.join(run, "gen_gs_raw.npz"))
    assert set(own.files) == set(mv.GEN_KEYS) == set(raw.files)                    # no `up`: register.py --mode free
    assert np.allclose(own["xyz"], s * xyz @ Rw.T + centre, atol=1e-5)             # world frame, world units
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    assert np.allclose(raw["xyz"], frame.to_obj(own["xyz"].astype(np.float64)), atol=1e-5)
    assert np.allclose(raw["scale"] * frame.scale, own["scale"], rtol=1e-4)
    assert (own["scale"] > 0).all() and own["opacity"].min() >= 0 and own["opacity"].max() <= 1
    assert res["raw_frame"] == "object_cube" and res["gaussians_in_stage1_voxels"] == 1.0
    assert min(res["centres_in_mask"]) > 0.95 and np.isclose(res["own_world_scale"], s)
    assert np.allclose(res["normalisation"]["centre"], c2w[:, :3, 3].mean(0))
    saved = json.load(open(os.path.join(run, "mvsam.json")))
    assert saved["kind"] == "p2" and saved["views"] == ["00", "01", "02", "03"] and saved["num_gaussians"] == len(xyz)
    world = mv.export_run(run, prep, raw_frame="world")
    assert world["raw_frame"] == "world"
    assert np.allclose(np.load(os.path.join(run, "gen_gs_raw.npz"))["xyz"], own["xyz"], atol=1e-5)


def test_compare_reports_distance_from_own_placement(tmp_path):
    prep, c2w = make_prep(tmp_path)
    prep, run, xyz, (s, Rw, centre) = fake_output(tmp_path, c2w, wrong=True)
    mv.export_run(run, prep, extra={"seconds": 12.5})
    frame = ObjectFrame.load(os.path.join(prep, "object.json"))
    raw = np.load(os.path.join(run, "gen_gs_raw.npz"))
    # a "registration" that undoes the wrong pose: p_obj = s_r R_r p_raw + t_r
    Rr = frame.R.T @ rot_z(-40.0) @ frame.R
    c_raw = frame.to_obj(centre)
    s_r, t_r = 1 / 1.2, frame.to_obj(CENTRE) - (1 / 1.2) * Rr @ c_raw
    p = raw["xyz"].astype(np.float64) @ (s_r * Rr).T + t_r
    np.savez(os.path.join(run, "gen_gs.npz"), xyz=frame.to_world(p).astype(np.float32), scale=raw["scale"],
             rotation=raw["rotation"], opacity=raw["opacity"], f_dc=raw["f_dc"])
    json.dump({"mode": "free", "candidate": "cube00", "scale": s_r, "R": Rr.tolist(), "t": t_r.tolist(),
               "mean_iou": 0.9}, open(os.path.join(run, "register.json"), "w"))
    out = mv.compare(run, prep)
    gap = out["register_vs_own"]
    assert np.isclose(gap["rotation_deg"], 40.0, atol=1e-2) and np.isclose(gap["scale_ratio"], 1 / 1.2, atol=1e-4)
    assert np.isclose(gap["translation_over_radius"], 0.5 / 0.9, atol=1e-2)
    assert np.allclose(list(out["register_vs_raw"].values()), list(gap.values()), atol=1e-3)
    saved = json.load(open(os.path.join(run, "mvsam.json")))
    assert saved["seconds"] == 12.5 and saved["register"]["mean_iou"] == 0.9 and "register_vs_own" in saved


# ---------------------------------------------------------------- inversion helpers

def test_known_to_canon_and_cells():
    known = np.zeros((128,) * 3, bool)
    known[64:72, 40:44, 100] = True
    occ, inside = mv.known_to_canon(known, np.eye(4))
    assert inside == 1.0 and occ.shape == (64,) * 3
    assert np.array_equal(np.argwhere(occ), [[i, j, 50] for i in range(32, 36) for j in (20, 21)])  # 128 -> 64: halved
    cells = mv.latent_cells(occ, "any")
    assert cells.shape == (16,) * 3 and np.array_equal(np.argwhere(cells), [[8, 5, 12]])
    assert cells.reshape(-1)[8 * 256 + 5 * 16 + 12]              # token index x * 256 + y * 16 + z
    # the canonical cube is half our cube's size and turned by 90 deg about z: p_cube = 0.5 Rz90 x_canon
    T = mv.sim_matrix(0.5, rot_z(90.0), [0, 0, 0])
    known = np.zeros((128,) * 3, bool)
    known[64 + 16, 64 + 8, 64] = True                            # p_cube ~ (0.127, 0.064, 0.002)
    occ, inside = mv.known_to_canon(known, T)
    p = (np.array([80, 72, 64]) + 0.5) / 128 - 0.5
    want, ok = mv.canon_index((rot_z(-90.0) @ p / 0.5)[None])
    assert ok[0] and occ[tuple(want[0])] and occ.sum() <= 8 and inside == 1.0
    far = np.zeros((128,) * 3, bool)
    far[0, 0, 0] = True                                          # outside the half-size canonical cube: dropped
    occ, inside = mv.known_to_canon(far, T)
    assert not occ.any() and inside == 0.0
    solid = np.ones((64,) * 3, bool)
    solid[3, 3, 3] = False
    assert not mv.latent_cells(solid, "all")[0, 0, 0] and mv.latent_cells(solid, "all").sum() == 16 ** 3 - 1


def test_fit_into_canon():
    inside = np.array([[-0.4, 0.1, 0.2], [0.3, -0.2, 0.45]])
    assert np.array_equal(mv.fit_into_canon(inside, q=0), np.eye(4))   # q = 0: the plain min / max box
    out = np.array([[-0.2, -0.1, 0.0], [0.9, 0.1, 0.2]])        # 1.1 wide, centred at x = 0.35
    T = mv.fit_into_canon(out, q=0)
    p = out @ T[:3, :3].T + T[:3, 3]
    assert np.abs(p).max() <= 0.49 + 1e-9 and np.allclose(p.mean(0)[0], 0)
    assert np.isclose(mv.sim_parts(T)[0], 0.98 / 1.1)
    shifted = np.array([[0.3, 0.0, 0.0], [0.6, 0.1, 0.1]])      # small but off-centre: moved, not scaled
    T = mv.fit_into_canon(shifted, q=0)
    assert np.isclose(mv.sim_parts(T)[0], 1.0) and np.abs(shifted @ T[:3, :3].T + T[:3, 3]).max() < 0.49
    # a stray voxel far outside (1 in 10^4, the pig's case) must not move the object
    body = np.random.default_rng(0).uniform(-0.45, 0.45, (10000, 3))
    assert np.array_equal(mv.fit_into_canon(np.vstack([body, [[0.0, 0.64, 0.0]]])), np.eye(4))
    assert not np.array_equal(mv.fit_into_canon(body + [0.0, 0.2, 0.0]), np.eye(4))   # a real overflow still refits


def test_empty_in_canon():
    g = {k: np.zeros((8,) * 3, bool) for k in ("known", "free", "other", "outside")}
    g["free"][:4] = True                                         # the x < 0 half of our cube is proven empty
    e = mv.empty_in_canon(g, np.eye(4), res=4)
    assert e[:2].all() and not e[2:].any()
    e = mv.empty_in_canon(g, mv.sim_matrix(4.0, np.eye(3), [0, 0, 0]), res=4)   # canonical cube 4x ours
    assert not e[0].any() and not e[3].any()                     # beyond our cube: unknown, never "empty"


def test_inversion_plan_and_held_state():
    t = np.linspace(0, 1, 51)
    times = t / (1 + 2 * (1 - t))                                # the sampler's rescale_t = 3
    start, hold = mv.inversion_plan(times, 0.5, "blend")
    assert start == 0 and hold.shape == (50,) and hold[0] and not hold[-1]
    assert times[:-1][hold].max() <= 0.5 < times[:-1][~hold].min() and hold.sum() == 38
    start, hold = mv.inversion_plan(times, 0.5, "sdedit")
    assert start == 37 and hold.sum() == 1 and hold[37] and times[37] <= 0.5 < times[38]
    start, hold = mv.inversion_plan(times, 1.0, "blend")
    assert hold.all()
    with pytest.raises(ValueError):
        mv.inversion_plan(times, 0.5, "x")
    eps, z = np.array([2.0, -1.0]), np.array([0.0, 3.0])
    assert np.allclose(mv.held_state(eps, z, 0.0), eps) and np.allclose(mv.held_state(eps, z, 1.0), z)
    assert np.allclose(mv.held_state(eps, z, 0.25), [1.5, 0.0])


class FakeEuler:
    """MV-SAM3D's ODESolver.solve_iter + Euler.step on a dict state (flow_matching/solver.py)."""

    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):
        v = dynamics_fn(x_t, t, *args, **kwargs)
        return {k: x_t[k] + v[k] * dt for k in x_t}

    def solve_iter(self, dynamics_fn, x_init, times, *args, **kwargs):
        x_t = x_init
        for t0, t1 in zip(times[:-1], times[1:]):
            x_t = self.step(dynamics_fn, x_t, t0, t1 - t0, *args, **kwargs)
            yield x_t, t0


def solver_case(mode, t_hold, steps=50):
    import torch
    torch.manual_seed(0)
    n = 16 ** 3
    z = torch.randn(1, n, 8)
    cell = torch.zeros(n, dtype=torch.bool)
    cell[:100] = True
    target = {"shape": torch.full((1, n, 8), 5.0), "translation": torch.full((1, 1, 3), -2.0)}
    seen = []

    def dynamics(x_t, t, d):                             # the exact flow towards `target`: v = (x1 - x_t) / (1 - t)
        assert d == 0.25
        seen.append((float(t), x_t["shape"].clone()))
        return {k: (target[k] - x_t[k]) / (1 - t) for k in x_t}

    t = np.linspace(0, 1, steps + 1)
    times = t / (1 + 2 * (1 - t))
    x0 = {"shape": torch.randn(1, n, 8), "translation": torch.randn(1, 1, 3)}
    solver = mv.known_cells_solver(FakeEuler, torch, z, cell, t_hold, mode)
    out = list(solver.solve_iter(dynamics, {k: v.clone() for k, v in x0.items()}, times, 0.25))
    return solver, out, seen, x0, z, cell, target, times


def test_known_cells_solver_blend():
    import torch
    solver, out, seen, x0, z, cell, target, times = solver_case("blend", 0.5)
    assert len(out) == 50 and solver.log["first_step"] == 0 and solver.log["held_steps"] == 38
    for i in (0, 10, 37):                                # held steps: the known cells sit on the line noise -> z
        t, shape = seen[i]
        assert torch.allclose(shape[0, cell], (1 - t) * x0["shape"][0, cell] + t * z[0, cell], atol=1e-5)
    t, shape = seen[38]                                  # released: one Euler step away from the line, towards 5
    assert not torch.allclose(shape[0, cell], (1 - t) * x0["shape"][0, cell] + t * z[0, cell], atol=1e-3)
    final = out[-1][0]
    assert torch.allclose(final["shape"], target["shape"], atol=1e-4)          # every cell free at the end
    assert torch.allclose(final["translation"], target["translation"], atol=1e-4)   # pose tokens never touched
    assert torch.allclose(seen[5][1][0, ~cell], (1 - seen[5][0]) * x0["shape"][0, ~cell] + seen[5][0] * 5.0, atol=1e-4)


def test_known_cells_solver_hold_to_the_end_and_sdedit():
    import torch
    solver, out, seen, x0, z, cell, target, times = solver_case("blend", 1.0)
    t_last = seen[-1][0]
    assert torch.allclose(seen[-1][1][0, cell], (1 - t_last) * x0["shape"][0, cell] + t_last * z[0, cell], atol=1e-5)
    solver, out, seen, x0, z, cell, target, times = solver_case("sdedit", 0.5)
    assert len(out) == 13 and solver.log["first_step"] == 37 and solver.log["held_steps"] == 1
    t, shape = seen[0]
    assert np.isclose(t, times[37]) and torch.allclose(shape[0, ~cell], x0["shape"][0, ~cell])   # unknown: pure noise
    assert torch.allclose(shape[0, cell], (1 - t) * x0["shape"][0, cell] + t * z[0, cell], atol=1e-5)


def test_known_cells_solver_leaves_the_attention_pass_alone():
    import torch
    z, cell = torch.randn(1, 8, 8), torch.ones(8, dtype=torch.bool)
    solver = mv.known_cells_solver(FakeEuler, torch, z, cell, 0.5, "blend")
    x0 = {"shape": torch.zeros(1, 8, 8)}
    out = list(solver.solve_iter(lambda x, t: {"shape": torch.ones_like(x["shape"])}, x0, np.array([0.0, 1.0])))
    assert len(out) == 1 and torch.allclose(out[0][0]["shape"], torch.ones(1, 8, 8)) and solver.log == {}
