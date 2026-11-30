"""CPU tests of the gen7 LaS-Comp arm (completion/lascomp_complete.py): everything that needs no model.

    python -m pytest -q gaussian_wrapping/tests/test_completion_lascomp.py      (gaussian_wrapping env, no GPU)

View choice, the yaw that turns the chosen camera to TRELLIS' front azimuth, the partial's voxelisation (the authors'
rule) and latent mask, the 518 px crop, the per-yaw score, and the round trip cube -> world of the written Gaussians.
LaS-Comp itself is imported only inside LasComp.__init__, so the module loads here without it.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from completion.frame import ObjectFrame, quat_to_mat, rot_z, voxel_centres  # noqa: E402


@pytest.fixture(scope="module")
def lc():
    spec = importlib.util.spec_from_file_location("lascomp_complete", GW / "completion" / "lascomp_complete.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def frame():
    return ObjectFrame([1.0, -2.0, 0.5], rot_z(25.0) @ np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), 3.0)


def cam_at(frame, az, el=20.0, dist=2.0):
    """c2w whose centre sits at (az, el) in the object cube."""
    a, e = np.deg2rad(az), np.deg2rad(el)
    c2w = np.eye(4)
    c2w[:3, 3] = frame.to_world(dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]))
    return c2w


def test_order_views_largest_first(lc):
    cams = [{"name": "00", "visible_px": 5}, {"name": "01", "visible_px": 50}, {"name": "02", "visible_px": 20}]
    assert [c["name"] for c in lc.order_views(cams)] == ["01", "02", "00"]


@pytest.mark.parametrize("az", [-170.0, -90.0, 0.0, 33.0, 127.0])
def test_estimated_yaw_puts_the_camera_at_the_canonical_front(lc, frame, az):
    c2w = cam_at(frame, az)
    got_az, got_el = lc.camera_azimuth(frame, c2w)
    assert got_az == pytest.approx(az) and got_el == pytest.approx(20.0)
    yaw = lc.estimate_yaw(frame, c2w)
    assert 0.0 <= yaw < 360.0
    # the camera centre moved like the partial (q = Rz(yaw) p) sits on the -y side of the TRELLIS cube
    q = lc.partial_points(frame, c2w[None, :3, 3], yaw)[0]
    assert np.degrees(np.arctan2(q[1], q[0])) == pytest.approx(lc.CANON_AZ)
    assert q[0] == pytest.approx(0.0, abs=1e-9) and q[1] < 0


def test_candidate_yaws(lc):
    assert lc.candidate_yaws(350.0, [0, 90, 180, 270]) == [350.0, 80.0, 170.0, 260.0]
    assert lc.candidate_yaws(10.0, [0, 360, -90]) == [10.0, 280.0]
    assert lc.yaw_name(80.0) == "080p000" and lc.yaw_name(227.25) == "227p250"


def test_voxelize_is_the_authors_rule(lc):
    q = np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], [0.0, 0.26, -0.01], [0.0, 0.26, -0.012], [0.6, 0.0, 0.0]])
    vox, n_in = lc.voxelize(q)
    assert vox.shape == (64, 64, 64) and n_in == 4            # the point outside the cube is dropped
    assert vox[0, 0, 0] and vox[63, 63, 63]                    # both bounds are inside, the upper one is clamped
    assert vox[32, 48, 31] and vox.sum() == 3                  # index order (x, y, z), floor((q + 0.5) * 64)
    vox2, _ = lc.voxelize(q, min_pts=2)
    assert vox2.sum() == 1 and vox2[32, 48, 31]


def test_voxelize_matches_frame_voxel_centres(lc):
    c = voxel_centres(64)
    pick = c[[0, 777, 123456, 64 ** 3 - 1]]
    vox, _ = lc.voxelize(pick)
    assert sorted(np.flatnonzero(vox.ravel())) == [0, 777, 123456, 64 ** 3 - 1]


def test_latent_mask_is_the_4x4x4_any_pool(lc):
    vox = np.zeros((64, 64, 64), bool)
    vox[0, 0, 0] = vox[7, 4, 63] = vox[5, 5, 60] = True
    m = lc.latent_mask(vox)
    assert m.shape == (16, 16, 16) and m.sum() == 2 and m[0, 0, 0] and m[1, 1, 15]
    torch = pytest.importorskip("torch")
    ref = torch.nn.functional.avg_pool3d(torch.from_numpy(vox[None].astype(np.float32)), 4, 4)[0] > 0
    assert np.array_equal(m, ref.numpy())


def test_partial_is_rotated_with_the_yaw(lc, frame):
    p = np.array([[0.3, 0.0, 0.1], [0.0, -0.2, 0.4]])
    q = lc.partial_points(frame, frame.to_world(p), 90.0)
    assert np.allclose(q, [[0.0, 0.3, 0.1], [0.2, 0.0, 0.4]])


def test_write_ply_round_trip(lc, tmp_path):
    plyfile = pytest.importorskip("plyfile")
    pts = np.random.default_rng(0).uniform(-0.5, 0.5, (50, 3)).astype(np.float32)
    lc.write_ply(tmp_path / "p.ply", pts)
    v = plyfile.PlyData.read(str(tmp_path / "p.ply")).elements[0]
    assert np.array_equal(np.stack([v["x"], v["y"], v["z"]], 1), pts)


def test_crop_518(lc):
    rgba = np.zeros((200, 300, 4), np.uint8)
    rgba[50:150, 100:180] = [200, 100, 50, 255]
    rgba[0:10, 0:10] = [255, 255, 255, 100]   # below the alpha threshold: ignored by the bbox
    img = lc.crop_518(rgba)
    a = np.asarray(img)
    assert img.mode == "RGB" and a.shape == (518, 518, 3)
    assert tuple(a[259, 259]) == (200, 100, 50) and tuple(a[5, 259]) == (0, 0, 0)
    rows = np.flatnonzero((a.sum(-1) > 300).any(1))          # the 100 px box fills 1 / 1.2 of the crop
    assert abs((rows[-1] - rows[0] + 1) / 518 - 100 / 119) < 0.03
    with pytest.raises(ValueError):
        lc.crop_518(np.zeros((50, 50, 4), np.uint8))


def test_crop_518_object_at_the_border_pads_with_black(lc):
    rgba = np.zeros((100, 100, 4), np.uint8)
    rgba[0:60, 0:30] = [10, 250, 10, 255]
    a = np.asarray(lc.crop_518(rgba))
    assert a.shape == (518, 518, 3) and a[:, :80].sum() == 0  # left of the image: outside the photo


def test_space_64_follows_the_yaw(lc):
    g = {n: np.zeros((128,) * 3, bool) for n in ("free", "other", "outside")}
    g["free"][96:, 56:72, :] = True     # a slab on +x of OUR cube
    s0, s90 = lc.space_64(g, 0.0), lc.space_64(g, 90.0)
    assert s0["free"][60, 32, 10] and not s0["free"][32, 60, 10]
    assert s90["free"][32, 60, 10] and not s90["free"][60, 32, 10]   # q = Rz(90) p: +x of ours is +y of TRELLIS
    assert s0["free"].sum() == s90["free"].sum() == 16 * 8 * 64 and not s0["other"].any()


def test_score(lc):
    z = np.zeros((64,) * 3, bool)
    partial, occ, free, other = z.copy(), z.copy(), z.copy(), z.copy()
    partial[10:14, 10, 10] = True                 # 4 partial voxels
    occ[10:13, 10, 10] = True                     # 3 kept, 1 missed
    occ[20:25, 20, 20] = True                     # 5 generated voxels
    free[20:22, 20, 20] = True                    # 2 of them in free space
    free[10, 10, 10] = True                       # a partial voxel in "free": never a spill
    other[24, 20, 20] = True
    s = lc.score(occ, partial, {"free": free, "other": other, "outside": z})
    assert s["voxels"] == 8 and s["partial_voxels"] == 4
    assert s["kept"] == pytest.approx(0.75)
    assert s["spill_free"] == pytest.approx(2 / 8) and s["spill_other"] == pytest.approx(1 / 8) and s["spill_outside"] == 0
    assert s["violation"] == pytest.approx((3 + 1) / 4)
    perfect = lc.score(partial, partial, {"free": free, "other": other, "outside": z})
    assert perfect["violation"] == 0 and perfect["kept"] == 1


def test_best_yaw_and_coords_to_occ(lc):
    assert lc.best_yaw({10.0: {"violation": 0.5}, 100.0: {"violation": 0.2}, 190.0: {"violation": 0.2}}) == 100.0
    occ = lc.coords_to_occ(np.array([[1, 2, 3], [63, 0, 5], [1, 2, 3]]))
    assert occ.sum() == 2 and occ[1, 2, 3] and occ[63, 0, 5]


@pytest.mark.parametrize("yaw", [0.0, 37.0, 215.0])
def test_cube_to_world_undoes_the_yaw(lc, frame, yaw):
    """A Gaussian generated on a partial voxel lands back on the observed point, with its covariance rotated and
    scaled like the frame."""
    rng = np.random.default_rng(1)
    world = frame.to_world(rng.uniform(-0.4, 0.4, (20, 3)))
    q = lc.partial_points(frame, world, yaw)
    quat = rng.normal(size=(20, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    scale = rng.uniform(0.01, 0.05, (20, 3))
    g = {"xyz": q, "scale": scale, "rotation": quat, "opacity": np.full(20, 0.7), "f_dc": rng.normal(size=(20, 3))}
    w = lc.cube_to_world(g, frame, yaw)
    assert np.allclose(w["xyz"], world, atol=1e-5)
    assert np.allclose(w["scale"], frame.scale * scale, rtol=1e-6) and np.allclose(w["opacity"], 0.7)
    A = frame.scale * frame.R @ rot_z(yaw).T          # q -> world, linear part
    cov_q = quat_to_mat(quat) @ (scale[:, :, None] ** 2 * np.eye(3)) @ quat_to_mat(quat).transpose(0, 2, 1)
    Rw = quat_to_mat(w["rotation"])
    cov_w = Rw @ (w["scale"][:, :, None].astype(np.float64) ** 2 * np.eye(3)) @ Rw.transpose(0, 2, 1)
    assert np.allclose(cov_w, A @ cov_q @ A.T, atol=1e-6)


def test_parser_defaults_are_the_authors(lc):
    a = lc.build_parser().parse_args(["--prep", "p", "--out", "o"])
    assert a.variants == ["p3a", "p3b"] and a.yaw_offsets == [0, 90, 180, 270] and a.yaws is None
    assert (a.ss_steps, a.ss_cfg, a.slat_steps, a.slat_cfg) == (100, 1.0, 25, 1.0)
    assert (a.rescale_t, a.alpha_eta, a.optimization_step, a.lr_sample, a.seed) == (3.0, 0.1, 1, 1e-5, 1)
    assert lc.VARIANTS == {"p3a": "photo_vis", "p3b": "gw_render"}
