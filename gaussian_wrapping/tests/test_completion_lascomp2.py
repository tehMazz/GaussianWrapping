"""CPU tests of the gen7 LaS-Comp arm (completion/lascomp2_complete.py): everything that needs no model.

    python -m pytest -q gaussian_wrapping/tests/test_completion_lascomp2.py      (gaussian_wrapping env, no GPU)

The partial point cloud in the cube and its 64^3 voxelisation (LaS-Comp's voxelize_unit_cube rule), the 24 candidate
orientations, the rotation of points and grids and its inverse, the 128 -> 64 forbid rule, the view and image choice,
the cameras' up and the tilt choice, the orientation score, the probe ranking and its early stop, the world frame of
the written Gaussians and the PLY the authors' loader reads. LaS-Comp itself is imported only inside load_lascomp, so the module loads here without it.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from completion.frame import ObjectFrame, quat_to_mat, rot_z, splat, voxel_centres  # noqa: E402


@pytest.fixture(scope="module")
def lc():
    spec = importlib.util.spec_from_file_location("lascomp2_complete", GW / "completion" / "lascomp2_complete.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lascomp_voxels(xyz, res=64):
    """LaS-Comp's voxelize_unit_cube (open_upper_bound=False) on numpy: floor((x + 0.5) res), clamped."""
    keep = np.all((xyz >= -0.5) & (xyz <= 0.5), axis=1)
    idx = np.clip(np.floor((xyz[keep] + 0.5) * res).astype(int), 0, res - 1)
    grid = np.zeros((res,) * 3, bool)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid


def random_grids(seed=0, res=128, n_known=400):
    """known = random voxels; free / other / outside = disjoint random sets, with some `other` on known voxels (a
    voxel can hold Gaussians of two labels)."""
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 5, (res,) * 3)  # 0 unknown, 1 free, 2 other, 3 outside, 4 unknown
    known = np.zeros((res,) * 3, bool)
    known.reshape(-1)[rng.choice(res ** 3, n_known, replace=False)] = True
    return {"known": known, "free": (kind == 1) & ~known, "other": kind == 2, "outside": (kind == 3) & ~known}


# ------------------------------------------------------------------------------------------------- partial
def test_partial_points_are_the_known_voxel_centres(lc):
    known = np.zeros((128,) * 3, bool)
    known[0, 0, 0] = known[127, 5, 64] = True
    p = lc.partial_points(known)
    assert p.shape == (2, 3)
    np.testing.assert_allclose(p, [[-0.5 + 1 / 256, -0.5 + 1 / 256, -0.5 + 1 / 256],
                                   [0.5 - 1 / 256, -0.5 + 11 / 256, 1 / 256]])
    assert np.abs(p).max() < 0.5  # inside the cube: nothing is dropped by the voxeliser


def test_partial_voxelises_to_the_pooled_known_grid(lc):
    g = random_grids(1)
    np.testing.assert_array_equal(lascomp_voxels(lc.partial_points(g["known"])), lc.known_grid(g))
    assert lc.known_grid(g).sum() <= g["known"].sum()


def test_partial_grid_drops_stray_voxels_only(lc):
    known = np.zeros((128,) * 3, bool)
    known[20:40, 20:40, 60:62] = True                 # the object: a 10 x 10 x 1 slab of 64^3 voxels
    known[100, 100, 100] = True                       # a stray voxel far away
    known[90:94, 10:12, 10:12] = True                 # 2 touching 64^3 voxels: still a stray
    part, dropped = lc.partial_grid(known, min_component=8)
    assert dropped == 3 and part.sum() == 20 * 20 * 2
    assert not part[100, 100, 100] and not part[90:94, 10:12, 10:12].any() and part[20:40, 20:40, 60:62].all()
    assert not (part & ~known).any()
    same, dropped = lc.partial_grid(known, min_component=1)       # off
    assert dropped == 0 and (same == known).all()
    tiny = np.zeros((128,) * 3, bool)
    tiny[0, 0, 0] = True                                          # nothing reaches the size: keep everything
    assert lc.partial_grid(tiny, min_component=8)[0].sum() == 1
    # diagonal neighbours count as connected (26-neighbourhood)
    diag = np.zeros((128,) * 3, bool)
    for i in range(10):
        diag[2 * i, 2 * i, 2 * i] = True
    part, dropped = lc.partial_grid(diag, min_component=8)
    assert dropped == 0 and (part == diag).all()


def test_partial_ply_round_trip(lc, tmp_path):
    from plyfile import PlyData
    p = lc.partial_points(random_grids(2, n_known=50)["known"])
    lc.write_points_ply(str(tmp_path / "partial.ply"), p)
    v = PlyData.read(str(tmp_path / "partial.ply")).elements[0]  # the authors read elements[0]["x" / "y" / "z"]
    np.testing.assert_allclose(np.stack([v["x"], v["y"], v["z"]], 1), p, atol=1e-7)


# ------------------------------------------------------------------------------------------------- orientation
@pytest.mark.parametrize("yaw", [0, 90, 180, 270])
def test_rot_z90_is_exact_and_matches_rot_z(lc, yaw):
    R = lc.rot_z90(yaw)
    assert set(np.unique(np.abs(R))) <= {0.0, 1.0}
    np.testing.assert_allclose(R, rot_z(yaw), atol=1e-12)
    np.testing.assert_allclose(lc.rot_z90(30.0), rot_z(30.0))


def test_orientations_are_the_24_cube_rotations_upright_first(lc):
    assert list(lc.TILTS)[0] == "+z"
    cands = lc.orientations()
    names = [c[0] for c in cands]
    assert len(cands) == 24 and len(set(names)) == 24
    assert names[:4] == ["+zup_yaw000", "+zup_yaw090", "+zup_yaw180", "+zup_yaw270"]  # the old yaw-only search
    for (name, tilt, yaw, M), want in zip(cands[:4], (0, 90, 180, 270)):
        assert tilt == "+z" and yaw == want
        np.testing.assert_array_equal(M, lc.rot_z90(want))
    mats = np.stack([c[3] for c in cands])
    assert set(np.unique(mats)) == {-1.0, 0.0, 1.0}
    np.testing.assert_allclose(np.linalg.det(mats), 1.0)                       # proper rotations
    np.testing.assert_array_equal(mats @ mats.transpose(0, 2, 1), np.tile(np.eye(3), (24, 1, 1)))
    assert len({tuple(m.reshape(-1)) for m in mats}) == 24                     # all different: the whole group


def test_tilt_names_our_axis_that_becomes_the_generator_up(lc):
    axes = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}
    assert set(lc.TILTS) == set(axes)
    for name, tilt, yaw, M in lc.orientations():
        np.testing.assert_array_equal(M @ np.array(axes[tilt], float), [0.0, 0.0, 1.0])  # any yaw keeps the up
        assert name == f"{tilt}up_yaw{int(yaw):03d}"


def test_orientations_subsets(lc):
    assert [c[0] for c in lc.orientations(yaws=[0, 180], tilts=["+z"])] == ["+zup_yaw000", "+zup_yaw180"]
    names = [c[0] for c in lc.orientations(yaws=[90], tilts=["-x", "+z", "+y", "-x"])]
    assert names == ["-xup_yaw090", "+zup_yaw090", "+yup_yaw090"]  # the given order, no duplicate


def cams_around(frame, up_cube, n=8, pitch_deg=25.0, arc_deg=60.0):
    """n roll-free OpenCV cameras on an arc around the object, looking at its centre from above, in a world whose up
    is frame.R @ up_cube."""
    up = frame.R @ np.asarray(up_cube, float)
    a = np.cross(up, [0.3, 0.5, 0.8])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    cams = []
    for ang in np.deg2rad(np.linspace(-arc_deg / 2, arc_deg / 2, n)):
        horiz = np.cos(ang) * a + np.sin(ang) * b
        pos = frame.centre + 3.0 * (np.cos(np.deg2rad(pitch_deg)) * horiz + np.sin(np.deg2rad(pitch_deg)) * up)
        fwd = frame.centre - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        c2w = np.eye(4)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, fwd, pos
        cams.append({"c2w": c2w.tolist()})
    return cams


@pytest.mark.parametrize("up_cube,axis", [([0.0, 0.0, 1.0], "+z"), ([-0.28, 0.96, 0.07], "+y"),
                                          ([0.2, -0.1, -0.97], "-z"), ([0.95, 0.2, 0.2], "+x")])
def test_camera_up_reads_the_real_up_from_pitched_cameras(lc, up_cube, axis):
    """a forward-facing arc of cameras looking down: the mean camera up is tilted by the pitch, the normal of the
    right axes is not (3dovs_bench: the real up is the cube's +y)."""
    frame = ObjectFrame.from_sphere([1.0, -2.0, 0.5], 0.7, up=[0.1, 0.2, 1.0], forward=[1.0, 0.3, 0.0])
    up_cube = np.asarray(up_cube) / np.linalg.norm(up_cube)
    got = lc.camera_up(frame, cams_around(frame, up_cube))
    np.testing.assert_allclose(got, up_cube, atol=1e-6)
    assert lc.nearest_axis(got) == axis


def test_choose_tilts(lc):
    assert lc.choose_tilts(["auto"], "+z") == ["+z"]                              # upright frame: the 4 yaws only
    assert lc.choose_tilts(["auto"], "+y") == ["+y", "+z", "-z", "+x", "-x", "-y"]  # all 24, the cameras' up first
    assert lc.choose_tilts(["all"], "+y") == list(lc.TILTS)
    assert lc.choose_tilts(["-x", "+z", "-x"], "+y") == ["-x", "+z"]
    with pytest.raises(ValueError):
        lc.choose_tilts(["auto", "+z"], "+z")
    assert len(lc.orientations(tilts=lc.choose_tilts(["auto"], "+z"))) == 4
    assert len(lc.orientations(tilts=lc.choose_tilts(["auto"], "-x"))) == 24


def test_rotate_points_convention_and_inverse(lc):
    p = np.array([[0.3, 0.1, -0.2]])
    np.testing.assert_allclose(lc.rotate_points(p, lc.rot_z90(90)), [[-0.1, 0.3, -0.2]])  # q = Rz(90) p
    np.testing.assert_allclose(lc.rotate_points(p, lc.TILTS["+x"]), [[0.2, 0.1, 0.3]])    # our x is the model's z
    for _, _, _, M in lc.orientations():
        np.testing.assert_allclose(lc.unrotate_points(lc.rotate_points(p, M), M), p, atol=1e-12)
    M = rot_z(37.0)
    np.testing.assert_allclose(lc.unrotate_points(lc.rotate_points(p, M), M), p, atol=1e-12)


def test_rotate_grid_is_a_permutation_with_an_inverse(lc):
    grid = np.random.default_rng(3).random((16,) * 3) > 0.7
    for name, _, _, M in lc.orientations():
        rot = lc.rotate_grid(grid, M)
        assert rot.sum() == grid.sum(), name
        np.testing.assert_array_equal(lc.unrotate_grid(rot, M), grid)
        if name == "+zup_yaw000":
            np.testing.assert_array_equal(rot, grid)
        else:
            assert (rot != grid).any(), name


def test_rotate_grid_moves_a_voxel_like_its_centre(lc):
    grid = np.zeros((8,) * 3, bool)
    grid[7, 2, 1] = True                                    # centre p = (0.4375, -0.1875, -0.3125)
    rot = lc.rotate_grid(grid, lc.TILTS["+x"])              # q = (-p_z, p_y, p_x)
    assert np.argwhere(rot).tolist() == [[6, 2, 7]]


def test_rotated_points_and_rotated_grid_agree(lc):
    """the partial is rotated as points, the forbidden grid as a grid: both must land in the same voxels, at 64^3
    as at 128^3 (so a forbidden voxel never holds a rotated known point), for all 24 orientations."""
    g = random_grids(4)
    pts, k64, f64 = lc.partial_points(g["known"]), lc.known_grid(g), lc.forbid_grid(g)
    for name, _, _, M in lc.orientations():
        q = lc.rotate_points(pts, M)
        np.testing.assert_array_equal(splat(q, 128) > 0, lc.rotate_grid(g["known"], M), err_msg=name)
        np.testing.assert_array_equal(lascomp_voxels(q), lc.rotate_grid(k64, M), err_msg=name)
        assert not (lascomp_voxels(q) & lc.rotate_grid(f64, M)).any(), name
        # the voxel centres come back to the object cube
        idx = np.argwhere(lc.rotate_grid(k64, M))
        back = lc.unrotate_points((idx + 0.5) / 64 - 0.5, M)
        np.testing.assert_array_equal(splat(back, 64) > 0, k64, err_msg=name)


# ------------------------------------------------------------------------------------------------- forbid
def test_forbid_needs_all_eight_children_and_no_known(lc):
    z = np.zeros((128,) * 3, bool)
    g = {"known": z.copy(), "free": z.copy(), "other": z.copy(), "outside": z.copy()}
    g["free"][0:2, 0:2, 0:2] = True                       # voxel (0,0,0): all eight free -> forbidden
    g["free"][2:4, 0:2, 0:2] = True
    g["free"][2, 0, 0] = False                            # voxel (1,0,0): one child unknown -> not forbidden
    g["free"][4:6, 0:2, 0:1] = True                       # voxel (2,0,0): mixed free / other / outside -> forbidden
    g["other"][4:6, 0:1, 1:2] = True
    g["outside"][4:6, 1:2, 1:2] = True
    g["other"][6:8, 0:2, 0:2] = True                      # voxel (3,0,0): all other, but one child is also known
    g["known"][6, 0, 0] = True
    f = lc.forbid_grid(g)
    assert f.shape == (64, 64, 64) and f.dtype == bool
    assert f[0, 0, 0] and not f[1, 0, 0] and f[2, 0, 0] and not f[3, 0, 0]
    assert f.sum() == 2
    assert lc.known_grid(g).sum() == 1 and lc.known_grid(g)[3, 0, 0]


def test_forbid_never_overlaps_known_and_is_at_most_the_centre_rule(lc):
    g = random_grids(5)
    f, k = lc.forbid_grid(g), lc.known_grid(g)
    assert not (f & k).any()
    any_child = lc.pool(g["free"] | g["other"] | g["outside"], 64, np.any)
    assert not (f & ~any_child).any() and f.sum() < any_child.sum()
    with pytest.raises(ValueError):
        lc.pool(np.zeros((100,) * 3, bool), 64, np.any)


# ------------------------------------------------------------------------------------------------- image
def make_prep(tmp, render=True):
    v = tmp / "views"
    v.mkdir(parents=True)
    a = np.zeros((30, 40, 4), np.uint8)
    a[8:20, 10:22] = [255, 0, 0, 255]
    Image.fromarray(a).save(v / "rgba_00.png")
    Image.fromarray(np.full((30, 40, 3), [0, 255, 0], np.uint8)).save(v / "photo_00.png")
    vis = np.zeros((30, 40), np.uint8)
    vis[8:20, 10:16] = 255
    Image.fromarray(vis).save(v / "vis_00.png")
    if render:
        b = a.copy()
        b[8:20, 10:22, :3] = [0, 0, 255]
        Image.fromarray(b).save(v / "render_00.png")
    return str(tmp)


def test_choose_view_takes_the_largest_visible_area(lc):
    assert lc.choose_view([{"visible_px": 10}, {"visible_px": 30}, {"visible_px": 20}]) == 1
    assert lc.choose_view([{"visible_px": 30}, {"visible_px": 30}]) == 0


def test_run_table(lc):
    assert set(lc.RUNS) == {"lascomp_p1", "lascomp_p2", "lascomp_p3", "lascomp_p2mv"}
    assert lc.RUNS["lascomp_p1"] == {"cond": "photo_vis", "forbid": False, "views": "best"}
    assert lc.RUNS["lascomp_p2"]["cond"] == lc.RUNS["lascomp_p3"]["cond"] == "gw_render"
    assert [r for r, s in lc.RUNS.items() if s["forbid"]] == ["lascomp_p3"]
    assert [r for r, s in lc.RUNS.items() if s["views"] == "all"] == ["lascomp_p2mv"]


def test_cond_image_p1_is_the_photo_cut_by_the_visible_mask(lc, tmp_path):
    rgba, kind = lc.cond_image(make_prep(tmp_path), "00", "photo_vis")
    assert kind == "photo_vis" and rgba.shape == (30, 40, 4)
    assert (rgba[..., 3] > 0).sum() == 12 * 6                       # the visible half only
    assert (rgba[rgba[..., 3] > 0][:, :3] == [0, 255, 0]).all()     # photo pixels


def test_cond_image_p2_is_our_render_with_a_fallback(lc, tmp_path):
    rgba, kind = lc.cond_image(make_prep(tmp_path / "a"), "00", "gw_render")
    assert kind == "gw_render" and (rgba[10, 12] == [0, 0, 255, 255]).all()
    rgba, kind = lc.cond_image(make_prep(tmp_path / "b", render=False), "00", "gw_render")
    assert kind == "gw" and (rgba[10, 12] == [255, 0, 0, 255]).all()


# ------------------------------------------------------------------------------------------------- score, frame
def test_score_rows(lc):
    rows = [[1.0, 500, 100, 50], [0.5, 400, 0, 150]]  # t, voxels, known missed, in forbidden
    s = lc.score_rows(rows, 100)
    assert s == {"score": 1.5, "known_missed": 0.5, "spill": 1.0, "pred_voxels": 450.0, "steps_scored": 2}
    late = lc.score_rows(rows, 100, tmax=0.9)                     # only the steps with t <= 0.9 count
    assert late == {"score": 1.5, "known_missed": 0.0, "spill": 1.5, "pred_voxels": 400.0, "steps_scored": 1}
    assert lc.score_rows(rows, 100, tmax=0.1) == s                # no step that late: all of them


def test_rank_probes_keeps_the_best_and_upright_on_a_tie(lc):
    names = [c[0] for c in lc.orientations()]
    scores = {n: 1.0 for n in names}
    assert lc.rank_probes(names, scores, 2) == ["+zup_yaw000", "+zup_yaw090"]      # all equal: the first upright ones
    scores["+xup_yaw180"] = 0.2
    scores["+zup_yaw270"] = 0.5
    assert lc.rank_probes(names, scores, 2) == ["+xup_yaw180", "+zup_yaw270"]
    assert lc.rank_probes(names, scores, 1) == ["+xup_yaw180"]
    assert lc.rank_probes(names, scores, 3) == ["+xup_yaw180", "+zup_yaw270", "+zup_yaw000"]


def test_step_score_counts_before_the_replacement(lc):
    torch = pytest.importorskip("torch")
    known = torch.zeros((4, 4, 4), dtype=torch.bool)
    forbid = torch.zeros((4, 4, 4), dtype=torch.bool)
    known[0, 0, :3] = True
    forbid[3] = True
    pred = torch.zeros((1, 1, 4, 4, 4))
    pred[0, 0, 0, 0, 0] = 1.0      # one known voxel hit, two missed
    pred[0, 0, 3, 0, :2] = 1.0     # two voxels in forbidden space
    pred[0, 0, 1, 1, 1] = 1.0
    s = lc.StepScore(known, forbid)
    s(0.75, pred)
    assert s.rows == [[0.75, 4, 2, 2]]
    probe = lc.StepScore(known, forbid, max_steps=2)       # a probe stops the sampling loop after its steps
    probe(1.0, pred)
    with pytest.raises(lc.ProbeDone):
        probe(0.99, pred)
    assert len(probe.rows) == 2


def test_to_world_puts_the_generator_cube_back_on_the_object(lc):
    frame = ObjectFrame.from_sphere([1.0, -2.0, 0.5], 0.7, up=[0.1, 0.2, 1.0], forward=[1.0, 0.3, 0.0])
    p = np.array([[0.25, -0.1, 0.3], [0.0, 0.0, 0.0]])
    for name, _, _, M in lc.orientations():
        g = {"xyz": lc.rotate_points(p, M), "scale": np.full((2, 3), 0.01), "opacity": np.array([[0.5], [1.0]]),
             "rotation": np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)), "f_dc": np.zeros((2, 1, 3))}
        w = lc.to_world(g, frame, M)
        np.testing.assert_allclose(w["xyz"], frame.to_world(p), atol=1e-5, err_msg=name)
        np.testing.assert_allclose(w["scale"], 0.01 * frame.scale, rtol=1e-6)
        assert w["opacity"].shape == (2,) and w["f_dc"].shape == (2, 3)
        # an identity Gaussian in the generator cube carries the cube's axes into the world
        np.testing.assert_allclose(quat_to_mat(w["rotation"])[0], frame.R @ M.T, atol=1e-6, err_msg=name)
        assert all(v.dtype == np.float32 for v in w.values())


def test_voxel_centres_of_the_structure_round_trip(lc):
    idx = np.array([[0, 0, 0], [63, 10, 32]])
    c = (idx + 0.5) / 64 - 0.5
    np.testing.assert_allclose(c, voxel_centres(64).reshape(64, 64, 64, 3)[idx[:, 0], idx[:, 1], idx[:, 2]])
