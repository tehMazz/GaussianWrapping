"""CPU tests of the union completion selection (completion/union.py) and the moved registration helper.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_union.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
from frame import (ObjectFrame, mat_to_quat, quat_mul, register_gen_to_observed, rot_z,  # noqa: E402
                   voxel_centres)
from union import attached_voxels, two_wall, union_select, union_veto  # noqa: E402

RES = 16


def empty_grids():
    z = np.zeros((RES,) * 3, bool)
    return {"known": z.copy(), "free": z.copy(), "other": z.copy(), "outside": z.copy(), "unknown": ~z}


def frame():
    return ObjectFrame([0.0, 0.0, 10.0], np.eye(3), 1.0)  # cube [-0.5, 0.5]^3 around (0, 0, 10)


def view(depth_value, sil_all=True):
    """one camera at the origin looking down +z (OpenCV), wide enough to see the whole cube."""
    W = H = 64
    K = np.array([[200.0, 0, W / 2], [0, 200.0, H / 2], [0, 0, 1]])
    return (np.eye(4), K, W, H, np.full((H, W), depth_value, np.float32), np.full((H, W), sil_all))


def test_depth_zero_is_never_free():
    g = empty_grids()
    V = union_veto(frame(), g, [view(0.0), view(0.0)])
    assert not V["valid_free"].any() and not V["veto"].any()


def test_valid_depth_vetoes_only_in_front():
    g = empty_grids()
    V = union_veto(frame(), g, [view(10.0), view(10.0)], free_margin=1.5)
    z = voxel_centres(RES)[:, 2].reshape((RES,) * 3)  # object z = world z - 10
    edge = 1.0 / RES
    assert V["valid_free"][z < -1.5 * edge].all() and not V["valid_free"][z >= 0].any()
    one = union_veto(frame(), g, [view(10.0)], min_free_views=2)  # 1 view < min_free_views
    assert not one["valid_free"].any()


def test_hull_needs_two_views():
    g = empty_grids()
    out = view(0.0, sil_all=False)
    assert union_veto(frame(), g, [out, out])["hull_out"].all()
    assert not union_veto(frame(), g, [out, view(0.0)])["hull_out"].any()


def test_precedence_seam_veto_fill():
    g = empty_grids()
    g["known"][2:5, 2:14, 2:14] = True  # a wall at low x
    veto = np.zeros_like(g["known"])
    veto[12:, :, :] = True  # far x is known empty
    pts = voxel_centres(RES).reshape(RES, RES, RES, 3)
    t1 = {"xyz": frame().to_world(np.stack([pts[5, 8, 8], pts[7, 8, 8], pts[13, 8, 8]])), "opacity": np.ones(3)}
    t2 = {"xyz": frame().to_world(np.stack([pts[8, 8, 8], pts[10, 8, 8]])), "opacity": np.ones(2)}
    take1, take2, _ = union_select(frame(), g, veto, t1, t2, seam_vox=1, fill_seam_vox=2, attached=False,
                                   floor_vox=10)
    assert take1.tolist() == [False, True, False]  # in the seam / allowed / vetoed
    assert take2.tolist() == [False, True]  # within 2 voxels of the taken T1 / beyond


def test_attached_drops_floaters():
    occ = np.zeros((RES,) * 3, bool)
    occ[3:6, 3:6, 3:6] = True
    occ[12:14, 12:14, 12:14] = True
    near = np.zeros_like(occ)
    near[2, 4, 4] = True
    near[3, 4, 4] = True
    keep = attached_voxels(occ, near)
    assert keep[4, 4, 4] and not keep[12, 12, 12]


def test_two_wall_closed_vs_open():
    occ = np.zeros((RES,) * 3, bool)
    occ[2:14, 2:14, 2] = occ[2:14, 2:14, 13] = True
    assert two_wall(occ)[2] == 1.0
    occ[2:14, 2:14, 13] = False
    assert two_wall(occ)[2] == 0.0


def test_register_gen_to_observed_round_trip():
    rng = np.random.default_rng(0)
    f = ObjectFrame([1.0, 2.0, 3.0], np.eye(3), 2.0)
    box = rng.uniform([-0.2, -0.1, -0.15], [0.2, 0.1, 0.15], (4000, 3))
    box = box[(np.abs(box) > [0.18, 0.08, 0.13]).any(1)]  # a hollow box shell
    obs = box[box[:, 1] < 0.02]  # partial: one side missing
    s, yaw, t = 1.2, 35.0, np.array([0.02, -0.03, 0.01])
    R = rot_z(yaw)
    gen_p = s * box @ R.T + t
    q0 = np.tile([1.0, 0, 0, 0], (len(gen_p), 1))
    g = {"xyz": f.to_world(gen_p), "opacity": np.ones(len(gen_p)), "rotation": quat_mul(mat_to_quat(R), q0),
         "scale": np.full((len(gen_p), 3), 0.01 * s), "f_dc": np.zeros((len(gen_p), 3))}
    out, info = register_gen_to_observed(g, f, f.to_world(obs))
    assert abs(info["scale"] - s) < 0.06
    err = np.linalg.norm(f.to_obj(out["xyz"]) - box, axis=1)
    assert np.median(err) < 0.02
    assert np.allclose(np.abs(out["rotation"][:, 0]), 1.0, atol=0.05)  # rotation undone
