"""CPU tests of the object-completion geometry (gaussian_wrapping/completion/, completion_mesh.py).

    python -m pytest -q gaussian_wrapping/tests/test_completion.py      (gaussian_wrapping env, no GPU)
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from completion.frame import (ObjectFrame, lookup, mat_to_quat, quat_mul, quat_to_mat, rot_z, splat,  # noqa: E402
                              voxel_centres, voxel_index)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frame_round_trip_and_handedness():
    rng = np.random.default_rng(0)
    f = ObjectFrame.from_sphere([1.0, -2.0, 3.0], 0.7, up=[0.1, 0.2, 1.0], forward=[1.0, 0.3, -0.2])
    assert np.allclose(f.R.T @ f.R, np.eye(3)) and np.isclose(np.linalg.det(f.R), 1.0)
    assert np.allclose(f.R[:, 2], np.array([0.1, 0.2, 1.0]) / np.linalg.norm([0.1, 0.2, 1.0]))
    x = rng.normal(size=(100, 3))
    assert np.allclose(f.to_world(f.to_obj(x)), x)
    # the object sphere fills PAD_FILL of the cube
    assert np.isclose(np.linalg.norm(f.to_obj(f.centre + 0.7 * f.R[:, 0])), 0.49)


def test_voxel_conventions():
    res = 8
    c = voxel_centres(res)
    idx, inside = voxel_index(c, res)
    assert inside.all()
    assert np.array_equal(np.ravel_multi_index(idx.T, (res,) * 3), np.arange(res ** 3))  # C order of (i, j, k)
    g = splat(c[[5, 77, 300]], res) > 0
    assert g.sum() == 3 and lookup(g, c[[5, 77, 300]]).all() and not lookup(g, np.array([[0.7, 0, 0]]))[0]


def test_quaternions_match_matrices():
    rng = np.random.default_rng(1)
    for _ in range(20):
        R = Rotation.random(random_state=rng).as_matrix()
        q = mat_to_quat(R)
        assert np.allclose(quat_to_mat(q[None])[0], R, atol=1e-9)
    a, b = Rotation.random(2, random_state=rng).as_matrix()
    qa, qb = mat_to_quat(a), mat_to_quat(b)
    assert np.allclose(quat_to_mat(quat_mul(qa, qb[None]))[0], a @ b, atol=1e-9)


def test_trellis_grid_mapping_follows_the_yaw():
    tc = load("trellis_complete", GW / "completion" / "trellis_complete.py")
    res = 128
    known = np.zeros((res,) * 3, bool)
    known[100:110, 60:68, 60:68] = True  # a block on the +x side of the object cube
    grids = {"known": known, "free": np.zeros_like(known), "other": np.zeros_like(known)}
    for yaw in (0, 90, 180, 270):
        k64, forbid = tc.grids_64(grids, yaw, device="cpu")
        q = (np.argwhere(k64.cpu().numpy()) + 0.5) / 64 - 0.5
        p = q @ rot_z(yaw)  # p = Rz(yaw)^T q
        assert len(q) > 0 and lookup(known, p).mean() > 0.6
        expect = rot_z(yaw) @ np.array([0.33, 0.0, 0.0])
        assert np.allclose(q.mean(0)[:2], expect[:2], atol=0.05)


def test_trellis_world_mapping_inverts_the_grid_mapping():
    """a Gaussian at TRELLIS cube q lands at world c + s R Rz(yaw)^T q, its rotation composed the same way."""
    f = ObjectFrame.from_sphere([0.5, 0.5, 0.5], 2.0, up=[0, 0, 1], forward=[0, 1, 0])
    yaw = 90.0
    Rq2w = f.R @ rot_z(yaw).T
    q = np.array([[0.2, -0.1, 0.3]])
    xyz = f.centre + f.scale * q @ Rq2w.T
    assert np.allclose(f.to_obj(xyz), q @ rot_z(yaw))


def test_insert_points_keeps_untouched_tets():
    pytest.importorskip("trimesh")
    cm = load("completion_mesh", GW / "completion_mesh.py")
    rng = np.random.default_rng(2)
    pts = rng.uniform(-1, 1, size=(400, 3))
    tri = Delaunay(pts)
    labels = (pts[tri.simplices].mean(1)[:, 0] > 0).astype(np.int64)
    tets = {"points": pts, "simplices": tri.simplices.astype(np.int64), "tet_labels": labels}
    new = rng.uniform(0.6, 0.9, size=(10, 3))
    p2, simp, nbr, lab, changed = cm.insert_points(tets, new)
    assert len(p2) == 410 and simp.shape[1] == 4 and nbr.shape == simp.shape
    # tets far from the inserted points are unchanged and keep their label exactly
    far = np.all(p2[simp].max(1) < 0.3, axis=1)
    assert far.any() and not changed[far].any()
    bary = p2[simp].mean(1)
    assert np.array_equal(lab[far], (bary[far, 0] > 0).astype(np.int64))
    # re-triangulated tets take the label of the old tet that contains their barycentre
    assert changed.any()
    j = tri.find_simplex(bary[changed])
    assert (j >= 0).all() and np.array_equal(lab[changed], labels[j])


def test_colour_affine_recovers_a_gain():
    cm = load("completion_mesh_c", GW / "completion_mesh.py")
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, size=(500, 3))
    y = 1.2 * x + 0.05
    coef = cm.colour_affine(x, y)
    assert all(np.isclose(a, 1.2, atol=1e-6) and np.isclose(b, 0.05, atol=1e-6) for a, b in coef)


def test_fit_similarity_yaw_recovers_partial():
    from completion.frame import fit_similarity_yaw, rot_z
    def box_surface(rng, lo, hi, n):  # Gaussians sit on surfaces: volume samples leave the scale unconstrained
        p = rng.uniform(lo, hi, (n, 3))
        ax, side = rng.integers(0, 3, n), rng.integers(0, 2, n)
        p[np.arange(n), ax] = np.where(side, np.array(hi)[ax], np.array(lo)[ax])
        return p

    rng = np.random.default_rng(0)
    # an asymmetric "complete" object: a box plus an arm
    full = np.concatenate([box_surface(rng, [-0.3, -0.15, -0.1], [0.3, 0.15, 0.1], 4000),
                           box_surface(rng, [0.3, -0.05, 0.0], [0.45, 0.05, 0.2], 800)])
    partial = full[full[:, 1] > -0.05]  # one side never seen
    s, R, t = 1.7, rot_z(70), np.array([0.05, -0.02, 0.03])
    gen = full @ (s * R).T + t  # the generator's copy, in its own frame
    s_, R_, t_, err = fit_similarity_yaw(partial, gen)
    assert abs(s_ - s) < 0.05 and np.abs(R_ - R).max() < 0.05 and np.abs(t_ - t).max() < 0.02, (s_, R_, t_)



def test_fit_similarity_yaw_ignores_dense_cluster():
    # the generator output has a dense cluster (many small Gaussians in one part); free-scale ICP shrank the partial
    # cloud onto it (kitchen: s ~ 0.6 instead of ~1.4). The height-fixed scale must not.
    from completion.frame import fit_similarity_yaw, rot_z
    rng = np.random.default_rng(1)

    def box_surface(lo, hi, n):
        lo, hi = np.array(lo), np.array(hi)
        p = rng.uniform(lo, hi, (n, 3))
        ax, side = rng.integers(0, 3, n), rng.integers(0, 2, n)
        p[np.arange(n), ax] = np.where(side, hi[ax], lo[ax])
        return p

    full = np.concatenate([box_surface([-0.3, -0.15, -0.1], [0.3, 0.15, 0.1], 4000),
                           box_surface([0.3, -0.05, 0.0], [0.45, 0.05, 0.2], 800)])
    partial = full[full[:, 1] > -0.05]
    blob = rng.normal([-0.2, -0.1, 0.0], 0.03, (2500, 3))  # dense cluster on the unseen side
    s, R, t = 1.4, rot_z(150), np.array([0.02, 0.01, -0.03])
    gen = np.concatenate([full, blob]) @ (s * R).T + t
    s_, R_, t_, err = fit_similarity_yaw(partial, gen)
    dyaw = abs((np.degrees(np.arctan2(R_[1, 0], R_[0, 0])) - 150 + 180) % 360 - 180)
    assert abs(s_ - s) < 0.06 and dyaw < 20, (s_, dyaw)  # nearly symmetric box: no flip, yaw within 20 deg


def _look_c2w(eye, target, up=np.array([0.0, 0.0, 1.0])):
    f = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(f, x), f], 1)  # OpenCV: x right, y down, z forward
    m[:3, 3] = eye
    return m


def test_estimate_up_360_and_forward_facing():
    from completion.frame import estimate_up
    g = np.array([0.0, 0.0, 1.0])
    # 360 capture pitched down ~35 deg: the right axes alone give gravity
    ring = [_look_c2w(np.array([3 * np.cos(a), 3 * np.sin(a), 2.0]), np.zeros(3)) for a in np.linspace(0, 6, 20)]
    up, src = estimate_up(ring)
    assert src == "camera_right_axes" and up @ g > 0.999
    # forward-facing, pitched down 45 deg: the mean camera up is 45 deg off, the ground plane fixes it
    ff = [_look_c2w(np.array([dx, -3.0, 3.0]), np.zeros(3)) for dx in np.linspace(-0.5, 0.5, 10)]
    cam_up = -np.mean([m[:3, 1] for m in ff], 0)
    assert np.degrees(np.arccos(cam_up @ g / np.linalg.norm(cam_up))) > 40
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(-2, 2, (3000, 2)), rng.normal(0, 0.005, 3000)]
    clutter = rng.uniform(-0.3, 0.3, (500, 3)) + [0, 0, 0.3]  # the object
    up, src = estimate_up(ff, np.concatenate([ground, clutter]), np.array([0, 0, 0.3]), 0.5)
    assert src == "ground_plane" and up @ g > 0.995, (up, src)
