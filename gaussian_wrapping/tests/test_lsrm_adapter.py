"""CPU tests of the LSRM adapter's geometry (gaussian_wrapping/completion/lsrm_complete.py), numpy only.

    python -m pytest -q gaussian_wrapping/tests/test_lsrm_adapter.py      (gaussian_wrapping env, no GPU)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "completion"))

from lsrm_complete import (LSRM_RADIUS, RES, RES_STEP, Similarity, auto_res, cv_to_gl, frame_views,  # noqa: E402
                           project_gl, warp_view)


def random_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def cameras_around(centre, n, rng, dist=(2.0, 4.0)):
    """OpenCV c2w looking roughly at centre (a few degrees off, random roll), and a 779 x 520 K."""
    c2w = []
    for _ in range(n):
        d = rng.normal(size=3)
        eye = centre + d / np.linalg.norm(d) * rng.uniform(*dist)
        f = centre + rng.normal(scale=0.2, size=3) - eye
        f /= np.linalg.norm(f)
        x = np.cross(f, rng.normal(size=3))
        x /= np.linalg.norm(x)
        m = np.eye(4)
        m[:3, :3] = np.stack([x, np.cross(f, x), f], 1)  # OpenCV: x right, y down, z forward
        m[:3, 3] = eye
        c2w.append(m)
    K = np.array([[808.0, 0, 389.5], [0, 811.0, 260.0], [0, 0, 1]])
    return np.stack(c2w), K


def test_opencv_opengl_round_trip():
    rng = np.random.default_rng(0)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = random_rot(rng), rng.normal(size=3)
    gl = cv_to_gl(m)
    assert np.allclose(cv_to_gl(gl), m)
    assert np.allclose(gl[:, 0], m[:, 0]) and np.allclose(gl[:, 1:3], -m[:, 1:3]) and np.allclose(gl[:, 3], m[:, 3])
    p = m[:3, :3] @ np.array([0.1, -0.2, 3.0]) + m[:3, 3]  # in front of the OpenCV camera
    cam_gl = (p - gl[:3, 3]) @ gl[:3, :3]
    assert cam_gl[2] < 0 and np.isclose(cam_gl[1], 0.2)  # OpenGL looks down -z, y up


def test_similarity_round_trip():
    rng = np.random.default_rng(1)
    centre, radius = rng.normal(size=3), 1.44
    sim = Similarity(centre, LSRM_RADIUS / radius)
    x = rng.normal(size=(100, 3))
    assert np.allclose(sim.to_world(sim.to_lsrm(x)), x)
    M = sim.world_from_lsrm()
    y = sim.to_lsrm(x)
    assert np.allclose(y @ M[:3, :3].T + M[:3, 3], x)
    assert np.allclose(sim.to_lsrm(centre), 0)
    assert np.isclose(np.linalg.norm(sim.to_lsrm(centre + [radius, 0, 0])), 0.5)  # the loader's bbox radius


def test_centre_projects_to_image_centre():
    rng = np.random.default_rng(2)
    centre, radius, res = np.array([0.3, 1.5, -0.7]), 0.8, 768
    c2w, _ = cameras_around(centre, 8, rng)
    axes, tan_half, tan_each = frame_views(c2w, centre, radius)
    assert tan_half >= tan_each.max()
    for i in range(len(c2w)):
        gl = np.eye(4)
        gl[:3, :3], gl[:3, 3] = axes[i], c2w[i, :3, 3]
        uv, z = project_gl(centre[None], gl, tan_half, res)
        assert z[0] > 0 and np.allclose(uv[0], res / 2)
        # roll kept: the re-aimed up axis stays close to the photo's up
        assert axes[i][:, 1] @ -c2w[i, :3, 1] > 0.9
        # the whole sphere fits the shared fov
        d = rng.normal(size=(500, 3))
        pts = centre + radius * d / np.linalg.norm(d, axis=1, keepdims=True)
        uv, z = project_gl(pts, gl, tan_half, res)
        assert (z > 0).all() and (uv >= 0).all() and (uv <= res).all()


def test_warp_moves_a_dot_to_its_projection():
    rng = np.random.default_rng(3)
    centre, radius, res = np.zeros(3), 0.5, 256
    c2w, K = cameras_around(centre, 3, rng, dist=(2.0, 2.5))
    axes, tan_half, _ = frame_views(c2w, centre, radius)
    P = centre + np.array([0.15, -0.1, 0.2])
    for i in range(len(c2w)):
        cam = (P - c2w[i, :3, 3]) @ c2w[i, :3, :3]
        u, v = K[0, 0] * cam[0] / cam[2] + K[0, 2], K[1, 1] * cam[1] / cam[2] + K[1, 2]
        img = np.zeros((520, 779, 1))
        img[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3] = 1.0  # a 5 px dot around P's pixel
        w = warp_view(img, c2w[i], K, axes[i], tan_half, res)[..., 0]
        gl = np.eye(4)
        gl[:3, :3], gl[:3, 3] = axes[i], c2w[i, :3, 3]
        (pu, pv), = project_gl(P[None], gl, tan_half, res)[0]
        ys, xs = np.nonzero(w > 0.5)
        assert len(xs) > 0
        assert abs(xs.mean() + 0.5 - pu) < 1.5 and abs(ys.mean() + 0.5 - pv) < 1.5


def test_auto_res_keeps_the_photo_focal():
    K = np.array([[[808.0, 0, 389.5], [0, 811.0, 260.0], [0, 0, 1]]] * 2)
    tan_half = np.tan(np.deg2rad(55.94) / 2)
    res = auto_res(tan_half, K)
    assert res % RES_STEP == 0 and res >= RES
    assert res / (2 * tan_half) >= 811.0 > (res - RES_STEP) / (2 * tan_half)  # smallest step with no downsampling
    assert auto_res(np.tan(np.deg2rad(20) / 2), K) == RES  # a narrow fov never goes below RES
