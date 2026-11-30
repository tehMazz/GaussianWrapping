"""CPU tests of the gen7 ReconViaGen arm (completion/reconviagen_complete.py): everything that needs no model.

    python -m pytest -q gaussian_wrapping/tests/test_completion_rvg.py      (gaussian_wrapping env, no GPU)

Input selection per run, the crop window of ReconViaGen's preprocess_image, our cameras mapped into the TRELLIS cube
(round trip through the world frame of the written Gaussians), known -> 64^3, the masked Dice guidance, the
strength-map start and the constrained sampling loop on toy models. ReconViaGen itself is imported only inside
load_pipeline, so the module loads here without it.
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

GW = Path(__file__).resolve().parents[1]
REPO = GW.parent
sys.path.insert(0, str(GW))

from completion.frame import ObjectFrame, rot_z  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rc():
    return load("reconviagen_complete", GW / "completion" / "reconviagen_complete.py")


# ------------------------------------------------------------------------------------------------- inputs
CENTRE = np.array([0.0, 0.0, 5.0])


def cam_at(azimuth_deg):
    """a c2w (identity axes: only the position matters here) 3 units from CENTRE at this azimuth."""
    c2w = np.eye(4)
    c2w[:3, 3] = CENTRE + 3 * np.array([np.sin(np.radians(azimuth_deg)), -np.cos(np.radians(azimuth_deg)), 0.0])
    return c2w.tolist()


def make_prep(tmp, n=3, render=True, orbit=(900, 400, 500, 100)):
    """A prep dir with n 40 x 30 views (cameras at azimuth 0): rgba = a red 12 x 12 square, photo = green, vis = its
    left half; render_<i> (blue square) if render; views_orbit with one obs_<i>.png per entry of orbit (alpha area in
    px), its camera at azimuth 60 deg x i."""
    v = tmp / "views"
    v.mkdir(parents=True)
    (tmp / "object.json").write_text(json.dumps({"sphere_centre": CENTRE.tolist()}))
    cams = []
    for i in range(n):
        name = f"{i:02d}"
        a = np.zeros((30, 40, 4), np.uint8)
        a[8:20, 10:22] = [255, 0, 0, 255]
        Image.fromarray(a).save(v / f"rgba_{name}.png")
        Image.fromarray(np.full((30, 40, 3), [0, 255, 0], np.uint8)).save(v / f"photo_{name}.png")
        vis = np.zeros((30, 40), np.uint8)
        vis[8:20, 10:16] = 255
        Image.fromarray(vis).save(v / f"vis_{name}.png")
        if render:
            b = a.copy()
            b[8:20, 10:22, :3] = [0, 0, 255]
            Image.fromarray(b).save(v / f"render_{name}.png")
        cams.append({"name": name, "c2w": cam_at(0.0), "K": [[30.0, 0, 20], [0, 30.0, 15], [0, 0, 1]],
                     "W": 40, "H": 30, "visible_px": 72, "occluded_px": 72})
    (v / "cams.json").write_text(json.dumps(cams))
    if orbit:
        o = tmp / "views_orbit"
        o.mkdir()
        ocams = []
        for i, px in enumerate(orbit):
            a = np.zeros((40, 40, 4), np.uint8)
            a.reshape(-1, 4)[:px] = [9, 9, 9, 255]
            Image.fromarray(a).save(o / f"obs_{i:02d}.png")
            ocams.append({"name": f"{i:02d}", "c2w": cam_at(60.0 * i), "K": [[50.0, 0, 20], [0, 50.0, 20], [0, 0, 1]],
                          "W": 40, "H": 40, "elevation": 0.0, "azimuth": 60.0 * i})
        (o / "cams.json").write_text(json.dumps(ocams))
    return str(tmp)


def test_runs_are_the_fixed_names(rc):
    assert {r: s["mode"] for r, s in rc.RUNS.items()} == {
        "rvg_p1": "free", "rvg_p2": "free", "rvg_p2o": "free", "rvg_p3": "pinned", "rvg_p3i": "invert",
        "rvg_p3r": "refine", "rvg_p3t": "pinned", "rvg_p3it": "invert", "rvg_p3rt": "refine"}
    assert [r for r, s in rc.RUNS.items() if s.get("frame") == "model"] == ["rvg_p3t", "rvg_p3it", "rvg_p3rt"]
    assert {s["kind"] for r, s in rc.RUNS.items() if r != "rvg_p1"} == {"gw_render"} and rc.RUNS["rvg_p1"]["kind"] == "photo_vis"


def test_select_inputs_kinds(rc, tmp_path):
    prep = make_prep(tmp_path)
    kind, views = rc.select_inputs(prep, "rvg_p1")
    assert kind == "photo_vis" and [v["name"] for v in views] == ["00", "01", "02"]
    im = rc.load_view(prep, views[0])  # the photo (green) cut by the visible mask (left half of the square)
    assert im.shape == (30, 40, 4) and int((im[..., 3] > 0).sum()) == 72 and tuple(im[10, 12]) == (0, 255, 0, 255)
    for run in ("rvg_p2", "rvg_p3", "rvg_p3i", "rvg_p3r", "rvg_p3t", "rvg_p3it", "rvg_p3rt"):
        kind, views = rc.select_inputs(prep, run)
        assert kind == "gw_render" and len(views) == 3 and all(v["kind"] == "gw_render" for v in views)
        assert tuple(rc.load_view(prep, views[1])[10, 12]) == (0, 0, 255, 255)  # the render, not the photo
    assert len(rc.select_inputs(prep, "rvg_p2", max_views=2)[1]) == 2


def test_gw_render_falls_back_to_gw_for_the_whole_object(rc, tmp_path):
    prep = make_prep(tmp_path, render=True)
    (tmp_path / "views" / "render_01.png").unlink()  # one missing file -> every view is the composite
    kind, views = rc.select_inputs(prep, "rvg_p2")
    assert kind == "gw" and all(v["kind"] == "gw" for v in views)
    assert tuple(rc.load_view(prep, views[0])[10, 12]) == (255, 0, 0, 255)
    assert rc.select_inputs(prep, "rvg_p1")[0] == "photo_vis"  # P1 never falls back


def test_orbit_views_are_kept_by_alpha_area_and_side(rc, tmp_path):
    """orbit views 00..03: alpha 900 / 400 / 500 / 100 px, 0 / 60 / 120 / 180 deg from the prep cameras."""
    assert rc.orbit_keep({"a": 900, "b": 400, "c": 500, "d": 100}, 0.5) == ["a", "c"]
    assert rc.orbit_keep({"a": 0}, 0.5) == [] and rc.orbit_keep({}, 0.5) == []
    ang = rc.view_angles([cam_at(a) for a in (0, 60, 120, 180, 300)], [cam_at(0), cam_at(20)], CENTRE)
    assert np.allclose(ang, [0, 40, 100, 160, 60])
    prep = make_prep(tmp_path)
    kind, views = rc.select_inputs(prep, "rvg_p2o")  # defaults: half the largest area, within 45 deg
    assert kind == "gw_render" and [v["name"] for v in views] == ["00", "01", "02", "o00"]
    assert views[3]["kind"] == "orbit" and views[3]["K"][0][0] == 50.0 and np.isclose(views[3]["angle"], 0)
    assert rc.load_view(prep, views[3]).shape == (40, 40, 4)
    names = lambda **k: [v["name"] for v in rc.select_inputs(prep, "rvg_p2o", **k)[1][3:]]  # noqa: E731
    assert names(orbit_max_angle=180) == ["o00", "o02"]  # the area rule alone
    assert names(orbit_min_cover=0.1) == ["o00"]  # the side rule alone (45 deg): the far side shows the front from behind
    assert names(orbit_min_cover=0.1, orbit_max_angle=75) == ["o00", "o01"]
    assert names(orbit_min_cover=0.1, orbit_max_angle=180) == ["o00", "o01", "o02", "o03"]
    assert len(rc.select_inputs(prep, "rvg_p2")[1]) == 3  # only rvg_p2o reads the orbit


def stock_crop(rgba):
    """The geometry of ReconViaGen's preprocess_image (trellis_image_to_3d.py, RGBA input), with PIL: crop the bbox
    square cut at the border, paste it centred on a transparent square. -> the padded square before the 518 resize."""
    img = Image.fromarray(rgba)
    alpha = rgba[..., 3]
    bbox = np.argwhere(alpha > 0.8 * 255)
    bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
    center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
    size = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 1.1)
    box = (int(center[0] - size // 2), int(center[1] - size // 2), int(center[0] + size // 2), int(center[1] + size // 2))
    box = (max(0, box[0]), max(0, box[1]), min(img.width, box[2]), min(img.height, box[3]))
    out = img.crop(box)
    w, h = out.size
    pad = Image.new("RGBA", (max(w, h),) * 2, (0, 0, 0, 0))
    pad.paste(out, (0, (w - h) // 2) if w > h else ((h - w) // 2, 0))
    return np.asarray(pad)


@pytest.mark.parametrize("box", [(60, 40, 110, 100), (0, 30, 70, 60), (150, 0, 200, 119), (5, 100, 199, 119)])
def test_crop_window_is_preprocess_image_s(rc, box):
    """a marked pixel of the photo lands in the stock crop where crop_window says (inside, and cut at each border)."""
    x0, y0, x1, y1 = box
    rgba = np.zeros((120, 200, 4), np.uint8)
    rgba[y0:y1 + 1, x0:x1 + 1] = [50, 50, 50, 255]
    marks = [(x0 + 3, y0 + 2, 250), ((x0 + x1) // 2, (y0 + y1) // 2, 200), (x1 - 1, y1 - 4, 150)]
    for u, v, val in marks:
        rgba[v, u, 0] = val
    ref = stock_crop(rgba)
    wx, wy, px, py, side = rc.crop_window(rgba[..., 3])
    assert ref.shape[:2] == (side, side)
    for u, v, val in marks:
        assert ref[v - wy + py, u - wx + px, 0] == val
    Kn = rc.crop_intrinsics([[100.0, 0, 90], [0, 110.0, 70], [0, 0, 1]], (wx, wy, px, py, side))
    assert np.allclose(Kn, [[100 / side, 0, (90 - wx + px) / side], [0, 110 / side, (70 - wy + py) / side], [0, 0, 1]])


# ------------------------------------------------------------------------------------------------ cameras
def look_at_c2w(eye, target, up):
    """OpenCV camera-to-world: z forward, x right, y down."""
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = np.stack([x, np.cross(z, x), z], 1), eye
    return c2w


def a_frame():
    return ObjectFrame.from_sphere([1.0, -2.0, 0.5], 1.7, up=[0.1, 0.2, 1.0], forward=[1.0, 0.3, 0.0])


def a_sim():
    """a model cube smaller than ours, turned 25 deg about z and 4 deg about x, off centre (rvg_p3t)."""
    a = np.radians(4.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return 0.8, rot_z(25.0) @ Rx, np.array([0.05, -0.03, 0.08])


@pytest.mark.parametrize("yaw", [0.0, 90.0, 180.0, 270.0, 37.0, None])
def test_cube_cameras_round_trip(rc, yaw, tmp_path):
    """A Gaussian centre q of the generator cube, written to the world by save_world and projected by the photo's
    camera, lands on the same crop pixel as q projected by the cube camera (cube_extrinsics, crop_intrinsics): for
    the cube at a yaw (rvg_p3 / p3i / p3r) and for a cube placed by a similarity (yaw None: rvg_p3t)."""
    frame = a_frame()
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.45, 0.45, (200, 3))
    sim = rc.yaw_sim(yaw) if yaw is not None else a_sim()
    gs = SimpleNamespace(get_xyz=torch.from_numpy(q), get_scaling=torch.full((200, 3), 0.01),
                         get_opacity=torch.full((200, 1), 0.9), get_rotation=torch.tensor([[1.0, 0, 0, 0]]).repeat(200, 1),
                         _features_dc=torch.zeros(200, 1, 3))
    rc.save_world(str(tmp_path / "g.npz"), gs, frame, sim, torch.zeros(1, 4, dtype=torch.int32), 0.0)
    world = np.load(tmp_path / "g.npz")["xyz"].astype(np.float64)
    if yaw is not None:
        assert np.allclose(frame.to_obj(world), q @ rot_z(yaw), atol=1e-5)  # p = Rz(yaw)^T q: tc.grids_64's lookup
    world = frame.to_world(sim[0] * q @ sim[1].T + sim[2])  # the same, in float64
    c2w = look_at_c2w(frame.centre + np.array([6.0, -9.0, 4.0]), frame.centre + np.array([1.5, 0.5, -0.4]), frame.R[:, 2])
    K = np.array([[900.0, 0, 640], [0, 880.0, 360], [0, 0, 1]])
    cam = (world - c2w[:3, 3]) @ c2w[:3, :3]
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    win = (310, 95, 0, 12, 420)  # x0, y0, pad_x, pad_y, side
    E, Kn = rc.cube_extrinsics(c2w, frame, sim), rc.crop_intrinsics(K, win)
    assert np.allclose(E[:3, :3] @ E[:3, :3].T, np.eye(3)) and np.isclose(np.linalg.det(E[:3, :3]), 1) and np.allclose(E[3], [0, 0, 0, 1])
    cq = q @ E[:3, :3].T + E[:3, 3]
    assert np.allclose(cq, cam / (frame.scale * sim[0]))  # the same camera axes, in cube units
    un = cq @ Kn.T
    un = un[:, :2] / un[:, 2:]
    assert np.allclose(un, (uv - [win[0], win[1]] + [win[2], win[3]]) / win[4], atol=1e-9)
    # and back: the cube camera's centre is the photo camera's centre in the cube
    assert np.allclose(-E[:3, :3].T @ E[:3, 3], sim[1].T @ (frame.to_obj(c2w[:3, 3]) - sim[2]) / sim[0])


def test_renderer_intrinsics_mirror_cy_for_trellis_projection(rc):
    """TRELLIS' intrinsics_to_projection + the rasteriser's ndc2Pix give row = H (fy y/z + 1 - cy) - 0.5: with the
    mirrored cy that is the true row of an off-centre principal point; cx, fx, fy are untouched."""
    Kn = np.array([[2.0, 0, 0.3], [0, 2.2, 0.8], [0, 0, 1]])
    Kr = rc.renderer_intrinsics(Kn)
    assert np.allclose(Kr, [[2.0, 0, 0.3], [0, 2.2, 0.2], [0, 0, 1]]) and Kn[1, 2] == 0.8  # a copy
    x, y, z, H = 0.05, -0.07, 1.3, 518
    ndc_y = (2 * Kr[1, 1] * y + (-2 * Kr[1, 2] + 1) * z) / z  # intrinsics_to_projection rows 1 and 3
    ndc_x = (2 * Kr[0, 0] * x + (2 * Kr[0, 2] - 1) * z) / z
    assert np.isclose(((ndc_y + 1) * H - 1) * 0.5, H * (Kn[1, 1] * y / z + Kn[1, 2]) - 0.5)
    assert np.isclose(((ndc_x + 1) * H - 1) * 0.5, H * (Kn[0, 0] * x / z + Kn[0, 2]) - 0.5)
    assert np.allclose(rc.renderer_intrinsics(np.stack([Kn, Kn]))[:, 1, 2], 0.2)


# ---------------------------------------------------------------------------------------------- known -> 64^3
def synthetic_known(res=128):
    g = np.zeros((res,) * 3, bool)
    g[20:41, 40:89, 43:88] = True  # odd bounds: half-covered 64^3 voxels
    g[100, 7, 9] = True
    return g


@pytest.mark.parametrize("yaw", [0.0, 90.0, 180.0, 270.0])
def test_known_64_is_any_child_at_quarter_turns(rc, yaw):
    known = synthetic_known()
    k64 = rc.known_64(known, yaw)
    grids = {"known": known, **{n: np.zeros_like(known) for n in ("free", "other", "outside")}}
    assert np.array_equal(k64, rc.tc.grids_64(grids, yaw, device="cpu")[0].numpy())  # rvg_p3's known
    pooled = known.reshape(64, 2, 64, 2, 64, 2).any(axis=(1, 3, 5))
    assert np.array_equal(k64, np.rot90(pooled, int(yaw // 90), axes=(0, 1)))
    assert k64.sum() == pooled.sum() > 0


@pytest.mark.parametrize("yaw", [0.0, 90.0, 30.0])
def test_known_64_is_invert_core_s_interior_rule(rc, yaw):
    path = REPO / "VoxHammer" / "adaptation" / "invert_core.py"
    if not path.exists():
        pytest.skip("VoxHammer/adaptation is not checked out")
    ic = load("invert_core_for_rvg", path)
    known, Rz = synthetic_known(), rot_z(yaw)
    src, _, _ = ic.known_to_n64(known, lambda q: q @ Rz, lambda p: p @ Rz.T, ic.H / 2)
    assert np.array_equal(rc.known_64(known, yaw), src)


# ------------------------------------------------------------------------------------------- masked Dice
def test_masked_dice_is_the_stock_loss_without_a_mask(rc):
    g = torch.Generator().manual_seed(0)
    prob, target = torch.rand(1, 1, 8, 8, 8, generator=g), (torch.rand(1, 1, 8, 8, 8, generator=g) > 0.7).float()
    stock = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)  # flow_euler.py:176
    assert torch.isclose(rc.masked_dice(prob, target), stock)
    assert torch.isclose(rc.masked_dice(prob, target, torch.ones_like(prob)), stock)


def test_masked_dice_ignores_unknown_voxels(rc):
    """known = 1, forbid = 0, the rest unknown: the masked loss has no gradient on unknown voxels and is ~0 for a
    prediction that is right where we know, whatever it does elsewhere; the stock loss punishes the completion."""
    target = torch.zeros(1, 1, 8, 8, 8)
    target[..., :2, :, :] = 1  # known slab
    weight = target.clone()
    weight[..., 6:, :, :] = 1  # forbid slab (target 0)
    unknown = weight == 0
    completed = target.clone()
    completed[..., 2:5, :, :] = 1  # the generator fills unknown space
    assert rc.masked_dice(completed, target, weight) < 1e-6
    assert rc.masked_dice(completed, target) > 0.3
    spill = completed.clone()
    spill[..., 6:, :, :] = 1  # occupancy in forbidden space is punished
    missed = completed.clone()
    missed[..., :1, :, :] = 0  # and so is a missing known voxel
    assert rc.masked_dice(spill, target, weight) > 0.2 and rc.masked_dice(missed, target, weight) > 0.2
    prob = torch.rand(1, 1, 8, 8, 8, generator=torch.Generator().manual_seed(1)).requires_grad_()
    rc.masked_dice(prob, target, weight).backward()
    assert torch.all(prob.grad[unknown] == 0) and torch.any(prob.grad[~unknown] != 0)


class ToySampler:
    """The two FlowEulerSampler methods masked_ss_step calls, on a constant velocity prediction."""
    sigma_min = 1e-5

    def __init__(self, v):
        self.v, self.calls = v, []

    def _get_model_prediction(self, model, x_t, t, cond=None, **kwargs):
        self.calls.append(kwargs)
        return None, None, self.v.clone()

    def _v_to_xstart_eps(self, x_t, t, v):
        return (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v, (1 - t) * v + x_t


def test_masked_ss_step_moves_only_what_we_know(rc):
    """decoder = identity (latent = voxel logits): 5 Adam steps lower the loss, the velocity changes on known /
    forbidden voxels only, and the returned state is the Euler step with the optimised velocity."""
    shape = (1, 1, 4, 4, 4)
    g = torch.Generator().manual_seed(0)
    x_t, v0 = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
    ss = torch.zeros(shape)
    ss[..., 0, :, :] = 1
    weight = ss.clone()
    weight[..., 3, :, :] = 1
    sampler, log = ToySampler(v0), []
    once = rc.masked_ss_step(sampler, weight, log)
    t, t_prev = 0.8, 0.7
    with torch.no_grad():  # the sampler loop may run without grad: the step enables it itself
        out = once(None, lambda z: z, 0.1, ss, x_t, t, t_prev, "cond", neg_cond="neg", cfg_strength=7.5)
    assert sampler.calls == [{"neg_cond": "neg", "cfg_strength": 7.5}] and len(log) == 1
    v_opt = (x_t - out.pred_x_prev) / (t - t_prev)
    moved = (v_opt - v0).abs() > 1e-6
    assert moved[weight == 1].all() and not moved[weight == 0].any()
    start = rc.masked_dice(torch.sigmoid(sampler._v_to_xstart_eps(x_t, t, v0)[0]), ss, weight)
    assert log[0] < start
    assert not out.pred_x_prev.requires_grad and not out.pred_x_0.requires_grad
    stock = rc.masked_ss_step(ToySampler(v0), None, [])(None, lambda z: z, 0.1, ss, x_t, t, t_prev)
    assert ((x_t - stock.pred_x_prev) / (t - t_prev) - v0).abs().min() > 1e-6  # the stock loss moves every voxel


def test_patched_restores_the_method(rc):
    class S:
        def f(self):
            return "stock"
    s = S()
    with rc.patched(s, "f", lambda: "ours"):
        assert s.f() == "ours"
    assert s.f() == "stock" and "f" not in vars(s)
    with pytest.raises(RuntimeError):
        with rc.patched(s, "f", lambda: "ours"):
            raise RuntimeError
    assert s.f() == "stock"


# ------------------------------------------------------------------------------------------ strength map
def test_snap_up_on_the_demo_schedule(rc):
    pairs = rc.tc.t_pairs(rc.SS["steps"], rc.SS["rescale_t"])
    assert len(pairs) == 30 and pairs[0][0] == 1.0 and pairs[-1][1] == 0.0
    assert np.isclose(rc.snap_up(0.5, pairs), 0.5)  # s = 5/30: t = 5 s / (1 + 4 s) = 0.5, 5 free steps left
    assert sum(t < 0.5 - 1e-9 for t, _ in pairs) == 4 and np.isclose(pairs[25][0], 0.5)
    t = rc.snap_up(0.51, pairs)
    assert t > 0.51 and np.isclose(t, pairs[24][0])
    assert rc.snap_up(1.0, pairs) == 1.0


def test_strength_anchor_start(rc):
    """cells with our voxels = our encoding noised to t (same eps) while t >= t_eff, pure noise elsewhere; at t = 1
    the start is eps everywhere (up to sigma_min); below t_eff the state is left alone."""
    g = torch.Generator().manual_seed(0)
    x0, eps = torch.randn(1, 8, 4, 4, 4, generator=g), torch.randn(1, 8, 4, 4, 4, generator=g)
    cell = torch.zeros(1, 1, 4, 4, 4)
    cell[..., :2, :, :] = 1
    anchor = rc.strength_anchor(x0, eps, cell, 0.5)
    assert torch.allclose(anchor(eps, 1.0), eps, atol=1e-4)
    x = torch.randn(1, 8, 4, 4, 4, generator=g)
    for t in (0.8, 0.5):
        y = anchor(x, t)
        noised = (1 - t) * x0 + (1e-5 + (1 - 1e-5) * t) * eps
        assert torch.allclose(y[..., :2, :, :], noised[..., :2, :, :]) and torch.equal(y[..., 2:, :, :], x[..., 2:, :, :])
    assert anchor(x, 0.49) is x


# -------------------------------------------------------------------------------- constrained sampling (toy)
def toy_dec(z):
    return F.interpolate(z[:, :1], scale_factor=4, mode="nearest")  # 16^3 latent channel 0 -> 64^3 logits


def toy_enc(occ, sample_posterior=False):
    return (F.avg_pool3d(occ, 4) * 2 - 1).expand(-1, 2, -1, -1, -1).half()  # fp16 as the real encoder may return


def toy_vel(x0_pred):
    """a flow that always predicts the clean latent x0_pred: v = ((1 - s) x - x0) / (s + (1 - s) t)."""
    s = 1e-5
    return lambda x, t: ((1 - s) * x - x0_pred) / (s + (1 - s) * t)


def toy_grids():
    known, forbid = torch.zeros((64,) * 3, dtype=torch.bool), torch.zeros((64,) * 3, dtype=torch.bool)
    known[8:16, 16:32, 16:32] = True
    forbid[48:64, :, :] = True
    return known, forbid


def test_constrained_ss_unpinned_is_plain_euler(rc):
    pairs = rc.tc.t_pairs(6, 5.0)
    known, forbid = toy_grids()
    x = torch.randn(1, 2, 16, 16, 16, generator=torch.Generator().manual_seed(0))
    x0_pred = torch.full_like(x, -1.0)
    x0_pred[..., 2:6, 4:8, 4:8] = 1.0  # the flow's own object: covers known, plus more in unknown space
    vel = toy_vel(x0_pred)
    occ, score, final = rc.constrained_ss(vel, toy_dec, toy_enc, x, pairs, known, forbid, pin=False)
    y = x
    for t, t_prev in pairs:
        y = y - (t - t_prev) * vel(y, t)
    assert torch.equal(occ, toy_dec(y)[0, 0] > 0) and occ[known].all() and not occ[forbid].any()
    assert score == 0.0 and final == 0.0 and int(occ.sum()) == 16 ** 3


def test_constrained_ss_pins_known_on_and_forbid_off(rc):
    """the flow predicts an object in the forbidden slab and nothing at our voxels: the pinned run ends with every
    known voxel on and the slab empty, and reports the flow's disagreement (all known missed + the spill)."""
    pairs = rc.tc.t_pairs(6, 5.0)
    known, forbid = toy_grids()
    x = torch.randn(1, 2, 16, 16, 16, generator=torch.Generator().manual_seed(0))
    x0_pred = torch.full_like(x, -1.0)
    x0_pred[..., 13:15, 4:8, 4:8] = 1.0
    spill = 2 * 4 * 4 * 64 / int(known.sum())
    occ, score, final = rc.constrained_ss(toy_vel(x0_pred), toy_dec, toy_enc, x, pairs, known, forbid)
    assert occ[known].all() and not occ[forbid].any()
    assert np.isclose(score, 1.0 + spill) and occ.dtype == torch.bool
    free, _, final_free = rc.constrained_ss(toy_vel(x0_pred), toy_dec, toy_enc, x, pairs, known, forbid, pin=False)
    assert not free[known].any() and free[forbid].any() and np.isclose(final_free, 1.0 + spill)


def test_constrained_ss_calls_the_anchor_before_every_step(rc):
    pairs = rc.tc.t_pairs(6, 5.0)
    known, forbid = toy_grids()
    x = torch.randn(1, 2, 16, 16, 16, generator=torch.Generator().manual_seed(0))
    src = toy_enc(known[None, None].float()).float()
    cell = F.max_pool3d(known[None, None].float(), 4)
    seen = []
    inner = rc.strength_anchor(src, x, cell, rc.snap_up(0.5, pairs))

    def anchor(z, t):
        seen.append(t)
        return inner(z, t)
    empty = torch.full_like(x, -1.0)  # a flow that would erase everything
    occ, _, _ = rc.constrained_ss(toy_vel(empty), toy_dec, toy_enc, x, pairs, known, forbid, pin=False, anchor=anchor)
    assert seen == [t for t, _ in pairs]
    assert not occ.any()  # below t0 the cells are free again: this flow erases them (inversion does not pin)
    # held down to the last step instead (t0 = the smallest t), our cells survive a flow that ignores them less
    hold = rc.strength_anchor(src, x, cell, pairs[-1][0])
    x_last = hold(x, pairs[-1][0])
    assert (toy_dec(rc.tc.split(x_last, pairs[-1][0], torch.zeros_like(x))[0])[0, 0] > 0)[known].float().mean() > 0.5


def test_to_coords_and_cube_frame_of_coords64(rc):
    occ = torch.zeros((64,) * 3, dtype=torch.bool)
    occ[3, 5, 7] = occ[10, 0, 63] = True
    c = rc.to_coords(occ)
    assert c.dtype == torch.int32 and c.tolist() == [[0, 3, 5, 7], [0, 10, 0, 63]]


def test_save_world_writes_trellis_complete_s_keys(rc, tmp_path):
    """gen_gs.npz of rvg_p3*: the five world arrays + coords64 (generator cube, before un-rotating) + yaw."""
    n = 5
    g = torch.Generator().manual_seed(0)
    q = torch.rand(n, 3, generator=g) - 0.5
    gs = SimpleNamespace(get_xyz=q, get_scaling=torch.full((n, 3), 0.01), get_opacity=torch.full((n, 1), 0.9),
                         get_rotation=torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1), _features_dc=torch.zeros(n, 1, 3))
    frame, yaw = a_frame(), 90.0
    coords = torch.tensor([[0, 1, 2, 3], [0, 4, 5, 6]], dtype=torch.int32)
    path = tmp_path / "gen_gs.npz"
    assert rc.save_world(str(path), gs, frame, rc.yaw_sim(yaw), coords, yaw) == n
    z = np.load(path)
    assert set(z.files) == {"xyz", "scale", "rotation", "opacity", "f_dc", "coords64", "yaw", "sim_s", "sim_R", "sim_t"}
    assert z["coords64"].tolist() == [[1, 2, 3], [4, 5, 6]] and float(z["yaw"]) == 90.0
    assert float(z["sim_s"]) == 1.0 and np.allclose(z["sim_R"], rot_z(yaw).T) and np.allclose(z["sim_t"], 0)
    tcz = {"xyz", "scale", "rotation", "opacity", "f_dc", "coords64", "yaw"}  # trellis_complete.py's gen_gs.npz
    assert tcz <= set(z.files)
    assert np.allclose(frame.to_obj(z["xyz"]), q.numpy().astype(np.float64) @ rot_z(yaw), atol=1e-5)
    assert np.allclose(z["scale"], 0.01 * frame.scale) and z["opacity"].shape == (n,) and z["f_dc"].shape == (n, 3)
    from completion.frame import quat_to_mat
    assert np.allclose(quat_to_mat(z["rotation"]), (frame.R @ rot_z(yaw).T)[None], atol=1e-5)


# ------------------------------------------------------------------------------------- two-pass (rvg_p3t)
def test_grids_model_64_at_a_yaw_is_the_cube_grid(rc):
    """placed by yaw_sim the model cube is ours: known = any child (tc.grids_64); forbid = all 8 children forbidden
    (stricter than tc's centre sample) and never a voxel that holds a known one."""
    z = np.zeros((128,) * 3, bool)
    grids = {n: z.copy() for n in ("known", "free", "other", "outside")}
    grids["known"][20:41, 40:89, 43:88] = True
    grids["free"][89:128, :, :] = True
    grids["other"][50:81, 101:120, 40:88] = True
    grids["outside"][:, :, 0:7] = True
    for yaw in (0.0, 90.0):
        known, forbid = rc.grids_model_64(grids, rc.yaw_sim(yaw))
        k_tc, f_tc = (g.numpy() for g in rc.tc.grids_64(grids, yaw, device="cpu"))
        assert np.array_equal(known, k_tc) and not (known & forbid).any()
        every = (grids["free"] | grids["other"] | grids["outside"]).reshape(64, 2, 64, 2, 64, 2).all(axis=(1, 3, 5))
        assert np.array_equal(forbid, np.rot90(every, int(yaw // 90), axes=(0, 1)) & ~known)
        assert (forbid & ~f_tc).sum() == 0 and forbid.sum() < f_tc.sum()  # the odd bounds are half-forbidden voxels


def test_grids_model_64_follows_the_similarity(rc):
    """a model cube half our size, shifted: a known block of ours lands where p = s R q + t says, the part of the
    model cube beyond our cube is unknown (neither known nor forbidden)."""
    z = np.zeros((128,) * 3, bool)
    grids = {n: z.copy() for n in ("known", "free", "other", "outside")}
    grids["known"][64:72, 64:72, 64:72] = True  # p in [0, 1/16]^3
    grids["free"][:] = ~grids["known"]
    sim = (0.5, np.eye(3), np.array([0.0, 0.0, 0.0]))
    known, forbid = rc.grids_model_64(grids, sim)
    want = np.zeros((64,) * 3, bool)
    want[32:40, 32:40, 32:40] = True  # q = 2 p in [0, 1/8]^3
    assert np.array_equal(known, want) and np.array_equal(forbid, ~want)
    known, forbid = rc.grids_model_64(grids, (2.0, np.eye(3), np.zeros(3)))  # a model cube twice ours
    assert known[32:34, 32:34, 32:34].all() and known.sum() == 8
    outside_ours = np.ones((64,) * 3, bool)
    outside_ours[16:48, 16:48, 16:48] = False
    assert not forbid[outside_ours].any() and forbid[16:48, 16:48, 16:48].sum() == 32 ** 3 - 8
    s, R, t = a_sim()
    known, _ = rc.grids_model_64(grids, (s, R, t))
    q = (np.argwhere(known) + 0.5) / 64 - 0.5
    p = s * q @ R.T + t
    assert len(q) and (np.abs(p - 1 / 32).max(1) <= 1 / 32 + s / 64).all()  # every on voxel overlaps the block


def test_model_similarity_reads_rvg_p2_s_registration(rc, tmp_path):
    p2 = tmp_path / "rvg_p2"
    with pytest.raises(RuntimeError, match="needs rvg_p2"):
        rc.model_similarity(str(tmp_path), "prep", 0, "gw_render")
    p2.mkdir()
    (p2 / "gen_gs_raw.npz").write_bytes(b"")
    (p2 / "rvg.json").write_text(json.dumps({"seed": 0, "kind": "gw_render"}))
    R = rot_z(30.0)
    (p2 / "register.json").write_text(json.dumps({"scale": 0.9, "R": R.tolist(), "t": [0.1, 0.0, -0.05], "yaw": 30.0,
                                                  "tilt": 0.0, "mean_iou": 0.8, "chamfer": 0.02}))
    (s, R2, t), info = rc.model_similarity(str(tmp_path), "prep", 0, "gw_render")
    assert s == 0.9 and np.allclose(R2, R) and np.allclose(t, [0.1, 0.0, -0.05])
    assert info["source"] == "rvg_p2/register.json" and info["mean_iou"] == 0.8 and info["mode"] is None
    with pytest.raises(RuntimeError, match="seed 0"):
        rc.model_similarity(str(tmp_path), "prep", 1, "gw_render")
    with pytest.raises(RuntimeError, match="kind gw_render"):
        rc.model_similarity(str(tmp_path), "prep", 0, "gw")


# --------------------------------------------------------------------------- input cameras from VGGT's poses
def test_cameras_from_vggt_recovers_the_input_camera(rc):
    """20 render cameras on a sphere (known in the generator frame) + 2 more cameras; VGGT's world = the generator's
    moved by a similarity (its own origin, axes and scale): the 2 cameras come back in the generator frame."""
    rng = np.random.default_rng(0)
    up = np.array([0.0, 0.0, 1.0])
    eyes = [2 * np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), np.sin(p)])
            for a, p in zip(np.linspace(0, 6, 20), np.linspace(-0.9, 1.1, 20))]
    c2w_g = np.stack([look_at_c2w(e, np.zeros(3), up) for e in eyes]
                     + [look_at_c2w(np.array([3.0, -1.0, 0.7]), np.array([0.1, 0.0, 0.05]), up),
                        look_at_c2w(np.array([-0.5, 2.5, 1.5]), np.array([0.0, 0.1, 0.0]), up)])
    s, (A, _) = 0.37, np.linalg.qr(rng.normal(size=(3, 3)))
    A = A * np.sign(np.linalg.det(A))
    b = np.array([0.3, -0.2, 0.5])
    E_v = np.tile(np.eye(4), (len(c2w_g), 1, 1))  # x_v = (A^T (x_g - b)) / s: camera axes kept, centres moved
    for i, c in enumerate(c2w_g):
        Rv, Cv = A.T @ c[:3, :3], A.T @ (c[:3, 3] - b) / s
        E_v[i, :3, :3], E_v[i, :3, 3] = Rv.T, -Rv.T @ Cv
    got, rms = rc.cameras_from_vggt(E_v, np.linalg.inv(c2w_g[:20]))
    assert rms < 1e-9 and got.shape == (2, 4, 4) and np.allclose(got, c2w_g[20:], atol=1e-9)
    noisy = E_v.copy()
    noisy[:20, :3, 3] += rng.normal(scale=0.01, size=(20, 3))
    got2, rms2 = rc.cameras_from_vggt(noisy, np.linalg.inv(c2w_g[:20]))
    assert 0 < rms2 < 0.2 and np.abs(got2 - c2w_g[20:]).max() < 0.2
    sU, RU, tU = rc.umeyama(rng.normal(size=(50, 3)), np.zeros((50, 3)) + 1.0)
    assert sU < 1e-12 and np.isclose(np.linalg.det(RU), 1) and np.allclose(tU, 1.0)
