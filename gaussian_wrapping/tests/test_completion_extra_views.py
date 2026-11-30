"""CPU tests of completion_extra_views.py's main(): the files it adds to a prep dir (gen7 inputs rendered by the GW
model alone) and the orbit cameras it hands to the rasteriser. The GPU-only imports (model loader, renderer, MiniCam)
are stubbed and the renderer is a fake, so this runs on the login node. It does not replace a real run
(slurm/gw_g7_views.sh): the rasteriser itself is not exercised.

    python -m pytest -q gaussian_wrapping/tests/test_completion_extra_views.py      (gaussian_wrapping env, no GPU)
"""
import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from completion.cond_views import load_cond_rgba  # noqa: E402

torch = pytest.importorskip("torch")

W, H, LABEL = 8, 6, 3
LABELS = torch.tensor([3, 3, 3, 0, 0], dtype=torch.int32)        # 3 Gaussians of the object ...
OBSERVED = torch.tensor([True, True, False, False, False])       # ... 2 of them observed
K = [[10.0, 0.0, W / 2], [0.0, 10.0, H / 2], [0.0, 0.0, 1.0]]
CENTRE, RADIUS = np.array([0.5, -1.0, 5.0]), 1.5
FRAME = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])       # object axes as columns: up (z) = world -y
COLOUR = (0.2, 0.6, 1.0)                                         # (51, 153, 255) once un-premultiplied
DEPTH = 2.5


class Stub(types.ModuleType):
    """a module whose every attribute is None: `from <GPU-only module> import x` works."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pose(x):
    """OpenCV c2w of a camera at (x, 0, 0) looking down +z."""
    m = np.eye(4)
    m[0, 3] = x
    return m


def fake_alpha(cam, mask):
    """as many opaque columns (alpha 0.8) as Gaussians rendered, then one soft column (0.4: under the 0.5 threshold)."""
    n = int(mask.sum())
    a = np.zeros((cam.image_height, cam.image_width), np.float32)
    a[:, :n], a[:, n] = 0.8, 0.4
    return torch.from_numpy(a)


def fake_render_labels(cam, gaussians, pipe, bg, mask=None):
    a = fake_alpha(cam, mask)
    return {"render": torch.tensor(COLOUR)[:, None, None] * a, "alpha": a[None]}  # premultiplied, as the rasteriser


def fake_render_depth_alpha(cam, gaussians, pipe, mask=None):
    a = fake_alpha(cam, mask)
    return torch.where(a < 0.5, torch.zeros_like(a), torch.full_like(a, DEPTH)), a


def snapshot(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.fixture
def ev(monkeypatch):
    """completion_extra_views.py with its GPU-only imports stubbed; completion_prepare.py (cam_c2w_K, save_png) and
    completion/mesh_render.py (look_at_w2c) are the real ones."""
    for name in ("beags.common", "gaussian_renderer.beags_api", "hollow.ledger", "completion.gw_utils"):
        monkeypatch.setitem(sys.modules, name, Stub(name))
    monkeypatch.setitem(sys.modules, "completion_prepare", load("completion_prepare", GW / "completion_prepare.py"))
    return load("completion_extra_views_under_test", GW / "completion_extra_views.py")


@pytest.fixture
def prep(tmp_path):
    """synthetic prep dir: views "00" / "01" are the train cameras "b" / "a"."""
    d = tmp_path / "prep"
    (d / "views").mkdir(parents=True)
    torch.save({"labels": LABELS, "observed": OBSERVED}, d / "seen.pt")
    (d / "object.json").write_text(json.dumps({"R": FRAME.tolist(), "sphere_centre": CENTRE.tolist(),
                                               "sphere_radius": RADIUS}))
    (d / "views" / "cams.json").write_text(json.dumps(
        [{"name": n, "image_name": im, "c2w": pose(x).tolist(), "K": K, "W": W, "H": H}
         for n, im, x in (("00", "b", 1.0), ("01", "a", 2.0))]))
    Image.fromarray(np.full((H, W, 4), 7, np.uint8)).save(d / "views" / "rgba_00.png")
    return d


@pytest.fixture
def run(ev, prep, monkeypatch):
    """-> run(orbit, model_labels, cam_shift): main() on `prep` with the fake renderer; returns the orbit cameras
    main() built, as (w2c, W, H, fovx, fovy)."""
    zeros, orbit_cams = torch.zeros, []
    monkeypatch.setattr(torch, "zeros", lambda *a, device=None, **kw: zeros(*a, **kw))  # device="cuda" without a GPU
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **kw: self, raising=False)
    monkeypatch.setattr(ev, "render_labels", fake_render_labels)
    monkeypatch.setattr(ev, "render_depth_alpha", fake_render_depth_alpha, raising=False)

    def minicam(w2c, width, height, fovx, fovy, **kw):
        orbit_cams.append((np.asarray(w2c), width, height, fovx, fovy))
        return types.SimpleNamespace(image_width=width, image_height=height)

    def train_cam(name, x):
        w2c = torch.tensor(np.linalg.inv(pose(x)), dtype=torch.float32)
        return types.SimpleNamespace(image_name=name, image_width=W, image_height=H, Fx=K[0][0], Fy=K[1][1],
                                     world_view_transform=w2c.T)

    def call(orbit=4, model_labels=LABELS, cam_shift=0.0):
        def parse_args(description, add_args):
            parser = argparse.ArgumentParser(description)
            add_args(parser)
            args = parser.parse_args(["--label", str(LABEL), "--prep", str(prep), "--orbit", str(orbit)])
            args.iteration = 33000
            return types.SimpleNamespace(model_path=str(prep.parent / "model")), None, None, args

        scene = types.SimpleNamespace(loaded_iter=33000, getTrainCameras=lambda: [
            train_cam("a", 2.0), train_cam("c", 9.0), train_cam("b", 1.0 + cam_shift)])
        gaussians = types.SimpleNamespace(_xyz=zeros(len(model_labels), 3), labels=model_labels)
        monkeypatch.setattr(ev, "parse_args", parse_args)
        monkeypatch.setattr(ev, "load_model", lambda dataset, iteration, with_labels: (scene, gaussians))
        monkeypatch.setattr(ev, "minicam", minicam)
        ev.main()
        return orbit_cams

    return call


def test_main_adds_the_views_and_changes_no_prep_file(run, prep, capsys):
    before = snapshot(prep)
    orbit_cams = run(orbit=4)
    after = snapshot(prep)
    assert all(after[f] == b for f, b in before.items())
    assert capsys.readouterr().out.count("[INFO]") == 2  # one line per written group

    for name in ("00", "01"):  # the object alone at the prep cameras, matched by image_name
        im = load_cond_rgba(str(prep), name, "gw_render")  # as a generator reads it (--cond gw_render)
        assert im.shape == (H, W, 4) and im.dtype == np.uint8
        assert np.all(im[:, :3, 3] == 255) and np.all(im[:, 3:, 3] == 0)  # 3 label-k Gaussians; alpha 0.4 -> 0
        assert np.all(im[:, :3, :3] == (51, 153, 255))  # un-premultiplied
        depth = np.load(prep / "views" / f"rdepth_{name}.npy")
        assert depth.shape == (H, W) and depth.dtype == np.float32
        assert np.all(depth[:, :3] == DEPTH) and np.all(depth[:, 3:] == 0)  # 0 outside the silhouette

    cams = json.loads((prep / "views_orbit" / "cams.json").read_text())
    orbit = json.loads((prep / "views_orbit" / "orbit.json").read_text())
    assert [c["name"] for c in cams] == [v["name"] for v in orbit["views"]] == ["00", "01", "02", "03"]
    assert len(orbit_cams) == 4
    up = FRAME[:, 2]
    for i, (c, v, (w2c, width, height, fovx, fovy)) in enumerate(zip(cams, orbit["views"], orbit_cams)):
        im = np.asarray(Image.open(prep / "views_orbit" / f"obs_{c['name']}.png"))
        assert im.shape == (768, 768, 4) and np.all(im[:, :2, 3] == 255) and np.all(im[:, 2:, 3] == 0)  # the 2 observed
        assert v["alpha_px"] == 2 * 768
        c2w, Kc = np.array(c["c2w"]), np.array(c["K"])
        eye, dist = c2w[:3, 3], orbit["distance"]
        assert np.isclose(np.linalg.norm(eye - CENTRE), dist)
        assert np.allclose(c2w[:3, 2], (CENTRE - eye) / dist) and c2w[:3, 1] @ up < 0  # OpenCV: +z at centre, +y down
        assert np.isclose(np.degrees(np.arcsin((eye - CENTRE) @ up / dist)), 20.0 if i < 2 else -20.0)
        assert np.isclose(Kc[0, 0] * np.tan(np.arcsin(RADIUS / dist)), 0.7 * 768 / 2)  # the sphere spans 70% of a side
        # the camera given to the rasteriser is the one written to cams.json
        assert (width, height) == (c["W"], c["H"]) == (768, 768) and Kc[0, 2] == Kc[1, 2] == 384
        assert np.allclose(w2c @ c2w, np.eye(4)) and fovx == fovy and Kc[0, 0] == Kc[1, 1]
        assert np.isclose(768 / (2 * np.tan(fovx / 2)), Kc[0, 0])


def test_main_refuses_a_prep_of_another_model_or_camera(run, prep):
    with pytest.raises(AssertionError, match="another model"):
        run(model_labels=torch.tensor([3, 3, 0, 0, 0], dtype=torch.int32))
    with pytest.raises(AssertionError, match="differs from cams.json"):
        run(cam_shift=0.01)
    assert not list((prep / "views").glob("render_*"))  # nothing is written before the checks pass
    run(orbit=0)
    assert (prep / "views" / "render_01.png").exists() and not (prep / "views_orbit").exists()
