"""CPU tests of the gen7 output conversion helpers (completion/gen_io.py).

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_gen_io.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
from frame import quat_to_mat  # noqa: E402
from gen_io import (RAW_KEYS, SH_C0, UP_GLB, UP_TRELLIS, UP_TRELLIS_PLY, f_dc_to_rgb, from_3dgs_ply,  # noqa: E402
                    from_mesh_file, from_trellis_gaussian, load_raw, mesh_to_gaussians, quat_z_to, rgb_to_f_dc,
                    save_raw, vertex_colours)

CUBE_V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)  # index = 4x + 2y + z
CUBE_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],   # outward normals
                   [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def gaussians(n=50, seed=0):
    r = np.random.default_rng(seed)
    return {"xyz": r.normal(size=(n, 3)), "scale": r.uniform(0.01, 0.1, (n, 3)), "rotation": r.normal(size=(n, 4)),
            "opacity": r.uniform(0, 1, n), "f_dc": r.normal(size=(n, 3))}


def test_colour_round_trip():
    rgb = np.array([[0.0, 0.5, 1.0]])
    assert np.allclose(rgb_to_f_dc(rgb), [[-0.5 / SH_C0, 0.0, 0.5 / SH_C0]])
    assert np.allclose(f_dc_to_rgb(rgb_to_f_dc(rgb)), rgb)


def test_save_load_round_trip(tmp_path):
    g = gaussians()
    g["rotation"] *= 3.0
    g["opacity"][:2] = [-0.2, 1.4]
    cams = np.tile(np.eye(4), (2, 1, 1))
    p = str(tmp_path / "gen_gs_raw.npz")
    save_raw(p, **g, up=[0, 0, 2.0], cam_c2w=cams, cam_names=["00", "03"])
    z = load_raw(p)
    assert set(z) == set(RAW_KEYS) | {"up", "cam_c2w", "cam_names"}
    assert all(z[k].dtype == np.float32 for k in RAW_KEYS + ("up", "cam_c2w"))
    assert z["xyz"].shape == (50, 3) and z["opacity"].shape == (50,) and z["cam_c2w"].shape == (2, 4, 4)
    assert np.allclose(z["xyz"], g["xyz"], atol=1e-6) and np.allclose(z["scale"], g["scale"], atol=1e-6)
    assert np.allclose(np.linalg.norm(z["rotation"], axis=1), 1, atol=1e-6)
    assert np.allclose(z["rotation"], g["rotation"] / np.linalg.norm(g["rotation"], axis=1, keepdims=True), atol=1e-6)
    assert z["opacity"][0] == 0 and z["opacity"][1] == 1 and np.allclose(z["opacity"][2:], g["opacity"][2:], atol=1e-6)
    assert np.allclose(z["up"], [0, 0, 1]) and list(z["cam_names"]) == ["00", "03"]
    np.load(p, allow_pickle=False)["cam_names"]  # plain unicode array: readable without pickle


def test_save_rgb_and_optional_keys(tmp_path):
    g = gaussians()
    f_dc = g.pop("f_dc")
    p = str(tmp_path / "raw.npz")
    save_raw(p, **g, rgb=f_dc_to_rgb(f_dc))
    z = load_raw(p)
    assert set(z) == set(RAW_KEYS) and np.allclose(z["f_dc"], f_dc, atol=1e-5)
    save_raw(p, **{**g, "opacity": g["opacity"][:, None]}, f_dc=f_dc)  # (N,1) opacity is flattened
    assert load_raw(p)["opacity"].shape == (50,)


@pytest.mark.parametrize("change, match", [
    ({"f_dc": None}, "exactly one"),
    ({"rgb": np.zeros((50, 3))}, "exactly one"),
    ({"xyz": np.zeros((50, 2))}, "xyz"),
    ({"scale": np.ones((49, 3))}, "scale"),
    ({"scale": -np.ones((50, 3))}, "non-positive"),
    ({"rotation": np.zeros((50, 4))}, "zero quaternions"),
    ({"rotation": np.ones((50, 3))}, "rotation"),
    ({"opacity": np.full(50, np.nan)}, "non-finite"),
    ({"xyz": np.full((50, 3), np.inf)}, "non-finite"),
    ({"xyz": np.zeros((0, 3))}, "no Gaussians"),
    ({"up": [0, 0, 0]}, "up"),
    ({"cam_c2w": np.zeros((2, 4, 4))}, "go together"),
    ({"cam_c2w": np.tile(np.eye(4), (2, 1, 1)), "cam_names": ["00"]}, "cam_names"),
    ({"cam_c2w": np.zeros((2, 3, 4)), "cam_names": ["00", "01"]}, "cam_c2w"),
])
def test_save_validation(tmp_path, change, match):
    with pytest.raises(ValueError, match=match):
        save_raw(str(tmp_path / "raw.npz"), **{**gaussians(), **change})
    assert not (tmp_path / "raw.npz").exists()


def test_quat_z_to():
    r = np.random.default_rng(0)
    n = r.normal(size=(200, 3))
    n = np.concatenate([n / np.linalg.norm(n, axis=1, keepdims=True), [[0, 0, 1.0], [0, 0, -1.0]]])
    q = quat_z_to(n)
    assert np.allclose(np.linalg.norm(q, axis=1), 1)
    R = np.stack([quat_to_mat(x) for x in q])
    assert np.allclose(R[:, :, 2], n, atol=1e-9) and np.allclose(np.linalg.det(R), 1)


def test_mesh_to_gaussians_cube():
    n = 6000
    col = CUBE_V.copy()  # vertex colour = position: the interpolated colour of a sample is its position
    g = mesh_to_gaussians(CUBE_V, CUBE_F, col, n=n, seed=1, opacity=0.9, thickness=0.2)
    xyz = g["xyz"]
    assert xyz.shape == (n, 3) and g["rotation"].shape == (n, 4)
    on_face = np.minimum(np.abs(xyz), np.abs(xyz - 1)).min(1)
    assert on_face.max() < 1e-9 and xyz.min() >= -1e-9 and xyz.max() <= 1 + 1e-9
    # local z of the rotation = the outward normal of the face the sample lies on
    axis = np.minimum(np.abs(xyz), np.abs(xyz - 1)).argmin(1)
    normal = np.zeros((n, 3))
    normal[np.arange(n), axis] = np.where(xyz[np.arange(n), axis] > 0.5, 1.0, -1.0)
    z_axis = np.stack([quat_to_mat(q) for q in g["rotation"]])[:, :, 2]
    assert np.allclose(z_axis, normal, atol=1e-9)
    assert np.allclose(g["rgb"], xyz, atol=1e-9)
    r = np.sqrt(6.0 / n)
    assert np.allclose(g["scale"], [r, r, 0.2 * r]) and np.allclose(g["opacity"], 0.9)
    # area weighted: every face of the cube gets ~n/6 samples
    counts = np.bincount(axis * 2 + (normal[np.arange(n), axis] > 0), minlength=6)
    assert np.abs(counts - n / 6).max() < 5 * np.sqrt(n / 6)
    assert np.array_equal(mesh_to_gaussians(CUBE_V, CUBE_F, col, n=n, seed=1)["xyz"], xyz)  # seeded


def test_mesh_to_gaussians_area_weight_and_grey(tmp_path):
    # two triangles, areas 0.5 and 4.5: the big one gets 90% of the samples
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 5], [3, 0, 5], [0, 3, 5]], float)
    g = mesh_to_gaussians(V, [[0, 1, 2], [3, 4, 5]], n=20000, seed=0)
    assert abs((g["xyz"][:, 2] > 2).mean() - 0.9) < 0.01
    assert np.allclose(g["rgb"], 0.5) and np.allclose(g["scale"][:, 0], np.sqrt(5.0 / 20000))
    z = save_raw(str(tmp_path / "raw.npz"), **g)
    assert np.allclose(z["f_dc"], 0, atol=1e-6)


def test_mesh_to_gaussians_uint8_colours_are_an_error(tmp_path):
    # 0..255 vertex colours (pixal3d_complete.base_colour_at_vertices returns them) must not be clipped to white
    col = np.round(CUBE_V * 200 + 20).astype(np.uint8)
    g = mesh_to_gaussians(CUBE_V, CUBE_F, col, n=500)
    assert g["rgb"].max() > 200
    with pytest.raises(ValueError, match="0..255"):
        save_raw(str(tmp_path / "raw.npz"), **g)
    g = mesh_to_gaussians(CUBE_V, CUBE_F, col / 255.0, n=500)
    assert g["rgb"].min() >= 20 / 255 - 1e-9 and g["rgb"].max() <= 220 / 255 + 1e-9
    save_raw(str(tmp_path / "raw.npz"), **g)


def test_from_mesh_file(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    col = np.concatenate([np.round(CUBE_V * 255), np.full((8, 1), 255)], 1).astype(np.uint8)
    p = str(tmp_path / "cube.ply")
    trimesh.Trimesh(CUBE_V, CUBE_F, vertex_colors=col, process=False).export(p)
    g = from_mesh_file(p, n=3000)
    assert np.minimum(np.abs(g["xyz"]), np.abs(g["xyz"] - 1)).min(1).max() < 1e-6
    assert np.allclose(g["rgb"], g["xyz"], atol=1e-5)
    p2 = str(tmp_path / "plain.ply")
    trimesh.Trimesh(CUBE_V, CUBE_F, process=False).export(p2)
    assert np.allclose(from_mesh_file(p2, n=100)["rgb"], 0.5, atol=0.4)  # trimesh's default colour, not a crash
    save_raw(str(tmp_path / "raw.npz"), **g)


def test_from_mesh_file_texture(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    from PIL import Image
    tex = np.zeros((2, 2, 3), np.uint8)
    tex[0, 0], tex[0, 1], tex[1, 0], tex[1, 1] = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    uv = np.array([[0, 1], [1, 1], [0, 0]], float)  # v is flipped: top-left red, top-right green, bottom-left blue
    vis = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(tex)))
    p = str(tmp_path / "tri.glb")
    trimesh.Trimesh(V, [[0, 1, 2]], visual=vis, process=False).export(p)
    assert np.allclose(vertex_colours(trimesh.load(p, force="mesh", process=False)), np.eye(3))
    g = from_mesh_file(p, n=50)
    assert np.allclose(g["rgb"], g["xyz"] @ [[0, 1, 0], [0, 0, 1], [0, 0, 0]] + (1 - g["xyz"].sum(1))[:, None] * [1, 0, 0])


def test_vertex_colours_from_face_colours():
    trimesh = pytest.importorskip("trimesh")
    fc = np.tile(np.array([[255, 0, 0, 255]], np.uint8), (len(CUBE_F), 1))
    mesh = trimesh.Trimesh(CUBE_V, CUBE_F, face_colors=fc, process=False)
    assert mesh.visual.kind == "face" and np.allclose(vertex_colours(mesh), [1, 0, 0])


def test_from_3dgs_ply(tmp_path):
    plyfile = pytest.importorskip("plyfile")
    g = gaussians(20)
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(9)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    op = np.clip(g["opacity"], 0.01, 0.99)
    rows = np.concatenate([g["xyz"], np.zeros((20, 3)), g["f_dc"], np.ones((20, 9)), np.log(op / (1 - op))[:, None],
                           np.log(g["scale"]), g["rotation"]], 1)
    el = np.empty(20, dtype=[(n, "f4") for n in names])
    el[:] = list(map(tuple, rows))
    p = str(tmp_path / "point_cloud.ply")
    plyfile.PlyData([plyfile.PlyElement.describe(el, "vertex")]).write(p)
    out = from_3dgs_ply(p)
    assert np.allclose(out["xyz"], g["xyz"], atol=1e-6) and np.allclose(out["scale"], g["scale"], rtol=1e-5)
    assert np.allclose(out["opacity"], op, atol=1e-6) and np.allclose(out["f_dc"], g["f_dc"], atol=1e-6)
    assert np.allclose(out["rotation"], g["rotation"], atol=1e-6)  # w first, as stored
    z = save_raw(str(tmp_path / "raw.npz"), **out)
    assert np.allclose(np.linalg.norm(z["rotation"], axis=1), 1, atol=1e-6)


def test_from_trellis_gaussian(tmp_path):
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    class FakeGaussian:  # the accessors of TRELLIS' Gaussian (gaussian_model.py), CPU
        def __init__(self, n):
            g = torch.Generator().manual_seed(0)
            self.aabb = torch.tensor([-0.5, -0.5, -0.5, 1.0, 1.0, 1.0])
            self.mininum_kernel_size, self.scale_bias = 9e-4, torch.log(torch.tensor(0.004))
            self.opacity_bias, self.rots_bias = torch.logit(torch.tensor(0.1)), torch.tensor([1.0, 0, 0, 0])
            self._xyz, self._features_dc = torch.rand(n, 3, generator=g), torch.randn(n, 1, 3, generator=g)
            self._scaling, self._rotation = torch.randn(n, 3, generator=g), torch.randn(n, 4, generator=g)
            self._opacity = torch.randn(n, 1, generator=g).requires_grad_()

        get_xyz = property(lambda s: s._xyz * s.aabb[None, 3:] + s.aabb[None, :3])
        get_scaling = property(lambda s: torch.sqrt(torch.exp(s._scaling + s.scale_bias) ** 2 + s.mininum_kernel_size ** 2))
        get_rotation = property(lambda s: F.normalize(s._rotation + s.rots_bias[None]))
        get_opacity = property(lambda s: torch.sigmoid(s._opacity + s.opacity_bias))

    g = FakeGaussian(30)
    out = from_trellis_gaussian(g)
    assert out["xyz"].shape == (30, 3) and out["opacity"].shape == (30,) and out["f_dc"].shape == (30, 3)
    assert np.abs(out["xyz"]).max() <= 0.5 and out["scale"].min() >= 9e-4
    assert np.allclose(out["xyz"], g.get_xyz.numpy()) and np.allclose(out["scale"], g.get_scaling.numpy())
    assert np.allclose(out["rotation"], g.get_rotation.numpy())
    assert np.allclose(out["opacity"], g.get_opacity.detach().numpy()[:, 0])
    assert np.allclose(out["f_dc"], g._features_dc.numpy()[:, 0]) and out["up"] == [0.0, 0.0, 1.0]
    z = save_raw(str(tmp_path / "raw.npz"), **out)
    assert np.allclose(z["up"], [0, 0, 1]) and z["xyz"].dtype == np.float32


def test_save_makes_the_run_dir(tmp_path):
    p = tmp_path / "rvg_p1" / "gen_gs_raw.npz"
    save_raw(str(p), **gaussians())
    assert p.exists()


@pytest.mark.parametrize("change, match", [
    ({"opacity": np.linspace(-6.0, 8.0, 50)}, "logits"),  # not activated: an error, never a silent clip
    ({"rgb": np.full((50, 3), 200.0), "f_dc": None}, "0..255"),
    ({"scale": np.full((50, 3), 1e-60)}, "50 Gaussians with a non-positive"),  # 0 in float32, the dtype written
    ({"f_dc": np.zeros((50, 3, 16))}, "f_dc"),
    ({"cam_c2w": np.tile(np.eye(4), (2, 1, 1)), "cam_names": [0, 1]}, "as str"),
    ({"cam_c2w": np.ones((2, 4, 4)), "cam_names": ["00", "01"]}, "last row"),
])
def test_save_validation_not_activated(tmp_path, change, match):
    with pytest.raises(ValueError, match=match):
        save_raw(str(tmp_path / "raw.npz"), **{**gaussians(), **change})
    assert not (tmp_path / "raw.npz").exists()


def test_save_torch_tensors(tmp_path):
    torch = pytest.importorskip("torch")
    g = gaussians()
    t = {k: torch.tensor(v, dtype=torch.float16 if k == "f_dc" else torch.float32) for k, v in g.items()}
    t["opacity"] = t["opacity"][:, None].requires_grad_()  # (N,1), on the graph: as a generator's decoder leaves it
    z = save_raw(str(tmp_path / "raw.npz"), **t)
    assert z["opacity"].shape == (50,) and z["f_dc"].dtype == np.float32
    assert np.allclose(z["xyz"], g["xyz"], atol=1e-6) and np.allclose(z["f_dc"], g["f_dc"], atol=5e-3)


def test_from_mesh_file_scene_parts(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    from PIL import Image
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)

    def textured(colour):
        vis = trimesh.visual.TextureVisuals(uv=np.zeros((3, 2)), material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(np.full((2, 2, 3), colour, np.uint8))))
        return trimesh.Trimesh(V, [[0, 1, 2]], visual=vis, process=False)

    def at_z(z):
        T = np.eye(4)
        T[2, 3] = z
        return T
    plain = trimesh.visual.TextureVisuals(uv=np.zeros((3, 2)), material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[0, 255, 0, 255]))
    scene = trimesh.Scene()
    scene.add_geometry(textured((255, 0, 0)), node_name="red", transform=at_z(0.0))
    scene.add_geometry(textured((0, 0, 255)), node_name="blue", transform=at_z(5.0))  # the node transform places it
    scene.add_geometry(trimesh.Trimesh(V, [[0, 1, 2]], visual=plain, process=False), node_name="green",
                       transform=at_z(-5.0))                                          # no texture: the material colour
    p = str(tmp_path / "parts.glb")
    scene.export(p)
    g = from_mesh_file(p, n=600)
    z = g["xyz"][:, 2]
    assert np.allclose(np.sort(np.unique(z.round(6))), [-5, 0, 5])
    for height, colour in ((0, [1, 0, 0]), (5, [0, 0, 1]), (-5, [0, 1, 0])):
        part = np.abs(z - height) < 1e-6
        assert abs(part.mean() - 1 / 3) < 0.08 and np.allclose(g["rgb"][part], colour)


def test_cli(tmp_path, monkeypatch, capsys):
    trimesh = pytest.importorskip("trimesh")
    import gen_io
    col = np.concatenate([np.round(CUBE_V * 255), np.full((8, 1), 255)], 1).astype(np.uint8)
    mesh = str(tmp_path / "cube.ply")
    trimesh.Trimesh(CUBE_V, CUBE_F, vertex_colors=col, process=False).export(mesh)
    out = str(tmp_path / "run" / "gen_gs_raw.npz")
    monkeypatch.setattr(sys, "argv", ["gen_io.py", "--mesh", mesh, "--out", out, "--n", "500", "--up", "0", "2", "0"])
    gen_io.main()
    z = load_raw(out)
    assert z["xyz"].shape == (500, 3) and np.allclose(z["up"], UP_GLB) and "500 Gaussians" in capsys.readouterr().out
    assert np.allclose(f_dc_to_rgb(z["f_dc"]), z["xyz"], atol=1e-5)


TRELLIS_GS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "TRELLIS", "trellis",
                          "representations", "gaussian")


def test_from_trellis_gaussian_real_class(tmp_path, monkeypatch):
    """TRELLIS' own Gaussian (not a copy of its accessors), on the CPU: gaussian_model.py and general_utils.py loaded
    as a stand-alone package (trellis/__init__ imports the whole model zoo), Tensor.cuda a no-op, utils3d's two
    quaternion functions from frame.py. Also its save_ply -> from_3dgs_ply, and the up axis of that PLY."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    if not os.path.isfile(os.path.join(TRELLIS_GS, "gaussian_model.py")):
        pytest.skip("TRELLIS submodule not checked out")
    import importlib
    import types
    from frame import mat_to_quat
    pkg = types.ModuleType("_trellis_gs")
    pkg.__path__ = [TRELLIS_GS]
    u3 = types.ModuleType("utils3d")
    u3.numpy = types.SimpleNamespace(quaternion_to_matrix=quat_to_mat,
                                     matrix_to_quaternion=lambda R: np.stack([mat_to_quat(r) for r in R]))
    monkeypatch.setitem(sys.modules, "_trellis_gs", pkg)
    monkeypatch.setitem(sys.modules, "utils3d", u3)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    Gaussian = importlib.import_module("_trellis_gs.gaussian_model").Gaussian
    # the representation_config of TRELLIS-image-large's slat_dec_gs
    g = Gaussian(aabb=[-0.5, -0.5, -0.5, 1.0, 1.0, 1.0], mininum_kernel_size=9e-4, scaling_bias=4e-3, opacity_bias=0.1,
                 scaling_activation="softplus", device="cpu")
    ref = gaussians(40)
    ref["xyz"] = np.clip(ref["xyz"] * 0.2, -0.5, 0.5)
    ref["opacity"] = np.clip(ref["opacity"], 0.02, 0.98)
    t = {k: torch.tensor(v, dtype=torch.float32) for k, v in ref.items()}
    g.from_xyz(t["xyz"]), g.from_scaling(t["scale"]), g.from_rotation(t["rotation"])
    g.from_opacity(t["opacity"][:, None]), g.from_features(t["f_dc"][:, None])
    assert not np.allclose(g._xyz.numpy(), ref["xyz"], atol=0.1) and not np.allclose(g._scaling.numpy(), ref["scale"])

    out = from_trellis_gaussian(g)
    unit = ref["rotation"] / np.linalg.norm(ref["rotation"], axis=1, keepdims=True)
    assert np.allclose(out["xyz"], ref["xyz"], atol=1e-6) and np.allclose(out["scale"], ref["scale"], rtol=1e-4)
    assert np.allclose(out["rotation"], unit, atol=1e-6) and np.allclose(out["opacity"], ref["opacity"], atol=1e-6)
    assert np.allclose(out["f_dc"], ref["f_dc"], atol=1e-6) and tuple(out["up"]) == UP_TRELLIS

    p = str(tmp_path / "raw_frame.ply")  # no axis change: the PLY reader must give the same Gaussians
    g.save_ply(p, transform=None)
    ply = from_3dgs_ply(p)
    assert all(np.allclose(ply[k], out[k], atol=1e-5) for k in ("xyz", "scale", "opacity", "f_dc"))
    assert np.allclose(ply["rotation"] / np.linalg.norm(ply["rotation"], axis=1, keepdims=True), unit, atol=1e-5)
    p = str(tmp_path / "default.ply")    # save_ply's default axis change: up is UP_TRELLIS_PLY in that file
    g.save_ply(p)
    turned = from_3dgs_ply(p)
    assert np.allclose(turned["xyz"] @ np.array(UP_TRELLIS_PLY), out["xyz"] @ np.array(UP_TRELLIS), atol=1e-6)
    assert not np.allclose(turned["xyz"], out["xyz"], atol=1e-3)

    def variance_along(d, up):  # u^T R diag(s^2) R^T u: the Gaussians turn with the frame
        return (((quat_to_mat(d["rotation"]) * d["scale"][:, None]) ** 2) * (np.array(up) ** 2)[:, None]).sum((1, 2))
    assert np.allclose(variance_along(turned, UP_TRELLIS_PLY), variance_along(out, UP_TRELLIS), rtol=1e-4)
