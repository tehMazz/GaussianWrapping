"""CPU tests of the env-independent parts of the gen7 UniForge3D arm with the pinned P3
(completion/uniforge2_complete.py).

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_uniforge2.py
"""
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
from frame import rot_z, voxel_centres  # noqa: E402
from uniforge2_complete import (DEFAULT_RUNS, RUNS, attached, compose_similarity, exclusive_structure,  # noqa: E402
                                glb_to_model, input_name, invert_similarity, load_external_structure, model_square, model_to_glb,
                                output_to_obj, resample_grids, resample_structure, sample_texture, stage1_to_obj,
                                view_order, violation, write_inputs)


def empty_grids(G):
    z = np.zeros((G, G, G), bool)
    return {"known": z.copy(), "free": z.copy(), "other": z.copy(), "outside": z.copy()}


def random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


# ---------------------------------------------------------------- views
def test_anchor_is_the_largest_visible_view_then_prep_order():
    cams = [{"name": n, "visible_px": v} for n, v in (("00", 10), ("01", 50), ("02", 30), ("03", 50))]
    assert view_order(cams) == [1, 0, 2, 3]  # the first of the two largest
    assert view_order([{"name": "00", "visible_px": 9}, {"name": "01", "visible_px": 1}]) == [0, 1]
    assert view_order([{"name": "00"}, {"name": "01"}]) == [0, 1]  # no visible_px: prep order


def test_input_names_sort_in_feeding_order():
    views = ["07", "00", "11", "03", "10", "02"] + [f"{i:02d}" for i in range(20, 60)]
    names = [input_name(pos, v) for pos, v in enumerate(views)]
    assert sorted(names) == names and len(set(names)) == len(names)
    assert names[0] == "00_view07.png"


def test_write_inputs_anchor_first_and_alpha(tmp_path):
    views = tmp_path / "prep" / "views"
    views.mkdir(parents=True)
    cams = []
    for i, n_vis in enumerate((4, 9, 6)):  # view 01 has the largest visible area
        photo = np.full((6, 8, 3), 40 * (i + 1), np.uint8)
        vis = np.zeros((6, 8), np.uint8)
        vis.reshape(-1)[:n_vis] = 255
        Image.fromarray(photo).save(views / f"photo_{i:02d}.png")
        Image.fromarray(vis).save(views / f"vis_{i:02d}.png")
        Image.fromarray(np.dstack([photo, vis])).save(views / f"rgba_{i:02d}.png")
        cams.append({"name": f"{i:02d}", "visible_px": n_vis})
    paths, names = write_inputs(str(tmp_path / "prep"), cams, RUNS["uniforge2_p1"]["cond"], str(tmp_path / "run"))
    assert names == ["01", "00", "02"]
    assert [os.path.basename(p) for p in paths] == ["00_view01.png", "01_view00.png", "02_view02.png"]
    assert sorted(os.listdir(tmp_path / "run" / "inputs")) == [os.path.basename(p) for p in paths]
    first = np.asarray(Image.open(paths[0]))
    assert first.shape == (6, 8, 4) and int((first[..., 3] == 255).sum()) == 9 and (first[..., :3] == 80).all()
    (views / "vis_02.png").unlink()
    Image.fromarray(np.full((6, 8), 255, np.uint8)).save(views / "vis_02.png")
    with pytest.raises(ValueError, match="all 255"):  # an opaque image would send UniForge3D to its background remover
        write_inputs(str(tmp_path / "prep"), cams, "photo_vis", str(tmp_path / "run"))


def test_runs_are_the_three_philosophies():
    assert RUNS["uniforge2_p1"] == {"cond": "photo_vis"} and RUNS["uniforge2_p2"] == {"cond": "gw_render"}
    p3 = RUNS["uniforge2_p3"]
    assert p3["pin_from"] == "uniforge2_p2" and p3["cond"] == RUNS[p3["pin_from"]]["cond"]  # pass 2 = pass 1's inputs
    assert list(DEFAULT_RUNS) == ["uniforge2_p1", "uniforge2_p2", "uniforge2_p3"]  # p3s needs another arm's output
    assert RUNS["uniforge2_p3s"]["structure_from"] == "rvg_p3" and RUNS["uniforge2_p3s"]["pin_from"] == "uniforge2_p2"


def test_model_square_is_the_alpha_box_on_black():
    rgba = np.zeros((40, 60, 4), np.uint8)
    rgba[..., :3] = 200  # colour outside the alpha must not show
    rgba[10:20, 5:45, 3] = 255  # a 40 x 10 box: the square is 40 px, centred on it
    sq = np.asarray(model_square(rgba, side=40))
    assert sq.shape == (40, 40, 3)
    assert (sq[16:24] > 150).all() and (sq[:13] == 0).all() and (sq[27:] == 0).all()


# ---------------------------------------------------------------- frames
def test_glb_axes_round_trip_to_the_z_up_cube():
    rng = np.random.default_rng(0)
    p = rng.uniform(-0.5, 0.5, (100, 3))
    assert np.allclose(model_to_glb(p), np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1))  # the exporter's (x, z, -y)
    assert np.allclose(glb_to_model(model_to_glb(p)), p) and np.allclose(model_to_glb(glb_to_model(p)), p)
    assert np.allclose(glb_to_model([[0.0, 1.0, 0.0]]), [[0.0, 0.0, 1.0]])  # GLB up (+y) is the cube's +z
    M = glb_to_model(np.eye(3)).T
    assert np.allclose(M @ M.T, np.eye(3)) and np.isclose(np.linalg.det(M), 1.0)  # a rotation: nothing is mirrored


def test_recentring_similarities_compose():
    rng = np.random.default_rng(1)
    reg = (1.3, random_rotation(rng), rng.normal(size=3))  # register.py --mode free on pass 1: p = s R o1 + t, any R
    h1 = {"center_model": rng.normal(size=3) * 0.05, "uniform_scale": 1.17}
    h2 = {"center_model": rng.normal(size=3) * 0.05, "uniform_scale": 0.94}
    q = rng.uniform(-0.5, 0.5, (50, 3))  # stage-1 cube points
    o1 = (q - h1["center_model"]) * h1["uniform_scale"]
    p = o1 @ (reg[0] * reg[1]).T + reg[2]
    q_sim = stage1_to_obj(reg, h1)
    assert np.allclose(q @ (q_sim[0] * q_sim[1]).T + q_sim[2], p)
    o2 = (q - h2["center_model"]) * h2["uniform_scale"]  # the pinned pass re-centres differently
    s, R, t = output_to_obj(q_sim, h2)
    assert np.allclose(o2 @ (s * R).T + t, p)
    s, R, t = output_to_obj(q_sim, h1)  # the same re-centring gives the registration back
    assert np.isclose(s, reg[0]) and np.allclose(R, reg[1]) and np.allclose(t, reg[2])


# ---------------------------------------------------------------- grids
def test_resample_identity_is_block_pooling():
    rng = np.random.default_rng(2)
    g = empty_grids(16)
    g["known"] = rng.random((16, 16, 16)) < 0.05
    g["free"] = (rng.random((16, 16, 16)) < 0.8) & ~g["known"]
    known, forbid = resample_grids(g, (1.0, np.eye(3), np.zeros(3)), res=8)
    blocks = lambda a: a.reshape(8, 2, 8, 2, 8, 2).transpose(0, 2, 4, 1, 3, 5).reshape(8, 8, 8, 8)
    assert (known == blocks(g["known"]).any(-1)).all()
    assert (forbid == (blocks(g["free"]).all(-1) & ~known)).all()


def test_forbid_rule():
    g = empty_grids(8)
    g["free"][0:2, 0:2, 0:2] = True  # coarse voxel (0,0,0): all 8 fine voxels proven empty
    g["free"][2:4, 0:2, 0:2] = True
    g["free"][2, 0, 0] = False  # coarse voxel (1,0,0): one fine voxel unknown
    g["other"][4:6, 0:2, 0:2] = True  # coarse voxel (2,0,0): free, other and outside all count
    g["outside"][4, 0, 0], g["other"][4, 0, 0] = True, False
    g["free"][5, 1, 1], g["other"][5, 1, 1] = True, False
    g["free"][6:8, 0:2, 0:2] = True
    g["free"][7, 1, 1], g["known"][7, 1, 1] = False, True  # coarse voxel (3,0,0): 7 empty + 1 known
    known, forbid = resample_grids(g, (1.0, np.eye(3), np.zeros(3)), res=4)
    assert forbid[0, 0, 0] and not forbid[1, 0, 0] and forbid[2, 0, 0]
    assert known[3, 0, 0] and not forbid[3, 0, 0]
    assert known.sum() == 1 and forbid.sum() == 2 and not (known & forbid).any()


def test_resample_through_a_rotation_scale_and_shift():
    rng = np.random.default_rng(3)
    g = empty_grids(16)
    g["known"] = rng.random((16, 16, 16)) < 0.1
    g["outside"] = ~g["known"] & (rng.random((16, 16, 16)) < 0.7)
    # p = Rz(90) q: object (x, y) = (-q_y, q_x), so generator voxel (i, j, k) reads object voxel (15 - j, i, k)
    known, forbid = resample_grids(g, (1.0, rot_z(90), np.zeros(3)), res=16)
    assert (known == g["known"][::-1].transpose(1, 0, 2)).all()
    assert (forbid == g["outside"][::-1].transpose(1, 0, 2)).all()
    # a tilt (the object lies on its side in the scene, the generator returns it standing): p = Rx(90) q, so
    # object (y, z) = (-q_z, q_y) and generator voxel (i, j, k) reads object voxel (i, 15 - k, j)
    Rx = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    known, forbid = resample_grids(g, (1.0, Rx, np.zeros(3)), res=16)
    assert (known == g["known"][:, ::-1].transpose(0, 2, 1)).all()
    assert (forbid == g["outside"][:, ::-1].transpose(0, 2, 1)).all()
    # the generator cube twice as large as ours and shifted: only its part inside our cube carries constraints
    g = empty_grids(8)
    g["known"][3, 4, 5] = True
    g["free"] = ~g["known"]
    s, t = 2.0, np.array([0.25, 0.0, 0.0])
    known, forbid = resample_grids(g, (s, np.eye(3), t), res=16)
    q = voxel_centres(16)[known.reshape(-1)]
    target = (np.array([3, 4, 5]) + 0.5) / 8 - 0.5  # the known prep voxel's centre
    assert len(q) >= 1 and (np.abs(q * s + t - target) <= 0.5 / 8 + 0.5 * s / 16 + 1e-9).all()
    p_centres = voxel_centres(16) * s + t
    beyond = (np.abs(p_centres) > 0.5 + 0.5 * s / 16).any(1).reshape(16, 16, 16)  # voxels wholly outside our cube
    assert not forbid[beyond].any() and not known[beyond].any()
    inside = (np.abs(p_centres) < 0.5 - 0.5 * s / 16).all(1).reshape(16, 16, 16)  # voxels wholly inside it
    assert (forbid | known)[inside].all()


def test_resample_sub_samples_follow_the_scale():
    g = empty_grids(32)
    g["known"][::4, ::4, ::4] = True  # the first of the 4 prep voxels along each edge of a generator voxel
    known, _ = resample_grids(g, (1.0, np.eye(3), np.zeros(3)), res=8)  # default: 4 samples per edge, one per prep voxel
    assert known.all()
    assert not resample_grids(g, (1.0, np.eye(3), np.zeros(3)), res=8, n_sub=1)[0].any()  # the centre alone misses them


def test_violation_and_attached():
    occ = np.zeros((8, 8, 8), bool)
    known, forbid = occ.copy(), occ.copy()
    known[1, 1, 1:4] = True
    forbid[6, 6, 6] = True
    occ[1, 1, 1:3] = True  # one known voxel missed
    occ[2, 2, 3] = True  # touches the known voxels diagonally
    occ[6, 6, 6] = True  # in forbidden space, detached
    assert np.isclose(violation(occ, known, forbid), (1 + 1) / 3)
    out, dropped = attached(occ, known)
    assert dropped == 1 and not out[6, 6, 6] and out[2, 2, 3] and out[1, 1, 3]  # known is always kept


# ---------------------------------------------------------------- a given structure (p3s)
def test_similarity_inverse_and_composition():
    rng = np.random.default_rng(4)
    a = (1.7, random_rotation(rng), rng.normal(size=3))
    b = (0.6, random_rotation(rng), rng.normal(size=3))
    x = rng.normal(size=(20, 3))
    move = lambda sim, p: p @ (sim[0] * sim[1]).T + sim[2]
    assert np.allclose(move(invert_similarity(a), move(a, x)), x)
    assert np.allclose(move(compose_similarity(a, b), x), move(a, move(b, x)))


def test_external_structure_into_the_generator_cube(tmp_path):
    rng = np.random.default_rng(5)
    occ = rng.random((64, 64, 64)) < 0.02
    coords = np.argwhere(occ).astype(np.int32)
    np.savez(tmp_path / "gen_gs.npz", coords64=coords, yaw=np.float64(90.0))
    got, ext_sim = load_external_structure(str(tmp_path))
    assert (got == occ).all()
    assert np.isclose(ext_sim[0], 1.0) and np.allclose(ext_sim[1], rot_z(90).T) and np.allclose(ext_sim[2], 0)
    # the generator's stage-1 cube = the external cube (same similarity to the object): the structure comes back
    assert (resample_structure(occ, ext_sim, ext_sim) == occ).all()
    # the stage-1 cube = our object cube: p_obj = Rz(90)^T q_ext, so stage-1 voxel (i, j, k) reads external (63 - j, i, k)
    assert (resample_structure(occ, ext_sim, (1.0, np.eye(3), np.zeros(3))) == occ[::-1].transpose(1, 0, 2)).all()
    # a stage-1 cube half the size of the object cube: each external voxel covers 2 x 2 x 2 of its voxels
    np.savez(tmp_path / "gen_gs.npz", coords64=coords, sim_s=np.float64(1.0), sim_R=np.eye(3), sim_t=np.zeros(3))
    got, ext_sim = load_external_structure(str(tmp_path))
    fine = resample_structure(got, ext_sim, (0.5, np.eye(3), np.zeros(3)))
    assert (fine == np.repeat(np.repeat(np.repeat(occ[16:48, 16:48, 16:48], 2, 0), 2, 1), 2, 2)).all()
    # twice the size: nothing is lost (every external voxel gets a sample), outside the external cube stays empty
    coarse = resample_structure(got, ext_sim, (2.0, np.eye(3), np.zeros(3)))
    blocks = occ.reshape(32, 2, 32, 2, 32, 2).any((1, 3, 5))
    assert (coarse[16:48, 16:48, 16:48] == blocks).all() and coarse.sum() == blocks.sum()
    np.savez(tmp_path / "gen_gs.npz", xyz=np.zeros((1, 3)))
    with pytest.raises(KeyError, match="coords64"):
        load_external_structure(str(tmp_path))


def test_exclusive_structure_drops_the_copy_of_the_observed_surface():
    n = 32
    occ, known, forbid = (np.zeros((n, n, n), bool) for _ in range(3))
    known[4:28, 4:16, 10] = True  # our observed surface: half of a sheet at z = 10 (y < 16)
    occ[4:28, 4:28, 11] = True  # the generator's sheet, one voxel beside ours, over the whole extent
    forbid[:, :, :8] = True
    occ[10, 10, 5] = True  # and a voxel in proven-empty space
    out, removed = exclusive_structure(occ, known, forbid, r=2)
    assert out[known].all() and not out[forbid].any()
    assert not out[6:26, 4:12, 11].any()  # its copy next to our surface is gone
    assert out[4:28, 19:28, 11].all()  # the part we never saw stays
    assert out[4:28, 16:19, 11].all()  # and runs on up to our surface: no gap at the seam
    assert attached(out, known)[1] == 0  # so nothing is detached from the observed part
    plain = (occ | known) & ~forbid
    assert removed == plain.sum() - out.sum() > 0
    out2, removed2 = exclusive_structure(known.copy(), known, forbid, r=2)  # nothing generated: ours alone
    assert (out2 == known).all() and removed2 == 0


def test_sample_texture_bilinear_with_v_up():
    tex = np.zeros((2, 3, 3), np.uint8)
    tex[0] = [[0, 0, 0], [255, 0, 0], [255, 255, 0]]  # top row (v = 1)
    tex[1] = [[0, 0, 255], [0, 0, 255], [0, 0, 255]]  # bottom row (v = 0)
    got = sample_texture(tex, np.array([[0.0, 1.0], [0.5, 1.0], [1.0, 1.0], [0.25, 1.0], [0.3, 0.0], [0.5, 0.5], [7.0, -3.0]]))
    assert np.allclose(got[:3], [[0, 0, 0], [1, 0, 0], [1, 1, 0]])  # the texels themselves
    assert np.allclose(got[3], [0.5, 0, 0])  # half way between two texels
    assert np.allclose(got[4], [0, 0, 1]) and np.allclose(got[5], [0.5, 0, 0.5])
    assert np.allclose(got[6], [0, 0, 1])  # uv outside [0, 1] is clamped


def test_mesh_file_to_raw_per_sample_keeps_texture_detail(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    from gen_io import f_dc_to_rgb, save_raw
    from uniforge2_complete import mesh_file_to_raw
    # one quad (two big triangles) in GLB axes with a black / white checker texture: the vertex uv all fall on corners
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    checker = (np.indices((64, 64)).sum(0) // 8 % 2 * 255).astype(np.uint8)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(np.dstack([checker] * 3)))
    mesh = trimesh.Trimesh(v, [[0, 1, 2], [0, 2, 3]], visual=trimesh.visual.TextureVisuals(uv=uv, material=material), process=False)
    path = str(tmp_path / "prediction.glb")
    mesh.export(path)
    raw, info = mesh_file_to_raw(path, 4000, per_sample=True)
    assert info["faces"] == 2 and info["colour"] == "texture at every sample" and np.allclose(raw["up"], [0, 0, 1])
    grey = raw["rgb"].mean(1)
    assert (grey < 0.1).mean() > 0.3 and (grey > 0.9).mean() > 0.3  # both checker colours, not their blend
    assert np.allclose(raw["xyz"][:, 1], 0, atol=1e-9)  # GLB (x, y, 0) -> the z-up cube (x, 0, y)
    flat, info = mesh_file_to_raw(path, 4000, per_sample=False)  # vertex colours: the four corner texels, interpolated
    assert info["colour"] == "texture at the vertices" and flat["rgb"].mean(1).std() < grey.std()
    z = save_raw(str(tmp_path / "raw.npz"), **raw)  # and it is a valid RAW file
    assert np.allclose(f_dc_to_rgb(z["f_dc"]), raw["rgb"], atol=1e-5)
