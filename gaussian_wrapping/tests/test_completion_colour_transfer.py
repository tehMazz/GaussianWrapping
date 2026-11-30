"""CPU tests of the corresponding-surface colour transfer (completion/colour_transfer.py), on synthetic data.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_colour_transfer.py

A known affine map is recovered (fit alone and end to end), identity when the colours already match, the < 500 pairs
guard, the rgb <-> f_dc round trip, the gain limit, the train cameras (COLMAP text / binary, llff split), the
train-view SH colour (field of view, occlusion, fallback), the selection check (offset fallback, identity), and that
only f_dc changes: in the full gen_gs.npz (a real file, written without following an old symlink) and the selection.
Palette map (gen7d): Lab against skimage (out of gamut too); two materials with different known maps recovered (a
single affine cannot); K = 1 kept for one material; the shrinkage towards the global map; a saturated channel keeps the
global gain whatever the cluster size, no gain changes sign, a limited map keeps the mean anchor; a material flattened
by misaligned textures takes its own mean with the global contrast (own_mean); the soft assignment is continuous; far
colours get the global map then identity, and a cluster's map never applies beyond its own range; the per-cluster
selection check (own, own_mean, global, identity; the cluster's own contrast reference; unchecked small clusters); the
hue tests; the checks never see the test pairs; end to end: <run>pm with the palette, and the gen7c candidates
(--maps affine per_channel moment offset --suffix cm) still give one global map in <run>cm.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import colour_transfer as ct  # noqa: E402

A_TRUE = np.array([[0.9, 0.1, 0.0], [0.0, 1.1, 0.05], [0.05, 0.0, 0.8]])
B_TRUE = np.array([0.05, -0.04, 0.08])
C1 = 0.4886025119029199


def test_rgb_fdc_round_trip():
    f = np.random.default_rng(0).normal(0, 1, (1000, 3)).astype(np.float32)
    assert np.allclose(ct.rgb_to_fdc(ct.fdc_to_rgb(f)), f, atol=1e-6)
    rgb = np.random.default_rng(1).random((1000, 3))
    assert np.allclose(ct.fdc_to_rgb(ct.rgb_to_fdc(rgb)), rgb, atol=1e-12)
    assert ct.SH_C0 == pytest.approx(0.28209479177387814)
    assert np.allclose(ct.fdc_to_rgb(np.zeros(3)), 0.5)


def test_known_affine_recovered_with_outliers():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.15, 0.85, (20000, 3))
    y = x @ A_TRUE.T + B_TRUE + rng.normal(0, 0.01, x.shape)
    out = rng.random(len(x)) < 0.1
    y[out] = rng.random((out.sum(), 3))  # 10 % wrong pairs
    A, b = ct.fit_affine(x, y, ridge=1e-6)
    assert np.abs(A - A_TRUE).max() < 0.03 and np.abs(b - B_TRUE).max() < 0.02
    a, bg = ct.fit_gain(x, x * [0.8, 1.2, 0.9] + [0.1, -0.05, 0.0], ridge=1e-6)
    assert np.allclose(a, [0.8, 1.2, 0.9], atol=1e-3) and np.allclose(bg, [0.1, -0.05, 0.0], atol=1e-3)


def test_ridge_pulls_towards_identity():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.3, 0.7, (5000, 3))
    y = 0.5 * x + 0.3
    A_weak, _ = ct.fit_affine(x, y, ridge=1e-8)
    A_strong, b_strong = ct.fit_affine(x, y, ridge=10.0)
    assert np.allclose(A_weak, 0.5 * np.eye(3), atol=1e-3)
    assert np.abs(A_strong - np.eye(3)).max() < 0.01
    assert np.allclose(b_strong, y.mean(0) - x.mean(0) @ A_strong.T, atol=1e-3)  # the offset stays free


def test_gain_limit_and_robust_offset():
    A, s = ct.limit_gain(np.diag([0.1, 1.0, 3.0]), 0.5, 2.0)
    assert np.allclose(np.sort(s), [0.1, 1.0, 3.0]) and np.allclose(A, np.diag([0.5, 1.0, 2.0]))
    rng = np.random.default_rng(2)
    x = rng.random((3000, 3))
    y = x @ A.T + [0.1, 0.2, -0.1]
    y[:200] += 0.5  # outliers
    assert np.allclose(ct.robust_offset(x, y, A), [0.1, 0.2, -0.1], atol=0.01)


def random_split(n, rng):
    r = rng.random(n)
    return np.where(r < 0.1, 1, np.where(r < 0.2, 2, 0)).astype(np.int8)


def test_identity_when_colours_match():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.1, 0.9, (20000, 3))
    pairs = {"x": x, "x_fit": x, "y": np.clip(x + rng.normal(0, 0.01, x.shape), 0, 1)}
    split = random_split(len(x), rng)
    A, b, info = ct.choose_map(pairs, split)
    assert info["guard"] is None
    assert np.abs(A - np.eye(3)).max() < 0.02 and np.abs(b).max() < 0.01
    assert np.abs(ct.apply_map(x, A, b) - x).max() < 0.02
    A, b, info = ct.choose_map(pairs, split, force="per_channel")
    assert info["chosen"] == "per_channel" and np.count_nonzero(A - np.diag(np.diag(A))) == 0


def test_guard_few_pairs():
    rng = np.random.default_rng(4)
    x = rng.random((499, 3))
    pairs = {"x": x, "x_fit": x, "y": x * 0.5}
    A, b, info = ct.choose_map(pairs, np.zeros(len(x), np.int8), min_pairs=500)
    assert info["chosen"] == "identity" and "499 pairs < 500" in info["guard"]
    assert np.array_equal(A, np.eye(3)) and np.array_equal(b, np.zeros(3))


def test_selection_check_falls_back_to_offset_then_identity():
    rng = np.random.default_rng(5)
    x = rng.uniform(0.4, 0.6, (20000, 3))
    pairs = {"x": x, "x_fit": x, "y": 0.5 * x + 0.3 + rng.normal(0, 0.003, x.shape)}  # gain 0.5, shift +0.05
    split = random_split(len(x), rng)
    sel = rng.uniform(0.05, 0.15, (3000, 3))  # far below the paired range: the affine would lift it by ~0.25
    A, b, info = ct.choose_map(pairs, split, sel, ours_mean=pairs["y"].mean(0), ridge=1e-6, gain_min=0.1)
    assert info["best_by_validation"] in ("affine", "per_channel")
    assert info["selection_checks"]["affine"]["failed"] == ["shift"]
    # the moment map has gain std(y) / std(x) = 0.5 too, so it extrapolates the same way: offset
    assert info["selection_checks"]["moment"]["failed"] == ["shift"]
    assert info["chosen"] == "offset" and "shift" in info["sel_guard"]
    assert np.allclose(A, np.eye(3)) and np.allclose(b, 0.05, atol=0.01)
    # without the check: the best map by validation error
    _, _, info2 = ct.choose_map(pairs, split, sel, ours_mean=pairs["y"].mean(0), ridge=1e-6, gain_min=0.1,
                                sel_check=False)
    assert info2["chosen"] == info["best_by_validation"] and info2["sel_guard"] is None
    # every map pushes a selection that already sits on our mean away from it: identity
    pairs3 = {"x": x, "x_fit": x, "y": x + 0.2}
    sel3 = rng.normal(0.7, 0.05, (3000, 3)).clip(0, 1)
    A, b, info3 = ct.choose_map(pairs3, split, sel3, ours_mean=np.full(3, 0.7), ridge=1e-6)
    assert info3["chosen"] == "identity" and "no map passes" in info3["sel_guard"]
    assert all("away" in c["failed"] for c in info3["selection_checks"].values())
    # forced: applied, the check only recorded
    _, _, info4 = ct.choose_map(pairs3, split, sel3, ours_mean=np.full(3, 0.7), force="offset")
    assert info4["chosen"] == "offset" and info4["auto_choice"] == "identity" and not info4["selection_check_applied"]


def test_moment_map_when_regression_flattens():
    rng = np.random.default_rng(8)
    x = rng.uniform(0.2, 0.8, (40000, 3))
    y = 0.3 + 0.25 * x + 0.25 * rng.permutation(x)  # half the texture does not line up: regression gain 0.25
    pairs = {"x": x, "x_fit": x, "y": y}
    split = random_split(len(x), rng)
    sel = rng.uniform(0.2, 0.8, (5000, 3))
    A, b, info = ct.choose_map(pairs, split, sel, ours_mean=y.mean(0), ridge=1e-6, gain_min=0.1)
    assert np.allclose(np.diag(info["affine"]["matrix"]), 0.25, atol=0.02)
    assert "contrast" in info["selection_checks"][info["best_by_validation"]]["failed"]
    assert info["chosen"] == "moment" and np.allclose(np.diag(A), y.std(0) / x.std(0), atol=0.01)
    assert np.allclose(ct.apply_map(sel, A, b).std(0), y.std(0), rtol=0.05)  # contrast as ours


def test_selection_check_contrast():
    x_pairs = np.random.default_rng(6).uniform(0.2, 0.8, (5000, 3))
    sel = np.random.default_rng(7).uniform(0.2, 0.8, (5000, 3))
    flat = ct.selection_check(0.5 * np.eye(3), np.full(3, 0.25), x_pairs, sel, np.full(3, 0.5), np.ones(3))
    assert not flat["contrast_ok"] and flat["shift_ok"] and flat["away_ok"]  # halves contrast, ours is not flatter
    ok = ct.selection_check(0.5 * np.eye(3), np.full(3, 0.25), x_pairs, sel, np.full(3, 0.5), np.full(3, 0.5))
    assert ok["ok"]  # ours is half as contrasted as the generated copy: halving is allowed


def test_block_assign_whole_blocks():
    rng = np.random.default_rng(5)
    xyz = rng.random((20000, 3)) * 10
    lab = ct.block_assign(xyz, 1.0, (0.1, 0.1), seed=0)
    assert 0.07 < (lab == 1).mean() < 0.13 and 0.07 < (lab == 2).mean() < 0.13
    keys = [tuple(k) for k in np.floor(xyz).astype(int)]
    by_block = {}
    for k, v in zip(keys, lab):
        by_block.setdefault(k, set()).add(int(v))
    assert all(len(v) == 1 for v in by_block.values())


def test_build_pairs_radius_and_kernel():
    obs = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    obs_rgb = np.array([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])
    gen = np.array([[0.05, 0, 0], [0.5, 0, 0], [5.0, 0, 0], [0.95, 0, 0]])
    p = ct.build_pairs(gen, np.full((4, 3), 0.5), np.array([0.9, 0.9, 0.9, 0.1]), obs, obs_rgb, radius=0.3,
                       gen_smooth=0)
    assert list(p["idx"]) == [0]  # 0.5 / 5.0 beyond the radius, 0.95 too transparent
    assert np.allclose(p["y"], 0.2) and np.allclose(p["dist"], 0.05)


# ------------------------------------------------------------------------------------------ cameras and SH colour
def write_colmap_text(src, centres, targets, names, W=100, H=100, f=100.0):
    """COLMAP text model (PINHOLE) of cameras at `centres` looking at `targets` (OpenCV axes, y down)."""
    d = src / "sparse" / "0"
    d.mkdir(parents=True)
    (d / "cameras.txt").write_text(f"1 PINHOLE {W} {H} {f} {f} {W / 2} {H / 2}\n")
    lines = []
    for i, (c, t, name) in enumerate(zip(centres, targets, names)):
        z = (np.asarray(t, float) - c) / np.linalg.norm(np.asarray(t, float) - c)
        up = np.array([0.0, 0, 1]) if abs(z[2]) < 0.9 else np.array([0.0, 1, 0])
        x = np.cross(z, up)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])  # world -> camera rows
        q = Rotation.from_matrix(R).as_quat()  # x y z w
        tv = -R @ c
        lines.append(f"{i + 1} {q[3]} {q[0]} {q[1]} {q[2]} {tv[0]} {tv[1]} {tv[2]} 1 {name}\n\n")
    (d / "images.txt").write_text("".join(lines))
    return d


def test_train_cameras_text_and_split(tmp_path):
    centres = np.array([[4 * np.cos(a), 4 * np.sin(a), 1.0] for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
    names = [f"{i:03d}.png" for i in range(16)][::-1]  # unsorted on disk
    write_colmap_text(tmp_path, centres, np.zeros((16, 3)), names)
    cams = ct.train_cameras(str(tmp_path), True, 8, exclude=["005"])
    assert [c.image_name for c in cams] == [f"{i:03d}" for i in range(16) if i % 8 and i != 5]
    by = {n[:3]: c for n, c in zip(names, centres)}
    for cam in cams:
        assert np.allclose(cam.C, by[cam.image_name], atol=1e-9)
        assert np.allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-9) and cam.tanx == pytest.approx(0.5)
        pc = cam.R @ np.zeros(3) + cam.t  # the origin is straight ahead
        assert pc[2] > 0 and np.allclose(pc[:2], 0, atol=1e-9)
    assert len(ct.train_cameras(str(tmp_path), False, 8)) == 16


def test_read_images_binary(tmp_path):
    path = tmp_path / "images.bin"
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 2))
        for i, n2d in ((1, 3), (2, 0)):
            f.write(struct.pack("<idddddddi", i, 1, 0, 0, 0, i, 2 * i, 3 * i, 1))
            f.write(f"img{i}.jpg".encode() + b"\x00")
            f.write(struct.pack("<Q", n2d) + struct.pack("<" + "ddq" * n2d, *([1.0, 2.0, 7] * n2d)))
    imgs = ct._read_images_binary(str(path))
    assert [i[0] for i in imgs] == ["img1.jpg", "img2.jpg"] and [i[3] for i in imgs] == [1, 1]
    assert np.allclose(imgs[1][2], [2, 4, 6]) and np.allclose(imgs[0][1], [1, 0, 0, 0])


def test_view_averaged_rgb_fov_occlusion_fallback(tmp_path):
    from types import SimpleNamespace
    cams = [SimpleNamespace(image_name=str(i), R=np.eye(3), t=-np.array([cx, 0.0, -5.0]), C=np.array([cx, 0.0, -5.0]),
                            tanx=0.5, tany=0.5) for i, cx in enumerate((-1.0, 0.0, 1.0))]
    g = np.linspace(-1, 1, 101)
    sheet = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    occ = np.c_[sheet, np.zeros(len(sheet))]  # a dense sheet at z = 0, the cameras at z = -5 look along +z
    pts = np.array([[0.5, 0, 0], [0.5, 0, 1.0], [2.2, 0, 0]])  # on the sheet / behind it / beside it
    sh = np.zeros((3, 3, 4))
    sh[:, :, 3] = -1.0  # colour = 0.5 + C1 * x component of the view direction
    rgb, info = ct.view_averaged_rgb(sh, 1, pts, occ, cams, vox=0.02, pix_vox=1.0, tol_vox=6.0,
                                     centre=np.zeros(3))

    def col(p, ids):
        d = np.array([(p - cams[i].C) / np.linalg.norm(p - cams[i].C) for i in ids])
        return np.full(3, (0.5 + C1 * d[:, 0]).mean())

    assert np.allclose(rgb[0], col(pts[0], [0, 1, 2]))  # seen by all three
    assert np.allclose(rgb[1], col(pts[1], [0, 1, 2]))  # hidden from all: in-view fallback
    assert np.allclose(rgb[2], col(pts[2], [1, 2]))  # outside camera 0's field of view (3.2 / 5 > 0.5)
    assert info["fallback_in_view"] == 1 and info["fallback_sh0"] == 0 and info["cameras"] == 3


# ------------------------------------------------------------------------------------------------- end to end
def write_ply(path, fields):
    names = list(fields)
    n = len(fields[names[0]])
    data = np.empty(n, dtype=[(k, "<f4") for k in names])
    for k in names:
        data[k] = fields[k]
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    head += "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(data.tobytes())


def sphere(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def colour_field(p):
    return 0.5 + 0.3 * p  # smooth, in [0.2, 0.8]


def make_scene(tmp_path, n_obs=6000, n_gen=8000, f_rest_scale=0.0):
    """our sphere (label 1, front half z > 0 observed, SH degree 1, 8 cameras above it) and a generated sphere whose
    colours are A_TRUE^-1 (ours - B_TRUE)."""
    import torch
    rng = np.random.default_rng(0)
    model, prep, run, src = tmp_path / "model", tmp_path / "prep", tmp_path / "k1" / "gen_p1", tmp_path / "src"
    it = model / "point_cloud" / "iteration_7"
    for d in (it, prep, run / "select"):
        d.mkdir(parents=True)
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    write_colmap_text(src, np.c_[3 * np.cos(a), 3 * np.sin(a), np.full(8, 3.0)], np.zeros((8, 3)),
                      [f"{i:02d}.png" for i in range(8)])
    (model / "cfg_args").write_text(f"Namespace(sh_degree=1, source_path='{src}', eval=False, llff=8)")
    p = sphere(n_obs, rng)
    rgb = colour_field(p)
    f = ct.rgb_to_fdc(rgb)
    fields = {"x": p[:, 0], "y": p[:, 1], "z": p[:, 2], "f_dc_0": f[:, 0], "f_dc_1": f[:, 1], "f_dc_2": f[:, 2]}
    rest = np.zeros((n_obs, 3, 3))
    rest[:, :, 1] = -f_rest_scale  # degree-1 term + C1 z_dir sh: seen from above (z_dir < 0), brighter
    fields.update({f"f_rest_{i}": rest.reshape(n_obs, 9)[:, i] for i in range(9)})
    fields.update({"opacity": np.full(n_obs, 2.0), "scale_0": np.full(n_obs, -4.0)})
    write_ply(it / "point_cloud.ply", fields)
    labels = torch.ones(n_obs, dtype=torch.int32)
    labels[:100] = 0
    torch.save(labels, it / "labels.pt")
    observed = torch.from_numpy(p[:, 2] > 0) & (labels == 1)
    closure = torch.from_numpy(p[:, 2] <= 0) & (labels == 1)
    torch.save({"seen": torch.full((n_obs,), 50.0), "labels": labels, "observed": observed, "closure": closure},
               prep / "seen.pt")
    with open(prep / "object.json", "w") as fh:
        json.dump({"centre": [0, 0, 0], "R": np.eye(3).tolist(), "scale": 3.2, "grid": 32,
                   "stats": {"label": 1, "iteration": 7, "voxel_edge": 0.1, "model": str(model), "train_views": 8,
                             "heldout": []}}, fh)
    q = sphere(n_gen, rng) * (1 + rng.normal(0, 0.005, (n_gen, 1)))
    gen_rgb = (colour_field(q / np.linalg.norm(q, axis=1, keepdims=True)) - B_TRUE) @ np.linalg.inv(A_TRUE).T
    assert gen_rgb.min() > 0 and gen_rgb.max() < 1
    gen = {"xyz": q.astype(np.float32), "scale": np.full((n_gen, 3), 0.01, np.float32),
           "rotation": np.tile(np.float32([1, 0, 0, 0]), (n_gen, 1)), "opacity": np.full(n_gen, 0.9, np.float32),
           "f_dc": ct.rgb_to_fdc(gen_rgb).astype(np.float32)}
    np.savez(run / "gen_gs.npz", **gen)
    back = q[:, 2] < -0.2  # the selection: never observed
    sel = {k: v[back] for k, v in gen.items()}
    sel["source"] = np.ones(back.sum(), np.int8)
    np.savez_compressed(run / "select" / "gen_gs.npz", **sel)
    return model, prep, run, gen_rgb[back], back


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_end_to_end_recovers_map_and_changes_only_f_dc(tmp_path):
    model, prep, run, sel_rgb, back = make_scene(tmp_path)
    out = tmp_path / "k1" / "gen_p1cm"
    (out / "select").mkdir(parents=True)
    os.symlink("../gen_p1/gen_gs.npz", out / "gen_gs.npz")  # the old layout: must not be written through
    h_sel, h_gen = sha(run / "select" / "gen_gs.npz"), sha(run / "gen_gs.npz")
    rec = ct.main(["--prep", str(prep), "--model", str(model), "--run", str(run), "--out", str(out),
                   "--ridge", "1e-6", "--no_sel_check"])
    assert rec["chosen"] == "affine" and rec["n_pairs"] > 1000 and rec["guard"] is None
    assert np.abs(np.array(rec["matrix"]) - A_TRUE).max() < 0.05
    assert np.abs(np.array(rec["offset"]) - B_TRUE).max() < 0.04
    assert rec["target"]["kind"] == "view" and rec["target"]["cameras"] == 8
    assert np.abs(rec["target"]["mean_minus_f_dc"]).max() < 1e-6  # f_rest = 0: the view colour is SH0
    h = rec["errors"]["heldout_pairs"]
    assert h["after"]["mean_l2"] < 0.3 * h["before"]["mean_l2"]
    # inputs untouched; gen_gs.npz is a real file now, the selection written after it
    assert sha(run / "select" / "gen_gs.npz") == h_sel and sha(run / "gen_gs.npz") == h_gen
    assert not os.path.islink(out / "gen_gs.npz")
    assert os.stat(out / "select" / "gen_gs.npz").st_mtime_ns >= os.stat(out / "gen_gs.npz").st_mtime_ns
    A, b = np.array(rec["matrix"]), np.array(rec["offset"])
    for src_f, dst_f in ((run / "gen_gs.npz", out / "gen_gs.npz"),
                         (run / "select" / "gen_gs.npz", out / "select" / "gen_gs.npz")):
        with np.load(src_f) as a, np.load(dst_f) as c:
            assert sorted(a.files) == sorted(c.files)
            for k in a.files:
                assert a[k].dtype == c[k].dtype and a[k].shape == c[k].shape
                if k != "f_dc":
                    assert np.array_equal(a[k], c[k]), k
            expect = ct.apply_map(np.clip(ct.fdc_to_rgb(a["f_dc"]), 0, 1), A, b)
            assert np.allclose(ct.fdc_to_rgb(c["f_dc"]), expect, atol=1e-5)
    with np.load(out / "gen_gs.npz") as g, np.load(out / "select" / "gen_gs.npz") as s:
        assert np.allclose(g["f_dc"][back], s["f_dc"], rtol=0, atol=1e-6)  # = the recoloured full output's rows
        after = ct.fdc_to_rgb(s["f_dc"])
    assert np.abs(after - np.clip(sel_rgb @ A_TRUE.T + B_TRUE, 0, 1)).max() < 0.05
    for name in ("colour_fit.json", "colour_fit.jpg", "SOURCE.txt"):
        assert (out / name).stat().st_size > 0
    saved = json.load(open(out / "colour_fit.json"))
    for key in ("matrix", "offset", "n_pairs", "median_pair_distance", "errors", "selection_check", "merge"):
        assert key in saved
    assert set(saved["errors"]) >= {"fit_pairs", "val_pairs", "heldout_pairs", "all_pairs"}
    source = (out / "SOURCE.txt").read_text()
    assert 'STAGES="merge render"' in source and "gw_g7_merge.sh" in source and 'RUNS="gen_p1cm"' in source
    with pytest.raises(ValueError):  # a recoloured copy is not a run
        ct.main(["--prep", str(prep), "--model", str(model), "--run", str(out), "--out", str(tmp_path / "x")])


def test_end_to_end_view_target_uses_sh(tmp_path):
    model, prep, run, _, _ = make_scene(tmp_path, f_rest_scale=0.2)
    rec = ct.main(["--prep", str(prep), "--model", str(model), "--run", str(run), "--out",
                   str(tmp_path / "k1" / "gen_p1cm")])
    d = np.array(rec["target"]["mean_minus_f_dc"])
    assert np.all(d > 0.02)  # + C1 * 0.2 * z_dir, the cameras look down: brighter than SH0
    rec0 = ct.main(["--prep", str(prep), "--model", str(model), "--run", str(run), "--out",
                    str(tmp_path / "k1" / "gen_p1cm0"), "--target", "f_dc"])
    assert np.all(np.array(rec["ours_well_observed"]["rgb_mean"]) > np.array(rec0["ours_well_observed"]["rgb_mean"]))


def test_end_to_end_guard_keeps_files_bit_identical(tmp_path):
    model, prep, run, _, _ = make_scene(tmp_path, n_obs=6000, n_gen=300)  # < 500 generated Gaussians: < 500 pairs
    out = tmp_path / "k1" / "gen_p1cm"
    rec = ct.main(["--prep", str(prep), "--model", str(model), "--run", str(run), "--out", str(out)])
    assert rec["chosen"] == "identity" and rec["guard"] and "< 500" in rec["guard"]
    for a_f, b_f in ((run / "select" / "gen_gs.npz", out / "select" / "gen_gs.npz"),
                     (run / "gen_gs.npz", out / "gen_gs.npz")):
        with np.load(a_f) as a, np.load(b_f) as b:
            for k in a.files:
                assert np.array_equal(a[k], b[k]), k


# ------------------------------------------------------------------------------------------- palette map (gen7d)
def test_lab_matches_skimage_and_round_trip():
    skc = pytest.importorskip("skimage.color")
    rgb = np.random.default_rng(10).random((5000, 3))
    assert np.allclose(ct.rgb_to_lab(rgb), skc.rgb2lab(rgb[None])[0], atol=1e-6)
    assert np.allclose(ct.lab_to_rgb(ct.rgb_to_lab(rgb)), rgb, atol=1e-6)
    import warnings
    r9, r8 = np.random.default_rng(9), np.random.default_rng(8)
    lab = np.c_[r9.uniform(0, 100, 20000), r8.uniform(-100, 100, (20000, 2))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.clip(skc.lab2rgb(lab[None])[0], 0, 1)
    assert np.allclose(ct.lab_to_rgb(lab), ref, atol=1e-6)  # out of gamut too


def two_materials(rng, n=40000, sel_n=0):
    """orange fur (map: gain 1, offset D1) and a white belly (map: gain G2 around its mean, offset D2), 3/5 : 2/5,
    every channel varying inside a material (std ~0.05): no single affine map does both."""
    mats = rng.random(n) < 0.4
    base = np.where(mats[:, None], [0.78, 0.74, 0.70], [0.75, 0.42, 0.18])
    x = base + rng.uniform(-0.09, 0.09, (n, 3))
    y = truth(x, mats) + rng.normal(0, 0.005, x.shape)
    return x, y, mats


D1, D2, G2 = np.array([-0.08, -0.03, 0.06]), np.array([0.06, 0.08, 0.12]), np.array([0.7, 0.75, 0.8])
MU2 = np.array([0.78, 0.74, 0.70])


def truth(x, mats):
    return np.where(mats[:, None], (x - MU2) * G2 + MU2 + D2, x + D1)


def test_palette_recovers_two_material_maps_a_single_affine_cannot():
    rng = np.random.default_rng(11)
    x, y, mats = two_materials(rng)
    split = random_split(len(x), rng)
    pairs = {"x": x, "x_fit": x, "y": y}
    feat = ct.rgb_to_lab(x)
    tr, test = split == 0, split == 2
    A_g, b_g = ct.fit_affine(x[tr], y[tr], ridge=1e-6)  # the best single affine map
    e_aff = np.linalg.norm(ct.apply_map(x[test], A_g, b_g) - truth(x[test], mats[test]), axis=1).mean()
    # on a per-channel global map (the prior) the two cluster corrections are exactly the true maps
    a_g, bg_g = ct.fit_gain(x[tr], y[tr], ridge=1e-6)
    pal, info, pals = ct.choose_palette(pairs, feat, split, np.diag(a_g), bg_g, "per_channel", kappa=50.0)
    assert pal is not None and info["K"] == 2 and 2 in pals
    assert info["val_mean_l2_by_K"]["2"] < 0.5 * info["val_mean_l2_by_K"]["1"]
    # centres sorted by L*: the fur first
    assert np.abs(pal["A"][0] - np.eye(3)).max() < 0.02 and np.abs(pal["b"][0] - D1).max() < 0.01
    assert np.abs(pal["A"][1] - np.diag(G2)).max() < 0.02
    assert np.abs(pal["A"][1] @ MU2 + pal["b"][1] - (MU2 + D2)).max() < 0.005
    e_pal = np.linalg.norm(ct.apply_palette(pal, x[test], feat[test]) - truth(x[test], mats[test]), axis=1).mean()
    assert e_pal < 0.002 and e_aff > 5 * e_pal
    # on the affine global map: the same per-channel cluster maps (the prior only matters for small clusters)
    pal2, info2, _ = ct.choose_palette(pairs, feat, split, A_g, b_g, "affine", kappa=50.0)
    e_pal2 = np.linalg.norm(ct.apply_palette(pal2, x[test], feat[test]) - truth(x[test], mats[test]), axis=1).mean()
    assert info2["K"] == 2 and e_pal2 < 0.002
    # the shrinkage: a huge kappa pulls each cluster map onto the global map (form on_global: exactly; form channel:
    # exactly for a per-channel global map, its per-channel action on the cluster for an affine one)
    pal_s = ct.fit_palette(2, x[tr], y[tr], feat[tr], A_g, b_g, kappa=1e9, form="on_global")
    assert np.allclose(pal_s["A"], A_g[None], atol=1e-5) and np.allclose(pal_s["b"], b_g[None], atol=1e-5)
    assert all(c["shrink"] > 0.999 for c in pal_s["clusters"])
    pal_s = ct.fit_palette(2, x[tr], y[tr], feat[tr], np.diag(a_g), bg_g, kappa=1e9)
    assert np.allclose(pal_s["A"], np.diag(a_g)[None], atol=1e-5) and np.allclose(pal_s["b"], bg_g[None], atol=1e-5)
    # form on_global keeps the affine's cross-channel terms, which here are fitted to the mixture: worse than channel
    pal3, info3, _ = ct.choose_palette(pairs, feat, split, A_g, b_g, "affine", kappa=50.0, form="on_global")
    e_pal3 = np.linalg.norm(ct.apply_palette(pal3, x[test], feat[test]) - truth(x[test], mats[test]), axis=1).mean() \
        if pal3 is not None else e_aff
    assert e_pal3 > 2 * e_pal2


def test_fit_cluster_shrinkage_scales_with_size():
    rng = np.random.default_rng(15)
    for n, kappa in ((20000, 1000.0), (2000, 1000.0)):
        u = rng.uniform(0.3, 0.7, (n, 3))
        y = 0.6 * (u - 0.5) + 0.5 + [0.1, 0.0, -0.1] + rng.normal(0, 0.005, u.shape)
        a, m, mu, W = ct.fit_cluster(u, y, u, np.ones(n), kappa)  # prior: the global map = identity here
        share = kappa / (W + kappa)  # the global map's share
        assert np.allclose(a, (1 - share) * 0.6 + share * 1.0, atol=0.01)
        assert np.allclose(m - mu, (1 - share) * np.array([0.1, 0.0, -0.1]), atol=0.005)
    assert share > 0.3  # the small cluster stays near the global map


def test_cluster_gain_saturated_channel_and_no_sign_flip():
    rng = np.random.default_rng(16)
    n = 20000
    x = np.c_[np.full(n, 0.99) + rng.normal(0, 0.002, n), rng.uniform(0.3, 0.7, (n, 2))]  # R saturated (a yellow)
    y = np.c_[rng.normal(0.8, 0.05, n), x[:, 1:] * 0.9 + 0.05]  # R: our colour does not follow the generator's
    a, m, mu, W = ct.fit_cluster(x, y, x, np.ones(n), kappa=1000.0)  # prior: identity
    assert abs(a[0] - 1.0) < 0.05  # no spread in R: the global gain, not a noise slope
    assert np.allclose(a[1:], (W * 0.9 + 1000.0) / (W + 1000.0), atol=0.01)
    # a material whose fitted gain is negative: clipped per channel, never a channel flipped
    feat = ct.rgb_to_lab(np.r_[x, x[:, ::-1]])
    xx = np.r_[x, x[:, ::-1]]
    yy = np.r_[x * [1.0, -0.5, 1.0] + [0.0, 0.8, 0.0], x[:, ::-1]]
    pal = ct.fit_palette(2, xx, yy, feat, np.eye(3), np.zeros(3), kappa=10.0)
    for j in range(pal["K"]):
        assert np.all(np.diag(pal["A"][j]) >= 0.5 - 1e-9) and np.allclose(pal["A"][j], np.diag(np.diag(pal["A"][j])))
    assert any(c["gain_limited"] and min(c["gain_unlimited"]) < 0 for c in pal["clusters"])
    # the limited map still sends the fit's own (Huber-weighted) mean colour to its fitted mean
    for j, c in enumerate(pal["clusters"]):
        assert np.allclose(pal["A"][j] @ np.array(c["gen_mean"]) + pal["b"][j], c["target_mean"], atol=1e-9)


def test_cluster_spread_floor_does_not_depend_on_cluster_size():
    # code review gen7d, check B: a channel with std 0.02 (< floor 0.05) and a pure-noise slope (-0.6) kept the global
    # gain only in small clusters (gains +0.66 / -0.11 / -0.43 at n = 2k / 20k / 70k); now lam = (0.02 / 0.05)^2 = 0.16
    rng = np.random.default_rng(17)
    gains = []
    for n in (2000, 20000, 70000):
        x = np.c_[0.95 + rng.normal(0, 0.02, n), rng.uniform(0.3, 0.7, (n, 2))]
        y = np.c_[rng.normal(0.8, 0.05, n) - 0.6 * (x[:, 0] - 0.95), x[:, 1:]]
        a, _, _, W = ct.fit_cluster(x, y, x, np.ones(n), kappa=1000.0)  # prior identity: global gain 1
        lam = (x[:, 0].std() / 0.05) ** 2
        shrunk = (W * -0.6 + 1000.0) / (W + 1000.0)
        assert abs(a[0] - (lam * shrunk + (1 - lam))) < 0.06
        gains.append(a[0])
    assert min(gains) > 0.6 and max(gains) - min(gains) < 0.15  # near the global gain whatever the size


def test_palette_one_material_keeps_k1():
    rng = np.random.default_rng(12)
    x = rng.uniform(0.15, 0.85, (40000, 3))
    y = x @ A_TRUE.T + B_TRUE + rng.normal(0, 0.02, x.shape)
    split = random_split(len(x), rng)
    A_g, b_g = ct.fit_affine(x[split == 0], y[split == 0], ridge=1e-6)
    pal, info, pals = ct.choose_palette({"x": x, "x_fit": x, "y": y}, ct.rgb_to_lab(x), split, A_g, b_g, "affine")
    assert pal is None and info["K"] == 1 and len(pals) >= 1  # K >= 2 were tried, none beats the global map by 1 %
    assert all(v is None or v > 0.99 * info["val_mean_l2_by_K"]["1"] for v in info["val_mean_l2_by_K"].values())


def hand_palette(b_wild=0.0):
    cov = np.diag([25.0, 25.0, 25.0])
    return {"centres": np.array([[40.0, 20.0, 30.0], [80.0, 0.0, 5.0]]), "s2": 25.0,
            "cov_inv": np.stack([np.linalg.inv(cov)] * 2), "far": 3.0, "ident": 6.0,
            "A": np.stack([0.9 * np.eye(3), 1.1 * np.eye(3)]), "b": np.array([[0.05] * 3, [-0.05 + b_wild] * 3]),
            "global_A": np.eye(3) * 0.95, "global_b": np.full(3, 0.04)}


def test_palette_soft_assignment_is_continuous():
    pal = hand_palette()
    c0, c1 = pal["centres"]
    s = np.linspace(-1.0, 2.0, 3001)
    lab = c0 + s[:, None] * (c1 - c0)  # from far beyond centre 0, through both centres, to far beyond centre 1
    rgb = np.full((len(s), 3), 0.5)
    out = ct.apply_palette(pal, rgb, lab)
    assert np.abs(np.diff(out, axis=0)).max() < 0.01  # no jump anywhere: soft clusters, ramped far hand-over
    w, c, t, m = ct.palette_weights(pal, lab)
    assert np.allclose(w.sum(1), c)  # the map weights sum to the cluster share
    mid = np.argmin(np.abs(s - 0.5))
    assert c[mid] == 0 and np.allclose(w[mid], 0)  # half-way lies outside both clusters' range (Mahalanobis 5.1)
    at0, at1 = np.argmin(np.abs(s)), np.argmin(np.abs(s - 1))
    assert np.allclose(out[at0], 0.9 * 0.5 + 0.05, atol=1e-3) and np.allclose(out[at1], 1.1 * 0.5 - 0.05, atol=1e-3)
    assert np.allclose(out[0], 0.5) and np.allclose(out[-1], 0.5)  # Mahalanobis > 6 at both ends: identity
    assert c[at0] == 1 and c[0] == 0 and t[0] == 0
    # two broad clusters (Lab std 20): half-way is inside both, the two maps are blended equally
    wide = dict(pal, cov_inv=np.stack([np.eye(3) / 400.0] * 2))
    w, c, _, _ = ct.palette_weights(wide, lab)
    assert c[mid] == 1 and np.allclose(w[mid], 0.5, atol=0.01)
    assert np.abs(np.diff(ct.apply_palette(wide, rgb, lab), axis=0)).max() < 0.01


def test_palette_cluster_map_never_beyond_its_own_range():
    # code review gen7d, check A: a broad cluster A and a tight cluster B; a colour inside A's range (Mahalanobis 1.6)
    # but Euclidean-nearer B's centre and far outside B's range (Mahalanobis 7.2) must get A's map, never B's
    covA, covB = np.diag([15.0 ** 2] * 3), np.diag([2.0 ** 2] * 3)
    pal = {"centres": np.array([[50.0, 0, 0], [50.0, 40.0, 0]]), "s2": 8.0 ** 2,
           "cov_inv": np.linalg.inv(np.stack([covA + 4 * np.eye(3), covB + 4 * np.eye(3)])), "far": 3.0, "ident": 6.0,
           "A": np.stack([np.eye(3), np.eye(3)]), "b": np.array([[0.0] * 3, [0.3, -0.3, 0.3]]),
           "global_A": np.eye(3), "global_b": np.full(3, 0.1)}
    lab = np.array([[50.0, 24.0, 0.0], [50.0, 40.0, 1.0]])
    w, c, t, m = ct.palette_weights(pal, lab)
    sm = np.exp(-((lab[:, None] - pal["centres"][None]) ** 2).sum(-1) / (2 * pal["s2"]))
    assert sm[0, 1] > 5 * sm[0, 0]  # the Euclidean softmax alone prefers B
    assert np.allclose(w[0], [1.0, 0.0]) and c[0] == 1  # all of the weight on A, whose range holds the colour
    assert np.allclose(ct.apply_palette(pal, np.full((2, 3), 0.5), lab)[0], 0.5)  # A's map (identity), not B's
    assert w[1, 1] > 0.99  # at B's own centre: B's map
    assert np.allclose(ct.apply_palette(pal, np.full((2, 3), 0.5), lab)[1], [0.8, 0.2, 0.8], atol=0.01)


def test_palette_far_colours_get_global_then_identity_never_a_cluster_map():
    pal = hand_palette(b_wild=0.5)  # cluster 1's map lifts everything by 0.45: must never reach a far colour
    c1 = pal["centres"][1]
    d = np.array([0.0, -1.0, 0.0])  # away from both centres (cluster 0 lies at a* = +20)
    lab = c1 + np.outer([0.0, 2.0, 3.5, 4.0, 5.0, 6.0, 9.0], 5.0 * d)  # Mahalanobis 0, 2, 3.5, 4, 5, 6, 9 to cluster 1
    rgb = np.full((len(lab), 3), 0.3)
    w, c, t, m = ct.palette_weights(pal, lab)
    assert np.allclose(m, [0, 2, 3.5, 4, 5, 6, 9], atol=1e-6)
    out = ct.apply_palette(pal, rgb, lab)
    g = 0.95 * 0.3 + 0.04
    assert np.allclose(out[1], np.clip(1.1 * 0.3 + 0.45, 0, 1), atol=1e-6)  # inside: the cluster map
    assert np.allclose(out[2], 0.5 * (1.1 * 0.3 + 0.45) + 0.5 * ((2.5 / 3) * g + (0.5 / 3) * 0.3), atol=1e-6)
    assert np.allclose(out[3], (2 / 3) * g + (1 / 3) * 0.3, atol=1e-9)  # far + 1: global, 1/3 of the way to identity
    assert np.allclose(out[4], (1 / 3) * g + (2 / 3) * 0.3, atol=1e-9)
    assert np.allclose(out[5:], 0.3, atol=1e-12)  # from `ident` on: identity
    # a fitted palette: a saturated blue, far from the fur and the belly, is left alone
    rng = np.random.default_rng(13)
    x, y, _ = two_materials(rng)
    split = random_split(len(x), rng)
    A_g, b_g = ct.fit_affine(x[split == 0], y[split == 0], ridge=1e-6)
    pal2, _, _ = ct.choose_palette({"x": x, "x_fit": x, "y": y}, ct.rgb_to_lab(x), split, A_g, b_g, "affine")
    blue = np.array([[0.1, 0.2, 0.9]])
    assert ct.palette_weights(pal2, ct.rgb_to_lab(blue))[3][0] > pal2["ident"]
    assert np.allclose(ct.apply_palette(pal2, blue, ct.rgb_to_lab(blue)), blue)


def test_palette_selection_check_per_cluster():
    rng = np.random.default_rng(14)
    x, y, mats = two_materials(rng)
    split = random_split(len(x), rng)
    feat = ct.rgb_to_lab(x)
    tr = split == 0
    A_g, b_g = np.eye(3), D2 * 0.5  # a hand-made global map (any prior works: the checks see only the maps)
    # selection: fur from the paired distribution (its own map passes), belly from the paired distribution
    sel_fur = x[~mats][:3000]
    sel_belly = x[mats][:2000]
    cr = np.ones(3)
    pal = ct.fit_palette(2, x[tr], y[tr], feat[tr], A_g, b_g, kappa=50.0)
    sel1 = np.r_[sel_fur, sel_belly]
    recs = ct.palette_selection_checks(pal, x, y, feat, sel1, ct.rgb_to_lab(sel1), cr)
    assert [r["checked"] for r in recs] == [True, True]
    assert pal["clusters"][0]["map"] == "own"
    # the belly's own map flattens its selection (gains 0.7-0.8 < 0.8 x min(1, r_c = 1), the global contrast
    # reference): the next map, the global gains (1) around the belly's own mean (+D2, our belly colour), passes
    assert "contrast" in recs[1]["own"]["failed"] and recs[1]["own_mean"]["ok"] and "global" not in recs[1]
    assert pal["clusters"][1]["map"] == "own_mean" and np.allclose(pal["A"][1], A_g)
    assert np.allclose(pal["b"][1], pal["own_mean_b"][1]) and np.allclose(pal["b"][1], D2, atol=0.01)
    # with the pairs' positions, the belly's contrast reference is its own (ours is flatter there by G2): its own map
    # keeps the contrast ours has and passes
    xyz = rng.uniform(0, 10, (len(x), 3))
    pal = ct.fit_palette(2, x[tr], y[tr], feat[tr], A_g, b_g, kappa=50.0)
    recs = ct.palette_selection_checks(pal, x, y, feat, sel1, ct.rgb_to_lab(sel1), cr, pairs_xyz=xyz, block=1.0)
    assert np.allclose(recs[1]["contrast_ref"], G2, atol=0.03) and "block means" in recs[1]["contrast_ref_from"]
    assert pal["clusters"][1]["map"] == "own" and recs[1]["own"]["ok"]
    # a belly selection already at our belly colour: the own map flattens it, the own mean and the global map push it
    # away: identity
    sel_belly2 = sel_belly + D2
    pal = ct.fit_palette(2, x[tr], y[tr], feat[tr], A_g, b_g, kappa=50.0)
    sel2 = np.r_[sel_fur, sel_belly2]
    recs = ct.palette_selection_checks(pal, x, y, feat, sel2, ct.rgb_to_lab(sel2), cr)
    assert recs[1]["checked"] and not recs[1]["own"]["ok"] and "away" in recs[1]["own_mean"]["failed"]
    assert "away" in recs[1]["global"]["failed"]
    assert pal["clusters"][1]["map"] == "identity" and np.allclose(pal["A"][1], np.eye(3)) and not pal["b"][1].any()
    assert pal["clusters"][0]["map"] == "own" and np.allclose(pal["A"][0], pal["own_A"][0])
    # the global map is identity: no 'global' trial (it would be identity under another name)
    pal = ct.fit_palette(2, x[tr], y[tr], feat[tr], np.eye(3), np.zeros(3), kappa=50.0)
    recs = ct.palette_selection_checks(pal, x, y, feat, sel2, ct.rgb_to_lab(sel2), cr)
    assert "global" not in recs[1] and pal["clusters"][1]["map"] == "identity"
    # fewer than sel_min selected in a cluster: not checked, its own map stays, or own_mean if a gain hit the limit
    pal = ct.fit_palette(2, x[tr], y[tr], feat[tr], A_g, b_g, kappa=50.0)
    sel3 = np.r_[sel_fur, sel_belly2[:100]]
    recs = ct.palette_selection_checks(pal, x, y, feat, sel3, ct.rgb_to_lab(sel3), cr, sel_min=500)
    assert not recs[1]["checked"] and pal["clusters"][1]["map"] == "own"
    pal = ct.fit_palette(2, x[tr], y[tr], feat[tr], A_g, b_g, kappa=50.0)
    pal["clusters"][1]["gain_limited"] = True
    recs = ct.palette_selection_checks(pal, x, y, feat, sel3, ct.rgb_to_lab(sel3), cr, sel_min=500)
    assert not recs[1]["checked"] and pal["clusters"][1]["map"] == "own_mean" and "limit" in recs[1]["why"]
    assert np.allclose(pal["b"][1], pal["own_mean_b"][1])
    # through choose_palette: the per-cluster checks are recorded per K, and the chosen K passes the whole-map check
    pal, info, _ = ct.choose_palette({"x": x, "x_fit": x, "y": y}, feat, split, A_g, b_g, "hand", sel2,
                                     ct.rgb_to_lab(sel2), cr, kappa=50.0)
    assert "cluster_checks" in info["tried"]["2"] and info["tried"][str(info["K"])]["ok"]


def smooth_field(xyz, rng, std=0.06):
    """three smooth random fields (one per channel; wavelength ~8, a block of 1 barely averages them), std ~`std`."""
    k = rng.normal(0, 0.8, (3, 3))
    ph = rng.uniform(0, 2 * np.pi, 3)
    return std * np.sqrt(2) * np.sin(xyz @ k + ph)


def test_flattened_material_takes_its_own_mean_with_the_global_contrast():
    # code review gen7d, check C: ours has the generator's contrast (ratio 1) but its texture correlates only rho with
    # the generator's, so the within-material regression slope is rho (flattening). Its own map fails the contrast
    # test against the material's own reference (~1 on its block means); 'own_mean' (the global gains around the
    # material's own mean) passes: our mean colour of the material, the generator's contrast
    rng = np.random.default_rng(18)
    n = 40000
    xyz = rng.uniform(0, 8, (n, 3))
    mats = xyz[:, 0] < 4
    base = np.where(mats[:, None], [0.78, 0.74, 0.70], [0.75, 0.42, 0.18])
    tex, other = smooth_field(xyz, rng), smooth_field(xyz, rng)
    for m in (mats, ~mats):  # per material and channel: `other` uncorrelated with `tex` and as contrasted
        t, o = tex[m] - tex[m].mean(0), other[m] - other[m].mean(0)
        o = o - t * (o * t).sum(0) / (t * t).sum(0)
        tex[m], other[m] = t, o * t.std(0) / o.std(0)
    rho = 0.5
    x = base + tex
    shift = np.where(mats[:, None], D2, D1)
    y = base + shift + rho * tex + np.sqrt(1 - rho ** 2) * other
    feat = ct.rgb_to_lab(x)
    pal = ct.fit_palette(2, x, y, feat, np.eye(3), np.zeros(3), kappa=10.0)
    for j in range(2):
        assert np.all(np.array(pal["clusters"][j]["gain"]) < 0.6)  # the slope: flattened by the correlation
    sel = np.r_[x[~mats][:3000], x[mats][:3000]]  # the unseen side: the same two materials
    recs = ct.palette_selection_checks(pal, x, y, feat, sel, ct.rgb_to_lab(sel), np.full(3, 0.5), pairs_xyz=xyz,
                                       block=1.0)
    for j, m in enumerate((~mats, mats)):  # clusters sorted by L*: the fur first
        assert "block means" in recs[j]["contrast_ref_from"] and np.all(np.array(recs[j]["contrast_ref"]) > 0.85)
        assert "contrast" in recs[j]["own"]["failed"] and recs[j]["own_mean"]["ok"]  # global r_c 0.5 would pass it
        assert pal["clusters"][j]["map"] == "own_mean"
        out = ct.apply_map(x[m], pal["A"][j], pal["b"][j])
        assert np.allclose(out.std(0), x[m].std(0), rtol=0.02)  # the global gain (1): the generator's contrast
        assert np.allclose(out.mean(0), y[m].mean(0), atol=0.01)  # our mean colour of the material


def test_hue_tests_of_the_selection_check():
    rng = np.random.default_rng(19)
    # the cat UniForge3D p1 regression (output review gen7d): a moment map with R gain 1.41 and offset -0.42 leaves the
    # light, paired fur nearly alone but clips the red of the darker, never-paired fur: it turns teal
    A, b = np.diag([1.41, 1.09, 0.96]), np.array([-0.42, -0.01, 0.09])
    x_p = np.clip([0.85, 0.6, 0.4] + rng.uniform(-0.05, 0.05, (5000, 3)), 0, 1)
    y_p = ct.apply_map(x_p, A, b)  # as if ours were exactly the map's output on the pairs
    sel = np.clip([0.35, 0.2, 0.1] + rng.uniform(-0.03, 0.03, (3000, 3)), 0, 1)
    ck = ct.selection_check(A, b, x_p, sel, y_p.mean(0), np.ones(3), gap_abs=1.0, away=1.0, y_pairs=y_p)
    assert ck["hue_test"]["selection"]["rotated"] > 0.5 and ck["hue_test"]["pairs"]["rotated"] < 0.05
    assert not ck["hue_ok"] and not ck["dark_hue_ok"] and ck["hue_pairs_ok"] and "hue" in ck["failed"]
    ck0 = ct.selection_check(A, b, x_p, sel, y_p.mean(0), np.ones(3), gap_abs=1.0, away=1.0, y_pairs=y_p,
                             hue={"share": None})
    assert ck0["ok"] and "hue_test" not in ck0  # without the hue tests the map would pass
    # a map that turns the pairs' hue away from ours (orange -> green); the selection is grey (no hue to turn)
    swap = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]])
    x_o = np.clip([0.8, 0.4, 0.2] + rng.uniform(-0.05, 0.05, (5000, 3)), 0, 1)
    grey = np.clip(0.5 + rng.uniform(-0.02, 0.02, (3000, 3)), 0, 1)
    ck = ct.selection_check(swap, np.zeros(3), x_o, grey, x_o.mean(0), np.ones(3), y_pairs=x_o)
    assert ck["hue_ok"] and ck["dark_hue_ok"] and not ck["hue_pairs_ok"] and "hue_pairs" in ck["failed"]
    # the same turn where ours IS green (the generator painted it wrong): justified on the pairs, allowed on the
    # selection (orange too), and the pairs come closer to our hue
    y_g = ct.apply_map(x_o, swap, np.zeros(3))
    sel_o = np.clip([0.8, 0.4, 0.2] + rng.uniform(-0.05, 0.05, (3000, 3)), 0, 1)
    ck = ct.selection_check(swap, np.zeros(3), x_o, sel_o, y_g.mean(0), np.ones(3), y_pairs=y_g)
    assert ck["hue_test"]["pairs"]["justified"] > 0.9 and ck["hue_test"]["selection"]["rotated"] > 0.9
    assert ck["ok"], ck["failed"]


def test_block_contrast_weighted_to_a_material_mix():
    # the whole-palette check's contrast reference: block means of the pairs reweighted to the selection's mix
    rng = np.random.default_rng(21)
    xyz = rng.uniform(0, 10, (60000, 3))
    a = xyz[:, 0] < 5
    x = 0.5 + smooth_field(xyz, rng, 0.08)
    y = np.where(a[:, None], 0.5 + 0.5 * (x - 0.5), x)  # ours: half as contrasted on side a, as contrasted on the other
    r0, n0 = ct.block_contrast(xyz, y, x, 1.0)
    r1, n1 = ct.block_contrast(xyz, y, x, 1.0, weights=np.ones(len(x)))
    assert np.allclose(r0, r1) and n0 == n1 >= 10  # uniform weights: the unweighted reference
    ra, _ = ct.block_contrast(xyz, y, x, 1.0, weights=np.where(a, 1.0, 1e-6))
    rb, _ = ct.block_contrast(xyz, y, x, 1.0, weights=np.where(a, 1e-6, 1.0))
    assert np.allclose(ra, 0.5, atol=0.03) and np.allclose(rb, 1.0, atol=0.03)
    assert ct.block_contrast(xyz[:30], y[:30], x[:30], 1.0)[0] is None  # fewer than 10 blocks of >= 5 pairs


def test_checks_never_see_the_test_pairs():
    # code review gen7d, check G: the test pairs' targets must not move any gate (choose_map's and the palette's)
    rng = np.random.default_rng(20)
    x, y, mats = two_materials(rng)
    split = random_split(len(x), rng)
    feat = ct.rgb_to_lab(x)
    sel = np.r_[x[~mats][:3000], x[mats][:3000]]
    out = []
    for shift in (0.0, 0.25):
        yy = y.copy()
        yy[split == 2] = np.clip(yy[split == 2] + shift, 0, 1)  # wreck the test targets only
        pairs = {"x": x, "x_fit": x, "y": yy}
        A, b, info = ct.choose_map(pairs, split, sel, ridge=1e-6)
        pal, pinfo, _ = ct.choose_palette(pairs, feat, split, A, b, info["chosen"], sel, ct.rgb_to_lab(sel),
                                          kappa=50.0)
        out.append((info["chosen"], json.dumps(info["selection_checks"], sort_keys=True), pinfo["K"],
                    json.dumps(pinfo["tried"], sort_keys=True, default=float)))
    assert out[0] == out[1]


G2E = np.array([1.15, 1.1, 0.9])  # the end-to-end belly map: no flattening (the per-cluster check would refuse it)


def truth_e2e(x, mats):
    return np.where(mats[:, None], (x - MU2) * G2E + MU2 + D2, x + D1)


def make_scene_two_materials(tmp_path):
    """make_scene with two materials split by x = 0 (both on the observed front and on the selected back): ours =
    truth_e2e(generated) per material."""
    model, prep, run, _, back = make_scene(tmp_path, n_obs=30000, n_gen=30000)
    rng = np.random.default_rng(1)

    def field(p):
        mats = p[:, 0] < 0
        base = np.where(mats[:, None], [0.78, 0.74, 0.70], [0.75, 0.42, 0.18])
        wave = np.stack([np.sin(4 * p[:, 1]), np.cos(4 * p[:, 2]), np.sin(3 * p[:, 1] + 2 * p[:, 2])], 1)
        return base + 0.08 * wave, mats

    it = model / "point_cloud" / "iteration_7"
    v = ct.read_ply_vertices(str(it / "point_cloud.ply"))
    p = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    g_ours, m_ours = field(p)
    f = ct.rgb_to_fdc(truth_e2e(g_ours, m_ours))
    v.update({"f_dc_0": f[:, 0], "f_dc_1": f[:, 1], "f_dc_2": f[:, 2]})
    write_ply(it / "point_cloud.ply", v)
    with np.load(run / "gen_gs.npz") as g:
        gen = {key: g[key] for key in g.files}
    q = gen["xyz"].astype(np.float64)
    g_rgb, g_mat = field(q / np.linalg.norm(q, axis=1, keepdims=True))
    gen["f_dc"] = ct.rgb_to_fdc(g_rgb).astype(np.float32)
    np.savez(run / "gen_gs.npz", **gen)
    sel = {key: val[back] for key, val in gen.items()}
    sel["source"] = np.ones(back.sum(), np.int8)
    np.savez_compressed(run / "select" / "gen_gs.npz", **sel)
    return model, prep, run, truth_e2e(g_rgb[back], g_mat[back]), rng


def test_end_to_end_palette_and_gen7c_maps(tmp_path):
    model, prep, run, sel_truth, _ = make_scene_two_materials(tmp_path)
    common = ["--prep", str(prep), "--model", str(model), "--run", str(run), "--palette_kappa", "50"]
    rec = ct.main(common)  # the gen7d defaults: affine / per_channel / moment / palette, out = <run>pm
    out = tmp_path / "k1" / "gen_p1pm"
    assert rec["chosen"] == "palette" and rec["palette"]["applied"] and rec["palette"]["K"] >= 2
    assert rec["matrix"] is None and rec["global_map"]["name"] in ("affine", "per_channel", "moment")
    with np.load(out / "select" / "gen_gs.npz") as s:
        after = ct.fdc_to_rgb(s["f_dc"])
    err_pm = np.linalg.norm(after - sel_truth, axis=1)
    assert np.median(err_pm) < 0.03
    cl = rec["palette"]["clusters"]
    assert len(cl) == rec["palette"]["K"] and all(k in cl[0] for k in ("centre_lab", "A", "b", "n_fit_hard", "map"))
    assert rec["tone"]["ours_matched"]["lab"] and rec["tone"]["matched_with"]["applied"]
    source = (out / "SOURCE.txt").read_text()
    assert 'RUNS="gen_p1pm"' in source and 'STAGES="merge render"' in source and "FORCE" in source
    assert (out / "colour_fit.jpg").stat().st_size > 0 and not os.path.islink(out / "gen_gs.npz")
    # gen7c: --maps affine per_channel moment offset --suffix cm, one global map, no palette in the record
    rec_c = ct.main(common + ["--maps", "affine", "per_channel", "moment", "offset", "--suffix", "cm"])
    out_c = tmp_path / "k1" / "gen_p1cm"
    assert rec_c["chosen"] in ("affine", "per_channel", "moment", "offset", "identity") and "palette" not in rec_c
    with np.load(run / "select" / "gen_gs.npz") as a, np.load(out_c / "select" / "gen_gs.npz") as c:
        expect = ct.apply_map(np.clip(ct.fdc_to_rgb(a["f_dc"]), 0, 1), np.array(rec_c["matrix"]),
                              np.array(rec_c["offset"]))
        assert np.allclose(ct.fdc_to_rgb(c["f_dc"]), expect, atol=1e-5)
        err_cm = np.linalg.norm(ct.fdc_to_rgb(c["f_dc"]) - sel_truth, axis=1)
    assert np.median(err_cm) > 1.5 * np.median(err_pm)
    assert 'RUNS="gen_p1cm"' in (out_c / "SOURCE.txt").read_text()
