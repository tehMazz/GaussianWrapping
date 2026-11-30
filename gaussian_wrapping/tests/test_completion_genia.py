"""CPU tests of the GenIA adapter (gaussian_wrapping/completion/genia_complete.py): prepare on a synthetic prep dir,
the normalisation round trip through export, the crop windows and the P3 voxel classes. numpy + PIL + scipy.

    OMP_NUM_THREADS=1 python -m pytest -q gaussian_wrapping/tests/test_completion_genia.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "completion"))
import genia_complete as G  # noqa: E402
from frame import ObjectFrame, voxel_centres  # noqa: E402

W, H, N, RES = 160, 120, 3, 16
CENTRE = np.array([1.0, -2.0, 30.0])
RADIUS = 2.0


def look_at(eye, target):
    """OpenCV c2w (x right, y down, z forward) at eye looking at target."""
    f = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(f, [0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(f, x), f], 1)
    m[:3, 3] = eye
    return m


def cameras():
    eyes = [CENTRE + np.array([8.0 * np.sin(a), -1.0, -8.0 * np.cos(a)]) for a in (-0.5, 0.0, 0.6)]
    aim = [CENTRE + np.array([0.6, 0.2, 0.0]), CENTRE, CENTRE + np.array([-0.8, -0.3, 0.0])]  # off-centre objects
    K = np.array([[150.0, 0, W / 2], [0, 150.0, H / 2], [0, 0, 1]])
    return np.stack([look_at(e, t) for e, t in zip(eyes, aim)]), K


def make_prep(root):
    """A prep dir as completion_prepare.py + completion_extra_views.py write it: the object is a sphere."""
    rng = np.random.default_rng(0)
    vd = os.path.join(root, "views")
    os.makedirs(vd)
    c2w, K = cameras()
    cams = []
    for j in range(N):
        name = f"{j:02d}"
        centre_px, z = G.project(CENTRE[None], c2w[j], K)
        r_px = K[0, 0] * RADIUS / z[0]
        yy, xx = np.mgrid[:H, :W]
        sil = (xx + 0.5 - centre_px[0, 0]) ** 2 + (yy + 0.5 - centre_px[0, 1]) ** 2 < r_px ** 2
        vis = sil & (xx < centre_px[0, 0] + 0.5 * r_px)                 # an occluder hides the right part
        photo = rng.integers(0, 200, (H, W, 3), dtype=np.uint8)
        render = rng.integers(0, 200, (H, W, 3), dtype=np.uint8)
        rgba = np.concatenate([np.where(vis[..., None], photo, render), (sil * 255).astype(np.uint8)[..., None]], -1)
        Image.fromarray(photo).save(os.path.join(vd, f"photo_{name}.png"))
        Image.fromarray((vis * 255).astype(np.uint8)).save(os.path.join(vd, f"vis_{name}.png"))
        Image.fromarray(rgba).save(os.path.join(vd, f"rgba_{name}.png"))
        Image.fromarray(np.concatenate([render, (sil * 255).astype(np.uint8)[..., None]], -1)).save(
            os.path.join(vd, f"render_{name}.png"))
        np.save(os.path.join(vd, f"rdepth_{name}.npy"), np.where(sil, z[0] - 1.0, 0.0).astype(np.float32))
        np.save(os.path.join(vd, f"depth_{name}.npy"), np.where(sil, z[0] - 1.0, 0.0).astype(np.float32))
        cams.append({"name": name, "image_name": f"img{j}", "c2w": c2w[j].tolist(), "K": K.tolist(), "W": W, "H": H})
    with open(os.path.join(vd, "cams.json"), "w") as f:
        json.dump(cams, f)
    frame = ObjectFrame(CENTRE, np.eye(3), 2.0 * RADIUS / 0.98)
    obj = dict(frame.to_dict(), sphere_centre=CENTRE.tolist(), sphere_radius=RADIUS, grid=RES)
    with open(os.path.join(root, "object.json"), "w") as f:
        json.dump(obj, f)
    p = voxel_centres(RES).reshape(RES, RES, RES, 3)
    known = (np.abs(np.linalg.norm(p, axis=-1) - 0.3) < 0.04) & (p[..., 2] < 0)   # the front half of a shell
    z = np.zeros_like(known)
    np.savez(os.path.join(root, "grids.npz"), known=known, free=z, other=z, outside=z)
    np.savez(os.path.join(root, "observed.npz"), observed=frame.to_world(p[known]).astype(np.float32))
    return c2w, K, frame, known


def prepare(prep, out, **kw):
    args = dict(prep=prep, out=out, kind="", max_views=8, res=96, fov_margin=1.25, min_fov=0.0, no_reaim=False, p3_depth=False,
                p3_release=0.5, p3_steps=200, p3_lr=0.05)
    args.update(kw)
    G.prepare(argparse.Namespace(**args))
    with open(os.path.join(out, "genia.json")) as f:
        info = json.load(f)
    with open(os.path.join(out, "inputs", "poses.json")) as f:
        poses = json.load(f)["cameras"]
    return info, poses


def unit_image(out, sub, j, mode):
    return np.asarray(Image.open(os.path.join(out, "inputs", sub, f"{j:05d}.png")).convert(mode))


def prep_image(prep, prefix, j, mode):
    return np.asarray(Image.open(os.path.join(prep, "views", f"{prefix}_{j:02d}.png")).convert(mode))


def test_prepare_p1_files_masks_cameras(tmp_path):
    """--no_reaim: the original frames go through untouched, so every file can be compared pixel by pixel."""
    prep, out = str(tmp_path / "prep"), str(tmp_path / "genia_p1")
    c2w, K, _, _ = make_prep(prep)
    info, poses = prepare(prep, out, no_reaim=True)
    assert info["kind"] == "p1" and not info["depth"] and not info["inversion"] and not info["reaim"]
    for sub, ext in (("rgbs", "png"), ("segmentations", "png"), ("depths", "npy")):
        assert sorted(os.listdir(os.path.join(out, "inputs", sub))) == [f"{j:05d}.{ext}" for j in range(N)]
    assert not os.path.exists(os.path.join(out, "inputs", "p3"))
    assert info["size"] == [W, H]
    norm = info["normalisation"]
    assert [c["frame"] for c in poses] == list(range(N)) and [c["view"] for c in poses] == list(range(N))
    for j, cam in enumerate(poses):
        seg = Image.open(os.path.join(out, "inputs", "segmentations", f"{j:05d}.png"))
        assert seg.mode == "L" and seg.size == (W, H)
        seg = np.asarray(seg)
        assert seg.dtype == np.uint8 and set(np.unique(seg)) == {0, 1}                      # 0 / 1, not 0 / 255
        assert np.array_equal(seg == 1, prep_image(prep, "vis", j, "L") > 127)             # the VISIBLE mask
        rgb = Image.open(os.path.join(out, "inputs", "rgbs", f"{j:05d}.png"))
        assert rgb.mode == "RGB" and rgb.size == (W, H)
        assert np.array_equal(np.asarray(rgb), prep_image(prep, "photo", j, "RGB"))        # the photo, unmasked
        Kj, cj = np.array(cam["K"]), np.array(cam["c2w"])
        assert Kj.shape == (3, 3) and cj.shape == (4, 4) and np.allclose(Kj, K)             # pixel K
        assert np.array_equal(cj[:3, :3], c2w[j, :3, :3]) and np.allclose(cj[3], [0, 0, 0, 1])    # no rotation
        assert np.allclose(cj[:3, 3], norm["scale"] * (c2w[j, :3, 3] - np.array(norm["centre"])))
    pos = np.array([c["c2w"] for c in poses])[:, :3, 3]
    assert np.allclose(pos.mean(0), 0, atol=1e-9)                                           # mean camera at the origin
    d = np.linalg.norm(pos - np.array(info["object_centre_genia"]), axis=1)
    assert np.isclose(np.median(d), 1.0) and np.allclose(d, [v["cam_dist_genia"] for v in info["views"]])


def test_prepare_reaimed_views(tmp_path):
    """Default: square views aimed at the object, centred principal point, one fov, same eyes; masks stay 0 / 1."""
    prep, out = str(tmp_path / "prep"), str(tmp_path / "genia_p1")
    c2w, K, _, _ = make_prep(prep)
    info, poses = prepare(prep, out, res=96)
    norm, res = info["normalisation"], 96
    assert info["reaim"] and info["size"] == [res, res]
    f = res / (2 * info["tan_half"])
    centre_n = G.to_genia(CENTRE, norm)
    X = CENTRE + np.random.default_rng(1).normal(scale=0.7, size=(200, 3))
    for j, (cam, v) in enumerate(zip(poses, info["views"])):
        Kj, cj = np.array(cam["K"]), np.array(cam["c2w"])
        assert np.allclose(Kj, [[f, 0, res / 2], [0, f, res / 2], [0, 0, 1]])              # centred, shared focal
        R = cj[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(cj[:3, 3], G.to_genia(c2w[j, :3, 3], norm))                      # the same eye
        to_obj = centre_n - cj[:3, 3]
        assert R[:, 2] @ to_obj / np.linalg.norm(to_obj) > 0.999                            # looks at the object
        assert R[:, 0] @ c2w[j, :3, 0] > 0.9                                                # roll kept
        uv, z = G.project(centre_n[None], cj, Kj)
        assert np.abs(uv - res / 2).max() < 3 and z[0] > 0                                  # the centre lands in the middle
        assert np.allclose(np.array(v["c2w_world"])[:3, :3], R) and np.allclose(np.array(v["c2w_world"])[:3, 3], c2w[j, :3, 3])
        # a rotation about the eye: both cameras see every point along the same ray
        dir_old = (X - c2w[j, :3, 3]) @ c2w[j, :3, :3]
        dir_new = (G.to_genia(X, norm) - cj[:3, 3]) @ R
        assert np.allclose(c2w[j, :3, :3] @ (dir_old / np.linalg.norm(dir_old, axis=1, keepdims=True)).T,
                           R @ (dir_new / np.linalg.norm(dir_new, axis=1, keepdims=True)).T)
        seg = Image.open(os.path.join(out, "inputs", "segmentations", f"{j:05d}.png"))
        assert seg.mode == "L" and seg.size == (res, res) and set(np.unique(np.asarray(seg))) == {0, 1}
        rgb = Image.open(os.path.join(out, "inputs", "rgbs", f"{j:05d}.png"))
        assert rgb.mode == "RGB" and rgb.size == (res, res)
        seg = np.asarray(seg) == 1
        # the visible part of the sphere, seen by the new camera: the mask's centroid is where the old one's projects
        vis = prep_image(prep, "vis", j, "L") > 127
        ys, xs = np.nonzero(vis)
        ray = np.stack([(xs.mean() + 0.5 - K[0, 2]) / K[0, 0], (ys.mean() + 0.5 - K[1, 2]) / K[1, 1], 1.0])
        uv, _ = G.project((c2w[j, :3, 3] + c2w[j, :3, :3] @ ray * 5.0)[None], v["c2w_world"], Kj)
        ys2, xs2 = np.nonzero(seg)
        assert abs(xs2.mean() + 0.5 - uv[0, 0]) < 1.5 and abs(ys2.mean() + 0.5 - uv[0, 1]) < 1.5
        scale_px = f / K[0, 0]                                                             # the area scales with focal^2
        assert 0.8 < seg.sum() / (vis.sum() * scale_px ** 2) < 1.25
        sil = prep_image(prep, "rgba", j, "RGBA")[..., 3] > 127                             # the whole silhouette is in
        uv_s, _ = G.project(c2w[j, :3, 3] + G.pixel_dirs(K, W, H)[sil] @ c2w[j, :3, :3].T, v["c2w_world"], Kj)
        assert uv_s.min() > 0.05 * res and uv_s.max() < 0.95 * res
        assert max(uv_s[:, 0].max() - uv_s[:, 0].min(), uv_s[:, 1].max() - uv_s[:, 1].min()) > 0.7 * res  # and fills it
        assert np.allclose((uv_s.min(0) + uv_s.max(0)) / 2, res / 2, atol=0.05)             # centred on its bbox
        # depth: the sphere's front surface is 1 unit in front of the centre plane in the prep files; the re-aimed
        # depth is that surface's z along the NEW axis, in normalised units
        d = np.load(os.path.join(out, "inputs", "depths", f"{j:05d}.npy"))
        assert d.shape == (res, res) and d.dtype == np.float32
        mid = d[res // 2, res // 2]                                                         # on the new optical axis:
        axis = np.array(v["c2w_world"])[:3, 2]                                              # z_new = range along it
        cu, _ = G.project((c2w[j, :3, 3] + axis)[None], c2w[j], K)
        z_old = np.load(os.path.join(prep, "views", f"rdepth_{j:02d}.npy"))[int(cu[0, 1]), int(cu[0, 0])]
        ray = np.array([(cu[0, 0] - K[0, 2]) / K[0, 0], (cu[0, 1] - K[1, 2]) / K[1, 1], 1.0])
        assert z_old > 0 and np.isclose(mid, z_old * np.linalg.norm(ray) * norm["scale"], rtol=2e-2)


def test_warp_matches_projection():
    """warp_coords: a point seen at pixel p' of the re-aimed camera is read from where the old camera sees it."""
    c2w, K = cameras()
    new = G.reaim_c2w(c2w[0], CENTRE)
    Kn = G.virtual_K(0.3, 64)
    rows, cols, z_ratio = G.warp_coords(c2w[0], K, new, Kn, 64)
    for (i, j) in ((10, 20), (32, 32), (50, 7)):
        ray = np.array([(j + 0.5 - Kn[0, 2]) / Kn[0, 0], (i + 0.5 - Kn[1, 2]) / Kn[1, 1], 1.0])
        X = new[:3, 3] + new[:3, :3] @ ray * 7.0                           # z = 7 in the new camera
        uv, z = G.project(X[None], c2w[0], K)
        assert np.allclose([cols[i, j] + 0.5, rows[i, j] + 0.5], uv[0]) and np.isclose(z[0] / 7.0, z_ratio[i, j])
    img = np.arange(H * W, dtype=np.float64).reshape(H, W)
    out, inside = G.sample(img, np.array([[0.0, 2.5, -3.0]]), np.array([[0.0, 4.0, 1.0]]), 1, -1.0)
    assert out[0, 0] == img[0, 0] and np.isclose(out[0, 1], (img[2, 4] + img[3, 4]) / 2) and out[0, 2] == -1.0
    assert inside.tolist() == [[True, True, False]]
    full, tan_half = G.aim_views([np.ones((H, W), bool)], c2w[:1], K[None], CENTRE, 1.0)    # a full-frame mask:
    assert full[0][:3, 2] @ c2w[0][:3, 2] > 0.9999 and np.isclose(tan_half, (W / 2) / K[0, 0], rtol=0.02)  # the camera itself


def test_prepare_p2_render_on_white_and_fallback(tmp_path):
    prep = str(tmp_path / "prep")
    make_prep(prep)
    for kind, back in (("p2", None), ("p2photo", "photo")):
        out = str(tmp_path / f"genia_{kind}")
        info, _ = prepare(prep, out, no_reaim=True)
        assert info["kind"] == kind and info["rgb"] == ("render_white" if back is None else "render_photo")
        for j in range(N):
            render = prep_image(prep, "render", j, "RGBA")
            alpha = render[..., 3] > 127
            seg, rgb = unit_image(out, "segmentations", j, "L"), unit_image(out, "rgbs", j, "RGB")
            assert set(np.unique(seg)) == {0, 1} and np.array_equal(seg == 1, alpha)         # the render's alpha
            assert np.array_equal(rgb[alpha], render[..., :3][alpha])                        # our render, no photo
            outside = 255 if back is None else prep_image(prep, "photo", j, "RGB")[~alpha]
            assert np.array_equal(rgb[~alpha], np.broadcast_to(outside, rgb[~alpha].shape))
    info, _ = prepare(prep, str(tmp_path / "genia_p2"))                                      # re-aimed: white outside
    for j in range(N):
        seg, rgb = unit_image(str(tmp_path / "genia_p2"), "segmentations", j, "L"), unit_image(str(tmp_path / "genia_p2"), "rgbs", j, "RGB")
        from scipy.ndimage import binary_dilation
        far = ~binary_dilation(seg == 1, iterations=2)
        assert (rgb[far] == 255).all() and (rgb[seg == 1] < 255).any()


def test_prepare_depth_and_p3_files(tmp_path):
    prep = str(tmp_path / "prep")
    _, _, frame, known = make_prep(prep)
    info, _ = prepare(prep, str(tmp_path / "genia_p3d"), no_reaim=True)
    assert info["depth"] and not info["inversion"]
    s = info["normalisation"]["scale"]
    for j in range(N):
        d = np.load(os.path.join(str(tmp_path / "genia_p3d"), "inputs", "depths", f"{j:05d}.npy"))
        ref = np.load(os.path.join(prep, "views", f"rdepth_{j:02d}.npy"))
        assert d.shape == (H, W) and d.dtype == np.float32 and np.allclose(d, ref * s)       # normalised units
        assert np.array_equal(d > 0, unit_image(str(tmp_path / "genia_p3d"), "segmentations", j, "L") == 1)
    out = str(tmp_path / "genia_p3")
    info, _ = prepare(prep, out, p3_release=0.7)
    assert info["inversion"] and not info["depth"] and info["p3"]["release"] == 0.7
    with np.load(os.path.join(out, "inputs", "p3", "known.npz")) as d:
        assert np.array_equal(d["known"], known) and d["veto"].shape == known.shape and d["veto"].dtype == bool
        assert not (d["veto"] & known).any() and len(d["observed"]) == known.sum()
        assert np.allclose(d["centre"], frame.centre) and np.isclose(float(d["scale"]), frame.scale)
    info, _ = prepare(prep, str(tmp_path / "x"), kind="p3", p3_depth=True)                  # --kind beats the dir name
    assert info["kind"] == "p3" and info["depth"] and info["inversion"]
    for j in range(N):                                                                      # re-aimed depth: in the mask
        d = np.load(os.path.join(str(tmp_path / "x"), "inputs", "depths", f"{j:05d}.npy"))
        seg = unit_image(str(tmp_path / "x"), "segmentations", j, "L") == 1
        assert ((d > 0) == seg).mean() > 0.99 and d[seg].min() > 0.5 and d[seg].max() < 1.5
    with pytest.raises(SystemExit):
        prepare(prep, str(tmp_path / "nokind"))


def test_export_undoes_the_normalisation(tmp_path):
    prep, out = str(tmp_path / "prep"), str(tmp_path / "genia_p2")
    make_prep(prep)
    info, _ = prepare(prep, out)
    norm = info["normalisation"]
    rng = np.random.default_rng(2)
    n = 500
    world = {"xyz": CENTRE + rng.normal(scale=0.8, size=(n, 3)), "scale": rng.uniform(0.01, 0.2, (n, 3)),
             "rotation": rng.normal(size=(n, 4)), "opacity": rng.uniform(0, 1, n), "f_dc": rng.normal(size=(n, 3))}
    world["rotation"] /= np.linalg.norm(world["rotation"], axis=1, keepdims=True)
    world = {k: v.astype(np.float32) for k, v in world.items()}
    # what GenIA returns: the same Gaussians in the normalised world (a similarity without rotation)
    genia = dict(world, xyz=G.to_genia(world["xyz"], norm).astype(np.float32),
                 scale=(world["scale"].astype(np.float64) * norm["scale"]).astype(np.float32))
    back = G.denormalise_gaussians({k: v.astype(np.float64) for k, v in genia.items()}, norm)
    assert np.allclose(G.to_world(G.to_genia(world["xyz"], norm), norm), world["xyz"], rtol=0, atol=1e-12)
    assert np.allclose(back["scale"], world["scale"], rtol=1e-6) and np.array_equal(back["rotation"], genia["rotation"])
    os.makedirs(os.path.join(out, "gen"))
    np.savez(os.path.join(out, "gen", "gaussians.npz"), **genia)
    with open(os.path.join(out, "gen", "timing.json"), "w") as f:
        json.dump({"seconds": 12.5, "wall_seconds": 20.0, "block_seconds": {"shape_init": 1.0},
                   "preprocessing_seconds": 2.0, "peak_gpu_gb": 30.0, "peak_alloc_mb": 30000.0}, f)
    os.makedirs(os.path.join(out, "run", "final"))
    open(os.path.join(out, "run", "final", "final.pt"), "w").close()
    G.export(argparse.Namespace(out=out, prep=""))
    with np.load(os.path.join(out, "gen_gs.npz")) as d:
        assert sorted(d.files) == sorted(G.GS_KEYS)
        assert np.allclose(d["xyz"], world["xyz"], rtol=0, atol=2e-5)        # float32 at |x| ~ 30
        assert np.allclose(d["scale"], world["scale"], rtol=1e-6)
        for k in ("rotation", "opacity", "f_dc"):                            # untouched, bit for bit
            assert np.array_equal(d[k], world[k]) and d[k].dtype == np.float32
    with open(os.path.join(out, "genia.json")) as f:
        info = json.load(f)
    assert info["seconds"] == 12.5 and info["peak_gpu_gb"] == 30.0 and info["num_gaussians"] == n
    assert info["normalisation"] == norm and info["views"] and info["kind"] == "p2"
    assert 0.0 <= info["placement"]["inside_silhouette_mean"] <= 1.0
    assert os.path.exists(os.path.join(out, "genia_check.jpg"))
    assert not os.path.exists(os.path.join(out, "run", "final", "final.pt"))  # the multi-GB leftover is gone


def test_export_p3_report(tmp_path):
    """export of a p3 run: the voxel figure, and GenIA's Gaussians taken back into SAM 3D's cube land on the voxels."""
    prep, out = str(tmp_path / "prep"), str(tmp_path / "genia_p3")
    make_prep(prep)
    info, _ = prepare(prep, out)
    norm = info["normalisation"]
    M = np.eye(4)
    M[:3, :3] = np.diag([0.4, 0.4, 0.4])                       # cube edge 0.4 in the normalised world
    M[:3, 3] = info["object_centre_genia"]
    final = np.zeros((64,) * 3, bool)
    final[20:40, 30, 20:40] = True
    local = voxel_centres(64)[final.reshape(-1)]
    xyz_n = local @ M[:3, :3].T + M[:3, 3]
    n = len(xyz_n)
    os.makedirs(os.path.join(out, "gen"))
    os.makedirs(os.path.join(out, "p3"))
    np.savez(os.path.join(out, "gen", "gaussians.npz"), xyz=xyz_n.astype(np.float32),
             scale=np.full((n, 3), 0.01, np.float32), rotation=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float32),
             opacity=np.full(n, 0.9, np.float32), f_dc=np.zeros((n, 3), np.float32))
    with open(os.path.join(out, "gen", "timing.json"), "w") as f:
        json.dump({"seconds": 1.0, "block_seconds": {}, "preprocessing_seconds": 0.5, "peak_gpu_gb": 1.0,
                   "peak_alloc_mb": 1000.0}, f)
    occ = final & (voxel_centres(64).reshape(64, 64, 64, 3)[..., 0] < 0)
    np.savez(os.path.join(out, "p3", "voxels.npz"), sam=final, occ=occ, empty=~final, ode=final, final=final,
             cells=np.ones((16,) * 3, bool))
    with open(os.path.join(out, "p3", "p3.json"), "w") as f:
        json.dump({"world_from_local": M.tolist(), "voxels": {"final": int(final.sum())}, "our_points_inside_cube": 1.0,
                   "view_pose_spread": 0.0, "known_cells": 10, "inversion": {}}, f)
    G.export(argparse.Namespace(out=out, prep=prep))
    with open(os.path.join(out, "genia.json")) as f:
        res = json.load(f)["p3_result"]
    assert res["gaussians_on_injected_voxels"] == 1.0 and np.isclose(res["gaussians_on_ours_occ"], occ.sum() / n)
    assert os.path.exists(os.path.join(out, "p3_voxels.jpg"))
    with np.load(os.path.join(out, "gen_gs.npz")) as d:      # and they are back in OUR world, around the object
        assert np.allclose(d["xyz"], G.to_world(xyz_n, norm), atol=2e-5)
        assert np.linalg.norm(d["xyz"].mean(0) - CENTRE) < 0.5 * RADIUS


def test_p3_voxel_classes_follow_the_cube_placement():
    frame = ObjectFrame(CENTRE, np.eye(3), 4.0)
    res = 16
    known = np.zeros((res,) * 3, bool)
    known[4:12, 8, 4:12] = True                                  # a wall at object y ~ 0.03
    veto = np.zeros_like(known)
    veto[:, :6, :] = True                                        # everything at object y < -0.125 is proven empty
    norm = {"centre": [0.5, 0.5, 0.5], "scale": 0.25}
    # SAM 3D's cube: twice the prep cube's edge... no: half of it, centred on the object, axes x -> y -> z -> x
    A = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]) * (2.0 * norm["scale"])   # local edge 1 = 2 world units
    M = np.eye(4)
    M[:3, :3] = A
    M[:3, 3] = G.to_genia(CENTRE, norm)
    occ, empty, inside = G.p3_voxel_classes(M, norm, frame, known, veto, None, res=8)
    assert occ.shape == (8, 8, 8) and occ.any() and not (occ & empty).any()
    assert 0.0 < inside <= 1.0
    # a point of the wall, by hand: world = centre + 4 * p; local = A^-1 (s (world - c) - t)
    p = voxel_centres(res).reshape(res, res, res, 3)[6, 8, 9]
    local = np.linalg.inv(A) @ (G.to_genia(frame.to_world(p), norm) - M[:3, 3])
    idx = np.floor((local + 0.5) * 8).astype(int)
    assert occ[tuple(idx)]
    # the cube's own centres: empty exactly where the prep veto is (object y < -0.125 <=> local x < -0.25)
    lx = voxel_centres(8).reshape(8, 8, 8, 3)[..., 0]
    assert np.array_equal(empty, (lx < -0.25) & ~occ)
    # our points outside SAM 3D's cube are counted
    M_small = M.copy()
    M_small[:3, :3] *= 0.2
    assert G.p3_voxel_classes(M_small, norm, frame, known, veto, None, res=8)[2] < inside


def test_known_cells_and_attached():
    occ = np.zeros((8, 8, 8), bool)
    empty = np.zeros_like(occ)
    occ[0, 0, 0] = True                   # one observed voxel makes its cell ours
    empty[4:8, 0:4, 0:4] = True           # a fully proven-empty cell
    empty[0:4, 4:8, 0:2] = True           # half a cell known: left to SAM 3D
    cells = G.known_cells(occ, empty, min_known=0.75)
    assert cells.shape == (2, 2, 2) and cells[0, 0, 0] and cells[1, 0, 0] and cells.sum() == 2
    final = np.zeros((16, 16, 16), bool)
    anchor = np.zeros_like(final)
    anchor[0, 0, 0] = True
    final[0:3, 0, 0] = True               # touches ours
    final[0, 2, 0] = True                 # its own component, two voxels from ours: within reach
    final[4, 0, 0] = True                 # its own component, four voxels from ours, 1 of 22 voxels: a floater
    final[12, 12, 12] = True              # a floater
    final[8:12, 8:12, 2] = True           # far, but a large part (16 of 22 voxels): kept
    kept = G.attached(final, anchor, reach=2, min_frac=0.05)
    assert kept[0:3, 0, 0].all() and kept[0, 2, 0] and kept[8:12, 8:12, 2].all()
    assert not kept[4, 0, 0] and not kept[12, 12, 12] and kept.sum() == 20
    assert np.array_equal(G.attached(final, np.zeros_like(anchor)), final)   # no anchor: nothing is dropped


def test_kind_of_run_dir():
    assert G.kind_of("/a/b/genia_p3d") == "p3d" and G.kind_of("/a/b/genia_p1/") == "p1"
    assert set(G.KINDS) == {"p1", "p2", "p2photo", "p3", "p3d"}
