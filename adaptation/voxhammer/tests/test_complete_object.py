#!/usr/bin/env python
"""CPU tests for adaptation/complete_object.py (VoxHammer env; no GPU, no bpy). Run one file, one thread:
    OMP_NUM_THREADS=1 python adaptation/tests/test_complete_object.py      (pytest also collects test_*)"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPT = os.path.dirname(HERE)
VH = os.path.dirname(ADAPT)
sys.path.insert(0, ADAPT)
import complete_object as co  # noqa: E402
import scene_object as so  # noqa: E402

gwf = co.gwf


def rand_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def toy_frames(rng):
    """our object cube and an N frame that differ by rotation, scale and shift (as on kitchen)."""
    c = np.array([0.3, -1.2, 2.0])
    frame = gwf.ObjectFrame(c, rand_rot(rng), 2.9)
    R = rand_rot(rng)
    sim = so.Similarity(R, 0.53, -0.53 * R @ c + [0.05, -0.02, 0.01])  # our cube centre lands near N's origin
    return frame, sim


def test_frame_mapping_roundtrip():
    rng = np.random.default_rng(0)
    frame, sim = toy_frames(rng)
    q = rng.uniform(-0.5, 0.5, (1000, 3))
    p = co.n_to_obj(q, sim, frame)
    assert np.allclose(co.obj_to_n(p, sim, frame), q, atol=1e-12)
    # world -> N -> world goes through both similarities exactly
    x = frame.to_world(p)
    assert np.allclose(sim.to_N(x), q, atol=1e-12)
    # a ball in our cube, seen from the TRELLIS grid by the centre rule == the same ball tested in N directly
    res = 64
    c_obj, r_obj = np.array([0.05, -0.1, 0.02]), 0.12
    ball = np.linalg.norm(gwf.voxel_centres(res) - c_obj, axis=1).reshape((res,) * 3) <= r_obj
    cen = so.preset_grid64()
    got = gwf.lookup(ball, co.n_to_obj(cen, sim, frame))
    # exact: TRELLIS centre -> our voxel index -> that voxel's centre inside the ball
    idx, inside = gwf.voxel_index(co.n_to_obj(cen, sim, frame), res)
    ref = inside & (np.linalg.norm((idx + 0.5) / res - 0.5 - c_obj, axis=1) <= r_obj)
    assert np.array_equal(got, ref) and got.sum() > 50
    # grid key round trip
    k = rng.integers(0, 64, (500, 3))
    assert np.array_equal(co.grid_keys((k + 0.5) / 64 - 0.5), k)


def toy_sets(rng):
    sets = []
    g = np.zeros((64,) * 3, bool)
    g[10:14, 20:23, 30:35] = True  # block
    sets.append(g)
    g = np.zeros((64,) * 3, bool)
    k = rng.integers(0, 64, (60, 3))
    g[k[:, 0], k[:, 1], k[:, 2]] = True  # isolated voxels
    sets.append(g)
    g = np.zeros((64,) * 3, bool)
    g[0, 0, 0] = g[63, 63, 63] = g[0, 63, 5] = True  # grid corners
    g[30:34, 30:34, 30:34] = (np.indices((4, 4, 4)).sum(0) % 2) == 0  # checkerboard
    g[40, 40:50, 40] = True  # a line
    sets.append(g)
    return sets


def test_lattice_cover_exact():
    rng = np.random.default_rng(1)
    for g in toy_sets(rng):
        pts, failed = co.lattice_cover(g)
        assert not failed
        cnt = co.lattice_counts(pts)
        assert np.array_equal(cnt >= 3, g) and cnt[~g].max() <= 2
        # brute force: count lattice points among the 27 samples of every voxel of the set and around it
        P = set(map(tuple, pts))
        for v in map(tuple, np.argwhere(g)[:40]):
            n = sum((2 * v[0] + 1 + dx, 2 * v[1] + 1 + dy, 2 * v[2] + 1 + dz) in P
                    for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))
            assert n == cnt[v] and n >= 3


def test_mask_glb_volume_rule():
    """mask.glb -> (glTF Y-up -> N) -> upstream's volume rule (pysdf, sdf > 0, >= 0.1 of 27) selects exactly the set,
    with our vectorized rule and with upstream's own per-voxel function."""
    rng = np.random.default_rng(2)
    for g in toy_sets(rng):
        pts, _ = co.lattice_cover(g)
        V, F = co.cubes_mesh(pts)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mask.glb")
            co.write_glb(path, V, F)
            sel = co.glb_volume_rule(path)
            assert np.array_equal(sel, g), (int((sel & ~g).sum()), int((g & ~sel).sum()))
            VN, FN = so.load_mesh_any(path, "glb")
            assert np.allclose(VN, V, atol=1e-6)
            up = upstream_volume_rule(VN, FN, g)
            assert np.array_equal(up, g)


def upstream_volume_rule(V_N, F, g):
    """upstream util_voxel_filtering.check_voxels_with_volume_intersection (per-voxel loop, pysdf) on the voxels
    within one voxel of g (no other voxel shares a sample with a cube of the cover)."""
    sys.path.insert(0, VH)
    from voxhammer.util_pysdf import load_and_create_sdf
    from voxhammer.util_voxel_filtering import check_voxels_with_volume_intersection
    import trimesh
    sdf = load_and_create_sdf(trimesh.Trimesh(V_N, F, process=False))
    cand = np.argwhere(gwf.dilate(g, 1))
    inside, _ = check_voxels_with_volume_intersection((cand + 0.5) / 64 - 0.5, sdf, 1 / 64, 0.1)
    return co.keys_to_grid(cand[inside])


def toy_prep(rng, d):
    """a prep dir: object cube, 32^3 grids (known shell on the upper half of a ball, the lower half unknown, free
    outside), a transform.json, a label PLY and seen.pt."""
    import torch
    frame, sim = toy_frames(rng)
    res = 32
    p = gwf.voxel_centres(res)
    r = np.linalg.norm(p, axis=1)
    shell = (np.abs(r - 0.25) < 0.03)
    known = (shell & (p[:, 2] > 0)).reshape((res,) * 3)
    free = (r > 0.32).reshape((res,) * 3) & ~gwf.dilate(known, 1)
    other = np.zeros_like(known)
    other[0:2, 0:2, 0:2] = True
    np.savez_compressed(os.path.join(d, "grids.npz"), known=known, free=free & ~other, other=other,
                        outside=np.zeros_like(known), edge=frame.scale / res)
    with open(os.path.join(d, "object.json"), "w") as f:
        json.dump({**frame.to_dict(), "stats": {"label": 1, "model": os.path.join(d, "model", "beags")}}, f)
    with open(os.path.join(d, "transform.json"), "w") as f:
        json.dump(sim.to_dict(), f)
    n_k, n_other = 300, 50
    pk = rng.normal(size=(n_k, 3))
    pk = 0.25 * pk / np.linalg.norm(pk, axis=1, keepdims=True)
    g = {"xyz": frame.to_world(pk).astype(np.float32), "f_dc": rng.normal(size=(n_k, 3)).astype(np.float32),
         "f_rest": rng.normal(size=(n_k, 45)).astype(np.float32), "opacity": rng.normal(size=(n_k, 1)).astype(np.float32),
         "scale": rng.normal(-4, 0.5, (n_k, 3)).astype(np.float32), "rot": rng.normal(size=(n_k, 4)).astype(np.float32)}
    os.makedirs(os.path.join(d, "model", "export_beags"))
    so.write_gs_ply(os.path.join(d, "model", "export_beags", "label_1.ply"), g)
    labels = np.r_[np.zeros(n_other), np.ones(n_k)].astype(np.int32)
    rng.shuffle(labels)
    observed = np.zeros(len(labels), bool)
    closure = np.zeros(len(labels), bool)
    ik = np.flatnonzero(labels == 1)
    observed[ik] = pk[:, 2] > 0
    closure[ik] = (pk[:, 2] <= 0) & (rng.random(n_k) < 0.5)
    torch.save({"seen": torch.zeros(len(labels)), "labels": torch.from_numpy(labels),
                "observed": torch.from_numpy(observed), "closure": torch.from_numpy(closure)}, os.path.join(d, "seen.pt"))
    return frame, sim, g, closure[ik]


def test_build_sets_closure():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as d:
        frame, sim, _, _ = toy_prep(rng, d)
        grids = gwf.load_grids(os.path.join(d, "grids.npz"))
        src64 = np.zeros((64,) * 3, bool)
        src64[::3, ::3, ::3] = True
        ex = co.build_sets(frame, grids, sim, src64, 1, 0, "any", "exact")
        cl = co.build_sets(frame, grids, sim, src64, 1, 0, "any", "closure")
        assert ex["mask"].sum() > 0 and np.array_equal(ex["mask"], cl["mask"])
        assert (cl["delete"] >= ex["delete"]).all() and (ex["delete"] >= ex["mask"]).all()
        assert cl["frozen_mask"].sum() == 0 and ex["frozen_mask"].sum() > 0
        # every mask voxel's centre is never-observed in our grid
        allowed = co.allowed_grid(grids, 1)
        assert gwf.lookup(allowed, co.n_to_obj(co.grid_centres(ex["mask"]), sim, frame)).all()
        # dilation never adds free / other voxels
        dl = co.build_sets(frame, grids, sim, src64, 1, 2, "any", "exact")
        forbid = grids["free"] | grids["other"] | grids["outside"]
        assert not gwf.lookup(forbid, co.n_to_obj(co.grid_centres(dl["mask"]), sim, frame), outside=True).any()
        assert dl["mask"].sum() > ex["mask"].sum()


def test_splice_keeps_ours_and_adds_only_unknown():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as d:
        frame, sim, ours, closure = toy_prep(rng, d)
        # decoded VoxHammer Gaussians in N, written like Gaussian.save_ply (x, -z, y)
        n = 4000
        q = rng.uniform(-0.5, 0.5, (n, 3))
        gN = {"xyz": q.astype(np.float32), "f_dc": rng.normal(size=(n, 3)).astype(np.float32),
              "f_rest": np.zeros((n, 0), np.float32), "opacity": rng.normal(1, 2, (n, 1)).astype(np.float32),
              "scale": rng.normal(-5, 0.3, (n, 3)).astype(np.float32), "rot": rng.normal(size=(n, 4)).astype(np.float32)}
        vh = so.gs_apply_similarity(gN, so.VHPLY_FROM_N)
        os.makedirs(os.path.join(d, "out", "edit"))
        so.write_gs_ply(os.path.join(d, "out", "edit", "output_gaussians.ply"), vh)
        co.main(["splice", "--out", os.path.join(d, "out"), "--prep", d, "--rt", d])
        obj = so.read_gs_ply(os.path.join(d, "out", "splice", "object_vh.ply"))
        keep = ~closure
        nk = int(keep.sum())
        for key in ours:  # our rows first, bit-exact (closure dropped)
            assert np.array_equal(obj[key][:nk, :ours[key].shape[1]], ours[key][keep]), key
        added = obj["xyz"][nk:]
        gen = np.load(os.path.join(d, "out", "splice", "gen_gs_vh.npz"))
        assert len(added) == len(gen["xyz"]) > 0 and np.array_equal(added, gen["xyz"])
        grids = gwf.load_grids(os.path.join(d, "grids.npz"))
        p = frame.to_obj(gen["xyz"])
        assert gwf.lookup(co.allowed_grid(grids, 1), p).all()
        assert not gwf.lookup(grids["free"] | grids["other"] | grids["known"], p).any()
        assert (gen["opacity"] >= 0.05).all() and np.allclose(np.linalg.norm(gen["rotation"], axis=1), 1, atol=1e-5)
        # world positions == N positions mapped back through the similarity
        _, gC = so.load_decoded(os.path.join(d, "out", "edit", "output_gaussians.ply"), "voxhammer", sim)
        assert np.allclose(sim.to_N(gC["xyz"]), gN["xyz"], atol=1e-5)
        allg = np.load(os.path.join(d, "out", "merge_in", "gen_gs.npz"))
        assert len(allg["xyz"]) == n and set(allg.files) == {"xyz", "scale", "rotation", "opacity", "f_dc"}
        info = json.load(open(os.path.join(d, "out", "splice", "splice_info.json")))
        assert info["trellis_added"] == len(added) and info["ours_kept"] == nk
        assert os.path.exists(os.path.join(d, "out", "splice", "splice_preview.jpg"))


def test_own_alpha_crop_matches_upstream_math():
    """crop_like_upstream == upstream preprocess_image's crop when rembg would return our alpha."""
    from PIL import Image
    rng = np.random.default_rng(5)
    H, W = 300, 420
    a = np.zeros((H, W), np.uint8)
    a[60:200, 100:330] = 255
    rgba = np.concatenate([rng.integers(0, 255, (H, W, 3), dtype=np.uint8), a[..., None]], -1)
    im = Image.fromarray(rgba)
    s, t, m = co.crop_like_upstream(im, im, Image.fromarray(np.zeros((H, W), np.uint8)))
    assert s.size == t.size == m.size == (518, 518) and np.array_equal(np.array(s), np.array(t))
    assert np.array(m).max() == 0
    # centre of the crop = centre of the alpha bbox, outside the silhouette black (premultiplied)
    x = np.array(s)
    assert x[5, 5].max() == 0 and x[259, 259].max() > 0


def test_run_hooks():
    """cmd_run with stand-ins for upstream inference / run_edit / edit_pipeline: run_edit gets our paths, the masking
    hook keeps upstream's file when it equals ours and replaces it otherwise, the crop uses our alpha."""
    import types
    import torch
    rng = np.random.default_rng(6)
    ours = co.keys_to_grid(rng.integers(10, 50, (40, 3)))
    slat_coords = np.c_[np.zeros(7), rng.integers(0, 64, (7, 3))].astype(np.int32)
    calls = {}
    for upstream_equal in (True, False):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out")
            fake_run_dir(out, ours)
            up_set = ours if upstream_equal else ours | co.keys_to_grid([[1, 2, 3]])

            def upstream_masking(mask_glb_path, render_dir, **kw):
                so.write_mesh_ply(os.path.join(render_dir, "voxels_delete.ply"), co.grid_centres(up_set))

            inf = types.ModuleType("inference")
            inf.run_voxel_masking = upstream_masking

            class FakePipeline:
                def decode_slat(self, slat, formats=None):
                    return {"n": len(slat.coords)}

            def fake_main():
                a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
                calls["argv"] = a
                inf.run_voxel_masking(a["--mask_glb"], a["--render_dir"])
                calls["pre"] = sys.modules["voxhammer.edit_pipeline"].preprocess_image
                calls["dec"] = FakePipeline().decode_slat(types.SimpleNamespace(coords=torch.tensor(slat_coords)))

            re_ = types.ModuleType("run_edit")
            re_.main = fake_main
            vh, ep = types.ModuleType("voxhammer"), types.ModuleType("voxhammer.edit_pipeline")
            ep.preprocess_image = None
            vh.edit_pipeline = ep
            tr, tp = types.ModuleType("trellis"), types.ModuleType("trellis.pipelines")
            tp.TrellisImageTo3DPipeline = FakePipeline
            tr.pipelines = tp
            mods = ("inference", "run_edit", "voxhammer", "voxhammer.edit_pipeline", "trellis", "trellis.pipelines")
            saved = {k: sys.modules.get(k) for k in mods}
            sys.modules.update({"inference": inf, "run_edit": re_, "voxhammer": vh, "voxhammer.edit_pipeline": ep,
                                "trellis": tr, "trellis.pipelines": tp})
            cwd, argv = os.getcwd(), list(sys.argv)
            try:
                co.main(["run", "--out", out, "--rt", os.path.join(out, "rt"), "--seed", "3"])
            finally:
                os.chdir(cwd)
                sys.argv = argv
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v
            a = calls["argv"]
            assert a["--mask_glb"] == os.path.join(out, "mask", "mask.glb") and a["--seed"] == "3"
            assert a["--render_dir"] == os.path.join(out, "render") and a["--image_dir"] == os.path.join(out, "images")
            assert a["--output_dir"] == os.path.join(out, "edit")
            assert calls["pre"] is co.preprocess_own_alpha
            got = co.keys_to_grid(co.grid_keys(so.read_mesh_ply(os.path.join(out, "render", "voxels_delete.ply"))[0]))
            assert np.array_equal(got, ours)
            info = json.load(open(os.path.join(out, "mask", "mask_check_run.json")))
            assert info["identical"] is upstream_equal and info["used"].startswith("upstream" if upstream_equal else "ours")
            # decode_slat hook: coords saved, upstream decode still called
            assert calls["dec"] == {"n": len(slat_coords)}
            assert np.array_equal(np.load(os.path.join(out, "edit", "slat_coords.npy")), slat_coords)
            # input model resolved before run's chdir
            assert a["--input_model"] == os.path.join(out, "rt", "model.glb")


def fake_run_dir(out, delete_set):
    """<out>/{render, mask, images, rt} as the sbatch leaves them before run, with a mask built from <out>/rt."""
    for sub in ("render", "mask", "images", "rt/render"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    so.write_mesh_ply(os.path.join(out, "rt", "render", "voxels.ply"), co.grid_centres(delete_set))
    for f in ("transforms.json", "mesh.ply", "000.png", "149.png"):
        open(os.path.join(out, "render", f), "w").close()
    shutil.copyfile(os.path.join(out, "rt", "render", "voxels.ply"), os.path.join(out, "render", "voxels.ply"))
    for f in ("mask/mask.glb", "images/2d_render.png"):
        open(os.path.join(out, f), "w").close()
    so.write_mesh_ply(os.path.join(out, "mask", "voxels_delete.ply"), co.grid_centres(delete_set))
    rng = np.random.default_rng(7)
    sim = so.Similarity(rand_rot(rng), 0.5, [0.1, 0.0, -0.1])
    for p in ("rt/transform.json", "mask/transform_used.json"):
        with open(os.path.join(out, p), "w") as f:
            json.dump(sim.to_dict(), f)
    with open(os.path.join(out, "mask", "mask_info.json"), "w") as f:
        json.dump({"rt": os.path.realpath(os.path.join(out, "rt")),
                   "voxels_sha1": co.sha1(os.path.join(out, "rt", "render", "voxels.ply")), "params": {"seam_vox": 1}}, f)
    return sim


def test_run_refuses_stale_mask():
    """mask_problems: a symlinked rt is fine; another rt, a changed transform or other voxels are refused."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out")
        sim = fake_run_dir(out, co.keys_to_grid([[3, 4, 5], [10, 11, 12]]))
        rt = os.path.join(out, "rt")
        assert co.mask_problems(out, rt) == []
        os.symlink(rt, os.path.join(d, "rt_link"))
        assert co.mask_problems(out, os.path.join(d, "rt_link")) == []
        os.makedirs(os.path.join(d, "rt2"))
        shutil.copyfile(os.path.join(rt, "transform.json"), os.path.join(d, "rt2", "transform.json"))
        assert any("built from rt" in b for b in co.mask_problems(out, os.path.join(d, "rt2")))
        sim2 = so.Similarity(sim.R, sim.s * 1.01, sim.o)  # prep rerun with other settings, mask not rerun
        with open(os.path.join(rt, "transform.json"), "w") as f:
            json.dump(sim2.to_dict(), f)
        assert any("transform" in b for b in co.mask_problems(out, rt))
        shutil.copyfile(os.path.join(out, "mask", "transform_used.json"), os.path.join(rt, "transform.json"))
        so.write_mesh_ply(os.path.join(out, "render", "voxels.ply"), co.grid_centres(co.keys_to_grid([[3, 4, 5]])))
        assert any("voxels.ply" in b for b in co.mask_problems(out, rt))
        try:  # run stops before touching VoxHammer
            co.main(["run", "--out", out, "--rt", rt])
            raise AssertionError("run accepted a stale mask")
        except SystemExit as e:
            assert e.code == 2


def test_mask_stops_on_empty_and_table_clip():
    """an empty never-observed set stops mask with exit 3 and a reason (pysdf would segfault on the empty GLB);
    zmin drops every mask voxel below it."""
    rng = np.random.default_rng(8)
    with tempfile.TemporaryDirectory() as d:
        frame, sim, _, _ = toy_prep(rng, d)
        os.makedirs(os.path.join(d, "render"))
        src = co.keys_to_grid(rng.integers(20, 44, (300, 3)))
        so.write_mesh_ply(os.path.join(d, "render", "voxels.ply"), co.grid_centres(src))
        out = os.path.join(d, "out")
        try:
            co.main(["mask", "--out", out, "--prep", d, "--rt", d, "--seam_vox", "40"])
            raise AssertionError("mask accepted an empty set")
        except SystemExit as e:
            assert e.code == 3
        info = json.load(open(os.path.join(out, "mask", "mask_info.json")))
        assert "empty mask" in info["error"] and not os.path.exists(os.path.join(out, "mask", "mask.glb"))
        assert co.mask_problems(out, d)[0].startswith("mask step stopped")
        grids = gwf.load_grids(os.path.join(d, "grids.npz"))
        full = co.build_sets(frame, grids, sim, src, 1)
        zc = co.grid_centres(full["mask"])[:, 2]
        zmin = float(np.median(zc))
        cut = co.build_sets(frame, grids, sim, src, 1, zmin=zmin)
        assert (co.grid_centres(cut["mask"])[:, 2] >= zmin).all() and 0 < cut["mask"].sum() < full["mask"].sum()
        assert cut["mask_below_table"] == int((zc < zmin).sum())


def test_splice_parent_filter_and_seam_check():
    """Gaussians decoded from preserved source voxels are never added (nor offered to the merge); the voxel order is
    checked; a splice seam that differs from the mask's stops."""
    rng = np.random.default_rng(9)
    with tempfile.TemporaryDirectory() as d:
        frame, sim, ours, closure = toy_prep(rng, d)
        grids = gwf.load_grids(os.path.join(d, "grids.npz"))
        allowed = co.allowed_grid(grids, 1)
        cen = so.preset_grid64()
        vox = np.argwhere(gwf.lookup(allowed, co.n_to_obj(cen, sim, frame)).reshape((64,) * 3))
        vox = vox[rng.permutation(len(vox))[:200]]
        pres = vox[:100]  # preserved source voxels; the other 100 are deleted / new
        src = co.keys_to_grid(np.r_[pres, vox[100:150]])
        delete = co.keys_to_grid(vox[100:150])
        out = os.path.join(d, "out")
        os.makedirs(os.path.join(d, "render"), exist_ok=True)
        os.makedirs(os.path.join(out, "mask"))
        os.makedirs(os.path.join(out, "edit"))
        so.write_mesh_ply(os.path.join(d, "render", "voxels.ply"), co.grid_centres(src))
        so.write_mesh_ply(os.path.join(out, "mask", "voxels_delete.ply"), co.grid_centres(delete))
        with open(os.path.join(out, "mask", "mask_info.json"), "w") as f:
            json.dump({"params": {"seam_vox": 1, "table_clip_z_N": None}}, f)
        G = 8  # Gaussians per voxel, voxel-major, offsets < 0.75 voxel
        coords = np.c_[np.zeros(len(vox)), vox].astype(np.int32)
        q = (np.repeat(vox, G, 0) + 0.5) / 64 - 0.5 + rng.uniform(-0.7, 0.7, (len(vox) * G, 3)) / 64
        n = len(q)
        gN = {"xyz": q.astype(np.float32), "f_dc": rng.normal(size=(n, 3)).astype(np.float32),
              "f_rest": np.zeros((n, 0), np.float32), "opacity": np.full((n, 1), 3.0, np.float32),
              "scale": np.full((n, 3), -5, np.float32), "rot": rng.normal(size=(n, 4)).astype(np.float32)}
        so.write_gs_ply(os.path.join(out, "edit", "output_gaussians.ply"), so.gs_apply_similarity(gN, so.VHPLY_FROM_N))
        np.save(os.path.join(out, "edit", "slat_coords.npy"), coords)
        co.main(["splice", "--out", out, "--prep", d, "--rt", d])
        info = json.load(open(os.path.join(out, "splice", "splice_info.json")))
        assert info["parent_filter"].startswith("ok") and info["params"]["seam_vox"] == 1
        from_pres = np.repeat(np.arange(len(vox)) < 100, G)
        assert info["trellis_by_region"]["allowed_from_preserved_voxel"] > 0
        gen = np.load(os.path.join(out, "splice", "gen_gs_vh.npz"))
        _, gC = so.load_decoded(os.path.join(out, "edit", "output_gaussians.ply"), "voxhammer", sim)
        idx = [int(np.argmin(np.linalg.norm(gC["xyz"] - x, axis=1))) for x in gen["xyz"]]
        assert len(idx) > 0 and not from_pres[idx].any()
        assert len(np.load(os.path.join(out, "merge_in", "gen_gs.npz"))["xyz"]) == n - from_pres.sum()
        assert len(np.load(os.path.join(out, "splice", "gen_gs_all.npz"))["xyz"]) == n
        # wrong voxel order: filter off, said so
        np.save(os.path.join(out, "edit", "slat_coords.npy"), coords[::-1])
        co.main(["splice", "--out", out, "--prep", d, "--rt", d])
        assert "order check failed" in json.load(open(os.path.join(out, "splice", "splice_info.json")))["parent_filter"]
        try:
            co.main(["splice", "--out", out, "--prep", d, "--rt", d, "--seam_vox", "2"])
            raise AssertionError("splice accepted a seam that differs from the mask's")
        except SystemExit as e:
            assert e.code == 2


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for k, f in tests:
        f()
        print(f"ok  {k}", flush=True)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
