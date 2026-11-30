#!/usr/bin/env python
"""CPU end-to-end test of the 2b-invert CLI (src -> cond -> run -> splice) on a toy prep with a fake TRELLIS (the
toy sampler / flow models / voxel-major decoder of test_invert_complete.py), VoxHammer env, no GPU. One thread:
    OMP_NUM_THREADS=1 python adaptation/tests/test_invert_complete_toy.py      (~3-6 min on the login node)"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import complete_object as co  # noqa: E402
import invert_complete as inv  # noqa: E402
import scene_object as so  # noqa: E402
from test_invert_complete import fake_backend, toy_frames  # noqa: E402

gwf = co.gwf


def toy_world(d, rng):
    """prep (64^3 grids: known = upper half shell, lower half unknown, free outside; 2 views), rt (transform with
    mesh path + table, 150 tiny renders, voxels.ply) and the run dir (label PLY, seen.pt)."""
    import torch
    from PIL import Image
    frame, sim = toy_frames(rng, s_n=0.3)  # our cube (2.9 world units) -> 0.87 of the TRELLIS cube
    run = os.path.join(d, "run")
    prep, rt = os.path.join(d, "prep"), os.path.join(d, "rt")
    for x in (os.path.join(prep, "views"), os.path.join(rt, "render"), os.path.join(run, "export_beags"),
              os.path.join(run, "mesh")):
        os.makedirs(x)
    res = 64  # one TRELLIS voxel ~ 1.1 of ours, as on the real objects
    p = gwf.voxel_centres(res)
    r = np.linalg.norm(p, axis=1)
    shell = np.abs(r - 0.15) < 0.012
    known = (shell & (p[:, 2] > 0)).reshape((res,) * 3)
    free = (r > 0.25).reshape((res,) * 3) & ~gwf.dilate(known, 1)
    other = np.zeros_like(known)
    other[0:2, 0:2, 0:2] = True
    np.savez_compressed(os.path.join(prep, "grids.npz"), known=known, free=free & ~other, other=other,
                        outside=np.zeros_like(known))
    with open(os.path.join(prep, "object.json"), "w") as f:
        json.dump({**frame.to_dict(), "stats": {"label": 1, "model": os.path.join(run, "beags")}}, f)
    cams = []
    for i in range(2):
        a = np.zeros((64, 64, 4), np.uint8)
        a[10:50, 12:52, :3] = rng.integers(0, 255, (40, 40, 3))
        a[10:50, 12:52, 3] = 255
        Image.fromarray(a).save(os.path.join(prep, "views", f"rgba_0{i}.png"))
        c2w = np.eye(4)
        c2w[:3, 3] = frame.to_world(np.array([[0.0, -2.0 + i, 0.5]]))[0]
        cams.append({"name": f"0{i}", "image_name": f"img{i}", "c2w": c2w.tolist()})
    with open(os.path.join(prep, "views", "cams.json"), "w") as f:
        json.dump(cams, f)
    T = sim.to_dict()
    T.update(mesh=os.path.join(run, "mesh", "label_1.ply"), table_z_N=-0.45)
    with open(os.path.join(rt, "transform.json"), "w") as f:
        json.dump(T, f)
    img = np.zeros((32, 32, 4), np.uint8)
    img[4:28, 4:28] = (200, 180, 160, 255)
    frames = []
    for i in range(150):
        Image.fromarray(img).save(os.path.join(rt, "render", f"{i:03d}.png"))
        ang = 2 * np.pi * i / 150
        m = np.eye(4)
        m[:3, 3] = [2 * np.cos(ang), 2 * np.sin(ang), 0.3]
        frames.append({"file_path": f"{i:03d}.png", "transform_matrix": m.tolist(), "camera_angle_x": 0.7})
    with open(os.path.join(rt, "render", "transforms.json"), "w") as f:
        json.dump({"frames": frames}, f)
    so.write_mesh_ply(os.path.join(rt, "render", "mesh.ply"), np.zeros((3, 3)), np.array([[0, 1, 2]]))
    ball = co.n_to_obj(so.preset_grid64(), sim, frame)
    rtv = (np.abs(np.linalg.norm(ball, axis=1) - 0.15) < 0.02).reshape((64,) * 3)
    so.write_mesh_ply(os.path.join(rt, "render", "voxels.ply"), co.grid_centres(rtv))
    n_k, n_other = 400, 30
    pk = rng.normal(size=(n_k, 3))
    pk = 0.15 * pk / np.linalg.norm(pk, axis=1, keepdims=True)
    g = {"xyz": frame.to_world(pk).astype(np.float32), "f_dc": rng.normal(size=(n_k, 3)).astype(np.float32),
         "f_rest": rng.normal(size=(n_k, 45)).astype(np.float32), "opacity": rng.normal(size=(n_k, 1)).astype(np.float32),
         "scale": rng.normal(-4, 0.5, (n_k, 3)).astype(np.float32), "rot": rng.normal(size=(n_k, 4)).astype(np.float32)}
    so.write_gs_ply(os.path.join(run, "export_beags", "label_1.ply"), g)
    labels = np.r_[np.zeros(n_other), np.ones(n_k)].astype(np.int32)
    rng.shuffle(labels)
    ik = np.flatnonzero(labels == 1)
    observed, closure = np.zeros(len(labels), bool), np.zeros(len(labels), bool)
    observed[ik] = pk[:, 2] > 0
    closure[ik] = (pk[:, 2] <= 0) & (rng.random(n_k) < 0.5)
    torch.save({"seen": torch.zeros(len(labels)), "labels": torch.from_numpy(labels),
                "observed": torch.from_numpy(observed), "closure": torch.from_numpy(closure)},
               os.path.join(prep, "seen.pt"))
    return frame, sim, prep, rt, g, closure[ik]


def test_toy_end_to_end_with_fake_trellis():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as d:
        frame, sim, prep, rt, ours, closure = toy_world(d, rng)
        out = os.path.join(d, "complete_invert", "toy", "k1")
        base = ["--out", out, "--prep", prep, "--rt", rt]
        inv.main(["src"] + base)
        si = json.load(open(os.path.join(out, "src", "src_info.json")))
        assert si["provenance"] == "ok" and si["src"] > 0 and si["n_rt_views"] == 150
        assert os.path.islink(os.path.join(out, "render", "000.png")) and os.path.exists(os.path.join(out, "src", "src_preview.jpg"))
        src = inv.read_grid(os.path.join(out, "render", "voxels.ply"))
        assert np.array_equal(src, inv.read_grid(os.path.join(out, "src", "voxels_src_N.ply")))
        inv.main(["cond"] + base)
        ci = json.load(open(os.path.join(out, "cond", "cond.json")))
        assert [v["name"] for v in ci["views"]] == ["00", "01"]
        from PIL import Image
        assert Image.open(os.path.join(out, "cond", "cond_00.png")).size == (518, 518)
        inv.main(["cond"] + base + ["--cond_src", "rt_near"])  # nearest rt renders, deduplicated
        assert 1 <= len(json.load(open(os.path.join(out, "cond", "cond.json")))["views"]) <= 2
        inv.main(["cond"] + base)
        B, pipe = fake_backend(n_feat=32)
        cwd = os.getcwd()
        try:
            inv.main(["run"] + base + ["--t0", "0.5", "--seeds", "0", "1"], backend=B)
            # cached encoding, yaw, strength map, ode and stochastic on one t0
            inv.main(["run"] + base + ["--t0", "0.7", "--yaw", "90", "--strength_map", "--mv_mode", "stochastic",
                                       "--new_init", "nn"], backend=B)
            # one cache file per yaw; the fake flow model targets the last latent the fake encoder made, so the
            # caches go before each later run (the real TRELLIS has no such state)
            import glob as _g
            assert sorted(os.path.basename(f) for f in _g.glob(os.path.join(out, "enc", "*.pt"))) == ["enc.pt", "enc_y90.pt"]
            drop_cache = lambda: [os.remove(f) for f in _g.glob(os.path.join(out, "enc", "*.pt"))]  # noqa: E731
            drop_cache()
            # stage 2 as plain SDEdit, side by side under a variant tag
            inv.main(["run"] + base + ["--t0", "0.5", "--slat_start", "sdedit", "--variant", "sd"], backend=B)
            drop_cache()
            # yaw auto (stage 1 probed at 4 yaws) with one condition view
            inv.main(["run"] + base + ["--t0", "0.7", "--yaw", "auto", "--cond_views", "1", "--variant", "ya"], backend=B)
            try:  # two stage-1 starts at once are refused
                inv.main(["run"] + base + ["--t0", "0.7", "--strength_map", "--ss_noise", "ode"], backend=B)
                assert False
            except SystemExit as e:
                assert e.code == 2
            # src again (rewrites voxels.ply, same content): the features are not extracted again
            fpath = os.path.join(out, "render", "features.npz")
            mt = os.path.getmtime(fpath)
            inv.main(["src"] + base)
            os.makedirs(os.path.join(out, "t100", "model_unknown"), exist_ok=True)  # stale merge output of t100
            drop_cache()
            inv.main(["run"] + base + ["--t0", "0.9", "1.0", "--ss_noise", "ode"], backend=B)
            assert os.path.getmtime(fpath) == mt, "features.npz extracted again"
            assert not os.path.exists(os.path.join(out, "t100", "model_unknown")), "stale model_* of a rerun tag kept"
        finally:
            os.chdir(cwd)
        for tg in ("t050", "t050_s1", "t070", "t090", "t100", "t050_sd", "t070_ya"):
            si_ = json.load(open(os.path.join(out, tg, "sample_info.json")))
            assert "error" not in si_, si_
            c = np.load(os.path.join(out, tg, "slat_coords.npy"))
            g = so.read_gs_ply(os.path.join(out, tg, "gen_gs_N.ply"))
            assert len(g["xyz"]) == 32 * len(c) == 32 * si_["slat_coords"]
            par, note = co.parent_voxels(g, c)
            assert par is not None, note  # voxel-major order kept (also after the yaw round trip)
            occ = inv.read_grid(os.path.join(out, tg, "occ_N.ply"))
            # the fake TRELLIS returns the source's 4^3 cells: the occupancy holds the source (yaw rotated back);
            # not for t070_ya: its fake flow targets the last yaw the probe encoded, the main pass reads its cache
            assert (occ | ~src).all() or si_["below_table_dropped"] > 0 or tg == "t070_ya", tg
            assert si_["slat_from_src"] + si_["slat_new"] == si_["slat_coords"] and si_["slat_new"] > 0
        s7 = json.load(open(os.path.join(out, "t070", "sample_info.json")))
        assert s7["n_steps_ss"] == 25 and s7["strength_map"] and s7["ss_start"] == "strength_map"
        assert s7["best_yaw_deg_diag"] == 0 and s7["yaw_deg"] == 90 and len(s7["yaw_tol"]) == 4
        s5 = json.load(open(os.path.join(out, "t050", "sample_info.json")))
        assert s5["i0"] == 18 and s5["n_steps_ss"] == 7 and s5["n_cfg_steps_ss"] == 1 and s5["ss_start"] == "sdedit"
        # default stage 2: every voxel from t = 1, source voxels held to their latent down to t0
        assert s5["slat_start"] == "strength_map" and s5["j0"] == 0 and s5["n_steps_slat"] == 25
        assert abs(s5["slat_t0_eff"] - 0.5385) < 1e-4 and s5["voxels_sha1"] == si["voxels_sha1"]
        assert s5["run_params"]["variant"] == "" and s5["enclosed_src"] >= 0 and s5["enclosed"] >= 0
        assert 0 <= s5["src_recall_tol"] <= 1 and 0 <= s5["rt_guess_recall_tol"] <= 1
        assert s5["opa_new_n"] + s5["opa_src_n"] == s5["gaussians"] and abs(s5["opa_new_mean"] - 0.9) < 1e-3
        sd = json.load(open(os.path.join(out, "t050_sd", "sample_info.json")))
        assert sd["slat_start"] == "sdedit" and sd["n_steps_slat"] == 7 and sd["j0"] == 18 and sd["variant"] == "sd"
        ri = json.load(open(os.path.join(out, "run_info_ya.json")))
        assert [r["yaw_deg"] for r in ri["yaw_auto"]] == [0, 90, 180, 270] and ri["tags"] == ["t070_ya"]
        assert ri["params"]["cond_views_used"] == ["00"] and ri["params"]["yaw_deg_used"] in (0, 90, 180, 270)
        assert json.load(open(os.path.join(out, "run_info.json")))["tags"] == ["t090", "t100"]
        ei = json.load(open(os.path.join(out, "enc", "enc_info.json")))
        assert ei["n_views"] == 2 and ei["ss_x0_std"] > 0 and ei["ss_x0_std_src_cells"] is not None
        # splice: every tag, merge_in without below-table / source-parent Gaussians, our rows bit-exact
        inv.main(["splice"] + base)
        sw = json.load(open(os.path.join(out, "sweep.json")))
        assert len(sw["rows"]) == 7 and os.path.exists(os.path.join(out, "sweep_preview.jpg")) and not sw["skipped"]
        grids = gwf.load_grids(os.path.join(prep, "grids.npz"))
        for tg in ("t050", "t100"):
            info = json.load(open(os.path.join(out, tg, "splice_info.json")))
            mi = np.load(os.path.join(out, tg, "merge_in", "gen_gs.npz"))
            assert set(mi.files) == {"xyz", "scale", "rotation", "opacity", "f_dc"}
            gN = so.read_gs_ply(os.path.join(out, tg, "gen_gs_N.ply"))
            par, _ = co.parent_voxels(gN, np.load(os.path.join(out, tg, "slat_coords.npy")))
            keep = ~src[par[:, 0], par[:, 1], par[:, 2]] & (gN["xyz"][:, 2] >= -0.45 - 1 / 64)
            assert len(mi["xyz"]) == info["merge_in_rows"] == keep.sum()
            assert np.allclose(sim.to_N(mi["xyz"]), gN["xyz"][keep], atol=1e-5)
            assert info["take_unknown"] <= info["take_notknown"] <= info["merge_in_rows"]
            obj = so.read_gs_ply(os.path.join(out, tg, "object_inv.ply"))
            nk = int((~closure).sum())
            assert len(obj["xyz"]) == nk + info["take_unknown"]
            for key in ours:
                assert np.array_equal(obj[key][:nk, :ours[key].shape[1]], ours[key][~closure]), key
            # the unknown rule of completion_gs.select_generated on merge_in == the splice's count
            p = frame.to_obj(mi["xyz"])
            sel = (mi["opacity"] >= 0.05) & gwf.lookup(grids["unknown"] & ~gwf.dilate(grids["known"], 1), p)
            assert sel.sum() == info["take_unknown"]
        # src_band: also drops the band in front of the source; merge_in shrinks by exactly that count
        i_src = json.load(open(os.path.join(out, "t100", "splice_info.json")))
        inv.main(["splice"] + base + ["--parent_filter", "src_band", "--tags", "t100"])
        i_band = json.load(open(os.path.join(out, "t100", "splice_info.json")))
        assert i_band["merge_in_rows"] == i_src["merge_in_rows"] - i_band["src_band_dropped"]
        # a tag sampled from another source: skipped by default, refused when named
        import shutil
        shutil.copytree(os.path.join(out, "t090"), os.path.join(out, "t080"))
        s8 = json.load(open(os.path.join(out, "t080", "sample_info.json")))
        s8["voxels_sha1"] = "0" * 40
        json.dump(s8, open(os.path.join(out, "t080", "sample_info.json"), "w"))
        inv.main(["splice"] + base)
        sw = json.load(open(os.path.join(out, "sweep.json")))
        assert "t080" not in [r["tag"] for r in sw["rows"]] and [x["tag"] for x in sw["skipped"]] == ["t080"]
        try:
            inv.main(["splice"] + base + ["--tags", "t080"])
            assert False
        except SystemExit as e:
            assert e.code == 2
        # provenance: an rt mesh inside the prep (MESH=known_mesh) needs gs1_info.json of the prep's run
        T = json.load(open(os.path.join(rt, "transform.json")))
        T0 = dict(T)
        T["mesh"] = os.path.join(prep, "known_mesh.ply")
        json.dump(T, open(os.path.join(rt, "transform.json"), "w"))
        assert inv.provenance(prep, rt) and "gs1_info.json" in inv.provenance(prep, rt)[0]
        os.makedirs(os.path.join(d, "gs1"))
        gi = os.path.join(d, "gs1", "gs1_info.json")
        json.dump({"label_ply": os.path.join(d, "run", "export_beags", "label_1.ply")}, open(gi, "w"))
        assert inv.provenance(prep, rt) == []
        json.dump({"label_ply": os.path.join(d, "other_run", "export_beags", "label_1.ply")}, open(gi, "w"))
        assert len(inv.provenance(prep, rt)) == 1
        os.remove(gi)
        json.dump(T0, open(os.path.join(rt, "transform.json"), "w"))
        # provenance: an rt of another run is refused (exit 2), and run refuses a render dir of another source
        T = json.load(open(os.path.join(rt, "transform.json")))
        T["mesh"] = os.path.join(d, "other_run", "mesh", "label_1.ply")
        with open(os.path.join(rt, "transform.json"), "w") as f:
            json.dump(T, f)
        for cmd in (["src"], ["splice"]):
            try:
                inv.main(cmd + base)
                assert False
            except SystemExit as e:
                assert e.code == 2
        so.write_mesh_ply(os.path.join(out, "render", "voxels.ply"), co.grid_centres(src)[:5])
        try:
            inv.main(["run"] + base, backend=B)
            assert False
        except SystemExit as e:
            assert e.code == 2


if __name__ == "__main__":
    import time
    t = time.time()
    test_toy_end_to_end_with_fake_trellis()
    print(f"test_toy_end_to_end_with_fake_trellis: ok ({time.time() - t:.1f} s)", flush=True)
