#!/usr/bin/env python
"""Real-data CPU checks of the 2b-invert arm (VoxHammer env, no GPU): `src` on the preps / rt dirs on disk
(usid_carton k1, 3dovs_blue_sofa k2, mip360_bonsai k1), the provenance refusal, and `splice` on a stand-in sample
(the existing VoxHammer decode of usid_carton k1 put in a t-tag dir as if `run` had made it). Outputs go to a temp dir.
    OMP_NUM_THREADS=1 python adaptation/tests/test_invert_complete_data.py   (~2-4 min; pytest also collects test_*)"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPT = os.path.dirname(HERE)
sys.path.insert(0, ADAPT)
import complete_object as co  # noqa: E402
import invert_complete as inv  # noqa: E402
import scene_object as so  # noqa: E402

BG = co.BG
SCENES = [("usid_carton", 1), ("3dovs_blue_sofa", 2), ("mip360_bonsai", 1)]
TMP = os.environ.get("TMPDIR") or None


def paths(name, k):
    return (os.path.join(BG, "output", "complete", name, f"k{k}", "prep"),
            os.path.join(BG, "output", "complete_voxhammer", name, f"k{k}", "rt"))


def run_src(d, name, k):
    prep, rt = paths(name, k)
    out = os.path.join(d, name, f"k{k}")
    inv.main(["src", "--out", out, "--prep", prep, "--rt", rt])
    return out, json.load(open(os.path.join(out, "src", "src_info.json")))


def test_src_on_disk():
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        for name, k in SCENES:
            out, si = run_src(d, name, k)
            print(f"  {name} k{k}: src {si['src']} (pull {si['pull']}, push {si['push']}, push-only {si['push_not_pull']}), rt "
                  f"{si['rt_voxels']}, src & rt {si['src_and_rt']}, rt guess {si['rt_guess']}, src within 2 of rt "
                  f"{si['src_within_2_of_rt']:.3f}, TRELLIS voxel = {si['trellis_voxel_in_our_voxels']} of ours, "
                  f"below table {si['src_below_table_dropped']}", flush=True)
            assert si["provenance"] == "ok" and si["src"] > 500 and si["n_rt_views"] == 150
            assert si["src_within_2_of_rt"] >= 0.9, "frames disagree: source voxels far from GW's mesh voxels"
            assert si["trellis_voxel_in_our_voxels"] >= 0.9
            pngs = inv.rt_pngs(os.path.join(out, "render"))
            assert len(pngs) == 150 and all(os.path.islink(p) for p in pngs)
            assert os.path.realpath(pngs[0]) == os.path.realpath(os.path.join(paths(name, k)[1], "render", "000.png"))
            src = inv.read_grid(os.path.join(out, "render", "voxels.ply"))
            assert int(src.sum()) == si["src"]
            # the features loader reads our voxels.ply into exactly these indices (extract_feature.py:102-103)
            V, _ = so.read_mesh_ply(os.path.join(out, "render", "voxels.ply"))
            idx = ((V.astype(np.float32) + 0.5) * 64).astype(np.int64)
            assert np.array_equal(co.keys_to_grid(idx), src)
            assert os.path.exists(os.path.join(out, "src", "src_preview.jpg"))
        # a doctored rt (mesh of another run) is refused before anything is written to render/
        name, k = SCENES[0]
        prep, rt = paths(name, k)
        rt2 = os.path.join(d, "rt_other")
        os.makedirs(os.path.join(rt2, "render"))
        for f in inv.rt_pngs(os.path.join(rt, "render")):
            os.symlink(f, os.path.join(rt2, "render", os.path.basename(f)))
        for f in ("transforms.json", "mesh.ply", "voxels.ply"):
            shutil.copyfile(os.path.join(rt, "render", f), os.path.join(rt2, "render", f))
        T = json.load(open(os.path.join(rt, "transform.json")))
        T["mesh"] = "output/gw_beags_meshocc/usid_carton/mesh/label_1.ply"
        json.dump(T, open(os.path.join(rt2, "transform.json"), "w"))
        out2 = os.path.join(d, "refused")
        try:
            inv.main(["src", "--out", out2, "--prep", prep, "--rt", rt2])
            assert False, "provenance not checked"
        except SystemExit as e:
            assert e.code == 2
        assert "provenance" in json.load(open(os.path.join(out2, "src", "src_info.json")))["error"]
        assert not os.path.exists(os.path.join(out2, "render"))


def test_provenance_known_mesh_rt_spinnerf():
    """spinnerf_7_v2 k1: its rt was built with MESH=known_mesh (transform.json mesh = the prep's known_mesh.ply), so
    the mesh is not under the model's run dir; the gs1 label PLY decides. src must not stop there."""
    prep, rt = paths("spinnerf_7_v2", 1)
    assert json.load(open(os.path.join(rt, "transform.json")))["mesh"].endswith("prep/known_mesh.ply")
    assert inv.provenance(prep, rt) == []
    for name, k in SCENES:
        assert inv.provenance(*paths(name, k)) == [], name
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        out, si = run_src(d, "spinnerf_7_v2", 1)
        print(f"  spinnerf_7_v2 k1: src {si['src']} ({si['src_rule']}: pull {si['pull']}, push {si['push']}), rt "
              f"{si['rt_voxels']}, src within 2 of rt {si['src_within_2_of_rt']:.3f}", flush=True)
        assert si["provenance"] == "ok" and si["src"] > 500


def test_splice_stand_in_carton():
    name, k = SCENES[0]
    prep, rt = paths(name, k)
    vh = os.path.join(BG, "output", "complete_voxhammer", name, f"k{k}", "edit")
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        out, si = run_src(d, name, k)
        sim = so.Similarity.load(os.path.join(rt, "transform.json"))
        gN, _ = so.load_decoded(os.path.join(vh, "output_gaussians.ply"), "voxhammer", sim)
        tg = os.path.join(out, "t070")
        os.makedirs(tg)
        so.write_gs_ply(os.path.join(tg, "gen_gs_N.ply"), gN)
        shutil.copyfile(os.path.join(vh, "slat_coords.npy"), os.path.join(tg, "slat_coords.npy"))
        coords = np.load(os.path.join(vh, "slat_coords.npy"))
        occ = co.keys_to_grid(coords[:, 1:])
        so.write_mesh_ply(os.path.join(tg, "occ_N.ply"), co.grid_centres(occ))
        inv.main(["splice", "--out", out, "--prep", prep, "--rt", rt, "--label", str(k), "--tags", "t070"])
        info = json.load(open(os.path.join(tg, "splice_info.json")))
        print("  splice stand-in:", {x: info[x] for x in ("trellis_decoded", "take_unknown", "take_notknown",
                                                          "merge_in_rows", "from_src_dropped", "parent_filter")})
        assert info["parent_filter"].startswith("ok")
        mi = np.load(os.path.join(tg, "merge_in", "gen_gs.npz"))
        assert set(mi.files) == {"xyz", "scale", "rotation", "opacity", "f_dc"} and len(mi["xyz"]) == info["merge_in_rows"]
        # nothing below the table, nothing decoded from a source voxel
        zN = sim.to_N(mi["xyz"])[:, 2]
        assert (zN >= si["params"]["table_clip_z_N"] - 1e-5).all()
        src = inv.read_grid(os.path.join(out, "src", "voxels_src_N.ply"))
        par, _ = co.parent_voxels(gN, coords)
        from_src = src[par[:, 0], par[:, 1], par[:, 2]]
        below = gN["xyz"][:, 2] < si["params"]["table_clip_z_N"]
        assert info["merge_in_rows"] == int((~from_src & ~below).sum()) and info["from_src_dropped"] == int(from_src.sum())
        assert 0 < info["take_unknown"] <= info["take_notknown"] <= info["merge_in_rows"]
        ours = so.read_gs_ply(os.path.join(os.path.dirname(json.load(open(os.path.join(prep, "object.json")))
                                                           ["stats"]["model"]), "export_beags", f"label_{k}.ply"))
        seen = co.load_seen_k(prep, k, so.gs_len(ours))
        obj = so.read_gs_ply(os.path.join(tg, "object_inv.ply"))
        nk = int((~seen["closure"]).sum())
        assert len(obj["xyz"]) == nk + info["take_unknown"]
        for key in ours:
            assert np.array_equal(obj[key][:nk, :ours[key].shape[1]], ours[key][~seen["closure"]]), key
        sw = json.load(open(os.path.join(out, "sweep.json")))
        assert [r["tag"] for r in sw["rows"]] == ["t070"]
        assert os.path.exists(os.path.join(out, "sweep_preview.jpg")) and os.path.exists(os.path.join(tg, "splice_preview.jpg"))
        keep = os.environ.get("INVERT_KEEP")
        if keep:  # INVERT_KEEP=<dir>: keep the stand-in outputs (GW-env smoke of completion_gs.select_generated)
            shutil.copytree(out, keep, symlinks=True, dirs_exist_ok=True)


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"{name}: ok ({time.time() - t:.1f} s)", flush=True)
