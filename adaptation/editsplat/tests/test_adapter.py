"""CPU unit tests of the EditSplat kitchen adapter (ours). Login node, EditSplat env:
    cd /leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap/EditSplat
    /leonardo_work/IscrC_EditGS/envs_inpaint/editsplat/bin/python -m pytest -q adaptation/tests/test_adapter.py
The tests marked 'kitchen' read the real dataset / prepared input (skipped when missing).
"""
import os
import re
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import es_common as C  # noqa: E402
import prepare_kitchen as P  # noqa: E402


def write_ply(path, n, sh_degree=3, seed=0, rows=None):
    """Random Inria PLY with n Gaussians (only the rows `rows` written, if given)."""
    from plyfile import PlyData, PlyElement
    rng = np.random.default_rng(seed)
    n_rest = 3 * ((sh_degree + 1) ** 2 - 1)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(n_rest)] + \
        ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = rng.standard_normal((n, len(names))).astype(np.float32)
    if rows is not None:
        data = data[rows]
    el = np.empty(len(data), dtype=[(k, "f4") for k in names])
    for i, k in enumerate(names):
        el[k] = data[:, i]
    PlyData([PlyElement.describe(el, "vertex")]).write(path)
    return {k: data[:, i] for i, k in enumerate(names)}


def test_read_ply_matches_upstream_layout(tmp_path):
    raw = write_ply(str(tmp_path / "g.ply"), 50)
    g = C.read_inria_ply(str(tmp_path / "g.ply"))
    assert g["sh_degree"] == 3 and g["f_rest"].shape == (50, 45) and g["rot"].shape == (50, 4)
    np.testing.assert_array_equal(g["f_rest"][:, 10], raw["f_rest_10"])   # numeric (not lexicographic) order
    np.testing.assert_array_equal(g["scale"][:, 2], raw["scale_2"])


def test_build_capture_tuple(tmp_path):
    import torch
    write_ply(str(tmp_path / "g.ply"), 40)
    g = C.read_inria_ply(str(tmp_path / "g.ply"))
    cap = P.build_capture(g, spatial_lr_scale=4.2)
    assert len(cap) == 12
    sh, xyz, f_dc, f_rest, scaling, rotation, opacity, max_r, acc, denom, opt_sd, lr_scale = cap
    assert sh == 3 and lr_scale == 4.2
    assert xyz.shape == (40, 3) and f_dc.shape == (40, 1, 3) and f_rest.shape == (40, 15, 3)
    assert scaling.shape == (40, 3) and rotation.shape == (40, 4) and opacity.shape == (40, 1)
    assert max_r.shape == (40,) and acc.shape == (40, 1) and denom.shape == (40, 1)
    for p in (xyz, f_dc, f_rest, scaling, rotation, opacity):
        assert isinstance(p, torch.nn.Parameter) and p.is_leaf and p.requires_grad and p.is_contiguous()
    # same SH layout as upstream GaussianModel.load_ply: (N, 45) -> reshape (N, 3, 15) -> transpose(1, 2)
    ref = g["f_rest"].reshape(40, 3, 15).transpose(0, 2, 1)
    np.testing.assert_array_equal(f_rest.detach().numpy(), ref)
    np.testing.assert_array_equal(f_dc.detach().numpy()[:, 0], g["f_dc"])
    # optimizer param groups in upstream training_setup order, xyz lr scaled by spatial_lr_scale
    names = [pg["name"] for pg in opt_sd["param_groups"]]
    src = open(os.path.join(C.ES_ROOT, "scene/gaussian_model.py")).read()
    body = src[src.index("def training_setup"):src.index("def update_learning_rate")]
    assert names == re.findall(r'"name": "(\w+)"', body) == ["xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"]
    assert abs(opt_sd["param_groups"][0]["lr"] - 0.00016 * 4.2) < 1e-12
    assert opt_sd["state"] == {}
    # round trip through torch.save, as run_bea.py loads it (map_location there is cuda; cpu here)
    torch.save((cap, 30000), tmp_path / "c.pth")
    cap2, it = torch.load(tmp_path / "c.pth", map_location="cpu")
    assert it == 30000 and isinstance(cap2[1], torch.nn.Parameter) and torch.equal(cap2[1], xyz)


def test_align_labels(tmp_path):
    import torch
    write_ply(str(tmp_path / "g.ply"), 30)
    g = C.read_inria_ply(str(tmp_path / "g.ply"))
    lab = torch.tensor([0, 1, 1] * 10)
    torch.save(lab, tmp_path / "labels.pt")
    write_ply(str(tmp_path / "l1.ply"), 30, rows=lab.numpy() == 1)          # = export_3dgs_ply --split_labels
    labels, check = P.align_labels(str(tmp_path / "labels.pt"), 30, str(tmp_path / "l1.ply"), g["xyz"])
    assert labels.dtype == np.int8 and labels.sum() == 20 and check["same_order_xyz"]
    write_ply(str(tmp_path / "l1_bad.ply"), 30, rows=lab.numpy() == 0)
    with pytest.raises(AssertionError):
        P.align_labels(str(tmp_path / "labels.pt"), 30, str(tmp_path / "l1_bad.ply"), g["xyz"])
    with pytest.raises(AssertionError):
        P.align_labels(str(tmp_path / "labels.pt"), 31, None, g["xyz"])


def test_masks_psnr_grid(tmp_path):
    from PIL import Image
    m = np.zeros((10, 16), np.uint8)
    m[2:5, 3:9] = 255
    Image.fromarray(m).save(tmp_path / "V1.png")
    full = C.load_mask(str(tmp_path), "V1", (16, 10))
    assert full.shape == (10, 16) and full.sum() == 18
    half = C.load_mask(str(tmp_path), "V1", (8, 5))
    assert half.shape == (5, 8)
    a = np.zeros((10, 16, 3))
    b = a.copy()
    b[full] = 0.1                       # change only inside the mask
    assert C.masked_psnr(a, b, ~full) == float("inf")
    assert abs(C.masked_psnr(a, b, full) - 20.0) < 1e-9
    assert C.masked_psnr(a.transpose(2, 0, 1), b.transpose(2, 0, 1), full) == C.masked_psnr(a, b, full)
    assert C.masked_psnr(a, b, np.zeros_like(full)) is None
    names = [f"V{i}" for i in range(10)]
    frac = {n: (0.2 if i % 2 else 0.0) for i, n in enumerate(names)}
    v = C.pick_grid_views(names, frac, n=3)
    assert len(v) == 3 and all(frac[x] > 0 for x in v)
    assert len(C.pick_grid_views(names, {}, n=6)) == 6


KITCHEN_OK = os.path.isdir(os.path.join(C.KITCHEN["source"], "sparse/0"))


@pytest.mark.skipif(not KITCHEN_OK, reason="kitchen dataset missing")
def test_colmap_split_matches_upstream():
    """Our split / extent (pure numpy) == upstream readColmapSceneInfo + getNerfppNorm on the real kitchen."""
    split = C.colmap_split(C.KITCHEN["source"], C.KITCHEN["images"])
    assert len(split["names"]) == 279 and len(split["test"]) == 35 and len(split["train"]) == 244
    assert split["size"] == (779, 520)
    try:
        C.setup_editsplat("k0")
        from scene.dataset_readers import getNerfppNorm, readColmapCameras
        from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    except Exception as e:  # CUDA extensions not importable here
        pytest.skip(f"upstream scene package not importable: {e}")
    sp = os.path.join(C.KITCHEN["source"], "sparse/0")
    infos = readColmapCameras(read_extrinsics_binary(f"{sp}/images.bin"), read_intrinsics_binary(f"{sp}/cameras.bin"),
                              os.path.join(C.KITCHEN["source"], C.KITCHEN["images"]))
    infos = sorted(infos, key=lambda x: x.image_name)
    train = [c for i, c in enumerate(infos) if i % 8 != 0]
    assert [c.image_name for c in train] == split["train"]
    assert abs(getNerfppNorm(train)["radius"] - split["extent"]) < 1e-6


INPUT_OK = os.path.exists(os.path.join(C.KITCHEN["input_dir"], "conversion_info.json"))


@pytest.mark.skipif(not INPUT_OK, reason="run prepare_kitchen.py first")
def test_prepared_kitchen_input():
    import json
    import torch
    d = C.KITCHEN["input_dir"]
    info = json.load(open(os.path.join(d, "conversion_info.json")))
    assert info["n_gaussians"] == 712624 and info["label_counts"] == {"0": 523277, "1": 189347}
    assert info["label_check"]["same_order_xyz"]
    lab = np.load(os.path.join(d, "labels.npy"))
    assert lab.shape == (712624,) and int((lab == 1).sum()) == 189347
    views = json.load(open(os.path.join(d, "views.json")))
    assert len(views["grid_views"]) >= 5 and set(views["grid_views"]) <= set(views["test"])
    assert os.path.realpath(os.path.join(d, "scene", "images_4")) == os.path.join(C.KITCHEN["source"], "images_4")
    cap, it = torch.load(os.path.join(d, "chkpnt30000.pth"), map_location="cpu")
    assert it == 30000 and cap[1].shape == (712624, 3) and cap[3].shape == (712624, 15, 3)
    g = C.read_inria_ply(C.KITCHEN["ply"])
    np.testing.assert_array_equal(cap[1].detach().numpy(), g["xyz"])
    np.testing.assert_array_equal(cap[6].detach().numpy(), g["opacity"])
    assert abs(cap[11] - views["extent"]) < 1e-9


def test_render_eval_helpers(tmp_path):
    import render_eval as R
    rows = [[np.full((52, 78, 3), 40 * j, np.uint8) for j in range(4)] for _ in range(5)]
    g = R.make_grid(rows, ["original", "edited", "label_1 original", "label_1 edited"], [f"V{i}" for i in range(5)])
    assert g.size[0] > 4 * 39 and g.size[1] > 5 * 26
    orig = np.array([[0, 0, 0], [1, 0, 0], [5, 5, 5]], np.float32)
    lab, d = R.nn_labels(orig, np.array([0, 1, 1], np.int8), np.array([[0, 0, 0], [1.1, 0, 0], [4.9, 5, 5]], np.float32))
    assert lab.tolist() == [0, 1, 1] and d[0] == 0
    out = R.finite({"a": float("inf"), "b": [1.0, float("nan")], "c": "x"})
    assert out == {"a": "inf", "b": [1.0, None], "c": "x"}
    os.makedirs(tmp_path / "profile")
    (tmp_path / "profile" / "edit.time").write_text("\tMaximum resident set size (kbytes): 2097152\n"
                                                     "\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02.03\n")
    (tmp_path / "profile" / "edit.gpu").write_text("100\n35000\n2000\n")
    p = R.read_profile(str(tmp_path))
    assert p == {"edit_peak_rss_gib": 2.0, "edit_wall": "1:02.03", "edit_peak_gpu_mib_nvidia_smi": 35000.0}


@pytest.mark.skipif(not KITCHEN_OK or os.environ.get("HF_HUB_OFFLINE") != "1", reason="needs kitchen + offline HF cache")
def test_clip_scores_offline_cpu():
    """CLIP ViT-L/14 metric loads from the offline cache; identical orig/edit -> direction is ~0 / undefined."""
    import render_eval as R
    from PIL import Image
    src = os.path.join(C.KITCHEN["source"], "images_4")
    ims = [np.asarray(Image.open(os.path.join(src, f)).convert("RGB")) for f in ("DSCF0656.JPG", "DSCF0712.JPG")]
    flip = [x[:, ::-1].copy() for x in ims]
    c = R.clip_scores(ims, flip, *R.CAPTIONS["object"], "openai/clip-vit-large-patch14", "cpu")
    assert -1 <= c["direction_similarity"] <= 1 and len(c["per_view_direction"]) == 2
    assert 0.1 < c["original_target_similarity"] < 0.5
