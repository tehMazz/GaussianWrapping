#!/usr/bin/env python3
"""Benchmark (InpaintingPaper, 2026-09) layout for Omni-3DEdit on 360-USID / SPIn-NeRF test views.

Omni-3DEdit edits the views it is given (10 source views + 1 edited reference -> 10 edited views at
the *same* poses). The authors' 360-USID protocol (GitHub issue #2, reply by the first author,
2026-08-26): "360USID test views hold different camera poses with training views ... We first
reconstruct 3D using full training views and render from test camera poses to obtain unedited test
views as source views for Omni3DEdit. Then, with the given 10 source views, we select one close GT
view as reference view." We do the same, except that the reference is the benchmark's reference
(360-USID: the dataset's reference/ image; SPIn-NeRF: the shared LaMa reference), never a GT test
view, and it is the same for every chunk (their loader with one JSON). Layout under
``data/bench/<dataset>/<scene>/``:

    recon_train/{images/, sparse/0/}   training views only (with the object) -> graphdeco 3DGS
    recon_test/{images/, sparse/0/}    GT test cameras; the images are only there because the
                                       graphdeco loader opens them, the 3DGS never trains on them
    remove/<scene>/source_view/<stem>.png  reference photo (with object) + the 3DGS test-pose renders
    remove/<scene>/cond_view/<ref>.png     the reference image
    jsons/demo_remove_<scene>.json         [reference, test views in name order]; their loader
                                           chunks it as reference + 9, padding the last cyclically
    views.json                             stems, reference, sizes

    python adaptation/bench_prepare.py recon --dataset 360-USID --scene carton
    python adaptation/bench_prepare.py json  --dataset 360-USID --scene carton --renders <3dgs>/train/ours_30000/renders
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
IP = REPO.parent
G = Path("/leonardo_scratch/fast/IscrC_EditGS/opt/gaussian-splatting_official")
_spec = importlib.util.spec_from_file_location("colmap_loader", G / "scene" / "colmap_loader.py")  # no scene/__init__
_cl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cl)
read_extrinsics_binary, read_intrinsics_binary = _cl.read_extrinsics_binary, _cl.read_intrinsics_binary
read_points3D_binary = _cl.read_points3D_binary


def views(dataset: str, scene: str) -> dict:
    """Train/test image files, reference stem + image, COLMAP dir."""
    if dataset == "360-USID":
        src = IP / "data" / "360-USID" / scene
        train = sorted((src / "images").iterdir())
        test = sorted((src / "test_images").iterdir())
        refs = sorted((src / "reference").iterdir())
        assert len(refs) == 1 and len(train) == len(list((src / "object_masks").iterdir())) and test, f"{src} incomplete"
        ref_stem, ref_img = refs[0].stem, refs[0]
    else:
        src = IP / "data" / "SPIn-NeRF" / scene
        pngs = sorted((src / "images_4").glob("*.png"))
        assert len(pngs) == 100, f"{src}/images_4 has {len(pngs)} pngs"
        test, train = pngs[:40], pngs[40:]
        r = IP / "data" / "SPIn-NeRF_ref" / scene
        ref_stem, ref_img = Path((r / "stem.txt").read_text().strip()).stem, r / "image.png"
        assert ref_img.exists(), ref_img
    assert ref_stem in {p.stem for p in train}, f"reference {ref_stem} is not a training view"
    return {"src": src, "train": train, "test": test, "ref_stem": ref_stem, "ref_img": ref_img}


def write_sparse(dst: Path, src_sparse: Path, files: list[Path], size: tuple[int, int], colour_files: list[Path]) -> None:
    """COLMAP text model of just ``files`` (names = the file names), intrinsics as PINHOLE at ``size``."""
    (dst / "sparse/0").mkdir(parents=True)
    cams = read_intrinsics_binary(str(src_sparse / "cameras.bin"))
    imgs = {Path(e.name).stem: e for e in read_extrinsics_binary(str(src_sparse / "images.bin")).values()}
    W, H = size
    with open(dst / "sparse/0/cameras.txt", "w") as f:
        for cid, c in cams.items():
            if c.model == "PINHOLE":
                # 360-USID: the dataset intrinsics as shipped (949x533 model for 960x540 images; FoV-based
                # loaders such as graphdeco and AuraFusion360 use them the same way)
                f.write(f"{cid} PINHOLE {c.width} {c.height} {' '.join(f'{p:.10f}' for p in c.params)}\n")
                continue
            # SPIn-NeRF: SIMPLE_RADIAL at 4032x2268 -> PINHOLE at images_4 size, k1 dropped
            assert c.model in ("SIMPLE_RADIAL", "SIMPLE_PINHOLE"), c.model
            sx, sy = W / c.width, H / c.height
            fx = c.params[0] * sx
            fy = (c.params[1] if c.model == "PINHOLE" else c.params[0]) * sy
            f.write(f"{cid} PINHOLE {W} {H} {fx:.10f} {fy:.10f} {W / 2:.4f} {H / 2:.4f}\n")
    with open(dst / "sparse/0/images.txt", "w") as f:
        for p in files:
            e = imgs[p.stem]
            q, t = e.qvec, e.tvec
            f.write(f"{e.id} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {q[3]:.12f} {t[0]:.12f} {t[1]:.12f} {t[2]:.12f} "
                    f"{e.camera_id} {p.name}\n\n")
    xyz, rgb, _ = read_points3D_binary(str(src_sparse / "points3D.bin"))
    if rgb.max() > 0:
        for n in ("points3D.bin", "points3D.ply"):
            if (src_sparse / n).exists():
                (dst / "sparse/0" / n).symlink_to(src_sparse / n)
    else:
        # SPIn-NeRF's points3D.bin stores rgb = 0 for every point. graphdeco 3DGS initialised black on a black
        # background gets no gradient at all (colours clamp at 0, alpha gradients vanish) and learns nothing,
        # so the points get the mean colour of the pixels they project to in the (given) images.
        # (always from the training images, also for recon_test, whose ply is only needed by the loader)
        write_ply(dst / "sparse/0" / "points3D.ply", xyz, point_colours(xyz, colour_files, cams, imgs, size))


def point_colours(xyz, files, cams, imgs, size):
    W, H = size
    acc, cnt = np.zeros((len(xyz), 3)), np.zeros(len(xyz))
    for p in files:
        e = imgs[p.stem]
        c = cams[e.camera_id]
        f = c.params[0] * W / c.width
        pc = xyz @ _cl.qvec2rotmat(e.qvec).T + e.tvec
        z = pc[:, 2]
        u = np.round(f * pc[:, 0] / np.maximum(z, 1e-6) + W / 2).astype(int)
        v = np.round(f * pc[:, 1] / np.maximum(z, 1e-6) + H / 2).astype(int)
        ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        im = np.asarray(Image.open(p).convert("RGB"), np.float64)
        acc[ok] += im[v[ok], u[ok]]
        cnt[ok] += 1
    col = np.where(cnt[:, None] > 0, acc / np.maximum(cnt, 1)[:, None], 128.0)
    return col.round().clip(0, 255).astype(np.uint8)


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """The layout graphdeco's storePly writes (x y z nx ny nz red green blue)."""
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    a = np.zeros(len(xyz), dt)
    a["x"], a["y"], a["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    a["red"], a["green"], a["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\n"
            + "".join(f"property float {n}\n" for n in ("x", "y", "z", "nx", "ny", "nz"))
            + "".join(f"property uchar {n}\n" for n in ("red", "green", "blue")) + "end_header\n")
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(a.tobytes())


def recon(dataset: str, scene: str) -> None:
    v = views(dataset, scene)
    d = REPO / "data" / "bench" / dataset / scene
    if d.exists():
        shutil.rmtree(d)
    size = Image.open(v["train"][0]).size
    for part, files in (("recon_train", v["train"]), ("recon_test", v["test"])):
        (d / part / "images").mkdir(parents=True)
        for p in files:
            (d / part / "images" / p.name).symlink_to(p)
        write_sparse(d / part, v["src"] / "sparse" / "0", files, size, v["train"])
    (d / "views.json").write_text(json.dumps({
        "dataset": dataset, "scene": scene, "size": size, "reference": v["ref_stem"], "reference_image": str(v["ref_img"]),
        "train": [p.stem for p in v["train"]], "test": [p.stem for p in v["test"]]}, indent=1))
    print(f"{d}: {len(v['train'])} train, {len(v['test'])} test ({size[0]}x{size[1]}), reference {v['ref_stem']}")


def make_json(dataset: str, scene: str, renders: Path) -> None:
    v = views(dataset, scene)
    d = REPO / "data" / "bench" / dataset / scene
    meta = json.loads((d / "views.json").read_text())
    test = meta["test"]
    rend = sorted(renders.glob("*.png"))
    assert len(rend) == len(test), f"{len(rend)} renders for {len(test)} test views"
    src, cond = d / "remove" / scene / "source_view", d / "remove" / scene / "cond_view"
    for p in (src, cond):
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True)
    ref = v["ref_stem"]
    ref_photo = next(p for p in v["train"] if p.stem == ref)
    Image.open(ref_photo).convert("RGB").save(src / f"{ref}.png")
    Image.open(v["ref_img"]).convert("RGB").save(cond / f"{ref}.png")
    # graphdeco render.py writes <idx:05d>.png over the cameras sorted by image name = sorted test stems
    for i, stem in enumerate(test):
        os.symlink(renders.resolve() / f"{i:05d}.png", src / f"{stem}.png")
    order = [ref] + test
    rel = f"../remove/{scene}"
    pairs = [{"original_path": f"{rel}/source_view/{s}.png",
              "edited_path": f"{rel}/{'cond_view' if s == ref else 'source_view'}/{s}.png",
              "original_source_path": "", "success": True, "device_id": 0} for s in order]
    (d / "jsons").mkdir(exist_ok=True)
    (d / "jsons" / f"demo_remove_{scene}.json").write_text(json.dumps({
        "editing_type": "remove", "instruction": "", "scene_name": scene,
        "num_images": len(pairs), "successful_edits": len(pairs), "image_pairs": pairs}, indent=2))
    print(f"{scene}: reference {ref} + {len(test)} test-pose source renders, {-(-len(test) // 9)} chunks")


def make_json_refit(dataset: str, scene: str) -> None:
    """Variant ``omni3dedit_refit`` (ours, secondary): edit every *training* view (reference + 9 per chunk,
    as in the earlier mip360 adaptation), then compose + 3DGS refit + render the test cameras
    (bench_refit.py). Writes remove_refit/<scene>/{source_view,cond_view} and jsons_refit/."""
    v = views(dataset, scene)
    d = REPO / "data" / "bench" / dataset / scene
    src, cond = d / "remove_refit" / scene / "source_view", d / "remove_refit" / scene / "cond_view"
    for p in (src, cond):
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True)
    ref = v["ref_stem"]
    for p in v["train"]:
        os.symlink(p, src / f"{p.stem}{p.suffix}")
    Image.open(v["ref_img"]).convert("RGB").save(cond / f"{ref}.png")
    ext = {p.stem: p.suffix for p in v["train"]}
    order = [ref] + [p.stem for p in v["train"] if p.stem != ref]
    rel = f"../remove_refit/{scene}"
    pairs = [{"original_path": f"{rel}/source_view/{s}{ext[s]}",
              "edited_path": f"{rel}/cond_view/{s}.png" if s == ref else f"{rel}/source_view/{s}{ext[s]}",
              "original_source_path": "", "success": True, "device_id": 0} for s in order]
    (d / "jsons_refit").mkdir(exist_ok=True)
    (d / "jsons_refit" / f"demo_remove_{scene}.json").write_text(json.dumps({
        "editing_type": "remove", "instruction": "", "scene_name": scene,
        "num_images": len(pairs), "successful_edits": len(pairs), "image_pairs": pairs}, indent=2))
    print(f"{scene} (refit): reference {ref} + {len(order) - 1} training views, {-(-(len(order) - 1) // 9)} chunks")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["recon", "json", "json_refit"])
    p.add_argument("--dataset", required=True, choices=["360-USID", "SPIn-NeRF"])
    p.add_argument("--scene", required=True)
    p.add_argument("--renders", type=Path)
    a = p.parse_args()
    if a.what == "recon":
        recon(a.dataset, a.scene)
    elif a.what == "json":
        make_json(a.dataset, a.scene, a.renders)
    else:
        make_json_refit(a.dataset, a.scene)


if __name__ == "__main__":
    main()
