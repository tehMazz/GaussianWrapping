"""Shared helpers for the EditSplat adaptation (ours, not upstream).

- setup_editsplat(): puts the EditSplat root on sys.path and selects the rasterizer. By default the kernel-0 copy
  (diff_gaussian_rasterization_k0, built by adaptation/env.sh) is aliased as diff_gaussian_rasterization *before*
  any upstream module is imported, so upstream code renders our GW scene (3D filter baked in, trained with
  kernel_size 0) without the fixed 0.3 px^2 dilation of the Inria rasterizer. raster="inria" keeps upstream's.
- Inria 3DGS PLY reading, COLMAP split / camera extent exactly as upstream readColmapSceneInfo + getNerfppNorm,
  per-view masks, masked PSNR. These are pure numpy/torch-CPU so they run (and are unit-tested) on the login node.
"""
import importlib.util
import os
import sys

import numpy as np

ADAPT_DIR = os.path.dirname(os.path.abspath(__file__))
ES_ROOT = os.path.dirname(ADAPT_DIR)
BG_ROOT = os.path.dirname(ES_ROOT)

# kitchen defaults (all overridable on the command line of each script)
KITCHEN = dict(
    source="/leonardo_work/IscrC_EditGS/datasets/mip360/kitchen",
    images="images_4",
    ply=f"{BG_ROOT}/output/gw_beags/mip360_kitchen/export_beags/point_cloud.ply",
    labels=f"{BG_ROOT}/output/gw_beags/mip360_kitchen/beags/point_cloud/iteration_33000/labels.pt",
    label_ply=f"{BG_ROOT}/output/gw_beags/mip360_kitchen/export_beags/label_1.ply",
    mask_dir=f"{BG_ROOT}/Omni3DEdit/data/mip360/kitchen/masks",
    input_dir=f"{BG_ROOT}/output/editsplat/kitchen/input",
)
IMAGEREWARD_DIR = "/leonardo_work/IscrC_EditGS/weights/EditSplat/ImageReward"


def setup_editsplat(raster="k0"):
    """Make upstream EditSplat importable; alias the kernel-0 rasterizer unless raster == 'inria'."""
    if ES_ROOT not in sys.path:
        sys.path.insert(0, ES_ROOT)
    if ADAPT_DIR not in sys.path:
        sys.path.insert(0, ADAPT_DIR)
    if raster == "k0":
        if "diff_gaussian_rasterization" in sys.modules and \
                sys.modules["diff_gaussian_rasterization"].__name__ != "diff_gaussian_rasterization_k0":
            raise RuntimeError("diff_gaussian_rasterization was imported before setup_editsplat('k0')")
        import diff_gaussian_rasterization_k0
        sys.modules["diff_gaussian_rasterization"] = diff_gaussian_rasterization_k0
    elif raster != "inria":
        raise ValueError(f"raster must be k0 or inria, got {raster}")


def load_upstream_file(relpath, name):
    """Import one upstream file by path (no package __init__, so no CUDA extension import)."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ES_ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ PLY
def read_inria_ply(path):
    """Read a standard Inria 3DGS PLY into numpy arrays (raw, pre-activation values, as GaussianModel.load_ply)."""
    from plyfile import PlyData
    el = PlyData.read(path).elements[0]
    names = [p.name for p in el.properties]

    def stack(prefix):
        keys = sorted([n for n in names if n.startswith(prefix)], key=lambda x: int(x.split("_")[-1]))
        return np.stack([np.asarray(el[k], dtype=np.float32) for k in keys], axis=1)

    xyz = np.stack([np.asarray(el[k], dtype=np.float32) for k in ("x", "y", "z")], axis=1)
    f_dc = np.stack([np.asarray(el[f"f_dc_{i}"], dtype=np.float32) for i in range(3)], axis=1)
    f_rest = stack("f_rest_") if any(n.startswith("f_rest_") for n in names) else np.zeros((len(xyz), 0), np.float32)
    sh_degree = int(round(((f_rest.shape[1] + 3) / 3) ** 0.5 - 1))
    return dict(xyz=xyz, f_dc=f_dc, f_rest=f_rest, opacity=np.asarray(el["opacity"], dtype=np.float32)[:, None],
                scale=stack("scale_"), rot=stack("rot"), sh_degree=sh_degree)


# --------------------------------------------------------------------------------------------- COLMAP
def colmap_split(source, images="images_4", llffhold=8):
    """Sorted image names, train/test split and camera extent exactly as upstream readColmapSceneInfo(eval=True).

    Returns dict(names, train, test, extent, size=(W, H) of the first image on disk)."""
    cl = load_upstream_file("scene/colmap_loader.py", "es_colmap_loader")
    sp = os.path.join(source, "sparse/0")
    try:
        extr = cl.read_extrinsics_binary(os.path.join(sp, "images.bin"))
    except Exception:
        extr = cl.read_extrinsics_text(os.path.join(sp, "images.txt"))
    recs = sorted(((os.path.basename(e.name).split(".")[0], e) for e in extr.values()), key=lambda r: r[0])
    names = [n for n, _ in recs]
    train = [n for i, n in enumerate(names) if i % llffhold != 0]
    test = [n for i, n in enumerate(names) if i % llffhold == 0]
    # getNerfppNorm over the train cameras: camera centers C = -R^T t, radius = 1.1 * max |C - mean(C)|
    centers = np.stack([-cl.qvec2rotmat(e.qvec).T @ np.asarray(e.tvec) for n, e in recs if n in set(train)])
    extent = float(np.linalg.norm(centers - centers.mean(0, keepdims=True), axis=1).max() * 1.1)
    first = recs[0][1]
    img_path = os.path.join(source, images, os.path.basename(first.name))
    from PIL import Image
    with Image.open(img_path) as im:
        size = im.size
    return dict(names=names, train=train, test=test, extent=extent, size=size,
                files={n: os.path.basename(e.name) for n, e in recs})


# ---------------------------------------------------------------------------------------------- masks
def load_mask(mask_dir, name, size_wh):
    """Binary (H, W) bool mask for view `name` (<mask_dir>/<name>.png, >127), resized (nearest) to size_wh."""
    from PIL import Image
    path = os.path.join(mask_dir, f"{name}.png")
    with Image.open(path) as im:
        im = im.convert("L")
        if im.size != tuple(size_wh):
            im = im.resize(tuple(size_wh), Image.NEAREST)
        return np.asarray(im) > 127


def masked_psnr(a, b, mask=None):
    """PSNR between images a, b in [0, 1] (H, W, 3) or (3, H, W) numpy, over pixels where mask (H, W) is True."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape[0] == 3 and a.ndim == 3:
        a, b = a.transpose(1, 2, 0), b.transpose(1, 2, 0)
    d = (a - b) ** 2
    if mask is not None:
        if mask.sum() == 0:
            return None
        d = d[mask]
    mse = float(d.mean())
    return float("inf") if mse == 0 else float(-10.0 * np.log10(mse))


def pick_grid_views(test_names, mask_frac, n=6, min_frac=0.01):
    """n test views evenly spaced over those whose bulldozer mask covers > min_frac of the image (all if too few)."""
    cand = [v for v in test_names if mask_frac.get(v, 0.0) > min_frac]
    if len(cand) < n:
        cand = list(test_names)
    idx = np.linspace(0, len(cand) - 1, min(n, len(cand))).round().astype(int)
    return [cand[i] for i in sorted(set(idx.tolist()))]
