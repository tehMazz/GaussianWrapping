"""GenIA arm of the gen7 study (Meta GenIA: SAM 3D Objects + map-anything + test-time alignment, posed by OUR cameras):
prep views -> GenIA's mvcustom unit -> Gaussians in the scene's world frame (no registration).

    python gaussian_wrapping/completion/genia_complete.py prepare --prep <prep> --out <run dir> [--kind p1|p2|p2photo|p3|p3d]
    python gaussian_wrapping/completion/genia_complete.py run     --out <object dir> --runs genia_p1 genia_p2 ..  (GenIA env, GPU)
    python gaussian_wrapping/completion/genia_complete.py export  --out <run dir> [--prep <prep>]

<run dir> = output/completion/complete_gen7/<NAME>/k<k>/genia_<kind>; --kind defaults to the dir name's suffix.

Kinds (the three gen7 philosophies):
    p1       photos + the object's VISIBLE mask (vis_<i>.png); nothing of ours but the cameras
    p2       our GW render of the object alone (render_<i>.png) on white, mask = its alpha
    p2photo  fallback of p2: the render pasted over the photo (object pixels ours, the rest the photo), mask = alpha
    p3d      p2 + our depth: the object-alone GW depth (rdepth_<i>.npy) replaces map-anything's depth / point map
             inside the mask, right after GenIA's preprocessing (SAM 3D's point-map conditioning, the pose refit and
             every depth loss then read OUR geometry)
    p3       p2 + INVERSION of our partial shape into SAM 3D's shape latent (p3_inject below); --p3_depth adds p3d's
             depth on top (genia.json "depth": true). A run dir with another name takes --kind (genia_p3s: --kind p3
             --p3_release 0.5)

prepare (CPU, numpy + PIL + scipy for p3):
    <run>/inputs/rgbs/%05d.png           RGB uint8, never masked
    <run>/inputs/segmentations/%05d.png  L uint8, 0 background / 1 object
    <run>/inputs/poses.json              {"cameras": [{"frame": j, "view": j, "c2w": 4x4 OpenCV cam->world, "K": 3x3
                                         pixels at the rgbs size}]} in the NORMALISED world (below)
    <run>/inputs/depths/%05d.npy         object-alone depth at the rgbs size, normalised units, 0 = empty (p3 / p3d read
                                         it; every kind uses it for the map-anything depth diagnostic)
    <run>/inputs/p3/known.npz            p3 only: our knowledge on the prep 128^3 cube, known (observed voxels), veto
                                         (proven empty: completion/union.py union_veto), observed xyz (world), frame
    <run>/genia.json, <run>/genia_inputs.jpg
  Views: every prep view is RE-AIMED at the object (rotation-only homography, as lsrm_complete.py): same eye, optical
  axis through the middle of the object's silhouette (rgba alpha | the mask), roll kept, square --res px image (518 =
  what map-anything and every GenIA block work at, so GenIA resamples nothing), centred principal point, ONE shared
  fov = the widest half extent of any silhouette x --fov_margin (at least --min_fov). Why not a crop window of the photo: GenIA resizes every image to 518 px on the long
  side, where the object would keep 4-20% of the pixels, and a window cut around the object has its principal point
  far from the image centre, which map-anything's intrinsics conditioning does not follow (first smoke: predicted
  focal 530 px for a true 636, GenIA's 10% assert). Photo pixels beyond the original image are white. The depth is
  re-expressed along the new optical axis. --no_reaim keeps the original frames.
  Normalisation (GenIA's near plane is 0.1 and some thresholds are absolute; its tested cameras sit ~0.45-1.1 units
  from the origin): x_genia = s * (x_world - c), c = mean camera position, s = 1 / median camera-to-object-centre
  distance. No rotation. genia.json "normalisation" = {centre: c, scale: s}.
run (GenIA env, one process for every run of an object: SAM 3D and map-anything load once; a run that raises
    leaves <run>/FAILED.txt and the others go on, but a CUDA fault ends the process, exit code 3):
    the recipe of the GenIA clone's leonardo/gen_object.py (mv_static, mvcustom, map-anything conditioned on our
    cameras, per-frame appearance pass, low-RGB first pose refinement) on <run>/inputs -> <run>/run (GenIA's tree),
    <run>/gen/gaussians.npz (normalised world, activated) and gen/timing.json. A warm-up run on the first unit.
export (CPU): gen/gaussians.npz -> <run>/gen_gs.npz in OUR world (xyz / s + c, scale / s, rotation untouched),
    genia.json gets seconds / peak GPU / counts / the placement check, <run>/genia_check.jpg (and p3_voxels.jpg); the
    leftovers go (GenIA's PLYs, ~190 MB per run: run/ keeps config.yaml, final/poses.json, final/timing.json).

P3, what enters SAM 3D (p3_inject, called after GenIA's first pose refinement, when SAM 3D's own shape and its
world pose exist):
  1. world_from_local: the Sim(3) GenIA uses to place SAM 3D's shape cube [-0.5, 0.5]^3 in the world (the same
     helper its world.ply export uses). Our knowledge is mapped INTO that cube, so SAM 3D keeps its own canonical
     frame and the result sits on our object by construction.
  2. 64^3 voxel classes in that cube: occ (holds an observed voxel centre / observed Gaussian of ours), empty (prep
     veto: in front of our depth, outside the visual hull, another object), unknown (the rest: SAM 3D decides).
  3. masked decoder inversion (GenIA's shape_inversion.invert_decoder with a mask): start from SAM 3D's own latent
     z_sam, Adam on z so that ss_decoder(z) is occupied on occ and empty on empty, unknown voxels not in the loss,
     its VAE-prior moment penalty kept, z held near z_sam in the latent cells we know nothing about -> z_inv.
  4. inpainting with a mask: SAM 3D's shape ODE runs again from the SAME noise on all views; while t < --p3_release
     the latent cells we know (any occ voxel, or >= 75% known voxels) are put on the path (1 - t) noise + t z_inv,
     the others are denoised freely from pure noise; after that every cell is free. Default 0.9 = every Euler step
     but the last one. 0.5 (SDEdit of strength 0.5 on our cells, run genia_p3s) was measured on the pig: SAM 3D then
     drifts back to its own surface (40% of our voxels kept, 34% for SAM 3D alone), so the unseen side is the one
     of p2 and ours is only pasted on by step 5.
  5. hard merge: decoded occupancy minus `empty`, plus `occ`; components that do not touch ours are dropped. These
     voxels go to state.gt_canonical_shape_coords: GenIA's own GT-shape entry (appearance_init_2 resets the canonical
     grid to them, its reset_shape_to_gt), then texture generation, fine-tuning and the last pose refinement run on
     that grid. The pose is not touched.
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # frame.py, union.py: gaussian_wrapping/ stays off the path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from frame import ObjectFrame, load_grids, lookup, splat, voxel_centres

KINDS = {  # kind -> (rgb, mask, depth, inversion)
    "p1": ("photo", "vis", False, False),
    "p2": ("render_white", "alpha", False, False),
    "p2photo": ("render_photo", "alpha", False, False),
    "p3d": ("render_white", "alpha", True, False),
    "p3": ("render_white", "alpha", False, True),
}
UNIT = "inputs"                       # GenIA's unit dir inside a run dir (dataset.scene_name)
GENIA_ROOT = os.environ.get("GENIA_ROOT", "/leonardo_work/IscrC_GH-3DGS/gabri/repos/GenIA")

RECIPE = [  # leonardo/gen_object.py of the GenIA clone, verbatim: demo/run_demo.py multiview on the capture's cameras
    "+experiment=mv_static", "dataset=mvcustom", "pipeline=mv_ours", "processing=map_anything",
    "processing.resume_from_cache=false", "output.save_cache=false", "shape_init.shape_cache_dir=null",
    "output.suppress_intermediate_renders=true", "output.suppress_intermediate_metrics=true",
    "appearance_init=perframe", "global_pose_refine@global_pose_refine_1=low_rgb",
    "processing.camera_poses_source=gt", "processing.condition_recon_model_on_gt_poses=true",
    "output.save_compressed_ply=false", "output.save_output_mesh=false", "output.save_colmap=false",
    "output.save_tracks_2d=false", "output.save_tracks_3d=false", "output.save_viz_tracks_2d=false",
    "output.save_viz_tracks_3d=false", "output.save_viz_orbit=false", "output.save_viz_world_space=false",
    "output.save_synth_nvs=false", "output.save_output_renders=false", "output.save_renders=false",
    "output.save_metrics=false",
]
WARMUP = [  # every block at a few steps: lazily loaded models and kernels, untimed
    "shape_init.inference_steps=4", "pose_init.inference_steps=4", "appearance_init.inference_steps=4",
    "appearance_init_2.inference_steps=4", "global_pose_refine_1.num_iterations=4",
    "global_pose_refine_2.num_iterations=4", "finetuning.num_iterations=4", "finetuning.losses.num_iterations=4",
    "finetuning.lr_warmup_steps=0", "appearance_init.rendering_guidance_losses.num_iterations=4",
    "appearance_init_2.rendering_guidance_losses.num_iterations=4",
]
GS_KEYS = ("xyz", "scale", "rotation", "opacity", "f_dc")


# ---------------------------------------------------------------- geometry (numpy only, tested on the CPU)

def normalisation(c2w, centre):
    """{centre c, scale s}: x_genia = s * (x_world - c); c = mean camera position, s = 1 / median camera-to-object
    distance (the object centre lands ~1 unit from the cameras)."""
    pos = np.asarray(c2w, np.float64)[:, :3, 3]
    d = np.linalg.norm(pos - np.asarray(centre, np.float64), axis=1)
    return {"centre": pos.mean(0).tolist(), "scale": float(1.0 / np.median(d))}


def to_genia(x, norm):
    return norm["scale"] * (np.asarray(x, np.float64) - np.asarray(norm["centre"], np.float64))


def to_world(x, norm):
    return np.asarray(x, np.float64) / norm["scale"] + np.asarray(norm["centre"], np.float64)


def normalise_c2w(c2w, norm):
    """(n, 4, 4) OpenCV c2w, world -> the normalised world: rotations kept, camera positions moved."""
    out = np.array(c2w, np.float64)
    out[:, :3, 3] = to_genia(out[:, :3, 3], norm)
    return out


def denormalise_gaussians(g, norm):
    """Gaussians of the normalised world (xyz, scale activated, rotation wxyz, opacity, f_dc) -> our world:
    xyz / s + c, scale / s; rotation, opacity and colour are untouched (a similarity without rotation)."""
    out = {k: np.asarray(g[k]) for k in GS_KEYS}
    out["xyz"] = to_world(out["xyz"], norm)
    out["scale"] = np.asarray(out["scale"], np.float64) / norm["scale"]
    return out


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def reaim_c2w(c2w, centre):
    """OpenCV c2w with the same eye, its z axis through `centre` and the roll kept (x = the old x, made orthogonal)."""
    c2w = np.asarray(c2w, np.float64)
    z = _unit(np.asarray(centre, np.float64) - c2w[:3, 3])
    x = _unit(c2w[:3, 0] - (c2w[:3, 0] @ z) * z)
    out = np.eye(4)
    out[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    out[:3, 3] = c2w[:3, 3]
    return out


def pixel_dirs(K, W, H):
    """(H, W, 3) camera-space ray directions with z = 1; pixel (row i, col j) is centred at (j + 0.5, i + 0.5)."""
    K = np.asarray(K, np.float64)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)


def aim_views(masks, c2w, K, centre, margin):
    """Re-aimed cameras and the shared fov from the silhouettes themselves: each view looks along the middle of its
    mask's angular bounding box (same eye, roll kept; an empty mask looks at `centre`), and tan(fov / 2) = the largest
    half extent of any mask about its axis x margin. -> (n, 4, 4) c2w, tan_half."""
    out, half = [], 0.0
    for m, cam, k in zip(masks, np.asarray(c2w, np.float64), K):
        new = reaim_c2w(cam, centre)
        if m.any():
            H, W = m.shape
            rays = pixel_dirs(k, W, H)[m] @ cam[:3, :3].T                 # world directions of the mask pixels
            for _ in range(4):                                            # the box's middle moves a little with the axis
                d = rays @ new[:3, :3]
                xy = d[:, :2] / d[:, 2:3]
                mid = (xy.min(0) + xy.max(0)) / 2
                new = reaim_c2w(cam, cam[:3, 3] + new[:3, :3] @ np.array([mid[0], mid[1], 1.0]))
            d = rays @ new[:3, :3]
            half = max(half, float(np.abs(d[:, :2] / d[:, 2:3]).max()))
        out.append(new)
    assert half > 0, "every mask is empty"
    return np.stack(out), half * margin


def virtual_K(tan_half, res):
    f = res / (2.0 * tan_half)
    return np.array([[f, 0.0, res / 2.0], [0.0, f, res / 2.0], [0.0, 0.0, 1.0]])


def warp_coords(c2w_old, K_old, c2w_new, K_new, res):
    """For every pixel of the re-aimed res x res view (same eye): (rows, cols) index coordinates in the old image and
    z_ratio = the old camera's z per unit of the new camera's z along that pixel's ray (z_new = z_old / z_ratio)."""
    d = pixel_dirs(K_new, res, res) @ (np.asarray(c2w_old, np.float64)[:3, :3].T @ np.asarray(c2w_new, np.float64)[:3, :3]).T
    z = d[..., 2]
    zs = np.where(z > 1e-8, z, 1.0)
    K_old = np.asarray(K_old, np.float64)
    cols = np.where(z > 1e-8, d[..., 0] / zs * K_old[0, 0] + K_old[0, 2] - 0.5, -10.0)
    rows = np.where(z > 1e-8, d[..., 1] / zs * K_old[1, 1] + K_old[1, 2] - 0.5, -10.0)
    return rows, cols, z


def sample(img, rows, cols, order, fill):
    """img (H, W) or (H, W, C) at index coordinates (rows, cols); order 1 = bilinear, 0 = nearest; `fill` outside."""
    from scipy.ndimage import map_coordinates
    img = np.asarray(img)
    chans = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    out = [map_coordinates(c.astype(np.float64), [rows, cols], order=order, mode="constant", cval=float(fill))
           for c in chans]
    H, W = img.shape[:2]
    inside = (rows > -0.5) & (rows < H - 0.5) & (cols > -0.5) & (cols < W - 0.5)
    out = [np.where(inside, o, float(fill)) for o in out]
    return (out[0] if img.ndim == 2 else np.stack(out, -1)), inside


def project(X, c2w, K):
    """(N, 3) world -> (N, 2) pixel coords (K's convention) and camera z."""
    w2c = np.linalg.inv(np.asarray(c2w, np.float64))
    cam = np.asarray(X, np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    zc = np.where(np.abs(z) > 1e-9, z, 1e-9)
    K = np.asarray(K, np.float64)
    return np.stack([cam[:, 0] / zc * K[0, 0] + K[0, 2], cam[:, 1] / zc * K[1, 1] + K[1, 2]], 1), z


def p3_voxel_classes(world_from_local, norm, frame, known, veto, observed_world, res=64):
    """Our knowledge in SAM 3D's shape cube. world_from_local: 4x4, cube [-0.5, 0.5]^3 -> the NORMALISED world;
    frame: ObjectFrame of the prep cube; known / veto: prep bool grids; observed_world: (N, 3) our observed
    Gaussian centres, world. -> occ, empty (res^3 bool, voxel (i, j, k) centred at (idx + 0.5) / res - 0.5, as
    SAM 3D's sparse structure) and the fraction of our points that fall inside the cube."""
    M = np.asarray(world_from_local, np.float64)
    A_inv = np.linalg.inv(M[:3, :3])
    pts = frame.to_world(voxel_centres(known.shape[0])[known.reshape(-1)])
    if observed_world is not None and len(observed_world):
        pts = np.concatenate([pts, np.asarray(observed_world, np.float64)])
    local = (to_genia(pts, norm) - M[:3, 3]) @ A_inv.T
    inside = np.all(np.abs(local) < 0.5, axis=1)
    occ = splat(local, res) > 0
    centres_world = to_world(voxel_centres(res) @ M[:3, :3].T + M[:3, 3], norm)
    empty = lookup(veto, frame.to_obj(centres_world), outside=False).reshape((res,) * 3) & ~occ
    return occ, empty, float(inside.mean()) if len(inside) else 0.0


def known_cells(occ, empty, min_known=0.75, cell=4):
    """Latent cells (res / cell)^3 SAM 3D may not invent: any occ voxel, or >= min_known of the voxels known."""
    r = occ.shape[0] // cell

    def pool(g):
        return g.reshape(r, cell, r, cell, r, cell).sum((1, 3, 5))
    return (pool(occ) > 0) | (pool(occ | empty) >= min_known * cell ** 3)


def attached(final, anchor, reach=2, min_frac=0.05):
    """voxels of `final` in 26-connected components that come within `reach` voxels of an `anchor` voxel, or hold at
    least min_frac of all voxels (a large part cut off by a one-voxel gap is not a floater). No anchor: everything."""
    from scipy.ndimage import binary_dilation, label
    if not anchor.any():
        return final.copy()
    cube = np.ones((3, 3, 3), bool)
    comp, n = label(final, structure=cube)
    near = binary_dilation(anchor, structure=cube, iterations=reach) if reach > 0 else anchor
    keep = set(np.unique(comp[near & final]).tolist())
    size = np.bincount(comp.reshape(-1), minlength=n + 1)
    keep |= set(np.nonzero(size >= min_frac * final.sum())[0].tolist())
    keep.discard(0)
    return np.isin(comp, sorted(keep))


# ---------------------------------------------------------------- figures

def _font(size):
    for p in ("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def titled_grid(cells, col_titles, row_titles=None, cell=(256, 192)):
    """cells[r][c] uint8 (H, W, 3) -> PIL image, a title over every column and a label left of every row."""
    cw, ch = cell
    f = _font(max(11, cw // 20))
    hh, lw = max(22, cw // 9), (cw * 3 // 5 if row_titles else 0)
    out = Image.new("RGB", (lw + cw * len(col_titles), hh + ch * len(cells)), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for c, t in enumerate(col_titles):
        d.text((lw + c * cw + 4, 4), t, fill=(0, 0, 0), font=f)
    for r, row in enumerate(cells):
        if row_titles:
            for k, line in enumerate(row_titles[r].split("\n")):
                d.text((4, hh + r * ch + 4 + k * (cw // 14)), line, fill=(0, 0, 0), font=f)
        for c, im in enumerate(row):
            out.paste(Image.fromarray(im).convert("RGB").resize((cw, ch)), (lw + c * cw, hh + r * ch))
    return out


def depth_colour(d):
    """(H, W) depth, 0 = empty -> uint8 (H, W, 3): near bright, far dark, empty white."""
    out = np.full(d.shape + (3,), 255, np.uint8)
    m = d > 0
    if m.any():
        lo, hi = np.percentile(d[m], [1, 99])
        v = 1 - np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1)
        out[m] = (np.stack([60 + 180 * v, 80 + 150 * v, 200 - 120 * v], -1)[m]).astype(np.uint8)
    return out


def voxel_views(layers, size=200):
    """layers: [(title, res^3 bool, rgb)] -> titled grid, rows = the three axis projections (nearest voxel shaded by
    depth along the viewing axis)."""
    rows = []
    axes = [("seen along x\n(y right, z up)", 0), ("seen along y\n(x right, z up)", 1), ("seen along z\n(x right, y up)", 2)]
    for _, ax in axes:
        row = []
        for _, g, col in layers:
            tile = np.full((g.shape[0], g.shape[0], 3), 255, np.uint8)
            if g.any():
                gm = np.moveaxis(g, ax, 0)                       # (depth, a, b)
                first = np.where(gm.any(0), gm.argmax(0), -1)    # nearest occupied index along the axis
                shade = 1.0 - 0.6 * first / max(g.shape[0] - 1, 1)
                img = np.where((first >= 0)[..., None], np.asarray(col)[None, None] * shade[..., None], 255)
                tile = np.flipud(np.swapaxes(img, 0, 1)).astype(np.uint8)   # (a, b) -> b up, a right
            row.append(tile)
        rows.append(row)
    return titled_grid(rows, [t for t, _, _ in layers], [a for a, _ in axes], cell=(size, size))


# ---------------------------------------------------------------- prepare

def kind_of(out):
    name = os.path.basename(os.path.normpath(out))
    return name[len("genia_"):] if name.startswith("genia_") else name


def view_inputs(prep, name, rgb_mode):
    """One prep view at its original size: rgb (H, W, 3) uint8, mask, silhouette (bool), object depth or None."""
    vd = os.path.join(prep, "views")

    def load(prefix, mode):
        return np.asarray(Image.open(os.path.join(vd, f"{prefix}_{name}.png")).convert(mode))
    photo = load("photo", "RGB")
    sil = load("rgba", "RGBA")[..., 3] > 127
    if rgb_mode == "photo":
        rgb, mask = photo, load("vis", "L") > 127
    else:
        path = os.path.join(vd, f"render_{name}.png")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing: run completion_extra_views.py (slurm/gw_g7_views.sh)")
        render = np.asarray(Image.open(path).convert("RGBA"))
        mask = render[..., 3] > 127
        back = photo if rgb_mode == "render_photo" else np.full_like(photo, 255)
        rgb = np.where(mask[..., None], render[..., :3], back)
    dpath = os.path.join(vd, f"rdepth_{name}.npy")
    return rgb, mask, sil, (np.load(dpath).astype(np.float64) if os.path.exists(dpath) else None)


def silhouette_at(prep, cam, view, size):
    """prep rgba alpha of the view (k's rendered silhouette) at the written camera -> (h, w) bool."""
    sil = np.asarray(Image.open(os.path.join(prep, "views", f"rgba_{view['name']}.png")).convert("RGBA"))[..., 3] > 127
    if sil.shape == (size[1], size[0]) and np.allclose(view["c2w_world"], cam["c2w"]):
        return sil
    rows, cols, _ = warp_coords(cam["c2w"], cam["K"], view["c2w_world"], view["K"], size[0])
    return sample(sil.astype(np.float64), rows, cols, 0, 0)[0] > 0.5


def prepare(args):
    t0 = time.time()
    kind = args.kind or kind_of(args.out)
    if kind not in KINDS:
        raise SystemExit(f"--kind {kind}: one of {sorted(KINDS)} (default: the run dir name without 'genia_')")
    rgb_mode, mask_mode, use_depth, inversion = KINDS[kind]
    use_depth = use_depth or (inversion and args.p3_depth)
    with open(os.path.join(args.prep, "object.json")) as f:
        obj = json.load(f)
    with open(os.path.join(args.prep, "views", "cams.json")) as f:
        cams = json.load(f)[: args.max_views]
    c2w = np.array([c["c2w"] for c in cams], np.float64)
    K = np.array([c["K"] for c in cams], np.float64)
    centre = np.asarray(obj["sphere_centre"], np.float64)
    norm = normalisation(c2w, centre)
    loaded = [view_inputs(args.prep, c["name"], rgb_mode) for c in cams]
    W, H = int(cams[0]["W"]), int(cams[0]["H"])
    tan_half = None
    if args.no_reaim:
        c2w_new, K_new, (w, h) = c2w, K, (W, H)
    else:
        c2w_new, tan_half = aim_views([m | s for _, m, s, _ in loaded], c2w, K, centre, args.fov_margin)
        tan_half = max(tan_half, float(np.tan(np.deg2rad(args.min_fov) / 2)))
        K_new = np.tile(virtual_K(tan_half, args.res), (len(cams), 1, 1))
        w = h = int(args.res)
    c2w_n = normalise_c2w(c2w_new, norm)

    unit = os.path.join(args.out, UNIT)
    for d in ("rgbs", "segmentations", "depths"):
        shutil.rmtree(os.path.join(unit, d), ignore_errors=True)
        os.makedirs(os.path.join(unit, d))
    cameras, views, cells = [], [], [[], [], []]
    for j, (c, (rgb, mask, _, depth)) in enumerate(zip(cams, loaded)):
        outside = 0.0
        if not args.no_reaim:
            rows, cols, z_ratio = warp_coords(c2w[j], K[j], c2w_new[j], K_new[j], w)
            rgb, inside = sample(rgb, rows, cols, 1, 255)             # white beyond the photo
            rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
            mask = sample(mask.astype(np.float64), rows, cols, 0, 0)[0] > 0.5
            if depth is not None:
                d_old = sample(depth, rows, cols, 0, 0)[0]            # nearest: no depth is invented at the edges
                depth = np.where(d_old > 0, d_old / z_ratio, 0.0)     # z along the NEW optical axis
            outside = float(1.0 - inside.mean())
        if use_depth and depth is None:
            raise FileNotFoundError(f"views/rdepth_{c['name']}.npy is missing: run completion_extra_views.py")
        depth = None if depth is None else (depth * norm["scale"]).astype(np.float32)
        Image.fromarray(np.ascontiguousarray(rgb, np.uint8)).save(os.path.join(unit, "rgbs", f"{j:05d}.png"))  # RGB
        Image.fromarray(mask.astype(np.uint8)).save(os.path.join(unit, "segmentations", f"{j:05d}.png"))    # L, 0 / 1
        if depth is not None:
            np.save(os.path.join(unit, "depths", f"{j:05d}.npy"), depth)
        cameras.append({"frame": j, "view": j, "c2w": c2w_n[j].tolist(), "K": K_new[j].tolist()})
        views.append({"name": c["name"], "image_name": c.get("image_name"), "c2w_world": c2w_new[j].tolist(),
                      "K": K_new[j].tolist(), "mask_px": int(mask.sum()), "mask_frac": float(mask.mean()),
                      "outside_photo_frac": outside,
                      "cam_dist_genia": float(np.linalg.norm(c2w_n[j, :3, 3] - to_genia(centre, norm)))})
        if not mask.any():
            print(f"[WARN] view {c['name']}: empty mask")
        cells[0].append(rgb)
        cells[1].append(np.repeat((mask * 255).astype(np.uint8)[..., None], 3, -1))
        cells[2].append(depth_colour(depth) if depth is not None else np.full_like(rgb, 255))
    with open(os.path.join(unit, "poses.json"), "w") as f:
        json.dump({"cameras": cameras}, f, indent=1)

    info = {"kind": kind, "rgb": rgb_mode, "mask": mask_mode, "depth": bool(use_depth), "inversion": bool(inversion),
            "prep": os.path.abspath(args.prep), "views": views, "size": [w, h], "source_size": [W, H],
            "reaim": not args.no_reaim, "fov_margin": args.fov_margin, "tan_half": tan_half,
            "fov_deg": None if tan_half is None else float(np.rad2deg(2 * np.arctan(tan_half))),
            "normalisation": norm, "object_centre_genia": to_genia(centre, norm).tolist(),
            "object_radius_genia": float(obj["sphere_radius"] * norm["scale"])}
    if inversion:
        from union import load_views, union_veto
        frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
        grids = load_grids(os.path.join(args.prep, "grids.npz"))
        V = union_veto(frame, grids, load_views(args.prep))
        observed = np.load(os.path.join(args.prep, "observed.npz"))["observed"]
        os.makedirs(os.path.join(unit, "p3"), exist_ok=True)
        np.savez_compressed(os.path.join(unit, "p3", "known.npz"), known=grids["known"], veto=V["veto"],
                            observed=observed.astype(np.float32), centre=frame.centre, R=frame.R, scale=frame.scale)
        info["p3"] = {"release": args.p3_release, "steps": args.p3_steps, "lr": args.p3_lr,
                      "known_voxels_128": int(grids["known"].sum()), "veto_voxels_128": int(V["veto"].sum()),
                      "observed_points": int(len(observed))}
    else:
        shutil.rmtree(os.path.join(unit, "p3"), ignore_errors=True)
    with open(os.path.join(args.out, "genia.json"), "w") as f:
        json.dump(info, f, indent=1)
    titles = [f"view {v['name']} ({v['image_name'] or ''})" for v in views]
    rows = [f"GenIA rgb\n({rgb_mode})", f"GenIA mask\n({mask_mode})",
            "our depth of k\n" + ("(fed to GenIA)" if use_depth else "(check only)")]
    titled_grid(cells, titles, rows, cell=(256, int(round(256 * h / w)))).save(
        os.path.join(args.out, "genia_inputs.jpg"), quality=90)
    print(f"[INFO] {kind}: {len(cams)} views {W}x{H} -> {w}x{h}" + ("" if tan_half is None else
          f" re-aimed, fov {info['fov_deg']:.1f} deg")
          + f", mask {np.mean([v['mask_frac'] for v in views]):.1%} of the image, beyond the photo "
          f"{max(v['outside_photo_frac'] for v in views):.1%} at most, scale {norm['scale']:.4g}, camera-object "
          f"distances {[round(v['cam_dist_genia'], 2) for v in views]}, {time.time() - t0:.0f} s -> {unit}")


# ---------------------------------------------------------------- run (GenIA env)

def gaussians_npz(ply, out):
    """GenIA's world.ply (logit opacity, log scale, wxyz rotation, DC only) -> the activated npz. -> count."""
    from plyfile import PlyData
    v = PlyData.read(str(ply))["vertex"]
    assert not any(n.startswith("f_rest_") for n in v.data.dtype.names), "DC-only SH expected"

    def col(*k):
        return np.stack([v[x] for x in k], 1).astype(np.float32)
    rot = col("rot_0", "rot_1", "rot_2", "rot_3")
    np.savez(out, xyz=col("x", "y", "z"), scale=np.exp(col("scale_0", "scale_1", "scale_2")),
             rotation=rot / np.linalg.norm(rot, axis=1, keepdims=True),
             opacity=1 / (1 + np.exp(-v["opacity"].astype(np.float32))), f_dc=col("f_dc_0", "f_dc_1", "f_dc_2"))
    return len(v)


def depth_hook(sequence, unit, replace):
    """Our object depth vs map-anything's inside the mask, per view; `replace`: ours goes into the Sequence (depth,
    point map, valid mask) there. -> stats."""
    import cv2
    from genia.core.utils.depth import depth_to_pointmap
    from genia.core.utils.sequence import _crop_resize_image
    rows = []
    for fk in sequence.frame_keys:
        path = os.path.join(unit, "depths", f"{int(fk.view):05d}.npy")
        if not os.path.exists(path):
            continue
        fr = sequence[fk]
        ours = _crop_resize_image(np.load(path), fr.image.shape[:2], interp=cv2.INTER_NEAREST).astype(np.float32)
        m = fr.masks[1] & (ours > 0)
        ma = np.asarray(fr.depth_map_z, np.float32)
        ok = m & np.isfinite(ma) & (ma > 0) & (fr.valid_mask if fr.valid_mask is not None else True)
        rel = np.abs(ma[ok] - ours[ok]) / ours[ok] if ok.any() else np.zeros(0)
        rows.append({"view": int(fk.view), "mask_px": int(fr.masks[1].sum()), "ours_px": int(m.sum()),
                     "ma_valid_px": int(ok.sum()), "ma_over_ours_median": float(np.median(ma[ok] / ours[ok])) if ok.any() else None,
                     "ma_rel_err_median": float(np.median(rel)) if ok.any() else None,
                     "ma_rel_err_p90": float(np.percentile(rel, 90)) if ok.any() else None})
        if replace and m.any():
            depth = np.array(fr.depth_map_z, np.float32)
            depth[m] = ours[m]
            pm = np.array(fr.pointmap, np.float32)
            pm[m] = depth_to_pointmap(depth, fr.K_matrix)[m]
            fr.depth_map_z, fr.pointmap = depth, pm
            if fr.valid_mask is not None:
                valid = np.array(fr.valid_mask, bool)
                valid[m] = True
                fr.valid_mask = valid
    return {"replaced": bool(replace), "views": rows}


def world_from_local(di, c2w, device):
    """4x4: SAM 3D's shape cube -> GenIA's world, through the helper its world exports use."""
    import torch
    from genia.core.utils.eval_assets_export import _pose_mesh_verts_to_world
    pts = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32, device=device)
    with torch.no_grad():
        w = _pose_mesh_verts_to_world(pts, di["rotation"].to(device).float(), di["translation"].to(device).float(),
                                      di["scale"].to(device).float(), c2w).double().cpu().numpy()
    M = np.eye(4)
    M[:3, :3] = (w[1:] - w[0]).T
    M[:3, 3] = w[0]
    return M


def masked_inversion(decoder, z0, occ, empty, free_cells, steps, lr, prior_weight=1.0, prior_var=0.9, prox_weight=1.0,
                     pos_weight_max=10.0, autocast_dtype=None):
    """GenIA shape_inversion.invert_decoder with a mask and a start: Adam on z (1, 8, 16, 16, 16) from z0 so that
    decoder(z) is occupied on occ and empty on empty (unknown voxels out of the loss), plus its VAE-prior moment
    penalty and a pull to z0 in the latent cells we know nothing about. -> z, stats."""
    import torch
    import torch.nn.functional as F
    target = occ.float()[None, None]
    known = (occ | empty).float()[None, None]
    w = known * torch.where(occ[None, None], min(pos_weight_max, float(empty.sum()) / max(float(occ.sum()), 1.0)), 1.0)
    free = free_cells.float()[None, None]

    def score(z):
        with torch.no_grad():
            pred = decoder(z).float()[0, 0] > 0
        return {"occ_recall": float((pred & occ).sum() / occ.sum().clamp(min=1)),
                "empty_false_occupied": float((pred & empty).sum() / empty.sum().clamp(min=1)),
                "voxels": int(pred.sum()), "voxels_unknown": int((pred & ~occ & ~empty).sum())}
    stats = {"before": score(z0.float())}
    with torch.enable_grad():
        z = z0.clone().float().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None and z.is_cuda):
                logits = decoder(z)
            bce = (F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none") * w).sum() / w.sum()
            prior = prior_weight * (z.mean() ** 2 + (z.var() - prior_var) ** 2)
            prox = prox_weight * (((z - z0.float()) ** 2) * free).mean()
            (bce + prior + prox).backward()
            opt.step()
    z = z.detach()
    stats["after"] = score(z)
    stats.update({"bce": float(bce), "prior": float(prior), "prox": float(prox), "z_mean": float(z.mean()),
                  "z_var": float(z.var()), "z0_var": float(z0.float().var()),
                  "moved_rms": float((z - z0.float()).pow(2).mean().sqrt())})
    return z, stats


def p3_inject(pipe, state, run_dir, info):
    """Module docstring, P3 steps 1-5. Runs between global_pose_refine_1 and appearance_init_2."""
    import torch
    from genia.core.pose_init import run_parallel_shape_and_poses_init
    from genia.core.shape_inversion import (latent_to_shape_tokens, resolve_autocast_dtype, shape_tokens_to_latent)
    from genia.core.utils.eval_assets_export import static_anchor_frame_key
    cfg, sequence, device = pipe.cfg, pipe.sequence, pipe.device
    p3, norm = info["p3"], info["normalisation"]
    decoder = pipe.pipeline_obj.models["ss_decoder"]
    out = os.path.join(run_dir, "p3")
    os.makedirs(out, exist_ok=True)
    with np.load(os.path.join(run_dir, UNIT, "p3", "known.npz")) as d:
        frame = ObjectFrame(d["centre"], d["R"], float(d["scale"]))
        known, veto, observed = d["known"].astype(bool), d["veto"].astype(bool), d["observed"].astype(np.float64)
    objs = [o for o in sorted(state.tokens_by_object) if o != 0]
    assert objs == [1], f"one object (id 1) expected, got {objs}"
    obj = 1
    tl = state.tokens_by_object[obj]
    anchor = static_anchor_frame_key(sequence)
    di = dict(tl)[anchor] if anchor in dict(tl) else tl[0][1]
    M = world_from_local(di, sequence[anchor].c2w, device)
    Ms = np.stack([world_from_local(d_, sequence[fk].c2w, device) for fk, d_ in tl])
    spread = float(np.abs(Ms - M).max())  # shared world pose: every view's pose places the cube the same way
    occ, empty, inside = p3_voxel_classes(M, norm, frame, known, veto, observed)
    z_sam_tok = state.canonical_raw_modalities[obj]["shape"].detach().to(device)
    z_sam = shape_tokens_to_latent(z_sam_tok.float())
    with torch.no_grad():
        sam = (decoder(z_sam).float()[0, 0] > 0).cpu().numpy()
    cells = known_cells(occ, empty, p3.get("min_known", 0.75))
    t_occ, t_empty = torch.from_numpy(occ).to(device), torch.from_numpy(empty).to(device)
    z_inv, inv = masked_inversion(decoder, z_sam, t_occ, t_empty, torch.from_numpy(~cells).to(device),
                                  int(p3["steps"]), float(p3["lr"]), autocast_dtype=resolve_autocast_dtype("auto"))
    clean = latent_to_shape_tokens(z_inv)                      # (1, 4096, 8)
    tok_mask = torch.from_numpy(cells.reshape(-1)).to(device)  # token n = i * 256 + j * 16 + k, as the latent
    release = float(p3["release"])
    ss_gen = pipe.pipeline_obj.models["ss_generator"]
    orig, ode = ss_gen.generate_iter, {"t": [], "clamped": 0}

    def generate_iter(x_shape, x_device, *a, **kw):
        noise = kw["noise_init_override"]["shape"]
        target = clean.to(noise).expand_as(noise)
        m = tok_mask.to(noise.device)[None, :, None]
        inner = kw.get("step_callback")

        def cb(t, x_t, velocity):  # after every Euler step: x_t is the state at time t (0 = noise, 1 = clean)
            tv = float(t)
            ode["t"].append(tv)
            if tv < release:
                path = ((1 - tv) * noise + tv * target).to(x_t["shape"].dtype)
                x_t["shape"] = torch.where(m, path, x_t["shape"])
                ode["clamped"] += 1
            if inner is not None:
                inner(t, x_t, velocity)
        kw["step_callback"] = cb
        yield from orig(x_shape, x_device, *a, **kw)

    sp = cfg.shape_init
    ss_gen.generate_iter = generate_iter
    try:
        _, _, new_tok, _ = run_parallel_shape_and_poses_init(
            obj, state.tokens_by_object, state.canon_frame_per_object, sequence, pipe.inference, cfg.processing.seed,
            out, cfg.dataset.scene_name, canonical_shape_latent=clean,
            shape_velocity_averaging=sp.shape_velocity_averaging, gt_shape_trajectory=False,
            cfg_interval_pose=getattr(sp, "cfg_interval_pose", None),
            pose_velocity_broadcast_per_frame=getattr(sp, "pose_velocity_broadcast_per_frame", False),
            inference_steps=getattr(sp, "inference_steps", None), entropy_alpha=getattr(sp, "entropy_alpha", 30.0),
            entropy_layer=getattr(sp, "entropy_layer", -1), entropy_min_weight=getattr(sp, "entropy_min_weight", 0.001),
            rotation_velocity_averaging=sp.rotation_velocity_averaging, save_viz=False)
    finally:
        del ss_gen.generate_iter  # back to the class method
    with torch.no_grad():
        gen = (decoder(shape_tokens_to_latent(new_tok.detach().to(device).float())).float()[0, 0] > 0).cpu().numpy()
    merged = (gen & ~empty) | occ
    final = attached(merged, occ)
    coords = np.argwhere(final).astype(np.int32)
    state.gt_canonical_shape_coords[obj] = coords  # appearance_init_2's reset_shape_to_gt takes it from here
    res = {"world_from_local": M.tolist(), "view_pose_spread": spread, "our_points_inside_cube": inside,
           "voxels": {"sam3d": int(sam.sum()), "ours_occ": int(occ.sum()), "ours_empty": int(empty.sum()),
                      "sam3d_on_ours_occ": float((sam & occ).sum() / max(occ.sum(), 1)),
                      "sam3d_in_ours_empty": int((sam & empty).sum()),
                      "ode": int(gen.sum()), "ode_on_ours_occ": float((gen & occ).sum() / max(occ.sum(), 1)),
                      "ode_in_ours_empty": int((gen & empty).sum()), "merged": int(merged.sum()),
                      "final": int(final.sum()), "floating_dropped": int(merged.sum() - final.sum()),
                      "final_unknown_side": int((final & ~occ).sum()), "sam3d_unknown_side": int((sam & ~occ & ~empty).sum())},
           "known_cells": int(cells.sum()), "cells": int(cells.size), "inversion": inv,
           "ode": {"release": release, "steps": len(ode["t"]), "clamped_steps": ode["clamped"], "t": ode["t"]}}
    with open(os.path.join(out, "p3.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(os.path.join(out, "voxels.npz"), sam=sam, occ=occ, empty=empty, ode=gen, final=final,
                        cells=cells)
    v = res["voxels"]
    print(f"  [P3] ours in the cube {inside:.1%}; SAM 3D covers {v['sam3d_on_ours_occ']:.1%} of our {v['ours_occ']} "
          f"voxels and puts {v['sam3d_in_ours_empty']} in proven-empty space; inversion recall "
          f"{inv['before']['occ_recall']:.2f} -> {inv['after']['occ_recall']:.2f}, false occupied "
          f"{inv['before']['empty_false_occupied']:.4f} -> {inv['after']['empty_false_occupied']:.4f}; ODE "
          f"{ode['clamped']}/{len(ode['t'])} steps held: {v['ode']} voxels ({v['ode_on_ours_occ']:.1%} of ours, "
          f"{v['ode_in_ours_empty']} in empty) -> final {v['final']} ({v['final_unknown_side']} beyond ours)", flush=True)


def run(args):
    os.environ["LIDRA_SKIP_INIT"] = "1"  # as genia.core.run: before any sam3d_objects import
    import traceback

    import torch
    from hydra import compose, initialize_config_dir

    import genia.core.preprocessing as GP
    from genia.core.paths import GENIA_ROOT as ROOT
    from genia.core.pipeline import Pipeline
    from genia.core.run import run as genia_run
    from genia.core.utils.model_cache import ModelCache

    CUR = {"run_dir": None, "info": None, "prep_seconds": 0.0, "depth": None, "warmup": False}
    _run_preprocessing, _run_block = GP.run_preprocessing, Pipeline.run_block

    def timed_preprocessing(*a, **kw):  # the Sequence (images, masks, map-anything) is built before GenIA's block timer
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sequence = _run_preprocessing(*a, **kw)
        CUR["depth"] = depth_hook(sequence, os.path.join(CUR["run_dir"], UNIT), CUR["info"]["depth"])
        torch.cuda.synchronize()
        CUR["prep_seconds"] = time.perf_counter() - t0
        return sequence

    def run_block(self, block_name, state):
        _run_block(self, block_name, state)
        if block_name == "global_pose_refine_1" and CUR["info"]["inversion"] and not CUR["warmup"]:
            p3_inject(self, state, CUR["run_dir"], CUR["info"])

    GP.run_preprocessing = timed_preprocessing  # core/run.py imports it at call time
    GP.emit_preprocessing_outputs = lambda cfg, sequence: None  # the preprocessing/ panels
    ModelCache.release_reconstruction_models = lambda self, keep=None: None  # map-anything stays resident across runs
    Pipeline.run_block = run_block

    def genia(run_dir, out, overrides):
        with initialize_config_dir(config_dir=str(ROOT / "core/configs"), version_base=None):
            cfg = compose("genia", [*RECIPE, f"dataset.path={os.path.abspath(run_dir)}", f"dataset.scene_name={UNIT}",
                                    f"output.output_dir={out}", *overrides])
        genia_run(cfg)
        torch.cuda.empty_cache()

    runs = [os.path.join(args.out, r) for r in args.runs]
    infos = {}
    for r in runs:
        assert os.path.isfile(os.path.join(r, UNIT, "poses.json")), f"{r}: no {UNIT}/poses.json (prepare first)"
        with open(os.path.join(r, "genia.json")) as f:
            infos[r] = json.load(f)
    extra = list(args.overrides or [])
    first = runs[0]
    CUR.update(run_dir=first, info=infos[first], warmup=True)
    warm = os.path.join(os.path.abspath(first), "warmup")
    try:
        genia(first, warm, WARMUP + extra)
    finally:
        shutil.rmtree(warm, ignore_errors=True)
    failed = []
    for r in runs:
        out, gen = os.path.join(os.path.abspath(r), "run"), os.path.join(r, "gen")
        for d in (out, gen, os.path.join(r, "p3")):
            shutil.rmtree(d, ignore_errors=True)
        os.makedirs(gen)
        if os.path.exists(os.path.join(r, "gen_gs.npz")):
            os.remove(os.path.join(r, "gen_gs.npz"))
        CUR.update(run_dir=r, info=infos[r], warmup=False, depth=None)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            genia(r, out, extra)
            with open(os.path.join(out, "final", "timing.json")) as f:
                timing = json.load(f)
            blocks = {k: b["core_seconds"] for k, b in timing["blocks"].items() if b["status"] == "ran"}
            seconds = CUR["prep_seconds"] + sum(blocks.values())
            n = gaussians_npz(os.path.join(out, "final", "gaussians", "world.ply"), os.path.join(gen, "gaussians.npz"))
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            with open(os.path.join(gen, "timing.json"), "w") as f:
                json.dump({"seconds": seconds, "wall_seconds": time.time() - t0,
                           "preprocessing_seconds": CUR["prep_seconds"], "block_seconds": blocks,
                           "excluded_seconds": sum(b["excluded_seconds"] for b in timing["blocks"].values()),
                           "peak_alloc_mb": timing["peak_alloc_mb"], "peak_gpu_gb": peak, "warm": True,
                           "num_views": len(os.listdir(os.path.join(r, UNIT, "rgbs"))), "num_gaussians": n,
                           "depth_check": CUR["depth"], "recipe": RECIPE + extra}, f, indent=1)
            final_pt = os.path.join(out, "final", "final.pt")  # the whole pipeline state, never read again
            if os.path.exists(final_pt):
                os.remove(final_pt)
            if os.path.exists(os.path.join(r, "FAILED.txt")):  # an earlier attempt's traceback: kept beside the result
                os.replace(os.path.join(r, "FAILED.txt"), os.path.join(r, "failed_attempts.txt"))
            print(f"[INFO] {os.path.basename(r)}: {n} gaussians in {seconds:.1f} s (preprocessing "
                  f"{CUR['prep_seconds']:.1f} s, wall {time.time() - t0:.0f} s) | peak {peak:.1f} GB", flush=True)
        except Exception:  # one run failing does not stop the others
            tb = traceback.format_exc()
            print(f"[ERROR] {os.path.basename(r)} failed:\n{tb}", flush=True)
            with open(os.path.join(r, "FAILED.txt"), "a") as f:
                f.write(tb + "\n")
            failed.append(os.path.basename(r))
            if "CUDA error" in tb:  # the CUDA context is gone: no other run can use this process
                print("[ERROR] CUDA fault: this process stops here (slurm/gw_g7_genia_runs.sh starts a new one for "
                      "the runs without a result)", flush=True)
                sys.stdout.flush()
                os._exit(3)
            torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"[ERROR] failed runs: {' '.join(failed)}")


# ---------------------------------------------------------------- export

def placement_check(run_dir, info, g, prep):
    """Generated Gaussian centres (opacity >= 0.05) through the written cameras: inside the object's silhouette
    (prep rgba alpha, taken to the written cameras)? Is the silhouette covered by them? And our observed Gaussians' distance to the nearest generated one, in
    prep voxels. -> stats, figure cells."""
    from scipy.spatial import cKDTree
    unit = os.path.join(run_dir, UNIT)
    with open(os.path.join(unit, "poses.json")) as f:
        cams = json.load(f)["cameras"]
    norm = info["normalisation"]
    keep = g["opacity"] >= 0.05
    rng = np.random.default_rng(0)
    xyz_n = to_genia(g["xyz"][keep], norm)
    sub = xyz_n[rng.choice(len(xyz_n), min(20000, len(xyz_n)), replace=False)] if len(xyz_n) else xyz_n
    w, h = info["size"]
    prep_cams = {}
    if prep:
        with open(os.path.join(prep, "views", "cams.json")) as f:
            prep_cams = {c["name"]: c for c in json.load(f)}
    per_view, covered, cells = [], [], []
    for cam, v in zip(cams, info["views"]):
        rgb = np.asarray(Image.open(os.path.join(unit, "rgbs", f"{cam['frame']:05d}.png")).convert("RGB")).copy()
        sil = silhouette_at(prep, prep_cams[v["name"]], v, (w, h)) if prep else np.zeros((h, w), bool)
        uv, z = project(sub, cam["c2w"], cam["K"])
        x, y = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        ok = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        inside = ok.copy()
        inside[ok] = sil[y[ok], x[ok]]
        per_view.append(float(inside.mean()) if len(inside) else 0.0)
        if sil.any():  # the other direction, with every Gaussian: silhouette pixels with a centre on them (3 x 3)
            from scipy.ndimage import binary_dilation
            uv_a, z_a = project(xyz_n, cam["c2w"], cam["K"])
            xa, ya = np.floor(uv_a[:, 0]).astype(int), np.floor(uv_a[:, 1]).astype(int)
            ok_a = (z_a > 0) & (xa >= 0) & (xa < w) & (ya >= 0) & (ya < h)
            hit = np.zeros((h, w), bool)
            hit[ya[ok_a], xa[ok_a]] = True
            covered.append(float((binary_dilation(hit) & sil).sum() / sil.sum()))
        rgb[sil] = (0.6 * rgb[sil] + 0.4 * np.array([0, 120, 255])).astype(np.uint8)
        rgb[y[inside], x[inside]] = (0, 200, 0)
        rgb[y[ok & ~inside], x[ok & ~inside]] = (255, 0, 0)
        cells.append(rgb)
    res = {"gaussians_opacity_ge_0.05": int(keep.sum()), "inside_silhouette_per_view": per_view,
           "inside_silhouette_mean": float(np.mean(per_view)) if per_view else None,
           "silhouette_covered_per_view": covered, "silhouette_covered_mean": float(np.mean(covered)) if covered else None}
    if prep and keep.any():
        with open(os.path.join(prep, "object.json")) as f:
            obj = json.load(f)
        observed = np.load(os.path.join(prep, "observed.npz"))["observed"].astype(np.float64)
        observed = observed[rng.choice(len(observed), min(20000, len(observed)), replace=False)]
        edge = obj["scale"] / obj["grid"]
        d_og = cKDTree(g["xyz"][keep]).query(observed)[0] / edge
        d_go = cKDTree(observed).query(g["xyz"][keep])[0] / edge
        r = np.linalg.norm(g["xyz"][keep] - np.asarray(obj["sphere_centre"]), axis=1) / obj["sphere_radius"]
        res.update({"ours_to_generated_vox_median": float(np.median(d_og)), "ours_to_generated_vox_p90": float(np.percentile(d_og, 90)),
                    "generated_to_ours_vox_median": float(np.median(d_go)), "generated_to_ours_vox_p90": float(np.percentile(d_go, 90)),
                    "inside_object_sphere": float((r <= 1).mean()), "radius_over_sphere_p50_p99": np.percentile(r, [50, 99]).tolist(),
                    "prep_voxel_edge": edge})
    return res, cells


def export(args):
    with open(os.path.join(args.out, "genia.json")) as f:
        info = json.load(f)
    prep = args.prep or info.get("prep")
    with np.load(os.path.join(args.out, "gen", "gaussians.npz")) as d:
        raw = {k: d[k] for k in GS_KEYS}
    g = denormalise_gaussians(raw, info["normalisation"])
    g = {k: np.asarray(v, np.float32) for k, v in g.items()}
    np.savez_compressed(os.path.join(args.out, "gen_gs.npz"), **g)
    with open(os.path.join(args.out, "gen", "timing.json")) as f:
        timing = json.load(f)
    check, cells = placement_check(args.out, info, {k: np.asarray(v, np.float64) for k, v in g.items()}, prep)
    info.update({"seconds": timing["seconds"], "wall_seconds": timing.get("wall_seconds"),
                 "block_seconds": timing["block_seconds"], "preprocessing_seconds": timing["preprocessing_seconds"],
                 "peak_gpu_gb": timing.get("peak_gpu_gb"), "peak_alloc_mb": timing["peak_alloc_mb"],
                 "num_gaussians": int(len(g["xyz"])), "depth_check": timing.get("depth_check"), "placement": check,
                 "bbox_world": [g["xyz"].min(0).tolist(), g["xyz"].max(0).tolist()]})
    p3_json = os.path.join(args.out, "p3", "p3.json")
    if os.path.exists(p3_json):
        with open(p3_json) as f:
            p3 = json.load(f)
        info["p3_result"] = {k: p3[k] for k in ("voxels", "our_points_inside_cube", "view_pose_spread", "known_cells",
                                                "inversion")}
        with np.load(os.path.join(args.out, "p3", "voxels.npz")) as d:
            # check of world_from_local: GenIA's final Gaussians, taken back into the cube, sit on the injected voxels
            # (within one voxel; the pose still moves a little in the blocks after the injection)
            M = np.asarray(p3["world_from_local"])
            local = (raw["xyz"].astype(np.float64) - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T
            from scipy.ndimage import binary_dilation
            near = binary_dilation(d["final"], structure=np.ones((3, 3, 3), bool))
            info["p3_result"]["gaussians_on_injected_voxels"] = float(lookup(near, local).mean())
            info["p3_result"]["gaussians_on_ours_occ"] = float(lookup(d["occ"], local).mean())
            close = binary_dilation(d["final"], structure=np.ones((3, 3, 3), bool), iterations=3)
            layers = [("SAM 3D alone (views only)", d["sam"], (90, 90, 90)), ("ours, observed", d["occ"], (40, 90, 220)),
                      ("proven empty, near the result", d["empty"] & close, (220, 40, 40)),
                      ("after the held ODE", d["ode"], (235, 140, 20)), ("final (hard merge)", d["final"], (30, 150, 60))]
            voxel_views(layers).save(os.path.join(args.out, "p3_voxels.jpg"), quality=90)
    with open(os.path.join(args.out, "genia.json"), "w") as f:
        json.dump(info, f, indent=1)
    titles = [f"view {v['name']}: {100 * p:.0f}% in" for v, p in zip(info["views"], check["inside_silhouette_per_view"])]
    w, h = info["size"]
    n = len(cells)
    half = (n + 1) // 2 if n > 4 else n
    rows = [cells[:half]] + ([cells[half:] + [np.full_like(cells[0], 255)] * (2 * half - n)] if n > half else [])
    titled_grid(rows, titles[:half], ["GenIA centres on\nthe input: green in\nthe silhouette (blue),\nred outside"] +
                (["\n".join(t.replace("view ", "") for t in titles[half:])] if n > half else []),
                cell=(320, int(round(320 * h / w)))).save(os.path.join(args.out, "genia_check.jpg"), quality=90)
    # leftovers: the pipeline state, the caches, and GenIA's PLYs (world.ply = gen/gaussians.npz, 001.ply = the same
    # object in SAM 3D's local frame, background.ply = map-anything's background points: ~190 MB per run)
    for junk in ("warmup", os.path.join("run", "cache"), os.path.join("run", "final", "final.pt"),
                 os.path.join("run", "final", "gaussians")):
        p = os.path.join(args.out, junk)
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)
    print(f"[INFO] {info['kind']}: {len(g['xyz'])} Gaussians, {info['seconds']:.0f} s, peak {info['peak_gpu_gb']:.1f} GB, "
          f"in the silhouette {check['inside_silhouette_mean']:.1%}, ours -> generated "
          f"{check.get('ours_to_generated_vox_median', float('nan')):.2f} prep voxels (median) -> "
          f"{os.path.join(args.out, 'gen_gs.npz')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--prep", required=True)
    p.add_argument("--out", required=True, help="run dir (.../genia_<kind>)")
    p.add_argument("--kind", default="", choices=[""] + sorted(KINDS))
    p.add_argument("--max_views", type=int, default=8)
    p.add_argument("--res", type=int, default=518, help="size of the re-aimed square views (map-anything works at 518)")
    p.add_argument("--fov_margin", type=float, default=1.25, help="shared tan(fov / 2) = widest mask half extent x this")
    p.add_argument("--min_fov", type=float, default=34.0,
                   help="the shared fov is never narrower than this (degrees; 34.5 is the narrowest one checked "
                        "against map-anything's intrinsics conditioning)")
    p.add_argument("--no_reaim", action="store_true", help="feed the original frames (principal point and size kept)")
    p.add_argument("--p3_depth", action="store_true", help="p3: also feed our depth (as p3d)")
    p.add_argument("--p3_release", type=float, default=0.9, help="p3: our cells are held on the inverted path while t < this")
    p.add_argument("--p3_steps", type=int, default=200, help="p3: Adam steps of the masked inversion")
    p.add_argument("--p3_lr", type=float, default=0.05)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True, help="object dir holding the run dirs")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--overrides", nargs="*", default=[], help="extra GenIA Hydra overrides, every run")
    p = sub.add_parser("export")
    p.add_argument("--out", required=True)
    p.add_argument("--prep", default="", help="prep dir (default: the one prepare recorded)")
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "export": export}[args.cmd](args)


if __name__ == "__main__":
    main()
