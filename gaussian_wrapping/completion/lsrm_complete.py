"""LSRM arm (Meta LSRM, CC BY-NC, non-commercial): feed-forward sparse-view object reconstruction from the prep views,
mesh placed in the scene's world frame with no registration. LSRM env (source $LSRM_ROOT/lsrm_activate.sh).

    python gaussian_wrapping/completion/lsrm_complete.py prepare --prep <prep> --out <dir> [--cond gw] [--max_views 8]
    python gaussian_wrapping/completion/lsrm_complete.py run     --out <dir> [--lsrm_root ...]        (GPU, ~5 min)
    python gaussian_wrapping/completion/lsrm_complete.py export  --out <dir>
    python gaussian_wrapping/completion/lsrm_complete.py check   --out <dir> --prep <prep> [--ply <GW ply>]  (CPU)
    python gaussian_wrapping/completion/lsrm_complete.py gso_check [--lsrm_root ...]                   (CPU)

prepare: each prep view re-aimed at the object sphere centre by a rotation-only homography (as pixal3d_complete.py),
  square (auto size: the prep photos' focal or more, >= RES; LSRM crops around the mask and resizes the crop to RES),
  centred principal point, ONE shared horizontal fov (the widest the sphere needs, times FOV_MARGIN).
  Written in LSRM's GSO layout (README "Dataset format", data_loader/dtc_dataset.py):
      <out>/lsrm_data/test.txt                        "obj"
      <out>/lsrm_data/obj/images/CameraRig.json       {intrinsic: {width, height, fov (deg)}, to_world: [N 4x4]}
      <out>/lsrm_data/obj/images/rgb/rgb%07d.png      RGB, white outside the alpha
      <out>/lsrm_data/obj/images/rgb/mask%07d.png     L, the alpha
      <out>/lsrm_data/obj/scene/scene_info.json       {object_location: [0, 0, 0]}
  to_world is c2w in OpenGL axes (x right, y up, z backward). File frame: x_file = s * (x_world - centre),
  s = 0.25 / radius (the object sphere, grown like Pixal3D to cover every silhouette ray). The loader doubles it
  (cam_loc_scale 2): LSRM works in x_lsrm = 2 s (x_world - centre), object inside radius 0.5 (--bbox_radius 0.5).
  <out>/lsrm.json holds the exact similarity (world_from_lsrm, 4x4) and the cameras.
run: test_lrm_vol_sparse.py with test_rgb.sh's flags, 8 inputs, the same 8 views as outputs (re-render = fit check).
  -> <out>/exp/lsrm/obj/{mesh.obj, mesh/mesh_uv.obj, mesh/mesh_uv_rgb.png, 000_rgb.png.., mesh/mesh_rendering/}
  LSRM saves the mesh in the loader frame: --relative_cam_pose rotates it back (misc/utils.py save_mesh); checked on
  the GSO example by gso_check (projected vertices vs masks, IoU ~0.97).
export: mesh -> world with world_from_lsrm, vertex colours from the texture -> <out>/gen_world.ply (trimesh PLY,
  world frame, like Pixal3D's), <out>/export.json, <out>/fit_check.jpg (inputs vs LSRM re-renders, PSNR / mask IoU).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # cond_views.py only: gaussian_wrapping/ stays off the path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cond_views import CONDS, load_cond_rgba

RES = 768                # LSRM input crop / output resolution (test_rgb.sh: input_image_res 256 768, output_image_res 768)
RES_STEP = 32            # prepare's auto image size is a multiple of this
LSRM_RADIUS = 0.25       # object sphere radius in the file frame (the loader doubles it to 0.5)
LOADER_SCALE = 2.0       # dtc_dataset.py cam_loc_scale
FOV_MARGIN = 1.05        # shared tan(fov / 2) = widest sphere tangent x this
SCENE = "obj"
EXP_NAME = "lsrm"
DEFAULT_ROOT = os.environ.get("LSRM_ROOT", "/leonardo_work/IscrC_EditGS/repos/LSRM")
BLENDER = "../blender/blender-4.5.3-linux-x64/blender"  # relative to the LSRM root, as test_rgb.sh
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


# ---------------------------------------------------------------- geometry (numpy only, tested in test_lsrm_adapter.py)

def cv_to_gl(c2w):
    """OpenCV c2w (x right, y down, z forward) <-> OpenGL c2w (x right, y up, z backward); its own inverse."""
    return np.asarray(c2w, np.float64) @ CV_TO_GL


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def look_at_gl(eye, target, up):
    """(n, 3, 3) OpenGL camera axes (columns x, y, z) looking from eye at target, roll from `up`."""
    f = _unit(np.asarray(target, np.float64) - eye)
    x = _unit(np.cross(f, up))
    return np.stack([x, np.cross(x, f), -f], -1)


def mask_rays(mask, c2w_cv, K):
    """(N, 3) unit world directions of the mask pixels (pixel i centred at i + 0.5, as K's principal point)."""
    rows, cols = np.nonzero(mask)
    pix = np.stack([cols + 0.5, rows + 0.5, np.ones(len(rows))], 1)
    return _unit(pix @ np.linalg.inv(K).T @ c2w_cv[:3, :3].T)


def grow_radius(masks, c2w_cv, K, centre, radius):
    """pixal3d_complete.frame_views: the sphere radius grown until every mask ray passes through the sphere."""
    for m, c2w, k in zip(masks, c2w_cv, K):
        if m.any():
            ray = mask_rays(m, c2w, k)
            q = centre - c2w[:3, 3]
            radius = max(radius, float(np.linalg.norm(q - (ray @ q)[:, None] * ray, axis=1).max()))
    return radius


def frame_views(c2w_cv, centre, radius, margin=FOV_MARGIN):
    """Re-aimed OpenGL axes per view (same eye, optical axis through the centre, roll kept) and ONE shared
    tan(fov / 2) wide enough for the sphere in every view."""
    eye = c2w_cv[:, :3, 3]
    axes = look_at_gl(eye, centre, -c2w_cv[:, :3, 1])
    d = np.linalg.norm(eye - centre, axis=1)
    assert (d > radius * 1.01).all(), f"a camera is inside the object sphere (d {d.min():.3g}, r {radius:.3g})"
    tan_half = radius / np.sqrt(d ** 2 - radius ** 2)  # tangent of the sphere's angular radius
    return axes, float(tan_half.max() * margin), tan_half


def auto_res(tan_half, K, step=RES_STEP):
    """smallest multiple of step >= RES whose focal res / (2 tan_half) is at least the photos' (no downsampling)."""
    need = 2 * tan_half * float(np.asarray(K)[:, [0, 1], [0, 1]].max())
    return int(max(RES, np.ceil(need / step) * step))


def pixel_dirs_gl(tan_half, res):
    """(res, res, 3) OpenGL camera-space ray directions, LSRM's compute_rays convention (z = -1)."""
    a = (np.arange(res) + 0.5) / res * 2 - 1
    x, y = np.meshgrid(a, a)
    return np.stack([x * tan_half, -y * tan_half, -np.ones_like(x)], -1)


def project_gl(X, c2w_gl, tan_half, res):
    """(N, 3) points -> (N, 2) continuous pixel coords (pixel i spans [i, i + 1]) and (N,) depth in front."""
    cam = (np.asarray(X, np.float64) - c2w_gl[:3, 3]) @ c2w_gl[:3, :3]
    z = -cam[:, 2]
    f = res / (2 * tan_half)
    uv = np.stack([res / 2 + f * cam[:, 0] / z, res / 2 - f * cam[:, 1] / z], 1)
    return uv, z


def bilinear(img, x, y):
    """img (H, W, C) float sampled at continuous index coords x (col), y (row); zeros outside."""
    H, W = img.shape[:2]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    wx, wy = (x - x0)[..., None], (y - y0)[..., None]
    out = np.zeros(x.shape + img.shape[2:], np.float64)
    for dy, dx, w in ((0, 0, (1 - wx) * (1 - wy)), (0, 1, wx * (1 - wy)), (1, 0, (1 - wx) * wy), (1, 1, wx * wy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        out += np.where(ok[..., None], img[np.clip(yi, 0, H - 1), np.clip(xi, 0, W - 1)], 0) * w
    return out


def warp_view(img, c2w_cv, K, axes_gl, tan_half, res):
    """Rotation-only homography: img (H, W, C) of the OpenCV camera -> (res, res, C) of the re-aimed camera
    (same eye, OpenGL axes `axes_gl`, centred principal point, horizontal fov 2 atan(tan_half))."""
    world = pixel_dirs_gl(tan_half, res) @ axes_gl.T
    cam = world @ c2w_cv[:3, :3]
    z = cam[..., 2]
    zs = np.where(z > 1e-8, z, 1.0)
    u = cam[..., 0] / zs * K[0, 0] + K[0, 2] - 0.5
    v = cam[..., 1] / zs * K[1, 1] + K[1, 2] - 0.5
    u = np.where(z > 1e-8, u, -10.0)
    return bilinear(img, u, v)


class Similarity:
    """x_lsrm = a * (x_world - centre), a = LOADER_SCALE * s (the loader's frame: LSRM's meshes and cameras)."""

    def __init__(self, centre, s):
        self.centre = np.asarray(centre, np.float64).reshape(3)
        self.s = float(s)
        self.a = LOADER_SCALE * self.s

    def to_lsrm(self, x):
        return self.a * (np.asarray(x, np.float64) - self.centre)

    def to_world(self, x):
        return np.asarray(x, np.float64) / self.a + self.centre

    def world_from_lsrm(self):
        M = np.eye(4)
        M[:3, :3] /= self.a
        M[:3, 3] = self.centre
        return M


# ---------------------------------------------------------------- figures

def _font(size):
    for p in ("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def titled_grid(cells, col_titles, row_titles=None, cell=256):
    """cells[r][c] uint8 (H, W, 3) -> PIL image with a title over every column and a label left of every row."""
    f = _font(max(11, cell // 18))
    hh, lw = cell // 8, (cell * 3 // 4 if row_titles else 0)
    out = Image.new("RGB", (lw + cell * len(col_titles), hh + cell * len(cells)), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for c, t in enumerate(col_titles):
        d.text((lw + c * cell + 4, hh // 4), t, fill=(0, 0, 0), font=f)
    for r, row in enumerate(cells):
        if row_titles:
            for k, line in enumerate(row_titles[r].split("\n")):
                d.text((4, hh + r * cell + 4 + k * (cell // 12)), line, fill=(0, 0, 0), font=f)
        for c, im in enumerate(row):
            out.paste(Image.fromarray(im).convert("RGB").resize((cell, cell)), (lw + c * cell, hh + r * cell))
    return out


# ---------------------------------------------------------------- prepare

def data_dir(out):
    return os.path.join(out, "lsrm_data", SCENE)


def prepare(args):
    t0 = time.time()
    with open(os.path.join(args.prep, "object.json")) as f:
        obj = json.load(f)
    with open(os.path.join(args.prep, "views", "cams.json")) as f:
        cams = json.load(f)[: args.max_views]
    c2w = np.array([c["c2w"] for c in cams], np.float64)
    K = np.array([c["K"] for c in cams], np.float64)
    rgba = [load_cond_rgba(args.prep, c["name"], args.cond).astype(np.float64) / 255 for c in cams]
    sil = [load_cond_rgba(args.prep, c["name"], "gw")[..., 3] > 127 for c in cams]
    masks = [(im[..., 3] > 0.5) | s for im, s in zip(rgba, sil)]  # the silhouette: one sphere for every --cond
    centre = np.asarray(obj["sphere_centre"], np.float64)
    radius = grow_radius(masks, c2w, K, centre, float(obj["sphere_radius"]))
    axes, tan_half, tan_each = frame_views(c2w, centre, radius, args.fov_margin)
    sim = Similarity(centre, LSRM_RADIUS / radius)
    res = args.res or auto_res(tan_half, K)

    d = data_dir(args.out)
    os.makedirs(os.path.join(d, "images", "rgb"), exist_ok=True)
    os.makedirs(os.path.join(d, "scene"), exist_ok=True)
    to_world, cells, info_views = [], [], []
    for i, (c, im) in enumerate(zip(cams, rgba)):
        w = np.clip(warp_view(im, c2w[i], K[i], axes[i], tan_half, res), 0, 1)
        a = w[..., 3:]
        rgb = w[..., :3] * a + (1 - a)  # white outside the alpha
        rgb8 = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
        a8 = (a[..., 0] * 255).round().astype(np.uint8)
        Image.fromarray(rgb8, "RGB").save(os.path.join(d, "images", "rgb", f"rgb{i:07d}.png"))
        Image.fromarray(a8, "L").save(os.path.join(d, "images", "rgb", f"mask{i:07d}.png"))
        m = np.eye(4)
        m[:3, :3] = axes[i]
        m[:3, 3] = sim.s * (c2w[i, :3, 3] - centre)  # file frame; the loader doubles it
        to_world.append(m.tolist())
        info_views.append({"name": c["name"], "image_name": c.get("image_name"), "mask_px": int((a8 > 127).sum()),
                           "dist_lsrm": float(LOADER_SCALE * np.linalg.norm(m[:3, 3])),
                           "sphere_tan_half": float(tan_each[i])})
        if not (a8 > 127).any():
            print(f"[WARN] view {c['name']}: empty mask (LSRM's centralized cropping keeps the whole image)")
        cells.append([rgb8, np.repeat(a8[..., None], 3, -1)])
    fov_deg = float(np.rad2deg(2 * np.arctan(tan_half)))
    with open(os.path.join(d, "images", "CameraRig.json"), "w") as f:
        json.dump({"intrinsic": {"width": res, "height": res, "fov": fov_deg}, "to_world": to_world}, f, indent=1)
    with open(os.path.join(d, "scene", "scene_info.json"), "w") as f:
        json.dump({"object": SCENE, "object_location": [0.0, 0.0, 0.0], "object_scale": 1, "fov": fov_deg,
                   "num_poses": len(cams)}, f, indent=1)
    with open(os.path.join(args.out, "lsrm_data", "test.txt"), "w") as f:
        f.write(SCENE + "\n")
    info = {"prep": os.path.abspath(args.prep), "cond": args.cond, "res": res, "fov_deg": fov_deg,
            "focal_px": res / (2 * tan_half), "photo_focal_px_max": float(K[:, [0, 1], [0, 1]].max()),
            "tan_half": tan_half, "centre": centre.tolist(), "radius_object_json": float(obj["sphere_radius"]),
            "radius_used": radius, "file_scale": sim.s, "loader_scale": LOADER_SCALE,
            "world_from_lsrm": sim.world_from_lsrm().tolist(), "views": info_views,
            "c2w_gl_world": [np.block([[axes[i], c2w[i, :3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist()
                             for i in range(len(cams))]}
    with open(os.path.join(args.out, "lsrm.json"), "w") as f:
        json.dump(info, f, indent=1)
    titled_grid([list(r) for r in zip(*cells)], [f"{v['name']} {v['image_name'] or ''}" for v in info_views],
                ["LSRM input\n(white bg)", "LSRM mask"], cell=192).save(os.path.join(args.out, "lsrm_inputs.jpg"),
                                                                         quality=90)
    print(f"[INFO] {len(cams)} views, cond {args.cond}, {res} px, fov {fov_deg:.2f} deg, radius {radius:.4g} "
          f"(object.json {obj['sphere_radius']:.4g}), LSRM camera distances "
          f"{[round(v['dist_lsrm'], 3) for v in info_views]}, {time.time() - t0:.0f} s -> {args.out}")


# ---------------------------------------------------------------- run

def run(args):
    with open(os.path.join(args.out, "lsrm.json")) as f:
        n = len(json.load(f)["views"])
    views = [str(i) for i in range(n)]
    out = os.path.abspath(args.out)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1", f"--master_port={args.port}",
           "test_lrm_vol_sparse.py",
           "--exp_root", os.path.join(out, "exp"), "--exp_name", EXP_NAME,
           "--mvencoder_type", "plucker", "--batch_size_per_gpu", "1", "--num_workers", "1",
           "--data_path", os.path.join(out, "lsrm_data") + "/", "--bbox_radius", "0.5",
           "--volume_res", "96", "--volume_upsample_scale", "4", "--output_image_res", str(RES),
           "--prediction_type", "rgb", "--volume_dim", "32", "--transformer_depth", "24",
           "--output_image_num", str(n), "--image_num_per_batch", str(n), "--seed", str(args.seed),
           "--patch_size", "8", "--num_samples_per_ray", "1024", "--embed_dim", "1024",
           "--input_image_res", "256", str(RES), "--use_weight_norm", "--mlp_depth", "3", "--mlp_geo_depth", "2",
           "--sdf_inv_std", "200", "--loss_weights_file", "sdf_init", "--dtc_white_envmap", "--use_dino", "v3",
           "--dense_pretrained_folder", "checkpoints/rgb/dense", "--relative_cam_pose", "--centralized_cropping",
           "--checkpoint", "checkpoints/rgb/sparse.pth", "--use_decomposed_embed", "--use_3d_aware_attn",
           "--fuse_all_layers", "--eva_input_views", *views, "--eva_output_views", *views, "--output_eval_json",
           "--volume_dilation_radius", "3", "--topk_multiimage", "4", "--topk_volume", "16", "--attn_winsize", "3",
           "--ocgrid_acc", "--save_mesh", "--save_texture", "--render_mesh", "--render_mesh_mode", "texture",
           "--output_texture_res", "2048", "--ocgrid_dilation_radius", "2", "--blender_bin", args.blender_bin]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=args.lsrm_root, env=env, check=True)
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump({"seconds": time.time() - t0, "cmd": cmd, "lsrm_root": args.lsrm_root}, f, indent=1)
    print(f"[INFO] LSRM {time.time() - t0:.0f} s -> {os.path.join(out, 'exp', EXP_NAME, SCENE)}")


# ---------------------------------------------------------------- export

def texture_colours(uv, tex):
    """per-vertex colour, nearest texel at uv (v up), uint8 (V, 3)."""
    h, w = tex.shape[:2]
    x = np.clip((uv[:, 0] * (w - 1)).round().astype(int), 0, w - 1)
    y = np.clip(((1 - uv[:, 1]) * (h - 1)).round().astype(int), 0, h - 1)
    return tex[y, x]


def psnr(a, b, m=None):
    e = (a.astype(np.float64) - b.astype(np.float64)) ** 2 / 255.0 ** 2
    e = e.mean() if m is None else e[m].mean()
    return float(10 * np.log10(1 / max(e, 1e-12)))


def mesh_silhouette(v, faces, c2w_gl, tan_half, res):
    """(res, res) bool: every face of the mesh (v in the camera's frame) filled with PIL, colour-blind."""
    uv, z = project_gl(v, c2w_gl, tan_half, res)
    tri = uv[np.asarray(faces)]
    tri = tri[(z[np.asarray(faces)] > 0).all(1)]
    img = Image.new("L", (res, res), 0)
    draw = ImageDraw.Draw(img)
    for t in tri:
        draw.polygon([(t[0, 0], t[0, 1]), (t[1, 0], t[1, 1]), (t[2, 0], t[2, 1])], fill=255)
    return np.asarray(img) > 127


def fit_check(args, info, v_lsrm=None, faces=None):
    """Inputs vs LSRM re-renders of the same views. The mesh mask is the mesh's own silhouette (v_lsrm, LSRM frame)
    through the written cameras; without a mesh, the non-white pixels of Blender's render (alpha is always 255)."""
    exp = os.path.join(args.out, "exp", EXP_NAME, SCENE)
    d = os.path.join(data_dir(args.out), "images", "rgb")
    c2w, tan_half, _ = read_written_cams(args.out)
    cells, labels, rows = [], [], []
    for i, v in enumerate(info["views"]):
        gt = np.asarray(Image.open(os.path.join(d, f"rgb{i:07d}.png")).convert("RGB"))
        m = np.asarray(Image.open(os.path.join(d, f"mask{i:07d}.png"))) > 127
        blank = np.full_like(gt, 255)  # keeps the columns aligned when a render is missing
        row, r = [gt, blank, blank, blank], {"view": v["name"]}
        p = os.path.join(exp, f"{i:03d}_rgb.png")
        if os.path.exists(p):
            vol = np.asarray(Image.open(p).convert("RGB").resize(gt.shape[1::-1]))
            # whole-image PSNR counts the white background: quote the in-mask one
            r.update(psnr_volume=psnr(gt, vol), psnr_volume_in_mask=psnr(gt, vol, m) if m.any() else None)
            row[1] = vol
        p = os.path.join(exp, "mesh", "mesh_rendering", f"{i:03d}_rgb.png")
        if os.path.exists(p):
            im = np.asarray(Image.open(p).convert("RGBA").resize(gt.shape[1::-1])).astype(np.float64)
            a = im[..., 3:] / 255
            mesh = (im[..., :3] * a + 255 * (1 - a)).round().astype(np.uint8)
            if v_lsrm is not None:
                mm = mesh_silhouette(v_lsrm, faces, c2w[i], tan_half, gt.shape[0])
            else:
                mm = mesh.min(-1) < 250  # fallback: white parts of the object count as background
            r.update(psnr_mesh=psnr(gt, mesh), psnr_mesh_in_mask=psnr(gt, mesh, m) if m.any() else None,
                     mask_iou_mesh=float((mm & m).sum() / max((mm | m).sum(), 1)))
            over = gt.copy()
            over[mm & ~m] = (255, 0, 0)
            over[m & ~mm] = (0, 0, 255)
            row[2:] = [mesh, over]
        rows.append(r)
        cells.append(row)
        short = {"psnr_volume_in_mask": "PSNR vol (mask)", "psnr_mesh_in_mask": "PSNR mesh (mask)",
                 "mask_iou_mesh": "IoU mesh"}
        labels.append(f"view {v['name']}\n" + "\n".join(f"{short[k]} {r[k]:.3g}" for k in short if r.get(k) is not None))
    titles = ["LSRM input", "LSRM volume render", "LSRM mesh render", "red mesh only, blue input only"]
    titled_grid(cells, titles, labels, cell=256).save(os.path.join(args.out, "fit_check.jpg"), quality=90)
    keys = ("psnr_volume", "psnr_volume_in_mask", "psnr_mesh", "psnr_mesh_in_mask", "mask_iou_mesh")
    mean = {k: float(np.mean([r[k] for r in rows if r.get(k) is not None]))
            for k in keys if any(r.get(k) is not None for r in rows)}
    return rows, mean


def export(args):
    import trimesh
    with open(os.path.join(args.out, "lsrm.json")) as f:
        info = json.load(f)
    M = np.asarray(info["world_from_lsrm"])
    exp = os.path.join(args.out, "exp", EXP_NAME, SCENE)
    uv_path = os.path.join(exp, "mesh", "mesh_uv.obj")
    tex_path = os.path.join(exp, "mesh", "mesh_uv_rgb.png")
    if os.path.exists(uv_path) and os.path.exists(tex_path):
        m = trimesh.load(uv_path, process=False, force="mesh")
        colour = texture_colours(np.asarray(m.visual.uv), np.asarray(Image.open(tex_path).convert("RGB")))
        src = uv_path
    else:
        src = os.path.join(exp, "mesh.obj")
        m = trimesh.load(src, process=False, force="mesh")
        colour = np.full((len(m.vertices), 3), 180, np.uint8)
        print(f"[WARN] no textured mesh_uv.obj: grey {src}")
    v = np.asarray(m.vertices, np.float64) @ M[:3, :3].T + M[:3, 3]
    out = trimesh.Trimesh(v, np.asarray(m.faces), vertex_colors=colour, process=False)
    out.export(os.path.join(args.out, "gen_world.ply"))
    r = np.linalg.norm(v - np.asarray(info["centre"]), axis=1) / info["radius_used"]
    rows, mean = fit_check(args, info, np.asarray(m.vertices, np.float64), np.asarray(m.faces))
    res = {"source": src, "vertices": len(v), "faces": len(out.faces),
           "watertight": bool(trimesh.Trimesh(v, out.faces, process=True).is_watertight),  # UV seams merged
           "bbox_world": [v.min(0).tolist(), v.max(0).tolist()],
           "max_dist_over_radius": float(r.max()), "cond": info["cond"], "fit": rows, "fit_mean": mean}
    with open(os.path.join(args.out, "export.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"[INFO] {len(out.faces)} faces, bbox {np.round(v.min(0), 3)} .. {np.round(v.max(0), 3)}, fit {mean}"
          f" -> {os.path.join(args.out, 'gen_world.ply')}")


# ---------------------------------------------------------------- CPU checks

def read_written_cams(out):
    """The written CameraRig.json as LSRM's loader sees it: translations (t - object_location) * 2."""
    d = data_dir(out)
    with open(os.path.join(d, "images", "CameraRig.json")) as f:
        rig = json.load(f)
    with open(os.path.join(d, "scene", "scene_info.json")) as f:
        loc = np.asarray(json.load(f)["object_location"], np.float64)
    c2w = np.asarray(rig["to_world"], np.float64)
    c2w[:, :3, 3] = (c2w[:, :3, 3] - loc) * LOADER_SCALE
    return c2w, np.tan(np.deg2rad(rig["intrinsic"]["fov"]) / 2), rig["intrinsic"]["width"]


def check(args):
    """Observed GW Gaussian centres of object k through the WRITTEN LSRM cameras: inside the written masks?"""
    with open(os.path.join(args.out, "lsrm.json")) as f:
        info = json.load(f)
    sim = Similarity(info["centre"], info["file_scale"])
    if args.ply:
        import torch
        from plyfile import PlyData
        v = PlyData.read(args.ply)["vertex"]
        xyz = np.stack([np.asarray(v[k], np.float64) for k in "xyz"], 1)
        obs = torch.load(os.path.join(args.prep, "seen.pt"), map_location="cpu", weights_only=True)["observed"].numpy()
        assert len(obs) == len(xyz), f"seen.pt has {len(obs)} rows, the PLY {len(xyz)}"
        xyz = xyz[obs]
        src = f"{args.ply} [seen.pt observed]"
    else:
        xyz = np.load(os.path.join(args.prep, "observed.npz"))["observed"]
        src = "observed.npz"
    rng = np.random.default_rng(0)
    xyz = xyz[rng.choice(len(xyz), min(args.n, len(xyz)), replace=False)]
    p = sim.to_lsrm(xyz)
    rad = np.linalg.norm(p, axis=1)
    c2w, tan_half, res = read_written_cams(args.out)
    d = os.path.join(data_dir(args.out), "images", "rgb")
    per_view, cells = [], []
    for i in range(len(c2w)):
        m = np.asarray(Image.open(os.path.join(d, f"mask{i:07d}.png"))) > 127
        uv, z = project_gl(p, c2w[i], tan_half, res)
        x, y = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        ok = (z > 0) & (x >= 0) & (x < res) & (y >= 0) & (y < res)
        inside = ok.copy()
        inside[ok] = m[y[ok], x[ok]]
        per_view.append(float(inside.mean()))
        rgb = np.asarray(Image.open(os.path.join(d, f"rgb{i:07d}.png")).convert("RGB")).copy()
        rgb[m] = (0.6 * rgb[m] + 0.4 * np.array([0, 120, 255])).astype(np.uint8)
        rgb[y[inside], x[inside]] = (0, 200, 0)
        rgb[y[ok & ~inside], x[ok & ~inside]] = (255, 0, 0)
        cells.append(rgb)
    res_d = {"points": src, "n": len(p), "inside_mask_per_view": per_view,
             "within_r0.5": float((rad <= 0.5).mean()), "within_r0.525_volume": float((np.abs(p) <= 0.525).all(1).mean()),
             "radius_quantiles_50_95_99_max": np.quantile(rad, [0.5, 0.95, 0.99, 1.0]).tolist()}
    with open(os.path.join(args.out, "check.json"), "w") as f:
        json.dump(res_d, f, indent=1)
    titles = [f"view {v['name']}: {100 * f:.1f}% in mask" for v, f in zip(info["views"], per_view)]
    titled_grid([cells[:4], cells[4:]] if len(cells) == 8 else [cells], titles[:4] if len(cells) == 8 else titles,
                ["views 0-3", "views 4-7"] if len(cells) == 8 else None, cell=320).save(
        os.path.join(args.out, "check_points.jpg"), quality=90)
    print(json.dumps(res_d, indent=1))


def gso_check(args):
    """LSRM's bundled GSO example: project its output mesh (x_world = v / 2 + object_location) with the input cameras
    and compare with the input masks; IoU near 1 = the output mesh is in the input world frame (x2)."""
    import trimesh
    scene = os.path.join(args.lsrm_root, "datasets/rgb/gso_example", args.gso_name)
    exp = os.path.join(args.lsrm_root, "experiments/sparsergb_im768_vol384_3dattn_fuseall_gso", args.gso_name)
    with open(os.path.join(scene, "images", "CameraRig.json")) as f:
        rig = json.load(f)
    with open(os.path.join(scene, "scene", "scene_info.json")) as f:
        loc = np.asarray(json.load(f)["object_location"], np.float64)
    c2w = np.asarray(rig["to_world"], np.float64)
    tan_half, R = np.tan(np.deg2rad(rig["intrinsic"]["fov"]) / 2), 384
    for name in ("mesh.obj", "mesh/mesh_uv.obj"):
        mesh = trimesh.load(os.path.join(exp, name), process=False, force="mesh")
        v = np.asarray(mesh.vertices)
        X = v / LOADER_SCALE + loc
        ious = []
        for i in args.views:
            m = Image.open(os.path.join(scene, "images", "rgb", f"mask{i:07d}.png"))
            m = np.asarray((m.getchannel("A") if "A" in m.getbands() else m.convert("L")).resize((R, R)))  # as the loader
            img = mesh_silhouette(X, mesh.faces, c2w[i], tan_half, R)  # faces filled: no vertex-density effect
            ious.append(float((img & (m > 127)).sum() / max((img | (m > 127)).sum(), 1)))
        print(f"{name}: {len(v)} vertices, |v| max {np.linalg.norm(v, axis=1).max():.3f}; mask IoU per view "
              + " ".join(f"{i}:{u:.3f}" for i, u in zip(args.views, ious)) + f" mean {np.mean(ious):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--prep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cond", default="gw", choices=CONDS, help="input views (completion/cond_views.py)")
    p.add_argument("--max_views", type=int, default=8)
    p.add_argument("--res", type=int, default=0, help="written image size; 0 = auto (the photos' focal, >= RES)")
    p.add_argument("--fov_margin", type=float, default=FOV_MARGIN)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--lsrm_root", default=DEFAULT_ROOT)
    p.add_argument("--blender_bin", default=BLENDER)
    p.add_argument("--seed", type=int, default=9)  # test_rgb.sh
    p.add_argument("--port", type=int, default=29500 + int(os.environ.get("SLURM_JOB_ID", "1")) % 1000)
    p = sub.add_parser("export")
    p.add_argument("--out", required=True)
    p = sub.add_parser("check")
    p.add_argument("--out", required=True)
    p.add_argument("--prep", required=True)
    p.add_argument("--ply", default=None, help="GW model PLY (with prep/seen.pt 'observed'); default observed.npz")
    p.add_argument("--n", type=int, default=20000)
    p = sub.add_parser("gso_check")
    p.add_argument("--lsrm_root", default=DEFAULT_ROOT)
    p.add_argument("--gso_name", default="Transformers_Age_of_Extinction_Stomp_and_Chomp_Grimlock_Figure")
    p.add_argument("--views", type=int, nargs="+", default=[0, 3, 7, 12, 16, 20, 24, 27])
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "export": export, "check": check, "gso_check": gso_check}[args.cmd](args)


if __name__ == "__main__":
    main()
