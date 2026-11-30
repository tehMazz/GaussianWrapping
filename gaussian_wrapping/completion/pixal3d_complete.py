"""Mesh-native completion, generation step (Pixal3D env): Pixal3D multi-view (TRELLIS.2 backbone) on the prep views,
the mesh placed in the scene's world frame with no registration.

    python gaussian_wrapping/completion/pixal3d_complete.py --prep <prep dir> --out <dir> [--pipeline <dir>] \
        [--max_views 8] [--faces 300000] [--seed 0]

Framing (ported from object-extraction scripts/pixal3d_baseline.py normalize): the object sphere of
completion_prepare.py (grown until its projection covers every mask), inscribed in the generation cube; the world
rotated so prep view 0 is Pixal3D's canonical front view; each view re-aimed at the centre by a pure-rotation
homography (square, centred principal point) with MARGIN_PX of border around the mask at COND_RES.
Writes <out>/views (Pixal3D input), <out>/gen_world.ply (the to_glb mesh: remeshed, decimated; world frame, per-vertex base colour),
<out>/gen_world.glb (to_glb export: remeshed, PBR texture, world frame), <out>/pixal3d.json.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PIXAL3D = os.path.join(REPO, "Pixal3D")
sys.path.insert(0, PIXAL3D)
sys.path.insert(0, HERE)  # frame.py only: gaussian_wrapping/ (utils, scene, ...) stays off the path
os.environ.setdefault("ATTN_BACKEND", "flash_attn")

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

from cond_views import CONDS, load_cond_rgba
from frame import ObjectFrame

COND_RES, MARGIN_PX = 1024, 65
FRONT = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
GLB_TO_GEN = np.diag([1.0, -1.0, -1.0, 1.0])  # to_glb writes (x, z, -y) of the latent axes
DEFAULT_PIPELINE = os.path.join(HERE, "pixal3d_pipeline")


def look_at(eye, target, up):
    f = F.normalize(target - eye, dim=-1)
    x = F.normalize(torch.cross(f, up, dim=-1), dim=-1)
    return torch.stack([x, torch.cross(-f, x, dim=-1), -f], dim=-1)


def frame_views(masks, c2w, K, centre, radius):
    """pixal3d_baseline.mask_frame with a given centre: radius grown to cover every mask ray; Blender axes per view
    aimed at the centre (roll kept); the farthest mask pixel's half-FoV tangent."""
    eye = c2w[:, :3, 3]
    axes = look_at(eye, centre, -c2w[:, :3, 1])
    tan_half = []
    for i in range(len(masks)):
        rows, cols = masks[i].nonzero(as_tuple=True)
        pix = torch.stack([cols + 0.5, rows + 0.5, torch.ones_like(rows, dtype=torch.float64)], 1)
        ray = F.normalize(pix @ torch.linalg.inv(K[i]).T @ c2w[i, :3, :3].T, dim=1)
        q = centre - eye[i]
        radius = torch.maximum(radius, (q - (ray @ q)[:, None] * ray).norm(dim=1).max())
        cam = ray @ axes[i]
        assert (cam[:, 2] < 0).all(), "a mask pixel is behind the view re-aimed at the centre"
        tan_half.append((cam[:, :2].abs() / -cam[:, 2:]).max())
    return radius, axes, torch.stack(tan_half)


def normalize(images, masks, c2w, K, centre, radius):
    """-> RGBA views (n, 4, R, R), transforms.json frames, (R_world_to_gen, scale, centre)."""
    n, _, H, W = images.shape
    radius, axes, tan_half = frame_views(masks, c2w, K, centre, radius)
    eye = c2w[:, :3, 3]
    R = FRONT @ axes[0].T
    scale = 0.49999 / radius
    tan_half = tan_half / (1 - 2 * MARGIN_PX / COND_RES)
    j = torch.arange(COND_RES, dtype=torch.float64) + 0.5
    v, u = torch.meshgrid(j, j, indexing="ij")
    ndc = torch.stack([(u - COND_RES / 2), -(v - COND_RES / 2)], -1) * (2 / COND_RES)
    ray = ndc[None] * tan_half[:, None, None, None]
    world = torch.einsum("nij,nhwj->nhwi", axes, torch.cat([ray, -torch.ones_like(ray[..., :1])], -1))
    orig = torch.einsum("nji,nhwj->nhwi", c2w[:, :3, :3], world)
    z = orig[..., 2:].clamp_min(1e-8)
    uv = orig[..., :2] / z * K[:, None, None, [0, 1], [0, 1]] + K[:, None, None, [0, 1], [2, 2]]
    grid = uv / uv.new_tensor([W, H]) * 2 - 1
    grid = torch.where(orig[..., 2:] > 0, grid, torch.full_like(grid, 2.0))
    rgba = torch.cat([images, masks[:, None].to(images.dtype)], 1)
    rgba = F.grid_sample(rgba.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=False)
    rot = torch.einsum("ij,njk->nik", R, axes)
    pos = scale * (eye - centre) @ R.T
    frames = [{"file_path": f"view{i:02d}.png", "name": f"view{i:02d}", "camera_angle_x": float(2 * torch.atan(tan_half[i])),
               "transform_matrix": torch.cat([torch.cat([rot[i], pos[i, :, None]], 1),
                                              rot.new_tensor([[0, 0, 0, 1]])]).tolist()} for i in range(n)]
    return rgba, frames, (R, float(scale), centre), float(radius)


def base_colour_at_vertices(glb):
    """per-vertex base colour of a to_glb mesh (texture sampled at the vertex uv), uint8 (V, 3)."""
    tex = np.asarray(glb.visual.material.baseColorTexture.convert("RGB"))
    uv = np.asarray(glb.visual.uv)
    h, w = tex.shape[:2]
    x = np.clip((uv[:, 0] * (w - 1)).round().astype(int), 0, w - 1)
    y = np.clip(((1 - uv[:, 1]) * (h - 1)).round().astype(int), 0, h - 1)
    return tex[y, x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pipeline", default=os.environ.get("PIXAL3D_PIPELINE", DEFAULT_PIPELINE))
    ap.add_argument("--max_views", type=int, default=8)
    ap.add_argument("--faces", type=int, default=300000, help="to_glb decimation target")
    ap.add_argument("--texture", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond", default="gw", choices=CONDS, help="input views (completion/cond_views.py)")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "views"), exist_ok=True)
    t0 = time.time()

    with open(os.path.join(args.prep, "object.json")) as f:
        obj = json.load(f)
    with open(os.path.join(args.prep, "views", "cams.json")) as f:
        cams = json.load(f)[: args.max_views]
    H, W = cams[0]["H"], cams[0]["W"]
    rgba = [load_cond_rgba(args.prep, c["name"], args.cond) for c in cams]
    assert all(im.shape[:2] == (H, W) for im in rgba), "prep views must share one resolution"
    images = torch.from_numpy(np.stack([im[..., :3] for im in rgba])).permute(0, 3, 1, 2).double() / 255
    masks = torch.from_numpy(np.stack([im[..., 3] > 127 for im in rgba]))
    c2w = torch.tensor([c["c2w"] for c in cams], dtype=torch.float64)
    K = torch.tensor([c["K"] for c in cams], dtype=torch.float64)
    centre = torch.tensor(obj["sphere_centre"], dtype=torch.float64)
    views, frames, (R, scale, centre), radius = normalize(images, masks, c2w, K, centre,
                                                          torch.tensor(obj["sphere_radius"], dtype=torch.float64))
    for fr, im in zip(frames, views):
        Image.fromarray((im.permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8), "RGBA").save(
            os.path.join(args.out, "views", fr["file_path"]))
    with open(os.path.join(args.out, "views", "transforms.json"), "w") as f:
        json.dump({"mesh_scale": 1.0, "frames": frames}, f, indent=1)
    world_from_gen = np.eye(4)
    world_from_gen[:3, :3] = R.numpy().T / scale
    world_from_gen[:3, 3] = centre.numpy()

    import o_voxel  # before inference_mv (FlexGEMM autotune cache, see Pixal3D/leonardo/gen_object.py upstream)
    import inference_mv as IM
    pipeline = IM.init_pipeline(model_path=args.pipeline, config_file="pipeline_mv.json")
    mv = IM.load_views(os.path.join(args.out, "views"), rembg=None)
    IM.check_main_view(mv)
    t1 = time.time()
    meshes, (_, _, res) = pipeline.run_mv(mv, seed=args.seed, return_latent=True)
    m = meshes[0]
    t2 = time.time()

    glb = o_voxel.postprocess.to_glb(
        vertices=m.vertices, faces=m.faces, attr_volume=m.attrs, coords=m.coords, attr_layout=pipeline.pbr_attr_layout,
        grid_size=res, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=args.faces,
        texture_size=args.texture, remesh=True, remesh_band=1, remesh_project=0, use_tqdm=False)
    t3 = time.time()
    colour = base_colour_at_vertices(glb)
    glb.apply_transform(world_from_gen @ GLB_TO_GEN)
    glb.export(os.path.join(args.out, "gen_world.glb"))
    out = trimesh.Trimesh(np.asarray(glb.vertices), np.asarray(glb.faces), vertex_colors=colour, process=False)
    out.export(os.path.join(args.out, "gen_world.ply"))
    info = {"views": [c["name"] for c in cams], "cond": args.cond, "radius_used": radius, "world_from_gen": world_from_gen.tolist(),
            "vertices": len(out.vertices), "faces": len(out.faces),
            "watertight": bool(trimesh.Trimesh(out.vertices, out.faces, process=True).is_watertight),  # UV seams merged
            "seconds": {"load": t1 - t0, "generate": t2 - t1, "export": t3 - t2},
            "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    with open(os.path.join(args.out, "pixal3d.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[INFO] {len(out.faces)} faces (watertight {info['watertight']}), generate {t2 - t1:.0f} s, "
          f"export {t3 - t2:.0f} s, peak {info['peak_gb']:.1f} GB -> {args.out}")


if __name__ == "__main__":
    main()
