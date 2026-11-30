"""nvdiffrast renders of meshes for the completion results: before (GW label-k mesh) | after (shaded) | after (colour),
at the prep views and on an orbit around the object (completion/gw_utils.orbit_cameras' layout)."""
import json
import math
import os

import numpy as np
import torch
from PIL import Image

NEAR, FAR = 1e-2, 1e3


def _clip(v, w2c, K, W, H):
    cam = v @ w2c[:3, :3].T + w2c[:3, 3]
    x, y, z = cam.unbind(-1)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return torch.stack([2 * fx / W * x + (2 * cx / W - 1) * z, 2 * fy / H * y + (2 * cy / H - 1) * z,
                        (FAR + NEAR) / (FAR - NEAR) * z - 2 * FAR * NEAR / (FAR - NEAR), z], -1)[None].contiguous(), cam


def render_mesh(ctx, mesh, w2c, K, W, H, colour=True, bg=1.0):
    """(H, W, 3) float in [0, 1], background grey level bg (white), headlight Lambert shading (times vertex colour if colour)."""
    import nvdiffrast.torch as dr
    v = torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32, device="cuda")
    f = torch.as_tensor(np.asarray(mesh.faces), dtype=torch.int32, device="cuda").contiguous()
    w2c_t = torch.as_tensor(w2c, dtype=torch.float32, device="cuda")
    K_t = torch.as_tensor(K, dtype=torch.float32, device="cuda")
    clip, cam = _clip(v, w2c_t, K_t, W, H)
    rast, _ = dr.rasterize(ctx, clip, f, (H, W))
    n = torch.as_tensor(np.asarray(mesh.vertex_normals), dtype=torch.float32, device="cuda") @ w2c_t[:3, :3].T
    attr = [torch.nn.functional.normalize(n, dim=-1), torch.nn.functional.normalize(cam, dim=-1)]
    if colour and getattr(mesh.visual, "vertex_colors", None) is not None and len(mesh.visual.vertex_colors):
        attr.append(torch.as_tensor(np.asarray(mesh.visual.vertex_colors)[:, :3] / 255.0, dtype=torch.float32, device="cuda"))
    else:
        attr.append(torch.full((len(v), 3), 0.8, device="cuda"))
    out, _ = dr.interpolate(torch.cat(attr, -1)[None].contiguous(), rast, f)
    nn_, view, col = out[..., :3], out[..., 3:6], out[..., 6:9]
    shade = 0.35 + 0.65 * (nn_ * view).sum(-1, keepdim=True).abs()
    img = torch.where(rast[..., 3:] > 0, col * shade, torch.full_like(col, bg))
    img = dr.antialias(img.contiguous(), rast, clip, f)
    return img[0].clamp(0, 1).cpu().numpy()  # rows from the top: OpenCV y down maps to ndc y up = row 0 (gabri)


def look_at_w2c(eye, target, up):
    f = target - eye
    f = f / np.linalg.norm(f)
    x = np.cross(f, up)
    x = x / np.linalg.norm(x)
    y = np.cross(f, x)
    w2c = np.eye(4)
    w2c[:3, :3] = np.stack([x, y, f], 0)
    w2c[:3, 3] = -w2c[:3, :3] @ eye
    return w2c


def orbit(frame, cams, n=8, elevations=(20.0, -30.0)):
    c0 = cams[0]
    K, W, H = np.array(c0["K"]), c0["W"], c0["H"]
    centre, up = frame.centre, frame.R[:, 2]
    fov = 2 * math.atan(min(W / (2 * K[0, 0]), H / (2 * K[1, 1])))
    dist = 1.1 * 0.49 * frame.scale / math.tan(fov / 2)  # the object sphere fills the shorter side
    out = []
    for el in elevations:
        for i in range(n):
            a = 2 * math.pi * i / n
            d = math.cos(math.radians(el)) * (math.cos(a) * frame.R[:, 0] + math.sin(a) * frame.R[:, 1]) \
                + math.sin(math.radians(el)) * up
            out.append((f"el{int(el):+03d}_az{int(round(math.degrees(a))):03d}",
                        look_at_w2c(centre + dist * d, centre, up), K, W, H))
    return out


@torch.no_grad()
def render_before_after(before, after, frame, prep, out_dir, grid_path):
    import nvdiffrast.torch as dr
    ctx = dr.RasterizeCudaContext()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(prep, "views", "cams.json")) as f:
        cams = json.load(f)
    shots = [(f"view{c['name']}", np.linalg.inv(np.array(c["c2w"])), np.array(c["K"]), c["W"], c["H"]) for c in cams]
    shots += orbit(frame, cams)
    rows = []
    for name, w2c, K, W, H in shots:
        row = np.concatenate([render_mesh(ctx, before, w2c, K, W, H, colour=False),
                              render_mesh(ctx, after, w2c, K, W, H, colour=False),
                              render_mesh(ctx, after, w2c, K, W, H, colour=True)], 1)
        Image.fromarray((row * 255).round().astype(np.uint8)).save(os.path.join(out_dir, f"{name}.png"))
        rows.append(row[::2, ::2])
    width = min(r.shape[1] for r in rows)
    Image.fromarray((np.concatenate([r[:, :width] for r in rows], 0) * 255).round().astype(np.uint8)).save(grid_path)
    print(f"[INFO] {len(shots)} renders (before | after shaded | after colour) -> {out_dir}, {grid_path}")
