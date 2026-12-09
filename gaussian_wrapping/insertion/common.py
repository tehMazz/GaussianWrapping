"""Shared helpers for object insertion (INS, docs/handoff/HANDOFF_INSERTION.md): PLY dicts, cameras, GW renders, grids.

Gaussian dicts follow VoxHammer/adaptation/scene_object.py (read_gs_ply): xyz (N,3), f_dc (N,3), f_rest (N,3*(K-1))
channel-major, opacity logit (N,1), scale log (N,3), rot raw wxyz (N,4). The PLYs are export_3dgs_ply.py's
(3D filter baked): render with kernel 0.

Numpy-only parts (PLY io, cameras, transforms, grids) work on the login node; render_* need the GW env + a GPU.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GW = os.path.dirname(HERE)
REPO = os.path.dirname(GW)
for p in (GW, os.path.join(REPO, "VoxHammer", "adaptation")):
    if p not in sys.path:
        sys.path.insert(0, p)

import scene_object as so  # noqa: E402  (numpy-only at import)

read_gs_ply, write_gs_ply, gs_subset, gs_concat, gs_len = so.read_gs_ply, so.write_gs_ply, so.gs_subset, so.gs_concat, so.gs_len
quat_mul, mat_to_quat, quat_to_mat = so.quat_mul, so.mat_to_quat, so.quat_to_mat
SH_C0 = 0.28209479177387814


def log(*a):
    print("[ins]", *a, flush=True)


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sh0_rgb(g):
    return np.clip(g["f_dc"] * SH_C0 + 0.5, 0, None)


def rgb_sh0(rgb):
    return (rgb - 0.5) / SH_C0


def to_sh0(g):
    """drop view-dependent SH (tonight's SH decision: no SH rotation exists in the repo)."""
    out = dict(g)
    out["f_rest"] = np.zeros((gs_len(g), 0), np.float32)
    return out


def apply_similarity(g, A, s, t):
    """x -> s A x + t (SH must be SH0: call to_sh0 first)."""
    return so.gs_apply_similarity(g, A, s, t, drop_sh_rest=False)


def json_dump(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


# --------------------------------------------------------------------------------------------- cameras
def load_cams(path):
    """opencv_cameras.json -> list of dicts (name, w2c 4x4, fx, fy, cx, cy, W, H, file_path), name-sorted."""
    return so.load_colmap_cams(path)


def cam_centre(c):
    return np.linalg.inv(c["w2c"])[:3, 3]


def cam_forward(c):
    return np.linalg.inv(c["w2c"])[:3, 2]  # OpenCV +z looks forward


def scaled_cam(c, W=None, H=None):
    """same camera at another resolution (keeps the FoV)."""
    c = dict(c)
    if W is None:
        return c
    sx, sy = W / c["W"], H / c["H"]
    c.update(fx=c["fx"] * sx, fy=c["fy"] * sy, cx=c["cx"] * sx, cy=c["cy"] * sy, W=int(W), H=int(H))
    return c


def look_at_w2c(eye, target, up):
    """OpenCV w2c: x right, y down, z forward."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    z = unit(target - eye)
    x = unit(np.cross(z, up))  # right = forward x up; y = z x x = down
    if not np.isfinite(x).all():
        x = unit(np.cross(z, np.array([1.0, 0, 0])))
    y = np.cross(z, x)
    R = np.stack([x, y, z], 0)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ eye
    return M


def make_cam(w2c, fx, fy, W, H, name="v"):
    return {"name": name, "w2c": np.asarray(w2c, np.float64), "fx": float(fx), "fy": float(fy), "cx": W / 2.0,
            "cy": H / 2.0, "W": int(W), "H": int(H), "file_path": ""}


def project(c, X):
    """world points (N,3) -> pixel uv (N,2), z (N,)."""
    X = np.asarray(X, np.float64)
    Xc = X @ c["w2c"][:3, :3].T + c["w2c"][:3, 3]
    z = Xc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = c["fx"] * Xc[:, 0] / zs + c["cx"]
    v = c["fy"] * Xc[:, 1] / zs + c["cy"]
    return np.stack([u, v], 1), z


def orbit_cams(centre, up, ref, radius, elev_deg, n, fx_scale=1.0, W=None, H=None, start_dir=None, phase_deg=0.0):
    """n cameras on a circle around centre (up axis), looking at centre; intrinsics from ref."""
    up = unit(up)
    if start_dir is None:
        start_dir = np.array([1.0, 0, 0])
    d0 = unit(start_dir - np.dot(start_dir, up) * up)
    d1 = np.cross(up, d0)
    W = W or ref["W"]
    H = H or ref["H"]
    fx = ref["fx"] * W / ref["W"] * fx_scale
    fy = ref["fy"] * H / ref["H"] * fx_scale
    cams = []
    for i in range(n):
        a = math.radians(phase_deg) + 2 * math.pi * i / n
        e = math.radians(elev_deg)
        d = math.cos(e) * (math.cos(a) * d0 + math.sin(a) * d1) + math.sin(e) * up
        eye = centre + radius * d
        cams.append(make_cam(look_at_w2c(eye, centre, up), fx, fy, W, H, name=f"orbit{i:03d}"))
    return cams


# --------------------------------------------------------------------------------------------- GW render
_PIPE = None


def pipe():
    global _PIPE
    if _PIPE is None:
        from argparse import ArgumentParser
        from arguments import PipelineParams
        p = ArgumentParser()
        pp = PipelineParams(p)
        _PIPE = pp.extract(p.parse_args([]))
    return _PIPE


def gw_model(g, requires_grad=False):
    """GaussianModel from a dict (no 3D filter: exported PLYs have it baked)."""
    import torch
    import torch.nn as nn
    from scene import GaussianModel
    n = gs_len(g)
    k = g["f_rest"].shape[1] // 3
    deg = int(round(math.sqrt(k + 1))) - 1
    m = GaussianModel(deg)
    T = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float, device="cuda")
    m._xyz = nn.Parameter(T(g["xyz"]), requires_grad=requires_grad)
    m._features_dc = nn.Parameter(T(g["f_dc"]).reshape(n, 1, 3).contiguous(), requires_grad=requires_grad)
    rest = g["f_rest"].reshape(n, 3, k).transpose(0, 2, 1) if k else np.zeros((n, 0, 3), np.float32)
    m._features_rest = nn.Parameter(T(rest).contiguous(), requires_grad=requires_grad)
    m._opacity = nn.Parameter(T(g["opacity"]), requires_grad=requires_grad)
    m._scaling = nn.Parameter(T(g["scale"]), requires_grad=requires_grad)
    m._rotation = nn.Parameter(T(g["rot"]), requires_grad=requires_grad)
    m.use_mip_filter = False
    m.learn_occupancy = False
    m.use_gaussian_features = False
    m.use_confidence = False
    m._confidence = torch.empty(0)
    m.extras, m._extras_default = {}, {}
    m.active_sh_degree = deg
    return m


def gw_dict(m):
    """GaussianModel -> dict (numpy)."""
    n = m._xyz.shape[0]
    rest = m._features_rest.detach().cpu().numpy()  # (n, k, 3)
    return {"xyz": m._xyz.detach().cpu().numpy(), "f_dc": m._features_dc.detach().cpu().numpy().reshape(n, 3),
            "f_rest": rest.transpose(0, 2, 1).reshape(n, -1), "opacity": m._opacity.detach().cpu().numpy(),
            "scale": m._scaling.detach().cpu().numpy(), "rot": m._rotation.detach().cpu().numpy()}


def minicam(c, znear=0.01, zfar=1e4):
    import torch
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix
    W, H = int(c["W"]), int(c["H"])
    fovx = 2 * math.atan(W / (2 * c["fx"]))
    fovy = 2 * math.atan(H / (2 * c["fy"]))
    wvt = torch.tensor(np.asarray(c["w2c"], np.float32)).T.cuda()
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
    full = wvt.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    return MiniCam(W, H, fovy, fovx, znear, zfar, wvt, full)


def render(m, c, bg=(0.0, 0.0, 0.0), depth=False, colors=None, grad=False):
    """-> dict rgb (3,H,W), alpha (H,W)[, depth (H,W) median z, 0 where alpha < 0.5]."""
    import torch
    from gaussian_renderer.ours import render_ours
    cam = c if not isinstance(c, dict) else minicam(c)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = render_ours(cam, m, pipe(), torch.tensor(bg, dtype=torch.float32, device="cuda"), kernel_size=0.0,
                          require_depth=depth, colors_precomp=colors)
    r = {"rgb": out["render"], "alpha": out["alpha"][0]}
    if depth:
        z = out["median_depth"][0]
        r["depth"] = torch.where(r["alpha"] < 0.5, torch.zeros_like(z), z)
    return r


def to_u8(t):
    import torch
    if isinstance(t, torch.Tensor):
        t = t.detach().float().cpu().numpy()
    if t.ndim == 3 and t.shape[0] in (1, 3):
        t = t.transpose(1, 2, 0)
    return (np.clip(t, 0, 1) * 255 + 0.5).astype(np.uint8)


def save_png(path, arr):
    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(arr).save(path)


def load_rgb(path, size=None):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != tuple(size):
        im = im.resize(tuple(size), Image.LANCZOS)
    return np.asarray(im)


def titled_grid(rows, titles, path, width=360, row_titles=None, quality=90):
    """rows: list of lists of HxWx3 uint8; every column gets a title (house rule)."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
    ims = [[Image.fromarray(x).resize((width, int(round(x.shape[0] * width / x.shape[1]))), Image.LANCZOS)
            for x in r] for r in rows]
    h = max(im.height for r in ims for im in r)
    ncol = max(len(r) for r in ims)
    left = max(120, 9 * max(len(t) for t in row_titles)) if row_titles else 0
    hdr = 26
    canvas = Image.new("RGB", (left + width * ncol, hdr + h * len(ims)), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for j, s in enumerate(titles):
        d.text((left + j * width + 4, 5), s, fill=(0, 0, 0), font=font)
    for i, r in enumerate(ims):
        if row_titles:
            d.text((4, hdr + i * h + h // 2 - 8), row_titles[i], fill=(0, 0, 0), font=font)
        for j, im in enumerate(r):
            canvas.paste(im, (left + j * width, hdr + i * h))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    canvas.save(path, quality=quality)
    return path


FFMPEG = os.environ.get("FFMPEG", "/leonardo_scratch/fast/IscrC_EditGS/envs/aurafusion_official/bin/ffmpeg")
if not os.path.exists(FFMPEG):  # another machine (BakerH VM): the ffmpeg on the PATH, else imageio-ffmpeg's
    import shutil
    FFMPEG = shutil.which("ffmpeg") or FFMPEG
    if not os.path.exists(FFMPEG):
        try:
            import imageio_ffmpeg
            FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001  (write_video then fails with the path in its message)
            pass


def write_video(frames_u8, path, fps=24):
    """H.264 mp4 through the repo's static ffmpeg (compose_videos.py's encoder)."""
    import subprocess
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    frames_u8 = list(frames_u8)
    h, w = frames_u8[0].shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames_u8:
        p.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


# ------------------------------------------------------------------------------------------- SH rotation
def sh_basis(dirs, deg=3):
    """(N, 3) unit directions -> (N, (deg+1)^2) values of the repo's real SH basis: the polynomials and signs of
    utils/sh_utils.eval_sh (the rasterizer's convention), in numpy (importing torch on the login node is slow)."""
    d = np.asarray(dirs, np.float64)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    C1 = 0.4886025119029199
    C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
    C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
          1.445305721320277, -0.5900435899266435]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    cols = [np.full_like(x, SH_C0)]
    if deg > 0:
        cols += [-C1 * y, C1 * z, -C1 * x]
    if deg > 1:
        cols += [C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy)]
    if deg > 2:
        cols += [C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy),
                 C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy),
                 C3[6] * x * (xx - 3 * yy)]
    return np.stack(cols, 1)


def sh_rotation_matrix(R, deg=3, n=4000, seed=0):
    """X (k, k) with  Y(d) X = Y(R^T d)  for all unit d: coefficients f' = X f make a Gaussian rotated by R look,
    from direction d, as the original looked from R^T d. Exact (each band is closed under rotation)."""
    rng = np.random.default_rng(seed)
    d = unit(rng.normal(size=(n, 3)))
    A = sh_basis(d, deg)
    B = sh_basis(d @ np.asarray(R, np.float64), deg)  # rows: (R^T d)^T = d^T R
    X = np.linalg.lstsq(A, B, rcond=None)[0]
    return X


def sh_rotate_rest(f_rest, R):
    """f_rest (N, 3*(K-1)) channel-major (degree from K) -> rotated by R (proper rotation)."""
    if f_rest.shape[1] == 0:
        return f_rest
    km1 = f_rest.shape[1] // 3
    deg = int(round(math.sqrt(km1 + 1))) - 1
    X = sh_rotation_matrix(R, deg)[1:, 1:]  # the DC term is rotation invariant (X[0,0] = 1)
    fr = f_rest.reshape(-1, 3, km1).astype(np.float64)
    return np.einsum("ij,ncj->nci", X, fr).reshape(len(f_rest), -1).astype(np.float32)


def apply_similarity_sh(g, A, s, t):
    """x -> s A x + t, keeping view-dependent SH (rotated with sh_rotate_rest)."""
    rest = g["f_rest"]
    g0 = dict(g)
    g0["f_rest"] = np.zeros_like(rest)
    out = so.gs_apply_similarity(g0, A, s, t, drop_sh_rest=False)
    out["f_rest"] = sh_rotate_rest(rest, A)
    return out
