"""GW-env helpers for the completion scripts: model surgery without an optimizer, model dirs, orbit cameras."""
import math
import os
import shutil

import numpy as np
import torch
import torch.nn as nn

from completion.mesh_render import look_at_w2c
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix

SH_C0 = 0.28209479177387814


def rgb_to_sh0(rgb):
    return (rgb - 0.5) / SH_C0


def sh0_to_rgb(sh):
    return sh * SH_C0 + 0.5


def _rows(name, gaussians, n):
    """the per-Gaussian tensor `name` (n rows) or None (absent / disabled feature)."""
    t = getattr(gaussians, name, None)
    return t if isinstance(t, torch.Tensor) and t.dim() > 0 and t.shape[0] == n else None


PARAMS = ["_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation",
          "_base_occupancy", "_occupancy_shift", "_gaussian_features", "_confidence"]


def keep_rows(gaussians, keep):
    """Drops the rows with keep == False from every per-Gaussian tensor (no optimizer needed)."""
    n = gaussians._xyz.shape[0]
    for name in PARAMS:
        t = _rows(name, gaussians, n)
        if t is not None:
            setattr(gaussians, name, nn.Parameter(t.detach()[keep].clone(), requires_grad=t.requires_grad))
    if hasattr(gaussians, "filter_3D") and gaussians.filter_3D.shape[0] == n:
        gaussians.filter_3D = gaussians.filter_3D[keep]
    gaussians._prune_extras(keep)


def append_rows(gaussians, new, parent_idx):
    """new: dict of raw tensors for _xyz, _features_dc, _features_rest, _opacity, _scaling, _rotation (+ filter_3D);
    every other per-Gaussian tensor and the extras (labels) are copied from parent_idx."""
    n_old = gaussians._xyz.shape[0]
    for name in PARAMS:
        t = _rows(name, gaussians, n_old)
        if t is None:
            continue
        add = new[name] if name in new else t.detach()[parent_idx]
        setattr(gaussians, name, nn.Parameter(torch.cat([t.detach(), add.to(t)], 0), requires_grad=t.requires_grad))
    if hasattr(gaussians, "filter_3D") and gaussians.filter_3D.shape[0] == n_old:
        gaussians.filter_3D = torch.cat([gaussians.filter_3D, new["filter_3D"].to(gaussians.filter_3D)], 0)
    gaussians._extend_extras(len(parent_idx), parent_idx)


def save_model(gaussians, model_src, out_dir, iteration):
    """<out_dir>/point_cloud/iteration_<it>/{point_cloud.ply, labels.pt} + cfg_args / cameras.json of the source."""
    gaussians.save_ply(os.path.join(out_dir, "point_cloud", f"iteration_{iteration}", "point_cloud.ply"))
    for f in ("cfg_args", "cameras.json"):
        src = os.path.join(model_src, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, f))


def minicam(w2c, W, H, fovx, fovy, znear=0.01, zfar=100.0):
    wvt = torch.tensor(w2c, dtype=torch.float32).T.cuda()
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
    full = wvt.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    return MiniCam(W, H, fovy, fovx, znear, zfar, wvt, full)


def orbit_cameras(frame, ref_cam, train_cams, n=8, elevations=(20.0, -30.0)):
    """n views per elevation on a circle around the object centre (up = frame z) with the reference camera's
    intrinsics, at the distance where the object sphere fills the shorter image side."""
    centre, up = frame.centre, frame.R[:, 2]
    W, H = int(ref_cam.image_width), int(ref_cam.image_height)
    radius = 0.49 * frame.scale  # the object sphere (frame.PAD_FILL / 2 of the cube edge)
    dist = 1.1 * radius / math.tan(min(ref_cam.FoVx, ref_cam.FoVy) / 2)  # it fills the shorter side
    x0, y0 = frame.R[:, 0], frame.R[:, 1]
    cams = []
    for el in elevations:
        for i in range(n):
            a = 2 * math.pi * i / n
            d = math.cos(math.radians(el)) * (math.cos(a) * x0 + math.sin(a) * y0) + math.sin(math.radians(el)) * up
            eye = centre + dist * d
            cams.append((f"el{int(el):+03d}_az{int(round(math.degrees(a))):03d}",
                         minicam(look_at_w2c(eye, centre, up), W, H, ref_cam.FoVx, ref_cam.FoVy)))
    return cams
