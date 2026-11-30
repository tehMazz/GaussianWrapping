"""gen7 study: a generator's output -> the raw Gaussian file (numpy only at import; usable from any generator's env).

    sys.path.insert(0, "<repo>/gaussian_wrapping/completion")
    from gen_io import UP_GLB, UP_TRELLIS_PLY, from_3dgs_ply, from_mesh_file, from_trellis_gaussian, save_raw
    save_raw("<run>/gen_gs_raw.npz", **from_trellis_gaussian(gs))                    # TRELLIS-family Gaussians
    save_raw("<run>/gen_gs_raw.npz", **from_3dgs_ply("gs.ply"), up=UP_TRELLIS_PLY)   # a standard 3DGS PLY
    save_raw("<run>/gen_gs_raw.npz", **from_mesh_file("mesh.glb"), up=UP_GLB)        # mesh-only (TRELLIS.2 family)
or, on a file the generator's own script wrote (any env with numpy + plyfile / trimesh):
    python gaussian_wrapping/completion/gen_io.py (--ply <3dgs.ply> | --mesh <mesh.glb>) --out <run>/gen_gs_raw.npz \
        [--up 0 -1 0] [--n 200000] [--seed 0]

save_raw writes gen_gs_raw.npz = the Gaussians in the GENERATOR's frame (completion/register.py then finds the
similarity to our scene and writes the world-frame gen_gs.npz that union.py / completion_gs.py read):
  xyz (N,3) f4; scale (N,3) f4 activated, units of xyz; rotation (N,4) f4 unit quaternion (w,x,y,z);
  opacity (N,) f4 activated in [0,1]; f_dc (N,3) f4 raw SH0 coefficient (rgb = 0.5 + SH_C0 * f_dc);
  optional up (3,) f4: the generator's up axis in its frame, only when it makes upright objects (TRELLIS family:
  UP_TRELLIS = [0,0,1] for its Gaussians; UP_TRELLIS_PLY / UP_GLB for the files it exports);
  optional cam_c2w (n,4,4) f4 OpenCV camera-to-world of the input views in the generator's frame + cam_names (n,) str
  = the prep view names ("00".."07"), when the generator returns poses.
The from_* helpers return a dict of save_raw's keyword arguments.
"""
import os

import numpy as np

SH_C0 = 0.28209479177387814
RAW_KEYS = ("xyz", "scale", "rotation", "opacity", "f_dc")
# up axis of a TRELLIS-family output, by where it is read: the Gaussian object lives in the z-up cube;
# Gaussian.save_ply turns it to (x, -z, y) by default; to_glb writes the glTF y-up mesh (x, z, -y)
UP_TRELLIS, UP_TRELLIS_PLY, UP_GLB = (0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (0.0, 1.0, 0.0)
OPACITY_SLACK = 0.5  # opacities this far outside [0, 1] are logits, not rounding: an error instead of a clip


def rgb_to_f_dc(rgb01):
    return (np.asarray(rgb01, np.float64) - 0.5) / SH_C0


def f_dc_to_rgb(f_dc):
    return 0.5 + SH_C0 * np.asarray(f_dc, np.float64)


def _np(a):
    """array-like or torch tensor (any device / precision / grad; torch itself is never imported) -> numpy."""
    return a.detach().float().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


def _check(name, a, shape):
    """float array of `shape` (-1 = any length), finite -> float64."""
    a = _np(a)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name}: dtype {a.dtype} is not numeric")
    if a.ndim != len(shape) or any(s != -1 and s != d for s, d in zip(shape, a.shape)):
        raise ValueError(f"{name}: shape {a.shape}, expected {tuple('N' if s == -1 else s for s in shape)}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: {int((~np.isfinite(a)).sum())} non-finite values")
    return a.astype(np.float64)


def save_raw(path, xyz, scale, rotation, opacity, f_dc=None, rgb=None, up=None, cam_c2w=None, cam_names=None):
    """Validate and write the raw generator file (module docstring; the run dir is created). Exactly one of f_dc (raw
    SH0) / rgb (in [0,1]). Arrays or torch tensors; an (N,1) opacity is flattened. Quaternions are normalised, opacity
    is clipped to [0,1]. ValueError on wrong shapes, non-finite values and values that are not activated (scale <= 0,
    opacity more than OPACITY_SLACK outside [0,1], 0..255 colours). -> the dict written."""
    if (f_dc is None) == (rgb is None):
        raise ValueError("give exactly one of f_dc / rgb")
    xyz = _check("xyz", xyz, (-1, 3))
    n = len(xyz)
    if n == 0:
        raise ValueError("no Gaussians")
    scale, rotation = _check("scale", scale, (n, 3)), _check("rotation", rotation, (n, 4))
    opacity = _check("opacity", _np(opacity).reshape(-1), (n,))
    if rgb is not None:
        rgb = _check("rgb", rgb, (n, 3))
        if np.percentile(rgb, 99) > 4:  # SH0 colours may leave [0, 1] a little; 0..255 colours would clip to white
            raise ValueError(f"rgb: range [{rgb.min():.3g}, {rgb.max():.3g}], expected about [0, 1] (0..255 colours?)")
    f_dc = _check("f_dc", f_dc, (n, 3)) if rgb is None else rgb_to_f_dc(rgb)
    flat = (scale.astype(np.float32) <= 0).any(1)  # checked as written: a tiny scale underflows to 0 in float32
    if flat.any():
        raise ValueError(f"scale: {int(flat.sum())} Gaussians with a non-positive scale (not activated?)")
    if opacity.min() < -OPACITY_SLACK or opacity.max() > 1 + OPACITY_SLACK:
        raise ValueError(f"opacity: range [{opacity.min():.3g}, {opacity.max():.3g}], expected activated values in "
                         "[0, 1] (logits? apply the sigmoid)")
    norm = np.linalg.norm(rotation, axis=1, keepdims=True)
    if (norm < 1e-8).any():
        raise ValueError(f"rotation: {int((norm < 1e-8).sum())} zero quaternions")
    out = {"xyz": xyz, "scale": scale, "rotation": rotation / norm, "opacity": np.clip(opacity, 0.0, 1.0), "f_dc": f_dc}
    if up is not None:
        up = _check("up", up, (3,))
        if np.linalg.norm(up) < 1e-8:
            raise ValueError("up: zero vector")
        out["up"] = up / np.linalg.norm(up)
    if (cam_c2w is None) != (cam_names is None):
        raise ValueError("cam_c2w and cam_names go together")
    if cam_c2w is not None:
        out["cam_c2w"] = _check("cam_c2w", cam_c2w, (-1, 4, 4))
        if len(cam_names) != len(out["cam_c2w"]):
            raise ValueError(f"cam_names: {len(cam_names)} names for {len(out['cam_c2w'])} cameras")
        if not all(isinstance(c, str) for c in cam_names):  # 0 would be written "0" and never match view "00"
            raise ValueError("cam_names: the prep view names as str ('00', '01', ...)")
        if not np.allclose(out["cam_c2w"][:, 3], [0, 0, 0, 1], atol=1e-4):
            raise ValueError("cam_c2w: the last row of a camera-to-world matrix is (0, 0, 0, 1)")
    out = {k: v.astype(np.float32) for k, v in out.items()}
    if cam_names is not None:
        out["cam_names"] = np.asarray([str(c) for c in cam_names])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def load_raw(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def from_trellis_gaussian(g):
    """TRELLIS `Gaussian` (trellis/representations/gaussian/gaussian_model.py) -> save_raw arguments, as
    completion/trellis_complete.py reads it: the get_* accessors apply the aabb, the scaling / opacity / rotation
    biases and the activations (rotation is (w,x,y,z)); _features_dc (N,1,3) is the raw SH0 coefficient. The frame
    is TRELLIS' cube [-0.5, 0.5]^3, z up (the returned `up`)."""
    def a(t):
        return t.detach().double().cpu().numpy()
    return {"xyz": a(g.get_xyz), "scale": a(g.get_scaling), "rotation": a(g.get_rotation),
            "opacity": a(g.get_opacity).reshape(-1), "f_dc": a(g._features_dc).reshape(-1, 3), "up": list(UP_TRELLIS)}


def from_3dgs_ply(path):
    """standard 3DGS point_cloud.ply (x y z, f_dc_0..2, opacity logit, scale_0..2 log, rot_0..3 wxyz) -> save_raw
    arguments (activated). f_rest is dropped. No `up`: a PLY of TRELLIS' Gaussian.save_ply has UP_TRELLIS_PLY."""
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"]

    def cols(*names):
        return np.stack([np.asarray(v[n], np.float64) for n in names], 1)
    return {"xyz": cols("x", "y", "z"), "scale": np.exp(cols("scale_0", "scale_1", "scale_2")),
            "rotation": cols("rot_0", "rot_1", "rot_2", "rot_3"),
            "opacity": 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float64))),
            "f_dc": cols("f_dc_0", "f_dc_1", "f_dc_2")}


def quat_z_to(n):
    """unit vectors (N,3) -> quaternions (N,4) (w,x,y,z) of the shortest rotation that takes +z to n."""
    n = np.asarray(n, np.float64)
    q = np.stack([1.0 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))], 1)
    q[q[:, 0] < 1e-9] = [0.0, 1.0, 0.0, 0.0]  # n = -z: half a turn about x
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def mesh_to_gaussians(vertices, faces, vertex_rgb01=None, n=200000, seed=0, opacity=0.95, thickness=0.15):
    """Mesh -> n flat disc Gaussians (save_raw arguments, with rgb): area-weighted surface samples, colour
    interpolated from the vertex colours (grey 0.5 without), in-plane scale r = sqrt(total area / n) (neighbours
    overlap a bit), normal scale = thickness * r, local z = the face normal."""
    V, Fc = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    tri = V[Fc]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    f = rng.choice(len(Fc), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    w = np.stack([1 - u - v, u, v], 1)
    xyz = (w[:, :, None] * tri[f]).sum(1)
    rgb = np.full((n, 3), 0.5) if vertex_rgb01 is None else \
        (w[:, :, None] * np.asarray(vertex_rgb01, np.float64)[Fc[f]]).sum(1)
    r = np.sqrt(area.sum() / n)
    normal = cross[f] / (2 * area[f, None])
    # rgb is not clipped: colours in [0, 1] stay there, and 0..255 ones must reach save_raw's range check, not go white
    return {"xyz": xyz, "scale": np.tile([r, r, thickness * r], (n, 1)), "rotation": quat_z_to(normal),
            "opacity": np.full(n, float(opacity)), "rgb": rgb}


def vertex_colours(mesh):
    """trimesh mesh -> per-vertex rgb in [0,1] (V,3): vertex colours (face colours averaged by trimesh), the
    base-colour texture sampled at the vertex uv (as pixal3d_complete.base_colour_at_vertices), or the material's
    plain colour; None when the mesh has none of them."""
    vis = mesh.visual
    if vis.kind in ("vertex", "face"):
        return np.asarray(vis.vertex_colors)[:, :3] / 255.0
    mat = getattr(vis, "material", None)
    tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if tex is None or getattr(vis, "uv", None) is None:
        col = getattr(mat, "main_color", None)
        return None if col is None else np.tile(np.asarray(col)[:3] / 255.0, (len(mesh.vertices), 1))
    tex, uv = np.asarray(tex.convert("RGB")), np.asarray(vis.uv)
    h, w = tex.shape[:2]
    x = np.clip((uv[:, 0] * (w - 1)).round().astype(int), 0, w - 1)
    y = np.clip(((1 - uv[:, 1]) * (h - 1)).round().astype(int), 0, h - 1)
    return tex[y, x] / 255.0


def from_mesh_file(path, n=200000, seed=0, opacity=0.95, thickness=0.15):
    """mesh file (glb / obj / ply) -> save_raw arguments (mesh_to_gaussians). Every mesh of a scene is used, its node
    transform applied, each with its own colours (vertex_colours per part: how trimesh merges several textures into
    one atlas depends on its version). The colour detail is the mesh's vertex density. No `up`: a glb is y-up
    (UP_GLB) when the generator makes upright objects."""
    import trimesh
    loaded = trimesh.load(path, process=False)
    parts = loaded.dump() if isinstance(loaded, trimesh.Scene) else [loaded]
    parts = [m for m in parts if isinstance(m, trimesh.Trimesh) and len(m.faces)]
    cols = [vertex_colours(m) for m in parts]
    start = np.cumsum([0] + [len(m.vertices) for m in parts[:-1]])
    rgb = None if all(c is None for c in cols) else np.concatenate(
        [np.full((len(m.vertices), 3), 0.5) if c is None else c for m, c in zip(parts, cols)])
    return mesh_to_gaussians(np.concatenate([m.vertices for m in parts]),
                             np.concatenate([m.faces + s for m, s in zip(parts, start)]), rgb, n=n, seed=seed,
                             opacity=opacity, thickness=thickness)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ply", help="standard 3DGS PLY (from_3dgs_ply)")
    src.add_argument("--mesh", help="mesh file, e.g. glb (from_mesh_file)")
    ap.add_argument("--out", required=True, help="<run>/gen_gs_raw.npz")
    ap.add_argument("--up", type=float, nargs=3, help="the generator's up axis in the file's frame, only when it makes "
                    f"upright objects (TRELLIS save_ply: {UP_TRELLIS_PLY}, glb: {UP_GLB})")
    ap.add_argument("--n", type=int, default=200000, help="--mesh: number of Gaussians")
    ap.add_argument("--seed", type=int, default=0, help="--mesh: sampling seed")
    a = ap.parse_args()
    g = from_3dgs_ply(a.ply) if a.ply else from_mesh_file(a.mesh, n=a.n, seed=a.seed)
    z = save_raw(a.out, **g, up=a.up)
    lo, hi = (np.round(v.astype(float), 3).tolist() for v in (z["xyz"].min(0), z["xyz"].max(0)))
    print(f"[gen_io] {len(z['xyz'])} Gaussians, bbox {lo} .. {hi}, median scale {float(np.median(z['scale'])):.4g}, "
          f"mean opacity {float(z['opacity'].mean()):.3f}, up {z['up'].tolist() if 'up' in z else None} -> {a.out}")


if __name__ == "__main__":
    main()
