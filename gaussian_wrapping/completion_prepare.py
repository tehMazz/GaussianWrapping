"""Object completion, shared step: what the GW + BEA-GS model observed of object k, for the mesh and Gaussian versions.

    python gaussian_wrapping/completion_prepare.py -m <model> --iteration N --label k --out <prep dir> \
        [--n_views 8] [--grid 128] [--pad 1.15] [--min_free_views 2]

Writes to <prep dir>:
    object.json     object frame (completion/frame.py: centre, R with z = up, scale), the object sphere, stats
    grids.npz       known / free / other, bool grid^3 over the object cube:
                      known = voxels holding an observed label-k Gaussian (seen >= --seen_tau px, opacity >= 0.1)
                      other = voxels holding an observed Gaussian of another label
                      free  = in front of the full-scene GW depth in >= --min_free_views train views, minus known
                              (dilated by 1) and other
                      outside = outside k's silhouette in >= --hull_views views (visual hull; k behind an occluder
                              still counts as inside), minus the above; unknown = the rest (the part to complete)
    seen.pt         per-Gaussian seen weight (hollow/ledger.compute_seen, occlusion-aware) and labels
    observed.npz    world xyz of the observed label-k Gaussians and of the closure ones (label k, seen < tau)
    views/          the generator views: frame 0 = largest visible area, then spread over directions
                      rgba_<i>.png  photo where k is visible, GW render of k alone where k is occluded (de-occluded
                                    composite), alpha = k alone covers the pixel
                      photo_<i>.png, vis_<i>.png (k visible), occ_<i>.png (k hidden by another object),
                      depth_<i>.npy (full-scene median depth, 0 = no surface)
                    cams.json: per view name, OpenCV c2w (world), pixel K, W, H
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
sys.path.insert(0, BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'submodules'))

import numpy as np
import torch
from PIL import Image

from beags.common import load_model, parse_args
from completion.frame import ObjectFrame, dilate, estimate_up, splat, voxel_centres
from gaussian_renderer.beags_api import render_depth_alpha, render_labels
from hollow.ledger import compute_seen


def add_args(parser):
    parser.add_argument("--label", type=int, required=True, help="object label k")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_views", type=int, default=8, help="generator views")
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--pad", type=float, default=1.15, help="object sphere radius / observed radius")
    parser.add_argument("--seen_tau", type=float, default=10.0, help="px of colour a Gaussian must give to count as observed")
    parser.add_argument("--min_free_views", type=int, default=2)
    parser.add_argument("--hull_views", type=int, default=2,
                        help="a voxel outside k's silhouette (k alone) in this many views is not k (visual hull)")
    parser.add_argument("--free_margin", type=float, default=1.5, help="free space stops this many voxels before the depth")
    parser.add_argument("--holdout_az", type=float, default=0.0,
                        help="wedge hold-out: centre azimuth (deg, about the cameras' up, 0 = the mean viewing direction)")
    parser.add_argument("--holdout_width", type=float, default=0.0,
                        help="wedge hold-out width in degrees (0 = off): train cameras in the wedge are ignored, so the "
                             "side they saw counts as never observed (completion_eval.py scores it against them)")
    parser.add_argument("--min_area", type=float, default=0.15, help="generator views: visible area >= this x the largest")


def cam_c2w_K(cam):
    w2c = cam.world_view_transform.T.double().cpu().numpy()
    c2w = np.linalg.inv(w2c)
    W, H = int(cam.image_width), int(cam.image_height)
    K = np.array([[cam.Fx, 0, W / 2], [0, cam.Fy, H / 2], [0, 0, 1]], dtype=np.float64)
    return c2w, K, W, H


def project(points, c2w, K, W, H):
    """(N, 3) world (torch, cuda) -> pixel cols/rows (long), camera z, in-image flags."""
    w2c = torch.linalg.inv(torch.as_tensor(c2w, device=points.device, dtype=torch.float64)).float()
    Kt = torch.as_tensor(K, device=points.device, dtype=torch.float32)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    zc = z.clamp_min(1e-6)
    u = cam[:, 0] / zc * Kt[0, 0] + Kt[0, 2]
    v = cam[:, 1] / zc * Kt[1, 1] + Kt[1, 2]
    inside = (z > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u.long().clamp(0, W - 1), v.long().clamp(0, H - 1), z, inside


def robust_sphere(xyz, q=1.0):
    """centre and half-diagonal radius of the q..100-q percentile box of the points within 3x the median distance to
    the median (stray label-k Gaussians far from the object must not size the frame)."""
    c0 = np.median(xyz, 0)
    d = np.linalg.norm(xyz - c0, axis=1)
    keep = d <= 3.0 * max(np.median(d), 1e-9)
    lo, hi = np.percentile(xyz[keep], q, 0), np.percentile(xyz[keep], 100 - q, 0)
    inside = np.all((xyz >= lo) & (xyz <= hi), 1)
    return (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2), float(1 - inside.mean())


def split_wedge(cams, obj_xyz, az_deg, width_deg):
    """train cameras inside / outside an azimuth wedge around the object (up = the cameras' mean up, azimuth 0 =
    the mean viewing direction) -> kept cameras, held-out image names."""
    c2ws = [cam_c2w_K(c)[0] for c in cams]
    centre = np.median(obj_xyz, 0)
    up = -np.mean([m[:3, 1] for m in c2ws], 0)
    up /= np.linalg.norm(up)
    dirs = np.array([m[:3, 3] for m in c2ws]) - centre
    x = -dirs.mean(0)
    x -= (x @ up) * up
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    az = np.degrees(np.arctan2(dirs @ y, dirs @ x))
    inside = np.abs((az - az_deg + 180) % 360 - 180) < width_deg / 2
    return [c for c, i in zip(cams, inside) if not i], [c.image_name for c, i in zip(cams, inside) if i]


def pick_views(areas, dirs, n, min_area):
    """frame 0 = the largest visible area; then greedy farthest direction, weighted by sqrt(area)."""
    ok = np.flatnonzero(areas >= min_area * areas.max())
    chosen = [int(ok[np.argmax(areas[ok])])]
    while len(chosen) < min(n, len(ok)):
        cand = np.setdiff1d(ok, chosen)
        ang = np.arccos(np.clip(dirs[cand] @ dirs[chosen].T, -1, 1)).min(1)
        chosen.append(int(cand[np.argmax(ang * np.sqrt(areas[cand] / areas.max()))]))
    return chosen


def save_png(path, arr):
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def main():
    dataset, pipe, opt, args = parse_args("Object completion: prepare", add_args)
    scene, gaussians = load_model(dataset, args.iteration, with_labels=True)
    cams = list(scene.getTrainCameras())
    k = args.label
    os.makedirs(os.path.join(args.out, "views"), exist_ok=True)
    labels = gaussians.labels.long()
    obj = labels == k
    assert obj.any(), f"no Gaussian with label {k}"
    heldout = []
    if args.holdout_width > 0:
        cams, heldout = split_wedge(cams, gaussians.get_xyz[obj].double().cpu().numpy(), args.holdout_az,
                                    args.holdout_width)
        assert cams and heldout, f"wedge hold-out keeps {len(cams)} and holds out {len(heldout)} cameras"
        print(f"[INFO] wedge hold-out: {len(heldout)} of {len(cams) + len(heldout)} train cameras ignored")

    seen = compute_seen(cams, gaussians, pipe)
    opaque = gaussians.get_opacity_with_3D_filter[:, 0] >= 0.1
    observed = obj & (seen >= args.seen_tau) & opaque
    closure = obj & (seen < args.seen_tau)
    other = (labels != k) & (labels >= 0) & (seen >= args.seen_tau) & opaque
    xyz = gaussians.get_xyz
    obs_xyz = xyz[observed].double().cpu().numpy()
    assert len(obs_xyz) >= 10, f"label {k}: only {len(obs_xyz)} observed Gaussians"
    torch.save({"seen": seen.cpu(), "labels": labels.int().cpu(), "observed": observed.cpu(), "closure": closure.cpu()},
               os.path.join(args.out, "seen.pt"))

    # object frame: robust sphere of the observed Gaussians, z = gravity up (frame.estimate_up: the cameras' right
    # axes on 360 captures, the ground plane on forward-facing ones, where the mean camera up is tilted by the pitch)
    centre, r_obs, dropped = robust_sphere(obs_xyz)
    radius = args.pad * r_obs
    c2ws = [cam_c2w_K(c)[0] for c in cams]
    scene_xyz = xyz[(labels != k) & opaque].detach()
    scene_xyz = scene_xyz[torch.randperm(len(scene_xyz), device=scene_xyz.device)[:200_000]].double().cpu().numpy()
    up, up_source = estimate_up(c2ws, scene_xyz, centre, radius)
    cam_up = -np.mean([m[:3, 1] for m in c2ws], 0)
    up_tilt = float(np.degrees(np.arccos(np.clip(up @ cam_up / np.linalg.norm(cam_up), -1, 1))))
    print(f"[INFO] up from {up_source}: {up_tilt:.1f} deg from the mean camera up", flush=True)
    eyes = np.array([m[:3, 3] for m in c2ws])
    fwd = np.mean((centre - eyes) / np.linalg.norm(centre - eyes, axis=1, keepdims=True), 0)
    frame = ObjectFrame.from_sphere(centre, radius, up, fwd)

    # grids
    res = args.grid
    cube_pts = torch.from_numpy(frame.to_world(voxel_centres(res))).float().cuda()
    edge = frame.scale / res
    known = splat(frame.to_obj(obs_xyz), res) > 0
    other_g = splat(frame.to_obj(xyz[other].double().cpu().numpy()), res) > 0
    free_count = torch.zeros(len(cube_pts), dtype=torch.int32, device="cuda")
    hull_out = torch.zeros(len(cube_pts), dtype=torch.int32, device="cuda")

    areas, dirs, metas = [], [], []
    onehot = torch.zeros((xyz.shape[0], 3), device="cuda")
    onehot[obj, 0] = 1.0
    black = torch.zeros(3, device="cuda")
    for cam in cams:
        c2w, K, W, H = cam_c2w_K(cam)
        depth, _ = render_depth_alpha(cam, gaussians, pipe)
        vis = render_labels(cam, gaussians, pipe, black, override_color=onehot)["render"][0] > 0.5
        sil = render_depth_alpha(cam, gaussians, pipe, mask=obj)[1] > 0.5
        u, v, z, inside = project(cube_pts, c2w, K, W, H)
        d = depth[v, u]
        free_count += (inside & ((d <= 0) | (z < d - args.free_margin * edge))).int()
        hull_out += (inside & ~sil[v, u] & ~vis[v, u]).int()  # outside k's silhouette (k alone, so k behind an
        # occluder still counts as inside)
        areas.append(float(vis.sum()))
        dirs.append((c2w[:3, 3] - centre) / np.linalg.norm(c2w[:3, 3] - centre))
        metas.append((c2w, K, W, H))
    free = (free_count >= args.min_free_views).view(res, res, res).cpu().numpy()
    free &= ~dilate(known, 1) & ~other_g
    outside = (hull_out >= args.hull_views).view(res, res, res).cpu().numpy() & ~dilate(known, 1) & ~free & ~other_g
    np.savez_compressed(os.path.join(args.out, "grids.npz"), known=known, free=free, other=other_g, outside=outside,
                        edge=edge)

    # generator views
    areas, dirs = np.array(areas), np.array(dirs)
    assert areas.max() > 0, f"label {k} is visible in no train view"
    chosen = pick_views(areas, dirs, args.n_views, args.min_area)
    cams_json = []
    for i, ci in enumerate(chosen):
        cam = cams[ci]
        c2w, K, W, H = metas[ci]
        depth, _ = render_depth_alpha(cam, gaussians, pipe)
        w_k = render_labels(cam, gaussians, pipe, black, override_color=onehot)["render"][0]
        out_k = render_labels(cam, gaussians, pipe, black, mask=obj)
        alpha_k = out_k["alpha"][0]
        rgb_k = (out_k["render"] / alpha_k.clamp_min(1e-4)).clamp(0, 1)
        vis, sil = w_k > 0.5, alpha_k > 0.5
        occ = sil & ~vis
        photo = cam.original_image[:3].cuda()
        rgb = torch.where(vis[None], photo, rgb_k)
        rgba = torch.cat([rgb, sil[None].float()], 0).permute(1, 2, 0).cpu().numpy()
        save_png(os.path.join(args.out, "views", f"rgba_{i:02d}.png"), rgba)
        save_png(os.path.join(args.out, "views", f"photo_{i:02d}.png"), photo.permute(1, 2, 0).cpu().numpy())
        save_png(os.path.join(args.out, "views", f"vis_{i:02d}.png"), vis.cpu().numpy().astype(np.uint8) * 255)
        save_png(os.path.join(args.out, "views", f"occ_{i:02d}.png"), occ.cpu().numpy().astype(np.uint8) * 255)
        np.save(os.path.join(args.out, "views", f"depth_{i:02d}.npy"), depth.cpu().numpy().astype(np.float32))
        cams_json.append({"name": f"{i:02d}", "image_name": cam.image_name, "c2w": c2w.tolist(), "K": K.tolist(),
                          "W": W, "H": H, "visible_px": int(vis.sum()), "occluded_px": int(occ.sum())})
    with open(os.path.join(args.out, "views", "cams.json"), "w") as f:
        json.dump(cams_json, f, indent=1)

    closure_xyz = xyz[closure].double().cpu().numpy()
    np.savez_compressed(os.path.join(args.out, "observed.npz"), observed=obs_xyz, closure=closure_xyz)
    n = res ** 3
    stats = {"label": k, "gaussians": int(obj.sum()), "observed": int(observed.sum()), "closure": int(closure.sum()),
             "dropped_outliers": dropped, "up_source": up_source, "up_vs_camera_up_deg": up_tilt, "observed_radius": r_obs, "radius": radius, "voxel_edge": edge,
             "known": float(known.sum() / n), "free": float(free.sum() / n), "other": float(other_g.sum() / n),
             "outside": float(outside.sum() / n), "unknown": float(1 - (known | free | other_g | outside).sum() / n), "views": [cams[c].image_name for c in chosen],
             "train_views": len(cams), "heldout": heldout, "model": os.path.abspath(dataset.model_path), "iteration": scene.loaded_iter}
    with open(os.path.join(args.out, "object.json"), "w") as f:
        json.dump({**frame.to_dict(), "sphere_centre": centre.tolist(), "sphere_radius": radius, "grid": res,
                   "stats": stats}, f, indent=1)
    print(f"[INFO] label {k}: {stats['observed']} observed / {stats['closure']} closure Gaussians, radius {radius:.4g}, "
          f"grid known {stats['known']:.3%} free {stats['free']:.3%} other {stats['other']:.3%} "
          f"outside {stats['outside']:.3%} "
          f"unknown {stats['unknown']:.3%}; views {stats['views']} -> {args.out}")


if __name__ == "__main__":
    main()
