"""Object completion, extra generator inputs on top of a prep dir (completion_prepare.py): the object rendered ALONE
by the GW model, at the prep views and on an orbit. No photo pixel anywhere (gen7 "philosophy 2").

    python gaussian_wrapping/completion_extra_views.py -m <model> --iteration N --label k --prep <prep dir> \
        [--orbit 16] [--orbit_size 768] [--orbit_fov 40] [--orbit_fill 0.7] [--orbit_elev 20]

<model> / N / k must be the ones the prep dir was made with (checked against seen.pt and cams.json). No existing file
of the prep dir is touched. Adds:
    views/render_<i>.png     for every view of views/cams.json (same camera, same size as rgba_<i>.png): RGBA, rgb = the
                             GW render of the label-k Gaussians alone (un-premultiplied), alpha = their silhouette
                             (alpha > 0.5, 0 / 255: rgba_<i>.png's alpha). Read by completion/cond_views.py as
                             --cond gw_render
    views/rdepth_<i>.npy     (H, W) float32 GW median z-depth of the label-k Gaussians alone at the same camera, 0 = no
                             depth: outside the silhouette and on a few pixels along its edge (0.05 - 0.3% of it on
                             the gen7 objects: the rasteriser returns no median depth there), so rdepth > 0 is the
                             valid mask (gen7 P3 runs that take our geometry as depth / point maps)
    views_orbit/            --orbit N views (0 = skip) of the OBSERVED label-k Gaussians only (seen.pt 'observed':
                             the closure Gaussians, never seen by a train camera, are left out), transparent
                             background. Gaussians have no back face: a view from the never-seen side shows the
                             observed shell from inside, mirrored, with as much alpha as a front view (blue_sofa: the
                             view with the largest alpha is 137 deg from the nearest prep camera), so choose views by
                             their angle to the train cameras, not by alpha_px
        obs_<i>.png          RGBA as above; N/2 views at +elev then N/2 at -elev (the lower ring half a step ahead in
                             azimuth), up = the object frame's z, looking at sphere_centre from the distance where
                             the object sphere spans --orbit_fill of the image
        cams.json            views/cams.json's schema (name, c2w OpenCV world, K pixels, W, H) + elevation, azimuth
                             (deg; azimuth 0 = the object frame's x, 90 = its y = the side the train cameras are on)
        orbit.json           size, fov, distance and per view the alpha coverage in px
"""
import json
import math
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
sys.path.insert(0, BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'submodules'))

import numpy as np
import torch

from beags.common import load_model, parse_args
from completion.gw_utils import minicam
from completion.mesh_render import look_at_w2c
from completion_prepare import cam_c2w_K, save_png
from gaussian_renderer.beags_api import render_depth_alpha, render_labels


def add_args(parser):
    parser.add_argument("--label", type=int, required=True, help="object label k")
    parser.add_argument("--prep", required=True, help="completion_prepare.py's output dir")
    parser.add_argument("--orbit", type=int, default=16, help="orbit views, half per ring (0 = skip)")
    parser.add_argument("--orbit_size", type=int, default=768)
    parser.add_argument("--orbit_fov", type=float, default=40.0, help="degrees")
    parser.add_argument("--orbit_fill", type=float, default=0.7, help="object sphere diameter / image side")
    parser.add_argument("--orbit_elev", type=float, default=20.0, help="rings at +- this elevation (deg)")


def orbit_poses(centre, R, radius, n, size, fov_deg, fill, elev):
    """n pinhole cameras on two rings (n/2 at +elev, n/2 at -elev, the second half a step ahead in azimuth) around
    centre, up = R[:, 2] (R: the object frame's axes as columns, object.json), looking at centre from where the
    sphere's outline spans `fill` of the image.
    -> distance, [{name, c2w (OpenCV), K, W, H, elevation, azimuth}]"""
    assert n % 2 == 0, f"--orbit {n}: two rings need an even number"
    centre, R = np.asarray(centre, dtype=np.float64), np.asarray(R, dtype=np.float64)
    t = math.tan(math.radians(fov_deg) / 2)
    focal = size / (2 * t)
    dist = radius / math.sin(math.atan(fill * t))  # the outline of a sphere is the cone tangent to it
    K = [[focal, 0.0, size / 2], [0.0, focal, size / 2], [0.0, 0.0, 1.0]]
    views = []
    for ring, el in enumerate((elev, -elev)):
        for i in range(n // 2):
            az = 360.0 * (i + 0.5 * ring) / (n // 2)
            a, e = math.radians(az), math.radians(el)
            d = math.cos(e) * (math.cos(a) * R[:, 0] + math.sin(a) * R[:, 1]) + math.sin(e) * R[:, 2]
            c2w = np.linalg.inv(look_at_w2c(centre + dist * d, centre, R[:, 2]))
            views.append({"name": f"{len(views):02d}", "c2w": c2w.tolist(), "K": K, "W": size, "H": size,
                          "elevation": el, "azimuth": az})
    return dist, views


def render_rgba(cam, gaussians, pipe, mask):
    """(H, W, 4) float: the masked Gaussians alone, un-premultiplied colour, binary alpha (completion_prepare.py's
    rgb_k / sil)."""
    out = render_labels(cam, gaussians, pipe, torch.zeros(3, device="cuda"), mask=mask)
    alpha = out["alpha"][0]
    rgb = (out["render"] / alpha.clamp_min(1e-4)).clamp(0, 1)
    return torch.cat([rgb, (alpha > 0.5)[None].float()], 0).permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def main():
    dataset, pipe, opt, args = parse_args("Object completion: GW-only generator views", add_args)
    scene, gaussians = load_model(dataset, args.iteration, with_labels=True)
    k = args.label
    seen = torch.load(os.path.join(args.prep, "seen.pt"))
    assert seen["labels"].shape[0] == gaussians._xyz.shape[0] and \
        torch.equal(seen["labels"].cuda(), gaussians.labels.int()), "prep was made on another model / iteration"
    obj = gaussians.labels.long() == k
    assert obj.any(), f"no Gaussian with label {k}"
    observed = seen["observed"].cuda()
    assert not (observed & ~obj).any(), f"prep was made for another label than {k}"

    # 1. the prep views, object alone
    views_dir = os.path.join(args.prep, "views")
    with open(os.path.join(views_dir, "cams.json")) as f:
        views = json.load(f)
    train = {c.image_name: c for c in scene.getTrainCameras()}
    for v in views:
        assert v["image_name"] in train, f"view {v['name']}: no train camera named {v['image_name']}"
        cam = train[v["image_name"]]
        c2w, K, W, H = cam_c2w_K(cam)
        assert (W, H) == (v["W"], v["H"]) and np.allclose(c2w, v["c2w"], atol=1e-4) and np.allclose(K, v["K"]), \
            f"view {v['name']}: train camera {v['image_name']} differs from cams.json (resolution / dataset)"
        save_png(os.path.join(views_dir, f"render_{v['name']}.png"), render_rgba(cam, gaussians, pipe, obj))
        depth, alpha = render_depth_alpha(cam, gaussians, pipe, mask=obj)
        np.save(os.path.join(views_dir, f"rdepth_{v['name']}.npy"),
                torch.where(alpha > 0.5, depth, torch.zeros_like(depth)).cpu().numpy().astype(np.float32))
    print(f"[INFO] {len(views)} GW-only views of label {k} -> {views_dir}/render_<i>.png, rdepth_<i>.npy", flush=True)

    # 2. orbit of the observed part
    if args.orbit <= 0:
        return
    with open(os.path.join(args.prep, "object.json")) as f:
        obj_json = json.load(f)
    dist, poses = orbit_poses(obj_json["sphere_centre"], obj_json["R"], obj_json["sphere_radius"], args.orbit,
                              args.orbit_size, args.orbit_fov, args.orbit_fill, args.orbit_elev)
    out = os.path.join(args.prep, "views_orbit")
    os.makedirs(out, exist_ok=True)
    fov = math.radians(args.orbit_fov)
    rows = []
    for p in poses:
        cam = minicam(np.linalg.inv(np.array(p["c2w"])), p["W"], p["H"], fov, fov)
        rgba = render_rgba(cam, gaussians, pipe, observed)
        save_png(os.path.join(out, f"obs_{p['name']}.png"), rgba)
        rows.append({"name": p["name"], "elevation": p["elevation"], "azimuth": p["azimuth"],
                     "alpha_px": int(rgba[..., 3].sum())})
    with open(os.path.join(out, "cams.json"), "w") as f:
        json.dump(poses, f, indent=1)
    with open(os.path.join(out, "orbit.json"), "w") as f:
        json.dump({"label": k, "observed": int(observed.sum()), "size": args.orbit_size, "fov_deg": args.orbit_fov,
                   "fill": args.orbit_fill, "distance": dist, "sphere_radius": obj_json["sphere_radius"],
                   "model": os.path.abspath(dataset.model_path), "iteration": scene.loaded_iter, "views": rows}, f,
                  indent=1)
    px = [r["alpha_px"] for r in rows]
    print(f"[INFO] {len(poses)} orbit views of the {int(observed.sum())} observed Gaussians (el +-{args.orbit_elev:g} "
          f"deg, distance {dist:.4g}, alpha {min(px)}..{max(px)} px of {args.orbit_size ** 2}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
