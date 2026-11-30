"""Object completion: the generators alone, before any merge (GW env).

    python gaussian_wrapping/completion_compare.py -m <model> --iteration N --label k --prep <prep dir> \
        --gs_gen <trellis_complete.py out dir> [--mesh_gen <pixal3d_complete.py out dir>] --out <dir>

Renders, on the same orbit around the object (completion/gw_utils.orbit_cameras), one column per source:
    GW object               label k of the GW + BEA-GS model (what was reconstructed)
    TRELLIS <in> (reg.)     trellis_complete.py --free [--cond]: views only, no 3D input (gen_gs_free[_<cond>].npz),
                            placed by a similarity fit (scale, yaw, shift) onto the observed Gaussians (--no_register: off)
    TRELLIS <in> +3D        trellis_complete.py: the observed voxels pinned (gen_gs.npz, our frame)
    TRELLIS + 3D (VoxHammer) VoxHammer/adaptation/complete_object.py (--vh_gen, optional): all decoded Gaussians
                            (splice/gen_gs_all.npz, world frame): our object encoded into TRELLIS and re-sampled,
                            latents kept only for the preserved voxels (seen surface); its input cell is the view in
                            images/cond.json; <out>/vh_source.json records the npz, input type and view
    Pixal3D <in>            pixal3d_complete.py [--cond]: posed views only (<mesh_gen>[_<cond>]/gen_world.ply), vertex colours
    LSRM <in>               completion/lsrm_complete.py [--cond] (--lsrm_gen): posed feed-forward reconstruction, no
                            generative prior (<lsrm_gen>[_<cond>]/gen_world.ply), vertex colours
<in> = the input views (completion/cond_views.py): GW composite (default), photo x rendered mask, photo x visible mask.
Row 0 shows each column's input view (00, VoxHammer: its own); grey background (BG). Missing sources are skipped.
Writes <out>/compare_grid.jpg (rows: input, orbit views; columns: sources) and <out>/<source>/<view>.png.
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
sys.path.insert(0, BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'submodules'))

import math

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from beags.common import load_model, parse_args
from completion.cond_views import CONDS, load_cond_rgba, suffix
from completion.frame import ObjectFrame, register_gen_to_observed as register_to_observed
from completion.gw_utils import orbit_cameras, sh0_to_rgb
from completion_gs import append_generated
from gaussian_renderer.beags_api import render_labels

BG = 0.55  # grey: white objects (SPIn-NeRF 7's box) vanish on white
ROWS = ["el+20_az000", "el+20_az090", "el+20_az180", "el+20_az270",
        "el-30_az000", "el-30_az090", "el-30_az180", "el-30_az270"]


def add_args(parser):
    parser.add_argument("--label", type=int, required=True)
    parser.add_argument("--prep", required=True)
    parser.add_argument("--gs_gen", default="")
    parser.add_argument("--mesh_gen", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--vh_gen", default="",
                        help="TRELLIS + 3D (VoxHammer) column: an npz with the gen_gs.npz keys (world frame), a "
                             "complete_object.py out dir (uses its splice/gen_gs_all.npz, else merge_in/gen_gs.npz) or "
                             "'auto' "
                             "(output/completion/complete_voxhammer/<scene>/k<k>, scene taken from --prep); skipped if missing")
    parser.add_argument("--lsrm_gen", default="",
                        help="LSRM column(s): completion/lsrm_complete.py out dir (<dir>[_<cond>]/gen_world.ply, world "
                             "frame, vertex colours); skipped if missing")
    parser.add_argument("--no_register", action="store_true",
                        help="keep the views-only TRELLIS outputs where the yaw search put them (no similarity fit)")


def minicam_w2c_K(cam):
    w2c = cam.world_view_transform.T.double().cpu().numpy()
    W, H = int(cam.image_width), int(cam.image_height)
    K = np.array([[W / (2 * math.tan(cam.FoVx / 2)), 0, W / 2], [0, H / (2 * math.tan(cam.FoVy / 2)), H / 2], [0, 0, 1]])
    return w2c, K, W, H


def vh_gen_path(arg, prep, k):
    """--vh_gen -> (npz path, input type and view of its condition image); '' when not given."""
    if not arg:
        return "", "gw", "00"
    if arg == "auto":  # prep = output/completion/complete/<scene>/k<k>/prep
        scene = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(prep))))
        arg = os.path.join(ROOT_DIR, "output", "completion", "complete_voxhammer", scene, f"k{k}")
    if os.path.isdir(arg):
        all_ = os.path.join(arg, "splice", "gen_gs_all.npz")
        arg = all_ if os.path.exists(all_) else os.path.join(arg, "merge_in", "gen_gs.npz")
    cond_json = os.path.join(os.path.dirname(os.path.dirname(arg)), "images", "cond.json")
    cond, view = "gw", "00"
    if os.path.exists(cond_json):
        import json
        with open(cond_json) as f:
            c = json.load(f)
        cond, view = c.get("cond", "gw"), c.get("view", "00")
    return arg, cond, view


def input_cell(prep, cond, W, H, view="00"):
    """(H, W, 3) float: input view (default 00) cropped to k, over BG, letterboxed; BG only for the GW column."""
    cell = np.full((H, W, 3), BG)
    if cond is None:
        return cell
    im = load_cond_rgba(prep, view, cond).astype(np.float64) / 255
    ys, xs = np.nonzero(load_cond_rgba(prep, view, "gw")[..., 3] > 127)  # crop to k's silhouette (+15%), same box for all
    if len(ys):
        m = int(0.15 * max(ys.ptp(), xs.ptp())) + 4
        im = im[max(0, ys.min() - m): ys.max() + m + 1, max(0, xs.min() - m): xs.max() + m + 1]
    rgb = im[..., :3] * im[..., 3:] + BG * (1 - im[..., 3:])
    f = min(W / rgb.shape[1], H / rgb.shape[0])
    w, h = max(1, int(rgb.shape[1] * f)), max(1, int(rgb.shape[0] * f))
    small = np.asarray(Image.fromarray((rgb * 255).round().astype(np.uint8)).resize((w, h))) / 255
    y, x = (H - h) // 2, (W - w) // 2
    cell[y:y + h, x:x + w] = small
    return cell


@torch.no_grad()
def main():
    dataset, pipe, opt, args = parse_args("Object completion: generators alone", add_args)
    scene, gaussians = load_model(dataset, args.iteration, with_labels=True)
    train = list(scene.getTrainCameras())
    k = args.label
    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
    obj_idx = torch.nonzero(gaussians.labels == k).squeeze(1)
    obj_xyz = gaussians.get_xyz[obj_idx].detach().double().cpu().numpy()

    seen = torch.load(os.path.join(args.prep, "seen.pt"))
    obs_xyz = gaussians.get_xyz[seen["observed"].cuda()].detach().double().cpu().numpy()
    sources = [("GW object", ("label", k), None, "00")]  # (title, what to render, input type, input view)
    names = {"gw": "GW comp.", "photo_sil": "photo x render mask", "photo_vis": "photo x visible mask",
             "gw_render": "GW render"}
    lab = 10_000
    for cond in CONDS:
        for fname, title in ((f"gen_gs_free{suffix(cond)}.npz", f"TRELLIS {names[cond]}"),
                             (f"gen_gs{suffix(cond)}.npz", f"TRELLIS {names[cond]} +3D")):
            path = os.path.join(args.gs_gen, fname) if args.gs_gen else ""
            if path and os.path.exists(path):
                lab += 1
                g = dict(np.load(path))
                if fname.startswith("gen_gs_free") and not args.no_register:
                    g, reg = register_to_observed(g, frame, obs_xyz)
                    title += " (reg.)"
                    print(f"[REG] {fname}: scale {reg['scale']:.3f}, yaw {reg['yaw']:.1f} deg, "
                          f"trimmed error {reg['err']:.4f} (object cube units)", flush=True)
                append_generated(gaussians, g["xyz"], g["scale"], g["rotation"], g["opacity"],
                                 np.clip(sh0_to_rgb(g["f_dc"]), 0, 1), obj_idx, obj_xyz, train, lab)
                sources.append((title, ("label", lab), cond, "00"))
    vh_path, vh_cond, vh_view = vh_gen_path(args.vh_gen, args.prep, k)
    if vh_path and os.path.exists(vh_path):  # VoxHammer: already in the world frame, appended like gen_gs.npz
        lab += 1
        g = dict(np.load(vh_path))
        append_generated(gaussians, g["xyz"], g["scale"], g["rotation"], g["opacity"],
                         np.clip(sh0_to_rgb(g["f_dc"]), 0, 1), obj_idx, obj_xyz, train, lab)
        sources.append(("TRELLIS + 3D (VoxHammer)", ("label", lab), vh_cond, vh_view))
        print(f"[INFO] VoxHammer column: {len(g['xyz'])} Gaussians from {vh_path}", flush=True)
        os.makedirs(args.out, exist_ok=True)
        import json
        with open(os.path.join(args.out, "vh_source.json"), "w") as f:  # completion_figures.py: which input figure
            json.dump({"npz": os.path.abspath(vh_path), "cond": vh_cond, "view": vh_view}, f, indent=1)
    elif vh_path:
        print(f"[WARN] --vh_gen {args.vh_gen}: {vh_path} not found, column skipped", flush=True)
    for method, gen_dir in (("Pixal3D", args.mesh_gen), ("LSRM", args.lsrm_gen)):  # posed meshes, world frame
        for cond in CONDS:
            path = os.path.join(gen_dir + suffix(cond), "gen_world.ply") if gen_dir else ""
            if path and os.path.exists(path):
                import nvdiffrast.torch as dr
                import trimesh
                from completion.mesh_render import render_mesh
                ctx = dr.RasterizeCudaContext()
                sources.append((f"{method} {names[cond]}", ("mesh", trimesh.load(path, process=False)), cond, "00"))

    cams = dict(orbit_cameras(frame, train[0], train))
    bg = torch.full((3,), BG, device="cuda")
    W, H = int(cams[ROWS[0]].image_width), int(cams[ROWS[0]].image_height)
    rows = [np.concatenate([input_cell(args.prep, cond, W, H, view) for _, _, cond, view in sources], 1)]
    for view in ROWS:
        cam = cams[view]
        row = []
        for name, (kind, src), _, _ in sources:
            if kind == "label":
                img = render_labels(cam, gaussians, pipe, bg, mask=gaussians.labels == src)["render"].clamp(0, 1)
                img = img.permute(1, 2, 0).cpu().numpy()
            else:
                img = render_mesh(ctx, src, *minicam_w2c_K(cam), colour=True, bg=BG)
            d = os.path.join(args.out, name.replace(" ", "_").replace("+", "p").replace(".", ""))
            os.makedirs(d, exist_ok=True)
            Image.fromarray((img * 255).round().astype(np.uint8)).save(os.path.join(d, f"{view}.png"))
            row.append(img)
        rows.append(np.concatenate(row, 1))
    grid = Image.fromarray((np.concatenate(rows, 0) * 255).round().astype(np.uint8))
    grid = grid.resize((grid.width // 2, grid.height // 2))
    w = grid.width // len(sources)
    draw, font = ImageDraw.Draw(grid), ImageFont.load_default(size=max(12, w // 14))
    for i, (name, _, _, _) in enumerate(sources):
        draw.text((i * w + 6, 4), name, fill=(200, 0, 0), font=font)
    os.makedirs(args.out, exist_ok=True)
    grid.save(os.path.join(args.out, "compare_grid.jpg"), quality=92)
    print(f"[INFO] {len(sources)} sources x {len(ROWS)} orbit views -> {os.path.join(args.out, 'compare_grid.jpg')}")


if __name__ == "__main__":
    main()
