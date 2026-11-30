"""gen7 study, LaS-Comp arms (g7_lascomp overlay env + our LaS-Comp clone): training-free shape completion on TRELLIS v1.

    python gaussian_wrapping/completion/lascomp_complete.py --prep <prep dir> --out <.../complete_gen7/NAME/kK> \
        --variants p3a p3b [--yaw_offsets 0 90 180 270 | --yaws <deg> ...] [--view NAME] [--seed 1] [--tag _x]

LaS-Comp (github.com/DavidYan2001/LaS-Comp, CVPR 2026) takes a PARTIAL SHAPE and ONE image: at every step of TRELLIS'
sparse-structure flow the predicted x0 is decoded to the 64^3 occupancy, the partial voxels are switched on, the
result is re-encoded (sparse-structure encoder) and blended back, followed by one Adam step on the latent (BCE of the
decoded logits on the partial voxels). Then TRELLIS' structured latent on the final voxels. It is "our 3D inside the
generator" by nature:
  p3a   partial = our observed Gaussian centres (prep/observed.npz), image = the best view cut by the visible mask
        (cond_views kind photo_vis)
  p3b   the same partial, image = the pure GW render of the object (kind gw_render)
The pipeline is loaded once; every variant writes <out>/lascomp_<variant><tag>/: inputs/ (the 518 px image fed and
partial_yaw<deg>.ply per yaw), yaw_<deg>/{gen_gs.npz, output_mesh.glb, coords64.npy}, gen_gs.npz (= the best yaw's)
and info.json. A failing variant writes failed.json, the others still run, the process exits 1 at the end.

Frames. Our object cube p (completion/frame.py: [-0.5, 0.5]^3, z up) is TRELLIS' cube q up to a yaw: q = Rz(yaw) p
(the convention of trellis_complete.py). The partial is voxelised in q, so the output is in q and goes back to the
scene with x = centre + scale R Rz(yaw)^T q: gen_gs.npz is in the WORLD frame, no registration.
The yaw. The partial pins the geometry, the image only says what the object is, but it must agree with the pinned
pose or the flow fights the constraint. TRELLIS trains on assets in their own canonical pose (glTF front +Z = -Y of
its z-up cube: postprocessing_utils.to_glb maps (x, y, z) -> (x, z, -y)) seen from random cameras, so a photo of an
object's front belongs to a camera on the -y side: azimuth CANON_AZ = -90 deg. The estimate turns the chosen view's
camera there (yaw_est = CANON_AZ - azimuth of the camera in p); that is right when the best view shows the object's
front, which nothing guarantees, so --yaw_offsets (default 0 90 180 270, added to the estimate) are all run and
scored (LaS-Comp's own benchmark does not align the image with the partial at all):
  kept       share of the partial voxels that are occupied in the output (LaS-Comp does not force them at the end)
  spill_*    share of the output voxels inside prep's free / other / outside space (grids.npz)
  violation  (output voxels in free | other | outside + partial voxels missed) / partial voxels (as
             trellis_complete.violation) -> the lowest is copied to <run>/gen_gs.npz; info.json keeps every yaw.
Sampler parameters = the authors' run_lascomp_image_condition_single.py (100 sparse-structure steps, cfg 1 on
[0.5, 1], rescale_t 3, alpha_eta 0.1, 1 optimisation step, lr 1e-5; structured latent 25 steps, cfg 1, seed 1).
--normalize-partial of the authors' script is not used: our cube already is the frame.
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_io  # noqa: E402
from cond_views import load_cond_rgba  # noqa: E402
from frame import ObjectFrame, load_grids, lookup, mat_to_quat, quat_mul, rot_z, voxel_centres  # noqa: E402

LASCOMP_ROOT = os.environ.get("LASCOMP_ROOT", "/leonardo_work/IscrC_EditGS/repos/gen7_ext/lascomp")
VARIANTS = {"p3a": "photo_vis", "p3b": "gw_render"}  # variant -> cond_views kind of the image
CANON_AZ = -90.0     # azimuth (deg, atan2(y, x)) of a camera that sees the front of a TRELLIS asset
RES, CELL = 64, 4    # sparse-structure grid, voxels per latent cell (16^3 latent)
ALPHA_ON = 0.8 * 255  # TRELLIS preprocess_image's alpha threshold
# run_lascomp_image_condition_single.py: build_pipeline + the argparse defaults
SS = {"steps": 100, "cfg_strength": 1.0, "cfg_interval": [0.5, 1.0]}
SLAT = {"steps": 25, "cfg_strength": 1.0, "cfg_interval": [0.5, 1.0]}
LASCOMP = {"rescale_t": 3.0, "alpha_eta": 0.1, "optimization_step": 1, "lr_sample": 1e-5}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------- inputs
def order_views(cams):
    """cams.json entries, the largest visible_px first (the first is the image LaS-Comp gets)."""
    return sorted(cams, key=lambda c: -c["visible_px"])


def camera_azimuth(frame, c2w):
    """(azimuth, elevation) in degrees of a camera (4, 4 OpenCV camera-to-world) seen from the object cube's centre:
    azimuth = atan2(y, x) of its centre in the cube, elevation above the xy plane."""
    e = frame.to_obj(np.asarray(c2w, np.float64)[:3, 3])
    return float(np.degrees(np.arctan2(e[1], e[0]))), float(np.degrees(np.arctan2(e[2], np.hypot(e[0], e[1]))))


def estimate_yaw(frame, c2w, canon_az=CANON_AZ):
    """yaw (deg, [0, 360)) with q = Rz(yaw) p that puts the camera at TRELLIS' canonical front azimuth."""
    return float((canon_az - camera_azimuth(frame, c2w)[0]) % 360.0)


def candidate_yaws(estimate, offsets):
    """estimate + offsets, wrapped to [0, 360), duplicates dropped, order kept."""
    out = []
    for o in offsets:
        y = round(float((estimate + o) % 360.0), 3) % 360.0
        if y not in out:
            out.append(y)
    return out


def yaw_name(yaw):
    return f"{yaw:07.3f}".replace(".", "p")


def partial_points(frame, observed, yaw):
    """world points -> TRELLIS cube at yaw: q = Rz(yaw) p, p = frame.to_obj(x)."""
    return frame.to_obj(observed) @ rot_z(yaw).T


def voxelize(q, res=RES, min_pts=1):
    """(N, 3) cube points -> (res^3 bool [x, y, z], points inside). Port of LaS-Comp's voxelize_unit_cube(...,
    open_upper_bound=False): points inside [-0.5, 0.5]^3, index floor((q + 0.5) res) clamped to res - 1. min_pts > 1
    drops voxels that hold fewer points (stray Gaussians; 1 = the authors' rule)."""
    q = np.asarray(q, np.float64)
    inside = np.all((q >= -0.5) & (q <= 0.5), axis=1)
    idx = np.clip(np.floor((q[inside] + 0.5) * res).astype(np.int64), 0, res - 1)
    count = np.bincount(np.ravel_multi_index(idx.T, (res,) * 3), minlength=res ** 3).reshape((res,) * 3)
    return count >= max(int(min_pts), 1), int(inside.sum())


def latent_mask(vox, cell=CELL):
    """64^3 bool -> 16^3 bool: latent cells that hold a partial voxel (the authors' avg_pool3d(ss, 4, 4) > 0)."""
    r = vox.shape[0] // cell
    return vox.reshape(r, cell, r, cell, r, cell).any(axis=(1, 3, 5))


def write_ply(path, pts):
    """minimal binary PLY point cloud (x y z float32), readable by plyfile / open3d."""
    pts = np.asarray(pts, "<f4")
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                 "property float x\nproperty float y\nproperty float z\nend_header\n").encode())
        f.write(pts.tobytes())


def crop_518(rgba, margin=1.2, size=518):
    """TRELLIS preprocess_image for an RGBA array with alpha: the alpha bbox's centre, a square of margin x its longer
    side, resized to 518 px, colours premultiplied onto black -> PIL RGB (what pipeline.encode_image expects with
    preprocess_image=False). Our alpha is given, so rembg never runs."""
    rgba = np.asarray(rgba)
    ys, xs = np.nonzero(rgba[..., 3] > ALPHA_ON)
    if len(xs) < 64:
        raise ValueError(f"only {len(xs)} opaque pixels: no usable object in this view")
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    s = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * margin)
    img = Image.fromarray(np.ascontiguousarray(rgba, np.uint8)).crop((cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2))
    a = np.asarray(img.resize((size, size), Image.LANCZOS)).astype(np.float32) / 255
    return Image.fromarray((a[..., :3] * a[..., 3:4] * 255).astype(np.uint8))


# ------------------------------------------------------------------------------------------------- scores
def space_64(grids, yaw, res=RES):
    """prep's free / other / outside grids (our cube) sampled at the centres of TRELLIS' 64^3 voxels at yaw
    (p = Rz(yaw)^T q) -> {name: res^3 bool}."""
    p = voxel_centres(res) @ rot_z(yaw)
    return {n: lookup(grids[n], p).reshape((res,) * 3) for n in ("free", "other", "outside")}


def score(occ, partial, space):
    """occ, partial: 64^3 bool at one yaw; space = space_64 at that yaw. -> dict (module docstring). Partial voxels
    are never counted as spill."""
    occ, partial = np.asarray(occ, bool), np.asarray(partial, bool)
    n_occ, n_par = max(int(occ.sum()), 1), max(int(partial.sum()), 1)
    spill = {n: int((occ & g & ~partial).sum()) for n, g in space.items()}
    missed = int((partial & ~occ).sum())
    return {"voxels": int(occ.sum()), "partial_voxels": int(partial.sum()),
            "kept": 1.0 - missed / n_par, **{f"spill_{n}": v / n_occ for n, v in spill.items()},
            "violation": (sum(spill.values()) + missed) / n_par}


def best_yaw(scores):
    """{yaw: score dict} -> the yaw with the lowest violation (ties: the first run, i.e. the estimate)."""
    return min(scores, key=lambda y: scores[y]["violation"])


def cube_to_world(g, frame, yaw):
    """Gaussians in the TRELLIS cube at yaw (xyz, scale, rotation wxyz, opacity, f_dc; activated) -> scene world
    frame: x = centre + scale R Rz(yaw)^T q (as reconviagen_complete.cube_to_world / trellis_complete.main)."""
    Rq2w = frame.R @ rot_z(yaw).T
    q = np.asarray(g["xyz"], np.float64)
    return {"xyz": (frame.centre + frame.scale * q @ Rq2w.T).astype(np.float32),
            "scale": (frame.scale * np.asarray(g["scale"], np.float64)).astype(np.float32),
            "rotation": quat_mul(mat_to_quat(Rq2w), np.asarray(g["rotation"], np.float64)).astype(np.float32),
            "opacity": np.asarray(g["opacity"], np.float32).reshape(-1),
            "f_dc": np.asarray(g["f_dc"], np.float32).reshape(-1, 3)}


def coords_to_occ(coords_xyz, res=RES):
    occ = np.zeros((res,) * 3, bool)
    c = np.asarray(coords_xyz, np.int64).reshape(-1, 3)
    occ[c[:, 0], c[:, 1], c[:, 2]] = True
    return occ


# ---------------------------------------------------------------------------------------------- the model
class LasComp:
    """The patched LaS-Comp pipeline (PATCHES.md in the clone) with the authors' samplers. GPU only."""

    def __init__(self, root, ckpt):
        os.environ.setdefault("SPCONV_ALGO", "native")
        os.environ.setdefault("ATTN_BACKEND", "flash_attn")
        os.environ.setdefault("SPARSE_BACKEND", "spconv")
        sys.path.insert(0, root)  # `trellis` = LaS-Comp's fork
        import torch
        import trellis
        from trellis.pipelines import TrellisImageTo3DPipeline, samplers
        assert os.path.abspath(trellis.__file__).startswith(os.path.abspath(root)), f"wrong trellis: {trellis.__file__}"
        self.torch = torch
        self.pipe = TrellisImageTo3DPipeline.from_pretrained(ckpt)
        for need in ("sparse_structure_encoder", "slat_decoder_gs"):
            if need not in self.pipe.models:
                raise RuntimeError(f"{ckpt}/pipeline.json has no {need} (see PATCHES.md, the ckpt dir)")
        self.pipe.sparse_structure_sampler = samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)
        self.pipe.slat_sampler = samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)
        self.pipe.cuda()

    def complete(self, image, partial, args):
        """image: PIL RGB 518 px; partial: 64^3 bool [x, y, z] -> (coords (M, 4) int [0, x, y, z], Gaussian, mesh or
        None). The calls of pipeline.run_lascomp, split so the Gaussians survive a mesh failure."""
        torch, pipe = self.torch, self.pipe
        ss = torch.from_numpy(partial.astype(np.float32))[None, None].cuda()             # (1, 1, 64, 64, 64)
        mask = torch.from_numpy(latent_mask(partial).astype(np.float32))[None, None].cuda()  # (1, 1, 16, 16, 16)
        pipe.sparse_structure_sampler_params = {"denoise": {**SS, "steps": args.ss_steps, "cfg_strength": args.ss_cfg}}
        pipe.slat_sampler_params = {**SLAT, "steps": args.slat_steps, "cfg_strength": args.slat_cfg}
        with torch.no_grad():
            cond = pipe.get_cond([image])
            torch.manual_seed(args.seed)
            coords = pipe.lascomp_sample_sparse_structure(
                mask=mask, ss=ss, alpha_eta=args.alpha_eta, optimization_step=args.optimization_step,
                lr_sample=args.lr_sample, rescale_t=args.rescale_t, cond=cond)
            if coords.shape[0] == 0:
                raise RuntimeError("LaS-Comp returned an empty sparse structure")
            slat = pipe.sample_slat(cond, coords)
            gs = pipe.decode_slat(slat, ["gaussian"])["gaussian"][0]
            mesh = None
            if args.mesh == "on":
                try:
                    mesh = pipe.decode_slat(slat, ["mesh"])["mesh"][0]
                except Exception:
                    traceback.print_exc()
                    log("[WARN] mesh decoding failed, the Gaussians are kept")
        return coords, gs, mesh


def save_mesh(path, mesh):
    """TRELLIS MeshExtractResult -> glb in the TRELLIS cube at this run's yaw (z up, as the authors' output_mesh.glb,
    which has no colour), with the decoder's vertex colours when it has them. -> (vertices, faces, coloured)."""
    import trimesh
    v, f = mesh.vertices.detach().float().cpu().numpy(), mesh.faces.detach().cpu().numpy()
    attrs = getattr(mesh, "vertex_attrs", None)
    colour = None
    if attrs is not None and attrs.shape[0] == v.shape[0] and attrs.shape[1] >= 3:
        colour = (attrs[:, :3].detach().float().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    trimesh.Trimesh(v, f, vertex_colors=colour, process=False).export(path)
    return len(v), len(f), colour is not None


# -------------------------------------------------------------------------------------------------- runs
def run_variant(model, variant, args, frame, grids, cams, observed):
    torch = model.torch
    run = os.path.join(args.out, f"lascomp_{variant}{args.tag}")
    shutil.rmtree(run, ignore_errors=True)  # no stale result next to a failure
    os.makedirs(os.path.join(run, "inputs"))
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        kind = VARIANTS[variant]
        view = cams[args.view] if args.view else order_views(list(cams.values()))[0]
        image = crop_518(load_cond_rgba(args.prep, view["name"], kind))
        image.save(os.path.join(run, "inputs", f"{view['name']}.png"))
        az, el = camera_azimuth(frame, view["c2w"])
        est = estimate_yaw(frame, view["c2w"])
        yaws = candidate_yaws(0.0, args.yaws) if args.yaws else candidate_yaws(est, args.yaw_offsets)
        log(f"[{variant}] view {view['name']} ({kind}, {view['visible_px']} visible px): azimuth {az:.1f}, elevation "
            f"{el:.1f} deg -> yaw estimate {est:.1f}; running yaws {yaws}")
        runs = {}
        for yaw in yaws:
            t1 = time.time()
            ydir = os.path.join(run, f"yaw_{yaw_name(yaw)}")
            os.makedirs(ydir)
            q = partial_points(frame, observed, yaw)
            partial, n_in = voxelize(q, min_pts=args.min_pts)
            write_ply(os.path.join(run, "inputs", f"partial_yaw{yaw_name(yaw)}.ply"), q)
            if not partial.any():
                raise RuntimeError("no observed point falls inside the object cube")
            coords, gs, mesh = model.complete(image, partial, args)
            assert gs._features_rest is None, "sh_degree 0 expected"
            xyz64 = coords[:, 1:].cpu().numpy()
            np.save(os.path.join(ydir, "coords64.npy"), xyz64.astype(np.int16))
            w = cube_to_world(gen_io.from_trellis_gaussian(gs), frame, yaw)
            np.savez_compressed(os.path.join(ydir, "gen_gs.npz"), **w, coords64=xyz64, yaw=np.float64(yaw))
            sc = score(coords_to_occ(xyz64), partial, space_64(grids, yaw))
            sc.update({"dir": os.path.basename(ydir), "points_inside": n_in, "points": int(len(q)),
                       "latent_cells": int(latent_mask(partial).sum()), "gaussians": int(len(w["xyz"]))})
            if mesh is not None:
                try:  # an empty / failed mesh must not lose the Gaussians already written
                    nv, nf, col = save_mesh(os.path.join(ydir, "output_mesh.glb"), mesh)
                    sc["mesh"] = {"file": "output_mesh.glb", "vertices": nv, "faces": nf, "vertex_colours": col,
                                  "frame": "TRELLIS cube at this yaw, z up"}
                except Exception:
                    traceback.print_exc()
                    log("[WARN] the mesh could not be written, the Gaussians are kept")
            sc["seconds"] = time.time() - t1
            runs[yaw] = sc
            log(f"[{variant}] yaw {yaw:6.1f}: {sc['voxels']} voxels ({sc['partial_voxels']} partial, kept "
                f"{100 * sc['kept']:.1f}%), spill free {100 * sc['spill_free']:.1f}% other "
                f"{100 * sc['spill_other']:.1f}% outside {100 * sc['spill_outside']:.1f}%, violation "
                f"{sc['violation']:.3f}, {sc['gaussians']} Gaussians, {sc['seconds']:.0f} s")
            del coords, gs, mesh
            torch.cuda.empty_cache()
        best = best_yaw(runs)
        shutil.copyfile(os.path.join(run, runs[best]["dir"], "gen_gs.npz"), os.path.join(run, "gen_gs.npz"))
        torch.cuda.synchronize()
        info = {"variant": variant, "run": os.path.basename(run), "generator": "LaS-Comp (TRELLIS-image-large)",
                "cond": kind, "views": [view["name"]], "view": {"name": view["name"], "visible_px": view["visible_px"],
                                                              "azimuth": az, "elevation": el},
                "partial": {"source": "prep/observed.npz['observed']", "min_pts": args.min_pts},
                "canonical_azimuth": CANON_AZ, "yaw_estimate": est, "yaw": best,
                "yaw_rule": "lowest violation; q = Rz(yaw) p", "runs": {f"{y:g}": r for y, r in runs.items()},
                "output": "gen_gs.npz", "frame": "scene world", "gaussians": runs[best]["gaussians"],
                "voxels": runs[best]["voxels"], "seeds": {"seed": args.seed},
                "ss_sampler": {**SS, "steps": args.ss_steps, "cfg_strength": args.ss_cfg, "rescale_t": args.rescale_t},
                "slat_sampler": {**SLAT, "steps": args.slat_steps, "cfg_strength": args.slat_cfg},
                "lascomp": {"alpha_eta": args.alpha_eta, "optimization_step": args.optimization_step,
                            "lr_sample": args.lr_sample},
                "seconds": time.time() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
                "prep": args.prep}
        with open(os.path.join(run, "info.json"), "w") as f:
            json.dump(info, f, indent=1)
        log(f"[{variant}] best yaw {best:g} (estimate {est:.1f}): {info['gaussians']} Gaussians, "
            f"{info['seconds']:.0f} s, peak {info['peak_gb']:.1f} GB -> {run}/gen_gs.npz")
    except Exception:
        with open(os.path.join(run, "failed.json"), "w") as f:
            json.dump({"variant": variant, "error": traceback.format_exc()}, f, indent=1)
        raise


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True, help="output/completion/complete_gen7/<name>/k<k>; runs go to lascomp_<variant>")
    ap.add_argument("--variants", "--variant", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--tag", default="", help="appended to the run names")
    ap.add_argument("--view", default=None, help="prep view name of the image (default: the largest visible_px)")
    ap.add_argument("--yaw_offsets", type=float, nargs="+", default=[0, 90, 180, 270],
                    help="yaws to run = the estimate + these (deg)")
    ap.add_argument("--yaws", type=float, nargs="+", default=None, help="absolute yaws (deg) instead of the offsets")
    ap.add_argument("--min_pts", type=int, default=1, help="observed points a 64^3 voxel needs to be in the partial")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ss_steps", type=int, default=SS["steps"])
    ap.add_argument("--ss_cfg", type=float, default=SS["cfg_strength"])
    ap.add_argument("--slat_steps", type=int, default=SLAT["steps"])
    ap.add_argument("--slat_cfg", type=float, default=SLAT["cfg_strength"])
    ap.add_argument("--rescale_t", type=float, default=LASCOMP["rescale_t"])
    ap.add_argument("--alpha_eta", type=float, default=LASCOMP["alpha_eta"])
    ap.add_argument("--optimization_step", type=int, default=LASCOMP["optimization_step"])
    ap.add_argument("--lr_sample", type=float, default=LASCOMP["lr_sample"])
    ap.add_argument("--mesh", choices=["on", "off"], default="on", help="also decode and keep the mesh (output_mesh.glb)")
    ap.add_argument("--lascomp_root", default=LASCOMP_ROOT)
    ap.add_argument("--ckpt", default=None, help="default <lascomp_root>/ckpt/ckpt_image_large (PATCHES.md)")
    ap.add_argument("--check", action="store_true", help="GPU import check: load the pipeline, print the models, exit")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.prep, args.out = os.path.abspath(args.prep), os.path.abspath(args.out)
    args.variants = list(dict.fromkeys(args.variants))
    ckpt = args.ckpt or os.path.join(args.lascomp_root, "ckpt", "ckpt_image_large")
    if args.check:
        model = LasComp(args.lascomp_root, ckpt)
        log(f"[CHECK] LaS-Comp pipeline on {model.torch.cuda.get_device_name(0)}: {sorted(model.pipe.models)}")
        return
    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
    grids = load_grids(os.path.join(args.prep, "grids.npz"))
    with open(os.path.join(args.prep, "views", "cams.json")) as f:
        cams = {v["name"]: v for v in json.load(f)}
    if args.view and args.view not in cams:
        raise SystemExit(f"--view {args.view}: not in cams.json ({sorted(cams)})")
    with np.load(os.path.join(args.prep, "observed.npz")) as z:
        observed = z["observed"].astype(np.float64)
    os.makedirs(args.out, exist_ok=True)
    model = LasComp(args.lascomp_root, ckpt)
    failed = []
    for variant in args.variants:
        try:
            run_variant(model, variant, args, frame, grids, cams, observed)
        except Exception:
            traceback.print_exc()
            log(f"[ERROR] variant {variant} failed, continuing")
            failed.append(variant)
        model.torch.cuda.empty_cache()
    if failed:
        log(f"[ERROR] failed variants: {' '.join(failed)}")
        sys.exit(1)
    log(f"[INFO] all variants done: {' '.join(args.variants)}")


if __name__ == "__main__":
    main()
