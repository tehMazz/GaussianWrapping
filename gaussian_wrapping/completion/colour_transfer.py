"""Colour transfer for generated Gaussians, fitted on corresponding surfaces (gen7 completion study; CPU only).

    python gaussian_wrapping/completion/colour_transfer.py --prep <prep> --model <beags dir> --run <run dir> \
        [--maps affine per_channel moment palette] [--suffix pm | --out <dir>] [--target view|f_dc] [--radius_vox 1] \
        [--gen_smooth_vox 1] [--ridge 5e-3] [--gain_min 0.5] [--min_pairs 500] [--palette_kappa 1000] \
        [--palette_form channel|on_global] [--palette_kmax 6] [--palette_sel_min 50] \
        [--hue_share 0.05] [--map auto|affine|per_channel|moment|offset|identity|palette] [--no_sel_check]
gen7d default: --maps affine per_channel moment palette, out <run>pm. gen7c candidates: --maps affine per_channel
moment offset --suffix cm; the gen7c <run>cm dirs themselves are no longer reproduced bit for bit, because the
selection check changed in the gen7d fix (hue tests, no test pairs in any check reference; step 4).

A generator returns the whole object, including its own copy of the surface we observed. That copy and our model
show the same surface, so their colours can be compared point by point. The old seam map (completion_gs.py
colour_match) compared the generated back edge with our least-observed edge Gaussians and washed colours out.

1. Well-observed Gaussians of our model: label k, observed and not closure (prep seen.pt), opacity > --min_opacity
   (sigmoid, as the completion renders use it), seen weight (total px of colour over the train views) in the top
   1 - --seen_quantile of the observed label-k ones. seen.pt holds a pixel weight per Gaussian, not view counts.
   Their colour (--target view, default) is what the train views show: the SH colour (degree of the ply,
   clip(eval_sh + 0.5, 0, 1)) averaged over the train cameras (model cfg_args: source_path, eval, llff split, minus the
   prep's wedge hold-out) that see the Gaussian: in front of the camera, inside its field of view, and not behind our
   own label-k surface (a z-buffer of the label-k Gaussians with opacity > --min_opacity, pixels of --vis_pix_vox prep
   voxels at the object's depth, 3x3 min filter to close holes, tolerance --vis_tol_vox voxels). A Gaussian no camera
   passes falls back to the in-front / in-view cameras, then to its SH0. The generated Gaussians are merged with
   f_rest = 0 (view-independent), so their SH0 has to match this average; clip(SH0) itself (--target f_dc) is
   0.02-0.035 darker on the 3D-OVS objects (forward-facing, every view sees the front) and within 0.01 on the 360
   ones, and off by > 0.1 on 40-47 % of the Gaussians (gen7c review).
2. Pairs: every generated Gaussian of the FULL <run>/gen_gs.npz with opacity > --gen_min_opacity that lies within
   --radius_vox prep voxels of a well-observed one. Target = distance-weighted mean (Gaussian kernel, sigma =
   radius / 2, up to --knn neighbours within the radius) of our well-observed colours around it. With
   --gen_smooth_vox > 0 the generated side is averaged the same way over the generator's own on-surface Gaussians
   before the fit: the two textures never line up exactly, and a regression on the raw generated colour (an input
   with noise) shrinks the map's gain, i.e. flattens the colours towards our mean (errors-in-variables attenuation).
   The map is applied to raw colours, and every error below is measured on raw generated colours.
3. Spatial blocks of --block_vox voxels: 80 % fit, 10 % validation (picks the map), 10 % test (the reported
   held-out errors; used for nothing else). Maps fitted on the fit blocks: affine rgb_ours = A rgb_gen + b (3x3 +
   offset), IRLS with a Huber loss on the residual norm (delta = --huber x the median residual, re-estimated each
   step) and a ridge pull of A towards the identity (--ridge x summed weight); a per-channel gain / offset fit (same
   loss, ridge towards gain 1); a moment map (per-channel gain = std(ours) / std(generated) on 2-voxel block means of
   the fit pairs, offset Huber-fitted: contrast as ours, whatever the texture correlation); an offset-only map (A = I,
   Huber mean of the residuals). Gain limit: A's singular values (the per-channel gains) are clipped to [--gain_min,
   --gain_max] and the offset refitted (Huber). Where the two textures barely correlate, the least-squares answer is
   "every colour -> our mean colour": a flat wash, the failure of the old seam map (gen7 cat, ReconViaGen v0.5 p2:
   R gain 0.04); the selection check below turns such a map down for the moment or offset one.
4. The map applied: of the maps with a lower validation error than identity (affine only if det > 0 and cond <=
   --max_cond), the one with the lowest validation error that passes the selection check; identity if none does,
   or if there are fewer than --min_pairs pairs (the guard). The selection check exists because the map is fitted on
   the generator's copy of the observed side and applied to a disjoint set of colours (the Union selection, the
   never-observed side), which can lie outside the paired range (gen7c review: carton UniForge3D, bonsai). With
   mean shift d = mean(map(x) - x), a map passes when, on the selection:
   - shift agrees with the pairs: |d_sel - d_pairs| <= max(--sel_gap, --sel_gap_rel x |d_pairs|);
   - no flattening beyond ours: per channel std(map(sel)) / std(sel) >= --sel_contrast x min(1, r_c), r_c =
     std(ours) / std(generated) on 2-voxel block means of the pairs (how much flatter ours is on the same surface);
   - not pushed away from our colours: |mean map(sel) - mean ours| <= |mean sel - mean ours| + --sel_away;
   - hue tests (gen7d fix; hue_rotation, CIELAB hue of colours with C* > --hue_chroma before and after): the share of
     the selection whose hue the map turns by more than --hue_rot (30) degrees is at most --hue_share (0.05) plus the
     share of the pairs it turns by as much TOWARDS our hue (a turn the pairs justify: a generator that painted a
     material with the wrong hue); the same on the darkest --hue_dark_q (10 %) of the selection by L* against the
     darkest 10 % of the pairs, at most --hue_dark_share (0.1: a tenth of the colours, 1 % of the selection) plus the
     justified share (a gain > 1 with a negative offset clips the dark tail into another hue); and on the pairs the
     share more than 30 degrees off our hue must not grow by more than --hue_share (all) / --hue_dark_share (the
     darkest 10 %).
     The shift / contrast / away tests cannot see a hue turn: gen7d cat UniForge3D p1 (moment map, R gain 1.41,
     offset -0.42) turned 19 % of the selection (its darkest 10 %: 68 %) from rust to olive-grey and teal and passed
     them. On the gen7c / gen7d outputs these tests fail the judged losses and the reviewers' bad cases and nothing
     else: the gen7c offset maps of cat ReconViaGen v0.5 p2 (hue) and pig UniForge3D p1 (dark underside -> green:
     hue_pairs), the gen7c moment maps of Pooh UniForge3D p1 (navy darks: hue_pairs) and kitchen UniForge3D p1
     (purple-blue darks: dark_hue), the gen7c offset map of kitchen LaS-Comp p2 (olive-green lift: hue), and the gen7d
     palettes of cat UniForge3D p1 and kitchen MV-SAM3D p3i (dark_hue). Black has no hue: lifting near-black to a
     dark brown (kitchen LaS-Comp p2 tracks) is not seen by them.
   The references (our mean colour: our well-observed Gaussians outside the test blocks; r_c and the pairs: fit +
   validation pairs) never use the test blocks, so the reported test errors stay held out (gen7d code review).
   The offset-only map passes the first two by construction (up to clipping), the moment map the second.
   gen7c, 42 runs, before the moment map existed: the best map by validation error failed in 23, flattening the
   selection (contrast) in 17, extrapolating badly in 11 (shift; mostly selections darker than anything paired:
   bench, bonsai, carton), pushing it away from ours in 4. --no_sel_check skips the check;
   --map forces one map (the min-pairs guard still wins; the check is recorded, not applied). Only the --maps
   candidates can be chosen (every map is fitted and recorded). gen7c judged (36 merged pairs): the offset map caused 2
   of the 3 losses (dark colours shifted to grey / green), so it is no longer a default candidate (the hue tests now
   fail both of those maps as well).
4b. Palette map (--maps palette; gen7d). One map for the whole observed surface mixes materials: on the cat the pairs
   pool white belly and orange fur, and the global map pulls the fur towards khaki. The generator paints its materials
   separately, so the pairs are grouped by the GENERATOR's colour: k-means in CIELAB on the smoothed generated colours
   (palette_features: averaged over the generator's own Gaussians within --gen_smooth_vox x the radius) of the fit
   pairs, K = 1 .. --palette_kmax, clusters below max(--palette_min_frac x fit pairs, --palette_min_n) merged into the
   nearest. Per cluster a per-channel gain + offset map (--palette_form channel, the default): y_c ~ a_c (x_c - mu_c) +
   m_c on the generated colours, Huber IRLS, with a hierarchical ridge towards the global map (the map step 4 chose,
   the prior) worth --palette_kappa pseudo-pairs: the cluster's own colours labelled with the global map's colours
   (fit_cluster), so a small cluster stays near the global map and a large one follows its data. The gain is the
   within-material regression slope, which is the contrast ratio times the correlation of the two textures (they never
   line up exactly), so it flattens (gen7d code review: 383 of 645 per-cluster checks failed on contrast, 42 % of the
   selected Gaussians fell back to the global map). The fix is the 'own_mean' fallback below (the material's own mean
   colour with the global map's contrast), not a per-material moment gain: the clusters are cut on the generated
   colour, so inside one the generated spread is narrowed and ours is not, and std(ours) / std(generated) is biased
   high (tried on 21 gen7d runs: median 2.4, 67 % of the clusters at the 2.0 gain limit). A channel spreading less
   than --palette_floor (rgb std) inside the material keeps the global map's gain in the proportion 1 - var / floor^2,
   whatever the cluster's size (a saturated channel, e.g. the R of a yellow, has a noise gain). Gains clipped per
   channel to [--gain_min, --gain_max] (no sign flip), the fit's own mean colour mapped to its fitted mean. Why
   per-channel: a free per-cluster affine is ill-conditioned (a material's colours spread mostly along shading and the
   pairs' textures do not line up, so its cross terms fit noise: cat GenIA p3, singular values 2.8 / 1.0 / 0.25 in the
   dark cluster, rejected by the contrast check); 6 parameters per cluster are identified by each channel's own
   spread, and per-material gains + offsets are the von Kries model with an
   offset, per material. On a synthetic two-material case it recovers both true maps (test L2 < 0.002, the best
   single affine 0.019); --palette_form on_global (the same correction applied to the global map's output, which
   keeps the global map's cross-channel terms and nests it exactly) does not, because those cross terms were fitted
   to the mixture of materials; on 10 real runs the two forms' chosen palettes had validation errors within 0.001.
   Applied to every generated Gaussian
   with soft assignment: s = softmax(-d^2 / (2 s^2)) over the centres in Lab (s^2: the pooled within-cluster variance),
   so maps blend at material borders; with m the Mahalanobis distance to the nearest cluster (its covariance +
   --palette_cov_floor^2 I), the cluster maps hand over between m = --palette_far and far + 1 to the global map,
   itself blended linearly towards identity, reached at m = --palette_ident: a colour unlike every paired material is
   never given an extrapolated cluster map. Each cluster's map weight is also limited to its OWN range (the softmax
   times clip(far + 1 - m_k), renormalised; palette_weights): a tight cluster next to a broad one no longer gives its
   map to colours inside the broad one's range (gen7d code review, check A). Selection check per cluster holding >=
   --palette_sel_min (50) selected Gaussians (hard assignment), against its own pairs, our mean colour of them and
   its own contrast reference r_c (its pairs' 2-voxel block means; the global r_c with fewer than 10 blocks), with
   the hue tests: its own map, else 'own_mean' (the global map's gains around the cluster's own fitted mean: the
   material's colour without its own, flattened contrast), else the global map (skipped when it is identity), else
   identity.
   A cluster with fewer selected Gaussians keeps its own map unless a gain hit the limit, then takes own_mean (its
   map still recolours the whole material in the full output). The whole map then passes the step 4 check with the
   pairs reweighted to the selection's material mix (shift, our mean colour; contrast reference: the smaller of the
   global r_c and r_c of the reweighted pairs, which is biased high when the dominant material is flat or saturated in
   the generator: the gen7d-fix trials failed kitchen UniForge3D p1 with it alone, the global r_c alone failed Pooh
   UniForge3D p1, both on the contrast between materials that ours has less of).
   K: the smallest within --palette_tol (relative) of the lowest validation error among the K passing; K = 1 is the
   global map itself, so the palette is never worse on the validation blocks than the global map. K >= 2 makes the
   map 'palette'.
5. Output rgb clipped to [0, 1], converted back to raw f_dc. Written to <out>/gen_gs.npz (the run's FULL generator
   output, every row recoloured with the same map: completion_videos.py shows it as the generator alone, and
   union.py, which selects on position and opacity only, would select the same rows again) and then
   <out>/select/gen_gs.npz (the run's Union selection, which completion_gs.py --select given merges); every key but
   f_dc is copied unchanged. The selection is written last, so it is never older than gen_gs.npz
   (slurm/gw_g7_merge.sh re-runs union on an older one).
Merge (SOURCE.txt): RUNS="<run>pm" STAGES="merge render" sbatch slurm/gw_g7_merge.sh with its default GS_ARGS
(--filter_cap 0.25 --refit_iters 0 --no_colour_match: a refit would re-optimise f_dc of the new rows and undo the map).
Writes also <out>/colour_fit.json (map, pairs, target, selection check, errors before / after on fit / validation /
test pairs and on test block means of 2 voxels, where the texture misalignment averages out; with palette among the
maps: 'global_map', 'palette' (K by validation error, per-cluster centres / sizes / maps / checks, of the K >= 2
palette with the lowest validation error when K = 1 won) and 'tone' (opacity-weighted mean Lab of the selection
before / after, of our well-observed colours, and of our colours of the materials the selection belongs to)),
<out>/colour_fit.jpg (paired swatches, block-mean swatches, histograms; one strip per palette material: ours /
generated before / after, selected before / after), <out>/SOURCE.txt.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import struct
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

GW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # gaussian_wrapping/
SH_C0 = 0.28209479177387814
LUMA = np.array([0.299, 0.587, 0.114])
PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
             "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}
MAP_NAMES = ("affine", "per_channel", "moment", "offset", "identity", "palette")
GLOBAL_MAPS = ("affine", "per_channel", "moment", "offset")  # one map for every colour
GEN7C_MAPS = ("affine", "per_channel", "moment", "offset")  # gen7c candidates (<run>cm)
DEFAULT_MAPS = ("affine", "per_channel", "moment", "palette")  # gen7d default (<run>pm): no offset map


def _module(name, rel):
    """a repo module by file path (the scene package __init__ imports the CUDA rasterizer)."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(GW_DIR, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------------- conversions
def fdc_to_rgb(f_dc):
    """raw SH0 -> rgb (not clipped)."""
    return 0.5 + SH_C0 * np.asarray(f_dc, np.float64)


def rgb_to_fdc(rgb):
    return (np.asarray(rgb, np.float64) - 0.5) / SH_C0


def apply_map(rgb, A, b):
    """clip(A rgb + b) for (N, 3) rgb in [0, 1]."""
    return np.clip(np.asarray(rgb, np.float64) @ np.asarray(A, np.float64).T + np.asarray(b, np.float64), 0.0, 1.0)


# ------------------------------------------------------------------------------------------------------- our model
def read_ply_vertices(path, names=None, rows=None):
    """binary little-endian PLY vertex properties as a dict of arrays (memory-mapped; `names` only if given, `rows`
    only if given). names=[] returns just the property names under key None."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            header += line
    lines = header.decode("ascii", "replace").splitlines()
    assert "format binary_little_endian 1.0" in lines, f"{path}: only binary little-endian PLY is read"
    n, props, in_vertex = 0, [], False
    for ln in lines:
        tok = ln.split()
        if tok[:1] == ["element"]:
            in_vertex = tok[1] == "vertex"
            if in_vertex:
                n = int(tok[2])
            elif props:
                break  # vertex element first (GW writes only that one)
        elif tok[:1] == ["property"] and in_vertex:
            assert tok[1] != "list", f"{path}: list property in vertex"
            props.append((tok[2], "<" + PLY_TYPES[tok[1]]))
    if names is not None and len(names) == 0:
        return {None: [p for p, _ in props]}
    mm = np.memmap(path, dtype=np.dtype(props), mode="r", offset=len(header), shape=(n,))
    rec = mm if rows is None else mm[np.asarray(rows)]
    keep = [p for p, _ in props] if names is None else names
    return {p: np.asarray(rec[p]) for p in keep}


def load_ours(model_dir, iteration):
    """our GW model: world xyz, SH0 rgb (clipped), opacity (sigmoid), labels (labels.pt), ply path."""
    import torch
    d = os.path.join(model_dir, "point_cloud", f"iteration_{iteration}")
    ply = os.path.join(d, "point_cloud.ply")
    v = read_ply_vertices(ply, ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"])
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rgb = np.clip(fdc_to_rgb(np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)), 0, 1)
    opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    labels = torch.load(os.path.join(d, "labels.pt"), map_location="cpu").int().numpy()
    return {"xyz": xyz, "rgb": rgb, "opacity": opacity, "labels": labels, "ply": ply}


def load_sh(ply, rows):
    """(N, 3, (deg + 1)^2) SH coefficients of the given rows (f_dc + f_rest, 3DGS layout) and the degree."""
    names = read_ply_vertices(ply, [])[None]
    n_rest = sum(p.startswith("f_rest_") for p in names)
    deg = int(round(np.sqrt(n_rest // 3 + 1))) - 1
    assert 3 * ((deg + 1) ** 2 - 1) == n_rest, f"{ply}: {n_rest} f_rest values"
    v = read_ply_vertices(ply, [f"f_dc_{c}" for c in range(3)] + [f"f_rest_{i}" for i in range(n_rest)], rows)
    dc = np.stack([v[f"f_dc_{c}"] for c in range(3)], 1).astype(np.float64)[:, :, None]
    if n_rest == 0:
        return dc, 0
    rest = np.stack([v[f"f_rest_{i}"] for i in range(n_rest)], 1).astype(np.float64).reshape(len(dc), 3, -1)
    return np.concatenate([dc, rest], 2), deg


def read_cfg_args(model_dir):
    """the model's cfg_args (a printed argparse.Namespace) as a dict, without eval."""
    with open(os.path.join(model_dir, "cfg_args")) as f:
        node = ast.parse(f.read().strip(), mode="eval").body
    assert isinstance(node, ast.Call), f"{model_dir}/cfg_args: not Namespace(...)"
    return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}


def _read_images_binary(path):
    """COLMAP images.bin: (name, qvec, tvec, camera_id) per image, 2D points skipped."""
    out = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            props = struct.unpack("<idddddddi", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            n2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * n2d, 1)
            out.append((name.decode("utf-8"), np.array(props[1:5]), np.array(props[5:8]), props[8]))
    return out


def train_cameras(source_path, eval_=True, llff=8, exclude=()):
    """the model's train cameras (beags/splits.split_cameras on the COLMAP model, sorted by image name as
    scene/dataset_readers.py), minus `exclude` (image names): list of namespaces with image_name, R (world -> camera),
    t, C (centre), tanx, tany (tan of the half field of view; the renderer's principal point is the image centre)."""
    cl = _module("_ct_colmap_loader", "scene/colmap_loader.py")
    splits = _module("_ct_beags_splits", "beags/splits.py")
    ext = intr = None
    for sub in ("sparse", os.path.join("sparse", "0")):
        d = os.path.join(source_path, sub)
        if os.path.isfile(os.path.join(d, "images.bin")) and os.path.isfile(os.path.join(d, "cameras.bin")):
            ext, intr = _read_images_binary(os.path.join(d, "images.bin")), cl.read_intrinsics_binary(
                os.path.join(d, "cameras.bin"))
        elif os.path.isfile(os.path.join(d, "images.txt")) and os.path.isfile(os.path.join(d, "cameras.txt")):
            ext = [(e.name, e.qvec, e.tvec, e.camera_id) for e in
                   cl.read_extrinsics_text(os.path.join(d, "images.txt")).values()]
            intr = cl.read_intrinsics_text(os.path.join(d, "cameras.txt"))
        if ext is not None:
            break
    if ext is None:
        raise FileNotFoundError(f"no COLMAP model in {source_path}/sparse[/0]")
    cams = []
    for name, q, t, cid in ext:
        c = intr[cid]
        if c.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = c.params[0]
        elif c.model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
            fx, fy = c.params[0], c.params[1]
        else:
            raise ValueError(f"camera model {c.model} not handled")
        R = cl.qvec2rotmat(q)
        cams.append(SimpleNamespace(image_name=os.path.splitext(os.path.basename(name))[0], R=R, t=np.asarray(t),
                                    C=-R.T @ np.asarray(t), tanx=c.width / (2 * fx), tany=c.height / (2 * fy)))
    cams.sort(key=lambda c: c.image_name)
    train, _ = splits.split_cameras(cams, source_path, eval_, llff)
    return [c for c in train if c.image_name not in set(exclude)]


def view_averaged_rgb(sh, deg, xyz, occ_xyz, cams, vox, pix_vox=1.0, tol_vox=6.0, near=0.01, centre=None,
                      max_buf=4096):
    """per Gaussian (sh (N, 3, K), world xyz (N, 3)): mean over the cameras that see it of clip(eval_sh + 0.5, 0, 1).
    A camera sees it when it is in front (z > near), inside the field of view, and not more than tol_vox voxels behind
    the z-buffer of occ_xyz (points; pixel = pix_vox voxels at the depth of `centre`, 3x3 min filter closes holes).
    No such camera: mean over the in-front / in-view ones; none either: clip(SH0). Returns (rgb (N, 3), info)."""
    eval_sh = _module("_ct_sh_utils", "utils/sh_utils.py").eval_sh
    xyz, occ_xyz = np.asarray(xyz, np.float64), np.asarray(occ_xyz, np.float64)
    centre = np.median(xyz, 0) if centre is None else np.asarray(centre, np.float64)
    n = len(xyz)
    acc, cnt = np.zeros((n, 3)), np.zeros(n, np.int64)
    acc_f, cnt_f = np.zeros((n, 3)), np.zeros(n, np.int64)
    tol = tol_vox * vox

    def project(p, cam, W, H):
        pc = p @ cam.R.T + cam.t
        z = pc[:, 2]
        zs = np.where(z > near, z, 1.0)
        u = (pc[:, 0] / zs / cam.tanx + 1) * 0.5 * W
        v = (pc[:, 1] / zs / cam.tany + 1) * 0.5 * H
        ok = (z > near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        return z, np.where(ok, v.astype(np.int64) * W + u.astype(np.int64), -1), ok

    for cam in cams:
        z_ref = float(centre @ cam.R[2] + cam.t[2])
        if z_ref <= near:
            continue
        f = z_ref / (pix_vox * vox)
        W = int(np.clip(np.ceil(2 * f * cam.tanx), 8, max_buf))
        H = int(np.clip(np.ceil(2 * f * cam.tany), 8, max_buf))
        z, pix, inside = project(xyz, cam, W, H)
        if not inside.any():
            continue
        zo, pixo, oko = project(occ_xyz, cam, W, H)
        buf = np.full(W * H, np.inf)
        np.minimum.at(buf, pixo[oko], zo[oko])
        buf = minimum_filter(buf.reshape(H, W), size=3, mode="constant", cval=np.inf).reshape(-1)
        idx = np.flatnonzero(inside)
        d = xyz[idx] - cam.C
        rgb = np.clip(eval_sh(deg, sh[idx], d / np.linalg.norm(d, axis=1, keepdims=True)) + 0.5, 0.0, 1.0)
        acc_f[idx] += rgb
        cnt_f[idx] += 1
        vis = z[idx] <= buf[pix[idx]] + tol
        acc[idx[vis]] += rgb[vis]
        cnt[idx[vis]] += 1
    out = np.clip(fdc_to_rgb(sh[:, :, 0]), 0, 1)
    fb = (cnt == 0) & (cnt_f > 0)
    out[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0, None]
    out[fb] = acc_f[fb] / cnt_f[fb, None]
    info = {"cameras": len(cams), "views_median": float(np.median(cnt)) if n else 0.0,
            "views_in_front_median": float(np.median(cnt_f)) if n else 0.0,
            "fallback_in_view": int(fb.sum()), "fallback_sh0": int(((cnt == 0) & (cnt_f == 0)).sum()),
            "pix_vox": pix_vox, "tol_vox": tol_vox}
    return out, info


def well_observed(labels, k, observed, closure, opacity, seen=None, min_opacity=0.3, seen_quantile=0.25):
    """mask of our label-k Gaussians whose colour the photos pinned down, and the seen threshold used."""
    base = (labels == k) & observed & ~closure & (opacity > min_opacity)
    thr = None
    if seen is not None and seen_quantile > 0 and base.any():
        thr = float(np.quantile(seen[base], seen_quantile))
        base = base & (seen >= thr)
    return base, thr


# ----------------------------------------------------------------------------------------------------------- pairs
def kernel_mean(tree, values, query, radius, knn=16, chunk=200000):
    """distance-weighted mean of `values` (rows of the tree's points) within `radius` of each query point (Gaussian
    kernel, sigma = radius / 2, up to knn neighbours). Returns (mean (N, C), distance to the nearest (N,), any (N,))."""
    query = np.asarray(query, np.float64)
    mean = np.zeros((len(query), values.shape[1]))
    nearest = np.full(len(query), np.inf)
    for s in range(0, len(query), chunk):
        d, j = tree.query(query[s:s + chunk], k=knn, distance_upper_bound=radius)
        if knn == 1:
            d, j = d[:, None], j[:, None]
        ok = np.isfinite(d)
        w = np.where(ok, np.exp(-0.5 * (np.where(ok, d, 0) / (0.5 * radius)) ** 2), 0.0)
        j = np.where(ok, j, 0)
        ws = w.sum(1)
        mean[s:s + chunk] = (w[..., None] * values[j]).sum(1) / np.maximum(ws, 1e-12)[:, None]
        nearest[s:s + chunk] = d[:, 0]
    return mean, nearest, np.isfinite(nearest)


def build_pairs(gen_xyz, gen_rgb, gen_opacity, obs_xyz, obs_rgb, radius, knn=16, gen_min_opacity=0.3,
                gen_smooth=1.0):
    """pairs (generated Gaussian on the observed surface, our colour there).
    Returns idx (rows of the generated set), x (raw generated rgb), x_fit (generated rgb averaged over the
    generator's on-surface Gaussians within gen_smooth x radius; = x if gen_smooth == 0), y (our kernel mean), dist
    (to the nearest well-observed Gaussian)."""
    gen_xyz = np.asarray(gen_xyz, np.float64)
    empty = {"idx": np.zeros(0, np.int64), "x": np.zeros((0, 3)), "x_fit": np.zeros((0, 3)), "y": np.zeros((0, 3)),
             "dist": np.zeros(0)}
    if len(obs_xyz) == 0:
        return empty
    tree = cKDTree(obs_xyz)
    cand = np.flatnonzero(np.asarray(gen_opacity) > gen_min_opacity)
    d1, _ = tree.query(gen_xyz[cand], k=1, distance_upper_bound=radius)
    idx = cand[np.isfinite(d1)]
    if len(idx) == 0:
        return empty
    y, dist, _ = kernel_mean(tree, obs_rgb, gen_xyz[idx], radius, knn)
    x = np.asarray(gen_rgb, np.float64)[idx]
    x_fit = x
    if gen_smooth > 0:
        x_fit, _, _ = kernel_mean(cKDTree(gen_xyz[idx]), x, gen_xyz[idx], gen_smooth * radius, knn)
    return {"idx": idx, "x": x, "x_fit": x_fit, "y": y, "dist": dist}


def block_assign(xyz, block, fracs=(0.1, 0.1), seed=0):
    """split of points by whole spatial blocks (edge `block`), drawn in random order: 0 = fit, 1 = ~fracs[0] of the
    points (validation), 2 = ~fracs[1] (test); per point at random if there are fewer than 10 blocks."""
    rng = np.random.default_rng(seed)
    n = len(xyz)
    out = np.zeros(n, np.int8)
    if n == 0:
        return out
    keys = np.floor(np.asarray(xyz, np.float64) / block).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    nb = int(inv.max()) + 1
    edges = np.cumsum(fracs)
    if nb < 10:
        r = rng.random(n)
        out[r < edges[0]] = 1
        out[(r >= edges[0]) & (r < edges[1])] = 2
        return out
    order = rng.permutation(nb)
    cum = np.cumsum(np.bincount(inv, minlength=nb)[order])
    i1 = int(np.searchsorted(cum, edges[0] * n)) + 1
    i2 = max(int(np.searchsorted(cum, edges[1] * n)) + 1, i1 + 1)
    lab = np.zeros(nb, np.int8)
    lab[order[:i1]] = 1
    lab[order[i1:i2]] = 2
    return lab[inv]


# ------------------------------------------------------------------------------------------------------------- fit
def _irls(X, y, prior, R, w, ridge, huber, iters):
    """min sum omega_i |X_i M - y_i|^2 + ridge * sum(omega) * |R (M - prior)|^2, omega = w * Huber weights of the
    residual norms (delta = huber x median residual, re-estimated each step). X (N, P), y (N, C), M (P, C)."""
    M = prior.copy()
    for _ in range(iters):
        r = np.linalg.norm(X @ M - y, axis=1) if y.ndim == 2 else np.abs(X @ M - y)
        delta = huber * max(float(np.median(r)), 1e-6)
        omega = w * np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        lam = ridge * omega.sum()
        G = (X * omega[:, None]).T @ X + lam * R
        H = (X * omega[:, None]).T @ y + lam * R @ prior
        M_new = np.linalg.solve(G + 1e-12 * np.eye(len(G)), H)
        done = np.abs(M_new - M).max() < 1e-8
        M = M_new
        if done:
            break
    return M


def fit_affine(x, y, w=None, ridge=1e-3, huber=1.5, iters=30):
    """robust 3x3 + offset map y ~ A x + b, ridge pull of A towards the identity (b free). Returns (A, b)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    w = np.ones(len(x)) if w is None else np.asarray(w, np.float64)
    X = np.c_[x, np.ones(len(x))]
    prior = np.vstack([np.eye(3), np.zeros((1, 3))])
    M = _irls(X, y, prior, np.diag([1.0, 1.0, 1.0, 0.0]), w, ridge, huber, iters)
    return M[:3].T.copy(), M[3].copy()


def fit_gain(x, y, w=None, ridge=1e-3, huber=1.5, iters=30):
    """robust per-channel gain / offset y_c ~ a_c x_c + b_c, ridge pull of a_c towards 1. Returns (a (3,), b (3,))."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    w = np.ones(len(x)) if w is None else np.asarray(w, np.float64)
    a, b = np.ones(3), np.zeros(3)
    for c in range(3):
        X = np.c_[x[:, c], np.ones(len(x))]
        m = _irls(X, y[:, c], np.array([1.0, 0.0]), np.diag([1.0, 0.0]), w, ridge, huber, iters)
        a[c], b[c] = m
    return a, b


def robust_offset(x, y, A, huber=1.5, iters=30):
    """offset b of y ~ A x + b with A fixed: Huber IRLS mean of the residuals y - A x. x, y (N, C), A (C, C)."""
    r = np.asarray(y, np.float64) - np.asarray(x, np.float64) @ np.asarray(A, np.float64).T
    b = np.median(r, 0)
    for _ in range(iters):
        e = np.linalg.norm(r - b, axis=1)
        delta = huber * max(float(np.median(e)), 1e-6)
        omega = np.where(e <= delta, 1.0, delta / np.maximum(e, 1e-12))
        b_new = (omega[:, None] * r).sum(0) / omega.sum()
        done = np.abs(b_new - b).max() < 1e-9
        b = b_new
        if done:
            break
    return b


def limit_gain(A, gain_min=0.5, gain_max=2.0):
    """A with its singular values clipped to [gain_min, gain_max]: no colour direction is flattened (or stretched)
    by more than that. Returns (A clipped, singular values before)."""
    U, s, Vt = np.linalg.svd(np.asarray(A, np.float64))
    return U @ np.diag(np.clip(s, gain_min, gain_max)) @ Vt, s


def pair_errors(pred, y):
    """rgb residuals on pairs: mean / median L2, per-channel mean bias (ours - pred), per-channel std ratio."""
    if len(y) == 0:
        return None
    r = np.linalg.norm(pred - y, axis=1)
    return {"n": int(len(y)), "mean_l2": float(r.mean()), "median_l2": float(np.median(r)),
            "bias_rgb": [float(v) for v in (y - pred).mean(0)],
            "std_ratio_rgb": [float(v) for v in pred.std(0) / np.maximum(y.std(0), 1e-9)]}


HUE = {"rot": 30.0, "share": 0.05, "dark_share": 0.1, "chroma": 10.0, "dark_q": 0.1, "min_n": 50}  # module doc, step 4
CHECKS = ("shift", "contrast", "away", "hue", "dark_hue", "hue_pairs")


def selection_check(A, b, x_pairs, sel, ours_mean, contrast_ref, gap_abs=0.05, gap_rel=0.35, keep=0.8, away=0.03,
                    min_std=0.01, y_pairs=None, hue=None):
    """does the map behave on the selection (sel, raw rgb) as on the pairs (x_pairs, raw generated rgb; y_pairs: our
    colours there, for the hue tests on the pairs)? Module doc, step 4. contrast_ref: per channel std(ours) /
    std(generated) on the pairs' block means. Returns a dict (ok)."""
    sel = np.asarray(sel, np.float64)
    if len(sel) == 0:
        return {"ok": True, "n": 0, "failed": []}
    return selection_check_mapped(x_pairs, apply_map(x_pairs, A, b), sel, apply_map(sel, A, b), ours_mean,
                                  contrast_ref, gap_abs, gap_rel, keep, away, min_std, y_pairs=y_pairs, hue=hue)


def selection_check_mapped(x_pairs, mapped_pairs, sel, after, ours_mean, contrast_ref, gap_abs=0.05, gap_rel=0.35,
                           keep=0.8, away=0.03, min_std=0.01, pair_weights=None, y_pairs=None, hue=None):
    """selection_check on colours already mapped (any map: mapped_pairs = map(x_pairs), after = map(sel));
    pair_weights: the pairs' mean shift and hue shares as weighted means (the palette map: pairs reweighted to the
    selection's material mix). hue: overrides of HUE (rot, share, dark_share, chroma, dark_q, min_n; share None: no
    hue tests)."""
    hp = dict(HUE, **(hue or {}))
    sel = np.asarray(sel, np.float64)
    if len(sel) == 0:
        return {"ok": True, "n": 0, "failed": []}
    w = None if pair_weights is None else np.asarray(pair_weights, np.float64)
    if w is None:
        d_pair = (mapped_pairs - x_pairs).mean(0)
    else:
        d_pair = ((mapped_pairs - x_pairs) * w[:, None]).sum(0) / max(float(w.sum()), 1e-12)
    d_sel = (after - sel).mean(0)
    gap = float(np.linalg.norm(d_sel - d_pair))
    gap_tol = float(max(gap_abs, gap_rel * np.linalg.norm(d_pair)))
    s0, s1 = sel.std(0), after.std(0)
    ratio = s1 / np.maximum(s0, 1e-9)
    need = keep * np.minimum(1.0, np.asarray(contrast_ref, np.float64))
    contrast_ok = bool(np.all((ratio >= need) | (s0 < min_std)))
    dist0 = float(np.linalg.norm(sel.mean(0) - ours_mean))
    dist1 = float(np.linalg.norm(after.mean(0) - ours_mean))
    rec = {"n": int(len(sel)), "shift_pairs": d_pair.tolist(), "shift_selection": d_sel.tolist(), "shift_gap": gap,
           "shift_gap_tol": gap_tol, "shift_ok": gap <= gap_tol, "contrast_ratio": ratio.tolist(),
           "contrast_needed": need.tolist(), "contrast_ok": contrast_ok, "dist_to_ours_before": dist0,
           "dist_to_ours_after": dist1, "away_ok": dist1 <= dist0 + away}
    for key in ("hue", "dark_hue", "hue_pairs"):
        rec[f"{key}_ok"] = True
    if hp["share"] is not None and len(x_pairs):
        # hue: the share of the selection (and of its darkest dark_q by L*) whose hue the map turns by > rot degrees,
        # beyond the share of the pairs (their darkest dark_q) that it turns towards our hue; hue_pairs: the share of
        # the pairs (all, darkest) more than rot degrees off our hue must not grow by more than `share` (the dark
        # tails: dark_share, as a share of a tenth of the colours)
        tol, tol_d, mn = hp["share"], hp["dark_share"], hp["min_n"]
        kw = dict(chroma_min=hp["chroma"], rot=hp["rot"])
        Ls, Lp = rgb_to_lab(sel)[:, 0], rgb_to_lab(x_pairs)[:, 0]
        ds = Ls <= _wquantile(Ls, hp["dark_q"])
        dp = Lp <= _wquantile(Lp, hp["dark_q"], w)
        hs, hsd = hue_rotation(sel, after, **kw), hue_rotation(sel[ds], after[ds], **kw)
        yp = None if y_pairs is None else np.asarray(y_pairs, np.float64)
        hpa = hue_rotation(x_pairs, mapped_pairs, yp, w, **kw)
        hpd = hue_rotation(x_pairs[dp], mapped_pairs[dp], None if yp is None else yp[dp],
                           None if w is None else w[dp], **kw)
        just, justd = hpa.get("justified", 0.0), hpd.get("justified", 0.0)
        rec["hue_test"] = {"selection": hs, "selection_dark": hsd, "pairs": hpa, "pairs_dark": hpd, "params": hp}
        rec["hue_ok"] = bool(hs["n"] < mn or hs["rotated"] <= tol + just)
        rec["dark_hue_ok"] = bool(hsd["n"] < mn or hsd["rotated"] <= tol_d + justd)
        if yp is not None:
            rec["hue_pairs_ok"] = bool((hpa["n"] < mn or hpa["off_after"] - hpa["off_before"] <= tol) and
                                       (hpd["n"] < mn or hpd["off_after"] - hpd["off_before"] <= tol_d))
    rec["ok"] = bool(all(rec[f"{k}_ok"] for k in CHECKS))
    rec["failed"] = [k for k in CHECKS if not rec[f"{k}_ok"]]
    return rec


def choose_map(pairs, split, sel=None, ours_mean=None, contrast_ref=None, ridge=5e-3, huber=1.5, max_cond=20.0,
               min_pairs=500, max_fit_pairs=200000, seed=0, gain_min=0.5, gain_max=2.0, force=None, sel_check=True,
               gap_abs=0.05, gap_rel=0.35, keep_contrast=0.8, max_away=0.03, moment_gain=None, allowed=GEN7C_MAPS,
               hue=None):
    """fits affine, per-channel, moment and offset-only maps on the fit pairs (split == 0), limits the gains to
    [gain_min, gain_max] (singular values of A; per-channel gains) with the offset refitted, and picks the one applied
    (module doc, step 4) on the validation pairs (split == 1) and, with `sel` (raw rgb of the selection), the selection
    check against the fit + validation pairs (never the test ones); `force` (a MAP_NAMES entry) when given (the
    min-pairs guard still wins). moment_gain: per-channel std(ours) / std(generated) on the fit pairs' block means
    (default: on the fit pairs). allowed: the candidates (every map is fitted and recorded; only these can be chosen;
    'palette' is not handled here, see choose_palette). hue: selection_check_mapped. Returns (A, b, info)."""
    n = len(pairs["y"])
    split = np.asarray(split)
    info = {"n_pairs": int(n), "guard": None, "sel_guard": None}
    if n < min_pairs:
        info.update(chosen="identity", guard=f"{n} pairs < {min_pairs}: identity, no fit")
        return np.eye(3), np.zeros(3), info
    tr = np.flatnonzero(split == 0)
    if len(tr) > max_fit_pairs:
        tr = np.random.default_rng(seed).choice(tr, max_fit_pairs, replace=False)
    xf, yf = pairs["x_fit"][tr], pairs["y"][tr]
    A_raw, b_raw = fit_affine(xf, yf, ridge=ridge, huber=huber)
    a_raw, bg_raw = fit_gain(xf, yf, ridge=ridge, huber=huber)
    A, sv = limit_gain(A_raw, gain_min, gain_max)
    b = b_raw if np.allclose(A, A_raw) else robust_offset(xf, yf, A, huber)
    a = np.clip(a_raw, gain_min, gain_max)
    bg = np.array([bg_raw[c] if a[c] == a_raw[c] else
                   robust_offset(xf[:, c:c + 1], yf[:, c:c + 1], [[a[c]]], huber)[0] for c in range(3)])
    b0 = robust_offset(xf, yf, np.eye(3), huber)
    mg = np.asarray(moment_gain if moment_gain is not None else
                    yf.std(0) / np.maximum(pairs["x"][tr].std(0), 1e-9), np.float64)
    am = np.clip(mg, gain_min, gain_max)
    bm = np.array([robust_offset(xf[:, c:c + 1], yf[:, c:c + 1], [[am[c]]], huber)[0] for c in range(3)])
    maps = {"identity": (np.eye(3), np.zeros(3)), "offset": (np.eye(3), b0), "moment": (np.diag(am), bm),
            "per_channel": (np.diag(a), bg), "affine": (A, b)}
    val = split == 1
    if not val.any():
        val = split != 0 if (split != 0).any() else np.ones(n, bool)
    err = {name: pair_errors(apply_map(pairs["x"][val], *m), pairs["y"][val])["mean_l2"] for name, m in maps.items()}
    err["affine_unlimited"] = pair_errors(apply_map(pairs["x"][val], A_raw, b_raw), pairs["y"][val])["mean_l2"]
    det, cond = float(np.linalg.det(A)), float(np.linalg.cond(A))
    affine_ok = det > 0 and cond <= max_cond
    fitted = GLOBAL_MAPS
    cands = sorted((m for m in fitted if m in allowed and err[m] < err["identity"] and (m != "affine" or affine_ok)),
                   key=lambda m: err[m])
    checks = {}
    if sel is not None:
        ck = split != 2  # the checks never see the test pairs
        xk, yk = pairs["x"][ck], pairs["y"][ck]
        om = np.asarray(ours_mean if ours_mean is not None else yk.mean(0), np.float64)
        cr = contrast_ref if contrast_ref is not None else yk.std(0) / np.maximum(xk.std(0), 1e-9)
        checks = {m: selection_check(*maps[m], xk, sel, om, cr, gap_abs, gap_rel, keep_contrast, max_away,
                                     y_pairs=yk, hue=hue) for m in fitted}
    best = cands[0] if cands else "identity"  # lowest validation error, no selection check
    chosen = best
    if sel is not None and sel_check:
        chosen = next((m for m in cands if checks[m]["ok"]), "identity")
        if chosen != best:
            info["sel_guard"] = (f"{best} fails the selection check ({', '.join(checks[best]['failed'])}): "
                                 f"{chosen}" + (" (no map passes)" if chosen == "identity" and cands else ""))
    if force:
        info["auto_choice"], chosen = chosen, force
    info.update(chosen=chosen, best_by_validation=best, candidates=cands, validation_mean_l2_by_map=err,
                selection_checks=checks, selection_check_applied=bool(sel is not None and sel_check and not force),
                affine_det=det, affine_cond=cond, affine_ok=affine_ok,
                affine={"matrix": A.tolist(), "offset": b.tolist()},
                affine_unlimited={"matrix": A_raw.tolist(), "offset": b_raw.tolist(), "singular_values": sv.tolist()},
                gain_limited={"affine": bool(not np.allclose(A, A_raw)), "per_channel": bool(np.any(a != a_raw)),
                              "moment": bool(np.any(am != mg)), "offset": False, "identity": False},
                per_channel={"gain": a.tolist(), "offset": bg.tolist()},
                per_channel_unlimited={"gain": a_raw.tolist(), "offset": bg_raw.tolist()},
                moment={"gain": am.tolist(), "gain_unlimited": mg.tolist(), "offset": bm.tolist()},
                offset_only={"offset": b0.tolist()}, n_fit=int(len(tr)), n_val=int(val.sum()))
    return maps[chosen][0], maps[chosen][1], info


# --------------------------------------------------------------------------------------------------------- palette
_RGB2XYZ = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
_WHITE = np.array([0.95047, 1.0, 1.08883])  # D65


def rgb_to_lab(rgb):
    """sRGB in [0, 1] (clipped) -> CIELAB (D65), (N, 3); the same formulas as skimage.color.rgb2lab."""
    c = np.clip(np.asarray(rgb, np.float64), 0.0, 1.0)
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = lin @ _RGB2XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[:, 1] - 16.0, 500.0 * (f[:, 0] - f[:, 1]), 200.0 * (f[:, 1] - f[:, 2])], 1)


def lab_to_rgb(lab):
    """CIELAB (D65) -> sRGB in [0, 1] (clipped), the inverse of rgb_to_lab."""
    lab = np.asarray(lab, np.float64).reshape(-1, 3)
    fy = (lab[:, 0] + 16.0) / 116.0
    f = np.stack([fy + lab[:, 1] / 500.0, fy, fy - lab[:, 2] / 200.0], 1)
    f[:, 2] = np.maximum(f[:, 2], 0.0)  # as skimage.color.lab2rgb (out of gamut: z < 0 set to 0)
    xyz = np.where(f > 0.2068966, f ** 3, (f - 16.0 / 116.0) / 7.787) * _WHITE
    lin = np.clip(xyz @ np.linalg.inv(_RGB2XYZ).T, 0.0, None)
    return np.clip(np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin), 0.0, 1.0)


def _wmean(v, w):
    return float(v.mean()) if w is None else float((v * w).sum() / max(float(w.sum()), 1e-12))


def _wquantile(v, q, w=None):
    if w is None:
        return float(np.quantile(v, q))
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][min(int(np.searchsorted(cw, q * cw[-1])), len(v) - 1)])


def hue_rotation(before, after, ours=None, weights=None, chroma_min=10.0, rot=30.0):
    """hue test of a map (module doc, step 4) on colours before / after it (rgb, N x 3): 'rotated', the share of the
    colours (of all of them, weighted) that are chromatic (C* > chroma_min) before and after and whose hue turns by
    more than `rot` degrees. With `ours` (our colours of the same points: the pairs): 'justified', the share of
    rotations that bring the hue closer to ours (ours chromatic too), and 'off_before' / 'off_after', the share whose
    hue is more than `rot` from ours (both chromatic) before / after the map."""
    Lb, La = rgb_to_lab(before), rgb_to_lab(after)
    Cb, Ca = np.hypot(Lb[:, 1], Lb[:, 2]), np.hypot(La[:, 1], La[:, 2])
    hb, ha = np.degrees(np.arctan2(Lb[:, 2], Lb[:, 1])), np.degrees(np.arctan2(La[:, 2], La[:, 1]))
    turn = lambda h1, h0: np.abs((h1 - h0 + 180.0) % 360.0 - 180.0)
    rotated = (Cb > chroma_min) & (Ca > chroma_min) & (turn(ha, hb) > rot)
    out = {"n": int(len(Lb)), "rotated": _wmean(rotated, weights)}
    if ours is not None:
        Ly = rgb_to_lab(ours)
        Cy, hy = np.hypot(Ly[:, 1], Ly[:, 2]), np.degrees(np.arctan2(Ly[:, 2], Ly[:, 1]))
        out["justified"] = _wmean(rotated & (Cy > chroma_min) & (turn(ha, hy) < turn(hb, hy)), weights)
        out["off_before"] = _wmean((Cb > chroma_min) & (Cy > chroma_min) & (turn(hb, hy) > rot), weights)
        out["off_after"] = _wmean((Ca > chroma_min) & (Cy > chroma_min) & (turn(ha, hy) > rot), weights)
    return out


def _nearest(X, c):
    return np.argmin(((X[:, None, :] - c[None]) ** 2).sum(-1), 1)


def kmeans(X, K, seed=0, restarts=4, iters=60):
    """Lloyd k-means with k-means++ seeding, best of `restarts` by inertia. Returns (centres (K, 3), labels)."""
    X = np.asarray(X, np.float64)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        c = X[[rng.integers(len(X))]]
        d2 = ((X - c[0]) ** 2).sum(1)
        for _ in range(1, K):
            tot = d2.sum()
            c = np.vstack([c, X[rng.choice(len(X), p=d2 / tot) if tot > 0 else rng.integers(len(X))]])
            d2 = np.minimum(d2, ((X - c[-1]) ** 2).sum(1))
        for _ in range(iters):
            lab = _nearest(X, c)
            c_new = np.array([X[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(K)])
            done = np.abs(c_new - c).max() < 1e-4
            c = c_new
            if done:
                break
        lab = _nearest(X, c)
        inertia = float(((X - c[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, c, lab)
    return best[1], best[2]


def merge_small(X, c, min_size):
    """drop the centre of the smallest cluster (its points go to the nearest other centre, centres recomputed) until
    every cluster has >= min_size points. Returns (centres sorted by L*, labels)."""
    c = np.asarray(c, np.float64)
    while len(c) > 1:
        n = np.bincount(_nearest(X, c), minlength=len(c))
        j = int(np.argmin(n))
        if n[j] >= min_size:
            break
        c = np.delete(c, j, 0)
        lab = _nearest(X, c)
        c = np.array([X[lab == i].mean(0) if np.any(lab == i) else c[i] for i in range(len(c))])
    c = c[np.argsort(c[:, 0], kind="stable")]
    return c, _nearest(X, c)


def palette_weights(pal, lab):
    """soft assignment of colours `lab` (N, 3) to the palette. Returns w (N, K), the weight of each cluster map: the
    softmax s_k = softmax(-d_k^2 / (2 s^2)) over the centres times each cluster's own range r_k = clip(far + 1 - m_k,
    0, 1) (m_k: Mahalanobis distance to cluster k), renormalised to sum to the cluster share c (N,) = clip(far + 1 -
    min_k m_k, 0, 1) (1 up to Mahalanobis `far` to the nearest cluster, 0 from far + 1); the global share t (N,) of
    the rest (1 at far, 0 at `ident`: the rest of the way is identity); and m (N,) = min_k m_k. A cluster's map never
    applies beyond its own far + 1, even where the Euclidean softmax prefers it (a tight cluster next to a broad
    one): the weight goes to the clusters whose range holds the colour."""
    lab = np.asarray(lab, np.float64)
    cen = np.asarray(pal["centres"], np.float64)
    diff = lab[:, None, :] - cen[None]
    logit = -(diff ** 2).sum(-1) / (2.0 * pal["s2"])
    s = np.exp(logit - logit.max(1, keepdims=True))
    s /= s.sum(1, keepdims=True)
    mk = np.sqrt(np.maximum(np.einsum("nki,kij,nkj->nk", diff, np.asarray(pal["cov_inv"]), diff), 0.0))
    m = mk.min(1)
    c = np.clip(pal["far"] + 1.0 - m, 0.0, 1.0)
    sr = s * np.clip(pal["far"] + 1.0 - mk, 0.0, 1.0)
    tot = sr.sum(1, keepdims=True)
    w = np.where(tot > 0, sr / np.maximum(tot, 1e-300), 0.0) * c[:, None]
    t = np.clip((pal["ident"] - m) / max(pal["ident"] - pal["far"], 1e-9), 0.0, 1.0)
    return w, c, t, m


def apply_palette(pal, rgb, lab, chunk=200000):
    """the palette map: sum_k w_k (A_k rgb + b_k) + (1 - c) * (t * global(rgb) + (1 - t) * rgb) (palette_weights),
    clipped to [0, 1]. rgb: raw colours (N, 3); lab: the colours the assignment uses (smoothed generated colours,
    Lab)."""
    rgb = np.asarray(rgb, np.float64)
    out = np.empty_like(rgb)
    A, b = np.asarray(pal["A"], np.float64), np.asarray(pal["b"], np.float64)
    Ag, bg = np.asarray(pal["global_A"], np.float64), np.asarray(pal["global_b"], np.float64)
    for s in range(0, len(rgb), chunk):
        x = rgb[s:s + chunk]
        w, c, t, _ = palette_weights(pal, lab[s:s + chunk])
        blend = np.einsum("nk,nkc->nc", w, np.einsum("kcd,nd->nkc", A, x) + b[None])
        rest = t[:, None] * (x @ Ag.T + bg) + (1.0 - t[:, None]) * x
        out[s:s + chunk] = np.clip(blend + (1.0 - c[:, None]) * rest, 0.0, 1.0)
    return out


def _weighted_median(r, w):
    o = np.argsort(r)
    cw = np.cumsum(w[o])
    return float(r[o][min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(r) - 1)])


def fit_cluster(r, y, t, w, kappa, huber=1.5, iters=30, floor=0.05, return_omega=False):
    """one material's per-channel map y_c ~ a_c (r_c - mu_c) + m_c on the regressor r (the cluster's generated
    colours, or the global map's colours of them), Huber IRLS on the residual norm with the soft weights w, and a
    hierarchical ridge towards the global map worth kappa pseudo-pairs: the cluster's own r labelled with t = the
    global map's colours. Closed form per step: m_c = (W ybar_c + kappa tbar_c) / (W + kappa) and
    a_c = lam_c (W g_c + kappa a_glob_c) / (W + kappa) + (1 - lam_c) a_glob_c, with W the summed weight, g / a_glob
    the within-cluster slopes of y / t on r (a_glob: the global map's gain on this material), and lam_c =
    clip(var_c(r) / floor^2, 0, 1): a channel spreading less than `floor` (rgb std) inside the material keeps the
    global gain in that proportion whatever the cluster size (a saturated channel: its slope is noise). kappa -> inf
    gives the global map's per-channel action on the cluster (exactly the global map when r = t). Returns (a (3,),
    m (3,), mu (3,): the Huber-weighted mean of r, W) [+ the final Huber weights omega, with return_omega]."""
    r, y, t = (np.asarray(v, np.float64) for v in (r, y, t))
    w = np.asarray(w, np.float64)
    omega = w.copy()
    a = m = None
    for _ in range(iters):
        W = max(float(omega.sum()), 1e-12)
        mu = (omega[:, None] * r).sum(0) / W
        ybar, tbar = (omega[:, None] * y).sum(0) / W, (omega[:, None] * t).sum(0) / W
        dr = r - mu
        var = np.maximum((omega[:, None] * dr ** 2).sum(0) / W, 1e-12)
        a_glob = (omega[:, None] * dr * (t - tbar)).sum(0) / (W * var)
        g = (omega[:, None] * dr * (y - ybar)).sum(0) / (W * var)
        lam = np.clip(var / floor ** 2, 0.0, 1.0) if floor > 0 else np.ones(3)
        a_new = lam * (W * g + kappa * a_glob) / (W + kappa) + (1.0 - lam) * a_glob
        m_new = (W * ybar + kappa * tbar) / (W + kappa)
        done = a is not None and max(np.abs(a_new - a).max(), np.abs(m_new - m).max()) < 1e-8
        a, m, om_fit = a_new, m_new, omega
        if done:
            break
        res = np.linalg.norm(a * dr + m - y, axis=1)
        delta = huber * max(_weighted_median(res, w), 1e-6)
        omega = w * np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-12))
    W = max(float(om_fit.sum()), 1e-12)
    return (a, m, mu, W, om_fit) if return_omega else (a, m, mu, W)


def block_contrast(xyz, y, x, block, min_blocks=10, min_count=5, weights=None):
    """per-channel std(y) / std(x) over the means of spatial blocks (edge `block`) holding >= min_count points, or
    None with fewer than min_blocks such blocks; and the number of blocks. weights (per point): weighted block means,
    and each block weighted by its mean point weight in the std (the pairs reweighted to a material mix)."""
    if xyz is None or block is None or len(y) == 0:
        return None, 0
    if weights is None:
        yb, xb = block_means(xyz, [np.asarray(y, np.float64), np.asarray(x, np.float64)], block, min_count)
        if len(yb) < min_blocks:
            return None, int(len(yb))
        return yb.std(0) / np.maximum(xb.std(0), 1e-9), int(len(yb))
    w = np.asarray(weights, np.float64)
    _, inv, counts = np.unique(np.floor(np.asarray(xyz, np.float64) / block).astype(np.int64), axis=0,
                               return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    sw = np.bincount(inv, weights=w, minlength=len(counts))
    keep = (counts >= min_count) & (sw > 0)
    if keep.sum() < min_blocks:
        return None, int(keep.sum())
    bw = (sw / counts)[keep]

    def wstd(v):
        m = np.stack([np.bincount(inv, weights=w * v[:, c], minlength=len(counts)) for c in range(3)], 1)[keep]
        m /= sw[keep, None]
        mu = (m * bw[:, None]).sum(0) / bw.sum()
        return np.sqrt((bw[:, None] * (m - mu) ** 2).sum(0) / bw.sum())

    return wstd(np.asarray(y, np.float64)) / np.maximum(wstd(np.asarray(x, np.float64)), 1e-9), int(keep.sum())


def fit_palette(K, x_fit, y, feat, A_g, b_g, kappa=1000.0, min_frac=0.03, min_n=2000, huber=1.5, gain_min=0.5,
                gain_max=2.0, far=3.0, ident=6.0, cov_floor=2.0, seed=0, kmeans_sample=50000, restarts=4,
                form="channel", floor=0.05):
    """palette of up to K materials on the fit pairs: k-means in Lab on `feat` (the smoothed generated colours),
    clusters below max(min_frac x pairs, min_n) merged, one fit_cluster per-channel map per cluster, shrunk towards
    the global map (A_g, b_g). Gains limited per channel to [gain_min, gain_max] (singular values of A_k), the fit's
    own Huber-weighted mean colour mapped to its fitted mean in every case. Also own_mean_b: the offset of the
    'own_mean' map (the global map's gains around the cluster's own mean; palette_selection_checks). Returns the
    palette dict (apply_palette) or None if K_eff == 1."""
    feat = np.asarray(feat, np.float64)
    n = len(feat)
    min_size = max(min_frac * n, min_n)
    if K < 2 or n < 2 * min_size:
        return None
    rng = np.random.default_rng([seed, K])
    sub = rng.choice(n, kmeans_sample, replace=False) if n > kmeans_sample else np.arange(n)
    c, _ = kmeans(feat[sub], K, seed=int(rng.integers(1 << 31)), restarts=restarts)
    c, lab = merge_small(feat, c, min_size)
    if len(c) < 2:
        return None
    Kc = len(c)
    s2 = float(((feat - c[lab]) ** 2).sum() / (3 * n))
    cov = np.stack([np.cov(feat[lab == j].T) + cov_floor ** 2 * np.eye(3) for j in range(Kc)])
    pal = {"centres": c, "s2": max(s2, 1e-6), "cov_inv": np.linalg.inv(cov), "far": far, "ident": ident,
           "global_A": np.asarray(A_g, np.float64), "global_b": np.asarray(b_g, np.float64)}
    w, _, _, _ = palette_weights(pal, feat)
    Ag, bg = pal["global_A"], pal["global_b"]
    gx = x_fit @ Ag.T + bg
    RA, Rb = (np.eye(3), np.zeros(3)) if form == "channel" else (Ag, bg)  # the regressor r = RA x + Rb
    reg = x_fit if form == "channel" else gx
    A, b, b_mean, clusters = np.zeros((Kc, 3, 3)), np.zeros((Kc, 3)), np.zeros((Kc, 3)), []
    for j in range(Kc):
        wj = w[:, j]
        keep = wj > 1e-3
        a, m, mu, W, om = fit_cluster(reg[keep], y[keep], gx[keep], wj[keep], kappa, huber, floor=floor,
                                      return_omega=True)
        a_lim = np.clip(a, gain_min, gain_max)  # per channel first: limit_gain alone keeps a negative gain's sign
        Aj_raw = np.diag(a_lim) @ RA
        Aj, sv = limit_gain(Aj_raw, gain_min, gain_max)
        # the fit's own (Huber-weighted) mean colour mu_x maps to its fitted mean m: a (r(x) - mu) + m with
        # r(mu_x) = mu, also when the gain is limited
        mu_x = (om[:, None] * x_fit[keep]).sum(0) / max(float(om.sum()), 1e-12)
        limited = bool(np.any(a_lim != a) or not np.allclose(Aj, Aj_raw))
        A[j], b[j] = Aj, m - Aj @ mu_x
        b_mean[j] = m - Ag @ mu_x
        clusters.append({"centre_lab": c[j].tolist(), "centre_rgb": lab_to_rgb(c[j])[0].tolist(),
                         "n_fit_hard": int((lab == j).sum()), "fit_weight": W, "shrink": kappa / (W + kappa),
                         "gain": a_lim.tolist(), "gain_unlimited": a.tolist(),
                         "gain_on": "generated" if form == "channel" else "global map", "singular_values": sv.tolist(),
                         "gain_limited": limited, "target_mean": m.tolist(),
                         "gen_mean": mu_x.tolist(), "cov_lab": cov[j].tolist(), "map": "own"})
    pal.update(A=A, b=b, own_A=A.copy(), own_b=b.copy(), own_mean_b=b_mean, clusters=clusters, K=Kc,
               min_size=float(min_size))
    return pal


def _hard(pal, feat):
    """hard cluster of each colour (argmax of the map weights w), whether that cluster's map really applies there
    (w >= 0.5), and w (palette_weights)."""
    w, _, _, _ = palette_weights(pal, feat)
    j = np.argmax(w, 1)
    return j, w[np.arange(len(j)), j] >= 0.5, w


def _is_identity(A, b):
    return bool(np.allclose(A, np.eye(3), atol=1e-12) and np.allclose(b, 0.0, atol=1e-12))


def palette_selection_checks(pal, pairs_x, pairs_y, pairs_feat, sel, sel_feat, contrast_ref, sel_min=50, gap_abs=0.05,
                             gap_rel=0.35, keep=0.8, away=0.03, pairs_xyz=None, block=None, hue=None):
    """per cluster (hard assignment, map weight >= 0.5) with >= sel_min selected Gaussians and >= 10 pairs: the
    selection check (with its hue tests) of its maps on its selected Gaussians against its own pairs, in the order
    'own' (fit_palette), 'own_mean' (the global map's gains around the cluster's own mean), 'global' (skipped when the
    global map is identity), else 'identity'. References of the cluster: our mean colour of its pairs and its own
    contrast ratio r_c (std(ours) / std(generated) over 2-voxel block means of its pairs; the global contrast_ref with
    fewer than 10 blocks; biased high where k-means slices one material's colour range, which only makes the test
    stricter, as the contrast needed is capped at keep). Pass only the fit + validation pairs (never the test ones). A
    cluster too small to check keeps its own map unless a gain hit the limit, then takes 'own_mean'. Updates pal (A, b,
    clusters[j]["map"]) in place and returns the records."""
    jp, okp, _ = _hard(pal, pairs_feat)
    js, oks, _ = _hard(pal, sel_feat)
    g_ident = _is_identity(pal["global_A"], pal["global_b"])
    recs = []
    for j, cl in enumerate(pal["clusters"]):
        mp, ms = (jp == j) & okp, (js == j) & oks
        cl["n_pairs_hard"], cl["n_sel_hard"] = int(mp.sum()), int(ms.sum())
        cl["ours_mean"] = pairs_y[mp].mean(0).tolist() if mp.any() else None
        rec = {"cluster": j, "n_sel": int(ms.sum()), "n_pairs": int(mp.sum()), "checked": False}
        trials = [("own", pal["own_A"][j], pal["own_b"][j]), ("own_mean", pal["global_A"], pal["own_mean_b"][j])]
        if not g_ident:
            trials.append(("global", pal["global_A"], pal["global_b"]))
        if ms.sum() >= sel_min and mp.sum() >= 10:
            rec["checked"] = True
            om = pairs_y[mp].mean(0)
            rc, nblk = block_contrast(None if pairs_xyz is None else pairs_xyz[mp], pairs_y[mp], pairs_x[mp], block)
            rec["contrast_ref"] = (rc if rc is not None else np.asarray(contrast_ref, np.float64)).tolist()
            rec["contrast_ref_from"] = f"the cluster's {nblk} block means" if rc is not None else "global"
            for name, Aj, bj in trials:
                ck = selection_check(Aj, bj, pairs_x[mp], sel[ms], om, rec["contrast_ref"], gap_abs, gap_rel, keep,
                                     away, y_pairs=pairs_y[mp], hue=hue)
                rec[name] = ck
                if ck["ok"]:
                    break
            else:
                name, Aj, bj = "identity", np.eye(3), np.zeros(3)
        else:
            name, Aj, bj = trials[0] if not cl["gain_limited"] else trials[1]
            rec["why"] = (f"{int(ms.sum())} selected < {sel_min} or {int(mp.sum())} pairs < 10: not checked, "
                          + ("own map" if name == "own" else "own_mean (its own gains hit the limit)"))
        pal["A"][j], pal["b"][j] = Aj, bj
        cl["map"] = name
        recs.append(rec)
    return recs


def choose_palette(pairs, feat, split, A_g, b_g, global_name, sel=None, sel_feat=None, contrast_ref=None, kmax=6,
                   kappa=1000.0, min_frac=0.03, min_n=2000, tol=0.01, huber=1.5, gain_min=0.5, gain_max=2.0, far=3.0,
                   ident=6.0, cov_floor=2.0, sel_min=50, sel_check=True, gap_abs=0.05, gap_rel=0.35, keep_contrast=0.8,
                   max_away=0.03, max_fit_pairs=200000, seed=0, force=False, form="channel", floor=0.05, xyz=None,
                   block=None, hue=None):
    """the palette map (module doc, step 4b): for K = 1..kmax, fit_palette on the fit pairs, the per-cluster selection
    checks (sel_check), the selection check of the whole map (pairs reweighted to the selection's material mix), the
    validation error. The checks use the fit + validation pairs only. K = 1 is the global map (A_g, b_g) itself.
    xyz / block: the pairs' positions and the block edge of the clusters' contrast references (2 voxels). Chosen K: the
    smallest whose validation error is within tol (relative) of the lowest among the K that pass (all K if force).
    Returns (pal or None if K = 1, info, the fitted palettes by K)."""
    n = len(pairs["y"])
    split = np.asarray(split)
    tr = np.flatnonzero(split == 0)
    if len(tr) > max_fit_pairs:
        tr = np.random.default_rng(seed).choice(tr, max_fit_pairs, replace=False)
    val = split == 1
    if not val.any():
        val = split != 0 if (split != 0).any() else np.ones(n, bool)
    ck = split != 2  # the checks never see the test pairs
    feat = np.asarray(feat, np.float64)
    xyz = None if xyz is None else np.asarray(xyz, np.float64)
    err1 = pair_errors(apply_map(pairs["x"][val], A_g, b_g), pairs["y"][val])["mean_l2"]
    tried = {1: {"K": 1, "val_mean_l2": err1, "ok": True, "note": f"the global map ({global_name})"}}
    pals = {1: None}
    cr = np.asarray(contrast_ref if contrast_ref is not None else np.ones(3), np.float64)
    xk, yk, fk = pairs["x"][ck], pairs["y"][ck], feat[ck]
    for K in range(2, kmax + 1):
        pal = fit_palette(K, pairs["x_fit"][tr], pairs["y"][tr], feat[tr], A_g, b_g, kappa, min_frac, min_n, huber,
                          gain_min, gain_max, far, ident, cov_floor, seed, form=form, floor=floor)
        if pal is None or pal["K"] in pals:
            tried[K] = {"K_requested": K, "K": pal["K"] if pal else 1,
                        "note": "same K after merging small clusters" if pal else
                        f"fewer than 2 x {max(min_frac * len(tr), min_n):.0f} fit pairs (smallest cluster)"}
            continue
        rec = {"K_requested": K, "K": pal["K"]}
        if sel is not None and sel_check:
            rec["cluster_checks"] = palette_selection_checks(
                pal, xk, yk, fk, sel, sel_feat, cr, sel_min, gap_abs, gap_rel, keep_contrast, max_away,
                None if xyz is None else xyz[ck], block, hue)
        rec["val_mean_l2"] = pair_errors(apply_palette(pal, pairs["x"][val], feat[val]), pairs["y"][val])["mean_l2"]
        rec["ok"] = True
        if sel is not None and len(sel):
            # the whole map on the selection, the pairs reweighted to the selection's cluster mix
            _, _, wp = _hard(pal, fk)
            _, _, ws = _hard(pal, sel_feat)
            share_sel, share_pairs = ws.mean(0), np.maximum(wp.mean(0), 1e-9)
            pw = wp @ (share_sel / share_pairs)
            om = (yk * pw[:, None]).sum(0) / max(float(pw.sum()), 1e-12)
            # contrast reference: the smaller of the global r_c (the materials weighed as the pairs have them) and r_c
            # of the pairs reweighted to the selection's mix (biased high where the dominant material is flat or
            # saturated in the generator: range restriction, as inside a cluster); each material's own contrast is
            # tested by palette_selection_checks
            cr_mix, _ = block_contrast(None if xyz is None else xyz[ck], yk, xk, block, weights=pw)
            cr_w = cr if cr_mix is None else np.minimum(cr, cr_mix)
            chk = selection_check_mapped(xk, apply_palette(pal, xk, fk), sel, apply_palette(pal, sel, sel_feat), om,
                                         cr_w, gap_abs, gap_rel, keep_contrast, max_away, pair_weights=pw, y_pairs=yk,
                                         hue=hue)
            chk.update(selection_share=share_sel.tolist(), pairs_share=wp.mean(0).tolist(), ours_mix=om.tolist(),
                       contrast_ref_mix=None if cr_mix is None else cr_mix.tolist())
            rec["whole_check"] = chk
            rec["ok"] = bool(chk["ok"] or not sel_check)
        tried[pal["K"]] = rec
        pals[pal["K"]] = pal
    passing = [K for K in pals if tried[K]["ok"] or force]
    if force and len(pals) > 1:
        passing = [K for K in passing if K > 1]
    best = min(tried[K]["val_mean_l2"] for K in passing)
    K = min(K for K in passing if tried[K]["val_mean_l2"] <= best * (1.0 + tol))
    info = {"K": K, "global_map": global_name, "global_is_identity": _is_identity(A_g, b_g),
            "val_mean_l2_by_K": {str(k): v.get("val_mean_l2") for k, v in sorted(tried.items())},
            "tried": {str(k): v for k, v in sorted(tried.items())}, "kappa": kappa, "tol": tol,
            "min_cluster": max(min_frac * len(tr), min_n), "far": far, "ident": ident, "n_fit": int(len(tr)),
            "form": form, "floor": floor, "sel_min": sel_min, "forced": bool(force)}
    return pals[K], info, {k: p for k, p in pals.items() if p is not None}


def palette_features(gen_xyz, gen_rgb, gen_opacity, sel_xyz, sel_rgb, radius, min_opacity=0.3, knn=16):
    """the colours the palette assigns on (Lab): each Gaussian's colour averaged (kernel_mean) over the generator's
    Gaussians with opacity > min_opacity within `radius` (its raw colour if none or radius == 0), for the full output
    ('full') and the selection ('sel', the same rows of the full output, queried by position)."""
    out = {}
    opq = np.asarray(gen_opacity) > min_opacity
    if radius > 0 and opq.any():
        tree = cKDTree(np.asarray(gen_xyz, np.float64)[opq])
        for key, xyz, rgb in (("full", gen_xyz, gen_rgb), ("sel", sel_xyz, sel_rgb)):
            sm, _, ok = kernel_mean(tree, np.asarray(gen_rgb, np.float64)[opq], xyz, radius, knn)
            out[key] = rgb_to_lab(np.where(ok[:, None], sm, rgb))
    else:
        out = {"full": rgb_to_lab(gen_rgb), "sel": rgb_to_lab(sel_rgb)}
    return out


def palette_record(pal, pal_info, pals, pair_feat, feat, pairs, split):
    """colour_fit.json 'palette': the choice of K, and the clusters (centres, sizes, maps, checks) of the applied
    palette, or of the K >= 2 palette with the lowest validation error when K = 1 won (not applied)."""
    if pal_info is None:
        return {"applied": False, "why": "not fitted (min-pairs guard or a forced global map)"}
    rec = {"applied": pal is not None, **pal_info}
    ref = pal
    if ref is None and pals:
        ref = pals[min(pals, key=lambda kk: pal_info["tried"][str(kk)]["val_mean_l2"])]
    if ref is None:
        return rec
    rec["clusters_of_K"] = int(ref["K"])
    rec["s_lab"] = float(np.sqrt(ref["s2"]))
    test = np.asarray(split) == 2
    jp, okp, _ = _hard(ref, pair_feat)
    js, oks, _ = _hard(ref, feat["sel"])
    after = apply_palette(ref, pairs["x"], pair_feat)
    clusters = []
    for j, cl in enumerate(ref["clusters"]):
        mp = (jp == j) & okp
        # n_pairs_hard / ours_mean (if present): the fit + validation pairs the checks used; *_all: every pair
        c = dict(cl, A=ref["A"][j].tolist(), b=ref["b"][j].tolist(), own_A=ref["own_A"][j].tolist(),
                 own_b=ref["own_b"][j].tolist(), own_mean_b=ref["own_mean_b"][j].tolist(),
                 n_pairs_hard_all=int(mp.sum()), n_sel_hard=int(((js == j) & oks).sum()),
                 ours_mean_all_pairs=pairs["y"][mp].mean(0).tolist() if mp.any() else None)
        m = mp & test
        if m.any():
            c["test_pairs"] = {"n": int(m.sum()), "before": pair_errors(pairs["x"][m], pairs["y"][m]),
                               "after": pair_errors(after[m], pairs["y"][m]),
                               "ours_lab": rgb_to_lab(pairs["y"][m]).mean(0).tolist(),
                               "gen_lab_before": rgb_to_lab(pairs["x"][m]).mean(0).tolist(),
                               "gen_lab_after": rgb_to_lab(after[m]).mean(0).tolist()}
        if c.get("ours_mean_all_pairs") is not None:
            c["ours_mean_lab"] = rgb_to_lab(np.asarray([c["ours_mean_all_pairs"]]))[0].tolist()
        clusters.append(c)
    rec["clusters"] = clusters
    for key in ("sel", "full"):
        _, cc, tt, mm = palette_weights(ref, feat[key])
        rec[f"assignment_{key}"] = {"n": int(len(cc)), "cluster_share_lt_1": float((cc < 1).mean()),
                                    "cluster_share_0": float((cc == 0).mean()),
                                    "identity_reached": float((tt == 0).mean()),
                                    "mahalanobis_median": float(np.median(mm)) if len(mm) else None}
    return rec


def cluster_strips(pal, pals, pal_info, pairs, pair_feat, held, pairs_after, sel_before, sel_after, sel_feat,
                   n_swatch=200, seed=0):
    """save_figure strips, one per cluster of the applied palette (or of the K >= 2 palette with the lowest validation
    error, not applied, when K = 1 won): its paired swatches (held-out test pairs if >= 50, sorted by our luminance)
    ours / before / after, and its selected Gaussians before / after (sorted by luminance before)."""
    ref = pal
    if ref is None and pals:
        ref = pals[min(pals, key=lambda kk: pal_info["tried"][str(kk)]["val_mean_l2"])]
    if ref is None:
        return []
    rng = np.random.default_rng(seed + 1)
    jp, okp, _ = _hard(ref, pair_feat)
    js, oks, _ = _hard(ref, sel_feat)
    out = []
    for j, cl in enumerate(ref["clusters"]):
        mp, ms = (jp == j) & okp, (js == j) & oks
        pool = np.flatnonzero(mp & held) if (mp & held).sum() >= 50 else np.flatnonzero(mp)
        pk = rng.choice(pool, min(n_swatch, len(pool)), replace=False) if len(pool) else pool
        pk = pk[np.argsort(pairs["y"][pk] @ LUMA)]
        sp = np.flatnonzero(ms)
        sk = rng.choice(sp, min(n_swatch, len(sp)), replace=False) if len(sp) else sp
        sk = sk[np.argsort(sel_before[sk] @ LUMA)]
        ours_lab = rgb_to_lab(pairs["y"][mp]).mean(0) if mp.any() else np.full(3, np.nan)
        after_lab = rgb_to_lab(pairs_after[mp]).mean(0) if mp.any() else np.full(3, np.nan)
        e0 = np.linalg.norm(pairs["x"][pk] - pairs["y"][pk], axis=1).mean() if len(pk) else np.nan
        e1 = np.linalg.norm(pairs_after[pk] - pairs["y"][pk], axis=1).mean() if len(pk) else np.nan
        g_name = pal_info.get("global_map", "global")
        g_id = bool(pal_info.get("global_is_identity"))
        status = {"own": "its own map",
                  "own_mean": ("its own mean shift, gains 1 (the global map is identity" if g_id else
                               f"the global {g_name} map's gains around its own mean (") + "; own map failed the "
                                                                                          "selection check)",
                  "global": f"the global {g_name} map (its own maps failed the selection check)",
                  "identity": "identity (its own maps" + ("" if g_id else " and the global map") +
                              " failed the selection check)"
                  }[cl["map"]]
        if cl["map"] in ("own", "own_mean") and cl.get("n_sel_hard", 0) < pal_info.get("sel_min", 0):
            status += " (not checked: too few selected)"
        L0 = cl["centre_lab"]
        title = (f"material {j + 1}/{ref['K']}{'' if ref is pal else ' (NOT applied: K = 1 won)'}: generator colour "
                 f"L*a*b* ({L0[0]:.0f}, {L0[1]:+.0f}, {L0[2]:+.0f}), {int(mp.sum())} pairs, {int(ms.sum())} selected; "
                 f"{status}; own gain on the {cl['gain_on']} colours "
                 f"[{', '.join(f'{v:.2f}' for v in cl['gain'])}]{'' if cl['map'] == 'own' else ' (not applied)'}, "
                 f"shrink {cl['shrink']:.2f}\nours L*a*b* ({ours_lab[0]:.0f}, {ours_lab[1]:+.0f}, {ours_lab[2]:+.0f}), "
                 f"generated after ({after_lab[0]:.0f}, {after_lab[1]:+.0f}, {after_lab[2]:+.0f}); swatch L2 "
                 f"{e0:.3f} -> {e1:.3f}; rows: {len(pk)} paired swatches, {len(sk)} selected Gaussians")
        out.append({"title": title, "ours": pairs["y"][pk], "before": pairs["x"][pk], "after": pairs_after[pk],
                    "sel_before": sel_before[sk], "sel_after": sel_after[sk]})
    return out


def selection_tone(sel_before, sel_after, sel_opacity, obs_rgb, obs_opacity, pairs, pair_feat, feat, pal, pals,
                   pal_info):
    """tone of the selection (opacity-weighted mean Lab, L* std) before / after, against our well-observed colours
    (opacity-weighted) and, per material, our colour of the clusters the selection belongs to (each selected
    Gaussian: its cluster weights x our mean colour of each cluster's pairs, the far share x our mean on all pairs),
    with the applied palette, else the K >= 2 palette with the lowest validation error (not applied)."""
    w = np.asarray(sel_opacity, np.float64)
    if len(sel_before) == 0:
        return None

    def wl(rgb, ww):
        L = rgb_to_lab(rgb)
        mu = (L * ww[:, None]).sum(0) / ww.sum()
        return {"lab": mu.tolist(), "L_std": float(np.sqrt((ww * (L[:, 0] - mu[0]) ** 2).sum() / ww.sum()))}

    rec = {"weighting": "opacity", "selected_before": wl(sel_before, w), "selected_after": wl(sel_after, w),
           "ours_well_observed": wl(obs_rgb, np.asarray(obs_opacity, np.float64)),
           "ours_pairs": wl(pairs["y"], np.ones(len(pairs["y"]))) if len(pairs["y"]) else None}
    ref = pal
    if ref is None and pals:
        ref = pals[min(pals, key=lambda kk: pal_info["tried"][str(kk)]["val_mean_l2"])]
    if ref is not None:
        _, _, wp = _hard(ref, pair_feat)
        ours_k = (wp.T @ pairs["y"]) / np.maximum(wp.sum(0), 1e-12)[:, None]
        _, _, ws = _hard(ref, feat["sel"])
        mix = ws @ ours_k + (1.0 - ws.sum(1, keepdims=True)) * pairs["y"].mean(0)
        rec["ours_matched"] = wl(mix, w)
        rec["matched_with"] = {"K": int(ref["K"]), "applied": ref is pal,
                               "selection_share": ((ws * w[:, None]).sum(0) / w.sum()).tolist(),
                               "far_share": float(((1.0 - ws.sum(1)) * w).sum() / w.sum()),
                               "ours_lab_by_cluster": rgb_to_lab(ours_k).tolist()}
    return rec


# ---------------------------------------------------------------------------------------------------------- figure
def block_means(xyz, values, block, min_count=5):
    """mean of each (N, C) value array per spatial block (edge `block`) holding >= min_count points."""
    if len(xyz) == 0:
        return [np.zeros((0, v.shape[1])) for v in values]
    keys = np.floor(np.asarray(xyz, np.float64) / block).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    keep = counts >= min_count
    out = []
    for v in values:
        s = np.stack([np.bincount(inv, weights=v[:, c], minlength=len(counts)) for c in range(v.shape[1])], 1)
        out.append((s / counts[:, None])[keep])
    return out


def _strip(ax, rows, labels, title):
    ax.imshow(np.clip(np.stack(rows, 0), 0, 1), aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks([])
    ax.set_title(title, fontsize=11)


def save_figure(path, title, pairs, held, A, b, sel_before, sel_after, ours_rgb, pair_xyz=None, block=None,
                n_swatch=200, seed=0, ours_label="ours, well observed", pairs_after=None, clusters=()):
    """paired swatches, block-mean swatches, selection histograms; pairs_after: the mapped pair colours (any map;
    default apply_map(A, b)); clusters: one extra strip each, dicts with title, ours, before, after (paired swatches),
    sel_before, sel_after (selected Gaussians of the cluster)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nc = len(clusters)
    fig = plt.figure(figsize=(15, 11 + 2.7 * nc))
    gs = fig.add_gridspec(3 + nc, 3, height_ratios=[1.0, 1.0, 1.3] + [1.25] * nc, hspace=0.5, wspace=0.25)
    ax, ax_b = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    n = len(pairs["y"])
    rng = np.random.default_rng(seed)
    labels = ["ours (kNN mean)", "generated, before", "generated, after"]
    if n:
        pool = np.flatnonzero(held) if held.sum() >= n_swatch else np.arange(n)
        src = "held-out test" if held.sum() >= n_swatch else "all"
        pick = rng.choice(pool, min(n_swatch, len(pool)), replace=False)
        pick = pick[np.argsort(pairs["y"][pick] @ LUMA)]
        _strip(ax, [pairs["y"][pick], pairs["x"][pick],
                    apply_map(pairs["x"][pick], A, b) if pairs_after is None else pairs_after[pick]], labels,
               f"{len(pick)} paired swatches ({src} pairs, sorted by our luminance): ours / generated before / after")
    else:
        ax.axis("off")
        ax.set_title("no pairs: nothing to show", fontsize=11)
    y = np.zeros((0, 3))
    if n and pair_xyz is not None and block:
        m = held if held.sum() >= n_swatch else np.ones(n, bool)
        y, x, xa = block_means(pair_xyz[m], [pairs["y"][m], pairs["x"][m], apply_map(pairs["x"][m], A, b)
                                             if pairs_after is None else pairs_after[m]], block)
    if len(y):
        pick = rng.choice(len(y), min(n_swatch, len(y)), replace=False)
        pick = pick[np.argsort(y[pick] @ LUMA)]
        _strip(ax_b, [y[pick], x[pick], xa[pick]], labels,
               f"{len(pick)} block means (blocks of {block:.3g} world units, >= 5 pairs, texture misalignment averaged "
               f"out), sorted by our luminance")
    else:
        ax_b.axis("off")
        ax_b.set_title("no block with >= 5 pairs: no block means", fontsize=11)
    bins = np.linspace(0, 1, 65)
    for c, name in enumerate("RGB"):
        h = fig.add_subplot(gs[2, c])
        h.hist(sel_before[:, c], bins=bins, density=True, histtype="stepfilled", alpha=0.35, color="0.4",
               label="selected, before")
        h.hist(sel_after[:, c], bins=bins, density=True, histtype="step", lw=1.8, color="C3", label="selected, after")
        h.hist(ours_rgb[:, c], bins=bins, density=True, histtype="step", lw=1.2, ls="--", color="k",
               label=ours_label)
        h.set_title(f"{name} channel: the {len(sel_before)} selected Gaussians", fontsize=11)
        h.set_xlim(0, 1)
        h.set_yticks([])
        if c == 0:
            h.legend(fontsize=8, loc="upper left")
    for j, cl in enumerate(clusters):
        a = fig.add_subplot(gs[3 + j, :])
        L = max(len(cl["ours"]), len(cl["sel_before"]), 1)
        pad = lambda v: np.vstack([v, np.ones((L - len(v), 3))]) if len(v) < L else v  # white
        _strip(a, [pad(cl[key]) for key in ("ours", "before", "after", "sel_before", "sel_after")],
               ["ours (paired)", "generated, before", "generated, after", "selected, before", "selected, after"],
               cl["title"])
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=90, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------ main
def parse(argv=None):
    p = argparse.ArgumentParser(description="Colour transfer fitted on corresponding surfaces")
    p.add_argument("--prep", required=True, help="completion prep dir (object.json, seen.pt)")
    p.add_argument("--model", required=True, help="our GW model dir (<model>/point_cloud/iteration_<N>, cfg_args)")
    p.add_argument("--run", required=True, help="generator run dir (gen_gs.npz, select/gen_gs.npz)")
    p.add_argument("--out", default=None, help="output dir (default <run><suffix>)")
    p.add_argument("--suffix", default="pm", help="output dir = <run><suffix> when --out is not given (pm: the gen7d "
                                                    "default maps; gen7c: --maps affine per_channel moment offset "
                                                    "--suffix cm)")
    p.add_argument("--maps", nargs="+", choices=GLOBAL_MAPS + ("palette",), default=list(DEFAULT_MAPS),
                   help="candidate maps (identity is always one)")
    p.add_argument("--label", type=int, default=None, help="default: object.json stats.label")
    p.add_argument("--iteration", type=int, default=None, help="default: object.json stats.iteration")
    p.add_argument("--target", choices=("view", "f_dc"), default="view",
                   help="our colour: view = SH averaged over the train views that see the Gaussian; f_dc = clip(SH0)")
    p.add_argument("--source_path", default=None, help="COLMAP scene of the train cameras (default: cfg_args)")
    p.add_argument("--vis_pix_vox", type=float, default=1.0, help="z-buffer pixel, in prep voxels at object depth")
    p.add_argument("--vis_tol_vox", type=float, default=6.0,
                   help="z-buffer depth tolerance in prep voxels (3: a GW surface is several Gaussians thick, the "
                        "pig keeps a median 9 of its 26 frontal views; 6: 24)")
    p.add_argument("--radius_vox", type=float, default=1.0, help="pair radius in prep voxels")
    p.add_argument("--knn", type=int, default=16)
    p.add_argument("--min_opacity", type=float, default=0.3, help="our Gaussians")
    p.add_argument("--gen_min_opacity", type=float, default=0.3, help="generated Gaussians used as pairs")
    p.add_argument("--seen_quantile", type=float, default=0.25,
                   help="drop the least-seen fraction of the observed label-k Gaussians (seen.pt pixel weight)")
    p.add_argument("--gen_smooth_vox", type=float, default=1.0,
                   help="average the generated colours over this x the pair radius before the fit (0: raw)")
    p.add_argument("--ridge", type=float, default=5e-3,
                   help="pull of A towards identity, x the summed pair weight (typical colour variance: 0.01-0.05)")
    p.add_argument("--huber", type=float, default=1.5, help="Huber delta = this x the median residual norm")
    p.add_argument("--gain_min", type=float, default=0.5,
                   help="smallest singular value of A (per-channel gain) allowed: limits how much the map flattens")
    p.add_argument("--gain_max", type=float, default=2.0)
    p.add_argument("--map", choices=("auto",) + MAP_NAMES, default="auto",
                   help="auto: module doc step 4; else this map (the min-pairs guard still wins)")
    p.add_argument("--no_sel_check", action="store_true", help="pick by validation error only")
    p.add_argument("--sel_gap", type=float, default=0.05, help="selection check: shift gap allowed (rgb L2)")
    p.add_argument("--sel_gap_rel", type=float, default=0.35, help="... or this x the shift on the pairs")
    p.add_argument("--sel_contrast", type=float, default=0.8, help="selection check: contrast kept x min(1, r_c)")
    p.add_argument("--sel_away", type=float, default=0.03, help="selection check: move away from our mean allowed")
    p.add_argument("--hue_share", type=float, default=HUE["share"],
                   help="hue tests of the selection check (module doc, step 4): share of the selection (and of its "
                        "darkest --hue_dark_q) whose hue may turn by > --hue_rot degrees beyond what the pairs "
                        "justify, "
                        "and growth allowed in the share of the pairs off our hue; < 0: no hue tests")
    p.add_argument("--hue_dark_share", type=float, default=HUE["dark_share"],
                   help="... the same on the dark tails (a share of the darkest --hue_dark_q only)")
    p.add_argument("--hue_rot", type=float, default=HUE["rot"], help="hue turn counted (degrees)")
    p.add_argument("--hue_chroma", type=float, default=HUE["chroma"], help="C* above which a hue is counted")
    p.add_argument("--hue_dark_q", type=float, default=HUE["dark_q"], help="the dark tail of the hue test (quantile)")
    p.add_argument("--max_cond", type=float, default=20.0)
    p.add_argument("--heldout", type=float, default=0.2, help="validation + test fraction (half each)")
    p.add_argument("--block_vox", type=float, default=4.0, help="held-out block edge in prep voxels")
    p.add_argument("--min_pairs", type=int, default=500)
    p.add_argument("--max_fit_pairs", type=int, default=200000)
    p.add_argument("--seed", type=int, default=0)
    g = p.add_argument_group("palette map (module doc step 4b)")
    g.add_argument("--palette_kmax", type=int, default=6, help="K tried: 1 (= the global map) .. this")
    g.add_argument("--palette_min_frac", type=float, default=0.03, help="smallest cluster: this x the fit pairs ...")
    g.add_argument("--palette_min_n", type=int, default=2000, help="... and at least this many fit pairs")
    g.add_argument("--palette_kappa", type=float, default=1000.0,
                   help="shrinkage of a cluster's map towards the global map, in pseudo-pairs (share kappa / (n + "
                        "kappa))")
    g.add_argument("--palette_tol", type=float, default=0.01,
                   help="the smallest K within this relative validation error of the best is chosen")
    g.add_argument("--palette_far", type=float, default=3.0,
                   help="Mahalanobis distance to the nearest cluster from which the cluster maps hand over (over one "
                        "unit) to the global map")
    g.add_argument("--palette_ident", type=float, default=6.0,
                   help="... and the global map is blended linearly to identity, reached at this distance")
    g.add_argument("--palette_cov_floor", type=float, default=2.0, help="Lab std added to each cluster's covariance")
    g.add_argument("--palette_floor", type=float, default=0.05,
                   help="rgb std: a channel spreading less than this inside a material keeps (in proportion) the "
                        "global map's gain there")
    g.add_argument("--palette_form", choices=("channel", "on_global"), default="channel",
                   help="a cluster's map: channel = per-channel gain + offset on the generated colours, shrunk towards "
                        "the global map's per-channel action on the cluster; on_global = per-channel gain + offset on "
                        "the global map's colours (keeps its cross-channel terms)")
    g.add_argument("--palette_sel_min", type=int, default=50,
                   help="per-cluster selection check where the cluster holds >= this many selected Gaussians (fewer: "
                        "its own map unless a gain hit the limit, then own_mean)")
    args = p.parse_args(argv)
    if args.out is None:
        args.out = os.path.normpath(args.run) + args.suffix
    return args


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    import torch
    args = parse(argv)
    with open(os.path.join(args.prep, "object.json")) as f:
        obj = json.load(f)
    stats = obj.get("stats", {})
    k = args.label if args.label is not None else int(stats["label"])
    it = args.iteration if args.iteration is not None else int(stats["iteration"])
    vox = float(stats["voxel_edge"]) if "voxel_edge" in stats else float(obj["scale"]) / int(obj["grid"])
    if stats.get("model") and os.path.realpath(stats["model"]) != os.path.realpath(args.model):
        print(f"[WARN] --model {args.model} is not the prep's model {stats['model']}", flush=True)
    gen_path = os.path.join(args.run, "gen_gs.npz")
    sel_path = os.path.join(args.run, "select", "gen_gs.npz")
    if os.path.realpath(args.out) == os.path.realpath(args.run):
        raise ValueError("--out must differ from --run")
    if os.path.islink(gen_path) or os.path.isfile(os.path.join(args.run, "colour_fit.json")):
        raise ValueError(f"{args.run} is a recoloured copy (colour_fit.json / symlinked gen_gs.npz): --run must be "
                         f"the generator run itself")

    # 1. our well-observed Gaussians and their colour
    ours = load_ours(args.model, it)
    seen = torch.load(os.path.join(args.prep, "seen.pt"), map_location="cpu")
    assert np.array_equal(seen["labels"].int().numpy(), ours["labels"]), "prep was made on another model / iteration"
    seen_w = seen["seen"].float().numpy() if "seen" in seen else None
    good, seen_thr = well_observed(ours["labels"], k, seen["observed"].numpy().astype(bool),
                                   seen["closure"].numpy().astype(bool), ours["opacity"], seen_w,
                                   args.min_opacity, args.seen_quantile)
    good_idx = np.flatnonzero(good)
    obs_xyz, obs_rgb_fdc = ours["xyz"][good], ours["rgb"][good]
    target = {"kind": args.target}
    if args.target == "view" and len(good_idx):
        cfg = read_cfg_args(args.model)
        src = args.source_path or cfg["source_path"]
        cams = train_cameras(src, cfg.get("eval", True), cfg.get("llff", 8), stats.get("heldout", []))
        if stats.get("train_views") is not None and len(cams) != int(stats["train_views"]):
            print(f"[WARN] {len(cams)} train cameras, the prep used {stats['train_views']}", flush=True)
        sh, deg = load_sh(ours["ply"], good_idx)
        occ = (ours["labels"] == k) & (ours["opacity"] > args.min_opacity)
        obs_rgb, vis = view_averaged_rgb(sh, deg, obs_xyz, ours["xyz"][occ], cams, vox, args.vis_pix_vox,
                                         args.vis_tol_vox, centre=obj.get("centre"))
        target.update(source_path=src, sh_degree=deg, occluders=int(occ.sum()), **vis,
                      mean_minus_f_dc=(obs_rgb - obs_rgb_fdc).mean(0).tolist(),
                      mean_l2_to_f_dc=float(np.linalg.norm(obs_rgb - obs_rgb_fdc, axis=1).mean()))
    else:
        obs_rgb = obs_rgb_fdc
    print(f"[INFO] label {k}: {len(good_idx)} well-observed Gaussians (seen >= {seen_thr}), voxel {vox:.4g}, "
          f"target {args.target}" + (f" ({target['cameras']} cameras, median {target['views_median']:g} views, "
                                     f"view - f_dc {np.round(target['mean_minus_f_dc'], 3)})"
                                     if "cameras" in target else ""), flush=True)
    ours_mean = obs_rgb.mean(0) if len(obs_rgb) else np.full(3, 0.5)
    hue = {"share": None if args.hue_share < 0 else args.hue_share, "dark_share": args.hue_dark_share,
           "rot": args.hue_rot, "chroma": args.hue_chroma, "dark_q": args.hue_dark_q}

    # 2. pairs, 3. split, 4. map
    with np.load(gen_path) as g:
        gen = {key: g[key] for key in g.files}
    gen_xyz, gen_rgb, gen_opa = gen["xyz"], np.clip(fdc_to_rgb(gen["f_dc"]), 0, 1), gen["opacity"]
    radius = args.radius_vox * vox
    pairs = build_pairs(gen_xyz, gen_rgb, gen_opa, obs_xyz, obs_rgb, radius, args.knn, args.gen_min_opacity,
                        args.gen_smooth_vox)
    n = len(pairs["y"])
    pair_xyz = gen_xyz[pairs["idx"]]
    split = block_assign(pair_xyz, args.block_vox * vox, (args.heldout / 2, args.heldout / 2), args.seed)
    def block_std_ratio(m):  # std(ours) / std(generated) on 2-voxel block means of the pairs m
        yb, xb = block_means(pair_xyz[m], [pairs["y"][m], pairs["x"][m]], 2 * vox)
        if len(yb) >= 10:
            return yb.std(0) / np.maximum(xb.std(0), 1e-9)
        return pairs["y"][m].std(0) / np.maximum(pairs["x"][m].std(0), 1e-9) if m.any() else np.ones(3)

    contrast_ref = block_std_ratio(split != 2)  # selection check reference (never the test pairs)
    # our mean colour for the selection check: our well-observed Gaussians outside the test blocks (whose colours
    # are the test pairs' targets)
    bkey = lambda p: np.floor(np.asarray(p, np.float64) / (args.block_vox * vox)).astype(np.int64)
    test_keys = {tuple(r) for r in bkey(pair_xyz[split == 2])}
    obs_out = np.array([tuple(r) not in test_keys for r in bkey(obs_xyz)], bool) if test_keys else \
        np.ones(len(obs_rgb), bool)
    ours_ref = obs_rgb[obs_out].mean(0) if obs_out.any() else ours_mean
    moment_gain = block_std_ratio(split == 0) if n else None  # the moment map's gains: fit pairs only
    with np.load(sel_path) as s:
        sel = {key: s[key] for key in s.files}
    sel_before = np.clip(fdc_to_rgb(sel["f_dc"]), 0, 1)
    use_pal = "palette" in args.maps or args.map == "palette"
    force = None if args.map in ("auto", "palette") else args.map
    A, b, info = choose_map(pairs, split, sel_before, ours_ref, contrast_ref, args.ridge, args.huber, args.max_cond,
                            args.min_pairs, args.max_fit_pairs, args.seed, args.gain_min, args.gain_max,
                            force, not args.no_sel_check, args.sel_gap, args.sel_gap_rel, args.sel_contrast,
                            args.sel_away, moment_gain, tuple(m for m in args.maps if m != "palette"), hue)
    for key in ("guard", "sel_guard"):
        if info.get(key):
            print(f"[WARN] {info[key]}", flush=True)

    # 4b. palette map: one correction of the global map per material of the generator's colours
    pal, pal_info, pals, feat = None, None, {}, None
    if use_pal and info["guard"] is None and force is None:
        feat = palette_features(gen_xyz, gen_rgb, gen_opa, sel["xyz"], sel_before, radius * args.gen_smooth_vox,
                                args.gen_min_opacity, args.knn)
        pal, pal_info, pals = choose_palette(
            pairs, feat["full"][pairs["idx"]], split, A, b, info["chosen"], sel_before, feat["sel"], contrast_ref,
            args.palette_kmax, args.palette_kappa, args.palette_min_frac, args.palette_min_n, args.palette_tol,
            args.huber, args.gain_min, args.gain_max, args.palette_far, args.palette_ident, args.palette_cov_floor,
            args.palette_sel_min, not args.no_sel_check, args.sel_gap, args.sel_gap_rel, args.sel_contrast,
            args.sel_away, args.max_fit_pairs, args.seed, force=args.map == "palette", form=args.palette_form,
            floor=args.palette_floor, xyz=pair_xyz, block=2 * vox, hue=hue)
        info["global_choice"] = info["chosen"]
        if pal is not None:
            info["chosen"] = "palette"
        print(f"[INFO] palette: K = {pal_info['K']} (validation L2 by K "
              f"{ {kk: round(v, 4) for kk, v in pal_info['val_mean_l2_by_K'].items() if v is not None} }), "
              f"global map {info['global_choice']}", flush=True)
    A_g, b_g = A, b  # the global map (the palette's K = 1 and fallback)
    pair_feat = feat["full"][pairs["idx"]] if feat is not None else None

    def fmap(rgb, lab):
        return apply_palette(pal, rgb, lab) if pal is not None else apply_map(rgb, A, b)

    # 5. recoloured copies (identity: the same arrays, re-saved). The old layout had a symlink <out>/gen_gs.npz ->
    # the run's file: remove it first, np.savez would write through it into the run's own gen_gs.npz.
    ident = info["chosen"] == "identity"
    out_gen = dict(gen) if ident else dict(gen, f_dc=rgb_to_fdc(
        fmap(gen_rgb, feat["full"] if pal is not None else None)).astype(gen["f_dc"].dtype))
    sel_after = sel_before if ident else fmap(sel_before, feat["sel"] if pal is not None else None)
    out_sel = dict(sel) if ident else dict(sel, f_dc=rgb_to_fdc(sel_after).astype(sel["f_dc"].dtype))
    os.makedirs(os.path.join(args.out, "select"), exist_ok=True)
    for path in (os.path.join(args.out, "gen_gs.npz"), os.path.join(args.out, "select", "gen_gs.npz")):
        if os.path.lexists(path):
            os.remove(path)
    np.savez_compressed(os.path.join(args.out, "gen_gs.npz"), **out_gen)
    np.savez_compressed(os.path.join(args.out, "select", "gen_gs.npz"), **out_sel)

    test = split == 2
    errors = {}
    pf = (lambda m: pair_feat[m]) if pal is not None else (lambda m: None)
    for name, m in {"fit_pairs": split == 0, "val_pairs": split == 1, "heldout_pairs": test,
                    "all_pairs": np.ones(n, bool)}.items():
        errors[name] = {"before": pair_errors(pairs["x"][m], pairs["y"][m]),
                        "after": pair_errors(fmap(pairs["x"][m], pf(m)), pairs["y"][m])}
    if test.any():  # tone error without the texture misalignment: means over blocks of 2 voxels (>= 5 pairs)
        y, x, xa = block_means(pair_xyz[test], [pairs["y"][test], pairs["x"][test],
                                                fmap(pairs["x"][test], pf(test))], 2 * vox)
        errors["heldout_block_means"] = {"before": pair_errors(x, y), "after": pair_errors(xa, y)}
    if pal is not None:
        sel_rec = pal_info["tried"][str(pal["K"])].get("whole_check")
    else:
        sel_rec = info.get("selection_checks", {}).get(info["chosen"]) or (
            selection_check(A, b, pairs["x"][split != 2], sel_before, ours_ref, contrast_ref,
                            y_pairs=pairs["y"][split != 2], hue=hue) if n else None)
    tone = selection_tone(sel_before, sel_after, sel["opacity"], obs_rgb, ours["opacity"][good], pairs, pair_feat,
                          feat, pal, pals, pal_info) if use_pal else None
    scene = os.path.basename(os.path.dirname(os.path.normpath(os.path.abspath(args.model))))
    run_name = os.path.basename(os.path.normpath(args.run))
    out_name = os.path.basename(os.path.normpath(args.out))
    obj_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(os.path.abspath(args.run)))))
    name_arg = "" if obj_name == scene else f" NAME={obj_name}"
    merge_cmd = (f'SCENE={scene} K={k}{name_arg} RUNS="{out_name}" STAGES="merge render" sbatch slurm/gw_g7_merge.sh')
    rec = {"chosen": info["chosen"], "matrix": None if pal is not None else A.tolist(),
           "offset": None if pal is not None else b.tolist(), "n_pairs": int(n),
           "n_heldout": int(test.sum()), "n_val": int((split == 1).sum()), "guard": info["guard"],
           "sel_guard": info.get("sel_guard"), "selection_check": sel_rec,
           "median_pair_distance": float(np.median(pairs["dist"])) if n else None,
           "median_pair_distance_vox": float(np.median(pairs["dist"]) / vox) if n else None,
           "contrast_ref_ours_over_gen": np.asarray(contrast_ref).tolist(),
           "errors": errors, "fit": {kk: v for kk, v in info.items() if kk not in ("chosen", "guard", "n_pairs")},
           "selected": {"n": int(len(sel_before)), "rgb_mean_before": sel_before.mean(0).tolist(),
                        "rgb_mean_after": sel_after.mean(0).tolist(), "rgb_std_before": sel_before.std(0).tolist(),
                        "rgb_std_after": sel_after.std(0).tolist()},
           "ours_well_observed": {"n": int(len(good_idx)), "seen_threshold": seen_thr,
                                  "rgb_mean_check_ref": np.asarray(ours_ref).tolist(),
                                  "n_outside_test_blocks": int(obs_out.sum()),
                                  "rgb_mean": ours_mean.tolist() if len(obs_rgb) else None,
                                  "rgb_std": obs_rgb.std(0).tolist() if len(obs_rgb) else None,
                                  "rgb_mean_f_dc": obs_rgb_fdc.mean(0).tolist() if len(obs_rgb) else None},
           "target": target, "label": k, "iteration": it, "voxel_edge": vox,
           "params": {kk: v for kk, v in vars(args).items()},
           "inputs": {"gen": os.path.abspath(gen_path), "select": os.path.abspath(sel_path),
                      "model": os.path.abspath(args.model), "prep": os.path.abspath(args.prep)},
           "inputs_sha256": {"gen": _sha256(gen_path), "select": _sha256(sel_path)},
           "merge": {"command": merge_cmd, "gs_args": "--filter_cap 0.25 --refit_iters 0 --no_colour_match",
                     "never": "FORCE=1, the register / union stages, or completion_gs.py's own defaults (refit 500)"}}
    if use_pal:
        rec["global_map"] = {"name": info.get("global_choice", info["chosen"]), "matrix": A_g.tolist(),
                             "offset": b_g.tolist()}
        rec["palette"] = palette_record(pal, pal_info, pals, pair_feat, feat, pairs, split)
        rec["tone"] = tone
    with open(os.path.join(args.out, "colour_fit.json"), "w") as f:
        json.dump(rec, f, indent=1)

    h = errors["heldout_pairs"]
    err_txt = (f"held-out L2 {h['before']['mean_l2']:.3f} -> {h['after']['mean_l2']:.3f}" if h["before"]
               else "no held-out pairs")
    limited = info.get("gain_limited", {}).get(info.get("global_choice", info["chosen"]), False)
    gtxt = (f"diag A = [{', '.join(f'{v:.2f}' for v in np.diag(A_g))}], "
            f"b = [{', '.join(f'{v:+.2f}' for v in b_g)}]")
    if pal is not None:
        title = (f"{obj_name} k{k}, {run_name}: map palette, K = {pal['K']} materials on the global map "
                 f"{info['global_choice']} ({gtxt}), {n} pairs, {err_txt}")
    else:
        title = (f"{obj_name} k{k}, {run_name}: map {info['chosen']}{' (gain limited)' if limited else ''}, {n} pairs, "
                 f"{err_txt}, {gtxt}")
        if pal_info is not None:
            title += f"\npalette: K = 1 won on the validation blocks (= the global map {info['chosen']})"
    for key in ("guard", "sel_guard"):
        if info.get(key):
            title += f"\n{info[key]}"
    pairs_after = strips = None
    if pal_info is not None:
        pairs_after = fmap(pairs["x"], pf(np.ones(n, bool)))
        strips = cluster_strips(pal, pals, pal_info, pairs, pair_feat, test, pairs_after, sel_before, sel_after,
                                feat["sel"], seed=args.seed)
    save_figure(os.path.join(args.out, "colour_fit.jpg"), title, pairs, test, A, b, sel_before, sel_after, obs_rgb,
                pair_xyz=pair_xyz, block=2 * vox, seed=args.seed,
                ours_label="ours, well observed" + (" (train-view SH mean)" if args.target == "view" else " (SH0)"),
                pairs_after=pairs_after, clusters=strips or ())

    target_txt = ("the SH colour averaged over the train views that see the Gaussian" if args.target == "view" else
                  "clip(SH0)")
    if ident:
        why = info.get("guard") or info.get("sel_guard") or "no map beats identity on the validation pairs"
        what = (f"both with the run's arrays unchanged (re-saved; map 'identity': {why}; colour_fit.json has every "
                f"map fitted)")
    elif pal is not None:
        what = (f"both with only f_dc changed by the palette map ({pal['K']} materials of the generator's own colours, "
                f"one per-channel gain + offset map each, shrunk towards the global '{info['global_choice']}' map, "
                f"blended by the colour's soft assignment; centres, maps and checks in colour_fit.json 'palette')")
    else:
        what = (f"both with only f_dc changed: rgb = clip(A rgb + b) with the '{info['chosen']}' map in "
                f"colour_fit.json")
    with open(os.path.join(args.out, "SOURCE.txt"), "w") as f:
        f.write(f"Colour-transferred copy of {os.path.abspath(args.run)} (object {obj_name}, label {k}), written by "
                f"gaussian_wrapping/completion/colour_transfer.py. gen_gs.npz is the run's full generator output and "
                f"select/gen_gs.npz the run's Union selection ({len(sel_before)} Gaussians), {what}. Maps fitted on "
                f"corresponding surfaces (generated Gaussians of the full gen_gs.npz within {args.radius_vox:g} prep "
                f"voxel of our well-observed label-{k} Gaussians, paired with the distance-weighted mean of our "
                f"colours there, our colour = {target_txt}; {n} pairs, robust Huber IRLS, ridge towards identity, "
                f"gains limited to [{args.gain_min:g}, {args.gain_max:g}], {' / '.join(args.maps)} / identity "
                f"picked on 10 % validation blocks and the selection check, errors reported on 10 % test "
                f"blocks).\n"
                f"Merge from the repo root with the gen7 merge script and its default GS_ARGS (--filter_cap 0.25 "
                f"--refit_iters 0 --no_colour_match):\n  {merge_cmd}\n"
                f"Never FORCE=1 or the register / union stages on this dir, and never completion_gs.py with its own "
                f"defaults (--refit_iters 500 re-optimises f_dc of the new rows and undoes the map; no filter cap "
                f"makes thin Gaussians lose opacity). Inputs (sha256 in colour_fit.json): {os.path.abspath(gen_path)}, "
                f"{os.path.abspath(sel_path)}; if the run is regenerated, rerun colour_transfer.py.\n"
                f"colour_fit.jpg shows paired swatches, block-mean swatches and the selected Gaussians' histograms "
                f"before / after" + (", and one strip per palette material (ours / generated before / after, selected "
                                     "before / after)" if pal_info is not None else "") + ".\n")
    print(f"[INFO] {obj_name} {run_name}: {info['chosen']}, {n} pairs, {err_txt} -> {args.out}", flush=True)
    return rec


if __name__ == "__main__":
    main()
