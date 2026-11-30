"""Mesh-native object completion, merge step (GW env): the generated mesh completes the GW multi-label tet mesh.

    python gaussian_wrapping/completion_mesh.py --prep <prep dir> --gen <dir with gen_world.ply> \
        --tets <mesh dir>/tets.npz --label k --out <dir> [--insert 20000] [--inside_res 256]

The GW multi-label mesh is the boundary of labelled Delaunay tets (multilabel_mesh_extraction.py --save_tets).
Completion relabels only the tets the scene never observed, so every observed face is kept:
  1. inside test: the generated mesh (completion/pixal3d_complete.py, world frame) voxelized at --inside_res in the
     object cube, surface shell closed by one dilation and filled (scipy binary_fill_holes);
  2. optional point insertion (--insert): generated surface samples in never-observed space (2 voxels from the
     observed part) are added and the points re-triangulated; tets whose 4 vertices are unchanged keep their label,
     the others take the label of the nearest old tet barycentre, so the new side gets its own resolution;
  3. tets whose barycentre is in never-observed voxels (not known dilated by 1, not free, not other) take label k
     inside the generated solid; label-k ones outside it (GW's closure) become empty (-1); all others are untouched;
  4. export_meshes on the relabelled tets (mesh_labels.ply, label_<j>.ply), then label_<k> is coloured: observed
     vertices from the prep photos (visible, depth-tested against the full-scene GW depth, median over views), new
     ones from the generated mesh (nearest vertex, moment colour match fitted on the vertices that have both).
Writes <out>/{mesh_labels.ply, label_<j>.ply, completed_<k>.ply (vertex colours), completed_<k>.glb, tets.npz,
completion_mesh.json}, renders <out>/renders/{orbit,views}_<name>.png (before | after) and <out>/render_grid.jpg.
"""
import argparse
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
sys.path.insert(0, BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'submodules'))

import numpy as np
import trimesh
from PIL import Image
from plyfile import PlyData
from scipy.ndimage import binary_fill_holes
from scipy.spatial import Delaunay, cKDTree

from completion.frame import ObjectFrame, dilate, load_grids, lookup
from utils.multilabel_meshing import export_meshes, load_tets, save_tets


def read_ply_mesh(path):
    ply = PlyData.read(path)
    v = np.stack([ply["vertex"][c] for c in "xyz"], 1).astype(np.float64)
    f = np.vstack(ply["face"]["vertex_indices"]).astype(np.int64)
    return v, f


class Solid:
    """bool voxel solid in object-cube coordinates on a grid of edge 1/res that encloses both the cube and the mesh
    (so a mesh crossing the cube cannot leak the flood fill), with a 2-voxel empty margin."""

    def __init__(self, mesh, frame, res, n_samples):
        pts = frame.to_obj(trimesh.sample.sample_surface(mesh, n_samples)[0])
        lo = np.minimum(pts.min(0), -0.5) - 2.0 / res
        hi = np.maximum(pts.max(0), 0.5) + 2.0 / res
        self.lo, self.res = lo, res
        shape = np.ceil((hi - lo) * res).astype(int) + 1
        idx = np.floor((pts - lo) * res).astype(int)
        shell = np.zeros(shape, bool)
        shell[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        self.grid = binary_fill_holes(dilate(shell, 1))
        self.outside_cube = float(np.mean(np.any(np.abs(pts) > 0.5, 1)))

    def __call__(self, p):
        idx = np.floor((np.asarray(p) - self.lo) * self.res).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(self.grid.shape)), 1)
        out = np.zeros(len(idx), bool)
        out[ok] = self.grid[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return out


def tet_keys(simplices):
    return np.sort(simplices, 1).astype(np.int64)


def insert_points(tets, new_pts, k_candidates=32):
    """Delaunay of old + new points. Tets with the same 4 vertices keep their label; every other new tet lies inside
    the union of the destroyed old tets and takes the label of the destroyed old tet containing its barycentre
    (barycentric test over the k nearest destroyed barycentres; nearest one if none contains it).
    -> points, simplices, neighbors, labels, changed (bool per new tet)."""
    pts = np.concatenate([tets["points"], new_pts], 0)
    tri = Delaunay(pts)
    simp, nbr = tri.simplices.astype(np.int64), tri.neighbors.astype(np.int64)
    dt = np.dtype((np.void, 8 * 4))
    old_v = np.ascontiguousarray(tet_keys(tets["simplices"])).view(dt).ravel()
    new_v = np.ascontiguousarray(tet_keys(simp)).view(dt).ravel()
    same, pos = _match(new_v, old_v)
    labels = np.empty(len(simp), np.int64)
    labels[same] = tets["tet_labels"][pos[same]]
    if (~same).any():
        destroyed = np.flatnonzero(~_match(old_v, new_v)[0])
        old_tet = tets["points"][tets["simplices"][destroyed]]  # (D, 4, 3)
        tree = cKDTree(old_tet.mean(1))
        q_all = pts[simp[~same]].mean(1)
        kk = min(k_candidates, len(destroyed))
        best = np.empty(len(q_all), np.int64)
        for s0 in range(0, len(q_all), 50_000):  # chunks: (chunk, kk, 4, 3) float64
            q = q_all[s0:s0 + 50_000]
            cand = tree.query(q, k=kk)[1].reshape(len(q), kk)
            T = old_tet[cand]
            A = np.transpose(T[:, :, 1:] - T[:, :, :1], (0, 1, 3, 2))
            with np.errstate(all="ignore"):
                lam = np.linalg.solve(A + 1e-15 * np.eye(3), (q[:, None] - T[:, :, 0])[..., None])[..., 0]
            score = np.nan_to_num(np.minimum(1 - lam.sum(-1), lam.min(-1)), nan=-np.inf)  # >= 0 inside
            best[s0:s0 + 50_000] = cand[np.arange(len(q)), np.argmax(score, 1)]
        labels[~same] = tets["tet_labels"][destroyed[best]]
    return pts, simp, nbr, labels, ~same


def _match(a, b):
    """for void-viewed keys: (a in b, index into b of the match)."""
    order = np.argsort(b)
    pos = np.clip(np.searchsorted(b[order], a), 0, len(b) - 1)
    hit = b[order][pos] == a
    return hit, order[pos]


def photo_colours(verts, prep):
    """median photo colour over the prep views where the vertex is visible and on the GW depth (nan otherwise)."""
    with open(os.path.join(prep, "views", "cams.json")) as f:
        cams = json.load(f)
    edge = float(np.load(os.path.join(prep, "grids.npz"))["edge"])
    cols = []
    for c in cams:
        photo = np.asarray(Image.open(os.path.join(prep, "views", f"photo_{c['name']}.png")).convert("RGB")) / 255.0
        vis = np.asarray(Image.open(os.path.join(prep, "views", f"vis_{c['name']}.png"))) > 127
        depth = np.load(os.path.join(prep, "views", f"depth_{c['name']}.npy"))
        w2c = np.linalg.inv(np.array(c["c2w"]))
        K = np.array(c["K"])
        cam = verts @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        u = np.floor(cam[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
        v = np.floor(cam[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
        ok = (z > 1e-3) & (u >= 0) & (u < c["W"]) & (v >= 0) & (v < c["H"])
        ok[ok] &= vis[v[ok], u[ok]] & (np.abs(depth[v[ok], u[ok]] - z[ok]) < 2.0 * edge)
        col = np.full((len(verts), 3), np.nan)
        col[ok] = photo[v[ok], u[ok]]
        cols.append(col)
    return np.nanmedian(np.stack(cols, 0), 0) if cols else np.full((len(verts), 3), np.nan)


def colour_affine(x, y):
    """per-channel moment match y ~ a * x + b, a = std ratio clamped to [1/3, 3]."""
    a = np.clip(y.std(0) / np.maximum(x.std(0), 1e-6), 1 / 3, 3)
    return [(float(ai), float(bi)) for ai, bi in zip(a, y.mean(0) - a * x.mean(0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--gen", required=True, help="dir with gen_world.ply (pixal3d_complete.py)")
    ap.add_argument("--tets", required=True, help="tets.npz of multilabel_mesh_extraction.py --save_tets")
    ap.add_argument("--label", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inside_res", type=int, default=256)
    ap.add_argument("--insert", type=int, default=20000, help="generated surface points added to the Delaunay (0 = off)")
    ap.add_argument("--no_render", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    k = args.label

    frame = ObjectFrame.load(os.path.join(args.prep, "object.json"))
    grids = load_grids(os.path.join(args.prep, "grids.npz"))
    known1 = dilate(grids["known"], 1)
    never = grids["unknown"] & ~known1
    tets = load_tets(args.tets)
    gen = trimesh.load(os.path.join(args.gen, "gen_world.ply"), process=False)
    solid = Solid(gen, frame, args.inside_res, max(2_000_000, 20 * len(gen.faces)))
    print(f"[INFO] {len(tets['points'])} points, {len(tets['simplices'])} tets; generated solid "
          f"{solid.grid.mean():.3%} of its grid {solid.grid.shape}, {solid.outside_cube:.2%} of the surface outside "
          f"the object cube")

    points, simp, nbr, labels = tets["points"], tets["simplices"], tets["neighbors"], tets["tet_labels"].copy()
    changed = np.zeros(len(simp), bool)
    n_insert = 0
    if args.insert > 0:
        cand, _ = trimesh.sample.sample_surface(gen, 4 * args.insert)
        cand = cand[lookup(never & ~dilate(grids["known"], 2), frame.to_obj(cand))]
        cand = cand[:args.insert]
        n_insert = len(cand)
        if n_insert:
            points, simp, nbr, labels, changed = insert_points(tets, cand)
            print(f"[INFO] inserted {n_insert} points: {len(simp)} tets, {changed.sum()} new")

    bary = frame.to_obj(points[simp].mean(1))
    in_never = lookup(never, bary)
    inside = solid(bary)
    to_k = in_never & inside & (labels != k)
    to_empty = in_never & ~inside & (labels == k)
    labels[to_k] = k
    labels[to_empty] = -1
    print(f"[INFO] relabelled: {to_k.sum()} tets -> {k}, {to_empty.sum()} label-{k} tets -> empty "
          f"({in_never.sum()} tets in never-observed space)")

    save_tets(os.path.join(args.out, "tets.npz"), points, simp, nbr, labels, tets["num_labels"], tets["voxel_edge"])
    export_meshes(args.out, points, simp, nbr, labels, tets["num_labels"])

    verts, faces = read_ply_mesh(os.path.join(args.out, f"label_{k}.ply"))
    photo = photo_colours(verts, args.prep)
    has_photo = ~np.isnan(photo).any(1)
    gv = np.asarray(gen.vertices)
    gcol = np.asarray(gen.visual.vertex_colors)[:, :3] / 255.0
    _, j = cKDTree(gv).query(verts)
    gen_col = gcol[j]
    coef = colour_affine(gen_col[has_photo], photo[has_photo]) if has_photo.sum() >= 50 else [(1.0, 0.0)] * 3
    gen_col = np.clip(np.stack([gen_col[:, c] * a + b for c, (a, b) in enumerate(coef)], 1), 0, 1)
    vert_never = lookup(never, frame.to_obj(verts))
    colour = np.where(has_photo[:, None], photo, gen_col)
    # observed side without a photo hit (grazing, occluded): nearest coloured observed vertex
    miss = ~has_photo & ~vert_never
    if miss.any() and has_photo.any():
        _, jj = cKDTree(verts[has_photo]).query(verts[miss])
        colour[miss] = photo[has_photo][jj]
    mesh = trimesh.Trimesh(verts, faces, vertex_colors=(colour * 255).round().astype(np.uint8), process=False)
    mesh.export(os.path.join(args.out, f"completed_{k}.ply"))
    mesh.export(os.path.join(args.out, f"completed_{k}.glb"))

    orig_v, orig_f = read_ply_mesh(os.path.join(os.path.dirname(os.path.abspath(args.tets)), f"label_{k}.ply"))
    def face_set(v, f):
        return {tuple(sorted(map(tuple, np.round(v[t], 6)))) for t in f}
    obs_orig = ~lookup(never, frame.to_obj(orig_v[orig_f].mean(1)))
    kept = face_set(orig_v, orig_f[obs_orig]) & face_set(verts, faces) if obs_orig.sum() < 3_000_000 else set()
    info = {"label": k, "tets": int(len(simp)), "inserted_points": int(n_insert), "tets_new": int(changed.sum()),
            "tets_to_k": int(to_k.sum()), "tets_to_empty": int(to_empty.sum()), "faces": int(len(faces)),
            "vertices_photo": int(has_photo.sum()), "vertices_generated": int((~has_photo & vert_never).sum()),
            "observed_faces_orig": int(obs_orig.sum()), "observed_faces_kept": len(kept),
            "colour_affine": coef, "watertight": bool(mesh.is_watertight)}
    info["observed_faces_kept_frac"] = info["observed_faces_kept"] / max(info["observed_faces_orig"], 1)
    with open(os.path.join(args.out, "completion_mesh.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[INFO] completed_{k}: {len(faces)} faces, observed faces kept {info['observed_faces_kept_frac']:.3%} "
          f"-> {args.out}")
    if not args.no_render:
        from completion.mesh_render import render_before_after
        orig = trimesh.Trimesh(orig_v, orig_f, process=False)
        render_before_after(orig, mesh, frame, args.prep, os.path.join(args.out, "renders"),
                            os.path.join(args.out, "render_grid.jpg"))


if __name__ == "__main__":
    main()
