"""G5 key-only removal-inpainting probe (G5 probe / replies 45-47 / HANDOFF_INPAINT sections 1.3, 1.5, 1.5b, 7;
GLOSSARY.md section 9 "G5 probe"). Key view only, NO fitting.

WHAT: the first hole fill ever attempted in this repo (HANDOFF_INPAINT fact 1). Kitchen bulldozer, the existing
removal state (`output/recon/gw_beags_final/mip360_kitchen`, iteration 33000, label 1 = the bulldozer — verified
against the sam2 photo mask at the key view, loud refusal on disagreement). Three subcommands:

  prep (GPU, slurm/g5_probe.sh)
    - picks the key view (--key substring; default: render the object alone at 3 candidate views — the training
      photos with the LARGEST sam2 object silhouettes, spread apart in the camera list — and keep the one whose
      RENDERED silhouette is largest; grid_candidates.jpg + prep.json document the choice);
    - renders at the key view: full G0, the removal state (all labels except --obj_label), the object alone;
    - HOLE = rendered silhouette dilated --hole_dilate (8) px UNION a residue mask (docs/handoff/HANDOFF.md 7.2's dark smear +
      bucket teeth; decomposition reference output/recon/artifixer/mip360_kitchen/normal/hole_decomposition.json).
      Residue --residue_mode (CHOICE, stated loudly at runtime): "lower" (default) = the silhouette's table-contact
      LOWER HALF (rows at or below the silhouette centroid) dilated --residue_dilate px — deterministic, covers the
      contact smear; "stats" = pixels within the dilated silhouette whose removal-render colour sits far from the
      median of the surrounding table ring — imperfect on the two differently-coloured mats, offered as the
      alternative HANDOFF_INPAINT section 7.2 names. Perfect residue detection is NOT required for the probe.
    - OBSERVED-BACKGROUND evidence (HANDOFF_INPAINT section 1.3, CRITICAL): the edit-lobe gradient-mass machinery
      (beags/edit_lobe.py accumulate_edit_masses) on the FULL G0 model — entries = --n_entries (20) training
      cameras spread over the scene, each masked to the photo's BACKGROUND (outside its sam2 object mask, the
      background eroded --bg_erode (4) px). Occlusion is respected because the pass renders G0 WITH the object: a
      background Gaussian hidden behind the bulldozer gets no mass from the cameras it is hidden from (computing
      this on the removal state would wrongly mark the never-seen footprint as observed). The s/e maps at the KEY
      view are rendered ON THE REMOVAL STATE via a row mask (labels != obj) — the removal state's rows are the
      identity-indexed subset of G0's, counts verified (n_keep + n_obj == n_total).
    - K-obs = hole pixels whose maps say trusted observed background: s >= --g5_s_hi (0.35); the cone rho >= 0.5
      gate is enforced inside the lobe's per-row `ok` (edit_lobe.lobe_stats rho_min 0.5 — a row failing it has
      confidence 0 and cannot raise s). CHOICE (stated loudly): K-obs additionally requires a VALID warp colour
      (a pixel cannot be kept without a photo to colour it) and excludes the residue region (its removal-state
      content is the corrupted smear; HANDOFF_INPAINT section 5 "treat the smear region as part of G").
    - K-obs COLOUR = reprojection of the best observing training photos: --n_sources (6) training photos that see
      the table area (object visible, 8-50 deg from the key about the object centre), each {photo, G0 depth via
      beags/vse_geom.render_geom, view, valid = photo background}, through beags/vse_masks.warp_multi with
      vse_s3's recorded warp defaults (tol_rel 0.02, edge_rel 0.03, stretch_px 2.0, z_tol_rel 0.05).
    - G = hole AND NOT K-obs. Outside the hole: the removal render untouched. Outputs under --out
      (default output/editing/fv/mip360_kitchen/g5_probe): keep_rgb.png, cls.png (K green / G red / B blue 8 px
      outer ring), hole.png, kobs.png, g_mask.png, residue.png, s_map/e_map, grid_prep.jpg, grid_evidence.jpg.
  request (CPU)
    The Qwen A/B of HANDOFF_INPAINT section 1.5 — two input FORMS, reference binding role-stated (the G3 study's
    single biggest win):
      G5-A (form i):  image = the key's ORIGINAL photo, prompt = removal instruction + role-stated reference;
      G5-B (form ii): image = keep_rgb with the G region filled flat grey, prompt = complete-the-hole +
                      role-stated reference.
    REFERENCE (DEVIATION from the handoff's "real photo", documented): every kitchen training photo contains the
    bulldozer, so no object-free real photo exists. The reference is the REMOVAL RENDER at a well-reconstructed
    nearby view — picked in prep as the training view with a small object silhouette (<= 1/3 of the key's, so the
    hole there is small and the table behind is mostly real observed content) nearest the key in angle (>= 10 deg
    away). The prompt states the role AND that it is a render.
    Requests land in <out>/qwen/qg5a_request.json / qg5b_request.json (per-request prompt/seed — the reply-26
    vace_edit.py cmd_qwen override mechanism, exactly as vse_qwen_probe) with vse_qwen_probe's identity guard: a
    re-run that changes a request deletes the outputs it staled, and slurm/qwen_probe.sh refuses a stale arm.
    Launch (printed): sbatch --export=ALL,RUN=<out>,OUT=<out>/qwen slurm/qwen_probe.sh (the script globs
    OUT/q*_request.json — the leading "q" of qg5a/qg5b is what makes the glob find them).
  compose (CPU, after the Qwen job)
    Band-composites each form's edit over keep_rgb: K (= NOT G) bit-exact outside a --band_px (16) px band, the
    band a linear keep->edit ramp, G pure edit. CHOICE (stated in-code): band_weight/band_blend are a LOCAL MIRROR
    of vse_s3's pure functions — vse_s3 is deliberately NOT imported (its module ctx is heavy and another session
    owns in-flight edits there; the same rule vse_qwen_probe's docstring states), and the mirror is covered by the
    bit-exactness CPU test. grid_g5probe.jpg: key photo | keep_rgb | G5-A composite | G5-B composite | reference,
    + a native-res hole-crop row. Numbers (beags/composite_metrics.seam_score) are ADVISORY ONLY — the judging is
    visual (the user's standing rule).

CPU here, GPU through slurm/g5_probe.sh (prep) and slurm/qwen_probe.sh (the edits). Every GPU-touching path is
behind an explicit CUDA refusal; request/compose run on the login node.

    sbatch slurm/g5_probe.sh                                              # prep (GPU, debug QoS)
    python gaussian_wrapping/vse_g5_probe.py request --out output/editing/fv/mip360_kitchen/g5_probe
    sbatch --export=ALL,RUN=...,OUT=.../g5_probe/qwen slurm/qwen_probe.sh # the A/B edits
    python gaussian_wrapping/vse_g5_probe.py compose --out output/editing/fv/mip360_kitchen/g5_probe

ARC+FIT SMOKE (reply 53; "G5 smoke" in GLOSSARY.md section 9): three more GPU subcommands — smoke_prep (support
plane + plane-depth seeds + the 41-frame arc + the VACE pixels request), smoke_fit (same-view-gated VACE targets,
s1.fit under the G2/G3 FV edit form, hole-masked removal replay, k_obs_hold at 0.05) and smoke_eval (>= 8 views,
outside-hole PSNR, floater check, K-obs PSNR, smoke.json). See the SMOKE section comment below for the full
contract and the documented simplifications. Launch sequence (slurm/g5_probe.sh STAGE knob):
    sbatch --export=ALL,STAGE=smoke_prep slurm/g5_probe.sh
    sbatch --export=ALL,STAGE=vace       slurm/g5_probe.sh   # the VACE pixels job (qwenedit env, x0-pinned K)
    sbatch --export=ALL,STAGE=smoke_fit  slurm/g5_probe.sh
    sbatch --export=ALL,STAGE=smoke_eval slurm/g5_probe.sh
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vse_s1 as s1   # noqa: E402  (save_grid)
import vse_s2 as s2   # noqa: E402  (load_img / save_png / load_mask / dump)
from beags import composite_metrics as cmet  # noqa: E402
from beags import vse_masks as vm            # noqa: E402

DEFAULT_OUT = "output/editing/fv/mip360_kitchen/g5_probe"
DEFAULT_MODEL = "output/recon/gw_beags_final/mip360_kitchen/beags"
DEFAULT_MASKS = "/leonardo_work/IscrC_EditGS/gabri/datasets/mipnerf360_hd_masks/masks/training/sam2/kitchen/masks"

# vse_s3's recorded warp defaults (vse_s2 --warp_tol/--warp_edge_rel/--warp_stretch_px, vse_s3 --z_tol_rel): the
# G5 probe adopts them unchanged (HANDOFF_INPAINT section 7 / task spec "z_tol/warp_tol defaults as in vse_s3").
WARP = {"tol_rel": 0.02, "edge_rel": 0.03, "stretch_px": 2.0}
Z_TOL_REL = 0.05
GREY = 0.5            # form (ii)'s neutral hole fill (HANDOFF_INPAINT section 1.5: grey, never the photo)
RING_PX = 8           # the B ring of cls.png (outside the hole)

# The two A/B forms (HANDOFF_INPAINT section 1.5). Reference binding is role-stated — the G3 study's key lesson
# (GLOSSARY section 9 Q-probe: a reference does nothing without a stated role) — and names the reference for what
# it is: a RENDER of the same scene without the object (no object-free real photo exists; see the module docstring).
PROMPT_A = ("Image 1 is a photo of a wooden kitchen table scene. Remove the yellow LEGO bulldozer from the table "
            "completely. Image 2 shows the same table area WITHOUT the bulldozer from another viewpoint (a "
            "reconstruction render of the same scene); where the bulldozer was, continue the wooden table, the "
            "woven placemat and the orange cloth exactly as image 2 shows them. Keep every other object, the "
            "layout, the lighting and the camera view of image 1 exactly the same.")
PROMPT_B = ("Image 1 shows a wooden kitchen table scene after an object was removed: most pixels are correct, and "
            "the flat grey region is a hole where the removed object stood. Fill the grey region so it seamlessly "
            "continues the wooden table, the woven placemat and the orange cloth around it. Image 2 shows the same "
            "table area from another viewpoint (a reconstruction render of the same scene without the object); "
            "continue the surfaces exactly as image 2 shows them. Do not add any new object, and keep every pixel "
            "outside the grey region exactly the same.")
# G5-A2 (reply 52): single-image removal with NO reference — reply 52 found G5-A's output was the REFERENCE's
# viewpoint (the G3 attempt-1 failure mode: given a cross-view reference + "remove", Qwen reproduces the easy
# view); for removal the photo itself carries all needed context and no clean reference exists in this scene.
PROMPT_A2 = ("Remove the yellow LEGO bulldozer completely. Fill the area it covered with the pink placemat, the "
             "grey striped table runner and the wooden table exactly as they continue around it. Keep the camera "
             "view, the layout and every other object exactly the same.")
FORMS = ("G5-A", "G5-B", "G5-A2")
ARM_FILE = {"G5-A": "qg5a", "G5-B": "qg5b", "G5-A2": "qg5a2"}   # qwen/<file>_request.json, qwen/<file>/edit.png —
                                              # the leading "q" matters: slurm/qwen_probe.sh globs OUT/q*_request.json
TITLES = {"G5-A2": "G5-A' composite (single-image removal, NO reference)",
          "G5-A": "G5-A composite (form i: photo + removal instruction)",
          "G5-B": "G5-B composite (form ii: keep_rgb + grey hole + complete)"}


# ====================================================================== pure mask helpers (CPU, unit-tested)
def residue_lower(sil, dilate_px=12):
    """G5 probe residue, mode "lower" (the default CHOICE, stated loudly by prep): the silhouette's table-contact
    lower half — silhouette rows at or below the silhouette's centroid row — dilated `dilate_px`. Deterministic;
    covers docs/handoff/HANDOFF.md 7.2's contact smear + bucket teeth without trying to detect them. (H, W) bool -> bool."""
    sil = sil.bool()
    if not bool(sil.any()):
        return torch.zeros_like(sil)
    ys = sil.any(1).float()
    cy = int((torch.arange(sil.shape[0]).float() * ys).sum() / ys.sum())
    lower = sil.clone()
    lower[:cy] = False
    return vm.dilate(lower, int(dilate_px))


def residue_stats(sil, removal_rgb, dilate_px=12, ring_lo=12, ring_hi=40, thresh=0.25):
    """Residue, mode "stats" (the alternative HANDOFF_INPAINT 7.2 names; IMPERFECT by design — the surround holds
    two differently-coloured mats, so a single ring median over-flags; perfect residue detection is not required):
    pixels inside dilate(sil, dilate_px) whose removal-render colour differs from the per-channel MEDIAN of the
    surrounding table ring (dilate(sil, ring_hi) & ~dilate(sil, ring_lo)) by more than `thresh` (mean abs RGB)."""
    sil = sil.bool()
    if not bool(sil.any()):
        return torch.zeros_like(sil)
    ring = vm.dilate(sil, ring_hi) & ~vm.dilate(sil, ring_lo)
    if not bool(ring.any()):
        return torch.zeros_like(sil)
    med = removal_rgb[:, ring].median(dim=1).values
    dist = (removal_rgb - med.view(3, 1, 1)).abs().mean(0)
    return (dist > float(thresh)) & vm.dilate(sil, int(dilate_px))


def build_hole(sil, removal_rgb, hole_dilate=8, residue_mode="lower", residue_dilate=12):
    """The G5 probe's HOLE at the key view: dilate(silhouette, hole_dilate) UNION the residue mask (HANDOFF_INPAINT
    section 7.2: the residue's region plus the deleted silhouette = the G region's core). -> (hole, residue)."""
    if residue_mode == "lower":
        res = residue_lower(sil, residue_dilate)
    elif residue_mode == "stats":
        res = residue_stats(sil, removal_rgb, residue_dilate)
    else:
        raise SystemExit(f"[g5_probe] unknown --residue_mode {residue_mode!r}: lower | stats")
    return vm.dilate(sil.bool(), int(hole_dilate)) | res, res


def kobs_mask(hole, s_map, warp_valid, residue, s_hi=0.35):
    """K-obs (GLOSSARY section 9): hole pixels whose evidence maps say TRUSTED OBSERVED BACKGROUND —
    s >= s_hi (the cone rho >= 0.5 gate lives inside the lobe's per-row ok, so s already respects it) AND a valid
    warp colour exists (kept pixels take the photo reprojection — nothing can be kept without a photo colour) AND
    not in the residue region (its removal-state content is the corrupted smear; always G)."""
    return hole.bool() & (s_map >= float(s_hi)) & warp_valid.bool() & ~residue.bool()


def grey_fill(keep_rgb, g_mask, grey=GREY):
    """Form (ii)'s Qwen input: keep_rgb with the G region filled flat grey (HANDOFF_INPAINT section 1.5 — never the
    photo there: the photo shows the object and Qwen would keep it)."""
    return torch.where(g_mask.bool()[None], torch.full_like(keep_rgb.float(), float(grey)), keep_rgb.float())


# Local mirror of vse_s3.band_weight / band_blend (G5 probe / HANDOFF_INPAINT section 1.6 band composite).
# vse_s3 is deliberately NOT imported: its module ctx is heavy and another session owns in-flight edits there —
# the same rule vse_qwen_probe's docstring states. The mirror is pure (~15 lines) and the compose CPU test pins
# its contract: hard-K pixels bit-exact `keep`, the band a linear keep->edit ramp, outside K pure edit.
def band_weight(hard, band, band_px):
    """Per band pixel, the edit weight: d/band_px at Chebyshev ring d of the hard K; 1 on band pixels the hard K
    cannot reach; 0 outside the band. Mirror of vse_s3.band_weight."""
    w = torch.ones(band.shape, dtype=torch.float32, device=band.device)
    if bool(hard.any()):
        reach = hard
        for d in range(1, int(band_px) + 1):
            nxt = vm.dilate(hard, d)
            w[nxt & ~reach] = d / float(band_px)
            reach = nxt
    return torch.where(band, w, torch.zeros_like(w))


def band_blend(edit, keep, K, band_px):
    """Mirror of vse_s3.band_blend with comp = the plain paste (edit outside K): hard K = erode(K, band_px) stays
    `keep` bit for bit; band = K & ~hard blends (1 - w) keep + w edit; outside K the edit. -> (out, hard, band)."""
    K = K.bool()
    hard = vm.erode(K, int(band_px))
    band = K & ~hard
    w = band_weight(hard, band, band_px)
    out = torch.where(band[None], (1 - w[None]) * keep.float() + w[None] * edit.float(), edit.float())
    out = torch.where(hard[None], keep.float(), out)
    return out, hard, band


def cls_image(kobs, g, ring):
    """cls.png: K-obs green, G red, B (the 8 px outer ring) blue, black elsewhere. -> (3, H, W) float."""
    img = torch.zeros((3,) + tuple(kobs.shape))
    img[1][kobs.bool()] = 0.8
    img[0][g.bool()] = 0.85
    img[2][ring.bool()] = 0.9
    return img


def sha256_file(path):
    """sha256 of a file (the reference png's identity inside a request; as vse_qwen_probe.sha256_file)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crop_box(mask, grow=1.35, W=None, H=None):
    """Aspect-matched pixel crop box around `mask`'s bbox grown `grow`x about its centre (local aspect logic as
    vse_qwen_probe.zoom_box: the shorter side grows to the frame aspect so the grid tile does not distort)."""
    H, W = mask.shape if H is None else (H, W)
    ys, xs = mask.nonzero(as_tuple=True)
    if ys.numel() == 0:
        return (0, 0, W, H)
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()) + 1, float(ys.min()), float(ys.max()) + 1
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * grow, (y1 - y0) / 2 * grow
    if hw / hh > W / H:
        hh = hw * H / W
    else:
        hw = hh * W / H
    bx0 = min(max(cx - hw, 0.0), max(W - 2 * hw, 0.0))
    by0 = min(max(cy - hh, 0.0), max(H - 2 * hh, 0.0))
    return (int(round(bx0)), int(round(by0)), int(round(min(bx0 + 2 * hw, W))), int(round(min(by0 + 2 * hh, H))))


def mask_tile(m):
    return Image.fromarray(m.cpu().numpy().astype(np.uint8) * 255).convert("RGB")


def map_tile(m):
    return Image.fromarray((m.detach().float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).convert("RGB")


def img_tile(t):
    return Image.fromarray((t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
                            ).round().astype(np.uint8))


# ====================================================================== prep (GPU)
SRC_PALETTE = [(230, 60, 60), (60, 200, 80), (70, 110, 230), (230, 200, 50), (200, 80, 220), (70, 210, 210),
               (240, 140, 50), (150, 150, 150)]


def src_tile(src_idx, n):
    """Per-source coverage tile: each winning source its palette colour, -1 black."""
    arr = np.zeros(tuple(src_idx.shape) + (3,), dtype=np.uint8)
    si = src_idx.cpu().numpy()
    for i in range(n):
        arr[si == i] = SRC_PALETTE[i % len(SRC_PALETTE)]
    return Image.fromarray(arr)


def obj_angle(cam_centre, obj_centre, key_dir):
    """Angle (deg) at the object centre between this camera and the key camera."""
    import math
    d = torch.nn.functional.normalize((cam_centre - obj_centre).reshape(1, 3), dim=-1)[0]
    return math.degrees(float(torch.acos((d * key_dir).sum().clamp(-1, 1))))


def cmd_prep(rest):
    # every GPU-touching path is behind the job (CLAUDE.md: the login node has no GPU) — refuse BEFORE the heavy
    # scene/rasterizer imports, so the refusal is clean and fast on the login node.
    if not torch.cuda.is_available():
        raise SystemExit("[g5_probe] prep needs a GPU (G0 renders + the edit-lobe gradient-mass pass); the login "
                         "node has none — submit slurm/g5_probe.sh (debug QoS, account IscrC_P2R-GS)")
    sys.argv = [sys.argv[0]] + rest           # beags.common.parse_args reads sys.argv (get_combined_args)
    from beags.common import load_model, parse_args
    from beags import edit_lobe as el
    from beags import vse_geom as vg

    def add_args(p):
        p.add_argument("--out", default=DEFAULT_OUT)
        p.add_argument("--key", default="", help="key view image-name substring; empty = auto (3 candidates)")
        p.add_argument("--ref", default="", help="reference view substring; empty = auto (small-hole nearby view)")
        p.add_argument("--masks", default=DEFAULT_MASKS, help="sam2 (C, H, W) .npy masks, channel 1 = object")
        p.add_argument("--obj_label", type=int, default=1, help="the removed object's label (kitchen: bulldozer)")
        p.add_argument("--g5_s_hi", type=float, default=0.35, help="K-obs bar on the s map (rho >= 0.5 inside)")
        p.add_argument("--hole_dilate", type=int, default=8)
        p.add_argument("--residue_mode", default="lower", help="lower | stats (module docstring)")
        p.add_argument("--residue_dilate", type=int, default=12)
        p.add_argument("--n_entries", type=int, default=20, help="observed-background lobe cameras")
        p.add_argument("--bg_erode", type=int, default=4, help="background mask erosion (px)")
        p.add_argument("--n_sources", type=int, default=6, help="warp source photos")
        p.add_argument("--src_min_deg", type=float, default=8.0)
        p.add_argument("--src_max_deg", type=float, default=50.0)

    dataset, pipe, opt, a = parse_args("G5 key-only removal-inpainting probe: prep", add_args)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.realpath(a.out)        # realpath: a frozen-snapshot job (HANDOFF_INPAINT section 6) runs with
    model_dir = os.path.realpath(dataset.model_path)   # output/ symlinked - stored paths must outlive the snapshot
    rl = os.path.join(os.path.dirname(model_dir), "renders_labels_33000")
    if not os.path.isdir(rl):
        raise SystemExit(f"[g5_probe] {rl} missing: the label renders are the asset check for this removal state "
                         f"(CLAUDE.md: verify renders before using labels) — run beags_render_labels.py first")
    if not os.path.isdir(a.masks):
        raise SystemExit(f"[g5_probe] masks dir {a.masks} missing (sam2 object silhouettes per photo)")

    scene, g = load_model(dataset, a.iteration, with_labels=True)
    labels = g.labels.reshape(-1)
    n_total = int(labels.shape[0])
    n_labels = int(labels.max()) + 1
    if not (0 <= a.obj_label < n_labels):
        raise SystemExit(f"[g5_probe] --obj_label {a.obj_label} out of range (model has labels 0..{n_labels - 1})")
    obj_rows = labels == a.obj_label
    keep_rows = ~obj_rows                      # the removal state = G0's rows minus the object's, BY INDEX: the
    n_obj, n_keep = int(obj_rows.sum()), int(keep_rows.sum())   # row mask keeps G0 indexing, so the lobe's rows
    assert n_obj + n_keep == n_total           # match the removal state identically (counts verified)
    print(f"[g5_probe] rows: total {n_total}, object (label {a.obj_label}) {n_obj}, removal state {n_keep}")

    train = list(scene.getTrainCameras())
    by_name = {c.image_name: c for c in train}

    def photo_mask(name):
        p = os.path.join(a.masks, f"{name}.npy")
        if not os.path.exists(p):
            raise SystemExit(f"[g5_probe] {p} missing: every entry/source/key camera needs its sam2 mask "
                             f"(file-per-image (C, H, W) .npy, channel 1 = object)")
        m = torch.from_numpy(np.load(p)[1] > 0)      # channel 0 background / channel 1 object
        return m

    def pick(sub, what):
        hits = [c for c in train if sub in c.image_name]
        if len(hits) != 1:
            raise SystemExit(f"[g5_probe] --{what} {sub!r} matches {[c.image_name for c in hits] or 'nothing'} "
                             f"among the training cameras: need exactly one")
        return hits[0]

    @torch.no_grad()
    def renders(cam):
        full = vg.render_geom(cam, g, pipe)
        rm = vg.render_geom(cam, g, pipe, mask=keep_rows)
        obj = vg.render_geom(cam, g, pipe, mask=obj_rows)
        return full, rm, obj

    # ---- key view: --key, or 3 candidates by sam2 area (spread apart), chosen by RENDERED silhouette size
    areas = {c.image_name: float(photo_mask(c.image_name).float().mean()) for c in train}
    if a.key:
        key_cam = pick(a.key, "key")
        key_choice = {"mode": "flag", "key": key_cam.image_name}
    else:
        ranked = sorted(range(len(train)), key=lambda i: -areas[train[i].image_name])
        cand = []
        for i in ranked:                        # the 3 largest-silhouette photos, >= 10 apart in the camera list
            if all(abs(i - j) >= 10 for j in cand):
                cand.append(i)
            if len(cand) == 3:
                break
        sizes, tiles = [], []
        for i in cand:
            with torch.no_grad():
                A = vg.render_geom(train[i], g, pipe, mask=obj_rows)["A"]
                tiles.append(img_tile(vg.render_geom(train[i], g, pipe)["rgb"]))
            sizes.append(int((A >= 0.5).sum()))
        best = cand[int(np.argmax(sizes))]
        key_cam = train[best]
        s1.save_grid(os.path.join(out, "grid_candidates.jpg"), [("G0 render", tiles)],
                     [f"{train[i].image_name}: object {sz} px{' <- CHOSEN' if i == best else ''}"
                      for i, sz in zip(cand, sizes)], 360,
                     header="G5 probe key-view choice (replies 45-47): 3 largest-silhouette candidates, the one "
                             "with the largest RENDERED bulldozer silhouette wins")
        key_choice = {"mode": "auto3", "candidates": {train[i].image_name: sz for i, sz in zip(cand, sizes)},
                      "key": key_cam.image_name}
        print(f"[g5_probe] key view AUTO-CHOSEN: {key_cam.image_name} (largest rendered silhouette of "
              f"{key_choice['candidates']}; grid_candidates.jpg documents the choice)")
    H, W = int(key_cam.image_height), int(key_cam.image_width)
    key_mask = photo_mask(key_cam.image_name)
    if tuple(key_mask.shape) != (H, W):
        raise SystemExit(f"[g5_probe] sam2 mask {tuple(key_mask.shape)} vs camera {(H, W)} size mismatch at "
                         f"{key_cam.image_name}: the masks must be at the training resolution")

    # ---- key renders + label verification (label --obj_label must BE the photographed object)
    full, rm, obj = renders(key_cam)
    sil = obj["A"] >= 0.5
    inter = (sil & key_mask.cuda()).sum().float()
    iou = float(inter / (sil | key_mask.cuda()).sum().clamp_min(1))
    if iou < 0.2:
        raise SystemExit(f"[g5_probe] label {a.obj_label}'s rendered silhouette vs the sam2 photo mask at "
                         f"{key_cam.image_name}: IoU {iou:.3f} < 0.2 — label {a.obj_label} is NOT the photographed "
                         f"object; check labels.pt / --obj_label")
    print(f"[g5_probe] label {a.obj_label} verified against the photo mask (IoU {iou:.3f} at {key_cam.image_name})")

    sil_c = sil.cpu()
    hole, residue = build_hole(sil_c, rm["rgb"].cpu(), a.hole_dilate, a.residue_mode, a.residue_dilate)
    print(f"[g5_probe] RESIDUE CHOICE: mode {a.residue_mode!r} "
          f"({'silhouette lower half dilated %d px' % a.residue_dilate if a.residue_mode == 'lower' else 'ring-median colour outliers'}) "
          f"— perfect residue detection is NOT required for the probe (HANDOFF_INPAINT section 7.2)")
    sil_share, hole_share = float(sil_c.float().mean()), float(hole.float().mean())
    if not 0.01 <= hole_share <= 0.6:
        raise SystemExit(f"[g5_probe] hole share {hole_share:.3f} outside [0.01, 0.6]: silhouette {sil_share:.3f} "
                         f"(the known kitchen silhouette is ~0.134) — wrong view or broken mask")

    # ---- observed-background lobe on the FULL G0 model (HANDOFF_INPAINT section 1.3, CRITICAL: occlusion by the
    # object is respected only when the pass renders G0 WITH the object)
    idx = np.unique(np.linspace(0, len(train) - 1, min(a.n_entries, len(train))).round().astype(int))
    entries = []
    for i in idx:
        c = train[int(i)]
        bg = ~vm.dilate(photo_mask(c.image_name), a.bg_erode)   # background eroded 4 px = NOT dilate(object, 4)
        entries.append({"cam": c, "mask": bg.float(), "target": None, "name": c.image_name})
    print(f"[g5_probe] observed-background pass: {len(entries)} cameras x full G0 ({n_total} rows)")
    acc = el.accumulate_edit_masses(g, entries, pipe)
    st = el.lobe_stats(acc["W"], g._xyz.detach().cpu(), acc["centres"])     # q 0.9, rho_min 0.5, min_px 1
    observed = st["wsum"] >= 1.0
    # the lobe dict render_maps expects; cls: observed rows count as "edited" (E) so e = observed fraction and
    # s = directionally-confident observed fraction — the G5 reading of the s/e maps (background evidence, not edits)
    lobe = {"mu": st["mu"], "rho": st["rho"], "theta": st["theta"], "wsum": st["wsum"], "ok": st["ok"],
            "res": torch.zeros(n_total), "cls": torch.where(observed, torch.tensor(el.E_CLS, dtype=torch.int8),
                                                            torch.tensor(el.R_CLS, dtype=torch.int8)),
            "margin_deg": el.MARGIN_DEG}
    rm_render = lambda cam, gg, pp, **kw: vg.render_geom(cam, gg, pp, mask=keep_rows, **kw)  # noqa: E731
    maps = el.render_maps(key_cam, g, pipe, lobe, render=rm_render)   # maps AT the key view ON the removal state
    s_map, e_map = maps["s"].cpu(), maps["e"].cpu()

    # ---- warp sources: photos that see the table area, 8-50 deg from the key about the object centre
    obj_centre = g._xyz.detach()[obj_rows].mean(0).cpu()
    key_view = vg.View.from_camera(key_cam, device="cuda")
    key_dir = torch.nn.functional.normalize((key_view.centre.cpu() - obj_centre).reshape(1, 3), dim=-1)[0]
    cand = []
    for c in train:
        if c.image_name == key_cam.image_name or areas[c.image_name] < 0.01:
            continue                                   # must clearly see the object/table area
        ang = obj_angle(vg.View.from_camera(c).centre, obj_centre, key_dir)
        if a.src_min_deg <= ang <= a.src_max_deg:
            cand.append((ang, c))
    cand.sort(key=lambda t: t[0])
    if len(cand) < 2:
        raise SystemExit(f"[g5_probe] only {len(cand)} warp-source candidates in [{a.src_min_deg}, "
                         f"{a.src_max_deg}] deg: cannot reproject observed background")
    src_cams = [c for _, c in cand[:a.n_sources]]
    print(f"[g5_probe] warp sources (angle-ranked): "
          f"{[(c.image_name, round(ang, 1)) for ang, c in cand[:a.n_sources]]}")
    sources = []
    for c in src_cams:
        with torch.no_grad():
            d0 = vg.render_geom(c, g, pipe)["D"]       # G0 depth at the source view
        valid_src = (~vm.dilate(photo_mask(c.image_name), a.bg_erode)).cuda()
        sources.append({"rgb": c.original_image[:3].float().cuda(), "D": d0, "view": vg.View.from_camera(c, "cuda"),
                        "valid": valid_src, "name": c.image_name})
    with torch.no_grad():
        warp_rgb, warp_valid, src_idx, winfo = vm.warp_multi(sources, rm["D"], rm["A"], key_view,
                                                             z_tol_rel=Z_TOL_REL, **WARP)
    warp_rgb, warp_valid, src_idx = warp_rgb.cpu(), warp_valid.cpu(), src_idx.cpu()

    # ---- K-obs / G / keep_rgb
    kobs = kobs_mask(hole, s_map, warp_valid, residue, a.g5_s_hi)
    g_mask = hole & ~kobs
    ring = vm.dilate(hole, RING_PX) & ~hole
    keep_rgb = rm["rgb"].cpu().clone()
    keep_rgb = torch.where(kobs[None], warp_rgb.float(), keep_rgb)
    kobs_share = float(kobs.float().sum() / hole.float().sum().clamp_min(1))
    if kobs_share == 0.0:
        print("[g5_probe] LOUD WARNING: K-obs is EMPTY — no hole pixel passed s >= "
              f"{a.g5_s_hi} AND warp validity; the whole hole goes to the generator (check grid_evidence.jpg)")
    print(f"[g5_probe] shares: silhouette {sil_share:.3f}, hole {hole_share:.3f}, K-obs {kobs_share:.3f} of the "
          f"hole, G {1 - kobs_share:.3f} of the hole")

    # ---- reference view (the DEVIATION documented in the module docstring: removal render, no object-free photo)
    if a.ref:
        ref_cam = pick(a.ref, "ref")
        ref_choice = {"mode": "flag", "ref": ref_cam.image_name}
    else:
        key_area = areas[key_cam.image_name]
        cands = []
        for c in train:
            if c.image_name == key_cam.image_name or areas[c.image_name] > key_area / 3 or areas[c.image_name] == 0:
                continue                               # small hole, but the object (hence the table) in frame
            ang = obj_angle(vg.View.from_camera(c).centre, obj_centre, key_dir)
            if ang >= 10.0:
                cands.append((ang, c))
        if not cands:
            raise SystemExit("[g5_probe] no reference candidate (object area <= key/3, >= 10 deg away): pass --ref")
        cands.sort(key=lambda t: t[0])
        ref_cam = cands[0][1]
        ref_choice = {"mode": "auto", "ref": ref_cam.image_name, "angle_deg": round(cands[0][0], 1),
                      "object_area": areas[ref_cam.image_name], "key_object_area": key_area}
        print(f"[g5_probe] reference view AUTO-CHOSEN: {ref_cam.image_name} (object area "
              f"{areas[ref_cam.image_name]:.4f} <= key/3, {cands[0][0]:.1f} deg from the key) — DEVIATION: the "
              f"reference is the REMOVAL RENDER there (every kitchen photo contains the bulldozer; HANDOFF "
              f"section 1.5's object-free real photo does not exist)")
    with torch.no_grad():
        ref_rgb = vg.render_geom(ref_cam, g, pipe, mask=keep_rows)["rgb"].cpu()

    # ---- outputs
    key_photo = key_cam.original_image[:3].float().cpu()
    s2.save_png(os.path.join(out, "key_photo.png"), key_photo)
    s2.save_png(os.path.join(out, "g0_render.png"), full["rgb"].cpu())
    s2.save_png(os.path.join(out, "removal_render.png"), rm["rgb"].cpu())
    s2.save_png(os.path.join(out, "keep_rgb.png"), keep_rgb)
    s2.save_png(os.path.join(out, "reference.png"), ref_rgb)
    s2.save_png(os.path.join(out, "cls.png"), cls_image(kobs, g_mask, ring))
    for name, m in (("hole", hole), ("kobs", kobs), ("g_mask", g_mask), ("residue", residue),
                    ("silhouette", sil_c), ("warp_valid", warp_valid)):
        s2.save_mask(os.path.join(out, f"{name}.png"), m)
    s2.save_png(os.path.join(out, "s_map.png"), s_map.expand(3, -1, -1))
    s2.save_png(os.path.join(out, "e_map.png"), e_map.expand(3, -1, -1))
    s1.save_grid(os.path.join(out, "grid_prep.jpg"),
                 [("key view", [img_tile(key_photo), img_tile(full["rgb"]), img_tile(rm["rgb"]), mask_tile(hole),
                                mask_tile(kobs), img_tile(keep_rgb)])],
                 ["key photo (original)", "G0 render (with object)", "removal render (label split)",
                  f"hole (sil +{a.hole_dilate}px U residue[{a.residue_mode}])",
                  f"K-obs (s >= {a.g5_s_hi}, warp-valid)", "keep_rgb (K-obs warped photo colour)"], 360,
                 header=f"G5 probe prep (replies 45-47 / HANDOFF_INPAINT section 7): key {key_cam.image_name}, "
                        f"hole {hole_share:.1%} of the image, K-obs {kobs_share:.1%} of the hole — codes in "
                        f"GLOSSARY.md section 9")
    src_names = ", ".join(f"{i}={s['name']}" for i, s in enumerate(sources))
    s1.save_grid(os.path.join(out, "grid_evidence.jpg"),
                 [("key view", [map_tile(s_map), map_tile(e_map), mask_tile(warp_valid), src_tile(src_idx,
                                                                                                  len(sources))])],
                 [f"s map (trusted observed bg, bar {a.g5_s_hi})", "e map (observed-row blend fraction)",
                  "warp validity (some photo reprojects)", f"winning source ({src_names})"], 360,
                 header="G5 probe observed-background evidence (HANDOFF_INPAINT section 1.3): lobe on FULL G0, "
                        f"{len(entries)} background-masked cameras; maps rendered on the removal state; rho >= 0.5 "
                        "enforced per row inside the lobe")
    el.save_lobe(os.path.join(out, "lobe_g5.pt"), lobe, wsum_full=st["wsum"], entries=[e["name"] for e in entries],
                 model=model_dir, iteration=int(scene.loaded_iter), n_rows=n_total)
    s2.dump(os.path.join(out, "prep.json"), {
        "model": model_dir, "iteration": int(scene.loaded_iter), "W": W, "H": H,
        "key": key_cam.image_name, "key_choice": key_choice,
        "key_photo": os.path.join(out, "key_photo.png"), "reference": os.path.join(out, "reference.png"),
        "ref": ref_cam.image_name, "ref_choice": ref_choice,
        "ref_deviation": "reference = removal render at a small-hole nearby view (no object-free kitchen photo "
                         "exists; HANDOFF_INPAINT section 1.5 deviation, documented)",
        "obj_label": a.obj_label, "label_iou_vs_photo_mask": iou,
        "counts": {"total": n_total, "object": n_obj, "removal": n_keep},
        "masks_dir": os.path.abspath(a.masks), "entries": [e["name"] for e in entries],
        "sources": [s["name"] for s in sources],
        "flags": {"g5_s_hi": a.g5_s_hi, "hole_dilate": a.hole_dilate, "residue_mode": a.residue_mode,
                  "residue_dilate": a.residue_dilate, "bg_erode": a.bg_erode, "rho_min": 0.5,
                  "warp": WARP, "z_tol_rel": Z_TOL_REL},
        "shares": {"silhouette": sil_share, "hole": hole_share, "kobs_of_hole": kobs_share},
        "warp_info": {k: v for k, v in winfo.items() if not torch.is_tensor(v)}})
    print(f"[g5_probe] prep done -> {out} (grid_prep.jpg, grid_evidence.jpg); next: "
          f"python gaussian_wrapping/vse_g5_probe.py request --out {out}")


# ====================================================================== request (CPU)
def load_prep(out):
    p = os.path.join(out, "prep.json")
    if not os.path.exists(p):
        raise SystemExit(f"[g5_probe] {p} missing: run prep first (sbatch slurm/g5_probe.sh)")
    prep = json.load(open(p))
    for f in ("key_photo.png", "keep_rgb.png", "reference.png", "hole.png", "kobs.png", "g_mask.png"):
        if not os.path.exists(os.path.join(out, f)):
            raise SystemExit(f"[g5_probe] {os.path.join(out, f)} missing: prep did not finish — re-run it")
    return prep


def cmd_request(a):
    out = os.path.realpath(a.out)
    prep = load_prep(out)
    qdir = os.path.join(out, "qwen")
    os.makedirs(qdir, exist_ok=True)
    W, H = int(prep["W"]), int(prep["H"])
    keep_rgb = s2.load_img(os.path.join(out, "keep_rgb.png"))
    g_mask = s2.load_mask(os.path.join(out, "g_mask.png"))
    inp_b = os.path.join(qdir, "input_g5b.png")
    s2.save_png(inp_b, grey_fill(keep_rgb, g_mask))
    ref = os.path.join(out, "reference.png")
    for p in (prep["key_photo"], inp_b, ref):     # a black / constant image must never reach Qwen
        vm.check_live_image(s2.load_img(p), p)

    def write(form, image, prompt, use_ref=True):
        name = ARM_FILE[form]
        d = {"image": os.path.realpath(image), "out": os.path.join(qdir, name, "edit.png"),
             "done": os.path.join(qdir, name, "stats.json"), "width": W, "height": H,
             "seed": int(a.seed), "prompt": prompt,
             # reply 52: G5-A2 runs WITHOUT a reference - a cross-view reference invites copying that view
             **({"reference": os.path.realpath(ref), "reference_sha256": sha256_file(ref)} if use_ref
                else {"reference": ""})}
        rq = os.path.join(qdir, f"{name}_request.json")
        # identity guard (mirror of vse_qwen_probe / vse_s3's k1_repaint guard): cmd_qwen resumes on the done file,
        # so outputs generated under ANOTHER request are deleted and re-requested, never silently reused.
        old = None
        if os.path.exists(rq):
            try:
                old = json.load(open(rq))
            except Exception:
                old = None
        new = vm.write_request(rq, "qwen", d)
        if old != new:
            stale = [p for p in (d["done"], d["out"], os.path.splitext(d["out"])[0] + "_grid.jpg")
                     if os.path.exists(p)]
            for p in stale:
                os.remove(p)
            if stale:
                print(f"[g5_probe] {form}: the request changed -> deleted stale output(s) {stale} (an edit of the "
                      f"OLD request must never pass for the new treatment; re-run slurm/qwen_probe.sh)")
        return new

    specs = {}
    for form, image, prompt, use_ref in (("G5-A", prep["key_photo"], PROMPT_A, True),
                                         ("G5-B", inp_b, PROMPT_B, True),
                                         ("G5-A2", prep["key_photo"], PROMPT_A2, False)):
        d = write(form, image, prompt, use_ref)
        specs[form] = {"prompt": d["prompt"], "seed": d["seed"], "image": d["image"],
                       "reference": d.get("reference", "")}
    s2.dump(os.path.join(qdir, "probe.json"),
            {"forms": list(FORMS), "seed": int(a.seed), "reference": os.path.realpath(ref),
             "ref_deviation": prep["ref_deviation"], "arm_specs": specs})
    print(f"[g5_probe] 2 request(s) in {qdir} (G5-A: original photo + removal instruction; G5-B: keep_rgb + grey "
          f"hole + complete); reference = the removal render at {prep['ref']} (role-stated, DEVIATION documented "
          f"in prep.json). Run them with:\n"
          f"  sbatch --export=ALL,RUN={out},OUT={qdir} slurm/qwen_probe.sh")


# ====================================================================== compose (CPU)
def cmd_compose(a):
    out = os.path.realpath(a.out)
    prep = load_prep(out)
    qdir = os.path.join(out, "qwen")
    pj = os.path.join(qdir, "probe.json")
    if not os.path.exists(pj):
        raise SystemExit(f"[g5_probe] {pj} missing: run `vse_g5_probe.py request` first")
    probe = json.load(open(pj))
    keep_rgb = s2.load_img(os.path.join(out, "keep_rgb.png"))
    g_mask = s2.load_mask(os.path.join(out, "g_mask.png"))
    hole = s2.load_mask(os.path.join(out, "hole.png"))
    K = ~g_mask                                  # keep = everything that is not generated
    cdir = os.path.join(out, "compose")
    os.makedirs(cdir, exist_ok=True)
    comps, mets = {}, {"advisory": "seam_score = gradient energy on the K/G boundary band vs keep_rgb; ADVISORY "
                                   "only — the judging is visual (the user's standing rule)", "forms": {}}
    for form in probe["forms"]:
        name = ARM_FILE[form]
        ep = os.path.join(qdir, name, "edit.png")
        sp = os.path.join(qdir, name, "stats.json")
        if not (os.path.exists(ep) and os.path.exists(sp)):
            raise SystemExit(f"[g5_probe] {form}: {ep if not os.path.exists(ep) else sp} missing — run the Qwen "
                             f"job first: sbatch --export=ALL,RUN={out},OUT={qdir} slurm/qwen_probe.sh")
        st = json.load(open(sp))
        spec = probe["arm_specs"][form]
        bad = {k: {"ran": st.get(k), "probe": spec[k]} for k in ("prompt", "seed") if st.get(k) != spec[k]}
        if bad:                                  # identity guard, as vse_qwen_probe.cmd_grid
            raise SystemExit(f"[g5_probe] {form}: {sp} was generated under ANOTHER request than probe.json "
                             f"describes ({bad}) — re-run `vse_g5_probe.py request` (it deletes stale outputs) and "
                             f"resubmit slurm/qwen_probe.sh before composing")
        edit = s2.load_img(ep, (int(prep["W"]), int(prep["H"])))
        # reply 52 GATES, before compositing (reused ideas from the k1 same-view gate; local edge-corr via
        # vm.edge_map since vse_s3 is deliberately not imported):
        # (a) SAME-VIEW: edge corr(edit, key photo) OUTSIDE the hole >= 0.5 x corr(removal render, key photo)
        #     outside the hole (the in-probe reference pair: the removal render IS the same view by construction);
        # (b) K-OBS AGREEMENT: PSNR inside K-obs between the edit and keep_rgb (reported; strong disagreement
        #     means a staircase on compositing).
        outside = ~hole
        def _ecorr(x, y, m):
            ex, ey = vm.edge_map(x.float().cpu()), vm.edge_map(y.float().cpu())
            mm = m.cpu()
            return float((ex * ey)[..., mm].mean()) if mm.any() else 0.0
        key_img = s2.load_img(prep["key_photo"])
        sv = _ecorr(edit, key_img, outside)
        sv_ref = _ecorr(s2.load_img(os.path.join(out, "removal_render.png")), key_img, outside)
        kobs = s2.load_mask(os.path.join(out, "kobs.png"))
        agree = vm.psnr_on(edit, keep_rgb, kobs) if bool(kobs.any()) else None
        gate_ok = sv >= 0.5 * sv_ref
        gate = {"same_view_corr": sv, "same_view_ref": sv_ref, "ratio": sv / max(sv_ref, 1e-9),
                "bar": 0.5, "pass": bool(gate_ok), "kobs_agreement_psnr": agree}
        if not gate_ok:
            print(f"[g5_probe] {form}: SAME-VIEW GATE FAIL (corr {sv:.3f} < 0.5 x {sv_ref:.3f}) — the output is "
                  f"likely ANOTHER viewpoint (reply 52 / the G3 attempt-1 failure mode); composite built for the "
                  f"grid but marked GATE-FAIL")
        comp, hard, band = band_blend(edit, keep_rgb, K, a.band_px)
        cp = os.path.join(cdir, f"comp_{name}.png")
        s2.save_png(cp, comp)
        comps[form] = comp
        mets["forms"][form] = {"seam_score": cmet.seam_score(comp, keep_rgb, g_mask),
                               "g_px": int(g_mask.sum()), "band_px_width": int(a.band_px),
                               "hard_k_bitexact": bool(torch.equal(comp[:, hard], keep_rgb[:, hard])),
                               "gate": gate}
        if form == "G5-A2" and gate_ok:
            # reply 52: the K-obs-FREE variant — the WHOLE hole from Qwen (keep only outside the hole), to see
            # whether the observed band helps or creates a seam
            comp_f, hard_f, _ = band_blend(edit, keep_rgb, outside, a.band_px)
            s2.save_png(os.path.join(cdir, "comp_qg5a2_free.png"), comp_f)
            comps["G5-A2-free"] = comp_f
            mets["forms"]["G5-A2-free"] = {"seam_score": cmet.seam_score(comp_f, keep_rgb, hole),
                                           "note": "whole hole from Qwen (no K-obs)"}
        print(f"[g5_probe] {form}: seam {mets['forms'][form]['seam_score']} gate "
              f"{'PASS' if gate_ok else 'FAIL'} ratio {gate['ratio']:.2f} kobs_psnr {agree} -> {cp}")
    key_photo = s2.load_img(prep["key_photo"])
    ref = s2.load_img(prep["reference"])
    cols = [("key photo (original)", key_photo), ("keep_rgb (K-obs + removal render)", keep_rgb)]
    for f_ in probe["forms"]:
        if f_ in comps:
            gt = mets["forms"][f_].get("gate", {})
            t = TITLES[f_] + ("" if gt.get("pass", True) else " [SAME-VIEW GATE FAIL]")
            cols.append((t, comps[f_]))
    if "G5-A2-free" in comps:
        cols.append(("G5-A' K-obs-FREE (whole hole from Qwen)", comps["G5-A2-free"]))
    cols.append((f"reference ({prep['ref']}, removal render; A' ran WITHOUT it)", ref))
    tiles = [img_tile(t) for _, t in cols]
    box = crop_box(hole, W=int(prep["W"]), H=int(prep["H"]))
    crops = [t.crop(box) for t in tiles]
    s1.save_grid(os.path.join(cdir, "grid_g5probe.jpg"), [("full frame", tiles), ("hole crop (native res)", crops)],
                 [t for t, _ in cols], a.grid_width,
                 header=f"G5 probe A/B (replies 45-47 / HANDOFF_INPAINT sections 1.5 + 7): key-only, no fit; K "
                        f"bit-exact, {a.band_px} px band; judge VISUALLY — numbers advisory (metrics.json)")
    s2.dump(os.path.join(cdir, "metrics.json"), mets)
    print(f"[g5_probe] grid -> {os.path.join(cdir, 'grid_g5probe.jpg')}")
    return mets


# ====================================================================== arc+fit SMOKE (reply 53)
# The G5 arc+fit smoke (analyst reply 53; GLOSSARY.md section 9 "G5 smoke"): after the key-only probe validated
# G5-A' (section 7b of HANDOFF_INPAINT), test the 3D half — seeds on the fitted support plane, one VACE arc about
# the key composite, and an s1.fit under the G2/G3 FV edit form with hole-masked removal-state replay.
#   smoke_prep (GPU)  support plane from the D0 ring around the hole + plane-depth seeds in G (must-have 1);
#                     the 41-frame arc (mcp.arc_frames, pivot ON the table plane), per-frame keep rule
#                     (K = K-obs reprojection UNION the A' composite reprojection, source angle <= trust_deg;
#                     G = the rest of the hole), the VACE pixels request (mask = G only, hole depth = removal D
#                     with the plane depth in the hole), cls maps for --pin_cells group (must-have 2).
#   smoke_fit  (GPU)  same-view gate on every VACE frame (edge corr vs the frame's keep base, bar 0.5x the base's
#                     self-corr; failing frames DROPPED loudly), then s1.fit on the removal-state rows + the plane
#                     seeds (newborns: born_it 0, ungated/full-step) with groups key/current/replay/k_obs_hold
#                     (hold ~0.05, the night's rule, HANDOFF_INPAINT section 9) and the FV edit-form flags
#                     (must-haves 1-4). Replay W = 0 inside every replay camera's hole silhouette + 8 px, ASSERTED.
#   smoke_eval (GPU)  >= 8 views 0-180 deg incl. 2 far views; PSNR outside the hole; the table-plane floater count
#                     (simplified union veto); K-obs PSNR vs the real photos; smoke.json pass/fail (must-have 5).
# DOCUMENTED SIMPLIFICATIONS (the analyst accepts "plumbing validated through step X"):
#   - per-frame K-obs = the reprojection of the KEY's keep_rgb on its K-obs pixels (whose colours ARE the warped
#     photos), not a fresh per-frame lobe render — one warp from the key instead of 41 lobe passes;
#   - per-frame hole = dilate(rendered object silhouette, hole_dilate) UNION the key hole's table-plane footprint
#     projected into the frame (covers the residue region without a per-frame residue estimate);
#   - request width/height = training size floored to /16 (VACE needs multiples of 16); the files stay full-res,
#     vace_edit.pixel_inputs resizes, smoke_fit resizes the outputs back;
#   - no L_d on the seeds in the smoke fit (the trust box + plane seeding carry the geometry);
#   - the (a)-(e) letters of smoke.json are this module's mapping of reply 53's five must-haves (stated in-file).
# NEVER MoGe on generated pixels (the V6 trap): every generated depth here is the fitted support plane.

PROMPT_ARC = ("A wooden kitchen table scene seen from a slowly moving camera. Continue the pink placemat, the grey "
              "striped table runner and the wooden table smoothly where the masked region is; no new objects, "
              "keep everything else exactly as the frames show it.")
SMOKE = "smoke"                      # <out>/smoke/: the arc+fit smoke's own subtree (never touches the key probe's)
TRUST_DEG = 60.0                     # the new-key trust pattern: composite reprojection only within this angle
GATE_BAR = 0.5                       # same-view gate: edge corr >= bar x the keep base's self-corr (section 7b rule)


# ---------------------------------------------------------------- pure helpers (CPU, unit-tested; reply 53)
def fit_plane(pts, thresh, iters=200, seed=0, ref=None):
    """Support plane n.x = d from ring points (reply 53 must-have 1): RANSAC (3-point samples, inliers within
    `thresh`) + a least-squares refit (SVD) on the inliers. ref: a point forced onto the POSITIVE side (the key
    camera centre -> "above the table" is n.x > d). pts (M, 3) float -> (n (3,), d float, inliers (M,) bool)."""
    pts = pts.detach().float().cpu()
    M = pts.shape[0]
    if M < 3:
        raise SystemExit(f"[g5_smoke] plane fit: only {M} ring points (need >= 3) — hole ring empty / depths dead")
    gen = torch.Generator().manual_seed(seed)
    best_n, best_d, best_inl = None, None, torch.zeros(M, dtype=torch.bool)
    for _ in range(int(iters)):
        p = pts[torch.randint(0, M, (3,), generator=gen)]
        n = torch.cross(p[1] - p[0], p[2] - p[0], dim=0)
        nn = float(n.norm())
        if nn < 1e-9:
            continue
        n = n / nn
        d = float((n * p[0]).sum())
        inl = (pts @ n - d).abs() < float(thresh)
        if int(inl.sum()) > int(best_inl.sum()):
            best_n, best_d, best_inl = n, d, inl
    if best_n is None or int(best_inl.sum()) < 3:
        raise SystemExit("[g5_smoke] plane fit: RANSAC found no plane (degenerate ring points)")
    q = pts[best_inl]
    c = q.mean(0)
    _, _, V = torch.linalg.svd(q - c, full_matrices=False)       # least-squares refit on the inliers
    n = V[-1] / V[-1].norm()
    d = float((n * c).sum())
    inl = (pts @ n - d).abs() < float(thresh)
    if ref is not None and float(torch.as_tensor(ref).float().flatten()[:3].to(n.device) @ n) - d < 0:
        n, d = -n, -d
    return n, d, inl


def plane_ray_depth(origin, dirs, n, d):
    """Depth t per ray so that (origin + t dir) lies on the plane n.x = d: t = (d - n.origin) / (n.dir); rays
    parallel to the plane or hitting it behind the camera get 0. dirs: (..., 3) rays scaled so t IS the camera
    z-depth when dir = point_at_depth_1 - origin (vse_geom.backproject of a depth-1 image)."""
    n = torch.as_tensor(n).float().to(dirs.device if torch.is_tensor(dirs) else "cpu")
    dn = (dirs * n).sum(-1)
    t = (float(d) - (torch.as_tensor(origin).float().to(n.device) * n).sum()) / torch.where(dn.abs() < 1e-9,
                                                                                            torch.full_like(dn, 1e-9),
                                                                                            dn)
    return torch.where((dn.abs() < 1e-9) | (t <= 0), torch.zeros_like(t), t)


def plane_seeds(origin, dirs, n, d, mask, rgb, stride=2, fx=1000.0):
    """Reply 53 must-have 1: seeds at the SUPPORT-PLANE depth on every `stride`-th G pixel — the hole is empty
    space (hollowed, alpha 2e-7), densification cannot grow into nothing, and MoGe must NEVER run on generated
    pixels (the V6 trap), so the plane IS the depth. dirs (H, W, 3) = point_at_depth_1 - origin per pixel;
    rgb (3, H, W) = the A' key composite (the seed colours). Mirrors vg.seed_points' outputs: {"xyz", "rgb",
    "spacing" = t x stride / fx} for s1.fresh_model(seed=...) -> newborns (born_it 0, ungated under the FV bundle,
    opacity --seed_opacity 0.5, scale --seed_scale 0.6 x spacing — the S2/S3 seeding parameters)."""
    m = mask.bool().clone()
    sub = torch.zeros_like(m)
    sub[::int(stride), ::int(stride)] = True
    m &= sub
    t = plane_ray_depth(origin, dirs, n, d)
    m &= t > 0
    if not bool(m.any()):
        return None, 0
    o = torch.as_tensor(origin).float().to(dirs.device)
    xyz = o + t[m][:, None] * dirs[m]
    col = rgb.float().to(dirs.device)[:, m].T.clamp(0, 1)
    spacing = t[m] * float(stride) / float(fx)
    return {"xyz": xyz.cpu(), "rgb": col.cpu(), "spacing": spacing.cpu()}, int(m.sum())


def frame_keep(hole_f, kobs_valid, key_valid, ring_px=RING_PX):
    """Reply 53 must-have 2, the per-frame keep rule: outside the hole the removal-state render is truth; inside
    the hole K = the K-obs reprojection at that frame UNION the A' key-composite reprojection (both validity maps),
    G = the rest. cls per the vace_probe contract (0 = K, 1 = B ring, 2 = G) for --pin_cells group / --mask_mode
    group. -> (K_in (hole K), G, cls int8)."""
    hole_f = hole_f.bool()
    K_in = hole_f & (kobs_valid.bool() | key_valid.bool())
    G = hole_f & ~K_in
    cls = torch.zeros(hole_f.shape, dtype=torch.int8)
    cls[vm.dilate(G, int(ring_px)) & ~G] = 1
    cls[G] = 2
    return K_in, G, cls


def replay_weight(sil, grow=8):
    """Reply 53 must-have 3: the replay target's W map — 0 inside the replay camera's hole silhouette grown
    `grow` px (otherwise replay pins the hole as empty/see-through; HANDOFF_INPAINT section 1.7), 1 elsewhere."""
    return (~vm.dilate(sil.bool(), int(grow))).float()


def assert_replay_masked(W, sil, grow=8, name=""):
    """LOUD assert (reply 53 must-have 3): the replay W must sum to 0 inside the hole silhouette (+grow px)."""
    bad = float(W.float()[vm.dilate(sil.bool(), int(grow))].sum())
    if bad != 0.0:
        raise SystemExit(f"[g5_smoke] replay target {name!r}: W sums to {bad} inside the hole silhouette "
                         f"(+{grow} px) — replay would pin the hole as empty; refusing")
    return True


def ecorr(x, y, m):
    """Edge correlation on mask m (the compose gate's _ecorr, module-level for the arc gate; vm.edge_map because
    vse_s3 is deliberately not imported — the probe's standing rule)."""
    ex, ey = vm.edge_map(x.float().cpu()), vm.edge_map(y.float().cpu())
    mm = m.cpu().bool()
    return float((ex * ey)[..., mm].mean()) if bool(mm.any()) else 0.0


def gate_frames(ratios, bar=GATE_BAR, always=(0,)):
    """Reply 53 must-have 2, the per-frame same-view gate's drop logic: frame k is kept when its edge-corr ratio
    (corr(VACE out, keep base) / corr(keep base, keep base), both outside the hole) >= bar; frames in `always`
    (the key slot) are always kept. -> (kept, dropped) sorted index lists."""
    kept, dropped = [], []
    for k in sorted(ratios):
        (kept if k in always or ratios[k] >= float(bar) else dropped).append(k)
    return kept, dropped


def w2c_of(cam):
    """OpenCV w2c of a GW Camera (cam.R is the c2w rotation, cam.T the w2c translation; vse_geom.View)."""
    w2c = np.eye(4)
    w2c[:3, :3] = np.asarray(cam.R).T
    w2c[:3, 3] = np.asarray(cam.T)
    return w2c


def load_smoke_prep(out):
    p = os.path.join(out, SMOKE, "smoke_prep.json")
    if not os.path.exists(p):
        raise SystemExit(f"[g5_smoke] {p} missing: run smoke_prep first "
                         f"(sbatch --export=ALL,STAGE=smoke_prep slurm/g5_probe.sh)")
    return json.load(open(p))


# ---------------------------------------------------------------- smoke_prep (GPU)
def cmd_smoke_prep(rest):
    if not torch.cuda.is_available():
        raise SystemExit("[g5_smoke] smoke_prep needs a GPU (removal/arc renders + warps); the login node has "
                         "none — submit: sbatch --export=ALL,STAGE=smoke_prep slurm/g5_probe.sh")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import load_model, parse_args
    from beags import vse_geom as vg
    import make_camera_path as mcp

    def add_args(p):
        p.add_argument("--out", default=DEFAULT_OUT)
        p.add_argument("--masks", default=DEFAULT_MASKS)
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--arc_frames", type=int, default=41, help="4k+1 (VACE); ~41 is fine for the smoke")
        p.add_argument("--az_deg", type=float, default=25.0, help="arc azimuth at the last frame (the H+ arc)")
        p.add_argument("--el_deg", type=float, default=3.75)
        p.add_argument("--radius_scale", type=float, default=1.0625)
        p.add_argument("--ring_lo", type=int, default=8, help="plane ring inner dilation (px)")
        p.add_argument("--ring_hi", type=int, default=40, help="plane ring outer dilation (px)")
        p.add_argument("--plane_rel", type=float, default=0.02, help="RANSAC inlier bar x median ring depth")
        p.add_argument("--trust_deg", type=float, default=TRUST_DEG)
        p.add_argument("--hole_dilate", type=int, default=8)
        p.add_argument("--g5_seed_stride", type=int, default=2, help="seed every n-th G pixel (S2/S3 stride)")
        p.add_argument("--bg_erode", type=int, default=4)

    dataset, pipe, opt, a = parse_args("G5 arc+fit smoke: prep (reply 53)", add_args)
    if (a.arc_frames - 1) % 4:
        raise SystemExit(f"[g5_smoke] --arc_frames {a.arc_frames}: VACE needs 4k+1")
    out = os.path.realpath(a.out)
    prep = load_prep(out)
    comp_p = os.path.join(out, "compose", "comp_qg5a2.png")
    met_p = os.path.join(out, "compose", "metrics.json")
    if not (os.path.exists(comp_p) and os.path.exists(met_p)):
        raise SystemExit(f"[g5_smoke] {comp_p} / metrics.json missing: the key composite is the arc's anchor — run "
                         f"the key probe chain first (prep/request/qwen/compose)")
    gate = json.load(open(met_p))["forms"].get("G5-A2", {}).get("gate", {})
    if not gate.get("pass", False):
        raise SystemExit(f"[g5_smoke] the A' key composite FAILED its same-view gate ({gate}) — an off-view key "
                         f"must never anchor the arc (section 7b rule); refusing")
    sdir = os.path.join(out, SMOKE)
    os.makedirs(sdir, exist_ok=True)

    scene, g = load_model(dataset, a.iteration, with_labels=True)
    labels = g.labels.reshape(-1)
    obj_rows = labels == a.obj_label
    keep_rows = ~obj_rows
    train = list(scene.getTrainCameras())
    key_hits = [c for c in train if c.image_name == prep["key"]]
    if len(key_hits) != 1:
        raise SystemExit(f"[g5_smoke] prep key {prep['key']!r} not a unique training camera")
    key_cam = key_hits[0]
    H, W = int(key_cam.image_height), int(key_cam.image_width)
    if (W, H) != (int(prep["W"]), int(prep["H"])):
        raise SystemExit(f"[g5_smoke] key camera {(W, H)} vs prep.json {(prep['W'], prep['H'])}: size mismatch")

    hole = s2.load_mask(os.path.join(out, "hole.png"))
    kobs = s2.load_mask(os.path.join(out, "kobs.png"))
    g_mask = s2.load_mask(os.path.join(out, "g_mask.png"))
    keep_rgb = s2.load_img(os.path.join(out, "keep_rgb.png"))
    comp = s2.load_img(comp_p)
    key_view = vg.View.from_camera(key_cam, "cuda")
    with torch.no_grad():
        rm = vg.render_geom(key_cam, g, pipe, mask=keep_rows)
    D_rm = rm["D"]

    # ---- support plane from the D0 ring around the hole (reply 53 must-have 1)
    ring = (vm.dilate(hole, a.ring_hi) & ~vm.dilate(hole, a.ring_lo)).cuda() & (D_rm > 0)
    pts, _, _ = vg.backproject(key_view, torch.where(ring, D_rm, torch.zeros_like(D_rm)))
    med = float(D_rm[ring].median())
    n, d, inl = fit_plane(pts, thresh=a.plane_rel * med, ref=key_view.centre)
    inl_share = float(inl.float().mean())
    print(f"[g5_smoke] support plane: n {n.tolist()}, d {d:.4f}, {int(inl.sum())}/{pts.shape[0]} ring inliers "
          f"({inl_share:.2f}) at |r| < {a.plane_rel * med:.4f}; ring {int(ring.sum())} px, median depth {med:.3f}")
    if inl_share < 0.5:
        print(f"[g5_smoke] LOUD WARNING: plane inlier share {inl_share:.2f} < 0.5 — the ring is not one plane "
              f"(mats/clutter); the smoke continues but smoke.json will carry the number")

    # ---- plane-depth seeds in G, colours from the A' composite (NEVER MoGe on generated pixels)
    ones = torch.ones(H, W, device="cuda")
    x1, rows, cols = vg.backproject(key_view, ones)
    dirs = torch.zeros(H, W, 3, device="cuda")
    dirs[rows, cols] = x1 - key_view.centre.cuda()
    n_c = n.cuda()
    seeds, n_seeds = plane_seeds(key_view.centre.cuda(), dirs, n_c, d, g_mask.cuda(), comp.cuda(),
                                 stride=a.g5_seed_stride, fx=key_view.fx)
    if seeds is None:
        raise SystemExit("[g5_smoke] no seeds: the G region hit no plane ray — wrong plane orientation?")
    t_key = plane_ray_depth(key_view.centre.cuda(), dirs, n_c, d)
    torch.save({"xyz": seeds["xyz"], "rgb": seeds["rgb"], "spacing": seeds["spacing"],
                "plane_n": n, "plane_d": d, "stride": a.g5_seed_stride}, os.path.join(sdir, "seeds.pt"))
    print(f"[g5_smoke] {n_seeds} seeds at the plane depth (stride {a.g5_seed_stride}, colours = the A' composite; "
          f"opacity/scale come from --seed_opacity 0.5 / --seed_scale 0.6 at fit time — the S2/S3 parameters)")

    # hole depth at the key: removal D, the G region (and dead pixels inside the hole) at the plane depth
    hole_c, gm_c = hole.cuda(), g_mask.cuda()
    D_fill = torch.where((gm_c | ((D_rm <= 0) & hole_c)), t_key, D_rm)

    # ---- the arc about the key, pivot ON the table plane (mirror of the k1 arc pose construction)
    pivot_depth = float(t_key[H // 2, W // 2])
    if pivot_depth <= 0:
        pivot_depth = float(t_key[hole_c & (t_key > 0)].median())
    Rc2w = np.stack([np.asarray(c.R) for c in train])
    up = -Rc2w[:, :, 1].mean(0)
    up = up / np.linalg.norm(up)
    w2c_key = w2c_of(key_cam)
    frames, pivot, meta = mcp.arc_frames(w2c_key, pivot_depth, up, a.az_deg, a.el_deg, a.radius_scale, a.arc_frames)
    path = {"fovx": float(key_cam.FoVx), "fovy": float(key_cam.FoVy), "width": W, "height": H,
            "frames": [{"w2c": np.asarray(f).tolist(), **m} for f, m in zip(frames, meta)]}
    with open(os.path.join(sdir, "path.json"), "w") as f:
        json.dump(path, f)
    print(f"[g5_smoke] arc: {a.arc_frames} frames, az {a.az_deg} el {a.el_deg} r x{a.radius_scale}, pivot depth "
          f"{pivot_depth:.3f} (the key ray's table intersection)")

    # the key hole's table footprint in 3D (per-frame hole projection + the observed masks)
    hp = hole_c & (t_key > 0)
    hole_pts = (key_view.centre.cuda() + t_key[hp][:, None] * dirs[hp])[:: 4]

    def proj_mask(view, x, dil):
        col, row, z, inside = vg.project(view, x)
        m = torch.zeros(view.H, view.W, dtype=torch.bool, device=x.device)
        m[row[inside], col[inside]] = True
        return vm.dilate(m.cpu(), dil), (col, row, z, inside)

    # ---- observed masks of the k_obs_hold cameras (prep's warp sources = the hole-seeing photos)
    def photo_mask(name):
        p = os.path.join(a.masks, f"{name}.npy")
        if not os.path.exists(p):
            raise SystemExit(f"[g5_smoke] {p} missing (sam2 object mask)")
        return torch.from_numpy(np.load(p)[1] > 0)

    by_name = {c.image_name: c for c in train}
    odir = os.path.join(sdir, "obs_masks")
    os.makedirs(odir, exist_ok=True)
    obs_info = {}
    for nm in prep["sources"]:
        cam = by_name[nm]
        v = vg.View.from_camera(cam, "cuda")
        with torch.no_grad():
            D0s = vg.render_geom(cam, g, pipe)["D"]            # G0 WITH the object: occlusion respected (section 1.3)
        col, row, z, inside = vg.project(v, hole_pts)
        seen = inside.clone()
        dz = torch.zeros_like(z)
        dz[inside] = D0s[row[inside], col[inside]]
        seen &= (dz > 0) & ((z - dz).abs() <= 0.05 * z.clamp_min(1e-6))
        m = torch.zeros(v.H, v.W, dtype=torch.bool, device="cuda")
        m[row[seen], col[seen]] = True
        m = vm.dilate(m.cpu(), 2) & ~vm.dilate(photo_mask(nm), a.bg_erode)
        s2.save_mask(os.path.join(odir, f"{nm}.png"), m)
        obs_info[nm] = int(m.sum())
    print(f"[g5_smoke] observed masks (hole footprint seen unoccluded in G0, background only): {obs_info}")

    # ---- per-frame renders, keep rule, VACE inputs (must-have 2)
    dirs_out = {k: os.path.join(sdir, f"frames_{k}") for k in ("rgb", "mask", "cls", "depth", "hole")}
    for p in dirs_out.values():
        os.makedirs(p, exist_ok=True)
    fovx, fovy = float(key_cam.FoVx), float(key_cam.FoVy)
    src_kobs = {"rgb": keep_rgb.cuda(), "D": D_fill, "view": key_view, "valid": kobs.cuda(), "name": "key_kobs"}
    src_comp = {"rgb": comp.cuda(), "D": D_fill, "view": key_view, "valid": hole_c, "name": "key_comp"}
    pivot_t = torch.from_numpy(np.asarray(pivot)).float()
    u_key = torch.nn.functional.normalize(key_view.centre.cpu() - pivot_t, dim=0)
    stats, tiles = [], {"removal": [], "hole": [], "cls": [], "vace input rgb": []}
    for k in range(a.arc_frames):
        cam_k = key_cam if k == 0 else vg.make_camera(frames[k], fovx, fovy, W, H, f"g5arc/{k:02d}", 23000 + k)
        view_k = vg.View.from_camera(cam_k, "cuda")
        with torch.no_grad():
            rm_k = vg.render_geom(cam_k, g, pipe, mask=keep_rows)
            sil_k = (vg.render_geom(cam_k, g, pipe, mask=obj_rows)["A"] >= 0.5).cpu()
        ang = float(torch.rad2deg(torch.acos((torch.nn.functional.normalize(view_k.centre.cpu() - pivot_t, dim=0)
                                              * u_key).sum().clamp(-1, 1))))
        if k == 0:
            hole_k, G_k = hole, g_mask
            cls = torch.zeros(H, W, dtype=torch.int8)              # frame 0 = the composite, all K (pinned)
            rgb_k = comp
            D_k = D_fill
        else:
            foot, _ = proj_mask(view_k, hole_pts, 4)
            hole_k = vm.dilate(sil_k, a.hole_dilate) | foot
            with torch.no_grad():
                w1, v1, _, _ = vm.warp_multi([src_kobs], rm_k["D"], rm_k["A"], view_k, z_tol_rel=Z_TOL_REL, **WARP)
                if ang <= a.trust_deg:
                    w2, v2, _, _ = vm.warp_multi([src_comp], rm_k["D"], rm_k["A"], view_k, z_tol_rel=Z_TOL_REL,
                                                 **WARP)
                else:                                               # new-key trust: composite only within trust_deg
                    w2 = torch.zeros_like(w1)
                    v2 = torch.zeros_like(v1)
            K_in, G_k, cls = frame_keep(hole_k, v1.cpu(), v2.cpu())
            rgb_k = rm_k["rgb"].cpu().clone()
            use1 = (K_in.cuda() & v1)
            use2 = (K_in.cuda() & v2 & ~v1)
            rgb_k = torch.where(use1.cpu()[None], w1.float().cpu(), rgb_k)
            rgb_k = torch.where(use2.cpu()[None], w2.float().cpu(), rgb_k)
            ones_k = torch.ones(H, W, device="cuda")
            xk, rk, ck = vg.backproject(view_k, ones_k)
            dirs_k = torch.zeros(H, W, 3, device="cuda")
            dirs_k[rk, ck] = xk - view_k.centre.cuda()
            t_k = plane_ray_depth(view_k.centre.cuda(), dirs_k, n_c, d)
            D_k = torch.where(G_k.cuda() | ((rm_k["D"] <= 0) & hole_k.cuda()), t_k, rm_k["D"])
        s2.save_png(os.path.join(dirs_out["rgb"], f"{k:05d}.png"), rgb_k)
        s2.save_mask(os.path.join(dirs_out["mask"], f"{k:05d}.png"), G_k)   # white = generate = G ONLY (must-have 2)
        Image.fromarray(cls.numpy().astype(np.uint8), mode="L").save(os.path.join(dirs_out["cls"], f"{k:05d}.png"))
        np.save(os.path.join(dirs_out["depth"], f"{k:05d}.npy"), D_k.detach().float().cpu().numpy())
        s2.save_mask(os.path.join(dirs_out["hole"], f"{k:05d}.png"), hole_k)
        stats.append({"k": k, "angle_deg": round(ang, 2), "hole_px": int(hole_k.sum()), "g_px": int(G_k.sum()),
                      "k_share_of_hole": round(1 - float(G_k.sum()) / max(float(hole_k.sum()), 1), 3)})
        if k % max(1, a.arc_frames // 5) == 0 or k == a.arc_frames - 1:
            tiles["removal"].append(img_tile(rm_k["rgb"]))
            tiles["hole"].append(mask_tile(hole_k))
            tiles["cls"].append(map_tile(torch.from_numpy(cls.numpy().astype(np.float32)) / 2))
            tiles["vace input rgb"].append(img_tile(rgb_k))
        print(f"[g5_smoke] frame {k:02d}: angle {ang:.1f} deg, hole {stats[-1]['hole_px']} px, "
              f"K {stats[-1]['k_share_of_hole']:.2f} of the hole", flush=True)

    W16, H16 = W // 16 * 16, H // 16 * 16    # documented simplification: request size /16, files full-res
    vdir = os.path.join(sdir, "vace")
    req = vm.vace_request(a.arc_frames, 1, W16, H16, dirs_out["rgb"], dirs_out["mask"], dirs_out["depth"],
                          comp_p, "depth", vdir, list(range(1, a.arc_frames)))
    req["cls_dir"] = os.path.realpath(dirs_out["cls"])            # vace_probe --pin_cells group / --mask_mode group
    rq = os.path.join(sdir, "vace_request.json")
    vm.write_request(rq, "vace", req)

    s1.save_grid(os.path.join(sdir, "grid_smoke_prep.jpg"),
                 [(t, ims) for t, ims in tiles.items()],
                 [f"frame {s['k']} ({s['angle_deg']} deg)" for s in stats
                  if s["k"] % max(1, a.arc_frames // 5) == 0 or s["k"] == a.arc_frames - 1], 320,
                 header=f"G5 smoke prep (reply 53): {a.arc_frames}-frame arc about the A' key composite; K = K-obs "
                        f"U composite reprojection (<= {a.trust_deg} deg), G = rest of hole; plane inliers "
                        f"{inl_share:.2f}; codes in GLOSSARY.md section 9")
    s2.dump(os.path.join(sdir, "smoke_prep.json"), {
        "out": out, "comp": comp_p, "key": prep["key"], "arc_frames": a.arc_frames,
        "plane": {"n": n.tolist(), "d": d, "inlier_share": inl_share, "ring_px": int(ring.sum()),
                  "thresh": a.plane_rel * med},
        "pivot_depth": pivot_depth, "up": up.tolist(), "n_seeds": n_seeds,
        "seed_stride": a.g5_seed_stride, "trust_deg": a.trust_deg,
        "frames": stats, "request": rq, "request_size": [W16, H16], "obs_masks": obs_info,
        "sources": prep["sources"], "path": os.path.join(sdir, "path.json"),
        "simplifications": ["per-frame K-obs = key keep_rgb reprojection (no per-frame lobe render)",
                            "per-frame hole = dilated rendered silhouette U projected key-hole table footprint",
                            "request size floored to /16; files full-res (vace_edit resizes)",
                            "no L_d on seeds in the fit", "never MoGe on generated pixels: plane depth only"]})
    print(f"[g5_smoke] smoke_prep done -> {sdir}; next (the VACE job):\n"
          f"  sbatch --export=ALL,STAGE=vace,OUT={out} slurm/g5_probe.sh")


# ---------------------------------------------------------------- smoke_fit (GPU)
def cmd_smoke_fit(rest):
    if not torch.cuda.is_available():
        raise SystemExit("[g5_smoke] smoke_fit needs a GPU — submit: "
                         "sbatch --export=ALL,STAGE=smoke_fit slurm/g5_probe.sh")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import parse_args, labels_path
    from beags import vse_geom as vg
    import vse_fewview as fv
    import vse_video as vv

    def add_args(p):
        s1.add_args(p)                        # the full fit flag set (trust box, gate, seeds, ledger, p_key)
        p.set_defaults(out=DEFAULT_OUT)       # s1.add_args already defines --out; only the default changes
        p.add_argument("--masks", default=DEFAULT_MASKS)
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--smoke_iters", type=int, default=1500)
        p.add_argument("--gate_bar", type=float, default=GATE_BAR)
        p.add_argument("--hold_share", type=float, default=0.05, help="k_obs_hold draw share (section 9 rule)")
        p.add_argument("--cur_share", type=float, default=0.55, help="'current' (gated VACE frames) draw share")
        p.add_argument("--replay_stride", type=int, default=2)
        p.add_argument("--smoke_record", type=int, default=10, help="replay-video views around the hole")
        p.add_argument("--smoke_fps", type=int, default=8)
        p.add_argument("--progress_every", type=int, default=150)

    dataset, pipe, opt, a = parse_args("G5 arc+fit smoke: fit (reply 53)", add_args)
    out = os.path.realpath(a.out)
    prep = load_prep(out)
    sp = load_smoke_prep(out)
    sdir = os.path.join(out, SMOKE)
    vst = os.path.join(sdir, "vace", "stats.json")
    if not os.path.exists(vst):
        raise SystemExit(f"[g5_smoke] {vst} missing: run the VACE job first — "
                         f"sbatch --export=ALL,STAGE=vace,OUT={out} slurm/g5_probe.sh")
    cli = {x.split("=", 1)[0][2:] for x in rest if x.startswith("--")}
    # the G2/G3 FV edit-form bundle (reply 53 must-have 4; HANDOFF_INPAINT section 3), CLI wins (vse_fewview rule)
    bundle = {"fv_gate_tau": 1.0, "fv_gate_signal": "w", "fv_step_scale": 10.0, "trust_xyz_voxels": 0.5,
              "trust_scale_ratio": 1.5, "trust_opa_delta": 1.0, "trust_scale_shrink": 1.5, "ledger": 1}
    for k, v in bundle.items():
        if k not in cli:
            setattr(a, k, v)
    for k, v in fv.FORCED.items():            # no L_mv/L_keep/vis gate without a teacher — but densify stays ON
        if k != "densify_every":              # (the edit form needs growth; prune/split newborn-only protect)
            setattr(a, k, v)
    if "key_path" not in cli:
        a.key_path = sp["path"]
    if "key_index" not in cli:
        a.key_index = 0
    if not a.ledger_out:
        a.ledger_out = os.path.join(sdir, "fit", "ledger")
    run = s2.Run(os.path.join(sdir, "fit"))
    run.mk()
    ctx = fv.make_fv_ctx(dataset, pipe, opt, a)          # G0 + GT cameras, no teacher (the vse_fewview mirror)
    labels = torch.load(labels_path(os.path.realpath(dataset.model_path), int(ctx.scene.loaded_iter)),
                        map_location="cuda").int().reshape(-1)
    obj_rows = labels == a.obj_label
    keep_rows = ~obj_rows
    n_keep = int(keep_rows.sum())
    print(f"[g5_smoke] rows: {labels.shape[0]} total, removal state {n_keep}")

    @torch.no_grad()
    def obj_sil(cam):
        return (vg.render_geom(cam, ctx.g0, pipe, mask=obj_rows)["A"] >= 0.5).cpu()

    # ---- gate the VACE frames (must-have 2's SAME-VIEW GATE, per frame, loud)
    comp = s2.load_img(sp["comp"])
    W, H = int(prep["W"]), int(prep["H"])
    ratios, kept_frames = {}, {}
    for k in range(1, sp["arc_frames"]):
        base = s2.load_img(os.path.join(sdir, "frames_rgb", f"{k:05d}.png"))
        vout = s2.load_img(os.path.join(sdir, "vace", "frames", f"{k:05d}.png"), (W, H))
        hole_k = s2.load_mask(os.path.join(sdir, "frames_hole", f"{k:05d}.png"))
        c = ecorr(vout, base, ~hole_k)
        c0 = ecorr(base, base, ~hole_k)
        ratios[k] = c / max(c0, 1e-9)
        kept_frames[k] = vout
    kept, dropped = gate_frames(ratios, a.gate_bar, always=())
    for k in sorted(ratios):
        print(f"[g5_smoke] VACE frame {k:02d}: same-view ratio {ratios[k]:.3f} "
              f"{'PASS' if k in kept else 'FAIL -> DROPPED'}")
    if dropped:
        print(f"[g5_smoke] LOUD: {len(dropped)}/{len(ratios)} arc frames DROPPED by the same-view gate "
              f"(bar {a.gate_bar}); the fit runs on the {len(kept)} passing frames")
    if not kept:
        raise SystemExit("[g5_smoke] every VACE frame failed the same-view gate — no arc targets; refusing to fit")

    # ---- removal-state trainable model + plane seeds (must-have 1: newborns born_it 0, ungated/full-step)
    seeds = torch.load(os.path.join(sdir, "seeds.pt"), map_location="cpu", weights_only=False)
    seed = {k: seeds[k] for k in ("xyz", "rgb", "spacing")}
    # mirror of s1.fresh_model on the REMOVAL-STATE row subset (the object's rows deleted by index; prep verified
    # the label against the photo mask) — fresh_model itself has no row mask
    g0 = ctx.g0
    tensors = {attr: getattr(g0, attr).detach()[keep_rows] for attr in s1._attrs(g0)}
    filt = g0.filter_3D.detach()[keep_rows]
    tensors, filt, m = s1.with_seed_rows(ctx, tensors, filt, seed)
    g = s1._new_model(g0, tensors, filt)
    s1.fix_position_lr(g, ctx.extent)
    g.training_setup(ctx.opt_ft)
    anc = s1.AnchorState(g)
    n = g._xyz.shape[0]
    new = torch.zeros(n, dtype=torch.bool, device=g._xyz.device)
    new[n - m:] = m > 0
    if m:
        anc.born_it[new] = 0                                      # newborn grace: the FV bundle's ungated markers
        anc.mark_birth(new, s1.BIRTH_SEED)
        anc.compute_3D_filter(ctx.filter_cams, rows=new)
    pad = torch.zeros(m, dtype=torch.bool, device=g._xyz.device)
    g.register_extra("vg_base_front", torch.cat([ctx.base_front[keep_rows], pad]), "parent")
    g.register_extra("vg_base_prune", torch.cat([ctx.base_prune[keep_rows], pad]), "parent")
    g.register_extra("vg_orig_id", torch.cat([torch.arange(1, n_keep + 1, device=g._xyz.device),
                                              torch.zeros(m, dtype=torch.int64, device=g._xyz.device)]), "zero")
    g.register_extra("vg_lineage_id", g.extras["vg_orig_id"].clone(), "parent")
    print(f"[g5_smoke] removal model: {n_keep} rows + {m} plane seeds (born_it 0 / BIRTH_SEED, opacity "
          f"{a.seed_opacity}, scale {a.seed_scale} x spacing, stride {seeds['stride']})")

    # ---- FV wiring: gate tau on w over the HOLE-SEEING cameras; newborns ungated + full-step (must-have 1)
    path = json.load(open(sp["path"]))
    arc_cams = [ctx.key] + [vg.make_camera(np.array(f["w2c"]), path["fovx"], path["fovy"], path["width"],
                                           path["height"], f"g5arc/{k:02d}", 23000 + k)
                            for k, f in enumerate(path["frames"]) if k > 0]
    by_name = {c.image_name.replace("train/", ""): c for c in ctx.train}
    hole_cams = arc_cams + [by_name[nm] for nm in sp["sources"]]
    w, cmax = vg.accumulate_blend_masses(g, hole_cams, pipe)
    newborn = anc.born_it == 0
    gate_mask = (w >= a.fv_gate_tau) | newborn
    anc.set_fv_train(gate_mask)
    s = (w / a.fv_step_scale).clamp(0.0, 1.0)
    s[newborn] = 1.0
    anc.set_fv_step_scale(s)
    anc.fv_struct = True                   # mirror of vse_s3's --g2_fv_struct / newborn-only wiring (anc attrs)
    anc.prune_newborn_only = True
    anc.split_newborn_only = True
    print(f"[g5_smoke] FV gate w >= {a.fv_gate_tau} over {len(hole_cams)} hole-seeing cameras: "
          f"{int(gate_mask.sum())} trainable rows ({int(newborn.sum())} newborns forced in), step scale full at "
          f">= {a.fv_step_scale} px")

    # ---- targets: key composite (p_key slot) / current (gated VACE) / replay (hole-masked) / k_obs_hold
    ctx.key.original_image = comp.float().cpu()
    targets = [{"cam": ctx.key, "rgb": comp.half().cpu(), "name": ctx.key.image_name, "kind": "key"}]
    for k in kept:
        cam_k = arc_cams[k]
        cam_k.original_image = kept_frames[k].float().cpu()
        targets.append({"cam": cam_k, "rgb": kept_frames[k].half().cpu(), "name": f"g5arc/{k:02d}",
                        "kind": "train", "group": "current"})
    src_names = set(sp["sources"])
    replay_cams = [c for c in ctx.train if c.image_name.replace("train/", "") not in src_names][::a.replay_stride]
    n_rep_masked = 0
    for c in replay_cams:
        cam = vg.scaled_camera(c, 1.0, name="replay/" + c.image_name)
        with torch.no_grad():
            rgb = vg.render_geom(cam, g, pipe)["rgb"].clamp(0, 1)       # the REMOVAL state's render, never G0
        sil = obj_sil(cam)
        Wm = replay_weight(sil, grow=8)
        assert_replay_masked(Wm, sil, grow=8, name=cam.image_name)      # must-have 3's LOUD assert
        cam.original_image = rgb.float().cpu()
        t = {"cam": cam, "rgb": rgb.half().cpu(), "name": cam.image_name, "kind": "train", "group": "replay"}
        if bool(sil.any()):
            t["W"] = Wm.cpu()
            n_rep_masked += 1
        targets.append(t)
    print(f"[g5_smoke] replay: {len(replay_cams)} hole-masked removal-state renders ({n_rep_masked} with a "
          f"non-empty hole silhouette); W inside every silhouette (+8 px) asserted 0")
    for nm in sp["sources"]:
        c = by_name[nm]
        cam = vg.scaled_camera(c, 1.0, name="hold/" + c.image_name)
        gt = c.original_image.detach().float().cpu().clamp(0, 1)
        cam.original_image = gt
        om = s2.load_mask(os.path.join(sdir, "obs_masks", f"{nm}.png"))
        if tuple(om.shape) != tuple(gt.shape[-2:]):
            om = torch.nn.functional.interpolate(om[None, None].float(), size=gt.shape[-2:], mode="nearest")[0, 0] > 0.5
        targets.append({"cam": cam, "rgb": gt.half(), "name": cam.image_name, "kind": "train",
                        "group": "k_obs_hold", "W": om.float()})
    groups = {"current": a.cur_share, "replay": max(0.0, 1.0 - a.cur_share - a.hold_share),
              "k_obs_hold": a.hold_share}
    print(f"[g5_smoke] groups {groups} + p_key {a.p_key} (the A' composite in the key slot)")

    # ---- progress replay (--smoke_record views around the hole; the house 10-view rule)
    seen = [(c, obj_sil(c)) for c in ctx.train]
    hole_seeing = [c for c, sil_ in seen if float(sil_.float().mean()) > 0.001]
    pick = np.unique(np.linspace(0, len(hole_seeing) - 1, max(1, a.smoke_record - 1)).round().astype(int))
    views = [("key K0", ctx.key)] + [(f"train {hole_seeing[i].image_name}", hole_seeing[i]) for i in pick]
    writer = vv.Writer(run.mk("video"), f"fit_g5smoke_{len(views)}views")
    rm_key = None

    @torch.no_grad()
    def diag(gm, it=None):
        nonlocal rm_key
        tiles = []
        for _, cam in views:
            tiles.append(vv.fit_w(vv.to_pil(s2.render_np(cam, gm, pipe)[0]), 320))
        rows_, ct = vv.grid_rows(tiles, [t for t, _ in views])
        writer.add(vv.compose(rows_, ct, f"G5 smoke fit (reply 53): iteration {it if it is not None else '?'}"
                                         f"/{a.smoke_iters}, rows {gm._xyz.shape[0]}"))
        return {}
    diag.wants_it = True
    diag(g, 0)
    prev_trace = s1.TRACE_EVERY
    s1.TRACE_EVERY = a.progress_every
    try:
        stats = s1.fit(ctx, g, anc, targets, a.smoke_iters, priors=False, support=None, xyz_lr0=a.xyz_lr0,
                       xyz_decay=a.xyz_lr_decay, p_key=a.p_key, tag="[g5 smoke]", diag=diag, groups=groups,
                       final_prune=True)
    finally:
        s1.TRACE_EVERY = prev_trace
        writer.close(a.smoke_fps)
    s2.save_state(run("state.pt"), g, anc, {"smoke": "g5 reply 53", "iters": stats["iterations"],
                                            "kept_frames": kept, "dropped_frames": dropped})
    with open(run("fit_stats.json"), "w") as f:
        json.dump(s2._jsonable(stats), f, indent=1)
    s2.dump(run("gate.json"), {"ratios": {str(k): ratios[k] for k in ratios}, "bar": a.gate_bar,
                               "kept": kept, "dropped": dropped,
                               "replay": {"cams": len(replay_cams), "masked": n_rep_masked, "assert": "passed"},
                               "groups": groups, "rows": {"removal": n_keep, "seeds": m,
                                                          "end": int(g._xyz.shape[0])}})
    print(f"[g5_smoke] fit done ({stats['iterations']} its, stop {stats['stop']}) -> {run.root}; next:\n"
          f"  sbatch --export=ALL,STAGE=smoke_eval,OUT={out} slurm/g5_probe.sh")


# ---------------------------------------------------------------- smoke_eval (GPU)
def cmd_smoke_eval(rest):
    if not torch.cuda.is_available():
        raise SystemExit("[g5_smoke] smoke_eval needs a GPU — submit: "
                         "sbatch --export=ALL,STAGE=smoke_eval slurm/g5_probe.sh")
    sys.argv = [sys.argv[0]] + rest
    from beags.common import parse_args, labels_path
    from beags import vse_geom as vg
    import vse_fewview as fv

    def add_args(p):
        s1.add_args(p)
        p.set_defaults(out=DEFAULT_OUT)       # s1.add_args already defines --out; only the default changes
        p.add_argument("--masks", default=DEFAULT_MASKS)
        p.add_argument("--obj_label", type=int, default=1)
        p.add_argument("--n_views", type=int, default=8)
        p.add_argument("--noise_db", type=float, default=2.0, help="outside-hole PSNR pass band (HANDOFF noise)")
        p.add_argument("--kobs_bar_db", type=float, default=20.0)
        p.add_argument("--plane_eps_rel", type=float, default=0.03, help="'above the plane' margin x pivot depth")

    dataset, pipe, opt, a = parse_args("G5 arc+fit smoke: eval (reply 53)", add_args)
    out = os.path.realpath(a.out)
    prep = load_prep(out)
    sp = load_smoke_prep(out)
    sdir = os.path.join(out, SMOKE)
    state_p = os.path.join(sdir, "fit", "state.pt")
    if not os.path.exists(state_p):
        raise SystemExit(f"[g5_smoke] {state_p} missing: run smoke_fit first")
    cli = {x.split("=", 1)[0][2:] for x in rest if x.startswith("--")}
    if "key_path" not in cli:
        a.key_path = sp["path"]
    if "key_index" not in cli:
        a.key_index = 0
    ctx = fv.make_fv_ctx(dataset, pipe, opt, a)
    labels = torch.load(labels_path(os.path.realpath(dataset.model_path), int(ctx.scene.loaded_iter)),
                        map_location="cuda").int().reshape(-1)
    obj_rows = labels == a.obj_label
    keep_rows = ~obj_rows
    gfit, _, st = s2.load_state(ctx, state_p)
    gate_j = json.load(open(os.path.join(sdir, "fit", "gate.json")))

    obj_centre = ctx.g0._xyz.detach()[obj_rows].mean(0).cpu()
    key_view = vg.View.from_camera(ctx.key)
    key_dir = torch.nn.functional.normalize((key_view.centre - obj_centre).reshape(1, 3), dim=-1)[0]
    cams = []
    for c in ctx.train:
        ang = obj_angle(vg.View.from_camera(c).centre, obj_centre, key_dir)
        cams.append((ang, c))
    cams.sort(key=lambda t: t[0])
    max_arc = max(f["az_deg"] for f in json.load(open(sp["path"]))["frames"])
    far = [t for t in cams if t[0] > max(60.0, max_arc)][-2:]        # 2 far views never in the arc
    rest_c = [t for t in cams if t not in far]
    pick = np.unique(np.linspace(0, len(rest_c) - 1, max(1, a.n_views - len(far))).round().astype(int))
    eval_cams = sorted([rest_c[i] for i in pick] + far, key=lambda t: t[0])

    rows_t = {"photo": [], "removal render": [], "fitted (smoke)": [], "hole (W=0 region)": []}
    titles, per_view = [], {}
    for ang, c in eval_cams:
        with torch.no_grad():
            rm_rgb = vg.render_geom(c, ctx.g0, pipe, mask=keep_rows)["rgb"].clamp(0, 1).cpu()
            fit_rgb = vg.render_geom(c, gfit, pipe)["rgb"].clamp(0, 1).cpu()
            sil = (vg.render_geom(c, ctx.g0, pipe, mask=obj_rows)["A"] >= 0.5).cpu()
        hole_c = vm.dilate(sil, 8)
        photo = c.original_image.detach().float().cpu().clamp(0, 1)
        outside = ~hole_c
        pv = {"angle_deg": round(float(ang), 1), "far": (ang, c) in far,
              "psnr_fit_vs_removal_outside": vm.psnr_on(fit_rgb, rm_rgb, outside),
              "psnr_fit_vs_photo_outside": vm.psnr_on(fit_rgb, photo, outside),
              "psnr_removal_vs_photo_outside": vm.psnr_on(rm_rgb, photo, outside)}
        per_view[c.image_name] = pv
        rows_t["photo"].append(img_tile(photo))
        rows_t["removal render"].append(img_tile(rm_rgb))
        rows_t["fitted (smoke)"].append(img_tile(fit_rgb))
        rows_t["hole (W=0 region)"].append(mask_tile(hole_c))
        titles.append(f"{c.image_name} ({ang:.0f} deg{', FAR' if (ang, c) in far else ''})")
        print(f"[g5_smoke] eval {c.image_name}: fit-vs-removal outside hole "
              f"{pv['psnr_fit_vs_removal_outside']:.2f} dB, fit-vs-photo {pv['psnr_fit_vs_photo_outside']:.2f} "
              f"vs removal-vs-photo {pv['psnr_removal_vs_photo_outside']:.2f} dB")

    # table-plane floater check (reply 53 must-have 5; SIMPLIFIED union veto, documented): fitted rows above the
    # plane, inside the key hole's frustum, that >= 2 source views see as empty space (in front of their D0)
    n_pl = torch.tensor(sp["plane"]["n"]).float()
    d_pl = float(sp["plane"]["d"])
    xyz = gfit._xyz.detach().cpu()
    op = gfit.get_opacity.detach().cpu()[:, 0]
    above = ((xyz @ n_pl) - d_pl > a.plane_eps_rel * sp["pivot_depth"]) & (op > 0.1)
    kv = vg.View.from_camera(ctx.key)
    col, row, z, inside = vg.project(kv, xyz)
    hole_key = s2.load_mask(os.path.join(out, "hole.png"))
    in_hole = inside.clone()
    in_hole[inside] = hole_key[row[inside], col[inside]]
    cand = above & in_hole & (z > 0)
    empty_votes = torch.zeros(xyz.shape[0])
    by_name = {c.image_name.replace("train/", ""): c for c in ctx.train}
    for nm in sp["sources"]:
        c = by_name[nm]
        with torch.no_grad():
            D0s = vg.render_geom(c, ctx.g0, pipe, mask=keep_rows)["D"].cpu()
        cs, rs, zs, ins = vg.project(vg.View.from_camera(c), xyz)
        dz = torch.zeros_like(zs)
        dz[ins] = D0s[rs[ins], cs[ins]]
        empty_votes += (ins & (dz > 0) & (zs < dz * (1 - 0.03))).float()
    floaters = int((cand & (empty_votes >= 2)).sum())
    print(f"[g5_smoke] floater check: {int(cand.sum())} rows above the plane inside the hole frustum, "
          f"{floaters} vetoed empty by >= 2 ring views (simplified union veto)")

    # K-obs region PSNR vs the real photos at their observing cameras (must-have 5)
    kobs_psnr = {}
    for nm in sp["sources"]:
        c = by_name[nm]
        om = s2.load_mask(os.path.join(sdir, "obs_masks", f"{nm}.png"))
        gt = c.original_image.detach().float().cpu().clamp(0, 1)
        if tuple(om.shape) != tuple(gt.shape[-2:]):
            om = torch.nn.functional.interpolate(om[None, None].float(), size=gt.shape[-2:], mode="nearest")[0, 0] > 0.5
        with torch.no_grad():
            fr = vg.render_geom(c, gfit, pipe)["rgb"].clamp(0, 1).cpu()
        kobs_psnr[nm] = vm.psnr_on(fr, gt, om) if bool(om.any()) else None
        print(f"[g5_smoke] K-obs hold {nm}: fitted vs photo on the observed mask {kobs_psnr[nm]} dB")

    dpsnr = [pv["psnr_fit_vs_photo_outside"] - pv["psnr_removal_vs_photo_outside"] for pv in per_view.values()]
    kvals = [v for v in kobs_psnr.values() if v is not None]
    # (a)-(e): THIS MODULE'S mapping of reply 53's five must-haves (the letters are not spelled out in the spec)
    checks = {
        "a_seeds_and_plane": {"n_seeds": sp["n_seeds"], "plane_inlier_share": sp["plane"]["inlier_share"],
                              "pass": sp["n_seeds"] > 0 and sp["plane"]["inlier_share"] >= 0.5},
        "b_arc_gate": {"kept": len(gate_j["kept"]), "dropped": len(gate_j["dropped"]),
                       "pass": len(gate_j["kept"]) >= max(1, (len(gate_j["kept"]) + len(gate_j["dropped"])) // 2)},
        "c_replay_mask_assert": {"masked_cams": gate_j["replay"]["masked"], "pass": gate_j["replay"]["assert"] == "passed"},
        "d_outside_hole_psnr": {"mean_delta_db_vs_removal_baseline": float(np.mean(dpsnr)),
                                "noise_band_db": a.noise_db, "pass": float(np.mean(dpsnr)) >= -a.noise_db},
        "e_hole_content": {"floaters_above_plane": floaters, "floater_bar": max(50, int(0.02 * sp["n_seeds"])),
                           "kobs_psnr_db": kobs_psnr, "kobs_bar_db": a.kobs_bar_db,
                           "pass": floaters <= max(50, int(0.02 * sp["n_seeds"]))
                                   and bool(kvals) and min(kvals) >= a.kobs_bar_db},
    }
    edir = os.path.join(sdir, "eval")
    os.makedirs(edir, exist_ok=True)
    s1.save_grid(os.path.join(edir, "grid_smoke_eval.jpg"), [(t, ims) for t, ims in rows_t.items()], titles, 320,
                 header=f"G5 smoke eval (reply 53): {len(eval_cams)} views 0-180 deg from the key (2 FAR, never in "
                        f"the arc); PSNR outside the hole in smoke.json; judge VISUALLY first (house rule)")
    s2.dump(os.path.join(edir, "smoke.json"),
            {"views": per_view, "checks": checks, "all_pass": all(c["pass"] for c in checks.values()),
             "gate": gate_j, "floaters": floaters, "kobs_psnr_db": kobs_psnr,
             "note": "(a)-(e) = this module's mapping of reply 53's five must-haves; letters documented in-code"})
    print(f"[g5_smoke] eval -> {edir} (grid_smoke_eval.jpg, smoke.json); "
          f"checks: " + ", ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in checks.items()))


# ====================================================================== main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = ("prep", "request", "compose", "smoke_prep", "smoke_fit", "smoke_eval")
    if not argv or argv[0] not in cmds:
        raise SystemExit("[g5_probe] usage: vse_g5_probe.py {prep|request|compose|smoke_prep|smoke_fit|smoke_eval} "
                         "... (module docstring; prep and the smoke_* subcommands are GPU-only through "
                         "slurm/g5_probe.sh)")
    cmd, rest = argv[0], argv[1:]
    if cmd == "prep":
        return cmd_prep(rest)
    if cmd == "smoke_prep":
        return cmd_smoke_prep(rest)
    if cmd == "smoke_fit":
        return cmd_smoke_fit(rest)
    if cmd == "smoke_eval":
        return cmd_smoke_eval(rest)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT, help="the probe dir prep wrote")
    if cmd == "request":
        ap.add_argument("--seed", type=int, default=0, help="one seed for both forms: only the input form varies")
    else:
        ap.add_argument("--band_px", type=int, default=16, help="the E1 band width (HANDOFF_INPAINT section 1.6)")
        ap.add_argument("--grid_width", type=int, default=360)
    a = ap.parse_args(rest)
    return {"request": cmd_request, "compose": cmd_compose}[cmd](a)


if __name__ == "__main__":
    main()
