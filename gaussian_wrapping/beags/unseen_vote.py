"""Cross-view UNSEEN vote (scene inpainting after removal, HANDOFF_SCENE_INPAINT step 1; GLOSSARY "U-vote").

AuraFusion360's rule (utils/mesh_utils.py depth_aware_unseen_mask_generation, aggreagte_threshold 0.6): a pixel of
view i inside the object silhouette is UNSEEN when the background point behind it (removal-state depth) projects,
in the other views that see the object, inside their (15 px max-pool dilated) object mask in > 60 % of them. Here
in two forms that share one core:

  point_vote(xyz, views, masks)   3D form, per Gaussian / per point: fraction of the views (object visible, point
                                  in frame, in front of the camera) whose dilated object mask covers the point's
                                  projection. A non-object Gaussian with a high vote was never seen outside the
                                  object in any photo -> its content is unreliable (the residue smear, the
                                  mislabelled bucket teeth, the unobserved support under the object).
  pixel_unseen(view, D, obj, ...) 2D form at one view, AuraFusion's literal rule: back-project the background depth
                                  D inside obj (the view's object silhouette) and vote with point_vote.

Two deliberate choices (stated, not hidden):
  - denominator = views where the point is IN FRAME (AuraFusion divides by every object-visible view, so a point
    out of frame counts as "seen"; that biases towards seen for wide captures);
  - views are only counted when their object mask is non-empty (AuraFusion: "if mask all zero, skip").
Pure torch, CPU/GPU agnostic; masks are (H, W) bool at each view's resolution.
"""
import torch

from beags import vse_geom as vg
from beags import vse_masks as vm


def maxpool_dilate(mask, k=15):
    """AuraFusion's dilation: max_pool2d with kernel k (odd), stride 1 -> radius k // 2 (a square)."""
    m = mask.float()[None, None]
    return torch.nn.functional.max_pool2d(m, kernel_size=int(k), stride=1, padding=int(k) // 2)[0, 0] > 0.5


@torch.no_grad()
def point_vote(xyz, views, masks, dil_k=15, chunk=1 << 20):
    """-> (frac (N,), n_in (N,) int): per point, the share of in-frame object-visible views whose dilated object
    mask covers it, and how many such views there were. xyz (N, 3); views: list of vg.View; masks: list of (H, W)
    bool (same order, at each view's resolution)."""
    dev = xyz.device
    hits = torch.zeros(xyz.shape[0], device=dev)
    n_in = torch.zeros(xyz.shape[0], device=dev, dtype=torch.int32)
    for v, m in zip(views, masks):
        if not bool(m.any()):
            continue
        md = maxpool_dilate(m.to(dev), dil_k)
        for s in range(0, xyz.shape[0], chunk):
            col, row, z, inside = vg.project(v, xyz[s:s + chunk])
            h = torch.zeros_like(inside)
            h[inside] = md[row[inside], col[inside]]
            hits[s:s + chunk] += h.float()
            n_in[s:s + chunk] += inside.int()
    frac = hits / n_in.clamp_min(1).float()
    return frac, n_in


@torch.no_grad()
def pixel_unseen(view, D, obj, views, masks, thr=0.6, dil_k=15, min_views=2, exclude=None):
    """AuraFusion's 2D rule at one view: pixels inside `obj` with D > 0, back-projected, voted against the other
    views; unseen = vote > thr with >= min_views in-frame votes. Pixels inside obj with D <= 0 (nothing behind the
    object in the removal state) are unseen by definition. `exclude`: index of `view` inside `views` (skipped).
    -> (unseen (H, W) bool, frac (H, W) float, -1 where not voted)."""
    obj = obj.bool().to(D.device)
    pts, rows, cols = vg.backproject(view, torch.where(obj, D, torch.zeros_like(D)))
    vs = [v for i, v in enumerate(views) if i != exclude]
    ms = [m for i, m in enumerate(masks) if i != exclude]
    frac_map = torch.full(D.shape, -1.0, device=D.device)
    unseen = obj & (D <= 0)
    if pts.shape[0]:
        frac, n_in = point_vote(pts, vs, ms, dil_k)
        frac_map[rows, cols] = frac
        u = (frac > thr) & (n_in >= min_views)
        unseen[rows[u], cols[u]] = True
    return unseen, frac_map


def resize_mask(m, H, W):
    """Nearest resize of a (h, w) bool mask to (H, W) (the sam2 masks of 3D-OVS / LLFF are at photo resolution)."""
    if tuple(m.shape) == (H, W):
        return m.bool()
    return torch.nn.functional.interpolate(m.float()[None, None], size=(H, W), mode="nearest")[0, 0] > 0.5


def iou(a, b):
    a, b = a.bool(), b.bool()
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


__all__ = ["maxpool_dilate", "point_vote", "pixel_unseen", "resize_mask", "iou", "vm"]
