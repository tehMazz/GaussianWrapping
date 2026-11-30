"""Generator input views from a prep dir (numpy + PIL: imported in the TRELLIS and Pixal3D envs).

--cond modes, all (H, W, 4) uint8 RGBA from completion_prepare.py's views/ (gw_render: completion_extra_views.py):
    gw         rgba_<i>.png: photo where k is visible, GW render of k alone where an object hides k (de-occluded);
               alpha = k's rendered silhouette (the default, our input)
    photo_sil  the photo cut out by k's rendered silhouette: where an object hides k the occluder's pixels stay
               (baseline: "rendered mask over the GT image")
    photo_vis  the photo cut out by k's visible mask only: hidden parts of k are transparent (baseline: a 2D
               segmentation of the photo, e.g. SAM)
    gw_render  render_<i>.png as is: the GW render of k alone everywhere, no photo pixel; alpha = k's rendered
               silhouette, as gw (gen7 "philosophy 2")
"""
import os

import numpy as np
from PIL import Image

CONDS = ("gw", "photo_sil", "photo_vis", "gw_render")


def load_cond_rgba(prep, name, mode="gw"):
    d = os.path.join(prep, "views")
    if mode == "gw_render":
        path = os.path.join(d, f"render_{name}.png")
        if not os.path.exists(path):
            raise FileNotFoundError(f"--cond gw_render: {path} is missing, run completion_extra_views.py on this "
                                    "prep dir (slurm/gw_g7_views.sh)")
        return np.asarray(Image.open(path).convert("RGBA"))
    rgba = np.asarray(Image.open(os.path.join(d, f"rgba_{name}.png")).convert("RGBA"))
    if mode == "gw":
        return rgba
    photo = np.asarray(Image.open(os.path.join(d, f"photo_{name}.png")).convert("RGB"))
    if mode == "photo_sil":
        alpha = rgba[..., 3]
    elif mode == "photo_vis":
        alpha = np.asarray(Image.open(os.path.join(d, f"vis_{name}.png")).convert("L"))
    else:
        raise ValueError(f"--cond {mode}: one of {CONDS}")
    return np.concatenate([photo, np.where(alpha > 127, 255, 0).astype(np.uint8)[..., None]], -1)


def suffix(mode):
    """'' for the default input, '_<mode>' for the other ones (output file names)."""
    return "" if mode == "gw" else f"_{mode}"
