"""Cross-arc agreement XA (docs/vse/vse_v2_plan.md section 6, "Before any GPU job" item 5; CPU, GW env, ~1 s per
target frame with 16 sources on 4 threads): warp arc A's accepted targets into arc B's frames and compare colours on
the pixels both arcs had to generate. Port of the scratchpad prototype xarc2.py (same selection and warp), plus the
low-pass / Lab variants and a reusable API for vse_v2_probe.py score.

    python gaussian_wrapping/vse_xarc.py --run <run with arcs/ and targets/> --s2_run <s2 run> --a H+ --b U
           [--nsrc 16] [--b_stride 2] [--mode G|K] [--depth dhat|d0] [--out xarc.json]

Selection (as xarc2.py): A's sources are its targets' trained generated pixels (mode G: W > 0 and not K; mode K, the
warp control: K pixels), lifted with A's depth (D_hat on dmask, else the arc's D0); B's compared pixels are its
targets' pixels of the same kind. --depth d0 lifts and tests with the arcs' D0 only (the plan's D_hat-vs-D0
calibration pair; default dhat = the prototype). Warp = vse_masks.warp_multi (z-buffer over the sources, depth
agreement with B's depth, stretch check, backward test; A_tgt = 1). H+ lives in the S2 run (arc/), every other arc in
<run>/arcs/<name>.
Agreement on the overlap: PSNR, low-pass PSNR (both images blurred with a Gaussian of sigma 4 px by normalised
convolution inside the overlap, so the invalid black pixels never bleed in), mean CIE76 Lab Delta E, the mean
absolute per-channel colour offset (xarc2's number), pixel count and overlap share of B's compared pixels.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from beags import vse_masks as vm  # noqa: E402
from beags.vse_geom import View  # noqa: E402

LOWPASS_SIGMA = 4.0


# ====================================================================== arc / target files
def load_views(cams_json):
    c = json.load(open(cams_json))
    return [View.from_w2c(f["w2c"], c["fovx"], c["fovy"], c["width"], c["height"], f.get("name", ""))
            for f in c["frames"]]


def arc_dir(run, s2_run, name):
    """H+ is the S2 arc (s2_run/arc), every other arc is <run>/arcs/<name> (as vse_s3.py lays them out)."""
    return os.path.join(s2_run, "arc") if name == "H+" else os.path.join(run, "arcs", name)


def read_d0(adir, k):
    return torch.from_numpy(np.load(os.path.join(adir, "D0", f"{k:05d}.npy")).astype(np.float32))


def read_cls(adir, k):
    return torch.from_numpy(np.asarray(Image.open(os.path.join(adir, "cls", f"{k:05d}.png"))).astype(np.int64))


def read_rgb(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != tuple(size):
        im = im.resize(tuple(size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0


def target_frames(tdir):
    return [int(t["frame"]) for t in json.load(open(os.path.join(tdir, "index.json")))["targets"]]


def read_target(tdir, k, D0, depth="dhat"):
    """One accepted target (vse_s3 save_targets): rgb (3, H, W) in [0, 1], W (H, W), K (H, W) bool, depth (depth
    "dhat": D_hat on dmask where > 0, else D0; "d0": D0 everywhere)."""
    if depth not in ("dhat", "d0"):
        raise ValueError(f"depth {depth!r}: dhat | d0")
    rgb = read_rgb(os.path.join(tdir, "rgb", f"{k:05d}.png"))
    w = torch.from_numpy(np.load(os.path.join(tdir, "w", f"{k:05d}.npy")).astype(np.float32))
    K = torch.from_numpy(np.asarray(Image.open(os.path.join(tdir, "K", f"{k:05d}.png"))) > 127)
    D = D0
    pd = os.path.join(tdir, "dhat", f"{k:05d}.npy")
    if depth == "dhat" and os.path.exists(pd):
        dh = torch.from_numpy(np.load(pd).astype(np.float32))
        dm = torch.from_numpy(np.asarray(Image.open(os.path.join(tdir, "dmask", f"{k:05d}.png"))) > 127)
        D = torch.where(dm & (dh > 0), dh, D0)
    return rgb, w, K, D


def target_sources(tdir, adir, views, frames, mode="G", depth="dhat"):
    """warp_multi sources from arc A's targets: mode G = trained generated pixels (W > 0, not K), K = K pixels;
    depth as read_target."""
    src = []
    for k in frames:
        rgb, w, K, D = read_target(tdir, k, read_d0(adir, k), depth)
        valid = K if mode == "K" else ((w > 0) & ~K)
        src.append({"rgb": rgb, "D": D, "view": views[k], "valid": valid, "name": f"{os.path.basename(tdir)}/{k}"})
    return src


def warp_sources(sources, D_tgt, view):
    """(rgb (3, H, W), valid (H, W)) of the sources warped into one target view (A_tgt = 1, xarc2.py)."""
    rgb, valid, _, _ = vm.warp_multi(sources, D_tgt, torch.ones_like(D_tgt), view)
    return rgb, valid


# ====================================================================== agreement
def masked_blur(x, m, sigma=LOWPASS_SIGMA):
    """Gaussian low-pass of (C, H, W) x inside mask m by normalised convolution: blur(x m) / blur(m)."""
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).to(x.device)
    mf = m.float()[None]

    def conv(t):
        t = t[:, None]
        t = F.conv2d(F.pad(t, (r, r, 0, 0)), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(t, (0, 0, r, r)), k.view(1, 1, -1, 1))[:, 0]
    num, den = conv(x.float() * mf), conv(mf)
    return num / den.clamp_min(1e-6)


def rgb_to_lab(x):
    """(3, ...) sRGB in [0, 1] -> CIE Lab (D65)."""
    x = x.float().clamp(0, 1)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = torch.einsum("ij,j...->i...", M.to(x.device), lin)
    xyz = xyz / torch.tensor([0.95047, 1.0, 1.08883], device=x.device).view(3, *([1] * (x.dim() - 1)))
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


class Agree:
    """Pooled agreement of image pairs ((3, H, W) in [0, 1]) on masks: PSNR, low-pass PSNR, Lab Delta E, offset."""

    def __init__(self):
        self.se = self.se_lp = self.de = 0.0
        self.cnt = self.px = 0
        self.offsets = []

    def add(self, x, y, m):
        m = m.bool()
        if not bool(m.any()):
            return
        d = x[:, m] - y[:, m]
        self.se += float((d.double() ** 2).sum())
        self.cnt += d.numel()
        self.px += int(m.sum())
        self.offsets.append(float(d.mean(1).abs().mean()))
        lp = masked_blur(x, m)[:, m] - masked_blur(y, m)[:, m]
        self.se_lp += float((lp.double() ** 2).sum())
        self.de += float((rgb_to_lab(x[:, m]) - rgb_to_lab(y[:, m])).norm(dim=0).sum())

    def result(self):
        if not self.cnt:
            return {"pixels": 0, "psnr_db": None, "lowpass_psnr_db": None, "lab_de_mean": None,
                    "mean_abs_colour_offset": None}
        ps = lambda se: 10 * math.log10(1.0 / max(se / self.cnt, 1e-12))  # noqa: E731
        return {"pixels": self.px, "psnr_db": ps(self.se), "lowpass_psnr_db": ps(self.se_lp),
                "lab_de_mean": self.de / self.px, "mean_abs_colour_offset": float(np.mean(self.offsets))}


# ====================================================================== the prototype's computation
def xarc(run, s2_run, A, B, nsrc=16, b_stride=2, mode="G", depth="dhat"):
    """xarc2.py: A's targets warped into B's accepted frames (every b_stride-th), compared with B's targets; depth
    (dhat | d0) applies to both A's lift and B's target depth."""
    tA, tB = os.path.join(run, "targets", A), os.path.join(run, "targets", B)
    dA, dB = arc_dir(run, s2_run, A), arc_dir(run, s2_run, B)
    acc, accB = target_frames(tA), target_frames(tB)
    vA, vB = load_views(os.path.join(dA, "cams.json")), load_views(os.path.join(dB, "cams.json"))
    src = target_sources(tA, dA, vA, acc[::max(1, len(acc) // nsrc)], mode, depth)
    t0, ag, ov = time.time(), Agree(), []
    framesB = accB[::max(1, b_stride)]
    for kb in framesB:
        rgbB, wB, KB, DB = read_target(tB, kb, read_d0(dB, kb), depth)
        genB = KB if mode == "K" else ((wB > 0) & ~KB)
        rgb_w, valid = warp_sources(src, DB, vB[kb])
        m = valid & genB
        ov.append(float(m.sum()) / max(int(genB.sum()), 1))
        ag.add(rgb_w, rgbB, m)
    r = ag.result()
    return {"A": A, "B": B, "mode": mode, "depth": depth, "frames_B": framesB, "sources_A": [s["name"] for s in src],
            "overlap_share_of_B_generated": [round(x, 3) for x in ov], "mean_overlap": float(np.mean(ov)),
            "psnr_on_overlap_db": r["psnr_db"], "lowpass_psnr_db": r["lowpass_psnr_db"],
            "lab_de_mean": r["lab_de_mean"], "mean_abs_colour_offset": r["mean_abs_colour_offset"],
            "pixels": r["pixels"], "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description="cross-arc agreement of two VSE arcs (CPU)")
    ap.add_argument("--run", required=True, help="run dir with arcs/<B>/ and targets/<A>, targets/<B>/")
    ap.add_argument("--s2_run", required=True, help="S2 run dir (H+ = <s2_run>/arc)")
    ap.add_argument("--a", default="H+", help="source arc")
    ap.add_argument("--b", default="U", help="target arc")
    ap.add_argument("--nsrc", type=int, default=16, help="at most this many A targets as sources")
    ap.add_argument("--b_stride", type=int, default=2, help="every n-th accepted frame of B")
    ap.add_argument("--mode", choices=["G", "K"], default="G", help="G = generated pixels, K = the K-on-K control")
    ap.add_argument("--depth", choices=["dhat", "d0"], default="dhat",
                    help="dhat = D_hat on dmask, else D0 (the prototype); d0 = D0 only (plan section 6 step 5 pair)")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (login node: 600 s CPU per process)")
    ap.add_argument("--out", default="", help="also write the result json here")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    r = xarc(a.run, a.s2_run, a.a, a.b, a.nsrc, a.b_stride, a.mode, a.depth)
    print(json.dumps(r))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
