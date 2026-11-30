"""VSE smoke step S2 (docs/vse/VSE_PLAN.md section 6): K0 key fit + one H+ arc through VACE, on Mip-NeRF 360 kitchen.

GW env, one subcommand (or a comma list, run in order in one process) per call; every step reads and writes files in
one run dir (--run, default output/editing/vse/mip360_kitchen/s2/<hole>_<k_source>) and is skipped when its done-file exists
(--force reruns). A step that runs first deletes the done-files of every later step (CHAIN, GW and MoGe / VACE alike),
so a rerun never mixes new upstream files with old downstream ones. The VACE (qwenedit env) and MoGe (artifixer env) steps
run in between as their own CLIs, on request files:

    python gaussian_wrapping/vse_s2.py key_prep   -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 --hole depth
    python gaussian_wrapping/vse_moge.py --request <run>/prep/moge_request.json                         (artifixer)
    python gaussian_wrapping/vse_s2.py key,arc_render -m ... --hole depth --k_source warp
    python gaussian_wrapping/vace_edit.py pixels --request <run>/arc/vace_request.json --model <VACE> ...  (qwenedit)
    python gaussian_wrapping/vse_moge.py --request <run>/arc/moge_request.json                          (artifixer)
    python gaussian_wrapping/vse_s2.py arc_fit,eval -m ... --hole depth --k_source warp
    (slurm/vse_s2.sh runs all six, HOLE=depth|grey, KSRC=warp|anchor; FROM=<step> reruns from that step)
    python gaussian_wrapping/vse_s2.py reuse -m ... --run <new> --reuse_from <old run>   (S2b: copy prep/ + moge_key/
    of another run dir after checking keyframe pixels, sigma cameras and a K0 render of the model; slurm REUSE=<dir>)
    python gaussian_wrapping/vse_s2.py check_args -m ... --run <run> ...   (S2c: delete the outputs of the first step
    whose recorded flags, <run>/args/<step>.json, differ from these; run_steps does the same)

S2b (after the first GPU run, jobs 65315083/4, failed: K empty on every arc frame, K0 PSNR 17.7 dB):
  - key fit: colour lr --key_dc_lr 0.01 (was ft_dc_lr 0.0013: Adam moves a colour coefficient ~lr per step, and the
    snow recolour needs |dDC| ~ 1.1 median / 2.1 p90, more than 800 x 0.0013), decayed x0.1, up to --key_iters 3000
    with a plateau stop; the last prune at --prune_until_frac 0.8 of the fit (late prunes cost photometric loss that
    the old fit never repaired); --align_key: the Qwen key similarity-aligned to the K0 render on edges.
  - K source --k_source warp (default): the aligned key forward-warped into each arc frame with the key-fit depth
    (beags/vse_masks.warp_key: z-buffer, crack fill, depth agreement, stretch, key frustum); K = valid, G = invalid,
    B = the 8 px ring; K pixels of the VACE input / paste-back are the warp. --k_source anchor: coverage over the rows
    SEEN at K0 (sum alphaT >= --seen_mass), not Q0; both coverages are reported per frame.
  - fail-fast gate (--gate): arc_render stops before writing the VACE request when K share at frame 1 < --gate_k1 or
    G share at frame 64 is outside --gate_g_band.
  - sigma_MoGe on pixels with D0 <= --sigma_near_mult x the pivot depth; --hole depth is the default.
S2c (review of S2b, CPU only):
  - sigma(D0): per-band sigma_MoGe (--depth_bands x pivot), floored at --sigma_floor (0.015); MoGe(I_key) and the
    arc's MoGe(VACE) are detrended per D0 band (--key_detrend: the median of the aligned difference per band, a
    smooth bend with no geometry in it); Cg and the arc's depth changes only on D0 <= near_max (no sigma beyond it);
    the key step stops when the S_key grid has more than --s_max_cells cells. First-run files: Cg 14% -> 1.6%.
  - key fit: f_rest frozen (--key_rest_lr_mult 0; a single view would take the recolour into view-dependent SH that
    Q0 then locks), K0 PSNR also reported with SH degree 0 (psnr_key_dc_only); the plateau stop never judges the
    repair against pre-prune windows (vse_s1.plateau_due), and the final prune also fires at --prune_until_frac of
    the time limit.
  - the aligned key's uncovered border is filled with border pixels (not black) for VACE, frame 0 and the warp
    source; the warp's one-pixel slack is capped at --warp_edge_rel x D (1-px occluders); the VACE input base takes
    the warp on EVERY valid pixel (the B ring's paste-back render side).
  - flags recorded per step (<run>/args/), stale outputs rerun; reuse checks the source by a K0 render.

Setup (every GW call but key_prep): vse_s1.setup: model, 244 training cameras (779x520), 32 probes, K0 (frame 0 of
--key_path, 768x512, the Qwen keyframe's camera), teacher D0/A0/N0 cache (training cameras, probes, K0, the accepted
frames of the H+ and U arcs), teacher-accepted rows. Every --heldout_every-th (8) training camera is held out of the
prior (L_fs, L_n0, L_front, L_free, veto) in both fits; eval grades them and the held-out probes.

Steps
  key_prep    original render at K0 (prep/key_orig.png, key_D0.npy) and at --n_sigma (20) spread training cameras
              (prep/sigma/), MoGe request for those + the keyframe (outputs in moge_key/).
  key         (plan step 1) sigma_MoGe = median over the sigma renders of 1.4826 MAD of (aligned MoGe - D0) / D0
              on pixels with D0 <= --sigma_near_mult x pivot depth (vse_moge.mono_sigma; --sigma overrides; the
              all-pixel value is reported too); S2c: sigma(D0) per --depth_bands band, floored (vse_moge.band_sigma). I_key = the Qwen keyframe aligned to the K0 render (--align_key;
              key/keyframe_aligned.png, align_valid.png, align.json; MoGe(I_key) takes the same warp).
              D_key = D0 + s (MoGe(I_key) - MoGe(R_orig)) (detrended per D0 band), Cg = -dD/D0 >
              --sigma_k sigma(D0) on D0 <= near_max, components >= --cg_min_px (vse_moge.key_depth). S_key = voxels (--s_voxel_cm 1.5) of the
              D_key and D0 points of the Cg pixels, dilated --s_dilate (2). Seeds: K0 pixels of Cg whose D_key lies
              in front of D0 (vse_geom.seed_points, as S1b), inside S_key. Lockout (S1b default): original rows outside
              S_key grown --lockout_dilate (2) voxels get locked geometry, colour free. Fit --key_iters (3000, plateau
              stop, --key_time_s 300, colour lr --key_dc_lr) on I_key
              only (all parameters, priors on, L_d to D_key on Cg; the warped key views of plan 1.3 are NOT used:
              skipped, a key-only fit). Then Q0 (plan 1.4; see q0_rows for how the alphaT ratio is read): colour locked;
              geometry locked outside S_key; Q0 rows inside S_key stay soft (L_anc with a = --q0_soft_weight 10 in
              the arc fit, extra "s2_q0_soft"). Every locked row gets an id ("s2_lock_id") for the bit-identity check.
              MoGe(I_key) is aligned to MoGe(R_orig) (affine, trimmed) before the difference (MoGe's scale
              drifts between images). -> key/state.pt (rows, extras, S_key, sigma), key/depth.pt,
              key/metrics.json, key/grid_key.jpg, key/key_depth.jpg (K0 + 4 no-edit sigma renders), key/sigma.jpg
  arc_render  (plan steps 2-3) the H+ arc from K0 (make_camera_path.arc_frames: az 25, el 3.75 deg, radius x1.0625 at
              frame 80; 81 frames, frames 0..--arc_keep-1 = 0-64 kept), per frame: original render (GW render, D0),
              key-fitted render, the warped key (vse_masks.warp_key with the key-fit depth at K0 and at the frame),
              coverage of the rows seen at K0 and of Q0 (colors_precomp renders), K/G/B (warp: K = warp-valid;
              anchor: kgb_classes on the seen-row coverage), latent-group generate masks (vse_masks.generate_masks,
              G dilated --g_dilate 16 px). VACE input base rgb_anchor = warp: every warp-valid pixel from the warp
              (K, and the B ring that paste-back blends), the rest the key-fit render; anchor: the key-fit render
              (frame 0: the aligned key, border strip filled). -> arc/{rgb_orig,rgb_render,rgb_anchor,rgb_warp,wvalid,kev,
              cov,cls,mask,D0}/%05d.*, arc/stats.json (shares, G share at frame 64 vs the [3%, 35%] band, gate),
              arc/grid_masks.jpg; then the fail-fast gate; then arc/vace_request.json, arc/moge_request.json
  arc_fit     (plan steps 5-8) per candidate frame (1, 5, ..., 61): paste-back (vse_masks.paste_back) of the raw
              VACE frame over the VACE input base (K = the K source) on the B / G pixels VACE generated (blend =
              M & non-K: K pixels stay the K source even inside the latent-group mask M); D_hat = D0 + s (aligned
              MoGe(VACE) - MoGe(R_orig)) + b, one (s, b) per arc fitted on K & ~M of the accepted frames (vse_moge.arc_depth),
              U = reprojection agreement with the neighbouring frames; frames with K share >= --accept_k_share
              (0.5) are accepted. L_gen weights: G = U where D_hat exists (1 where it does not), B = --w_b, K =
              --w_k (0.25). L_d on the G pixels. Seeds from D_hat at --arc_seed_frames inside S_key. Fit
              --arc_iters (1500) from the key state (rows born in the key fit count as mature): targets K0 (x
              --key_weight 2, --arc_p_key 0.25 of the iterations) + the accepted frames, lockout + priors + L_d +
              L_anc on the soft Q0 rows; then the locked rows are compared with key/state.pt by id, bit for bit.
              -> arc_fit/state.pt, arc_fit/{targets,dhat,weight}/%05d.*, arc_fit/metrics.json,
              arc_fit/grid_targets.jpg (incl. both MoGe maps)
  eval        S2 pass (plan section 6): raw VACE PSNR on the kept pixels >= 30 dB (frames 1-64; frame 0 apart: its
              latent's mask channel samples frame 1's mask); key PSNR drop after the arc fit <= 0.3 dB; locked rows
              bit-identical; seam ratio <= 1.0 (mean over consecutive accepted targets of mean|T_i+1 - T_i| /
              mean|R_i+1 - R_i|, R = GW render); G share at frame 64 in [3%, 35%]; unchanged
              outliers (vse_s1.evaluate, fixed metric) and floater mass at the held-out training cameras + held-out
              probes, as the excess over the original model (<= 3% / <= 1%). -> metrics.json, grid_arc.jpg,
              grid_views.jpg, timing.json
Grids: grid_arc.jpg rows = arc frames 0, 13, 29, 45, 61: GW render | VACE input base | K evidence | K/G/B | VACE raw |
pasted target | D0 | D_hat | fitted render | fitted depth. arc/grid_masks.jpg rows = frames 0, 16, 32, 48, 64:
MASK_TITLES (incl. "warped key (K source)" and "warp validity"). grid_views.jpg rows = held-out training cameras + held-out probes:
Original GW | fitted render | D0 | D | |D-D0|/D0 | unchanged outliers.
"""
import json
import math
import os
import random
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..")))
sys.path.append(os.path.join(os.path.abspath(os.path.join(BASE_DIR, "..")), "submodules"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import make_camera_path as mcp
import vse_moge as vmo
import vse_s1 as s1
from beags import vse_geom as vg
from beags import vse_masks as vm
from beags.vse_anchor import AnchorState, BIRTH_SEED, fix_position_lr, COLOR_GROUPS, ROW_PARAMS

STEPS = ("key_prep", "key", "arc_render", "arc_fit", "eval")
DONE = {"key_prep": "prep/moge_request.json", "key": "key/metrics.json", "arc_render": "arc/moge_request.json",
        "arc_fit": "arc_fit/metrics.json", "eval": "metrics.json"}
# every done-file of the S2 chain in run order (GW steps + the MoGe / VACE steps of slurm/vse_s2.sh): a step that runs
# first deletes the done-files after its own, so stale downstream outputs are never reused
CHAIN = ["prep/moge_request.json", "moge_key/done.json", "key/metrics.json", "arc/moge_request.json",
         "vace/stats.json", "moge_arc/done.json", "arc_fit/metrics.json", "metrics.json"]
NEEDS = {"key": ["moge_key/done.json"], "arc_render": ["key/metrics.json"],
         "arc_fit": ["vace/stats.json", "moge_arc/done.json"], "eval": ["arc_fit/metrics.json"]}
ARC = "H+"
BORN_EARLIER = -2              # born_it of rows born in an earlier fit (load_state)
ARC_FRAMES = 81                # make_camera_path arc: 81 frames over 1.25 x the kept angle (vse_s1.ARCS)
GRID_ARC_FRAMES = [0, 13, 29, 45, 61]
EXTRA_PAD = {"vg_base_front": False, "vg_base_prune": False, "vg_orig_id": 0, "vg_lineage_id": 0, "s2_q0": False,
             "s2_q0_soft": False,
             "s2_lock_id": 0, "vg_birth": BIRTH_SEED}   # vg_birth_scale pads 0, then load_state sets the seed scales
ARC_TITLES = ["GW render (original model)",
              "VACE input base (warp: warped key on valid px; anchor: K = anchored render; frame 0 = aligned key)",
              "K evidence (warp: validity; anchor: cov of rows seen at K0)",
              "K/G/B (green K kept, yellow B band, red G generate)",
              "VACE raw", "pasted target (K = K source, rest = colour-matched VACE)", "D0 (teacher)",
              "D_hat (frame 0: D_key; magenta = none)", "fitted render (after arc fit)", "fitted depth (after arc fit)"]
VIEW_TITLES = ["Original GW", "fitted render (after arc fit)", "D0 (teacher)", "D (after arc fit)",
               "|D-D0|/D0 (0-5%)", s1.OUTLIER_TITLE]


def log(msg):
    print(f"[vse_s2] {msg}", flush=True)


def dev():
    return s1.DEV                  # tests set vse_s1.DEV = "cpu"


def add_args(parser):
    parser.add_argument("cmd", help=f"comma list of {', '.join(STEPS)} (run in this order); or 'reuse' / "
                                    f"'check_args' alone")
    s1.add_args(parser)            # loss weights, prior, seeding, lockout, evaluation flags (shared with S1/S1b)
    parser.add_argument("--run", default="",
                        help="run dir (default output/editing/vse/mip360_kitchen/s2/<hole>_<k_source>)")
    parser.add_argument("--hole", choices=["grey", "depth"], default="depth",
                        help="VACE hole content arm (S2b default depth: the grey hole drifted in the first run)")
    parser.add_argument("--k_source", choices=["warp", "anchor", "pole_a", "pole_b", "hybrid"], default="warp",
                        help="K pixels: the aligned key forward-warped into the frame (warp) or the anchored "
                             "render where rows seen at K0 cover the pixel (anchor). pole_a / pole_b / hybrid "
                             "(vse_s3 item 3, the k1 steps' directional edit-lobe hook; S2's own arc render "
                             "refuses them): K re-decided from the s/e/r evidence maps, see vse_s3.directional_k")
    parser.add_argument("--reuse_from", default="",
                        help="'reuse' command: copy prep/ + moge_key/ of this run dir (validated) into --run")
    parser.add_argument("--reuse_unchecked", action="store_true",
                        help="'reuse': accept a source whose model / key camera cannot be checked (no render check)")
    parser.add_argument("--keyframe", default="output/editing/vace/mip360_kitchen/smoke/keyframe.png")
    parser.add_argument("--force", action="store_true", help="rerun steps whose done-file exists")
    # key (plan step 1)
    parser.add_argument("--n_sigma", type=int, default=20, help="teacher renders for sigma_MoGe (plan 0.6)")
    parser.add_argument("--sigma", type=float, default=None, help="override sigma_MoGe (relative depth noise)")
    parser.add_argument("--sigma_near_mult", type=float, default=2.0,
                        help="sigma_MoGe on pixels with D0 <= this x the pivot depth only (0: all pixels, the S2 "
                             "value)")
    parser.add_argument("--sigma_floor", type=float, default=0.015,
                        help="S2c: per-band sigma_MoGe is at least this (the key's MoGe alignment error is unmeasured)")
    parser.add_argument("--depth_bands", default="0.75,1,1.25,1.5,2,3",
                        help="S2c: D0 band edges (x the pivot depth) of the per-band sigma and the MoGe detrend")
    parser.add_argument("--key_detrend", type=int, default=1,
                        help="S2c: 1 = remove the per-D0-band median of the aligned MoGe difference (key and arc)")
    parser.add_argument("--s_max_cells", type=float, default=2e7,
                        help="S2c: the key step stops when the S_key grid has more cells (a bad sigma / Cg)")
    parser.add_argument("--sigma_k", type=float, default=3.0, help="Cg / appearance-only / gate threshold x sigma")
    parser.add_argument("--cg_min_px", type=int, default=400, help="Cg components below this are dropped")
    parser.add_argument("--moge_align", choices=["affine", "none"], default="affine",
                        help="align MoGe(edited) to MoGe(original) before the difference (key and arc)")
    parser.add_argument("--align_key", type=int, default=1,
                        help="1: similarity-align the Qwen key to the K0 render on edges (identity when aligned)")
    parser.add_argument("--key_iters", type=int, default=3000)
    parser.add_argument("--key_time_s", type=float, default=300.0, help="time limit of the key fit")
    parser.add_argument("--key_dc_lr", type=float, default=0.01,
                        help="f_dc lr of the key fit (f_rest / 20), decayed by --key_color_decay; 0 = --ft_dc_lr")
    parser.add_argument("--key_color_decay", type=float, default=0.1, help="colour lr factor at the end of the fit")
    parser.add_argument("--key_rest_lr_mult", type=float, default=0.0,
                        help="S2c: f_rest lr = this x --key_dc_lr in the key fit (0: frozen; a single-view fit would "
                             "put the recolour into view-dependent SH, which Q0 then locks)")
    parser.add_argument("--key_plateau", type=int, default=200, help="plateau window (its) of the key fit; 0 = off")
    parser.add_argument("--key_plateau_rel", type=float, default=0.002,
                        help="stop when the photo loss improved by less than this (relative) over a window")
    parser.add_argument("--prune_until_frac", type=float, default=0.8,
                        help="key + arc fits: last prune (grace 0, veto) at this share of the iterations, then "
                             "no more pruning (1 = the S2 behaviour: prune to the end + post-fit prune)")
    parser.add_argument("--s2_xyz_lr0", type=float, default=1.0, help="xyz lr factor (S1b value)")
    parser.add_argument("--s2_xyz_lr_decay", type=float, default=0.1)
    parser.add_argument("--s2_s_xyz_mult", type=float, default=3.0, help="xyz step x this for rows in S (S1b)")
    parser.add_argument("--q0_ratio", type=float, default=0.8,
                        help="Q0: mean alphaT per covered pixel at K0 / its max over K0 and the training cameras")
    parser.add_argument("--q0_angle", type=float, default=60.0, help="Q0: max angle (deg) of normal vs K0 ray")
    parser.add_argument("--q0_footprint", type=float, default=4.0, help="Q0: min footprint at K0 (pixels)")
    parser.add_argument("--q0_opacity", type=float, default=0.1)
    parser.add_argument("--q0_min_mass", type=float, default=0.25,
                        help="Q0: min sum of alphaT at K0 (pixels' worth): rows hidden in every view score ratio 1")
    parser.add_argument("--q0_train_stride", type=int, default=2, help="Q0: every n-th training camera for the max")
    parser.add_argument("--q0_soft_weight", type=float, default=10.0, help="L_anc weight a of Q0 rows inside S_key")
    # arc (plan steps 2-8)
    parser.add_argument("--arc_keep", type=int, default=65, help="kept arc frames 0..n-1 (VidSplat 25%% tail)")
    parser.add_argument("--k_cov", type=float, default=0.9)
    parser.add_argument("--k_alpha", type=float, default=0.5)
    parser.add_argument("--g_cov", type=float, default=0.1)
    parser.add_argument("--ring_px", type=int, default=8, help="B ring around non-K pixels; paste-back colour ring")
    parser.add_argument("--hole_px", type=int, default=16, help="non-K holes / K specks up to this size are removed")
    parser.add_argument("--g_dilate", type=int, default=16, help="G dilation of the VACE generate mask (px)")
    parser.add_argument("--feather_px", type=int, default=8, help="inward feather of the paste-back blend")
    parser.add_argument("--accept_k_share", type=float, default=0.5)
    parser.add_argument("--arc_iters", type=int, default=1500)
    parser.add_argument("--arc_dc_lr", type=float, default=0.005,
                        help="f_dc lr of the arc fit (decayed by --key_color_decay); 0 = --ft_dc_lr")
    parser.add_argument("--arc_rest_lr_mult", type=float, default=0.05, help="f_rest lr = this x --arc_dc_lr")
    parser.add_argument("--arc_time_s", type=float, default=420.0)
    parser.add_argument("--arc_p_key", type=float, default=0.25, help="share of arc-fit iterations on K0")
    parser.add_argument("--key_weight", type=float, default=2.0, help="photometric weight of K0 in the arc fit")
    parser.add_argument("--w_b", type=float, default=0.25, help="L_gen weight of B pixels")
    parser.add_argument("--w_k", type=float, default=0.25, help="L_gen weight of K pixels")
    parser.add_argument("--arc_seed_frames", default="33,61", help="accepted frames whose D_hat seeds Gaussians")
    parser.add_argument("--g_share_band", type=float, nargs=2, default=[0.03, 0.35])
    # K source (S2b)
    parser.add_argument("--warp_tol", type=float, default=0.02, help="warp K: relative depth agreement")
    parser.add_argument("--warp_edge_rel", type=float, default=0.03, help="warp K: depth-edge threshold (3x3)")
    parser.add_argument("--warp_stretch_px", type=float, default=2.0, help="warp K: max splat spacing (px)")
    parser.add_argument("--seen_mass", type=float, default=0.5,
                        help="anchor K: rows seen at K0 = sum of alphaT at K0 >= this (pixels' worth)")
    # fail-fast gate before VACE (S2b)
    parser.add_argument("--gate", type=int, default=1, help="1: stop arc_render before VACE on a broken mask")
    parser.add_argument("--gate_k1", type=float, default=0.5, help="gate: min K share at frame 1")
    parser.add_argument("--gate_g_band", type=float, nargs=2, default=[0.01, 0.60],
                        help="gate: G share at the last kept frame")
    # pass bars
    parser.add_argument("--pass_vace_k_psnr", type=float, default=30.0)
    parser.add_argument("--pass_key_drop", type=float, default=0.3)
    parser.add_argument("--pass_seam", type=float, default=1.0)


# ====================================================================== files
class Run:
    def __init__(self, root):
        self.root = root

    def __call__(self, *parts):
        return os.path.join(self.root, *parts)

    def mk(self, *parts):
        p = self(*parts)
        os.makedirs(p, exist_ok=True)
        return p


def load_img(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != tuple(size):
        im = im.resize(tuple(size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0


def save_png(path, t):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                    ).save(path)


def save_mask(path, m):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(m.detach().cpu().numpy().astype(np.uint8) * 255).save(path)


def load_mask(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("L")) >= 128)


def save_cls(path, cls):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(cls.detach().cpu().numpy().astype(np.uint8)).save(path)


def load_cls(path):
    return torch.from_numpy(np.asarray(Image.open(path)).astype(np.int8))


def load_npy(path):
    return torch.from_numpy(np.load(path).astype(np.float32))


def dump(path, obj):
    s1.dump(path, obj)


def update_timing(run, name, seconds):
    p = run("timing.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = round(seconds, 1)
    with open(p, "w") as f:
        json.dump(d, f, indent=1)


# ====================================================================== model state
def save_state(path, g, anc, meta):
    """Rows, 3D filter and extras of g. The lock references (vse_lock_*, a second copy of every parameter) are left
    out: after assert_locked_intact they equal the parameters on the locked rows, and AnchorState rebuilds them from
    the parameters on load (~0.3 GB instead of ~0.5 GB for kitchen's 0.93 M rows)."""
    anc.assert_locked_intact()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"tensors": {a: getattr(g, a).detach().cpu() for a in s1._attrs(g)},
                "filter_3D": g.filter_3D.detach().cpu(), "active_sh_degree": int(g.active_sh_degree),
                "extras": {k: v.detach().cpu() for k, v in g.extras.items() if not k.startswith("vse_lock_")},
                "extras_default": dict(g._extras_default), "meta": meta}, path)
    log(f"state -> {path} ({g._xyz.shape[0]} rows)")


def load_state(ctx, path, seed=None):
    """Trainable model from save_state (fresh optimizer, spatial_lr_scale fixed), seed rows appended (as
    vse_s1.fresh_model: born_it 0, own 3D filter, no flags). Rows born in the saved fit (its seeds and densify
    children, born_it >= 0) get born_it = BORN_EARLIER (-2): the new fit restarts its iteration count at 1, so their
    old birth iterations would read as newborns of this fit (prune grace, densify_new_in_S); < 0 means "mature, keep
    the saved 3D filter", as for the original rows (-1). Birth log (vg_birth / vg_birth_scale): kept from the state;
    a state saved before the log gets BIRTH_ORIGINAL and the current scales on its rows (AnchorState); seed rows get
    BIRTH_SEED and their own scales. Returns (g, anc, state dict)."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    d = dev()
    tensors = {k: v.to(d) for k, v in st["tensors"].items()}
    filt = st["filter_3D"].to(d)
    n0 = filt.shape[0]
    tensors, filt, m = s1.with_seed_rows(ctx, tensors, filt, seed)
    g = s1._new_model(ctx.g0, tensors, filt)
    g.active_sh_degree = st["active_sh_degree"]
    fix_position_lr(g, ctx.extent)
    g.training_setup(ctx.opt_ft)
    for k, v in st["extras"].items():
        if k.startswith("vse_"):
            continue
        pad = torch.full((m, *v.shape[1:]), EXTRA_PAD.get(k, 0), dtype=v.dtype)
        g.register_extra(k, torch.cat([v, pad]).to(d), st["extras_default"].get(k, "parent"))
    anc = AnchorState(g)                                   # vse_* (lock refs = the loaded parameters) ...
    for k, v in st["extras"].items():                      # ... then the saved values on the saved rows
        if not k.startswith("vse_"):
            continue
        if k not in g.extras:
            g.register_extra(k, torch.cat([v, v[:0].new_zeros((m, *v.shape[1:]))]).to(d),
                             st["extras_default"].get(k, "parent"))
        g.extras[k][:n0] = v.to(d)
    born = anc.born_it
    born[:n0] = torch.where(born[:n0] >= 0, torch.full_like(born[:n0], BORN_EARLIER), born[:n0])
    if m:
        new = torch.zeros(n0 + m, dtype=torch.bool, device=d)
        new[n0:] = True
        anc.born_it[new] = 0
        anc.mark_birth(new, BIRTH_SEED)
        anc.compute_3D_filter(ctx.filter_cams, rows=new)
    anc.assert_locked_intact()
    return g, anc, st


def pack_support(S):
    return None if S is None else {"occ": S.occ.cpu(), "origin": S.origin.cpu(), "voxel": float(S.voxel)}


def unpack_support(p):
    return None if p is None else vg.SupportGrid(p["occ"].to(dev()), p["origin"].to(dev()), p["voxel"])


@torch.no_grad()
def locked_rows_check(key_st, g):
    """Rows locked at the key step (s2_lock_id > 0) vs the same ids in g: colour groups of colour-locked rows and
    geometry groups (+ filter_3D) of geometry-locked rows, bit for bit."""
    ex = key_st["extras"]
    id0 = ex["s2_lock_id"]
    id1 = g.extras["s2_lock_id"].detach().cpu()
    r0 = torch.nonzero(id0 > 0).squeeze(1)
    r0 = r0[torch.argsort(id0[r0])]
    r1 = torch.nonzero(id1 > 0).squeeze(1)
    r1 = r1[torch.argsort(id1[r1])]
    out = {"locked_ids_key": int(r0.numel()), "locked_ids_now": int(r1.numel())}
    if r0.numel() != r1.numel() or not torch.equal(id0[r0], id1[r1]):
        out.update({"same_ids": False, "all_equal": False})
        return out
    out["same_ids"] = True
    lc, lg = ex["vse_locked_color"][r0], ex["vse_locked_geom"][r0]
    eq = {}
    for grp, attr in ROW_PARAMS.items():
        if attr not in key_st["tensors"]:
            continue
        rows = lc if grp in COLOR_GROUPS else lg
        a0 = key_st["tensors"][attr][r0][rows]
        a1 = getattr(g, attr).detach().cpu()[r1][rows]
        eq[grp] = bool(torch.equal(a0, a1))
    eq["filter_3D"] = bool(torch.equal(key_st["filter_3D"][r0][lg], g.filter_3D.detach().cpu()[r1][lg]))
    out.update({"locked_color_rows": int(lc.sum()), "locked_geom_rows": int(lg.sum()), "equal": eq,
                "all_equal": all(eq.values())})
    return out


# ====================================================================== context
def make_ctx(dataset, pipe, opt, args, teacher=True):
    from beags.common import load_model
    from beags.vse_io import robust_colmap_io
    t0 = time.time()
    with robust_colmap_io():           # S3: concurrent jobs share <dataset>/sparse/0/points3D.ply (job 65317674)
        scene, g0 = load_model(dataset, args.iteration, with_labels=False)
    for p in (g0._xyz, g0._features_dc, g0._features_rest, g0._opacity, g0._scaling, g0._rotation):
        p.requires_grad_(False)
    ctx = s1.Ctx(scene=scene, g0=g0, pipe=pipe, opt=opt, args=args, t0=t0, deadline=1e9,
                 extent=float(scene.cameras_extent), it_per_s=None)
    log(f"loaded {g0.get_xyz.shape[0]} Gaussians, extent {ctx.extent:.3f}, {time.time() - t0:.1f} s")
    init_ctx(ctx, teacher)
    return ctx


def init_ctx(ctx, teacher=True):
    """vse_s1 setup (teacher=False: cameras only) + the held-out split (every heldout_every-th training camera)."""
    if teacher:
        s1.setup(ctx)
    else:
        s1.build_cameras(ctx)
    a = ctx.args
    held = ctx.train[::max(1, a.heldout_every)]
    names = {c.image_name for c in held}
    ctx.held = held
    ctx.prior_cams = [c for c in ctx.train if c.image_name not in names]
    ctx.key_size = (int(ctx.key.image_width), int(ctx.key.image_height))
    log(f"{len(held)} training cameras held out of the prior, {len(ctx.prior_cams)} feed it")


def arc_cams(ctx):
    """All 81 H+ arc cameras from K0 (frame 0 = ctx.key; the accepted frames are vse_s1's teacher cameras)."""
    fovx, fovy, W, H = ctx.key_fov
    az, el, rs = s1.ARCS[ARC]
    frames, _, meta = mcp.arc_frames(ctx.w2c_key, ctx.pivot_depth, ctx.up, az, el, rs, ARC_FRAMES)
    acc = {c.image_name: c for c in ctx.arcs[ARC]}
    cams = []
    for k, w2c in enumerate(frames):
        name = ctx.key.image_name if k == 0 else f"arc_{ARC}/{k:02d}"
        cams.append(acc.get(name) or vg.make_camera(w2c, fovx, fovy, W, H, name, 21000 + k))
    return cams, meta


def accepted_frames(ctx):
    return [k for k in s1.ACCEPTED if 0 < k < ctx.args.arc_keep]


# ====================================================================== rendering helpers
@torch.no_grad()
def render_np(cam, g, pipe, colors=None):
    """No-grad render -> rgb (3, H, W) clamped, D (H, W) with 0 where A < 0.5, A (H, W)."""
    o = vg.render_geom(cam, g, pipe, colors=colors)
    D = torch.where(o["A"] < vg.A0_MIN, torch.zeros_like(o["D"]), o["D"])
    return o["rgb"].clamp(0, 1), D, o["A"]


@torch.no_grad()
def vis_stats(cam, g, pipe):
    """render_ours(vis=True) -> (P, 5) [sum T, covered px, footprint px, max labelled alphaT, sum alphaT] or None when
    the vis rasterizer (diff_gaussian_rasterization_ours_beags) is not there."""
    try:
        from gaussian_renderer.ours import render_ours
        pkg = render_ours(cam, g, pipe, torch.zeros(3, device=g.get_xyz.device), vis=True)
        return pkg["vis"]
    except ImportError as e:
        log(f"vis render unavailable ({e}); Q0 falls back to radii")
        return None


def _rotmat(q):
    q = F.normalize(q, dim=-1)
    r, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
                        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
                        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


@torch.no_grad()
def gaussian_normals(g):
    """World normal of every row: the rotation axis of its smallest scale."""
    R = _rotmat(g._rotation.detach())
    idx = g.get_scaling.detach().argmin(1)
    return R[torch.arange(R.shape[0], device=R.device), :, idx]


@torch.no_grad()
def q0_rows(ctx, g):
    """Q0 (plan 1.4), with the plan's "sum alphaT(key) / sum alphaT(all training cameras + key) >= 0.8" read per
    covered pixel: a literal sum over cameras would leave almost no row in Q0 (a row seen by n training cameras
    scores ~1/(n+1)), so ratio = (alphaT per covered pixel at K0) / (its max over K0 and every --q0_train_stride-th
    training camera): the row is about as visible at K0 as in its best view (not occluded, not grazing). Plus normal
    vs K0 ray < --q0_angle, footprint at K0 >= --q0_footprint px, opacity >= --q0_opacity, and a blend mass at K0
    (sum of alphaT) >= --q0_min_mass (a row hidden in every view would otherwise score ratio 1)."""
    a = ctx.args
    xyz = g.get_xyz.detach()
    op = g.get_opacity.detach()[:, 0]
    C = vg.View.from_camera(ctx.key).centre.to(xyz)
    cos = (gaussian_normals(g) * F.normalize(xyz - C, dim=-1)).sum(-1).abs()
    ang = cos >= math.cos(math.radians(a.q0_angle))
    vk = vis_stats(ctx.key, g, ctx.pipe)
    if vk is None:
        o = vg.render_geom(ctx.key, g, ctx.pipe)
        foot = o["pkg"]["radii"].float() ** 2 * math.pi
        seen = o["pkg"]["radii"] > 0
        q0 = seen & ang & (foot >= a.q0_footprint) & (op >= a.q0_opacity)
        return q0, {"mode": "radii fallback (no vis)", "q0": int(q0.sum()), "seen": int(seen.sum())}
    per = vk[:, 4] / vk[:, 1].clamp_min(1)
    best = per.clone()
    for cam in ctx.train[::max(1, a.q0_train_stride)]:
        v = vis_stats(cam, g, ctx.pipe)
        best = torch.maximum(best, v[:, 4] / v[:, 1].clamp_min(1))
    ratio = per / best.clamp_min(1e-12)
    seen = vk[:, 4] > 0
    crit = {"seen_at_key": seen, "mass": vk[:, 4] >= a.q0_min_mass, "ratio": ratio >= a.q0_ratio, "angle": ang,
            "footprint": vk[:, 2] >= a.q0_footprint, "opacity": op >= a.q0_opacity}
    q0 = seen.clone()
    for m in crit.values():
        q0 &= m
    info = {"mode": "vis", "q0": int(q0.sum()), **{f"pass_{k}": int(v.sum()) for k, v in crit.items()},
            "ratio_median_seen": float(ratio[seen].median()) if bool(seen.any()) else None,
            "train_cams": len(ctx.train[::max(1, a.q0_train_stride)])}
    return q0, info


def support_from_cg(view, D_key, D0, Cg, voxel, dilate):
    """S_key: voxels of the D_key and D0 points of the Cg pixels, dilated. None without Cg pixels."""
    if not bool(Cg.any()):
        return None
    p1, _, _ = vg.backproject(view, torch.where(Cg, D_key, torch.zeros_like(D_key)))
    p2, _, _ = vg.backproject(view, torch.where(Cg, D0, torch.zeros_like(D0)))
    return vg.SupportGrid.from_points(torch.cat([p1, p2]), voxel, dilate=dilate)


def seeds_from(view, D_hat, D_ref, mask, rgb, S, a, sigma):
    """vse_geom.seed_points inside S -> (seed dict or None, count)."""
    if S is None or not a.seed_from_depth:
        return None, 0
    x, col, spc = vg.seed_points(view, D_hat, D_ref, mask, rgb, a.seed_stride, a.seed_gap, a.seed_noise_k * sigma)
    ins = S.contains(x)
    return {"xyz": x[ins], "rgb": col[ins], "spacing": spc[ins]}, int(ins.sum())


def key_seeds(ctx, view, D_key, D0, Cg, I_key, S, sigma):
    """The key fit's seed rows (step_key; vse_s3 --fan_start orig builds its start the same way): seed_from_depth of
    the key's differential depth D_key on Cg inside S, D_ref = D0, colours from the aligned key. -> (seeds, count)."""
    return seeds_from(view, D_key, D0, Cg, I_key, S, ctx.args, float(sigma))


@torch.no_grad()
def key_lockout(ctx, g, anc, S):
    """The key fit's lockout (step_key; vse_s3 --fan_start orig): geometry of the ORIGINAL rows outside S grown by
    --lockout_dilate voxels is locked (every original row without S). Returns the locked mask."""
    lk = s1.lockout_rows(g, S, ctx.args.lockout_dilate) if S is not None else g.extras["vg_orig_id"] > 0
    anc.lock(lk, color=False, geom=True)
    return lk


def cat_seeds(seeds):
    seeds = [s for s in seeds if s is not None and s["xyz"].shape[0]]
    if not seeds:
        return None
    return {k: torch.cat([s[k] for s in seeds]) for k in ("xyz", "rgb", "spacing")}


def key_target(ctx, I_key, D_key, Cg, weight=None, valid=None, cam=None):
    """K0 target; valid (H, W): the pixels the aligned key covers (photometric weight 0 elsewhere). cam (vse_s3 G3):
    another key camera (K1); default ctx.key = byte-identical to before the parameter."""
    cam = ctx.key if cam is None else cam
    cam.original_image = I_key.float().cpu()
    t = {"cam": cam, "rgb": I_key.half().cpu(), "name": cam.image_name, "kind": "key",
         "D_hat": D_key.cpu(), "D_mask": (Cg & valid.to(Cg.device)).cpu() if valid is not None else Cg.cpu(),
         "U": None}
    if weight is not None:
        t["weight"] = float(weight)
    if valid is not None and not bool(valid.all()):
        t["W"] = valid.float().cpu()
    return t


def load_key(run, W, H):
    """The aligned key (key/keyframe_aligned.png, written by the key step; the raw keyframe before it) and its valid
    mask (pixels the alignment warp covers). -> (I_key (3, H, W), valid (H, W) bool, path)."""
    p = run("key", "keyframe_aligned.png")
    if not os.path.exists(p):
        p = run("prep", "keyframe.png")
        return load_img(p, (W, H)), torch.ones(H, W, dtype=torch.bool), p
    vp = run("key", "align_valid.png")
    valid = load_mask(vp) if os.path.exists(vp) else torch.ones(H, W, dtype=torch.bool)
    return load_img(p, (W, H)), valid, p


def color_lr(a, lr, rest_mult=1 / 20.0):
    return None if not lr or lr <= 0 else (float(lr), float(a.key_color_decay), float(rest_mult))


def prune_until(a, n_iters):
    return None if a.prune_until_frac >= 1 else max(1, int(round(a.prune_until_frac * n_iters)))


def prune_until_time(a, time_limit):
    """The final prune also fires at prune_until_frac of the fit's time limit (S2c), so a time-limited fit repairs."""
    return None if a.prune_until_frac >= 1 or not time_limit else a.prune_until_frac * float(time_limit)


def band_edges(ctx):
    a = ctx.args
    return [float(x) * ctx.pivot_depth for x in a.depth_bands.split(",") if x.strip()]


def near_max_of(ctx):
    a = ctx.args
    return a.sigma_near_mult * ctx.pivot_depth if a.sigma_near_mult > 0 else None


def sigma_of_meta(meta):
    """The sigma the key step used: SigmaBands (S2c) or a float (--sigma, older runs)."""
    sb = meta.get("sigma_bands")
    return vmo.SigmaBands.from_dict(sb) if sb else meta["sigma"]


@torch.no_grad()
def psnr_dc_only(cam, g, pipe, target, mask):
    """PSNR of the SH degree-0 render (f_dc only) against target: the key PSNR must not come from view-dependent SH."""
    deg = g.active_sh_degree
    g.active_sh_degree = 0
    try:
        rgb, _, _ = render_np(cam, g, pipe)
    finally:
        g.active_sh_degree = deg
    return vm.psnr_on(rgb, target, mask)


def depth_range(D0):
    v = D0 > 0
    if not bool(v.any()):
        return 0.0, 1.0
    q = torch.quantile(D0[v].float()[torch.randperm(int(v.sum()))[:1_000_000]], torch.tensor([0.02, 0.98]))
    return float(q[0]), float(q[1])


def dtile(D, lo, hi):
    D = D.detach().float().cpu()
    return s1._pil_cmap(D, lo, hi, D > 0)


def gray_tile(x, lo=0.0, hi=1.0, cmap="gray"):
    return s1._pil_cmap(x.detach().float().cpu(), lo, hi, None, cmap, False)


def cls_tile(cls):
    return Image.fromarray(vm.class_image(cls))


def held_grid_cams(ctx, eval_train):
    """>= GRID_MIN_VIEWS grid views: held-out training cameras (3) + held-out probes (2); when fewer exist, more
    held-out probes, then prior cameras ("filler", returned apart: they are not in the held-out metrics)."""
    s1.warn_few_probes(ctx, "S2")
    g_probes = ctx.probe_held[:2]
    g_train = s1.spread_pick(eval_train, max(3, s1.GRID_MIN_VIEWS - len(g_probes)))
    need = s1.GRID_MIN_VIEWS - len(g_train) - len(g_probes)
    if need > 0:
        g_probes = ctx.probe_held[:2 + need]
        need = s1.GRID_MIN_VIEWS - len(g_train) - len(g_probes)
    filler = s1.spread_pick(ctx.prior_cams, need) if need > 0 else []
    return g_train + g_probes, filler


# ====================================================================== steps
def step_key_prep(ctx, run):
    a = ctx.args
    run.mk("prep", "sigma")
    W, H = ctx.key_size
    rgb, D0, _ = render_np(ctx.key, ctx.g0, ctx.pipe)
    save_png(run("prep", "key_orig.png"), rgb)
    np.save(run("prep", "key_D0.npy"), D0.float().cpu().numpy())
    kf = load_img(a.keyframe)
    if tuple(kf.shape[1:]) != (H, W):
        log(f"keyframe {tuple(kf.shape[1:])} != K0 {(H, W)}: resized")
    save_png(run("prep", "keyframe.png"), load_img(a.keyframe, (W, H)))
    fov_key = math.degrees(ctx.key_fov[0])
    items = [{"image": run("prep", "key_orig.png"), "out": run("moge_key", "key_orig.npy"), "fov_x_deg": fov_key},
             {"image": run("prep", "keyframe.png"), "out": run("moge_key", "keyframe.npy"), "fov_x_deg": fov_key}]
    cams = s1.spread_pick(ctx.train, a.n_sigma)
    for i, cam in enumerate(cams):
        rgb, D0, _ = render_np(cam, ctx.g0, ctx.pipe)
        save_png(run("prep", "sigma", f"{i:02d}.png"), rgb)
        np.save(run("prep", "sigma", f"{i:02d}_D0.npy"), D0.float().cpu().numpy())
        items.append({"image": run("prep", "sigma", f"{i:02d}.png"), "out": run("moge_key", f"sigma_{i:02d}.npy"),
                      "fov_x_deg": math.degrees(cam.FoVx)})
    dump(run("prep", "info.json"), {"sigma_cams": [c.image_name for c in cams], "key_fov_x_deg": fov_key,
                                    "key_size": [W, H], "keyframe": os.path.abspath(a.keyframe),
                                    "model": os.path.abspath(a.model_path) if getattr(a, "model_path", "") else "",
                                    "iteration": getattr(a, "iteration", None),
                                    "key_path": os.path.abspath(a.key_path), "key_index": a.key_index})
    vm.write_request(run("prep", "moge_request.json"), "moge", vm.moge_request(items, run("moge_key", "done.json")))
    return {"images": len(items)}


def step_key(ctx, run):
    a, d = ctx.args, dev()
    W, H = ctx.key_size
    info = json.load(open(run("prep", "info.json")))
    t0 = time.time()
    # sigma_MoGe on the teacher renders (plan 0.6); S2b: near pixels only (D0 <= sigma_near_mult x pivot depth)
    pairs = [(load_npy(run("moge_key", f"sigma_{i:02d}.npy")), load_npy(run("prep", "sigma", f"{i:02d}_D0.npy")))
             for i in range(len(info["sigma_cams"]))]
    near_max = near_max_of(ctx)
    sig_est, sig_per, sig_all, sig_all_per = None, [], None, []
    try:
        sig_all, sig_all_per = vmo.mono_sigma(pairs)
    except ValueError as e:                                    # no render with enough MoGe/teacher pixels
        log(f"sigma_MoGe (all pixels) not measured: {e}")
    if near_max is None:
        sig_est, sig_per = sig_all, sig_all_per
    else:
        try:
            sig_est, sig_per = vmo.mono_sigma(pairs, near_max=near_max)
        except ValueError as e:
            log(f"sigma_MoGe (near pixels) not measured: {e}")
    sigma = a.sigma if a.sigma is not None else sig_est
    if sigma is None:
        raise SystemExit("no sigma renders and no --sigma")
    # S2c: sigma as a function of D0 (per band, floored), unless --sigma fixes one value
    edges = band_edges(ctx)
    band_info = None
    if a.sigma is None:
        try:
            sigma, band_info = vmo.band_sigma(pairs, edges, near_max=near_max, floor=a.sigma_floor, scalar=sig_est)
        except ValueError as e:
            log(f"per-band sigma not measured ({e}): one value {sigma}, floor {a.sigma_floor}")
            sigma = max(float(sigma), a.sigma_floor)
    log(f"sigma_MoGe {sig_est} over {len(sig_per)} renders, D0 <= {near_max} (all pixels: {sig_all}); used "
        f"{sigma.to_dict() if isinstance(sigma, vmo.SigmaBands) else sigma}")
    # the Qwen key, similarity-aligned to the K0 render (S2b --align_key; identity when already aligned)
    I_raw = load_img(run("prep", "keyframe.png"), (W, H))
    R_orig = load_img(run("prep", "key_orig.png"), (W, H))
    if a.align_key:
        I_al, valid_al, ainfo = vm.align_key(R_orig, I_raw)
    else:
        I_al, valid_al, ainfo = I_raw.clone(), torch.ones(H, W, dtype=torch.bool), {"applied": False, "s": 1.0,
                                                                                     "tx": 0.0, "ty": 0.0}
    ainfo["enabled"] = bool(a.align_key)
    log(f"key alignment: {json.dumps(ainfo)}")
    save_png(run("key", "keyframe_aligned.png"), I_al)
    save_mask(run("key", "align_valid.png"), valid_al)
    dump(run("key", "align.json"), ainfo)
    # differential key depth and Cg (plan 1.1); MoGe(I_key) takes the alignment warp too
    D0 = ctx.teacher.get(ctx.key.image_name, d)["D0"]
    Mk, Mo = load_npy(run("moge_key", "keyframe.npy")), load_npy(run("moge_key", "key_orig.npy")).to(d)
    if ainfo.get("applied"):
        Mk_w, _ = vm.similarity_warp(Mk[None], ainfo["s"], ainfo["tx"], ainfo["ty"])
        Mv, _ = vm.similarity_warp((Mk > 0).float()[None], ainfo["s"], ainfo["tx"], ainfo["ty"])
        Mk = torch.where((Mv[0] > 0.999) & valid_al, Mk_w[0], torch.zeros_like(Mk))
    Mk = Mk.to(d)
    D_key, Cg, kinfo = vmo.key_depth(Mk, Mo, D0, sigma, a.sigma_k, a.cg_min_px, align=a.moge_align == "affine",
                                     near_max=near_max, detrend_edges=edges if a.key_detrend else None)
    log(f"key depth: {json.dumps(kinfo)}")
    I_key = I_al.to(d)
    valid_al = valid_al.to(d)
    view = vg.View.from_camera(ctx.key).to(d)
    voxel = a.s_voxel_cm / 100 * a.units_per_m
    S = support_from_cg(view, D_key, D0, Cg, voxel, a.s_dilate)
    s_cells = int(S.occ.numel()) if S is not None else 0
    if s_cells > a.s_max_cells:                                # fail fast: a bad sigma / Cg (S2c)
        raise SystemExit(f"[vse_s2] S_key grid {tuple(S.occ.shape)} = {s_cells / 1e6:.1f} M cells > --s_max_cells "
                         f"{a.s_max_cells / 1e6:.1f} M (Cg {100 * kinfo['cg_share']:.1f}% of K0, D0 up to "
                         f"{kinfo['cg_D0_max']}); check sigma / --depth_bands / --sigma_floor")
    if S is not None:
        ctx.teacher.set_support(S)
        log(f"S_key: {int(S.occ.sum())} voxels of {voxel:.3f} units ({S.volume:.4f} units^3)")
    else:
        log("WARNING: Cg is empty: no S_key, no seeds, no L_d; every original row gets locked geometry")
    seed, n_seed = key_seeds(ctx, view, D_key, D0, Cg, I_key, S, sigma)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    g, anc = s1.fresh_model(ctx, seed=seed)
    lk = key_lockout(ctx, g, anc, S)
    log(f"key fit: {n_seed} seeds, lockout {int(lk.sum())} rows (geometry), {g._xyz.shape[0]} rows")
    rgb0, _, _ = render_np(ctx.key, ctx.g0, ctx.pipe)
    psnr_orig = vm.psnr_on(rgb0, I_key, valid_al)
    kt = key_target(ctx, I_key, D_key, Cg, valid=valid_al)
    plateau = (a.key_plateau, a.key_plateau_rel, 0.3) if a.key_plateau > 0 else None
    stats = s1.fit(ctx, g, anc, [kt], a.key_iters, priors=True, support=S, xyz_lr0=a.s2_xyz_lr0,
                   xyz_decay=a.s2_xyz_lr_decay, p_key=1.0, time_limit=a.key_time_s, tag="[S2 key]",
                   prior_cams=ctx.prior_cams, lambda_d=a.lambda_d, d_ramp_frac=a.d_ramp_frac,
                   s_xyz_mult=a.s2_s_xyz_mult if S is not None else 1.0,
                   color_lr=color_lr(a, a.key_dc_lr, a.key_rest_lr_mult), prune_until=prune_until(a, a.key_iters),
                   prune_until_time=prune_until_time(a, a.key_time_s), plateau=plateau)
    rgb1, D1, _ = render_np(ctx.key, g, ctx.pipe)
    psnr_key = vm.psnr_on(rgb1, I_key, valid_al)
    psnr_key_dc = psnr_dc_only(ctx.key, g, ctx.pipe, I_key, valid_al)
    psnr_key_raw = vm.psnr_on(rgb1, I_raw.to(d))
    log(f"K0 PSNR vs the aligned key {psnr_key:.2f} dB (SH degree 0 only {psnr_key_dc:.2f} dB; raw keyframe "
        f"{psnr_key_raw:.2f} dB, original model {psnr_orig:.2f} dB); target >= 28 dB")
    # Q0 and the locks (plan 1.4)
    with torch.no_grad():
        q0, qinfo = q0_rows(ctx, g)
        in_s = S.contains(g._xyz.detach()) if S is not None else torch.zeros_like(q0)
        anc.lock(q0, color=True, geom=False)
        anc.lock(q0 & ~in_s, color=False, geom=True)
        soft = q0 & in_s & ~anc.locked_geom
        g.register_extra("s2_q0", q0.clone(), "zero")
        g.register_extra("s2_q0_soft", soft.clone(), "zero")
        anc.take_snapshot(soft)
        ids = torch.zeros(g._xyz.shape[0], dtype=torch.int64, device=d)
        lck = anc.locked_any
        ids[lck] = torch.arange(1, int(lck.sum()) + 1, device=d)
        g.register_extra("s2_lock_id", ids, "zero")
        anc.assert_locked_intact()
    qinfo.update({"q0_in_S_soft": int(soft.sum()), "q0_geom_locked": int((q0 & anc.locked_geom).sum())})
    log(f"Q0: {json.dumps(qinfo)}; anchor {anc.summary()}")
    meta = {"S": pack_support(S), "sigma": float(sigma), "sigma_estimate": sig_est, "align": ainfo,
            "sigma_bands": sigma.to_dict() if isinstance(sigma, vmo.SigmaBands) else None}
    save_state(run("key", "state.pt"), g, anc, meta)
    torch.save({"D_key": D_key.cpu(), "Cg": Cg.cpu(), "D0": D0.cpu(), "M_key": Mk.cpu(), "M_orig": Mo.cpu()},
               run("key", "depth.pt"))
    save_mask(run("key", "cg.png"), Cg)
    # grids
    key_depth_grid(ctx, run, I_key, rgb0, Mk, Mo, D0, D_key, Cg, kinfo, pairs)
    sigma_grid(ctx, run, pairs, sig_per, float(sigma), near_max)
    key_views_grid(ctx, run, g, anc, I_key, S, stats, psnr_key, ainfo, I_raw)
    res = {"step": "S2 key", "sigma": float(sigma), "sigma_estimate": sig_est, "sigma_per_render": sig_per,
           "sigma_bands": sigma.to_dict() if isinstance(sigma, vmo.SigmaBands) else None,
           "sigma_bands_measured": band_info, "sigma_floor": a.sigma_floor,
           "sigma_near_max": near_max, "sigma_all_pixels": sig_all, "sigma_all_pixels_per_render": sig_all_per,
           "key_depth": kinfo, "S_key_voxels": int(S.occ.sum()) if S is not None else 0,
           "S_key_grid": list(S.occ.shape) if S is not None else None, "S_key_grid_cells": s_cells, "seeds": n_seed,
           "lockout_rows": int(lk.sum()), "psnr_key_original_model": psnr_orig, "psnr_key_after_key_fit": psnr_key,
           "psnr_key_after_key_fit_raw_keyframe": psnr_key_raw, "psnr_key_dc_only": psnr_key_dc,
           "psnr_key_pass_28": psnr_key is not None and psnr_key >= 28.0, "align": ainfo,
           "key_fit_lrs": {"f_dc": a.key_dc_lr or a.ft_dc_lr, "decay": a.key_color_decay,
                           "f_rest": (a.key_dc_lr * a.key_rest_lr_mult) if a.key_dc_lr else "training_setup",
                           "prune_until": prune_until(a, a.key_iters),
                           "prune_until_time_s": prune_until_time(a, a.key_time_s)},
           "fit": stats, "q0": qinfo, "anchor": anc.summary(), "warped_key_views": "not used (key-only fit)",
           "seconds": time.time() - t0}
    dump(run("key", "metrics.json"), res)
    return {"psnr_key": psnr_key, "psnr_key_dc_only": psnr_key_dc, "q0": qinfo["q0"], "cg_px": kinfo["cg_px"],
            "sigma": float(sigma), "sigma_all": sig_all}


def key_depth_grid(ctx, run, I_key, rgb0, Mk, Mo, D0, D_key, Cg, kinfo, pairs, n_other=4):
    """Row K0: the differential key depth. Rows 2-5: n_other sigma renders (training cameras, no edit) with the same
    columns read as a control: MoGe of the render, aligned MoGe in place of D_key, |aligned MoGe - D0| / D0 (the
    noise the 3 sigma Cg threshold must clear) in place of -dD/D0, no Cg, and the S_key ray mask from that view."""
    a = ctx.args
    lo, hi = depth_range(D0.cpu())
    mv = Mo > 0
    mlo, mhi = depth_range(Mo.cpu()) if bool(mv.any()) else (0, 1)
    rel = torch.where(D0 > 0, -(D_key - D0) / D0.clamp_min(1e-6), torch.zeros_like(D0)).clamp(0, 0.1)
    smask = ctx.teacher.get(ctx.key.image_name, "cpu")["s_mask"]
    rows = [("K0 (Qwen key)",
             [s1._pil_rgb(I_key.cpu()), s1._pil_rgb(rgb0.cpu()), dtile(Mk, mlo, mhi), dtile(Mo, mlo, mhi),
              dtile(D0, lo, hi), dtile(D_key, lo, hi), gray_tile(rel, 0, 0.1, "magma"), gray_tile(Cg.float()),
              gray_tile(smask.float() if smask is not None else torch.zeros_like(Cg.float()))])]
    info = json.load(open(run("prep", "info.json")))
    n = len(pairs)
    for i in (np.linspace(0, n - 1, min(n_other, n)).round().astype(int).tolist() if n else []):
        M, Dt = pairs[i]
        v = (M > 0) & (Dt > 0)
        s_, b_ = vmo.fit_affine(M[v], Dt[v]) if bool(v.any()) else (1.0, 0.0)
        Ma = torch.where(v, s_ * M + b_, torch.zeros_like(M))
        r = torch.where(v, (Ma - Dt).abs() / Dt.clamp_min(1e-6), torch.zeros_like(Dt)).clamp(max=0.1)
        lo_i, hi_i = depth_range(Dt)
        mlo_i, mhi_i = depth_range(M) if bool((M > 0).any()) else (0, 1)
        name = info["sigma_cams"][i]
        sm = ctx.teacher.get(name, "cpu")["s_mask"] if name in ctx.teacher.entries else None
        im = s1._pil_rgb(load_img(run("prep", "sigma", f"{i:02d}.png")))
        rows.append((f"{name} (no edit)", [im, im, dtile(M, mlo_i, mhi_i), dtile(M, mlo_i, mhi_i),
                                           dtile(Dt, lo_i, hi_i), dtile(Ma, lo_i, hi_i),
                                           gray_tile(r, 0, 0.1, "magma"), gray_tile(torch.zeros_like(Dt)),
                                           gray_tile(sm.float() if sm is not None else torch.zeros_like(Dt))]))
    titles = ["edited image (K0: Qwen key I_key; other rows: teacher render)", "Original GW render",
              "MoGe(edited image) (m)", "MoGe(original render) (m)", "D0 (teacher)",
              "D_key = D0 + s dMoGe (other rows: aligned MoGe s M + b)",
              "-dD/D0 (0-10%) (other rows: |aligned MoGe - D0|/D0)",
              f"Cg (-dD/D0 > {a.sigma_k:g} sigma; K0 only)", "S_key ray mask (white)"]
    s1.save_grid(run("key", "key_depth.jpg"), rows, titles, a.grid_width,
                 header=f"S2 key depth: s {kinfo['s']:.3f} units/m, MoGe(I_key) aligned to MoGe(original) by "
                        f"a {kinfo.get('align_a', 1.0):.3f}, c {kinfo.get('align_c', 0.0):.3f}; sigma "
                        f"{kinfo['sigma']:.4f} near (bar {a.sigma_k:g} sigma(D0), per-band sigma "
                        f"{[round(x, 3) for x in (kinfo.get('sigma_bands') or {}).get('sigmas', [])]}); Cg on D0 <= "
                        f"{s1.fmt(kinfo.get('near_max'), 2)}, detrend {'on' if kinfo.get('detrend_points_D0_rel_px') else 'off'}: "
                        f"{100 * kinfo['cg_share']:.1f}% of K0 ({kinfo['cg_px']} px)")


def sigma_grid(ctx, run, pairs, sig_per, sigma, near_max=None):
    rows = []
    info = json.load(open(run("prep", "info.json")))
    for i in np.linspace(0, len(pairs) - 1, min(5, len(pairs))).round().astype(int).tolist():
        M, D0 = pairs[i]
        v = (M > 0) & (D0 > 0)
        if near_max is not None:
            v &= D0 <= near_max
        s, b = vmo.fit_affine(M[v], D0[v]) if bool(v.any()) else (1.0, 0.0)
        Ma = torch.where(v, s * M + b, torch.zeros_like(M))
        r = torch.where(v, (Ma - D0).abs() / D0.clamp_min(1e-6), torch.zeros_like(D0))
        lo, hi = depth_range(D0)
        rows.append((info["sigma_cams"][i], [s1._pil_rgb(load_img(run("prep", "sigma", f"{i:02d}.png"))),
                                             dtile(Ma, lo, hi), dtile(D0, lo, hi), gray_tile(r.clamp(max=0.1), 0, 0.1,
                                                                                              "magma")]))
    if rows:
        near = "all pixels" if near_max is None else f"pixels with D0 <= {near_max:.2f} (black: excluded)"
        s1.save_grid(run("key", "sigma.jpg"), rows, ["teacher render (original model)", "MoGe aligned (s M + b)",
                                                     "D0 (teacher)", "|aligned MoGe - D0|/D0 (0-10%)"],
                     ctx.args.grid_width, header=f"sigma_MoGe = {sigma:.4f} (median over {len(sig_per)} renders; "
                                                 f"{near})")


@torch.no_grad()
def key_views_grid(ctx, run, g, anc, I_key, S, stats, psnr_key, ainfo=None, I_raw=None):
    """K0 + 2 accepted arc frames + held-out training cameras / probes: the key fit at >= 5 views."""
    arc = [c for c in ctx.arcs[ARC] if c.image_name in (f"arc_{ARC}/29", f"arc_{ARC}/61")]
    held, filler = held_grid_cams(ctx, ctx.held)
    cams = [ctx.key] + arc + (held + filler)[:3]
    q0c = g.extras["s2_q0"].float()[:, None].repeat(1, 3).contiguous()
    rows = []
    for cam in cams:
        t = ctx.teacher.get(cam.image_name, "cpu")
        lo, hi = depth_range(t["D0"])
        r0, _, _ = render_np(cam, ctx.g0, ctx.pipe)
        r1, D1, A1 = render_np(cam, g, ctx.pipe)
        oc, _, _ = render_np(cam, g, ctx.pipe, colors=q0c)
        cov = vm.coverage(oc[0], A1)
        rel = torch.where(t["D0"] > 0, (D1.cpu() - t["D0"]).abs() / t["D0"].clamp_min(1e-6), torch.zeros_like(t["D0"]))
        sm = t["s_mask"]
        rows.append((cam.image_name, [s1._pil_rgb(r0.cpu()),
                                      s1._pil_rgb(I_key.cpu()) if cam is ctx.key else s1._pil_rgb(torch.zeros_like(r0.cpu())),
                                      s1._pil_rgb(r1.cpu()), dtile(t["D0"], lo, hi), dtile(D1, lo, hi),
                                      gray_tile(rel.clamp(max=0.05), 0, 0.05, "magma"),
                                      gray_tile(sm.float() if sm is not None else torch.zeros_like(t["D0"])),
                                      gray_tile(cov, 0, 1, "viridis")]))
    ai = ainfo or {}
    al = (f"key aligned to the K0 render: s {ai.get('s', 1.0):.4f}, shift ({ai.get('tx', 0.0):+.2f}, "
          f"{ai.get('ty', 0.0):+.2f}) px, corner move {ai.get('border_px', 0.0):.1f} px "
          f"({'applied' if ai.get('applied') else 'identity'})")
    s1.save_grid(run("key", "grid_key.jpg"), rows,
                 ["Original GW", "Target (K0: aligned Qwen key; black = no target)", "key-fitted render",
                  "D0 (teacher)", "D after key fit", "|D-D0|/D0 (0-5%)", "S_key ray mask (white)",
                  "Q0 coverage (0-1)"],
                 ctx.args.grid_width,
                 header=f"S2 key fit ({stats['iterations']} its, stop: {stats.get('stop')}, final prune at "
                        f"{stats.get('final_prune_at')} ({stats.get('final_prune_trigger')}), {stats['it_per_s']:.1f} "
                        f"it/s): K0 PSNR {psnr_key:.2f} dB vs the aligned key (target >= 28). {al}. Rows: K0, H+ "
                        f"arc frames 29 / 61 (not targets yet), held-out training cameras / probes.")


@torch.no_grad()
def seen_at_key(ctx, g, min_mass):
    """Rows seen at K0 (S2b anchor coverage): sum of alphaT at K0 >= min_mass (vis render; radii > 0 without it)."""
    vk = vis_stats(ctx.key, g, ctx.pipe)
    if vk is None:
        return vg.render_geom(ctx.key, g, ctx.pipe)["pkg"]["radii"] > 0
    return vk[:, 4] >= min_mass


def step_arc_render(ctx, run):
    """Arc renders, the K source (--k_source warp: the aligned key forward-warped with the key-fit depth;
    anchor: the anchored render where rows seen at K0 cover the pixel), K/G/B, latent-group masks, the masks grid,
    then the fail-fast gate (--gate) BEFORE the VACE / MoGe requests are written."""
    import vace_edit
    a, d = ctx.args, dev()
    if a.k_source not in ("warp", "anchor"):   # pole_a / pole_b / hybrid are the vse_s3 k1 hook's modes (item 3)
        raise SystemExit(f"[vse_s2] --k_source {a.k_source}: S2's arc render knows warp / anchor only; the "
                         f"directional modes are the k1 steps' (vse_s3)")
    t0 = time.time()
    g, anc, st = load_state(ctx, run("key", "state.pt"))
    W, H = ctx.key_size
    I_key, _, key_path = load_key(run, W, H)
    I_key = I_key.to(d)
    cams, meta = arc_cams(ctx)
    col_q0 = anc.locked_color.float()[:, None].repeat(1, 3).contiguous()
    seen = seen_at_key(ctx, g, a.seen_mass)
    col_seen = seen.float()[:, None].repeat(1, 3).contiguous()
    _, D_key_fit, _ = render_np(ctx.key, g, ctx.pipe)
    view_key = vg.View.from_camera(ctx.key).to(d)
    subs = ("rgb_orig", "rgb_render", "rgb_anchor", "rgb_warp", "wvalid", "kev", "cov", "cls", "mask", "D0")
    for sub in subs:
        run.mk("arc", sub)
    cls_seq, per, dmin = [], [], []
    for k, cam in enumerate(cams):
        r0, D0, _ = render_np(cam, ctx.g0, ctx.pipe)
        r1, D1, A1 = render_np(cam, g, ctx.pipe)
        cov_q0 = vm.coverage(render_np(cam, g, ctx.pipe, colors=col_q0)[0][0], A1)
        cov_seen = vm.coverage(render_np(cam, g, ctx.pipe, colors=col_seen)[0][0], A1)
        # the whole aligned key is the source: its 2-4 px border strip (not covered by the alignment warp) holds
        # the nearest border pixels, harmless as K; masking it made a G strip + 16 px generate band on every frame
        rgb_w, valid, winfo = vm.warp_key(I_key, D_key_fit, view_key, D1, A1, vg.View.from_camera(cam).to(d),
                                          valid_src=None, tol_rel=a.warp_tol, edge_rel=a.warp_edge_rel,
                                          stretch_px=a.warp_stretch_px)
        if a.k_source == "warp":
            kev = valid.float()
            cls = vm.warp_classes(valid, A1, a.ring_px, a.hole_px, a.k_alpha)
        else:
            kev = cov_seen
            cls = vm.kgb_classes(cov_seen, A1, a.k_cov, a.k_alpha, a.g_cov, a.ring_px, a.hole_px)
        # warp K: every warp-valid pixel takes the warped key (K, and the B ring, which paste-back blends with
        # VACE: its render side must be the sharp warp, not the key-fit render); the few K pixels kgb_classes filled
        # into small invalid holes and the G pixels keep the key-fit render (the warp has no colour there). B and
        # G lie inside the generate mask, so VACE's input and the kept pixels are the same either way.
        base = torch.where(valid[None], rgb_w, r1) if a.k_source == "warp" else r1
        if k == 0:                                         # the key: K everywhere (diagnostic: what K would be)
            key_cls = vm.class_shares(cls)
            cls = torch.full(cov_q0.shape, vm.K_CLS, dtype=torch.int8, device=cov_q0.device)
            base = I_key
        save_png(run("arc", "rgb_orig", f"{k:05d}.png"), r0)
        save_png(run("arc", "rgb_render", f"{k:05d}.png"), r1)
        save_png(run("arc", "rgb_anchor", f"{k:05d}.png"), base)
        save_png(run("arc", "rgb_warp", f"{k:05d}.png"), rgb_w)
        save_mask(run("arc", "wvalid", f"{k:05d}.png"), valid)
        np.save(run("arc", "kev", f"{k:05d}.npy"), kev.half().cpu().numpy())
        np.save(run("arc", "cov", f"{k:05d}.npy"), cov_seen.half().cpu().numpy())
        np.save(run("arc", "D0", f"{k:05d}.npy"), D0.half().cpu().numpy())
        save_cls(run("arc", "cls", f"{k:05d}.png"), cls)
        cls_seq.append(cls)
        per.append({"frame": k, **vm.class_shares(cls), "cov_mean_seen_rows": float(cov_seen.mean()),
                    "cov_mean_q0_rows": float(cov_q0.mean()), "warp": winfo,
                    "warp_rgb_psnr_vs_render_on_valid": vm.psnr_on(rgb_w, r1, valid)})
        if bool((D0 > 0).any()):
            dmin.append(float(D0[D0 > 0].min()))
    cls_seq = torch.stack(cls_seq)                         # (81, H, W) int8 on the GPU: ~32 MB at 768x512
    M = vm.generate_masks(cls_seq, a.g_dilate)
    cls_seq, M = cls_seq.cpu(), M.cpu()
    for k in range(len(cams)):
        save_mask(run("arc", "mask", f"{k:05d}.png"), M[k])
        per[k]["generate_share"] = float(M[k].float().mean())
    last = a.arc_keep - 1
    g_last = per[last]["G"]
    lo_b, hi_b = a.g_share_band
    r = ctx.pivot_depth
    gate_ok, gate = vm.mask_gate(per, last, a.gate_k1, tuple(a.gate_g_band))
    gate["enabled"] = bool(a.gate)
    stats = {"frames": len(cams), "kept": a.arc_keep, "arc": ARC, "arc_params_frame80": list(s1.ARCS[ARC]),
             "pivot_depth": r, "hole": a.hole, "k_source": a.k_source, "keyframe": key_path,
             "seen_rows_at_key": int(seen.sum()), "seen_mass": a.seen_mass, "q0_rows": int(anc.locked_color.sum()),
             "per_frame": per, "key_frame_classes_from_k_source": key_cls,
             "k_share_frame1": per[1]["K"] if len(per) > 1 else None,
             "g_share_last_kept": g_last, "g_share_band": [lo_b, hi_b], "g_share_in_band": lo_b <= g_last <= hi_b,
             "min_teacher_depth": min(dmin) if dmin else None, "min_depth_bar": 0.1 * r,
             "min_depth_ok": bool(dmin) and min(dmin) > 0.1 * r,
             "kept_share_mean_kept_frames": float((~M[:a.arc_keep]).float().mean()),
             "latent0_channel_generate_share": per[vm.latent_sample_frames(len(cams))[0]]["generate_share"],
             "latent0_channel_note": "the key latent's mask channel samples this frame's mask although frame 0 is "
                                     "fully kept (no mask can avoid it); frame 0's kept PSNR is reported apart",
             "latent_sample_frames": vm.latent_sample_frames(len(cams)), "gate": gate, "seconds": time.time() - t0}
    log(f"arc {ARC} ({a.k_source} K): K share frame 1 {100 * stats['k_share_frame1']:.1f}%, G share at frame {last} "
        f"{100 * g_last:.1f}% (band {lo_b}-{hi_b}), kept share {100 * stats['kept_share_mean_kept_frames']:.1f}%, "
        f"cov (seen rows / Q0 rows) frame 1 {per[1]['cov_mean_seen_rows']:.3f} / {per[1]['cov_mean_q0_rows']:.3f}, "
        f"min D0 {stats['min_teacher_depth']} vs 0.1 r {0.1 * r:.3f}")
    dump(run("arc", "cams.json"), {"fovx": ctx.key_fov[0], "fovy": ctx.key_fov[1], "width": W, "height": H,
                                   "frames": [{"w2c": np.asarray(vg_w2c(c)).tolist(), "name": c.image_name, **m}
                                              for c, m in zip(cams, meta)]})
    dump(run("arc", "stats.json"), stats)
    masks_grid(ctx, run, cls_seq, last, g_last, stats, vace_edit)
    if a.gate and not gate_ok:
        raise SystemExit(f"[vse_s2] FAIL-FAST GATE ({a.k_source} K): {'; '.join(gate['reasons'])}. VACE not run; "
                         f"see {run('arc', 'grid_masks.jpg')} and {run('arc', 'stats.json')} (--gate 0 overrides)")
    acc = accepted_frames(ctx)
    vm.write_request(run("arc", "vace_request.json"), "vace", vm.vace_request(
        len(cams), a.arc_keep, W, H, run("arc", "rgb_anchor"), run("arc", "mask"), run("arc", "D0"),
        key_path, a.hole, run("vace"), [0] + acc))
    fov = math.degrees(ctx.key_fov[0])
    items = []
    for k in acc:
        items.append({"image": run("vace", "frames", f"{k:05d}.png"), "out": run("moge_arc", f"e_{k:05d}.npy"),
                      "fov_x_deg": fov})
        items.append({"image": run("arc", "rgb_orig", f"{k:05d}.png"), "out": run("moge_arc", f"o_{k:05d}.npy"),
                      "fov_x_deg": fov})
    vm.write_request(run("arc", "moge_request.json"), "moge", vm.moge_request(items, run("moge_arc", "done.json")))
    return {"g_share_last": g_last, "k_share_frame1": stats["k_share_frame1"]}


MASK_TITLES = ["GW render (original model)", "key-fit render", "warped key (K source; black = invalid)",
               "warp validity (white = valid)", "cov of rows seen at K0 (anchor K evidence, 0-1)",
               "K/G/B (green K, yellow B, red G)", "generate mask after latent grouping (white)",
               "VACE input (K from the K source, hole in the mask)", "D0 (teacher)"]


def masks_grid(ctx, run, cls_seq, last, g_last, stats, vace_edit):
    """arc/grid_masks.jpg: 5 kept frames (0, 16, 32, 48, 64) x MASK_TITLES; the VACE input is built as vace_edit.py
    pixels builds it (hole content of --hole inside the generate mask)."""
    a = ctx.args
    lo_b, hi_b = a.g_share_band
    pick = np.linspace(0, a.arc_keep - 1, 5).round().astype(int).tolist()
    lohi = vace_edit.disparity_range(run("arc", "D0")) if a.hole == "depth" else None
    rows = []
    for k in pick:
        t = load_npy(run("arc", "D0", f"{k:05d}.npy"))
        lo, hi = depth_range(t)
        rgb_im = vace_edit.load_rgb(run("arc", "rgb_anchor", f"{k:05d}.png"))
        hole = (vace_edit.depth_image(run("arc", "D0", f"{k:05d}.npy"), *lohi) if lohi else
                Image.new("RGB", rgb_im.size, (128, 128, 128)))
        mim = Image.open(run("arc", "mask", f"{k:05d}.png")).convert("L")
        valid = load_mask(run("arc", "wvalid", f"{k:05d}.png"))
        p = stats["per_frame"][k]
        rows.append((f"frame {k}: K {100 * p['K']:.0f}% G {100 * p['G']:.0f}%",
                     [Image.open(run("arc", "rgb_orig", f"{k:05d}.png")).convert("RGB"),
                      Image.open(run("arc", "rgb_render", f"{k:05d}.png")).convert("RGB"),
                      Image.open(run("arc", "rgb_warp", f"{k:05d}.png")).convert("RGB"),
                      gray_tile(valid.float()),
                      gray_tile(load_npy(run("arc", "cov", f"{k:05d}.npy")), 0, 1, "viridis"),
                      cls_tile(cls_seq[k]), mim.convert("RGB"), Image.composite(hole, rgb_im, mim),
                      dtile(t, lo, hi)]))
    gate = stats["gate"]
    s1.save_grid(run("arc", "grid_masks.jpg"), rows, MASK_TITLES, a.grid_width,
                 header=f"S2 arc {ARC} masks, K source {a.k_source}, {a.hole} hole: K share at frame 1 "
                        f"{100 * stats['k_share_frame1']:.1f}%, G share at frame {last} {100 * g_last:.1f}% (band "
                        f"{100 * lo_b:.0f}-{100 * hi_b:.0f}%); gate {'PASS' if gate['pass'] else 'FAIL'}"
                        f"{'' if gate['enabled'] else ' (off)'}; latent mask frames "
                        f"{stats['latent_sample_frames'][:4]}...")


def vg_w2c(cam):
    w2c = np.eye(4)
    w2c[:3, :3] = np.asarray(cam.R).T
    w2c[:3, 3] = np.asarray(cam.T)
    return w2c


def step_arc_fit(ctx, run):
    a, d = ctx.args, dev()
    t0 = time.time()
    key_st = torch.load(run("key", "state.pt"), map_location="cpu", weights_only=False)
    S = unpack_support(key_st["meta"]["S"])
    if S is not None:
        ctx.teacher.set_support(S)
    sigma = sigma_of_meta(key_st["meta"])
    kd = torch.load(run("key", "depth.pt"), map_location="cpu", weights_only=False)
    W, H = ctx.key_size
    I_key, valid_key, _ = load_key(run, W, H)
    g_key, _, _ = load_state(ctx, run("key", "state.pt"))
    cams, _ = arc_cams(ctx)
    acc = accepted_frames(ctx)
    frames = []
    for k in acc:
        cam = cams[k]
        vace = load_img(run("vace", "frames", f"{k:05d}.png"), (W, H)).to(d)
        cls = load_cls(run("arc", "cls", f"{k:05d}.png")).to(d)
        M = load_mask(run("arc", "mask", f"{k:05d}.png")).to(d)
        _, D_anc, _ = render_np(cam, g_key, ctx.pipe)
        # the VACE input base: K pixels from the K source (warp: the warped key, sharp; anchor: the anchored
        # render), the rest the key-fit render (arc_render wrote it)
        rgb = load_img(run("arc", "rgb_anchor", f"{k:05d}.png"), (W, H)).to(d)
        K = cls == vm.K_CLS
        # only B / G pixels VACE generated take its content; K pixels inside M stay the K source (plan step 5)
        target, pinfo = vm.paste_back(vace, rgb, M, a.ring_px, a.feather_px, blend=M & ~K)
        k_share = float(K.float().mean())
        frames.append({"k": k, "cam": cam, "target": target, "cls": cls, "M": M, "vace": vace, "rgb": rgb,
                       "D0": ctx.teacher.get(cam.image_name, d)["D0"], "D_anc": D_anc, "K": K,
                       "M_e": load_npy(run("moge_arc", f"e_{k:05d}.npy")).to(d),
                       "M_o": load_npy(run("moge_arc", f"o_{k:05d}.npy")).to(d), "paste": pinfo,
                       "k_share": k_share, "kept_share": float((~M).float().mean()),
                       "k_in_M_share_of_K": float((K & M).sum()) / max(int(K.sum()), 1),
                       "accepted": k_share >= a.accept_k_share})
    D_hats, dinfo = vmo.arc_depth(frames, sigma, a.sigma_k, a.cg_min_px, align=a.moge_align == "affine",
                                  near_max=near_max_of(ctx), detrend_edges=band_edges(ctx) if a.key_detrend else None)
    log(f"arc depth: {json.dumps(dinfo)}")
    views = [vg.View.from_camera(f["cam"]).to(d) for f in frames]
    for i, f in enumerate(frames):
        f["D_hat"] = D_hats[i]
        f["U"] = None
        if D_hats[i] is None:
            continue
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(frames) and D_hats[j] is not None]
        if nb and a.dhat_u == "warp":
            f["U"], _ = vg.reproject_consistency(D_hats[i], views[i], [D_hats[j] for j in nb], [views[j] for j in nb],
                                                 tol_rel=a.dhat_u_tol)
    targets = [key_target(ctx, I_key, kd["D_key"], kd["Cg"], weight=a.key_weight, valid=valid_key)]
    per = []
    for f in frames:
        G, B, K = f["cls"] == vm.G_CLS, f["cls"] == vm.B_CLS, f["cls"] == vm.K_CLS
        # G weight = U only where a depth estimate exists (U = 0 there means the neighbours disagree); G pixels
        # without D_hat (MoGe mask off, no teacher surface, arc gated off) keep full weight
        if f["U"] is not None:
            u = torch.where(f["D_hat"] > 0, f["U"], torch.ones_like(f["U"]))
        else:
            u = torch.ones_like(f["D0"])
        Wm = torch.where(G, u, torch.zeros_like(u)) + a.w_b * B.float() + a.w_k * K.float()
        Dm = (G & (f["D_hat"] > 0)) if f["D_hat"] is not None else None
        f["W"], f["D_mask"] = Wm, Dm
        ok = f["accepted"]
        per.append({"frame": f["k"], "accepted": ok, "k_share": f["k_share"], "kept_share": f["kept_share"],
                    "k_in_generate_mask_share_of_K": f["k_in_M_share_of_K"],
                    "G_share": float(G.float().mean()), "paste": f["paste"],
                    "L_d_px": int(Dm.sum()) if Dm is not None else 0,
                    "U_mean_G": float(u[G].mean()) if bool(G.any()) else None})
        save_png(run("arc_fit", "targets", f"{f['k']:05d}.png"), f["target"])
        np.save(os.path.join(run.mk("arc_fit", "weight"), f"{f['k']:05d}.npy"), Wm.half().cpu().numpy())
        if f["D_hat"] is not None:
            run.mk("arc_fit", "dhat")
            np.save(run("arc_fit", "dhat", f"{f['k']:05d}.npy"), f["D_hat"].float().cpu().numpy())
        if not ok:
            continue
        f["cam"].original_image = f["target"].float().cpu()
        targets.append({"cam": f["cam"], "rgb": f["target"].half().cpu(), "name": f["cam"].image_name, "kind": "arc",
                        "W": Wm.cpu(), "D_hat": None if f["D_hat"] is None else f["D_hat"].cpu(),
                        "D_mask": None if Dm is None else Dm.cpu(), "U": None if f["U"] is None else f["U"].cpu()})
    n_acc = len(targets) - 1
    log(f"arc {ARC}: {n_acc}/{len(frames)} frames accepted (K share >= {a.accept_k_share})")
    seed_ks = {int(x) for x in a.arc_seed_frames.split(",") if x.strip()}
    seeds, seed_info = [], {}
    for f, v in zip(frames, views):
        if f["k"] in seed_ks and f["D_hat"] is not None and f["accepted"]:
            sd, n = seeds_from(v, f["D_hat"], f["D_anc"], f["D_mask"], f["target"], S, a, float(sigma))
            seeds.append(sd)
            seed_info[f["k"]] = n
    seed = cat_seeds(seeds)
    grid_targets(ctx, run, frames, dinfo)
    del g_key, frames
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    g, anc, _ = load_state(ctx, run("key", "state.pt"), seed=seed)
    stats = s1.fit(ctx, g, anc, targets, a.arc_iters, priors=True, support=S, xyz_lr0=a.s2_xyz_lr0,
                   xyz_decay=a.s2_xyz_lr_decay, p_key=a.arc_p_key, time_limit=a.arc_time_s, tag=f"[S2 arc {ARC}]",
                   prior_cams=ctx.prior_cams, lambda_d=a.lambda_d, d_ramp_frac=a.d_ramp_frac,
                   s_xyz_mult=a.s2_s_xyz_mult if S is not None else 1.0, anc_extra="s2_q0_soft",
                   anc_extra_weight=a.q0_soft_weight, color_lr=color_lr(a, a.arc_dc_lr, a.arc_rest_lr_mult),
                   prune_until=prune_until(a, a.arc_iters), prune_until_time=prune_until_time(a, a.arc_time_s))
    check = locked_rows_check(key_st, g)
    log(f"locked rows vs key state: {json.dumps(check)}")
    save_state(run("arc_fit", "state.pt"), g, anc, {"S": key_st["meta"]["S"], "sigma": float(sigma),
                                                    "sigma_bands": key_st["meta"].get("sigma_bands")})
    res = {"step": f"S2 arc {ARC} fit", "frames": per, "accepted": [p["frame"] for p in per if p["accepted"]],
           "arc_depth": dinfo, "seeds": seed_info, "fit": stats, "locked_rows_check": check,
           "anchor": anc.summary(), "seconds": time.time() - t0}
    dump(run("arc_fit", "metrics.json"), res)
    return {"accepted": n_acc, "locked_equal": check.get("all_equal")}


def grid_targets(ctx, run, frames, dinfo):
    """Candidate frames 1, 13, 29, 45, 61: VACE raw, anchored render, pasted target, L_gen weight, D0, both MoGe
    maps in scene units (s_global M + b_global; the VACE one after its per-frame alignment), D_hat, U. The MoGe
    columns show why D_hat is missing when the arc depth gate fails."""
    a = ctx.args
    pick = [f for f in frames if f["k"] in (1, 13, 29, 45, 61)] or frames[:5]
    sg, bg = dinfo["s_global"], dinfo["b_global"]
    rows = []
    for f in pick:
        lo, hi = depth_range(f["D0"].cpu())
        Dh = f["D_hat"] if f["D_hat"] is not None else torch.zeros_like(f["D0"])
        u = f["U"] if f["U"] is not None else torch.zeros_like(f["D0"])
        Me = f.get("M_e_al", f["M_e"])
        me = torch.where(Me > 0, sg * Me + bg, torch.zeros_like(Me))
        mo = torch.where(f["M_o"] > 0, sg * f["M_o"] + bg, torch.zeros_like(f["M_o"]))
        rows.append((f"frame {f['k']} (K share {100 * f['k_share']:.0f}%, "
                     f"{'accepted' if f['accepted'] else 'rejected'})",
                     [s1._pil_rgb(f["vace"].cpu()), s1._pil_rgb(f["rgb"].cpu()), s1._pil_rgb(f["target"].cpu()),
                      gray_tile(f["W"], 0, 1), dtile(f["D0"], lo, hi), dtile(me, lo, hi), dtile(mo, lo, hi),
                      dtile(Dh, lo, hi), gray_tile(u, 0, 1)]))
    s1.save_grid(run("arc_fit", "grid_targets.jpg"), rows,
                 ["VACE raw", "VACE input base (warp: warped key on valid px; anchor: anchored render; rest key-fit "
                              "render)" if a.k_source == "warp" else "VACE input base (anchored render)",
                  "pasted target (K = K source)",
                  f"L_gen weight (G = U, B = {a.w_b:g}, K = {a.w_k:g})", "D0 (teacher)",
                  "MoGe(VACE frame), aligned, s M + b", "MoGe(original render), s M + b",
                  "D_hat (magenta = none)", "U (reprojection agreement)"],
                 a.grid_width, header=f"S2 arc {ARC} candidate frames (accepted = K share >= {a.accept_k_share:g}); "
                                      f"arc depth {dinfo['mode']}, s {dinfo['s']:.3f}, gate "
                                      f"{'pass' if dinfo['gate_pass'] else 'FAIL'} (median K residual "
                                      f"{s1.fmt(dinfo['median_k_residual_rel'], 4)}, "
                                      f"{s1.fmt(dinfo.get('median_k_residual_sigmas'), 2)} sigma(D0) vs "
                                      f"{dinfo.get('gate_bar_sigmas', a.sigma_k):g}; ~{dinfo['gate_bar_rel']:.4f})")


def step_eval(ctx, run):
    a, d = ctx.args, dev()
    t0 = time.time()
    key_st = torch.load(run("key", "state.pt"), map_location="cpu", weights_only=False)
    S = unpack_support(key_st["meta"]["S"])
    if S is not None:
        ctx.teacher.set_support(S)
    kd = torch.load(run("key", "depth.pt"), map_location="cpu", weights_only=False)
    W, H = ctx.key_size
    I_key, valid_key, _ = load_key(run, W, H)
    g_key, _, _ = load_state(ctx, run("key", "state.pt"))
    g_arc, _, _ = load_state(ctx, run("arc_fit", "state.pt"))
    fitm = json.load(open(run("arc_fit", "metrics.json")))
    arcst = json.load(open(run("arc", "stats.json")))
    # key drop
    psnr_k = vm.psnr_on(render_np(ctx.key, g_key, ctx.pipe)[0].cpu(), I_key, valid_key)
    psnr_a = vm.psnr_on(render_np(ctx.key, g_arc, ctx.pipe)[0].cpu(), I_key, valid_key)
    # raw VACE PSNR on the kept pixels (recomputed from the files), pooled over frames 1..arc_keep-1: the key
    # latent's mask channel samples frame 1's mask although frame 0 is fully kept (beags/vse_masks docstring), so
    # frame 0's number carries a mask-sampling artefact and is reported apart
    se, cnt, kept_per = 0.0, 0, {}
    for k in range(a.arc_keep):
        M = load_mask(run("arc", "mask", f"{k:05d}.png"))
        if not bool((~M).any()):
            continue
        x = load_img(run("arc", "rgb_anchor", f"{k:05d}.png"))
        y = load_img(run("vace", "frames", f"{k:05d}.png"), (W, H))
        kept_per[k] = vm.psnr_on(x, y, ~M)
        if k == 0:
            continue
        s_, n_ = vm.sq_err_sum(x, y, ~M)
        se, cnt = se + s_, cnt + n_
    vace_k_psnr = 10 * math.log10(1.0 / max(se / cnt, 1e-12)) if cnt else None
    # seams: consecutive accepted targets (frame 0 = I_key) vs the GW render; and the generate-mask border band
    acc = [0] + fitm["accepted"]
    tseq = [I_key] + [load_img(run("arc_fit", "targets", f"{k:05d}.png")) for k in fitm["accepted"]]
    rseq = [load_img(run("arc", "rgb_orig", f"{k:05d}.png")) for k in acc]
    band = []
    for k in acc:
        M = load_mask(run("arc", "mask", f"{k:05d}.png"))
        band.append(vm.dilate(M, a.ring_px) & ~vm.erode(M, a.ring_px))
    seam = vm.seam_ratios(tseq, rseq)
    seam_band = [x for x in vm.seam_ratios(tseq, rseq, band) if x is not None]
    vseq = [load_img(run("vace", "frames", f"{k:05d}.png"), (W, H)) for k in range(a.arc_keep)]
    oseq = [load_img(run("arc", "rgb_orig", f"{k:05d}.png")) for k in range(a.arc_keep)]
    seam_raw = vm.seam_ratios(vseq, oseq)
    del vseq, oseq
    # unchanged outliers + floaters at held-out training cameras and held-out probes (vse_s1.evaluate)
    eval_train = ctx.held if len(ctx.held) <= a.max_eval_train else \
        [ctx.held[i] for i in np.linspace(0, len(ctx.held) - 1, a.max_eval_train).round().astype(int)]
    gcams, filler = held_grid_cams(ctx, eval_train)
    keep = {c.image_name for c in gcams + filler}
    ev = {}
    maps_arc, maps_orig = {}, {}
    for tag, g in (("original", ctx.g0), ("key", g_key), ("arc", g_arc)):
        e_tr, m_tr = s1.evaluate(ctx, g, eval_train, {}, support=S, keep_maps=keep)
        e_pr, m_pr = s1.evaluate(ctx, g, ctx.probe_held, {}, support=S, keep_maps=keep)
        ev[tag] = {"train": {k: v for k, v in e_tr.items() if k != "per_view"},
                   "probe": {k: v for k, v in e_pr.items() if k != "per_view"}}
        m_fill = s1.evaluate(ctx, g, filler, {}, support=S, keep_maps=keep)[1] if filler and tag != "key" else {}
        if tag == "arc":
            maps_arc = {**m_tr, **m_pr, **m_fill}
        if tag == "original":
            maps_orig = {**m_tr, **m_pr, **m_fill}

    def mean2(tag, key):
        v = [ev[tag][s][key] for s in ("train", "probe") if ev[tag][s].get(key) is not None]
        return float(np.mean(v)) if v else None

    def excess(tag, key):
        m, o = mean2(tag, key), mean2("original", key)
        return None if m is None else m - (o or 0.0)
    out_ex, fl_ex = excess("arc", "outlier_share_5pct_unchanged_tol"), excess("arc", "floater_mass")
    lock = locked_rows_check(key_st, g_arc)
    g_last = arcst["g_share_last_kept"]
    lo_b, hi_b = arcst["g_share_band"]
    seam_mean = float(np.mean(seam)) if seam else None
    res = {"step": "S2 eval", "hole": a.hole, "k_source": a.k_source,
           "vace_kept_psnr_db": vace_k_psnr, "vace_kept_psnr_frames": [1, a.arc_keep - 1],
           "vace_kept_psnr_frame0_db": kept_per.get(0), "vace_kept_psnr_per_frame": kept_per,
           "latent0_channel_generate_share": arcst.get("latent0_channel_generate_share"),
           "psnr_key_after_key_fit": psnr_k, "psnr_key_after_arc_fit": psnr_a,
           "key_drop_db": None if psnr_k is None or psnr_a is None else psnr_k - psnr_a,
           "locked_rows_check": lock, "seam_ratio_accepted": seam, "seam_ratio_accepted_mean": seam_mean,
           "seam_ratio_accepted_band": seam_band,
           "seam_ratio_accepted_band_mean": float(np.mean(seam_band)) if seam_band else None,
           "seam_ratio_raw_vace": seam_raw, "seam_ratio_raw_vace_mean": float(np.mean(seam_raw)) if seam_raw else None,
           "seam_ratio_raw_vace_max": float(np.max(seam_raw)) if seam_raw else None,
           "g_share_last_kept": g_last, "g_share_band": [lo_b, hi_b], "accepted_frames": fitm["accepted"],
           "arc_depth": fitm["arc_depth"], "views": ev,
           "unchanged_outliers_excess": out_ex, "floater_mass_excess": fl_ex,
           "eval_train_cameras": [c.image_name for c in eval_train],
           "eval_probes": [c.image_name for c in ctx.probe_held]}
    res["pass"] = {
        "vace_kept_psnr_ge_30": vace_k_psnr is not None and vace_k_psnr >= a.pass_vace_k_psnr,
        "key_drop_le_0.3": res["key_drop_db"] is not None and res["key_drop_db"] <= a.pass_key_drop,
        "locked_rows_bit_identical": bool(lock.get("all_equal")),
        "seam_le_1.0": seam_mean is not None and seam_mean <= a.pass_seam,
        "g_share_in_band": lo_b <= g_last <= hi_b,
        "unchanged_outliers_excess_le_3pct": out_ex is not None and out_ex <= 0.03,
        "floater_mass_excess_le_1pct": fl_ex is not None and fl_ex <= 0.01}
    # grids
    grid_arc(ctx, run, g_arc, kd, I_key, fitm)
    rows = []
    fill_names = {c.image_name for c in filler}
    for cam in gcams + filler:
        n = cam.image_name
        t = ctx.teacher.get(n, "cpu")
        lo, hi = depth_range(t["D0"])
        fm = maps_arc[n]
        label = n + (" (prior camera, not held out)" if n in fill_names else "")
        rows.append((label, [s1._pil_rgb(maps_orig[n]["rgb"]), s1._pil_rgb(fm["rgb"]), dtile(t["D0"], lo, hi),
                         dtile(fm["D"], lo, hi), gray_tile(fm["rel"].clamp(max=0.05), 0, 0.05, "magma"),
                         s1.outlier_tile(fm["outl"])]))
    s1.save_grid(run("grid_views.jpg"), rows, VIEW_TITLES, a.grid_width,
                 header=f"S2 ({a.hole} hole) held-out views after the arc fit: unchanged outliers excess "
                        f"{s1.fmt(out_ex, 2, True)}, floater mass excess {s1.fmt(fl_ex, 2, True)} (vs the original "
                        f"model). Rows: held-out training cameras, held-out probes.")
    res["seconds"] = time.time() - t0
    dump(run("metrics.json"), res)
    log(f"S2 pass: {json.dumps(res['pass'])}")
    return res["pass"]


@torch.no_grad()
def grid_arc(ctx, run, g_arc, kd, I_key, fitm):
    a = ctx.args
    cams, _ = arc_cams(ctx)
    W, H = ctx.key_size
    acc = set(fitm["accepted"])
    rows = []
    for k in GRID_ARC_FRAMES:
        if k >= a.arc_keep:
            continue
        cam = cams[k]
        t = ctx.teacher.get(cam.image_name, "cpu") if cam.image_name in ctx.teacher.entries else None
        D0 = t["D0"] if t is not None else load_npy(run("arc", "D0", f"{k:05d}.npy"))
        lo, hi = depth_range(D0)
        r1, D1, _ = render_np(cam, g_arc, ctx.pipe)
        if k == 0:
            tgt, Dh = I_key, kd["D_key"]
        else:
            p = run("arc_fit", "targets", f"{k:05d}.png")
            tgt = load_img(p) if os.path.exists(p) else torch.zeros(3, H, W)
            p = run("arc_fit", "dhat", f"{k:05d}.npy")
            Dh = load_npy(p) if os.path.exists(p) else torch.zeros_like(D0)
        label = f"frame {k}" + ("" if k == 0 or k in acc else " (not a target)")
        rows.append((label, [s1._pil_rgb(load_img(run("arc", "rgb_orig", f"{k:05d}.png"))),
                             s1._pil_rgb(load_img(run("arc", "rgb_anchor", f"{k:05d}.png"))),
                             gray_tile(load_npy(run("arc", "kev", f"{k:05d}.npy")), 0, 1, "viridis"),
                             cls_tile(load_cls(run("arc", "cls", f"{k:05d}.png"))),
                             s1._pil_rgb(load_img(run("vace", "frames", f"{k:05d}.png"), (W, H))),
                             s1._pil_rgb(tgt), dtile(D0, lo, hi), dtile(Dh, lo, hi), s1._pil_rgb(r1.cpu()),
                             dtile(D1, lo, hi)]))
    s1.save_grid(run("grid_arc.jpg"), rows, ARC_TITLES, a.grid_width,
                 header=f"S2 arc {ARC} ({a.hole} hole, {a.k_source} K): frames 0 (K0) to 61; accepted targets "
                        f"{len(fitm['accepted'])}, arc depth {fitm['arc_depth']['mode']} (gate "
                        f"{'pass' if fitm['arc_depth']['gate_pass'] else 'FAIL: no D_hat'})")


FUNCS = {"key_prep": step_key_prep, "key": step_key, "arc_render": step_arc_render, "arc_fit": step_arc_fit,
         "eval": step_eval}


def parse_cmds(cmd):
    cmds = [c.strip() for c in cmd.split(",") if c.strip()]
    bad = [c for c in cmds if c not in STEPS]
    if bad or not cmds:
        raise SystemExit(f"unknown / empty steps {bad}; choose from {STEPS}")
    return [c for c in STEPS if c in cmds]


# ---------------------------------------------------------------- argument fingerprints (S2c)
# A done-file alone does not say which flags made the outputs: every GW step records the values of the flags it
# depends on in <run>/args/<step>.json, and a later call with different values reruns that step and everything after
# it (run_steps; the slurm script calls `check_args` first, since it skips a whole GW call when its done-file exists).
# Flags a step does not own still reach it through its inputs: a rerun upstream step deletes the later done-files.
FP_IGNORE = {"cmd", "force", "run", "reuse_from", "reuse_unchecked", "quiet", "grid_width"}
FP_PREP = {"model_path", "iteration", "source_path", "images", "resolution", "key_path", "key_index", "keyframe",
           "n_sigma"}
FP_ARC_RENDER = {"hole", "k_source", "arc_keep", "k_cov", "k_alpha", "g_cov", "ring_px", "hole_px", "g_dilate",
                 "warp_tol", "warp_edge_rel", "warp_stretch_px", "seen_mass", "gate", "gate_k1", "gate_g_band",
                 "g_share_band"}
FP_ARC_FIT = {"feather_px", "accept_k_share", "arc_iters", "arc_dc_lr", "arc_rest_lr_mult", "arc_time_s", "arc_p_key",
              "key_weight", "w_b", "w_k", "arc_seed_frames"}
FP_EVAL = {"pass_vace_k_psnr", "pass_key_drop", "pass_seam", "max_eval_train"}


def _jsonable(v):
    return json.loads(json.dumps(v, default=str))


def step_args(args, c):
    """{flag: value} of the flags step c owns (FP_* sets; the key step owns every flag no other set names)."""
    allv = {k: _jsonable(v) for k, v in vars(args).items() if k not in FP_IGNORE and not k.startswith("_")}
    own = {"key_prep": FP_PREP, "arc_render": FP_ARC_RENDER, "arc_fit": FP_ARC_FIT, "eval": FP_EVAL}.get(c)
    if own is None:                                            # key
        own = set(allv) - FP_PREP - FP_ARC_RENDER - FP_ARC_FIT - FP_EVAL
    return {k: allv.get(k) for k in sorted(own)}


def write_step_args(run, args, c):
    os.makedirs(run("args"), exist_ok=True)
    with open(run("args", f"{c}.json"), "w") as f:
        json.dump(step_args(args, c), f, indent=1, sort_keys=True)


# Growth flags added to vse_s1 after the S2 runs (docs/vse/constrained_fit_proposal.md, batch 1): their defaults are
# the fit the records were made with, so they are filled into records that lack them (as vse_s3.LEGACY_FLAGS does with
# hold_arc): the defaults then match, and a non-default value on an older record still counts as a change.
GROWTH_DEFAULTS = {"birth_ratio_max": 0.0, "resplit_grace": 0, "lambda_aniso": 0.0, "aniso_ratio": 5.0, "aniso_prune": 0,
                   "lambda_keep": 0.0, "keep_norm": "l1", "vis_gate": 0.0}
LEGACY_FLAGS = {"key": GROWTH_DEFAULTS}


def stale_step(run, args):
    """First step whose done-file exists but whose recorded flags differ from args (or were never recorded) ->
    (step, {flag: [recorded, now]}); (None, {}) when every finished step matches. Only flags present in BOTH records
    are compared (as vse_s3.stale_step): a flag added to a shared parser after the outputs were made says nothing
    about them, so it never discards finished GPU work; LEGACY_FLAGS are filled into records that lack them."""
    for c in STEPS:
        if not os.path.exists(run(DONE[c])):
            continue
        p = run("args", f"{c}.json")
        now = step_args(args, c)
        if not os.path.exists(p):
            return c, {"<no args record>": [None, "rerun"]}
        old = json.load(open(p))
        old = {**{k: v for k, v in LEGACY_FLAGS.get(c, {}).items() if k in now}, **old}
        diff = {k: [old[k], now[k]] for k in sorted(set(old) & set(now)) if old[k] != now[k]}
        if diff:
            return c, diff
    return None, {}


def invalidate_stale(run, args):
    """Delete the done-file of the first stale step (stale_step) and every later one. Returns (step, diff)."""
    c, diff = stale_step(run, args)
    if c is not None:
        log(f"flags of {c} changed since its outputs were made: {json.dumps(diff)}; rerunning from {c}")
        for p in CHAIN[CHAIN.index(DONE[c]):]:
            if os.path.exists(run(p)):
                os.remove(run(p))
    return c, diff


def invalidate_after(run, c):
    """Delete the done-files of every step after c (CHAIN order); returns the deleted ones."""
    gone = []
    for p in CHAIN[CHAIN.index(DONE[c]) + 1:]:
        if os.path.exists(run(p)):
            os.remove(run(p))
            gone.append(p)
    if gone:
        log(f"{c} reruns: downstream done-files removed {gone}")
    return gone


def run_steps(ctx, run, cmds):
    out = {}
    if not ctx.args.force:
        invalidate_stale(run, ctx.args)
    for c in cmds:
        if os.path.exists(run(DONE[c])) and not ctx.args.force:
            log(f"skip {c}: {run(DONE[c])} exists")
            continue
        miss = [p for p in NEEDS.get(c, []) if not os.path.exists(run(p))]
        if miss:
            raise SystemExit(f"{c} needs {miss} in {run.root}")
        invalidate_after(run, c)
        t = time.time()
        out[c] = FUNCS[c](ctx, run)
        write_step_args(run, ctx.args, c)
        update_timing(run, c, time.time() - t)
        log(f"{c} done in {time.time() - t:.0f} s: {out[c]}")
    return out


def reuse_prep(args, run, ctx=None):
    """'reuse' command (S2b): copy prep/ + moge_key/ of args.reuse_from into run after checking that they were made
    for the same keyframe (pixels), key camera (path / index / size), model, iteration and number of sigma renders,
    and that every MoGe output is there. S2c, fail closed: recorded fields must match; the model and key camera are
    checked by rendering K0 with ctx (the original model) against prep/key_orig.png + key_D0.npy and comparing the
    sigma cameras; without ctx a source that does not record them is refused (--reuse_unchecked accepts it). The
    copied info.json gets the current fields. The moge request's paths are rewritten to the new run dir. Later
    steps' done-files of run are removed (as a key_prep rerun would). Returns an info dict; SystemExit on mismatch."""
    import shutil
    src = Run(os.path.abspath(args.reuse_from))
    dst_root = os.path.abspath(run.root)
    if src.root == dst_root:
        raise SystemExit("reuse: --reuse_from is the run dir itself")
    for p in ("prep/info.json", "prep/moge_request.json", "prep/keyframe.png", "prep/key_orig.png",
              "prep/key_D0.npy", "moge_key/done.json"):
        if not os.path.exists(src(p)):
            raise SystemExit(f"reuse: {src(p)} missing")
    info = json.load(open(src("prep", "info.json")))
    bad = []
    P = json.load(open(args.key_path))
    if info.get("key_size") != [P["width"], P["height"]]:
        bad.append(f"key size {info.get('key_size')} != {[P['width'], P['height']]}")
    fields = {"key_path": os.path.abspath(args.key_path), "key_index": args.key_index,
              "model": os.path.abspath(args.model_path) if getattr(args, "model_path", "") else "",
              "iteration": getattr(args, "iteration", None)}
    unrecorded = []
    for k_, want in fields.items():
        if info.get(k_) in (None, "") or want in (None, ""):
            unrecorded.append(k_)
        elif info[k_] != want:
            bad.append(f"{k_} {info[k_]} != {want}")
    if len(info.get("sigma_cams", [])) != args.n_sigma:
        bad.append(f"{len(info.get('sigma_cams', []))} sigma renders != --n_sigma {args.n_sigma}")
    check = "fields"
    if ctx is not None:                    # render check: the model and the key camera made these files
        rgb, D0, _ = render_np(ctx.key, ctx.g0, ctx.pipe)
        ko = load_img(src("prep", "key_orig.png"))
        D0_old = load_npy(src("prep", "key_D0.npy"))
        p = vm.psnr_on(rgb.cpu(), ko) if tuple(ko.shape) == tuple(rgb.shape) else None
        both = (D0.cpu() > 0) & (D0_old > 0)
        drel = float(((D0.cpu() - D0_old).abs() / D0_old.clamp_min(1e-6))[both].median()) if bool(both.any()) else None
        if p is None or p < 40.0:
            bad.append(f"K0 render of the current model differs from {src('prep', 'key_orig.png')} (PSNR {p})")
        if drel is None or drel > 1e-3 or abs(int(both.sum()) - int((D0_old > 0).sum())) > 0.01 * D0_old.numel():
            bad.append(f"K0 depth of the current model differs from {src('prep', 'key_D0.npy')} (median rel {drel})")
        names = [c.image_name for c in s1.spread_pick(ctx.train, args.n_sigma)]
        if names != info.get("sigma_cams"):
            bad.append("sigma cameras differ from the source's")
        check = f"render (K0 PSNR {p:.1f} dB, median depth rel diff {drel})" if p is not None and drel is not None \
            else "render"
    elif unrecorded and not getattr(args, "reuse_unchecked", False):
        bad.append(f"the source does not record {unrecorded}: cannot check it without a K0 render (run the 'reuse' "
                   f"command, which renders, or pass --reuse_unchecked)")
    W, H = info["key_size"]
    kf_new, kf_old = load_img(args.keyframe, (W, H)), load_img(src("prep", "keyframe.png"))
    if kf_new.shape != kf_old.shape or float((kf_new - kf_old).abs().max()) > 1.5 / 255:
        bad.append(f"keyframe {args.keyframe} differs from {src('prep', 'keyframe.png')}")
    req = vm.read_request(src("prep", "moge_request.json"), "moge")
    rec = os.path.dirname(os.path.dirname(req["done"]))           # the run dir the request was written for
    miss = [it["out"] for it in req["items"]
            if not os.path.exists(os.path.join(src.root, os.path.relpath(it["out"], rec)))]
    if miss:
        bad.append(f"{len(miss)} MoGe outputs missing, e.g. {miss[0]}")
    if bad:
        raise SystemExit("reuse: " + "; ".join(bad))
    invalidate_after(run, "key_prep")
    for sub in ("prep", "moge_key"):
        if os.path.exists(run(sub)):
            shutil.rmtree(run(sub))
        shutil.copytree(src(sub), run(sub))
    txt = open(run("prep", "moge_request.json")).read().replace(rec + os.sep, dst_root + os.sep)
    with open(run("prep", "moge_request.json"), "w") as f:
        f.write(txt)
    info.update({k_: v for k_, v in fields.items() if v not in (None, "")})
    info["keyframe"] = os.path.abspath(args.keyframe)
    info["reuse_check"] = check
    dump(run("prep", "info.json"), info)
    write_step_args(run, args, "key_prep")
    out = {"reused_from": src.root, "items": len(req["items"]), "sigma_renders": len(info.get("sigma_cams", [])),
           "check": check, "unrecorded_in_source": unrecorded}
    dump(run("prep", "reused.json"), out)
    log(f"reuse: prep/ + moge_key/ copied from {src.root} ({out['items']} MoGe outputs)")
    return out


def main():
    from beags.common import parse_args
    dataset, pipe, opt, args = parse_args("VSE smoke S2", add_args)
    args.run = args.run or f"output/editing/vse/mip360_kitchen/s2/{args.hole}_{args.k_source}"
    run = Run(args.run)
    os.makedirs(run.root, exist_ok=True)
    if args.cmd.strip() == "check_args":           # slurm/vse_s2.sh, before its steps: drop stale outputs
        c, diff = invalidate_stale(run, args)
        log(f"check_args: {'all recorded flags match' if c is None else f'{c} and later steps invalidated'}")
        return
    if args.cmd.strip() == "reuse":
        if not args.reuse_from:
            raise SystemExit("reuse needs --reuse_from <run dir>")
        ctx = None
        if not args.reuse_unchecked:                 # the render check needs the model and the K0 camera
            ctx = make_ctx(dataset, pipe, opt, args, teacher=False)
        reuse_prep(args, run, ctx)
        return
    cmds = parse_cmds(args.cmd)
    if not args.force:                 # before the done-file test: changed flags must not end in "nothing to do"
        invalidate_stale(run, args)
    todo = [c for c in cmds if args.force or not os.path.exists(run(DONE[c]))]
    if not todo:
        log(f"nothing to do: {cmds} done in {run.root}")
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ctx = make_ctx(dataset, pipe, opt, args, teacher=todo != ["key_prep"])
    run_steps(ctx, run, cmds)          # all of cmds: a rerun step invalidates the later ones (invalidate_after)
    if torch.cuda.is_available():
        log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")


if __name__ == "__main__":
    main()
