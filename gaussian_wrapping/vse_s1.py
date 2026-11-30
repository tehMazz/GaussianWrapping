"""VSE smoke steps S1 and S1b (docs/vse/VSE_PLAN.md section 6): GW-only tests of the full finetune + geometry prior.

    python gaussian_wrapping/vse_s1.py -m output/recon/gw_beags/mip360_kitchen/train --iteration 30000 \
        [--steps s1,s1b] [--out output/editing/vse/mip360_kitchen] [--s1_iters 1500] [--s1b_iters 1500] [--deadline_min 27]
    (GPU; one 30 min debug job runs both: slurm/vse_s1.sh)

Setup (once): load the model, the 244 training cameras at the training resolution (--teacher_scale 1.0: 779x520 on
kitchen, which trains on images_4), 32 probe cameras at the same size (make_camera_path probe mode), the key K0
(frame --key_index of --key_path, the VACE smoke orbit's frame 0 by default) and two arcs from it (make_camera_path arc
mode): H+ (+20 deg azimuth kept, 0->+3 deg elevation, radius x1.05) and U (+5 deg, +16 deg,
x1.2), each 81 frames over 1.25x the kept values; accepted frames 1, 5, ..., 61 (frame 0 is K0).
Teacher cache (beags/vse_geom.TeacherCache): D0, A0, N0 of the original model at all of these cameras. Probe gate
and probe agreement weights. Rows of the original model that already break the free-space rules (centre in front of
D0 in some training view; opacity < 0.05 or scale > 0.1 extent) are "teacher-accepted": exempt from L_front, the veto
and the standard prune (D0 was rendered with them).

S1 (identity edit): targets = original renders at the 244 training cameras (native size) + the H+ accepted frames.
  A depth-only check first: 30 steps of |D - 1.02 D0| / D0 on one training camera with every lr 0 except xyz, whose
  lr is the one training_setup built (position_lr_init x spatial_lr_scale); the median D/D0 must close >= 10% of
  its gap to 1.02 (spatial_lr_scale fix, beags/vse_anchor.fix_position_lr; spatial_lr_scale must equal the extent). Then the full finetune (all parameters,
  densify/prune through beags/vse_anchor.AnchorState, priors on). Pass: PSNR vs targets >= 35 dB, median
  |D - D0| / D0 at training cameras <= 0.5%, xyz moved. Reports it/s with all losses.
S1b (synthetic geometry edit): an "edited ground truth" model = the original with the table-top Gaussians moved
  +3 cm along the table normal and a 10 cm red cube of 512 new Gaussians standing on the moved table top. Table
  rows: RANSAC plane (normal within 20 deg of the scene up) of the opaque centres within 2 units of the orbit focus,
  rows within 0.03 units of the plane whose flat axis is along the normal, largest 2D-connected patch near the focus.
  The table search reaches table_radius + --table_search units from the focus (the share of the patch on the search
  border is logged: a large one means the edit is cut by the search, not by the table edge).
  Cube position: the table cell with the least clutter above it, all of its 0.4 x 0.4 unit footprint on the table,
  inside the central 70% of K0, >= --cube_key_vis of its surface samples not occluded in K0 (teacher D0 of K0),
  nearest K0's centre-ray hit (+1 unit per occluded sample share); the GT render must then show >= --cube_key_vis of the cube in K0 (else the next of
  --cube_candidates cells). S = voxels (1.5 cm, dilated by 2) of the table rows before and after the move and of
  the cube. Targets = GT renders at K0 + the H+ and U accepted frames only.
  Held out: every --heldout_every-th training camera that sees the edit is removed from the prior (L_fs, L_n0,
  L_front, L_free, the veto); S1b targets are K0 + arcs only, so it is a true held-out view.
  ARMS (--s1b_arms; default the 5 marked *), each a fit from the ORIGINAL model with the same iterations and
  optimizer settings:
    priors_off               photometric, DN, L_mv, standard densify/prune
    priors_on                + L_fs, L_far, L_front, L_n0, L_free, veto (the geometry prior)
  * priors_on_depth          + L_d to a clean edit depth target (eps_s 0, sigma 0), weight --lambda_d
  * priors_on_depth_noisy    + L_d to a noisy one (--dhat_eps, --dhat_sigma)
    priors_off_depth         L_d (clean) without the prior: what the prior adds on top of the depth target
    priors_on_depth_strong   as priors_on_depth with weight --lambda_d_strong (does 0.2 lose to the photometric fit?)
    priors_on_depth_noseed   as priors_on_depth without seed-from-depth
  * priors_on_depth_lockout  as priors_on_depth, and the ORIGINAL rows whose centre lies outside S grown by
                             --lockout_dilate voxels get locked geometry (vse_anchor lock, colour free; densify / prune
                             never touch them): can outliers outside the edit come from anything but those rows?
  * priors_on_depth_noisy_lockout   the same on the noisy target
  * priors_on_depth_fs2      as priors_on_depth with L_fs outside S two-sided at equal weight, relu(|D - D0|/D0 -
                             --fs2_tau) (L_far's L_fs too), on --fs2_cams training cameras per geometry step (averaged)
    priors_on_depth_noisy_fs2       the same on the noisy target
  L_d (plan section 3 / step 1.1, edit depth by differential MoGe), SIMULATED: on the target frames only (K0 + arcs),
  D_hat = D0 + (1 + eps_s)(D_gt - D0) + sigma D_gt n, n = unit-std white noise blurred by --dhat_noise_px (seed
  --dhat_seed + frame index), on pixels where |D_gt - D0| > --dhat_thresh or the pixel ray meets S; loss = mean U
  |D - D_hat| / D_hat, U = exp(-|reprojection residual| / (--dhat_u_tol z)) against the neighbouring accepted frames
  (plan step 6; --dhat_u none: U = 1), ramped in over the first --d_ramp_frac of the iterations.
  xyz lr inside S: the Adam step of rows whose centre lies in S is multiplied by --s1b_s_xyz_mult (all arms): the cube
  needs rows to travel 0.4-0.9 units in front of the table, more than the S1b xyz schedule moves a row (<= 0.46).
  The prior already treats S as edit support (L_fs one-sided to the S entry depth, L_front / veto / L_free exempt
  rows in S, L_n0 / hole / alpha-excess / order terms skip S pixels), so it does not fight the depth target.
  Pass / fail per arm on the held-out training cameras and held-out probes (pooled as the mean of the two sets):
  edited-region median |D - D_gt| on the edit pixels some target frame saw ("covered", --cover_tol), cube and table
  separately (pass <= 1 cm each; the all-pixel values are reported too), unchanged-region outlier share (pass <= 3%;
  the fixed definition, see evaluate(): D matches D0 within 5% nowhere within --tol_px pixels, on pixels where the
  edited GT kept D0; the old plain |D - D0| / D0 > 5% share is still reported, with an outlier breakdown by sign,
  distance to the edit, D0 discontinuity, object label and A0, and a grid column of the outlier pixels; pixels the
  edit changed outside the edit mask are scored against D_gt instead and reported, not in the pass), floater mass (alpha of non-exempt centres in front of D0 - tau_add, mean over unchanged pixels;
  pass <= 1%), held-out probe metrics non-empty. The old priors_on / priors_off pass keys are kept. The training
  cameras the prior used are reported separately ("train_prior_fit", fit metrics only).
Kitchen scale: 4.03 units per metre (median MoGe scale, output/recon/mono_prior/mip360_kitchen/moge2/stats.json, CV 0.156):
  UNVERIFIED (3 cm = 0.121 units, 10 cm = 0.403, 1 cm = 0.040, tau_add 0.08 ~ 2 cm).

Loss per iteration (priors on):
  photo (0.8 L1 + 0.2 DSSIM on a target view) + 0.05 DN + [training-camera target: 0.5 L_fs on the same render]
  + every --geom_every: one geometry render, 75% a training camera (0.5 L_fs + 0.05 L_n0 + 0.1 hole term
  relu(A0 - 0.05 - A) outside S), 25% a used probe (0.1 L_far, which has the same hole term at 0.5)
  + every --front_every: 0.5 L_front over --front_cams random training cameras + every --free_every: 1e-3 L_free
  + every --mv_every on arc targets: L_mv = 0.3 NCC + 0.01 geo (PatchMatchFast) to an arc neighbour 2-6 accepted
  frames away. Densify (vse_anchor wrapper: top 1% abs-grad of the rows seen by the photometric renders, cap 1.3 P,
  clone children at opacity 0.05) every 100 iterations from 100 to 0.67 N; prune (opacity < 0.05, scale > 0.1 extent,
  + the veto with priors on) every 100 iterations and once after the fit; compute_3D_filter after each densify, for
  the densify children only (original rows keep the train-only filter D0 was rendered with). Optimizer visibility is
  per group (vse_anchor.group_visibility): rows seen by the photometric render + rows with a grad in that group.
  Densify children inherit the teacher-accepted flags. xyz lr = lr0 x position_lr_init x spatial_lr_scale (the
  training_setup value), decaying log-linearly by --xyz_lr_decay over the fit (S1: 0.25 -> x0.01 as the plan;
  S1b: 1.0 -> x0.1 so a row can travel ~0.4 units, the cube height; see --s1b_xyz_lr0).
Not in this script: sigma_MoGe (artifixer env), Q0 locks / L_anc (no key fit here), real MoGe depth targets (S1b
simulates them, see above).

Outputs (flat, output/editing/vse/mip360_kitchen/<mode>):
  s1/{metrics.json, grid.jpg}                 grid rows: 3 training cameras, 2 held-out probes, 1 arc frame
  (with fewer than 2 held-out probes through the gate, more training cameras / arc frames fill the grid to >= 5)
  s1b/{metrics.json, comparison.json (one row per arm + the original model), grid_<arm>.jpg,
       depth_targets_{clean,noisy}.jpg (K0 + arc frames: D_gt, D_hat, L_d pixels, U), edit_targets.jpg}
  Grid columns: Original GW | Target | VSE render | D0 | D | |D-D0|/D0 | alpha in front of D0 (S1b: + |D-D_gt|, the
  edit region: cube, table seen by a target, table no target saw, and the unchanged outliers: red in front, blue
  behind, bright = fixed metric, dark = old metric only, yellow = no depth).
"""
import json
import math
import os
import random
import sys
import time
import traceback
from argparse import Namespace
from collections import namedtuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
sys.path.insert(0, BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'submodules'))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import make_camera_path as mcp
from beags.common import load_model, parse_args
from scene import GaussianModel
from beags.vse_anchor import AnchorState, BIRTH_SEED, fix_position_lr, group_visibility
from beags import vse_geom as vg

C0 = 0.28209479177387814  # SH degree-0 constant
TRACE_EVERY = 100        # fit: log line + diag trace every this many iterations (vse_video.py lowers it)
ACCEPTED = [0] + list(range(1, 62, 4))   # accepted arc frames: 0 (the key) and 1, 5, ..., 61 (latent-sampled, plan 1b)
DEV = "cuda"              # the job's device; tests/test_vse.py sets "cpu" for its dry run with a fake renderer
ARCS = {"H+": (25.0, 3.75, 1.0625), "U": (6.25, 20.0, 1.25)}   # az, el (deg), radius at frame 80 = 1.25 x kept
# S1b arms: priors, depth target (None | "clean" | "noisy"), L_d weight ("lambda_d" | "lambda_d_strong"), seed-from-depth
# before the fit (depth arms only; --seed_from_depth 0 turns it off everywhere), lockout (original rows outside S grown
# by --lockout_dilate voxels get locked geometry), fs2 (L_fs outside S two-sided at --fs2_tau, on --fs2_cams training
# cameras per geometry step)
Arm = namedtuple("Arm", "priors depth weight seed lockout fs2")
S1B_ARMS = {"priors_off": Arm(False, None, None, False, False, False),
            "priors_on": Arm(True, None, None, False, False, False),
            "priors_on_depth": Arm(True, "clean", "lambda_d", True, False, False),
            "priors_on_depth_noisy": Arm(True, "noisy", "lambda_d", True, False, False),
            "priors_off_depth": Arm(False, "clean", "lambda_d", True, False, False),
            "priors_on_depth_strong": Arm(True, "clean", "lambda_d_strong", True, False, False),
            "priors_on_depth_noseed": Arm(True, "clean", "lambda_d", False, False, False),
            "priors_on_depth_lockout": Arm(True, "clean", "lambda_d", True, True, False),
            "priors_on_depth_noisy_lockout": Arm(True, "noisy", "lambda_d", True, True, False),
            "priors_on_depth_fs2": Arm(True, "clean", "lambda_d", True, False, True),
            "priors_on_depth_noisy_fs2": Arm(True, "noisy", "lambda_d", True, False, True)}
S1B_DEFAULT = ["priors_on_depth", "priors_on_depth_noisy", "priors_on_depth_lockout", "priors_on_depth_noisy_lockout",
               "priors_on_depth_fs2"]


def s1b_arms(args):
    arms = [x.strip() for x in args.s1b_arms.replace("+", ",").split(",") if x.strip()]
    bad = [x for x in arms if x not in S1B_ARMS]
    if bad or not arms:
        raise SystemExit(f"unknown / empty --s1b_arms {bad}; choose from {list(S1B_ARMS)}")
    return list(dict.fromkeys(arms))


def add_args(parser):
    parser.add_argument("--steps", default="s1,s1b", help="comma list of s1, s1b")
    parser.add_argument("--out", default="output/editing/vse/mip360_kitchen")
    parser.add_argument("--key_path", default="output/editing/vace/mip360_kitchen/smoke/path.json")
    parser.add_argument("--key_index", type=int, default=0)
    parser.add_argument("--s1_iters", type=int, default=1500)
    parser.add_argument("--s1b_iters", type=int, default=1500)
    parser.add_argument("--deadline_min", type=float, default=27.0,
                        help="wall clock budget of the whole script; fits stop early to keep it")
    parser.add_argument("--eval_reserve_s", type=float, default=40.0,
                        help="time kept per fit for its evaluation (job 65308116: ~3 s per S1b evaluation)")
    parser.add_argument("--teacher_scale", type=float, default=1.0,
                        help="size of the training cameras used for teacher, targets and evaluation, as a factor of "
                             "the loaded training size (kitchen: images_4 = 779x520 native)")
    parser.add_argument("--n_probes", type=int, default=32)
    parser.add_argument("--probe_seed", type=int, default=0)
    parser.add_argument("--probe_cov_min", type=float, default=0.5, help="probe gate: min covered share (A0 > 0.5)")
    parser.add_argument("--probe_cov_max", type=float, default=1.0,
                        help="probe gate: max covered share (plan 0.98 rejects every probe of an enclosed 360 scene: "
                             "kitchen 1.00 on all 32)")
    parser.add_argument("--probe_min_depth_frac", type=float, default=0.1,
                        help="probe gate: robust min D0 >= this x probe radius (kitchen: ~0.77)")
    parser.add_argument("--seed", type=int, default=0)
    # loss schedule and weights (plan section 3)
    parser.add_argument("--geom_every", type=int, default=2)
    parser.add_argument("--front_every", type=int, default=2)
    parser.add_argument("--front_cams", type=int, default=8)
    parser.add_argument("--free_every", type=int, default=4)
    parser.add_argument("--mv_every", type=int, default=3)
    parser.add_argument("--lambda_dn", type=float, default=0.05)
    parser.add_argument("--lambda_fs", type=float, default=0.5)
    parser.add_argument("--lambda_far", type=float, default=0.1)
    parser.add_argument("--lambda_front", type=float, default=0.5)
    parser.add_argument("--lambda_n0", type=float, default=0.05)
    parser.add_argument("--lambda_hole", type=float, default=0.1,
                        help="alpha_deficit relu(A0 - 0.05 - A) outside S at training-camera geometry renders (L_fs "
                             "skips pixels with no depth, so it alone never refills a hole)")
    parser.add_argument("--lambda_free", type=float, default=1e-3)
    parser.add_argument("--lambda_mv", type=float, default=1.0, help="x (0.3 NCC + 0.01 geo); 0 = off")
    parser.add_argument("--lambda_rest", type=float, default=0.0, help="L2 pull of f_rest to 0 (plan; off for S1/S1b)")
    parser.add_argument("--front_norm", choices=["violators", "valid"], default="violators")
    parser.add_argument("--tau_add", type=float, default=vg.TAU_ADD)
    parser.add_argument("--s_cap", type=float, default=None,
                        help="inside S without a depth estimate: max units in front of D0 (plan 0.4); default: "
                             "the depth where the pixel ray enters S")
    # optimisation
    parser.add_argument("--ft_dc_lr", type=float, default=0.0013, help="f_dc lr (kitchen training value)")
    parser.add_argument("--xyz_lr0", type=float, default=0.25,
                        help="S1: xyz lr = this x position_lr_init (1.6e-4) x spatial_lr_scale (= extent)")
    parser.add_argument("--xyz_lr_decay", type=float, default=0.01)
    parser.add_argument("--s1b_xyz_lr0", type=float, default=1.0)
    parser.add_argument("--s1b_xyz_lr_decay", type=float, default=0.1)
    parser.add_argument("--s1b_s_xyz_mult", type=float, default=3.0,
                        help="S1b: Adam xyz step x this for rows whose centre lies in S (all arms; 1 = off)")
    # S1b edit depth target L_d (simulated differential MoGe)
    parser.add_argument("--s1b_arms", default=",".join(S1B_DEFAULT),
                        help=f"list of arms, joined by ',' or '+' (default: {', '.join(S1B_DEFAULT)}); all: "
                             f"{', '.join(S1B_ARMS)}")
    parser.add_argument("--lockout_dilate", type=int, default=2,
                        help="*_lockout arms: original rows whose centre lies outside S grown by this many voxels get "
                             "locked geometry (colour stays free; densify / prune never touch them)")
    parser.add_argument("--fs2_tau", type=float, default=0.01,
                        help="*_fs2 arms: L_fs outside S = relu(|D - D0| / D0 - this) (both sides, equal weight)")
    parser.add_argument("--fs2_cams", type=int, default=3,
                        help="*_fs2 arms: training cameras per geometry step (L_fs + L_n0 + hole term, mean over them)")
    parser.add_argument("--lambda_d", type=float, default=0.2, help="L_d weight (plan 0.2)")
    parser.add_argument("--lambda_d_strong", type=float, default=1.0, help="L_d weight of priors_on_depth_strong")
    parser.add_argument("--d_ramp_frac", type=float, default=0.3, help="L_d ramps 0 -> 1 over this share of the fit")
    parser.add_argument("--dhat_eps", type=float, default=0.1, help="noisy arm: scale error eps_s of D_gt - D0")
    parser.add_argument("--dhat_sigma", type=float, default=0.01, help="noisy arm: noise std as a share of the depth")
    parser.add_argument("--dhat_noise_px", type=float, default=16.0,
                        help="std (pixels at the target size) of the Gaussian blur that makes the noise smooth")
    parser.add_argument("--dhat_seed", type=int, default=0, help="noise seed (frame k uses seed x 1000003 + k)")
    parser.add_argument("--dhat_thresh", type=float, default=0.02,
                        help="L_d pixels: |D_gt - D0| > this (units; 0.02 ~ 0.5 cm) or the pixel ray meets S")
    parser.add_argument("--dhat_u", choices=["warp", "none"], default="warp",
                        help="U of L_d: warp = reprojection consistency with the neighbouring frames; none = 1")
    parser.add_argument("--dhat_u_tol", type=float, default=0.01, help="U = exp(-|residual| / (this x depth))")
    parser.add_argument("--seed_from_depth", type=int, default=1,
                        help="S1b depth arms (not *_noseed): before the fit, add Gaussians at the D_hat points that "
                             "lie in front of the current surface (densify cannot lift mass off the table plane)")
    parser.add_argument("--seed_frames", choices=["key", "key_ends"], default="key",
                        help="frames whose D_hat seeds: K0, or K0 + the last frame of each arc")
    parser.add_argument("--seed_stride", type=int, default=2, help="seed every n-th pixel (rows and columns)")
    parser.add_argument("--seed_gap", type=float, default=0.05,
                        help="seed where D_hat < D0 - this (units; 0.05 ~ 1.2 cm)")
    parser.add_argument("--seed_noise_k", type=float, default=3.0,
                        help="the seed gap grows by this x sigma_rel x D_hat (noisy arm: no seed layer from noise)")
    parser.add_argument("--seed_opacity", type=float, default=0.5)
    parser.add_argument("--seed_scale", type=float, default=0.6, help="seed std = this x the seed spacing")
    parser.add_argument("--cover_tol", type=float, default=0.02,
                        help="an edit pixel is covered when a target frame sees its point within this x depth")
    parser.add_argument("--densify_every", type=int, default=100)
    parser.add_argument("--densify_from", type=int, default=100)
    parser.add_argument("--densify_until_frac", type=float, default=0.67)
    parser.add_argument("--densify_top", type=float, default=0.01)
    parser.add_argument("--budget_frac", type=float, default=1.3)
    parser.add_argument("--clone_opacity", type=float, default=0.05)
    parser.add_argument("--newborn_grace", type=int, default=200)
    # growth arms (docs/vse/constrained_fit_proposal.md R1/R2, batch 1); every default = off = the S3 behaviour
    parser.add_argument("--birth_ratio_max", type=float, default=0.0,
                        help="needle cap at birth: a densify child with s1/s2 above this gets s1 = this x s2; 0 = off")
    parser.add_argument("--resplit_grace", type=int, default=0,
                        help="rows born in this fit younger than this many iterations are no densify candidates "
                             "(split lineages: a long child re-split at once makes a streak); 0 = off")
    parser.add_argument("--lambda_aniso", type=float, default=0.0,
                        help="weight of L_aniso = mean relu(log(s1/s2) - log r_i) over free rows; 0 = off")
    parser.add_argument("--lambda_keep", type=float, default=0.0,
                        help="L_keep (AnchorState.keep_loss): pull every row present at the fit start back to its "
                             "start state (geometry, opacity, DC + SH colour); rows the edit does not need stay put "
                             "because Adam normalises each row's total gradient; 0 = off")
    parser.add_argument("--keep_norm", choices=["l1", "l2"], default="l1",
                        help="L_keep per-term penalty: l1 (Charbonnier: few large changes) or l2")
    parser.add_argument("--vis_gate", type=float, default=0.0,
                        help="VisibleAdam: a row is stepped only when it is in the photometric view AND its mean "
                             "transmittance there (beags.visibility.phi_t of render_ours vis) is >= this (e.g. 0.1: "
                             "hidden rows get no step from tiny gradients); 0 = off (radii > 0 | any grad)")
    parser.add_argument("--aniso_ratio", type=float, default=5.0,
                        help="L_aniso ratio r (rows born in the fit; rows present at the start: max(r, own ratio)); "
                             "--aniso_prune prunes born rows above 2 r")
    parser.add_argument("--aniso_prune", type=int, default=0, choices=[0, 1],
                        help="1: at each regular prune before the final one, rows born in this fit past "
                             "--newborn_grace with s1/s2 > 2 x --aniso_ratio are pruned")
    parser.add_argument("--p_key", type=float, default=0.15, help="S1b: share of iterations on K0")
    # S1b synthetic edit
    parser.add_argument("--units_per_m", type=float, default=vg.KITCHEN_UNITS_PER_M)
    parser.add_argument("--offset_cm", type=float, default=3.0)
    parser.add_argument("--cube_cm", type=float, default=10.0)
    parser.add_argument("--cube_side_n", type=int, default=8)
    parser.add_argument("--s_voxel_cm", type=float, default=1.5)
    parser.add_argument("--s_dilate", type=int, default=2)
    parser.add_argument("--table_radius", type=float, default=2.0, help="units around the focus for the plane fit")
    parser.add_argument("--table_band", type=float, default=0.03)
    parser.add_argument("--table_search", type=float, default=3.0,
                        help="table rows are searched up to table_radius + this from the focus (kitchen, CPU check: "
                             "+0.5 cuts the table, 6.5%% of the patch on the border; +3.0 leaves 1.0%%)")
    parser.add_argument("--cube_key_vis", type=float, default=0.8,
                        help="min share of the cube visible (not occluded by the scene) in K0")
    parser.add_argument("--cube_candidates", type=int, default=5, help="cube cells tried in rank order")
    parser.add_argument("--heldout_every", type=int, default=8,
                        help="S1b: every n-th training camera that sees the edit is held out of the prior")
    parser.add_argument("--edit_share_min", type=float, default=0.003,
                        help="held-out training cameras whose edited region covers at least this image share")
    parser.add_argument("--max_eval_train", type=int, default=40)
    # unchanged-region metric (S1b audit) and its outlier diagnostic
    parser.add_argument("--tol_px", type=int, default=1,
                        help="unchanged outliers (fixed metric): D must match D0 within 5%% somewhere in this pixel "
                             "radius (a silhouette shifted by <= tol_px is not an outlier)")
    parser.add_argument("--gt_same_rel", type=float, default=0.01,
                        help="unchanged pixels (fixed metric) also need |D_gt - D0| <= this x D0 (the edited GT kept "
                             "the original depth there)")
    parser.add_argument("--disc_rel", type=float, default=0.05,
                        help="outlier diagnostic: a D0 discontinuity = its 3x3 window spans more than 1 + this")
    parser.add_argument("--diag_a0", type=float, default=0.9, help="outlier diagnostic: A0 split")
    parser.add_argument("--grid_width", type=int, default=360, help="tile width in the grids")
    # FV study (docs/vse/fewview_plan.md); every default = off = the existing fit, byte-identical
    parser.add_argument("--trust_xyz_voxels", type=float, default=0.0,
                        help="trust box (FV3): post-step |dxyz| <= this x voxel edge (s_voxel_cm/100 x units_per_m); "
                             "0 = off")
    parser.add_argument("--trust_scale_ratio", type=float, default=0.0,
                        help="trust box: log-scale growth capped at log(this), shrinking free; must be > 1 "
                             "(0 < value <= 1 is refused), 0 = off")
    parser.add_argument("--trust_opa_delta", type=float, default=0.0,
                        help="trust box: raw opacity clamped to start +/- this; 0 = off")
    parser.add_argument("--trust_scale_shrink", type=float, default=0.0,
                        help="trust box: per-axis log-scale floor at log(start) - log(this), i.e. a row may shrink "
                             "at most by this factor (the growth cap is untouched; children measured from their "
                             "birth state); must be > 1 (0 < value <= 1 is refused), 0 = off. G2 round 2: the "
                             "residual L_fs excess came from scale shrink inside the trust box")
    parser.add_argument("--fv_anchor_lambda", type=float, default=0.0,
                        help="FV6 graded decoupled anchor: p -= lr x this x I_i x (p - p0) after each step, outside "
                             "Adam; 0 = off")
    parser.add_argument("--fv_gate_tau", type=float, default=0.0,
                        help="FV2 hard gate: only rows whose max normalized V_train contribution >= this are updated "
                             "(mask = AnchorState.set_fv_train; moments of the rest untouched); 0 = off")
    # the two flags below moved here from vse_fewview.add_args 2026-11-28 so vse_s3 --g2_fv shares them
    parser.add_argument("--fv_step_scale", type=float, default=0.0,
                        help="FV7 (user-requested): scale each row's applied update delta by "
                             "clamp(w / this, 0, 1) - full step at >= this many px of blend mass over the edit/arc "
                             "views, proportionally less below, no step at 0; 0 = off")
    parser.add_argument("--fv_gate_signal", choices=["cmax", "w"], default="cmax",
                        help="FV2 gate signal: cmax (mean alpha*T per footprint pixel; tops out ~0.15 on kitchen, "
                             "so tau 0.1 selects almost nothing) or w (blend mass in PIXELS; tau ~1 = 'owns at "
                             "least one pixel'; the 2026-11-27 recalibration)")
    parser.add_argument("--fv_lr_warmup", type=int, default=0,
                        help="pass-through to fit(lr_warmup=): every group's lr x min(1, it/N) over the first N "
                             "its (analyst lever: the naive damage lands in the first ~150 its); 0 = off; moved "
                             "here from vse_fewview.add_args 2026-11-28 so vse_s3 --g2_fv shares it")
    # reply 34: the passive reliability ledger (record only; defaults off = byte-identical, nothing created/timed)
    parser.add_argument("--ledger", type=int, default=0, choices=[0, 1],
                        help="1: record the per-row reliability ledger during fit() (beags/ledger.py: supervision "
                             "mass by draw bucket, applied updates, trust-box clamps, births/deaths, derived "
                             "U/R/E/N + at-risk sets) into --ledger_out; records only - no step, mask, weight, "
                             "class decision or RNG draw changes")
    parser.add_argument("--ledger_out", default="",
                        help="directory the ledger .pt/.json land in (REQUIRED with --ledger 1: fit() cannot "
                             "derive <run>/<stage>_fit itself; the file name carries the fit tag so chained fits "
                             "never overwrite each other)")


def log(msg):
    print(f"[vse_s1] {msg}", flush=True)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ====================================================================== setup
class Ctx(Namespace):
    """Everything the steps share (cameras, teacher, original model, deadline)."""

    def remaining(self):
        return self.deadline - (time.time() - self.t0)


def build_cameras(ctx):
    """Training cameras (full and half resolution), probes, K0 and the H+ / U arcs."""
    scene, a = ctx.scene, ctx.args
    train_full = scene.getTrainCameras()
    all_cams = list(train_full) + list(scene.getTestCameras())
    Rc2w = np.stack([np.asarray(c.R) for c in all_cams])
    C = np.stack([-np.asarray(c.R) @ np.asarray(c.T) for c in all_cams])
    up = -Rc2w[:, :, 1].mean(0)
    up /= np.linalg.norm(up)
    focus = mcp.focus_point(C, Rc2w[:, :, 2])
    rel = C - focus
    dist = np.linalg.norm(rel, axis=1)
    elev = np.degrees(np.arcsin(np.clip((rel @ up) / dist, -1, 1)))
    r_med, e0 = float(np.median(dist)), float(np.median(elev))
    ctx.up, ctx.focus, ctx.r_med = up, focus, r_med
    ctx.train_full = list(train_full)
    ctx.train = [vg.scaled_camera(c, a.teacher_scale, name=f"train/{c.image_name}") for c in train_full]
    W, H = ctx.train[0].image_width, ctx.train[0].image_height
    frames, meta = mcp.probe_frames(focus, r_med, e0, up, a.n_probes, seed=a.probe_seed)
    fovx, fovy = train_full[0].FoVx, train_full[0].FoVy
    ctx.probes = [vg.make_camera(f, fovx, fovy, W, H, f"probe/{k:02d}", 10000 + k) for k, f in enumerate(frames)]
    ctx.probe_meta = meta
    P = json.load(open(a.key_path))
    ctx.key_fov = (P["fovx"], P["fovy"], P["width"], P["height"])
    ctx.w2c_key = np.array(P["frames"][a.key_index]["w2c"], dtype=np.float64)
    ctx.key = vg.make_camera(ctx.w2c_key, P["fovx"], P["fovy"], P["width"], P["height"], "key/K0", 20000)
    log(f"{len(ctx.train)} training cameras at {W}x{H}, {len(ctx.probes)} probes (radius {r_med:.2f} x U(1.2,1.5), "
        f"elevation {e0:.1f} + U(10,30) deg), key {a.key_path}[{a.key_index}] at {P['width']}x{P['height']}, "
        f"up {np.round(up, 3).tolist()}, focus {np.round(focus, 3).tolist()}")


def build_arcs(ctx):
    """H+ and U arcs from K0 about the pivot at the teacher depth of K0's centre pixel; accepted frames only."""
    t = ctx.teacher.get("key/K0", "cpu")
    D0 = t["D0"]
    h, w = D0.shape
    win = D0[h // 2 - 4:h // 2 + 5, w // 2 - 4:w // 2 + 5]
    pivot = float(win[win > 0].median()) if (win > 0).any() else ctx.r_med
    ctx.pivot_depth = pivot
    fovx, fovy, W, H = ctx.key_fov
    ctx.arcs = {}
    for name, (az, el, rs) in ARCS.items():
        frames, pv, _ = mcp.arc_frames(ctx.w2c_key, pivot, ctx.up, az, el, rs, 81)
        cams = [ctx.key]
        for k in ACCEPTED[1:]:
            cams.append(vg.make_camera(frames[k], fovx, fovy, W, H, f"arc_{name}/{k:02d}", 21000 + len(ctx.arcs) * 100 + k))
        ctx.arcs[name] = cams
    log(f"arcs from K0, pivot depth {pivot:.3f} (teacher centre median): " +
        ", ".join(f"{n}: az {a:+.2f} el {e:+.2f} r x{r} at frame 80, {len(ctx.arcs[n]) - 1} accepted" for n, (a, e, r)
                  in ARCS.items()))


def build_teacher(ctx):
    t0 = time.time()
    T = vg.TeacherCache()
    T.add(ctx.key, ctx.g0, ctx.pipe, "key")
    ctx.teacher = T
    build_arcs(ctx)
    for cam in ctx.train:
        T.add(cam, ctx.g0, ctx.pipe, "train")
    for cam, m in zip(ctx.probes, ctx.probe_meta):
        T.add(cam, ctx.g0, ctx.pipe, "probe", meta=m)
    for name, cams in ctx.arcs.items():
        for cam in cams[1:]:
            T.add(cam, ctx.g0, ctx.pipe, "arc")
    sync()
    log(f"teacher cache: {len(T.entries)} views, {T.nbytes() / 2 ** 30:.2f} GB host RAM, {time.time() - t0:.1f} s")

    # probe gate (plan step 0.4) + agreement with the 4 nearest training cameras
    tv = [T.views[c.image_name] for c in ctx.train]
    ctx.probe_used, ctx.probe_held, ctx.probe_weight, rows = [], [], {}, []
    for cam, m in zip(ctx.probes, ctx.probe_meta):
        e = T.entries[cam.image_name]
        v = T.views[cam.image_name]
        radius = float(np.linalg.norm(v.centre.numpy() - ctx.focus))
        ok, info = vg.probe_gate(e["D0"], e["A0"], radius, min_depth_frac=ctx.args.probe_min_depth_frac,
                                 cov_range=(ctx.args.probe_cov_min, ctx.args.probe_cov_max))
        near = vg.nearest_views(v, tv, 4)
        agree, cnt = vg.probe_agreement(e["D0"].to(DEV), v.to(DEV),
                                        [T.entries[ctx.train[i].image_name]["D0"].to(DEV) for i in near],
                                        [tv[i].to(DEV) for i in near])
        ctx.probe_weight[cam.image_name] = agree
        rows.append(f"{cam.image_name}: {'ok ' if ok else 'REJ'} {'held' if m['holdout'] else 'used'} "
                    f"cov {info['coverage']:.2f} dmin {info['min_depth']:.2f}/r {radius:.2f} agree {agree:.2f}")
        if ok:
            (ctx.probe_held if m["holdout"] else ctx.probe_used).append(cam)
    log(f"probe gate (coverage in [{ctx.args.probe_cov_min}, {ctx.args.probe_cov_max}], robust min D0 >= "
        f"{ctx.args.probe_min_depth_frac} r):\n  " + "\n  ".join(rows))
    log(f"probes: {len(ctx.probe_used)} used, {len(ctx.probe_held)} held out (passed the gate)")


@torch.no_grad()
def base_flags(ctx):
    """Rows of the original model that already break the per-centre rules (teacher-accepted)."""
    g0 = ctx.g0
    names = [c.image_name for c in ctx.train]
    views, d0m, a0, _ = ctx.teacher.mirror(names, device=DEV)
    counts = vg.front_counts(g0.get_xyz, views, d0m, a0, tau_add=ctx.args.tau_add)
    op = g0.get_opacity[:, 0]
    prune = (op < 0.05) | (g0.get_scaling.max(1).values > 0.1 * ctx.extent)
    ctx.base_front, ctx.base_prune = counts >= 1, prune
    log(f"teacher-accepted rows of the original: {int((counts >= 1).sum())} in front of D0 in >= 1 training view "
        f"({int((counts >= 2).sum())} in >= 2, the veto rule), {int(prune.sum())} meet the standard prune "
        f"(of {g0.get_xyz.shape[0]})")


def setup(ctx):
    build_cameras(ctx)
    build_teacher(ctx)
    base_flags(ctx)
    a = ctx.args
    ctx.opt_ft = Namespace(**vars(ctx.opt))
    ctx.opt_ft.feature_dc_lr = a.ft_dc_lr
    ctx.opt_ft.feature_rest_lr = a.ft_dc_lr / 20.0
    ctx.label_cache = {}                         # teacher_labels: per-camera object label of the original model
    ctx.filter_cams = ctx.train_full + [c for cams in ctx.arcs.values() for c in cams[1:]] + [ctx.key] + ctx.probes


# ====================================================================== models
_ROW_ATTRS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")


def _new_model(g0, tensors, filter_3D):
    g = GaussianModel(g0.max_sh_degree, use_mip_filter=True, use_radegs_densification=True,
                      n_gaussian_features=g0.n_gaussian_features if g0.use_gaussian_features else 0,
                      use_unbounded_opacity=g0.use_unbounded_opacity)
    for attr, t in tensors.items():
        setattr(g, attr, nn.Parameter(t.detach().clone().contiguous().requires_grad_(True)))
    g.filter_3D = filter_3D.detach().clone()
    g.active_sh_degree = g0.active_sh_degree
    n = g._xyz.shape[0]                     # prune/densify slice the culling buffers; one view is enough here
    g._culling = torch.zeros(n, 1, dtype=torch.bool, device=DEV)
    g.factor_culling = torch.ones(n, 1, device=DEV)
    g.max_radii2D = torch.zeros(g._xyz.shape[0], device=DEV)
    return g


def _attrs(g0):
    if g0.learn_occupancy or g0.use_confidence:
        raise NotImplementedError("occupancy / confidence models are not handled by vse_s1")
    return _ROW_ATTRS + (("_gaussian_features",) if g0.use_gaussian_features else ())


def with_seed_rows(ctx, tensors, filter_3D, seed):
    """Append seed-from-depth rows to the row tensors {attr: (P, ...)} (fresh_model's seed rows; vse_s2.py reuses
    it on a saved state). Returns (tensors, filter_3D, number of seed rows)."""
    g0 = ctx.g0
    m = 0 if seed is None else int(seed["xyz"].shape[0])
    if not m:
        return tensors, filter_3D, 0
    a = ctx.args
    op = min(max(a.seed_opacity, 1e-4), 1 - 1e-4)
    if g0.use_unbounded_opacity:
        raise NotImplementedError("seed_from_depth: unbounded opacity is not handled")
    add = {"_xyz": seed["xyz"].to(DEV).float(),
           "_features_dc": ((seed["rgb"].to(DEV).float() - 0.5) / C0).view(m, 1, 3),
           "_features_rest": torch.zeros(m, *g0._features_rest.shape[1:], device=DEV),
           "_opacity": torch.full((m, 1), math.log(op / (1 - op)), device=DEV),
           "_scaling": torch.log(a.seed_scale * seed["spacing"].to(DEV).float().clamp_min(1e-6))[:, None].repeat(1, 3),
           "_rotation": torch.tensor([1.0, 0, 0, 0], device=DEV).repeat(m, 1)}
    if g0.use_gaussian_features:
        add["_gaussian_features"] = torch.zeros(m, g0._gaussian_features.shape[1], device=DEV)
    tensors = {k: torch.cat([v.detach(), add[k].to(v.dtype)]) for k, v in tensors.items()}
    filter_3D = torch.cat([filter_3D, torch.zeros(m, 1, device=DEV, dtype=filter_3D.dtype)])
    return tensors, filter_3D, m


def fresh_model(ctx, extras=True, seed=None):
    """Trainable copy of the original model (optimizer, AnchorState, teacher-accepted flags, original row ids).
    seed: optional {"xyz" (M, 3), "rgb" (M, 3), "spacing" (M,)} rows appended (seed-from-depth): isotropic, opacity
    --seed_opacity, not teacher-accepted, original id 0, born_it 0 (newborn grace) and their own 3D filter."""
    g0 = ctx.g0
    tensors, filt, m = with_seed_rows(ctx, {a: getattr(g0, a) for a in _attrs(g0)}, g0.filter_3D, seed)
    g = _new_model(g0, tensors, filt)
    fix_position_lr(g, ctx.extent)
    g.training_setup(ctx.opt_ft)
    anc = AnchorState(g)
    n = g._xyz.shape[0]
    new = torch.zeros(n, dtype=torch.bool, device=DEV)
    new[n - m:] = m > 0
    if m:
        anc.born_it[new] = 0                     # newborn grace at the first prunes; densify refreshes their filter
        anc.mark_birth(new, BIRTH_SEED)          # birth log (vg_birth / vg_birth_scale)
        anc.compute_3D_filter(ctx.filter_cams, rows=new)
    if extras:
        pad = torch.zeros(m, dtype=torch.bool, device=DEV)
        # densify children inherit the teacher acceptance: a split replaces the parent with the same content
        g.register_extra("vg_base_front", torch.cat([ctx.base_front, pad]), "parent")
        g.register_extra("vg_base_prune", torch.cat([ctx.base_prune, pad]), "parent")
        g.register_extra("vg_orig_id", torch.cat([torch.arange(1, n - m + 1, device=DEV, dtype=torch.int64),
                                                  torch.zeros(m, dtype=torch.int64, device=DEV)]), "zero")
        # reply 23 item 3 (edit_lobe.row_classes): the birth-log parent linkage - the G0 ancestor id each row
        # descends from. "parent" inheritance: clones / splits carry their parent's id, seeds (and their
        # descendants) 0, so a mass-less newborn can inherit its parent's U/R/E class
        g.register_extra("vg_lineage_id", torch.cat([torch.arange(1, n - m + 1, device=DEV, dtype=torch.int64),
                                                     torch.zeros(m, dtype=torch.int64, device=DEV)]), "parent")
    return g, anc


# ====================================================================== training
def photo_loss(img, gt, lambda_dssim=0.2):
    from fused_ssim import fused_ssim
    l1 = (img - gt).abs().mean()
    return (1 - lambda_dssim) * l1 + lambda_dssim * (1 - fused_ssim(img[None], gt[None], padding="valid"))


def weighted_photo_loss(img, gt, w, lambda_dssim=0.2):
    """photo_loss with a per-pixel weight w (H, W): (1 - l) mean(w |img - gt|) + l DSSIM, the DSSIM on img with the
    w = 0 pixels replaced by gt (they add nothing; fused_ssim gives only the mean). vse_s2.py L_gen."""
    from fused_ssim import fused_ssim
    l1 = (w[None] * (img - gt).abs()).mean()
    m = (w > 0).float()[None]
    mixed = img * m + gt * (1 - m)
    return (1 - lambda_dssim) * l1 + lambda_dssim * (1 - fused_ssim(mixed[None], gt[None], padding="valid"))


@torch.no_grad()
def make_targets(ctx, g, cams, kind):
    """Render g at cams -> target dicts; the camera's original_image is set to the target (L_mv reads gray_image)."""
    out = []
    for cam in cams:
        rgb = vg.render_geom(cam, g, ctx.pipe)["rgb"].clamp(0, 1)
        cam.original_image = rgb.float().cpu()
        out.append({"cam": cam, "rgb": rgb.half().cpu(), "name": cam.image_name, "kind": kind})
    return out


def arc_neighbours(ctx, targets):
    """{name: [neighbour cams 2-6 accepted frames away in the same arc]} for L_mv."""
    tset = {t["name"] for t in targets}
    nb = {}
    for cams in ctx.arcs.values():
        for i, c in enumerate(cams):
            if c.image_name not in tset:
                continue
            nb.setdefault(c.image_name, [])
            nb[c.image_name] += [cams[j] for j in range(len(cams)) if 2 <= abs(i - j) <= 6 and cams[j].image_name in tset]
    return nb


def xyz_lr_base(ctx, g):
    """position_lr_init x spatial_lr_scale: the xyz lr training_setup builds (0 without vse_anchor.fix_position_lr)."""
    if abs(g.spatial_lr_scale - ctx.extent) > 1e-6 * max(1.0, ctx.extent):
        raise RuntimeError(f"spatial_lr_scale {g.spatial_lr_scale} != extent {ctx.extent}: fix_position_lr missing")
    return ctx.opt_ft.position_lr_init * g.spatial_lr_scale


@torch.no_grad()
def apply_s_xyz_mult(xyz, x_before, inside, mult):
    """Scale this iteration's xyz step of the rows `inside` (S membership of the PRE-step centres) by mult, in place:
    xyz = x_before + mult (xyz - x_before) there, other rows untouched (Adam's step is grad-scale free, so the step
    itself is scaled). Locked rows were restored by optimizer_step: their step is 0 and stays 0."""
    if mult != 1.0 and inside.any():
        xyz[inside] += (mult - 1.0) * (xyz[inside] - x_before[inside])


def plateau_due(it, n_iters, plateau, final_prune_it=None):
    """fit's plateau test runs before iteration `it` when it - 1 is a multiple of the window w, at least 2 w and
    min_frac x n_iters; once the final prune ran (at the end of iteration final_prune_it) only when both compared
    windows lie after it (it - 1 >= final_prune_it + 2 w): the repair is judged on post-prune windows, never against
    the pre-prune loss (a check right after the prune would stop the fit with no repair)."""
    w = int(plateau[0])
    done = it - 1
    if w <= 0 or done < max(2 * w, plateau[2] * n_iters) or done % w:
        return False
    return final_prune_it is None or done >= final_prune_it + 2 * w


def fit(ctx, g, anc, targets, n_iters, priors, support=None, xyz_lr0=0.25, xyz_decay=0.01, p_key=0.0,
        time_limit=None, tag="", prior_cams=None, lambda_d=0.0, d_ramp_frac=0.3, s_xyz_mult=1.0, diag=None,
        fs_cams=1, fs_two_sided_tau=None, anc_extra=None, anc_extra_weight=10.0, color_lr=None, prune_until=None,
        plateau=None, prune_until_time=None, groups=None, budget_rows=None, prune_hook=None, lr_warmup=0,
        final_prune=True):
    """The VSE window fit on fixed targets (see the module docstring). prior_cams: the training cameras the prior
    uses (L_fs/L_n0 geometry renders, L_front, the free grid, the veto); default all. support: S (used by the prior
    only with priors=True; the S xyz step multiplier s_xyz_mult applies either way). lambda_d: L_d weight on targets
    that carry "D_hat" / "D_mask" (/ "U"), ramped in over the first d_ramp_frac of the iterations. diag: optional
    callable g -> {name: float} logged at iteration 1 and every 100 (and kept in stats["trace"]); a diag with a
    true `wants_it` attribute is called as diag(g, iteration) instead (exact labels on a time-limit stop). fs_cams:
    training
    cameras per geometry step (their L_fs + L_n0 + hole terms are averaged; 1 = the old single draw);
    fs_two_sided_tau: L_fs (and the L_fs inside L_far) outside S = relu(|D - D0| / D0 - tau) (S1b fs2 arms).
    Opt-in (vse_s2.py; S1/S1b pass none of them): a target's "weight" multiplies its photometric loss, its "W"
    (H, W) map turns it into weighted_photo_loss; anc_extra names a bool g.extras entry whose rows get
    L_anc = anc.anchor_loss(0, extra_rows=..., extra_weight=anc_extra_weight) every iteration (Q0 geometry in Cg).
    color_lr = (lr0, decay[, rest_mult]): f_dc lr lr0 x decay^frac and f_rest lr0 x rest_mult (default 1/20) x
    decay^frac (default: the lrs of training_setup, ft_dc_lr; Adam moves a colour coefficient by at most ~lr per
    step, so a global recolour of dDC ~ 1-2 needs lr x iterations >= 2; vse_s2.py key fit, rest_mult 0 there: a
    single-view fit would put the recolour into view-dependent SH). prune_until = iteration: no prune after it; at it
    the post-fit prune (grace 0, veto) runs instead of after the fit, so the last iterations repair what the prune
    removed (default: prune to the end, then the post-fit prune); prune_until_time = seconds: the same prune fires
    at the first iteration after that much time when it comes before prune_until (a time-limited fit keeps its
    repair). plateau = (window, rel, min_frac): stop once the mean photometric loss of the last `window` iterations
    improved by less than `rel` (relative) over the window before (plateau_due: after min_frac of the iterations;
    after the final prune only on two post-prune windows); stats["stop"] says why the fit ended; a plateau before
    prune_until moves the final prune to that iteration and stops one window later. stats["final_prune_trigger"]:
    iteration | plateau | time | post_fit.
    groups = {name: share} (vse_s3.py replay): the non-key draws pick a target group first (shares renormalised over
    the groups that have targets; a target's group is t["group"], default "rest"), then the next target of that
    group's own shuffled stack; None = one shuffled stack over all non-key targets (the S1/S2 stream, unchanged).
    budget_rows (vse_s3_seq.py, chained fits): absolute densify row cap instead of budget_frac x the rows at the
    start of this fit (a cap per fit compounds over a chain of fits; the plan's cap is 1.3 x the ORIGINAL rows).
    prune_hook (vse_s3.py free-space guard): object with filter_standard(g, anc, mask) -> mask (rows it removes from
    the standard prune are kept) and extra_veto(g, anc) -> mask or None (pruned after the training-camera veto,
    newborn grace as the veto); see prune_step. None = unchanged behaviour.
    lr_warmup (vse_s3.py diag arm +warm<N>): every optimizer group's lr x min(1, it / lr_warmup) over the first
    lr_warmup iterations (a restarted fit moves every visible row by ~lr per step from step 1: Adam normalises the
    step size); 0 = off.
    final_prune=False (vse_fewview.py): skip the post-fit prune so the row count stays constant
    (stats["final_prune_trigger"] = "skipped"); everything else unchanged.
    FV flags (args; all off by default, then the fit is byte-identical): --trust_xyz_voxels / --trust_scale_ratio /
    --trust_opa_delta / --trust_scale_shrink (trust box, AnchorState.begin_trust + trust_project after each step),
    --fv_anchor_lambda
    (graded decoupled anchor, AnchorState.fv_anchor_step; importance set by the driver via set_fv_importance),
    --fv_gate_tau (hard update gate: gate mask from AnchorState.set_fv_train passed to optimizer_step), and
    fv_sh != "free" (vse_fewview --fv_sh: the f_rest group is dropped from the per-group visibility each step, so
    its values and moments stay untouched).
    Growth arms (args; all off by default, then the fit is exactly the S3 one): --birth_ratio_max (needle cap on
    densify children, AnchorState.densify), --resplit_grace (rows born in this fit younger than this are no densify
    candidates), --lambda_aniso / --aniso_ratio (L_aniso every iteration, AnchorState.aniso_loss, hist "aniso"),
    --aniso_prune (AnchorState.aniso_prune_mask at the regular prunes strictly before the final prune). Their counts
    (birth_clamped, resplit_blocked, aniso_pruned) are in the stats only when the flag is on; densify_clone /
    densify_split (birth log) always.
    Returns stats.
    Random streams are separate, so arms with and without the prior see the same target order: rng_t (target stack,
    p_key), rng_p (prior samples: geometry cameras, probes, L_front views), rng_mv (L_mv neighbours)."""
    a, T, pipe = ctx.args, ctx.teacher, ctx.pipe
    fs_kw = {} if fs_two_sided_tau is None else {"two_sided_tau": fs_two_sided_tau}
    rng_t, rng_p, rng_mv = random.Random(a.seed), random.Random(a.seed + 1), random.Random(a.seed + 2)
    bg = torch.zeros(3, device=DEV)
    p0 = g._xyz.shape[0]
    budget = int(a.budget_frac * p0) if budget_rows is None else int(budget_rows)
    lr_base = xyz_lr_base(ctx, g) * xyz_lr0
    until = int(a.densify_until_frac * n_iters)
    key_t = [t for t in targets if t["kind"] == "key"]
    rest = [t for t in targets if t["kind"] != "key"] or key_t
    if groups and len(key_t) > 1:
        # multi-key fit (vse_s3 G3 k1_fit): only key_t[0] (K1) takes the p_key draw; every later key target (K0,
        # group "replay") rides its group stack instead - without this it would get zero draws for the whole fit.
        # Byte-identical for every single-key caller and whenever groups is None.
        rest = [t for t in targets if t["kind"] != "key"] + key_t[1:]
        key_t = key_t[:1]
    gstacks, gnames, gshares = {}, [], []
    if groups:
        present = {}
        for t in rest:
            present.setdefault(t.get("group", "rest"), []).append(t)
        gnames = [n for n in present if groups.get(n, 0) > 0]
        if not gnames:
            raise ValueError(f"fit groups {groups}: no target belongs to a group with a share > 0 "
                             f"(groups present: {sorted(present)})")
        tot = sum(groups[n] for n in gnames)
        gshares = [groups[n] / tot for n in gnames]
        gstacks = {n: (present[n], []) for n in gnames}
        counts_g = {n: 0 for n in gnames}
    prior_cams = list(ctx.train) if prior_cams is None else list(prior_cams)
    train_names = [c.image_name for c in prior_cams]
    prior_names = set(train_names)
    mirror = T.mirror(train_names, device=DEV) if priors else None
    nb = arc_neighbours(ctx, targets) if a.lambda_mv > 0 else {}
    pm = None
    if nb:
        try:                                     # warp_patch_ncc is a CUDA extension: never let it stop the job
            from regularization.multiview_gggs import PatchMatchFast
            pm = PatchMatchFast(patch_size=3, pixel_noise_th=1.0, kernel_size=0.0, pipe=pipe, debug=False)
        except Exception:
            log(f"{tag} L_mv unavailable, off for this fit:\n{traceback.format_exc()}")
    free_grid = None
    if priors and a.lambda_free > 0 and support is not None:
        lo, hi = support.bounds
        pad = 0.5
        free_grid = vg.free_grid_from_teacher(T, train_names, (lo - pad, hi + pad), support.voxel, device=DEV)
        log(f"{tag} free grid from the teacher: {free_grid.keys.numel()} free voxels of {support.voxel:.3f} "
            f"inside the S box + {pad}")
    hist = {"photo": [], "d": [], "fs": [], "far": [], "front": [], "n0": [], "hole": [], "free": [], "mv": [],
            "dn": [], "anc": [], "aniso": [], "keep": []}
    counts = {"densify_new": 0, "densify_new_in_S": 0, "densify_clone": 0, "densify_split": 0, "pruned": 0,
              "vetoed": 0, "front_viol": 0}
    birth_ratio_max = float(getattr(a, "birth_ratio_max", 0.0) or 0.0)
    resplit_grace = int(getattr(a, "resplit_grace", 0) or 0)
    lambda_aniso = float(getattr(a, "lambda_aniso", 0.0) or 0.0)
    aniso_ratio = float(getattr(a, "aniso_ratio", 5.0))
    aniso_prune = bool(getattr(a, "aniso_prune", 0))
    if (lambda_aniso > 0 or aniso_prune) and not aniso_ratio >= 1:
        raise ValueError(f"--aniso_ratio must be >= 1, got {aniso_ratio}")
    if birth_ratio_max > 0:
        counts["birth_clamped"] = 0
    if resplit_grace > 0:
        counts["resplit_blocked"] = 0
    if aniso_prune:
        counts["aniso_pruned"] = 0
    if lambda_aniso > 0:
        anc.begin_aniso(aniso_ratio)             # r_i of the rows present now: max(ratio, own ratio)
    lambda_keep = float(getattr(a, "lambda_keep", 0.0) or 0.0)
    keep_norm = getattr(a, "keep_norm", "l1")
    vis_gate = float(getattr(a, "vis_gate", 0.0) or 0.0)
    if lambda_keep > 0:
        anc.begin_keep()                         # every row's state now: L_keep pulls back to it
    if vis_gate > 0:
        counts["vis_gate_stepped_share"] = []
    # FV study (docs/vse/fewview_plan.md): trust box, graded anchor, hard gate, SH drop; all off by default
    trust_on = any(float(getattr(a, k, 0.0) or 0.0) > 0 for k in
                   ("trust_xyz_voxels", "trust_scale_ratio", "trust_opa_delta", "trust_scale_shrink"))
    fv_lam = float(getattr(a, "fv_anchor_lambda", 0.0) or 0.0)
    fv_tau = float(getattr(a, "fv_gate_tau", 0.0) or 0.0)
    fv_sh = getattr(a, "fv_sh", "free")
    fv_gate = None
    if fv_tau > 0:
        fv_gate = anc.fv_train
        if fv_gate is None:
            raise ValueError("--fv_gate_tau > 0 needs AnchorState.set_fv_train(mask) before fit()")
        counts["fv_gated_out"] = int((~fv_gate).sum())
    if trust_on:
        anc.begin_trust(a.trust_xyz_voxels * a.s_voxel_cm / 100.0 * a.units_per_m,
                        a.trust_scale_ratio, a.trust_opa_delta,
                        scale_shrink=float(getattr(a, "trust_scale_shrink", 0.0) or 0.0))
        counts["trust_projections"] = 0
    if fv_lam > 0:
        if anc.fv_importance is None:
            raise ValueError("--fv_anchor_lambda > 0 needs AnchorState.set_fv_importance(I) before fit()")
        anc.begin_fv_ref()
    ramp_its = max(1.0, d_ramp_frac * n_iters)
    use_mult = support is not None and s_xyz_mult != 1.0
    stack, trace = [], []
    target_draws = {}        # reply 30 check 2 / reply 33: per-target-name draw counts (record only, never behaviour)
    ledger = None            # reply 34: passive reliability ledger (record only; --ledger 0 = this stays None)
    if int(getattr(a, "ledger", 0) or 0):
        from beags.ledger import Ledger
        ledger = Ledger(g, anc, extent=ctx.extent, tag=tag, out_dir=str(getattr(a, "ledger_out", "") or ""),
                        n_iters=n_iters, log=log)
    base_lrs = {grp["name"]: grp["lr"] for grp in g.optimizer.param_groups}
    sync()
    t_start = time.time()
    done, stop, final_pruned, stop_at, trigger, final_it = 0, "iterations", False, None, "iteration", None
    for it in range(1, n_iters + 1):
        if time_limit is not None and time.time() - t_start > time_limit:
            log(f"{tag} time limit {time_limit:.0f} s reached at iteration {it - 1}/{n_iters}")
            stop = "time_limit"
            break
        if stop_at is not None and it > stop_at:
            stop = "plateau"
            break
        if prune_until_time is not None and not final_pruned and (prune_until is None or it < prune_until) and \
                time.time() - t_start > prune_until_time:
            log(f"{tag} final prune by time ({prune_until_time:.0f} s) at iteration {it}/{n_iters}")
            prune_until, trigger = it, "time"
        if plateau is not None and stop_at is None and plateau_due(it, n_iters, plateau, final_it):
            w = int(plateau[0])
            last, prev = float(np.mean(hist["photo"][-w:])), float(np.mean(hist["photo"][-2 * w:-w]))
            if prev - last < plateau[1] * prev:
                log(f"{tag} plateau at iteration {it - 1}/{n_iters}: photo {prev:.5f} -> {last:.5f} over {w} its")
                if prune_until is not None and not final_pruned and it <= prune_until:
                    # the final prune now (also when it was already due at this iteration, e.g. by time: a break
                    # here would skip it and leave only the unrepaired post-fit prune), then one window of repair
                    if it < prune_until:
                        trigger = "plateau"
                    prune_until, stop_at = it, it + w
                else:
                    stop = "plateau"
                    break
        frac = (it - 1) / max(n_iters - 1, 1)
        for grp in g.optimizer.param_groups:
            if grp["name"] == "xyz":
                grp["lr"] = lr_base * xyz_decay ** frac
            elif color_lr is not None and grp["name"] == "f_dc":
                grp["lr"] = color_lr[0] * color_lr[1] ** frac
            elif color_lr is not None and grp["name"] == "f_rest":
                grp["lr"] = color_lr[0] * (color_lr[2] if len(color_lr) > 2 else 1 / 20.0) * color_lr[1] ** frac
        if lr_warmup and it <= lr_warmup + 1:
            wf = min(1.0, it / float(lr_warmup))
            for grp in g.optimizer.param_groups:
                sched = grp["name"] == "xyz" or (color_lr is not None and grp["name"] in ("f_dc", "f_rest"))
                grp["lr"] = (grp["lr"] if sched else base_lrs.get(grp["name"], grp["lr"])) * wf
        if key_t and rng_t.random() < p_key:
            tgt = key_t[0]
        elif groups:
            r, acc_p, gi = rng_t.random(), 0.0, len(gnames) - 1
            for j, sh in enumerate(gshares):
                acc_p += sh
                if r < acc_p:
                    gi = j
                    break
            pool, gst = gstacks[gnames[gi]]
            if not gst:
                gst.extend(pool)
                rng_t.shuffle(gst)
            tgt = gst.pop()
            counts_g[gnames[gi]] += 1
        else:
            if not stack:
                stack = list(rest)
                rng_t.shuffle(stack)
            tgt = stack.pop()
        target_draws[tgt["name"]] = target_draws.get(tgt["name"], 0) + 1   # reply 30 check 2 (K0 draw counter)
        cam = tgt["cam"]
        # reply 34: the ledger asks for the same render's extra (P, 5) vis buffer (no extra render, no grad)
        want_vis = vis_gate > 0 or (ledger is not None and ledger.wants_vis())
        out = vg.render_geom(cam, g, pipe, bg, **({"vis": True} if want_vis else {}))
        pkg = out["pkg"]
        if ledger is not None:
            ledger.on_draw(tgt, pkg.get("vis"))  # reply 34: channel-4 blend mass into the draw's bucket
        gt = tgt["rgb"].to(DEV).float()
        photo = photo_loss(out["rgb"], gt) if tgt.get("W") is None else \
            weighted_photo_loss(out["rgb"], gt, tgt["W"].to(DEV).float())
        loss = photo if tgt.get("weight") is None else tgt["weight"] * photo
        hist["photo"].append(float(photo))
        if anc_extra is not None and anc_extra in g.extras and bool(g.extras[anc_extra].any()):
            la = anc.anchor_loss(0, extra_rows=g.extras[anc_extra], extra_weight=anc_extra_weight)
            loss = loss + la
            hist["anc"].append(float(la))
        if lambda_d > 0 and tgt.get("D_hat") is not None:
            ld, _ = vg.depth_target_loss(out["D"], tgt["D_hat"].to(DEV), tgt["D_mask"].to(DEV),
                                         None if tgt.get("U") is None else tgt["U"].to(DEV))
            loss = loss + lambda_d * min(1.0, it / ramp_its) * ld
            hist["d"].append(float(ld))
        if a.lambda_dn > 0:
            dn = vg.depth_normal_loss(cam, pkg)
            loss = loss + a.lambda_dn * dn
            hist["dn"].append(float(dn))
        if a.lambda_rest > 0:
            loss = loss + a.lambda_rest * (g._features_rest ** 2).mean()
        exempt = None
        if priors:
            exempt = g.extras["vg_base_front"] | anc.locked_geom
            if support is not None:
                exempt = exempt | support.contains(g._xyz.detach())
            if tgt["kind"] == "train" and cam.image_name in prior_names:
                t = T.get(cam.image_name, DEV)
                fs, _ = vg.fs_loss(out["D"], t["D0"], t["A0"], t["s_mask"], s_enter=t["s_enter"], cap=a.s_cap,
                                   tau_add=a.tau_add, **fs_kw)
                loss = loss + a.lambda_fs * fs
                hist["fs"].append(float(fs))
            if it % a.geom_every == 0:
                use_probe = ctx.probe_used and rng_p.random() < 0.25
                if use_probe:
                    gcam = rng_p.choice(ctx.probe_used)
                    go = vg.render_geom(gcam, g, pipe, bg)
                    t = T.get(gcam.image_name, DEV)
                    far, _ = vg.far_loss(go["D"], go["A"], t["D0"], t["A0"], t["s_mask"],
                                         weight=ctx.probe_weight[gcam.image_name], s_enter=t["s_enter"], cap=a.s_cap,
                                         tau_add=a.tau_add, extent=ctx.extent, **fs_kw)
                    loss = loss + a.lambda_far * far
                    hist["far"].append(float(far))
                else:
                    # one draw keeps the old random stream; more cameras: distinct ones, terms averaged
                    gcams = [rng_p.choice(prior_cams)] if fs_cams <= 1 else \
                        rng_p.sample(prior_cams, min(int(fs_cams), len(prior_cams)))
                    for gcam in gcams:
                        go = vg.render_geom(gcam, g, pipe, bg)
                        t = T.get(gcam.image_name, DEV)
                        fs, _ = vg.fs_loss(go["D"], t["D0"], t["A0"], t["s_mask"], s_enter=t["s_enter"], cap=a.s_cap,
                                           tau_add=a.tau_add, **fs_kw)
                        n0 = vg.normal_teacher_loss(go["N"], t["N0"], t["A0"], t["s_mask"])
                        geo = a.lambda_fs * fs + a.lambda_n0 * n0
                        hist["fs"].append(float(fs))
                        hist["n0"].append(float(n0))
                        if a.lambda_hole > 0:
                            hole = vg.alpha_deficit(go["A"], t["A0"], t["s_mask"])
                            geo = geo + a.lambda_hole * hole
                            hist["hole"].append(float(hole))
                        loss = loss + geo / len(gcams)
            if a.lambda_front > 0 and it % a.front_every == 0:
                views, d0m, a0, _ = mirror
                sel = rng_p.sample(range(len(views)), min(a.front_cams, len(views)))
                fl, nv = vg.front_loss(g.get_xyz, g.get_opacity[:, 0], [views[i] for i in sel], [d0m[i] for i in sel],
                                       [a0[i] for i in sel], exempt=exempt, tau_add=a.tau_add, norm=a.front_norm)
                loss = loss + a.lambda_front * fl
                hist["front"].append(float(fl))
                counts["front_viol"] += nv
        if lambda_keep > 0:
            lk = anc.keep_loss(keep_norm)
            loss = loss + lambda_keep * lk
            hist["keep"].append(float(lk))
        if lambda_aniso > 0:
            ls = anc.aniso_loss(aniso_ratio)
            loss = loss + lambda_aniso * ls
            hist["aniso"].append(float(ls))
        if free_grid is not None and it % a.free_every == 0:
            fr, _ = vg.free_loss(g, free_grid, support, rows=~anc.locked_geom)
            loss = loss + a.lambda_free * fr
            hist["free"].append(float(fr))
        if pm is not None and it % a.mv_every == 0 and nb.get(cam.image_name):
            try:
                ncc, geo = pm(g, pkg, cam, rng_mv.choice(nb[cam.image_name]), iteration=it, rasterizer="ours")
                mv = 0.3 * ncc.mean() + 0.01 * geo.mean()
                loss = loss + a.lambda_mv * mv
                hist["mv"].append(float(mv))
            except Exception:
                log(f"{tag} L_mv failed, disabled for this fit:\n{traceback.format_exc()}")
                pm = None
        loss.backward()

        with torch.no_grad():
            g.add_densification_stats_radegs(pkg["viewspace_points"], pkg["visibility_filter"])
            # per group: rows the photometric render sees + rows with a grad in that group (geometry renders,
            # L_front, L_free reach only some groups; rows they sample without a grad get no stale-momentum step)
            x_before = g._xyz.detach().clone() if use_mult else None
            gv = group_visibility(g, pkg["radii"] > 0)
            if fv_sh != "free":                  # FV1: f_rest never stepped (values and moments untouched)
                gv.pop("f_rest", None)
            if vis_gate > 0:                     # VisibleAdam: only rows light still reaches in this view
                from beags.visibility import phi_t
                gate = (pkg["radii"] > 0) & (phi_t(pkg["vis"]) >= vis_gate)
                gv = {k: m & gate for k, m in gv.items()}
                if it % 100 == 0:
                    counts["vis_gate_stepped_share"].append(float(gate.sum()) / max(int((pkg["radii"] > 0).sum()), 1))
            ldg_pre = ledger.pre_step() if ledger is not None else None   # reply 34: update window opens
            fv_pre = anc.fv_step_pre()           # FV7: None unless set_fv_step_scale was called
            anc.optimizer_step(gv, gate=fv_gate)
            anc.fv_step_scale_apply(fv_pre)
            if use_mult:                         # per-row xyz step x s_xyz_mult inside S (pre-step centres)
                apply_s_xyz_mult(g._xyz.data, x_before, support.contains(x_before), s_xyz_mult)
            g.optimizer.zero_grad(set_to_none=True)
            if fv_lam > 0:
                anc.fv_anchor_step(fv_lam)
            if trust_on:
                anc.trust_project()
                counts["trust_projections"] += 1
            if (fv_lam > 0 or trust_on) and bool(anc.locked_any.any()):
                anc.restore_locked()             # belt and braces; refs == lock values, so this is a no-op copy
            if ledger is not None:               # reply 34: window closes after projection + restore_locked
                ledger.post_step(ldg_pre)
            if it % a.densify_every == 0:
                if a.densify_from <= it <= until:
                    cand = (g.denom[:, 0] > 0) & ~anc.locked_any
                    if resplit_grace > 0:            # young rows born in this fit: no re-split / re-clone yet
                        young = (anc.born_it >= 0) & (it - anc.born_it < resplit_grace)
                        counts["resplit_blocked"] += int((cand & young).sum())
                        cand = cand & ~young
                    if ledger is not None:       # reply 34: low-mem flush before split deletes its parent rows
                        ledger.pre_densify()
                    res = anc.densify(None, ctx.extent, it, candidates=cand, abs_top_frac=a.densify_top,
                                      budget=budget, clone_opacity=a.clone_opacity, birth_ratio_max=birth_ratio_max)
                    counts["densify_new"] += res["new"]
                    counts["densify_clone"] += res["clone"]
                    counts["densify_split"] += res["new"] - res["clone"]
                    if birth_ratio_max > 0:
                        counts["birth_clamped"] += res["clamped"]
                    if support is not None and res["new"]:
                        born = anc.born_it == it
                        counts["densify_new_in_S"] += int(support.contains(g._xyz.detach()[born]).sum())
                    anc.compute_3D_filter(ctx.filter_cams, rows=anc.born_it >= 0)   # children only
                    if ledger is not None:       # reply 34: fresh uids for the children + parent->child map
                        ledger.post_densify(it)
                if prune_until is None or it < prune_until:
                    pr, vt = prune_step(ctx, g, anc, priors, support, it, a.newborn_grace, train_names, prune_hook)
                    counts["pruned"] += pr
                    counts["vetoed"] += vt
                    # needle prune of born rows, only while repair iterations follow (never at / after the final
                    # prune: with prune_until None that is the post-fit prune after iteration n_iters)
                    if aniso_prune and it < (n_iters if prune_until is None else prune_until):
                        mask = anc.aniso_prune_mask(it, 2.0 * aniso_ratio, a.newborn_grace)
                        counts["aniso_pruned"] += anc.prune(mask, it, newborn_grace=a.newborn_grace,
                                                            reason="aniso")   # reply 34: ledger label only
            if prune_until is not None and it == prune_until:       # the post-fit prune, early (see docstring)
                pr, vt = prune_step(ctx, g, anc, priors, support, it, 0, train_names, prune_hook)
                counts["pruned"] += pr
                counts["vetoed"] += vt
                final_pruned, final_it = True, it
            if fv_tau > 0:                       # densify/prune rebuild the extras: re-read the live gate view
                fv_gate = anc.fv_train
            if it % TRACE_EVERY == 0 or it == 1:
                last = {k: f"{np.mean(v[-50:]):.4f}" for k, v in hist.items() if v}
                dg = ""
                if diag is not None:
                    dv = diag(g, it) if getattr(diag, "wants_it", False) else diag(g)
                    trace.append({"it": it, **dv})
                    dg = " " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in dv.items()})
                log(f"{tag} it {it}/{n_iters} rows {g._xyz.shape[0]} xyz lr {lr_base * xyz_decay ** frac:.2e} "
                    f"{last}{dg} {time.time() - t_start:.0f} s")
        if ledger is not None:
            ledger.maybe_tripwire(it, t_start)   # reply 34: overhead check at iteration 200, one sync
        done = it
    if not final_pruned and final_prune:
        trigger = "post_fit"
        with torch.no_grad():
            pr, vt = prune_step(ctx, g, anc, priors, support, done, 0, train_names, prune_hook)   # no grace
            counts["pruned"] += pr
            counts["vetoed"] += vt
    elif not final_pruned:
        trigger = "skipped"
    if lambda_aniso > 0:
        anc.end_aniso()
    if lambda_keep > 0:
        anc.end_keep()
    if trust_on:
        anc.end_trust()
    if trust_on or fv_lam > 0:
        anc.end_fv_ref()
    if vis_gate > 0 and counts["vis_gate_stepped_share"]:
        counts["vis_gate_stepped_share"] = float(np.mean(counts["vis_gate_stepped_share"]))
    sync()
    sec = time.time() - t_start
    anc.assert_locked_intact()
    stats = {"iterations": done, "planned": n_iters, "stop": stop, "seconds": sec, "it_per_s": done / max(sec, 1e-6),
             "final_prune_at": prune_until if final_pruned else done, "final_prune_trigger": trigger,
             "repair_iterations": done - (prune_until if final_pruned else done),
             "rows_start": p0, "rows_end": int(g._xyz.shape[0]), "row_budget": budget, **counts,
             "target_draws": target_draws,       # reply 30 check 2: per-target names (within the group_draws groups)
             **({"group_draws": counts_g, "group_shares": dict(zip(gnames, gshares))} if groups else {}),
             "final_losses": {k: float(np.mean(v[-100:])) for k, v in hist.items() if v}}
    if ledger is not None:                       # reply 34: write the ledger; pop its extras either way (record
        try:                                     # only - a ledger failure never fails the fit)
            stats["ledger"] = ledger.finalize(g, anc, ctx, targets, pipe, stats)
        except Exception:
            log(f"{tag} LEDGER FINALIZE FAILED (record only; the fit itself is unaffected):\n"
                f"{traceback.format_exc()}")
            ledger.drop_extras()
            stats["ledger"] = {"error": traceback.format_exc(limit=1).strip().splitlines()[-1]}
    if diag is not None:
        dv = diag(g, done) if getattr(diag, "wants_it", False) else diag(g)
        trace.append({"it": done, "final": True, **dv})
        stats["trace"] = trace
    log(f"{tag} fit done: {json.dumps(stats)}")
    return stats


@torch.no_grad()
def lockout_rows(g, support, dilate):
    """S1b *_lockout arms: ORIGINAL rows (vg_orig_id > 0; not depth seeds) whose centre lies outside S grown by
    `dilate` voxels (SupportGrid.grown: the box grows too)."""
    return (g.extras["vg_orig_id"] > 0) & ~support.grown(dilate).contains(g._xyz.detach())


@torch.no_grad()
def prune_step(ctx, g, anc, priors, support, it, grace, prior_names=None, hook=None):
    """Standard prune (minus teacher-accepted rows), then the veto with priors on over the prior's training cameras
    (prior_names, default all; anc.prune spares locked rows and newborns younger than `grace`). hook (fit's
    prune_hook): hook.filter_standard trims the standard-prune mask (rows it protects stay), hook.extra_veto(g, anc)
    adds a veto pruned after the training-camera one (counted with it; hook.note_veto_pruned(n), when present, gets
    the rows it removed).
    Returns (rows pruned by the standard rule, rows pruned by the veto)."""
    std = anc.standard_prune_mask(0.05, ctx.extent) & ~g.extras["vg_base_prune"]
    if hook is not None:
        std = hook.filter_standard(g, anc, std)
    pruned = anc.prune(std, it, newborn_grace=grace, reason="std")   # reply 34: ledger label only
    vetoed = 0
    if priors:
        names = [c.image_name for c in ctx.train] if prior_names is None else list(prior_names)
        views, d0m, a0, _ = ctx.teacher.mirror(names, device=DEV)
        exempt = g.extras["vg_base_front"] | anc.locked_geom
        if support is not None:
            exempt |= support.contains(g._xyz)
        veto = vg.veto_mask(g._xyz, views, d0m, a0, exempt=exempt, tau_add=ctx.args.tau_add)
        vetoed = anc.prune(veto, it, newborn_grace=grace, reason="veto")   # reply 34: ledger label only
    if hook is not None:
        extra = hook.extra_veto(g, anc)
        if extra is not None:
            n = anc.prune(extra, it, newborn_grace=grace, reason="guard")   # reply 34: ledger label only
            vetoed += n
            note = getattr(hook, "note_veto_pruned", None)
            if note is not None:                    # rows the hook's veto actually removed (after the grace)
                note(n)
    return pruned, vetoed


def depth_only_check(ctx, iters=30):
    """xyz must move under a pure depth loss (load_ply leaves spatial_lr_scale = 0; vse_anchor.fix_position_lr).
    The xyz lr is the one training_setup built from spatial_lr_scale (not overridden), so the check fails when the
    fix is missing; every other group gets lr 0. Pass: that lr equals position_lr_init x extent, and the median D/D0
    closes >= 10% of its gap to the 1.02 target."""
    g, anc = fresh_model(ctx, extras=False)
    lr = [grp["lr"] for grp in g.optimizer.param_groups if grp["name"] == "xyz"][0]
    expect = ctx.opt_ft.position_lr_init * ctx.extent
    lr_ok = g.spatial_lr_scale == ctx.extent and lr > 0 and abs(lr - expect) <= 1e-9 + 1e-6 * expect
    for grp in g.optimizer.param_groups:
        if grp["name"] != "xyz":
            grp["lr"] = 0.0
    cam = ctx.train[0]
    t = ctx.teacher.get(cam.image_name, DEV)
    xyz0 = g._xyz.detach().clone()
    ratio = []
    for i in range(iters):
        out = vg.render_geom(cam, g, ctx.pipe)
        valid = (t["A0"] > 0.5) & (t["D0"] > 0) & (out["D"] > 0)
        r = out["D"][valid] / t["D0"][valid]
        ratio.append(float(r.median()))
        loss = ((out["D"] - 1.02 * t["D0"]).abs() / t["D0"].clamp_min(1e-6))[valid].mean()
        loss.backward()
        with torch.no_grad():
            anc.optimizer_step(group_visibility(g, out["pkg"]["radii"] > 0))
            g.optimizer.zero_grad(set_to_none=True)
    shift = (g._xyz.detach() - xyz0).norm(dim=1)
    moved = shift > 0
    # real progress, not "any row moved": the median D/D0 must close >= 10% of its gap to 1.02, in the right direction
    gap0, gap1 = abs(1.02 - ratio[0]), abs(1.02 - ratio[-1])
    progress = (gap0 - gap1) / max(gap0, 1e-9)
    res = {"xyz_lr": lr, "xyz_lr_expected": expect, "spatial_lr_scale": g.spatial_lr_scale, "extent": ctx.extent,
           "lr_from_spatial_scale_ok": bool(lr_ok), "iters": iters, "rows_moved": int(moved.sum()),
           "mean_shift_moved": float(shift[moved].mean()) if moved.any() else 0.0, "max_shift": float(shift.max()),
           "median_D_over_D0_first": ratio[0], "median_D_over_D0_last": ratio[-1], "target_ratio": 1.02,
           "gap_closed": progress, "pass": bool(moved.any()) and bool(lr_ok) and progress >= 0.1}
    log(f"depth-only check: {json.dumps(res)}")
    del g, anc
    torch.cuda.empty_cache()
    return res


# ====================================================================== evaluation and figures
@torch.no_grad()
def front_alpha(ctx, g, cam, exempt):
    """Alpha of the rows whose centre lies in front of D0min - tau_add in this view (not exempt), and that mask."""
    views, d0m, a0, _ = ctx.teacher.mirror([cam.image_name], device=DEV)
    viol, _ = vg.front_terms(g.get_xyz, views[0], d0m[0], a0[0], tau_add=ctx.args.tau_add)
    rows = (viol > 0) & ~exempt
    if not rows.any():
        return torch.zeros(cam.image_height, cam.image_width, device=DEV), rows
    return vg.render_geom(cam, g, ctx.pipe, mask=rows)["A"], rows


@torch.no_grad()
def teacher_labels(ctx, cam):
    """(H, W) int8 object label of the ORIGINAL model per pixel (cached per camera): the label 0 / 1 whose Gaussians
    give > 50% of the rendered alpha, 2 = mixed or another label, -1 = no teacher surface (A <= 0.5). None when the
    model has no labels (labels.pt next to the PLY; kitchen: 1 = the bulldozer, 0 = the rest)."""
    labels = getattr(ctx.g0, "labels", None)
    if labels is None:
        return None
    cache = getattr(ctx, "label_cache", None)
    if cache is None:
        cache = ctx.label_cache = {}
    if cam.image_name not in cache:
        lab = labels.to(DEV).long()
        cols = torch.stack([(lab == 0).float(), (lab == 1).float(), ((lab != 0) & (lab != 1)).float()], 1)
        o = vg.render_geom(cam, ctx.g0, ctx.pipe, colors=cols)
        share = o["rgb"] / o["A"].clamp_min(1e-6)
        best = share.max(0)
        out = torch.where(best.values > 0.5, best.indices, torch.full_like(best.indices, 2))
        cache[cam.image_name] = torch.where(o["A"] > 0.5, out, torch.full_like(out, -1)).to(torch.int8).cpu()
    return cache[cam.image_name]


# outlier map codes (maps["outl"]) -> grid colours
OUTL_NONE, OUTL_UNCH, OUTL_FRONT, OUTL_BEHIND, OUTL_FRONT_OLD, OUTL_BEHIND_OLD, OUTL_HOLE, OUTL_GTCH, \
    OUTL_GTCH_OUT = range(9)
OUTL_PALETTE = np.array([[0, 0, 0], [70, 70, 70], [255, 40, 40], [40, 120, 255], [120, 30, 30], [30, 55, 125],
                         [255, 220, 0], [110, 40, 150], [255, 70, 255]], dtype=np.uint8)


@torch.no_grad()
def evaluate(ctx, g, cams, refs, support=None, keep_maps=()):
    """Per view and pooled metrics of g. refs[name] = {"rgb": target or None, "D": reference depth (None = D0),
    "edit": edited-region mask or None, "cube": cube-region mask or None, "covered": edit pixels a target frame saw
    or None}. Maps of names in keep_maps are returned.
    Unchanged-region outliers, two definitions (S1b metric audit, job 65311289):
      old    unchanged = A0 > 0.5, D0 > 0, not edited (GT), ray misses S; outlier = |D - D0| / D0 > 5% (D = 0 counts)
             (outlier_share_5pct_unchanged / outlier_share_5pct_in_S_unedited, kept for comparability)
      fixed  unchanged additionally needs |D_gt - D0| <= --gt_same_rel D0 (the edited GT kept the original depth);
             outlier = vg.tolerant_rel_err(D, D0, --tol_px) > 5%: D matches D0 nowhere within tol_px pixels (a
             silhouette shifted by one pixel flips the median depth by the full fore/background gap; D = 0 counts)
             (outlier_share_5pct_unchanged_tol / outlier_share_5pct_in_S_unedited_tol; the S1b pass uses these)
    GT changed, not edited: A0 > 0.5, D0 > 0, not edited, |D_gt - D0| > --gt_same_rel D0 (inside or outside S: the gap
      under a moved rim, partly covered edit-boundary pixels, table Gaussians reaching past S). Both metrics above
      leave these out, so they are scored here against D_gt instead: outlier = tolerant_rel_err(D, D_gt) > 5% on
      pixels where the GT has a surface (outlier_share_5pct_gt_changed_unedited, + _in_S / _out_S;
      gt_changed_unedited_no_gt_surface_px: GT has none, not scored). Reported, not in the pass (S1b review).
      unchanged_gt_differs_share / in_S_gt_differs_share: share of the old unchanged / in-S pixels moved here.
    outlier_diag: breakdown of both outlier sets (vg.outlier_breakdown: sign, distance to the edit region = edited
    pixels or S projection, D0 discontinuity, teacher label, A0 < --diag_a0), counts and shares."""
    a, T = ctx.args, ctx.teacher
    if "vg_base_front" in g.extras:
        exempt = g.extras["vg_base_front"].clone()
    elif g is ctx.g0:
        exempt = ctx.base_front.clone()           # the original model: its teacher-accepted rows
    else:
        exempt = torch.zeros(g._xyz.shape[0], dtype=torch.bool, device=DEV)
    if support is not None:
        exempt |= support.contains(g.get_xyz)
    per, maps = {}, {}
    pool = {"rel_unch": [], "rel_in_s": [], "edit_err": [], "cube_err": [], "table_err": [], "front": [], "psnr": [],
            "edit_cov_err": [], "cube_cov_err": [], "table_cov_err": [], "edit_px": 0, "edit_cov_px": 0,
            "rel_unch_tol": [], "rel_in_s_tol": [], "unch_px": 0, "gt_differs_px": 0, "in_s_px": 0,
            "in_s_gt_differs_px": 0, "rel_gtch_in_s": [], "rel_gtch_out_s": [], "gtch_nosurf_px": 0}
    bd_old, bd_tol = {}, {}
    for cam in cams:
        name = cam.image_name
        ref = refs.get(name, {})
        t = T.get(name, DEV)
        o = vg.render_geom(cam, g, ctx.pipe)
        D, D0, A0 = o["D"], t["D0"], t["A0"]
        valid0 = (A0 > 0.5) & (D0 > 0)
        rel = torch.where(D > 0, (D - D0).abs() / D0.clamp_min(1e-6), torch.ones_like(D))
        rel_t = vg.tolerant_rel_err(D, D0, a.tol_px)
        edit = ref.get("edit")
        edit = None if edit is None else edit.to(DEV)
        smask = None if t["s_mask"] is None else t["s_mask"].to(DEV)
        Dref = ref.get("D")
        Dref = None if Dref is None else Dref.to(DEV)
        # fixed metric: the edited GT kept the original depth here (no reference depth: D0 is the reference)
        same = torch.ones_like(valid0) if Dref is None else (Dref > 0) & ((Dref - D0).abs() <= a.gt_same_rel * D0)
        unch = valid0.clone()
        if edit is not None:
            unch &= ~edit
        ins = None
        if smask is not None:
            unch &= ~smask
            # inside the S projection but not edited (object bases near the table, table edges): the unchanged
            # metric above leaves these out, and the S xyz multiplier acts there (S1b review)
            ins = valid0 & smask & (~edit if edit is not None else torch.ones_like(valid0))
            pool["rel_in_s"].append(rel[ins].cpu())
            pool["rel_in_s_tol"].append(rel_t[ins & same].cpu())
            pool["in_s_px"] += int(ins.sum())
            pool["in_s_gt_differs_px"] += int((ins & ~same).sum())
        unch2 = unch & same
        out_old, out_tol = unch & (rel > 0.05), unch2 & (rel_t > 0.05)
        pool["unch_px"] += int(unch.sum())
        pool["gt_differs_px"] += int((unch & ~same).sum())
        # GT changed outside the edit mask: scored against D_gt (where the GT has a surface), split by S
        gtch = valid0 & ~same & (~edit if edit is not None else torch.ones_like(valid0))
        out_g = torch.zeros_like(gtch)
        if Dref is not None and gtch.any():
            pool["gtch_nosurf_px"] += int((gtch & (Dref <= 0)).sum())
            gtch &= Dref > 0
            rel_g = vg.tolerant_rel_err(D, Dref, a.tol_px)
            out_g = gtch & (rel_g > 0.05)
            g_in = gtch & smask if smask is not None else torch.zeros_like(gtch)
            pool["rel_gtch_in_s"].append(rel_g[g_in].cpu())
            pool["rel_gtch_out_s"].append(rel_g[gtch & ~g_in].cpu())
        fa, _ = front_alpha(ctx, g, cam, exempt)
        m = {"median_rel_depth": float(rel[unch].median()) if unch.any() else None,
             "outlier_share_5pct": float(out_old.sum() / unch.sum()) if unch.any() else None,
             "outlier_share_5pct_tol": float(out_tol.sum() / unch2.sum()) if unch2.any() else None,
             "floater_mass": float(fa[unch].mean()) if unch.any() else None}
        pool["rel_unch"].append(rel[unch].cpu())
        pool["rel_unch_tol"].append(rel_t[unch2].cpu())
        pool["front"].append(fa[unch].cpu())
        # outlier diagnostic
        ereg = edit if smask is None else (smask if edit is None else edit | smask)
        lab = teacher_labels(ctx, cam)
        lab = None if lab is None else lab.to(DEV)
        disc = vg.depth_discontinuity(D0, a.disc_rel, max(3, 2 * a.tol_px + 1))     # the tolerance window
        vg.add_breakdown(bd_old, vg.outlier_breakdown(D, D0, A0, unch, out_old, ereg, lab, disc, a.diag_a0))
        vg.add_breakdown(bd_tol, vg.outlier_breakdown(D, D0, A0, unch2, out_tol, ereg, lab, disc, a.diag_a0))
        if ref.get("rgb") is not None:
            mse = ((o["rgb"].clamp(0, 1) - ref["rgb"].to(DEV).float()) ** 2).mean()
            m["psnr"] = float(-10 * torch.log10(mse.clamp_min(1e-12)))
            pool["psnr"].append(m["psnr"])
        Dref = ref.get("D")
        if Dref is not None and edit is not None and edit.any():
            Dref = Dref.to(DEV)
            err = torch.where(D > 0, (D - Dref).abs(), Dref)
            m["edit_px"] = int(edit.sum())
            m["edit_median_err_cm"] = float(err[edit].median()) / a.units_per_m * 100
            pool["edit_err"].append(err[edit].cpu())
            cube = ref.get("cube")
            cube = torch.zeros_like(edit) if cube is None else cube.to(DEV)
            tab = edit & ~cube
            if ref.get("cube") is not None:
                if cube.any():
                    pool["cube_err"].append(err[cube].cpu())
                if tab.any():
                    pool["table_err"].append(err[tab].cpu())
            pool["edit_px"] += int(edit.sum())
            cov = ref.get("covered")
            if cov is not None:
                cov = cov.to(DEV) & edit
                pool["edit_cov_px"] += int(cov.sum())
                m["edit_cov_px"] = int(cov.sum())
                if cov.any():
                    m["edit_cov_median_err_cm"] = float(err[cov].median()) / a.units_per_m * 100
                    pool["edit_cov_err"].append(err[cov].cpu())
                for key, reg in (("cube_cov_err", cube & cov), ("table_cov_err", tab & cov)):
                    if reg.any():
                        pool[key].append(err[reg].cpu())
        per[name] = m
        if name in keep_maps:
            code = torch.full(D.shape, OUTL_NONE, dtype=torch.int8, device=D.device)
            code[unch2] = OUTL_UNCH
            front, behind = (D > 0) & (D < D0), (D > 0) & (D >= D0)
            old_only = out_old & unch2 & ~out_tol        # old outliers on GT-changed pixels: purple below instead
            code[old_only & front] = OUTL_FRONT_OLD
            code[old_only & behind] = OUTL_BEHIND_OLD
            code[out_tol & front] = OUTL_FRONT
            code[out_tol & behind] = OUTL_BEHIND
            code[((out_old & unch2) | out_tol) & (D <= 0)] = OUTL_HOLE
            code[valid0 & ~same & (~edit if edit is not None else torch.ones_like(valid0))] = OUTL_GTCH
            code[out_g] = OUTL_GTCH_OUT
            maps[name] = {"rgb": o["rgb"].clamp(0, 1).cpu(), "D": D.cpu(), "A_front": fa.cpu(), "rel": rel.cpu(),
                          "outl": code.cpu()}
    cm = 100.0 / a.units_per_m

    def med(xs, scale=1.0):
        xs = [x for x in xs if x.numel()]
        return float(torch.cat(xs).median()) * scale if xs else None

    def cat(xs):
        xs = [x for x in xs if x.numel()]
        return torch.cat(xs) if xs else torch.zeros(0)

    def share5(x):
        return float((x > 0.05).float().mean()) if x.numel() else None

    rel_cat = cat(pool["rel_unch"])
    fr = [x for x in pool["front"] if x.numel()]
    res = {"views": len(cams),
           "median_rel_depth_unchanged": float(rel_cat.median()) if rel_cat.numel() else None,
           "outlier_share_5pct_unchanged": share5(rel_cat),
           "outlier_share_5pct_in_S_unedited": share5(cat(pool["rel_in_s"])),
           "outlier_share_5pct_unchanged_tol": share5(cat(pool["rel_unch_tol"])),
           "outlier_share_5pct_in_S_unedited_tol": share5(cat(pool["rel_in_s_tol"])),
           "unchanged_gt_differs_share": pool["gt_differs_px"] / pool["unch_px"] if pool["unch_px"] else None,
           "in_S_gt_differs_share": pool["in_s_gt_differs_px"] / pool["in_s_px"] if pool["in_s_px"] else None,
           "outlier_share_5pct_gt_changed_unedited": share5(cat(pool["rel_gtch_in_s"] + pool["rel_gtch_out_s"])),
           "outlier_share_5pct_gt_changed_unedited_in_S": share5(cat(pool["rel_gtch_in_s"])),
           "outlier_share_5pct_gt_changed_unedited_out_S": share5(cat(pool["rel_gtch_out_s"])),
           "gt_changed_unedited_px": int(sum(x.numel() for x in pool["rel_gtch_in_s"] + pool["rel_gtch_out_s"])),
           "gt_changed_unedited_no_gt_surface_px": pool["gtch_nosurf_px"],
           "outlier_diag": {"old": vg.breakdown_shares(bd_old), "tol": vg.breakdown_shares(bd_tol),
                            "counts_old": bd_old, "counts_tol": bd_tol},
           "floater_mass": float(torch.cat(fr).mean()) if fr else None,
           "psnr_mean": float(np.mean(pool["psnr"])) if pool["psnr"] else None,
           "edit_median_err_cm": med(pool["edit_err"], cm), "cube_median_err_cm": med(pool["cube_err"], cm),
           "table_median_err_cm": med(pool["table_err"], cm),
           "edit_cov_median_err_cm": med(pool["edit_cov_err"], cm), "cube_cov_median_err_cm": med(pool["cube_cov_err"], cm),
           "table_cov_median_err_cm": med(pool["table_cov_err"], cm),
           "edit_cov_share": pool["edit_cov_px"] / pool["edit_px"] if pool["edit_px"] else None, "per_view": per}
    return res, maps


def _font(size):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _pil_rgb(x):
    from PIL import Image
    return Image.fromarray((x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8))


def _pil_cmap(x, lo, hi, valid=None, cmap="turbo", invert=True):
    from PIL import Image
    import matplotlib
    t = ((x - lo) / max(hi - lo, 1e-9)).clamp(0, 1).numpy()
    rgb = matplotlib.colormaps[cmap](1 - t if invert else t)[..., :3].copy()
    if valid is not None:
        rgb[~valid.numpy()] = (1.0, 0.0, 1.0)            # magenta: no depth
    return Image.fromarray((rgb * 255).astype(np.uint8))


def save_grid(path, rows, titles, tile_w, header=""):
    """rows: list of (label, [PIL tiles]); one title per column, the row label inside its first tile."""
    from PIL import Image, ImageDraw
    w0, h0 = rows[0][1][0].size
    tw, th = tile_w, int(round(tile_w * h0 / w0))
    f, fs, fh = _font(15), _font(13), _font(16)

    def wrap(text, font, width):
        lines, cur = [], ""
        for word in text.split(" "):
            trial = (cur + " " + word).strip()
            if cur and font.getlength(trial) > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        return lines + [cur]

    tlines = [wrap(t, f, tw - 8) for t in titles]
    hlines = wrap(header, fh, tw * len(titles) - 12) if header else []
    bar, top = 10 + 18 * max(len(x) for x in tlines), 8 + 20 * len(hlines) if hlines else 0
    canvas = Image.new("RGB", (tw * len(titles), top + bar + th * len(rows)), "white")
    d = ImageDraw.Draw(canvas)
    for i, line in enumerate(hlines):
        d.text((6, 4 + 20 * i), line, fill="black", font=fh)
    for c, lines in enumerate(tlines):
        for i, line in enumerate(lines):
            d.text((c * tw + 5, top + 5 + 18 * i), line, fill="black", font=f)
    for r, (label, tiles) in enumerate(rows):
        for c, im in enumerate(tiles):
            canvas.paste(im.resize((tw, th)), (c * tw, top + bar + r * th))
        d.text((5, top + bar + r * th + 4), label, fill="white", font=fs, stroke_width=2, stroke_fill="black")
    canvas.save(path, quality=92)
    log(f"grid -> {path}")


def region_tile(edit, cube, covered, shape):
    """Edit region map: red = cube, green = table seen by a target frame, blue = table no target saw, black = rest."""
    from PIL import Image
    H, W = shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    if edit is not None:
        e = edit.cpu().numpy()
        c = np.zeros_like(e) if cube is None else cube.cpu().numpy()
        v = np.ones_like(e) if covered is None else covered.cpu().numpy()
        rgb[e & ~c & v] = (40, 200, 60)
        rgb[e & ~c & ~v] = (40, 90, 230)
        rgb[e & c] = (230, 40, 40)
    return Image.fromarray(rgb)


def outlier_tile(code):
    """Unchanged-outlier map (evaluate's maps["outl"]) -> PIL image (OUTL_PALETTE)."""
    from PIL import Image
    return Image.fromarray(OUTL_PALETTE[code.long().clamp(0, len(OUTL_PALETTE) - 1).numpy()])


def grid_rows(ctx, cams, orig_maps, fit_maps, targets, ref_depth=None, units_per_m=4.03, regions=None, outliers=False):
    """One grid row per camera: Original GW | Target | VSE render | D0 | D | |D-D0|/D0 | alpha in front of D0
    (+ |D-D_gt| when ref_depth is given, + the edit region map when regions {name: (edit, cube, covered)} is given,
    + the unchanged-outlier map with outliers=True)."""
    rows = []
    for cam in cams:
        n = cam.image_name
        t = ctx.teacher.get(n, "cpu")
        D0 = t["D0"]
        fm = fit_maps[n]
        v = D0 > 0
        lo, hi = (float(torch.quantile(D0[v], 0.02)), float(torch.quantile(D0[v], 0.98))) if v.any() else (0, 1)
        tiles = [_pil_rgb(orig_maps[n]["rgb"]),
                 _pil_rgb(targets[n].float()) if targets.get(n) is not None else _pil_rgb(torch.zeros_like(fm["rgb"])),
                 _pil_rgb(fm["rgb"]), _pil_cmap(D0, lo, hi, v), _pil_cmap(fm["D"], lo, hi, fm["D"] > 0),
                 _pil_cmap(fm["rel"].clamp(max=0.05), 0, 0.05, v, "magma", False),
                 _pil_cmap(fm["A_front"], 0, 1, None, "gray", False)]
        if ref_depth is not None:
            Dg = ref_depth[n]
            err = torch.where(fm["D"] > 0, (fm["D"] - Dg).abs(), Dg) / units_per_m * 100
            tiles.append(_pil_cmap(err.clamp(max=2.0), 0, 2.0, Dg > 0, "magma", False))
        if regions is not None:
            tiles.append(region_tile(*regions.get(n, (None, None, None)), D0.shape))
        if outliers:
            tiles.append(outlier_tile(fm["outl"]) if "outl" in fm else _pil_rgb(torch.zeros(3, *D0.shape)))
        rows.append((n, tiles))
    return rows


GRID_TITLES = ["Original GW", "Target", "VSE render", "D0 (teacher)", "D (VSE)", "|D-D0|/D0 (0-5%)",
               "alpha in front of D0"]
S1B_EXTRA_TITLES = ["|D-D_gt| (0-2 cm)", "Edit region: red cube, green table a target saw, blue table unseen"]
OUTLIER_TITLE = ("unchanged outliers (red=in front, blue=behind; bright: fixed metric, dark: old metric only; "
                 "yellow: no depth; gray: unchanged; purple: GT depth changed outside the edit mask, scored vs D_gt, "
                 "magenta: > 5% off D_gt)")
DEPTH_TITLES = ["Target RGB (edited GT)", "D0 (teacher)", "D_gt (edited GT)", "D_hat (simulated mono depth)",
                "|D_hat-D_gt| (0-2 cm)", "L_d pixels (white)", "U weight (black 0 - white 1; black also = no L_d)"]


def spread_pick(cams, k, score=None):
    """k cameras: the best by score first, then farthest-point by camera centre."""
    if not cams:
        return []
    cen = torch.stack([vg.View.from_camera(c).centre for c in cams])
    first = int(np.argmax(score)) if score is not None else 0
    pick = [first]
    while len(pick) < min(k, len(cams)):
        d = torch.cdist(cen, cen[pick]).min(1).values
        d[pick] = -1
        pick.append(int(d.argmax()))
    return [cams[i] for i in pick]


GRID_MIN_VIEWS = 5     # project rule: >= 5 views per grid (the arc frame comes on top)


def warn_few_probes(ctx, where):
    if len(ctx.probe_held) < 2:
        log(f"WARNING {where}: only {len(ctx.probe_held)} held-out probes passed the gate; the grid is filled with "
            f"more training cameras / arc frames and the held-out-probe metrics are thin or empty")


def fmt(x, nd=2, pct=False):
    """Number for a grid header (None -> n/a)."""
    if x is None:
        return "n/a"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    log(f"metrics -> {path}")


def breakdown_lines(old, tol):
    """Compact outlier breakdown table (evaluate's outlier_diag "old" / "tol" shares): per bin the share of the
    outliers in it and the outlier rate of its pixels, for both definitions, and the bin's share of the pixels."""
    lines = [f"{'bin':<18}{'old share':>10}{'old rate':>10}{'fix share':>10}{'fix rate':>10}{'px share':>10}",
             f"{'all (n, rate)':<18}{old.get('n_outlier', 0):>10}{fmt(old['n_outlier'] / old['n_region'] if old.get('n_region') else None, 2, True):>10}"
             f"{tol.get('n_outlier', 0):>10}{fmt(tol['n_outlier'] / tol['n_region'] if tol.get('n_region') else None, 2, True):>10}"
             f"{old.get('n_region', 0):>10}"]
    for c, bins in vg.OUTLIER_BINS.items():
        if c not in old:
            continue
        for b in bins:
            o, t = old[c][b], tol.get(c, {}).get(b, {})
            lines.append(f"{c + ' ' + b:<18}" + "".join(f"{fmt(x, 1, True):>10}" for x in (
                o["share"], o["rate"], t.get("share"), t.get("rate"), o["base"])))
    return lines


def fit_budget(ctx, fits_left):
    """Seconds for the next fit so that the remaining fits and their evaluations fit before the deadline."""
    fits_left = max(int(fits_left), 1)
    return max(30.0, (ctx.remaining() - fits_left * ctx.args.eval_reserve_s) / fits_left)


# ====================================================================== S1
def run_s1(ctx, fits_left):
    a = ctx.args
    out = os.path.join(a.out, "s1")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    check = depth_only_check(ctx)
    targets = make_targets(ctx, ctx.g0, ctx.train, "train") + make_targets(ctx, ctx.g0, ctx.arcs["H+"][1:], "arc")
    log(f"S1 targets: {len(targets)} original renders ({time.time() - t0:.1f} s)")
    g, anc = fresh_model(ctx)
    stats = fit(ctx, g, anc, targets, a.s1_iters, priors=True, xyz_lr0=a.xyz_lr0, xyz_decay=a.xyz_lr_decay,
                time_limit=fit_budget(ctx, fits_left), tag="[S1]")
    ctx.it_per_s = stats["it_per_s"]
    # evaluation: every 8th training camera + the H+ accepted frames (all are targets), 2 held-out probes
    eval_train = ctx.train[::8]
    arc_eval = ctx.arcs["H+"][1:]
    # >= GRID_MIN_VIEWS rows besides the arc frame even when fewer than 2 held-out probes pass the gate
    warn_few_probes(ctx, "S1")
    g_probes = ctx.probe_held[:2]
    g_train = spread_pick(eval_train, max(3, GRID_MIN_VIEWS - len(g_probes)))
    need = GRID_MIN_VIEWS - len(g_train) - len(g_probes)            # few evaluation cameras: other training ones
    g_extra = spread_pick([c for c in ctx.train if c not in eval_train], need) if need > 0 else []
    g_train = g_train + g_extra
    grid_cams = g_train + g_probes + [ctx.arcs["H+"][-1]]
    tmap = {t["name"]: t["rgb"] for t in targets}
    refs = {c.image_name: {"rgb": tmap.get(c.image_name)} for c in eval_train + arc_eval + g_extra}
    keep = {c.image_name for c in grid_cams}
    ev_train, maps = evaluate(ctx, g, eval_train, refs, keep_maps=keep)
    ev_arc, maps2 = evaluate(ctx, g, arc_eval, refs, keep_maps=keep)
    if g_extra:                                                       # grid filler only, not in the metrics
        maps.update(evaluate(ctx, g, g_extra, refs, keep_maps=keep)[1])
    ev_probe, maps3 = evaluate(ctx, g, ctx.probe_held, {}, keep_maps=keep)
    maps.update(maps2)
    maps.update(maps3)
    _, omaps = evaluate(ctx, ctx.g0, grid_cams, {}, keep_maps=keep)
    # xyz shift of the surviving original rows
    oid = g.extras["vg_orig_id"]
    orig = oid > 0
    shift = (g._xyz.detach()[orig] - ctx.g0._xyz.detach()[oid[orig] - 1]).norm(dim=1)
    xyz = {"original_rows_kept": int(orig.sum()), "moved": int((shift > 0).sum()),
           "mean_shift": float(shift.mean()), "median_shift": float(shift.median()), "p99_shift": float(torch.quantile(
               shift[torch.randperm(shift.numel(), device=shift.device)[:1_000_000]], 0.99))}
    psnr_train = ev_train["psnr_mean"]
    res = {"step": "S1 identity", "fit": stats, "depth_only_check": check, "xyz_shift": xyz,
           "train_eval_cameras": [c.image_name for c in eval_train],
           "psnr_train": psnr_train, "psnr_arc": ev_arc["psnr_mean"],
           "median_rel_depth_train": ev_train["median_rel_depth_unchanged"],
           "outlier_share_5pct_train": ev_train["outlier_share_5pct_unchanged"],
           "outlier_share_5pct_train_tol": ev_train["outlier_share_5pct_unchanged_tol"],
           "floater_mass_train": ev_train["floater_mass"], "probe_heldout": {k: v for k, v in ev_probe.items()
                                                                              if k != "per_view"},
           "it_per_s_all_losses": stats["it_per_s"],
           "pass": {"psnr_ge_35": psnr_train is not None and psnr_train >= 35.0,
                    "median_rel_depth_le_0.5pct": ev_train["median_rel_depth_unchanged"] is not None
                    and ev_train["median_rel_depth_unchanged"] <= 0.005,
                    "xyz_moves_depth_only": check["pass"],
                    # p99 shift of the original rows above 1e-4 units (a few Adam steps at the S1 lr), not "any row"
                    "xyz_moves_full_fit": xyz["p99_shift"] > 1e-4},
           "per_view": {"train": ev_train["per_view"], "arc": ev_arc["per_view"], "probe": ev_probe["per_view"]}}
    dump(os.path.join(out, "metrics.json"), res)
    rows = grid_rows(ctx, grid_cams, omaps, maps, {**tmap, **{c.image_name: omaps[c.image_name]["rgb"]
                                                              for c in g_probes}})
    save_grid(os.path.join(out, "grid.jpg"), rows, GRID_TITLES, a.grid_width,
              header=f"S1 identity ({stats['iterations']} its, {stats['it_per_s']:.1f} it/s): PSNR vs targets "
                     f"{fmt(psnr_train)} dB, median |D-D0|/D0 {fmt(ev_train['median_rel_depth_unchanged'], 3, True)}. "
                     f"Rows: {len(g_train)} training cameras, {len(g_probes)} held-out probes (target = original render), "
                     f"1 arc frame.")
    log(f"S1 pass: {res['pass']}")
    del g, anc
    torch.cuda.empty_cache()
    return res


# ====================================================================== S1b
@torch.no_grad()
def select_table(ctx):
    """Table-top rows of the original model (see the module docstring) and the cube base points, best first
    (up to --cube_candidates cells at least one cube side apart; run_s1b keeps the first one K0 really sees)."""
    from scipy import ndimage
    a, g0 = ctx.args, ctx.g0
    xyz = g0.get_xyz.detach()
    op = g0.get_opacity[:, 0]
    up = torch.tensor(ctx.up, dtype=torch.float32, device=DEV)
    f = torch.tensor(ctx.focus, dtype=torch.float32, device=DEV)
    rel = xyz - f
    h = rel @ up
    rho = (rel - h[:, None] * up).norm(dim=1)
    cand = (op > 0.3) & (rho < a.table_radius) & (h > -1.5) & (h < 0.5)
    pts = xyz[cand]
    if pts.shape[0] > 200_000:
        pts = pts[torch.randperm(pts.shape[0], device=DEV)[:200_000]]
    n, d, _ = vg.fit_plane_ransac(pts, up, max_angle_deg=20.0, thresh=0.02, iters=400, seed=a.seed)
    dist = xyz @ n - d
    ax = F.normalize(g0.get_smallest_axis, dim=1)
    R = a.table_radius + a.table_search                              # search disc (and occupancy grid half size)
    band = (dist.abs() < a.table_band) & (op > 0.3) & (rho < R) & ((ax @ n).abs() > 0.7)
    e1 = F.normalize(torch.cross(n, torch.tensor([1.0, 0, 0], device=DEV) if abs(float(n[0])) < 0.9
                                 else torch.tensor([0, 1.0, 0], device=DEV), dim=0), dim=0)
    e2 = torch.cross(n, e1, dim=0)
    fp = f - (f @ n - d) * n                                         # focus projected on the plane
    cell = 0.05
    uv = torch.stack([(xyz - fp) @ e1, (xyz - fp) @ e2], 1)
    nb = int(math.ceil(2 * R / cell))
    ij = torch.floor((uv + R) / cell).long().clamp(0, nb - 1)
    occ = torch.zeros(nb, nb, device=DEV)
    occ.index_put_((ij[band, 0], ij[band, 1]), torch.ones(int(band.sum()), device=DEV), accumulate=True)
    occ_np = ndimage.binary_closing(occ.cpu().numpy() > 0, structure=np.ones((3, 3)), iterations=2)
    occ_np = ndimage.binary_fill_holes(occ_np)                     # the cells under objects standing on the table
    lab, nlab = ndimage.label(occ_np, structure=np.ones((3, 3)))
    if nlab == 0:
        raise RuntimeError("select_table: no table patch")
    c0 = nb // 2
    yy, xx = np.mgrid[0:nb, 0:nb]
    near = (yy - c0) ** 2 + (xx - c0) ** 2 <= (1.0 / cell) ** 2      # within 1 unit of the focus projection
    sizes = [(lab[near] == k).sum() for k in range(1, nlab + 1)]
    best = 1 + int(np.argmax(sizes))
    comp_np = lab == best
    comp = torch.from_numpy(comp_np).to(DEV)
    table = band & comp[ij[:, 0], ij[:, 1]] & (uv.abs() < R).all(1)
    # cells of the patch that touch the search border: a large share means the search cut the table, not its edge
    rim = np.zeros_like(comp_np)
    rim[:2, :] = rim[-2:, :] = rim[:, :2] = rim[:, -2:] = True
    ii, jj = np.mgrid[0:nb, 0:nb]
    rim |= ((ii + 0.5 - nb / 2) ** 2 + (jj + 0.5 - nb / 2) ** 2) * cell ** 2 >= (R - 2 * cell) ** 2
    border_share = float((comp_np & rim).sum()) / max(int(comp_np.sum()), 1)
    if border_share > 0.05:
        log(f"WARNING select_table: {100 * border_share:.1f}% of the table patch cells lie on the search border "
            f"(radius {R:.2f}); the edited table is cut by the search, raise --table_search")
    # cube base: support (table) and clutter (non-table opaque rows 3-80 cm above the plane) per cell, box-summed
    half = int(math.ceil(0.5 * a.cube_cm / 100 * a.units_per_m / cell))
    k = 2 * half + 1
    sup = comp.float()
    above = (~table) & (op > 0.3) & (dist > 0.03) & (dist < 0.8)
    clut = torch.zeros(nb, nb, device=DEV)
    inb = above & (uv.abs() < R).all(1)
    clut.index_put_((ij[inb, 0], ij[inb, 1]), torch.ones(int(inb.sum()), device=DEV), accumulate=True)
    box = lambda m: F.avg_pool2d(m[None, None], k, stride=1, padding=half)[0, 0] * k * k
    sup_frac = box(sup) / (k * k)
    clut_box = box(clut)
    # inside the central 70% of K0, not occluded in K0, nearest K0's centre-ray hit on the plane
    kv = vg.View.from_camera(ctx.key).to(DEV)
    gi, gj = torch.meshgrid(torch.arange(nb, device=DEV), torch.arange(nb, device=DEV), indexing="ij")
    on_plane = fp + ((gi.float() + 0.5) * cell - R)[..., None] * e1 + ((gj.float() + 0.5) * cell - R)[..., None] * e2
    side = a.cube_cm / 100 * a.units_per_m
    centres = on_plane + n * (a.offset_cm / 100 * a.units_per_m + 0.5 * side)
    col, row, z, inside = vg.project(kv, centres.reshape(-1, 3))
    cen_ok = inside & ((col - kv.W / 2).abs() < 0.35 * kv.W) & ((row - kv.H / 2).abs() < 0.35 * kv.H)
    cen_ok = cen_ok.reshape(nb, nb)
    # line of sight: the 26 surface samples of the cube (3x3x3 lattice minus the centre) against K0's teacher D0;
    # a sample is visible when the original scene has no surface in front of it there (D0 = 0 or D0 >= z - 2 tau)
    D0k = ctx.teacher.get("key/K0", DEV)["D0"]
    lat = torch.tensor([-0.5, 0.0, 0.5], device=DEV)
    oi, oj, ok_ = torch.meshgrid(lat, lat, lat, indexing="ij")
    offs = torch.stack([oi.reshape(-1), oj.reshape(-1), ok_.reshape(-1)], 1)
    offs = offs[offs.abs().sum(1) > 0]                                # (26, 3) in (e1, e2, n) cube units
    samp = centres.reshape(-1, 1, 3) + side * (offs[:, :1] * e1 + offs[:, 1:2] * e2 + offs[:, 2:] * n)[None]
    sc, sr, sz, sin = vg.project(kv, samp.reshape(-1, 3))
    d0s = torch.zeros_like(sz)
    d0s[sin] = D0k[sr[sin], sc[sin]]
    vis = sin & ((d0s <= 0) | (d0s >= sz - 2 * a.tau_add))
    key_vis = vis.reshape(nb, nb, -1).float().mean(-1)
    o, fwd = kv.centre, kv.forward
    tt = (d - float(o @ n)) / float(fwd @ n) if abs(float(fwd @ n)) > 1e-6 else -1
    hit = o + tt * fwd if tt > 0 else fp
    dist_hit = (on_plane - hit).norm(dim=-1)
    ok = None
    for sup_min, vis_min in ((0.999, a.cube_key_vis), (0.8, a.cube_key_vis), (0.8, 0.5)):
        ok = (sup_frac >= sup_min) & cen_ok & (key_vis >= vis_min)
        if ok.any():
            break
        log(f"select_table: no cube cell with support >= {sup_min} and K0 visibility >= {vis_min}, relaxing")
    if not ok.any():
        raise RuntimeError("select_table: no table cell for the cube that K0 sees")
    # clutter first, then distance to the key hit plus 1 unit per occluded share (a fully visible cell a little
    # farther away beats a partly hidden one)
    score = torch.where(ok, clut_box * 1000 + dist_hit + (1 - key_vis), torch.full_like(dist_hit, float("inf")))
    order = torch.argsort(score.reshape(-1))
    cands = []
    for bi in order.tolist():
        if not math.isfinite(float(score.reshape(-1)[bi])) or len(cands) >= max(1, a.cube_candidates):
            break
        bi_i, bi_j = bi // nb, bi % nb
        base = fp + ((bi_i + 0.5) * cell - R) * e1 + ((bi_j + 0.5) * cell - R) * e2
        if any(float((base - c["base"]).norm()) < side for c in cands):
            continue                                                  # one cube side apart at least
        cands.append({"base": base, "cube_base": base.tolist(), "cube_clutter_rows": float(clut_box[bi_i, bi_j]),
                      "cube_support_frac": float(sup_frac[bi_i, bi_j]), "cube_key_vis_samples": float(
                          key_vis[bi_i, bi_j]), "dist_to_key_hit": float(dist_hit[bi_i, bi_j])})
    info = {"plane_normal": n.tolist(), "plane_d": d, "normal_angle_to_up_deg": math.degrees(math.acos(
        min(1.0, abs(float(n @ up))))), "band_rows": int(band.sum()), "table_rows": int(table.sum()),
        "search_radius": R, "patch_border_share": border_share,
        "patches": nlab, "table_extent_units": [float(uv[table, 0].min()), float(uv[table, 0].max()),
                                                float(uv[table, 1].min()), float(uv[table, 1].max())],
        "key_ray_hit": hit.tolist(),
        "cube_candidates": [{k: v for k, v in c.items() if k != "base"} for c in cands]}
    log(f"table: {json.dumps(info)}")
    return table, n, e1, e2, cands, info


@torch.no_grad()
def build_edited_model(ctx, table, n, e1, e2, base):
    """GT model: table rows + offset along n, plus a cube (cube_side_n^3 opaque red Gaussians) on the moved top."""
    a, g0 = ctx.args, ctx.g0
    off = a.offset_cm / 100 * a.units_per_m
    side = a.cube_cm / 100 * a.units_per_m
    k = a.cube_side_n
    lin = (torch.arange(k, device=DEV, dtype=torch.float32) + 0.5) / k - 0.5
    gi, gj, gk = torch.meshgrid(lin, lin, lin, indexing="ij")
    centre = base + n * (off + side / 2)
    pts = centre + side * (gi.reshape(-1, 1) * e1 + gj.reshape(-1, 1) * e2 + gk.reshape(-1, 1) * n)
    m = pts.shape[0]
    tensors = {}
    xyz = g0._xyz.detach().clone()
    xyz[table] += off * n
    tensors["_xyz"] = torch.cat([xyz, pts])
    color = torch.tensor([0.85, 0.15, 0.1], device=DEV)
    tensors["_features_dc"] = torch.cat([g0._features_dc.detach(), ((color - 0.5) / C0).view(1, 1, 3).repeat(m, 1, 1)])
    fr = g0._features_rest.detach()
    tensors["_features_rest"] = torch.cat([fr, torch.zeros(m, *fr.shape[1:], device=DEV)])
    tensors["_opacity"] = torch.cat([g0._opacity.detach(), torch.full((m, 1), math.log(0.95 / 0.05), device=DEV)])
    tensors["_scaling"] = torch.cat([g0._scaling.detach(), torch.full((m, 3), math.log(0.6 * side / k), device=DEV)])
    rot = torch.zeros(m, 4, device=DEV)
    rot[:, 0] = 1
    tensors["_rotation"] = torch.cat([g0._rotation.detach(), rot])
    if g0.use_gaussian_features:
        gf = g0._gaussian_features.detach()
        tensors["_gaussian_features"] = torch.cat([gf, torch.zeros(m, gf.shape[1], device=DEV)])
    filt = torch.cat([g0.filter_3D, g0.filter_3D[table].median().expand(m, 1)])
    gt = _new_model(g0, tensors, filt)
    p = g0._xyz.shape[0]
    is_table = torch.zeros(p + m, dtype=torch.bool, device=DEV)
    is_table[:p] = table
    is_cube = torch.zeros_like(is_table)
    is_cube[p:] = True
    support_pts = torch.cat([g0._xyz.detach()[table], xyz[table], pts])
    return gt, is_table, is_cube, support_pts


@torch.no_grad()
def cube_key_visibility(ctx, gt, is_table, is_cube):
    """(share of the cube K0 shows in the full GT render vs the cube rendered alone, cube pixels in the full render)."""
    alone = vg.render_geom(ctx.key, gt, ctx.pipe, mask=is_cube)["A"] > 0.5
    full = gt_refs(ctx, gt, is_table, is_cube, [ctx.key])[ctx.key.image_name]["cube"]
    n_alone = int(alone.sum())
    return (float((full & alone).sum()) / n_alone if n_alone else 0.0), int(full.sum())


@torch.no_grad()
def gt_refs(ctx, gt, is_table, is_cube, cams):
    """GT rgb, depth and edited / cube region masks (alpha-normalised coverage > 0.5) per camera."""
    refs = {}
    colors = torch.stack([is_table.float(), is_cube.float(), torch.zeros_like(is_table, dtype=torch.float)], 1)
    for cam in cams:
        o = vg.render_geom(cam, gt, ctx.pipe)
        cov = vg.render_geom(cam, gt, ctx.pipe, colors=colors)["rgb"]
        A = o["A"].clamp_min(1e-6)
        D = torch.where(o["A"] < 0.5, torch.zeros_like(o["D"]), o["D"])
        edit = ((cov[0] + cov[1]) / A > 0.5) & (o["A"] > 0.5) & (D > 0)
        cube = edit & (cov[1] / A > 0.5)
        refs[cam.image_name] = {"rgb": o["rgb"].clamp(0, 1).half().cpu(), "D": D.cpu(), "edit": edit, "cube": cube,
                                "share": float(edit.float().mean())}
    return refs


def run_s1b(ctx, fits_left):
    a = ctx.args
    out = os.path.join(a.out, "s1b")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    table, n, e1, e2, cands, tinfo = select_table(ctx)
    # first candidate whose cube K0 really sees: cube pixels in the full GT render / cube pixels rendered alone
    k = None
    for i, c in enumerate(cands):
        gt, is_table, is_cube, spts = build_edited_model(ctx, table, n, e1, e2, c["base"])
        ratio, px = cube_key_visibility(ctx, gt, is_table, is_cube)
        c.update({"key_cube_visible_share": ratio, "key_cube_px": px})
        log(f"cube candidate {i}: base {np.round(c['cube_base'], 3).tolist()}, K0 shows {100 * ratio:.1f}% of the "
            f"cube ({px} px), surface samples visible {100 * c['cube_key_vis_samples']:.0f}%")
        if ratio >= a.cube_key_vis:
            k = i
            break
        del gt, is_table, is_cube, spts
    if k is None:                                                     # none passed: rebuild the most visible one
        k = max(range(len(cands)), key=lambda i: cands[i]["key_cube_visible_share"])
        log(f"WARNING S1b: no cube candidate is >= {100 * a.cube_key_vis:.0f}% visible in K0; using candidate {k} "
            f"({100 * cands[k]['key_cube_visible_share']:.1f}%)")
        gt, is_table, is_cube, spts = build_edited_model(ctx, table, n, e1, e2, cands[k]["base"])
    tinfo.update({"cube_base": cands[k]["cube_base"], "cube_clutter_rows": cands[k]["cube_clutter_rows"],
                  "cube_support_frac": cands[k]["cube_support_frac"], "cube_candidate": k,
                  "key_cube_visible_share": cands[k]["key_cube_visible_share"], "key_cube_px": cands[k]["key_cube_px"],
                  "cube_candidates": [{kk: v for kk, v in c.items() if kk != "base"} for c in cands]})
    voxel = a.s_voxel_cm / 100 * a.units_per_m
    S = vg.SupportGrid.from_points(spts, voxel, dilate=a.s_dilate)
    ctx.teacher.set_support(S)
    log(f"S: {int(S.occ.sum())} voxels of {voxel:.3f} units ({S.volume:.3f} units^3), box {list(S.occ.shape)}; "
        f"per-view S masks {time.time() - t0:.1f} s")
    # targets: K0 + H+ and U accepted frames, rendered from the GT model
    tcams = [ctx.key] + ctx.arcs["H+"][1:] + ctx.arcs["U"][1:]
    targets = make_targets(ctx, gt, [ctx.key], "key") + make_targets(ctx, gt, tcams[1:], "arc")
    # held-out evaluation views: training cameras that see the edit, held-out probes; grid: 3 + 2 + 1 arc frame
    # every heldout_every-th training camera that sees the edit leaves the prior: those are the held-out views
    tr_refs = gt_refs(ctx, gt, is_table, is_cube, ctx.train)
    shares = np.array([tr_refs[c.image_name]["share"] for c in ctx.train])
    see_edit = [c for c, s in zip(ctx.train, shares) if s >= a.edit_share_min]
    held = see_edit[::max(1, a.heldout_every)]
    held_names = {c.image_name for c in held}
    prior_cams = [c for c in ctx.train if c.image_name not in held_names]
    seen = held
    if len(seen) > a.max_eval_train:
        seen = [seen[i] for i in np.linspace(0, len(seen) - 1, a.max_eval_train).round().astype(int)]
    fit_view = [c for c in see_edit if c.image_name not in held_names]   # prior views, reported as fit metrics
    if len(fit_view) > 10:
        fit_view = [fit_view[i] for i in np.linspace(0, len(fit_view) - 1, 10).round().astype(int)]
    pr_refs = gt_refs(ctx, gt, is_table, is_cube, ctx.probe_held)
    arc_frame = ctx.arcs["H+"][-1]
    # grid: 3 held-out training cameras + 2 held-out probes + the arc frame; when fewer pass (few probes through the
    # gate, few cameras see the edit) fill up to GRID_MIN_VIEWS with prior cameras, then more arc frames (targets)
    warn_few_probes(ctx, "S1b")
    g_probes = sorted(ctx.probe_held, key=lambda c: -pr_refs[c.image_name]["share"])[:2]
    g_held = spread_pick(seen, 3, [tr_refs[c.image_name]["share"] for c in seen])
    need = GRID_MIN_VIEWS - len(g_held) - len(g_probes)
    g_prior = spread_pick(fit_view, need, [tr_refs[c.image_name]["share"] for c in fit_view]) if need > 0 else []
    need -= len(g_prior)
    arc_pool = [ctx.arcs["U"][-1], ctx.arcs["H+"][len(ctx.arcs["H+"]) // 2], ctx.arcs["U"][len(ctx.arcs["U"]) // 2]]
    g_arcs = [c for c in arc_pool if c is not arc_frame and c is not ctx.key][:max(need, 0)]
    arc_refs = gt_refs(ctx, gt, is_table, is_cube, [arc_frame] + g_arcs)
    refs = {**tr_refs, **pr_refs, **arc_refs}
    grid_cams = g_held + g_probes + g_prior + [arc_frame] + g_arcs
    grid_desc = (f"{len(g_held)} held-out training cameras, {len(g_probes)} held-out probes"
                 + (f", {len(g_prior)} prior cameras (used by the prior)" if g_prior else "")
                 + f", {1 + len(g_arcs)} arc frame{'s' if g_arcs else ''} (targets)")
    keep = {c.image_name for c in grid_cams}
    log(f"S1b: {len(see_edit)} training cameras see the edit (share >= {a.edit_share_min}); {len(held)} of them "
        f"(every {a.heldout_every}th) are held out of the prior ({len(seen)} evaluated), {len(prior_cams)} cameras "
        f"left for the prior; {len(ctx.probe_held)} held-out probes; GT refs {time.time() - t0:.1f} s")
    # the targets for the record
    trow = [(t["name"], [_pil_rgb(t["rgb"].float())]) for t in targets[::4]]
    save_grid(os.path.join(out, "edit_targets.jpg"), [(r[0], r[1]) for r in trow], ["Target (edited GT)"],
              a.grid_width, header="S1b targets (every 4th)")

    # GT depth at the target frames; the edit pixels of each evaluation view that some target frame saw ("covered")
    tref = gt_refs(ctx, gt, is_table, is_cube, tcams)
    tviews = {c.image_name: vg.View.from_camera(c).to(DEV) for c in tcams}
    tD = [tref[c.image_name]["D"].to(DEV) for c in tcams]
    for c in {c.image_name: c for c in seen + ctx.probe_held + [arc_frame] + fit_view + g_arcs}.values():
        r = refs[c.image_name]
        r["covered"] = vg.seen_by(vg.View.from_camera(c).to(DEV), r["D"].to(DEV), r["edit"], list(tviews.values()), tD,
                                  a.cover_tol)
    regions = {c.image_name: (refs[c.image_name]["edit"], refs[c.image_name]["cube"], refs[c.image_name].get("covered"))
               for c in grid_cams}
    # the cube volume (for the "rows inside the cube" diagnostic)
    side = a.cube_cm / 100 * a.units_per_m
    cube_c = cands[k]["base"] + n * (a.offset_cm / 100 * a.units_per_m + side / 2)
    cube_ax = torch.stack([e1, e2, n])

    def cube_rows(g):
        x = g.get_xyz.detach()
        inside = (((x - cube_c) @ cube_ax.T).abs() < side / 2).all(1)
        op = g.get_opacity[:, 0].detach()
        return {"rows": int(inside.sum()), "opaque_rows": int((inside & (op > 0.3)).sum()),
                "opacity_sum": float(op[inside].sum())}

    def eval_all(g, tag):
        r_tr, m1 = evaluate(ctx, g, seen, refs, S, keep)
        r_pr, m2 = evaluate(ctx, g, ctx.probe_held, refs, S, keep)
        r_arc, m3 = evaluate(ctx, g, [arc_frame], refs, S, keep)
        r_fit, m4 = evaluate(ctx, g, fit_view, refs, S, keep)         # cameras the prior used: not for pass/fail
        m1.update(m2)
        m1.update(m3)
        m1.update(m4)
        if g_arcs:                                                     # grid filler only, not in the metrics
            m1.update(evaluate(ctx, g, g_arcs, refs, S, keep)[1])
        # pooled over held-out training cameras and held-out probes (neither is used by the prior)
        both = {}
        for key in ("edit_median_err_cm", "cube_median_err_cm", "table_median_err_cm", "edit_cov_median_err_cm",
                    "cube_cov_median_err_cm", "table_cov_median_err_cm", "edit_cov_share",
                    "outlier_share_5pct_unchanged", "outlier_share_5pct_in_S_unedited", "floater_mass",
                    "outlier_share_5pct_unchanged_tol", "outlier_share_5pct_in_S_unedited_tol",
                    "unchanged_gt_differs_share", "median_rel_depth_unchanged", "psnr_mean",
                    "in_S_gt_differs_share", "outlier_share_5pct_gt_changed_unedited",
                    "outlier_share_5pct_gt_changed_unedited_in_S", "outlier_share_5pct_gt_changed_unedited_out_S"):
            vals = [r[key] for r in (r_tr, r_pr) if r[key] is not None]
            both[key] = float(np.mean(vals)) if vals else None
        # outlier breakdown pooled over the held-out training cameras + held-out probes (pixel counts)
        diag = {}
        for kind in ("old", "tol"):
            acc = {}
            for r in (r_tr, r_pr):
                vg.add_breakdown(acc, r["outlier_diag"][f"counts_{kind}"])
            diag[kind] = vg.breakdown_shares(acc)
        res = {"train_heldout": r_tr, "probe_heldout": r_pr, "arc_frame": r_arc, "train_prior_fit": r_fit,
               "mean_train_probe": both, "outlier_diag_train_probe": diag, "cube_rows": cube_rows(g)}
        skip = ("per_view", "outlier_diag")
        log(f"S1b {tag}: " + json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in skip}
                                             if isinstance(v, dict) else v) for k, v in res.items()
                                         if k != "outlier_diag_train_probe"}))
        log(f"S1b {tag} unchanged outliers (> 5%), held-out training cameras + probes pooled by pixel; old = plain "
            f"|D-D0|/D0, fix = {a.tol_px} px shift tolerant and |D_gt-D0| <= {a.gt_same_rel} D0; share = of the "
            f"outliers, rate = outliers / pixels in the bin, px share = bin / unchanged pixels (old region). Mean of "
            f"the two sets: old {fmt(both['outlier_share_5pct_unchanged'], 2, True)} (train "
            f"{fmt(r_tr['outlier_share_5pct_unchanged'], 2, True)}, probes {fmt(r_pr['outlier_share_5pct_unchanged'], 2, True)}),"
            f" fixed {fmt(both['outlier_share_5pct_unchanged_tol'], 2, True)} (train "
            f"{fmt(r_tr['outlier_share_5pct_unchanged_tol'], 2, True)}, probes "
            f"{fmt(r_pr['outlier_share_5pct_unchanged_tol'], 2, True)}); unchanged pixels whose GT depth differs "
            f"from D0: {fmt(both['unchanged_gt_differs_share'], 2, True)} (in S, unedited: "
            f"{fmt(both['in_S_gt_differs_share'], 2, True)}); those GT-changed unedited pixels scored vs D_gt "
            f"(> 5%, {a.tol_px} px tolerant, not in the pass): {fmt(both['outlier_share_5pct_gt_changed_unedited'], 2, True)}"
            f" (in S {fmt(both['outlier_share_5pct_gt_changed_unedited_in_S'], 2, True)}, outside S "
            f"{fmt(both['outlier_share_5pct_gt_changed_unedited_out_S'], 2, True)}; px train "
            f"{r_tr['gt_changed_unedited_px']}, probes {r_pr['gt_changed_unedited_px']})\n  "
            + "\n  ".join(breakdown_lines(diag["old"], diag["tol"])))
        return res, m1

    # simulated differential mono depth at the target frames, one set per (eps_s, sigma) (deterministic)
    nbr = {}
    for cams in ctx.arcs.values():
        for i, c in enumerate(cams):
            nbr.setdefault(c.image_name, [])
            nbr[c.image_name] += [cams[j].image_name for j in (i - 1, i + 1) if 0 <= j < len(cams)]
    depth_sets = {}

    def depth_targets(eps, sigma):
        if (eps, sigma) in depth_sets:
            return depth_sets[(eps, sigma)]
        t1 = time.time()
        hats = {}
        for kk, t in enumerate(targets):
            name = t["name"]
            te = ctx.teacher.get(name, DEV)
            Dg = tref[name]["D"].to(DEV)
            noise = None
            if sigma > 0:
                gen = torch.Generator().manual_seed(a.dhat_seed * 1000003 + kk)
                noise = vg.smooth_noise(Dg.shape[0], Dg.shape[1], a.dhat_noise_px, gen).to(DEV)
            Dh = vg.simulate_mono_depth(te["D0"], Dg, eps, sigma, noise)
            hats[name] = (Dh, vg.depth_edit_mask(te["D0"], Dg, te["s_mask"], a.dhat_thresh) & (Dh > 0))
        out, err_all, err_cube, err_table, u_mean, share = [], [], [], [], [], []
        for t in targets:
            name = t["name"]
            Dh, m = hats[name]
            U = None
            if a.dhat_u == "warp":
                nb = [x for x in nbr.get(name, []) if x in hats]
                U, _ = vg.reproject_consistency(Dh, tviews[name], [hats[x][0] for x in nb], [tviews[x] for x in nb],
                                                tol_rel=a.dhat_u_tol)
            Dg = tref[name]["D"].to(DEV)
            e = (Dh - Dg).abs() / a.units_per_m * 100
            if m.any():
                err_all.append(e[m].cpu())
                u_mean.append(float(U[m].mean()) if U is not None else 1.0)
            cm_ = m & tref[name]["cube"]
            if cm_.any():
                err_cube.append(e[cm_].cpu())
            tm_ = m & tref[name]["edit"] & ~tref[name]["cube"]
            if tm_.any():
                err_table.append(e[tm_].cpu())
            share.append(float(m.float().mean()))
            out.append({**t, "D_hat": Dh.cpu(), "D_mask": m.cpu(), "U": None if U is None else U.cpu()})
        st = {"eps_s": eps, "sigma_rel": sigma, "noise_blur_px": a.dhat_noise_px, "seed": a.dhat_seed,
              "thresh_units": a.dhat_thresh, "u": a.dhat_u, "u_tol": a.dhat_u_tol, "frames": len(out),
              "mask_share_mean": float(np.mean(share)),
              "dhat_median_err_cm": float(torch.cat(err_all).median()) if err_all else None,
              "dhat_cube_median_err_cm": float(torch.cat(err_cube).median()) if err_cube else None,
              "dhat_table_median_err_cm": float(torch.cat(err_table).median()) if err_table else None,
              "U_mean_on_mask": float(np.mean(u_mean)) if u_mean else None, "seconds": time.time() - t1}
        log(f"S1b depth targets eps_s {eps} sigma {sigma}: {json.dumps(st)}")
        depth_sets[(eps, sigma)] = (out, st, hats)
        return depth_sets[(eps, sigma)]

    def save_depth_grid(path, tg, hats, header):
        dmap = {t["name"]: t for t in tg}
        names = [ctx.key.image_name, ctx.arcs["H+"][4].image_name, ctx.arcs["H+"][8].image_name,
                 ctx.arcs["H+"][-1].image_name, ctx.arcs["U"][8].image_name, ctx.arcs["U"][-1].image_name]
        rows = []
        for nm in names:
            t = dmap[nm]
            D0 = ctx.teacher.get(nm, "cpu")["D0"]
            Dg = tref[nm]["D"].cpu()
            Dh, m = hats[nm][0].cpu(), hats[nm][1].cpu()
            v = D0 > 0
            lo, hi = (float(torch.quantile(D0[v], 0.02)), float(torch.quantile(D0[v], 0.98))) if v.any() else (0, 1)
            e = (Dh - Dg).abs() / a.units_per_m * 100
            U = t["U"] if t["U"] is not None else torch.ones_like(Dh)
            rows.append((nm, [_pil_rgb(t["rgb"].float()), _pil_cmap(D0, lo, hi, v), _pil_cmap(Dg, lo, hi, Dg > 0),
                              _pil_cmap(Dh, lo, hi, Dh > 0), _pil_cmap(torch.where(m, e, torch.zeros_like(e))
                                                                       .clamp(max=2.0), 0, 2.0, None, "magma", False),
                              _pil_cmap(m.float(), 0, 1, None, "gray", False),
                              _pil_cmap(torch.where(m, U, torch.zeros_like(U)), 0, 1, None, "gray", False)]))
        save_grid(path, rows, DEPTH_TITLES, a.grid_width, header=header)

    def arm_bars(st):
        """Depth error bars (cm) of an arm: 1 cm, or the error already in its depth target + 0.5 cm when larger
        (eps_s biases D_hat toward the camera on every frame: 10% of a 0.23-0.99 unit change is 0.6-2.5 cm)."""
        st = st or {}
        return {key: max(1.0, (st.get(f"dhat_{key}_median_err_cm") or 0.0) + 0.5) for key in ("cube", "table")}

    def arm_pass(r, st=None):
        """Per-arm pass. Outliers, floaters and in-S outliers count as the excess over the original model on the same
        views (held-out probes can show fog of the original that no training view flags)."""
        m, o = r["mean_train_probe"], base_res["mean_train_probe"]
        bars = arm_bars(st)

        def le(v, thr):
            return v is not None and v <= thr

        def excess(key):
            return None if m[key] is None else m[key] - (o[key] or 0.0)
        pr = r["probe_heldout"]
        return {"cube_err_le_1cm": le(m["cube_cov_median_err_cm"], bars["cube"]),
                "table_err_le_1cm": le(m["table_cov_median_err_cm"], bars["table"]),
                "unchanged_outliers_le_3pct": le(excess("outlier_share_5pct_unchanged_tol"), 0.03),
                "in_S_unedited_outliers_le_3pct": le(excess("outlier_share_5pct_in_S_unedited_tol"), 0.03),
                "floater_mass_le_1pct": le(excess("floater_mass"), 0.01),
                "probe_metrics_non_empty": pr["views"] > 0 and pr["median_rel_depth_unchanged"] is not None
                and pr["edit_median_err_cm"] is not None}

    # seed-from-depth and the K0 cube trace
    k0n = ctx.key.image_name
    k0_cube, k0_Dg = tref[k0n]["cube"].to(DEV), tref[k0n]["D"].to(DEV)

    @torch.no_grad()
    def make_seeds(tg, sigma):
        tmap = {t["name"]: t for t in tg}
        frames = [ctx.key] + ([ctx.arcs["H+"][-1], ctx.arcs["U"][-1]] if a.seed_frames == "key_ends" else [])
        xs, cs, sp, per = [], [], [], {}
        for c in frames:
            t = tmap[c.image_name]
            x, col, spc = vg.seed_points(tviews[c.image_name], t["D_hat"].to(DEV),
                                         ctx.teacher.get(c.image_name, DEV)["D0"], t["D_mask"].to(DEV),
                                         t["rgb"].to(DEV).float(), a.seed_stride, a.seed_gap, a.seed_noise_k * sigma)
            ins = S.contains(x)
            xs.append(x[ins])
            cs.append(col[ins])
            sp.append(spc[ins])
            # seeds per frame, and how many land inside the GT cube volume
            per[c.image_name] = {"seeds": int(ins.sum()), "outside_S": int((~ins).sum()),
                                 "in_cube": int((((x[ins] - cube_c) @ cube_ax.T).abs() < side / 2).all(1).sum())}
        seed = {"xyz": torch.cat(xs), "rgb": torch.cat(cs), "spacing": torch.cat(sp)}
        info = {"frames": per, "seeds": int(seed["xyz"].shape[0]), "stride": a.seed_stride, "gap": a.seed_gap,
                "rel_gap": a.seed_noise_k * sigma, "median_spacing": float(seed["spacing"].median())
                if seed["spacing"].numel() else None}
        return seed, info

    def pass_old_metric(r):
        """The two outlier pass keys with the old (pre-audit) definition, for comparison with job 65311289."""
        m, o = r["mean_train_probe"], base_res["mean_train_probe"]
        return {k: m[key] is not None and m[key] - (o[key] or 0.0) <= 0.03 for k, key in (
            ("unchanged_outliers_le_3pct", "outlier_share_5pct_unchanged"),
            ("in_S_unedited_outliers_le_3pct", "outlier_share_5pct_in_S_unedited"))}

    def make_diag(tg):
        Dh = {t["name"]: t for t in tg}[k0n].get("D_hat")
        Dh = None if Dh is None else Dh.to(DEV)

        @torch.no_grad()
        def diag(g):
            """K0 cube pixels: median |D - D_gt| (and |D - D_hat|) in cm, and opaque rows inside the cube: a plateau
            well above 0 with few cube rows means the surface could not travel there."""
            if not k0_cube.any():
                return {}
            D = vg.render_geom(ctx.key, g, ctx.pipe)["D"]
            res = {"k0_cube_err_cm": float(torch.where(D > 0, (D - k0_Dg).abs(), k0_Dg)[k0_cube].median())
                   / a.units_per_m * 100}
            if Dh is not None:
                res["k0_cube_err_vs_dhat_cm"] = float(torch.where(D > 0, (D - Dh).abs(), Dh)[k0_cube].median()) \
                    / a.units_per_m * 100
            res["cube_opaque_rows"] = cube_rows(g)["opaque_rows"]
            return res
        return diag

    base_res, omaps = eval_all(ctx.g0, "original model")
    gt_cube = cube_rows(gt)
    arm_names = s1b_arms(a)
    arms, depth_info, depth_grids = {}, {}, set()
    for i, arm in enumerate(arm_names):
        spec = S1B_ARMS[arm]
        priors, dmode, wkey, seeded = spec.priors, spec.depth, spec.weight, spec.seed
        seeded = bool(seeded and a.seed_from_depth and dmode is not None)
        lam = float(getattr(a, wkey)) if wkey else 0.0
        tg, hats, st, sig = targets, None, None, 0.0
        if dmode is not None:
            eps, sig = (0.0, 0.0) if dmode == "clean" else (a.dhat_eps, a.dhat_sigma)
            tg, st, hats = depth_targets(eps, sig)
            depth_info[dmode] = st
        seed, sinfo = make_seeds(tg, sig) if seeded else (None, None)
        if sinfo is not None:
            log(f"[S1b {arm}] seed-from-depth: {json.dumps(sinfo)}")
        # every arm starts from the same torch random state (densify samples, L_free / order-loss draws)
        torch.manual_seed(a.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(a.seed)
        g, anc = fresh_model(ctx, seed=seed)
        lock = None
        if spec.lockout:
            lk = lockout_rows(g, S, a.lockout_dilate)
            anc.lock(lk, color=False, geom=True)
            lock = {"dilate_voxels": a.lockout_dilate, "locked_rows": int(lk.sum()),
                    "free_original_rows": int(((g.extras["vg_orig_id"] > 0) & ~lk).sum()),
                    "free_new_rows": int((g.extras["vg_orig_id"] == 0).sum())}
            log(f"[S1b {arm}] lockout: {json.dumps(lock)}")
        fs_tau, fs_cams = (a.fs2_tau, a.fs2_cams) if spec.fs2 else (None, 1)
        stats = fit(ctx, g, anc, tg, a.s1b_iters, priors=priors, support=S,
                    xyz_lr0=a.s1b_xyz_lr0, xyz_decay=a.s1b_xyz_lr_decay, p_key=a.p_key,
                    time_limit=fit_budget(ctx, fits_left - i), tag=f"[S1b {arm}]", prior_cams=prior_cams,
                    lambda_d=lam, d_ramp_frac=a.d_ramp_frac, s_xyz_mult=a.s1b_s_xyz_mult, diag=make_diag(tg),
                    fs_cams=fs_cams, fs_two_sided_tau=fs_tau)
        r, maps = eval_all(g, arm)
        r["fit"] = stats
        r["config"] = {"priors": priors, "depth_target": dmode, "lambda_d": lam,
                       "eps_s": None if dmode is None else (0.0 if dmode == "clean" else a.dhat_eps),
                       "sigma_rel": None if dmode is None else (0.0 if dmode == "clean" else a.dhat_sigma),
                       "s_xyz_mult": a.s1b_s_xyz_mult, "seed_from_depth": seeded, "lockout": lock,
                       "fs_two_sided_tau": fs_tau, "fs_cams": fs_cams}
        r["seeds"] = sinfo
        r["depth_target_stats"] = st
        r["pass_bars_cm"] = arm_bars(st)
        r["pass"] = arm_pass(r, st)
        r["pass_old_metric"] = pass_old_metric(r)
        arms[arm] = r
        tmap = {c.image_name: refs[c.image_name]["rgb"] for c in grid_cams}
        rows = grid_rows(ctx, grid_cams, omaps, maps, tmap, {c.image_name: refs[c.image_name]["D"] for c in grid_cams},
                         a.units_per_m, regions, outliers=True)
        mt = r["mean_train_probe"]
        cfg = ("no depth target" if dmode is None else
               f"L_d {lam} ({dmode}: eps_s {r['config']['eps_s']}, sigma {r['config']['sigma_rel']}), "
               + (f"{sinfo['seeds']} depth seeds" if sinfo else "no depth seeds"))
        if lock:
            cfg += f", geometry locked on {lock['locked_rows']} original rows outside S + {a.lockout_dilate} voxels"
        if spec.fs2:
            cfg += f", L_fs two-sided at {fs_tau} on {fs_cams} cameras per geometry step"
        save_grid(os.path.join(out, f"grid_{arm}.jpg"), rows, GRID_TITLES + S1B_EXTRA_TITLES + [OUTLIER_TITLE],
                  a.grid_width,
                  header=f"S1b {arm} (priors {'on' if priors else 'off'}, {cfg}, {stats['iterations']} its). "
                         f"Edit |D-D_gt| median on pixels a target saw: cube {fmt(mt['cube_cov_median_err_cm'])} cm, "
                         f"table {fmt(mt['table_cov_median_err_cm'])} cm (all edit pixels: cube "
                         f"{fmt(mt['cube_median_err_cm'])}, table {fmt(mt['table_median_err_cm'])}); unchanged outliers "
                         f"{fmt(mt['outlier_share_5pct_unchanged_tol'], 1, True)} (old metric "
                         f"{fmt(mt['outlier_share_5pct_unchanged'], 1, True)}), floater mass "
                         f"{fmt(mt['floater_mass'], 2, True)}; opaque rows inside the cube {r['cube_rows']['opaque_rows']}"
                         f" (GT {gt_cube['opaque_rows']}). Rows: {grid_desc}. Target = edited GT.")
        if hats is not None and dmode not in depth_grids:
            save_depth_grid(os.path.join(out, f"depth_targets_{dmode}.jpg"), tg, hats,
                            header=f"S1b simulated mono depth ({dmode}: eps_s {r['config']['eps_s']}, sigma "
                                   f"{r['config']['sigma_rel']} x depth, blur {a.dhat_noise_px} px): D_hat = D0 + "
                                   f"(1+eps_s)(D_gt-D0) + noise on the L_d pixels (|D_gt-D0| > {a.dhat_thresh} or in S). "
                                   f"Rows: K0 + arc frames (targets).")
            depth_grids.add(dmode)
        del g, anc
        torch.cuda.empty_cache()

    # comparison table (pooled held-out training cameras + held-out probes; the arc frame is a target)
    def row(r, stats=None):
        m = r["mean_train_probe"]
        st = r.get("depth_target_stats") or {}
        dt = r["outlier_diag_train_probe"]

        def dshare(kind, c, b):
            return dt[kind].get(c, {}).get(b, {}).get("share")
        return {"iters": None if stats is None else stats["iterations"],
                "fit_s": None if stats is None else round(stats["seconds"], 1),
                "cube_cov_cm": m["cube_cov_median_err_cm"], "table_cov_cm": m["table_cov_median_err_cm"],
                "cube_all_cm": m["cube_median_err_cm"], "table_all_cm": m["table_median_err_cm"],
                "edit_all_cm": m["edit_median_err_cm"], "edit_cov_share": m["edit_cov_share"],
                "arc_cube_cm": r["arc_frame"]["cube_median_err_cm"],
                "unch_out_5pct": m["outlier_share_5pct_unchanged"],
                "unch_out_tol": m["outlier_share_5pct_unchanged_tol"],
                "unch_out_tol_train": r["train_heldout"]["outlier_share_5pct_unchanged_tol"],
                "unch_out_tol_probe": r["probe_heldout"]["outlier_share_5pct_unchanged_tol"],
                "old_out_on_disc": dshare("old", "disc", "on_disc"),
                "tol_out_front": dshare("tol", "sign", "front"), "tol_out_hole": dshare("tol", "sign", "hole"),
                "tol_out_label1": dshare("tol", "label", "label1"), "tol_out_le10px": dshare("tol", "dist", "le10px"),
                "in_S_unedited_out_5pct": m["outlier_share_5pct_in_S_unedited"],
                "in_S_unedited_out_tol": m["outlier_share_5pct_in_S_unedited_tol"],
                "gtch_out": m["outlier_share_5pct_gt_changed_unedited"],
                "gtch_out_probe": r["probe_heldout"]["outlier_share_5pct_gt_changed_unedited"],
                "in_S_gt_differs": m["in_S_gt_differs_share"], "floater": m["floater_mass"],
                "probe_floater": r["probe_heldout"]["floater_mass"],
                "psnr_heldout": m["psnr_mean"], "probe_views": r["probe_heldout"]["views"],
                "cube_opaque_rows": r["cube_rows"]["opaque_rows"],
                "seeds": (r.get("seeds") or {}).get("seeds"), "U_mean_on_mask": st.get("U_mean_on_mask"),
                "locked_rows": ((r.get("config") or {}).get("lockout") or {}).get("locked_rows"),
                "dhat_cube_cm": st.get("dhat_cube_median_err_cm"),
                "pass": None if "pass" not in r else all(r["pass"].values())}
    table = {"original": row(base_res), **{arm: row(r, r["fit"]) for arm, r in arms.items()}}
    dump(os.path.join(out, "comparison.json"), {"gt_cube_opaque_rows": gt_cube["opaque_rows"], "rows": table,
                                                "pass_per_arm": {k: v["pass"] for k, v in arms.items()},
                                                "pass_old_metric": {k: v["pass_old_metric"] for k, v in arms.items()},
                                                "outlier_diag": {"original": base_res["outlier_diag_train_probe"],
                                                                 **{k: v["outlier_diag_train_probe"]
                                                                    for k, v in arms.items()}},
                                                "pass_bars_cm": {k: v["pass_bars_cm"] for k, v in arms.items()},
                                                "k0_cube_trace": {k: v["fit"].get("trace") for k, v in arms.items()}})
    cols = list(next(iter(table.values())).keys())
    w0 = max(len(x) for x in table) + 1

    def cell(v):
        if v is None:
            return "n/a"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
        return str(v)
    widths = [max(len(c), *(len(cell(t[c])) for t in table.values())) for c in cols]
    lines = ["arm".ljust(w0) + " ".join(c.rjust(w) for c, w in zip(cols, widths))]
    lines += [name.ljust(w0) + " ".join(cell(t[c]).rjust(w) for c, w in zip(cols, widths)) for name, t in table.items()]
    log("S1b comparison (cm = median |D-D_gt| at held-out training cameras + held-out probes; cov = edit pixels a "
        "target frame saw; unch_out_5pct / in_S_unedited_out_5pct = old outlier metric, *_tol = fixed one (1 px "
        "shift tolerant, GT kept D0; the pass uses it); old_out_on_disc / tol_out_* = share of the outliers on a D0 "
        "discontinuity / in front / without depth / on label 1 / within 10 px of the edit; gtch_out = outliers vs D_gt "
        "on GT-changed unedited pixels (not in the pass), in_S_gt_differs = share of in-S unedited pixels whose GT "
        "depth differs (left out of in_S_unedited_out_tol); floater as shares, judged "
        "as the excess over the original row; the cube / table bars are max(1 cm, dhat error + 0.5 cm)):\n  "
        + "\n  ".join(lines))

    def crit(r):
        m = r["mean_train_probe"]
        return {"edit_err_le_1cm": m["edit_median_err_cm"] is not None and m["edit_median_err_cm"] <= 1.0,
                "unchanged_outliers_le_3pct": m["outlier_share_5pct_unchanged_tol"] is not None
                and m["outlier_share_5pct_unchanged_tol"] <= 0.03,
                "floater_mass_le_1pct": m["floater_mass"] is not None and m["floater_mass"] <= 0.01}

    passd, worse, coff = {}, {}, None
    if "priors_on" in arms and "priors_off" in arms:              # the first run's pass keys, kept
        on, off = arms["priors_on"], arms["priors_off"]
        con, coff = crit(on), crit(off)
        mo, mf = on["mean_train_probe"], off["mean_train_probe"]
        for key, absm in (("edit_median_err_cm", 0.2), ("outlier_share_5pct_unchanged_tol", 0.005),
                          ("floater_mass", 0.002)):
            if mo[key] is not None and mf[key] is not None:
                worse[key] = bool(mf[key] > 1.25 * mo[key] and mf[key] - mo[key] > absm)
        off_worse = any(worse.values()) or any(con[kk] and not coff[kk] for kk in con)
        passd = {**{f"priors_on_{kk}": v for kk, v in con.items()}, "priors_off_clearly_worse": off_worse}
    passd["per_arm"] = {arm: r["pass"] for arm, r in arms.items()}
    res = {"step": "S1b synthetic geometry edit", "units_per_m": a.units_per_m, "units_per_m_verified": False,
           "offset_units": a.offset_cm / 100 * a.units_per_m, "cube_side_units": side,
           "table": tinfo, "S": {"voxel": voxel, "voxels": int(S.occ.sum()), "dilate": a.s_dilate},
           "targets": [t["name"] for t in targets], "heldout_train": [c.image_name for c in seen],
           "heldout_every": a.heldout_every, "train_see_edit": len(see_edit),
           "prior_train_cameras": len(prior_cams), "train_prior_fit_cameras": [c.image_name for c in fit_view],
           "heldout_probes": [c.image_name for c in ctx.probe_held], "original_model": base_res,
           "gt_cube_rows": gt_cube, "arms": arm_names, **arms, "depth_targets": depth_info, "comparison": table,
           "s_xyz_mult": a.s1b_s_xyz_mult, "cover_tol": a.cover_tol,
           "unchanged_metric": {"tol_px": a.tol_px, "gt_same_rel": a.gt_same_rel, "disc_rel": a.disc_rel,
                                "diag_a0": a.diag_a0, "pass_uses": "fixed (*_tol)",
                                "old_kept_as": "outlier_share_5pct_unchanged / outlier_share_5pct_in_S_unedited",
                                "gt_changed_unedited": "valid0, not edited, |D_gt - D0| > gt_same_rel D0: scored vs "
                                "D_gt (outlier_share_5pct_gt_changed_unedited*), reported, not in the pass"},
           "pass": passd, "priors_off_worse_by_metric": worse, "priors_off_criteria": coff}
    dump(os.path.join(out, "metrics.json"), res)
    log(f"S1b pass: {json.dumps(passd)}")
    del gt
    torch.cuda.empty_cache()
    return res


# ====================================================================== main
def main():
    dataset, pipe, opt, args = parse_args("VSE smoke S1 / S1b", add_args)
    t0 = time.time()
    steps = [s.strip().lower() for s in args.steps.split(",") if s.strip()]
    bad = set(steps) - {"s1", "s1b"}
    if bad:
        raise SystemExit(f"unknown --steps {sorted(bad)}")
    # canonical order: run_s1b leaves its S masks in the teacher cache, which S1's evaluation must not see
    steps = [s for s in ("s1", "s1b") if s in steps]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    from beags.vse_io import robust_colmap_io
    with robust_colmap_io():           # concurrent jobs share <dataset>/sparse/0/points3D.ply (job 65317674)
        scene, g0 = load_model(dataset, args.iteration, with_labels=False)
    for p in (g0._xyz, g0._features_dc, g0._features_rest, g0._opacity, g0._scaling, g0._rotation):
        p.requires_grad_(False)
    ctx = Ctx(scene=scene, g0=g0, pipe=pipe, opt=opt, args=args, t0=t0, deadline=args.deadline_min * 60,
              extent=float(scene.cameras_extent), it_per_s=None)
    log(f"loaded {g0.get_xyz.shape[0]} Gaussians (iteration {scene.loaded_iter}), extent {ctx.extent:.3f}, "
        f"{time.time() - t0:.1f} s")
    setup(ctx)
    log(f"setup done at {time.time() - t0:.1f} s")
    fits = {"s1": 1, "s1b": len(s1b_arms(args))}
    left = sum(fits[s] for s in steps)
    results = {}
    for s in steps:
        ts = time.time()
        results[s] = (run_s1 if s == "s1" else run_s1b)(ctx, left)
        left -= fits[s]
        log(f"{s} took {time.time() - ts:.0f} s (total {time.time() - t0:.0f} s)")
    summary = {s: r["pass"] for s, r in results.items()}
    summary["total_seconds"] = time.time() - t0
    if torch.cuda.is_available():
        summary["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    log(f"done: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
