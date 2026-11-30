"""Passive reliability ledger (analyst reply 34): per-row accounting of one vse_s1.fit, record ONLY.

Switched by --ledger 1 (vse_s1.add_args; default 0 = byte-identical fit, nothing is created or timed) and written
to --ledger_out/ledger_<fit tag>.pt (+ a small .json summary next to it). The ledger never changes a step, mask,
weight, class decision or RNG draw: every hook is a read, and all of its per-row state lives in g.extras under the
"ldg_" prefix, popped again in finalize() before fit() returns, so state.pt / AnchorState.save bytes are identical
with the flag on (reply 34 correction: s2.save_state keeps every non-vse_lock_ extra).

What is recorded, per row (keyed by a ledger uid; vg_orig_id/born_it alone are NOT unique - every seed and densify
child carries vg_orig_id 0, reply 34 correction):
  1. supervision mass by draw bucket - cumulative blend mass (render_ours vis buffer channel 4: sum alpha*T over
     EVERY covered pixel, gaussian_renderer/ours.py) from the draws of each semantic bucket. Buckets from the drawn
     target dict (see bucket_of): key_K0, key_K1, current (the current key's arcs; FAN-fit arc targets carry group
     "rest"/None and land here too), replay (fan targets reloaded in later fits; the G3 kt0 rides the replay draw
     stack but is credited to key_K0 only, never twice), warp, train (kind "train" with none of the groups above:
     a plain S1/S1b recon fit's ordinary training views - possible because --ledger lives in vse_s1.add_args -
     recorded per step but EXCLUDED from the masked buckets and from edit mass, so a recon fit cannot degenerate
     the ledger E rule; reply 34 defect fix). The per-step buckets are UNMASKED (the vis buffer has no
     per-pixel-masked variant); the six MASKED buckets of the spec (W > 0 pixels only, warp split into
     covered/uncovered) are computed once at fit end with edit_lobe.blend_grad on the FINAL state and multiplied
     by each target's draw count - an end-state approximation, flagged as such in the package. Warp split detail:
     warp_cov is mass over K AND W > 0 pixels - the spec's "accumulate only on W > 0 pixels" wins over its
     verbatim "cov = K px", so K pixels whose W was zeroed (e.g. replay_k_drop) are excluded from warp_cov
     (stated in mass_masked_note too; reply 34 defect fix).
  2. applied update by parameter group - cumulative |delta| actually applied, measured around the whole update
     window (optimizer step + FV7 step scale + s_xyz_mult + fv_anchor_step + trust projection + restore_locked,
     vse_s1.fit :963-:975): xyz (L2, scene units), log-scale (L1 over 3 axes), opacity logit (L1), DC (RGB L1,
     C0 x |d f_dc|), SH-rest (L1); plus steps (int32) = windows in which the row changed in ANY group OR sat
     outside the trust box mid-window (a projection that restores the row exactly to its pre-step value still
     counts as a step, so clamps can never exceed steps and a permanently pinned row stays inside the stability
     stat; reply 34 defect fix. Per-group stepping is per optimizer group, so this is the documented "stepped in
     any group" approximation).
  3. clamp count (int32) - windows in which the trust-box projection changed the row on any axis (violation mask
     computed from the parameters vs the vse_fv0_* refs immediately before the in-place clamp; trust_project itself
     records nothing per row).
  4. net drift - end-to-start |delta| per group, start = the ledger's own fit-start clone (rows born during the fit:
     their birth state, the vse_lock_* refs end_growth wrote). Cross-check net <= cumulative, violations counted.
  5. birth/death - born_it; every prune that flows through AnchorState.prune lands in a side list (uid, iteration,
     reason: opacity/scale split re-computed from the fused standard mask, veto, guard, aniso, external for callers
     that pass no reason - e.g. vse_s3.run_fit's post-fit extent veto, which fires AFTER fit() returned: the ledger
     stays attached to the AnchorState and appends to the already-written package); densify children get fresh uids
     and a parent->child map (clone and split; the split parent's row is deleted, its uid lives on in the map).

Derived at fit end: U/R/E/N classes (edit_lobe.row_classes, read-only, old delta rule with the masked edit mass as
wsum), the ledger E/R rule (edit mass >= 1 px AND normalised net drift above its histogram valley), the at-risk set
(replay mass >= p75 of the >0 rows AND normalised applied update >= p90 of the stepped rows), the old-vs-ledger E/R
confusion, and per-class clamp stability.

Overhead tripwire: each hot ledger section is timed with time.time (CPU dispatch) AND, until the check iteration,
a CUDA event pair - no per-section sync, but the events charge the ledger's OWN kernel time (the per-step clones
and elementwise accumulators) to the ledger instead of letting it drain into the fit's next sync point (reply 34
defect fix: unsynced wall time around async launches measured ~dispatch only and under-reported the share on
GPU-bound fits). At iteration 200, after one sync, share = max(cpu section time, summed event time) / fit time is
compared against 10%: above it the per-step accounting is disabled for the rest of the run ("ledger: disabled at
it 200, overhead X%"), event recording (births/prunes) stays on, and the package is marked partial. CUDA event
recording stops at the check either way.

Memory: ~20 float32/int32 accumulators x N rows as g.extras (~80 MB at 1M rows). With < 2 GB of free GPU memory at
fit start the cumulative totals live on the CPU, keyed by uid, and the extras act as a staging buffer flushed every
10 steps AND before every densify/prune (rows die and are born between flushes otherwise). low_mem ALSO moves the
pre_step snapshot to the CPU and computes the applied deltas there (reply 34 defect fix: the five full-parameter
GPU clones - ~250 MB transient at 1M rows, SH3 - were the dominant per-step allocation exactly on the GPUs that
trigger low_mem; the D2H copies are slower, which the tripwire now measures honestly).

Report CLI (NOT a vse_consolidate subcommand - that file belongs to the G3 consolidation kit and is not editable
for this task, reply 34 correction):

    python gaussian_wrapping/beags/ledger.py report --run <dir> [--out <dir>] [--state <state.pt>]
                                                    [--metrics <metrics json with drop_db rows>]

builds, per ledger file: report.json, per-class histograms (edit mass / applied update / clamp rate, titled
columns), the E/R confusion matrix figure, the per-class clamp-stability table, the forgetting correlation (drop_db
vs at-risk mass inside W>0 over the fan targets, when a metrics file is given or found), and - only with --state on
a CUDA machine with the beags rasterizer - the disagreement and at-risk weight-map renders (loudly skipped
otherwise, never silently).
"""
import argparse
import json
import math
import os
import re
import sys
import time
import traceback

import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GW_DIR = os.path.dirname(BASE_DIR)
for p in (GW_DIR, os.path.dirname(GW_DIR), os.path.join(os.path.dirname(GW_DIR), "submodules")):
    if p not in sys.path:
        sys.path.append(p)

from beags import vse_geom as vg                 # noqa: E402
from beags import edit_lobe as el                # noqa: E402

PREFIX = "ldg_"                                  # every extra this module registers; popped before fit() returns
BUCKETS_STEP = ("key_K0", "key_K1", "current", "replay", "warp", "train")
BUCKETS_MASKED = ("key_K0", "key_K1", "current", "replay", "warp_cov", "warp_unc")
DU = ("xyz", "scale", "opa", "dc", "rest")
PRUNE_REASONS = ("opacity", "scale", "veto", "guard", "aniso", "external")
BUCKET_RULE = ("bucket_of(t): kind=='warp' or group=='warp' -> warp; kind=='key' -> key_K1 iff arc=='K1' else "
               "key_K0 (the G3 kt0 carries group 'replay' but is credited to key_K0 only, reply 34 correction); "
               "group=='replay' -> replay; kind=='train' -> train (a plain S1/S1b recon fit's ordinary training "
               "views: recorded, NEVER edit-supervised - reply 34 defect fix, they must not feed edit_mass / the "
               "ledger E rule); everything else (arc targets with group current/rest/None, the fan fit's untagged "
               "arcs) -> current")


def bucket_of(t):
    """Draw bucket of a fit-target dict (reply 34 group mapping; see BUCKET_RULE)."""
    if t.get("kind") == "warp" or t.get("group") == "warp":
        return "warp"
    if t.get("kind") == "key":
        return "key_K1" if t.get("arc") == "K1" else "key_K0"
    if t.get("group") == "replay":
        return "replay"
    if t.get("kind") == "train":
        return "train"
    return "current"


def hist_valley(x, bins=64, smooth=5):
    """(threshold, how) - the valley of the histogram of log10(x) over x > 0 (the ledger E rule, reply 34):
    smoothed counts, the minimum between the two highest local maxima. Unimodal -> the median ('median_fallback');
    under 16 positive values -> (nan, 'too_few')."""
    x = x[x > 0].float()
    if x.numel() < 16:
        return float("nan"), "too_few"
    lx = torch.log10(x)
    lo, hi = float(lx.min()), float(lx.max()) + 1e-6
    hist = torch.histc(lx, bins=bins, min=lo, max=hi)
    k = torch.ones(1, 1, smooth) / smooth
    sm = torch.nn.functional.conv1d(hist.view(1, 1, -1), k, padding=smooth // 2).view(-1)
    peaks = [i for i in range(1, bins - 1) if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 0]
    if len(peaks) < 2:
        return float(x.median()), "median_fallback"
    a, b = sorted(sorted(peaks, key=lambda i: float(sm[i]), reverse=True)[:2])
    if b - a < 2:
        return float(x.median()), "median_fallback"
    v = a + 1 + int(torch.argmin(sm[a + 1:b]))
    width = (hi - lo) / bins
    return float(10 ** (lo + (v + 0.5) * width)), "valley"


def cam_spec(cam, bucket, name):
    """Minimal serialisable camera (rebuildable with vg.make_camera) for the report's weight-map renders."""
    import numpy as np
    w2c = np.eye(4)
    w2c[:3, :3] = np.asarray(cam.R).T
    w2c[:3, 3] = np.asarray(cam.T)
    return {"name": name, "bucket": bucket, "w2c": w2c.tolist(), "fovx": float(cam.FoVx), "fovy": float(cam.FoVy),
            "W": int(cam.image_width), "H": int(cam.image_height)}


class Ledger:
    """One fit()'s passive reliability ledger (reply 34). Record only - see the module docstring.

    Construction attaches it to the AnchorState (anc._ledger) so AnchorState.prune / trust_project can notify it;
    it stays attached after finalize() so the driver's post-fit extent veto (vse_s3.run_fit, outside fit()) is
    appended to the already-written package."""

    def __init__(self, g, anc, extent, tag, out_dir, n_iters, log=print, max_share=0.10, check_at=200,
                 low_mem=None):
        if not out_dir:
            raise ValueError("--ledger 1 needs --ledger_out DIR (fit() cannot derive <run>/<stage>_fit itself: "
                             "the run dir and stage name live in the driver, reply 34 correction)")
        self.g, self.anc, self.extent, self.tag, self.log = g, anc, float(extent), tag, log
        self.n_iters = int(n_iters)
        self.enabled = True                      # per-step accounting (tripwire can turn it off)
        self.partial = False
        self.disabled_at = None
        self.finalized = False
        self.notes = []
        self.t_acc = 0.0                         # CPU wall seconds spent in ledger sections (dispatch side)
        self.max_share, self.check_at = float(max_share), int(check_at)
        self.overhead_share = None
        self.t_gpu_events = None                 # summed CUDA event seconds of the sections (set at the check)
        self._ev = []                            # (start, end) CUDA event pairs, recorded until the tripwire check
        self._ev_active = torch.cuda.is_available()   # reply 34 defect fix: charge ledger kernels to the ledger
        self._win_viol = None                    # trust-box violation mask of the OPEN update window (defect fix)
        self.draws = {}                          # per target name (independent of stats["target_draws"])
        self.pruned = {"uid": [], "it": [], "reason": []}
        self.births = {"parent_uid": [], "child_uid": [], "kind": [], "it": []}
        os.makedirs(out_dir, exist_ok=True)
        stag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tag)).strip("_") or "fit"
        path = os.path.join(out_dir, f"ledger_{stag}.pt")
        k = 2
        while os.path.exists(path):              # chained fits with one tag: never overwrite
            path = os.path.join(out_dir, f"ledger_{stag}_{k}.pt")
            k += 1
        self.out_path = path
        n = g._xyz.shape[0]
        dev = g._xyz.device
        self.n0 = n
        self.next_uid = n + 1
        g.register_extra(PREFIX + "uid", torch.arange(1, n + 1, device=dev, dtype=torch.int64), "parent")
        for b in BUCKETS_STEP:
            g.register_extra(PREFIX + "mass_" + b, torch.zeros(n, dtype=torch.float32, device=dev), "zero")
        for d in DU:
            g.register_extra(PREFIX + "du_" + d, torch.zeros(n, dtype=torch.float32, device=dev), "zero")
        g.register_extra(PREFIX + "steps", torch.zeros(n, dtype=torch.int32, device=dev), "zero")
        g.register_extra(PREFIX + "clamps", torch.zeros(n, dtype=torch.int32, device=dev), "zero")
        # fit-start clone for the net drift (CPU; lock refs are NOT the fit start on a chained AnchorState)
        self.start = {a: getattr(g, a).detach().float().cpu().clone()
                      for a in ("_xyz", "_scaling", "_opacity", "_features_dc", "_features_rest")}
        self.low_mem = self._auto_low_mem() if low_mem is None else bool(low_mem)
        self.cpu_store = None
        self._since_flush = 0
        if self.low_mem:
            self.cpu_store = {k2: torch.zeros(self.next_uid, dtype=torch.float64)
                              for k2 in self._acc_names()}
            self.notes.append("low_mem: cumulative totals on the CPU, extras flushed every 10 steps and before "
                              "every densify/prune; pre_step snapshot and applied deltas on the CPU too (reply 34 "
                              "defect fix: no full-parameter GPU clones per step)")
        anc._ledger = self                       # prune / trust_project notifications (reply 34)
        self.log(f"ledger: on (tag {tag!r}, {n} rows, out {self.out_path}, low_mem {self.low_mem})")

    # ------------------------------------------------------------------ plumbing
    @staticmethod
    def _auto_low_mem():
        try:
            if torch.cuda.is_available():
                return torch.cuda.mem_get_info()[0] < 2 << 30
        except Exception:
            pass
        return False

    def _acc_names(self):
        return ["mass_" + b for b in BUCKETS_STEP] + ["du_" + d for d in DU] + ["steps", "clamps"]

    def _sect(self):
        """Open a timed ledger section: CPU wall clock always; until the tripwire check a CUDA event too, so the
        GPU kernel time of the ledger's own launches is charged to the ledger and not to the fit's next sync point
        (reply 34 defect fix: unsynced time.time() around async launches measured dispatch only and the tripwire
        under-reported the share on GPU-bound fits)."""
        ev = None
        if self._ev_active:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
        return time.time(), ev

    def _sect_end(self, t0, ev):
        if ev is not None:
            e2 = torch.cuda.Event(enable_timing=True)
            e2.record()
            self._ev.append((ev, e2))
        self.t_acc += time.time() - t0

    def _gpu_seconds(self):
        """Summed CUDA event seconds of the recorded ledger sections; 0.0 without CUDA. The caller synchronizes
        first (maybe_tripwire's one sync)."""
        if not self._ev:
            return 0.0
        return sum(a.elapsed_time(b) for a, b in self._ev) / 1000.0

    def _x(self, name):
        return self.g.extras[PREFIX + name]

    def wants_vis(self):
        """fit() requests the (P, 5) vis buffer only while the per-step accounting is live (same render call,
        one extra no-grad output, reply 34 correction: --vis_gate 0 does NOT already request it)."""
        return self.enabled

    def flush(self):
        """low_mem only: move the staged extras into the CPU store (keyed by uid) and zero them."""
        if not self.low_mem:
            return
        uid = self._x("uid").cpu()
        for name in self._acc_names():
            t = self._x(name)
            if self.cpu_store[name].shape[0] < self.next_uid:
                grown = torch.zeros(self.next_uid, dtype=torch.float64)
                grown[:self.cpu_store[name].shape[0]] = self.cpu_store[name]
                self.cpu_store[name] = grown
            self.cpu_store[name].index_add_(0, uid, t.detach().double().cpu())
            t.zero_()
        self._since_flush = 0

    def _total(self, name):
        """(N,) cumulative value per CURRENT row (extras, or the CPU store after a flush)."""
        if not self.low_mem:
            return self._x(name).detach().float().cpu()
        uid = self._x("uid").cpu()
        return (self.cpu_store[name][uid] + self._x(name).detach().double().cpu()).float()

    # ------------------------------------------------------------------ per-step hooks (fit loop)
    @torch.no_grad()
    def on_draw(self, tgt, vis):
        """Credit the draw's bucket with the vis buffer's blend mass (channel 4). vis None with the accounting
        live is a loud error: the fit asked for it (wants_vis) and the renderer did not deliver."""
        name = tgt["name"] if "name" in tgt else tgt["cam"].image_name   # get() would touch "cam" eagerly
        self.draws[name] = self.draws.get(name, 0) + 1
        if not self.enabled:
            return
        t0, ev = self._sect()
        if vis is None:
            raise RuntimeError("ledger: the fit requested the vis buffer but the render returned none "
                               "(render_ours needs diff_gaussian_rasterization_ours_beags)")
        n = self.g._xyz.shape[0]
        if vis.shape[0] != n:
            raise RuntimeError(f"ledger: vis buffer has {vis.shape[0]} rows, the model {n}")
        self._x("mass_" + bucket_of(tgt)).add_(vis[:, 4].float().to(self.g._xyz.device))
        self._sect_end(t0, ev)

    @torch.no_grad()
    def pre_step(self):
        """Open the applied-update window: clone the per-row parameters BEFORE optimizer_step (the window closes
        after restore_locked, so FV7 scale, s_xyz_mult, fv_anchor_step and trust_project are all inside it).
        low_mem: the snapshot goes straight to the CPU (reply 34 defect fix: the five full-parameter GPU clones,
        ~250 MB transient at 1M rows SH3, were the dominant per-step allocation exactly on the <2 GB-free GPUs
        that trigger low_mem; the D2H copy is slower, which the tripwire times honestly)."""
        self._win_viol = None
        if not self.enabled:
            return None
        t0, ev = self._sect()
        if self.low_mem:
            snap = {a: getattr(self.g, a).detach().to("cpu", copy=True) for a in self.start}
        else:
            snap = {a: getattr(self.g, a).detach().clone() for a in self.start}
        self._sect_end(t0, ev)
        return snap

    @torch.no_grad()
    def post_step(self, snap):
        """Close the window: accumulate |applied delta| per group and the stepped flag. A window in which the row
        sat outside the trust box mid-window counts as a step even when the projection restored it exactly to its
        pre-step value (param_after == param_before): clamps can never exceed steps, so a permanently pinned row
        stays inside the stability stat (reply 34 defect fix)."""
        if snap is None or not self.enabled:
            self._win_viol = None
            return
        t0, ev = self._sect()
        g = self.g
        n = g._xyz.shape[0]
        if snap["_xyz"].shape[0] != n:
            raise RuntimeError(f"ledger: row count changed inside the update window ({snap['_xyz'].shape[0]} -> "
                               f"{n}); densify/prune must stay outside it")
        # low_mem: the snapshot lives on the CPU, so the deltas are computed there and only (N,) results travel
        cur = {a: (getattr(g, a).detach().cpu() if self.low_mem else getattr(g, a).detach()) for a in self.start}
        dxyz = (cur["_xyz"] - snap["_xyz"]).norm(dim=1)
        ds = (cur["_scaling"] - snap["_scaling"]).abs().sum(1)
        dop = (cur["_opacity"] - snap["_opacity"]).abs().reshape(n, -1).sum(1)
        ddc = el.C0SH * (cur["_features_dc"] - snap["_features_dc"]).abs().reshape(n, -1).sum(1)
        dr = (cur["_features_rest"] - snap["_features_rest"]).abs().reshape(n, -1).sum(1)
        dev = self._x("steps").device
        for name, d in zip(DU, (dxyz, ds, dop, ddc, dr)):
            self._x("du_" + name).add_(d.to(dev))
        stepped = (dxyz > 0) | (ds > 0) | (dop > 0) | (ddc > 0) | (dr > 0)
        wv, self._win_viol = self._win_viol, None
        if wv is not None and wv.shape[0] == n:  # clamped-in-this-window rows count as stepped (defect fix)
            stepped = stepped | wv.to(stepped.device)
        self._x("steps").add_(stepped.to(dev).int())
        self._since_flush += 1
        if self.low_mem and self._since_flush >= 10:
            self.flush()
        self._sect_end(t0, ev)

    @torch.no_grad()
    def on_clamp_check(self, anc):
        """Called by AnchorState.trust_project BEFORE its in-place clamps: count the rows outside the box on any
        armed axis (the projection records nothing per row itself, reply 34 correction)."""
        if not self.enabled or not getattr(anc, "_trust", None):
            return
        t0, ev = self._sect()
        g = anc.g
        r, dls, dop, dshr = anc._trust
        viol = torch.zeros(g._xyz.shape[0], dtype=torch.bool, device=g._xyz.device)
        # exactly "the projection WILL change the row": the same maximum/minimum arithmetic trust_project runs,
        # compared bitwise (a strict |p - ref| > r test re-counts rows sitting ON the box: float noise)
        if r > 0:
            p, ref = g._xyz.detach(), anc._x("fv0_xyz")
            viol |= (torch.minimum(torch.maximum(p, ref - r), ref + r) != p).any(1)
        if dls > 0 or dshr > 0:
            p, ref = g._scaling.detach(), anc._x("fv0_scaling")
            q = torch.minimum(p, ref + dls) if dls > 0 else p
            if dshr > 0:
                q = torch.maximum(q, ref - dshr)
            viol |= (q != p).any(1)
        if dop > 0:
            p, ref = g._opacity.detach(), anc._x("fv0_opacity")
            viol |= (torch.minimum(torch.maximum(p, ref - dop), ref + dop) != p).any(1)
        self._x("clamps").add_(viol.int())
        self._win_viol = viol                    # reply 34 defect fix: a clamp restoring the exact pre-step value
        self._sect_end(t0, ev)                   # still counts as a step (post_step ORs this into 'stepped')

    # ------------------------------------------------------------------ structure hooks
    @torch.no_grad()
    def pre_densify(self):
        """low_mem: flush before the split deletes its parent rows (their staged mass would be lost)."""
        if self.low_mem:
            self.flush()

    @torch.no_grad()
    def post_densify(self, it):
        """Children born at iteration `it` carry their parent's uid ('parent' inheritance): record the
        parent->child map (clone AND split; a split's parent row is already gone, its uid lives on here), then
        assign fresh uids. Runs even when the tripwire disabled the per-step accounting (event recording)."""
        born = self.anc.born_it == int(it)
        nb = int(born.sum())
        if nb == 0:
            return
        t0 = time.time()
        uid = self._x("uid")
        parents = uid[born].clone()
        fresh = torch.arange(self.next_uid, self.next_uid + nb, device=uid.device, dtype=torch.int64)
        uid[born] = fresh
        self.next_uid += nb
        self.births["parent_uid"].append(parents.cpu())
        self.births["child_uid"].append(fresh.cpu())
        self.births["kind"].append(self.anc.birth[born].cpu().clone())
        self.births["it"].append(torch.full((nb,), int(it), dtype=torch.int32))
        if self.low_mem:
            for name in self._acc_names():       # grow the store so the fresh uids index into it
                if self.cpu_store[name].shape[0] < self.next_uid:
                    grown = torch.zeros(self.next_uid, dtype=torch.float64)
                    grown[:self.cpu_store[name].shape[0]] = self.cpu_store[name]
                    self.cpu_store[name] = grown
        self.t_acc += time.time() - t0

    @torch.no_grad()
    def on_prune(self, g, final, iteration, reason):
        """Called by AnchorState.prune for the rows it is ABOUT to remove (the single choke point: every prune of
        the fit and the driver's post-fit extent veto flow through it, reply 34 correction). reason 'std' is split
        into opacity/scale by re-computing the two fused conditions; None (external callers) -> 'external'."""
        n = int(final.sum())
        if n == 0:
            return
        t0 = time.time()
        if self.finalized:
            self._post_fit_prune(final, iteration, reason)
            self.t_acc += time.time() - t0
            return
        if self.low_mem:
            self.flush()
        uids = self._x("uid")[final].cpu()
        if reason == "std":
            op = (g.get_opacity.detach()[:, 0] < 0.05)[final].cpu()
            labels = ["opacity" if bool(o) else "scale" for o in op]
        elif reason in ("veto", "guard", "aniso"):
            labels = [reason] * n
        else:
            labels = ["external"] * n
        self.pruned["uid"].append(uids)
        self.pruned["it"].append(torch.full((n,), -1 if iteration is None else int(iteration), dtype=torch.int32))
        self.pruned["reason"].extend(labels)
        self.t_acc += time.time() - t0

    def _post_fit_prune(self, final, iteration, reason):
        """A prune AFTER finalize (vse_s3.run_fit extent veto): append to the written package and re-save."""
        if getattr(self, "live_uid", None) is None or self.package is None:
            self.log("ledger: post-fit prune seen but the package is gone; not recorded")
            return
        f = final.cpu()
        if f.shape[0] != self.live_uid.shape[0]:
            self.log(f"ledger: post-fit prune mask has {f.shape[0]} rows, the ledger tracked "
                     f"{self.live_uid.shape[0]}; not recorded")
            return
        uids = self.live_uid[f]
        self.live_uid = self.live_uid[~f]
        p = self.package["pruned"]
        p["uid"] = torch.cat([p["uid"], uids])
        p["it"] = torch.cat([p["it"], torch.full((uids.numel(),),
                                                 -1 if iteration is None else int(iteration), dtype=torch.int32)])
        p["reason"] = list(p["reason"]) + [reason if reason in PRUNE_REASONS else "external"] * uids.numel()
        self.package["post_fit_pruned"] = int(self.package.get("post_fit_pruned", 0)) + int(uids.numel())
        torch.save(self.package, self.out_path)
        self.log(f"ledger: post-fit prune of {uids.numel()} rows appended -> {self.out_path}")

    # ------------------------------------------------------------------ tripwire
    def maybe_tripwire(self, it, t_start):
        """At iteration check_at: one cuda sync, then compare the ledger's own time share against max_share and
        disable the per-step accounting above it (reply 34: iterations without bookkeeping cannot be measured
        mid-run, so the ledger's sections are timed explicitly and their share is the test). The share is
        max(CPU section wall time, summed CUDA event time of the sections) / fit time: the event pairs charge the
        ledger's async kernel launches (per-step clones + elementwise accumulators) to the ledger itself instead
        of the fit's next sync point (reply 34 defect fix: dispatch-only timing under-reported the share on
        GPU-bound fits). Event recording stops at the check either way."""
        if not self.enabled or it < self.check_at:
            return
        if it != self.check_at:                  # a skipped check iteration must not leak events forever
            if self._ev_active or self._ev:
                self._ev, self._ev_active = [], False
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total = time.time() - t_start
        t_gpu = self._gpu_seconds()
        self.t_gpu_events = t_gpu
        self._ev, self._ev_active = [], False
        self.overhead_share = max(self.t_acc, t_gpu) / max(total, 1e-9)
        if self.overhead_share > self.max_share:
            self.enabled = False
            self.disabled_at = it
            self.partial = True
            self.log(f"ledger: disabled at it {it}, overhead {100 * self.overhead_share:.1f}% "
                     f"(cpu {self.t_acc:.2f} s, gpu events {t_gpu:.2f} s, > {100 * self.max_share:.0f}% of the "
                     f"fit time); partial fields will be saved")

    # ------------------------------------------------------------------ finalize
    def drop_extras(self):
        """Pop every ldg_ extra (MUST happen before fit() returns: the driver's save_state keeps all non-vse_lock_
        extras, and --ledger 1 must leave state.pt byte-identical, reply 34 correction)."""
        g = self.g
        for k in [k2 for k2 in g.extras if k2.startswith(PREFIX)]:
            g.extras.pop(k, None)
            g._extras_default.pop(k, None)

    @torch.no_grad()
    def _masked_masses(self, g, targets, pipe, draws):
        """The spec's six masked buckets on the FINAL state: per unique target one blend_grad pass (per-pixel
        masks are not available from the vis buffer, reply 34 correction), multiplied by the target's draw count.
        Warp targets: one backward gives union (W > 0) and covered mass together; cov = mass over K AND W > 0
        pixels (the spec's 'accumulate only on W > 0 pixels' wins over its verbatim 'cov = K px': K pixels whose
        W was zeroed, e.g. replay_k_drop, are excluded - reply 34 defect fix, stated in mass_masked_note);
        unc = union - cov. train-kind targets are skipped entirely (recon views, never edit-supervised).
        Returns (dict bucket -> (N,) cpu float32, {replay target name: (N,) cpu}, notes)."""
        n = g._xyz.shape[0]
        out = {b: torch.zeros(n, dtype=torch.float32) for b in BUCKETS_MASKED}
        per_replay, notes, seen = {}, [], set()
        for t in targets:
            name = t.get("name", t["cam"].image_name)
            if name in seen:
                continue
            seen.add(name)
            d = float(draws.get(name, 0))
            if d <= 0:
                continue
            b = bucket_of(t)
            if b == "train":                     # reply 34 defect fix: a recon fit's ordinary training views are
                continue                         # recorded in mass_step['train'] only - never masked / edit mass
            try:
                if b == "warp":
                    if t.get("K") is None:
                        raise ValueError(f"warp target {name!r} has no covered mask K")
                    K = vg._sq(t["K"]).float()
                    union = (vg._sq(t["W"]) > 0).float() if t.get("W") is not None else K
                    mu, mc = el.blend_grad(t["cam"], g, pipe, union, res=K)
                    out["warp_cov"] += d * mc.float().cpu()
                    out["warp_unc"] += d * (mu - mc).clamp_min(0).float().cpu()
                else:
                    m = el.edit_mask(t).float()
                    mass, _ = el.blend_grad(t["cam"], g, pipe, m)
                    out[b] += d * mass.float().cpu()
                    if b == "replay":
                        per_replay[name] = d * mass.float().cpu()
            except Exception:
                notes.append(f"masked mass failed on {name!r}: {traceback.format_exc(limit=1).strip()}")
                self.log(f"ledger: masked-mass pass FAILED on {name!r} (partial):\n{traceback.format_exc()}")
        return out, per_replay, notes

    @torch.no_grad()
    def finalize(self, g, anc, ctx, targets, pipe, stats):
        """Collect everything, write <out>/ledger_<tag>.pt (+ .json summary), pop the ldg_ extras (always, even on
        a failure inside - the fit must return a clean model), and stay attached for post-fit prunes. Returns a
        small JSON-serialisable summary for the fit's stats line."""
        t0 = time.time()
        self.package = None
        try:
            if self.low_mem:
                self.flush()
            n = g._xyz.shape[0]
            uid = self._x("uid").cpu().clone()
            draws = stats.get("target_draws") or self.draws
            pkg = {"version": 1, "reply": 34, "tag": self.tag, "partial": self.partial,
                   "disabled_at": self.disabled_at, "overhead_share": self.overhead_share,
                   "overhead_cpu_s": self.t_acc, "overhead_gpu_s": self.t_gpu_events,
                   "low_mem": self.low_mem, "iterations": stats.get("iterations"),
                   "n_rows_start": self.n0, "n_rows_end": n, "bucket_rule": BUCKET_RULE,
                   "uid": uid, "born_it": anc.born_it.cpu().clone(),
                   "draws": dict(draws), "notes": list(self.notes)}
            for key in ("vg_orig_id", "vg_lineage_id"):
                pkg[key] = g.extras[key].cpu().clone() if key in g.extras else None
            pkg["mass_step"] = {b: self._total("mass_" + b) for b in BUCKETS_STEP}
            pkg["du"] = {d: self._total("du_" + d) for d in DU}
            pkg["steps"] = self._total("steps").int()
            pkg["clamps"] = self._total("clamps").int()
            pkg["pruned"] = {"uid": torch.cat(self.pruned["uid"]) if self.pruned["uid"] else
                             torch.zeros(0, dtype=torch.int64),
                             "it": torch.cat(self.pruned["it"]) if self.pruned["it"] else
                             torch.zeros(0, dtype=torch.int32),
                             "reason": list(self.pruned["reason"])}
            pkg["births"] = {k: (torch.cat(v) if v else torch.zeros(0, dtype=torch.int64))
                             for k, v in self.births.items()}
            # net drift vs the fit start (rows born in the fit: their birth state = the vse_lock_ refs)
            orig = (uid >= 1) & (uid <= self.n0)
            sidx = (uid[orig] - 1).long()
            refs = {}
            for a in self.start:
                lock_key = "vse_lock_" + {"_xyz": "xyz", "_scaling": "scaling", "_opacity": "opacity",
                                          "_features_dc": "f_dc", "_features_rest": "f_rest"}[a]
                cur = getattr(g, a).detach().float().cpu()
                ref = g.extras[lock_key].detach().float().cpu().clone() if lock_key in g.extras else cur.clone()
                ref[orig] = self.start[a][sidx]
                refs[a] = ref
            cur = {a: getattr(g, a).detach().float().cpu() for a in self.start}
            net = {"xyz": (cur["_xyz"] - refs["_xyz"]).norm(dim=1),
                   "scale": (cur["_scaling"] - refs["_scaling"]).abs().sum(1),
                   "opa": (cur["_opacity"] - refs["_opacity"]).abs().reshape(n, -1).sum(1),
                   "dc": el.C0SH * (cur["_features_dc"] - refs["_features_dc"]).abs().reshape(n, -1).sum(1),
                   "rest": (cur["_features_rest"] - refs["_features_rest"]).abs().reshape(n, -1).sum(1)}
            pkg["net"] = net
            pkg["net_le_cum_violations"] = {d: int((net[d] > pkg["du"][d] * (1 + 1e-4) + 1e-4).sum()) for d in DU}
            s0 = torch.exp(refs["_scaling"]).max(dim=1).values.clamp_min(1e-8)
            pkg["cams"] = [cam_spec(t["cam"], bucket_of(t), t.get("name", t["cam"].image_name))
                           for t in {t.get("name", t["cam"].image_name): t for t in targets}.values()]
            # masked six-bucket masses on the final state (end-state approximation, reply 34 correction)
            masked, per_replay, mnotes = self._masked_masses(g, targets, pipe, draws)
            pkg["mass_masked"] = masked
            pkg["mass_masked_note"] = ("final-state per-row mass x the target's draw count; the exact per-step "
                                       "masked mass is not available from the vis buffer. warp_cov = mass over "
                                       "K AND W>0 pixels (the spec's 'accumulate only on W>0 pixels' wins over "
                                       "its verbatim 'cov = K px'): K pixels whose W was zeroed, e.g. "
                                       "replay_k_drop, are excluded from warp_cov (reply 34 defect fix). "
                                       "train-kind targets are excluded from every masked bucket")
            if any(bucket_of(t) == "train" for t in targets):
                pkg["notes"].append("train-kind targets present: counted in mass_step['train'] only, excluded "
                                    "from the masked buckets and edit mass (reply 34 defect fix)")
            pkg["notes"] += mnotes
            if mnotes:
                pkg["partial"] = self.partial = True
            edit_mass = masked["key_K0"] + masked["key_K1"] + masked["current"] + masked["warp_cov"]
            pkg["edit_mass"] = edit_mass
            # classes: the existing reply-15/23 rule, read-only (edit_lobe.row_classes)
            pkg["cls"], pkg["cls_counts"] = None, None
            g0 = getattr(ctx, "g0", None)
            if g0 is not None and "vg_orig_id" in g.extras:
                try:
                    cls, counts = el.row_classes(g, g0, wsum=edit_mass, min_px=el.MIN_PX)
                    pkg["cls"], pkg["cls_counts"] = cls.cpu(), counts
                except Exception:
                    pkg["notes"].append("row_classes failed: " + traceback.format_exc(limit=1).strip())
                    self.log(f"ledger: row_classes FAILED (partial):\n{traceback.format_exc()}")
                    pkg["partial"] = self.partial = True
            else:
                pkg["notes"].append("row_classes skipped: no ctx.g0 or no vg_orig_id extra")
            # ledger E/R rule: edit mass >= 1 px AND normalised net drift above its histogram valley
            norm_net = net["xyz"] / s0 + net["scale"] + net["opa"] + net["dc"]
            valley, how = hist_valley(norm_net)
            pkg["er_valley"], pkg["er_valley_how"] = valley, how
            pkg["ledger_E"] = (edit_mass >= el.MIN_PX) & (norm_net > (0.0 if math.isnan(valley) else valley))
            # at-risk: replay mass >= p75 (of > 0) AND normalised applied update >= p90 (of stepped rows)
            steps = pkg["steps"]
            norm_du = pkg["du"]["xyz"] / s0 + pkg["du"]["scale"] + pkg["du"]["opa"] + pkg["du"]["dc"]
            rp = masked["replay"]
            p75 = float(torch.quantile(rp[rp > 0].float(), 0.75)) if int((rp > 0).sum()) else float("inf")
            stepped = steps > 0
            p90 = float(torch.quantile(norm_du[stepped].float(), 0.90)) if int(stepped.sum()) else float("inf")
            pkg["at_risk"] = (rp >= p75) & (norm_du >= p90) & (rp > 0)
            pkg["at_risk_replay_p75"], pkg["at_risk_du_p90"] = p75, p90
            pkg["fan_at_risk_w_mass"] = {name: float(m[pkg["at_risk"]].sum()) for name, m in per_replay.items()}
            # old-vs-ledger E/R confusion (over rows the old rule classed E or R)
            pkg["confusion"], pkg["disagree"] = None, None
            if pkg["cls"] is not None:
                old_e = pkg["cls"] == el.E_CLS
                old_r = pkg["cls"] == el.R_CLS
                led_e = pkg["ledger_E"]
                pkg["confusion"] = {"EE": int((old_e & led_e).sum()), "ER": int((old_e & ~led_e).sum()),
                                    "RE": int((old_r & led_e).sum()), "RR": int((old_r & ~led_e).sum())}
                pkg["disagree"] = (old_e ^ led_e) & (old_e | old_r)
            # stability: per class, share of rows clamped in > 50% of their steps (steps counts clamped-only
            # windows too, so clamps <= steps and permanently pinned rows are included - reply 34 defect fix)
            pkg["stability"] = None
            if pkg["cls"] is not None:
                clamps = pkg["clamps"]
                unstable = (steps > 0) & (clamps.float() > 0.5 * steps.float())
                pkg["stability"] = {el.CLASS_NAMES[k]: float(unstable[pkg["cls"] == k].float().mean())
                                    if int((pkg["cls"] == k).sum()) else 0.0 for k in el.CLASS_NAMES}
            self.package = pkg
            self.live_uid = uid.clone()
        finally:
            self.drop_extras()                   # the model must leave fit() clean, whatever happened above
        self.t_acc += time.time() - t0
        self.package["seconds_ledger"] = self.t_acc
        torch.save(self.package, self.out_path)
        summary = {"path": self.out_path, "partial": bool(self.package["partial"]),
                   "disabled_at": self.disabled_at,
                   "overhead_share": None if self.overhead_share is None else round(self.overhead_share, 4),
                   "seconds": round(self.t_acc, 2), "rows": int(self.package["n_rows_end"]),
                   "pruned": int(self.package["pruned"]["uid"].numel()),
                   "births": int(self.package["births"]["child_uid"].numel()),
                   "cls_counts": self.package["cls_counts"], "confusion": self.package["confusion"],
                   "at_risk": int(self.package["at_risk"].sum()),
                   "ledger_E": int(self.package["ledger_E"].sum())}
        with open(os.path.splitext(self.out_path)[0] + ".json", "w") as f:
            json.dump({**summary, "stability": self.package["stability"],
                       "net_le_cum_violations": self.package["net_le_cum_violations"],
                       "notes": self.package["notes"]}, f, indent=1)
        self.finalized = True
        self.log(f"ledger -> {self.out_path} ({json.dumps(summary)})")
        return summary


# ====================================================================== report CLI (package builders, reply 34)
def _find_drop_db(obj, rows):
    """Recursively collect {name, drop_db} dicts from a loaded metrics JSON (layout-tolerant)."""
    if isinstance(obj, dict):
        if "drop_db" in obj and ("name" in obj or "arc" in obj):
            rows.append({"name": obj.get("name", obj.get("arc")), "drop_db": obj["drop_db"]})
        for v in obj.values():
            _find_drop_db(v, rows)
    elif isinstance(obj, list):
        for v in obj:
            _find_drop_db(v, rows)


def _pearson(x, y):
    import numpy as np
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _class_masks(pkg):
    cls = pkg.get("cls")
    if cls is None:
        return {}
    return {el.CLASS_NAMES[k]: cls == k for k in el.CLASS_NAMES}


def report_figures(pkg, out_dir, log=print):
    """Per-class histograms (edit mass, applied update, clamp rate; one titled column each) and the E/R confusion
    figure. CPU only; matplotlib Agg."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    masks = _class_masks(pkg)
    steps = pkg["steps"].float()
    cols = [("edit mass (px, log10)", torch.log10(pkg["edit_mass"].clamp_min(1e-6))),
            ("applied update (du_xyz + du_scale + du_opa + du_dc, log10)",
             torch.log10((pkg["du"]["xyz"] + pkg["du"]["scale"] + pkg["du"]["opa"] + pkg["du"]["dc"])
                         .clamp_min(1e-9))),
            ("clamp rate (clamps / steps)", pkg["clamps"].float() / steps.clamp_min(1))]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (title, vals) in zip(axes, cols):
        if masks:
            for name, m in masks.items():
                if int(m.sum()):
                    ax.hist(vals[m].numpy(), bins=60, histtype="step", label=f"{name} ({int(m.sum())})")
            ax.legend(fontsize=7)
        else:
            ax.hist(vals.numpy(), bins=60, histtype="step", label="all rows")
            ax.legend(fontsize=7)
        ax.set_title(title, fontsize=9)          # every column gets a title (grid rule)
        ax.set_yscale("log")
    fig.suptitle(f"ledger {pkg.get('tag', '')}: per-class histograms", fontsize=11)
    fig.tight_layout()
    p1 = os.path.join(out_dir, "hist_classes.png")
    fig.savefig(p1, dpi=110)
    plt.close(fig)
    paths = [p1]
    conf = pkg.get("confusion")
    if conf is not None:
        fig, ax = plt.subplots(figsize=(4, 3.6))
        m = np.array([[conf["EE"], conf["ER"]], [conf["RE"], conf["RR"]]], dtype=float)
        ax.imshow(np.log10(m + 1), cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(m[i, j]):,}", ha="center", va="center", fontsize=10)
        ax.set_xticks([0, 1], ["ledger E", "ledger R"])
        ax.set_yticks([0, 1], ["old E", "old R"])
        ax.set_title("E/R: old delta rule vs ledger rule", fontsize=10)
        fig.tight_layout()
        p2 = os.path.join(out_dir, "confusion_er.png")
        fig.savefig(p2, dpi=110)
        plt.close(fig)
        paths.append(p2)
    log(f"ledger report figures -> {', '.join(paths)}")
    return paths


def _report_renders(pkg, out_dir, state_path, log=print):
    """Weight-map renders (disagreement rows; at-risk rows at K0 + 3 fan views, heat overlay, titled). Needs a
    save_state .pt with the SAME rows as the ledger's end state, CUDA and the beags rasterizer; otherwise a loud
    skip note is returned instead of images."""
    if not state_path:
        return ["renders skipped: no --state given"]
    if not torch.cuda.is_available():
        return ["renders skipped: no CUDA (the beags rasterizer is GPU-only)"]
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from argparse import Namespace
        from torch import nn
        from scene.gaussian_model import GaussianModel
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        tensors = st["tensors"]
        n = tensors["_xyz"].shape[0]
        if n != int(pkg["n_rows_end"]) - int(pkg.get("post_fit_pruned", 0) or 0) and n != int(pkg["n_rows_end"]):
            return [f"renders skipped: state has {n} rows, the ledger ended with {pkg['n_rows_end']} "
                    f"(+{pkg.get('post_fit_pruned', 0)} post-fit pruned); rows cannot be matched"]
        if n != int(pkg["n_rows_end"]):
            return ["renders skipped: the post-fit extent veto changed the rows after the ledger's end state; "
                    "per-row maps cannot be aligned to this state"]
        deg = int(round(math.sqrt(tensors["_features_rest"].shape[1] + 1))) - 1
        g = GaussianModel(deg, use_mip_filter=True, use_radegs_densification=True,
                          n_gaussian_features=tensors.get("_gaussian_features", torch.zeros(n, 0)).shape[1])
        for a, t in tensors.items():
            setattr(g, a, nn.Parameter(t.cuda().float(), requires_grad=False))
        g.filter_3D = st["filter_3D"].cuda()
        g.active_sh_degree = int(st.get("active_sh_degree", deg))
        pipe = Namespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
        cams = {c["name"]: c for c in pkg["cams"]}
        k0 = [c for c in pkg["cams"] if c["bucket"] == "key_K0"][:1]
        k1 = [c for c in pkg["cams"] if c["bucket"] == "key_K1"][:1]
        fans = [c for c in pkg["cams"] if c["bucket"] == "replay"][:3]
        hull = [c for c in pkg["cams"] if c["bucket"] == "warp"][:2] or fans[-2:]
        jobs = [("at_risk_map.jpg", "at-risk rows (replay p75 x update p90)", pkg["at_risk"], k0 + fans),
                ("disagree_map.jpg", "E/R disagreement rows (old vs ledger rule)",
                 pkg.get("disagree"), k0 + k1 + hull)]
        made = []
        for fname, title, rows, specs in jobs:
            if rows is None or not specs:
                continue
            w = rows.float().cuda()[:, None].repeat(1, 3)
            fig, axes = plt.subplots(1, len(specs), figsize=(4 * len(specs), 3.6), squeeze=False)
            for ax, spec in zip(axes[0], specs):
                cam = vg.make_camera(np.array(spec["w2c"]), spec["fovx"], spec["fovy"], spec["W"], spec["H"],
                                     spec["name"])
                base = vg.render_geom(cam, g, pipe)["rgb"].clamp(0, 1).cpu().numpy()
                heat = vg.render_geom(cam, g, pipe, colors=w)["rgb"][0].cpu().numpy()
                heat = heat / max(heat.max(), 1e-6)
                img = 0.5 * base.mean(0)[None].repeat(3, 0)
                img[0] = np.clip(img[0] + heat, 0, 1)
                ax.imshow(img.transpose(1, 2, 0))
                ax.set_title(f"{spec['name']} ({spec['bucket']})", fontsize=8)
                ax.axis("off")
            fig.suptitle(title, fontsize=11)
            fig.tight_layout()
            p = os.path.join(out_dir, fname)
            fig.savefig(p, dpi=110)
            plt.close(fig)
            made.append(p)
        log(f"ledger report renders -> {made}")
        return made or ["renders skipped: no cameras of the needed buckets in the package"]
    except Exception:
        log(f"ledger report renders FAILED:\n{traceback.format_exc()}")
        return ["renders failed: " + traceback.format_exc(limit=1).strip()]


def build_report(ledger_path, out_dir=None, state_path="", metrics_path="", log=print):
    """One ledger file -> report.json + figures (+ renders when possible). Returns the report dict."""
    pkg = torch.load(ledger_path, map_location="cpu", weights_only=False)
    out_dir = out_dir or os.path.splitext(ledger_path)[0] + "_report"
    os.makedirs(out_dir, exist_ok=True)
    rep = {"ledger": ledger_path, "tag": pkg.get("tag"), "partial": pkg.get("partial"),
           "overhead_share": pkg.get("overhead_share"), "cls_counts": pkg.get("cls_counts"),
           "confusion": pkg.get("confusion"), "stability": pkg.get("stability"),
           "at_risk": int(pkg["at_risk"].sum()), "ledger_E": int(pkg["ledger_E"].sum()),
           "er_valley": pkg.get("er_valley"), "er_valley_how": pkg.get("er_valley_how"),
           "net_le_cum_violations": pkg.get("net_le_cum_violations"),
           "pruned_by_reason": {}, "notes": list(pkg.get("notes", []))}
    for r in pkg["pruned"]["reason"]:
        rep["pruned_by_reason"][r] = rep["pruned_by_reason"].get(r, 0) + 1
    rep["figures"] = report_figures(pkg, out_dir, log=log)
    # forgetting monitor correlation: drop_db (from the run's metrics) vs at-risk mass inside W > 0 per fan target
    rep["forgetting_correlation"] = None
    far = pkg.get("fan_at_risk_w_mass") or {}
    mpaths = [metrics_path] if metrics_path else []
    if not mpaths:
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(ledger_path)))
        for root, _, files in os.walk(run_dir):
            mpaths += [os.path.join(root, f) for f in files if f.startswith("metrics") and f.endswith(".json")]
    rows = []
    for mp in mpaths:
        try:
            _find_drop_db(json.load(open(mp)), rows)
        except Exception:
            pass
    if rows and far:
        drops = {r["name"]: float(r["drop_db"]) for r in rows if r.get("name") is not None
                 and r.get("drop_db") is not None}
        common = sorted(set(drops) & set(far))
        if len(common) >= 3:
            rep["forgetting_correlation"] = {"n": len(common),
                                             "pearson": _pearson([drops[c] for c in common],
                                                                 [far[c] for c in common]),
                                             "targets": common}
        else:
            rep["notes"].append(f"forgetting correlation skipped: only {len(common)} fan targets match "
                                f"between the metrics drop_db rows and the ledger")
    elif far:
        rep["notes"].append("forgetting correlation skipped: no metrics file with drop_db rows found "
                            "(pass --metrics)")
    rep["renders"] = _report_renders(pkg, out_dir, state_path, log=log)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    log(f"ledger report -> {os.path.join(out_dir, 'report.json')}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="build the reply-34 report package from written ledger files")
    rp.add_argument("--run", default="", help="run dir to search for ledger_*.pt files (recursively)")
    rp.add_argument("--ledger", nargs="*", default=[], help="explicit ledger .pt files instead of --run")
    rp.add_argument("--out", default="", help="output dir (default: <ledger>_report/ next to each file)")
    rp.add_argument("--state", default="", help="save_state .pt of the fit's end state (enables the weight-map "
                                                "renders; CUDA only)")
    rp.add_argument("--metrics", default="", help="metrics JSON with drop_db rows (default: search the run dir)")
    args = ap.parse_args(argv)
    paths = list(args.ledger)
    if args.run:
        for root, _, files in os.walk(args.run):
            paths += [os.path.join(root, f) for f in files if f.startswith("ledger_") and f.endswith(".pt")]
    if not paths:
        raise SystemExit("no ledger files: pass --run <dir> with ledger_*.pt inside, or --ledger <files>")
    for p in sorted(set(paths)):
        build_report(p, out_dir=args.out or None, state_path=args.state, metrics_path=args.metrics)


if __name__ == "__main__":
    main()
