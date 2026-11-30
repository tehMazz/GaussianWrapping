"""Anchor bookkeeping for a full VSE finetune (all parameters, densify and prune) of a loaded GW model.

VSE plan (docs/vse/VSE_PLAN.md) sections 1-3. A loaded GW model is finetuned with every parameter free, but some
rows are anchored:
  locked_color   colour (f_dc, f_rest) is frozen bit-exact (Q0: the Gaussians the key view K0 defines);
  locked_geom    geometry (xyz, scaling, rotation, opacity, normal-field features) is frozen bit-exact;
  mature         row has a snapshot (xyz, opacity logit, dc, scale) and gets the soft anchor loss L_anc;
  win            window index at which the row became mature (-1: not mature); sets the L_anc weight;
  born_it        iteration at which a densify child was born (-1: original row); newborns get a prune grace.

Birth log (always on, logging only; "vg_" prefix, so vse_s2.save_state / load_state keep it across fits):
  vg_birth       int8 birth type: BIRTH_ORIGINAL 0 (a row of the model when it was built or loaded, or a row of an
                 older state without the log), BIRTH_CLONE 1, BIRTH_SPLIT 2 (densify children), BIRTH_SEED 3
                 (seed-from-depth rows, set by vse_s1.fresh_model / vse_s2.load_state through mark_birth);
  vg_birth_scale (N, 3) float32 activated scales at birth (after the optional --birth_ratio_max clamp); rows of the
                 original model or of an older state: their scales when the log was first registered.
The streak diagnosis (docs/vse/constrained_fit_proposal.md, critique error 1) could only guess clone vs split from
the birth size; this log records it. Shape helpers for the growth arms: log_axis_ratio, clamp_axis_ratio,
AnchorState.aniso_loss / aniso_prune_mask.

Usage (GW env, inside a driver loop):

    from beags.vse_anchor import AnchorState, fix_position_lr, group_visibility
    scene, g = load_model(dataset, 30000, with_labels=False)
    fix_position_lr(g, scene.cameras_extent)       # load_ply leaves spatial_lr_scale = 0 -> xyz lr 0
    g.training_setup(opt)
    anc = AnchorState(g)                            # registers the per-row extras
    anc.lock(q0, color=True, geom=~in_cg & q0)      # Q0 colour; Q0 geometry outside Cg
    ...
    loss = photo + anc.anchor_loss(window)          # L_anc on mature rows
    loss.backward()
    visible = group_visibility(g, radii > 0)       # per group: seen rows + rows with a grad in that group
    anc.optimizer_step(visible)                     # per-group lock masks, then exact restore
    if it % 100 == 0:
        anc.densify(2e-4, extent, it, candidates=free_and_seen)
        anc.prune(anc.standard_prune_mask(0.05, extent), it)
        anc.compute_3D_filter(train_cams + arc_cams + probe_cams, rows=anc.born_it >= 0)

Every per-row tensor lives in g.extras (register_extra, scene/gaussian_model.py:992-1019), so prune_points and
densification_postfix keep it aligned. Inheritance: mature, win, the snapshots and the lock references copy the
parent ("parent"); locked_color and locked_geom are "zero" (plan: children get locked = 0). The densify wrapper never
selects a locked row (colour or geometry), so a locked parent can only gain children through other densifiers
(normal-field densify, clone); those children sit at a new position and are free rows. After densify() every child
gets its own birth values as snapshot and lock reference, and born_it = the current iteration.

Optimizer: the stock per-Gaussian optimizer is SparseGaussianAdam (submodules/diff-gaussian-rasterization_ms,
__init__.py:497-528). Its CUDA kernel adamUpdate (cuda_rasterizer/adam.cu:10-37) leaves rows whose visibility is False
untouched (param, exp_avg, exp_avg_sq), but it takes one visibility mask for all groups. optimizer_step therefore calls
it once per distinct mask (geometry groups, colour groups, the rest; or once per group when the visibility is given
per group, see group_visibility) and hides the other groups' grads, so each locked parameter is exactly frozen with
no Adam-moment drift, and a row that only a 3D loss touches (L_front, L_anc, L_free: xyz/opacity grads) gets no stale
momentum step in its colour or shape. Any other optimizer (torch Adam, gs-atoms RowAdam/ViewAdam) is
stepped as usual and the locked rows of the parameters and of every per-row optimizer state are copied back. Both
paths end with restore_locked(), which copies the lock references into the locked rows as a safety net.
"""
import math

import torch

# Optimizer group name -> GaussianModel attribute, for every per-row parameter the anchor can lock.
ROW_PARAMS = {
    "xyz": "_xyz", "f_dc": "_features_dc", "f_rest": "_features_rest", "opacity": "_opacity",
    "scaling": "_scaling", "rotation": "_rotation", "gaussian_features": "_gaussian_features",
    "occupancy_shift": "_occupancy_shift",
}
# gaussian_features is GW's normal field (used by mesh extraction): it belongs to the geometry.
GEOM_GROUPS = ("xyz", "opacity", "scaling", "rotation", "gaussian_features", "occupancy_shift")
COLOR_GROUPS = ("f_dc", "f_rest")

_P = "vse_"           # prefix of every extra this module registers (except the vg_ birth log)
_GROWTH = "vse_old"   # temporary marker: 1 on rows that existed before a densify, 0 on children
_ANISO = "vse_aniso_logr0"
_KEEP = ("xyz", "lscale", "rot", "lop", "dc", "rest", "s")   # vse_keep_<k>: one fit's start state (--lambda_keep)   # temporary (one fit): log of each row's own hinge ratio at the start of the fit
_FV_REF = "fv0_"      # vse_fv0_<group>: the shared theta0 reference set of the FV study (trust box + graded anchor)
_FV_IMP = "fv_imp"    # vse_fv_imp: (N,) graded-anchor importance I_i in [0, 1] (FV6)
_FV_TRAIN = "fv_train"  # vse_fv_train: (N,) bool hard update gate (FV2); rows outside it get no step at all
_FV_SCALE = "fv_scale"  # vse_fv_scale: (N,) float in [0, 1], FV7 step scale: each row's applied update delta is
                        # multiplied by s_i (continuous contribution weighting, user-requested 2026-11-27 night)

BIRTH = "vg_birth"
BIRTH_SCALE = "vg_birth_scale"
BIRTH_ORIGINAL, BIRTH_CLONE, BIRTH_SPLIT, BIRTH_SEED = 0, 1, 2, 3


def fix_position_lr(g, extent):
    """Set g.spatial_lr_scale = extent (scene.cameras_extent, ~4.95 on kitchen).

    load_ply never sets it (gaussian_model.py:191; only create_from_pcd does, :786-787), so training_setup would give
    xyz lr = position_lr_init * 0 (:1054, :1090-1093). Must run before training_setup.
    """
    if g.optimizer is not None:
        raise RuntimeError("fix_position_lr must run before training_setup (the xyz lr is fixed there)")
    if extent <= 0:
        raise ValueError(f"extent must be > 0, got {extent}")
    g.spatial_lr_scale = float(extent)
    return g.spatial_lr_scale


def _row_params(g):
    """{group name: parameter} for every ROW_PARAMS entry present on g with one row per Gaussian."""
    n = g._xyz.shape[0]
    out = {}
    for name, attr in ROW_PARAMS.items():
        t = getattr(g, attr, None)
        if torch.is_tensor(t) and t.dim() > 0 and t.shape[0] == n:
            out[name] = t
    return out


@torch.no_grad()
def rows_with_grad(g):
    """(N,) bool: rows with a nonzero gradient in any per-row parameter (e.g. from L_anc or 3D losses).

    One mask for all groups: a row that only L_front touches would then also get a (stale-momentum) step in its
    colour and shape under SparseGaussianAdam. Prefer group_visibility, which builds one mask per group."""
    n = g._xyz.shape[0]
    out = torch.zeros(n, dtype=torch.bool, device=g._xyz.device)
    for p in _row_params(g).values():
        if p.grad is not None:
            out |= p.grad.reshape(n, -1).ne(0).any(1)
    return out


@torch.no_grad()
def group_visibility(g, base=None):
    """{optimizer group name: (N,) bool} = base | rows with a nonzero grad in THAT group's parameter.

    base: the stock visibility (radii > 0 of the photometric render; None = no rows). Pass the result to
    AnchorState.optimizer_step: SparseGaussianAdam skips rows outside a group's mask, so a mature row that no camera
    sees still feels L_anc (in xyz, opacity, f_dc only), and a row touched only by a per-centre loss gets no update of
    the groups that loss does not reach. Groups without a grad get the base mask."""
    n = g._xyz.shape[0]
    dev = g._xyz.device
    base = torch.zeros(n, dtype=torch.bool, device=dev) if base is None else base.bool()
    out = {}
    for group in g.optimizer.param_groups:
        p = group["params"][0]
        if p.shape[0] != n:
            continue
        m = base
        if p.grad is not None:
            m = base | p.grad.reshape(n, -1).ne(0).any(1)
        out[group["name"]] = m
    return out


def log_axis_ratio(g, rows=None):
    """(N,) or (len(rows),) log(s1 / s2): largest over middle activated scale, differentiable in g._scaling (no
    render). rows: optional index or bool mask."""
    s = g.get_scaling if rows is None else g.get_scaling[rows]
    top = torch.log(s.clamp_min(1e-30)).topk(2, dim=1).values
    return top[:, 0] - top[:, 1]


@torch.no_grad()
def clamp_axis_ratio(g, rows, ratio_max):
    """Set the largest activated scale of the rows (bool mask) whose s1 / s2 > ratio_max to ratio_max x s2, in place
    on the log-scale parameter (the parameter object and its optimizer state stay; densify children start with zero
    Adam moments, so nothing else needs fixing). Returns the number of rows changed."""
    if ratio_max < 1:
        raise ValueError(f"ratio_max must be >= 1, got {ratio_max}")
    idx = rows.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return 0
    top, arg = g.get_scaling.detach()[idx].topk(2, dim=1)
    bad = top[:, 0] > ratio_max * top[:, 1]
    if not bool(bad.any()):
        return 0
    value = g.scaling_inverse_activation(ratio_max * top[bad, 1]).to(g._scaling.dtype)
    g._scaling.data[idx[bad], arg[bad, 0]] = value
    return int(bad.sum())


class AnchorState:
    """Per-row anchor flags, snapshots and lock references of a GaussianModel, plus masked densify/prune/step.

    FV study (docs/vse/fewview_plan.md) additions, all inert until armed: optimizer_step takes a hard update
    `gate` (rows outside it get no update and no Adam-moment change in any group); begin_trust / trust_project
    clamp xyz, log-scale growth (and, armed via scale_shrink, log-scale shrink) and raw opacity into a box
    around the vse_fv0_* references after each step;
    begin_fv_ref / fv_anchor_step apply a decoupled proximal pull to theta0 outside the Adam path, graded by
    set_fv_importance; set_fv_train stores the FV2 gate mask as a live extra."""

    def __init__(self, g, iteration=-1):
        """Register the extras (all rows free, not mature, born_it = iteration, snapshots = current values).
        An existing set (e.g. after load_extras) is kept. The vg_ birth log is registered when missing (rows
        BIRTH_ORIGINAL, birth scale = current scale), also on a model that already has the vse_ extras."""
        self.g = g
        # --g2_fv_struct: gate-fixed rows (fv_train False) are untouchable by structure changes (densify never
        # selects them, prune never removes them: the locked_geom invariant). Off by default (byte-identical).
        self.fv_struct = False
        # --g2_prune_newborn_only: rows present at fit start (born_it < 0) are never pruned; only rows born in
        # this fit (seeds, densify children: born_it >= 0) may be. Off by default (byte-identical).
        self.prune_newborn_only = False
        # --g2_split_newborn_only: densify SPLIT candidates are limited to rows born in this fit (born_it >= 0:
        # seeds, densify children) - a split never deletes an original row; CLONES of originals stay allowed
        # (a clone never deletes its parent). Off by default (byte-identical).
        self.split_newborn_only = False
        # split PARENTS by birth status, accumulated over every densify of this fit (a split deletes its parent;
        # vse_s3 writes this as the g2_fv "densify_split" line). split_originals must read 0 with the flag on.
        self.densify_split = {"split_originals": 0, "split_newborns": 0}
        # reply 34: the passive reliability ledger, when one is attached (beags/ledger.py sets it). Record only:
        # prune() hands it the rows about to disappear, trust_project() the pre-clamp violation mask. None = the
        # existing behaviour, bit for bit.
        self._ledger = None
        n, dev = g._xyz.shape[0], g._xyz.device
        self._ensure_birth_log()
        if _P + "locked_color" in g.extras:
            return
        g.register_extra(_P + "locked_color", torch.zeros(n, dtype=torch.bool, device=dev), "zero")
        g.register_extra(_P + "locked_geom", torch.zeros(n, dtype=torch.bool, device=dev), "zero")
        g.register_extra(_P + "mature", torch.zeros(n, dtype=torch.bool, device=dev), "parent")
        g.register_extra(_P + "win", torch.full((n,), -1, dtype=torch.int32, device=dev), "parent")
        g.register_extra(_P + "born_it", torch.full((n,), int(iteration), dtype=torch.int32, device=dev), "parent")
        for name, value in self._snapshot_values().items():
            g.register_extra(_P + "snap_" + name, value, "parent")
        for name, p in _row_params(g).items():
            g.register_extra(_P + "lock_" + name, p.detach().clone(), "parent")
        if self._has_filter():
            g.register_extra(_P + "lock_filter_3D", g.filter_3D.detach().clone(), "parent")

    # ------------------------------------------------------------------ accessors
    def _x(self, name):
        return self.g.extras[_P + name]

    @property
    def locked_color(self):
        return self._x("locked_color")

    @property
    def locked_geom(self):
        return self._x("locked_geom")

    @property
    def locked_any(self):
        return self.locked_color | self.locked_geom

    @property
    def mature(self):
        return self._x("mature")

    @property
    def win(self):
        return self._x("win")

    @property
    def born_it(self):
        return self._x("born_it")

    @property
    def birth(self):
        return self.g.extras[BIRTH]

    @property
    def birth_scale(self):
        return self.g.extras[BIRTH_SCALE]

    @torch.no_grad()
    def _ensure_birth_log(self):
        g = self.g
        n, dev = g._xyz.shape[0], g._xyz.device
        if BIRTH not in g.extras:
            g.register_extra(BIRTH, torch.full((n,), BIRTH_ORIGINAL, dtype=torch.int8, device=dev), "zero")
        if BIRTH_SCALE not in g.extras:
            g.register_extra(BIRTH_SCALE, g.get_scaling.detach().float().clone(), "parent")

    @torch.no_grad()
    def mark_birth(self, rows, kind):
        """Rows (bool mask) get birth type `kind` and their current activated scales as birth scale (seed rows)."""
        self.birth[rows] = int(kind)
        self.birth_scale[rows] = self.g.get_scaling.detach()[rows].float()

    def _has_filter(self):
        f = getattr(self.g, "filter_3D", None)
        return torch.is_tensor(f) and f.dim() > 0 and f.shape[0] == self.g._xyz.shape[0]

    @torch.no_grad()
    def _snapshot_values(self):
        """Current snapshot quantities of every row: xyz, opacity logit, dc and the largest activated scale."""
        g = self.g
        return {"xyz": g._xyz.detach().clone(), "opacity": g._opacity.detach().clone(),
                "dc": g._features_dc.detach().clone(), "scale": g.get_scaling.detach().max(dim=1).values.clone()}

    # ------------------------------------------------------------------ state changes
    @torch.no_grad()
    def take_snapshot(self, mask):
        """Overwrite the L_anc snapshot of the rows in mask with their current values."""
        for name, value in self._snapshot_values().items():
            self._x("snap_" + name)[mask] = value[mask]

    @torch.no_grad()
    def make_mature(self, mask, window):
        """Rows in mask that are not mature yet become mature at `window`; their snapshot is taken now (once)."""
        new = mask & ~self.mature
        self.take_snapshot(new)
        self.mature[new] = True
        self.win[new] = int(window)
        return int(new.sum())

    @torch.no_grad()
    def lock(self, mask, color=True, geom=True):
        """Lock the colour and/or geometry of the rows in mask at their current values.

        color / geom: bool (apply to all of mask) or an (N,) bool tensor (applied to mask & it)."""
        n = mask.shape[0]
        sel_c = mask & self._as_mask(color, n)
        sel_g = mask & self._as_mask(geom, n)
        params = _row_params(self.g)
        for name, p in params.items():
            sel = sel_c if name in COLOR_GROUPS else sel_g if name in GEOM_GROUPS else None
            if sel is not None:
                self._x("lock_" + name)[sel] = p.detach()[sel]
        if self._has_filter() and (_P + "lock_filter_3D") in self.g.extras:
            self._x("lock_filter_3D")[sel_g] = self.g.filter_3D[sel_g]
        self.locked_color[sel_c] = True
        self.locked_geom[sel_g] = True

    @torch.no_grad()
    def unlock(self, mask, color=False, geom=False):
        """Release colour and/or geometry of the rows in mask (e.g. Q0 geometry at the final joint fit)."""
        n = mask.shape[0]
        self.locked_color[mask & self._as_mask(color, n)] = False
        self.locked_geom[mask & self._as_mask(geom, n)] = False

    def _as_mask(self, v, n):
        if torch.is_tensor(v):
            return v.to(self.g._xyz.device).bool()
        return torch.full((n,), bool(v), dtype=torch.bool, device=self.g._xyz.device)

    # ------------------------------------------------------------------ locks: restore and check
    @torch.no_grad()
    def restore_locked(self):
        """Copy the lock references into the locked rows (exact; a no-op when nothing moved them)."""
        lc, lg = self.locked_color, self.locked_geom
        for name, p in _row_params(self.g).items():
            rows = lc if name in COLOR_GROUPS else lg if name in GEOM_GROUPS else None
            if rows is not None and rows.any():
                p.data[rows] = self._x("lock_" + name)[rows]

    @torch.no_grad()
    def assert_locked_intact(self):
        """Raise AssertionError unless every locked row equals its lock reference bit for bit."""
        lc, lg = self.locked_color, self.locked_geom
        for name, p in _row_params(self.g).items():
            rows = lc if name in COLOR_GROUPS else lg if name in GEOM_GROUPS else None
            if rows is None or not rows.any():
                continue
            if not torch.equal(p.detach()[rows], self._x("lock_" + name)[rows]):
                bad = (p.detach()[rows] != self._x("lock_" + name)[rows]).reshape(int(rows.sum()), -1).any(1)
                raise AssertionError(f"{int(bad.sum())} locked rows changed in '{name}'")
        if self._has_filter() and (_P + "lock_filter_3D") in self.g.extras and lg.any():
            if not torch.equal(self.g.filter_3D[lg], self._x("lock_filter_3D")[lg]):
                raise AssertionError("filter_3D changed on locked_geom rows")

    @torch.no_grad()
    def compute_3D_filter(self, cameras, rows=None):
        """g.compute_3D_filter(cameras) (gaussian_model.py:722-777), then put back filter_3D of locked_geom rows.

        The filter sets the effective scale and opacity, so a recompute over a new camera set would change locked
        geometry. Pass train + arc + probe cameras: rows no camera sees get the maximum value and blur.
        rows: (N,) bool, only these rows take the new value (e.g. born_it >= 0: the densify children); every other
        row keeps its filter (the original rows keep the train-only filter the teacher D0 was rendered with)."""
        prev = self.g.filter_3D.clone() if rows is not None else None
        self.g.compute_3D_filter(cameras)
        if rows is not None:
            keep = ~rows.bool()
            self.g.filter_3D[keep] = prev[keep]
        lg = self.locked_geom
        if lg.any():
            self.g.filter_3D[lg] = self._x("lock_filter_3D")[lg]

    # ------------------------------------------------------------------ optimizer
    @torch.no_grad()
    def optimizer_step(self, visible, gate=None):
        """One optimizer step that leaves locked parameters bit-exact.

        visible: (N,) bool, the rows to update in every group ((radii > 0) | rows_with_grad(g) | ...), or a dict
        {group name: (N,) bool} from group_visibility (one mask per group; a group missing from it is not stepped).
        The lock masks are ANDed in here, last (VSE plan section 3: beags_finetune.py:216-224 ORs extra rows in
        before the step). gate: optional (N,) bool hard update gate (FV2, set_fv_train): rows with gate False get
        NO update in ANY group and their Adam moments stay bit-identical (SparseGaussianAdam: ANDed into every
        mask, the kernel skips masked-out rows; dense optimizers: their params and per-row state are saved and
        restored around the step, like the locked rows). None = today's behaviour."""
        g, opt = self.g, self.g.optimizer
        n = g._xyz.shape[0]
        masks = visible if isinstance(visible, dict) else None
        if gate is not None:
            assert gate.shape[0] == n and gate.dtype == torch.bool
        if masks is not None:
            for m in masks.values():
                assert m.shape[0] == n and m.dtype == torch.bool
            if gate is not None:
                masks = {k: m & gate for k, m in masks.items()}
            visible = None
        else:
            assert visible.shape[0] == n and visible.dtype == torch.bool
            if gate is not None:
                visible = visible & gate
        lc, lg = self.locked_color, self.locked_geom
        if masks is not None:
            if type(opt).__name__ == "SparseGaussianAdam":
                self._sparse_step_per_group(opt, masks, lc, lg, n)
            else:
                any_vis = torch.zeros(n, dtype=torch.bool, device=g._xyz.device)
                for m in masks.values():
                    any_vis |= m
                # a group missing from the dict is not stepped (the docstring's contract). A dense optimizer
                # steps every group, so the missing groups' rows (params AND per-row moments) are saved and
                # restored around the step - fv_sh freeze_rest pops f_rest from the masks and would otherwise
                # still train under torch/Row/View Adam.
                left_out = [grp for grp in opt.param_groups
                            if grp["params"][0].shape[0] == n and grp.get("name") not in masks]
                saved = self._save_rows(opt, left_out, torch.ones(n, dtype=torch.bool, device=g._xyz.device), n)
                self._dense_step(opt, any_vis, lc, lg, n, type(opt).__name__, gate=gate)
                self._restore_rows(opt, saved, n)
            self.restore_locked()
            return
        kind = type(opt).__name__
        if kind == "SparseGaussianAdam":
            self._sparse_step(opt, visible, lc, lg, n)
        else:
            self._dense_step(opt, visible, lc, lg, n, kind, gate=gate)
        self.restore_locked()

    def _group_mask(self, name, visible, lc, lg):
        if name in GEOM_GROUPS:
            return "geom", visible & ~lg
        if name in COLOR_GROUPS:
            return "color", visible & ~lc
        return "free", visible

    def _sparse_step(self, opt, visible, lc, lg, n):
        """SparseGaussianAdam: one adamUpdate call per distinct mask; the kernel skips masked-out rows."""
        if not (lc.any() or lg.any()):
            opt.step(visible.contiguous(), n)
            return
        parts = {}
        for group in opt.param_groups:
            key, mask = self._group_mask(group["name"], visible, lc, lg)
            parts.setdefault(key, (mask, []))[1].append(group)
        for key, (mask, groups) in parts.items():
            hidden = []
            for group in opt.param_groups:
                if not any(group is g2 for g2 in groups):
                    p = group["params"][0]
                    hidden.append((p, p.grad))
                    p.grad = None               # SparseGaussianAdam.step skips groups without grad
            try:
                opt.step(mask.contiguous(), n)
            finally:
                for p, grad in hidden:
                    p.grad = grad

    def _sparse_step_per_group(self, opt, masks, lc, lg, n):
        """SparseGaussianAdam with one visibility mask per group: one adamUpdate call per group (lock masks ANDed
        in), the other groups' grads hidden. Groups missing from masks are not stepped."""
        for group in opt.param_groups:
            p = group["params"][0]
            if p.grad is None or group["name"] not in masks:
                continue
            _, mask = self._group_mask(group["name"], masks[group["name"]], lc, lg)
            hidden = []
            for other in opt.param_groups:
                if other is not group:
                    q = other["params"][0]
                    hidden.append((q, q.grad))
                    q.grad = None               # SparseGaussianAdam.step skips groups without grad
            try:
                opt.step(mask.contiguous(), n)
            finally:
                for q, grad in hidden:
                    q.grad = grad

    @staticmethod
    @torch.no_grad()
    def _save_rows(opt, groups, rows, n):
        """Save p.data and every per-row optimizer state tensor of `rows` (bool mask) over the given groups, and
        zero those rows' grads. Returns the list _restore_rows takes."""
        saved = []
        if not bool(rows.any()):
            return saved
        for group in groups:
            p = group["params"][0]
            if p.shape[0] != n:
                continue
            if p.grad is not None:
                p.grad[rows] = 0
            state = opt.state.get(p, {})
            rows_state = {k: v[rows].clone() for k, v in state.items()
                          if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n}
            saved.append((p, rows, p.detach()[rows].clone(), rows_state, len(state) == 0))
        return saved

    @staticmethod
    @torch.no_grad()
    def _restore_rows(opt, saved, n):
        """Copy back what _save_rows recorded (params and per-row optimizer state, bit-exact)."""
        for p, rows, value, rows_state, was_empty in saved:
            p.data[rows] = value
            state = opt.state.get(p, {})
            for k, v in state.items():
                if k in rows_state:
                    v[rows] = rows_state[k]
                elif was_empty and torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n and v.is_floating_point():
                    v[rows] = 0                 # lazily created this step: saved rows keep a zero state

    def _dense_step(self, opt, visible, lc, lg, n, kind, gate=None):
        """Any other optimizer: zero the locked rows' grads, step, then copy back the locked rows of the parameter
        and of every per-row optimizer state tensor (exp_avg, exp_avg_sq, gs-atoms row clocks, ...). gate: rows
        with gate False are saved and restored the same way over EVERY per-row group (a dense optimizer ignores
        `visible`, and plain zero-grad would still decay exp_avg)."""
        saved = []
        for group in opt.param_groups:
            name = group.get("name", "")
            rows = lc if name in COLOR_GROUPS else lg if name in GEOM_GROUPS else None
            if rows is None or not rows.any():
                continue
            saved += self._save_rows(opt, [group], rows, n)
        if gate is not None:
            row_groups = [grp for grp in opt.param_groups if grp["params"][0].shape[0] == n]
            saved += self._save_rows(opt, row_groups, ~gate, n)
        if kind in ("RowAdam", "ViewAdam"):
            opt.step(visible)
        else:
            opt.step()
        self._restore_rows(opt, saved, n)

    # ------------------------------------------------------------------ growth (densify) bookkeeping
    @torch.no_grad()
    def begin_growth(self):
        """Mark the current rows; call before any densifier (end_growth then finds the children)."""
        n = self.g._xyz.shape[0]
        self.g.register_extra(_GROWTH, torch.ones(n, dtype=torch.bool, device=self.g._xyz.device), "zero")

    @torch.no_grad()
    def end_growth(self, iteration):
        """Children of the last begin_growth get their own birth values as snapshot, lock reference and birth scale
        (vg_birth_scale) and born_it = iteration. mature and win stay inherited from the parent; locked_color /
        locked_geom are 0 (their "zero" default). Returns the mask."""
        g = self.g
        new = ~g.extras.pop(_GROWTH)
        g._extras_default.pop(_GROWTH, None)
        if new.any():
            self.take_snapshot(new)
            self.born_it[new] = int(iteration)
            self.birth_scale[new] = g.get_scaling.detach()[new].float()
            for name, p in _row_params(g).items():
                self._x("lock_" + name)[new] = p.detach()[new]
            if self._has_filter() and (_P + "lock_filter_3D") in g.extras:
                self._x("lock_filter_3D")[new] = g.filter_3D[new]
            # FV refs: newborns are measured from their birth state (trust box) and anchored at weight 0
            for name, p in _row_params(g).items():
                key = _P + _FV_REF + name
                if key in g.extras:
                    g.extras[key][new] = p.detach()[new]
            if _P + _FV_IMP in g.extras:
                g.extras[_P + _FV_IMP][new] = 0.0
            if _P + _FV_SCALE in g.extras:
                g.extras[_P + _FV_SCALE][new] = 1.0   # newborns take full steps (they must fit the new content)
        return new

    @torch.no_grad()
    def densify(self, max_grad, extent, iteration, candidates=None, abs_top_frac=None, budget=None,
                use_abs_grad=True, clone_opacity=0.05, birth_ratio_max=0.0):
        """Clone + split (densify_and_{clone,split}_radegs, gaussian_model.py:2157, :2091) that never touches a
        locked row (locked_color or locked_geom: split would delete a Q0 row whose colour is hard-locked). No prune
        here (use prune()). Returns {"clone", "split", "new", "clamped"} counts.

        max_grad      view-space grad threshold (train.py default 2e-4); None = abs-grad selection only.
        candidates    (N,) bool: rows allowed to densify (plan: free/mature rows seen in the current accepted frames).
        abs_top_frac  select the top fraction of allowed rows by abs-grad (plan: 0.01); default: the share of
                      allowed rows above max_grad, as densify_and_prune_radegs (:2229-2233) but over allowed rows.
        budget        global row cap (plan: 1.3 x P), applied as headroom like the radegs pair (:2235-2243).
        clone_opacity opacity of clone children (plan: 0.05; None keeps the parent's).
        birth_ratio_max  > 0: every child (clone or split) whose s1 / s2 > this gets s1 = this x s2 (needle cap at
                      birth, clamp_axis_ratio; split keeps the parent's axis ratio, so a long parent otherwise makes a
                      row of long children). 0 = off (the children are exactly GW's).

        Birth log: clone children are the rows clone appends (split never selects them: clone takes max scale <=
        percent_dense x extent, split > it, and split only deletes its own parents), so they are marked BIRTH_CLONE
        right after clone; every other child is a split child (BIRTH_SPLIT).

        Locked and non-candidate rows get NaN grads: NaN >= thr is False both for the padded grads of split and for
        torch.norm in clone (-inf would not work there: its norm is +inf), so even a zero threshold cannot select
        them, and split never deletes a locked parent. With fv_struct on and an FV gate set (--g2_fv_struct),
        gate-fixed rows (fv_train False) join the locked set here: never selected, never split away, bit-identical
        through the call. With split_newborn_only on (--g2_split_newborn_only), original rows (born_it < 0) get the
        same NaN treatment for the SPLIT pass only, after clone ran on the unmasked grads: they are never split
        away, while clones of them stay allowed. densify_split accumulates the split parents by birth status."""
        g = self.g
        if not g.use_radegs_densification:
            raise RuntimeError("densify needs a GaussianModel built with use_radegs_densification=True")
        if max_grad is None and abs_top_frac is None:
            raise ValueError("give max_grad, abs_top_frac or both")
        p0 = g._xyz.shape[0]
        lc, lg = self.locked_color.clone(), self.locked_geom.clone()
        locked = lc | lg
        if self.fv_struct and self.fv_train is not None:    # --g2_fv_struct: gate-fixed rows are structure-fixed
            locked = locked | ~self.fv_train
        allowed = ~locked if candidates is None else (~locked & candidates.bool())
        grads = g.xyz_gradient_accum / g.denom
        grads[grads.isnan()] = 0.0
        grads_abs = g.xyz_gradient_accum_abs / g.denom
        grads_abs[grads_abs.isnan()] = 0.0
        if birth_ratio_max and birth_ratio_max < 1:
            raise ValueError(f"birth_ratio_max must be 0 (off) or >= 1, got {birth_ratio_max}")
        if not allowed.any():
            return {"clone": 0, "split": 0, "new": 0, "clamped": 0}
        g_norm = torch.norm(grads[allowed], dim=-1)
        if abs_top_frac is not None:
            ratio = torch.tensor(float(abs_top_frac), device=grads.device)
        else:
            ratio = (g_norm >= max_grad).float().mean()
        q = torch.quantile(grads_abs[allowed].reshape(-1), (1 - ratio).clamp(0, 1))
        thr = float("inf") if (max_grad is None or abs_top_frac is not None) else float(max_grad)
        grads[~allowed] = float("nan")
        grads_abs[~allowed] = float("nan")

        def lock_rows(name, c, gm):
            return c if name in COLOR_GROUPS else gm if name in GEOM_GROUPS else None

        before = {name: p.detach()[lock_rows(name, lc, lg)].clone() for name, p in _row_params(g).items()
                  if lock_rows(name, lc, lg) is not None}
        n_lc, n_lg = int(lc.sum()), int(lg.sum())
        # temporary "parent" copy of the lock flags: tells whether any child descends from a locked row
        g.register_extra(_P + "parent_locked", locked.clone(), "parent")
        # birth status at call time, as temporary "zero" extras (children get False): split deletes its parents,
        # so the drop in each marker's count = split parents of that status (densify_split stats)
        was_orig = self.born_it < 0
        g.register_extra(_P + "split_was_orig", was_orig.clone(), "zero")
        g.register_extra(_P + "split_was_newborn", (~was_orig).clone(), "zero")
        self.begin_growth()
        clamped = 0
        try:
            headroom = None if budget is None else max(int(budget) - p0, 0)
            g.densify_and_clone_radegs(grads, thr, grads_abs, q, extent, use_abs_grad=use_abs_grad,
                                       budget_headroom=headroom)
            p_clone = g._xyz.shape[0]
            if clone_opacity is not None and p_clone > p0:
                value = torch.full((p_clone - p0, 1), float(clone_opacity), device=g._xyz.device)
                g._opacity.data[p0:p_clone] = g.inverse_opacity_activation(value)
            self.birth[p0:p_clone] = BIRTH_CLONE          # "zero" default: the clone children are 0 until here
            if self.split_newborn_only:
                # --g2_split_newborn_only: originals (born_it < 0) leave the SPLIT candidate set only now, AFTER
                # clone ran on the unmasked grads (clones of originals stay allowed; a split deletes its parent,
                # so an original must never be selected). NaN is the same not-selectable value the locked rows get.
                grads[was_orig] = float("nan")
                grads_abs[was_orig] = float("nan")
            headroom = None if budget is None else max(int(budget) - p_clone, 0)
            g.densify_and_split_radegs(grads, thr, grads_abs, q, extent, use_abs_grad=use_abs_grad,
                                       budget_headroom=headroom)
            children = ~g.extras[_GROWTH]
            self.birth[children & (self.birth != BIRTH_CLONE)] = BIRTH_SPLIT
            if birth_ratio_max:                            # before end_growth: snapshot / lock ref / birth scale
                clamped = clamp_axis_ratio(g, children, float(birth_ratio_max))
        finally:
            new = self.end_growth(iteration)
            parent_locked = g.extras.pop(_P + "parent_locked")
            g._extras_default.pop(_P + "parent_locked", None)
            orig_left = g.extras.pop(_P + "split_was_orig")
            newborn_left = g.extras.pop(_P + "split_was_newborn")
            for mk in ("split_was_orig", "split_was_newborn"):
                g._extras_default.pop(_P + mk, None)
        p_end = g._xyz.shape[0]

        # Split parents by birth status (only split deletes rows here; children carry False in both markers)
        split_orig = int(was_orig.sum()) - int(orig_left.sum())
        split_newb = int((~was_orig).sum()) - int(newborn_left.sum())
        self.densify_split["split_originals"] += split_orig
        self.densify_split["split_newborns"] += split_newb
        if self.split_newborn_only:
            assert split_orig == 0, f"densify split deleted {split_orig} original rows with split_newborn_only on"

        # Locked rows were never selected: no child of theirs, same counts, same relative order, bit-identical values.
        assert not bool((parent_locked & new).any()), "densify selected a locked row"
        lc_after, lg_after = self.locked_color, self.locked_geom
        assert int(lc_after.sum()) == n_lc, f"densify changed the colour-locked count {n_lc} -> {int(lc_after.sum())}"
        assert int(lg_after.sum()) == n_lg, f"densify changed the geometry-locked count {n_lg} -> {int(lg_after.sum())}"
        for name, p in _row_params(g).items():
            if name in before:
                rows = lock_rows(name, lc_after, lg_after)
                assert torch.equal(p.detach()[rows], before[name]), f"densify changed locked rows in '{name}'"
        self.assert_locked_intact()
        return {"clone": p_clone - p0, "split": p_end - p_clone, "new": int(new.sum()), "clamped": clamped}

    # ------------------------------------------------------------------ prune
    @torch.no_grad()
    def standard_prune_mask(self, min_opacity=0.05, extent=None, max_scale_frac=0.1):
        """GW's prune rule (gaussian_model.py:2249-2260): opacity < min_opacity, or max scale > frac x extent."""
        g = self.g
        mask = (g.get_opacity < min_opacity).squeeze(-1)
        if extent is not None:
            mask |= g.get_scaling.max(dim=1).values > max_scale_frac * extent
        return mask

    @torch.no_grad()
    def prune(self, mask, iteration=None, newborn_grace=200, protect_color=True, reason=None):
        """prune_points(mask) restricted to free rows. Locked_geom rows are never pruned; locked_color rows neither
        unless protect_color=False; children younger than newborn_grace iterations are spared. With fv_struct on
        and an FV gate set (--g2_fv_struct), gate-fixed rows (fv_train False) are never pruned; with
        prune_newborn_only on (--g2_prune_newborn_only), rows present at fit start (born_it < 0) are never pruned.
        reason (reply 34, record only): a label for the attached ledger's pruned-rows side list ('std' is split
        into opacity/scale there, 'veto'/'guard'/'aniso' pass through, None - e.g. vse_s3's post-fit extent veto -
        is recorded as 'external'); without a ledger it is ignored, so every existing caller is bit-identical.
        Returns the count."""
        protected = self.locked_geom | (self.locked_color if protect_color else torch.zeros_like(mask))
        if self.fv_struct and self.fv_train is not None:
            protected = protected | ~self.fv_train
        if self.prune_newborn_only:
            protected = protected | (self.born_it < 0)
        if iteration is not None and newborn_grace > 0:
            born = self.born_it
            protected = protected | ((born >= 0) & (int(iteration) - born < newborn_grace))
        final = mask.bool() & ~protected
        n = int(final.sum())
        if n:
            if self._ledger is not None:         # reply 34: the single choke point every prune flows through -
                self._ledger.on_prune(self.g, final, iteration, reason)   # record BEFORE the rows disappear
            self.g.prune_points(final)
        return n

    # ------------------------------------------------------------------ FV study (docs/vse/fewview_plan.md)
    @torch.no_grad()
    def begin_fv_ref(self):
        """Register vse_fv0_<group> = every per-row parameter's current value ("parent" inheritance;
        end_growth rebases children to their birth state). Idempotent: an existing set is kept."""
        g = self.g
        for name, p in _row_params(g).items():
            key = _P + _FV_REF + name
            if key not in g.extras:
                g.register_extra(key, p.detach().clone(), "parent")

    @torch.no_grad()
    def end_fv_ref(self):
        """Drop every vse_fv0_* reference (fit teardown, once trust box AND graded anchor are done)."""
        g = self.g
        for key in [k for k in g.extras if k.startswith(_P + _FV_REF)]:
            g.extras.pop(key, None)
            g._extras_default.pop(key, None)

    @torch.no_grad()
    def begin_trust(self, xyz_radius, scale_ratio, opa_delta, scale_shrink=0.0):
        """Arm the trust box around the CURRENT state (call at fit start). xyz_radius in scene units
        (caller converts voxels: xyz_voxels * s_voxel_cm/100 * units_per_m); scale_ratio > 1: log-scale
        growth cap log(scale_ratio), shrinking free; opa_delta: raw (pre-activation) opacity +/- bound;
        scale_shrink > 1 (--trust_scale_shrink R): per-axis log-scale floor log(theta0) - log(R), so a row
        may shrink at most by the factor R from its reference (the growth cap is untouched; children are
        measured from their birth state exactly like it). Calls begin_fv_ref(). A value <= 0 disables that
        axis; 0 < scale_ratio <= 1 and 0 < scale_shrink <= 1 raise (they would silently mean NO cap, not
        "cap at that fraction")."""
        if scale_ratio and 0 < scale_ratio <= 1:
            raise ValueError(f"trust scale_ratio must be > 1 (growth cap, e.g. 1.5) or <= 0 (axis off), "
                             f"got {scale_ratio}")
        if scale_shrink and 0 < scale_shrink <= 1:
            raise ValueError(f"trust scale_shrink must be > 1 (shrink cap, e.g. 1.5) or <= 0 (axis off), "
                             f"got {scale_shrink}")
        self.begin_fv_ref()
        self._trust = (float(xyz_radius), math.log(scale_ratio) if scale_ratio and scale_ratio > 1 else 0.0,
                       float(opa_delta), math.log(scale_shrink) if scale_shrink and scale_shrink > 1 else 0.0)

    @torch.no_grad()
    def trust_project(self):
        """Clamp _xyz / _scaling / _opacity of ALL rows into the box around vse_fv0_*. In-place on
        p.data; Adam moments untouched. No-op when not armed. Locked rows: refs equal lock values
        (begin_trust runs at fit start, after lock()), so the clamp never moves them."""
        if not getattr(self, "_trust", None):
            return
        if self._ledger is not None:             # reply 34: clamp count - the projection itself records nothing
            self._ledger.on_clamp_check(self)    # per row, so the violation mask is read BEFORE the in-place clamp
        g = self.g
        r, dls, dop, dshr = self._trust
        if r > 0:
            p, ref = g._xyz, self._x(_FV_REF + "xyz")
            torch.maximum(p.data, ref - r, out=p.data)
            torch.minimum(p.data, ref + r, out=p.data)
        if dls > 0:                              # growth capped, shrinking free (gs-atoms trust.py:52)
            p, ref = g._scaling, self._x(_FV_REF + "scaling")
            torch.minimum(p.data, ref + dls, out=p.data)
        if dshr > 0:                             # --trust_scale_shrink: per-axis floor ref - log(R); growth cap above
            p, ref = g._scaling, self._x(_FV_REF + "scaling")
            torch.maximum(p.data, ref - dshr, out=p.data)
        if dop > 0:
            if getattr(g, "use_unbounded_opacity", False):
                raise RuntimeError("trust box opacity bound assumes sigmoid logits; the model uses "
                                   "use_unbounded_opacity (set --trust_opa_delta 0)")
            p, ref = g._opacity, self._x(_FV_REF + "opacity")
            torch.maximum(p.data, ref - dop, out=p.data)
            torch.minimum(p.data, ref + dop, out=p.data)

    def end_trust(self):
        """Disarm the trust box (the vse_fv0_* refs are shared: end_fv_ref drops them separately)."""
        self._trust = None

    @torch.no_grad()
    def set_fv_importance(self, imp):
        """Register vse_fv_imp (N,) float32 in [0,1], default_for_new "zero" (densify children: 0)."""
        self.g.register_extra(_P + _FV_IMP, imp.to(self.g._xyz.device).float().clamp(0, 1), "zero")

    @property
    def fv_importance(self):
        """The FV6 importance (a live extras view: densify/prune keep it aligned), or None when unset."""
        return self.g.extras.get(_P + _FV_IMP)

    @torch.no_grad()
    def fv_anchor_step(self, lam):
        """Decoupled proximal pull OUTSIDE the Adam path, after optimizer_step:
        p <- p - lr_group * lam * I_i * (p - theta0). Over every per-row optimizer group whose
        parameter has a vse_fv0_ reference; I broadcast as imp.view(N, *[1]*(p.dim()-1)).
        Adam moments are never touched. Requires begin_fv_ref() and set_fv_importance()."""
        g = self.g
        n = g._xyz.shape[0]
        imp = self.fv_importance
        if imp is None:
            raise RuntimeError("fv_anchor_step needs AnchorState.set_fv_importance(I) first "
                               "(--fv_anchor_lambda > 0 without the importance wiring)")
        for group in g.optimizer.param_groups:
            p = group["params"][0]
            if p.shape[0] != n or (_P + _FV_REF + group["name"]) not in g.extras:
                continue
            ref = self._x(_FV_REF + group["name"])
            # group["lr"] is the schedule-adjusted lr fit() set this iteration: that is the eta
            p.data -= group["lr"] * lam * imp.view(n, *([1] * (p.dim() - 1))) * (p.data - ref)

    @torch.no_grad()
    def set_fv_train(self, mask):
        """Register the FV2 hard update gate vse_fv_train (N,) bool, "parent" inheritance (a child of a
        trainable row is trainable). Pass it to optimizer_step as gate= (fit() reads it via fv_train)."""
        self.g.register_extra(_P + _FV_TRAIN, mask.to(self.g._xyz.device).bool(), "parent")

    @property
    def fv_train(self):
        """The FV2 gate mask (a live extras view: densify/prune keep it aligned), or None when unset."""
        return self.g.extras.get(_P + _FV_TRAIN)

    def set_fv_step_scale(self, s):
        """Register the FV7 per-row step scale vse_fv_scale (N,) float in [0, 1]: each optimizer step's applied
        delta is multiplied by s_i (fv_step_pre / fv_step_scale_apply around optimizer_step). Children inherit the
        parent's scale at the surgery sites and newborns from densify get 1.0 (end_growth)."""
        s = s.detach().float().clamp(0.0, 1.0).to(self.g._xyz.device)
        assert s.shape[0] == self.g._xyz.shape[0]
        self.g.register_extra(_P + _FV_SCALE, s, "parent")

    @property
    def fv_step_scale(self):
        """The FV7 step-scale vector (a live extras view), or None when unset."""
        return self.g.extras.get(_P + _FV_SCALE)

    @torch.no_grad()
    def fv_step_pre(self):
        """Pre-step copies of every per-row param group for the FV7 scaled step; None when the scale is unset.
        Call immediately before optimizer_step and hand the result to fv_step_scale_apply right after it."""
        s = self.fv_step_scale
        if s is None:
            return None
        n = self.g._xyz.shape[0]
        return [(grp["params"][0], grp["params"][0].data.clone())
                for grp in self.g.optimizer.param_groups if grp["params"][0].shape[0] == n]

    @torch.no_grad()
    def fv_step_scale_apply(self, pre):
        """p <- pre + s_i (p - pre) per row: scales the step's applied delta by the FV7 weight (continuous
        contribution weighting). Approximation of the EG-2026 WeightedAdam (gs-atoms atoms/weighted_adam.py, the
        exact reference: per-row bias accumulators): here the Adam moments keep their full-step values, only the
        applied delta is scaled. Runs after optimizer_step (and so after restore_locked: locked rows have
        p == pre and the lerp is a no-op on them)."""
        if pre is None:
            return
        s = self.fv_step_scale
        for p, old in pre:
            sv = s.view(s.shape[0], *([1] * (p.data.dim() - 1)))
            p.data.copy_(torch.lerp(old, p.data, sv))

    # ------------------------------------------------------------------ shape trust region (growth arms)
    @torch.no_grad()
    def begin_aniso(self, ratio):
        """Store log r_i = log max(ratio, the row's own s1 / s2 now) per row (call at the start of a fit; "parent"
        inheritance, but aniso_loss gives rows born in the fit, born_it >= 0, log(ratio) instead)."""
        r0 = torch.maximum(log_axis_ratio(self.g).detach(), torch.tensor(math.log(ratio), device=self.g._xyz.device))
        self.g.register_extra(_ANISO, r0, "parent")

    @torch.no_grad()
    def end_aniso(self):
        """Drop the per-fit hinge ratios (they belong to one fit; a later fit takes its own start ratios)."""
        self.g.extras.pop(_ANISO, None)
        self.g._extras_default.pop(_ANISO, None)

    def aniso_loss(self, ratio):
        """L_aniso = mean_i relu(log(s1_i / s2_i) - log r_i) over the free rows (not locked_geom), from the scaling
        parameter only. r_i = ratio for rows born in this fit (born_it >= 0: seeds, densify children); rows that
        existed at the start of the fit keep their own start ratio when larger (begin_aniso): they may not become
        more needle-like than they were, so legitimate edge shapes stay. Needs begin_aniso (else every row uses
        ratio)."""
        g = self.g
        idx = (~self.locked_geom).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return g._scaling.sum() * 0.0
        lr = torch.full((idx.numel(),), math.log(ratio), device=g._xyz.device)
        if _ANISO in g.extras:
            lr = torch.where(self.born_it[idx] >= 0, lr, g.extras[_ANISO][idx])
        return torch.relu(log_axis_ratio(g, idx) - lr).mean()

    @torch.no_grad()
    def begin_keep(self):
        """--lambda_keep: store every row's state at the start of the fit (vse_keep_*; "parent" so prune / densify stay
        aligned, but keep_loss leaves rows born in the fit out). s = the row's largest activated scale (xyz unit)."""
        g = self.g
        vals = {"xyz": g._xyz, "lscale": g._scaling, "rot": torch.nn.functional.normalize(g._rotation, dim=-1),
                "lop": g._opacity, "dc": g._features_dc.flatten(1), "rest": g._features_rest.flatten(1),
                "s": g.get_scaling.max(dim=1).values[:, None]}
        for k in _KEEP:
            g.register_extra(_P + "keep_" + k, vals[k].detach().clone(), "parent")

    @torch.no_grad()
    def end_keep(self):
        for k in _KEEP:
            self.g.extras.pop(_P + "keep_" + k, None)
            self.g._extras_default.pop(_P + "keep_" + k, None)

    def keep_loss(self, norm="l1", eps=1e-3):
        """L_keep = mean over rows present at the fit start (born_it < 0) of the change since then: geometry (rows not
        locked_geom): |x - x0| / s0 (own largest scale), |log s - log s0|, 1 - |<q, q0>| (unit quaternions), |logit o -
        logit o0|; colour (rows not locked_color): |dc - dc0|, |rest - rest0| / sqrt(#coeffs). norm l1: each term
        through the Charbonnier sqrt(d^2 + eps^2) - eps (few large changes are cheaper than many small ones: only the
        rows the edit needs move); l2: d^2. Adam normalises each row's TOTAL gradient, so for a row whose photometric
        gradient is tiny (hidden, weakly touched) this pull dominates and the row stays (the user's 'keep' idea)."""
        g = self.g
        x = lambda k: g.extras[_P + "keep_" + k]
        old = self.born_it < 0
        ge = (old & ~self.locked_geom).nonzero(as_tuple=True)[0]
        co = (old & ~self.locked_color).nonzero(as_tuple=True)[0]
        f = (lambda d: torch.sqrt(d * d + eps * eps) - eps) if norm == "l1" else (lambda d: d * d)
        tot = g._xyz.sum() * 0.0
        n = max(int(old.sum()), 1)
        if ge.numel():
            dx = (g._xyz[ge] - x("xyz")[ge]).norm(dim=-1) / x("s")[ge, 0].clamp_min(1e-8)
            dls = (g._scaling[ge] - x("lscale")[ge]).norm(dim=-1)
            q = torch.nn.functional.normalize(g._rotation[ge], dim=-1)
            drot = 1.0 - (q * x("rot")[ge]).sum(-1).abs()
            dop = (g._opacity[ge] - x("lop")[ge]).abs().sum(-1)
            tot = tot + (f(dx) + f(dls) + f(drot) + f(dop)).sum()
        if co.numel():
            ddc = (g._features_dc[co].flatten(1) - x("dc")[co]).norm(dim=-1)
            r = g._features_rest[co].flatten(1)
            drs = (r - x("rest")[co]).norm(dim=-1) / math.sqrt(max(r.shape[1], 1))
            tot = tot + (f(ddc) + f(drs)).sum()
        return tot / n

    def aniso_prune_mask(self, iteration, ratio, newborn_grace=200):
        """(N,) bool: rows born in this fit (born_it >= 0), at least newborn_grace iterations old, not locked, with
        s1 / s2 > ratio (fit passes 2 x --aniso_ratio). Prune it with prune() before the final prune only, so repair
        iterations follow (X1: a prune without repair cost 3.5 dB)."""
        born = self.born_it
        old = (born >= 0) & (int(iteration) - born >= int(newborn_grace))
        return old & ~self.locked_any & (log_axis_ratio(self.g) > math.log(ratio))

    # ------------------------------------------------------------------ soft anchor
    def anchor_weight(self, window, a0=0.1, a_max=10.0):
        """(N,) a_i = min(a_max, a0 * 2^(window - win_i)) on mature rows, 0 elsewhere (plan section 3)."""
        w = self.win.float()
        a = torch.clamp(a0 * torch.pow(2.0, float(window) - w), max=a_max)
        return torch.where(self.mature & (self.win >= 0), a, torch.zeros_like(a))

    def anchor_loss(self, window, rows=None, extra_rows=None, extra_weight=10.0, lam=0.1, a0=0.1, a_max=10.0):
        """L_anc = lam * mean_i a_i [ |x_i - x_snap|^2 / s_snap^2 + (logit o_i - logit o_snap)^2 + |dc_i - dc_snap|^2 ].

        Over mature rows (intersected with `rows`, e.g. the visible ones), plus `extra_rows` at weight extra_weight
        (plan: Q0 geometry inside Cg, a = 10; take_snapshot them after the key fit). Rows whose geometry is locked
        are left out (they cannot move). Differentiable in xyz, opacity and dc."""
        g = self.g
        a = self.anchor_weight(window, a0, a_max)
        sel = self.mature.clone()
        if rows is not None:
            sel &= rows.bool()
        if extra_rows is not None:
            extra_rows = extra_rows.bool()
            sel |= extra_rows
            a = torch.where(extra_rows, torch.full_like(a, float(extra_weight)), a)
        sel &= ~self.locked_geom
        idx = sel.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return g._xyz.sum() * 0.0
        s = self._x("snap_scale")[idx].clamp_min(1e-8)
        dx = ((g._xyz[idx] - self._x("snap_xyz")[idx]) ** 2).sum(-1) / s ** 2
        do = ((g._opacity[idx] - self._x("snap_opacity")[idx]) ** 2).sum(-1)
        ddc = ((g._features_dc[idx] - self._x("snap_dc")[idx]) ** 2).reshape(idx.numel(), -1).sum(-1)
        return lam * (a[idx] * (dx + do + ddc)).mean()

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        """torch.save every vse_* extra (save_ply writes only labels.pt, gaussian_model.py:1172-1174)."""
        torch.save({k: v.cpu() for k, v in self.g.extras.items() if k.startswith(_P)}, path)

    @classmethod
    def load(cls, g, path):
        """Re-register extras saved by save() on a model with the same rows (e.g. a resumed state.pt)."""
        data = torch.load(path, map_location=g._xyz.device)
        defaults = {"locked_geom": "zero", "locked_color": "zero"}
        for k, v in data.items():
            g.register_extra(k, v, defaults.get(k[len(_P):], "parent"))
        return cls(g)

    def summary(self):
        """Counts for logs."""
        return {"rows": int(self.g._xyz.shape[0]), "locked_color": int(self.locked_color.sum()),
                "locked_geom": int(self.locked_geom.sum()), "mature": int(self.mature.sum()),
                "newborn": int((self.born_it >= 0).sum())}
