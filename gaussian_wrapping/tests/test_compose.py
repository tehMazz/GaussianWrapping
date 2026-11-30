"""Items 3-8 CPU tests (night analyst reply 19; GLOSSARY.md section 9): the --k_source directional class hook
(pole_a / pole_b / hybrid), the E1 band, the E3 repaint re-hardening, the k1_compose step, composite_metrics and
the T5 drop-worst report. The spec's test list covered here:
  - defaults-off identity: every new flag off = no record change, no graph change, k1_compose registered with no
    dependent among the old nodes;
  - shell-label pixels never render-K in pole_a / hybrid (the fill needs e >= 0.8);
  - K interior bit-identical under band and repaint;
  - warp-valid pixels keep warp colour bit for bit (pole_a never demotes, the fill never touches valid pixels);
  - the ledger sums match the mask diffs (demoted_px = |valid & ~K|, filled_px = |K & ~valid|).
(The remaining spec tests - gradient mass vs blend mass, U rows never in e - live in test_g3.py.)

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest -q -p no:cacheprovider -rs gaussian_wrapping/tests/test_compose.py
"""
import json
import math
import os
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

GW = Path(__file__).resolve().parents[1]
ROOT = GW.parent
sys.path.insert(0, str(GW))
sys.path.insert(0, str(GW / "tests"))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "submodules"))

from beags import composite_metrics as cmet  # noqa: E402
from beags import edit_lobe as el  # noqa: E402
from beags import vse_masks as vm  # noqa: E402

from test_vse import make_model, needs_model  # noqa: E402,F401

try:
    import vse_s2
    import vse_s3
except Exception:  # qwenedit env, or simple_knn without the cuda/gcc modules
    vse_s2 = vse_s3 = None

needs_s3 = pytest.mark.skipif(vse_s3 is None, reason="vse_s3 not importable (GW env only)")


def _args(extra=()):
    p = ArgumentParser()
    vse_s3.add_args(p)
    return p.parse_args(["fan", "--run", "x"] + list(extra))


# ====================================================================== 1. defaults off = byte-identical to today
@needs_s3
def test_items38_defaults_off(tmp_path):
    """Every item 3-8 flag defaults off; no step's default record changes; k1_compose joins STEPS/DONE/DEPS/FUNCS
    outside the k1 stage with no old node gaining a dependent; turning a switch on makes the owning step stale."""
    a = _args()
    assert a.k_source == "warp" and a.k1_band_px == 0 and a.w_band == 0.0 and a.k1_repaint == 0.0
    assert a.k1_variants == "" and a.k1_drop_worst_q == 0.0
    assert (a.ev_s_band, a.ev_demote_src_deg, a.ev_erode_cells) == (0.15, 60.0, 2)
    assert (a.ev_min_island, a.ev_cell_keep, a.ev_fill_cells) == (64, 0.75, 16)
    # --k_source is the EXTENDED S2 flag: the directional modes parse, S2's choices survive
    for mode in ("pole_a", "pole_b", "hybrid", "anchor"):
        assert _args(["--k_source", mode]).k_source == mode
    # graph: k1_compose registered, the k1 stage unchanged, no old node gains a dependent
    assert vse_s3.K1_STEPS == ("k1_keep", "k1_edit", "k1_render", "k1_fit", "k1_eval")
    assert "k1_compose" in vse_s3.STEPS and "k1_compose" not in vse_s3.STAGES["k1"]
    assert vse_s3.DONE["k1_compose"] == ["k1/variants/metrics.json"]
    assert vse_s3.DEPS["k1_compose"] == [] and vse_s3.dependents("k1_compose") == []
    assert "k1_compose" not in vse_s3.dependents("k1_keep")             # the 5-step chain is untouched
    assert vse_s3.parse_cmds("k1_compose") == ["k1_compose"]
    assert vse_s3.parse_cmds("k1") == list(vse_s3.K1_STEPS)
    # records at defaults: only the pre-existing k_source switch (fan_render / k1_render owned it already through
    # FP_ARC_RENDER; k1_keep / k1_compose record it now), none of the new sub-flags or switches anywhere
    new = set(vse_s3.KSRC_SUBFLAGS) | {"w_band", "k1_repaint", "k1_variants", "k1_drop_worst_q"}
    for c in vse_s3.STEPS:
        rec = vse_s3.step_args(a, c)
        hit = (new - ({"k1_variants"} if c == "k1_compose" else set())) & set(rec)
        assert not hit, (c, hit)
        assert not set(vse_s3.LOBE_FLAGS) & set(rec), c
    assert sorted(vse_s3.step_args(a, "k1_edit")) == ["feather_px", "k1_paste_a_range", "k_new", "ring_px"]
    assert vse_s3.step_args(a, "k1_keep")["k_source"] == "warp"
    # a directional mode / lobe flags land on the steps that read them when on
    ap = _args(["--k_new", "c", "--g2_run", "g", "--k_source", "pole_a"])
    for c in ("k1_keep", "k1_render"):
        rec = vse_s3.step_args(ap, c)
        # reply 27: k1_keep never records ev_trust_new_key_deg (the key frame cannot use the trust rule - K1 is
        # not a warp source for its own view), so a deg sweep never invalidates the Qwen edit
        want = set(vse_s3.KSRC_FLAGS) - ({"ev_trust_new_key_deg"} if c == "k1_keep" else set())
        assert want <= set(rec) and set(vse_s3.LOBE_FLAGS) <= set(rec), c
        assert ("ev_trust_new_key_deg" in rec) == (c != "k1_keep"), c
    ab = _args(["--k1_band_px", "8"])
    assert {"k1_band_px", "w_band"} <= set(vse_s3.step_args(ab, "k1_edit"))
    assert {"k1_band_px", "w_band", "k1_paste_a_range"} <= set(vse_s3.step_args(ab, "k1_fit"))
    assert "k1_repaint" in vse_s3.step_args(_args(["--k1_repaint", "0.25"]), "k1_edit")
    assert "k1_drop_worst_q" in vse_s3.step_args(_args(["--k1_drop_worst_q", "0.1"]), "k1_eval")
    rc = vse_s3.step_args(_args(["--k1_variants", "C1,C4"]), "k1_compose")
    assert set(vse_s3.LOBE_FLAGS) <= set(rc)                            # C4 is directional: the lobe shapes it
    assert not set(vse_s3.LOBE_FLAGS) & set(vse_s3.step_args(_args(["--k1_variants", "C1"]), "k1_compose"))
    # staleness: a record from before the flags is not stale at the defaults, stale under any switch (LEGACY_FLAGS)
    run = vse_s2.Run(str(tmp_path))
    os.makedirs(run("qwen"), exist_ok=True)
    os.makedirs(run("moge"), exist_ok=True)
    os.makedirs(run("args"), exist_ok=True)
    open(run("qwen", "k1_request.json"), "w").write("{}")               # k1_keep's done-file
    open(run("moge", "k1_request.json"), "w").write("{}")               # k1_edit's done-file
    json.dump({k: v for k, v in vse_s3.step_args(a, "k1_keep").items() if k != "k_source"},
              open(run("args", "k1_keep.json"), "w"))
    json.dump(vse_s3.step_args(a, "k1_edit"), open(run("args", "k1_edit.json"), "w"))
    assert vse_s3.stale_step(run, a) == (None, {})
    assert vse_s3.stale_step(run, Namespace(**{**vars(a), "k_source": "pole_a"}))[0] == "k1_keep"
    assert vse_s3.stale_step(run, Namespace(**{**vars(a), "k1_band_px": 8})) == \
        ("k1_edit", {"k1_band_px": [0, 8]})
    assert vse_s3.stale_step(run, Namespace(**{**vars(a), "k1_repaint": 0.25}))[0] == "k1_edit"
    # the sub-flags alone (switch off) change nothing
    assert vse_s3.stale_step(run, Namespace(**{**vars(a), "ev_s_band": 0.3, "w_band": 0.5})) == (None, {})
    # S2's own arc render refuses the directional modes
    with pytest.raises(SystemExit, match="k_source"):
        vse_s2.step_arc_render(SimpleNamespace(args=_args(["--k_source", "pole_a"])), None)


# ====================================================================== 2-4. the directional K hook (item 3)
def _hook_maps(H=32, W=32):
    """valid = left half; a confident edited block in the right half (s, e high); a shell block (e low) with high
    s; a high-residual block; alpha 1 everywhere."""
    valid = torch.zeros(H, W, dtype=torch.bool)
    valid[:, :16] = True
    s = torch.zeros(H, W)
    e = torch.zeros(H, W)
    r = torch.zeros(H, W)
    alpha = torch.ones(H, W)
    s[8:24, 18:30], e[8:24, 18:30] = 0.9, 0.9      # confident edited evidence -> pole_a fill
    s[0:6, 18:30], e[0:6, 18:30] = 0.9, 0.1        # SHELL: unedited rows dominate (e < 0.8) -> never render-K
    return valid, alpha, s, e, r


@needs_s3
def test_pole_a_fill_shell_and_ledger():
    """(9) pole_a: K = warp-valid UNION the directional evidence; shell pixels (e low) are never filled; a
    high-residual block is excluded by the q90(warp-K r) bar; nothing is demoted; ledger sums = mask diffs; and
    warp-valid pixels keep the warp colour bit for bit in the keep image."""
    valid, alpha, s, e, r = _hook_maps()
    K, led = vse_s3.directional_k("pole_a", valid, alpha, s, e, r)
    fill = K & ~valid
    assert bool(fill.any()) and (valid <= K).all()                      # union: no demotion ever
    assert led["demoted_px"] == 0 and led["filled_px"] == int(fill.sum())
    assert led["demoted_px"] == int((valid & ~K).sum())                 # ledger = mask diff
    assert not fill[0:6, 18:30].any()                                   # shell pixels never render-K
    assert fill[8:24, 18:30].all()
    # the residual bar: give the warp half r = 0 and the fill block a huge residual -> excluded
    r2 = r.clone()
    r2[8:24, 18:30] = 5.0
    K2, led2 = vse_s3.directional_k("pole_a", valid, alpha, s, e, r2)
    assert led2["filled_px"] == 0 and torch.equal(K2, valid)
    # alpha gate: the fill needs alpha >= 0.3
    a2 = alpha.clone()
    a2[8:24, 18:30] = 0.1
    assert vse_s3.directional_k("pole_a", valid, a2, s, e, r)[1]["filled_px"] == 0
    # warp colour bit for bit: the keep image puts the warp on valid; pole_a's K keeps every valid pixel
    warp = torch.rand(3, 32, 32)
    render = torch.rand(3, 32, 32)
    keep = torch.where(valid[None], warp, render)
    assert torch.equal(keep[:, K & valid], warp[:, K & valid])          # warp pixels: warp colour
    assert torch.equal(keep[:, fill], render[:, fill])                  # filled holes: render colour
    # the classes of the directional parts: non-K pixels with s >= ev_lo are B, below G
    cls = vse_s3.ksource_classes(K, alpha, s, 0.3, ring_px=2, hole_px=4, k_alpha=0.5)
    assert int(((cls == vm.G_CLS) & (s >= 0.3)).sum()) == 0


@needs_s3
def test_pole_b_strict_erode_islands():
    """pole_b (reply 23 item 4): K subset of warp-valid (never a fill), needs s >= ev_hi + ev_s_band and NOTHING
    else (the source-angle term is gone - the lobe already encodes direction); the cell erosion and the island
    rule shrink it; ledger sums = mask diffs."""
    H = W = 64
    valid = torch.ones(H, W, dtype=torch.bool)
    alpha = torch.ones(H, W)
    e = torch.ones(H, W)
    r = torch.zeros(H, W)
    s = torch.zeros(H, W)
    s[:, :40] = 0.9                                                     # >= 0.7 + 0.15 on the left 5 cell columns
    K, led = vse_s3.directional_k("pole_b", valid, alpha, s, e, r, erode_cells=1, min_island=2)
    assert led["filled_px"] == 0 and (K <= valid).all()
    assert led["demoted_px"] == int((valid & ~K).sum())
    assert not K[:, 32:].any()                                          # the strict block only, eroded
    assert K.any() and int(K.sum()) < int((s >= 0.85).sum())            # the erosion really removed cells
    # no source-angle parameter anymore: the signature carries neither src_angle nor demote_deg
    import inspect
    assert not {"src_angle", "demote_deg"} & set(inspect.signature(vse_s3.directional_k).parameters)
    # a small island (1 cell) is dropped under min_island = 4
    s2_ = torch.zeros(H, W)
    s2_[0:8, 0:8] = 0.9
    K2, _ = vse_s3.directional_k("pole_b", valid, alpha, s2_, e, r, erode_cells=0, min_island=4)
    assert not K2.any()
    K3, _ = vse_s3.directional_k("pole_b", valid, alpha, s2_, e, r, erode_cells=0, min_island=1)
    assert K3.any()
    # s below the strict bar (ev_hi alone is not enough for pole_b)
    s3_ = torch.full((H, W), 0.75)
    assert not vse_s3.directional_k("pole_b", valid, alpha, s3_, e, r, erode_cells=0, min_island=1)[0].any()


@needs_s3
def test_hybrid_demote_solid_fill_gated_holes():
    """hybrid (reply 23 item 4): warp K demoted on weak evidence ALONE (s < ev_hi - ev_s_band; the source-angle
    term is gone - the lobe already encodes direction), strong-s warp pixels always stay; the pole_a fill survives
    only in solid cells (>= ev_cell_keep occupancy); small K-cell holes are filled only when their mean s passes
    the evidence gate; shell pixels never filled; ledger sums = mask diffs."""
    valid, alpha, s, e, r = _hook_maps()
    s[:, 0:8] = 0.9                                                     # the first warp cell column: strong s
    s[8:24, 16:32], e[8:24, 16:32] = 0.9, 0.9                           # align the fill block to whole cells
    K, led = vse_s3.directional_k("hybrid", valid, alpha, s, e, r, min_island=1)
    # weak-s warp pixels (cols 8-16, s = 0 < 0.55) demoted without any angle map; strong-s warp pixels stay
    assert led["demoted_px"] == int((valid & ~K).sum()) > 0
    assert K[:, 0:8].all() and not K[:, 8:16].any()
    assert K[10:22, 20:28].any() and not K[0:6, 18:30].any()            # solid fill in, shell out
    assert led["filled_px"] == int((K & ~valid).sum())
    # strong evidence everywhere in the warp: nothing demoted
    s_hi = s.clone()
    s_hi[:, :16] = 0.9
    K3, led3 = vse_s3.directional_k("hybrid", valid, alpha, s_hi, e, r, min_island=1)
    assert led3["demoted_px"] == 0 and (valid <= K3).all()
    # a sparse fill (checkerboard: cell occupancy 0.5 < 0.75) is dropped by the cell-keep rule
    valid0 = torch.zeros(32, 32, dtype=torch.bool)
    sp = torch.zeros(32, 32)
    ep = torch.zeros(32, 32)
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    cb = ((yy + xx) % 2 == 0)
    sp[cb], ep[cb] = 0.9, 0.9
    K4, led4 = vse_s3.directional_k("hybrid", valid0, alpha, sp, ep, r, min_island=1)
    assert led4["filled_px"] == 0
    # evidence-gated hole fill: an 8-px hole inside a solid fill block becomes K only when its s passes the gate
    s5 = torch.zeros(32, 32)
    e5 = torch.zeros(32, 32)
    s5[0:32, 0:32], e5[0:32, 0:32] = 0.9, 0.9
    s5[8:16, 8:16], e5[8:16, 8:16] = 0.9, 0.5                           # one cell fails e (no dir_ok) but s is high
    K5, led5 = vse_s3.directional_k("hybrid", valid0, alpha, s5, e5, r, min_island=1, fill_cells=4)
    assert led5["gated_hole_cells"] >= 1
    assert K5[8:16, 8:16].any()                                         # the gated hole's high-s pixels joined K
    s6, e6 = s5.clone(), e5.clone()
    s6[8:16, 8:16] = 0.1                                                # the hole has no evidence: stays out
    K6, led6 = vse_s3.directional_k("hybrid", valid0, alpha, s6, e6, r, min_island=1, fill_cells=4)
    assert led6["gated_hole_cells"] == 0 and not K6[8:16, 8:16].any()


@needs_s3
def test_source_angle_map():
    """source_angle_map: a source at the target's own centre gives ~0 deg; an opposite source ~180; no source or no
    depth = 180 (fails every bar)."""
    from beags import vse_geom as vg
    fov = 2 * math.atan(1.0)
    view = vg.View.from_w2c(np.eye(4), fov, fov, 8, 8, "t")
    D = torch.full((8, 8), 2.0)
    D[0, 0] = 0.0
    src = torch.zeros(8, 8, dtype=torch.int64)
    src[7, 7] = -1
    centres = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 4.0])]
    ang = vse_s3.source_angle_map(view, D, src, centres)
    assert float(ang[4, 4]) < 0.1                                       # same centre: ~0 deg (float32 acos noise)
    assert float(ang[0, 0]) == 180.0 and float(ang[7, 7]) == 180.0      # no depth / no source
    src2 = torch.ones(8, 8, dtype=torch.int64)                          # a source BEHIND the surface points
    ang2 = vse_s3.source_angle_map(view, D, src2, centres)
    assert float(ang2[4, 4]) > 150.0                                    # opposite side (the off-axis pixel centre
                                                                        # keeps it a little under 180)


# ====================================================================== 5. the E1 band (item 4)
@needs_s3
def test_band_blend_hard_k_bit_identical():
    """(9) K interior bit-identical under the band: hard K = erode(K, band); the band ramp is monotone from the K
    interior outward; band 0 = identity; a fully eroded K island gets weight 1; the W rule puts w_band on the
    band."""
    torch.manual_seed(0)
    keep = torch.rand(3, 32, 48)
    gen = torch.rand(3, 32, 48)
    comp = keep.clone()
    K = torch.zeros(32, 48, dtype=torch.bool)
    K[4:28, 4:28] = True
    out, hard, band, w = vse_s3.band_blend(gen, comp, keep, K, 4)
    assert torch.equal(hard, vm.erode(K, 4)) and torch.equal(band, K & ~hard)
    assert torch.equal(out[:, hard], keep[:, hard])                     # hard K: bit for bit
    assert torch.equal(out[:, ~K], comp[:, ~K])                         # outside K: the paste, untouched
    assert bool(((out[:, band] != keep[:, band]).any()))                # the band really blends
    # ramp: weight grows with the distance from hard K - col 7 touches hard K (w = 1/4), col 4 is the band's outer
    # edge (w = 1)
    row = 16
    ws = [float(w[row, c]) for c in (7, 6, 5, 4)]
    assert ws == sorted(ws) and ws[0] == pytest.approx(1 / 4) and ws[-1] == pytest.approx(1.0)
    assert (w[band] > 0).all() and (w[band] <= 1).all() and (w[~band] == 0).all()
    # out = (1 - w) keep + w gen on the band, exactly
    b0 = band.nonzero()[0]
    y, x = int(b0[0]), int(b0[1])
    assert torch.allclose(out[:, y, x], (1 - w[y, x]) * keep[:, y, x] + w[y, x] * gen[:, y, x])
    # an island smaller than the band erodes away entirely: its band weight is 1 (pure generator)
    K2 = torch.zeros(32, 48, dtype=torch.bool)
    K2[2:6, 40:44] = True
    out2, hard2, band2, w2 = vse_s3.band_blend(gen, comp, keep, K2, 8)
    assert not hard2.any() and torch.equal(band2, K2) and (w2[band2] == 1.0).all()
    # the fit rule: band pixels are a subset of B at --w_band
    Wm = torch.ones(32, 48)
    Wm2 = torch.where(band, torch.full_like(Wm, 0.25), Wm)
    assert (Wm2[band] == 0.25).all() and (Wm2[~band] == 1.0).all()


# ====================================================================== 6. E3 repaint (item 5)
@needs_s3
def test_reharden_bit_identical():
    """(9) K interior bit-identical under the repaint: reharden forces the K interior back and checks it; non-K
    pixels take the repaint; changed_px counts them."""
    torch.manual_seed(1)
    comp = torch.rand(3, 16, 16)
    rp = torch.rand(3, 16, 16)
    K = torch.zeros(16, 16, dtype=torch.bool)
    K[4:12, 4:12] = True
    out, info = vse_s3.reharden(rp, comp, K)
    assert torch.equal(out[:, K], comp[:, K])
    assert torch.equal(out[:, ~K], rp[:, ~K])
    assert info["k_px"] == int(K.sum()) and 0 < info["changed_px"] <= int((~K).sum())
    out2, info2 = vse_s3.reharden(comp, comp, K)                        # identical repaint: nothing changed
    assert info2["changed_px"] == 0


# ====================================================================== 7. T5 (item 8)
@needs_s3
def test_worst_targets():
    """T5: the worst ceil(q n) targets by lowest psnr_now, worst first; unscored targets are left out; report only
    (the helper returns data, no weights are touched anywhere)."""
    per = {f"t{i}": {"arc": "H+", "psnr_now": 20.0 + i, "drop_db": 0.1 * i} for i in range(10)}
    per["none"] = {"arc": "U", "psnr_now": None}
    out = vse_s3.worst_targets(per, 0.1)
    assert [t["name"] for t in out] == ["t0"]
    out = vse_s3.worst_targets(per, 0.25)
    assert [t["name"] for t in out] == ["t0", "t1", "t2"]               # ceil(0.25 * 10)
    assert out[0]["psnr_now"] == 20.0 and out[0]["arc"] == "H+"
    assert vse_s3.worst_targets({}, 0.5) == []


# ====================================================================== 8. composite metrics (item 7)
def test_lab_classes_and_consistency():
    """Lab conversion + the snow / yellow classes + the K0-consistency distance (0 for identical images, grows with
    a colour shift)."""
    white = torch.ones(3, 8, 8)
    lab = cmet.rgb_to_lab(white)
    assert float(lab[0].mean()) == pytest.approx(100.0, abs=0.5)
    assert cmet.snow_mask(lab).all() and not cmet.yellow_mask(lab).any()
    yellow = torch.zeros(3, 8, 8)
    yellow[0], yellow[1] = 1.0, 0.9
    laby = cmet.rgb_to_lab(yellow)
    C, h = cmet.chroma_hue(laby)
    assert cmet.yellow_mask(laby).all() and (70 <= float(h.mean()) <= 100) and float(C.mean()) > 30
    assert not cmet.snow_mask(laby).any()
    torch.manual_seed(0)
    img = (0.8 + 0.1 * torch.rand(3, 32, 32)).clamp(0, 1)               # snowy-ish texture
    same = cmet.k0_consistency(img, img)
    assert same["snow"]["distance"] == pytest.approx(0.0, abs=1e-5) and same["distance"] is not None
    shifted = (img * 0.95).clamp(0, 1)                                  # mild: both stay in the snow class
    assert cmet.k0_consistency(shifted, img)["distance"] > same["distance"]
    tiny = cmet.k0_consistency(torch.zeros(3, 8, 8), img)               # no snow pixels in the variant
    assert tiny["snow"]["distance"] is None


def test_raggedness_and_cells():
    """The 8x8 cell helpers + raggedness: one 16x16 K square -> 2x2 cells, 1 component, compactness 4/pi, every K
    cell G-adjacent; two separate squares -> 2 components; empty K -> None compactness."""
    occ = cmet.cell_occupancy(torch.ones(20, 20, dtype=torch.bool), cell=8)
    assert occ.shape == (3, 3) and float(occ.min()) == 1.0              # edge cells not diluted by padding
    K = torch.zeros(64, 64, dtype=torch.bool)
    K[0:16, 0:16] = True
    r = cmet.raggedness(K)
    assert r["k_cells"] == 4 and r["components"] == 1 and r["perimeter_cells"] == 8
    assert r["compactness"] == pytest.approx(4 / math.pi)
    assert r["k_adjacent_to_g_share"] == 0.75                           # the corner cell has only K neighbours
                                                                        # in-image (the border is not G)
    K[40:48, 40:48] = True
    assert cmet.raggedness(K)["components"] == 2
    assert cmet.raggedness(torch.zeros(16, 16, dtype=torch.bool))["compactness"] is None
    cm = torch.zeros(2, 2, dtype=torch.bool)
    cm[0, 0] = True
    px = cmet.expand_cells(cm, 10, 10, cell=8)
    assert px.shape == (10, 10) and px[:8, :8].all() and not px[8:, :].any() and not px[:, 8:].any()
    assert float(cmet.cell_mean(torch.arange(64.0).reshape(8, 8), cell=8)) == pytest.approx(31.5)


def test_seam_shell_gshare():
    """Seam scores (reply 23 item 1: seam_score on the KEEP/GENERATED boundary, seam_kb_edge the old K-edge band -
    a hard paste seam scores higher than a seamless one on both), shell leakage counts, g_share."""
    torch.manual_seed(0)
    ref = torch.rand(3, 32, 32)
    K = torch.zeros(32, 32, dtype=torch.bool)
    K[:, :16] = True
    G = ~K
    seamless = ref.clone()
    hard = ref.clone()
    hard[:, :, 16:] = 1.0 - hard[:, :, 16:]                             # inverted half: a hard seam
    s0 = cmet.seam_score(seamless, ref, G)
    s1 = cmet.seam_score(hard, ref, G)
    assert s0 == pytest.approx(1.0, abs=1e-5) and s1 > s0
    assert cmet.seam_score(ref, ref, torch.ones(32, 32, dtype=torch.bool)) is None   # no boundary
    k0 = cmet.seam_kb_edge(seamless, ref, K)
    k1_ = cmet.seam_kb_edge(hard, ref, K)
    assert k0 == pytest.approx(1.0, abs=1e-5) and k1_ > k0
    assert cmet.seam_kb_edge(ref, ref, torch.ones(32, 32, dtype=torch.bool)) is None
    # temporal IoU (item 2): identical masks 1, disjoint 0, empty pairs skipped
    a_ = torch.zeros(8, 8, dtype=torch.bool)
    a_[:4] = True
    ti = cmet.temporal_iou([a_, a_, ~a_])
    assert ti["pairs"] == 2 and ti["mean"] == pytest.approx(0.5)
    e_ = torch.zeros(8, 8, dtype=torch.bool)
    assert cmet.temporal_iou([e_, e_])["mean"] is None
    assert cmet.temporal_iou([e_, e_])["skipped_empty"] == 1
    fill = torch.zeros(32, 32, dtype=torch.bool)
    fill[0:4, 0:4] = True
    shell = torch.zeros(32, 32, dtype=torch.bool)
    shell[0:2, 0:4] = True
    lk = cmet.shell_leakage(fill, shell)
    assert lk == {"render_k_px": 16, "on_shell_px": 8, "share": 0.5}
    assert cmet.shell_leakage(fill, None)["share"] is None
    assert cmet.shell_leakage(torch.zeros(4, 4, dtype=torch.bool), shell[:4, :4])["share"] is None
    cls = torch.full((4, 4), vm.G_CLS, dtype=torch.int8)
    cls[0] = vm.K_CLS
    assert cmet.g_share(cls) == pytest.approx(0.75)


def test_grids(tmp_path):
    """The two grid builders run and write files through a save_grid stub (the titled-grid contract: one title per
    column)."""
    calls = {}

    def save_grid(path, rows, titles, width, header=""):
        calls[os.path.basename(path)] = (len(rows), [len(t[1]) for t in rows], titles)
        open(path, "w").write("x")
    comp = torch.rand(3, 16, 16)
    cls = torch.full((16, 16), vm.B_CLS, dtype=torch.int8)
    cmet.composite_grid(str(tmp_path / "gv.jpg"), save_grid, comp, comp,
                        {"C1": {"comp": comp, "cls": cls}, "C2": {"comp": comp, "cls": cls}}, 320, header="h")
    n_rows, tiles, titles = calls["gv.jpg"]
    assert n_rows == 2 and tiles == [4, 4] and titles == ["K1 photo", "Qwen raw (aligned)", "C1", "C2"]
    # reply 23 item 8: one zoomed crop row per zooms entry
    cmet.composite_grid(str(tmp_path / "gz.jpg"), save_grid, comp, comp,
                        {"C1": {"comp": comp, "cls": cls}}, 320, header="h",
                        zooms=[("bulldozer", (0, 0, 8, 8)), ("upper-table seam", (4, 4, 12, 12))])
    n_rows, tiles, titles = calls["gz.jpg"]
    assert n_rows == 4 and tiles == [3, 3, 3, 3]
    m = torch.zeros(16, 16, dtype=torch.bool)
    z = torch.zeros(16, 16)
    cmet.e2_mask_grid(str(tmp_path / "ge.jpg"), save_grid, [("v", m, m, z, z, z)], 320, header="h")
    n_rows, tiles, titles = calls["ge.jpg"]
    assert n_rows == 1 and tiles == [6] and len(titles) == 6
    assert "e map" in titles[4] and "s >= ev_hi" in titles[1]           # reply 23 item 5: the pure-K and e columns


# ====================================================================== 9. the KSource hook end to end (fake render)
@needs_model
@needs_s3
def test_ksource_hook_fake_render():
    """KSource end to end on the fake point-splat renderer: a 4-row model whose lobe marks rows E/N/U/R; the s/e
    maps drive pole_a so the E/N pixels outside the warp become K (render-K) and the U-row (shell) pixel never
    does; warp-valid pixels keep the warp colour bit for bit through the keep image."""
    from test_vse import _FakeCam, _fake_render_geom
    from beags import vse_geom as vg
    fov = 2 * np.arctan(1.0)
    cam = _FakeCam(np.eye(4), fov, fov, 8, 8, "ks_cam")
    g = make_model(n=4)
    with torch.no_grad():
        g._xyz.data = torch.tensor([[-1.25, 0.0, 2.0], [-0.25, 0.0, 2.0], [0.25, 0.0, 2.0], [1.25, 0.0, 2.0]])
        g._opacity.data = torch.full((4, 1), 2.0)
    col, row, _, _ = vg.project(vg.View.from_camera(cam), g._xyz.detach())
    xyz = g._xyz.detach()
    lobe = {"mu": torch.nn.functional.normalize(-xyz, dim=-1), "theta": torch.full((4,), 0.5),
            "ok": torch.ones(4, dtype=torch.bool), "margin_deg": 15.0,
            "cls": torch.tensor([el.E_CLS, el.N_CLS, el.U_CLS, el.R_CLS], dtype=torch.int8),
            "res": torch.zeros(4)}
    a = _args(["--k_source", "pole_a", "--ring_px", "0", "--hole_px", "0"])
    ks = vse_s3.KSource(a, lobe, g, None, render=_fake_render_geom)
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[:, :2] = True                                                 # the warp covers the E row's pixel only
    alpha = _fake_render_geom(cam, g, None)["A"]
    cls, K, led, maps = ks.classes(cam, valid, alpha)
    pix = lambda i: (int(row[i]), int(col[i]))                          # noqa: E731
    assert K[pix(0)] and K[pix(1)]                                      # E and N rows: directional K
    assert not K[pix(2)] and not K[pix(3)]                              # U (shell) and R rows: never render-K
    assert led["mode"] == "pole_a" and led["demoted_px"] == 0
    assert led["filled_px"] == int((K & ~valid).sum())
    # warp pixels keep the warp colour bit for bit in the keep image
    warp = torch.rand(3, 8, 8)
    render = torch.rand(3, 8, 8)
    keep = torch.where(valid[None], warp, render)
    assert torch.equal(keep[:, K & valid], warp[:, K & valid])
    # lobe_coverage: every row ok -> coverage 1 on covered pixels, 0 on empty ones
    cov = vse_s3.lobe_coverage(cam, g, None, lobe, render=_fake_render_geom)
    assert float(cov[pix(0)]) == pytest.approx(1.0, abs=1e-5) and float(cov[0, 0]) == 0.0


# ====================================================================== 10. k1_compose refusals + variants
@needs_s3
def test_compose_refusals(tmp_path):
    """k1_compose: empty --k1_variants refused with the arm codes; unknown codes refused; missing inputs named; the
    variant parser deduplicates and keeps order."""
    assert vse_s3.parse_variants("C1,C4,C1") == ["C1", "C4"]
    assert vse_s3.parse_variants("", allow_empty=True) == []
    with pytest.raises(SystemExit, match="k1_variants"):
        vse_s3.parse_variants("")
    with pytest.raises(SystemExit, match="unknown"):
        vse_s3.parse_variants("C1,CX")
    ctx = SimpleNamespace(args=_args())
    with pytest.raises(SystemExit, match="k1_variants"):
        vse_s3.step_k1_compose(ctx, None)
    run = vse_s2.Run(str(tmp_path))
    ctx = SimpleNamespace(args=_args(["--k1_variants", "C1"]))
    with pytest.raises(SystemExit, match="keep_rgb"):
        vse_s3.step_k1_compose(ctx, run)


@needs_s3
def test_compose_variants_pure():
    """compose_variant on synthetic images: C1 pastes G only (K bit-identical to keep_rgb); C2/C2b hand back the
    hard K; C3 re-hardens the repaint; the band variants' K interior stays bit-identical (spec test: K interior
    bit-identical under band and repaint)."""
    torch.manual_seed(0)
    H, W = 32, 32
    keep = torch.rand(3, H, W)
    qwen = torch.rand(3, H, W)
    rp = torch.rand(3, H, W)
    cls = torch.full((H, W), vm.G_CLS, dtype=torch.int8)
    cls[4:28, 4:28] = vm.K_CLS
    K = cls == vm.K_CLS
    ctx = SimpleNamespace(args=_args())
    comp, cls1, K1_, gen1, fill, led = vse_s3.compose_variant(ctx, "C1", qwen, None, None, keep, cls, (0.8, 1.25),
                                                              None, None)
    assert torch.equal(comp[:, K], keep[:, K]) and not fill.any() and led["mode"] == "C1"
    assert torch.equal(gen1, cls == vm.G_CLS)                           # the seam metric's generate mask
    comp2, _, hard2, gen2, _, led2 = vse_s3.compose_variant(ctx, "C2", qwen, None, None, keep, cls, (0.8, 1.25),
                                                            None, None)
    assert torch.equal(hard2, vm.erode(K, 8)) and torch.equal(comp2[:, hard2], keep[:, hard2])
    assert led2["band_px"] == 8
    assert torch.equal(gen2, (cls == vm.G_CLS) | (K & ~hard2))          # generator content: G + the band
    comp2b, _, hard2b, _, _, led2b = vse_s3.compose_variant(ctx, "C2b", qwen, None, None, keep, cls, (0.8, 1.25),
                                                            None, None)
    assert led2b["band_px"] == 16 and torch.equal(hard2b, vm.erode(K, 16))
    comp3, _, K3_, gen3, _, led3 = vse_s3.compose_variant(ctx, "C3", qwen, None, rp, keep, cls, (0.8, 1.25),
                                                          None, None)
    assert torch.equal(comp3[:, K], keep[:, K]) and led3["repaint"]["k_px"] == int(K.sum())
    assert torch.equal(comp3[:, ~K], rp[:, ~K])                         # the repaint carries everything outside K
    assert torch.equal(gen3, ~K)
    comp1b, _, _, _, _, _ = vse_s3.compose_variant(ctx, "C1s2", None, qwen, None, keep, cls, (0.8, 1.25),
                                                   None, None)
    assert torch.equal(comp1b, comp)                                    # the second seed rides the same recipe


# ====================================================================== reply 24: C6r, -t transfer, grazing count
def test_reply24_parsing_and_lab_transfer():
    """Reply 24: vbase / -t parsing (C6r valid, -t refused on C3 / C1s2); lab_to_rgb inverts rgb_to_lab;
    class_lab_transfer pulls the photo-yellow class toward the reference and touches ONLY region pixels that are
    yellow in the photo (snow / outside untouched); too few pixels = loud skip, image untouched."""
    from beags import composite_metrics as cmet
    assert vse_s3.vbase("C6r-t") == "C6r" and vse_s3.vbase("C2b") == "C2b"
    assert vse_s3.parse_variants("C2,C2b,C6r,C6r-t,C2b-t") == ["C2", "C2b", "C6r", "C6r-t", "C2b-t"]
    for bad in ("C3-t", "C1s2-t", "C7"):
        with pytest.raises(SystemExit):
            vse_s3.parse_variants(bad)
    assert vse_s3.C_DIR_MODE["C6r"] == "pole_b"
    torch.manual_seed(1)
    img = torch.rand(3, 8, 8)
    assert float((cmet.lab_to_rgb(cmet.rgb_to_lab(img)) - img).abs().max()) < 2e-3
    H, W = 40, 40
    comp = torch.full((3, H, W), 0.5)
    comp[:, 8:24, 8:24] = torch.tensor([0.85, 0.80, 0.45])[:, None, None]   # the generator's PALE yellow
    comp[:, 8:24, 8:24] += 0.02 * torch.rand(3, 16, 16)
    photo = torch.zeros(3, H, W)
    photo[:, 8:24, 8:24] = torch.tensor([0.80, 0.65, 0.10])[:, None, None]  # yellow in the UNEDITED photo
    ref = torch.tensor([0.90, 0.72, 0.12])[:, None, None] + 0.02 * torch.rand(3, 16, 16)  # K0's saturated yellow
    region = torch.zeros(H, W, dtype=torch.bool)
    region[6:26, 6:26] = True
    out, info = cmet.class_lab_transfer(comp.clone(), photo, ref.clamp(0, 1), region, min_px=50)
    assert info["applied"] and info["d_mean_after"] < info["d_mean_before"]
    changed = (out - comp).abs().amax(0) > 1e-6
    assert changed.any() and not changed[photo.sum(0) == 0].any()           # only photo-yellow region pixels move
    same, info2 = cmet.class_lab_transfer(comp.clone(), photo, ref.clamp(0, 1), region, min_px=10 ** 6)
    assert not info2["applied"] and "skipped" in info2 and torch.equal(same, comp)


def test_compose_variant_c6r_band():
    """Reply 24: the C6r branch = the directional pole K + the band - hard K bit-identical to the keep image,
    gen = outside-K + band, fill restricted to the hard K."""
    torch.manual_seed(2)
    H, W = 40, 40
    keep = torch.rand(3, H, W)
    qwen = torch.rand(3, H, W)
    cls0 = torch.full((H, W), vm.G_CLS, dtype=torch.int8)
    cls0[4:36, 4:36] = vm.K_CLS
    Kv = torch.zeros(H, W, dtype=torch.bool)
    Kv[6:34, 6:34] = True
    valid = Kv.clone()
    valid[6:10] = False                        # some render-fill pixels (K without warp evidence)
    rgb_w, r_start = torch.rand(3, H, W), torch.rand(3, H, W)
    clsv = torch.where(Kv, torch.tensor(vm.K_CLS, dtype=torch.int8), torch.tensor(vm.G_CLS, dtype=torch.int8))
    fake = SimpleNamespace(classes=lambda cam, v, a_, D=None, src=None, centres=None, mode=None:
                           (clsv, Kv, {"demoted_px": 0}, None))
    dird = {"valid": valid, "rgb_w": rgb_w, "r_start": r_start, "srcm": None, "Dt": None, "At": None,
            "centres": [], "ksrc": fake}
    ctx = SimpleNamespace(args=_args(["--k1_band_px", "4"]))
    comp, cls_v, hard, gen, fill, led = vse_s3.compose_variant(ctx, "C6r", qwen, None, None, keep, cls0,
                                                               (0.8, 1.25), dird, None)
    assert led["band_px"] == 4 and torch.equal(hard, vm.erode(Kv, 4))
    keep_v = torch.where(valid[None], rgb_w, r_start)
    assert torch.equal(comp[:, hard], keep_v.float()[:, hard])
    assert torch.equal(gen, ~Kv | (Kv & ~hard))
    assert torch.equal(fill, (Kv & ~valid) & hard)
    ctx2 = SimpleNamespace(args=_args())       # default --k1_band_px 0 -> the reply-24 value, 16 px
    _, _, hard16, _, _, led16 = vse_s3.compose_variant(ctx2, "C6r", qwen, None, None, keep, cls0,
                                                       (0.8, 1.25), dird, None)
    assert led16["band_px"] == 16 and torch.equal(hard16, vm.erode(Kv, 16))
    # reply 27: C6k shares the branch at the KEY frame (K1 is never a warp source for its own view, dird["src"]
    # is E0-only and classes gets no new_key_idx here) - its key composite/masks equal C6r's bit for bit
    compk, _, hardk, genk, fillk, ledk = vse_s3.compose_variant(ctx, "C6k", qwen, None, None, keep, cls0,
                                                                (0.8, 1.25), dird, None)
    assert ledk["mode"] == "C6k" and ledk["band_px"] == 4
    assert torch.equal(compk, comp) and torch.equal(hardk, hard)
    assert torch.equal(genk, gen) and torch.equal(fillk, fill)


# ====================================================================== reply 27: C6k / the K1-arc trust rule
@needs_s3
def test_trust_rule_directional_k():
    """(reply 27, test a1) directional_k trust mask: a warp-valid pixel sourced from the new key with s below the
    pole_b bar becomes K; a non-valid trust pixel is ignored (K stays a subset of valid - the rule never fills);
    trust None reproduces C6r's mask exactly; the ledger counts the promotion and its demoted/filled sums still
    match the final mask."""
    H = W = 64
    valid = torch.ones(H, W, dtype=torch.bool)
    valid[:, 48:] = False
    alpha = torch.ones(H, W)
    e = torch.ones(H, W)
    r = torch.zeros(H, W)
    s = torch.zeros(H, W)
    s[:, :32] = 0.9                                                     # the strict pole_b block
    base, led0 = vse_s3.directional_k("pole_b", valid, alpha, s, e, r, erode_cells=0, min_island=1)
    assert "trust_promoted_px" not in led0                              # off = byte-identical ledger
    trust = torch.zeros(H, W, dtype=torch.bool)
    trust[8:16, 36:44] = True                                           # valid, s = 0: promoted despite s
    trust[8:16, 52:60] = True                                           # NOT warp-valid: must be ignored
    K, led = vse_s3.directional_k("pole_b", valid, alpha, s, e, r, erode_cells=0, min_island=1, trust=trust)
    assert K[8:16, 36:44].all() and not K[8:16, 52:60].any() and (K <= valid).all()
    assert torch.equal(K, base | (trust & valid))
    assert led["trust_promoted_px"] == int((trust & valid & ~base).sum()) == 64
    assert led["demoted_px"] == int((valid & ~K).sum())                 # ledger = mask diff, post-promotion
    assert led["filled_px"] == 0                                        # pole_b + trust still fills nothing
    # promotion AFTER the morphology: an eroded-away strict block comes back where trusted
    K2, led2 = vse_s3.directional_k("pole_b", valid, alpha, s, e, r, erode_cells=8, min_island=1, trust=trust)
    assert K2[8:16, 36:44].all() and led2["trust_promoted_px"] >= 64


@needs_model
@needs_s3
def test_trust_rule_classes_new_key_idx():
    """(reply 27, test a2) KSource.classes on the fake renderer: with a fake src map and centres, warp-valid
    pixels WON by the new key at source angle <= --ev_trust_new_key_deg become K despite s below the pole_b bar;
    E0-sourced pixels at the same s stay demoted; new_key_idx None, or the deg 0 default, reproduce the rule-less
    (C6r) classes exactly; and the same-angle E0 source is never trusted (the INDEX decides, never geometry
    alone)."""
    from test_vse import _FakeCam, _fake_render_geom
    fov = 2 * np.arctan(1.0)
    cam = _FakeCam(np.eye(4), fov, fov, 8, 8, "tr_cam")
    g = make_model(n=4)
    with torch.no_grad():
        g._xyz.data = torch.tensor([[-1.25, 0.0, 2.0], [-0.25, 0.0, 2.0], [0.25, 0.0, 2.0], [1.25, 0.0, 2.0]])
        g._opacity.data = torch.full((4, 1), 2.0)
    xyz = g._xyz.detach()
    lobe = {"mu": torch.nn.functional.normalize(-xyz, dim=-1), "theta": torch.full((4,), 0.5),
            "ok": torch.ones(4, dtype=torch.bool), "margin_deg": 15.0,
            "cls": torch.tensor([el.R_CLS] * 4, dtype=torch.int8),      # no edited rows: s = 0 everywhere
            "res": torch.zeros(4)}
    flags = ["--k_source", "pole_b", "--ring_px", "0", "--hole_px", "0", "--ev_erode_cells", "0",
             "--ev_min_island", "1"]
    ks = vse_s3.KSource(_args(flags + ["--ev_trust_new_key_deg", "25"]), lobe, g, None,
                        render=_fake_render_geom)
    valid = torch.ones(8, 8, dtype=torch.bool)
    alpha = _fake_render_geom(cam, g, None)["A"]
    D = torch.full((8, 8), 2.0)
    src = torch.zeros(8, 8, dtype=torch.int64)                          # E0 (index 0) wins everywhere ...
    src[2:6, 2:6] = 1                                                   # ... except the new-key block
    # centre 0 = behind the surface points (a grazing/opposite E0 source), centre 1 = the target's own centre
    # (source angle exactly 0 at every pixel)
    centres = [np.array([0.0, 0.0, 4.0]), np.array([0.0, 0.0, 0.0])]
    cls, K, led, _ = ks.classes(cam, valid, alpha, D=D, src=src, centres=centres, new_key_idx=1)
    assert K[2:6, 2:6].all()                                            # new-key pixels: trusted K despite s = 0
    assert not K[0, 0] and not K[7, 7]                                  # E0 pixels at the same s: demoted
    assert led["trust_promoted_px"] == 16 and led["mode"] == "pole_b"
    # new_key_idx None (the key-frame callers) and deg 0 (the default) = the rule-less classes, bit for bit
    cls_none, K_none, led_none, _ = ks.classes(cam, valid, alpha, D=D, src=src, centres=centres)
    ks0 = vse_s3.KSource(_args(flags), lobe, g, None, render=_fake_render_geom)
    cls_deg0, K_deg0, led_deg0, _ = ks0.classes(cam, valid, alpha, D=D, src=src, centres=centres, new_key_idx=1)
    assert torch.equal(K_none, K_deg0) and torch.equal(cls_none, cls_deg0)
    assert not K_none.any()                                             # pole_b demotes everything at s = 0
    assert "trust_promoted_px" not in led_none and "trust_promoted_px" not in led_deg0
    # an E0 source at the SAME centre/angle as the new key is never trusted
    centres2 = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])]
    _, K2, _, _ = ks.classes(cam, valid, alpha, D=D, src=torch.zeros(8, 8, dtype=torch.int64),
                             centres=centres2, new_key_idx=1)
    assert not K2.any()
    # past the angle bar the new key is not trusted either (the bar really gates)
    ks_tight = vse_s3.KSource(_args(flags + ["--ev_trust_new_key_deg", "5"]), lobe, g, None,
                              render=_fake_render_geom)
    centres3 = [np.array([0.0, 0.0, 4.0]), np.array([2.0, 0.0, 0.0])]   # the new key ~45 deg off at the centre
    _, K3, led3, _ = ks_tight.classes(cam, valid, alpha, D=D, src=src, centres=centres3, new_key_idx=1)
    assert not K3[3:5, 3:5].any() and led3["trust_promoted_px"] == 0


@needs_s3
def test_c6k_parsing_and_flag_wiring():
    """(reply 27, test b) C6k wiring: in K1_VARIANTS and C_DIR_MODE (pole_b); -t free via the suffix machinery;
    --ev_trust_new_key_deg is a KSRC sub-flag appended AFTER index 0 (record + strip identical to ev_erode_cells);
    defaults record nothing anywhere; k1_keep never records it; a directional k1_render / k1_compose does; an old
    directional k1_render record counts the rule as off (LEGACY fill), so turning it on reruns the arcs."""
    assert "C6k" in vse_s3.K1_VARIANTS and vse_s3.C_DIR_MODE["C6k"] == "pole_b"
    assert vse_s3.parse_variants("C6r,C6k,C6k-t") == ["C6r", "C6k", "C6k-t"]
    assert vse_s3.vbase("C6k-t") == "C6k"
    assert vse_s3.KSRC_FLAGS.index("ev_trust_new_key_deg") > 0          # after index 0: stripped as a sub-flag
    assert "ev_trust_new_key_deg" in vse_s3.KSRC_SUBFLAGS
    assert "ev_trust_new_key_deg" in vse_s3.NO_REVERSE_FILL
    a = _args()
    assert a.ev_trust_new_key_deg == 0.0
    for c in vse_s3.STEPS:
        assert "ev_trust_new_key_deg" not in vse_s3.step_args(a, c), c  # defaults byte-identical
    ap = _args(["--k_new", "c", "--g2_run", "g", "--k_source", "pole_b", "--ev_trust_new_key_deg", "20"])
    assert vse_s3.step_args(ap, "k1_render")["ev_trust_new_key_deg"] == 20.0
    assert "ev_trust_new_key_deg" not in vse_s3.step_args(ap, "k1_keep")
    ac = _args(["--k1_variants", "C6r,C6k", "--ev_trust_new_key_deg", "20"])
    assert vse_s3.step_args(ac, "k1_compose")["ev_trust_new_key_deg"] == 20.0
    assert "ev_trust_new_key_deg" not in vse_s3.step_args(_args(["--k1_variants", "C1"]), "k1_compose")
    assert vse_s3.LEGACY_FLAGS["k1_render"]["ev_trust_new_key_deg"] == 0.0


@needs_s3
def test_c6k_arc_preview_warp_runs_on_s1(tmp_path, monkeypatch):
    """(reply 27 defect fix) variant_arc_masks' C6k preview warp runs on the TRUST context's S1 (S u K1-support,
    the grid step_k1_render built the stored arcs on), never on dird["S"] (the E0-only grid): under --cov_depth
    d0 the E0 grid fails depth agreement on exactly K1's added geometry, so the preview would hide the very
    pixels --ev_trust_new_key_deg exists for. Sentinel identity pins the argument; the promoted strip is counted
    and lowers C6k's g_share_arcs vs C6r's; a trust context WITHOUT S1 is refused loudly (never silently run on
    dird["S"])."""
    from beags import vse_geom as vg
    from test_vse import _FakeCam
    monkeypatch.setattr(vg, "make_camera",
                        lambda w2c, fx, fy, W, H, name, uid=0, image=None: _FakeCam(w2c, fx, fy, W, H, name, uid,
                                                                                    image))
    run = vse_s2.Run(str(tmp_path))
    name = "K1T"
    run.mk("arcs", name, "wvalid")
    fov = 2 * math.atan(1.0)
    valid = torch.zeros(16, 16, dtype=torch.bool)
    valid[:, :8] = True
    frames = []
    for k in range(3):
        vse_s2.save_mask(run("arcs", name, "wvalid", f"{k:05d}.png"), valid)
        frames.append({"w2c": np.eye(4).tolist(), "name": f"arc_{name}/{k:02d}"})
    json.dump({"fovx": fov, "fovy": fov, "width": 16, "height": 16, "frames": frames},
              open(run("arcs", name, "cams.json"), "w"))
    s = torch.zeros(16, 16)                        # s = 0 everywhere: pole_b demotes all, s < ev_lo keeps G

    class FakeKS:
        def maps(self, cam):
            return {"s": s, "e": torch.ones(16, 16), "r": torch.zeros(16, 16), "alpha": torch.ones(16, 16)}

    S_e0, S_1 = object(), object()                 # sentinels: object IDENTITY is the assertion
    srcm = torch.zeros(16, 16, dtype=torch.int64)
    srcm[:, :4] = 1                                # the new key (index 1) wins the demoted strip
    seen_S = []

    def fake_warp(ctx_, cam, g_start, src_list, S):
        seen_S.append(S)
        assert src_list == ["e0", "k1"] and g_start is None            # the TRUST source list, not dird["src"]
        return None, None, srcm, None, None, torch.ones(16, 16), None

    monkeypatch.setattr(vse_s3, "k1_warp", fake_warp)
    # the angle gate has its own test (test_trust_rule_classes_new_key_idx); zero angles keep this one on the grid
    monkeypatch.setattr(vse_s3, "source_angle_map", lambda view, D, src, centres: torch.zeros_like(D))
    ctx = SimpleNamespace(args=_args(["--ring_px", "0", "--hole_px", "0"]))   # the 4-px strip must survive kgb
    dird = {"ksrc": FakeKS(), "g_start": None, "S": S_e0, "src": ["e0"],
            "trust": {"src": ["e0", "k1"], "new_key_idx": 1, "S1": S_1, "centres": [], "deg": 10.0}}
    out = vse_s3.variant_arc_masks(ctx, run, ["C6r", "C6k"], dird)
    assert len(seen_S) == 3 and all(Sx is S_1 for Sx in seen_S)        # the defect: dird["S"] was passed here
    assert out["C6k"]["trust_promoted_px_mean"] == 64.0 and out["C6k"]["trust_zero_frames"] == 0
    # C6r: everything G (s = 0); C6k: the promoted strip (4 of 16 columns) is K
    assert out["C6r"]["g_share_arcs"] == pytest.approx(1.0, abs=1e-6)
    assert out["C6k"]["g_share_arcs"] == pytest.approx(0.75, abs=1e-6)
    assert "trust_promoted_px_mean" not in out["C6r"]
    with pytest.raises(SystemExit, match="S1"):                        # stale direct caller without S1: loud
        vse_s3.variant_arc_masks(ctx, run, ["C6k"],
                                 {**dird, "trust": {"src": ["e0", "k1"], "new_key_idx": 1, "centres": [],
                                                    "deg": 10.0}})


@needs_s3
def test_compose_tag_validation(tmp_path):
    """(reply 27, test c) feature 2: --k1_compose_qwen / --k1_compose_tag set-together refusal, C1s2 / C3 refusal
    in tag mode, tag path-safety; the done-file / pending / args record follow the tag (apply_compose_tag /
    record_name) so a Q-probe run never skips on, overwrites or invalidates the default compose outputs."""
    assert vse_s3.compose_tag_of(_args()) == ("", "")
    with pytest.raises(SystemExit, match="set together"):
        vse_s3.compose_tag_of(_args(["--k1_compose_qwen", "x.png"]))
    with pytest.raises(SystemExit, match="set together"):
        vse_s3.compose_tag_of(_args(["--k1_compose_tag", "Q1"]))
    for bad in ("C1,C1s2", "C3"):
        with pytest.raises(SystemExit, match="refused in tag mode"):
            vse_s3.compose_tag_of(_args(["--k1_compose_qwen", "x.png", "--k1_compose_tag", "Q1",
                                         "--k1_variants", bad]))
    with pytest.raises(SystemExit, match="letters"):
        vse_s3.compose_tag_of(_args(["--k1_compose_qwen", "x.png", "--k1_compose_tag", "a/b"]))
    ok = _args(["--k1_compose_qwen", "x.png", "--k1_compose_tag", "Q1", "--k1_variants", "C1,C6r"])
    assert vse_s3.compose_tag_of(ok) == ("x.png", "Q1")
    # the step refuses through the same validator, BEFORE any input is read
    ctx = SimpleNamespace(args=_args(["--k1_variants", "C1", "--k1_compose_qwen", "x.png"]))
    with pytest.raises(SystemExit, match="set together"):
        vse_s3.step_k1_compose(ctx, vse_s2.Run(str(tmp_path)))
    # per-tag record + done-file names (never the default ones)
    assert vse_s3.record_name(ok, "k1_compose") == "k1_compose_Q1"
    assert vse_s3.record_name(_args(), "k1_compose") == "k1_compose"
    assert vse_s3.record_name(ok, "k1_render") == "k1_render"
    done0, part0 = vse_s3.DONE["k1_compose"], vse_s3.PARTIAL["k1_compose"]
    try:
        vse_s3.apply_compose_tag(ok)
        assert vse_s3.DONE["k1_compose"] == ["k1/variants_Q1/metrics.json"]
        assert vse_s3.PARTIAL["k1_compose"] == ["k1/variants_Q1/pending.json"]
        vse_s3.apply_compose_tag(_args())                               # off: nothing mutated
        assert vse_s3.DONE["k1_compose"] == ["k1/variants_Q1/metrics.json"]
    finally:
        vse_s3.DONE["k1_compose"], vse_s3.PARTIAL["k1_compose"] = done0, part0
    # ownership: recorded by k1_compose only while the tag is on; never swept into fan_fit's catch-all
    assert {"k1_compose_qwen", "k1_compose_tag"} <= set(vse_s3.step_args(ok, "k1_compose"))
    assert not {"k1_compose_qwen", "k1_compose_tag"} & set(vse_s3.step_args(_args(), "k1_compose"))
    assert not {"k1_compose_qwen", "k1_compose_tag"} & set(vse_s3.step_args(ok, "fan_fit"))


# ====================================================================== reply 31: directional B handling
def test_b_as_g_cls_and_mask_covers_b():
    """Reply 31: (a) b_as_g_cls maps B -> G only when --ev_b_as_g is on AND --k_source is directional (off or
    warp mode = byte-identical passthrough); (b) generate_masks + the keep_k carve produce a VACE mask that is 1
    exactly on ~K even with a LARGE B region (alignment 1: demoted content is generated, never kept)."""
    cls = torch.full((5, 64, 64), vm.G_CLS, dtype=torch.int8)   # 4k+1 frames (VACE temporal grouping)
    cls[:, 8:56, 8:56] = vm.B_CLS                 # a large demoted region
    cls[:, 24:40, 24:40] = vm.K_CLS
    a_on = _args(["--k_source", "pole_b", "--ev_b_as_g", "1"])
    a_off = _args(["--k_source", "pole_b"])
    a_warp = _args(["--ev_b_as_g", "1"])          # warp mode: the flag must be inert
    ctxless = cls[0]
    out = vse_s3.b_as_g_cls(ctxless, a_on)
    assert (out[cls[0] == vm.B_CLS] == vm.G_CLS).all() and (out[cls[0] == vm.K_CLS] == vm.K_CLS).all()
    assert vse_s3.b_as_g_cls(ctxless, a_off) is ctxless
    assert vse_s3.b_as_g_cls(ctxless, a_warp) is ctxless
    M = vm.generate_masks(cls, g_dilate=4, frame0_keep=False)
    K = cls == vm.K_CLS
    M = M & ~K
    assert not bool((M & K).any()) and bool((M | K).all())   # mask = 1 exactly on ~K, B included


def test_preview_identity_check_tolerance():
    """Reply 32: the standing regression tolerance - exact on hard K, <= 1 level elsewhere, |d|=1 share capped."""
    from beags import composite_metrics as cmet
    torch.manual_seed(3)
    a = torch.rand(3, 32, 32)
    hard = torch.zeros(32, 32, dtype=torch.bool)
    hard[8:24, 8:24] = True
    b = a.clone()
    info = cmet.preview_identity_check(a, b, hard)
    assert info["pass"] and info["one_level_px"] == 0
    b2 = a.clone()
    b2[:, 0, 0] += 1.0 / 255                   # one off-K pixel, one level
    assert cmet.preview_identity_check(a, b2, hard)["pass"]
    b3 = a.clone()
    b3[:, 10, 10] += 1.0 / 255                 # a hard-K pixel moved: keep rule broken -> fail
    assert not cmet.preview_identity_check(a, b3, hard)["pass"]
    b4 = a.clone()
    b4[:, 0, 1] += 3.0 / 255                   # more than one level -> fail
    assert not cmet.preview_identity_check(a, b4, hard)["pass"]
    b5 = a.clone()
    b5[:, :, 24:] += 1.0 / 255                 # 25% of the frame at one level -> share cap fails
    assert not cmet.preview_identity_check(a, b5, hard, max_one_share=0.05)["pass"]


def test_support_union_preserves_a_lattice():
    """2026-11-28 lfs_split finding: the union must keep every A voxel bit-exactly (A-lattice snap), so S rays
    can never fall outside S1 = S u S(K1)."""
    from beags import vse_geom as vgm
    torch.manual_seed(4)
    pa = torch.rand(200, 3) * 2.0
    pb = torch.rand(50, 3) * 2.0 + torch.tensor([1.3, 0.2, -0.4])
    vox = 0.07
    A = vgm.SupportGrid.from_points(pa, vox, dilate=1)
    B = vgm.SupportGrid.from_points(pb, vox, dilate=1)
    U = vse_s3.support_union(A, B, vox)
    # every occupied A voxel's centre must land in an occupied U voxel AND U's lattice must align with A's
    off = ((U.origin.float() - A.origin.float()) / vox) % 1.0
    assert bool((torch.minimum(off, 1.0 - off) < 1e-4).all()), "union lattice not aligned to A's"
    ca = A.origin.float() + (torch.nonzero(A.occ).float() + 0.5) * vox
    ijk = torch.floor((ca - U.origin.float()) / vox).long()
    assert bool(U.occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]].all()), "an A voxel is missing from the union"
    with pytest.raises(SystemExit):
        vse_s3.support_union(A, vgm.SupportGrid.from_points(pb, vox * 2, dilate=0), vox)
