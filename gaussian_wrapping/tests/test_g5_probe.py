"""CPU tests of the G5 key-only removal-inpainting probe (G5 probe / replies 45-47 / HANDOFF_INPAINT section 7;
GLOSSARY.md section 9 "G5 probe"), no GPU and no network:
  - hole-mask construction: hole = dilate(silhouette, 8) UNION residue; "lower" residue stays in the silhouette's
    lower half (dilated), "stats" flags the planted dark smear and not the clean table;
  - the K-obs predicate: hole AND s >= bar AND warp-valid AND not residue — each term individually decisive;
  - "request" writes the two A/B qwen jsons (vse_masks.read_request round-trip) with per-form prompt / reference /
    seed; form (ii)'s input is keep_rgb with the G region flat grey and the rest untouched; the identity guard
    deletes a stale edit when the request changes and keeps it when it does not;
  - "compose" keeps the hard K bit-exact, pastes the edit in the G interior, writes the grid + advisory metrics,
    and refuses (SystemExit) a stats.json generated under another prompt/seed and a missing edit;
  - "prep" refuses cleanly without a GPU (subprocess: nonzero exit naming the slurm script), and --help style
    misuse refuses with usage.

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 550 $PY -m pytest gaussian_wrapping/tests/test_g5_probe.py -q -p no:cacheprovider
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))

from beags import vse_masks as vm  # noqa: E402

try:
    import vse_g5_probe as g5      # imports vse_s1 / vse_s2 (GW env only, like test_qwen_probe)
except Exception:
    g5 = None

needs_g5 = pytest.mark.skipif(g5 is None, reason="vse_g5_probe not importable (GW env only)")

H, W = 64, 96


def rect_sil(y0=20, y1=44, x0=30, x1=66):
    sil = torch.zeros(H, W, dtype=torch.bool)
    sil[y0:y1, x0:x1] = True
    return sil


def save(path, t):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")).save(str(path))


def save_mask(path, m):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    Image.fromarray(m.numpy().astype("uint8") * 255).save(str(path))


# ====================================================================== hole mask
@needs_g5
def test_hole_is_dilated_sil_union_residue():
    sil = rect_sil()
    rgb = torch.full((3, H, W), 0.6)
    hole, res = g5.build_hole(sil, rgb, hole_dilate=8, residue_mode="lower", residue_dilate=12)
    assert bool((vm.dilate(sil, 8) & ~hole).sum() == 0)          # hole is a superset of the dilation
    assert bool((res & ~hole).sum() == 0)                        # and of the residue
    assert torch.equal(hole, vm.dilate(sil, 8) | res)


@needs_g5
def test_residue_lower_covers_contact_half_only():
    sil = rect_sil(y0=20, y1=44)                                 # centroid row ~31
    res = g5.residue_lower(sil, dilate_px=0)                     # undilated: exactly the lower-half silhouette
    assert bool(res[32:44].any()) and not bool(res[:31].any())
    res12 = g5.residue_lower(sil, dilate_px=12)
    assert bool((res & ~res12).sum() == 0) and int(res12.sum()) > int(res.sum())
    assert not bool(g5.residue_lower(torch.zeros(H, W, dtype=torch.bool)).any())   # empty silhouette -> empty


@needs_g5
def test_residue_stats_flags_planted_smear():
    sil = rect_sil()
    rgb = torch.full((3, H, W), 0.6)
    rgb[:, 40:44, 40:56] = 0.05                                  # a dark smear at the contact
    res = g5.residue_stats(sil, rgb)
    assert bool(res[40:44, 40:56].all())                         # the smear is flagged
    assert not bool(g5.residue_stats(sil, torch.full((3, H, W), 0.6)).any())       # clean table -> nothing


# ====================================================================== K-obs predicate
@needs_g5
def test_kobs_each_term_decisive():
    hole = rect_sil(10, 54, 10, 86)
    s = torch.zeros(H, W)
    s[12:40, 12:40] = 0.5                                        # strong observed evidence, upper-left
    valid = torch.ones(H, W, dtype=torch.bool)
    valid[:, 30:] = False                                        # warp colour only on the left
    res = torch.zeros(H, W, dtype=torch.bool)
    res[30:40, 12:30] = True                                     # residue strip
    k = g5.kobs_mask(hole, s, valid, res, s_hi=0.35)
    assert bool(k[13, 13]) and bool((k & ~hole).sum() == 0)
    assert not bool(k[13, 35])                                   # warp-invalid -> never K-obs
    assert not bool(k[45, 13])                                   # s below the bar -> never K-obs
    assert not bool(k[32, 13])                                   # residue -> always G
    assert not bool(k[5, 5])                                     # outside the hole
    assert bool(g5.kobs_mask(hole, s, valid, res, s_hi=0.51).sum() == 0)   # the bar binds


# ====================================================================== fixtures for request / compose
def fake_prep(out):
    """A minimal finished-prep dir: keep_rgb with a planted texture, a centred G region, masks + prep.json."""
    out = Path(out)
    torch.manual_seed(0)
    keep = torch.rand(3, H, W)
    sil = rect_sil()
    hole = vm.dilate(sil, 4)
    kobs = hole.clone()
    kobs[:, : W // 2] = False
    gm = hole & ~kobs
    photo = torch.rand(3, H, W)
    ref = torch.rand(3, H, W)
    save(out / "key_photo.png", photo)
    save(out / "keep_rgb.png", keep)
    save(out / "reference.png", ref)
    save(out / "removal_render.png", keep)     # reply 52 gates: the same-view reference pair
    for n, m in (("hole", hole), ("kobs", kobs), ("g_mask", gm)):
        save_mask(out / f"{n}.png", m)
    prep = {"model": "synthetic", "iteration": 0, "W": W, "H": H, "key": "k0", "ref": "r0",
            "key_photo": str(out / "key_photo.png"), "reference": str(out / "reference.png"),
            "ref_deviation": "synthetic test prep", "obj_label": 1,
            "key_choice": {"mode": "flag"}, "ref_choice": {"mode": "flag"}}
    (out / "prep.json").write_text(json.dumps(prep))
    return gm


@needs_g5
def test_request_writes_ab_forms(tmp_path):
    gm = fake_prep(tmp_path)
    g5.main(["request", "--out", str(tmp_path), "--seed", "3"])
    qdir = tmp_path / "qwen"
    reqs = {}
    for form, name in g5.ARM_FILE.items():
        assert name.startswith("q"), "slurm/qwen_probe.sh globs q*_request.json"
        reqs[form] = vm.read_request(str(qdir / f"{name}_request.json"), "qwen")
    a, b = reqs["G5-A"], reqs["G5-B"]
    assert a["prompt"] == g5.PROMPT_A and b["prompt"] == g5.PROMPT_B and a["prompt"] != b["prompt"]
    assert a["seed"] == b["seed"] == 3 and a["width"] == W and a["height"] == H
    assert os.path.realpath(a["image"]) == os.path.realpath(str(tmp_path / "key_photo.png"))
    assert a["reference"] == b["reference"] and os.path.exists(a["reference"])
    assert a["reference_sha256"] == g5.sha256_file(a["reference"])
    # form (ii)'s input: G flat grey, everything else bit-exact keep_rgb
    import vse_s2 as s2
    inp = s2.load_img(b["image"])
    keep = s2.load_img(str(tmp_path / "keep_rgb.png"))
    grey = round(g5.GREY * 255) / 255
    assert torch.allclose(inp[:, gm], torch.full_like(inp[:, gm], grey), atol=1 / 255)
    assert torch.equal(inp[:, ~gm], keep[:, ~gm])
    probe = json.loads((qdir / "probe.json").read_text())
    assert set(probe["arm_specs"]) == {"G5-A", "G5-B", "G5-A2"}
    assert probe["arm_specs"]["G5-A2"]["reference"] == ""      # reply 52: A' runs WITHOUT a reference
    assert probe["arm_specs"]["G5-A"]["reference"] != ""


@needs_g5
def test_request_identity_guard(tmp_path):
    fake_prep(tmp_path)
    g5.main(["request", "--out", str(tmp_path)])
    qdir = tmp_path / "qwen"
    edit = qdir / g5.ARM_FILE["G5-A"] / "edit.png"
    save(edit, torch.rand(3, H, W))
    (qdir / g5.ARM_FILE["G5-A"] / "stats.json").write_text("{}")
    g5.main(["request", "--out", str(tmp_path)])                 # unchanged request: outputs kept (resume)
    assert edit.exists()
    g5.main(["request", "--out", str(tmp_path), "--seed", "7"])  # changed seed: stale edit deleted
    assert not edit.exists() and not (qdir / g5.ARM_FILE["G5-A"] / "stats.json").exists()


def finish_qwen(tmp_path, seed=0):
    """Fake the Qwen job: per form an edit.png + a stats.json matching the request (as cmd_qwen writes them)."""
    qdir = tmp_path / "qwen"
    torch.manual_seed(9)
    for form, name in g5.ARM_FILE.items():
        req = json.loads((qdir / f"{name}_request.json").read_text())
        save(qdir / name / "edit.png", torch.rand(3, H, W))
        (qdir / name / "stats.json").write_text(json.dumps({"prompt": req["prompt"], "seed": req["seed"]}))


@needs_g5
def test_compose_keeps_hard_k_bitexact(tmp_path):
    gm = fake_prep(tmp_path)
    g5.main(["request", "--out", str(tmp_path)])
    finish_qwen(tmp_path)
    mets = g5.main(["compose", "--out", str(tmp_path), "--band_px", "8"])
    import vse_s2 as s2
    keep = s2.load_img(str(tmp_path / "keep_rgb.png"))
    for form, name in g5.ARM_FILE.items():
        comp = s2.load_img(str(tmp_path / "compose" / f"comp_{name}.png"))
        hard = vm.erode(~gm, 8)
        assert torch.equal(comp[:, hard], keep[:, hard]), f"{form}: hard K not bit-exact"
        edit = s2.load_img(str(tmp_path / "qwen" / name / "edit.png"))
        core = vm.erode(gm, 1)
        assert torch.equal(comp[:, core], edit[:, core]), f"{form}: G interior is not the edit"
        assert mets["forms"][form]["hard_k_bitexact"]
    assert (tmp_path / "compose" / "grid_g5probe.jpg").exists()
    assert (tmp_path / "compose" / "metrics.json").exists()


@needs_g5
def test_compose_refuses_stale_or_missing(tmp_path):
    fake_prep(tmp_path)
    g5.main(["request", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="Qwen job"):            # no edits yet
        g5.main(["compose", "--out", str(tmp_path)])
    finish_qwen(tmp_path)
    sp = tmp_path / "qwen" / g5.ARM_FILE["G5-A"] / "stats.json"
    sp.write_text(json.dumps({"prompt": "another prompt", "seed": 0}))
    with pytest.raises(SystemExit, match="ANOTHER request"):     # stale edit never passes for the new treatment
        g5.main(["compose", "--out", str(tmp_path)])


@needs_g5
def test_band_blend_mirror_contract():
    torch.manual_seed(1)
    edit, keep = torch.rand(3, H, W), torch.rand(3, H, W)
    K = ~rect_sil()
    out, hard, band = g5.band_blend(edit, keep, K, 4)
    assert torch.equal(out[:, hard], keep[:, hard])              # hard K bit-exact
    assert torch.equal(out[:, ~K], edit[:, ~K])                  # outside K the edit
    w_band = (out - keep)[:, band].abs()                         # band strictly between the two
    assert bool((w_band <= (edit - keep)[:, band].abs() + 1e-6).all())


# ====================================================================== arc+fit SMOKE pure helpers (reply 53)
@needs_g5
def test_fit_plane_on_synthetic_ring():
    """Must-have 1: the support-plane fit recovers a known plane from noisy ring depths with outliers."""
    torch.manual_seed(0)
    xy = torch.rand(400, 2) * 2 - 1
    pts = torch.stack([xy[:, 0], xy[:, 1], torch.full((400,), 2.0) + torch.randn(400) * 0.002], 1)
    pts[:40, 2] += 0.5                                           # 10% outliers (clutter above the table)
    n, d, inl = g5.fit_plane(pts, thresh=0.01, ref=torch.tensor([0.0, 0.0, 5.0]))
    assert abs(float(n[2])) > 0.999 and float(n[2]) > 0          # oriented: the ref point is on the positive side
    assert abs(d / float(n[2]) - 2.0) < 0.01                     # plane at z = 2
    assert int(inl.sum()) >= 300 and not bool(inl[:40].any())    # the outliers are out
    with pytest.raises(SystemExit, match="ring"):                # loud refusal on a dead ring
        g5.fit_plane(pts[:2], thresh=0.01)


@needs_g5
def test_plane_seeds_at_plane_depth():
    """Must-have 1: seeds land AT the plane depth on every stride-th G pixel, colours from the composite,
    spacing = t x stride / fx (the vg.seed_points footprint rule)."""
    h, w = 16, 20
    origin = torch.zeros(3)
    ys, xs = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    fx = 10.0
    dirs = torch.stack([(xs - w / 2) / fx, (ys - h / 2) / fx, torch.ones(h, w)], -1)   # z-component 1: t = depth
    n, d = torch.tensor([0.0, 0.0, 1.0]), 2.0                    # the table at z = 2
    mask = torch.zeros(h, w, dtype=torch.bool)
    mask[4:12, 6:14] = True
    rgb = torch.rand(3, h, w)
    seeds, cnt = g5.plane_seeds(origin, dirs, n, d, mask, rgb, stride=2, fx=fx)
    assert cnt == seeds["xyz"].shape[0] == 4 * 4                 # every 2nd pixel of the 8x8 G block
    assert torch.allclose(seeds["xyz"][:, 2], torch.full((cnt,), 2.0), atol=1e-5)      # AT the plane depth
    assert torch.allclose(seeds["spacing"], torch.full((cnt,), 2.0 * 2 / fx), atol=1e-5)
    assert bool((seeds["rgb"] >= 0).all()) and bool((seeds["rgb"] <= 1).all())
    none, zero = g5.plane_seeds(origin, dirs, n, d, torch.zeros(h, w, dtype=torch.bool), rgb)
    assert none is None and zero == 0                            # empty G -> no seeds
    # a plane behind the camera gives t <= 0 everywhere -> no seeds (plane_ray_depth zeroes them)
    none2, _ = g5.plane_seeds(origin, dirs, n, -2.0, mask, rgb)
    assert none2 is None


@needs_g5
def test_replay_hole_mask_assertion():
    """Must-have 3: replay W is 0 inside the hole silhouette + 8 px (asserted loudly on a leak)."""
    sil = rect_sil()
    W_ = g5.replay_weight(sil, grow=8)
    assert float(W_[vm.dilate(sil, 8)].sum()) == 0.0
    assert float(W_[~vm.dilate(sil, 8)].min()) == 1.0
    assert g5.assert_replay_masked(W_, sil, grow=8, name="ok")
    leak = W_.clone()
    leak[32, 40] = 1.0                                           # a pixel inside the silhouette leaks weight
    with pytest.raises(SystemExit, match="replay"):
        g5.assert_replay_masked(leak, sil, grow=8, name="leaky")


@needs_g5
def test_frame_keep_rule():
    """Must-have 2: per-frame K = hole AND (K-obs reprojection valid OR key-composite reprojection valid),
    G = the rest of the hole; cls per the vace_probe contract (0 = K, 1 = B ring, 2 = G)."""
    hole = rect_sil(10, 50, 10, 80)
    kv = torch.zeros(H, W, dtype=torch.bool)
    kv[10:50, 10:40] = True                                      # K-obs warp lands left
    cv = torch.zeros(H, W, dtype=torch.bool)
    cv[10:50, 35:60] = True                                      # composite warp lands middle
    K_in, G, cls = g5.frame_keep(hole, kv, cv, ring_px=4)
    assert bool(K_in[20, 20]) and bool(K_in[20, 50])             # either source keeps
    assert bool(G[20, 70]) and not bool(K_in[20, 70])            # neither -> G
    assert not bool(K_in[5, 5]) and not bool(G[5, 5])            # outside the hole: neither mask
    assert torch.equal(G, hole & ~K_in)
    assert int(cls[20, 70]) == 2 and int(cls[20, 20]) == 0       # G = 2, K = 0
    band = vm.dilate(G, 4) & ~G
    assert bool((cls[band] == 1).all())                          # the B ring = 1
    # validity outside the hole never creates K inside nothing
    assert bool((K_in & ~hole).sum() == 0)


@needs_g5
def test_gate_drop_logic():
    """Must-have 2's same-view gate drop: frames under the bar are dropped; `always` frames never are."""
    ratios = {0: 0.1, 1: 0.9, 2: 0.4, 3: 0.51, 4: 1.2}
    kept, dropped = g5.gate_frames(ratios, bar=0.5, always=(0,))
    assert kept == [0, 1, 3, 4] and dropped == [2]
    kept2, dropped2 = g5.gate_frames(ratios, bar=0.5, always=())
    assert kept2 == [1, 3, 4] and dropped2 == [0, 2]
    kept3, _ = g5.gate_frames({}, bar=0.5)
    assert kept3 == []


@needs_g5
def test_smoke_refuses_without_gpu_or_prereqs(tmp_path):
    """The smoke subcommands refuse loudly: no GPU names the slurm stage; smoke_fit without smoke_prep names it."""
    if torch.cuda.is_available():
        pytest.skip("GPU present: the no-GPU refusal is a login-node property")
    for sub in ("smoke_prep", "smoke_fit", "smoke_eval"):
        r = subprocess.run([sys.executable, str(GW / "vse_g5_probe.py"), sub, "-m", str(tmp_path)],
                           capture_output=True, text=True)
        assert r.returncode != 0
        assert "slurm/g5_probe.sh" in (r.stdout + r.stderr), sub
    with pytest.raises(SystemExit, match="smoke_prep"):
        g5.load_smoke_prep(str(tmp_path))


# ====================================================================== refusals (subprocess: the real CLI)
@needs_g5
def test_prep_refuses_without_gpu(tmp_path):
    if torch.cuda.is_available():
        pytest.skip("GPU present: the no-GPU refusal is a login-node property")
    r = subprocess.run([sys.executable, str(GW / "vse_g5_probe.py"), "prep", "-m", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "slurm/g5_probe.sh" in (r.stdout + r.stderr)          # loud refusal names the job script


@needs_g5
def test_unknown_subcommand_refuses(tmp_path):
    with pytest.raises(SystemExit, match="prep|request|compose"):
        g5.main(["frobnicate"])
    with pytest.raises(SystemExit, match="prep first"):
        g5.main(["request", "--out", str(tmp_path / "nowhere")])
