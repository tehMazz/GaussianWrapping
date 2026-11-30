"""CPU tests of the lever-1 Qwen reference-binding probe (reply 26; GLOSSARY.md section 9 "Q-probe"), no GPU and
no network:
  - "request" writes valid v1 qwen jsons (vse_masks.read_request round-trip): the role prompt, the reference, seed
    and size are right per arm; Q3 carries true_cfg 2.5 and Q1/Q2 carry none; Q2's reference png exists and is
    smaller than the full key;
  - the yellow bbox grows 1.5x about its centre and clamps at the image borders; no yellow = loud refusal;
  - loud refusal (SystemExit) when the run dir lacks qwen/k1_request.json, when a variant code is unknown and when
    the grid is asked for before the edits exist;
  - the grid builder writes grid_qprobe.jpg + metrics.json from tiny synthetic images;
  - the identity guard (2026-11-28, mirror of vse_s3's k1_repaint guard): requests record the reference's sha256;
    re-running "request" unchanged keeps finished outputs (resume), while a changed request (seed, crop_grow)
    deletes exactly the arms it staled; "grid" refuses when an arm's stats.json disagrees with probe.json or is
    missing — a stale edit never passes for the new treatment.

GW env:
    cd <repo> && source slurm/common.sh
    PYTHONPATH=/leonardo_work/IscrC_EditGS/tmp_amazzucc/pylib_gw:$PYTHONPATH \\
        timeout 500 $PY -m pytest -q -p no:cacheprovider gaussian_wrapping/tests/test_qwen_probe.py
"""
import json
import os
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

GW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GW))
sys.path.insert(0, str(GW / "tests"))

from beags import vse_masks as vm  # noqa: E402

try:
    import vse_qwen_probe as qp    # imports vse_s1 / vse_s2 (GW env only, like test_compose's vse_s3)
except Exception:
    qp = None

needs_qp = pytest.mark.skipif(qp is None, reason="vse_qwen_probe not importable (GW env only)")

YELLOW = (0.9, 0.78, 0.12)        # Lab hue ~93 deg, C* ~78: inside composite_metrics' yellow class


def rand_img(H=52, W=78, seed=0):
    return torch.rand(3, H, W, generator=torch.Generator().manual_seed(seed))


def key_img(H=64, W=96, box=(20, 40, 40, 60)):
    """A grey gradient (never yellow: C* ~ 0) with a yellow block at box = (y0, y1, x0, x1)."""
    img = torch.linspace(0.2, 0.8, W).view(1, 1, W).expand(3, H, W).contiguous()
    y0, y1, x0, x1 = box
    img[:, y0:y1, x0:x1] = torch.tensor(YELLOW).view(3, 1, 1)
    return img


def save(path, t):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    Image.fromarray((t.permute(1, 2, 0).numpy() * 255).round().astype("uint8")).save(str(path))


def make_run(tmp_path, W=78, H=52):
    """A fake it-run (photo + k1_request.json, the shape vse_s3 k1_keep writes) and a fake S2 run (edited key)."""
    run, s2dir = tmp_path / "it1", tmp_path / "s2"
    photo = run / "k1" / "orig.png"
    save(photo, rand_img(H, W))
    key = s2dir / "key" / "keyframe_aligned.png"
    save(key, key_img())
    vm.write_request(str(run / "qwen" / "k1_request.json"), "qwen",
                     {"image": str(photo), "reference": str(key), "out": str(run / "qwen" / "k1" / "edit.png"),
                      "done": str(run / "qwen" / "k1" / "stats.json"), "width": W, "height": H})
    return str(run), str(s2dir)


# ====================================================================== request building
@needs_qp
def test_request_writes_valid_jsons(tmp_path):
    run, s2dir = make_run(tmp_path)
    out = str(tmp_path / "probe")
    reqs = qp.main(["request", "--run", run, "--s2run", s2dir, "--variants", "Q1,Q2,Q3", "--out", out])
    assert [os.path.basename(r) for r in reqs] == ["q1_request.json", "q2_request.json", "q3_request.json"]
    q1, q2, q3 = (vm.read_request(os.path.join(out, f"q{i}_request.json"), "qwen") for i in (1, 2, 3))
    for q in (q1, q2, q3):                               # shared: the K1 photo, its size, seed 0, the role prompt
        assert q["image"] == os.path.realpath(os.path.join(run, "k1", "orig.png"))
        assert (q["width"], q["height"], q["seed"]) == (78, 52, 0)
        assert q["prompt"] == qp.Q1_PROMPT and q["prompt"].startswith("Image 1 is the scene to edit.")
        assert os.path.exists(q["reference"])
    assert q1["reference"] == q3["reference"] == os.path.realpath(os.path.join(out, "ref_q1.png"))
    assert q2["reference"] == os.path.realpath(os.path.join(out, "ref_q2.png"))
    for q in (q1, q2, q3):                               # identity: every request records its reference's sha256
        assert q["reference_sha256"] == qp.sha256_file(q["reference"])
    assert q1["reference_sha256"] != q2["reference_sha256"]
    assert "true_cfg" not in q1 and "true_cfg" not in q2 and q3["true_cfg"] == 2.5
    # per-variant out/done live under the probe dir, never under the run's qwen/k1* step-graph names
    for q, name in ((q1, "q1"), (q2, "q2"), (q3, "q3")):
        assert q["out"] == os.path.join(out, name, "edit.png") and q["done"] == os.path.join(out, name, "stats.json")
    # Q2's reference is a real crop: smaller than the full key in both directions
    (wf, hf), (wc, hc) = Image.open(os.path.join(out, "ref_q1.png")).size, Image.open(q2["reference"]).size
    assert (wf, hf) == (96, 64) and wc < wf and hc < hf
    probe = json.load(open(os.path.join(out, "probe.json")))
    assert probe["variants"] == ["Q1", "Q2", "Q3"] and probe["bbox_q2"] is not None


@needs_qp
def test_request_refusals(tmp_path):
    run, s2dir = make_run(tmp_path)
    with pytest.raises(SystemExit, match="k1_request.json"):           # no it-run k1 request = a different probe
        qp.main(["request", "--run", str(tmp_path / "empty"), "--s2run", s2dir])
    with pytest.raises(SystemExit, match="unknown variant"):
        qp.main(["request", "--run", run, "--s2run", s2dir, "--variants", "Q1,Q9"])
    with pytest.raises(SystemExit, match="no K0 edited key"):
        qp.main(["request", "--run", run, "--s2run", str(tmp_path / "nos2")])


def fake_done(out, name, prompt=None, seed=0):
    """A finished arm the way cmd_qwen leaves it: edit.png + _grid.jpg, stats.json (the done file) last."""
    save(Path(out) / name / "edit.png", rand_img(seed=3))
    save(Path(out) / name / "edit_grid.jpg", rand_img(seed=3))
    json.dump({"prompt": qp.Q1_PROMPT if prompt is None else prompt, "seed": seed},
              open(os.path.join(out, name, "stats.json"), "w"))


@needs_qp
def test_request_identity_guard(tmp_path):
    """Mirror of the k1_repaint guard: an unchanged re-run keeps finished outputs (resume), a changed request
    deletes exactly the arms it staled — cmd_qwen resumes on the done file, so a kept stale edit would silently
    pass for the new treatment."""
    run, s2dir = make_run(tmp_path)
    out = str(tmp_path / "probe")
    args = ["request", "--run", run, "--s2run", s2dir, "--variants", "Q1,Q2", "--out", out]
    qp.main(args)
    for name in ("q1", "q2"):
        fake_done(out, name)
    qp.main(args)                                        # identical re-run: everything survives (resume)
    for name in ("q1", "q2"):
        assert os.path.exists(os.path.join(out, name, "stats.json"))
        assert os.path.exists(os.path.join(out, name, "edit.png"))
    qp.main(args + ["--crop_grow", "2.0"])               # only ref_q2's sha changes: q2 stale, q1 untouched
    assert os.path.exists(os.path.join(out, "q1", "stats.json"))
    for f in ("stats.json", "edit.png", "edit_grid.jpg"):
        assert not os.path.exists(os.path.join(out, "q2", f))
    fake_done(out, "q2")
    qp.main(args + ["--seed", "7"])                      # the seed is in every request: both arms stale
    for name in ("q1", "q2"):
        assert not os.path.exists(os.path.join(out, name, "stats.json"))
        assert not os.path.exists(os.path.join(out, name, "edit.png"))


# ====================================================================== bulldozer bbox
@needs_qp
def test_bbox_grow_and_clamp():
    # centred blob rows 20..40, cols 40..60 on 64x96: centre (50, 30), half sizes 10 * 1.5 = 15
    assert qp.bulldozer_bbox(key_img(box=(20, 40, 40, 60))) == (35, 15, 65, 45)
    # blob at the left/top corner: the grown box clamps at 0 and the far side stays inside the image
    x0, y0, x1, y1 = qp.bulldozer_bbox(key_img(box=(0, 20, 0, 20)))
    assert (x0, y0) == (0, 0) and x1 <= 96 and y1 <= 64 and x1 > 20 and y1 > 20
    # blob at the bottom/right corner clamps at W, H
    assert qp.bulldozer_bbox(key_img(box=(44, 64, 76, 96)))[2:] == (96, 64)
    with pytest.raises(SystemExit, match="no yellow"):                 # snow-only key: refuse, never crop blindly
        qp.bulldozer_bbox(torch.full((3, 64, 96), 0.9))


# ====================================================================== grid
@needs_qp
def test_grid_builder(tmp_path):
    run, s2dir = make_run(tmp_path)
    out = str(tmp_path / "probe")
    qp.main(["request", "--run", run, "--s2run", s2dir, "--variants", "Q1,Q2", "--out", out])
    with pytest.raises(SystemExit, match="missing image"):             # before the GPU job: loud, names the files
        qp.main(["grid", "--run", run, "--out", out])
    save(Path(run) / "qwen" / "k1" / "edit.png", rand_img(seed=1))     # Q0 = it1's existing edit
    for i, name in enumerate(("q1", "q2")):
        save(Path(out) / name / "edit.png", key_img(52, 78, (10, 30, 20, 50)) if i == 0 else rand_img(seed=2))
    with pytest.raises(SystemExit, match="stats.json missing"):        # edits without done files: unverifiable
        qp.main(["grid", "--run", run, "--out", out])
    for name in ("q1", "q2"):                                          # done files agreeing with probe.json
        json.dump({"prompt": qp.Q1_PROMPT, "seed": 0}, open(os.path.join(out, name, "stats.json"), "w"))
    mets = qp.main(["grid", "--run", run, "--out", out])
    assert os.path.exists(os.path.join(out, "grid_qprobe.jpg"))
    assert sorted(mets["variants"]) == ["Q0", "Q1", "Q2"]              # one entry per edited column, Q0 included
    assert "advisory" in mets and json.load(open(os.path.join(out, "metrics.json")))["variants"].keys() == \
        mets["variants"].keys()
    # the Q1 fake edit contains the yellow class, so its yellow entry carries pixel counts
    assert mets["variants"]["Q1"]["yellow"]["px_var"] > 0


@needs_qp
def test_grid_refuses_stale_stats(tmp_path):
    """An arm whose stats.json records another prompt/seed than probe.json is a stale treatment: the grid refuses
    loudly instead of presenting the old edit as the new arm (identity guard, 2026-11-28)."""
    run, s2dir = make_run(tmp_path)
    out = str(tmp_path / "probe")
    qp.main(["request", "--run", run, "--s2run", s2dir, "--variants", "Q1", "--out", out])
    save(Path(run) / "qwen" / "k1" / "edit.png", rand_img(seed=1))
    fake_done(out, "q1", prompt="the OLD it1 prompt, no roles stated")
    with pytest.raises(SystemExit, match="ANOTHER request"):
        qp.main(["grid", "--run", run, "--out", out])
    fake_done(out, "q1", seed=2)                                       # right prompt, wrong seed: still stale
    with pytest.raises(SystemExit, match="ANOTHER request"):
        qp.main(["grid", "--run", run, "--out", out])
    fake_done(out, "q1")                                               # matching done file: the grid builds
    mets = qp.main(["grid", "--run", run, "--out", out])
    assert os.path.exists(os.path.join(out, "grid_qprobe.jpg")) and sorted(mets["variants"]) == ["Q0", "Q1"]
