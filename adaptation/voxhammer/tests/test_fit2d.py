#!/usr/bin/env python
"""CPU tests for adaptation/fit2d.py on small synthetic images. They use the colour foreground rule (fg="colour"):
rembg is unreliable on flat synthetic shapes; one test fakes the rembg segmenter. Run with
    OMP_NUM_THREADS=1 python -m pytest -q adaptation/tests/test_fit2d.py
or plain: python adaptation/tests/test_fit2d.py"""
import json
import os
import sys
import tempfile

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fit2d  # noqa: E402

S = 256
BODY = (slice(60, 201), slice(30, 120))        # preserved part of the object
BUCKET = (slice(140, 191), slice(120, 171))    # the part to edit
MASK = (slice(110, 220), slice(120, 230))      # projected box (inside the image)
GREY, RED, BLUE = (80, 80, 80), (220, 30, 30), (30, 60, 200)


def scene():
    rgba = np.zeros((S, S, 4), np.uint8)
    rgba[..., :3] = 255
    for sl in (BODY, BUCKET):
        rgba[sl] = GREY + (255,)
    mask = np.zeros((S, S), bool)
    mask[MASK] = True
    return rgba, mask


def edit_from(rgba):
    return fit2d.on_white(rgba).copy()


def run(E, raw=None, rgba=None, mask=None, **t):
    if rgba is None:
        rgba, mask = scene()
    ctx = fit2d.prepare(rgba, mask, box_px=0, fg="colour")     # mask == box in these tests
    m, _ = fit2d.evaluate(ctx, E, raw)
    return m, fit2d.judge(m, fit2d.thresholds(**t))


def failed(j):
    return {c["name"] for c in j["checks"] if c["status"] == "fail"}


def test_dilate_disk_matches_brute_force():
    rng = np.random.default_rng(0)
    m = rng.random((40, 50)) > 0.97
    for r in (1, 3, 6):
        ref = np.zeros_like(m)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    sh = np.zeros_like(m)
                    sh[max(dy, 0):40 + min(dy, 0), max(dx, 0):50 + min(dx, 0)] = \
                        m[max(-dy, 0):40 - max(dy, 0), max(-dx, 0):50 - max(dx, 0)]
                    ref |= sh
        assert np.array_equal(fit2d.dilate_disk(m, r), ref), r


def test_dilate_square_matches_pil_maxfilter():
    rng = np.random.default_rng(1)
    m = rng.random((60, 70)) > 0.98
    pil = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * 4 + 1))) > 127
    assert np.array_equal(fit2d.dilate_square(m, 4), pil)


def test_erode_image_edge_counts_as_border():
    m = np.zeros((20, 20), bool)
    m[0:10, 5:15] = True
    assert fit2d.erode_disk(m, 2)[0, 10]                       # default: outside the image = inside the mask
    assert not fit2d.erode_disk(m, 2, outside=False)[0, 10]    # band: the image edge is a border


def test_edit_inside_mask_passes():
    rgba, _ = scene()
    E = edit_from(rgba)
    E[130:201, 135:211] = BLUE                     # new part, >= 9 px from every mask edge
    m, j = run(E, strict=True)
    assert m["cut_len"] == 0 and m["over_px"] == 0 and m["out_px"] == 0 and m["obj_chg_out"] == 0, m
    assert j["verdict"] == "pass", j


def test_cut_off_by_mask_border_warns_and_fails_strict():
    rgba, _ = scene()
    E = edit_from(rgba)
    E[110:220, 175:230] = BLUE                     # fills the box to its top, right and bottom edges
    raw = E.copy()
    raw[95:235, 175:250] = BLUE                    # inpainter's raw output: the part goes on past the box
    m, j = run(E, raw)
    assert m["cut_len"] > 24 and m["over_raw_px"] > 150, m
    assert j["verdict"] == "warn", j                # default: warning only
    _, js = run(E, raw, strict=True)
    assert js["verdict"] == "fail" and failed(js) == {"cut_len", "over_px"}, js


def test_thin_part_cut_on_two_walls_is_seen():
    # roof-like plate across the box, cut at both side walls; raw goes 6 px past each wall only
    rgba, mask = scene()
    E = edit_from(rgba)
    E[120:126, 120:230] = BLUE
    raw = E.copy()
    raw[120:126, 114:236] = BLUE
    m, j = run(E, raw, strict=True)
    assert 6 <= m["cut_len"] <= 10 and m["over_raw_px"] > 0, m  # absolute length (px, ~plate height + blur)
    assert j["verdict"] == "pass", j                              # 6 px tall, 6 px past: under the limits
    E2 = edit_from(rgba)
    E2[120:150, 120:230] = BLUE                                  # 30 px tall plate: cut along 2 x 30 px
    raw2 = E2.copy()
    raw2[120:150, 100:250] = BLUE
    m2, j2 = run(E2, raw2)
    assert m2["cut_len"] > 24 and m2["over_px"] > 150 and j2["verdict"] == "warn", (m2, j2)


def test_new_content_outside_the_box_fails():
    rgba, _ = scene()
    E = edit_from(rgba)
    E[140:191, 120:171] = RED                      # recolour inside the box
    E[10:60, 150:240] = BLUE                       # FLUX-like: a new object drawn well outside the box
    m, j = run(E)
    assert m["out_px"] > 200, m
    assert j["verdict"] == "fail" and "out_px" in failed(j), j


def test_change_outside_mask_fails_but_small_shift_does_not():
    rgba, _ = scene()
    E = edit_from(rgba)
    E[140:191, 135:160] = BLUE                     # fine edit inside the box
    E[70:110, 40:100] = RED                        # but the preserved body is redrawn outside the box
    m, j = run(E)
    assert m["obj_chg_out"] > 0.01, m
    assert j["verdict"] == "fail" and "obj_chg_out" in failed(j)
    tex = np.zeros((S, S, 4), np.uint8)            # textured body: a 1 px shift changes many pixels
    tex[..., :3] = 255
    tex[60:201, 30:120, :3] = ((np.indices((141, 90)).sum(0) % 6 < 3) * 150 + 40)[..., None]
    tex[60:201, 30:120, 3] = 255
    E = np.roll(fit2d.on_white(tex), 1, axis=1)
    m, j = run(E, rgba=tex, mask=scene()[1])
    assert m["obj_chg_out"] == 0 and j["verdict"] == "pass", (m, j)


def test_appearance_only_recolour_passes():
    rgba, _ = scene()
    E = edit_from(rgba)
    E[BUCKET] = RED                                # same silhouette, new colour
    m, j = run(E, keep_shape=True, strict=True)
    assert m["shape_iou"] > 0.95 and m["cut_len"] == 0, m
    assert j["verdict"] == "pass", j
    light = rgba.copy()
    light[BUCKET] = (235, 235, 235, 255)           # light object recoloured: alpha keeps it in the silhouette
    E = edit_from(light)
    E[BUCKET] = RED
    m, j = run(E, rgba=light, mask=scene()[1], keep_shape=True)
    assert m["shape_iou"] > 0.9 and j["verdict"] == "pass", (m, j)
    E2 = edit_from(rgba)
    E2[115:215, 120:225] = RED                     # "same shape" ignored: fills the box
    _, j2 = run(E2, keep_shape=True)
    assert j2["verdict"] == "fail" and "shape_iou" in failed(j2)


def test_add_part_touching_border_only_over_object_passes():
    # roof: box over the empty space above the body; its bottom edge lies on the body
    rgba = np.zeros((S, S, 4), np.uint8)
    rgba[..., :3] = 255
    rgba[100:221, 40:201] = GREY + (255,)
    mask = np.zeros((S, S), bool)
    mask[40:131, 30:211] = True
    E = fit2d.on_white(rgba).copy()
    E[60:131, 60:181] = BLUE                       # new part reaches the bottom border, where the render is the body
    m, j = run(E, rgba=rgba, mask=mask, strict=True)
    assert m["cut_len"] < 24 and m["obj_chg_out"] == 0, m
    assert j["verdict"] == "pass", j


def test_seg_kept_fails_when_rembg_drops_the_part():
    rgba, mask = scene()
    E = edit_from(rgba)
    E[125:205, 130:215] = (200, 200, 200)          # light-grey new part (like the FLUX plow blade)
    ctx = fit2d.prepare(rgba, mask, box_px=0, fg="colour")
    ctx["fg"] = "rembg"
    ctx["seg"] = lambda img: fit2d.on_white(rgba)[..., 0] < 128   # fake rembg: keeps the old body only
    m, _ = fit2d.evaluate(ctx, E)
    j = fit2d.judge(m, fit2d.thresholds())
    assert m["seg_kept"] < 0.5 and "seg_kept" in failed(j), (m, j)
    ctx["seg"] = lambda img: fit2d.fg_mask(img)                    # keeps everything
    m, _ = fit2d.evaluate(ctx, E)
    assert m["seg_kept"] > 0.9, m


def test_skipped_check_is_reported():
    rgba = np.zeros((S, S, 4), np.uint8)
    rgba[..., :3] = 255
    rgba[100:150, 100:150] = GREY + (255,)
    mask = np.zeros((S, S), bool)
    mask[80:170, 80:170] = True                    # the box covers the whole object: obj_chg_out has nothing
    E = fit2d.on_white(rgba).copy()
    E[100:150, 100:150] = RED
    m, j = run(E, rgba=rgba, mask=mask)
    assert m["obj_chg_out"] is None and j["verdict"] == "pass"
    assert any("obj_chg_out not checked" in r for r in j["reasons"]), j


def _write_run(d, edit, edit_size=None):
    rgba, mask = scene()
    os.makedirs(os.path.join(d, "images"), exist_ok=True)
    Image.fromarray(rgba).save(os.path.join(d, "images", "2d_render.png"))
    Image.fromarray(mask.astype(np.uint8) * 255).save(os.path.join(d, "images", "2d_mask.png"))
    im = Image.fromarray(edit)
    if edit_size:
        im = im.resize(edit_size, Image.LANCZOS)
    im.save(os.path.join(d, "images", "2d_edit.png"))


def test_cli_resizes_1024_flux_output_and_writes_outputs():
    rgba, _ = scene()
    E = edit_from(rgba)
    E[130:201, 135:211] = BLUE
    with tempfile.TemporaryDirectory() as d:
        _write_run(d, E, edit_size=(1024, 1024))   # FLUX returns 1024x1024 whatever the render size
        rc = fit2d.main(["--images", os.path.join(d, "images"), "--fg", "colour", "--box_px", "0"])
        r = json.load(open(os.path.join(d, "fit2d.json")))
        assert rc == 0 and r["verdict"] == "pass", r
        assert r["metrics"]["obj_chg_out"] < 0.01 and r["fg"] == "colour"
        assert Image.open(os.path.join(d, "fit2d.png")).size[0] > 0


def test_cli_fail_exit_code_and_force():
    rgba, _ = scene()
    E = edit_from(rgba)
    E[70:110, 40:100] = RED
    with tempfile.TemporaryDirectory() as d:
        _write_run(d, E)
        base = ["--images", os.path.join(d, "images"), "--quiet", "--fg", "colour"]
        assert fit2d.main(base) == fit2d.EXIT_FAIL
        assert fit2d.main(base + ["--force"]) == 0
        r = json.load(open(os.path.join(d, "fit2d.json")))
        assert r["verdict"] == "fail" and r["forced"] is True
        # a negative threshold switches the check off
        assert fit2d.main(base + ["--max_obj_chg_out", "-1"]) == 0


def test_auto_raw_follows_edit2d_src():
    with tempfile.TemporaryDirectory() as d:
        img = os.path.join(d, "images")
        os.makedirs(img)
        for sub in ("edit2d_qwen", "edit2d_qwen_s1"):
            os.makedirs(os.path.join(d, sub))
            open(os.path.join(d, sub, "raw_2d_edit.png"), "w").close()
        open(os.path.join(img, "inpainter.txt"), "w").write("qwen: x")
        edit = os.path.join(img, "2d_edit.png")
        assert fit2d._auto_raw(img, edit) == os.path.join(d, "edit2d_qwen", "raw_2d_edit.png")
        open(os.path.join(img, "edit2d_src.txt"), "w").write("edit2d_qwen_s1\n")
        assert fit2d._auto_raw(img, edit) == os.path.join(d, "edit2d_qwen_s1", "raw_2d_edit.png")
        open(os.path.join(img, "edit2d_src.txt"), "w").write("edit2d_flux\n")
        assert fit2d._auto_raw(img, edit) is None    # never a stale raw from another dir


def test_candidates_choose_first_clean_one():
    rgba, _ = scene()
    bad, good = edit_from(rgba), edit_from(rgba)
    bad[110:220, 175:230] = BLUE                   # cut off: warn
    good[130:201, 135:211] = BLUE                  # inside: pass
    with tempfile.TemporaryDirectory() as d:
        _write_run(d, bad)
        paths = []
        for i, e in enumerate((bad, good)):
            os.makedirs(os.path.join(d, f"edit2d_qwen_s{i}"))
            paths.append(os.path.join(d, f"edit2d_qwen_s{i}", "2d_edit.png"))
            Image.fromarray(e).save(paths[-1])
        base = ["--images", os.path.join(d, "images"), "--fg", "colour", "--box_px", "0"]
        rc = fit2d.main(base + ["--candidates", *paths])
        sel = json.load(open(os.path.join(d, "fit2d_select.json")))
        assert rc == 0 and sel["chosen"] == paths[1] and sel["verdict"] == "pass", sel
        assert os.path.exists(os.path.join(d, "edit2d_qwen_s1", "fit2d.png"))
        # only the cut-off one: it is still chosen (warn, exit 0); with --strict it fails
        assert fit2d.main(base + ["--candidates", paths[0], "--quiet"]) == 0
        assert fit2d.main(base + ["--candidates", paths[0], "--quiet", "--strict"]) == fit2d.EXIT_FAIL


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
