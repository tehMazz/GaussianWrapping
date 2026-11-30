#!/usr/bin/env python3
"""Check and collect the two models the pipeline produces, per scene: GW at ITER (30000) and BEA-GS at FT_ITER (33000).

The pipeline writes them into two separate model dirs, so "is the 30k still there as well as the 33k" is a question
you otherwise answer by hand. This script answers it, writes MODELS.txt next to the outputs, and can assemble a
self-contained tree to copy off the VM.

  30000  output/<METHOD>/<scene>/train/        the GW model (bilateral grid + hollowing)
         output/<METHOD>/<scene>/export/       the same, as a stock INRIA 3DGS PLY with the 3D filter baked in
  33000  output/<METHOD>/<scene>/beags/        the BEA-GS model: point_cloud.ply + labels.pt (per-Gaussian label)
         output/<METHOD>/<scene>/export_beags/ label_0.ply = scene after removal, label_<k>.ply = object k

Usage (from the repo root, after the pipeline):
  python scripts/bakerh/collect_models.py                       # check every scene, write MODELS.txt
  python scripts/bakerh/collect_models.py --scene TA_BLUE_MOTOR
  python scripts/bakerh/collect_models.py --copy /workspace/deliver   # also assemble a tree to copy off the VM
  python scripts/bakerh/collect_models.py --copy /workspace/deliver --hardlink   # same, without duplicating bytes

Env knobs, same names and defaults as scripts/bakerh/common.sh: OUTPUT, METHOD, SCENES, ITER, FT_ITER, LABEL.
Exit code 0 = every required artifact of every scene is present; 1 = something required is missing.
"""
import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0


def tree_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
    return total


def plan(base, it, ft_it, label):
    """The artifacts of one scene: (stage, relative path, required). Order is the order they are produced in."""
    return [
        # --- the GW model at ITER -------------------------------------------------------------------
        (f"{it}", f"train/point_cloud/iteration_{it}/point_cloud.ply", True),
        (f"{it}", "train/cfg_args", True),
        (f"{it}", "train/cameras.json", True),
        (f"{it}", "train/gs_stats.json", False),
        (f"{it}", f"train/point_cloud/iteration_{it}/labels.pt", True),   # written by beags_prepare
        (f"{it}", "train/beags/labeled_points.npz", False),
        (f"{it}", "export/point_cloud.ply", True),
        (f"{it}", "export/export_info.json", False),
        (f"{it}", "export/gsplat_check.json", False),
        (f"{it}", f"train/beags/metrics_{it}.json", False),
        # --- the BEA-GS model at FT_ITER ------------------------------------------------------------
        (f"{ft_it}", f"beags/point_cloud/iteration_{ft_it}/point_cloud.ply", True),
        (f"{ft_it}", f"beags/point_cloud/iteration_{ft_it}/labels.pt", True),
        (f"{ft_it}", "beags/cfg_args", True),
        (f"{ft_it}", "export_beags/point_cloud.ply", True),
        (f"{ft_it}", "export_beags/label_0.ply", True),
        (f"{ft_it}", f"export_beags/label_{label}.ply", True),
        (f"{ft_it}", f"beags/beags/metrics_{ft_it}.json", False),
        (f"{ft_it}", f"beags/renders_labels_{ft_it}", False),
        # --- inputs worth keeping with the models ---------------------------------------------------
        ("inputs", "masks", False),
    ]


def check_scene(base, it, ft_it, label):
    rows = []
    for stage, rel, required in plan(base, it, ft_it, label):
        p = os.path.join(base, rel)
        exists = os.path.exists(p)
        rows.append({
            "stage": stage, "path": rel, "required": required, "exists": exists,
            "bytes": tree_size(p) if exists else 0,
            "is_dir": os.path.isdir(p) if exists else False,
        })
    return rows


def hollow_metrics(base, ft_it):
    """Any hollow_metrics_<ft_it>*.json the hollow phase wrote (the suffix depends on HM_ARGS)."""
    d = os.path.join(base, "beags")
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d)
                  if f.startswith(f"hollow_metrics_{ft_it}") and f.endswith(".json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default=os.environ.get("OUTPUT", os.path.join(ROOT, "output")))
    ap.add_argument("--method", default=os.environ.get("METHOD", "gw_beags_dw" + os.environ.get("DW", "0.1")))
    ap.add_argument("--scene", action="append", default=None, help="repeatable; default = $SCENES")
    ap.add_argument("--iter", type=int, default=int(os.environ.get("ITER", 30000)))
    ap.add_argument("--ft_iter", type=int, default=int(os.environ.get("FT_ITER", 33000)))
    ap.add_argument("--label", type=int, default=int(os.environ.get("LABEL", 1)))
    ap.add_argument("--copy", metavar="DIR", default=None,
                    help="assemble a self-contained tree of the models under DIR/<method>/<scene>/")
    ap.add_argument("--hardlink", action="store_true", help="with --copy: hardlink instead of copying the bytes")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    scenes = a.scene or os.environ.get(
        "SCENES", "TA_BLUE_MOTOR PCV TA_TURBINE Compressor G35 COGEN1 COGEN2").split()
    root = os.path.join(a.output, a.method)

    manifest, failures, lines = {}, [], []
    def out(s=""):
        lines.append(s)
        if not a.quiet:
            print(s)

    out(f"models of method '{a.method}' under {root}")
    out(f"  GW model at iteration {a.iter}, BEA-GS model at iteration {a.ft_iter}, object label {a.label}")
    out()

    for scene in scenes:
        base = os.path.join(root, scene)
        if not os.path.isdir(base):
            out(f"=== {scene}: NOT RUN (no {base})")
            out()
            failures.append(f"{scene}: not run")
            continue
        rows = check_scene(base, a.iter, a.ft_iter, a.label)
        missing = [r for r in rows if r["required"] and not r["exists"]]
        got = [r for r in rows if r["exists"]]
        size30 = sum(r["bytes"] for r in rows if r["stage"] == str(a.iter) and r["exists"])
        size33 = sum(r["bytes"] for r in rows if r["stage"] == str(a.ft_iter) and r["exists"])
        status = "COMPLETE" if not missing else f"INCOMPLETE ({len(missing)} required missing)"
        out(f"=== {scene}: {status}")
        out(f"    iteration {a.iter}  {human(size30):>10}      iteration {a.ft_iter}  {human(size33):>10}")
        for r in rows:
            mark = "ok " if r["exists"] else ("MISSING" if r["required"] else "   -")
            size = human(r["bytes"]) if r["exists"] else ""
            out(f"    [{r['stage']:>6}] {mark:>7}  {r['path']:<52} {size:>10}")
        hm = hollow_metrics(base, a.ft_iter)
        if hm:
            out(f"    [{a.ft_iter:>6}] ok       hollow metrics: {', '.join(hm)}")
        if missing:
            failures.extend(f"{scene}: missing {r['path']}" for r in missing)
        out()
        manifest[scene] = {
            "status": status, "bytes_iter": size30, "bytes_ft_iter": size33,
            "hollow_metrics": hm, "artifacts": rows,
        }

        if a.copy:
            dst_base = os.path.join(a.copy, a.method, scene)
            for r in got:
                src, dst = os.path.join(base, r["path"]), os.path.join(dst_base, r["path"])
                os.makedirs(os.path.dirname(dst.rstrip("/")), exist_ok=True)
                if os.path.exists(dst):
                    continue
                if r["is_dir"]:
                    shutil.copytree(src, dst, symlinks=False)
                elif a.hardlink:
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
                else:
                    shutil.copy2(src, dst)
            out(f"    copied -> {dst_base}")
            out()

    # MODELS.txt next to the outputs, and the machine-readable manifest beside it
    os.makedirs(root, exist_ok=True)
    total30 = sum(m["bytes_iter"] for m in manifest.values())
    total33 = sum(m["bytes_ft_iter"] for m in manifest.values())
    out(f"totals over {len(manifest)} scene(s): iteration {a.iter} {human(total30)}, "
        f"iteration {a.ft_iter} {human(total33)}")
    if failures:
        out()
        out(f"{len(failures)} problem(s):")
        for f in failures:
            out(f"  {f}")
    else:
        out("every required artifact of every scene is present")

    with open(os.path.join(root, "MODELS.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(root, "MODELS.json"), "w") as fh:
        json.dump({"method": a.method, "iter": a.iter, "ft_iter": a.ft_iter, "label": a.label,
                   "output": root, "scenes": manifest, "problems": failures}, fh, indent=1)
    if not a.quiet:
        print(f"\nwrote {os.path.join(root, 'MODELS.txt')} and MODELS.json")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
