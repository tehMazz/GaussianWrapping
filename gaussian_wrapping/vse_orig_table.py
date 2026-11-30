"""Table of the s3_orig round (every fan-fit arm rerun with --fan_start orig, one folder per arm):

    python gaussian_wrapping/vse_orig_table.py [--root output/editing/vse/mip360_kitchen/s3_orig]

Per arm (s3_orig/<arm>/: ARM.txt, fan_fit/metrics.json, metrics_fan.json, warp_eval_fan/metrics.json):
  key PSNR at K0 and its drop vs the S2 key fit (38.49 dB), L_fs (front vs the edit-aware teacher + behind vs D0),
  clean edit = render vs the warped edit on covered pixels (near / far held-out cameras),
  keep clean = render vs the ORIGINAL render on the uncovered keep pixels (far), far glitter px (covered / uncovered),
  rows, fit seconds; and, where s3_orig/_keystart_gate_*/metrics.json has a model of the same name, the same gate
  numbers of the OLD key-start arm (S2 key fit, then the fan fit) for comparison. Writes <root>/TABLE.md, table.json.
"""
import argparse
import glob
import json
import os


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def gate_sets(m, name):
    """vse_coverage metrics.json -> the gate sets of model `name` ({set: {clean_edit_psnr, keep_clean_psnr, ...}})."""
    if not m:
        return None
    g = (m.get("gate") or {}).get("models", {}).get(name)
    return g["sets"] if g else None


def row(root, arm, kgate):
    d = os.path.join(root, arm)
    ff, mf = jl(os.path.join(d, "fan_fit", "metrics.json")), jl(os.path.join(d, "metrics_fan.json"))
    we = jl(os.path.join(d, "warp_eval_fan", "metrics.json"))
    flags = open(os.path.join(d, "ARM.txt")).read().split(":", 1)[1].strip() if os.path.exists(
        os.path.join(d, "ARM.txt")) else ""
    r = {"arm": arm, "flags": flags, "done": mf is not None}
    if ff:
        r["fit_s"] = ff["fit"].get("seconds")
        r["rows"] = ff["fit"].get("rows_end")
    if mf:
        k0 = mf["replay"]["per_arc"]["K0"]
        r["key_psnr"], r["key_drop"] = k0["psnr_now"], k0["drop_db"]
        geo = mf["geometry"]["now"]
        r["lfs"] = (geo.get("heldout_train_edit") or geo["heldout_train"])["share"]
    gs = gate_sets(we, "fan")
    if gs:
        r.update({"near_clean": gs["near"]["clean_edit_psnr"], "far_clean": gs["far"]["clean_edit_psnr"],
                  "far_keep": gs["far"]["keep_clean_psnr"], "far_keep_m": gs["far"]["keep_clean_psnr_margin"],
                  "far_glitter": gs["far"]["glitter_px"]})
        fs = we["models"]["fan"]["sets"]["far"]
        r["far_glitter_cov"], r["far_glitter_unc"] = fs["glitter_covered_px"], fs["glitter_uncovered_px"]
    ks = None
    for m in kgate:
        ks = ks or gate_sets(m, arm)
    if ks:
        r.update({"ks_near_clean": ks["near"]["clean_edit_psnr"], "ks_far_clean": ks["far"]["clean_edit_psnr"],
                  "ks_far_keep": ks["far"]["keep_clean_psnr"], "ks_far_glitter": ks["far"]["glitter_px"]})
    return r


def f(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="output/editing/vse/mip360_kitchen/s3_orig")
    a = p.parse_args()
    kgate = [jl(x) for x in sorted(glob.glob(os.path.join(a.root, "_keystart_gate_*", "metrics.json")))]
    arms = sorted(x for x in os.listdir(a.root) if os.path.isfile(os.path.join(a.root, x, "ARM.txt")))
    rows = [row(a.root, x, kgate) for x in arms]
    json.dump(rows, open(os.path.join(a.root, "table.json"), "w"), indent=1)
    hdr = ("| arm | key PSNR (drop vs 38.49) | L_fs | near clean edit | far clean edit (key-start) | far keep clean "
           "(key-start) | far glitter px: cov / unc (key-start total) | rows | flags |")
    lines = [hdr, "|" + "---|" * 9]
    done = [r for r in rows if r["done"]]
    for r in sorted(done, key=lambda r: -(r.get("far_clean") or 0)):
        lines.append(
            f"| {r['arm']} | {f(r.get('key_psnr'))} ({f(r.get('key_drop'))}) | {f(100 * r['lfs'] if r.get('lfs') is not None else None)}% "
            f"| {f(r.get('near_clean'))} | {f(r.get('far_clean'))} ({f(r.get('ks_far_clean'))}) "
            f"| {f(r.get('far_keep'))} ({f(r.get('ks_far_keep'))}) "
            f"| {f(r.get('far_glitter_cov'))} / {f(r.get('far_glitter_unc'))} ({f(r.get('ks_far_glitter'))}) "
            f"| {f(r.get('rows'))} | `{r['flags']}` |")
    todo = [r["arm"] for r in rows if not r["done"]]
    if todo:
        lines.append(f"\nNot finished: {', '.join(todo)}")
    open(os.path.join(a.root, "TABLE.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
