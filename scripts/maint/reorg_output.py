#!/usr/bin/env python3
"""Group output/ into a hierarchy (2026-11-27). Phases, one process each (600 s CPU limit on the login node):
  plan    print the moves                         links   scan symlinks (before move) -> output/REORG_links.json
  move    rename dirs, write output/REORG_LOG.json relink  rewrite the scanned symlinks for their new place/target
  text    rewrite path strings in small text files: python reorg_output.py text <file or dir>...
Path mapping is by longest original prefix; it is idempotent (no new path starts with an old one + boundary)."""
import json, os, re, sys

ROOT = "/leonardo_work/IscrC_EditGS/repos/CVPR2027/InpaintingPaper/BEA-GS_GWrap"
OUT = os.path.join(ROOT, "output")
G = {
    "recon": "gw_beags gw_beags_final gw_beags_meshocc gw_beags_v2 gw_today gw_today_smoke gwmesh pgsr pgsr_smoke "
             "mono_prior artifixer by_dataset seed2gs",
    "recon/ablations": "gw_beags_v2_b6 gw_beags_v2_b7 gw_beags_v2_b9 gw_beags_v2_fb gw_beags_v2_gsa gw_beags_v2_mono_n "
                       "gw_beags_v2_noreset gw_beags_v2_stock gw_mono_n gw_mono_nd gw_mono_nd_smoke depthfix diag_atoms "
                       "ftprobe gw_beags_dw0 gw_photoft",
    "editing": "vse vace voxhammer omni3dedit editsplat final_edit_pick",
    "completion": "complete complete_gs complete_invert complete_lsrm complete_mesh complete_union complete_voxhammer "
                  "complete_compare",
    "figures": "compare compare_smoke recap_page",
}
MAP = {n: f"{g}/{n}" for g, ns in G.items() for n in ns.split()}
MAP.update({"smoke": "smoke_tests/gw", "smoke_gsa": "smoke_tests/gw_gsa", "smoke_v2": "smoke_tests/gw_v2"})
S3 = "vse/mip360_kitchen/s3"
S3G = {"x1": "render render_km025 render_km1 render_x0 render_x0eval render_x1 render_x1e coverage_x0eval",
       "b1": "b1_aniso b1_base0 b1_base1 b1_clamp b1_eval streak_b1",
       "r2": "r2_base r2_eval r2_w025 r2_w1 r2_w1s2",
       "r3": "r3_unc05 r3_unc1 touch_r3_unc05",
       "r4": "r4_eval r4_gate01 r4_keep1 r4_keep10 r4_keep1_gate01",
       "videos": "video_key video_r2_w1s2 video_r3_unc05 video_r3_unc1 video_r4_gate01 video_r4_keep1 video_r4_keep10 "
                 "video_r4_keep1_gate01 video_render_x0eval"}
INNER = {f"{S3}/{n}": f"{S3}/{g}/{n}" for g, ns in S3G.items() for n in ns.split()}
FULL = dict(MAP)                       # original rel path -> new rel path
for o, n in INNER.items():
    FULL[o] = MAP["vse"] + n[len("vse"):]

def new_rel(rel):
    best = max((k for k in FULL if rel == k or rel.startswith(k + "/")), key=len, default=None)
    return rel if best is None else FULL[best] + rel[len(best):]

B = r"(?=[/\"'\s,;:)\]}<>|`*]|$)"
def _alt(keys): return "|".join(sorted((re.escape(k) for k in keys), key=len, reverse=True))
RX_TOP = re.compile(r"(?<![A-Za-z0-9_])output/(" + _alt(MAP) + ")" + B)
RX_IN = re.compile(r"(mip360_kitchen/s3)/(" + _alt(n.split("/")[-1] for n in INNER) + ")" + B)
SUB = {o.split("/")[-1]: n.split("/")[-2] for o, n in INNER.items()}

def rewrite(s):
    s = RX_TOP.sub(lambda m: "output/" + MAP[m.group(1)], s)
    return RX_IN.sub(lambda m: f"{m.group(1)}/{SUB[m.group(2)]}/{m.group(2)}", s)

def moves():
    mv = [(f"{S3}/{n}", f"{S3}/{g}/{n}") for g, ns in S3G.items() for n in ns.split()]
    mv += list(MAP.items())
    return [(o, n) for o, n in mv if os.path.lexists(os.path.join(OUT, o))]

TEXT_EXT = (".json", ".txt", ".md", ".html", ".sh", ".yaml", ".yml", ".log", ".csv", ".py", ".cfg", ".tex", ".js")

def main():
    ph = sys.argv[1]
    if ph == "plan":
        for o, n in moves(): print(f"{o:45s} -> {n}")
    elif ph == "links":
        rec = []
        for dp, dns, fns in os.walk(OUT):
            for x in dns + fns:
                p = os.path.join(dp, x)
                if os.path.islink(p):
                    t = os.readlink(p)
                    rec.append([p, t, os.path.normpath(os.path.join(dp, t))])
            dns[:] = [d for d in dns if not os.path.islink(os.path.join(dp, d))]
        json.dump(rec, open(os.path.join(OUT, "REORG_links.json"), "w"))
        print(len(rec), "links")
    elif ph == "move":
        log = []
        for o, n in moves():
            src, dst = os.path.join(OUT, o), os.path.join(OUT, n)
            assert not os.path.lexists(dst), dst
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.rename(src, dst); log.append([o, n])
        json.dump(log, open(os.path.join(OUT, "REORG_LOG.json"), "w"), indent=1)
        print(len(log), "moved")
    elif ph == "relink":
        def m(abspath):
            if abspath == OUT or not abspath.startswith(OUT + "/"): return abspath
            return os.path.join(OUT, new_rel(abspath[len(OUT) + 1:]))
        n = 0
        for p, t, ta in json.load(open(os.path.join(OUT, "REORG_links.json"))):
            np_, nta = m(p), m(ta)
            nt = nta if os.path.isabs(t) else os.path.relpath(nta, os.path.dirname(np_))
            if not os.path.islink(np_): print("missing", np_); continue
            if nt != t: os.remove(np_); os.symlink(nt, np_); n += 1
        print(n, "relinked")
    elif ph == "text":
        n = 0
        for a in sys.argv[2:]:
            files = [a] if os.path.isfile(a) else [os.path.join(dp, f) for dp, _, fs in os.walk(a) for f in fs
                                                   if f.endswith(TEXT_EXT) or f == "cfg_args"]
            for f in files:
                if os.path.islink(f) or os.path.getsize(f) > 8_000_000: continue
                try: s = open(f, encoding="utf-8").read()
                except (UnicodeDecodeError, OSError): continue
                r = rewrite(s)
                if r != s: open(f, "w", encoding="utf-8").write(r); n += 1; print(f)
        print(n, "files rewritten", file=sys.stderr)

if __name__ == "__main__":
    main()
