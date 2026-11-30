"""Build the SI results page (HANDOFF_SCENE_INPAINT deliverable 1) from docs/scene_inpaint/page.json.

page.json: {"title", "updated", "intro_html", "sections": [{"id", "title", "html", "items": [
   {"img": <path>, "caption"} | {"video": <path>, "caption"} | {"html": "..."}]}], "recap_html"}
Images are downscaled to <= 1800 px wide JPEG into docs/scene_inpaint/page/assets/ (videos copied). Output:
docs/scene_inpaint/page/index.html + assets; publish with the Artifact tool (files = assets).
"""
import hashlib
import html
import json
import os
import shutil
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "page")
AS = os.path.join(OUT, "assets")
FFMPEG = "/leonardo_scratch/fast/IscrC_EditGS/envs/aurafusion_official/bin/ffmpeg"

CSS = """
:root{--bg:#f6f7f5;--panel:#ffffff;--fg:#1d2321;--muted:#5d6763;--line:#d9dedb;--accent:#2f6f62;--good:#2e7d32;--warn:#b26a00;--bad:#b3261e;
--f-body:"Source Sans 3",system-ui,sans-serif;--f-head:"Space Grotesk",system-ui,sans-serif;--f-mono:"JetBrains Mono",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121615;--panel:#1a201e;--fg:#e6ebe8;--muted:#9aa5a0;--line:#2c3532;--accent:#7cc4b2;--good:#7bc67e;--warn:#e0a040;--bad:#ef7b72;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121615;--panel:#1a201e;--fg:#e6ebe8;--muted:#9aa5a0;--line:#2c3532;--accent:#7cc4b2;--good:#7bc67e;--warn:#e0a040;--bad:#ef7b72;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--f-body);font-size:16px;line-height:1.55}
.wrap{max-width:1180px;margin:0 auto;padding-block:28px 60px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1,h2,h3{font-family:var(--f-head);text-wrap:balance;line-height:1.2}
h1{font-size:2rem;margin:0 0 4px}h2{font-size:1.4rem;margin:40px 0 8px;padding-top:12px;border-top:1px solid var(--line)}h3{font-size:1.1rem;margin:22px 0 6px}
.meta{color:var(--muted);font-size:.92rem}
p,li{max-width:75ch}
a{color:var(--accent)}
code{font-family:var(--f-mono);font-size:.86em;background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:0 4px}
figure{margin:14px 0 22px;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:10px}
figure img,figure video{width:100%;height:auto;display:block;border-radius:3px}
figcaption{color:var(--muted);font-size:.9rem;margin-top:6px}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 14px;margin:14px 0 0;font-size:.95rem}
.tbl{overflow-x:auto;margin:10px 0 18px}
table{border-collapse:collapse;font-size:.92rem;font-variant-numeric:tabular-nums;min-width:640px}
th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{font-family:var(--f-head);font-weight:600}
.pill{display:inline-block;border-radius:999px;padding:0 9px;font-size:.82rem;border:1px solid currentColor}
.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.callout{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px 16px;margin:12px 0}
"""


def asset(path):
    src = path if os.path.isabs(path) else os.path.join(REPO, path)
    if not os.path.exists(src):
        return None
    h = hashlib.md5(src.encode()).hexdigest()[:10]
    ext = os.path.splitext(src)[1].lower()
    if ext in (".mp4", ".webm"):
        name = f"{h}.mp4"
        dst = os.path.join(AS, name)
        if os.path.getsize(src) > 1_500_000:     # shrink big videos (page budget): 800 px wide, crf 30
            import subprocess
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src, "-vf", "scale=800:-2", "-c:v", "libx264",
                            "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], check=True)
        else:
            shutil.copy(src, dst)
        return "assets/" + name
    name = f"{h}.jpg"
    im = Image.open(src).convert("RGB")
    if im.width > 1800:
        im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
    im.save(os.path.join(AS, name), quality=82)
    return "assets/" + name


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(AS)
    parts = [f"<title>{html.escape(cfg['title'])}</title>",
             '<meta name="claude:viewport-fit-sides" content="cover">',
             '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&family=Space+Grotesk:wght@500;600&family=JetBrains+Mono&display=swap">',
             f"<style>{CSS}</style>", '<div class="wrap">',
             f"<h1>{html.escape(cfg['title'])}</h1>", f"<div class='meta'>{cfg['updated']}</div>", cfg["intro_html"],
             '<nav class="toc">' + "".join(f'<a href="#{s["id"]}">{html.escape(s["title"])}</a>' for s in cfg["sections"])
             + "</nav>"]
    missing = []
    for s in cfg["sections"]:
        parts.append(f'<h2 id="{s["id"]}">{html.escape(s["title"])}</h2>{s.get("html", "")}')
        for it in s.get("items", []):
            if "html" in it:
                parts.append(it["html"])
                continue
            key = "img" if "img" in it else "video"
            a = asset(it[key])
            if a is None:
                missing.append(it[key])
                continue
            media = (f'<img src="{a}" alt="{html.escape(it.get("caption", ""))}" loading="lazy">' if key == "img" else
                     f'<video src="{a}" controls muted playsinline loop preload="metadata"></video>')
            parts.append(f"<figure>{media}<figcaption>{it.get('caption', '')}</figcaption></figure>")
    parts.append("</div>")
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(parts))
    tot = sum(os.path.getsize(os.path.join(AS, f)) for f in os.listdir(AS))
    print(f"page -> {OUT}/index.html, {len(os.listdir(AS))} assets, {tot / 1e6:.1f} MB; missing: {missing}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "page.json"))
