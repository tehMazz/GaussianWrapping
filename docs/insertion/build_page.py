"""Builds docs/insertion/page/index.html (+ img/, vid/) from docs/insertion/page_content.json and the output dirs.
Content JSON: {"title", "updated", "status": [..], "sections": [{"id","h","p":[html..],"figs":[{"src","cap","w"}],
"vids":[{"src","cap"}]}]}. Image sources are repo paths; they are copied (resized to <= 1800 px wide, JPEG q82)."""
import html, json, os, shutil, sys
from PIL import Image
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(R, "docs/insertion/page")
c = json.load(open(os.path.join(R, "docs/insertion/page_content.json")))
os.makedirs(os.path.join(D, "img"), exist_ok=True)
os.makedirs(os.path.join(D, "vid"), exist_ok=True)
files = {}

def img(src):
    p = os.path.join(R, src)
    key = src.replace("output/editing/insertion/", "").replace("/", "__")
    key = os.path.splitext(key)[0] + ".jpg"
    out = os.path.join(D, "img", key)
    im = Image.open(p).convert("RGB")
    if im.width > 1800:
        im = im.resize((1800, int(im.height * 1800 / im.width)), Image.LANCZOS)
    im.save(out, quality=82)
    files["img/" + key] = out
    return "img/" + key

def vid(src):
    p = os.path.join(R, src)
    key = src.replace("output/editing/insertion/", "").replace("/", "__")
    out = os.path.join(D, "vid", key)
    shutil.copy(p, out)
    files["vid/" + key] = out
    return "vid/" + key

css = """
:root{--bg:#f6f7f4;--fg:#1d2321;--mut:#5d6964;--line:#d5dbd6;--card:#ffffff;--acc:#2f6f5e;--warn:#9a5b12;
--fd:'Space Grotesk',system-ui,sans-serif;--fb:'Inter',system-ui,sans-serif;--fm:'JetBrains Mono',ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#151a18;--fg:#e4ebe7;--mut:#9aa8a1;--line:#2c3532;--card:#1c2320;--acc:#7cc4ad;--warn:#e0a35a;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#151a18;--fg:#e4ebe7;--mut:#9aa8a1;--line:#2c3532;--card:#1c2320;--acc:#7cc4ad;--warn:#e0a35a;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--fb);line-height:1.55;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:24px 64px}
main{max-width:1100px;margin:0 auto;display:flex;flex-direction:column;gap:40px}
h1,h2,h3{font-family:var(--fd);text-wrap:balance;margin:0}
h1{font-size:2rem}h2{font-size:1.4rem;border-bottom:1px solid var(--line);padding-bottom:6px}
p,li{max-width:72ch}section{display:flex;flex-direction:column;gap:12px;min-width:0}
.meta{color:var(--mut);font-size:.9rem}.status{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:12px 16px}
figure{margin:0;display:flex;flex-direction:column;gap:6px;min-width:0}figure img,video{max-width:100%;border:1px solid var(--line);border-radius:4px;background:#000}
figcaption{color:var(--mut);font-size:.88rem}code{font-family:var(--fm);font-size:.85em}
.tw{overflow-x:auto}table{border-collapse:collapse;font-size:.88rem}td,th{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{background:var(--card)}a{color:var(--acc)}.warn{color:var(--warn)}
"""
out = [f"<title>{html.escape(c['title'])}</title>", '<meta name="claude:viewport-fit-sides" content="cover">',
       '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;700&family=JetBrains+Mono&display=swap">',
       f"<style>{css}</style>", "<main>", f"<header><h1>{html.escape(c['title'])}</h1><p class='meta'>Updated {html.escape(c['updated'])}</p></header>"]
out.append("<section class='status'><h3>Status</h3><ul>" + "".join(f"<li>{s}</li>" for s in c["status"]) + "</ul></section>")
for s in c["sections"]:
    out.append(f"<section id='{s['id']}'><h2>{html.escape(s['h'])}</h2>")
    for p in s.get("p", []):
        out.append(p if p.startswith("<") else f"<p>{p}</p>")
    for f in s.get("figs", []):
        out.append(f"<figure><img src='{img(f['src'])}' alt='{html.escape(f['cap'])}' loading='lazy'><figcaption>{f['cap']}</figcaption></figure>")
    for v in s.get("vids", []):
        out.append(f"<figure><video src='{vid(v['src'])}' controls loop muted playsinline preload='metadata'></video><figcaption>{v['cap']}</figcaption></figure>")
    out.append("</section>")
out.append("</main>")
open(os.path.join(D, "index.html"), "w").write("\n".join(out))
json.dump(files, open(os.path.join(D, "files.json"), "w"), indent=0)
print(len(files), "files")
