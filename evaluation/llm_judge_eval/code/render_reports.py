"""Render blinded reports (report_norm.md) as web pages and screenshot them, for the rendered-view judging (plan v6).

The page converts Markdown with marked.js, draws ```mermaid blocks with Mermaid and $..$ / $$..$$ / \\(..\\) / \\[..\\]
math with KaTeX (all from the jsDelivr CDN), in headless Chrome over CDP. Math is protected from the Markdown parser by
placeholders. Output per run dir, under render/:
  page_01.jpg ...   consecutive 1000x1800 px slices (JPEG q=70), at most MAX_PAGES (the rest is recorded as truncated)
  render_meta.json  {pages, truncated, height_px, tables, mermaid_total, mermaid_ok, math_total, math_errors}
Systems rendered: E1/Auto (ScienceSage), E3/storm_upstream, E5/gemini_quickstart, for every v6 topic
(Mermaid validity for all; the judges see only the visual subset, see run_judging.py).
Usage: python3 -I code/render_reports.py [--only-visual] [--force]
"""
import argparse, base64, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

import websocket

EV = Path(__file__).resolve().parents[1]
CHROME = os.getenv("CHROME_BIN") or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"  # macOS default
PORT = 9334
WIDTH, SLICE, MAX_PAGES = 1000, 1800, 20
SYSTEMS = [("E1", "Auto"), ("E3", "storm_upstream"), ("E5", "gemini_quickstart"), ("E6", "Free"),
           # plan v8: readability for every report in the paper's comparisons
           ("E1", "Web"), ("E1", "Paper"), ("E1", "Patent"), ("E1", "SLR"), ("E2", "JTBDbyConsumer"),
           ("E4", "nofeedback"), ("E4", "simuser"), ("E6", "FreeCoPilot")]

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/marked@12/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<style>
 body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:920px;margin:24px auto;padding:0 24px;line-height:1.5;color:#1f2328;font-size:15px}
 h1{font-size:26px;border-bottom:1px solid #d0d7de;padding-bottom:6px} h2{font-size:21px;border-bottom:1px solid #d0d7de;padding-bottom:4px} h3{font-size:17px}
 table{border-collapse:collapse;margin:12px 0;font-size:13px} th,td{border:1px solid #d0d7de;padding:5px 9px;vertical-align:top} th{background:#f6f8fa}
 pre{background:#f6f8fa;padding:10px;overflow-x:auto;font-size:12px} code{font-size:12px}
 .mermaid{margin:14px 0;text-align:center} .mmd-error{border:2px dashed #cf222e;padding:6px;color:#cf222e;font-size:12px;white-space:pre-wrap}
</style></head><body><div id="content">loading...</div>
<script>
window.__done = false;
async function render(md){
  const math = [];
  const keep = s => { math.push(s); return "@@MATH" + (math.length-1) + "@@"; };
  // protect fenced code first (mermaid etc.), then math
  const fences = [];
  md = md.replace(/```[\s\S]*?```/g, m => { fences.push(m); return "@@FENCE" + (fences.length-1) + "@@"; });
  md = md.replace(/\$\$[\s\S]+?\$\$/g, keep).replace(/\\\[[\s\S]+?\\\]/g, keep).replace(/\\\([\s\S]+?\\\)/g, keep)
         .replace(/(^|[^\\$\w])\$([^$\n]{1,200}?)\$(?!\d)/g, (m, pre, body) => pre + keep("$" + body + "$"));
  md = md.replace(/@@FENCE(\d+)@@/g, (m, i) => fences[+i]);
  let html = marked.parse(md);
  let mathErrors = 0;
  html = html.replace(/@@MATH(\d+)@@/g, (m, i) => {
    let s = math[+i], display = s.startsWith("$$") || s.startsWith("\\[");
    let body = s.startsWith("$$") ? s.slice(2,-2) : (s.startsWith("\\[") || s.startsWith("\\(")) ? s.slice(2,-2) : s.slice(1,-1);
    try { return katex.renderToString(body, {displayMode: display, throwOnError: true}); }
    catch(e) { mathErrors++; return '<code>' + s.replace(/</g,'&lt;') + '</code>'; }
  });
  const el = document.getElementById("content"); el.innerHTML = html;
  mermaid.initialize({startOnLoad:false, securityLevel:"strict"});
  const blocks = [...el.querySelectorAll("pre > code.language-mermaid")];
  let ok = 0, n = 0;
  for (const c of blocks) {
    const src = c.textContent; const div = document.createElement("div"); div.className = "mermaid";
    c.parentElement.replaceWith(div); n++;
    try { const {svg} = await mermaid.render("mmd" + n, src); div.innerHTML = svg; ok++; }
    catch(e) { div.className = "mmd-error"; div.textContent = "Diagram failed to render:\n" + src.slice(0, 400); }
  }
  window.__meta = {tables: el.querySelectorAll("table").length, mermaid_total: n, mermaid_ok: ok,
                   math_total: math.length, math_errors: mathErrors};
  window.__done = true;
}
</script></body></html>"""


class Chrome:
    def __init__(self):
        self.proc = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--remote-debugging-port={PORT}",
                                      "--user-data-dir=/tmp/chrome_cdp_render", f"--window-size={WIDTH},{SLICE}", "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
            except Exception:
                time.sleep(0.2)
        self.ws = websocket.create_connection([t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"], timeout=120)
        self.mid = 0
        self.cdp("Emulation.setDeviceMetricsOverride", width=WIDTH, height=SLICE, deviceScaleFactor=1, mobile=False)

    def cdp(self, method, **params):
        self.mid += 1
        self.ws.send(json.dumps({"id": self.mid, "method": method, "params": params}))
        while True:
            r = json.loads(self.ws.recv())
            if r.get("id") == self.mid:
                return r.get("result", {})

    def js(self, expr):
        return self.cdp("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True).get("result", {}).get("value")

    def close(self):
        try:
            self.ws.close()
        finally:
            self.proc.terminate()


def render_one(ch, run, force=False):
    out = run / "render"
    if (out / "render_meta.json").exists() and not force:
        return json.load(open(out / "render_meta.json"))
    out.mkdir(exist_ok=True)
    for old in out.glob("page_*.jpg"):
        old.unlink()
    tmp = Path("/tmp/ss_render_page.html"); tmp.write_text(PAGE)
    ch.cdp("Page.navigate", url=tmp.as_uri())
    for _ in range(100):
        if ch.js("typeof marked !== 'undefined' && typeof mermaid !== 'undefined' && typeof katex !== 'undefined'"):
            break
        time.sleep(0.2)
    md = (run / "report_norm.md").read_text()
    ch.js(f"render({json.dumps(md)})")
    for _ in range(300):
        if ch.js("window.__done"):
            break
        time.sleep(0.2)
    meta = ch.js("window.__meta") or {}
    height = int(ch.js("document.documentElement.scrollHeight") or SLICE)
    n_slices = (height + SLICE - 1) // SLICE
    for i in range(min(n_slices, MAX_PAGES)):
        shot = ch.cdp("Page.captureScreenshot", format="jpeg", quality=70, captureBeyondViewport=True,
                      clip={"x": 0, "y": i * SLICE, "width": WIDTH, "height": min(SLICE, height - i * SLICE), "scale": 1})
        (out / f"page_{i + 1:02d}.jpg").write_bytes(base64.b64decode(shot["data"]))
    meta.update(pages=min(n_slices, MAX_PAGES), truncated=n_slices > MAX_PAGES, total_slices=n_slices, height_px=height)
    json.dump(meta, open(out / "render_meta.json", "w"), indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only-visual", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from runs_index import RUNS, TOPICS_FILE  # EVAL_RUNS / EVAL_TOPICS

    topics = [json.loads(l) for l in open(TOPICS_FILE)]
    if a.only_visual:
        topics = [t for t in topics if t["visual"]]
    ch = Chrome()
    try:
        for t in topics:
            for exp, cond in SYSTEMS:
                run = RUNS / exp / cond / t["id"]
                if (run / "report_norm.md").exists():
                    m = render_one(ch, run, a.force)
                    print(f"{exp}/{cond}/{t['id']}: {m}", flush=True)
    finally:
        ch.close()


if __name__ == "__main__":
    main()
