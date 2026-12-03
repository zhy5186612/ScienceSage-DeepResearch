"""Normalize system outputs into a blinded common format for judging.

Output per run dir:
  report_norm.md   report body with numeric [n] citations + "## References" list "[n] <title> (<domain>) <url>"
  evidence.json    {n: {"url", "title", "snippets": [...]}}; snippets empty when the system does not expose them.
                   Gemini agent (v6): snippets = the fetched page text of each resolved link (cached in pages.json),
                   fetched with the same rules as ScienceSage's grounding retriever (>150 chars, 1000-char snippets)
  norm_meta.json   counts (words, refs, cited sentences, unique domains), evidence availability
System-identifying strings are removed. Usage: python3 -I code/normalize.py <system> <run_dir>
systems: sciencesage | storm_upstream | gemini_quickstart
"""
import json, re, sys
from pathlib import Path
from urllib.parse import urlparse

import requests

BRAND = re.compile(r"\b(ScienceSage|Science Sage|Co-STORM|STORM|Gemini|gemini-fullstack|AutoPilot|CoPilot)\b", re.I)
REF_HDR = re.compile(r"^\s{0,3}#{1,6}\s*(References|参考文献|Bibliography|Sources)\s*$", re.I | re.M)


def domain(u):
    try:
        return urlparse(u).netloc.lower().removeprefix("www.")
    except Exception:
        return ""


def split_refs(md):
    m = None
    for m in REF_HDR.finditer(md):
        pass
    return (md[: m.start()], md[m.end():]) if m else (md, "")


def scrub(text):
    return BRAND.sub("the system", text)


def finish(run, body, refs, evidence, extra=None):
    """refs: list of (old_key, url, title) in order of first citation; body uses {{CIT:old_key}} placeholders."""
    newnum = {}
    for k, u, t in refs:
        if k not in newnum:
            newnum[k] = len(newnum) + 1
    body = re.sub(r"\{\{CIT:([^}]+)\}\}", lambda m: f"[{newnum[m.group(1)]}]" if m.group(1) in newnum else "", body)
    body = re.sub(r"(\[\d+\])(\s*\1)+", r"\1", body)  # collapse duplicate adjacent citations
    lines, ev = [], {}
    seen = set()
    for k, u, t in refs:
        n = newnum[k]
        if n in seen:
            continue
        seen.add(n)
        lines.append(f"[{n}] {scrub(t or domain(u))} ({domain(u)}) {u}")
        ev[n] = {"url": u, "title": t, "snippets": evidence.get(k, [])}
    out = scrub(body).rstrip() + "\n\n## References\n" + "\n".join(lines) + "\n"
    (run / "report_norm.md").write_text(out)
    json.dump(ev, open(run / "evidence.json", "w"), indent=1, ensure_ascii=False)
    sents = [s for s in re.split(r"(?<=[.!?。])\s+", body) if re.search(r"\[\d+\]", s)]
    meta = {"words": len(body.split()), "chars": len(body), "n_refs": len(ev), "n_cited_sentences": len(sents),
            "unique_domains": len({domain(v["url"]) for v in ev.values()}),
            "evidence_available": any(v["snippets"] for v in ev.values())}
    meta.update(extra or {})
    json.dump(meta, open(run / "norm_meta.json", "w"), indent=1)
    return meta


def url_to_info(run):
    for p in sorted(run.rglob("url_to_info.json")):
        return json.load(open(p))
    # CoPilot (Co-STORM) has no url_to_info.json: rebuild it from the saved knowledge base
    dump = run / "instance_dump.json"
    if dump.exists():
        info = (json.load(open(dump)).get("knowledge_base") or {}).get("info_uuid_to_info_dict") or {}
        u2i = {}
        for v in info.values():
            if isinstance(v, dict) and v.get("url"):
                e = u2i.setdefault(v["url"], {"title": v.get("title", ""), "snippets": []})
                e["snippets"] += [x for x in (v.get("snippets") or []) if x]
        return {"url_to_unified_index": {}, "url_to_info": u2i}
    return None


def _body_after_lead(t):
    for h in re.finditer(r"(?m)^# (.*)$", t):
        if not re.search(r"summary|executive", h.group(1), re.I):
            return t[h.start():]
    return t


def polish_renumbering(run):
    """STORM's polishing step renumbers citations (reorder by first appearance) but url_to_info.json keeps the draft
    numbering. Recover the mapping new->old by aligning the citation sequences of the draft and polished bodies.
    Returns (inverse_map, status).

    ScienceSage builds with the product fix (feature-jtbd e4afb80, in the v6 snapshot) rewrite url_to_info.json after
    polishing and keep the draft mapping as url_to_info_draft.json; those runs must not be remapped again."""
    if next(iter(run.rglob("url_to_info_draft.json")), None):
        return None, "product-fixed"
    draft = next(iter(sorted(run.rglob("storm_gen_article.txt"))), None)
    pol = next(iter(sorted(run.rglob("storm_gen_article_polished.txt"))), None)
    if not draft or not pol:
        return None, "no-draft"
    a = [int(x) for x in re.findall(r"\[(\d+)\]", _body_after_lead(draft.read_text()))]
    b = [int(x) for x in re.findall(r"\[(\d+)\]", _body_after_lead(pol.read_text()))]
    if len(a) != len(b) or not a:
        return None, f"length-mismatch {len(a)}/{len(b)}"
    f = {}
    for o, n in zip(a, b):
        if f.setdefault(o, n) != n:
            return None, "conflict"
    if len(set(f.values())) != len(f):
        return None, "not-injective"
    return {n: o for o, n in f.items()}, "repaired" if any(o != n for o, n in f.items()) else "identity"


def norm_storm_like(run, report_text):
    """ScienceSage AutoPilot/CoPilot and upstream STORM: [n] inline, url_to_info.json maps url->unified index + snippets."""
    body, refsec = split_refs(report_text)
    info = url_to_info(run) or {}
    idx = info.get("url_to_unified_index", {})
    infos = info.get("url_to_info", {})
    n2url = {int(v): k for k, v in idx.items()}
    inv, REPAIR["status"] = polish_renumbering(run)
    if inv:  # translate polished numbers back to the draft numbering used by url_to_info.json
        n2url = {new: n2url[old] for new, old in inv.items() if old in n2url}
    for line in refsec.splitlines():  # fall back on the report's own References list
        m = re.match(r"\s*\[(\d+)\]\s*(.*?)(https?://\S+)", line)
        if m and int(m.group(1)) not in n2url:
            n2url[int(m.group(1))] = m.group(3).rstrip(").,")
    order, refs = [], []

    def sub(m):
        nums = [int(x) for x in re.findall(r"\d+", m.group(0))]
        out = ""
        for n in nums:
            if n in n2url:
                out += f"{{{{CIT:{n}}}}}"
                if n not in order:
                    order.append(n)
        return out

    body = re.sub(r"\[\d+(?:\s*[,\-–]\s*\d+)*\]", sub, body)
    ev = {}
    for n in order:
        u = n2url[n]
        i = infos.get(u, {})
        refs.append((str(n), u, i.get("title", "")))
        ev[str(n)] = [s for s in i.get("snippets", []) if s][:8]
    return body, refs, ev


REPAIR = {"status": "n/a"}


def resolve_redirect(u, cache):
    if u in cache:
        return cache[u]
    real = u
    try:
        r = requests.head(u, allow_redirects=False, timeout=15)
        real = r.headers.get("Location", u)
    except Exception:
        pass
    cache[u] = real
    return real


def norm_gemini(run):
    text = (run / "report.md").read_text()
    body, _ = split_refs(text)
    cache_p = run / "redirects.json"
    cache = json.load(open(cache_p)) if cache_p.exists() else {}
    keys, refs = {}, []

    def sub(m):
        label, u = m.group(1), m.group(2)
        real = resolve_redirect(u, cache) if "grounding-api-redirect" in u else u
        if "vertexaisearch" in real:  # expired/invalid redirect: keep only the site label (blinding)
            real = f"unresolved://{re.sub(r'[^a-z0-9.-]', '', label.lower()) or 'source'}"
        if real not in keys:
            keys[real] = str(len(keys) + 1)
            refs.append((keys[real], real, label))
        return f"{{{{CIT:{keys[real]}}}}}"

    body = re.sub(r"\[([^\]]{1,80})\]\((https?://[^)\s]+)\)", sub, body)
    json.dump(cache, open(cache_p, "w"))
    unresolved = sum(1 for _, u, _ in refs if u.startswith("unresolved://"))
    pages = gemini_pages(run, [u for _, u, _ in refs if u.startswith("http")])
    evidence = {k: pages[u]["snippets"] for k, u, _ in refs if u in pages}
    return body, refs, evidence, {"unresolved_redirects": unresolved, "pages_fetched": len(evidence)}


def gemini_pages(run, urls):
    """Fetch cited pages once per run (cache: pages.json) with the snapshot's gemini_grounding.fetch_pages."""
    cache_p = run / "pages.json"
    cache = json.load(open(cache_p)) if cache_p.exists() else {}
    todo = [u for u in dict.fromkeys(urls) if u not in cache]
    if todo:
        import importlib, types
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from stack import WORKTREE
        if "sciencesage_ks" not in sys.modules:
            pkg = types.ModuleType("sciencesage_ks"); pkg.__path__ = [str(WORKTREE / "knowledge_storm")]
            sys.modules["sciencesage_ks"] = pkg
        fetch = importlib.import_module("sciencesage_ks.gemini_grounding").fetch_pages
        got = fetch(todo)
        cache.update({u: got.get(u) for u in todo})
        json.dump(cache, open(cache_p, "w"))
    return {u: v for u, v in cache.items() if v}


def main():
    system, run = sys.argv[1], Path(sys.argv[2])
    if system == "gemini_quickstart":
        body, refs, ev, extra = norm_gemini(run)
    else:
        rep = run / "report.md"
        if not rep.exists():
            cands = sorted(run.rglob("storm_gen_article_polished.txt")) or sorted(run.rglob("storm_gen_article.txt"))
            rep = cands[0]
        body, refs, ev = norm_storm_like(run, rep.read_text())
        extra = {"citation_renumbering": REPAIR["status"]}
    meta = finish(run, body, refs, ev, extra)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
