"""LLM-as-judge for the ScienceSage evaluation (plan v6).

Judges (different families from the generator, Gemini-4-argon):
  gpt     = GPT-6.1 Sol (GPT-61-SOL-2026-09-29) via the Azure GenAI gateway (chat/completions; reasoning model:
            temperature fixed at 1 by the model, max_completion_tokens with reasoning headroom, reasoning_effort=medium)
  sonnet  = claude-sonnet-5-5@default via GenAI stg proxy (/anthropic/v1/...:rawPredict; default sampling)
Tasks: rubric, jtbd_rubric, citation (ALCE-style), pairwise (call once per order; aggregation handles order consistency),
and rendered-view rubric / pairwise on page images (code/render_reports.py).
All calls: JSON output, cached on disk by sha1(judge, model, prompt[, images]). Never logs secrets.

EVAL_API=direct (see stack.py) calls the public OpenAI and Anthropic APIs with OPENAI_API_KEY / ANTHROPIC_API_KEY instead
of the gateway. Judge models: JUDGE_GPT_MODEL (direct default gpt-5) and JUDGE_SONNET_MODEL (direct default
claude-sonnet-5-5); in gateway mode they override the deployment names below. JUDGE_GPT_REASONING_EFFORT (default
medium; empty = omit, for non-reasoning models). OPENAI_BASE_URL / ANTHROPIC_BASE_URL point at compatible endpoints.
"""
import base64, hashlib, json, os, random, re, sys, time
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import pg_auth  # noqa: E402
from stack import direct_api  # noqa: E402

JUDGES = {
    "gpt": {"family": "openai", "model": "GPT-61-SOL-2026-09-29"},
    "sonnet": {"family": "anthropic", "model": "claude-sonnet-5-5@default"},
}
DIRECT_MODELS = {"gpt": "gpt-5", "sonnet": "claude-sonnet-5-5"}
MODEL_ENV = {"gpt": "JUDGE_GPT_MODEL", "sonnet": "JUDGE_SONNET_MODEL"}
GPT_REASONING_HEADROOM = 12000
PROMPTS = {p.stem: p.read_text() for p in (ROOT / "config" / "judge_prompts").glob("*.md")}
RUBRIC = yaml.safe_load(open(ROOT / "config" / "rubric.yaml"))
CACHE = ROOT / "judgments" / "_cache"
MAX_REPORT_CHARS = 250_000  # ~60K tokens; v6 CoPilot reports reach ~170K chars, so nothing is truncated in practice
STATS = {"calls": 0, "cache_hits": 0, "in_tokens": 0, "out_tokens": 0, "errors": 0}


def model(judge):
    """Model id for a judge, resolved at call time (EVAL_API and the JUDGE_* variables may come from the repository .env)."""
    return os.getenv(MODEL_ENV.get(judge, "")) or (DIRECT_MODELS[judge] if direct_api() else JUDGES[judge]["model"])


def _post_json(url, headers, body, timeout):
    r = requests.post(url, headers=headers, json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _call_sonnet(prompt, max_tokens, images=()):
    # Sonnet 5.5 rejects `temperature` ("deprecated for this model"), so default sampling is used.
    content = prompt if not images else [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}
                                         for mime, b64 in images] + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    if direct_api():  # Anthropic Messages API
        base = (os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        j = _post_json(f"{base}/v1/messages", headers, {"model": model("sonnet"), "max_tokens": max_tokens,
                                                         "messages": messages}, 600)
    else:
        proxy = os.environ["GENAI_PROXY"].rstrip("/")
        proj = os.environ.get("GEMINI_VERTEX_PROJECT", "genai-platform")
        url = f"{proxy}/anthropic/v1/projects/{proj}/locations/global/publishers/anthropic/models/{model('sonnet')}:rawPredict"
        j = _post_json(url, pg_auth.headers(), {"anthropic_version": "vertex-2023-10-16", "max_tokens": max_tokens,
                                                "messages": messages}, 600)
    u = j.get("usage", {})
    text = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
    return text, u.get("input_tokens", 0), u.get("output_tokens", 0)


def _call_gpt(prompt, max_tokens, images=()):
    content = prompt if not images else [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}} for mime, b64 in images]
    body = {"messages": [{"role": "user", "content": content}], "max_completion_tokens": max_tokens + GPT_REASONING_HEADROOM,
            "response_format": {"type": "json_object"}}
    effort = os.getenv("JUDGE_GPT_REASONING_EFFORT", "medium").strip()
    if effort:
        body["reasoning_effort"] = effort
    if direct_api():  # OpenAI Chat Completions API
        base = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        j = _post_json(f"{base}/chat/completions", {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                       {"model": model("gpt"), **body}, 900)
    else:
        proxy = os.environ["GENAI_PROXY"].rstrip("/")
        url = f"{proxy}/openai/deployments/{model('gpt')}/chat/completions?api-version=2025-04-01-preview"
        j = _post_json(url, pg_auth.headers(), body, 900)
    u = j.get("usage", {})
    text = j["choices"][0]["message"].get("content") or ""
    return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def _call_gemini(prompt, max_tokens):
    gem = os.environ["GEMINI_URL"].rstrip("/")
    proj = os.environ.get("GEMINI_VERTEX_PROJECT", "genai-platform")
    loc = os.environ.get("GEMINI_VERTEX_LOCATION", "global")
    url = f"{gem}/v1/projects/{proj}/locations/{loc}/publishers/google/models/{JUDGES['gemini']['model']}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens, "responseMimeType": "application/json"}}
    r = requests.post(url, headers=pg_auth.headers(), json=body, timeout=600)
    r.raise_for_status()
    j = r.json()
    parts = j.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    u = j.get("usageMetadata", {})
    return text, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)


def _salvage(text):
    """Fallback when a judge returns almost-JSON (e.g. unescaped quotes in a rationale): extract only the fields we use."""
    out = {}
    sc = re.findall(r'"([a-z_]+)"\s*:\s*\{\s*"score"\s*:\s*(\d)', text)
    if sc:
        out["scores"] = {k: {"score": int(v)} for k, v in sc}
    w = re.search(r'"winner"\s*:\s*"(1|2|tie)"', text)
    lab = re.findall(r'"id"\s*:\s*(\d+)\s*,\s*"claim"\s*:\s*(true|false)', text)
    if lab:
        out["labels"] = [{"id": int(i), "claim": c == "true"} for i, c in lab]
    if w:
        out["winner"] = w.group(1)
    claims = []
    parts = re.split(r'(?="claim_id"\s*:)', text)
    for part in parts:
        m = re.match(r'"claim_id"\s*:\s*(\d+)\s*,\s*"support"\s*:\s*"(full|partial|none)"', part)
        if m:
            cits = {k: {"relevant": v == "true"} for k, v in re.findall(r'"(\d+)"\s*:\s*\{\s*"relevant"\s*:\s*(true|false)', part)}
            claims.append({"claim_id": int(m.group(1)), "support": m.group(2), "citations": cits})
    if claims:
        out["claims"] = claims
    if not out:
        raise ValueError("unparseable judge output")
    out["_salvaged"] = True
    return out


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        return _salvage(text)


def call(judge, prompt, max_tokens=4000, retries=5, images=()):
    """images: sequence of (mime, base64) page images for the rendered-view tasks."""
    h = hashlib.sha1(f"{judge}|{model(judge)}|{prompt}".encode())
    for _, b64 in images:
        h.update(hashlib.sha1(b64.encode()).digest())
    key = h.hexdigest()
    cp = CACHE / judge / key[:2] / f"{key}.json"
    if cp.exists():
        STATS["cache_hits"] += 1
        return json.load(open(cp))["parsed"]
    fn = {"sonnet": _call_sonnet, "gpt": _call_gpt}[judge]
    last = None
    for attempt in range(retries):
        try:
            text, tin, tout = fn(prompt, max_tokens, images)
            parsed = parse_json(text)
            STATS["calls"] += 1; STATS["in_tokens"] += tin; STATS["out_tokens"] += tout
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp")
            json.dump({"judge": judge, "model": model(judge), "raw": text, "parsed": parsed,
                       "in_tokens": tin, "out_tokens": tout, "ts": time.time()}, open(tmp, "w"), ensure_ascii=False)
            tmp.replace(cp)
            return parsed
        except requests.HTTPError as e:
            last = e
            code = e.response.status_code if e.response is not None else 0
            if 400 <= code < 500 and code != 429:
                break  # client error: retrying will not help
            time.sleep(min(60, 4 * 2 ** attempt) + random.random())
        except Exception as e:
            last = e
            time.sleep(min(60, 4 * 2 ** attempt) + random.random())
    STATS["errors"] += 1
    detail = getattr(getattr(last, "response", None), "text", "")[:300]
    raise RuntimeError(f"{judge} failed: {type(last).__name__}: {str(last)[:200]} {detail}")


def _score(v):
    """Judges occasionally return {"crit": 4} instead of {"crit": {"score": 4}}; accept both."""
    if isinstance(v, dict):
        if "score" in v:
            return int(v["score"])
        ints = [x for x in v.values() if isinstance(x, (int, float)) or (isinstance(x, str) and x.strip().isdigit())]
        if ints:
            return int(ints[0])
        raise KeyError("score")
    return int(v)


def _clip(report):
    return (report[:MAX_REPORT_CHARS] + "\n[...truncated...]") if len(report) > MAX_REPORT_CHARS else report


def rubric(judge, report, topic, purpose, include_pg=False):
    crit = dict(RUBRIC["general"]); crit.update(RUBRIC["pg_extra"] if include_pg else {})
    block = "\n".join(f"- {k}: {v}" for k, v in crit.items())
    prompt = PROMPTS["rubric"].format(topic=topic, purpose=purpose or "N/A", criteria_block=block,
                                      criteria_ids=", ".join(crit), report=_clip(report))
    out = call(judge, prompt)
    try:
        return {k: _score(out["scores"][k]) for k in crit if k in out.get("scores", {})}, out
    except (KeyError, ValueError, TypeError):  # e.g. rationales without scores: re-ask once (new prompt = new cache key)
        out = call(judge, prompt + "\n\nIMPORTANT: every criterion must include an integer \"score\" from 1 to 5.")
        return {k: _score(out["scores"][k]) for k in crit if k in out.get("scores", {})}, out


def jtbd_rubric(judge, report, topic, purpose):
    prompt = PROMPTS["jtbd_rubric"].format(topic=topic, purpose=purpose or "N/A", report=_clip(report))
    out = call(judge, prompt)
    try:
        return {k: _score(v) for k, v in out.get("scores", {}).items()}, out
    except (KeyError, ValueError, TypeError):
        out = call(judge, prompt + "\n\nIMPORTANT: every criterion must include an integer \"score\" from 1 to 5.")
        return {k: _score(v) for k, v in out.get("scores", {}).items()}, out


def pairwise(judge, report_first, report_second, topic, purpose, extra_instructions=""):
    """One order only. Returns 'first' | 'second' | 'tie' plus raw output."""
    prompt = PROMPTS["pairwise"].format(topic=topic, purpose=purpose or "N/A", extra_instructions=extra_instructions,
                                        report_1=_clip(report_first), report_2=_clip(report_second))
    out = call(judge, prompt, max_tokens=2000)
    w = str(out.get("winner", "tie")).strip()
    return {"1": "first", "2": "second"}.get(w, "tie"), out


def verification_note(check, uncited, n_examples=5):
    """Plain-text summary of a report's citation check (and uncited-claim check) for the verified pairwise prompt."""
    if not check or not check.get("claims"):
        return "No cited sentences could be checked (no retrieved passages available for this report's citations)."
    cl = check["claims"]
    full = sum(c.get("support") == "full" for c in cl); part = sum(c.get("support") == "partial" for c in cl)
    lines = [f"Of {len(cl)} sampled cited sentences, {full} are fully supported, {part} partially supported and "
             f"{len(cl) - full - part} not supported by the passages their citations point to."]
    bad = [c.get("text", "") for c in cl if c.get("support") == "none" and c.get("text")]
    if bad:
        lines.append("Examples of unsupported sentences:")
        lines += [f'- "{t[:300]}"' for t in bad[:n_examples]]
    if uncited and uncited.get("uncited_claim_share") is not None:
        lines.append(f"About {100 * uncited['uncited_claim_share']:.0f}% of the report's prose sentences make a factual claim "
                     f"without any citation.")
    return "\n".join(lines)


def pairwise_verified(judge, report_first, report_second, note_first, note_second, topic, purpose, extra_instructions=""):
    """Secondary metric (plan v7.1): pairwise preference when the judge sees each report's verification result."""
    prompt = PROMPTS["pairwise_verified"].format(topic=topic, purpose=purpose or "N/A", extra_instructions=extra_instructions,
                                                 report_1=_clip(report_first), report_2=_clip(report_second),
                                                 verification_1=note_first, verification_2=note_second)
    out = call(judge, prompt, max_tokens=2000)
    w = str(out.get("winner", "tie")).strip()
    return {"1": "first", "2": "second"}.get(w, "tie"), out


def pairwise_variant(judge, prompt_name, report_first, report_second, topic, purpose, extra_instructions=""):
    """Secondary pairwise variants (plan v7.1, author request 2026-11-27): ``pairwise_lenneutral`` (standard prompt with a
    symmetric length instruction) and ``pairwise_practitioner`` (R&D decision-maker persona valuing readability and
    structure). One order only; returns 'first' | 'second' | 'tie' plus raw output."""
    prompt = PROMPTS[prompt_name].format(topic=topic, purpose=purpose or "N/A", extra_instructions=extra_instructions,
                                         report_1=_clip(report_first), report_2=_clip(report_second))
    out = call(judge, prompt, max_tokens=2000)
    w = str(out.get("winner", "tie")).strip()
    return {"1": "first", "2": "second"}.get(w, "tie"), out


def load_images(paths):
    out = []
    for p in paths:
        mime = "image/jpeg" if str(p).lower().endswith((".jpg", ".jpeg")) else "image/png"
        out.append((mime, base64.b64encode(Path(p).read_bytes()).decode()))
    return out


def rendered_rubric(judge, page_images, topic, purpose):
    """Score the rendered report (page screenshots, in order) on presentation criteria (RUBRIC['rendered'])."""
    crit = RUBRIC["rendered"]
    block = "\n".join(f"- {k}: {v}" for k, v in crit.items())
    prompt = PROMPTS["rendered_rubric"].format(topic=topic, purpose=purpose or "N/A", criteria_block=block,
                                               criteria_ids=", ".join(crit), n_pages=len(page_images))
    out = call(judge, prompt, images=load_images(page_images))
    try:
        return {k: _score(out["scores"][k]) for k in crit if k in out.get("scores", {})}, out
    except (KeyError, ValueError, TypeError):
        out = call(judge, prompt + "\n\nIMPORTANT: every criterion must include an integer \"score\" from 1 to 5.",
                   images=load_images(page_images))
        return {k: _score(out["scores"][k]) for k in crit if k in out.get("scores", {})}, out


def rendered_pairwise(judge, pages_first, pages_second, topic, purpose):
    """One order only, on page images: report 1 pages first, then report 2 pages."""
    prompt = PROMPTS["rendered_pairwise"].format(topic=topic, purpose=purpose or "N/A",
                                                 n1=len(pages_first), n2=len(pages_second))
    out = call(judge, prompt, max_tokens=2000, images=load_images(list(pages_first) + list(pages_second)))
    w = str(out.get("winner", "tie")).strip()
    return {"1": "first", "2": "second"}.get(w, "tie"), out


def pairwise_scorecard(judge, report_first, report_second, card_first, card_second, topic, purpose, extra_instructions=""):
    """Plan v8, scheme A2: pairwise on three equally weighted groups (verifiability, content, readability), with each report's
    scorecard of 12 pre-measured scores from the same judge. Returns 'first' | 'second' | 'tie' plus raw output."""
    prompt = PROMPTS["pairwise_scorecard"].format(topic=topic, purpose=purpose or "N/A", extra_instructions=extra_instructions,
                                                  report_1=_clip(report_first), report_2=_clip(report_second),
                                                  scorecard_1=card_first, scorecard_2=card_second)
    out = call(judge, prompt, max_tokens=2000)
    w = str(out.get("winner", "tie")).strip()
    return {"1": "first", "2": "second"}.get(w, "tie"), out


B_MAX_B64 = 18_000_000  # bytes of base64 image data per request; above this the pages are downscaled (logged)


def load_images_small(paths, width=800, quality=60):
    """Pages downscaled to `width` px (JPEG), for requests whose full-size images would be too large."""
    import io
    from PIL import Image
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=quality)
        out.append(("image/jpeg", base64.b64encode(buf.getvalue()).decode()))
    return out


def pairwise_12d(judge, pages_first, pages_second, topic, purpose, extra_instructions=""):
    """Plan v8, scheme B: pairwise on 12 aspects in three equally weighted groups, from page screenshots only (no scores,
    no sources). Returns ('first' | 'second' | 'tie', raw output, downscaled?)."""
    prompt = PROMPTS["pairwise_12d"].format(topic=topic, purpose=purpose or "N/A", extra_instructions=extra_instructions,
                                            n1=len(pages_first), n2=len(pages_second))
    paths = list(pages_first) + list(pages_second)
    imgs = load_images(paths)
    small = sum(len(b) for _, b in imgs) > B_MAX_B64
    if small:
        imgs = load_images_small(paths)
    try:
        out = call(judge, prompt, max_tokens=3000, images=imgs)
    except RuntimeError as e:
        if small or not any(k in str(e).lower() for k in ("413", "too large", "exceed", "payload", "size")):
            raise
        small = True
        out = call(judge, prompt, max_tokens=3000, images=load_images_small(paths))
    w = str(out.get("winner", "tie")).strip()
    return {"1": "first", "2": "second"}.get(w, "tie"), out, small


def split_sentences(body):
    return [s.strip() for s in re.split(r"(?<=[.!?。])\s+|\n+", body) if s.strip()]


_WORD = re.compile(r"[a-z0-9]{3,}")


def relevant_snippets(snippets, claim, k):
    """At most k snippets for one claim. Sources with <= k snippets are passed unchanged (ScienceSage and STORM keep
    <= 8 retrieved passages per source); for whole fetched pages (Gemini agent) the k chunks with the highest word
    overlap with the claim are used, in page order, so a supporting passage deep in the page is not missed."""
    snippets = [x for x in snippets if x]
    if len(snippets) <= k:
        return snippets
    cw = set(_WORD.findall(claim.lower()))
    scored = sorted(range(len(snippets)), key=lambda i: -len(cw & set(_WORD.findall(snippets[i].lower()))))[:k]
    return [snippets[i] for i in sorted(scored)]


def citation_check(judge, report_norm, evidence, n_claims=20, batch=5, seed=13, snip_chars=1500, max_snips=8):
    """ALCE-style: recall = share of sampled cited sentences fully supported; precision = share of citations relevant.
    Evidence per citation: up to max_snips passages (claim-relevant chunks when a source has more, see relevant_snippets)."""
    body = report_norm.split("\n## References\n")[0]
    cands = [s for s in split_sentences(body) if re.search(r"\[\d+\]", s) and len(s) > 30 and not s.startswith("#")]
    ev = {int(k): v for k, v in evidence.items()}
    cands = [s for s in cands if any(ev.get(int(n), {}).get("snippets") for n in re.findall(r"\[(\d+)\]", s))]
    if not cands:
        return None
    rng = random.Random(seed)
    sample = rng.sample(cands, min(n_claims, len(cands)))
    results = []
    for i in range(0, len(sample), batch):
        chunk = sample[i:i + batch]
        blocks = []
        for j, s in enumerate(chunk):
            cid = i + j
            cites = sorted({int(n) for n in re.findall(r"\[(\d+)\]", s)})
            ps = []
            for n in cites:
                sn = " ... ".join(x[:snip_chars] for x in relevant_snippets(ev.get(n, {}).get("snippets", []), s, max_snips)) \
                    or "(no passage available)"
                ps.append(f"  [citation {n}] (source: {_domain(ev.get(n, {}).get('url', ''))}) {sn}")
            blocks.append(f"CLAIM {cid}: {s}\n" + "\n".join(ps))
        out = call(judge, PROMPTS["citation"].format(claims_block="\n\n".join(blocks)), max_tokens=3000)
        for c in out.get("claims", []):
            if isinstance(c, dict):
                try:
                    c["text"] = sample[int(c.get("claim_id"))]
                except (TypeError, ValueError, IndexError):
                    pass
        results.extend(out.get("claims", []))
    full = sum(1 for c in results if c.get("support") == "full")
    partial = sum(1 for c in results if c.get("support") == "partial")
    cits = [v.get("relevant") for c in results for v in (c.get("citations") or {}).values() if isinstance(v, dict)]
    credible_full = sum(1 for c in results if c.get("support") == "full" and any(
        isinstance(v, dict) and v.get("relevant") and v.get("credible") for v in (c.get("citations") or {}).values()))
    return {"n_claims": len(results), "recall_full": full / len(results) if results else None,
            "recall_partial_or_full": (full + partial) / len(results) if results else None,
            "precision": (sum(1 for x in cits if x) / len(cits)) if cits else None,
            "credible_support": credible_full / len(results) if results else None, "claims": results}


def _domain(url):
    from urllib.parse import urlparse
    if url.startswith("unresolved://"):
        return url[len("unresolved://"):] or "unknown"
    return (urlparse(url).hostname or "internal document").removeprefix("www.")


def prose_sentences(report_norm):
    """Prose sentences of the report body (no headings, tables, code / Mermaid blocks, display math, captions,
    reference list); fragments under 6 words are ignored."""
    body = report_norm.split("\n## References\n")[0]
    body = re.sub(r"```.*?```", "\n", body, flags=re.S)
    body = re.sub(r"\$\$.*?\$\$", "\n", body, flags=re.S)
    out = []
    for para in body.split("\n"):
        p = para.strip()
        if not p or p.startswith(("#", "|", ">")) or (p.startswith("*") and p.endswith("*") and not p.startswith("**")):
            continue
        p = re.sub(r"^([-*+]|\d+[.)])\s+", "", p)
        for sent in re.split(r"(?<=[.!?。])\s+", p):
            if len(sent.split()) >= 6:
                out.append(sent.strip())
    return out


def uncited_check(judge, report_norm, n_max=20, batch=10, seed=17):
    """Uncited claim share = (uncited prose sentences / prose sentences) x (share of sampled uncited sentences that
    the judge labels as claims needing a source)."""
    sents = prose_sentences(report_norm)
    if not sents:
        return None
    uncited = [x for x in sents if not re.search(r"\[\d+\]", x)]
    if not uncited:
        return {"n_sentences": len(sents), "uncited_share": 0.0, "claim_rate": None, "uncited_claim_share": 0.0, "n_judged": 0}
    sample = random.Random(seed).sample(uncited, min(n_max, len(uncited)))
    labels = []
    for i in range(0, len(sample), batch):
        chunk = sample[i:i + batch]
        block = "\n".join(f"{i + j}. {x}" for j, x in enumerate(chunk))
        out = call(judge, PROMPTS["uncited"].format(sentences_block=block), max_tokens=1500)
        labels += [bool(x.get("claim")) for x in (out.get("labels") or []) if isinstance(x, dict)]
    claim_rate = sum(labels) / len(labels) if labels else None
    share = len(uncited) / len(sents)
    return {"n_sentences": len(sents), "uncited_share": share, "claim_rate": claim_rate, "n_judged": len(labels),
            "uncited_claim_share": share * claim_rate if claim_rate is not None else None}


if __name__ == "__main__":  # smoke: python3 -I code/judge.py <report_norm.md> <topic> <purpose>
    pg_auth.load_repo_env()
    rep = Path(sys.argv[1]).read_text()
    for j in JUDGES:
        t0 = time.time()
        scores, _ = rubric(j, rep, sys.argv[2], sys.argv[3])
        print(j, scores, f"{time.time() - t0:.1f}s")
    print(STATS)
