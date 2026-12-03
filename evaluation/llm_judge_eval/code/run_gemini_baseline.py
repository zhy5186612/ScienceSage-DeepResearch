"""Run Google's gemini-fullstack-langgraph-quickstart agent (unmodified graph) through the P&G Vertex proxy.

The agent code is imported from baselines/gemini_quickstart (Apache-2.0, commit e34e569). Only the model clients
are swapped: google.genai.Client -> Vertex-mode client pointed at $GEMINI_URL with an Azure bearer token, and
langchain_google_genai.ChatGoogleGenerativeAI -> a thin shim over that client. Effort "medium" = 3 initial
queries, 3 research loops (as defined in the quickstart frontend, App.tsx).

EVAL_API=direct (see stack.py): the client is a plain Gemini API client with GEMINI_API_KEY; the model is
EVAL_GEMINI_MODEL (default gemini-4-argon). The shims and the citation-link fix are kept.

Usage: .venvs/gemini_qs/bin/python -I code/run_gemini_baseline.py --topic-id ID --topic T --purpose P --out DIR
"""
import argparse, datetime, json, os, sys, threading, time, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pg_auth  # noqa: E402
from stack import direct_api  # noqa: E402

MODEL = "gemini-4-argon"
EFFORT = {"low": (1, 1), "medium": (3, 3), "high": (5, 10)}
USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "thoughts_tokens": 0, "calls": 0}
_ulock = threading.Lock()


def make_client():
    import google.auth.credentials
    from google import genai
    from google.genai import types as gt

    if direct_api():
        return genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    class AzureBearer(google.auth.credentials.Credentials):
        def refresh(self, request):
            self.token = pg_auth.bearer_token()
            self.expiry = None

        @property
        def valid(self):
            return True

        def before_request(self, request, method, url, headers):
            headers["Authorization"] = f"Bearer {pg_auth.bearer_token()}"

    return genai.Client(
        vertexai=True, project=os.environ.get("GEMINI_VERTEX_PROJECT", "genai-platform"),
        location=os.environ.get("GEMINI_VERTEX_LOCATION", "global"), credentials=AzureBearer(),
        http_options=gt.HttpOptions(base_url=os.environ["GEMINI_URL"].rstrip("/") + "/", api_version="v1",
                                    headers=pg_auth.custom_headers()),
    )


def track(resp):
    u = getattr(resp, "usage_metadata", None)
    with _ulock:
        USAGE["calls"] += 1
        if u:
            USAGE["prompt_tokens"] += u.prompt_token_count or 0
            USAGE["completion_tokens"] += u.candidates_token_count or 0
            USAGE["thoughts_tokens"] += getattr(u, "thoughts_token_count", 0) or 0


REDIRECTS = {}


FINISH_REASONS = []  # (mode, finish_reason) of each free-text (final answer) call; written to meta.json
REDIRECT_FAILURES = []  # (uri, reason) for links that could not be resolved; written to redirect_failures.json


def resolve_one(u, attempts=4):
    """Follow one grounding redirect (HEAD, then GET), with backoff; returns u if it cannot be resolved.

    v5 lost ~50% of the links here with no trace (exceptions were swallowed), so every failure reason is recorded."""
    import requests as _rq
    reason = ""
    for i in range(attempts):
        for method in (_rq.head, _rq.get):
            try:
                x = method(u, allow_redirects=False, timeout=15)
                loc = x.headers.get("Location")
                if loc:
                    return loc
                reason = f"HTTP {x.status_code}"
            except Exception as e:
                reason = type(e).__name__
        time.sleep(2 * (i + 1))
    REDIRECT_FAILURES.append((u, reason))
    return u


def resolve_now(resp):
    """Grounding redirect links expire within minutes: resolve them right after each search call (in parallel)."""
    try:
        chunks = resp.candidates[0].grounding_metadata.grounding_chunks or []
    except Exception:
        return
    todo = []
    for ch in chunks:
        u = getattr(getattr(ch, "web", None), "uri", None)
        if u and "grounding-api-redirect" in u and "vertexaisearch" in REDIRECTS.get(u, "vertexaisearch"):
            todo.append(u)
    if todo:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(todo))) as ex:
            for u, loc in zip(todo, ex.map(resolve_one, todo)):
                REDIRECTS[u] = loc


def install_shims(client):
    import google.genai as gmod

    class TrackedModels:
        def __init__(self, inner): self._inner = inner
        def generate_content(self, **kw):  # retries: the proxy occasionally drops connections
            for attempt in range(4):
                try:
                    r = self._inner.generate_content(**kw); track(r); resolve_now(r); return r
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(5 * (attempt + 1))

    class ClientShim:
        def __init__(self, *a, **k): self.models = TrackedModels(client.models)

    gmod.Client = ClientShim  # agent.graph does `from google.genai import Client` at import time

    class _Msg:
        def __init__(self, content): self.content = content

    class ChatGoogleGenerativeAI:  # minimal surface used by agent.graph
        def __init__(self, model, temperature=0, max_retries=3, api_key=None, **kw):
            self.model, self.temperature, self.max_retries = model, temperature, max_retries
            self._schema = None
        def with_structured_output(self, schema):
            c = ChatGoogleGenerativeAI(self.model, self.temperature, self.max_retries); c._schema = schema; return c
        def invoke(self, prompt):
            cfg = {"temperature": self.temperature}
            if self._schema is not None:
                cfg.update(response_mime_type="application/json", response_schema=self._schema)
            last = None
            for attempt in range(self.max_retries + 1):
                try:
                    if self._schema is not None:
                        r = client.models.generate_content(model=self.model, contents=prompt, config=cfg); track(r)
                        return self._schema.model_validate_json(r.text)
                    # Free-text calls (the final report) are streamed: the gateway drops long silent requests
                    # ("Server disconnected without sending a response", v6 pilot). Transport only: same model,
                    # prompt and config as the agent's non-streaming call.
                    # A stream can also end early without an error (gateway closes it): accept it only with
                    # finish_reason STOP; otherwise retry, and use the non-streaming call on the last attempt.
                    if attempt == self.max_retries:
                        r = client.models.generate_content(model=self.model, contents=prompt, config=cfg); track(r)
                        FINISH_REASONS.append(("nonstream", str(r.candidates[0].finish_reason)))
                        return _Msg(r.text)
                    parts, final, reason = [], None, None
                    for ch in client.models.generate_content_stream(model=self.model, contents=prompt, config=cfg):
                        final = ch
                        if ch.text:
                            parts.append(ch.text)
                        if ch.candidates and ch.candidates[0].finish_reason:
                            reason = str(ch.candidates[0].finish_reason)
                    if final is not None:
                        track(final)
                    FINISH_REASONS.append(("stream", reason))
                    if not reason or "STOP" not in reason:
                        raise RuntimeError(f"stream ended without STOP (finish_reason={reason})")
                    return _Msg("".join(parts))
                except Exception as e:  # retry transient proxy errors
                    last = e; time.sleep(2 * (attempt + 1))
            raise last

    stub = types.ModuleType("langchain_google_genai"); stub.ChatGoogleGenerativeAI = ChatGoogleGenerativeAI
    sys.modules["langchain_google_genai"] = stub


def fix_citation_url_replacement(graph):
    """Upstream bug fix (harness-level; the graph code is unchanged).

    finalize_answer swaps short citation ids back to grounding links with sequential str.replace, and ".../id/0-1" is a
    prefix of ".../id/0-12", so replacing 0-1 first turns 0-12 into "<link of 0-1>2": a dead link (HTTP 404). In the v6
    pilot 56 of 85 cited links were corrupted this way, and it is the cause of the ~40-50% "unresolved" links in v5.
    Sorting the sources longest-short-id-first before the original function runs makes every replacement exact."""
    node = graph.nodes["finalize_answer"].bound
    original = node.func

    def finalize_longest_first(state, config):
        state = dict(state)
        state["sources_gathered"] = sorted(state.get("sources_gathered", []), key=lambda x: len(x["short_url"]), reverse=True)
        return original(state, config)

    node.func = finalize_longest_first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic-id", required=True); ap.add_argument("--topic", required=True)
    ap.add_argument("--purpose", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--effort", default="medium", choices=list(EFFORT))
    a = ap.parse_args()
    pg_auth.load_repo_env()
    global MODEL
    MODEL = os.getenv("EVAL_GEMINI_MODEL") or MODEL
    if not direct_api():
        os.environ.setdefault("GEMINI_API_KEY", "unused-proxy-auth")  # agent.graph requires it to be set
    for k in ("QUERY_GENERATOR_MODEL", "REFLECTION_MODEL", "ANSWER_MODEL"):
        os.environ[k] = MODEL
    install_shims(make_client())
    sys.path.insert(0, str(HERE.parent / "baselines" / "gemini_quickstart" / "backend" / "src"))
    from agent.graph import graph  # noqa: E402
    fix_citation_url_replacement(graph)

    req = (HERE.parent / "config" / "request_template.txt").read_text().format(topic=a.topic, purpose=a.purpose or "N/A")
    n_q, n_loops = EFFORT[a.effort]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); status, err = "completed", ""
    try:
        state = graph.invoke({"messages": [{"role": "user", "content": req}], "initial_search_query_count": n_q,
                              "max_research_loops": n_loops, "reasoning_model": MODEL}, {"recursion_limit": 100})
        report = state["messages"][-1].content
        sources = state.get("sources_gathered", [])
        (out / "report.md").write_text(report)
        # Resolve grounding redirect links immediately (they expire); cache is read by normalize.py
        import re as _re, requests as _rq
        cache_p = out / "redirects.json"
        cache = json.load(open(cache_p)) if cache_p.exists() else {}
        cache.update({k: v for k, v in REDIRECTS.items() if "vertexaisearch" not in v})
        for u in set(_re.findall(r"https://vertexaisearch\.cloud\.google\.com/grounding-api-redirect/[^)\s]+", report)):
            if "vertexaisearch" in cache.get(u, "vertexaisearch"):
                cache[u] = resolve_one(u)
        tmp = cache_p.with_suffix(".tmp"); json.dump(cache, open(tmp, "w")); tmp.replace(cache_p)
        json.dump(sources, open(out / "sources.json", "w"), indent=1, ensure_ascii=False)
        json.dump(REDIRECT_FAILURES, open(out / "redirect_failures.json", "w"), indent=1)
        json.dump({"queries": state.get("search_query", []), "research_loop_count": state.get("research_loop_count")},
                  open(out / "trace.json", "w"), indent=1, ensure_ascii=False)
    except Exception as e:
        status, err = "failed", f"{type(e).__name__}: {e}"[:2000]
    meta = {"system": "gemini-quickstart", "commit": "e34e569", "model": MODEL, "effort": a.effort,
            "initial_queries": n_q, "max_loops": n_loops, "topic_id": a.topic_id, "topic": a.topic, "purpose": a.purpose,
            "status": status, "error": err, "seconds": round(time.time() - t0, 1), "usage": USAGE,
            "final_answer_finish_reasons": FINISH_REASONS,
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("topic_id", "status", "seconds", "usage", "error")}))


if __name__ == "__main__":
    main()
