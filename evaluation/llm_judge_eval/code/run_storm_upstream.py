"""Run upstream Stanford STORM (knowledge-storm 1.1.0 from PyPI, unmodified code) as the E3 baseline, plan v6 stack.

Configuration follows upstream examples/storm_examples/run_storm_wiki_gpt.py defaults
(max_conv_turn=3, max_perspective=3, search_top_k=3, max_thread_num=3; all four stages on), with:
  - every LM role = Gemini-4-argon via the GenAI gateway's Vertex OpenAI-compatible endpoint (litellm "openai/" route);
    temperature/top_p dropped (Google's default sampling, as in ScienceSage), max_tokens + 8000 thinking headroom
    (Gemini counts thinking tokens against the output limit), fresh bearer token per call, no caching;
  - retriever = the same GeminiGroundingRM(mode="web") that ScienceSage's Web source uses, loaded from the frozen
    ScienceSage snapshot under the alias package "sciencesage_ks" (both packages are named knowledge_storm);
  - input topic = "{topic}. Goal: {goal}" (upstream STORM has no purpose argument; authors' decision 2026-11-25);
  - HTTP User-Agent: Wikipedia now answers python-requests' default User-Agent with 403, which silently disabled
    STORM's persona step (it reads the tables of contents of related Wikipedia articles) in all 60 v5 runs. The process
    default User-Agent is set to the browser string ScienceSage's persona generator sends; STORM's code is unchanged.
EVAL_API=direct (see stack.py): every LM role = EVAL_GEN_MODEL through the OpenAI API (OPENAI_API_KEY); the retriever is
the same backend SS-DR uses in that mode: GeminiGroundingRM on the public Gemini API (GEMINI_API_KEY) or upstream's
GoogleSearch (GOOGLE_API_KEY, GOOGLE_CSE_ID).
Run with stormEnv: .../envs/stormEnv/bin/python -I code/run_storm_upstream.py --topic-id ID --topic T --purpose P --out DIR
"""
import argparse, datetime, importlib, json, os, sys, time, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pg_auth  # noqa: E402
from stack import WORKTREE, direct_api, direct_search_backend, gen_model  # noqa: E402

HEADROOM = 8000


BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/120.0.0.0 Safari/537.36")  # same string as ScienceSage's persona_generator.py


def set_default_user_agent():
    import requests.utils
    requests.utils.default_user_agent = lambda name="python-requests": BROWSER_UA


def load_grounding_rm():
    """Import sciencesage-eval-v6/knowledge_storm/gemini_grounding.py without running that package's __init__."""
    pkg = types.ModuleType("sciencesage_ks")
    pkg.__path__ = [str(WORKTREE / "knowledge_storm")]
    sys.modules["sciencesage_ks"] = pkg
    return importlib.import_module("sciencesage_ks.gemini_grounding").GeminiGroundingRM


def storm_topic(topic, purpose):
    return f"{topic}. Goal: {purpose}" if purpose.strip() else topic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic-id", required=True); ap.add_argument("--topic", required=True)
    ap.add_argument("--purpose", default="")  # appended to the topic (upstream STORM has no purpose input)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pg_auth.load_repo_env()
    set_default_user_agent()
    # Mac evaluation shim: bound MPS tensor shapes (see mps_shim/sitecustomize.py); -I skips sitecustomize, so load it here
    os.environ.setdefault("SS_PAD_MULTIPLE", "128")
    import importlib.util
    _spec = importlib.util.spec_from_file_location("mps_shim", HERE / "mps_shim" / "sitecustomize.py")
    _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
    from knowledge_storm import STORMWikiRunnerArguments, STORMWikiRunner, STORMWikiLMConfigs
    from knowledge_storm.lm import LitellmModel, litellm_completion
    import importlib.metadata as md
    import ujson

    direct, GEN_MODEL = direct_api(), gen_model()
    if direct:
        api_base, extra_headers = os.getenv("OPENAI_BASE_URL") or None, None
    else:
        base = os.environ["GEMINI_URL"].rstrip("/")
        proj, loc = os.environ.get("GEMINI_VERTEX_PROJECT", "genai-platform"), os.environ.get("GEMINI_VERTEX_LOCATION", "global")
        api_base, extra_headers = f"{base}/v1/projects/{proj}/locations/{loc}/endpoints/openapi", pg_auth.custom_headers()
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    class GeminiLM(LitellmModel):
        """Upstream LitellmModel with request-time adaptation for Gemini through the gateway (thread-safe, no caching).

        temperature stays in self.kwargs because upstream modules read it; it is stripped per request.
        """

        def __init__(self, max_tokens, **kw):
            super().__init__(model=f"openai/{GEN_MODEL}", api_base=api_base, extra_headers=extra_headers,
                             max_tokens=max_tokens, temperature=1.0, **kw)

        def __call__(self, prompt=None, messages=None, **kw):
            kw.pop("cache", None)
            messages = messages or [{"role": "user", "content": prompt}]
            req = {**self.kwargs, **kw}
            for k in ("temperature", "top_p", "n"):
                req.pop(k, None)
            req["max_tokens"] = int(req.pop("max_tokens", 1000)) + HEADROOM
            req["api_key"] = os.environ["OPENAI_API_KEY"] if direct else pg_auth.bearer_token()  # gateway token: cached, refreshed
            response = litellm_completion(ujson.dumps(dict(model=self.model, messages=messages, **req)))
            response_dict = response.json()
            self.log_usage(response_dict)
            outputs = [c.message.content if hasattr(c, "message") else c["text"] for c in response["choices"]]
            self.history.append(dict(prompt=prompt, messages=messages, outputs=outputs, usage=dict(response_dict["usage"])))
            return outputs

    lm_configs = STORMWikiLMConfigs()  # upstream example token limits
    lm_configs.set_conv_simulator_lm(GeminiLM(500))
    lm_configs.set_question_asker_lm(GeminiLM(500))
    lm_configs.set_outline_gen_lm(GeminiLM(400))
    lm_configs.set_article_gen_lm(GeminiLM(700))
    lm_configs.set_article_polish_lm(GeminiLM(4000))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    args = STORMWikiRunnerArguments(output_dir=str(out), max_conv_turn=3, max_perspective=3, search_top_k=3, max_thread_num=3)
    grounding = not direct or direct_search_backend() == "gemini_grounding"
    if direct and grounding:
        os.environ.pop("GEMINI_URL", None)  # public Gemini API with GEMINI_API_KEY
        rm = load_grounding_rm()(mode="web", k=args.search_top_k)
    elif direct:
        from knowledge_storm.rm import GoogleSearch
        rm = GoogleSearch(google_search_api_key=os.environ["GOOGLE_API_KEY"], google_cse_id=os.environ["GOOGLE_CSE_ID"],
                          k=args.search_top_k)
    else:
        rm = load_grounding_rm()(mode="web", k=args.search_top_k, headers_provider=pg_auth.headers)
    runner = STORMWikiRunner(args, lm_configs, rm)
    t0 = time.time(); status, err = "completed", ""
    try:
        runner.run(topic=storm_topic(a.topic, a.purpose), do_research=True, do_generate_outline=True, do_generate_article=True, do_polish_article=True)
        runner.post_run()
        for lm in (lm_configs.conv_simulator_lm, lm_configs.question_asker_lm, lm_configs.outline_gen_lm,
                   lm_configs.article_gen_lm, lm_configs.article_polish_lm):
            for h in lm.history:  # runner resets the usage counters itself, so sum from history
                u = h.get("usage") or {}
                usage["prompt_tokens"] += u.get("prompt_tokens", 0) or 0; usage["completion_tokens"] += u.get("completion_tokens", 0) or 0
    except Exception as e:
        status, err = "failed", f"{type(e).__name__}: {e}"[:2000]
    meta = {"system": "storm_upstream", "package": f"knowledge-storm {md.version('knowledge-storm')}", "model": GEN_MODEL,
            "retriever": "GeminiGroundingRM(web)" if grounding else "GoogleSearch",
            "grounding_stats": rm.client.stats.as_dict() if grounding else {},
            "topic_id": a.topic_id, "topic": a.topic, "purpose": a.purpose, "storm_input": storm_topic(a.topic, a.purpose),
            "status": status, "error": err,
            "seconds": round(time.time() - t0, 1), "usage": usage,
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("topic_id", "status", "seconds", "usage", "error")}))


if __name__ == "__main__":
    main()
