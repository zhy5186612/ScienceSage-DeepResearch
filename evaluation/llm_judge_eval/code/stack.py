"""Generation stack, shared by every runner: Gemini-4-argon for every LLM role, Web/Patent search through Gemini
grounding. The ScienceSage code that is run is this repository (evaluation/ sits at its root); set SSDR_ROOT to run
another checkout. The paper's runs used frozen worktrees of feature-jtbd:
  v2 (plan v7, default): synthesis v2 (= feature-jtbd c1f0afe) plus the Free style (2bb6a06)
  v1 (plan v6, for the v1->v2 ablation): feature-jtbd @ db85fd2 (set SSDR_ROOT_V1)"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WORKTREES = {"v2": Path(os.getenv("SSDR_ROOT") or REPO),
             "v1": Path(os.getenv("SSDR_ROOT_V1") or os.getenv("SSDR_ROOT") or REPO)}
WORKTREE = WORKTREES["v2"]
GEN_MODEL = "gemini-4-argon"  # the paper's generator (gateway mode)

# API access (read at call time, after pg_auth.load_repo_env() has loaded the repository .env):
#   EVAL_API=gateway (default): the paper's setup. Every model goes through an enterprise GenAI gateway (pg_auth):
#     Gemini for generation, Gemini grounding for Web/Patent search, GPT-6.1 Sol and Claude Sonnet 5.5 as judges.
#   EVAL_API=direct: public APIs with plain keys.
#     - OPENAI_API_KEY: SS-DR, upstream STORM and the simulated user (EVAL_GEN_MODEL, default gpt-4o), and the GPT judge.
#     - ANTHROPIC_API_KEY: the Claude judge.
#     - GEMINI_API_KEY: Web/Patent search for SS-DR and STORM through Gemini grounding with Google Search (the paper's
#       search backend, here on the public Gemini API), and the Gemini LangGraph baseline.
#     - Without GEMINI_API_KEY (or with EVAL_SEARCH_BACKEND=google_cse): Google Programmable Search
#       (GOOGLE_API_KEY + GOOGLE_CSE_ID, + GOOGLE_PATENT_CSE_ID), which Google shuts down on 2027-01-01.
#     Results are not comparable with the paper's: the generator differs.


def direct_api() -> bool:
    return (os.getenv("EVAL_API") or "gateway").strip().lower() == "direct"


def direct_search_backend() -> str:
    """Web/Patent search backend in direct mode: gemini_grounding (public Gemini API key) or google_cse."""
    return os.getenv("EVAL_SEARCH_BACKEND") or ("gemini_grounding" if os.getenv("GEMINI_API_KEY") else "google_cse")


def gen_model() -> str:
    """Generator for SS-DR, upstream STORM and the simulated user."""
    return os.getenv("EVAL_GEN_MODEL") or ("gpt-4o" if direct_api() else GEN_MODEL)


# Environment for ScienceSage runners (backend/run_storm_gpt.py, run_costorm_gpt.py).
SCIENCESAGE_ENV = {
    "LLM_PROVIDER": "gemini",
    "GEMINI_MODEL": GEN_MODEL,
    "WEB_SEARCH_BACKEND": "gemini_grounding",
    "PATENT_SEARCH_BACKEND": "gemini_grounding",
}
# Variables from the v5 stack that must not leak into v6 runs.
DROP_ENV = ("LLM_DEPLOYMENT_OVERRIDE", "OPENAI_API_TYPE")


def sciencesage_env(base: dict) -> dict:
    if direct_api():  # the product's public OpenAI mode; GEMINI_URL is dropped so grounding uses GEMINI_API_KEY
        env = {k: v for k, v in base.items() if k not in ("LLM_PROVIDER", "LLM_DEPLOYMENT_OVERRIDE", "GEMINI_URL")}
        env.update(OPENAI_API_TYPE="openai", ENCODER_API_TYPE="openai", OPENAI_MODEL=gen_model(),
                   WEB_SEARCH_BACKEND=direct_search_backend(), PATENT_SEARCH_BACKEND=direct_search_backend())
        return env
    env = {k: v for k, v in base.items() if k not in DROP_ENV}
    env.update(SCIENCESAGE_ENV, GEMINI_MODEL=gen_model())
    return env
