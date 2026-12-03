# Evaluating ScienceSage Deep Research (SS-DR)

This folder holds the code, prompts and topics behind the evaluation in our NAACL 2027 demo paper (§5, LLM-as-judge) and
its deployment statistics (§4, Table 1 and Figure 3). Generated reports and results are **not** included, apart from a few
example reports; to evaluate, generate your own runs with the steps below.

## Layout

| Path | Contents |
|---|---|
| `llm_judge_eval/code/` | Generation runners, report normalizer (blinding), judges, aggregation, paper tables |
| `llm_judge_eval/config/` | Public topic files, judge prompts (`judge_prompts/`), rubric, request template |
| `llm_judge_eval/baselines/gemini_quickstart/` | Not included: clone the Gemini baseline here (see Setup) |
| `analysis/` | Deployment usage: `library_stats/0[1-6]_*.py` run read-only on the library server; `usage_stats.py` builds Table 1 and Figure 3 from their outputs |
| `examples/pub01_bathroom_remodeling/` | Five blinded reports for one public topic (see below) |

## Systems and experiments

All systems use **Gemini-4-argon** for every LLM role, and Web/Patent search goes through **Gemini grounding with Google
Search** (`code/stack.py`):

- **SS-DR**: this repository, run through `backend/run_storm_gpt.py` (AutoPilot) and `backend/run_costorm_gpt.py`
  (CoPilot) with production defaults.
- **Upstream STORM**: `knowledge-storm==1.1.0` from PyPI, unmodified.
- **Gemini LangGraph agent**: [google-gemini/gemini-fullstack-langgraph-quickstart](https://github.com/google-gemini/gemini-fullstack-langgraph-quickstart)
  @ `e34e569` (Apache-2.0), at medium effort. Its graph is unmodified; `code/run_gemini_baseline.py` only swaps the
  model clients.

| ID | Comparison | Topics |
|---|---|---|
| E1 | AutoPilot with the Auto source vs Web-, Paper-, Patent-only (and Internal-only on internal topics) | 40 |
| E2 | JTBD vs Wiki style | 20 internal |
| E3 | SS-DR vs upstream STORM | 40 |
| E4 | CoPilot with a simulated user (hidden goal, three feedback turns) vs no feedback | 20 external |
| E5 | SS-DR vs Gemini agent | 40 |
| E6 | Free style vs Wiki and JTBD, in AutoPilot and CoPilot | 40 |

**Judges and scorecard (the paper's Tables 2 and 3).** GPT-6.1 Sol and Claude Sonnet 5.5 score every report on three
groups with four sub-metrics each:

| Group | Sub-metrics | Source |
|---|---|---|
| Verifiability | citation precision, full-support recall, credible support, 1 − uncited-claim share | ALCE-style check of up to 20 sampled cited sentences against the retrieved passages (`citation`, `uncited` prompts) |
| Content | relevance, goal alignment, coverage, breadth (1–5) | text rubric (`rubric`) |
| Readability | visual clarity, usefulness of visual aids, visual correctness, overall presentation (1–5) | rubric on screenshots of the rendered report (`rendered_rubric`) |

Sub-metrics are scaled to 0–1; a group is the mean of its four; the overall score weights the groups equally (fixed before
any score was computed; `code/scorecard.py`). Three pairwise schemes compare the reports of each comparison:
- **Scorecard** (deterministic): A wins if ahead (by at least 0.01) in at least two of the three groups, otherwise the
  overall score decides.
- **LLM + scorecard** (`pairwise_scorecard` prompt): the judge reads both reports, each with its scorecard from the same judge.
- **LLM, no metrics** (`pairwise_12d` prompt): the judge sees only the rendered pages and rates the same twelve aspects.

LLM verdicts are judged in both presentation orders, and a win needs both.

## Setup

**Gemini baseline.** Clone it at the commit we used:

```bash
git clone https://github.com/google-gemini/gemini-fullstack-langgraph-quickstart evaluation/llm_judge_eval/baselines/gemini_quickstart
git -C evaluation/llm_judge_eval/baselines/gemini_quickstart checkout e34e569
```

**Interpreters.** Each system runs in its own environment. `code/orchestrate.py` reads the interpreter paths from
environment variables; each defaults to the current interpreter.

| Variable | Environment |
|---|---|
| `SSDR_PYTHON` | This repository: `pip install -r requirements.txt && pip install -e .` |
| `STORM_PYTHON` | `pip install knowledge-storm==1.1.0` |
| `GEMINI_QS_PYTHON` | `pip install ./llm_judge_eval/baselines/gemini_quickstart/backend` |
| `JUDGE_PYTHON` | `pip install requests pandas numpy scipy statsmodels pyyaml openpyxl websocket-client matplotlib` (plus `azure-identity` for gateway mode) |

**Credentials.** Credentials are read from the repository `.env`; set `SSDR_ENV_FILE` to use another file. The variables
are listed in `example.env` (Gemini, grounding and evaluation sections).

**API access (`EVAL_API`).** Set `EVAL_API` in `.env` or the shell.

- **`EVAL_API=direct`: plain API keys.** Use this to run the evaluation without an enterprise gateway.

  | Key | Used for |
  |---|---|
  | `OPENAI_API_KEY` | The GPT judge (`JUDGE_GPT_MODEL`, default `gpt-5`). Also generation for SS-DR (its public OpenAI mode), upstream STORM and the CoPilot simulated user (`EVAL_GEN_MODEL`, default `gpt-4o`) |
  | `ANTHROPIC_API_KEY` | The Claude judge (`JUDGE_SONNET_MODEL`, default `claude-sonnet-5-5`) |
  | `GEMINI_API_KEY` | Web and Patent search for SS-DR and STORM through Gemini grounding with Google Search (the paper's search backend, on the public Gemini API; `GROUNDING_MODEL`, default `gemini-4-argon`). Also the Gemini LangGraph baseline (E5; `EVAL_GEMINI_MODEL`, default `gemini-4-argon`) |
  | `GOOGLE_API_KEY`, `GOOGLE_CSE_ID` (+ `GOOGLE_PATENT_CSE_ID`) | Fallback search when `GEMINI_API_KEY` is not set (Google Programmable Search; shut down on 2027-01-01). `EVAL_SEARCH_BACKEND=google_cse` or `gemini_grounding` forces a backend |

  Optional settings:
  - `JUDGE_GPT_REASONING_EFFORT` (default `medium`; set it empty for a non-reasoning judge model);
  - `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` for compatible endpoints.

  Results are **not directly comparable** with the paper's, because the generator differs (and the search backend too,
  without `GEMINI_API_KEY`). To approach the paper's setup, use Gemini grounding, the paper's judges
  (`JUDGE_GPT_MODEL`, `JUDGE_SONNET_MODEL`) and the same generator for all systems.
  The SS-DR runners reload `.env` with override. Keep `OPENAI_API_TYPE`, `OPENAI_MODEL`, `LLM_PROVIDER`, `GEMINI_URL`
  and the `*_SEARCH_BACKEND` variables out of `.env`, or consistent with `EVAL_API` and `EVAL_GEN_MODEL`; otherwise SS-DR may
  run a different model than the baselines.
- **`EVAL_API=gateway` (default): the paper's setup.** Every model goes through an enterprise GenAI gateway. Access uses an
  Azure AD service principal plus custom headers (`code/pg_auth.py`):

  | Model | Endpoint |
  |---|---|
  | Gemini-4-argon (generation and grounded search) | Vertex AI behind `GEMINI_URL` |
  | GPT-6.1 Sol (judge) | Azure OpenAI deployment `GPT-61-SOL-2026-09-29` behind `GENAI_PROXY` |
  | Claude Sonnet 5.5 (judge) | Vertex AI `rawPredict` behind `GENAI_PROXY` |

**Rendered view.** Rendered-view judging needs Google Chrome; set `CHROME_BIN` if it is not at the macOS default path.

## Run

```bash
cd evaluation/llm_judge_eval
python3 -I code/orchestrate.py --pilot             # smoke test on the pilot topics
python3 -I code/orchestrate.py [--only E1,E3,E5]   # generation, resumable; writes runs/<exp>/<cond>/<topic_id>/
python3 -I code/render_reports.py                  # page images for rendered-view judging
python3 -I code/run_judging.py --tasks rubric,citation,uncited,rendered_rubric   # per-report scores; resumable; writes judgments/
python3 -I code/scorecard.py                       # scorecard; writes results/v8/
python3 -I code/run_judging.py --tasks pairwise_scorecard,pairwise_12d             # the two LLM pairwise schemes
python3 -I code/scorecard.py                       # all three pairwise schemes; results/v8/v8_tables.md
python3 -I code/paper_tables_v8.py                 # LaTeX tables; writes results/latex/ (or $PAPER_TABLES_DIR)
```

`code/run_v8.sh` runs the readability, scorecard and pairwise steps unattended (`PAIR_EXPS=E3,E5,E35` restricts the
pairwise schemes to the baseline comparisons). `code/aggregate.py` writes per-criterion tables and diagnostics
(`results/tables.md`). All outputs (`runs/`, `judgments/`, `results/`) are created when you run the steps.

- `EVAL_TOPICS` selects the topic file in `config/` (default `topics_v6.jsonl`; released: the 20 external evaluation topics).
- `EVAL_RUNS` selects the runs folder (default `runs`).
- The development set used to tune the synthesis is `EVAL_TOPICS=topics_dev.jsonl EVAL_RUNS=runs_dev`.

**Deployment statistics.** The deployment library behind the paper's usage numbers is not released. To compute the same
statistics for your own deployment:
1. Run each `analysis/library_stats/0[1-6]_*.py` against your library folder (`LIBRARY_ROOT`, default `Data/library`).
   For example, `ssh <server> 'LIBRARY_ROOT=/path/to/library python3 -' < script > analysis/library_stats_<date>_raw/<name>.txt`.
2. Run `python3 -I analysis/usage_stats.py <date>`. It writes to `analysis/out/` (or `$PAPER_DIR`).

## Topics

- **External (pub01–pub20):** WildSeek topics with user goals (Jiang et al., 2024; CC BY-SA 4.0).
- **Internal (20):** drawn at random from the deployment library and from JTBD requests. They are confidential and not
  released, so E2 and the Internal-only condition cannot be rerun; the other experiments run on the 20 external topics.
- **Development:** pub21–pub25 (`topics_dev.jsonl`) plus five internal topics, used to tune the synthesis and never for
  reporting.
- `topics_tpub.jsonl` holds all 30 WildSeek topics we screened (pub01–pub30).

## Example reports

`examples/pub01_bathroom_remodeling/` contains the blinded reports (as the judges saw them, citations normalized to `[n]`)
for topic pub01, *Bathroom remodeling*. The goal is "To learn effective bathroom remodeling strategies for informed
discussions with contractors and vendors."

| File | System |
|---|---|
| `ssdr_autopilot_auto_wiki.md` | SS-DR default: AutoPilot, Auto source, Wiki style |
| `ssdr_autopilot_auto_free.md` | SS-DR, Free style |
| `ssdr_copilot_simulated_user.md` | SS-DR CoPilot with simulated-user feedback |
| `storm_upstream.md` | Upstream STORM |
| `gemini_langgraph_agent.md` | Gemini LangGraph agent |
