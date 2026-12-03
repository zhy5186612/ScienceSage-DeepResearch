# ScienceSage Deep Research (SS-DR)

ScienceSage Deep Research is a deep-research web application built on
[STORM and Co-STORM](https://github.com/stanford-oval/storm). It turns a topic and an optional purpose into a long,
cited report. It has been deployed to R&D teams at Procter & Gamble since March 2026.

Compared with STORM and Co-STORM, SS-DR adds:

- **Source control with automatic routing.** Choose Web, Paper (OpenAlex / Semantic Scholar), Patent or Internal (your
  own vector index), or **Auto**. In Auto mode an LLM router picks one or more sources for *every* search query the agents
  generate.
- **A declarative style registry.** A report style is a YAML file that overrides the prompts of the STORM and Co-STORM
  modules. Three styles ship:
  - **Wiki**: the original STORM behaviour.
  - **JTBD**: Jobs-To-Be-Done consumer research, with an enforced seven-section scaffold.
  - **Free**: a compact, goal-first report.
- **Two operation modes.**
  - **AutoPilot** runs STORM end to end.
  - **CoPilot** runs a restructured Co-STORM discussion. You can steer it with feedback aimed at a section or an expert,
    or switch sources mid-session.
- **Grounded, goal-directed synthesis** (both modes):
  - goal planning: the purpose is turned into sub-questions;
  - topic-anchored, diverse and credible evidence selection;
  - cite-every-claim writing with a self-check;
  - report-level coverage and consistency passes.
- **An evaluation harness** (`evaluation/`): LLM-as-judge rubric and pairwise comparisons, ALCE-style verifiability, and
  baselines (upstream STORM and a Gemini LangGraph research agent).

A screencast of the system accompanies the paper as supplementary material.

---

## 1. Install

### Option A: Docker (simplest)

Requirements: Docker, an OpenAI API key, and a Gemini API key for web and patent search (Gemini grounding with Google
Search; see [Web and patent search](#web-and-patent-search)).

```bash
git clone https://github.com/zhy5186612/ScienceSage-DeepResearch.git
cd ScienceSage-DeepResearch
cp example.env .env
# edit .env: OPENAI_API_KEY; GEMINI_API_KEY, WEB_SEARCH_BACKEND=gemini_grounding, PATENT_SEARCH_BACKEND=gemini_grounding
# optional: OPENAI_MODEL=gpt-4o (default) or another OpenAI chat model
docker compose -f docker-compose.public.yml up -d --build
```

Open <http://localhost:3000>. The API listens on <http://localhost:8000>. Sessions are saved in `./Data`.

### Option B: from source

Requirements: Python ≥ 3.10 and Node.js with npm.

```bash
git clone https://github.com/zhy5186612/ScienceSage-DeepResearch.git
cd ScienceSage-DeepResearch
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
(cd frontend && npm install --legacy-peer-deps)
cp example.env .env        # then fill in the keys (see below)
./scripts/run_app.sh       # backend on http://127.0.0.1:8000, frontend on http://localhost:3000
```

Other launchers:

| Command | What it runs |
|---|---|
| `./scripts/run_app.sh --build` | Production frontend build |
| `./scripts/run_backend.sh` | Backend only |
| `./scripts/run_frontend.sh` | Frontend only |

Set `NEXT_PUBLIC_API_BASE` if the frontend cannot reach the backend.

### Configuration (`.env`)

`example.env` documents every variable. The minimum for a public setup:

| Variable | Purpose |
|---|---|
| `OPENAI_API_TYPE=openai`, `OPENAI_API_KEY`, `OPENAI_MODEL` | LLM for every role (role-specific overrides are listed in `example.env`) |
| `ENCODER_API_TYPE=openai` | Embeddings via `text-embedding-3-small` |
| `GEMINI_API_KEY`, `WEB_SEARCH_BACKEND=gemini_grounding`, `PATENT_SEARCH_BACKEND=gemini_grounding` | Web and Patent sources through Gemini grounding (below) |
| `OPENALEX_API_KEY` | Paper source (OpenAlex) |
| `WEAVIATE_*` (optional) | Internal source: a Weaviate index of your own documents. Without it, Auto skips this source |

### Web and patent search

The Web and Patent sources, and the web and patent retrievers the Auto router can pick, use one of two backends:

- **Gemini grounding with Google Search (recommended; used in the paper).** For each search query, Gemini runs its own
  Google searches. SS-DR then resolves the cited links, fetches and splits the pages, and applies the source-quality
  filter. In patent mode, only patents.google.com pages are kept. To use it with a plain API key:
  1. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey).
  2. In `.env`, set:
     ```bash
     GEMINI_API_KEY=your-key
     WEB_SEARCH_BACKEND=gemini_grounding
     PATENT_SEARCH_BACKEND=gemini_grounding
     # optional: GROUNDING_MODEL=gemini-4-argon (default; any Gemini model that supports Google Search grounding)
     ```
  3. Leave `GEMINI_URL` unset; it is only for an enterprise gateway and takes precedence over the key.
  4. Restart the app.

  - **Only search changes.** The LLM roles keep using OpenAI.
  - **Cost.** Each search query is one grounded Gemini call, billed by Google, including its grounded-search fee.
  - **Tuning.** Limits and timeouts are the `GROUNDING_*` settings in `example.env`.
  - **Test the key.** Run this from the repository root; it should print three page URLs:
    ```bash
    set -a; source .env; set +a
    python -c "from knowledge_storm.gemini_grounding import GeminiGroundingSearch as G; print([r['url'] for r in G(mode='web', k=3).search('enzymes in laundry detergents')])"
    ```
- **Google Programmable Search** (`WEB_SEARCH_BACKEND=google_cse`, the default when unset). It uses `GOOGLE_API_KEY`
  and `GOOGLE_CSE_ID`, plus `GOOGLE_PATENT_CSE_ID` for a patent-restricted engine. Google shuts this API down on
  2027-01-01.

Optional backends:
- **Gemini for every LLM role.** `LLM_PROVIDER=gemini` routes all roles through Vertex AI's OpenAI-compatible endpoint
  behind a gateway (`GEMINI_URL`, `GEMINI_VERTEX_PROJECT`; see `knowledge_storm/gemini_gateway.py`). The plain API key
  covers grounded search only.
- **Enterprise gateway.** The Azure / GenAI-proxy variables (`OPENAI_API_TYPE=azure`, `GENAI_PROXY`, `AZURE_*`) are for
  an Azure OpenAI deployment behind such a gateway.

---

## 2. Use

1. **New session.** Enter a topic and, optionally, a *purpose* (who the report is for and what it should help decide).
   The purpose drives goal planning, the outline and the writing.
2. **Choose Source, Style and Mode.**
   - **Source:** *Auto* (recommended), Web, Paper, Patent or Internal.
   - **Style:** Wiki, JTBD or Free.
   - **Mode:** AutoPilot or CoPilot.
3. **AutoPilot** shows five progress steps and the simulated expert conversations, then the report: an executive summary,
   sections with inline `[n]` citations and a numbered reference list.
4. **CoPilot** shows a moderated multi-expert discussion and a live mind map. At each step you can:
   - **continue**;
   - **type feedback**, e.g. "For section X, use this guidance: …" or "For expert Y, please adjust …"; the expert panel is
     regenerated from it;
   - **switch the source**;
   - **request the report**.
5. **My Library.** Finished sessions are saved under `Data/library/`. You can reopen, rename or delete them, or export
   them to PDF.

Reports are written in the language of the query. When retrieval finds nothing for an aspect, the report states that the
evidence is insufficient instead of guessing. An LLM screen rejects harmful or non-research requests.

**Adding a style.** Copy `knowledge_storm/prompt_styles/Free.yaml` and edit the prompt overrides. A style can inherit
from another (`extends:`) and can declare a fixed section scaffold, as `JTBDbyConsumer.yaml` does. The style appears in
the selector without code changes.

**API.** `backend/run_costorm_api.py` (FastAPI) exposes these endpoints:

| Group | Endpoints |
|---|---|
| Runs | `POST /run`, `GET /status/{run_id}`, `GET /logs/{run_id}`, `POST /input/{run_id}`, `POST /stop/{run_id}` |
| Outputs | `GET /report/{run_id}`, `GET /instance_dump/{run_id}`, `GET /storm_history/{run_id}` |
| Library | `POST /archive`, `GET /library`, `POST /library/{id}/open_session`, `GET /library/{id}/report`, `GET /library/{id}/pdf`, `POST /library/{id}/rename`, `DELETE /library/{id}` |
| Other | `POST /retriever/{run_id}/switch`, `GET /styles`, `GET /health` |

---

## 3. Evaluate

`evaluation/README.md` describes the full procedure. In short:

- **Systems:** SS-DR, upstream STORM (`knowledge-storm==1.1.0`) and the Gemini LangGraph quickstart agent, all with the
  same LLM and Gemini-grounded web search.
- **Judges:** two LLM judges (GPT-6.1 Sol and Claude Sonnet 5.5) produce:
  - a five-criterion rubric score;
  - pairwise preference in both presentation orders;
  - an ALCE-style citation check (citation precision, full-support recall, credible support, uncited claims);
  - a *verified* pairwise comparison that also shows the judge its own citation check.
- **Released data:**
  - the 20 public WildSeek evaluation topics;
  - judge prompts and rubric;
  - aggregate results by topic id;
  - five example reports for one topic (`evaluation/examples/`).

  Internal topics and generated reports are not released; generate your own runs.

```bash
cd evaluation/llm_judge_eval
python3 -I code/orchestrate.py --pilot          # smoke test
python3 -I code/orchestrate.py                  # generate all runs (resumable)
python3 -I code/render_reports.py               # page images for rendered-view judging
python3 -I code/run_judging.py                  # judge (resumable)
python3 -I code/aggregate.py                    # results/tables.md and CSVs
python3 -I code/paper_tables.py                 # LaTeX tables in results/latex/
```

**Plain API keys.** The paper's runs went through an enterprise gateway. To run with public APIs instead, set
`EVAL_API=direct` in `.env` together with these keys:
- `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`, for the GPT and Claude judges and for generating the reports;
- `GEMINI_API_KEY`, for Gemini-grounded web search (the paper's search backend) and the Gemini baseline.

Model choices and caveats are in `evaluation/README.md` ("API access"). Results from this mode are not directly comparable
with the paper's, because the report generator differs.

---

## Repository layout

| Path | Contents |
|---|---|
| `backend/` | FastAPI server (`run_costorm_api.py`); STORM runner (`run_storm_gpt.py`); Co-STORM runner (`run_costorm_gpt.py`) |
| `frontend/` | Next.js client |
| `knowledge_storm/` | The STORM / Co-STORM engine with the extensions above. Key files: `multi_kb_routing_sciencesage.py` (Auto router), `prompt_styles/` (style registry), `synthesis_v2.py` (grounded synthesis), `gemini_grounding.py` (grounded search) |
| `evaluation/` | Evaluation harness, prompts, public topics, aggregate results, examples |
| `tests/` | Unit and mocked pipeline tests (`python -m pytest tests`) |
| `Dockerfile.public`, `docker-compose.public.yml` | Single-container public setup |
| `scripts/` | Launchers |

## Troubleshooting

- **`knowledge_storm` import error:** run `pip install -e .`.
- **Frontend cannot reach the backend:** check `HOST`/`PORT` and set `NEXT_PUBLIC_API_BASE=http://localhost:8000`.
- **Empty or poor retrieval:** check the search keys. Semantic Scholar rate-limits without an API key.
- **Behind a TLS-inspecting proxy:** put your CA bundle at `certs/full-mozilla-and-pg.pem`; the launchers then export
  `NODE_EXTRA_CA_CERTS`.

## Questions and requests

Please open an issue at <https://github.com/zhy5186612/ScienceSage-DeepResearch/issues> for questions, bug reports and
feature requests.

## Acknowledgments and license

SS-DR is a fork of [STORM / Co-STORM](https://github.com/stanford-oval/storm) (Shao et al., 2024; Jiang et al., 2024),
released under the MIT License (`LICENSE`). The evaluation topics are from WildSeek (CC BY-SA 4.0). The Gemini baseline is
[gemini-fullstack-langgraph-quickstart](https://github.com/google-gemini/gemini-fullstack-langgraph-quickstart)
(Apache-2.0).
