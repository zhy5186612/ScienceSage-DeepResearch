import json
import os
import re
import sys
from argparse import ArgumentParser
from typing import Any, Dict, List

from dotenv import find_dotenv, load_dotenv

# Ensure repo root is importable for direct script execution.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from knowledge_storm.rm import GoogleSearch, MultiKBRoutingRM, WeaviateRM
from knowledge_storm.storm_wiki.engine import (
    STORMWikiLMConfigs,
    STORMWikiRunner,
    STORMWikiRunnerArguments,
)
from knowledge_storm.storm_wiki.modules.callback import BaseCallbackHandler


class LiveStormCallback(BaseCallbackHandler):
    """Stream `Warm start update:` markers while each Storm phase runs.

    The default `BaseCallbackHandler` is a no-op, so during the long
    `run_knowledge_curation_module` call (which can take many minutes)
    the frontend has nothing rich to display. This subclass emits
    flushed stdout lines that the API process forwards to the UI
    in near-real-time.
    """

    _MAX_BROWSE_LINES = 50

    def __init__(self) -> None:
        self._browse_seen: set = set()
        self._browse_emitted: int = 0
        self._browse_truncated: bool = False
        self._turn_index: int = 0

    @staticmethod
    def _emit_line(message: str) -> None:
        try:
            print(f"Warm start update: {message}", flush=True)
        except Exception:
            pass

    @staticmethod
    def _short(text: str, limit: int = 90) -> str:
        s = " ".join(str(text or "").split())
        return s if len(s) <= limit else s[: limit - 1] + "…"

    def on_identify_perspective_start(self, **kwargs):
        self._emit_line("Identifying expert perspectives for the topic…")

    def on_identify_perspective_end(self, perspectives, **kwargs):
        try:
            names = [self._short(str(p).split(":", 1)[0], 80) for p in (perspectives or [])]
            names = [n for n in names if n]
        except Exception:
            names = []
        self._emit_line(
            f"Identified {len(names)} expert persona(s)"
            + (": " + "; ".join(names) if names else "")
        )
        for name in names:
            self._emit_line(f"Persona: {name}")

    def on_information_gathering_start(self, **kwargs):
        self._emit_line("Information gathering started — interviewing experts and browsing sources…")

    def on_dialogue_turn_end(self, dlg_turn, **kwargs):
        self._turn_index += 1
        question = ""
        try:
            question = self._short(getattr(dlg_turn, "user_utterance", "") or "", 100)
        except Exception:
            question = ""
        urls = []
        try:
            for item in (getattr(dlg_turn, "search_results", None) or []):
                url = getattr(item, "url", None) if not isinstance(item, dict) else item.get("url")
                if url and url not in self._browse_seen:
                    self._browse_seen.add(url)
                    urls.append(url)
        except Exception:
            urls = []

        if question:
            self._emit_line(
                f"Q&A turn {self._turn_index}: \"{question}\" → {len(urls)} new source(s)"
            )

        for url in urls:
            if self._browse_emitted >= self._MAX_BROWSE_LINES:
                self._browse_truncated = True
                break
            self._emit_line(f"Finish browsing {url}")
            self._browse_emitted += 1

    def on_information_gathering_end(self, **kwargs):
        if self._browse_truncated:
            remaining = max(0, len(self._browse_seen) - self._browse_emitted)
            if remaining:
                self._emit_line(f"…and {remaining} more source(s) browsed")
        self._emit_line(
            f"Information gathering complete — {len(self._browse_seen)} unique source(s) collected"
        )

    def on_information_organization_start(self, **kwargs):
        self._emit_line("Organizing collected information into a knowledge base…")

    def on_direct_outline_generation_end(self, outline, **kwargs):
        try:
            n_headings = sum(1 for ln in str(outline or "").splitlines() if ln.strip().startswith("#"))
        except Exception:
            n_headings = 0
        self._emit_line(f"Direct outline drafted ({n_headings} heading(s))")

    def on_outline_refinement_end(self, outline, **kwargs):
        try:
            n_headings = sum(1 for ln in str(outline or "").splitlines() if ln.strip().startswith("#"))
        except Exception:
            n_headings = 0
        self._emit_line(f"Outline refined ({n_headings} heading(s))")

load_dotenv(find_dotenv(), override=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID")
GOOGLE_PATENT_CSE_ID = os.getenv("GOOGLE_PATENT_CSE_ID")
EMBEDDING_DEPLOYMENT_NAME = os.getenv("EMBEDDING_DEPLOYMENT_NAME")


def _emit(message: str) -> None:
    """Emit a Warm-start-style progress marker (one line, flushed)."""
    print(f"Warm start update: {message}", flush=True)


def _build_rm(retriever_mode: str, k: int):
    from knowledge_storm.search_backends import make_search_rm

    mode = str(retriever_mode or "Web").strip()
    if mode == "Auto":
        return MultiKBRoutingRM(k=k)
    if mode == "Web":  # WEB_SEARCH_BACKEND: google_cse | gemini_grounding
        return make_search_rm("web", k)
    if mode == "Patent":  # PATENT_SEARCH_BACKEND: google_cse | gemini_grounding
        return make_search_rm("patent", max(k, 8))
    if mode == "Paper":
        from knowledge_storm.multi_kb_routing_sciencesage import create_retrievers
        return create_retrievers(k=k, source="Paper")["openalex"]
    if mode == "SLR":
        return WeaviateRM(
            collection_name="Slr_contextual_sciencesage",
            embed_model="azure/" + (EMBEDDING_DEPLOYMENT_NAME or ""),
            k=k,
        )
    raise ValueError(f"Unknown retriever mode: {mode}")


def _storm_log_to_history(conversation_log: List[Dict]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for item in conversation_log or []:
        if not isinstance(item, dict):
            continue
        perspective = str(item.get("perspective") or "").strip() or "Expert"
        turns = item.get("dlg_turns") or []
        if not isinstance(turns, list):
            continue
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            normalized.append(
                {
                    "role": perspective,
                    "question": str(turn.get("user_utterance") or "").strip(),
                    "answer": str(turn.get("agent_utterance") or "").strip(),
                }
            )
    return normalized


def _safe_read_text(path: str) -> str:
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
    except Exception:
        return ""
    return ""


def _safe_read_json(path: str):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        return None
    return None


def _build_storm_info_dict(article_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Build a Co-Storm-compatible info_uuid_to_info_dict from Storm url_to_info.json.
    This enables clickable in-report citations and sidebar references in the existing frontend.
    """
    info_dict: Dict[str, Dict[str, Any]] = {}
    url_info_path = os.path.join(article_dir, "url_to_info.json")
    payload = _safe_read_json(url_info_path)
    if not isinstance(payload, dict):
        return info_dict

    url_to_info = payload.get("url_to_info") or {}
    url_to_unified_index = payload.get("url_to_unified_index") or {}
    if not isinstance(url_to_info, dict):
        return info_dict
    if not isinstance(url_to_unified_index, dict):
        url_to_unified_index = {}

    used_indices = set()
    next_idx = 1

    for url, raw_info in url_to_info.items():
        if not isinstance(raw_info, dict):
            continue

        unified_idx = url_to_unified_index.get(url)
        cite = None
        try:
            parsed = int(unified_idx)
            if parsed > 0:
                cite = parsed
        except Exception:
            cite = None

        if cite is None:
            candidate = raw_info.get("citation_uuid")
            try:
                parsed = int(candidate)
                if parsed > 0:
                    cite = parsed
            except Exception:
                cite = None

        if cite is None:
            while next_idx in used_indices:
                next_idx += 1
            cite = next_idx

        used_indices.add(cite)

        normalized_url = str(raw_info.get("url") or url or "").strip()
        info_dict[str(cite)] = {
            "url": normalized_url,
            "title": str(raw_info.get("title") or "").strip(),
            "description": str(raw_info.get("description") or "").strip(),
            "snippets": raw_info.get("snippets") if isinstance(raw_info.get("snippets"), list) else [],
            "meta": raw_info.get("meta") if isinstance(raw_info.get("meta"), dict) else {},
            "citation_uuid": cite,
        }

    return info_dict


# ---------- Per-step summary helpers (read just-written artifacts) ----------

def _build_storm_references_section(
    report_text: str, info_dict: Dict[str, Dict[str, Any]], topic: str
) -> str:
    """Build a localized References section listing every cited source.

    Mirrors Co-Storm's ``ArticleGenerationModule._build_references_section`` so
    AutoPilot (Storm) and CoPilot (Co-Storm) reports share an identical
    References format. The list includes the union of indices that appear inline
    in the report body and every index registered in ``info_dict`` so numbering
    stays sequential and nothing is dropped. Entries are listed in ascending
    order to line up with the inline ``[n]`` markers.
    """
    try:
        from knowledge_storm.collaborative_storm.modules.article_generation import (
            _references_heading,
        )
        heading = _references_heading(topic or "")
    except Exception:
        heading = "References"

    cited_indices = set()
    for raw in re.findall(r"\[(\d+)\]", report_text or ""):
        try:
            cited_indices.add(int(raw))
        except (TypeError, ValueError):
            continue
    for key in (info_dict or {}).keys():
        try:
            cited_indices.add(int(key))
        except (TypeError, ValueError):
            continue
    if not cited_indices:
        return ""

    lines: List[str] = []
    for index in sorted(cited_indices):
        info = (info_dict or {}).get(str(index))
        if not isinstance(info, dict):
            continue
        url = str(info.get("url") or "").strip()
        title = str(info.get("title") or "").strip()
        if not url and not title:
            continue
        if title and url:
            lines.append(f"[{index}] {title}. {url}")
        elif url:
            lines.append(f"[{index}] {url}")
        else:
            lines.append(f"[{index}] {title}")

    if not lines:
        return ""

    return f"## {heading}\n" + "\n".join(lines)

def _summarize_personas(article_dir: str) -> List[str]:
    """Read conversation_log.json and emit persona summary bullets."""
    bullets: List[str] = []
    conv_log = _safe_read_json(os.path.join(article_dir, "conversation_log.json")) or []
    if not isinstance(conv_log, list) or not conv_log:
        return bullets
    personas: List[Dict[str, Any]] = []
    for item in conv_log:
        if not isinstance(item, dict):
            continue
        persona = str(item.get("perspective") or "").strip()
        if not persona:
            continue
        turns = item.get("dlg_turns") or []
        turn_count = len(turns) if isinstance(turns, list) else 0
        personas.append({"name": persona, "turns": turn_count})
    if not personas:
        return bullets
    short = [p["name"].split(":", 1)[0].strip() or p["name"] for p in personas[:5]]
    bullets.append(
        f"Generated {len(personas)} expert persona(s): " + "; ".join(short)
    )
    for p in personas:
        short_name = p["name"][:80]
        bullets.append(
            f"Persona '{short_name}' completed {p['turns']} Q/A turn(s)"
        )
    return bullets


def _summarize_unique_sources(article_dir: str) -> str:
    """Read raw_search_results.json and return a single bullet about unique sources."""
    raw = _safe_read_json(os.path.join(article_dir, "raw_search_results.json")) or {}
    url_to_info = raw.get("url_to_info") if isinstance(raw, dict) else None
    if isinstance(url_to_info, dict) and url_to_info:
        return f"Retrieved {len(url_to_info)} unique supporting source(s)"
    return ""


def _summarize_outline(article_dir: str) -> List[str]:
    bullets: List[str] = []
    outline = _safe_read_text(os.path.join(article_dir, "storm_gen_outline.txt"))
    if not outline.strip():
        return bullets
    headings = [
        ln.strip()
        for ln in outline.splitlines()
        if ln.strip().startswith("#")
    ]
    titles = [re.sub(r"^#+\s*", "", h).strip() for h in headings]
    titles = [t for t in titles if t]
    bullets.append(f"Outline generated with {len(titles)} section heading(s)")
    for t in titles[:10]:
        bullets.append(f"Section: {t}")
    if len(titles) > 10:
        bullets.append(f"…and {len(titles) - 10} more section(s)")
    return bullets


_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def _summarize_article(article_dir: str) -> List[str]:
    bullets: List[str] = []
    text = _safe_read_text(os.path.join(article_dir, "storm_gen_article.txt"))
    if not text.strip():
        return bullets
    section_titles = [
        re.sub(r"^#+\s*", "", ln).strip()
        for ln in text.splitlines()
        if ln.strip().startswith("#")
    ]
    section_titles = [s for s in section_titles if s]
    word_count = len(text.split())
    cites = {int(m) for m in _CITATION_PATTERN.findall(text)}
    bullets.append(
        f"Drafted {len(section_titles)} section(s) totaling ~{word_count} words"
    )
    if cites:
        bullets.append(f"Inline citations used: {len(cites)}")
    for s in section_titles[:6]:
        bullets.append(f"Drafted section: {s}")
    return bullets


def _summarize_polish(article_dir: str) -> List[str]:
    bullets: List[str] = []
    draft = _safe_read_text(os.path.join(article_dir, "storm_gen_article.txt"))
    polished = _safe_read_text(os.path.join(article_dir, "storm_gen_article_polished.txt"))
    if not polished.strip():
        return bullets
    draft_words = len(draft.split()) if draft.strip() else 0
    polished_words = len(polished.split())
    if draft_words and polished_words:
        bullets.append(
            f"Polished article from ~{draft_words} to ~{polished_words} words"
        )
    else:
        bullets.append(f"Polished article (~{polished_words} words)")
    if "summary" in polished.lower().split("\n", 1)[0] or polished.lstrip().startswith("# "):
        # Lead/summary section is added by the polish module by default.
        bullets.append("Added the lead section and finalized formatting")
    cites = {int(m) for m in _CITATION_PATTERN.findall(polished)}
    if cites:
        bullets.append(f"Final citations retained: {len(cites)}")
    return bullets


def _summarize_compile(output_dir: str, references_count: int, qa_count: int, info_dict_size: int) -> List[str]:
    bullets: List[str] = []
    report_path = os.path.join(output_dir, "report.md")
    if os.path.exists(report_path):
        report_text = _safe_read_text(report_path)
        bullets.append(f"Saved report.md (~{len(report_text.split())} words)")
    else:
        bullets.append("Saved report.md")
    bullets.append(f"Compiled {references_count} reference entry(ies) from {references_count} unique URL(s)")
    bullets.append(f"Saved storm_conversation.json with {qa_count} Q/A entry(ies)")
    bullets.append(f"Saved instance_dump.json (info_uuid_to_info_dict size: {info_dict_size})")
    return bullets


# ---------------------------------------------------------------------------


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # Activate the requested prompt style BEFORE importing/instantiating any
    # STORM module that uses dspy.Signature docstrings. The activator swaps
    # the relevant Signature.__doc__ values in place.
    try:
        from knowledge_storm import prompt_styles as _prompt_styles
        _style_id = str(getattr(args, "style_id", "") or "wikipedia").strip() or "wikipedia"
        _prompt_styles.activate(_prompt_styles.load(_style_id))
        print(f"[style] active style: {_style_id}", flush=True)
    except Exception as _style_exc:
        print(f"[style] WARNING: could not activate style '{getattr(args, 'style_id', '')}': {_style_exc}", flush=True)

    lm_configs = STORMWikiLMConfigs()
    from knowledge_storm.model_config import llm_provider  # azure | openai | gemini

    openai_type = llm_provider()
    lm_configs.init_openai_model(openai_type=openai_type)

    retrieve_top_k = max(1, int(args.retrieve_top_k))
    rm = _build_rm(args.retriever, retrieve_top_k)

    runner_args = STORMWikiRunnerArguments(
        output_dir=args.output_dir,
        max_conv_turn=max(1, int(args.max_conv_turn)),
        max_perspective=max(1, int(args.max_perspective)),
        max_search_queries_per_turn=max(1, int(args.max_search_queries_per_turn)),
        disable_perspective=False,
        search_top_k=max(1, int(args.search_top_k)),
        retrieve_top_k=retrieve_top_k,
        max_thread_num=max(1, int(args.max_thread_num)),
        writing_purpose=str(args.writing_purpose or "").strip(),
    )
    runner = STORMWikiRunner(args=runner_args, lm_configs=lm_configs, rm=rm)

    # Initialize the per-topic article directory ahead of the engine call so
    # we can read intermediate artifacts to produce per-step UI summaries.
    runner.topic = args.topic
    from knowledge_storm.utils import truncate_filename  # local import to avoid top-level coupling
    runner.article_dir_name = truncate_filename(
        args.topic.replace(" ", "_").replace("/", "_")
    )
    runner.article_output_dir = os.path.join(args.output_dir, runner.article_dir_name)
    os.makedirs(runner.article_output_dir, exist_ok=True)
    article_dir = runner.article_output_dir

    print("Running Storm automatic pipeline...", flush=True)

    storm_callback_handler = LiveStormCallback()

    # ---- Step 1 / 5: Knowledge curation ----
    _emit(
        "Start researching the topic by chatting with multiple LLM experts (Step 1 / 5)"
    )
    runner.run_goal_planning()  # synthesis v2: goal sub-questions (no-op without a writing purpose)
    information_table = runner.run_knowledge_curation_module(
        ground_truth_url="None",
        callback_handler=storm_callback_handler,
    )
    _emit("Step 1/5: Collecting expert perspectives and browsing supporting sources")
    for bullet in _summarize_personas(article_dir):
        _emit(bullet)
    src_bullet = _summarize_unique_sources(article_dir)
    if src_bullet:
        _emit(src_bullet)

    # ---- Step 2 / 5: Outline generation ----
    _emit("Generating the article outline (Step 2 / 5)")
    outline = runner.run_outline_generation_module(
        information_table=information_table,
        callback_handler=storm_callback_handler,
    )
    _emit("Step 2/5: Generating the article outline")
    for bullet in _summarize_outline(article_dir):
        _emit(bullet)

    # ---- Step 3 / 5: Article generation ----
    _emit("Drafting the article from collected information (Step 3 / 5)")
    draft_article = runner.run_article_generation_module(
        outline=outline,
        information_table=information_table,
        callback_handler=storm_callback_handler,
    )
    _emit("Step 3/5: Drafting the article from collected information")
    for bullet in _summarize_article(article_dir):
        _emit(bullet)

    # ---- Step 4 / 5: Article polishing ----
    _emit("Polishing the article (Step 4 / 5)")
    runner.run_article_polishing_module(
        draft_article=draft_article, remove_duplicate=False
    )
    _emit("Step 4/5: Polishing the article")
    for bullet in _summarize_polish(article_dir):
        _emit(bullet)

    runner.post_run()

    # ---- Step 5 / 5: Compile final report and persist artifacts ----
    _emit("Compiling the final report (Step 5 / 5)")

    report_text = _safe_read_text(os.path.join(article_dir, "storm_gen_article_polished.txt"))
    if not report_text.strip():
        report_text = _safe_read_text(os.path.join(article_dir, "storm_gen_article.txt"))
    if not report_text.strip():
        report_text = f"# {args.topic}\n\nNo generated article content was found.\n"

    # Build the citation dictionary before writing the report so we can append a
    # References section consistent with the inline [n] markers.
    storm_info_dict = _build_storm_info_dict(article_dir)

    if not report_text.lstrip().startswith("#"):
        report_text = f"# {args.topic}\n\n{report_text}"

    references_section = _build_storm_references_section(
        report_text, storm_info_dict, args.topic
    )
    if references_section:
        report_text = f"{report_text.rstrip()}\n\n{references_section}".strip()

    report_path = os.path.join(args.output_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    conversation_log_path = os.path.join(article_dir, "conversation_log.json")
    conversation_log = []
    try:
        if os.path.exists(conversation_log_path):
            with open(conversation_log_path, "r", encoding="utf-8") as f:
                conversation_log = json.load(f)
    except Exception:
        conversation_log = []

    storm_history = _storm_log_to_history(conversation_log)
    with open(os.path.join(args.output_dir, "storm_conversation.json"), "w", encoding="utf-8") as f:
        json.dump(storm_history, f, indent=2)

    # Keep instance_dump schema minimally compatible with existing API/frontend expectations.
    instance_dump = {
        "runner_argument": {
            "topic": args.topic,
            "mode": "Storm",
            "retriever": args.retriever,
            "writing_purpose": str(args.writing_purpose or "").strip(),
        },
        "conversation_history": [],
        "knowledge_base": {
            "info_uuid_to_info_dict": storm_info_dict,
        },
    }
    with open(os.path.join(args.output_dir, "instance_dump.json"), "w", encoding="utf-8") as f:
        json.dump(instance_dump, f, indent=2)

    # Persist raw Storm conversation log for fallback parsing.
    with open(os.path.join(args.output_dir, "conversation_log.json"), "w", encoding="utf-8") as f:
        json.dump(conversation_log, f, indent=2)

    for bullet in _summarize_compile(
        args.output_dir,
        references_count=len(storm_info_dict),
        qa_count=len(storm_history),
        info_dict_size=len(storm_info_dict),
    ):
        _emit(bullet)
    _emit("Storm pipeline finished.")

    print("Storm pipeline finished.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--topic", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../Data",
    )
    parser.add_argument(
        "--retriever",
        type=str,
        choices=["Auto", "Web", "Patent", "Paper", "SLR"],
        default="Web",
    )
    parser.add_argument("--max_conv_turn", type=int, default=3)
    parser.add_argument("--max_perspective", type=int, default=4)
    parser.add_argument("--max_search_queries_per_turn", type=int, default=2)
    parser.add_argument("--search_top_k", type=int, default=3)
    parser.add_argument("--retrieve_top_k", type=int, default=5)
    parser.add_argument("--max_thread_num", type=int, default=8)
    parser.add_argument(
        "--style-id",
        dest="style_id",
        type=str,
        default="wikipedia",
        help="ID of the prompt style YAML under knowledge_storm/prompt_styles (default: wikipedia).",
    )
    parser.add_argument(
        "--writing-purpose",
        dest="writing_purpose",
        type=str,
        default="",
        help="User-provided writing purpose to guide persona, outline, and final report generation.",
    )
    main(parser.parse_args())