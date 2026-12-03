"""
Co-STORM pipeline powered by Azure OAI model and Google search engine.
You need to set up the following environment variables to run this script:
    - OPENAI_API_TYPE: OpenAI API type (e.g., 'openai' or 'azure')
    - AZURE_API_BASE: Azure API base URL if using Azure API
    - AZURE_API_VERSION: Azure API version if using Azure API
    - GOOGLE_API_KEY: Google API key
    - GOOGLE_CSE_ID: Google Custom Search Engine ID
    - GOOGLE_PATENT_CSE_ID: Google Patent Custom Search Engine ID

Output will be structured as below
args.output_dir/
    log.json           # Log of information-seeking conversation
    report.txt         # Final article generated
"""

import os
import json
import random
import sys
import re
import hashlib
import time
from argparse import ArgumentParser
from typing import List, Optional

# Ensure repo root is importable for direct script execution.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import requests
import dspy
from knowledge_storm.collaborative_storm.engine import (
    CollaborativeStormLMConfigs,
    RunnerArgument,
    CoStormRunner,
)
from knowledge_storm.dataclass import ConversationTurn, KnowledgeBase
from knowledge_storm.utils import detect_language
from knowledge_storm.collaborative_storm.modules.callback import (
    LocalConsolePrintCallBackHandler,
)
from knowledge_storm.lm import OpenAIModel, AzureOpenAIModel, LitellmModel
from knowledge_storm.model_config import llm_provider, resolve_deployment_name, resolve_model
from knowledge_storm.model_config import genai_headers

## retriever modules
from knowledge_storm.rm import (
    MultiKBRoutingRM,
    GoogleSearch,
    OpenAlexSearchRM,
    WeaviateRM,
)

# default encoder type when not provided in environment/.env


from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=True)
import os as _os
_os.environ.setdefault("ENCODER_API_TYPE", "azure")

# add codes to access GenAI API at P&G
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

GENAI_PROXY = os.getenv('GENAI_PROXY')
CONGNITIVE_SERVICES = os.getenv('CONGNITIVE_SERVICES') or os.getenv('COGNITIVE_SERVICES')
OPEN_API_VERSION = os.getenv('OPEN_API_VERSION')
EMBEDDING_DEPLOYMENT_NAME = os.getenv('EMBEDDING_DEPLOYMENT_NAME')
GOOGLE_API_KEY= os.getenv('GOOGLE_API_KEY') 
GOOGLE_CSE_ID=os.getenv('GOOGLE_CSE_ID')
GOOGLE_PATENT_CSE_ID=os.getenv('GOOGLE_PATENT_CSE_ID')


# Set up headers for the API requests
HEADERS = genai_headers()
AZURE_CUSTOM_HEADERS = os.getenv("AZURE_CUSTOM_HEADERS")
if AZURE_CUSTOM_HEADERS:
    try:
        HEADERS.update(json.loads(AZURE_CUSTOM_HEADERS))
    except Exception:
        pass
else:
    os.environ["AZURE_CUSTOM_HEADERS"] = json.dumps(HEADERS)
token_provider = get_bearer_token_provider(DefaultAzureCredential(), CONGNITIVE_SERVICES)
azure_ad_token_provider = get_bearer_token_provider(DefaultAzureCredential(), CONGNITIVE_SERVICES)
from knowledge_storm.logging_wrapper import LoggingWrapper
from knowledge_storm.rm import GoogleSearch
from knowledge_storm.search_backends import make_search_rm

# configuration is read from environment / .env; do not use secrets.toml

# Explicit UI control sentinels sent by the API for the Continue/Report
# buttons. These are unambiguous protocol tokens (NOT natural-language words),
# so they can never be mistaken for a research question/topic and are fully
# language-agnostic. The API (backend/run_costorm_api.py) writes exactly these
# strings to this process's stdin for control actions.
CONTROL_SENTINEL_CONTINUE = "__COSTORM_CONTROL__:continue"
CONTROL_SENTINEL_REPORT = "__COSTORM_CONTROL__:report"
GENERIC_MODERATOR_OPENING = (
    "Welcome to the roundtable discussion. I will guide the section-by-section improvement process for this topic."
)

# Language-following "continue" directive used when the user simply asks to
# proceed (no explicit guidance). Kept minimal and localized so it never biases
# the conversation language toward English. English is the default for any
# language not listed here.
_CONTINUE_DIRECTIVE_BY_LANGUAGE = {
    "English": "Please continue the discussion with any helpful updates.",
    "Chinese": "请继续讨论，并补充任何有帮助的更新。",
    "Japanese": "議論を続け、役立つ最新情報があれば補足してください。",
    "Korean": "토론을 계속 진행하고 도움이 되는 업데이트가 있으면 추가해 주세요.",
    "Russian": "Пожалуйста, продолжите обсуждение и добавьте любые полезные сведения.",
    "Spanish": "Por favor, continúe la discusión y añada cualquier actualización útil.",
    "French": "Veuillez poursuivre la discussion et ajouter toute mise à jour utile.",
    "German": "Bitte setzen Sie die Diskussion fort und ergänzen Sie hilfreiche Aktualisierungen.",
    "Arabic": "يرجى متابعة النقاش وإضافة أي تحديثات مفيدة.",
    "Thai": "โปรดดำเนินการอภิปรายต่อและเพิ่มข้อมูลอัปเดตที่เป็นประโยชน์",
    "Portuguese": "Por favor, continue a discussão e acrescente quaisquer atualizações úteis.",
    "Italian": "Si prega di continuare la discussione e aggiungere eventuali aggiornamenti utili.",
    "Hindi": "कृपया चर्चा जारी रखें और कोई भी सहायक अद्यतन जोड़ें।",
}

def _continue_directive(topic: str) -> str:
    """Language-following minimal 'continue' directive for bare 'proceed'."""
    language = detect_language(topic)
    return _CONTINUE_DIRECTIVE_BY_LANGUAGE.get(
        language, _CONTINUE_DIRECTIVE_BY_LANGUAGE["English"]
    )


def _configure_console_io():
    """Force UTF-8 stdout/stderr to avoid Windows cp1252 crashes."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

class FallbackSearchRM(dspy.Retrieve):
    def __init__(self, named_retrievers, k=3):
        super().__init__(k=k)
        self.named_retrievers = named_retrievers
        self.usage = 0
        self._provider_stats = {
            name: {"empty": 0, "failed": 0, "disabled": False}
            for name, _ in named_retrievers
        }

    def get_usage_and_reset(self):
        usage = {"FallbackSearchRM": self.usage}
        self.usage = 0
        for _, retriever in self.named_retrievers:
            if hasattr(retriever, "get_usage_and_reset"):
                try:
                    usage.update(retriever.get_usage_and_reset())
                except Exception:
                    pass
        return usage

    def forward(self, query_or_queries, exclude_urls=None):
        exclude_urls = exclude_urls or []
        queries = (
            [query_or_queries]
            if isinstance(query_or_queries, str)
            else query_or_queries
        )
        self.usage += len(queries)
        for index, (name, retriever) in enumerate(self.named_retrievers):
            provider_state = self._provider_stats.get(name)
            if provider_state and provider_state.get("disabled"):
                continue
            try:
                try:
                    results = retriever(query_or_queries, exclude_urls=exclude_urls)
                except TypeError:
                    results = retriever(query_or_queries)
            except Exception as exc:
                print(f"[Retriever] {name} failed: {exc}", flush=True)
                if provider_state is not None:
                    provider_state["failed"] += 1
                    if provider_state["failed"] >= 1:
                        provider_state["disabled"] = True
                        print(
                            f"[Retriever] Disabling {name} for this run after repeated failure.",
                            flush=True,
                        )
                continue
            if results:
                if provider_state is not None:
                    provider_state["empty"] = 0
                if index > 0:
                    print(f"[Retriever] Fallback succeeded with {name}.", flush=True)
                return results
            print(f"[Retriever] {name} returned no results; trying fallback.", flush=True)
            if provider_state is not None:
                provider_state["empty"] += 1
                # If a provider repeatedly returns empty result sets, skip it
                # for the remainder of this run to avoid startup latency buildup.
                if provider_state["empty"] >= 2:
                    provider_state["disabled"] = True
                    print(
                        f"[Retriever] Disabling {name} for this run after repeated empty results.",
                        flush=True,
                    )
        return []


def _print_turn(conv_turn):
    if conv_turn is None:
        return
    print(f"**{conv_turn.role}**: {conv_turn.utterance}\n", flush=True)
    # Emit a machine-readable, single-line turn payload so API log parsers
    # can ingest full multi-paragraph utterances without truncation.
    print(
        "CONV_JSON:"
        + json.dumps(
            {"role": conv_turn.role, "utterance": conv_turn.utterance},
            ensure_ascii=False,
        ),
        flush=True,
    )


def _print_turn_and_refresh(costorm_runner, conv_turn, output_dir):
    if conv_turn is None:
        return
    _print_turn(conv_turn)
    _write_interim_report(costorm_runner, output_dir)


def _emit_user_turn(text):
    """Echo a user feedback message so the API parser records it in the live
    conversation list. This guarantees human turns are persisted to
    conversation.json alongside system turns."""
    if text is None:
        return
    cleaned = str(text).strip()
    if not cleaned:
        return
    # Control sentinels and 'skip' are protocol tokens, not human turns.
    if _is_continue_control(cleaned) or _is_report_control(cleaned):
        return
    if cleaned.lower().startswith("skip"):
        return
    print(
        "CONV_JSON:"
        + json.dumps({"role": "You", "utterance": cleaned}, ensure_ascii=False),
        flush=True,
    )

def _record_user_step(costorm_runner, output_dir, user_text, raw_feedback=None):
    """Forward a human utterance into the runner, echo the raw human feedback
    for the UI/API, and persist instance state so the new turn survives
    session close/reopen.

    When ``raw_feedback`` is ``None`` the supplied ``user_text`` is a synthetic
    prompt generated by the backend on the user's behalf (e.g. the canned
    "Please provide the General Knowledge Provider response for section: ..."
    prompt emitted after the user types ``proceed``). Such synthetic prompts
    must NOT surface as a "You" card in the UI nor be persisted in
    ``conversation.json`` -- otherwise it appears as if the user typed
    something they never typed. We still forward the synthetic prompt to the
    runner so the LLM is properly steered, but we suppress the user-turn echo
    that would otherwise be parsed by the API process and recorded as a
    human turn.
    """
    if user_text is None:
        return
    cleaned = str(user_text).strip()
    if not cleaned:
        return
    if raw_feedback is not None:
        echo_text = str(raw_feedback).strip()
        if echo_text:
            _emit_user_turn(echo_text)
    try:
        costorm_runner.step(user_utterance=cleaned)
    finally:
        try:
            _write_instance_dump(costorm_runner, output_dir)
        except Exception:
            pass

def _prompt_user(prompt):
    if prompt:
        print(prompt, flush=True)
    print("Your utterance:", flush=True)
    return input().strip()


def _is_continue_control(text) -> bool:
    """True when ``text`` is the explicit 'continue' control sentinel."""
    return str(text or "").strip() == CONTROL_SENTINEL_CONTINUE

def _is_report_control(text) -> bool:
    """True when ``text`` is the explicit 'report' control sentinel."""
    return str(text or "").strip() == CONTROL_SENTINEL_REPORT

# Interactive-CLI convenience words. These are matched ONLY as the entire,
# exact (case-insensitive) input a developer types at the terminal prompt.
# They are intentionally NOT used for the API/UI path (which sends explicit
# control sentinels) and are exact-match only, so natural-language feedback
# such as "report the findings on ..." or "继续补充细节" is treated as real
# guidance, never as a control action. This keeps the runner language-agnostic.
_CLI_PROCEED_WORDS = {"proceed", "next", "continue", "ok", "okay", "yes", "y", "done"}
_CLI_REPORT_WORDS = {"report"}

def _interpret_feedback(text):
    if not text:
        return "proceed"
    stripped = str(text).strip()
    # Explicit UI control sentinels are the canonical control path. They are
    # unambiguous protocol tokens (not natural language), so they can never be
    # mistaken for a research question/topic and are fully language-agnostic.
    if stripped == CONTROL_SENTINEL_REPORT:
        return "report"
    if stripped == CONTROL_SENTINEL_CONTINUE:
        return "proceed"
    normalized = stripped.lower()
    # Interactive-CLI convenience: exact-match single words only.
    if normalized in _CLI_REPORT_WORDS:
        return "report"
    if normalized in _CLI_PROCEED_WORDS:
        return "proceed"
    if normalized == "skip":
        return "skip"
    return "revise"


def _review_until_satisfied(costorm_runner, output_dir, label, context_prefix=None):
    while True:
        feedback = _prompt_user(
            f"Provide feedback for {label}, type 'proceed' to continue, or 'report' to generate a report and keep going."
        )
        action = _interpret_feedback(feedback)
        if action == "proceed":
            return "proceed"
        if action == "report":
            return "report"
        if action == "skip":
            return "skip"
        if context_prefix:
            user_text = f"{context_prefix} {feedback}"
        else:
            user_text = feedback
        _record_user_step(costorm_runner, output_dir, user_text, raw_feedback=feedback)
        conv_turn = costorm_runner.step()
        _print_turn_and_refresh(costorm_runner, conv_turn, output_dir)


def _pause_after_report(costorm_runner, output_dir):
    while True:
        followup = _prompt_user(
            "Report generated. Type 'proceed' to continue, or 'report' to refresh the report."
        )
        action = _interpret_feedback(followup)
        if action == "report":
            _write_interim_report(costorm_runner, output_dir)
            continue
        if action == "skip":
            return "skip"
        return "proceed"


def _is_expert_role_name(role_name):
    role_lower = (role_name or "").strip().lower()
    if not role_lower:
        return False
    if "moderator" in role_lower:
        return False
    if "general knowledge" in role_lower:
        return False
    if role_lower == "guest":
        return False
    if "background discussion" in role_lower:
        return False
    return True


def _experts_seen_since_last_gkp(conversation_history):
    if not conversation_history:
        return []
    start_idx = 0
    for idx in range(len(conversation_history) - 1, -1, -1):
        role_lower = (getattr(conversation_history[idx], "role", "") or "").strip().lower()
        if "general knowledge" in role_lower:
            start_idx = idx + 1
            break
    seen = []
    seen_set = set()
    for turn in conversation_history[start_idx:]:
        role_name = (getattr(turn, "role", "") or "").strip()
        if not _is_expert_role_name(role_name):
            continue
        if role_name in seen_set:
            continue
        seen_set.add(role_name)
        seen.append(role_name)
    return seen


def _emit_domain_expert_round(
    costorm_runner,
    output_dir,
    max_turns=None,
    initial_seen_experts=None,
):
    if max_turns is None:
        max_turns = (
            getattr(costorm_runner.runner_argument, "max_num_round_table_experts", 4)
            or 4
        )
    max_turns = max(4, int(max_turns))

    def _unique_expert_names():
        names = []
        seen = set()
        for expert in getattr(costorm_runner.discourse_manager, "experts", []) or []:
            name = (getattr(expert, "role_name", "") or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            names.append(name)
        return names

    def _refresh_experts():
        try:
            history = costorm_runner.conversation_history
            if len(history) >= 2:
                focus = history[-2].raw_utterance or history[-2].utterance
                background = history[-1].raw_utterance or history[-1].utterance
                costorm_runner.discourse_manager._update_expert_list_from_utterance(
                    focus=focus, background_info=background
                )
        except Exception:
            pass
        return len(_unique_expert_names())

    seen_experts = set(initial_seen_experts or [])
    emitted = len(seen_experts)
    attempts = 0
    max_attempts = max_turns * 20
    prev_disable_moderator = getattr(costorm_runner.runner_argument, "disable_moderator", False)
    prev_disable_multi_experts = getattr(costorm_runner.runner_argument, "disable_multi_experts", False)
    prev_max_round_table_experts = getattr(
        costorm_runner.runner_argument, "max_num_round_table_experts", max_turns
    )
    prev_gkp_role_name = getattr(
        costorm_runner.discourse_manager.general_knowledge_provider, "role_name", "General Knowledge Provider"
    )
    try:
        costorm_runner.runner_argument.max_num_round_table_experts = max(
            int(prev_max_round_table_experts or 0), max_turns
        )
        costorm_runner.runner_argument.disable_moderator = True
        costorm_runner.runner_argument.disable_multi_experts = False
        if len(_unique_expert_names()) < max_turns:
            _refresh_experts()
        if len(_unique_expert_names()) < max_turns:
            _refresh_experts()

        while emitted < max_turns and attempts < max_attempts:
            attempts += 1
            # Snapshot the expert ordering so we can roll it back if the turn
            # fails to produce the intended expert (C-fix). Without this, an
            # empty/None turn leaves self.experts permanently rotated, which
            # corrupts the round and can lead to a premature section advance.
            try:
                experts_snapshot = list(costorm_runner.discourse_manager.experts)
            except Exception:
                experts_snapshot = None

            next_expert = None
            try:
                for idx, expert in enumerate(costorm_runner.discourse_manager.experts):
                    if expert.role_name not in seen_experts:
                        if idx > 0:
                            costorm_runner.discourse_manager.experts = (
                                costorm_runner.discourse_manager.experts[idx:]
                                + costorm_runner.discourse_manager.experts[:idx]
                            )
                        next_expert = expert.role_name
                        break
            except Exception:
                next_expert = None

            if not next_expert:
                _refresh_experts()
                continue

            try:
                costorm_runner.discourse_manager.general_knowledge_provider.role_name = next_expert
            except Exception:
                pass

            try:
                turn_policy = costorm_runner.discourse_manager.get_next_turn_policy(
                    costorm_runner.conversation_history, dry_run=True
                )
                agent = turn_policy.agent
                agent_name = getattr(agent, "role_name", None) or getattr(agent, "name", None)
            except Exception:
                agent_name = None

            # Emit the intended expert before generation so the UI can render the
            # correct pending expert state immediately on continue.
            print(f"PENDING_ROLE: {next_expert}", flush=True)
            conv_turn = costorm_runner.step()
            if conv_turn is None:
                break
            role_name = (conv_turn.role or "").strip()
            role_lower = role_name.lower()
            if (
                role_lower == "moderator"
                or role_lower == "guest"
                or "general knowledge" in role_lower
                or "purerag" in role_lower
            ):
                # C-fix: this turn did not produce the intended expert, so roll
                # back the rotation we applied above to avoid permanently
                # corrupting the expert ordering for the rest of the round.
                if experts_snapshot is not None:
                    costorm_runner.discourse_manager.experts = list(experts_snapshot)
                if attempts % max(1, len(costorm_runner.discourse_manager.experts) or 1) == 0:
                    _refresh_experts()
                continue
            if role_name != next_expert:
                # C-fix: wrong expert produced; restore ordering and retry.
                if experts_snapshot is not None:
                    costorm_runner.discourse_manager.experts = list(experts_snapshot)
                continue
            if role_name in seen_experts:
                _refresh_experts()
                continue
            seen_experts.add(role_name)
            emitted += 1
            _print_turn_and_refresh(costorm_runner, conv_turn, output_dir)

            feedback = _prompt_user(
                f"Share guidance for expert '{conv_turn.role}', type 'proceed' to keep the expert on track, or 'report' to generate a report and keep going."
            )
            feedback_action = _interpret_feedback(feedback)
            if feedback_action == "report":
                _write_interim_report(costorm_runner, output_dir)
                feedback_action = _pause_after_report(costorm_runner, output_dir)
            if feedback_action == "skip":
                continue
            if feedback_action != "proceed":
                user_text = (
                    f"For expert '{conv_turn.role}', please adjust based on this feedback: {feedback}"
                )
                _record_user_step(costorm_runner, output_dir, user_text, raw_feedback=feedback)

        if emitted < max_turns:
            print(
                f"[ExpertRound] Warning: emitted {emitted}/{max_turns} domain experts this cycle.",
                flush=True,
            )
    finally:
        costorm_runner.runner_argument.disable_moderator = prev_disable_moderator
        costorm_runner.runner_argument.disable_multi_experts = prev_disable_multi_experts
        costorm_runner.runner_argument.max_num_round_table_experts = prev_max_round_table_experts
        try:
            costorm_runner.discourse_manager.general_knowledge_provider.role_name = prev_gkp_role_name
        except Exception:
            pass

    completed = emitted >= max_turns
    # A-fix: Only force the Moderator to open the next cycle when the expert
    # round actually completed. Previously this override was set
    # unconditionally, so a failed/short round (e.g. an expired-token 401 that
    # produced 0 experts) would immediately force a fresh Moderator + General
    # Knowledge Provider for the *next* section before the current section's
    # discussion finished -- the duplicate Moderator/GKP symptom. When the round
    # is incomplete we leave the override untouched so the caller can retry the
    # same section instead of advancing.
    if completed:
        try:
            costorm_runner.discourse_manager.next_turn_moderator_override = True
        except Exception:
            pass

    return {"emitted": emitted, "max_turns": max_turns, "completed": completed}

def _collect_section_names(knowledge_base):
    if knowledge_base is None:
        return []
    nodes = knowledge_base.traverse_down(knowledge_base.root)
    sections = []
    seen = set()
    for node in nodes:
        name = node.name
        if not name or name.lower() == "root":
            continue
        if name in seen:
            continue
        seen.add(name)
        sections.append(name)
    return sections


def _generate_report(costorm_runner):
    costorm_runner.knowledge_base.reorganize()
    return costorm_runner.generate_report()


def _write_report_text(report_text, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(report_text)


def _write_instance_dump(costorm_runner, output_dir):
    try:
        instance_copy = costorm_runner.to_dict()
        with open(os.path.join(output_dir, "instance_dump.json"), "w", encoding="utf-8") as f:
            json.dump(instance_copy, f, indent=2)
    except Exception as exc:
        print(f"Instance dump write failed: {exc}", flush=True)


def _report_looks_like_outline_only(report_text: str) -> bool:
    text = str(report_text or "").strip()
    if not text:
        return True

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return True

    heading_or_list_count = 0
    narrative_count = 0
    for line in lines:
        is_heading = line.startswith("#")
        is_list = line.startswith("-") or line.startswith("*") or bool(re.match(r"^\d+[\.)]\s+", line))
        if is_heading or is_list:
            heading_or_list_count += 1
            continue

        token_count = len(re.findall(r"[A-Za-z0-9]+", line))
        has_sentence_punct = any(ch in line for ch in (".", "?", "!", ":"))
        if token_count <= 12 and not has_sentence_punct:
            heading_or_list_count += 1
        else:
            narrative_count += 1

    return narrative_count < 2 and heading_or_list_count >= 6


def _write_interim_report(costorm_runner, output_dir):
    try:
        report_text = _generate_report(costorm_runner)
        # Never overwrite an existing report with an empty string; keep the last
        # valid report and only refresh the instance dump.
        if report_text and str(report_text).strip():
            _write_report_text(report_text, output_dir)
            _write_instance_dump(costorm_runner, output_dir)
            return report_text
        _write_instance_dump(costorm_runner, output_dir)
        return None
    except Exception as exc:
        print(f"Interim report generation failed: {exc}", flush=True)
        return None


# Localized "report is being generated" notices, keyed by the language name
# returned by ``knowledge_storm.utils.detect_language``. Defaults to English.
_BOOTSTRAP_NOTICE_BY_LANGUAGE = {
    "English": "The report is being generated. This page will update automatically as the roundtable discussion progresses.",
    "Chinese": "报告正在生成中。随着圆桌讨论的进行，本页将自动更新。",
    "Japanese": "レポートを生成しています。ラウンドテーブルの議論が進むにつれて、このページは自動的に更新されます。",
    "Korean": "보고서를 생성하고 있습니다. 원탁 토론이 진행됨에 따라 이 페이지가 자동으로 업데이트됩니다.",
    "Russian": "Отчёт генерируется. Эта страница будет обновляться автоматически по мере хода обсуждения.",
    "Arabic": "يتم إنشاء التقرير. سيتم تحديث هذه الصفحة تلقائيًا مع تقدم المناقشة.",
    "Thai": "กำลังสร้างรายงาน หน้านี้จะอัปเดตโดยอัตโนมัติเมื่อการสนทนาดำเนินไป",
}


def _build_bootstrap_report(costorm_runner, conv_turn):
    """Return a tiny, neutral, language-following placeholder report.

    This is only an interim placeholder shown before the real article generator
    (``_generate_report``) produces content. It is intentionally minimal and
    contains NO hardcoded scaffolding (equations, English-only headings, or the
    writing purpose) so it can never be mistaken for, or regress, a finished
    report. The notice language follows the topic so a Chinese topic yields a
    Chinese placeholder.
    """
    topic = str(getattr(costorm_runner.runner_argument, "topic", "") or "").strip()
    writing_purpose = str(
        getattr(costorm_runner.runner_argument, "writing_purpose", "") or ""
    ).strip()
    title = topic or "Co-STORM report"

    # Detect language from the topic (preferred) or the first utterance so the
    # placeholder notice matches what the user wrote, even before any English
    # system content exists.
    utterance = str(getattr(conv_turn, "utterance", "") or "").strip()
    language = detect_language(topic or writing_purpose or utterance)
    notice = _BOOTSTRAP_NOTICE_BY_LANGUAGE.get(
        language, _BOOTSTRAP_NOTICE_BY_LANGUAGE["English"]
    )

    return f"# {title}\n\n{notice}\n"


def _build_fallback_moderator_turn(costorm_runner):
    topic = str(getattr(costorm_runner.runner_argument, "topic", "") or "").strip()
    sections = _collect_section_names(costorm_runner.knowledge_base)
    if sections:
        focus = sections[0]
        utterance = (
            f"Next, let's focus on section: {focus}\n\n"
            f"To ground this section for the topic '{topic or 'current discussion'}', what are the key "
            f"mathematical ideas, implementation details, and practical trade-offs we should capture first?"
        )
    else:
        utterance = (
            f"To begin the roundtable on '{topic or 'this topic'}', what are the most important "
            f"mathematical foundations, implementation steps, and practical trade-offs we should establish first?"
        )
    return ConversationTurn(
        role="Moderator",
        raw_utterance=utterance,
        utterance=utterance,
        utterance_type="Questioning",
    )


def _warm_start_has_context(costorm_runner) -> bool:
    """A warm start is only considered successful when both:
      (1) the knowledge base has at least some retrieved info or sections, AND
      (2) at least one conversation turn has a "Background discussion ..." role
          (so the frontend "See Topic Background Discussion" card has content).

    Previously this check returned True as soon as info_dict was populated,
    which masked partial warm-start failures that left
    `warmstart_conv_archive`/`conversation_history` empty (no background turn)
    and prevented the minimal-bootstrap fallback from running.
    """
    sections = _collect_section_names(costorm_runner.knowledge_base)
    info_dict = getattr(costorm_runner.knowledge_base, "info_uuid_to_info_dict", {}) or {}
    warmstart_archive = getattr(costorm_runner, "warmstart_conv_archive", []) or []
    history = getattr(costorm_runner, "conversation_history", []) or []
    has_bg_turn = any(
        "background discussion" in (getattr(t, "role", "") or "").lower()
        for t in list(history) + list(warmstart_archive)
    )
    has_kb_content = bool(sections) or bool(info_dict)
    return has_kb_content and has_bg_turn


def _reset_after_failed_warm_start(costorm_runner) -> None:
    # Reset only warm-start artifacts so retries do not compound partial failures.
    costorm_runner.conversation_history = []
    costorm_runner.warmstart_conv_archive = []
    costorm_runner.discourse_manager.next_turn_moderator_override = False
    costorm_runner.knowledge_base = KnowledgeBase(
        topic=costorm_runner.runner_argument.topic,
        knowledge_base_lm=costorm_runner.lm_config.knowledge_base_lm,
        node_expansion_trigger_count=costorm_runner.runner_argument.node_expansion_trigger_count,
        encoder=costorm_runner.encoder,
    )


def _warm_start_with_retries(costorm_runner, max_attempts: int = 3) -> bool:
    max_attempts = max(1, int(max_attempts or 1))
    for attempt in range(1, max_attempts + 1):
        costorm_runner.warm_start()
        if _warm_start_has_context(costorm_runner):
            if attempt > 1:
                print(
                    f"[WarmStart] Recovered on attempt {attempt}/{max_attempts}.",
                    flush=True,
                )
            return True
        if attempt < max_attempts:
            print(
                f"[WarmStart] Attempt {attempt}/{max_attempts} yielded no usable context; retrying.",
                flush=True,
            )
            _reset_after_failed_warm_start(costorm_runner)
            time.sleep(min(1.5 * attempt, 5.0))
    print(
        f"[WarmStart] Failed to build warm-start context after {max_attempts} attempts.",
        flush=True,
    )
    return False


def _bootstrap_minimal_warmstart_context(costorm_runner) -> bool:
    """Build a minimal warm-start context when full warm start fails repeatedly."""
    logging_wrapper = getattr(costorm_runner, "logging_wrapper", None)
    topic_background_turn = None
    try:
        if logging_wrapper is not None:
            with logging_wrapper.log_pipeline_stage("warm start stage"):
                topic_background_turn = (
                    costorm_runner.discourse_manager.pure_rag_agent.generate_topic_background()
                )
        else:
            topic_background_turn = (
                costorm_runner.discourse_manager.pure_rag_agent.generate_topic_background()
            )
    except Exception as exc:
        print(f"[WarmStart] Fallback topic background generation failed: {exc}", flush=True)
        return False

    if topic_background_turn is None:
        return False

    # Override role so the frontend detects this as a background discussion turn,
    # consistent with the full warm-start path in WarmStartModule.
    topic_background_turn.role = "Background discussion expert"

    try:
        costorm_runner.conversation_history = [topic_background_turn]
        costorm_runner.warmstart_conv_archive = [topic_background_turn]
        costorm_runner.knowledge_base.update_from_conv_turn(
            conv_turn=topic_background_turn,
            allow_create_new_node=True,
            insert_under_root=costorm_runner.runner_argument.rag_only_baseline_mode,
        )
        costorm_runner.knowledge_base.reorganize()
        return True
    except Exception as exc:
        print(f"[WarmStart] Fallback context insertion failed: {exc}", flush=True)
        return False


def _step_with_retries(costorm_runner, max_attempts: int = 3, wait_seconds: float = 1.0):
    max_attempts = max(1, int(max_attempts or 1))
    for attempt in range(1, max_attempts + 1):
        conv_turn = costorm_runner.step()
        if conv_turn is not None:
            return conv_turn
        if attempt < max_attempts:
            print(
                f"[TurnRetry] Empty system turn on attempt {attempt}/{max_attempts}; retrying.",
                flush=True,
            )
            time.sleep(max(0.0, wait_seconds) * attempt)
    return None


def _rewrite_generic_moderator_opening(costorm_runner, conv_turn):
    if conv_turn is None:
        return None
    role = str(getattr(conv_turn, "role", "") or "").strip().lower()
    utterance = str(getattr(conv_turn, "utterance", "") or "").strip()
    lowered = utterance.lower()
    if (
        role != "moderator"
        or "welcome to the roundtable discussion" not in lowered
        or "section-by-section improvement process" not in lowered
    ):
        return conv_turn

    replacement = _build_fallback_moderator_turn(costorm_runner)
    print(
        "[Moderator] Replacing generic opening with topic-aware prompt.",
        flush=True,
    )
    conv_turn.raw_utterance = replacement.raw_utterance
    conv_turn.utterance = replacement.utterance
    conv_turn.utterance_type = replacement.utterance_type
    if costorm_runner.conversation_history:
        last_turn = costorm_runner.conversation_history[-1]
        if str(getattr(last_turn, "role", "") or "").strip().lower() == "moderator":
            last_turn.raw_utterance = replacement.raw_utterance
            last_turn.utterance = replacement.utterance
            last_turn.utterance_type = replacement.utterance_type
    return conv_turn


def _ensure_interim_artifacts(costorm_runner, output_dir, conv_turn=None):
    report_text = _write_interim_report(costorm_runner, output_dir)
    if report_text and str(report_text).strip():
        return report_text

    # Keep sidebar state available even when interim report generation fails.
    _write_instance_dump(costorm_runner, output_dir)
    # Always overwrite with a session-local bootstrap report to avoid stale report reuse.
    fallback_report = _build_bootstrap_report(costorm_runner, conv_turn)
    _write_report_text(fallback_report, output_dir)
    return fallback_report


def _resume_from_last_stage(costorm_runner, output_dir):
    if not costorm_runner.conversation_history:
        return
    last_role = (costorm_runner.conversation_history[-1].role or "").strip()
    last_role_lower = last_role.lower()
    max_experts = (
        getattr(costorm_runner.runner_argument, "max_num_round_table_experts", 4)
        or 4
    )
    max_experts = max(4, int(max_experts))

    if "moderator" in last_role_lower:
        initial_reply = _prompt_user("Respond to the Moderator to join the conversation.")
        # A bare 'continue' (control sentinel / empty / proceed keyword) must NOT
        # be forwarded as a research utterance -- doing so makes the next expert
        # treat the control word as the question and forces English. Instead,
        # advance with a language-following continuation directive (synthetic,
        # so it is not echoed as a user card).
        if (
            not initial_reply
            or _is_continue_control(initial_reply)
            or _interpret_feedback(initial_reply) == "proceed"
        ):
            directive = _continue_directive(costorm_runner.runner_argument.topic)
            _record_user_step(costorm_runner, output_dir, directive, raw_feedback=None)
        elif _is_report_control(initial_reply) or _interpret_feedback(initial_reply) == "report":
            _write_interim_report(costorm_runner, output_dir)
            directive = _continue_directive(costorm_runner.runner_argument.topic)
            _record_user_step(costorm_runner, output_dir, directive, raw_feedback=None)
        else:
            _record_user_step(costorm_runner, output_dir, initial_reply, raw_feedback=initial_reply)
        conv_turn = costorm_runner.step()
        _print_turn_and_refresh(costorm_runner, conv_turn, output_dir)
        action = _review_until_satisfied(
            costorm_runner, output_dir, "the General Knowledge Provider response"
        )
        _emit_domain_expert_round(costorm_runner, output_dir)
        if action == "report":
            _write_interim_report(costorm_runner, output_dir)
            _pause_after_report(costorm_runner, output_dir)
        return

    if "general knowledge" in last_role_lower:
        action = _review_until_satisfied(
            costorm_runner, output_dir, "the General Knowledge Provider response"
        )
        _emit_domain_expert_round(costorm_runner, output_dir)
        if action == "report":
            _write_interim_report(costorm_runner, output_dir)
            _pause_after_report(costorm_runner, output_dir)
        return

    if _is_expert_role_name(last_role):
        seen_experts = _experts_seen_since_last_gkp(costorm_runner.conversation_history)
        if len(seen_experts) < max_experts:
            feedback = _prompt_user(
                f"Share guidance for expert '{last_role}', type 'proceed' to keep the expert on track, or 'report' to generate a report and keep going."
            )
            feedback_action = _interpret_feedback(feedback)
            if feedback_action == "report":
                _write_interim_report(costorm_runner, output_dir)
                feedback_action = _pause_after_report(costorm_runner, output_dir)
            if feedback_action not in {"proceed", "skip"}:
                user_text = (
                    f"For expert '{last_role}', please adjust based on this feedback: {feedback}"
                )
                _record_user_step(costorm_runner, output_dir, user_text, raw_feedback=feedback)
            _emit_domain_expert_round(
                costorm_runner,
                output_dir,
                max_turns=max_experts,
                initial_seen_experts=seen_experts,
            )
            return

        guidance = _prompt_user(
            "Share guidance to continue, type 'proceed' to keep going, or 'report' to generate a report and keep going."
        )
        guidance_action = _interpret_feedback(guidance)
        if guidance_action == "report":
            _write_interim_report(costorm_runner, output_dir)
            _pause_after_report(costorm_runner, output_dir)
            return
        if guidance_action not in {"proceed", "skip"}:
            costorm_runner.step(user_utterance=guidance)
        return

    guidance = _prompt_user(
        "Share guidance to continue, type 'proceed' to keep going, or 'report' to generate a report and keep going."
    )
    guidance_action = _interpret_feedback(guidance)
    if guidance_action == "report":
        _write_interim_report(costorm_runner, output_dir)
        _pause_after_report(costorm_runner, output_dir)
        return
    if guidance_action not in {"proceed", "skip"}:
        costorm_runner.step(user_utterance=guidance)


def _load_instance_dump(path):
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Resume instance file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Invalid resume instance format.")
    return data


def _restore_runner_state_from_instance(costorm_runner, instance_data):
    conversation_data = instance_data.get("conversation_history") or []
    warmstart_data = instance_data.get("warmstart_conv_archive") or []
    costorm_runner.conversation_history = [
        ConversationTurn.from_dict(turn)
        for turn in conversation_data
        if isinstance(turn, dict)
    ]
    costorm_runner.warmstart_conv_archive = [
        ConversationTurn.from_dict(turn)
        for turn in warmstart_data
        if isinstance(turn, dict)
    ]
    experts_data = instance_data.get("experts") or []
    if experts_data:
        try:
            costorm_runner.discourse_manager.deserialize_experts(experts_data)
        except Exception as exc:
            print(f"Expert restore failed: {exc}", flush=True)
    knowledge_base_data = instance_data.get("knowledge_base")
    if isinstance(knowledge_base_data, dict):
        costorm_runner.knowledge_base = KnowledgeBase.from_dict(
            data=knowledge_base_data,
            knowledge_base_lm=costorm_runner.lm_config.knowledge_base_lm,
            node_expansion_trigger_count=costorm_runner.runner_argument.node_expansion_trigger_count,
            encoder=costorm_runner.encoder,
        )
    costorm_runner.discourse_manager.next_turn_moderator_override = False


def main(args):
    _configure_console_io()

    # Activate the requested prompt style BEFORE any Co-STORM module is
    # instantiated, so dspy.Signature docstrings reflect the active style.
    try:
        from knowledge_storm import prompt_styles as _prompt_styles
        _style_id = str(getattr(args, "style_id", "") or "wikipedia").strip() or "wikipedia"
        _prompt_styles.activate(_prompt_styles.load(_style_id))
        print(f"[style] active style: {_style_id}", flush=True)
    except Exception as _style_exc:
        print(f"[style] WARNING: could not activate style '{getattr(args, 'style_id', '')}': {_style_exc}", flush=True)

    retriever_mode = (args.retriever or "").strip()

    if os.name == "nt":
        # Safer defaults on Windows to reduce native crashes during heavy web retrieval.
        args.max_search_thread = min(int(args.max_search_thread), 1)
        args.warmstart_max_thread = min(int(args.warmstart_max_thread), 1)
        args.max_thread_num = min(int(args.max_thread_num), 4)

    # configuration comes from environment variables / .env (loaded at module import)
    lm_config: CollaborativeStormLMConfigs = CollaborativeStormLMConfigs()
    openai_kwargs = (
        {
            "api_key": os.getenv("OPENAI_API_KEY"),
            "temperature": 1.0,
        }
        if os.getenv("OPENAI_API_TYPE") == "openai"
        else {
            "api_key": os.getenv("AZURE_API_KEY"),
            "temperature": 1.0,
            "api_base": os.getenv("AZURE_API_BASE"),
            "api_version": os.getenv("AZURE_API_VERSION"),
        }
    )

    # Choose model class. When using Azure with token-provider + corporate proxy,
    # prefer LiteLLM wrapper which accepts additional kwargs (azure_ad_token, extra_headers).
    # Treat the environment as Azure-enabled if either OPENAI_API_TYPE is 'azure'
    # or CONGNITIVE_SERVICES/COGNITIVE_SERVICES (corporate GenAI proxy) is configured.
    # LLM_PROVIDER=gemini: Gemini on Vertex through the GenAI gateway (see
    # knowledge_storm/gemini_gateway.py); takes precedence over the Azure default.
    is_gemini = llm_provider() == "gemini"
    is_azure = not is_gemini and (os.getenv("OPENAI_API_TYPE") == "azure" or bool(CONGNITIVE_SERVICES))
    if is_azure:
        if not CONGNITIVE_SERVICES:
            raise RuntimeError(
                "CONGNITIVE_SERVICES or COGNITIVE_SERVICES is required for Azure AAD auth. "
                "Set CONGNITIVE_SERVICES (legacy) or COGNITIVE_SERVICES in your environment or .env."
            )
        if token_provider is None:
            raise RuntimeError(
                "AAD token provider is not initialized. "
                "Check your Azure credential setup (DefaultAzureCredential)."
            )
    ModelClass = OpenAIModel
    llm = os.getenv("DEPLOYMENT_NAME")
    # Per-role deployment names: COSTORM_<ROLE>_DEPLOYMENT_NAME, then the global
    # LLM_DEPLOYMENT_OVERRIDE, then DEPLOYMENT_NAME (the historical default).
    # See knowledge_storm/model_config.py.
    if os.getenv("OPENAI_API_TYPE") == "openai":
        # Public OpenAI API: LitellmModel handles reasoning-model parameters.
        ModelClass = LitellmModel
    role_models = {
        role: resolve_model(f"costorm_{role}", default=llm)
        for role in (
            "question_answering",
            "discourse_manage",
            "utterance_polishing",
            "warmstart_outline_gen",
            "question_asking",
            "knowledge_base",
        )
    }
    if is_azure:
        llm = f"azure/{llm}"
        role_models = {role: f"azure/{name}" for role, name in role_models.items()}
        ModelClass = LitellmModel
        # use GENAI_PROXY if provided else fallback to AZURE_API_BASE
        if GENAI_PROXY:
            openai_kwargs["api_base"] = GENAI_PROXY
        else:
            openai_kwargs["api_base"] = os.getenv("AZURE_API_BASE")
        # Normalize Azure API version to a supported value to avoid 422 from Litellm/Azure.
        openai_kwargs["api_version"] = os.getenv("OPEN_API_VERSION")

    # STORM is a LM system so different components can be powered by different models.
    # For a good balance between cost and quality, you can choose a cheaper/faster model for conv_simulator_lm
    # which is used to split queries, synthesize answers in the conversation. We recommend using stronger models
    # for outline_gen_lm which is responsible for organizing the collected information, and article_gen_lm
    # which is responsible for generating sections with citations.
    # Enforce AAD token auth for Azure runs to ensure required headers are sent.
    if is_gemini:
        from knowledge_storm.gemini_gateway import litellm_kwargs, litellm_model_name

        role_models = {role: litellm_model_name(name) for role, name in role_models.items()}
    use_aad = is_azure
    azure_token = None
    if use_aad:
        try:
            azure_token = token_provider()
        except Exception as exc:
            raise RuntimeError(
                "Failed to acquire Azure AD token. "
                "Check your Azure login/context and CONGNITIVE_SERVICES/COGNITIVE_SERVICES."
            ) from exc

    if is_gemini:
        gemini_kwargs = litellm_kwargs()
        question_answering_lm = LitellmModel(model=role_models["question_answering"], max_tokens=3800, **gemini_kwargs)
        discourse_manage_lm = LitellmModel(model=role_models["discourse_manage"], max_tokens=1800, **gemini_kwargs)
        utterance_polishing_lm = LitellmModel(model=role_models["utterance_polishing"], max_tokens=4000, **gemini_kwargs)
        warmstart_outline_gen_lm = LitellmModel(model=role_models["warmstart_outline_gen"], max_tokens=1400, **gemini_kwargs)
        question_asking_lm = LitellmModel(model=role_models["question_asking"], max_tokens=1600, **gemini_kwargs)
        knowledge_base_lm = LitellmModel(model=role_models["knowledge_base"], max_tokens=2200, **gemini_kwargs)
    elif use_aad:
        if not azure_token:
            raise RuntimeError(
                "Azure AD token is empty. "
                "Ensure DefaultAzureCredential can acquire a token for CONGNITIVE_SERVICES/COGNITIVE_SERVICES."
            )
        # Pass the token *provider* (not a frozen token string) so every LM call
        # acquires a fresh Azure AD bearer token. This prevents long-running
        # co_storm/storm sessions from hanging with a 401 "Signature has expired"
        # once the initial ~60-minute JWT lifetime elapses.
        aad_kwargs = {
            "api_base": openai_kwargs.get("api_base"),
            "api_version": openai_kwargs.get("api_version"),
            "azure_ad_token_provider": token_provider,
            "extra_headers": HEADERS,
            "temperature": 1.0,
        }
        AADModel = LitellmModel
        question_answering_lm = AADModel(model=role_models["question_answering"], max_tokens=3800, **aad_kwargs)
        discourse_manage_lm = AADModel(model=role_models["discourse_manage"], max_tokens=1800, **aad_kwargs)
        utterance_polishing_lm = AADModel(model=role_models["utterance_polishing"], max_tokens=4000, **aad_kwargs)
        warmstart_outline_gen_lm = AADModel(model=role_models["warmstart_outline_gen"], max_tokens=1400, **aad_kwargs)
        question_asking_lm = AADModel(model=role_models["question_asking"], max_tokens=1600, **aad_kwargs)
        knowledge_base_lm = AADModel(model=role_models["knowledge_base"], max_tokens=2200, **aad_kwargs)
    else:
        # Fallback to the configured ModelClass with openai/azure api_key-based kwargs
        question_answering_lm = ModelClass(
            model=role_models["question_answering"], max_tokens=3800, **openai_kwargs
        )
        discourse_manage_lm = ModelClass(
            model=role_models["discourse_manage"], max_tokens=1800, **openai_kwargs
        )
        utterance_polishing_lm = ModelClass(
            model=role_models["utterance_polishing"], max_tokens=4000, **openai_kwargs
        )
        warmstart_outline_gen_lm = ModelClass(
            model=role_models["warmstart_outline_gen"], max_tokens=1400, **openai_kwargs
        )
        question_asking_lm = ModelClass(
            model=role_models["question_asking"], max_tokens=1600, **openai_kwargs
        )
        knowledge_base_lm = ModelClass(
            model=role_models["knowledge_base"], max_tokens=2200, **openai_kwargs
        )

    lm_config.set_question_answering_lm(question_answering_lm)
    lm_config.set_discourse_manage_lm(discourse_manage_lm)
    lm_config.set_utterance_polishing_lm(utterance_polishing_lm)
    lm_config.set_warmstart_outline_gen_lm(warmstart_outline_gen_lm)
    lm_config.set_question_asking_lm(question_asking_lm)
    lm_config.set_knowledge_base_lm(knowledge_base_lm)

    resume_instance_data = None
    if args.resume_instance:
        resume_instance_data = _load_instance_dump(args.resume_instance)
        topic = str(
            (resume_instance_data.get("runner_argument") or {}).get("topic") or ""
        ).strip()
        if not topic:
            raise RuntimeError(
                "Resume instance is missing runner_argument.topic; cannot resume."
            )
    else:
        print("Topic:", flush=True)
        topic = input().strip()

    runner_argument = RunnerArgument(
        topic=topic,
        writing_purpose=str(args.writing_purpose or "").strip(),
        retrieve_top_k=args.retrieve_top_k,
        max_search_queries=args.max_search_queries,
        total_conv_turn=args.total_conv_turn,
        max_search_thread=args.max_search_thread,
        max_search_queries_per_turn=args.max_search_queries_per_turn,
        warmstart_max_num_experts=args.warmstart_max_num_experts,
        warmstart_max_turn_per_experts=args.warmstart_max_turn_per_experts,
        warmstart_max_thread=args.warmstart_max_thread,
        max_thread_num=args.max_thread_num,
        max_num_round_table_experts=args.max_num_round_table_experts,
        moderator_override_N_consecutive_answering_turn=args.moderator_override_N_consecutive_answering_turn,
        node_expansion_trigger_count=args.node_expansion_trigger_count,
    )
    if resume_instance_data and isinstance(resume_instance_data.get("runner_argument"), dict):
        restored_runner_argument = RunnerArgument.from_dict(
            resume_instance_data["runner_argument"]
        )
        # Keep the currently selected topic/retriever profile and preserve
        # the previous session policy knobs for a seamless continuation.
        restored_runner_argument.topic = topic
        restored_runner_argument.retrieve_top_k = args.retrieve_top_k
        restored_runner_argument.max_search_queries = args.max_search_queries
        restored_runner_argument.max_search_thread = args.max_search_thread
        restored_runner_argument.max_search_queries_per_turn = args.max_search_queries_per_turn
        restored_runner_argument.warmstart_max_num_experts = args.warmstart_max_num_experts
        restored_runner_argument.warmstart_max_turn_per_experts = args.warmstart_max_turn_per_experts
        restored_runner_argument.warmstart_max_thread = args.warmstart_max_thread
        restored_runner_argument.max_thread_num = args.max_thread_num
        restored_runner_argument.max_num_round_table_experts = args.max_num_round_table_experts
        restored_runner_argument.moderator_override_N_consecutive_answering_turn = (
            args.moderator_override_N_consecutive_answering_turn
        )
        restored_runner_argument.node_expansion_trigger_count = args.node_expansion_trigger_count
        if str(args.writing_purpose or "").strip():
            restored_runner_argument.writing_purpose = str(args.writing_purpose).strip()
        runner_argument = restored_runner_argument
    logging_wrapper = LoggingWrapper(lm_config)
    callback_handler = (
        LocalConsolePrintCallBackHandler() if args.enable_log_print else None
    )

    # Co-STORM is a knowledge curation system that consumes information from retrievers.
    # `websearch` uses an ordered fallback chain to maximize reliability.
    match retriever_mode:
        case "Auto":
            rm = MultiKBRoutingRM(k=args.retrieve_top_k)
        case "Web":  # WEB_SEARCH_BACKEND: google_cse | gemini_grounding
            rm = make_search_rm("web", args.retrieve_top_k)
        case "Patent":
            # increase number of searches for patent, 
            # The Google Custom Search JSON API __only supports `num` values from 1 to 10__.
            args.retrieve_top_k = 8
            args.max_search_queries = max(int(args.max_search_queries), 4)
            args.max_search_queries_per_turn = max(int(args.max_search_queries_per_turn), 5)
            rm = make_search_rm("patent", args.retrieve_top_k)  # PATENT_SEARCH_BACKEND
        case "Paper":
            # rm = OpenAlexSearchRM(llm=knowledge_base_lm,
            #                     api_key=os.getenv("OPENALEX_API_KEY"),
            #                     k=args.retrieve_top_k)
            from knowledge_storm.multi_kb_routing_sciencesage import create_retrievers
            rm = create_retrievers(k=args.retrieve_top_k, source="Paper")["openalex"]            
        case "SLR":
            rm = WeaviateRM(
                collection_name="Slr_contextual_sciencesage",
                embed_model="azure/" + (EMBEDDING_DEPLOYMENT_NAME or ""),
                k=args.retrieve_top_k,
            )
        case _:
            raise ValueError(
                f"Unknown retriever mode: '{retriever_mode}'. "
                f"Expected one of: Auto, Web, Patent, Paper, SLR."
            )

    costorm_runner = CoStormRunner(
        lm_config=lm_config,
        runner_argument=runner_argument,
        logging_wrapper=logging_wrapper,
        rm=rm,
        callback_handler=callback_handler,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    if resume_instance_data:
        _restore_runner_state_from_instance(costorm_runner, resume_instance_data)
        # Ensure report + instance artifacts exist in the active session directory
        # immediately after reopening from library.
        _write_interim_report(costorm_runner, args.output_dir)
        print(
            f"[Resume] Continued session from instance: {args.resume_instance}",
            flush=True,
        )
    else:
        # warm start the system
        warm_start_retries_raw = os.getenv("COSTORM_WARMSTART_RETRIES", "3")
        try:
            warm_start_retries = max(1, int(str(warm_start_retries_raw).strip()))
        except Exception:
            warm_start_retries = 3
        warm_start_ok = _warm_start_with_retries(
            costorm_runner,
            max_attempts=warm_start_retries,
        )
        if not warm_start_ok:
            print(
                "[WarmStart] Falling back to minimal context bootstrap.",
                flush=True,
            )
            for stage_msg in [
                "Organizing collected information (Step 2 / 5)",
                "Inserting collected information into knowledge base (Step 3 / 5)",
                "Synthesizing background information discussion utterances (Step 4 / 5)",
                "Compiling the final report (Step 5 / 5)",
            ]:
                print(f"Warm start update: {stage_msg}", flush=True)
            _bootstrap_minimal_warmstart_context(costorm_runner)
        _write_instance_dump(costorm_runner, args.output_dir)

        # Moderator turn
        conv_turn = _step_with_retries(
            costorm_runner,
            max_attempts=max(1, warm_start_retries),
            wait_seconds=1.0,
        )
        conv_turn = _rewrite_generic_moderator_opening(costorm_runner, conv_turn)
        if conv_turn is None:
            # Defensive fallback: guarantee the UI sees a meaningful first Moderator turn
            # before asking for human input.
            print(
                "[Moderator] Primary generation returned empty turn; using topic-aware fallback.",
                flush=True,
            )
            conv_turn = _build_fallback_moderator_turn(costorm_runner)
            try:
                costorm_runner.conversation_history.append(conv_turn)
                costorm_runner.knowledge_base.update_from_conv_turn(
                    conv_turn=conv_turn,
                    allow_create_new_node=True,
                    insert_under_root=costorm_runner.runner_argument.rag_only_baseline_mode,
                )
                costorm_runner.discourse_manager.next_turn_moderator_override = False
            except Exception as exc:
                print(f"[Moderator] Failed to persist fallback turn: {exc}", flush=True)
        # Keep first Moderator turn synchronized with report + sidebar artifacts.
        _ensure_interim_artifacts(costorm_runner, args.output_dir, conv_turn)
        _print_turn(conv_turn)

        initial_reply = _prompt_user(
            "Respond to the Moderator to join the conversation."
        )
        # A bare 'continue' (control sentinel / empty / proceed keyword) must NOT
        # be forwarded as a research utterance -- otherwise the next expert
        # treats the control word as the question and the response is forced to
        # English. Instead, advance with a language-following continuation
        # directive (synthetic, so it is not echoed as a user card).
        if (
            not initial_reply
            or _is_continue_control(initial_reply)
            or _interpret_feedback(initial_reply) == "proceed"
        ):
            directive = _continue_directive(costorm_runner.runner_argument.topic)
            _record_user_step(costorm_runner, args.output_dir, directive, raw_feedback=None)
        elif _is_report_control(initial_reply) or _interpret_feedback(initial_reply) == "report":
            _write_interim_report(costorm_runner, args.output_dir)
            directive = _continue_directive(costorm_runner.runner_argument.topic)
            _record_user_step(costorm_runner, args.output_dir, directive, raw_feedback=None)
        else:
            _record_user_step(costorm_runner, args.output_dir, initial_reply, raw_feedback=initial_reply)

        # General Knowledge Provider turn
        conv_turn = _step_with_retries(
            costorm_runner,
            max_attempts=max(2, warm_start_retries),
            wait_seconds=1.0,
        )
        _print_turn_and_refresh(costorm_runner, conv_turn, args.output_dir)
        action = _review_until_satisfied(costorm_runner, args.output_dir, "the General Knowledge Provider response")
        _emit_domain_expert_round(costorm_runner, args.output_dir)
        if action == "report":
            _write_interim_report(costorm_runner, args.output_dir)
            action = _pause_after_report(costorm_runner, args.output_dir)

    if resume_instance_data:
        _resume_from_last_stage(costorm_runner, args.output_dir)

    # Use the current mind map to guide section-by-section feedback loops.
    while True:
        try:
            costorm_runner.knowledge_base.reorganize()
        except Exception as exc:
            # Keep the roundtable alive when the upstream model is temporarily unavailable.
            print(
                f"Knowledge base reorganization skipped due to transient error: {exc}",
                flush=True,
            )
        sections = _collect_section_names(costorm_runner.knowledge_base)
        if not sections:
            print("**Moderator**: I couldn't find sections to refine yet.\n", flush=True)
            guidance = _prompt_user(
                "Share guidance to continue, type 'proceed' to keep going, or 'report' to generate a report and keep going."
            )
            guidance_action = _interpret_feedback(guidance)
            if guidance_action == "report":
                _write_interim_report(costorm_runner, args.output_dir)
                guidance_action = _pause_after_report(costorm_runner, args.output_dir)
            if guidance_action == "skip":
                continue
            if guidance_action == "proceed":
                # Language-following continuation so the conversation language is
                # never forced to English. Synthetic (no raw_feedback) so it is
                # not echoed as a user card.
                guidance = _continue_directive(costorm_runner.runner_argument.topic)
                _record_user_step(costorm_runner, args.output_dir, guidance, raw_feedback=None)
            else:
                _record_user_step(costorm_runner, args.output_dir, guidance, raw_feedback=guidance)
            conv_turn = costorm_runner.step()
            _print_turn_and_refresh(costorm_runner, conv_turn, args.output_dir)
            action = _review_until_satisfied(costorm_runner, args.output_dir, "the General Knowledge Provider response")
            _emit_domain_expert_round(costorm_runner, args.output_dir)
            if action == "report":
                _write_interim_report(costorm_runner, args.output_dir)
                action = _pause_after_report(costorm_runner, args.output_dir)
            continue

        random.shuffle(sections)
        for section in sections:
            print(f"**Moderator**: Next, let's focus on section: {section}\n", flush=True)
            guidance = _prompt_user(
                f"Share guidance for section '{section}', type 'proceed' for the default response, or 'report' to generate a report and keep going."
            )
            guidance_action = _interpret_feedback(guidance)
            if guidance_action == "report":
                _write_interim_report(costorm_runner, args.output_dir)
                guidance_action = _pause_after_report(costorm_runner, args.output_dir)
            if guidance_action == "skip":
                continue
            if guidance_action == "proceed":
                # Language-following continuation. We name the active section so
                # the expert stays on-topic, but phrase it in the conversation's
                # own language so the response is never forced to English.
                guidance_text = (
                    f"{_continue_directive(costorm_runner.runner_argument.topic)} "
                    f"[section: {section}]"
                )
                _raw_for_echo = None
            else:
                guidance_text = (
                    f"For section '{section}', use this guidance: {guidance}"
                )
                _raw_for_echo = guidance
            _record_user_step(costorm_runner, args.output_dir, guidance_text, raw_feedback=_raw_for_echo)
            conv_turn = costorm_runner.step()
            _print_turn_and_refresh(costorm_runner, conv_turn, args.output_dir)
            action = _review_until_satisfied(
                costorm_runner,
                args.output_dir,
                f"section '{section}'",
                context_prefix=f"For section '{section}', please revise based on this feedback:",
            )
            _emit_domain_expert_round(costorm_runner, args.output_dir)
            if action == "report":
                _write_interim_report(costorm_runner, args.output_dir)
                action = _pause_after_report(costorm_runner, args.output_dir)
            if action == "skip":
                continue

        # Loop continues to keep refining sections indefinitely.

    # Note: this loop is designed to keep running; reports can be generated anytime via 'report'.

    # Save logging (unreachable in normal flow).
    log_dump = costorm_runner.dump_logging_and_reset()
    with open(os.path.join(args.output_dir, "log.json"), "w") as f:
        json.dump(log_dump, f, indent=2)


if __name__ == "__main__":
    parser = ArgumentParser()
    # global arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../Data",
        help="Directory to store the outputs.",
    )
    parser.add_argument(
        "--retriever",
        type=str,
        choices=[
            "Auto",
            "Web",
            "Patent",
            "Paper",
            "SLR",
        ],
        default="Web",
        help="The search engine API to use for retrieving information.",
    )
    parser.add_argument(
        "--resume-instance",
        type=str,
        default="",
        help="Path to a saved instance_dump.json to resume a prior roundtable session.",
    )
    # hyperparameters for co-storm
    parser.add_argument(
        "--retrieve_top_k",
        type=int,
        default=10,
        help="Retrieve top k results for each query in retriever.",
    )
    parser.add_argument(
        "--max_search_queries",
        type=int,
        default=2,
        help="Maximum number of search queries to consider for each question.",
    )
    parser.add_argument(
        "--total_conv_turn",
        type=int,
        default=25,
        help="Maximum number of turns in conversation.",
    )
    parser.add_argument(
        "--max_search_thread",
        type=int,
        default=5,
        help="Maximum number of parallel threads for retriever.",
    )
    parser.add_argument(
        "--max_search_queries_per_turn",
        type=int,
        default=2,
        help="Maximum number of search queries to consider in each turn.",
    )
    parser.add_argument(
        "--warmstart_max_num_experts",
        type=int,
        default=3,
        help="Max number of experts in perspective-guided QA during warm start.",
    )
    parser.add_argument(
        "--warmstart_max_turn_per_experts",
        type=int,
        default=1,
        help="Max number of turns per perspective during warm start.",
    )
    parser.add_argument(
        "--warmstart_max_thread",
        type=int,
        default=3,
        help="Max number of threads for parallel perspective-guided QA during warm start.",
    )
    parser.add_argument(
        "--max_thread_num",
        type=int,
        default=10,
        help=(
            "Maximum number of threads to use. "
            "Consider reducing it if you keep getting 'Exceed rate limit' errors when calling the LM API."
        ),
    )
    parser.add_argument(
        "--max_num_round_table_experts",
        type=int,
        default=5,
        help="Max number of active experts in round table discussion.",
    )
    parser.add_argument(
        "--moderator_override_N_consecutive_answering_turn",
        type=int,
        default=5,
        help=(
            "Number of consecutive expert answering turns before the moderator overrides the conversation."
        ),
    )
    parser.add_argument(
        "--node_expansion_trigger_count",
        type=int,
        default=10,
        help="Trigger node expansion for nodes that contain more than N snippets.",
    )

    # Boolean flags
    parser.add_argument(
        "--enable_log_print",
        action="store_true",
        help="If set, enable console log print.",
    )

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
        help="User-provided writing purpose to guide expert generation and report synthesis.",
    )

    main(parser.parse_args())
