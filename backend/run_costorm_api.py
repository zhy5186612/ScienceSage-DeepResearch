import asyncio
import json
import os
import re
import stat
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

app = FastAPI()

# Allow CORS from local frontend (Parcel default port 3000) and common dev hosts.
# Additional origins can be supplied via the EXTRA_CORS_ORIGINS env var
# (comma-separated), e.g. "https://your-server.example.com:8530,https://localhost:8530".
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_extra = os.getenv("EXTRA_CORS_ORIGINS", "")
if _extra:
    origins.extend(o.strip() for o in _extra.split(",") if o.strip())
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

RUNS: Dict[str, Dict] = {}
RUNS_LOCK = threading.Lock()
CONV_RE = re.compile(r"^\*\*(.+?)\*\*:\s*(.+)$")

# Simple TTL cache for /library listing to absorb rapid polling.
_LIBRARY_CACHE: Dict[str, Dict] = {}
_LIBRARY_CACHE_LOCK = threading.Lock()
_LIBRARY_CACHE_TTL_SEC = float(os.getenv("LIBRARY_CACHE_TTL_SEC", "3"))

# Cap server-side wait when polling logs (currently endpoint returns immediately,
# but kept here for future long-poll behavior).
_LOGS_MAX_WAIT_SEC = float(os.getenv("LOGS_MAX_WAIT_SEC", "5"))

# Stale-run reaper config: drop terminated runs from RUNS dict after this idle window.
_STALE_RUN_TTL_SEC = float(os.getenv("STALE_RUN_TTL_SEC", "1800"))  # 30 minutes
_REAPER_INTERVAL_SEC = float(os.getenv("REAPER_INTERVAL_SEC", "60"))
_GENERIC_MODERATOR_FALLBACK = (
    "Welcome to the roundtable discussion. I will guide the section-by-section improvement process for this topic."
)


class RunRequest(BaseModel):
    topic: str
    retriever: str = "Web"
    output_dir: str = "../Data"
    mode: str = "Co-Storm"
    style_id: str = "wikipedia"
    writing_purpose: str = ""


class InputRequest(BaseModel):
    text: str = ""
    # Explicit UI control action. When provided, the human turn is interpreted
    # as a control command (advance the round table / generate the report)
    # instead of free-text feedback. This keeps control out of the conversation
    # content channel so a control word can never be mistaken for a research
    # question (and is fully language-agnostic).
    #   "continue" -> advance the conversation by one system turn
    #   "report"   -> generate/refresh the report and keep going
    action: Optional[str] = None


class ArchiveRequest(BaseModel):
    output_dir: str = "../Data"
    run_id: Optional[str] = None


class RenameRequest(BaseModel):
    topic: str


class ReportOverrideRequest(BaseModel):
    report: str


class SwitchRetrieverRequest(BaseModel):
    retriever: str


def _normalize_mode_label(mode: Optional[str]) -> str:
    normalized = str(mode or "").strip().lower()
    if normalized in {"storm"}:
        return "Storm"
    return "Co-Storm"


def _normalize_moderator_utterance(run: Dict, utterance: str) -> str:
    text = str(utterance or "").strip()
    lowered = text.lower()
    if (
        "welcome to the roundtable discussion" not in lowered
        or "section-by-section improvement process" not in lowered
    ):
        return text
    topic = str(run.get("topic") or "").strip()
    section = str(run.get("active_section") or "").strip()
    if section:
        return (
            f"Next, let's focus on section: {section}\n\n"
            f"For the topic '{topic or 'this topic'}', what core mathematical formulation, implementation details, "
            "and practical trade-offs should we establish first to make this section rigorous?"
        )
    return (
        f"To begin the roundtable on '{topic or 'this topic'}', what are the most important mathematical foundations, "
        "implementation steps, and practical trade-offs we should establish first?"
    )



def _script_dir() -> str:
    return os.path.dirname(__file__)


def _resolve_output_dir(output_dir: str) -> str:
    if os.path.isabs(output_dir):
        return output_dir
    return os.path.abspath(os.path.join(_script_dir(), output_dir))


def _library_dir(resolved_output_dir: str) -> str:
    return os.path.join(resolved_output_dir, "library")


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-") or "report"


def _est_now_string() -> str:
    try:
        if ZoneInfo is not None:
            now_est = datetime.now(ZoneInfo("America/New_York"))
            return now_est.strftime("%Y-%m-%d %I:%M:%S %p %Z")
    except Exception:
        pass
    now_utc = datetime.now(timezone.utc)
    return now_utc.strftime("%Y-%m-%d %I:%M:%S %p UTC")


def _safe_move_replace(src_path: str, dst_path: str) -> None:
    if not os.path.exists(src_path):
        return
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.exists(dst_path):
        try:
            os.remove(dst_path)
        except Exception:
            pass
    shutil.move(src_path, dst_path)


def _make_writable(path: str) -> None:
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    except Exception:
        pass


def _handle_rmtree_onerror(func, path, exc_info):  # pragma: no cover
    _make_writable(path)
    try:
        func(path)
    except Exception:
        pass


def _delete_tree_with_retries(path: str, max_retries: int = 8, base_delay: float = 0.2) -> None:
    if not os.path.exists(path):
        return

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            shutil.rmtree(path, onerror=_handle_rmtree_onerror)
            return
        except FileNotFoundError:
            return
        except Exception as exc:  # pragma: no cover
            last_exc = exc
            # Proactively relax permissions on remaining nodes before retrying.
            try:
                for root, dirs, files in os.walk(path, topdown=False):
                    for name in files:
                        _make_writable(os.path.join(root, name))
                    for name in dirs:
                        _make_writable(os.path.join(root, name))
                _make_writable(path)
            except Exception:
                pass
            if attempt < max_retries - 1:
                time.sleep(base_delay * (attempt + 1))

    if last_exc is not None:
        raise last_exc


def _read_json(path: str):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        return None
    return None


def _read_text(path: str) -> Optional[str]:
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
    except Exception:
        return None
    return None


def _terminate_process(proc: Optional[subprocess.Popen], timeout_sec: float = 5.0) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    try:
        proc.terminate()
    except Exception:
        return
    try:
        proc.wait(timeout=timeout_sec)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _initialize_fresh_session_artifacts(resolved_output_dir: str, topic: str) -> None:
    """Reset session-local artifacts so a new run never shows stale report/sidebar data."""
    os.makedirs(resolved_output_dir, exist_ok=True)

    # Clear stale artifacts from previous sessions in this shared output directory.
    for name in ("instance_dump.json", "run.log"):
        path = os.path.join(resolved_output_dir, name)
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass

    # Seed report.md with a topic-consistent bootstrap so Report view is never stale.
    report_path = os.path.join(resolved_output_dir, "report.md")
    topic_text = str(topic or "").strip() or "Current Topic"
    bootstrap_report = (
        f"# {topic_text}\n\n"
        "Initializing report for this session.\n\n"
        "The report will update automatically as new personas contribute.\n"
    )
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(bootstrap_report)
    except Exception:
        pass


def _first_heading_title(report_text: str) -> Optional[str]:
    for line in report_text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if match:
            return match.group(2).strip()
    return None


def _simple_pdf_bytes(report_text: str) -> bytes:
    if not report_text:
        return b""
    lines = []
    for line in report_text.splitlines():
        if not line.strip():
            lines.append("")
        else:
            lines.extend(_wrap_text(line, width=90))
    lines_per_page = 45
    pages = [lines[i:i + lines_per_page] for i in range(0, len(lines), lines_per_page)]
    if not pages:
        pages = [[]]

    objects = []
    page_ids = []
    content_ids = []

    for i in range(len(pages)):
        page_ids.append(3 + i * 2)
        content_ids.append(4 + i * 2)
    font_id = 3 + len(pages) * 2

    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join([f"{pid} 0 R" for pid in page_ids])
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")

    for i, page_lines in enumerate(pages):
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Contents {content_ids[i]} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        objects.append(page_obj)

        content_lines = ["BT", "/F1 10 Tf", "72 720 Td"]
        for line in page_lines:
            safe = line.encode("ascii", "replace").decode("ascii")
            safe = safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            content_lines.append(f"({safe}) Tj")
            content_lines.append("0 -14 Td")
        content_lines.append("ET")
        stream = "\n".join(content_lines)
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    pdf = b"%PDF-1.4\n"
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{idx} 0 obj\n{obj}\nendobj\n".encode("latin-1", "replace")

    xref_start = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    pdf += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        pdf += f"{off:010d} 00000 n \n".encode("latin-1")
    pdf += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_start}\n%%EOF"
    ).encode("latin-1")
    return pdf


def _wrap_text(text: str, width: int = 90):
    words = text.split()
    if not words:
        return [""]
    lines = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _archive_current_run(
    resolved_output_dir: str,
    archived_conversation: Optional[List[Dict[str, str]]] = None,
    replace_item_id: Optional[str] = None,
) -> bool:
    report_path = os.path.join(resolved_output_dir, "report.md")
    if not os.path.exists(report_path):
        return False
    instance_path = os.path.join(resolved_output_dir, "instance_dump.json")
    log_path = os.path.join(resolved_output_dir, "log.json")
    instance_dump = _read_json(instance_path)
    topic = None
    if instance_dump:
        topic = (instance_dump.get("runner_argument") or {}).get("topic")
    if not topic:
        report_text = _read_text(report_path) or ""
        topic = _first_heading_title(report_text)
    if not topic:
        topic = "report"
    ts = time.strftime("%Y%m%d_%H%M%S")
    lib_dir = _library_dir(resolved_output_dir)
    dest_dir = None
    if replace_item_id:
        try:
            candidate = _library_item_path(resolved_output_dir, replace_item_id)
            if os.path.exists(candidate):
                dest_dir = candidate
        except HTTPException:
            dest_dir = None
    if not dest_dir:
        dest_dir = os.path.join(lib_dir, f"{ts}_{_safe_slug(topic)}")
    os.makedirs(dest_dir, exist_ok=True)
    _safe_move_replace(report_path, os.path.join(dest_dir, "report.md"))
    _safe_move_replace(instance_path, os.path.join(dest_dir, "instance_dump.json"))
    _safe_move_replace(log_path, os.path.join(dest_dir, "log.json"))
    conversation_to_save = _sanitize_conversation_for_ui(archived_conversation or [])
    if not conversation_to_save:
        archived_instance_dump = _read_json(os.path.join(dest_dir, "instance_dump.json")) or {}
        conversation_to_save = _sanitize_conversation_for_ui(
            _conversation_from_instance_dump(archived_instance_dump)
        )
    if conversation_to_save:
        with open(os.path.join(dest_dir, "conversation.json"), "w", encoding="utf-8") as f:
            json.dump(conversation_to_save, f, indent=2)
    existing_meta = _read_json(os.path.join(dest_dir, "meta.json")) or {}
    meta = {
        "topic": topic,
        "archived_at": existing_meta.get("archived_at") or ts,
        "last_saved_at": _est_now_string(),
        "last_saved_epoch": time.time(),
    }
    with open(os.path.join(dest_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return True


def _list_library_items(resolved_output_dir: str):
    items = []
    lib_dir = _library_dir(resolved_output_dir)
    if not os.path.exists(lib_dir):
        return items
    for entry in os.scandir(lib_dir):
        if not entry.is_dir():
            continue
        # Only read meta.json (small). Avoid reading large instance_dump.json
        # in the listing path. Fall back to entry name if title cannot be
        # determined cheaply, to keep this endpoint snappy under load.
        meta = _read_json(os.path.join(entry.path, "meta.json")) or {}
        topic = meta.get("topic")
        if not topic:
            topic = os.path.basename(entry.path)
        last_saved_epoch = meta.get("last_saved_epoch")
        if last_saved_epoch is None:
            try:
                last_saved_epoch = entry.stat().st_mtime
            except Exception:
                last_saved_epoch = 0
        items.append(
            {
                "id": os.path.basename(entry.path),
                "topic": topic,
                "mode": _normalize_mode_label(meta.get("mode")),
                "archived_at": meta.get("archived_at"),
                "last_saved_at": meta.get("last_saved_at") or meta.get("archived_at"),
                "last_saved_epoch": last_saved_epoch,
            }
        )
    items.sort(
        key=lambda item: (float(item.get("last_saved_epoch") or 0), item.get("archived_at") or item["id"]),
        reverse=True,
    )
    return items


def _list_library_items_cached(resolved_output_dir: str):
    """Return cached library listing (TTL = _LIBRARY_CACHE_TTL_SEC) for `resolved_output_dir`."""
    now = time.time()
    with _LIBRARY_CACHE_LOCK:
        entry = _LIBRARY_CACHE.get(resolved_output_dir)
        if entry and (now - entry.get("ts", 0)) < _LIBRARY_CACHE_TTL_SEC:
            return entry["items"]
    items = _list_library_items(resolved_output_dir)
    with _LIBRARY_CACHE_LOCK:
        _LIBRARY_CACHE[resolved_output_dir] = {"ts": now, "items": items}
    return items


def _invalidate_library_cache(resolved_output_dir: Optional[str] = None) -> None:
    with _LIBRARY_CACHE_LOCK:
        if resolved_output_dir is None:
            _LIBRARY_CACHE.clear()
        else:
            _LIBRARY_CACHE.pop(resolved_output_dir, None)


def _library_item_path(resolved_output_dir: str, item_id: str) -> str:
    lib_dir = _library_dir(resolved_output_dir)
    candidate = os.path.abspath(os.path.join(lib_dir, item_id))
    if os.path.commonpath([lib_dir, candidate]) != os.path.abspath(lib_dir):
        raise HTTPException(status_code=400, detail="Invalid library item id.")
    return candidate


def _conversation_from_instance_dump(instance_dump: Optional[Dict]) -> List[Dict[str, str]]:
    conversation = []
    if not isinstance(instance_dump, dict):
        return conversation
    history = instance_dump.get("conversation_history") or []
    for turn in history:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "").strip()
        utterance = str(turn.get("utterance") or turn.get("raw_utterance") or "").strip()
        if not role or not utterance:
            continue
        if conversation:
            last = conversation[-1]
            if (
                last.get("role") == role
                and (
                    utterance == last.get("utterance")
                    or utterance.startswith(last.get("utterance", ""))
                    or last.get("utterance", "").startswith(utterance)
                )
            ):
                if len(utterance) > len(last.get("utterance", "")):
                    conversation[-1] = {"role": role, "utterance": utterance}
                continue
        conversation.append({"role": role, "utterance": utterance})
    if len(conversation) > 200:
        conversation = conversation[-200:]
    return conversation


def _sanitize_conversation_for_ui(conversation: List[Dict[str, str]]) -> List[Dict[str, str]]:
    if not conversation:
        return []
    cleaned: List[Dict[str, str]] = []
    for turn in conversation:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "").strip()
        utterance = str(turn.get("utterance") or "").strip()
        if not role or not utterance:
            continue
        role_lower = role.lower()
        if role_lower == "guest":
            continue
        if "background discussion" in role_lower:
            continue
        cleaned.append({"role": role, "utterance": utterance})

    if not cleaned:
        return []

    first_moderator_index = None
    for idx, turn in enumerate(cleaned):
        if str(turn.get("role") or "").strip().lower() == "moderator":
            first_moderator_index = idx
            break
    if first_moderator_index is not None and first_moderator_index > 0:
        cleaned = cleaned[first_moderator_index:]

    if len(cleaned) > 200:
        cleaned = cleaned[-200:]
    return cleaned


def _is_expert_role_name(role: Optional[str]) -> bool:
    role_lower = str(role or "").strip().lower()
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


def _extract_section_name_from_utterance(text: str) -> Optional[str]:
    utterance = str(text or "").strip()
    if not utterance:
        return None
    match = re.search(r"section:\s*(.+)$", utterance, flags=re.IGNORECASE)
    if match:
        value = match.group(1).strip().strip(".")
        if value:
            return value
    match = re.search(r"section\s+'([^']+)'", utterance, flags=re.IGNORECASE)
    if match:
        value = match.group(1).strip()
        if value:
            return value
    return None


def _last_active_section_from_conversation(conversation: List[Dict[str, str]]) -> Optional[str]:
    for turn in reversed(conversation):
        role = str(turn.get("role") or "").strip().lower()
        if "moderator" not in role:
            continue
        section = _extract_section_name_from_utterance(turn.get("utterance"))
        if section:
            return section
    return None


def _extract_expert_pool(instance_dump: Dict) -> List[str]:
    pool: List[str] = []
    seen = set()
    experts = instance_dump.get("experts") or []
    if not isinstance(experts, list):
        return pool
    for expert in experts:
        if not isinstance(expert, dict):
            continue
        name = str(expert.get("role_name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        pool.append(name)
    return pool


def _experts_seen_since_last_gkp(conversation: List[Dict[str, str]]) -> List[str]:
    start_index = 0
    for idx in range(len(conversation) - 1, -1, -1):
        role = str(conversation[idx].get("role") or "").strip().lower()
        if "general knowledge" in role:
            start_index = idx + 1
            break
    seen: List[str] = []
    seen_set = set()
    for turn in conversation[start_index:]:
        role = str(turn.get("role") or "").strip()
        if not _is_expert_role_name(role):
            continue
        if role in seen_set:
            continue
        seen_set.add(role)
        seen.append(role)
    return seen


def _next_expert_name(instance_dump: Dict, already_seen: List[str]) -> Optional[str]:
    pool = _extract_expert_pool(instance_dump)
    if not pool:
        return None
    seen_set = set(already_seen or [])
    for name in pool:
        if name not in seen_set:
            return name
    return pool[0]


def _build_resume_wait_state(
    conversation: List[Dict[str, str]],
    instance_dump: Dict,
) -> Dict[str, Optional[str]]:
    default_prompt = (
        "Share guidance to continue, type 'proceed' to keep going, or 'report' to generate a report and keep going."
    )
    wait_state = {
        "pending_prompt": default_prompt,
        "pending_kind": "utterance",
        "pending_role": None,
        "active_section": _last_active_section_from_conversation(conversation),
    }
    if not conversation:
        return wait_state

    last_role = str(conversation[-1].get("role") or "").strip()
    last_role_lower = last_role.lower()
    max_experts = int(
        ((instance_dump.get("runner_argument") or {}).get("max_num_round_table_experts") or 4)
    )
    max_experts = max(4, max_experts)

    if "moderator" in last_role_lower:
        wait_state["pending_prompt"] = "Respond to the Moderator to join the conversation."
        wait_state["pending_role"] = "General Knowledge Provider"
        return wait_state

    if "general knowledge" in last_role_lower:
        next_expert = _next_expert_name(instance_dump, [])
        if next_expert:
            wait_state["pending_prompt"] = f"Share guidance for expert '{next_expert}'"
            wait_state["pending_role"] = next_expert
        return wait_state

    if _is_expert_role_name(last_role):
        seen_experts = _experts_seen_since_last_gkp(conversation)
        if len(seen_experts) < max_experts:
            next_expert = _next_expert_name(instance_dump, seen_experts)
            if next_expert:
                wait_state["pending_prompt"] = f"Share guidance for expert '{next_expert}'"
                wait_state["pending_role"] = next_expert
            return wait_state
        wait_state["pending_role"] = "Moderator"
        return wait_state

    return wait_state


def _read_library_conversation(item_path: str) -> List[Dict[str, str]]:
    conversation_path = os.path.join(item_path, "conversation.json")
    saved = _read_json(conversation_path)
    if isinstance(saved, list):
        normalized = []
        for turn in saved:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or "").strip()
            utterance = str(turn.get("utterance") or "").strip()
            if role and utterance:
                normalized.append({"role": role, "utterance": utterance})
        if normalized:
            return _sanitize_conversation_for_ui(normalized)

    instance_dump = _read_json(os.path.join(item_path, "instance_dump.json")) or {}
    return _sanitize_conversation_for_ui(_conversation_from_instance_dump(instance_dump))


def _normalize_storm_history_entry(entry: Dict) -> Optional[Dict[str, str]]:
    if not isinstance(entry, dict):
        return None
    role = str(entry.get("role") or entry.get("perspective") or "").strip()
    question = str(entry.get("question") or entry.get("user_utterance") or "").strip()
    answer = str(entry.get("answer") or entry.get("agent_utterance") or entry.get("utterance") or "").strip()
    if not role and not question and not answer:
        return None
    return {
        "role": role or "Expert",
        "question": question,
        "answer": answer,
    }


def _read_storm_history(item_path: str) -> List[Dict[str, str]]:
    storm_history_path = os.path.join(item_path, "storm_conversation.json")
    direct = _read_json(storm_history_path)
    if isinstance(direct, list):
        normalized = []
        for entry in direct:
            normalized_entry = _normalize_storm_history_entry(entry)
            if normalized_entry is not None:
                normalized.append(normalized_entry)
        if normalized:
            return normalized

    conv_log_path = os.path.join(item_path, "conversation_log.json")
    conv_log = _read_json(conv_log_path)
    if not isinstance(conv_log, list):
        return []
    normalized = []
    for item in conv_log:
        if not isinstance(item, dict):
            continue
        perspective = str(item.get("perspective") or "").strip() or "Expert"
        turns = item.get("dlg_turns") or []
        if not isinstance(turns, list):
            continue
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            normalized_entry = _normalize_storm_history_entry(
                {
                    "role": perspective,
                    "question": turn.get("user_utterance"),
                    "answer": turn.get("agent_utterance"),
                }
            )
            if normalized_entry is not None:
                normalized.append(normalized_entry)
    return normalized


def _is_noise_line(line: str) -> bool:
    if not line:
        return True
    stripped = line.strip()
    lower = stripped.lower()
    if "userwarning" in lower or "pydantic" in lower:
        return True
    if "pydantic serializer warnings" in lower:
        return True
    if "site-packages\\pydantic" in lower or "site-packages/pydantic" in lower:
        return True
    if lower.startswith("programdata\\") or lower.startswith("programdata/"):
        return True
    if re.match(r"^[a-z]:\\", lower) and "pydantic" in lower:
        return True
    if stripped in {"C", "C:"}:
        return True
    return False


def _update_run_state(run: Dict, line: str) -> None:
    line_stripped = line.strip()
    if line_stripped.startswith("CONV_JSON:"):
        payload = line_stripped[len("CONV_JSON:") :].strip()
        try:
            parsed = json.loads(payload)
            role = str(parsed.get("role") or "").strip()
            utterance = str(parsed.get("utterance") or "").strip()
            if role:
                if role.lower() == "moderator":
                    utterance = _normalize_moderator_utterance(run, utterance)
                run["use_conv_json"] = True
                conversation = run.setdefault("conversation", [])
                should_append = True
                if conversation:
                    last_item = conversation[-1]
                    last_role = str(last_item.get("role") or "").strip()
                    last_utterance = str(last_item.get("utterance") or "").strip()
                    # De-duplicate the initial legacy "**Role**: ..." line that may
                    # arrive before CONV_JSON on the first turn.
                    if last_role == role and (
                        utterance == last_utterance
                        or utterance.startswith(last_utterance)
                        or last_utterance.startswith(utterance)
                    ):
                        if len(utterance) > len(last_utterance):
                            conversation[-1] = {"role": role, "utterance": utterance}
                        should_append = False
                if should_append:
                    conversation.append({"role": role, "utterance": utterance})
                run["pending_role"] = None
                if role.lower() == "moderator":
                    run["moderator_prompt"] = utterance
                if len(run["conversation"]) > 200:
                    run["conversation"] = run["conversation"][-200:]
        except Exception:
            pass
        return

    # track section focus and prompts
    if line_stripped.startswith("**Moderator**: Next, let's focus on section:"):
        section = line_stripped.split("section:", 1)[1].strip()
        if section:
            run["active_section"] = section
    if line_stripped.startswith("Share guidance for section '"):
        match = re.search(r"Share guidance for section '([^']+)'", line_stripped)
        if match:
            run["active_section"] = match.group(1).strip()
    if line_stripped.startswith("**Domain Expert**: Next up:"):
        name = line_stripped.split("Next up:", 1)[1].strip()
        if name:
            run["pending_role"] = name
    if line_stripped.startswith("PENDING_ROLE:"):
        name = line_stripped.split(":", 1)[1].strip()
        if name:
            run["pending_role"] = name
            run["pending_prompt"] = f"Share guidance for expert '{name}'"
    if line_stripped.startswith("Share guidance for expert '"):
        match = re.search(r"Share guidance for expert '([^']+)'", line_stripped)
        if match:
            run["pending_role"] = match.group(1).strip()
    if line_stripped.startswith((
        "Respond to the Moderator",
        "Provide feedback for",
        "Share guidance for section",
        "Share guidance for expert",
        "Share guidance to continue",
    )):
        run["last_prompt"] = line_stripped
    if not line_stripped or _is_noise_line(line_stripped):
        return

    step_match = re.search(r"Step\s*(\d+)\s*/\s*(\d+)", line_stripped)
    if step_match:
        step = int(step_match.group(1))
        run["progress_step"] = max(run.get("progress_step", 1), min(step, 5))

    if line_stripped.startswith("Topic:"):
        if not run.get("topic_sent"):
            run["waiting_for_input"] = True
            run["pending_kind"] = "topic"
            run["pending_prompt"] = "Please enter a topic to begin."
        return

    lower = line_stripped.lower()
    if "your utterance" in lower:
        prompt_raw = run.get("last_prompt") or ""
        prompt = prompt_raw.lower()
        has_persona_anchor = bool(run.get("moderator_prompt")) or bool(run.get("conversation"))
        # Avoid exposing a continue state before the first persona is visible on UI.
        if prompt.startswith("respond to the moderator") and not has_persona_anchor:
            return
        if not prompt_raw and not has_persona_anchor:
            return

        run["waiting_for_input"] = True
        run["pending_kind"] = "utterance"
        run["pending_prompt"] = prompt_raw
        # infer next role hint from last prompt
        role_hint = None
        if prompt.startswith("respond to the moderator"):
            role_hint = "General Knowledge Provider"
        elif "general knowledge provider" in prompt:
            role_hint = None
        elif prompt.startswith("share guidance for section"):
            role_hint = "General Knowledge Provider"
        elif prompt.startswith("provide feedback for section"):
            role_hint = "General Knowledge Provider"
        elif prompt.startswith("share guidance for expert"):
            match = re.search(r"Share guidance for expert '([^']+)'", prompt_raw)
            if match:
                role_hint = match.group(1).strip()
        run["pending_role"] = role_hint or run.get("pending_role")
        return

    conv_match = CONV_RE.match(line_stripped)
    if conv_match:
        role = conv_match.group(1).strip()
        utterance = conv_match.group(2).strip()
        if role.lower() == "moderator":
            utterance = _normalize_moderator_utterance(run, utterance)
        conversation = run.setdefault("conversation", [])
        should_append = True
        if conversation:
            last_item = conversation[-1]
            last_role = str(last_item.get("role") or "").strip()
            last_utterance = str(last_item.get("utterance") or "").strip()
            if last_role == role and (
                utterance == last_utterance
                or utterance.startswith(last_utterance)
                or last_utterance.startswith(utterance)
            ):
                if len(utterance) > len(last_utterance):
                    conversation[-1] = {"role": role, "utterance": utterance}
                should_append = False
        if should_append:
            conversation.append({"role": role, "utterance": utterance})
        run["pending_role"] = None
        if role.lower() == "moderator":
            run["moderator_prompt"] = utterance
        if len(run["conversation"]) > 200:
            run["conversation"] = run["conversation"][-200:]


def _run_process(
    run_id: str,
    topic: str,
    retriever: str,
    output_dir: str,
    resolved_output_dir: str,
    resume_instance_path: Optional[str] = None,
    mode: str = "Co-Storm",
    style_id: str = "wikipedia",
    writing_purpose: str = "",
):
    normalized_mode = _normalize_mode_label(mode)
    python_exe = os.getenv("PYTHON_EXECUTABLE") or os.sys.executable
    script_name = "run_storm_gpt.py" if normalized_mode == "Storm" else "run_costorm_gpt.py"
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    cmd = [
        python_exe,
        "-u",
        script_path,
        "--retriever",
        retriever,
        "--output-dir",
        output_dir,
        "--style-id",
        style_id,
        "--writing-purpose",
        writing_purpose or "",
    ]
    if normalized_mode == "Storm":
        cmd.extend(["--topic", topic])
    else:
        cmd.append("--enable_log_print")
        if resume_instance_path:
            cmd.extend(["--resume-instance", resume_instance_path])
        # Full-quality profile is the default.
        # Set COSTORM_FAST_STARTUP=1 only when you explicitly want a faster startup.
        fast_startup = os.getenv("COSTORM_FAST_STARTUP", "0").lower() not in {"0", "false", "no"}
        if fast_startup:
            cmd.extend(
                [
                    "--retrieve_top_k",
                    os.getenv("COSTORM_RETRIEVE_TOP_K", "5"),
                    "--max_search_queries",
                    os.getenv("COSTORM_MAX_SEARCH_QUERIES", "1"),
                    "--max_search_queries_per_turn",
                    os.getenv("COSTORM_MAX_SEARCH_QUERIES_PER_TURN", "2"),
                    "--max_search_thread",
                    os.getenv("COSTORM_MAX_SEARCH_THREAD", "3"),
                    "--warmstart_max_num_experts",
                    os.getenv("COSTORM_WARMSTART_MAX_NUM_EXPERTS", "2"),
                    "--warmstart_max_turn_per_experts",
                    os.getenv("COSTORM_WARMSTART_MAX_TURN_PER_EXPERTS", "1"),
                    "--warmstart_max_thread",
                    os.getenv("COSTORM_WARMSTART_MAX_THREAD", "2"),
                ]
            )

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("COSTORM_REQUEST_TIMEOUT_SEC", "12")
    if os.name == "nt":
        # Prefer search-engine snippets on Windows to avoid slow/stuck page scraping.
        env.setdefault("COSTORM_DISABLE_WEBPAGE_FETCH", "1")

    os.makedirs(resolved_output_dir, exist_ok=True)
    log_path = os.path.join(resolved_output_dir, "run.log")

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NO_WINDOW

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        cwd=os.path.dirname(__file__),
        creationflags=creationflags,
    )

    with RUNS_LOCK:
        run = RUNS.get(run_id)
        if not run:
            try:
                proc.terminate()
            except Exception:
                pass
            return
        run["proc"] = proc
        run["status"] = "running"
        run["run_log_path"] = log_path

    if normalized_mode != "Storm":
        if resume_instance_path:
            with RUNS_LOCK:
                run = RUNS.get(run_id)
                if run is not None:
                    run["topic_sent"] = True
                    if run.get("pending_kind") == "topic":
                        run["waiting_for_input"] = False
                        run["pending_prompt"] = None
                        run["pending_kind"] = None
        else:
            try:
                proc.stdin.write(topic + "\n")
                proc.stdin.flush()
                with RUNS_LOCK:
                    run = RUNS.get(run_id)
                    if run is not None:
                        run["topic_sent"] = True
                        if run.get("pending_kind") == "topic":
                            run["waiting_for_input"] = False
                            run["pending_prompt"] = None
                            run["pending_kind"] = None
            except Exception:
                pass

    log_file = None
    try:
        log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    except Exception:
        log_file = None

    try:
        for line in proc.stdout:
            if _is_noise_line(line):
                continue
            with RUNS_LOCK:
                run = RUNS.get(run_id)
                if not run:
                    break
                if run.get("proc") is not proc:
                    # A newer process has replaced this one (e.g., retriever switch).
                    break
                run.setdefault("logs", []).append(line)
                if len(run["logs"]) > 20000:
                    run["logs"] = run["logs"][-20000:]
                prev_conv_len = len(run.get("conversation") or [])
                _update_run_state(run, line)
                conversation_changed = len(run.get("conversation") or []) != prev_conv_len
                run_for_persist = run if conversation_changed else None
            if log_file:
                log_file.write(line)
                log_file.flush()
            # Persist conversation snapshot whenever a new turn is recorded so that
            # closing the session immediately after a turn preserves the full thread.
            if run_for_persist is not None:
                _persist_live_conversation(run_for_persist)
    finally:
        if log_file:
            try:
                log_file.close()
            except Exception:
                pass

    proc.wait()
    with RUNS_LOCK:
        run = RUNS.get(run_id)
        if not run:
            return
        if run.get("proc") is not proc:
            # This process is stale; do not overwrite state of the active process.
            return
        report_path = os.path.join(resolved_output_dir, "report.md")
        instance_path = os.path.join(resolved_output_dir, "instance_dump.json")
        has_artifacts = os.path.exists(report_path) or os.path.exists(instance_path)
        soft_recovered_crash = proc.returncode == 3221226356 and has_artifacts
        run["status"] = "finished" if (proc.returncode == 0 or soft_recovered_crash) else "failed"
        run["exit_code"] = 0 if soft_recovered_crash else proc.returncode
        run["soft_recovered_crash"] = soft_recovered_crash
        run["waiting_for_input"] = False
        run["pending_prompt"] = None
        run["pending_kind"] = None
        run["proc"] = None

    # Finalize meta.json and save conversation.json in the per-run library folder.
    try:
        meta_path = os.path.join(resolved_output_dir, "meta.json")
        meta = _read_json(meta_path) or {}
        meta["last_saved_at"] = _est_now_string()
        meta["last_saved_epoch"] = time.time()
        meta["status"] = "completed" if (proc.returncode == 0 or soft_recovered_crash) else "failed"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        run_data = RUNS.get(run_id)
        if run_data:
            run_conversation = run_data.get("conversation") or []
            conversation_to_save = _sanitize_conversation_for_ui(
                [
                    {
                        "role": str(turn.get("role") or "").strip(),
                        "utterance": str(turn.get("utterance") or "").strip(),
                    }
                    for turn in run_conversation
                    if isinstance(turn, dict)
                    and str(turn.get("role") or "").strip()
                    and str(turn.get("utterance") or "").strip()
                ]
            )
            if not conversation_to_save:
                inst_data = _read_json(os.path.join(resolved_output_dir, "instance_dump.json")) or {}
                conversation_to_save = _sanitize_conversation_for_ui(
                    _conversation_from_instance_dump(inst_data)
                )
            if conversation_to_save:
                with open(os.path.join(resolved_output_dir, "conversation.json"), "w", encoding="utf-8") as f:
                    json.dump(conversation_to_save, f, indent=2)
    except Exception:
        pass


def _safety_screen_run_inputs(topic: str, writing_purpose: str) -> None:
    """Language-agnostic server-side safety screen executed at run-start.

    This is the canonical gate that cannot be bypassed by the client. It only
    rejects genuinely unsafe/invalid input (harmful, illegal, abusive, or pure
    gibberish) and accepts any sincere topic/purpose in ANY natural language
    (English, Chinese, Japanese, etc.). The writing purpose is optional: an
    empty purpose is always approved. Both underlying checks fail open on
    transient model/infra errors so a legitimate run is never blocked.
    """
    try:
        from knowledge_storm.utils import (
            user_input_appropriateness_check,
            purpose_appropriateness_check,
        )
    except Exception as exc:  # pragma: no cover - import guard
        # If the safety module cannot be imported, do not block the run; the
        # downstream pipeline still applies its own checks.
        import logging

        logging.warning(f"Safety screen import failed open: {exc}")
        return

    topic_text = str(topic or "").strip()
    if topic_text:
        topic_result = user_input_appropriateness_check(topic_text)
        if topic_result != "Approved":
            raise HTTPException(status_code=400, detail=topic_result)

    purpose_result = purpose_appropriateness_check(writing_purpose)
    if purpose_result != "Approved":
        raise HTTPException(status_code=400, detail=purpose_result)


@app.post("/run")
async def run_costorm(req: RunRequest, background_tasks: BackgroundTasks):
    # Server-side, language-agnostic safety screen. Runs before any artifacts
    # are created so unsafe input is rejected up-front and cannot be bypassed
    # by the client.
    _safety_screen_run_inputs(req.topic, str(req.writing_purpose or "").strip())

    run_id = str(uuid.uuid4())
    effective_retriever = (req.retriever or "").strip()
    resolved_base_dir = _resolve_output_dir(req.output_dir)

    # Create a per-run library folder immediately so all files are isolated.
    ts = time.strftime("%Y%m%d_%H%M%S")
    slug = _safe_slug(req.topic)
    item_id = f"{ts}_{slug}"
    lib_dir = _library_dir(resolved_base_dir)
    per_run_dir = os.path.join(lib_dir, item_id)
    os.makedirs(per_run_dir, exist_ok=True)

    # Resolve style metadata so meta.json carries the human-readable label too.
    try:
        from knowledge_storm import prompt_styles as _prompt_styles
        _style_meta = _prompt_styles.load(req.style_id).to_meta_dict()
    except Exception:
        _style_meta = {"id": req.style_id, "display_name": req.style_id}

    # Write initial meta.json
    meta = {
        "topic": req.topic,
        "archived_at": ts,
        "last_saved_at": _est_now_string(),
        "last_saved_epoch": time.time(),
        "status": "running",
        "mode": _normalize_mode_label(req.mode),
        "style": _style_meta,
        "writing_purpose": str(req.writing_purpose or "").strip(),
    }
    with open(os.path.join(per_run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    _initialize_fresh_session_artifacts(per_run_dir, req.topic)
    report_path = os.path.join(per_run_dir, "report.md")
    baseline_mtime = os.path.getmtime(report_path) if os.path.exists(report_path) else 0

    # Compute the relative path from the backend script dir to per_run_dir
    # so the subprocess receives the correct --output-dir.
    per_run_output_dir = os.path.relpath(per_run_dir, _script_dir())

    normalized_mode = _normalize_mode_label(req.mode)
    RUNS[run_id] = {
        "status": "queued",
        "logs": [],
        "proc": None,
        "output_dir": per_run_output_dir,
        "resolved_output_dir": per_run_dir,
        "resolved_base_dir": resolved_base_dir,
        "run_log_path": None,
        "report_baseline_mtime": baseline_mtime,
        "waiting_for_input": False,
        "pending_prompt": None,
        "pending_kind": None,
        "active_section": None,
        "pending_role": None,
        "last_prompt": None,
        "conversation": [],
        "moderator_prompt": None,
        "progress_step": 1,
        "topic_sent": False,
        "exit_code": None,
        "started_at": time.time(),
        "topic": req.topic,
        "retriever": req.retriever,
        "effective_retriever": effective_retriever,
        "mode": normalized_mode,
        "library_item_id": item_id,
        "style_id": req.style_id,
        "writing_purpose": str(req.writing_purpose or "").strip(),
    }
    background_tasks.add_task(
        _run_process,
        run_id,
        req.topic,
        effective_retriever,
        per_run_output_dir,
        per_run_dir,
        None,
        normalized_mode,
        req.style_id,
        str(req.writing_purpose or "").strip(),
    )
    return {"run_id": run_id, "library_item_id": item_id, "style": _style_meta}


def _status_filesystem_probe(resolved_output_dir: str):
    report_path = os.path.join(resolved_output_dir, "report.md")
    instance_dump_path = os.path.join(resolved_output_dir, "instance_dump.json")
    report_exists = os.path.exists(report_path)
    instance_dump_exists = os.path.exists(instance_dump_path)
    report_mtime = os.path.getmtime(report_path) if report_exists else 0
    instance_dump_mtime = os.path.getmtime(instance_dump_path) if instance_dump_exists else 0
    return report_exists, report_mtime, instance_dump_mtime

@app.get("/status/{run_id}")
async def status(run_id: str):
    if run_id == "healthcheck":
        return {"status": "ok"}
    run = RUNS.get(run_id)
    if not run:
        return {"error": "run_id not found"}

    resolved_output_dir = run["resolved_output_dir"]
    report_exists, report_mtime, instance_dump_mtime = await asyncio.to_thread(
        _status_filesystem_probe, resolved_output_dir
    )
    baseline_mtime = run.get("report_baseline_mtime", 0)
    report_available = report_mtime > baseline_mtime
    if run.get("status") in {"finished", "failed", "stopped"} and report_exists:
        report_available = True

    progress_step = max(1, run.get("progress_step", 1))
    waiting_for_user = run.get("waiting_for_input") and run.get("pending_kind") != "topic"
    if run.get("conversation") or run.get("moderator_prompt"):
        progress_step = 5
    if report_available:
        progress_step = 5
    run["progress_step"] = progress_step

    return {
        "status": run.get("status"),
        "exit_code": run.get("exit_code"),
        "progress_step": progress_step,
        "waiting_for_input": run.get("waiting_for_input"),
        "pending_kind": run.get("pending_kind"),
        "moderator_prompt": run.get("moderator_prompt"),
        "active_section": run.get("active_section"),
        "pending_role": run.get("pending_role"),
        "pending_prompt": run.get("pending_prompt"),
        "conversation": run.get("conversation") or [],
        "report_available": report_available,
        "report_mtime": report_mtime,
        "instance_dump_mtime": instance_dump_mtime,
        "output_dir": run.get("output_dir"),
        "resolved_output_dir": resolved_output_dir,
        "run_log_path": run.get("run_log_path"),
        "retriever": run.get("retriever"),
        "effective_retriever": run.get("effective_retriever"),
        "mode": _normalize_mode_label(run.get("mode")),
        "writing_purpose": run.get("writing_purpose") or "",
    }


@app.get("/logs/{run_id}")
async def logs(run_id: str, since: int = Query(0, ge=0), tail: int = Query(0, ge=0)):
    run = RUNS.get(run_id)
    if not run:
        return {"error": "run_id not found"}
    # Bounded short wait so the client gets fresh data without long-poll starvation.
    deadline = time.time() + _LOGS_MAX_WAIT_SEC
    while True:
        run_logs = run.get("logs") or []
        if tail and tail > 0:
            sliced = run_logs[-tail:]
            return {"logs": sliced, "next_index": len(run_logs)}
        if len(run_logs) > since:
            sliced = run_logs[since:]
            return {"logs": sliced, "next_index": len(run_logs)}
        if str(run.get("status") or "").lower() in {"finished", "failed", "stopped"}:
            return {"logs": [], "next_index": len(run_logs)}
        if time.time() >= deadline:
            return {"logs": [], "next_index": len(run_logs)}
        await asyncio.sleep(0.25)


def _persist_live_conversation(run: Dict) -> None:
    """Write the in-memory conversation to <resolved_output_dir>/conversation.json
    so human turns and system turns survive a session close/reopen even when the
    subprocess has not yet exited."""
    try:
        resolved_output_dir = run.get("resolved_output_dir") or ""
        if not resolved_output_dir:
            return
        run_conversation = run.get("conversation") or []
        if not run_conversation:
            return
        sanitized = _sanitize_conversation_for_ui(
            [
                {
                    "role": str(turn.get("role") or "").strip(),
                    "utterance": str(turn.get("utterance") or "").strip(),
                }
                for turn in run_conversation
                if isinstance(turn, dict)
                and str(turn.get("role") or "").strip()
                and str(turn.get("utterance") or "").strip()
            ]
        )
        if not sanitized:
            return
        os.makedirs(resolved_output_dir, exist_ok=True)
        with open(os.path.join(resolved_output_dir, "conversation.json"), "w", encoding="utf-8") as f:
            json.dump(sanitized, f, indent=2)
    except Exception:
        pass


# Explicit control sentinels written to the subprocess stdin for UI control
# actions. These are unambiguous protocol tokens that the engine runner
# recognizes as control commands; they are NEVER treated as conversation
# content, so a control instruction can never be mistaken for a research
# question (this is the language-agnostic fix for the "proceed"/"report"
# free-text control words leaking into the engine as a topic).
CONTROL_SENTINEL_CONTINUE = "__COSTORM_CONTROL__:continue"
CONTROL_SENTINEL_REPORT = "__COSTORM_CONTROL__:report"

def _is_control_input(text: str) -> bool:
    """True only for protocol control tokens (or blank input).

    Control intent now travels exclusively through the explicit control
    sentinels emitted by ``_resolve_input_payload`` for the UI Continue/Report
    actions. Natural-language input — in ANY language — is treated as genuine
    human feedback and is never reclassified as a control command. This keeps
    the runner fully language-agnostic (e.g. a user literally typing the word
    "report" or "继续" is real feedback, not a hidden action).
    """
    normalized = str(text or "").strip()
    if not normalized:
        return True
    return normalized in {CONTROL_SENTINEL_CONTINUE, CONTROL_SENTINEL_REPORT}

def _resolve_input_payload(req: InputRequest) -> str:
    """Resolve the InputRequest into the exact line to write to the engine stdin.

    - An explicit `action` ("continue"/"report") maps to a dedicated control
      sentinel so the control intent never travels through the free-text
      conversation channel.
    - Otherwise the (free-text) `text` is used verbatim as genuine human
      feedback, in whatever natural language the user typed. No natural-language
      word is ever reinterpreted as a control command (language-agnostic).
    """
    action = str(getattr(req, "action", None) or "").strip().lower()
    if action == "continue":
        return CONTROL_SENTINEL_CONTINUE
    if action == "report":
        return CONTROL_SENTINEL_REPORT

    return (req.text or "").strip()

@app.post("/input/{run_id}")
async def send_input(run_id: str, req: InputRequest):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run_id not found")
    text = _resolve_input_payload(req)
    if not text:
        raise HTTPException(status_code=400, detail="text or action is required")
    is_report_action = text == CONTROL_SENTINEL_REPORT
    proc = run.get("proc")
    if not proc or proc.poll() is not None:
        if is_report_action:
            return {"ok": True, "inactive": True}
        raise HTTPException(status_code=400, detail="run is not active")
    try:
        proc.stdin.write(text + "\n")
        proc.stdin.flush()
        run["waiting_for_input"] = False
        run["pending_prompt"] = None
        run["pending_kind"] = None

        # Eagerly record meaningful human feedback in the live conversation so
        # closing the session before the next system turn does not lose the
        # human turn. Control actions/words are not surfaced as conversation
        # entries.
        if not _is_control_input(text):
            with RUNS_LOCK:
                conversation = run.setdefault("conversation", [])
                should_append = True
                if conversation:
                    last_item = conversation[-1]
                    last_role = str(last_item.get("role") or "").strip()
                    last_utterance = str(last_item.get("utterance") or "").strip()
                    if last_role.lower() in {"you", "user"} and (
                        text == last_utterance
                        or text.startswith(last_utterance)
                        or last_utterance.startswith(text)
                    ):
                        if len(text) > len(last_utterance):
                            conversation[-1] = {"role": "You", "utterance": text}
                        should_append = False
                if should_append:
                    conversation.append({"role": "You", "utterance": text})
                if len(conversation) > 200:
                    run["conversation"] = conversation[-200:]
            await asyncio.to_thread(_persist_live_conversation, run)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"ok": True}


@app.post("/stop/{run_id}")
async def stop_run(run_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run_id not found")
    proc = run.get("proc")
    run["proc"] = None
    await asyncio.to_thread(_terminate_process, proc)
    run["status"] = "stopped"
    # Persist the in-memory conversation so reopening the session restores the
    # full thread, including any pending human feedback that has not yet been
    # answered by a system turn.
    try:
        await asyncio.to_thread(_persist_live_conversation, run)
    except Exception:
        pass
    return {"ok": True}


@app.post("/retriever/{run_id}/switch")
async def switch_retriever(run_id: str, req: SwitchRetrieverRequest, background_tasks: BackgroundTasks):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run_id not found")

    desired_raw = str(req.retriever or "").strip()
    if not desired_raw:
        raise HTTPException(status_code=400, detail="retriever is required")

    desired_effective = desired_raw
    current_effective = str(run.get("effective_retriever") or "")
    if desired_effective == current_effective:
        return {
            "ok": True,
            "switched": False,
            "effective_retriever": current_effective,
            "message": "Retriever is already active.",
        }

    if _normalize_mode_label(run.get("mode")) == "Storm":
        raise HTTPException(status_code=409, detail="Retriever switching is not available in Storm mode.")
    if str(run.get("status") or "").lower() not in {"running", "queued"}:
        raise HTTPException(status_code=409, detail="run is not active")

    if not run.get("waiting_for_input") or run.get("pending_kind") == "topic":
        raise HTTPException(
            status_code=409,
            detail="Retriever can only be switched while waiting for your next turn.",
        )

    resolved_output_dir = run["resolved_output_dir"]
    output_dir = run["output_dir"]
    topic = run.get("topic") or ""
    writing_purpose = str(run.get("writing_purpose") or "").strip()
    resume_instance_path = os.path.join(resolved_output_dir, "instance_dump.json")
    if not os.path.exists(resume_instance_path):
        raise HTTPException(
            status_code=409,
            detail="Current session state is not ready for retriever switch (instance_dump.json missing).",
        )

    old_proc = run.get("proc")
    run["proc"] = None
    await asyncio.to_thread(_terminate_process, old_proc)

    run["status"] = "queued"
    run["exit_code"] = None
    run["soft_recovered_crash"] = False
    run["waiting_for_input"] = False
    run["pending_prompt"] = None
    run["pending_kind"] = None
    run["pending_role"] = None
    run["retriever"] = desired_raw
    run["effective_retriever"] = desired_effective
    run.setdefault("logs", []).append(
        f"SYSTEM: Switching retriever from '{current_effective or 'unknown'}' to '{desired_effective}'.\n"
    )

    background_tasks.add_task(
        _run_process,
        run_id,
        topic,
        desired_effective,
        output_dir,
        resolved_output_dir,
        resume_instance_path,
        _normalize_mode_label(run.get("mode")),
        run.get("style_id") or "wikipedia",
        writing_purpose,
    )
    return {"ok": True, "switched": True, "effective_retriever": desired_effective}


@app.get("/report/{run_id}")
async def report(run_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run_id not found")
    report_path = os.path.join(run["resolved_output_dir"], "report.md")
    report_text = await asyncio.to_thread(_read_text, report_path)
    return {"report": report_text or ""}

@app.post("/report/{run_id}/refresh")
async def report_refresh(run_id: str):
    """Regenerate the report on demand so it reflects the latest conversation.

    When the run is active and waiting for the user's next turn, this signals
    the co-storm subprocess (via the report control sentinel) to recompile the
    report from the current knowledge base — picking up sections whose nodes
    were marked dirty by new information. Falls back to returning the on-disk
    report when the run is not active.
    """
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run_id not found")
    report_path = os.path.join(run["resolved_output_dir"], "report.md")

    proc = run.get("proc")
    can_signal = (
        proc is not None
        and proc.poll() is None
        and run.get("waiting_for_input")
        and run.get("pending_kind") != "topic"
    )
    refreshed = False
    if can_signal:
        try:
            proc.stdin.write(CONTROL_SENTINEL_REPORT + "\n")
            proc.stdin.flush()
            refreshed = True
            # Give the subprocess a brief window to recompile and write the file
            # before we read it back. The frontend may also re-poll /report.
            for _ in range(60):
                await asyncio.sleep(0.5)
                if proc.poll() is not None or run.get("waiting_for_input"):
                    break
        except Exception:
            refreshed = False

    report_text = await asyncio.to_thread(_read_text, report_path)
    return {"report": report_text or "", "refreshed": refreshed}


def _write_report_override(resolved_output_dir: str, report_path: str, report_text: str) -> None:
    os.makedirs(resolved_output_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

@app.post("/report/{run_id}/override")
async def report_override(run_id: str, req: ReportOverrideRequest):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run_id not found")
    report_text = str(req.report or "").strip()
    if not report_text:
        raise HTTPException(status_code=400, detail="report is required")
    report_path = os.path.join(run["resolved_output_dir"], "report.md")
    await asyncio.to_thread(_write_report_override, run["resolved_output_dir"], report_path, report_text)
    return {"ok": True}


@app.get("/instance_dump/{run_id}")
async def instance_dump(run_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run_id not found")
    instance_path = os.path.join(run["resolved_output_dir"], "instance_dump.json")
    data = await asyncio.to_thread(_read_json, instance_path)
    return data or {}


def _archive_active_run_inplace(run: Dict) -> Optional[str]:
    """Update meta.json + save conversation.json in-place for the active run's library folder.
    Returns the library_item_id on success, or None if the run does not have a valid folder yet."""
    item_id = run.get("library_item_id")
    run_resolved = run.get("resolved_output_dir") or ""
    if not item_id or not os.path.isdir(run_resolved):
        return None
    run_conversation = run.get("conversation") or []
    conversation_to_save = _sanitize_conversation_for_ui(
        [
            {
                "role": str(turn.get("role") or "").strip(),
                "utterance": str(turn.get("utterance") or "").strip(),
            }
            for turn in run_conversation
            if isinstance(turn, dict)
            and str(turn.get("role") or "").strip()
            and str(turn.get("utterance") or "").strip()
        ]
    )
    if not conversation_to_save:
        instance_data = _read_json(os.path.join(run_resolved, "instance_dump.json")) or {}
        conversation_to_save = _sanitize_conversation_for_ui(
            _conversation_from_instance_dump(instance_data)
        )
    if conversation_to_save:
        with open(os.path.join(run_resolved, "conversation.json"), "w", encoding="utf-8") as f:
            json.dump(conversation_to_save, f, indent=2)
    meta_path = os.path.join(run_resolved, "meta.json")
    meta = _read_json(meta_path) or {}
    meta["last_saved_at"] = _est_now_string()
    meta["last_saved_epoch"] = time.time()
    meta["status"] = "completed"
    meta["mode"] = _normalize_mode_label(meta.get("mode") or run.get("mode"))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return item_id

@app.post("/archive")
async def archive(req: ArchiveRequest):
    resolved_output_dir = _resolve_output_dir(req.output_dir)

    # With per-run library folders, files are already in the library.
    # Just update meta.json and save conversation.json for the active run.
    if req.run_id:
        run = RUNS.get(req.run_id)
        if run:
            item_id = await asyncio.to_thread(_archive_active_run_inplace, run)
            if item_id:
                return {"archived": True, "library_item_id": item_id}

    # Legacy fallback: archive from shared output dir (for backward compat)
    archived = await asyncio.to_thread(
        _archive_current_run, resolved_output_dir, None, None
    )
    return {"archived": archived}


@app.get("/library")
async def library(output_dir: str = "../Data"):
    resolved_output_dir = _resolve_output_dir(output_dir)
    items = await asyncio.to_thread(_list_library_items_cached, resolved_output_dir)
    return {"items": items}


def _prepare_open_session_payload(item_path: str):
    """Heavy filesystem work for /library/{item_id}/open_session, run off the event loop.
    Returns (instance_dump_data, conversation, resume_wait_state, topic_from_dump_or_meta_or_report,
    meta_after_update_dict).
    """
    instance_path = os.path.join(item_path, "instance_dump.json")
    report_path = os.path.join(item_path, "report.md")
    instance_dump_data = _read_json(instance_path) or {}
    conversation = _read_library_conversation(item_path)
    resume_wait_state = _build_resume_wait_state(conversation, instance_dump_data)
    runner_argument = instance_dump_data.get("runner_argument") or {}
    topic = str(runner_argument.get("topic") or "").strip()
    if not topic:
        meta_initial = _read_json(os.path.join(item_path, "meta.json")) or {}
        topic = str(meta_initial.get("topic") or "").strip()
    if not topic:
        report_text = _read_text(report_path) or ""
        topic = _first_heading_title(report_text) or os.path.basename(item_path)

    meta_path = os.path.join(item_path, "meta.json")
    meta = _read_json(meta_path) or {}
    meta["last_saved_at"] = _est_now_string()
    meta["last_saved_epoch"] = time.time()
    meta["status"] = "running"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return instance_dump_data, conversation, resume_wait_state, topic, meta

@app.post("/library/{item_id}/open_session")
async def library_open_session(
    item_id: str,
    background_tasks: BackgroundTasks,
    output_dir: str = "../Data",
    retriever: str = "websearch",
):
    resolved_base_dir = _resolve_output_dir(output_dir)
    item_path = _library_item_path(resolved_base_dir, item_id)
    instance_path = os.path.join(item_path, "instance_dump.json")
    if not os.path.exists(instance_path):
        raise HTTPException(
            status_code=400,
            detail="This saved report cannot resume a session because instance_dump.json is missing.",
        )

    (
        instance_dump_data,
        conversation,
        resume_wait_state,
        topic,
        meta,
    ) = await asyncio.to_thread(_prepare_open_session_payload, item_path)

    # Reuse the existing library folder — no new folder, no copying.
    resume_instance_path = instance_path

    moderator_prompt = None
    for turn in reversed(conversation):
        role = str(turn.get("role") or "").strip().lower()
        if "moderator" in role:
            moderator_prompt = str(turn.get("utterance") or "").strip()
            break

    run_id = str(uuid.uuid4())
    effective_retriever = (retriever or "").strip()
    per_run_output_dir = os.path.relpath(item_path, _script_dir())

    item_mode = _normalize_mode_label((meta or {}).get("mode"))
    if item_mode == "Storm":
        raise HTTPException(status_code=409, detail="Storm articles are not resumable interactive sessions.")
    writing_purpose = str(
        (instance_dump_data.get("runner_argument") or {}).get("writing_purpose")
        or (meta or {}).get("writing_purpose")
        or ""
    ).strip()

    RUNS[run_id] = {
        "status": "queued",
        "logs": [],
        "proc": None,
        "output_dir": per_run_output_dir,
        "resolved_output_dir": item_path,
        "resolved_base_dir": resolved_base_dir,
        "run_log_path": None,
        "report_baseline_mtime": 0,
        "waiting_for_input": True,
        "pending_prompt": resume_wait_state.get("pending_prompt"),
        "pending_kind": resume_wait_state.get("pending_kind") or "utterance",
        "active_section": resume_wait_state.get("active_section"),
        "pending_role": resume_wait_state.get("pending_role"),
        "last_prompt": None,
        "conversation": conversation,
        "moderator_prompt": moderator_prompt,
        "progress_step": 5 if conversation else 1,
        "topic_sent": True,
        "exit_code": None,
        "started_at": time.time(),
        "topic": topic,
        "retriever": retriever,
        "effective_retriever": effective_retriever,
        "mode": item_mode,
        "library_item_id": item_id,
        "resume_instance_path": resume_instance_path,
        "style_id": str(((meta or {}).get("style") or {}).get("id") or "wikipedia"),
        "writing_purpose": writing_purpose,
    }
    background_tasks.add_task(
        _run_process,
        run_id,
        topic,
        effective_retriever,
        per_run_output_dir,
        item_path,
        resume_instance_path,
        item_mode,
        str(((meta or {}).get("style") or {}).get("id") or "wikipedia"),
        writing_purpose,
    )
    return {"run_id": run_id, "topic": topic, "library_item_id": item_id, "mode": item_mode}


@app.get("/library/{item_id}/report")
async def library_report(item_id: str, output_dir: str = "../Data"):
    resolved_output_dir = _resolve_output_dir(output_dir)
    item_path = _library_item_path(resolved_output_dir, item_id)
    report_text = await asyncio.to_thread(_read_text, os.path.join(item_path, "report.md"))
    return {"report": report_text or ""}


@app.get("/library/{item_id}/instance_dump")
async def library_instance_dump(item_id: str, output_dir: str = "../Data"):
    resolved_output_dir = _resolve_output_dir(output_dir)
    item_path = _library_item_path(resolved_output_dir, item_id)
    data = await asyncio.to_thread(_read_json, os.path.join(item_path, "instance_dump.json"))
    return data or {}


@app.get("/library/{item_id}/pdf")
async def library_pdf(item_id: str, output_dir: str = "../Data"):
    resolved_output_dir = _resolve_output_dir(output_dir)
    item_path = _library_item_path(resolved_output_dir, item_id)
    report_text = await asyncio.to_thread(_read_text, os.path.join(item_path, "report.md"))
    report_text = report_text or ""
    pdf_bytes = await asyncio.to_thread(_simple_pdf_bytes, report_text)
    headers = {
        "Content-Disposition": f"attachment; filename={item_id}.pdf"
    }
    return Response(pdf_bytes, media_type="application/pdf", headers=headers)

@app.get("/library/{item_id}/storm_history")
async def library_storm_history(item_id: str, output_dir: str = "../Data"):
    resolved_output_dir = _resolve_output_dir(output_dir)
    item_path = _library_item_path(resolved_output_dir, item_id)
    meta = await asyncio.to_thread(_read_json, os.path.join(item_path, "meta.json"))
    item_mode = _normalize_mode_label((meta or {}).get("mode"))
    if item_mode != "Storm":
        return {"items": []}
    items = await asyncio.to_thread(_read_storm_history, item_path)
    return {"items": items}


@app.get("/storm_history/{run_id}")
async def storm_history(run_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run_id not found")
    run_mode = _normalize_mode_label(run.get("mode"))
    if run_mode != "Storm":
        return {"items": []}
    run_output_dir = run.get("resolved_output_dir") or ""
    if not run_output_dir or not os.path.isdir(run_output_dir):
        return {"items": []}
    items = await asyncio.to_thread(_read_storm_history, run_output_dir)
    return {"items": items}


@app.post("/library/{item_id}/rename")
async def library_rename(item_id: str, req: RenameRequest, output_dir: str = "../Data"):
    resolved_output_dir = _resolve_output_dir(output_dir)
    item_path = _library_item_path(resolved_output_dir, item_id)
    if not req.topic:
        raise HTTPException(status_code=400, detail="topic is required")
    meta_path = os.path.join(item_path, "meta.json")
    meta = _read_json(meta_path) or {}
    meta["topic"] = req.topic
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    ts = meta.get("archived_at") or time.strftime("%Y%m%d_%H%M%S")
    dest_dir = os.path.join(_library_dir(resolved_output_dir), f"{ts}_{_safe_slug(req.topic)}")
    if os.path.abspath(dest_dir) != os.path.abspath(item_path):
        if not os.path.exists(dest_dir):
            shutil.move(item_path, dest_dir)
            item_path = dest_dir
    _invalidate_library_cache(resolved_output_dir)
    return {"ok": True, "id": os.path.basename(item_path)}


@app.delete("/library/{item_id}")
async def library_delete(item_id: str, output_dir: str = "../Data"):
    resolved_output_dir = _resolve_output_dir(output_dir)
    item_path = _library_item_path(resolved_output_dir, item_id)
    with RUNS_LOCK:
        active_run_ids = [
            rid
            for rid, run in RUNS.items()
            if str(run.get("library_item_id") or "") == item_id
            and str(run.get("status") or "").lower() in {"queued", "running"}
        ]
    if active_run_ids:
        raise HTTPException(
            status_code=409,
            detail=(
                "Cannot delete this saved topic while its resumed session is active. "
                "Stop the active session or start a new session, then delete it."
            ),
        )
    try:
        await asyncio.to_thread(_delete_tree_with_retries, item_path)
    except PermissionError as exc:
        raise HTTPException(
            status_code=423,
            detail=(
                f"{exc}. The folder is currently locked (for example by OneDrive sync or another process). "
                "Close apps using it and retry."
            ),
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    _invalidate_library_cache(resolved_output_dir)
    return {"ok": True}


@app.get("/styles")
def list_prompt_styles():
    """Return the list of installed prompt styles for the UI dropdown."""
    try:
        from knowledge_storm import prompt_styles as _prompt_styles
        return {"styles": _prompt_styles.list_styles()}
    except Exception as exc:
        # Never block the UI if YAMLs are misconfigured; surface error inline.
        return {"styles": [], "error": str(exc)}

@app.get("/health")
def health():
    return {"status": "ok"}


async def _stale_run_reaper_loop():
    """Periodically drop terminated runs from RUNS that have been idle too long."""
    while True:
        try:
            await asyncio.sleep(_REAPER_INTERVAL_SEC)
            now = time.time()
            terminal = {"finished", "failed", "stopped"}
            stale_ids: List[str] = []
            with RUNS_LOCK:
                for rid, run in list(RUNS.items()):
                    status_lower = str(run.get("status") or "").lower()
                    if status_lower not in terminal:
                        continue
                    if run.get("proc") is not None:
                        continue
                    started_at = float(run.get("started_at") or 0)
                    if started_at and (now - started_at) < _STALE_RUN_TTL_SEC:
                        continue
                    stale_ids.append(rid)
                for rid in stale_ids:
                    RUNS.pop(rid, None)
        except asyncio.CancelledError:
            return
        except Exception:
            continue


@app.on_event("startup")
async def _on_startup():
    # Raise default anyio threadpool size so blocking endpoints offloaded via
    # asyncio.to_thread / run_in_threadpool don't starve under polling load.
    try:
        import anyio
        limiter = anyio.to_thread.current_default_thread_limiter()
        try:
            target = int(os.getenv("ANYIO_THREADPOOL_TOKENS", "200"))
        except Exception:
            target = 200
        if limiter.total_tokens < target:
            limiter.total_tokens = target
    except Exception:
        pass
    app.state._reaper_task = asyncio.create_task(_stale_run_reaper_loop())


@app.on_event("shutdown")
async def _on_shutdown():
    task = getattr(app.state, "_reaper_task", None)
    if task is not None:
        task.cancel()
        try:
            await task
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port, reload=False)
