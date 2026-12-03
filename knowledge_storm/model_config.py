"""Central, dependency-free resolution of LLM deployment names per role.

Every LLM role in ScienceSage (STORM, Co-STORM, the multi-KB router, the
OpenAlex query planner and the input-screening model) resolves its Azure
deployment name through :func:`resolve_deployment_name`. Resolution order:

1. the role-specific variable (e.g. ``ROUTER_DEPLOYMENT_NAME``);
2. the global override ``LLM_DEPLOYMENT_OVERRIDE`` (sets every LLM role at
   once, e.g. to ``GPT-61-SOL-2026-09-29`` for an evaluation run);
3. the legacy variables the role used before (e.g. ``DEPLOYMENT_NAME``);
4. the historical hard-coded default.

With none of the new variables set, every role resolves exactly as before, so
production behaviour is unchanged. Embedding deployments are NOT covered here.

Note: the backend scripts call ``load_dotenv(..., override=True)``, so for keys
that are present in ``.env`` the file wins over the shell. The new role and
override variables are not in the shipped ``.env``, so a shell export works.

This module deliberately imports only the standard library so it can be used
(and unit-tested) without dspy / litellm installed.
"""

from __future__ import annotations

import os
import re
from typing import Dict, Optional, Sequence, Tuple

GLOBAL_OVERRIDE_ENV = "LLM_DEPLOYMENT_OVERRIDE"

# role -> (role-specific env var, legacy env fallback chain, hard-coded default)
_ROLES: Dict[str, Tuple[str, Tuple[str, ...], Optional[str]]] = {
    # --- STORM (AutoPilot) ---
    "storm_conv_simulator": ("STORM_CONV_SIMULATOR_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    "storm_question_asker": ("STORM_QUESTION_ASKER_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    "storm_outline_gen": ("STORM_OUTLINE_GEN_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    "storm_article_gen": (
        "STORM_ARTICLE_GEN_DEPLOYMENT_NAME",
        ("DEPLOYMENT_NAME_WRITER", "DEPLOYMENT_NAME"),
        None,
    ),
    "storm_article_polish": (
        "STORM_ARTICLE_POLISH_DEPLOYMENT_NAME",
        ("DEPLOYMENT_NAME_WRITER", "DEPLOYMENT_NAME"),
        None,
    ),
    # --- Co-STORM (CoPilot) ---
    "costorm_question_answering": ("COSTORM_QUESTION_ANSWERING_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    "costorm_discourse_manage": ("COSTORM_DISCOURSE_MANAGE_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    "costorm_utterance_polishing": ("COSTORM_UTTERANCE_POLISHING_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    "costorm_warmstart_outline_gen": ("COSTORM_WARMSTART_OUTLINE_GEN_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    "costorm_question_asking": ("COSTORM_QUESTION_ASKING_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    "costorm_knowledge_base": ("COSTORM_KNOWLEDGE_BASE_DEPLOYMENT_NAME", ("DEPLOYMENT_NAME",), None),
    # --- Auxiliary ---
    "router": ("ROUTER_DEPLOYMENT_NAME", (), "GPT-5-2025-08-07"),
    "openalex_planner": (
        "OPENALEX_PLANNER_DEPLOYMENT_NAME",
        ("DEPLOYMENT_NAME_NANO",),
        "GPT-5-NANO-2025-08-07",
    ),
    "screening": ("SCREENING_DEPLOYMENT_NAME", (), "GPT-52-2025-12-11"),
}


def known_roles() -> Sequence[str]:
    return tuple(_ROLES.keys())


def role_env_var(role: str) -> str:
    return _ROLES[role][0]


def _env(name: str, environ=None) -> str:
    env = os.environ if environ is None else environ
    return str(env.get(name) or "").strip()


def resolve_deployment_name(
    role: str,
    default: Optional[str] = None,
    environ=None,
) -> str:
    """Return the deployment name for ``role`` (without any ``azure/`` prefix).

    ``default`` overrides the role's built-in default (used by callers that
    snapshot a legacy value at import time). Returns ``""`` if nothing is set.
    """
    if role not in _ROLES:
        raise KeyError(f"Unknown LLM role '{role}'. Known roles: {sorted(_ROLES)}")
    role_var, legacy_chain, builtin_default = _ROLES[role]
    value = _env(role_var, environ) or _env(GLOBAL_OVERRIDE_ENV, environ)
    if value:
        return value
    if default is not None and str(default).strip():
        return str(default).strip()
    for name in legacy_chain:
        value = _env(name, environ)
        if value:
            return value
    return builtin_default or ""


def has_explicit_override(role: str, environ=None) -> bool:
    """True when the role-specific or global override variable is set."""
    role_var = _ROLES[role][0]
    return bool(_env(role_var, environ) or _env(GLOBAL_OVERRIDE_ENV, environ))


# GPT-5 and later families (incl. Azure-style squashed names such as
# ``GPT-52-2025-12-11`` or ``GPT-61-SOL-2026-09-29``) and OpenAI o-series models
# are reasoning models: they reject ``temperature`` / ``top_p`` and need
# ``max_completion_tokens`` instead of ``max_tokens``. The ``gpt-5`` substring
# rule matches every name the previous check matched, so this is a superset.
_GPT_REASONING_RE = re.compile(r"gpt-?[5-9]", re.IGNORECASE)
_O_SERIES_RE = re.compile(r"(?:^|[/\s_\-])o[1-9](?:$|[\-_.\s])", re.IGNORECASE)


def is_reasoning_model(model_name: Optional[str]) -> bool:
    name = str(model_name or "").strip()
    if not name:
        return False
    if _GPT_REASONING_RE.search(name):
        return True
    return bool(_O_SERIES_RE.search(name))


__all__ = [
    "GLOBAL_OVERRIDE_ENV",
    "known_roles",
    "role_env_var",
    "resolve_deployment_name",
    "has_explicit_override",
    "is_reasoning_model",
    "genai_headers",
    "llm_provider",
    "resolve_model",
    "structured_output_method",
]


def genai_headers(environ=None) -> Dict[str, str]:
    """Custom headers for the enterprise GenAI gateway (e.g. ``userid``, ``project-name``).

    Read from ``AZURE_CUSTOM_HEADERS`` (a JSON object, as in ``.env``), else from
    ``GENAI_USERID`` / ``GENAI_PROJECT_NAME``. Returns ``{}`` when none are set,
    which is correct for direct OpenAI/Azure endpoints in the public release.
    """
    import json

    raw = _env("AZURE_CUSTOM_HEADERS", environ)
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except ValueError:
            pass
    headers = {"userid": _env("GENAI_USERID", environ), "project-name": _env("GENAI_PROJECT_NAME", environ)}
    return {k: v for k, v in headers.items() if v}


# --- Provider selection ------------------------------------------------------
# OPENAI_API_TYPE=azure (default): enterprise GenAI gateway / Azure OpenAI with
# Azure AD auth (production behaviour, unchanged).
# OPENAI_API_TYPE=openai: the public OpenAI API with OPENAI_API_KEY. Model names
# come from the role variables / LLM_DEPLOYMENT_OVERRIDE, else OPENAI_MODEL,
# else DEFAULT_OPENAI_MODEL (Azure deployment defaults are not valid there).
# LLM_PROVIDER=gemini (or OPENAI_API_TYPE=gemini): Gemini on Vertex AI through the
# enterprise GenAI gateway (see knowledge_storm/gemini_gateway.py). Model names
# come from the role variables / LLM_DEPLOYMENT_OVERRIDE, else GEMINI_MODEL, else
# DEFAULT_GEMINI_MODEL.
DEFAULT_OPENAI_MODEL = "gpt-4o"
DEFAULT_GEMINI_MODEL = "gemini-4-argon"


def llm_provider(environ=None) -> str:
    """One of ``"azure"`` (default), ``"openai"`` or ``"gemini"``."""
    explicit = _env("LLM_PROVIDER", environ).lower()
    if explicit in {"azure", "openai", "gemini"}:
        return explicit
    value = _env("OPENAI_API_TYPE", environ).lower()
    if value in {"openai", "gemini"}:
        return value
    return "azure"


def resolve_model(role: str, default: Optional[str] = None, environ=None) -> str:
    """Provider-aware model name for ``role`` (no ``azure/`` / ``openai/`` prefix)."""
    provider = llm_provider(environ)
    if provider in {"openai", "gemini"}:
        if has_explicit_override(role, environ):
            return resolve_deployment_name(role, environ=environ)
        if provider == "gemini":
            return _env("GEMINI_MODEL", environ) or DEFAULT_GEMINI_MODEL
        return _env("OPENAI_MODEL", environ) or DEFAULT_OPENAI_MODEL
    return resolve_deployment_name(role, default=default, environ=environ)


def structured_output_method(environ=None) -> Optional[str]:
    """``method`` for LangChain ``with_structured_output``.

    Gemini's OpenAI-compatible endpoint supports function calling but not every
    strict JSON-schema feature LangChain emits by default, so function calling is
    used there; ``None`` keeps LangChain's default for the other providers.
    """
    return "function_calling" if llm_provider(environ) == "gemini" else None
