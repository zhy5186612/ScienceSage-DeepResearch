"""Apply a Style's prompt overrides to live dspy.Signature classes.

dspy reads each ``Signature`` subclass's ``__doc__`` to build the prompt
instructions. By overwriting ``__doc__`` once at style activation, every
``dspy.Predict`` / ``dspy.ChainOfThought`` instance built from that
Signature picks up the style's prompt automatically — no per-call-site
plumbing required.

This module also caches the original docstrings so styles can be swapped
deterministically (load wikipedia → activate → load JTBD → activate →
swap back to wikipedia and the original prompts return).
"""

from __future__ import annotations

import importlib
import logging
from typing import Dict, Optional, Tuple

from . import Style

_logger = logging.getLogger(__name__)

# Map of dotted prompt key → (module path, signature class name).
# Mirrors the keys used by knowledge_storm/prompt_styles/wikipedia.yaml.
_KEY_TO_SIG: Dict[str, Tuple[str, str]] = {
    # --- STORM ---
    "storm_wiki.outline_generation.WritePageOutline": (
        "knowledge_storm.storm_wiki.modules.outline_generation",
        "WritePageOutline",
    ),
    "storm_wiki.outline_generation.WritePageOutlineFromConv": (
        "knowledge_storm.storm_wiki.modules.outline_generation",
        "WritePageOutlineFromConv",
    ),
    "storm_wiki.persona_generator.FindRelatedTopic": (
        "knowledge_storm.storm_wiki.modules.persona_generator",
        "FindRelatedTopic",
    ),
    "storm_wiki.persona_generator.GenPersona": (
        "knowledge_storm.storm_wiki.modules.persona_generator",
        "GenPersona",
    ),
    "storm_wiki.knowledge_curation.AskQuestion": (
        "knowledge_storm.storm_wiki.modules.knowledge_curation",
        "AskQuestion",
    ),
    "storm_wiki.knowledge_curation.AskQuestionWithPersona": (
        "knowledge_storm.storm_wiki.modules.knowledge_curation",
        "AskQuestionWithPersona",
    ),
    "storm_wiki.knowledge_curation.QuestionToQuery": (
        "knowledge_storm.storm_wiki.modules.knowledge_curation",
        "QuestionToQuery",
    ),
    "storm_wiki.knowledge_curation.AnswerQuestion": (
        "knowledge_storm.storm_wiki.modules.knowledge_curation",
        "AnswerQuestion",
    ),
    "storm_wiki.article_generation.WriteSection": (
        "knowledge_storm.storm_wiki.modules.article_generation",
        "WriteSection",
    ),
    "storm_wiki.article_polish.WriteLeadSection": (
        "knowledge_storm.storm_wiki.modules.article_polish",
        "WriteLeadSection",
    ),
    "storm_wiki.article_polish.PolishPage": (
        "knowledge_storm.storm_wiki.modules.article_polish",
        "PolishPage",
    ),
    # --- Co-STORM ---
    "collaborative_storm.article_generation.WriteSection": (
        "knowledge_storm.collaborative_storm.modules.article_generation",
        "WriteSection",
    ),
    "collaborative_storm.expert_generation.GenerateExpertGeneral": (
        "knowledge_storm.collaborative_storm.modules.expert_generation",
        "GenerateExpertGeneral",
    ),
    "collaborative_storm.expert_generation.GenerateExpertWithFocus": (
        "knowledge_storm.collaborative_storm.modules.expert_generation",
        "GenerateExpertWithFocus",
    ),
    "collaborative_storm.costorm_expert_utterance_generator.GenExpertActionPlanning": (
        "knowledge_storm.collaborative_storm.modules.costorm_expert_utterance_generator",
        "GenExpertActionPlanning",
    ),
    "collaborative_storm.grounded_question_answering.QuestionToQuery": (
        "knowledge_storm.collaborative_storm.modules.grounded_question_answering",
        "QuestionToQuery",
    ),
    "collaborative_storm.grounded_question_answering.AnswerQuestion": (
        "knowledge_storm.collaborative_storm.modules.grounded_question_answering",
        "AnswerQuestion",
    ),
    "collaborative_storm.grounded_question_generation.KnowledgeBaseSummmary": (
        "knowledge_storm.collaborative_storm.modules.grounded_question_generation",
        "KnowledgeBaseSummmary",
    ),
    "collaborative_storm.grounded_question_generation.ConvertUtteranceStyle": (
        "knowledge_storm.collaborative_storm.modules.grounded_question_generation",
        "ConvertUtteranceStyle",
    ),
    "collaborative_storm.grounded_question_generation.GroundedQuestionGeneration": (
        "knowledge_storm.collaborative_storm.modules.grounded_question_generation",
        "GroundedQuestionGeneration",
    ),
    "collaborative_storm.information_insertion_module.InsertInformation": (
        "knowledge_storm.collaborative_storm.modules.information_insertion_module",
        "InsertInformation",
    ),
    "collaborative_storm.information_insertion_module.InsertInformationCandidateChoice": (
        "knowledge_storm.collaborative_storm.modules.information_insertion_module",
        "InsertInformationCandidateChoice",
    ),
    "collaborative_storm.information_insertion_module.ExpandSection": (
        "knowledge_storm.collaborative_storm.modules.information_insertion_module",
        "ExpandSection",
    ),
    "collaborative_storm.warmstart_hierarchical_chat.WarmStartModerator": (
        "knowledge_storm.collaborative_storm.modules.warmstart_hierarchical_chat",
        "WarmStartModerator",
    ),
    "collaborative_storm.warmstart_hierarchical_chat.SectionToConvTranscript": (
        "knowledge_storm.collaborative_storm.modules.warmstart_hierarchical_chat",
        "SectionToConvTranscript",
    ),
    "collaborative_storm.warmstart_hierarchical_chat.GenerateWarmStartOutline": (
        "knowledge_storm.collaborative_storm.modules.warmstart_hierarchical_chat",
        "GenerateWarmStartOutline",
    ),
}

# Cache of original __doc__ values, keyed by dotted prompt key. Populated
# the first time we resolve a Signature so we can always restore baselines.
_ORIGINAL_DOCS: Dict[str, Optional[str]] = {}


def _resolve_signature(key: str):
    module_path, cls_name = _KEY_TO_SIG[key]
    try:
        module = importlib.import_module(module_path)
    except Exception as exc:  # pragma: no cover
        _logger.warning(
            "prompt_styles: cannot import %s for key %s: %s", module_path, key, exc
        )
        return None
    return getattr(module, cls_name, None)


def apply_style(style: Style) -> None:
    """Overwrite the live ``__doc__`` of every Signature referenced by ``style``.

    Signatures the style does not override are reset to their original
    docstring so style-swapping is deterministic.
    """
    for key, (mod_path, cls_name) in _KEY_TO_SIG.items():
        cls = _resolve_signature(key)
        if cls is None:
            continue
        if key not in _ORIGINAL_DOCS:
            _ORIGINAL_DOCS[key] = cls.__doc__

        if style.has_prompt(key):
            new_doc = style.prompt(key) or ""
            try:
                cls.__doc__ = new_doc
            except (AttributeError, TypeError):  # pragma: no cover
                _logger.warning(
                    "prompt_styles: failed to set __doc__ on %s.%s",
                    mod_path,
                    cls_name,
                )
        else:
            # Style omits this prompt → restore original.
            cls.__doc__ = _ORIGINAL_DOCS[key]


def reset_to_baseline() -> None:
    """Restore every Signature's original docstring (used in tests)."""
    for key, original in _ORIGINAL_DOCS.items():
        cls = _resolve_signature(key)
        if cls is not None:
            cls.__doc__ = original