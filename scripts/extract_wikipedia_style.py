"""One-shot extractor that builds knowledge_storm/prompt_styles/wikipedia.yaml
from the docstrings of the existing dspy.Signature classes.

Run from the repo root:
    python scripts/extract_wikipedia_style.py
"""
from __future__ import annotations

import os
import sys
import textwrap

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# STORM signatures
from knowledge_storm.storm_wiki.modules.outline_generation import (  # noqa: E402
    WritePageOutline as SW_WritePageOutline,
    WritePageOutlineFromConv as SW_WritePageOutlineFromConv,
)
from knowledge_storm.storm_wiki.modules.persona_generator import (  # noqa: E402
    FindRelatedTopic as SW_FindRelatedTopic,
    GenPersona as SW_GenPersona,
)
from knowledge_storm.storm_wiki.modules.knowledge_curation import (  # noqa: E402
    AskQuestion as SW_AskQuestion,
    AskQuestionWithPersona as SW_AskQuestionWithPersona,
    QuestionToQuery as SW_QuestionToQuery,
    AnswerQuestion as SW_AnswerQuestion,
)
from knowledge_storm.storm_wiki.modules.article_generation import (  # noqa: E402
    WriteSection as SW_WriteSection,
)
from knowledge_storm.storm_wiki.modules.article_polish import (  # noqa: E402
    WriteLeadSection as SW_WriteLeadSection,
    PolishPage as SW_PolishPage,
)

# Co-STORM signatures
from knowledge_storm.collaborative_storm.modules.article_generation import (  # noqa: E402
    WriteSection as CS_WriteSection,
)
from knowledge_storm.collaborative_storm.modules.expert_generation import (  # noqa: E402
    GenerateExpertGeneral as CS_GenerateExpertGeneral,
    GenerateExpertWithFocus as CS_GenerateExpertWithFocus,
)
from knowledge_storm.collaborative_storm.modules.costorm_expert_utterance_generator import (  # noqa: E402
    GenExpertActionPlanning as CS_GenExpertActionPlanning,
)
from knowledge_storm.collaborative_storm.modules.grounded_question_answering import (  # noqa: E402
    QuestionToQuery as CS_QuestionToQuery,
    AnswerQuestion as CS_AnswerQuestion,
)
from knowledge_storm.collaborative_storm.modules.grounded_question_generation import (  # noqa: E402
    KnowledgeBaseSummmary as CS_KBSummmary,
    ConvertUtteranceStyle as CS_ConvertUtteranceStyle,
    GroundedQuestionGeneration as CS_GroundedQuestionGeneration,
)
from knowledge_storm.collaborative_storm.modules.information_insertion_module import (  # noqa: E402
    InsertInformation as CS_InsertInformation,
    InsertInformationCandidateChoice as CS_InsertInformationCandidateChoice,
    ExpandSection as CS_ExpandSection,
)
from knowledge_storm.collaborative_storm.modules.warmstart_hierarchical_chat import (  # noqa: E402
    WarmStartModerator as CS_WarmStartModerator,
    SectionToConvTranscript as CS_SectionToConvTranscript,
    GenerateWarmStartOutline as CS_GenerateWarmStartOutline,
)


def doc(cls) -> str:
    s = cls.__doc__ or ""
    # textwrap.dedent normalises leading indentation, then strip leading/trailing
    # blank lines. Trailing newline is preserved by yaml block scalar style.
    return textwrap.dedent(s).strip("\n")


PROMPT_MAP = {
    # STORM
    "storm_wiki.outline_generation.WritePageOutline": doc(SW_WritePageOutline),
    "storm_wiki.outline_generation.WritePageOutlineFromConv": doc(
        SW_WritePageOutlineFromConv
    ),
    "storm_wiki.persona_generator.FindRelatedTopic": doc(SW_FindRelatedTopic),
    "storm_wiki.persona_generator.GenPersona": doc(SW_GenPersona),
    "storm_wiki.knowledge_curation.AskQuestion": doc(SW_AskQuestion),
    "storm_wiki.knowledge_curation.AskQuestionWithPersona": doc(
        SW_AskQuestionWithPersona
    ),
    "storm_wiki.knowledge_curation.QuestionToQuery": doc(SW_QuestionToQuery),
    "storm_wiki.knowledge_curation.AnswerQuestion": doc(SW_AnswerQuestion),
    "storm_wiki.article_generation.WriteSection": doc(SW_WriteSection),
    "storm_wiki.article_polish.WriteLeadSection": doc(SW_WriteLeadSection),
    "storm_wiki.article_polish.PolishPage": doc(SW_PolishPage),
    # Co-STORM
    "collaborative_storm.article_generation.WriteSection": doc(CS_WriteSection),
    "collaborative_storm.expert_generation.GenerateExpertGeneral": doc(
        CS_GenerateExpertGeneral
    ),
    "collaborative_storm.expert_generation.GenerateExpertWithFocus": doc(
        CS_GenerateExpertWithFocus
    ),
    "collaborative_storm.costorm_expert_utterance_generator.GenExpertActionPlanning": doc(
        CS_GenExpertActionPlanning
    ),
    "collaborative_storm.grounded_question_answering.QuestionToQuery": doc(
        CS_QuestionToQuery
    ),
    "collaborative_storm.grounded_question_answering.AnswerQuestion": doc(
        CS_AnswerQuestion
    ),
    "collaborative_storm.grounded_question_generation.KnowledgeBaseSummmary": doc(
        CS_KBSummmary
    ),
    "collaborative_storm.grounded_question_generation.ConvertUtteranceStyle": doc(
        CS_ConvertUtteranceStyle
    ),
    "collaborative_storm.grounded_question_generation.GroundedQuestionGeneration": doc(
        CS_GroundedQuestionGeneration
    ),
    "collaborative_storm.information_insertion_module.InsertInformation": doc(
        CS_InsertInformation
    ),
    "collaborative_storm.information_insertion_module.InsertInformationCandidateChoice": doc(
        CS_InsertInformationCandidateChoice
    ),
    "collaborative_storm.information_insertion_module.ExpandSection": doc(
        CS_ExpandSection
    ),
    "collaborative_storm.warmstart_hierarchical_chat.WarmStartModerator": doc(
        CS_WarmStartModerator
    ),
    "collaborative_storm.warmstart_hierarchical_chat.SectionToConvTranscript": doc(
        CS_SectionToConvTranscript
    ),
    "collaborative_storm.warmstart_hierarchical_chat.GenerateWarmStartOutline": doc(
        CS_GenerateWarmStartOutline
    ),
}


STYLE_DOC = {
    "meta": {
        "id": "wikipedia",
        "display_name": "Wikipedia",
        "description": (
            "Default freeform Wikipedia-style article. STORM and Co-STORM "
            "dynamically construct the outline from the multi-perspective "
            "conversation. This style mirrors the historical in-code prompts."
        ),
        "version": 1,
    },
    "outline": {
        "style": "freeform",
        "scaffold": None,
        "allow_dynamic_modification": True,
        "human_intervention_policy": {
            "prefer": "add_subsection",
            "allow_scaffold_mutation": True,
        },
    },
    "discussion": {
        "costorm_warmup_scope": "per_section",
        "costorm_roundtable_scope": "full_outline",
        "storm_question_scope": "full_outline",
        "section_iteration_order": "sequential",
    },
    "polish": {
        "write_lead_section": True,
        "run_dedup_polish": True,
    },
    "writing": {
        "storm_section_word_target": [300, 450],
        "costorm_section_word_target": [650, 1100],
        "citation_style": "inline_bracketed",
        "include_references_section": False,
    },
    "rich_content": {
        "latex_inline": True,
        "latex_block": True,
        "chemistry": True,
        "tables": True,
        "mermaid": {
            "enabled": True,
            "require_caption": True,
            "no_linear_chains": True,
        },
        "code_blocks": True,
    },
    "prompts": PROMPT_MAP,
}


# Force block (literal) scalar style for multi-line prompt strings to keep YAML readable.
class _LiteralStr(str):
    pass


def _literal_str_representer(dumper, data):
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")


yaml.add_representer(_LiteralStr, _literal_str_representer, Dumper=yaml.SafeDumper)


def _convert(node):
    if isinstance(node, dict):
        return {k: _convert(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_convert(x) for x in node]
    if isinstance(node, str) and ("\n" in node or len(node) > 80):
        return _LiteralStr(node)
    return node


out_path = os.path.join(
    REPO_ROOT, "knowledge_storm", "prompt_styles", "wikipedia.yaml"
)

with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(
        "# Auto-generated by scripts/extract_wikipedia_style.py.\n"
        "# Default style for STORM and Co-STORM. Behaviour matches the\n"
        "# historical in-code prompts so existing runs are unchanged.\n\n"
    )
    yaml.safe_dump(
        _convert(STYLE_DOC),
        fh,
        sort_keys=False,
        allow_unicode=True,
        width=10_000,  # don't wrap long single-line strings
    )

print(f"Wrote {out_path}")