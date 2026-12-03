"""Unit tests for fixed-scaffold enforcement and model-name configuration.

Dependency-light: only the standard library and PyYAML are needed (the
modules under test import neither dspy nor litellm), so these run with the
plain interpreter. Every LLM is a mocked ``llm_fn(prompt) -> str``.
"""

import json
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from knowledge_storm import prompt_styles  # noqa: E402
from knowledge_storm import model_config  # noqa: E402
from knowledge_storm.prompt_styles import scaffold  # noqa: E402

JTBD_TITLES = [
    "I. Executive Summary",
    "II. Category & Market Context",
    "III. Consumer Segments & WHO",
    "IV. Jobs-To-Be-Done",
    "V. Pain Points & Unmet Needs",
    "VI. Competitive Landscape",
    "VII. Strategic Implications",
]


def _read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def _jtbd_spec():
    return scaffold.get_scaffold_spec(prompt_styles.load("JTBDbyConsumer"))


class _RecordingLLM:
    """Mock LLM: records prompts, returns a fixed reply or raises."""

    def __init__(self, reply=None, exc=None):
        self.reply = reply
        self.exc = exc
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.exc is not None:
            raise self.exc
        return self.reply


class ScaffoldSpecTests(unittest.TestCase):
    def test_jtbd_spec_titles_and_summary(self):
        spec = _jtbd_spec()
        self.assertIsNotNone(spec)
        self.assertEqual(spec.titles, JTBD_TITLES)
        self.assertEqual(spec.summary_index, 0)
        self.assertEqual(spec.summary_title, "I. Executive Summary")
        self.assertEqual(spec.body_indices(), list(range(1, 7)))

    def test_wikipedia_has_no_scaffold(self):
        self.assertIsNone(scaffold.get_scaffold_spec(prompt_styles.load("wikipedia")))

    def test_match_index_variants(self):
        spec = _jtbd_spec()
        cases = {
            "IV. Jobs-To-Be-Done": 3,
            "iv. jobs to be done": 3,
            "Jobs-To-Be-Done": 3,
            "Jobs to be Done (JTBD)": 3,
            "**VI. Competitive Landscape**": 5,
            "Consumer Segments": 2,
            "4. Jobs": 3,
            "Executive summary": 0,
            "Overview": 0,
        }
        for title, expected in cases.items():
            self.assertEqual(spec.match_index(title), expected, title)
        for title in ("Market", "Packaging innovation", "History", ""):
            self.assertIsNone(spec.match_index(title), title)


class GuidelineLookupTests(unittest.TestCase):
    def setUp(self):
        self.spec = _jtbd_spec()

    def test_exact_title(self):
        guideline = self.spec.guideline_for("IV. Jobs-To-Be-Done")
        self.assertIn("When ___ , I want to ___ , so I can ___ .", guideline)

    def test_tolerant_title(self):
        self.assertEqual(
            self.spec.guideline_for("jobs to be done"),
            self.spec.guideline_for("IV. Jobs-To-Be-Done"),
        )
        self.assertIn("CATEGORY-NEUTRAL", self.spec.guideline_for("III. Consumer Segments & WHO"))
        self.assertIn("bullet headlines", self.spec.guideline_for("Executive Summary"))

    def test_every_scaffold_section_has_guideline(self):
        for title in JTBD_TITLES:
            self.assertTrue(self.spec.guideline_for(title).strip(), title)

    def test_unknown_title_has_no_guideline(self):
        self.assertEqual(self.spec.guideline_for("Market sizing appendix"), "")
        self.assertEqual(self.spec.guideline_for(""), "")

    def test_append_guideline(self):
        base = "Write a section."
        self.assertEqual(scaffold.append_guideline(base, ""), base)
        out = scaffold.append_guideline(base, "Use tables.")
        self.assertTrue(out.startswith(base))
        self.assertIn("## Section-Specific Guidance:\nUse tables.", out)


class OutlineEnforcementTests(unittest.TestCase):
    def setUp(self):
        self.spec = _jtbd_spec()

    def _h1(self, outline):
        return scaffold.top_level_titles(outline)

    def test_conforming_outline_is_unchanged_and_needs_no_llm(self):
        lines = []
        for title in JTBD_TITLES:
            lines.append(f"# {title}")
            if title != JTBD_TITLES[0]:
                lines.append(f"## Sub of {title}")
        outline = "\n".join(lines)
        llm = _RecordingLLM(exc=AssertionError("must not be called"))
        out, report = scaffold.enforce_outline(outline, self.spec, llm_fn=llm)
        self.assertEqual(out, outline)
        self.assertFalse(report.changed)
        self.assertEqual(llm.prompts, [])

    def test_missing_sections_are_added_in_order(self):
        outline = "# II. Category & Market Context\n## Size\n# VI. Competitive Landscape\n## Brands"
        out, report = scaffold.enforce_outline(outline, self.spec)
        self.assertEqual(self._h1(out), JTBD_TITLES)
        self.assertEqual(
            report.added,
            [t for t in JTBD_TITLES if t not in ("II. Category & Market Context", "VI. Competitive Landscape")],
        )
        self.assertIn("# II. Category & Market Context\n## Size", out)
        self.assertIn("# VI. Competitive Landscape\n## Brands", out)

    def test_wrong_order_is_fixed_and_children_follow(self):
        outline = (
            "# VII. Strategic Implications\n## Moves\n"
            "# IV. Jobs-To-Be-Done\n## Functional jobs\n### Whiten fast\n"
            "# I. Executive Summary\n"
            "# II. Category & Market Context\n"
        )
        out, report = scaffold.enforce_outline(outline, self.spec)
        self.assertEqual(self._h1(out), JTBD_TITLES)
        self.assertTrue(report.reordered)
        self.assertIn("# IV. Jobs-To-Be-Done\n## Functional jobs\n### Whiten fast", out)
        self.assertIn("# VII. Strategic Implications\n## Moves", out)

    def test_extra_headings_moved_by_llm_mapping(self):
        outline = (
            "# Overview\n## Scope\n"
            "# Regulation and safety\n## FDA guidance\n### Peroxide limits\n"
            "# Consumer segments\n## Busy parents\n"
            "# Product formats\n## Strips\n"
        )
        llm = _RecordingLLM(reply='```json\n{"h1": 2, "h2": 6}\n```')
        out, report = scaffold.enforce_outline(outline, self.spec, llm_fn=llm)
        self.assertEqual(self._h1(out), JTBD_TITLES)
        self.assertEqual(len(llm.prompts), 1)
        # Only true extras are sent to the LLM (Overview/Consumer segments match).
        self.assertIn("h1: Regulation and safety", llm.prompts[0])
        self.assertIn("h2: Product formats", llm.prompts[0])
        self.assertNotIn("Consumer segments", llm.prompts[0].split("Items:")[1])
        self.assertIn(
            "# II. Category & Market Context\n## Regulation and safety\n### FDA guidance\n#### Peroxide limits",
            out,
        )
        self.assertIn("# VI. Competitive Landscape\n## Product formats\n### Strips", out)
        self.assertIn("# III. Consumer Segments & WHO\n## Busy parents", out)
        self.assertEqual(report.mapping_method["Regulation and safety"], "llm")
        # Executive-summary children are dropped (the summary is prose).
        self.assertNotIn("## Scope", out)
        self.assertEqual(report.dropped_summary_children, 1)

    def test_extra_headings_fall_back_to_lexical_when_llm_fails(self):
        outline = "# Competitor brands and pricing\n## Strips vs trays\n# Consumer complaints and sensitivity\n"
        for llm in (
            _RecordingLLM(exc=RuntimeError("endpoint down")),
            _RecordingLLM(reply="I think the first goes to section six."),
            _RecordingLLM(reply='{"h1": 1, "h2": 99}'),  # summary + out of range
        ):
            out, report = scaffold.enforce_outline(outline, self.spec, llm_fn=llm)
            self.assertEqual(self._h1(out), JTBD_TITLES)
            self.assertEqual(report.moved["Competitor brands and pricing"], "VI. Competitive Landscape")
            self.assertEqual(report.moved["Consumer complaints and sensitivity"], "V. Pain Points & Unmet Needs")
            self.assertEqual(set(report.mapping_method.values()), {"lexical"})

    def test_no_llm_uses_lexical_and_default_bucket(self):
        out, report = scaffold.enforce_outline("# Zzz qqq\n## Yyy", self.spec)
        self.assertEqual(self._h1(out), JTBD_TITLES)
        # No token overlap -> first non-summary section.
        self.assertEqual(report.moved["Zzz qqq"], "II. Category & Market Context")

    def test_h2_only_outline_is_level_shifted(self):
        outline = "## IV. Jobs-To-Be-Done\n### Functional\n## VI. Competitive Landscape"
        out, _ = scaffold.enforce_outline(outline, self.spec)
        self.assertEqual(self._h1(out), JTBD_TITLES)
        self.assertIn("# IV. Jobs-To-Be-Done\n## Functional", out)

    def test_duplicate_scaffold_sections_are_merged(self):
        outline = "# IV. Jobs-To-Be-Done\n## A\n# Jobs to be done\n## B\n## A"
        out, report = scaffold.enforce_outline(outline, self.spec)
        self.assertEqual(self._h1(out), JTBD_TITLES)
        self.assertEqual(out.count("## A"), 1)
        self.assertIn("## B", out)
        self.assertIn("Jobs to be done", report.merged)

    def test_empty_outline_yields_bare_scaffold(self):
        out, report = scaffold.enforce_outline("", self.spec)
        self.assertEqual(out, "\n".join(f"# {t}" for t in JTBD_TITLES))
        self.assertEqual(report.added, JTBD_TITLES)

    def test_enforcement_is_idempotent(self):
        outline = "# Overview\n# Pricing and brands\n## Kits\n# IV. Jobs-To-Be-Done\n## Jobs"
        once, _ = scaffold.enforce_outline(outline, self.spec)
        twice, report = scaffold.enforce_outline(once, self.spec)
        self.assertEqual(once, twice)
        self.assertFalse(report.changed)


class ParseAssignmentsTests(unittest.TestCase):
    def setUp(self):
        self.spec = _jtbd_spec()
        self.ids = ["n1", "n2", "n3"]

    def test_plain_and_fenced_json(self):
        self.assertEqual(
            scaffold.parse_assignments('{"n1": 2, "n2": "4", "n3": 7}', self.ids, self.spec),
            {"n1": 1, "n2": 3, "n3": 6},
        )
        self.assertEqual(
            scaffold.parse_assignments('Sure:\n```json\n{"n1": 3}\n```', self.ids, self.spec),
            {"n1": 2},
        )

    def test_nested_titles_roman_and_list(self):
        raw = json.dumps({"assignments": {"n1": "VI. Competitive Landscape", "n2": "V", "n9": 2}})
        self.assertEqual(scaffold.parse_assignments(raw, self.ids, self.spec), {"n1": 5, "n2": 4})
        raw = json.dumps([{"id": "n3", "section": 5}])
        self.assertEqual(scaffold.parse_assignments(raw, self.ids, self.spec), {"n3": 4})

    def test_rejects_summary_invalid_and_garbage(self):
        self.assertEqual(
            scaffold.parse_assignments('{"n1": 1, "n2": 0, "n3": true}', self.ids, self.spec), {}
        )
        self.assertEqual(scaffold.parse_assignments("not json", self.ids, self.spec), {})
        self.assertEqual(scaffold.parse_assignments(None, self.ids, self.spec), {})


class SectionTextHelperTests(unittest.TestCase):
    def test_force_section_heading(self):
        text = "# Jobs to be done\n## Functional\nBody [1].\n# Stray H1\nMore."
        out = scaffold.force_section_heading(text, "IV. Jobs-To-Be-Done")
        self.assertEqual(scaffold.top_level_titles(out), ["IV. Jobs-To-Be-Done"])
        self.assertIn("## Functional", out)
        self.assertIn("## Stray H1", out)

    def test_demote_h1_ignores_code_fences(self):
        text = "```python\n# comment\n```\n# Heading"
        out = scaffold.demote_h1(text)
        self.assertIn("# comment", out.split("```")[1])
        self.assertTrue(out.endswith("## Heading"))

    def test_drop_unknown_citations(self):
        out = scaffold.drop_unknown_citations("A [1][9]. B [2] .\n```\nx[9]\n```", {1, 2})
        self.assertEqual(out, "A [1]. B [2].\n```\nx[9]\n```")


class _ArticleNode:
    def __init__(self, section_name, content="", children=None):
        self.section_name = section_name
        self.content = content
        self.children = list(children or [])


class ArticleTreeEnforcementTests(unittest.TestCase):
    def test_reorders_moves_and_adds(self):
        spec = _jtbd_spec()
        root = _ArticleNode(
            "topic",
            children=[
                _ArticleNode("VI. Competitive Landscape", "c"),
                _ArticleNode("Executive summary", "lead"),
                _ArticleNode("Jobs to be done", "j"),
                _ArticleNode("Sensitivity complaints", "p"),
            ],
        )
        report = scaffold.enforce_article_tree(root, spec, node_factory=_ArticleNode)
        self.assertEqual([c.section_name for c in root.children], JTBD_TITLES)
        self.assertEqual(root.children[0].content, "lead")
        self.assertEqual(root.children[3].content, "j")
        self.assertEqual(report.moved["Sensitivity complaints"], "V. Pain Points & Unmet Needs")
        self.assertEqual(root.children[4].children[0].section_name, "Sensitivity complaints")
        self.assertIn("VII. Strategic Implications", report.added)


class _MindNode:
    def __init__(self, name, content=(), children=()):
        self.name = name
        self.content = set(content)
        self.children = list(children)


def _mind_map():
    return _MindNode(
        "root",
        children=[
            _MindNode("Market overview", [1, 2]),
            _MindNode(
                "Consumer experience",
                [3],
                children=[
                    _MindNode("Tooth sensitivity complaints", [4]),
                    _MindNode("Busy young professionals", [5]),
                    _MindNode("Empty child", []),
                ],
            ),
            _MindNode("VI. Competitive Landscape", [], children=[_MindNode("Strips vs trays", [6])]),
            _MindNode("Executive Summary", [7]),
        ],
    )


class CoPilotMappingTests(unittest.TestCase):
    def setUp(self):
        self.spec = _jtbd_spec()
        self.units = scaffold.build_units(_mind_map(), self.spec)

    def _paths(self, grouped, idx):
        return [" > ".join(u.path) for u in grouped[idx]]

    def test_build_units(self):
        paths = [" > ".join(u.path) for u in self.units]
        self.assertEqual(
            paths,
            [
                "Market overview",
                "Consumer experience",
                "Consumer experience > Tooth sensitivity complaints",
                "Consumer experience > Busy young professionals",
                "VI. Competitive Landscape",
                "Executive Summary",
            ],
        )
        by_path = {" > ".join(u.path): u for u in self.units}
        self.assertEqual(by_path["VI. Competitive Landscape"].preassigned, 5)
        self.assertEqual(by_path["VI. Competitive Landscape"].citations, [6])
        # A top-level node named like the summary is NOT pre-assigned there.
        self.assertIsNone(by_path["Executive Summary"].preassigned)
        self.assertEqual(by_path["Consumer experience"].citations, [3])

    def test_llm_assignment(self):
        reply = json.dumps({"n1": 2, "n2": 3, "n3": 5, "n4": 3, "n6": 2})
        llm = _RecordingLLM(reply=reply)
        grouped, method = scaffold.assign_units(self.units, self.spec, llm_fn=llm)
        self.assertEqual(len(llm.prompts), 1)
        self.assertNotIn("n5:", llm.prompts[0])  # pre-assigned unit not sent
        self.assertEqual(self._paths(grouped, 4), ["Consumer experience > Tooth sensitivity complaints"])
        self.assertEqual(self._paths(grouped, 5), ["VI. Competitive Landscape"])
        self.assertEqual(grouped[0], [])
        self.assertEqual(method["n5"], "title")
        self.assertEqual(method["n1"], "llm")

    def test_fallback_when_llm_fails(self):
        for llm in (
            _RecordingLLM(exc=TimeoutError("timeout")),
            _RecordingLLM(reply=""),
            _RecordingLLM(reply='{"n1": 1, "n2": 1, "n3": 1, "n4": 1, "n6": 1}'),
            None,
        ):
            grouped, method = scaffold.assign_units(self.units, self.spec, llm_fn=llm)
            self.assertEqual(grouped[0], [], "nothing may be assigned to the summary")
            assigned = sum(len(v) for v in grouped.values())
            self.assertEqual(assigned, len(self.units))
            self.assertEqual(
                self._paths(grouped, 4), ["Consumer experience > Tooth sensitivity complaints"]
            )
            self.assertIn("Consumer experience > Busy young professionals", self._paths(grouped, 2))
            self.assertIn("Market overview", self._paths(grouped, 1))
            self.assertEqual(method["n1"], "lexical")

    def test_partial_llm_reply_mixes_methods(self):
        llm = _RecordingLLM(reply='{"n1": 7}')
        grouped, method = scaffold.assign_units(self.units, self.spec, llm_fn=llm)
        self.assertEqual(self._paths(grouped, 6), ["Market overview"])
        self.assertEqual(method["n1"], "llm")
        self.assertEqual(method["n3"], "lexical")


class ModelNameDetectionTests(unittest.TestCase):
    def test_reasoning_models(self):
        for name in (
            "azure/GPT-5-2025-08-07",
            "GPT-52-2025-12-11",
            "azure/GPT-5-NANO-2025-08-07",
            "gpt-5-mini",
            "GPT-61-SOL-2026-09-29",
            "azure/GPT-61-SOL-2026-09-29",
            "gpt-6.1",
            "gpt-7",
            "o1-preview",
            "azure/o3-mini",
            "o4-mini",
        ):
            self.assertTrue(model_config.is_reasoning_model(name), name)

    def test_non_reasoning_models(self):
        for name in (
            "",
            None,
            "gpt-4o",
            "azure/gpt-4o-mini-2024-07-18",
            "gpt-4-0125-preview",
            "gpt-35-turbo",
            "GPT-41-2025-04-14",
            "together_ai/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            "azure/TEXT-EMBEDDING-3-SMALL",
        ):
            self.assertFalse(model_config.is_reasoning_model(name), name)

    def test_lm_normalization_uses_detection(self):
        src = _read("knowledge_storm", "lm.py")
        self.assertIn("from .model_config import is_reasoning_model", src)
        self.assertIn("if is_reasoning_model(model_name):", src)
        self.assertNotIn('if "gpt-5" in model_name:', src)


class DeploymentResolutionTests(unittest.TestCase):
    def test_defaults_unchanged(self):
        env = {"DEPLOYMENT_NAME": "GPT-52-2025-12-11", "DEPLOYMENT_NAME_NANO": "GPT-5-NANO-2025-08-07"}
        r = lambda role: model_config.resolve_deployment_name(role, environ=env)  # noqa: E731
        self.assertEqual(r("router"), "GPT-5-2025-08-07")
        self.assertEqual(r("openalex_planner"), "GPT-5-NANO-2025-08-07")
        self.assertEqual(r("screening"), "GPT-52-2025-12-11")
        self.assertEqual(r("storm_conv_simulator"), "GPT-52-2025-12-11")
        self.assertEqual(r("storm_article_gen"), "GPT-52-2025-12-11")
        self.assertEqual(r("costorm_knowledge_base"), "GPT-52-2025-12-11")
        self.assertEqual(model_config.resolve_deployment_name("router", environ={}), "GPT-5-2025-08-07")

    def test_writer_and_snapshot_defaults(self):
        env = {"DEPLOYMENT_NAME": "A", "DEPLOYMENT_NAME_WRITER": "W"}
        self.assertEqual(model_config.resolve_deployment_name("storm_article_polish", environ=env), "W")
        self.assertEqual(model_config.resolve_deployment_name("storm_outline_gen", environ=env), "A")
        self.assertEqual(
            model_config.resolve_deployment_name("storm_outline_gen", default="SNAP", environ=env), "SNAP"
        )

    def test_global_override_sets_every_role(self):
        env = {
            "DEPLOYMENT_NAME": "GPT-52-2025-12-11",
            "DEPLOYMENT_NAME_NANO": "GPT-5-NANO-2025-08-07",
            "LLM_DEPLOYMENT_OVERRIDE": "GPT-61-SOL-2026-09-29",
        }
        for role in model_config.known_roles():
            self.assertEqual(
                model_config.resolve_deployment_name(role, default="SNAP", environ=env),
                "GPT-61-SOL-2026-09-29",
                role,
            )
            self.assertTrue(model_config.has_explicit_override(role, environ=env))

    def test_role_specific_beats_global(self):
        env = {"LLM_DEPLOYMENT_OVERRIDE": "G", "ROUTER_DEPLOYMENT_NAME": "R", "SCREENING_DEPLOYMENT_NAME": "S"}
        self.assertEqual(model_config.resolve_deployment_name("router", environ=env), "R")
        self.assertEqual(model_config.resolve_deployment_name("screening", environ=env), "S")
        self.assertEqual(model_config.resolve_deployment_name("storm_question_asker", environ=env), "G")

    def test_unknown_role_raises(self):
        with self.assertRaises(KeyError):
            model_config.resolve_deployment_name("nope", environ={})

    def test_no_hardcoded_router_default_left_in_signature(self):
        src = _read("knowledge_storm", "multi_kb_routing_sciencesage.py")
        self.assertNotIn('def llm_config(deployment: str = "GPT-5-2025-08-07")', src)
        # provider-aware resolution (resolve_model wraps resolve_deployment_name for Azure)
        self.assertIn('resolve_model("router")', src)
        self.assertIn('resolve_model("openalex_planner")', src)

    def test_env_example_documents_overrides(self):
        src = _read("example.env")
        for role in model_config.known_roles():
            self.assertIn(model_config.role_env_var(role), src, role)
        self.assertIn(model_config.GLOBAL_OVERRIDE_ENV, src)


class WikiRegressionTests(unittest.TestCase):
    def test_default_style_is_freeform(self):
        style = prompt_styles.load()
        self.assertEqual(style.outline_style, "freeform")
        self.assertIsNone(scaffold.get_scaffold_spec(style))

    def test_jtbd_overrides_refinement_prompt_with_scaffold(self):
        style = prompt_styles.load("JTBDbyConsumer")
        prompt = style.prompt("storm_wiki.outline_generation.WritePageOutlineFromConv")
        self.assertIsNotNone(prompt)
        for title in JTBD_TITLES:
            self.assertIn(f"# {title}", prompt)
        wiki = prompt_styles.load("wikipedia")
        self.assertNotIn("Jobs-To-Be-Done", wiki.prompt("storm_wiki.outline_generation.WritePageOutlineFromConv"))


if __name__ == "__main__":
    unittest.main()
