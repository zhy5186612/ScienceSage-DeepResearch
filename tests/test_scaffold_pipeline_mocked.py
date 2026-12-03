from unittest import mock
"""End-to-end (mocked LLM, no network) tests of scaffold enforcement inside the
STORM and Co-STORM modules, plus the wiki/freeform regression.

These need the engine dependency stack (dspy 2.4, litellm, ...). They are
skipped automatically when it is not importable, e.g. under a bare interpreter;
run them with the project environment:

    python -m unittest discover -s tests -p "test_scaffold*.py" -v
"""

import contextlib
import io
import json
import os
import sys
import types
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:  # pragma: no cover - environment dependent
    import dspy  # noqa: F401
    from dspy.utils.dummies import DummyLM

    from knowledge_storm import prompt_styles
    from knowledge_storm.collaborative_storm.modules.article_generation import (
        ArticleGenerationModule,
    )
    from knowledge_storm.dataclass import KnowledgeNode
    from knowledge_storm.interface import Information
    from knowledge_storm.prompt_styles import scaffold
    from knowledge_storm.storm_wiki.modules.article_generation import (
        StormArticleGenerationModule,
    )
    from knowledge_storm.storm_wiki.modules.article_polish import (
        StormArticlePolishingModule,
    )
    from knowledge_storm.storm_wiki.modules.outline_generation import WriteOutline
    from knowledge_storm.storm_wiki.modules.storm_dataclass import StormArticle

    _DEPS_OK = True
    _DEPS_ERR = ""
except Exception as exc:  # pragma: no cover - environment dependent
    _DEPS_OK = False
    _DEPS_ERR = repr(exc)

JTBD_TITLES = [
    "I. Executive Summary",
    "II. Category & Market Context",
    "III. Consumer Segments & WHO",
    "IV. Jobs-To-Be-Done",
    "V. Pain Points & Unmet Needs",
    "VI. Competitive Landscape",
    "VII. Strategic Implications",
]

FREEFORM_REFINED = (
    "# Overview\n## Scope\n# Consumer segments\n## Busy parents\n"
    "# Regulation and safety\n## Peroxide limits\n# Jobs-To-Be-Done\n## Whiten before events"
)
DRAFT = "# I. Executive Summary\n# II. Category & Market Context\n## Size\n# IV. Jobs-To-Be-Done"


def _quiet(fn, *args, **kwargs):
    # DummyLM prints every prompt; keep the test output readable.
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class _Turn:
    agent_utterance = "Expert answer about whitening strips."
    user_utterance = "What do consumers want?"


class _FakeInfoTable:
    def prepare_table_for_retrieval(self, skip_biencoder=False):
        return None

    def retrieve_information(self, queries, search_top_k):
        q = queries[0]
        return [
            Information(
                url=f"https://example.com/{abs(hash(q)) % 10000}",
                description="",
                snippets=[f"Evidence about {q}."],
                title=f"Source for {q}",
            )
        ]


@unittest.skipUnless(_DEPS_OK, f"engine dependencies unavailable: {_DEPS_ERR}")
class _StyleCase(unittest.TestCase):
    style_id = "wikipedia"

    def setUp(self):
        prompt_styles.activate(prompt_styles.load(self.style_id))

    def tearDown(self):
        prompt_styles.activate(prompt_styles.load("wikipedia"))


class StormJTBDTests(_StyleCase):
    style_id = "JTBDbyConsumer"

    def test_outline_refinement_is_forced_onto_scaffold(self):
        lm = DummyLM(
            {
                "Return ONLY a JSON object": '{"h1": 2}',
                "Conversation history:": FREEFORM_REFINED,
                "The topic you want to write:": DRAFT,
            }
        )
        result = _quiet(WriteOutline(engine=lm), topic="Teeth whitening", dlg_history=[_Turn()])
        self.assertEqual(scaffold.top_level_titles(result.outline), JTBD_TITLES)
        self.assertEqual(scaffold.top_level_titles(result.old_outline), JTBD_TITLES)
        self.assertIn("# II. Category & Market Context\n## Regulation and safety\n### Peroxide limits", result.outline)
        self.assertIn("# III. Consumer Segments & WHO\n## Busy parents", result.outline)
        # The refinement prompt itself carries the JTBD scaffold.
        refine_prompts = [h["prompt"] for h in lm.history if "Conversation history:" in h["prompt"]]
        self.assertTrue(refine_prompts)
        self.assertIn("# VII. Strategic Implications", refine_prompts[0])

    def test_article_and_polish_keep_scaffold_with_single_summary(self):
        outline = StormArticle.from_outline_str(
            "Teeth whitening", "\n".join(f"# {t}\n## Sub {i}" for i, t in enumerate(JTBD_TITLES))
        )
        lm = DummyLM(
            {
                "The section you need to write: IV": "# Jobs to be done\n## Functional jobs\nWhen I whiten, I want speed, so I can relax [1].",
                "The section you need to write:": "# Some other heading\nText [1].\n# Stray H1\nMore text [1].",
                "The draft page:": "Lead paragraph summarising the report [1].",
            }
        )
        gen = StormArticleGenerationModule(article_gen_lm=lm, max_thread_num=1)
        draft = _quiet(
            gen.generate_article,
            topic="Teeth whitening",
            writing_purpose="",
            information_table=_FakeInfoTable(),
            article_with_outline=outline,
        )
        prompts = [h["prompt"] for h in lm.history]
        # The executive summary is not written as a regular section.
        self.assertFalse(any("The section you need to write: I. Executive Summary" in p for p in prompts))
        jobs_prompt = [p for p in prompts if "The section you need to write: IV." in p][0]
        self.assertIn("When ___ , I want to ___ , so I can ___ .", jobs_prompt)
        self.assertEqual(
            [c.section_name for c in draft.root.children], JTBD_TITLES[1:]
        )

        polish = StormArticlePolishingModule(article_gen_lm=lm, article_polish_lm=lm)
        polished = _quiet(polish.polish_article, topic="Teeth whitening", writing_purpose="", draft_article=draft)
        text = polished.to_string()
        self.assertEqual(scaffold.top_level_titles(text), JTBD_TITLES)
        self.assertIn("# I. Executive Summary\n\nLead paragraph summarising the report [1].", text)
        self.assertNotIn("Executive summary\n", text)  # no localized duplicate
        self.assertIn("## Stray H1", text)
        lead_prompt = [h["prompt"] for h in lm.history if "The draft page:" in h["prompt"]][-1]
        self.assertIn("bullet headlines", lead_prompt)  # §I guideline reached the lead writer
        self.assertTrue(polished.reference["url_to_unified_index"])


class StormWikiRegressionTests(_StyleCase):
    style_id = "wikipedia"

    def test_outline_is_not_touched(self):
        lm = DummyLM(
            {
                "Return ONLY a JSON object": '{"h1": 2}',
                "Conversation history:": FREEFORM_REFINED,
                "The topic you want to write:": DRAFT,
            }
        )
        result = _quiet(WriteOutline(engine=lm), topic="Teeth whitening", dlg_history=[_Turn()])
        self.assertEqual(
            scaffold.top_level_titles(result.outline),
            ["Overview", "Consumer segments", "Regulation and safety", "Jobs-To-Be-Done"],
        )
        self.assertFalse(any("Return ONLY a JSON object" in h["prompt"] for h in lm.history))

    @mock.patch.dict(os.environ, {"SYNTHESIS_V2": "false"})  # v1 prompt path; v2 is covered in test_synthesis_v2.py
    def test_sections_and_lead_use_original_prompts(self):
        outline = StormArticle.from_outline_str("Teeth whitening", "# History\n## Origins\n# Safety")
        lm = DummyLM(
            {
                "The section you need to write:": "# History\nText [1].",
                "The draft page:": "Lead [1].",
            }
        )
        gen = StormArticleGenerationModule(article_gen_lm=lm, max_thread_num=1)
        draft = _quiet(
            gen.generate_article,
            topic="Teeth whitening",
            writing_purpose="",
            information_table=_FakeInfoTable(),
            article_with_outline=outline,
        )
        self.assertFalse(any("Section-Specific Guidance:" in h["prompt"] for h in lm.history))
        polish = StormArticlePolishingModule(article_gen_lm=lm, article_polish_lm=lm)
        polished = _quiet(polish.polish_article, topic="Teeth whitening", writing_purpose="", draft_article=draft)
        titles = scaffold.top_level_titles(polished.to_string())
        self.assertEqual(titles[0], "Executive summary")
        self.assertIn("History", titles)


def _mind_map_kb():
    root = KnowledgeNode("root")

    def add(parent, name, content=None):
        node = KnowledgeNode(name, content=content, parent=parent)
        parent.children.append(node)
        return node

    add(root, "Market overview", [1])
    exp = add(root, "Consumer experience")
    add(exp, "Tooth sensitivity complaints", [2])
    add(exp, "Busy young professionals", [3])
    comp = add(root, "Competitive Landscape")
    add(comp, "Strips versus trays", [4])
    info = {
        i: Information(
            url=f"https://example.com/{i}",
            description="",
            snippets=[f"Snippet {i} about teeth whitening."],
            title=f"Source {i}",
            meta={"question": "q", "query": "q"},
        )
        for i in (1, 2, 3, 4)
    }
    return types.SimpleNamespace(
        topic="Consumer needs and pain points in at-home teeth whitening",
        root=root,
        info_uuid_to_info_dict=info,
        writing_purpose="",
    )


class CoStormJTBDTests(_StyleCase):
    style_id = "JTBDbyConsumer"

    def _run(self, mapping_reply):
        kb = _mind_map_kb()
        before = json.dumps(kb.root.to_dict(), sort_keys=True)
        lm = DummyLM(
            {
                "Return ONLY a JSON object": mapping_reply,
                "The drafted report:": "Headline summary [1][99].",
                "The section you need to write: V.": "# V. Pain Points\nSensitivity is the top pain [2]. Unknown [42].",
                "The section you need to write:": "# Wrong\nSection body [1][3][4].\n# Extra H1\nMore.",
                "The section to introduce:": "Intro without evidence.",
            }
        )
        module = ArticleGenerationModule(engine=lm)
        report = _quiet(module.forward, kb)
        return kb, before, lm, report

    def test_report_follows_scaffold_and_keeps_live_kb(self):
        kb, before, lm, report = self._run('{"n1": 2, "n2": 5, "n3": 3}')
        self.assertEqual(scaffold.top_level_titles(report), JTBD_TITLES)
        self.assertEqual(json.dumps(kb.root.to_dict(), sort_keys=True), before)
        # Citations: only known ids survive; References list them.
        self.assertNotIn("[42]", report)
        self.assertNotIn("[99]", report)
        self.assertIn("Sensitivity is the top pain [2].", report)
        self.assertIn("## References\n[1] Source 1. https://example.com/1", report)
        self.assertIn("## Extra H1", report)
        # One mapping call; pre-matched "Competitive Landscape" was not sent.
        mapping = [h["prompt"] for h in lm.history if "Return ONLY a JSON object" in h["prompt"]]
        self.assertEqual(len(mapping), 1)
        self.assertNotIn("Strips versus trays", mapping[0].split("Items:")[1])
        # Guideline reached the §IV writer (an empty section uses the intro path).
        section_prompts = [h["prompt"] for h in lm.history if "The section you need to write:" in h["prompt"]]
        self.assertTrue(any("## Section-Specific Guidance:" in p for p in section_prompts))

    def test_mapping_fallback_on_garbage(self):
        kb, before, lm, report = self._run("I cannot produce JSON today.")
        self.assertEqual(scaffold.top_level_titles(report), JTBD_TITLES)
        self.assertEqual(json.dumps(kb.root.to_dict(), sort_keys=True), before)
        self.assertIn("Sensitivity is the top pain [2].", report)
        self.assertIn("## References", report)


class CoStormWikiRegressionTests(_StyleCase):
    style_id = "wikipedia"

    def test_freeform_report_follows_mind_map(self):
        kb = _mind_map_kb()
        kb.collect_all_nodes = lambda: _collect(kb.root)
        lm = DummyLM(
            {
                "The drafted report:": "Summary [1].",
                "The section you need to write:": "Body [1].",
                "The section to introduce:": "Intro.",
            }
        )
        report = _quiet(ArticleGenerationModule(engine=lm).forward, kb)
        titles = scaffold.top_level_titles(report)
        self.assertEqual(
            titles,
            ["Executive summary", "Market overview", "Consumer experience", "Competitive Landscape"],
        )
        self.assertFalse(any("Return ONLY a JSON object" in h["prompt"] for h in lm.history))


def _collect(root):
    nodes = []

    def walk(node):
        for child in node.children:
            nodes.append(child)
            walk(child)

    walk(root)
    return nodes


if __name__ == "__main__":
    unittest.main()
