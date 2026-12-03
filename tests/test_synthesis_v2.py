import os
import unittest
from types import SimpleNamespace
from unittest import mock

from knowledge_storm import synthesis_v2 as v2


def fake_predict(**fields):
    return lambda **kwargs: SimpleNamespace(**fields)


class SwitchesTest(unittest.TestCase):
    def test_on_by_default_and_switchable(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("SYNTHESIS_V2", "SYNTH_SELF_CHECK"):
                os.environ.pop(k, None)
            self.assertTrue(v2.enabled())
            self.assertTrue(v2.enabled("self_check"))
        with mock.patch.dict(os.environ, {"SYNTH_SELF_CHECK": "false"}):
            self.assertTrue(v2.enabled())
            self.assertFalse(v2.enabled("self_check"))
        with mock.patch.dict(os.environ, {"SYNTHESIS_V2": "false"}):
            self.assertFalse(v2.enabled("goal_plan"))

    def test_rules_appended(self):
        out = v2.append_rules("Write a section.")
        self.assertTrue(out.startswith("Write a section."))
        self.assertIn("Grounding Rules", out)
        self.assertIn("Visual Policy", out)
        self.assertNotIn("do not establish", out)   # v2 round 2: no gap-admission sentences


class AnchorTest(unittest.TestCase):
    def test_anchor_prefixes_generic_queries(self):
        self.assertEqual(v2.anchor_queries("Enzyme allergy", ["History", "Enzyme allergy testing"]),
                         ["Enzyme allergy: History", "Enzyme allergy testing"])

    def test_anchor_switch(self):
        with mock.patch.dict(os.environ, {"SYNTH_ANCHOR": "false"}):
            self.assertEqual(v2.anchor_queries("T", ["History"]), ["History"])
        self.assertEqual(v2.anchor_queries("", ["History"]), ["History"])


class SectionPassagesTest(unittest.TestCase):
    def test_default_and_floor(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SYNTH_SECTION_PASSAGES", None)
            self.assertEqual(v2.section_passages(5), 10)
            self.assertEqual(v2.section_passages(12), 12)
        with mock.patch.dict(os.environ, {"SYNTHESIS_V2": "false"}):
            self.assertEqual(v2.section_passages(5), 5)


class SubquestionResearchTest(unittest.TestCase):
    def test_subquestions_become_a_goal_conversation(self):
        from knowledge_storm.storm_wiki.modules import knowledge_curation as kc

        asked = []

        def expert(topic, question, ground_truth_url):
            asked.append(question)
            return SimpleNamespace(answer=f"answer to {question}", queries=[question], searched_results=[])

        module = kc.StormKnowledgeCurationModule.__new__(kc.StormKnowledgeCurationModule)
        module.max_thread_num = 2
        module.conv_simulator = SimpleNamespace(topic_expert=expert)
        cb = mock.Mock()
        turns = module._research_subquestions("pods", ["Q1?", "Q2?"], "", cb)
        self.assertEqual(sorted(asked), ["Q1?", "Q2?"])
        self.assertEqual([t.user_utterance for t in turns], ["Q1?", "Q2?"])
        self.assertEqual(cb.on_dialogue_turn_end.call_count, 2)


class SelfCheckTest(unittest.TestCase):
    def test_revision_used_and_heading_kept(self):
        with mock.patch.object(v2, "_verify", fake_predict(output="Supported claim [1].")):
            out = v2.verify_section(None, "[1]\npassage", "# Safety\nSupported claim [1]. Unsupported claim.")
        self.assertEqual(out, "# Safety\n\nSupported claim [1].")

    def test_guard_keeps_draft_when_revision_guts_section(self):
        draft = "# S\n" + " ".join(["word"] * 100)
        with mock.patch.object(v2, "_verify", fake_predict(output="# S\nshort")):
            self.assertEqual(v2.verify_section(None, "[1]\np", draft), draft)

    def test_failure_keeps_draft(self):
        def boom(**kw):
            raise RuntimeError("down")
        with mock.patch.object(v2, "_verify", boom):
            self.assertEqual(v2.verify_section(None, "[1]\np", "# S\ntext [1]."), "# S\ntext [1].")

    def test_disabled(self):
        with mock.patch.dict(os.environ, {"SYNTH_SELF_CHECK": "false"}):
            self.assertEqual(v2.verify_section(None, "[1]\np", "# S\nx"), "# S\nx")


class GoalTest(unittest.TestCase):
    def test_plan_parses_and_dedups(self):
        raw = "1. What drives adoption of pods?\n- What drives adoption of pods?\n• Which pain points matter most?\nok"
        with mock.patch.object(v2, "_plan", fake_predict(questions=raw)):
            qs = v2.plan_subquestions(None, "pods", "inform product decisions")
        self.assertEqual(qs, ["What drives adoption of pods?", "Which pain points matter most?"])

    def test_no_purpose_no_plan(self):
        self.assertEqual(v2.plan_subquestions(None, "pods", "  "), [])

    def test_enrich(self):
        out = v2.enrich_purpose("Inform R&D.", ["Q1?", "Q2?"])
        self.assertIn("Inform R&D.", out)
        self.assertIn("- Q1?", out)
        self.assertEqual(v2.enrich_purpose("Inform R&D.", []), "Inform R&D.")

    def test_unanswered(self):
        with mock.patch.object(v2, "_coverage", fake_predict(unanswered="2, 9")):
            self.assertEqual(v2.unanswered_subquestions(None, ["a?", "b?"], "report"), ["b?"])
        with mock.patch.object(v2, "_coverage", fake_predict(unanswered="none")):
            self.assertEqual(v2.unanswered_subquestions(None, ["a?", "b?"], "report"), [])


class ConsistencyTest(unittest.TestCase):
    def test_issue_parsing(self):
        raw = ("2 | duplicate | remove the repeated history of the brand\n"
               "Section 1 | contradiction | birthplace differs from section 3\nnoise line")
        with mock.patch.object(v2, "_find_issues", fake_predict(issues=raw)):
            out = v2.find_inconsistencies(None, [("A", "a"), ("B", "b"), ("C", "c")])
        self.assertEqual(sorted(out), [0, 1])
        self.assertTrue(out[1][0].startswith("duplicate"))

    def test_single_section_skipped(self):
        self.assertEqual(v2.find_inconsistencies(None, [("A", "a")]), {})


class DiagramCapTest(unittest.TestCase):
    D_CITED = "The diagram below shows the flow.\n```mermaid\ngraph TD\nA-->B\nA-->C\n```\n*Process flow [1]*\n"
    D_UNCITED = "The following flowchart illustrates a guess.\n```mermaid\ngraph TD\nX-->Y\nX-->Z\n```\n*Speculative chain*\n"

    def test_uncited_removed_with_intro_and_caption(self):
        out = v2.cap_diagrams(["# A\nText [1].\n" + self.D_UNCITED + "More [2]."])[0]
        self.assertNotIn("mermaid", out)
        self.assertNotIn("Speculative", out)
        self.assertNotIn("flowchart illustrates", out)
        self.assertIn("More [2].", out)

    def test_budget_one_per_two_sections(self):
        secs = [f"# S{i}\nText [1].\n" + self.D_CITED for i in range(4)]
        out = v2.cap_diagrams(secs)
        self.assertEqual(sum(s.count("```mermaid") for s in out), 2)
        self.assertIn("```mermaid", out[0])
        self.assertNotIn("```mermaid", out[3])


class CredibilityTest(unittest.TestCase):
    def test_low_credibility(self):
        self.assertTrue(v2.is_low_credibility("https://www.reddit.com/r/x"))
        self.assertTrue(v2.is_low_credibility("https://old.reddit.com/r/x"))
        self.assertFalse(v2.is_low_credibility("https://pubmed.ncbi.nlm.nih.gov/1"))
        with mock.patch.dict(os.environ, {"LOW_CREDIBILITY_DOMAINS": "example.org"}):
            self.assertFalse(v2.is_low_credibility("https://reddit.com/x"))
            self.assertTrue(v2.is_low_credibility("https://example.org/a"))

    def test_rerank_diverse(self):
        urls = ["https://a.org/1", "https://a.org/2", "https://a.org/3", "https://b.org/1", "https://reddit.com/x"]
        cands = [(0, 5.0), (1, 4.9), (2, 4.8), (3, 4.2), (4, 6.0)]
        chosen = v2.rerank_diverse(cands, urls, 3)
        self.assertEqual(chosen[0], 0)      # reddit (6.0) is penalized below a.org (5.0)
        self.assertIn(3, chosen)            # b.org beats the second a.org passage after the domain penalty
        with mock.patch.dict(os.environ, {"SYNTH_DIVERSITY": "false"}):
            self.assertEqual(v2.rerank_diverse(cands, urls, 3), [4, 0, 1])

    def test_rerank_aggregator_counts_per_work(self):
        urls = ["https://doi.org/10.1/a", "https://doi.org/10.1/a", "https://doi.org/10.2/b"]
        chosen = v2.rerank_diverse([(0, 5.0), (1, 4.9), (2, 4.5)], urls, 2)
        self.assertEqual(chosen, [0, 2])   # second snippet of paper a is penalized; paper b is a different work

    def test_rerank_score_floor(self):
        self.assertEqual(v2.rerank_diverse([(0, -6.0), (1, -1.0)], ["https://a.org", "https://b.org"], 2), [1])

    def test_order_by_credibility(self):
        items = [SimpleNamespace(url="https://reddit.com/1"), SimpleNamespace(url="https://nature.com/2")]
        self.assertEqual([x.url for x in v2.order_by_credibility(items)], ["https://nature.com/2", "https://reddit.com/1"])


if __name__ == "__main__":
    unittest.main()
