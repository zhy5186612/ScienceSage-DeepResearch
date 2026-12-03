"""Synthesis v2 in CoPilot (mocked LLM, no network): goal planning and sub-question research in the warm start, the
moderator's goal agenda with user override, passage ordering within mind-map nodes, the report-level consistency pass
and diagram cap, and open questions for unanswered goal sub-questions.

Run with the project environment: python -m pytest tests/test_copilot_synthesis_v2.py -q
"""

import contextlib
import io
import os
import sys
import types
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:  # pragma: no cover - environment dependent
    import dspy  # noqa: F401
    from dspy.utils.dummies import DummyLM

    from knowledge_storm import prompt_styles
    from knowledge_storm import synthesis_v2 as v2
    from knowledge_storm.collaborative_storm.engine import CoStormRunner
    from knowledge_storm.collaborative_storm.modules import article_generation as ag
    from knowledge_storm.collaborative_storm.modules.co_storm_agents import Moderator
    from knowledge_storm.dataclass import ConversationTurn, KnowledgeBase, KnowledgeNode
    from knowledge_storm.interface import Information

    _DEPS_OK, _DEPS_ERR = True, ""
except Exception as exc:  # pragma: no cover - environment dependent
    _DEPS_OK, _DEPS_ERR = False, repr(exc)


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _info(i, url=None):
    return Information(url=url or f"https://example.com/{i}", description="", snippets=[f"Snippet {i}."],
                       title=f"Source {i}", meta={"question": "q", "query": "q"})


def _kb(goal_subquestions=(), posed=()):
    root = KnowledgeNode("root")
    for name, content in (("Market overview", [1]), ("Consumer experience", [2]), ("Competitive landscape", [3])):
        node = KnowledgeNode(name, content=content, parent=root)
        root.children.append(node)
    return types.SimpleNamespace(
        topic="At-home teeth whitening", root=root, writing_purpose="",
        info_uuid_to_info_dict={i: _info(i) for i in (1, 2, 3)},
        goal_subquestions=list(goal_subquestions), goal_questions_posed=list(posed),
        collect_all_nodes=lambda: list(root.children),
    )


@unittest.skipUnless(_DEPS_OK, f"engine dependencies unavailable: {_DEPS_ERR}")
class PassageOrderTest(unittest.TestCase):
    def test_round_robin_over_sources_low_credibility_last(self):
        urls = {1: "https://a.org/x", 2: "https://a.org/y", 3: "https://reddit.com/r/1", 4: "https://b.org/z",
                5: "https://doi.org/10.1/p", 6: "https://doi.org/10.1/q"}
        order = v2.order_diverse_credible([1, 2, 3, 4, 5, 6], url_of=urls.get)
        self.assertEqual(order, [1, 4, 5, 6, 2, 3])  # a, b, two doi works (distinct), a again, reddit last

    def test_switch_off_keeps_order(self):
        with mock.patch.dict(os.environ, {"SYNTH_DIVERSITY": "false"}):
            self.assertEqual(v2.order_diverse_credible([3, 1, 2], url_of=lambda i: "https://reddit.com"), [3, 1, 2])

    def test_node_information_uses_the_order(self):
        kb = _kb()
        kb.info_uuid_to_info_dict = {1: _info(1, "https://reddit.com/a"), 2: _info(2, "https://a.org/1"),
                                     3: _info(3, "https://a.org/2"), 4: _info(4, "https://b.org/1")}
        module = ag.ArticleGenerationModule(engine=DummyLM(["x"]))
        text = module._get_cited_information_string({1, 2, 3, 4}, kb)
        self.assertEqual([line.split("]")[0] for line in text.splitlines()], ["[2", "[4", "[3", "[1"])


@unittest.skipUnless(_DEPS_OK, f"engine dependencies unavailable: {_DEPS_ERR}")
class DiagramBudgetTest(unittest.TestCase):
    def test_explicit_budget(self):
        diagram = "Text.\n\n```mermaid\nflowchart TD\n A-->B\n B-->C\n```\n*Flow of steps [1].*\n\nMore."
        out = v2.cap_diagrams([diagram, diagram, diagram, diagram], budget=1)
        self.assertEqual(sum("```mermaid" in s for s in out), 1)
        self.assertEqual(sum("```mermaid" in s for s in v2.cap_diagrams([diagram] * 4)), 2)  # default ceil(n/2)


@unittest.skipUnless(_DEPS_OK, f"engine dependencies unavailable: {_DEPS_ERR}")
class KnowledgeBaseGoalFieldsTest(unittest.TestCase):
    def test_round_trip(self):
        kb = KnowledgeBase(topic="T", knowledge_base_lm=DummyLM(["x"]), node_expansion_trigger_count=10,
                           encoder=mock.MagicMock())
        self.assertEqual((kb.goal_subquestions, kb.goal_questions_posed), ([], []))
        kb.goal_subquestions, kb.goal_questions_posed = ["Q1?", "Q2?"], ["Q1?"]
        data = kb.to_dict()
        back = KnowledgeBase.from_dict(data, knowledge_base_lm=DummyLM(["x"]), node_expansion_trigger_count=10,
                                       encoder=mock.MagicMock())
        self.assertEqual(back.goal_subquestions, ["Q1?", "Q2?"])
        self.assertEqual(back.goal_questions_posed, ["Q1?"])
        old = dict(data); old.pop("goal_subquestions"); old.pop("goal_questions_posed")  # sessions saved before
        self.assertEqual(KnowledgeBase.from_dict(old, knowledge_base_lm=DummyLM(["x"]), node_expansion_trigger_count=10,
                                                 encoder=mock.MagicMock()).goal_subquestions, [])


@unittest.skipUnless(_DEPS_OK, f"engine dependencies unavailable: {_DEPS_ERR}")
class ModeratorAgendaTest(unittest.TestCase):
    def _moderator(self):
        mod = Moderator.__new__(Moderator)  # no LM / encoder needed for the agenda
        mod.role_name = "Moderator"
        return mod

    def test_poses_pending_goal_question_once(self):
        kb = _kb(["Which actives work?", "What do users complain about?"])
        mod = self._moderator()
        history = [ConversationTurn(role="Background discussion expert", raw_utterance="bg", utterance_type="Potential Answer")]
        turn = mod.generate_utterance(kb, history)
        self.assertEqual((turn.role, turn.raw_utterance, turn.utterance_type),
                         ("Moderator", "Which actives work?", "Original Question"))
        self.assertEqual(kb.goal_questions_posed, ["Which actives work?"])
        self.assertEqual(mod._next_goal_question(kb, history + [turn]), "What do users complain about?")

    def test_user_steering_overrides_the_agenda(self):
        kb = _kb(["Which actives work?"])
        mod = self._moderator()
        history = [ConversationTurn(role="Moderator", raw_utterance="earlier?", utterance_type="Original Question"),
                   ConversationTurn(role="Guest", raw_utterance="Focus on price instead", utterance_type="Original Question"),
                   ConversationTurn(role="Expert", raw_utterance="answer", utterance_type="Potential Answer")]
        self.assertIsNone(mod._next_goal_question(kb, history))
        history.append(ConversationTurn(role="Moderator", raw_utterance="next?", utterance_type="Original Question"))
        self.assertEqual(mod._next_goal_question(kb, history), "Which actives work?")  # resumes after the user's thread

    def test_no_plan_or_switch_off(self):
        mod = self._moderator()
        self.assertIsNone(mod._next_goal_question(_kb(), []))
        with mock.patch.dict(os.environ, {"SYNTH_GOAL_PLAN": "false"}):
            self.assertIsNone(mod._next_goal_question(_kb(["Q?"]), []))
        self.assertIsNone(mod._next_goal_question(_kb(["Q?"], posed=["Q?"]), []))


@unittest.skipUnless(_DEPS_OK, f"engine dependencies unavailable: {_DEPS_ERR}")
class WarmStartGoalPlanningTest(unittest.TestCase):
    def _runner(self, purpose):
        runner = CoStormRunner.__new__(CoStormRunner)
        runner.runner_argument = types.SimpleNamespace(topic="Teeth whitening", writing_purpose=purpose, warmstart_max_thread=3)
        runner.lm_config = types.SimpleNamespace(warmstart_outline_gen_lm=object())
        runner.knowledge_base = types.SimpleNamespace(goal_subquestions=[], writing_purpose=purpose, updates=[])
        runner.knowledge_base.update_from_conv_turn = lambda **kw: runner.knowledge_base.updates.append(kw)
        runner.warmstart_conv_archive = []
        return runner

    def test_plan_enriches_purpose(self):
        runner = self._runner("Choose a whitening system")
        with mock.patch.object(v2, "plan_subquestions", return_value=["Which actives work?", "Is it safe?"]) as plan:
            self.assertEqual(runner._plan_goal_subquestions(), ["Which actives work?", "Is it safe?"])
        plan.assert_called_once()
        self.assertIn("The report must answer these questions:", runner.runner_argument.writing_purpose)
        self.assertEqual(runner.knowledge_base.writing_purpose, runner.runner_argument.writing_purpose)
        self.assertEqual(runner.knowledge_base.goal_subquestions, ["Which actives work?", "Is it safe?"])

    def test_no_purpose_no_plan(self):
        runner = self._runner("")
        with mock.patch.object(v2, "plan_subquestions") as plan:
            self.assertEqual(runner._plan_goal_subquestions(), [])
        plan.assert_not_called()
        self.assertEqual(runner.runner_argument.writing_purpose, "")

    def test_research_files_answers_into_the_mind_map(self):
        runner = self._runner("P")
        runner.knowledge_base.goal_subquestions = ["Q1?", "Q2?"]
        asked = []

        def answer(question):
            asked.append(question)
            return ConversationTurn(role="x", raw_utterance=f"answer to {question}", utterance_type="Potential Answer")

        runner.discourse_manager = types.SimpleNamespace(pure_rag_agent=types.SimpleNamespace(_gen_utterance_from_question=answer))
        runner._research_goal_subquestions()
        self.assertEqual(sorted(asked), ["Q1?", "Q2?"])
        self.assertEqual(len(runner.knowledge_base.updates), 2)
        self.assertTrue(all(u["allow_create_new_node"] for u in runner.knowledge_base.updates))
        self.assertEqual({t.role for t in runner.warmstart_conv_archive}, {"Goal sub-question research"})


@unittest.skipUnless(_DEPS_OK, f"engine dependencies unavailable: {_DEPS_ERR}")
class CoPilotReportPassesTest(unittest.TestCase):
    def setUp(self):
        prompt_styles.activate(prompt_styles.load("wikipedia"))

    def _report(self, kb, issues=None, unanswered=()):
        lm = DummyLM({"The drafted report:": "Summary [1].", "The section you need to write:": "Body [1].",
                      "The section to introduce:": "Intro."})
        revised = []

        def revise(lm_, passages, section, section_issues):
            revised.append((passages, section, section_issues))
            return "# Consumer experience\nRevised body [2]."

        with mock.patch.object(v2, "find_inconsistencies", return_value=issues or {}), \
                mock.patch.object(v2, "revise_for_consistency", side_effect=revise), \
                mock.patch.object(v2, "unanswered_subquestions", return_value=list(unanswered)) as cov:
            report = _quiet(ag.ArticleGenerationModule(engine=lm).forward, kb)
        return report, revised, cov

    def test_consistency_revises_only_flagged_section_against_its_passages(self):
        report, revised, _ = self._report(_kb(), issues={1: ["duplicate: repeats the market size"]})
        self.assertEqual(len(revised), 1)
        passages, _section, section_issues = revised[0]
        self.assertTrue(passages.startswith("[2]:"))  # section 2's own evidence
        self.assertEqual(section_issues, ["duplicate: repeats the market size"])
        self.assertIn("# Consumer experience\nRevised body [2].", report)
        self.assertEqual(report.count("# Consumer experience"), 1)  # no doubled heading

    def test_revision_cap_scales_with_sections(self):
        kb = _kb()
        kb.root.children = []
        for i in range(14):
            kb.root.children.append(KnowledgeNode(f"Node {i}", content=[1 + i % 3], parent=kb.root))
        kb.collect_all_nodes = lambda: list(kb.root.children)
        _report, revised, _ = self._report(kb, issues={i: ["duplicate: x"] for i in range(10)})
        self.assertEqual(len(revised), 7)  # max(6, ceil(14 / 2)); AutoPilot keeps 6

    def test_open_questions_listed_not_filled(self):
        kb = _kb(["Which actives work?", "Is it safe?"])
        report, _, cov = self._report(kb, unanswered=["Is it safe?"])
        cov.assert_called_once()
        self.assertIn("# Open questions\nThe discussion has not yet answered these questions from the stated purpose:\n- Is it safe?", report)
        self.assertLess(report.index("# Open questions"), report.index("References"))

    def test_no_plan_no_coverage_call(self):
        report, _, cov = self._report(_kb())
        cov.assert_not_called()
        self.assertNotIn("Open questions", report)


if __name__ == "__main__":
    unittest.main()
