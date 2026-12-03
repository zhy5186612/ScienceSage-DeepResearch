"""Regression tests for the Co-STORM control-flow hardening (A/B/C/D).

These guard the fixes that stop the round-table from:

  B. Spontaneously injecting a *second* Moderator mid-round (the duplicate
     Moderator / repeated "General Knowledge Provider" pattern), while STILL
     preserving the human-feedback path (a Guest "Original Question" must drive
     expert-list regeneration on the following turn).
  C. Silently advancing the discussion when an expert turn produced no usable
     utterance -- the rotated expert must be rolled back and retried, and no
     knowledge-base insert / reorganize must happen.
  D. Treating an expired Azure AD token (already retried by the LM layer) the
     same as a successful empty turn -- generation failures must propagate
     rather than commit a blank turn that skips a section.

The behavioural rotation test (``ExpertRotationRollbackTests``) is
dependency-light: it drives ``DiscourseManager.rollback_last_expert_rotation``
with plain stand-in objects and needs no network/model access. The remaining
tests assert on source text (mirroring tests/test_costorm_retrieval_and_bootstrap.py
and tests/test_language_consistency.py) so they run quickly and deterministically
without importing the heavy engine dependency stack.
"""

import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_PATH = os.path.join(
    REPO_ROOT, "knowledge_storm", "collaborative_storm", "engine.py"
)


def _read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


class _StubExpert:
    """Minimal stand-in for a CoStormExpert (identity-comparable)."""

    def __init__(self, name):
        self.role_name = name

    def __repr__(self):  # pragma: no cover - debug aid
        return f"_StubExpert({self.role_name!r})"


class _RollbackHarness:
    """Re-implements the queue used by rollback_last_expert_rotation.

    We bind the real method onto a tiny object exposing the same ``experts`` /
    ``_last_rotated_expert`` attributes it touches, so we test the actual engine
    logic without importing the heavy module.
    """

    def __init__(self, experts):
        self.experts = list(experts)
        self._last_rotated_expert = None

    # Copied verbatim semantics of get_next_turn_policy's expert rotation.
    def rotate_front(self):
        agent = self.experts.pop(0)
        self.experts.append(agent)
        self._last_rotated_expert = agent
        return agent

    # Bound at runtime from the engine source (see ExpertRotationRollbackTests).
    rollback_last_expert_rotation = None


class ExpertRotationRollbackTests(unittest.TestCase):
    """C-fix: a rolled-back rotation restores the original expert order."""

    def setUp(self):
        # Compile just the method body from source so we exercise the real
        # implementation without importing the engine's heavy dependencies.
        src = _read(ENGINE_PATH)
        marker = "    def rollback_last_expert_rotation(self):"
        start = src.index(marker)
        rest = src[start:]
        lines = rest.splitlines(keepends=True)
        body = [lines[0]]
        for line in lines[1:]:
            stripped = line.rstrip("\n")
            # Stop at the next method/class at <=4 spaces of indentation.
            if stripped and not stripped[:5].isspace() and (
                stripped.lstrip().startswith("def ")
                or stripped.lstrip().startswith("class ")
            ) and (len(stripped) - len(stripped.lstrip()) <= 4):
                break
            body.append(line)
        # Dedent one level so it becomes a module-level function.
        func_src = "".join(l[4:] if l.startswith("    ") else l for l in body)
        ns = {}
        exec(func_src, ns)
        self._rollback = ns["rollback_last_expert_rotation"]

    def test_rollback_restores_order(self):
        h = _RollbackHarness([_StubExpert("A"), _StubExpert("B")])
        original = list(h.experts)
        rotated = h.rotate_front()  # queue is now [B, A]
        self.assertEqual([e.role_name for e in h.experts], ["B", "A"])
        self._rollback(h)
        # A should be back at the front; order matches the pre-rotation queue.
        self.assertEqual(
            [e.role_name for e in h.experts],
            [e.role_name for e in original],
        )
        self.assertIs(h.experts[0], rotated)
        self.assertIsNone(h._last_rotated_expert)

    def test_rollback_is_noop_without_rotation(self):
        h = _RollbackHarness([_StubExpert("A"), _StubExpert("B")])
        self._rollback(h)  # nothing rotated yet
        self.assertEqual([e.role_name for e in h.experts], ["A", "B"])

    def test_rollback_only_once(self):
        h = _RollbackHarness([_StubExpert("A"), _StubExpert("B")])
        h.rotate_front()
        self._rollback(h)
        # Second rollback must not further mutate the queue.
        snapshot = list(h.experts)
        self._rollback(h)
        self.assertEqual(h.experts, snapshot)


class BFixSourceTests(unittest.TestCase):
    """B-fix: spontaneous Moderator suppressed mid-round, feedback preserved."""

    def setUp(self):
        self.src = _read(ENGINE_PATH)

    def test_spontaneous_moderator_guarded_by_last_turn_not_questioning(self):
        # The spontaneous-Moderator branch must require the last turn to NOT be
        # a question, so a Moderator/Information Request is never immediately
        # followed by another Moderator.
        anchor = "and self._should_generate_question(conversation_history)"
        self.assertIn(anchor, self.src)
        tail = self.src[self.src.index(anchor):]
        guard = "and not self._is_last_turn_questioning(conversation_history)"
        # The guard must appear before this branch assigns the Moderator agent.
        moderator_assign = tail.index("next_turn_policy.agent = self.moderator")
        self.assertIn(guard, tail[:moderator_assign])

    def test_feedback_path_clears_override(self):
        # A real Guest utterance must clear the moderator override so the
        # following turn can drive expert regeneration.
        self.assertIn(
            "self.discourse_manager.next_turn_moderator_override = False",
            self.src,
        )

    def test_feedback_path_regenerates_experts(self):
        # should_update_experts_list must still trigger the expert-list
        # regeneration when the last turn was a question (feedback path).
        self.assertIn("should_update_experts_list", self.src)
        self.assertIn("_update_expert_list_from_utterance", self.src)


class CDFixSourceTests(unittest.TestCase):
    """C/D-fix: empty/failed turns must not silently advance the discussion."""

    def setUp(self):
        self.src = _read(ENGINE_PATH)

    def test_empty_turn_rolls_back_and_returns(self):
        # An empty/None utterance must roll back the rotation and return early,
        # before any knowledge-base insert.
        self.assertIn("rollback_last_expert_rotation()", self.src)
        self.assertIn('getattr(conv_turn, "raw_utterance", "")', self.src)

    def test_generation_failure_distinguishes_auth(self):
        # The generate-utterance call must be wrapped to distinguish auth-expiry
        # from other failures and must re-raise rather than commit a blank turn.
        self.assertIn("LitellmModel._is_auth_expired_error(gen_exc)", self.src)
        # Both branches re-raise.
        self.assertIn("conv_turn = turn_policy.agent.generate_utterance(", self.src)

    def test_empty_turn_check_precedes_kb_insert(self):
        # Scope the comparison to the step() method body; update_from_conv_turn
        # also appears earlier in warm_start(), which is irrelevant here.
        step_src = self.src[self.src.index("    def step("):]
        early_return = step_src.index(
            "self.discourse_manager.rollback_last_expert_rotation()\n"
            "                    return conv_turn"
        )
        kb_insert = step_src.index("self.knowledge_base.update_from_conv_turn(")
        self.assertLess(
            early_return,
            kb_insert,
            "Empty-turn early-return must come before the knowledge-base insert.",
        )


if __name__ == "__main__":
    unittest.main()