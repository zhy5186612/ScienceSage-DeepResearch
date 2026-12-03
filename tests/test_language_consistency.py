"""Regression tests ensuring STORM / Co-STORM remain language-agnostic.

These tests guard against re-introducing English-only behavior in:
  * the topic/purpose appropriateness checks (utils.py),
  * the DSPy signature prompts used during the Co-STORM conversation,
  * the prompt-style YAML files,
  * the language-detection helper.

They are intentionally dependency-light: they read source files and assert on
their textual content instead of importing heavy runtime modules, so they run
quickly and deterministically in CI without network/model access.
"""

import os
import re
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_ROOT = os.path.join(REPO_ROOT, "knowledge_storm")


def _read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _iter_python_files(root):
    for dirpath, _dirnames, filenames in os.walk(root):
        if "__pycache__" in dirpath:
            continue
        for name in filenames:
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


class LanguageDetectionTests(unittest.TestCase):
    """detect_language must recognize common scripts and default to English."""

    def setUp(self):
        # Execute only the detect_language function in isolation to avoid
        # importing the full (heavy) utils module and its dependencies.
        src = _read(os.path.join(PACKAGE_ROOT, "utils.py"))
        start = src.index("def detect_language")
        end = src.index("class QdrantVectorStoreManager")
        namespace = {"Dict": dict}
        exec(compile(src[start:end], "<detect_language>", "exec"), namespace)
        self.detect_language = namespace["detect_language"]

    def test_chinese_is_detected(self):
        self.assertEqual(self.detect_language("人工智能在医疗中的应用"), "Chinese")

    def test_english_is_detected(self):
        self.assertEqual(
            self.detect_language("Artificial intelligence in healthcare"), "English"
        )

    def test_japanese_kana_is_detected(self):
        self.assertEqual(self.detect_language("これは機械学習についてです"), "Japanese")

    def test_empty_defaults_to_english(self):
        self.assertEqual(self.detect_language(""), "English")
        self.assertEqual(self.detect_language(None), "English")

    def test_cyrillic_is_detected(self):
        self.assertEqual(self.detect_language("Искусственный интеллект"), "Russian")


class AppropriatenessCheckLanguageTests(unittest.TestCase):
    """The topic/purpose checks must not reject non-English input by design."""

    def setUp(self):
        self.utils_src = _read(os.path.join(PACKAGE_ROOT, "utils.py"))

    def test_topic_check_has_no_ascii_only_regex(self):
        # The old ASCII allow-list regex rejected all non-Latin scripts.
        self.assertNotIn(
            r'^[a-zA-Z0-9\s\-"\,\.?\']*$',
            self.utils_src,
            "ASCII-only topic regex was re-introduced; non-English topics would be rejected.",
        )

    def test_topic_check_has_no_english_only_rule(self):
        self.assertNotIn(
            "the engine can only support English",
            self.utils_src,
            "English-only rejection rule was re-introduced in the topic check.",
        )
        self.assertNotIn(
            "languages other than English",
            self.utils_src,
            "English-only rejection rule was re-introduced in the topic check.",
        )

    def test_purpose_check_accepts_non_english(self):
        # The purpose prompt must explicitly allow non-English purposes.
        purpose_section = self.utils_src[self.utils_src.index("def purpose_appropriateness_check"):]
        self.assertIn("ANY natural language", purpose_section)

    def test_purpose_check_approves_empty_input(self):
        # Writing purpose is optional: blank/empty must be approved without a model call.
        purpose_section = self.utils_src[self.utils_src.index("def purpose_appropriateness_check"):]
        self.assertIn("if not stripped_input:", purpose_section)
        self.assertIn('return "Approved"', purpose_section)

    def test_purpose_check_fails_open_on_exception(self):
        # A transient model/infra error must never block a legitimate run.
        purpose_section = self.utils_src[self.utils_src.index("def purpose_appropriateness_check"):]
        except_idx = purpose_section.index("except Exception")
        self.assertIn(
            "Approved",
            purpose_section[except_idx:except_idx + 400],
            "purpose_appropriateness_check must fail open (approve) on exception.",
        )


class BackendSafetyScreenTests(unittest.TestCase):
    """The backend /run endpoint must apply a language-agnostic safety screen."""

    def setUp(self):
        backend_path = os.path.join(REPO_ROOT, "backend", "run_costorm_api.py")
        self.backend_src = _read(backend_path)

    def test_safety_screen_helper_exists(self):
        self.assertIn("def _safety_screen_run_inputs(", self.backend_src)

    def test_safety_screen_uses_language_agnostic_checks(self):
        screen = self.backend_src[self.backend_src.index("def _safety_screen_run_inputs"):]
        self.assertIn("user_input_appropriateness_check", screen)
        self.assertIn("purpose_appropriateness_check", screen)

    def test_safety_screen_invoked_in_run_endpoint(self):
        run_section = self.backend_src[self.backend_src.index("async def run_costorm("):]
        self.assertIn("_safety_screen_run_inputs(", run_section)


class PromptLanguageAgnosticTests(unittest.TestCase):
    """No DSPy signature prompt may force English-only output."""

    def test_no_respond_in_english_only_in_package(self):
        offenders = []
        for path in _iter_python_files(PACKAGE_ROOT):
            content = _read(path)
            if re.search(r"Respond in English only", content):
                offenders.append(os.path.relpath(path, PACKAGE_ROOT))
        self.assertFalse(
            offenders,
            f"'Respond in English only' must not appear in prompts. Offenders: {offenders}",
        )

    def test_grounded_qa_trim_hint_matches_output_prefix(self):
        # If the answer OutputField prefix and the trim hint diverge, trimming
        # silently breaks. Keep them in sync.
        path = os.path.join(
            PACKAGE_ROOT,
            "collaborative_storm",
            "modules",
            "grounded_question_answering.py",
        )
        content = _read(path)
        prefix_matches = re.findall(
            r'prefix="(Now give your response[^"]*)"', content
        )
        hint_matches = re.findall(
            r'hint="(Now give your response[^"]*)"', content
        )
        self.assertTrue(prefix_matches, "Answer output prefix not found.")
        self.assertTrue(hint_matches, "Trim hint not found.")
        for hint in hint_matches:
            self.assertIn(
                hint,
                prefix_matches,
                "Trim hint must exactly match the answer OutputField prefix.",
            )


class CoStormExpertTemplateTests(unittest.TestCase):
    """Co-STORM expert turns must not bolt on hardcoded English diagram/table
    templates. The LLM is trusted to produce (language-following) content; only
    captions for genuinely-produced Mermaid diagrams may be appended."""

    def setUp(self):
        self.path = os.path.join(
            PACKAGE_ROOT,
            "collaborative_storm",
            "modules",
            "costorm_expert_utterance_generator.py",
        )
        self.src = _read(self.path)

    def test_persona_flowchart_template_removed(self):
        self.assertNotIn(
            "_build_fallback_persona_flowchart",
            self.src,
            "Hardcoded English persona flowchart template was re-introduced.",
        )
        self.assertNotIn(
            "INIT[Clarify objective",
            self.src,
            "Hardcoded English flowchart node text was re-introduced.",
        )

    def test_persona_table_template_removed(self):
        self.assertNotIn(
            "_build_fallback_persona_table",
            self.src,
            "Hardcoded English persona table template was re-introduced.",
        )
        self.assertNotIn(
            "| Dimension | Key check | Practical action |",
            self.src,
            "Hardcoded English table template was re-introduced.",
        )

    def test_no_forced_template_append_in_polish(self):
        polish = self.src[self.src.index("def polish_utterance"):self.src.index("def forward")]
        self.assertNotIn(
            "fallback_flowchart",
            polish,
            "polish_utterance must not append a fabricated flowchart.",
        )
        self.assertNotIn(
            "fallback_table",
            polish,
            "polish_utterance must not append a fabricated table.",
        )

    def test_synthetic_directive_is_not_used_as_anchor(self):
        # The expert must ignore synthetic backend control prompts so the real
        # (e.g. Chinese) moderator turn keeps driving the language/context.
        self.assertIn("_looks_like_synthetic_directive", self.src)
        forward = self.src[self.src.index("def forward"):]
        self.assertIn("_looks_like_synthetic_directive(last_utterance)", forward)


class BackendProceedLocalizationTests(unittest.TestCase):
    """A bare 'proceed' must produce a language-following continuation directive,
    never a hardcoded English prompt that overrides the conversation language."""

    def setUp(self):
        backend_path = os.path.join(REPO_ROOT, "backend", "run_costorm_gpt.py")
        self.src = _read(backend_path)

    def test_continue_directive_helper_exists(self):
        self.assertIn("def _continue_directive(", self.src)
        self.assertIn("detect_language", self.src)

    def test_continue_directive_has_chinese_variant(self):
        table = self.src[self.src.index("_CONTINUE_DIRECTIVE_BY_LANGUAGE"):]
        self.assertIn('"Chinese":', table)
        # Chinese continuation phrase must be present (any CJK continuation).
        self.assertTrue(
            re.search(r"请继续讨论", table),
            "Localized Chinese continuation directive is missing.",
        )

    def test_proceed_no_longer_emits_english_only_gkp_prompt(self):
        # The old behavior injected an English-only directive on proceed.
        self.assertNotIn(
            'f"Please provide the General Knowledge Provider response for section: {section}."',
            self.src,
            "English-only synthetic GKP proceed prompt was re-introduced.",
        )

    def test_proceed_uses_continue_directive(self):
        # Both proceed branches must route through the localized helper.
        self.assertGreaterEqual(
            self.src.count("_continue_directive(costorm_runner.runner_argument.topic)"),
            2,
            "Both 'proceed' branches must use the language-following continue directive.",
        )


class StyleYAMLLanguageTests(unittest.TestCase):
    """Prompt-style YAML files must not hardcode an English-only directive."""

    def _style_files(self):
        styles_dir = os.path.join(PACKAGE_ROOT, "prompt_styles")
        return [
            os.path.join(styles_dir, name)
            for name in os.listdir(styles_dir)
            if name.endswith((".yaml", ".yml"))
        ]

    def test_styles_have_no_english_only_directive(self):
        for path in self._style_files():
            content = _read(path)
            self.assertNotIn(
                "in English only",
                content,
                f"English-only directive found in style file {os.path.basename(path)}.",
            )
            self.assertNotIn(
                "Respond in English only",
                content,
                f"English-only directive found in style file {os.path.basename(path)}.",
            )


class APIControlActionProtocolTests(unittest.TestCase):
    """The API must accept an explicit UI action and map control commands to
    dedicated sentinels so control intent never travels as free text (which
    previously polluted the knowledge base and derailed non-English runs)."""

    def setUp(self):
        backend_path = os.path.join(REPO_ROOT, "backend", "run_costorm_api.py")
        self.src = _read(backend_path)

    def test_input_request_has_action_field(self):
        request_section = self.src[self.src.index("class InputRequest("):]
        self.assertIn("action", request_section[:400])

    def test_control_sentinels_defined(self):
        self.assertIn('CONTROL_SENTINEL_CONTINUE = "__COSTORM_CONTROL__:continue"', self.src)
        self.assertIn('CONTROL_SENTINEL_REPORT = "__COSTORM_CONTROL__:report"', self.src)

    def test_resolve_payload_maps_actions_to_sentinels(self):
        resolver = self.src[self.src.index("def _resolve_input_payload"):]
        resolver = resolver[: resolver.index("def _write_report_override")]
        self.assertIn('action == "continue"', resolver)
        self.assertIn("return CONTROL_SENTINEL_CONTINUE", resolver)
        self.assertIn('action == "report"', resolver)
        self.assertIn("return CONTROL_SENTINEL_REPORT", resolver)

    def test_control_input_detector_exists(self):
        # The runner must be able to recognize a control sentinel so it is never
        # surfaced as a conversation entry, in any language.
        self.assertIn("def _is_control_input(", self.src)

    def test_resolve_payload_has_no_legacy_magic_word_mapping(self):
        # Option B: free-text natural-language words must NEVER be reinterpreted
        # as control commands. Only the typed `action` maps to a sentinel; all
        # other text passes through verbatim so the runner stays language-agnostic.
        resolver = self.src[self.src.index("def _resolve_input_payload"):]
        resolver = resolver[: resolver.index("def _is_control_input")] \
            if "def _is_control_input" in resolver and self.src.index("def _is_control_input") > self.src.index("def _resolve_input_payload") \
            else resolver[: resolver.index("def _write_report_override")]
        # The old legacy mapping mapped bare words like these to sentinels.
        self.assertNotIn("Legacy magic-word mapping", resolver)
        self.assertNotIn('"satisfied"', resolver)
        self.assertNotIn('"show report"', resolver)
        self.assertNotIn('.startswith("report")', resolver)
        # The non-action path must return the raw text verbatim.
        self.assertIn("return (req.text or \"\").strip()", resolver)

    def test_is_control_input_ignores_natural_language(self):
        # Execute the detector in isolation (it only depends on the two sentinel
        # constants) and assert natural-language words are NOT control.
        ns = {}
        for const in ("CONTROL_SENTINEL_CONTINUE", "CONTROL_SENTINEL_REPORT"):
            line = next(
                l for l in self.src.splitlines() if l.strip().startswith(const + " =")
            )
            exec(line.strip(), ns)
        start = self.src.index("def _is_control_input(")
        end = self.src.index("def _resolve_input_payload(")
        exec(self.src[start:end], ns)
        is_control = ns["_is_control_input"]
        # Blank and the explicit sentinels are control.
        self.assertTrue(is_control(""))
        self.assertTrue(is_control(ns["CONTROL_SENTINEL_CONTINUE"]))
        self.assertTrue(is_control(ns["CONTROL_SENTINEL_REPORT"]))
        # Natural-language words (any language) are genuine feedback, not control.
        for sample in ("proceed", "report", "report the latest findings", "继续", "请生成报告", "next"):
            self.assertFalse(
                is_control(sample),
                f"{sample!r} must be treated as human feedback, not a control command.",
            )


class BackendControlSentinelHandlingTests(unittest.TestCase):
    """The CLI/runner must recognize control sentinels written to stdin and act
    on them (advance / report) WITHOUT injecting them as a user utterance."""

    def setUp(self):
        backend_path = os.path.join(REPO_ROOT, "backend", "run_costorm_gpt.py")
        self.src = _read(backend_path)

    def test_control_sentinel_constants_defined(self):
        self.assertIn('CONTROL_SENTINEL_CONTINUE = "__COSTORM_CONTROL__:continue"', self.src)

    def test_continue_directive_is_language_following(self):
        # A continuation must follow the conversation language, never force English.
        self.assertIn("def _continue_directive(", self.src)
        self.assertIn("detect_language", self.src)


class EngineControlGuardTests(unittest.TestCase):
    """CoStormRunner.step must treat blank/control input as non-anchoring so a
    control token can never masquerade as a research question and poison the KB.
    This guard must be language-agnostic (real input in any language anchors)."""

    def setUp(self):
        engine_path = os.path.join(
            PACKAGE_ROOT, "collaborative_storm", "engine.py"
        )
        self.src = _read(engine_path)
        # Execute only the helper in isolation to avoid importing the heavy engine.
        start = self.src.index("_ENGINE_CONTROL_SENTINELS")
        end = self.src.index("class CollaborativeStormLMConfigs")
        namespace = {}
        exec(compile(self.src[start:end], "<engine_guard>", "exec"), namespace)
        self.is_anchorable = namespace["_is_anchorable_user_utterance"]

    def test_blank_is_not_anchorable(self):
        self.assertFalse(self.is_anchorable(""))
        self.assertFalse(self.is_anchorable("   "))
        self.assertFalse(self.is_anchorable(None))

    def test_control_sentinels_are_not_anchorable(self):
        self.assertFalse(self.is_anchorable("__COSTORM_CONTROL__:continue"))
        self.assertFalse(self.is_anchorable("__COSTORM_CONTROL__:report"))
        # Case-insensitive.
        self.assertFalse(self.is_anchorable("__costorm_control__:CONTINUE"))

    def test_real_questions_are_anchorable_any_language(self):
        self.assertTrue(self.is_anchorable("人工智能在医疗中的应用"))
        self.assertTrue(self.is_anchorable("How does diffusion work?"))
        self.assertTrue(self.is_anchorable("Искусственный интеллект"))

    def test_step_normalizes_control_input_to_empty(self):
        step_section = self.src[self.src.index("def step("):]
        self.assertIn("_is_anchorable_user_utterance(user_utterance)", step_section)
        self.assertIn('user_utterance = ""', step_section)


class AnswerModuleControlGuardTests(unittest.TestCase):
    """AnswerQuestionModule must skip retrieval/answer generation for blank or
    control-sentinel 'questions' so no off-topic / wrong-language results enter
    the knowledge base. Language-agnostic: real questions pass through."""

    def setUp(self):
        path = os.path.join(
            PACKAGE_ROOT,
            "collaborative_storm",
            "modules",
            "grounded_question_answering.py",
        )
        self.src = _read(path)
        start = self.src.index("_CONTROL_SENTINELS")
        end = self.src.index("class QuestionToQuery")
        namespace = {}
        exec(compile(self.src[start:end], "<qa_guard>", "exec"), namespace)
        self.is_non_substantive = namespace["_is_non_substantive_question"]

    def test_blank_is_non_substantive(self):
        self.assertTrue(self.is_non_substantive(""))
        self.assertTrue(self.is_non_substantive("   "))
        self.assertTrue(self.is_non_substantive(None))

    def test_control_sentinels_are_non_substantive(self):
        self.assertTrue(self.is_non_substantive("__costorm_control__:continue"))
        self.assertTrue(self.is_non_substantive("__costorm_control__:report"))

    def test_real_questions_are_substantive_any_language(self):
        self.assertFalse(self.is_non_substantive("人工智能在医疗中的应用"))
        self.assertFalse(self.is_non_substantive("What is reinforcement learning?"))

    def test_forward_skips_retrieval_for_non_substantive(self):
        forward = self.src[self.src.index("def forward("):]
        guard_idx = forward.index("_is_non_substantive_question(question)")
        # The guard must short-circuit (return) before any retrieval call.
        retrieve_idx = forward.index("self.retrieve_information(")
        self.assertLess(
            guard_idx,
            retrieve_idx,
            "Non-substantive guard must run before retrieval to avoid KB poisoning.",
        )
        self.assertIn(
            "return dspy.Prediction(",
            forward[guard_idx:retrieve_idx],
            "Guard must return early for non-substantive questions.",
        )


if __name__ == "__main__":
    unittest.main()
