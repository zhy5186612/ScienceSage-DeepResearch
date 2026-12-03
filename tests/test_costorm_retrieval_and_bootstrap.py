"""Regression tests for the Co-STORM retrieval pipeline and bootstrap report.

These guard against the three issues fixed alongside the language-agnostic work:

  1. The interim bootstrap report must be a tiny, neutral, language-following
     stub -- NOT the old English-only scaffolding (equations, "Executive
     snapshot", "Initial mathematical formulation") and NOT a leaked
     ``## Writing purpose`` section.
  2. The multi-KB routing graph must not run the LLM-backed ``generate`` node
     (it previously overflowed the model input window and discarded valid
     retrieved documents). The graph must terminate at ``fallback_check``.
  3. Defense-in-depth context caps must be present and configurable so a stray
     large document can never overflow the input window.

They are intentionally dependency-light: they read source files and assert on
their textual content (mirroring tests/test_language_consistency.py) so they run
quickly and deterministically without network/model access.
"""

import os
import re
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_ROOT = os.path.join(REPO_ROOT, "knowledge_storm")
BACKEND_ROOT = os.path.join(REPO_ROOT, "backend")


def _read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _extract_function(src, func_name):
    """Return the source text of a top-level function by name."""
    start = src.index(f"def {func_name}(")
    rest = src[start:]
    lines = rest.splitlines(keepends=True)
    body = [lines[0]]
    for line in lines[1:]:
        # A new top-level def/class (no indentation) ends the function.
        if line and not line[0].isspace() and (
            line.startswith("def ") or line.startswith("class ")
        ):
            break
        body.append(line)
    return "".join(body)


class BootstrapReportTests(unittest.TestCase):
    """The interim bootstrap report must be a minimal language-following stub."""

    def setUp(self):
        self.src = _read(os.path.join(BACKEND_ROOT, "run_costorm_gpt.py"))
        self.func = _extract_function(self.src, "_build_bootstrap_report")

    def test_no_writing_purpose_heading(self):
        self.assertNotIn(
            "## Writing purpose",
            self.func,
            "The bootstrap report must not leak a '## Writing purpose' heading.",
        )

    def test_no_hardcoded_equations(self):
        self.assertNotIn(
            "$$",
            self.func,
            "The bootstrap report must not contain hardcoded math equations.",
        )
        self.assertNotIn(r"\varepsilon", self.func)
        self.assertNotIn(r"\mathcal{N}", self.func)

    def test_no_english_only_scaffolding(self):
        for phrase in (
            "Executive snapshot",
            "Initial mathematical formulation",
            "Section-by-section draft",
            "probabilistic surrogate-model",
        ):
            self.assertNotIn(
                phrase,
                self.func,
                f"English-only scaffolding '{phrase}' must not be in the bootstrap report.",
            )

    def test_uses_detect_language(self):
        self.assertIn("detect_language", self.func)
        self.assertIn("detect_language", self.src.split("def main(")[0],
                      "detect_language must be imported at module scope.")

    def test_localized_notice_map_present(self):
        self.assertIn("_BOOTSTRAP_NOTICE_BY_LANGUAGE", self.src)
        for language in ("English", "Chinese", "Japanese", "Korean", "Russian", "Arabic", "Thai"):
            self.assertIn(
                f'"{language}"',
                self.src[self.src.index("_BOOTSTRAP_NOTICE_BY_LANGUAGE"):],
                f"Localized bootstrap notice missing for {language}.",
            )

    def test_chinese_topic_yields_chinese_notice(self):
        """Functionally verify the stub follows the topic language."""
        # Build a minimal namespace with the localized map + a stub
        # detect_language, then exec the function body to confirm behavior.
        notice_map_src = self.src[
            self.src.index("_BOOTSTRAP_NOTICE_BY_LANGUAGE = {") :
        ]
        notice_map_src = notice_map_src[: notice_map_src.index("}") + 1]

        namespace = {}
        exec(compile(notice_map_src, "<notice_map>", "exec"), namespace)

        # Reuse the real detect_language from utils.
        utils_src = _read(os.path.join(PACKAGE_ROOT, "utils.py"))
        dl_start = utils_src.index("def detect_language")
        dl_end = utils_src.index("class QdrantVectorStoreManager")
        dl_ns = {"Dict": dict}
        exec(compile(utils_src[dl_start:dl_end], "<detect_language>", "exec"), dl_ns)
        namespace["detect_language"] = dl_ns["detect_language"]

        exec(compile(self.func, "<bootstrap>", "exec"), namespace)
        build = namespace["_build_bootstrap_report"]

        class _RA:
            topic = "亚洲家居布艺和衣物护理趋势"
            writing_purpose = ""

        class _Runner:
            runner_argument = _RA()

        report = build(_Runner(), None)
        self.assertIn("# 亚洲家居布艺和衣物护理趋势", report)
        self.assertIn("报告正在生成中", report)
        self.assertNotIn("$$", report)
        self.assertNotIn("## Writing purpose", report)


class RoutingGraphTests(unittest.TestCase):
    """The routing graph must not run the LLM ``generate`` node."""

    def setUp(self):
        self.src = _read(
            os.path.join(PACKAGE_ROOT, "multi_kb_routing_sciencesage.py")
        )

    def test_graph_terminates_at_fallback_check(self):
        self.assertIn(
            'workflow.add_edge("fallback_check", END)',
            self.src,
            "Routing graph must terminate at fallback_check (no generate node).",
        )

    def test_generate_node_not_wired(self):
        self.assertNotIn(
            'workflow.add_edge("fallback_check", "generate")',
            self.src,
            "The LLM-backed generate node must not be wired into the retrieval graph.",
        )
        self.assertNotIn(
            'workflow.add_edge("generate", END)',
            self.src,
            "The generate -> END edge must be removed from the retrieval graph.",
        )

    def test_context_caps_present_and_configurable(self):
        self.assertIn("COSTORM_MAX_DOC_SNIPPET_CHARS", self.src)
        self.assertIn("COSTORM_MAX_CONTEXT_CHARS", self.src)
        self.assertIn('"6000"', self.src)
        self.assertIn('"180000"', self.src)

    def test_generate_answer_enforces_budget(self):
        gen = _extract_function(self.src, "generate_answer")
        self.assertIn("_truncate_doc_snippets", gen)
        self.assertIn("budget", gen)


class ArticleGenerationLanguageTests(unittest.TestCase):
    """Article generation must trust the LLM and never fabricate English templates."""

    def setUp(self):
        self.src = _read(
            os.path.join(
                PACKAGE_ROOT,
                "collaborative_storm",
                "modules",
                "article_generation.py",
            )
        )

    def test_shallow_heuristic_removed(self):
        self.assertNotIn("_looks_too_shallow", self.src)
        self.assertNotIn("_contains_ascii_box_flowchart", self.src)

    def test_fallback_from_sources_removed(self):
        self.assertNotIn("_fallback_from_sources", self.src)

    def test_no_english_template_strings(self):
        for phrase in (
            "This section analyzes",
            "consolidates retrieved evidence",
            "Evidence [",
            "indicates that",
            "| Source | Key takeaway |",
            "Provides supporting background evidence.",
        ):
            self.assertNotIn(
                phrase,
                self.src,
                f"English fallback template '{phrase}' must be removed.",
            )

    def test_no_hardcoded_equation_block(self):
        self.assertNotIn(r"\sigma_f^2", self.src)
        self.assertNotIn(r"p(\theta\mid\mathcal{D})", self.src)
        self.assertNotIn("kernel|gaussian|process", self.src)

    def test_localized_insufficient_evidence_map(self):
        self.assertIn("_INSUFFICIENT_EVIDENCE_NOTE_BY_LANGUAGE", self.src)
        for language in ("English", "Chinese", "Japanese", "Korean", "Russian", "Arabic", "Thai"):
            self.assertIn(
                f'"{language}"',
                self.src[self.src.index("_INSUFFICIENT_EVIDENCE_NOTE_BY_LANGUAGE"):],
                f"Localized insufficient-evidence note missing for {language}.",
            )

    def test_garbage_filter_present(self):
        # The extraction-garbage detector now lives in the shared
        # knowledge_storm/source_quality.py module and is imported/aliased in
        # article_generation.py. Verify it is wired in and that its real source
        # still contains the binary-PDF signatures it screens for.
        self.assertIn("_looks_like_extraction_garbage", self.src)
        self.assertIn("looks_like_extraction_garbage", self.src)
        src_quality = _read(os.path.join(PACKAGE_ROOT, "source_quality.py"))
        self.assertIn("%PDF", src_quality)
        self.assertIn("stream", src_quality)

    def test_garbage_filter_behavior(self):
        # Functionally verify the binary/garbage detector at its real home.
        from knowledge_storm.source_quality import looks_like_extraction_garbage as is_garbage

        self.assertTrue(is_garbage("%PDF-1.3 % 1 0 obj >stream application/pdf"))
        self.assertTrue(is_garbage(""))
        self.assertFalse(is_garbage("亚太婴儿纸尿裤市场在2024年占据34.4%的市场份额。"))
        self.assertFalse(
            is_garbage("The Asia-Pacific baby diapers market was valued at USD 13,180 million.")
        )

    def test_insufficient_note_follows_topic_language(self):
        note_map_src = self.src[
            self.src.index("_INSUFFICIENT_EVIDENCE_NOTE_BY_LANGUAGE = {") :
        ]
        note_map_src = note_map_src[: note_map_src.index("}") + 1]
        namespace = {}
        exec(compile(note_map_src, "<note_map>", "exec"), namespace)

        utils_src = _read(os.path.join(PACKAGE_ROOT, "utils.py"))
        dl_start = utils_src.index("def detect_language")
        dl_end = utils_src.index("class QdrantVectorStoreManager")
        dl_ns = {"Dict": dict}
        exec(compile(utils_src[dl_start:dl_end], "<detect_language>", "exec"), dl_ns)

        note_map = namespace["_INSUFFICIENT_EVIDENCE_NOTE_BY_LANGUAGE"]
        detect = dl_ns["detect_language"]
        zh_note = note_map[detect("亚洲童婴尿不湿市场趋势")]
        en_note = note_map[detect("Asian baby diaper market trends")]
        self.assertEqual(zh_note, note_map["Chinese"])
        self.assertEqual(en_note, note_map["English"])
        self.assertNotEqual(zh_note, en_note)

class RoutingRetrieverWrapperTests(unittest.TestCase):
    """MultiKBRoutingRM.forward must be resilient and cap snippets."""

    def setUp(self):
        src = _read(os.path.join(PACKAGE_ROOT, "rm.py"))
        start = src.index("class MultiKBRoutingRM")
        self.cls = src[start:]
        self.forward = _extract_function(self.cls, "forward")

    def test_forward_collects_documents_before_postprocessing(self):
        # Documents must be captured prior to any per-doc processing so a
        # downstream error cannot discard already-retrieved documents.
        self.assertIn("documents = (result or {}).get(\"documents\", []) or []", self.forward)

    def test_forward_applies_snippet_cap(self):
        self.assertIn("COSTORM_MAX_DOC_SNIPPET_CHARS", self.forward)
        self.assertIn("_cap_doc_snippets", self.forward)

    def test_forward_isolates_exceptions_per_query(self):
        # The except clause must not abort the whole call; it logs and continues.
        self.assertIn("Error in MultiKBRoutingRM for query", self.forward)
        self.assertIn("documents = []", self.forward)


def _load_pure_functions(path, func_names, extra_globals=None):
    """Exec selected top-level functions from a source file without importing
    the package (so tests stay dependency-light and don't require dspy).

    Functions are exec'd into a shared namespace so they can call one another.
    """
    src = _read(path)
    namespace = {"re": re}
    if extra_globals:
        namespace.update(extra_globals)
    for name in func_names:
        func_src = _extract_function(src, name)
        exec(compile(func_src, f"<{name}>", "exec"), namespace)
    return namespace

class HeadingAndCitationTests(unittest.TestCase):
    """CJK headings must survive post-processing; adjacent citations dedup."""

    def setUp(self):
        path = os.path.join(
            PACKAGE_ROOT,
            "collaborative_storm",
            "modules",
            "collaborative_storm_utils.py",
        )
        # post_process_report_markdown depends on several module helpers; load
        # the full dependency set as pure functions.
        self.ns = _load_pure_functions(
            path,
            [
                "separate_citations",
                "dedupe_adjacent_citations",
                "fix_unbalanced_rich_content",
                "_normalize_heading_title",
                "_extract_mermaid_edges",
                "_extract_mermaid_node_labels",
                "_is_simple_linear_mermaid",
                "_linear_mermaid_to_text",
                "_sanitize_mermaid_line",
                "_looks_like_mermaid_start",
                "_looks_like_mermaid_body",
                "_normalize_mermaid_fences",
                "_wrap_plain_mermaid_blocks",
                "_replace_simple_mermaid_blocks",
                "post_process_report_markdown",
            ],
        )

    def test_normalize_heading_title_preserves_cjk(self):
        f = self.ns["_normalize_heading_title"]
        key = f("市场与趋势背景")
        self.assertTrue(key, "CJK heading must not normalize to an empty key.")
        self.assertEqual(key, f("市场与趋势背景"))

    def test_normalize_heading_title_distinguishes_distinct_cjk(self):
        f = self.ns["_normalize_heading_title"]
        self.assertNotEqual(f("市场与趋势背景"), f("核心消费者画像"))

    def test_normalize_heading_title_casefolds_ascii(self):
        f = self.ns["_normalize_heading_title"]
        self.assertEqual(f("Risk Perception"), f("risk  perception"))

    def test_post_process_keeps_cjk_headings(self):
        f = self.ns["post_process_report_markdown"]
        report = (
            "# 市场与趋势背景\n正文一。\n\n"
            "# 核心消费者Jobs优先级与人群画像\n正文二。\n\n"
            "# 风险感知、信任线索与行为机制\n正文三。\n"
        )
        out = f(report)
        self.assertIn("# 市场与趋势背景", out)
        self.assertIn("# 核心消费者Jobs优先级与人群画像", out)
        self.assertIn("# 风险感知、信任线索与行为机制", out)

    def test_post_process_dedupes_repeated_cjk_heading(self):
        f = self.ns["post_process_report_markdown"]
        out = f("# 市场与趋势背景\n正文。\n\n# 市场与趋势背景\n重复。\n")
        self.assertEqual(out.count("# 市场与趋势背景"), 1)

    def test_dedupe_adjacent_citations_collapses_duplicates(self):
        f = self.ns["dedupe_adjacent_citations"]
        self.assertEqual(f("foo [5][5] bar"), "foo [5] bar")
        self.assertEqual(f("[1][2][1]"), "[1][2]")

    def test_dedupe_adjacent_citations_keeps_distinct(self):
        f = self.ns["dedupe_adjacent_citations"]
        self.assertEqual(f("[1][2]"), "[1][2]")
        self.assertEqual(f("[3] and [3]"), "[3] and [3]")

    def test_post_process_dedupes_adjacent_citations_in_body(self):
        f = self.ns["post_process_report_markdown"]
        out = f("# 概述\n结论[5][5]显著。\n")
        self.assertIn("结论[5]显著。", out)
        self.assertNotIn("[5][5]", out)

    def test_separate_then_dedupe_collapses_repeats(self):
        # The grounded-QA pipeline runs separate_citations THEN
        # dedupe_adjacent_citations. "[5, 5]" -> "[5][5]" -> "[5]" while
        # distinct multi-source citations are preserved.
        sep = self.ns["separate_citations"]
        dedupe = self.ns["dedupe_adjacent_citations"]
        self.assertEqual(dedupe(sep("结论[5, 5]显著")), "结论[5]显著")
        self.assertEqual(dedupe(sep("[5][5]")), "[5]")
        self.assertEqual(dedupe(sep("[1, 2]")), "[1][2]")
        self.assertEqual(dedupe(sep("[5][11]")), "[5][11]")


class ConversationTokenBudgetTests(unittest.TestCase):
    """Co-STORM conversation-turn token budgets are env-driven and sane."""

    def setUp(self):
        path = os.path.join(PACKAGE_ROOT, "collaborative_storm", "engine.py")
        self.ns = _load_pure_functions(
            path,
            [
                "_env_int_default",
                "_qa_max_tokens",
                "_utterance_polish_max_tokens",
            ],
            extra_globals={"os": os},
        )

    def _clear_env(self):
        for key in ("COSTORM_QA_MAX_TOKENS", "COSTORM_UTTERANCE_MAX_TOKENS"):
            os.environ.pop(key, None)

    def test_defaults(self):
        self._clear_env()
        self.assertEqual(self.ns["_qa_max_tokens"](), 4500)
        self.assertEqual(self.ns["_utterance_polish_max_tokens"](), 5000)

    def test_polish_default_ge_qa_default(self):
        self._clear_env()
        self.assertGreaterEqual(
            self.ns["_utterance_polish_max_tokens"](),
            self.ns["_qa_max_tokens"](),
        )

    def test_env_override(self):
        os.environ["COSTORM_QA_MAX_TOKENS"] = "6000"
        os.environ["COSTORM_UTTERANCE_MAX_TOKENS"] = "7000"
        try:
            self.assertEqual(self.ns["_qa_max_tokens"](), 6000)
            self.assertEqual(self.ns["_utterance_polish_max_tokens"](), 7000)
        finally:
            self._clear_env()

    def test_invalid_env_falls_back_to_default(self):
        os.environ["COSTORM_QA_MAX_TOKENS"] = "not-a-number"
        os.environ["COSTORM_UTTERANCE_MAX_TOKENS"] = "-5"
        try:
            self.assertEqual(self.ns["_qa_max_tokens"](), 4500)
            self.assertEqual(self.ns["_utterance_polish_max_tokens"](), 5000)
        finally:
            self._clear_env()

    def test_engine_wires_budgets_in_all_provider_branches(self):
        src = _read(os.path.join(PACKAGE_ROOT, "collaborative_storm", "engine.py"))
        # No conversation LM may keep the old hard-coded 3800/4000 ceilings.
        self.assertEqual(src.count("max_tokens=3800"), 0)
        self.assertEqual(src.count("max_tokens=4000"), 0)
        # Each of the 3 provider branches wires both helpers.
        self.assertEqual(src.count("max_tokens=_qa_max_tokens()"), 3)
        self.assertEqual(src.count("max_tokens=_utterance_polish_max_tokens()"), 3)

class PromptMermaidGuardTests(unittest.TestCase):
    """Every mermaid prompt block carries the anti-truncation guard."""

    def test_fragment_has_guard(self):
        src = _read(os.path.join(PACKAGE_ROOT, "utils_rich_content.py"))
        self.assertIn("ANTI-TRUNCATION", src)
        self.assertIn("OMIT the diagram", src)
        self.assertIn("close the ```mermaid fence", src)

    def test_wikipedia_style_blocks_have_guard(self):
        src = _read(os.path.join(PACKAGE_ROOT, "prompt_styles", "wikipedia.yaml"))
        # Two mermaid blocks (STORM inline + Co-STORM report writer).
        self.assertGreaterEqual(src.count("ANTI-TRUNCATION"), 2)

    def test_jtbd_style_blocks_have_guard(self):
        src = _read(os.path.join(PACKAGE_ROOT, "prompt_styles", "JTBDbyConsumer.yaml"))
        # STORM WriteSection, Co-STORM WriteSection, and §VI guidance each
        # carry the EARLY-placement + OMIT guard (phrasing varies slightly).
        early_guards = src.count("Place any diagram EARLY") + src.count(
            "Place the diagram EARLY"
        )
        self.assertGreaterEqual(early_guards, 3)
        # "OMIT" appears once per guarded block (YAML line-wrapping may split
        # the following words, so match the keyword itself).
        self.assertGreaterEqual(src.count("OMIT"), 3)

class MermaidSanitizationTests(unittest.TestCase):
    """RichContentExtractor.sanitize_mermaid_blocks repairs LLM diagram errors."""

    def setUp(self):
        from knowledge_storm.utils_rich_content import RichContentExtractor

        self.sanitize = RichContentExtractor.sanitize_mermaid_blocks

    def _block(self, body: str) -> str:
        return f"```mermaid\n{body}\n```"

    def test_strips_literal_backslash_n_in_labels(self):
        out = self.sanitize(self._block("flowchart TD\nA[Start\\nHere] --> B[End]"))
        self.assertNotIn("\\n", out)
        self.assertIn("Start Here", out)

    def test_neutralizes_nested_parens_in_labels(self):
        out = self.sanitize(self._block("flowchart TD\nA[(///)(//)] --> B[End]"))
        # No stray inner parentheses/brackets remain inside the label.
        self.assertNotIn("(///)", out)
        self.assertNotIn("[(", out)

    def test_splits_chained_edges(self):
        out = self.sanitize(self._block("flowchart TD\nA --> B --> C"))
        body = out.split("```mermaid\n", 1)[1]
        self.assertIn("A --> B", body)
        self.assertIn("B --> C", body)

    def test_normalizes_empty_edge_label(self):
        out = self.sanitize(self._block("flowchart TD\nE --  --> F"))
        self.assertIn("E --> F", out)
        self.assertNotIn("--  --", out)

    def test_normalizes_text_edge_label(self):
        out = self.sanitize(self._block("flowchart TD\nB -- yes --> C"))
        self.assertIn("-->|yes|", out)

    def test_drops_unterminated_block(self):
        text = "Intro paragraph.\n\n```mermaid\nflowchart TD\nA --> B"
        out = self.sanitize(text)
        self.assertNotIn("```mermaid", out)
        self.assertIn("Intro paragraph.", out)

    def test_keeps_well_formed_block(self):
        body = "flowchart TD\nA[Reactants] --> B[Product]"
        out = self.sanitize(self._block(body))
        self.assertIn("A[Reactants]", out)
        self.assertIn("B[Product]", out)
        # A single, well-formed edge with inline node labels is preserved as-is.
        self.assertIn("A[Reactants] --> B[Product]", out)


class GroundedQAWiringTests(unittest.TestCase):
    """Grounded-QA answers must be deduped, not just citation-separated.

    Identical repeated markers (e.g. [5][5]) previously survived into the saved
    conversation because the answer text was only passed through
    separate_citations. dedupe_adjacent_citations must run on every answer path.
    """

    def setUp(self):
        self.src = _read(
            os.path.join(
                PACKAGE_ROOT,
                "collaborative_storm",
                "modules",
                "grounded_question_answering.py",
            )
        )

    def test_imports_dedupe_helper(self):
        self.assertIn("dedupe_adjacent_citations", self.src)

    def test_every_separate_citations_is_deduped(self):
        # Each occurrence of separate_citations( in an assignment must be wrapped
        # by dedupe_adjacent_citations( so no answer path can leak [n][n].
        import re as _re

        assign_lines = [
            line
            for line in self.src.splitlines()
            if "separate_citations(" in line and "=" in line and "import" not in line
        ]
        self.assertTrue(assign_lines, "Expected separate_citations usage in QA module.")
        for line in assign_lines:
            self.assertIn(
                "dedupe_adjacent_citations(",
                line,
                f"separate_citations not deduped on line: {line.strip()}",
            )
        # Also guard the multi-line retry form: dedupe must appear at least as
        # many times as separate_citations is invoked on answer text.
        sep_calls = len(_re.findall(r"\bseparate_citations\(", self.src))
        dedupe_calls = len(_re.findall(r"\bdedupe_adjacent_citations\(", self.src))
        self.assertGreaterEqual(dedupe_calls, sep_calls - 1)

class ReferencesSectionTests(unittest.TestCase):
    """References must include conversation-only citations (full KB registry)."""

    def setUp(self):
        path = os.path.join(
            PACKAGE_ROOT,
            "collaborative_storm",
            "modules",
            "article_generation.py",
        )
        # _build_references_section is a method; extract it as a standalone
        # function and bind a dummy `self`. It depends on _references_heading,
        # which depends on detect_language + the heading map.
        utils_src = _read(os.path.join(PACKAGE_ROOT, "utils.py"))
        dl_start = utils_src.index("def detect_language")
        dl_end = utils_src.index("class QdrantVectorStoreManager")
        dl_ns = {"Dict": dict}
        exec(compile(utils_src[dl_start:dl_end], "<detect_language>", "exec"), dl_ns)

        src = _read(path)
        heading_map_src = src[src.index("_REFERENCES_HEADING_BY_LANGUAGE = {") :]
        heading_map_src = heading_map_src[: heading_map_src.index("}") + 1]

        # The method signature references KnowledgeBase as a type annotation;
        # provide a placeholder so exec of the dedented function succeeds without
        # importing the dspy-backed package.
        ns = {"re": re, "detect_language": dl_ns["detect_language"], "KnowledgeBase": object}
        exec(compile(heading_map_src, "<heading_map>", "exec"), ns)
        exec(compile(_extract_function(src, "_references_heading"), "<rh>", "exec"), ns)

        method_src = self._extract_method(src, "_build_references_section")
        exec(compile(method_src, "<refs>", "exec"), ns)
        self._build = ns["_build_references_section"]

    @staticmethod
    def _extract_method(src, name):
        # Extract an indented method and dedent it to a top-level function.
        marker = f"    def {name}("
        start = src.index(marker)
        rest = src[start:]
        lines = rest.splitlines(keepends=True)
        body = [lines[0]]
        for line in lines[1:]:
            if line.strip() and not line.startswith("        ") and not line.startswith("    def"):
                if line.startswith("    def ") or (line and not line[0].isspace()):
                    break
            body.append(line)
        # Dedent by 4 spaces.
        dedented = "".join(l[4:] if l.startswith("    ") else l for l in body)
        return dedented

    def _info(self, url, title):
        class _Info:
            pass

        info = _Info()
        info.url = url
        info.title = title
        return info

    def test_includes_conversation_only_citation(self):
        class _KB:
            topic = "Asian fabric care trends"

        kb = _KB()
        kb.info_uuid_to_info_dict = {
            1: self._info("https://a.example/1", "Source One"),
            # 3 appears ONLY in the conversation (not the report body) but is in
            # the KB registry, so it must still be listed.
            3: self._info("https://c.example/3", "Source Three"),
        }
        report = "Body cites [1] only."
        section = self._build(object(), report, kb)
        self.assertIn("[1] Source One. https://a.example/1", section)
        self.assertIn("[3] Source Three. https://c.example/3", section)
        self.assertLess(section.index("[1]"), section.index("[3]"))

if __name__ == "__main__":
    unittest.main()
