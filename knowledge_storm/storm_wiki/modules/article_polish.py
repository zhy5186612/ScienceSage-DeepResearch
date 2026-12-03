import copy
from typing import Union

import dspy

from .storm_dataclass import StormArticle
from ...interface import ArticlePolishingModule, ArticleSectionNode
from ...prompt_styles.scaffold import (
    append_guideline,
    enforce_article_tree,
    get_scaffold_spec,
    strip_leading_title,
)
from ...utils import (
    ArticleTextProcessing,
    executive_summary_heading,
    strip_echoed_input_labels,
)


class StormArticlePolishingModule(ArticlePolishingModule):
    """
    The interface for article generation stage. Given topic, collected information from
    knowledge curation stage, generated outline from outline generation stage.
    """

    def __init__(
        self,
        article_gen_lm: dspy.LM,
        article_polish_lm: dspy.LM,
    ):
        self.article_gen_lm = article_gen_lm
        self.article_polish_lm = article_polish_lm

        self.polish_page = PolishPageModule(
            write_lead_engine=self.article_gen_lm, polish_engine=self.article_polish_lm
        )

    def polish_article(
        self,
        topic: str,
        writing_purpose: str,
        draft_article: StormArticle,
        remove_duplicate: bool = False,
    ) -> StormArticle:
        """
        Polish article.

        Args:
            topic (str): The topic of the article.
            draft_article (StormArticle): The draft article.
            remove_duplicate (bool): Whether to use one additional LM call to remove duplicates from the article.
        """

        scaffold_spec = get_scaffold_spec()
        if scaffold_spec is not None:
            return self._polish_scaffold_article(
                topic=topic,
                writing_purpose=writing_purpose,
                draft_article=draft_article,
                remove_duplicate=remove_duplicate,
                scaffold_spec=scaffold_spec,
            )

        article_text = draft_article.to_string()
        polish_result = self.polish_page(
            topic=topic,
            writing_purpose=writing_purpose,
            draft_page=article_text,
            polish_whole_page=remove_duplicate,
        )
        lead_section = f"# {executive_summary_heading(topic)}\n{polish_result.lead_section}"
        polished_article = "\n\n".join([lead_section, polish_result.page])
        polished_article = ArticleTextProcessing.fix_unbalanced_rich_content(
            polished_article
        )
        polished_article_dict = ArticleTextProcessing.parse_article_into_dict(
            polished_article
        )
        polished_article = copy.deepcopy(draft_article)
        polished_article.insert_or_create_section(article_dict=polished_article_dict)
        polished_article.post_processing()
        return polished_article

    def _polish_scaffold_article(
        self,
        topic: str,
        writing_purpose: str,
        draft_article: StormArticle,
        remove_duplicate: bool,
        scaffold_spec,
    ) -> StormArticle:
        """Polish a fixed-scaffold article.

        The lead is written into the scaffold's executive-summary section (with
        its section guideline) instead of a separate localized "Executive
        summary" heading, so the report never carries two summaries. A final
        deterministic pass keeps the top-level sections equal to the scaffold,
        in order, even if the optional dedup polish renamed a heading.
        """
        summary_title = scaffold_spec.summary_title
        draft_for_lead = copy.deepcopy(draft_article)
        if summary_title is not None:
            # Drop any (normally empty/pruned) summary node from the draft so the
            # page and the new lead never both carry a summary heading.
            draft_for_lead.root.children = [
                child
                for child in draft_for_lead.root.children
                if not scaffold_spec.is_summary(child.section_name)
            ]
        article_text = draft_for_lead.to_string()
        polish_result = self.polish_page(
            topic=topic,
            writing_purpose=writing_purpose,
            draft_page=article_text,
            polish_whole_page=remove_duplicate,
            write_lead=summary_title is not None,
            lead_guideline=(
                scaffold_spec.guideline_for(summary_title) if summary_title else ""
            ),
        )
        page = polish_result.page
        if summary_title is not None:
            lead_text = strip_leading_title(polish_result.lead_section, summary_title)
            page = "\n\n".join([f"# {summary_title}\n{lead_text}", page])
        page = ArticleTextProcessing.fix_unbalanced_rich_content(page)
        polished_article_dict = ArticleTextProcessing.parse_article_into_dict(page)
        polished_article = copy.deepcopy(draft_for_lead)
        polished_article.insert_or_create_section(article_dict=polished_article_dict)
        polished_article.prune_empty_nodes()
        # After pruning, so every scaffold heading survives (re-added empty if a
        # section produced no content) and stays in scaffold order.
        enforce_article_tree(
            polished_article.root,
            scaffold_spec,
            node_factory=lambda name: ArticleSectionNode(section_name=name, content=""),
        )
        polished_article.reorder_reference_index()
        return polished_article


class WriteLeadSection(dspy.Signature):
    """Write a lead section for the given Wikipedia page with the following guidelines:
    1. The lead should stand on its own as a concise overview of the article's topic. It should identify the topic, establish context, explain why the topic is notable, and summarize the most important points, including any prominent controversies.
    2. The lead section should be concise and contain no more than four well-composed paragraphs.
    3. The lead section should be carefully sourced as appropriate. Add inline citations (e.g., "Washington, D.C., is the capital of the United States.[1][3].") where necessary.
    4. You may include key equations or formulas if they are central to the topic (use LaTeX: $...$ for inline, $$...$$ for block).
    5. For chemistry topics, use LaTeX subscript notation for formulas (e.g., $H_2O$, $NaCl$, $C_6H_{12}O_6$).
    6. Always close math delimiters and keep block equations on a single line: $$ ... $$
    """

    topic = dspy.InputField(prefix="The topic of the page: ", format=str)
    writing_purpose = dspy.InputField(
        prefix="Writing purpose to guide summary emphasis: ", format=str
    )
    draft_page = dspy.InputField(prefix="The draft page:\n", format=str)
    lead_section = dspy.OutputField(prefix="Write the lead section:\n", format=str)


class PolishPage(dspy.Signature):
    """You are a faithful text editor that is good at finding repeated information in the article and deleting them to make sure there is no repetition in the article. You won't delete any non-repeated part in the article. You will keep the inline citations and article structure (indicated by "#", "##", etc.) appropriately.

    Additional editing guidelines:
        - Remove redundant sentences that restate the same information in different words.
        - Consolidate overlapping content from different sections into the most appropriate location.
        - Ensure each section has a distinct focus without duplicating content from other sections.
        - Preserve all unique facts, numbers, and citations - only remove true duplicates.

    IMPORTANT - Preserve Rich Content Elements:
        - DO NOT modify or remove LaTeX mathematical equations ($...$ or $$...$$)
        - DO NOT modify or remove chemistry formulas ($\\ce{...}$)
        - DO NOT modify or remove Mermaid diagram blocks (```mermaid ... ```)
        - DO NOT modify or remove Markdown tables (| ... | format)
        - DO NOT modify or remove code blocks (``` ... ```)
        - These elements are essential for scientific communication and must be preserved exactly as written.

    Do your job for the following article."""

    draft_page = dspy.InputField(prefix="The draft article:\n", format=str)
    page = dspy.OutputField(prefix="Your revised article:\n", format=str)


class PolishPageModule(dspy.Module):
    def __init__(
        self,
        write_lead_engine: dspy.LM,
        polish_engine: dspy.LM,
    ):
        super().__init__()
        self.write_lead_engine = write_lead_engine
        self.polish_engine = polish_engine
        self.write_lead = dspy.Predict(WriteLeadSection)
        self.polish_page = dspy.Predict(PolishPage)

    def forward(
        self,
        topic: str,
        writing_purpose: str,
        draft_page: str,
        polish_whole_page: bool = True,
        write_lead: bool = True,
        lead_guideline: str = "",
    ):
        lead_section = ""
        # A lead guideline (fixed-scaffold executive summary) is appended to the
        # WriteLeadSection instructions; without one the shared predictor and
        # prompt are unchanged.
        write_lead_predictor = self.write_lead
        if lead_guideline:
            write_lead_predictor = dspy.Predict(
                WriteLeadSection.with_instructions(
                    append_guideline(WriteLeadSection.instructions, lead_guideline)
                )
            )
        # NOTE: Change show_guidelines to false to make the generation more robust to different LM families.
        with dspy.settings.context(
            lm=self.write_lead_engine, show_guidelines=False, max_tokens=5000
        ):
            if write_lead:
                lead_section = write_lead_predictor(
                    topic=topic,
                    writing_purpose=writing_purpose,
                    draft_page=draft_page,
                ).lead_section
            if "The lead section:" in lead_section:
                lead_section = lead_section.split("The lead section:")[1].strip()
            # Some models echo the input-field labels (e.g. "The topic of the
            # page: ...", "Writing purpose ...:") at the top of their output;
            # strip those leading label lines so the lead begins with real prose.
            lead_section = strip_echoed_input_labels(lead_section)
        if polish_whole_page:
            # NOTE: Change show_guidelines to false to make the generation more robust to different LM families.
            with dspy.settings.context(
                lm=self.polish_engine, show_guidelines=False, max_tokens=5000
            ):
                page = self.polish_page(draft_page=draft_page).page
        else:
            page = draft_page

        return dspy.Prediction(lead_section=lead_section, page=page)
