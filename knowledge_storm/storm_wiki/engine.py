import json
import logging
import os
from dataclasses import dataclass, field
from typing import Union, Literal, Optional

import dspy

from .modules.article_generation import StormArticleGenerationModule
from .modules.article_polish import StormArticlePolishingModule
from .modules.callback import BaseCallbackHandler
from .modules.knowledge_curation import StormKnowledgeCurationModule
from .modules.outline_generation import StormOutlineGenerationModule
from .modules.persona_generator import StormPersonaGenerator
from .modules.storm_dataclass import StormInformationTable, StormArticle
from ..interface import Engine, LMConfigs, Retriever
from ..lm import LitellmModel
from ..model_config import genai_headers, resolve_deployment_name, resolve_model
from ..utils import FileIOHelper, makeStringRed, truncate_filename

# add codes to access GenAI API at P&G
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv

load_dotenv()
#
GENAI_PROXY = os.getenv("GENAI_PROXY")
COGNITIVE_SERVICES = os.getenv("COGNITIVE_SERVICES")
OPEN_API_VERSION = os.getenv("OPEN_API_VERSION")
LLM_DEPLOYMENT_NAME = "azure/" + (os.getenv("DEPLOYMENT_NAME") or "")
LLM_DEPLOYMENT_NAME_WRITER = "azure/" + (
    os.getenv("DEPLOYMENT_NAME_WRITER") or os.getenv("DEPLOYMENT_NAME") or ""
)
EMBEDDING_DEPLOYMENT_NAME = os.getenv("EMBEDDING_DEPLOYMENT_NAME")
#
HEADERS = genai_headers()
token_provider = get_bearer_token_provider(
    DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
)
azure_ad_token_provider = get_bearer_token_provider(
    DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
)


class STORMWikiLMConfigs(LMConfigs):
    """Configurations for LLM used in different parts of STORM.

    Given that different parts in STORM framework have different complexity, we use different LLM configurations
    to achieve a balance between quality and efficiency. If no specific configuration is provided, we use the default
    setup in the paper.
    """

    def __init__(self):
        self.conv_simulator_lm = (
            None  # LLM used in conversation simulator except for question asking.
        )
        self.question_asker_lm = None  # LLM used in question asking.
        self.outline_gen_lm = None  # LLM used in outline generation.
        self.article_gen_lm = None  # LLM used in article generation.
        self.article_polish_lm = None  # LLM used in article polishing.

    # def init_openai_model(
    #     self,
    #     openai_api_key: str,
    #     azure_api_key: str,
    #     openai_type: Literal["openai", "azure"],
    #     api_base: Optional[str] = None,
    #     api_version: Optional[str] = None,
    #     temperature: Optional[float] = 1.0,
    #     top_p: Optional[float] = 0.9,
    # ):
    #     """Legacy: Corresponding to the original setup in the NAACL'24 paper."""
    #     azure_kwargs = {
    #         "api_key": azure_api_key,
    #         "temperature": temperature,
    #         "top_p": top_p,
    #         "api_base": api_base,
    #         "api_version": api_version,
    #     }

    #     openai_kwargs = {
    #         "api_key": openai_api_key,
    #         "temperature": temperature,
    #         "top_p": top_p,
    #         "api_base": None,
    #     }
    #     if openai_type and openai_type == "openai":
    #         self.conv_simulator_lm = LitellmModel(
    #             model="gpt-4o-mini-2024-07-18", max_tokens=500, **openai_kwargs
    #         )
    #         self.question_asker_lm = LitellmModel(
    #             model="gpt-4o-mini-2024-07-18", max_tokens=500, **openai_kwargs
    #         )
    #         # 1/12/2024: Update gpt-4 to gpt-4-1106-preview. (Currently keep the original setup when using azure.)
    #         self.outline_gen_lm = LitellmModel(
    #             model="gpt-4-0125-preview", max_tokens=400, **openai_kwargs
    #         )
    #         self.article_gen_lm = LitellmModel(
    #             model="gpt-4o-2024-05-13", max_tokens=700, **openai_kwargs
    #         )
    #         self.article_polish_lm = LitellmModel(
    #             model="gpt-4o-2024-05-13", max_tokens=4000, **openai_kwargs
    #         )
    #     elif openai_type and openai_type == "azure":
    #         self.conv_simulator_lm = LitellmModel(
    #             model="azure/gpt-4o-mini-2024-07-18", max_tokens=500, **openai_kwargs
    #         )
    #         self.question_asker_lm = LitellmModel(
    #             model="azure/gpt-4o-mini-2024-07-18",
    #             max_tokens=500,
    #             **azure_kwargs,
    #             model_type="chat",
    #         )
    #         # use combination of openai and azure-openai as azure-openai does not support gpt-4 in standard deployment
    #         self.outline_gen_lm = LitellmModel(
    #             model="azure/gpt-4o", max_tokens=400, **azure_kwargs, model_type="chat"
    #         )
    #         self.article_gen_lm = LitellmModel(
    #             model="azure/gpt-4o-mini-2024-07-18",
    #             max_tokens=700,
    #             **azure_kwargs,
    #             model_type="chat",
    #         )
    #         self.article_polish_lm = LitellmModel(
    #             model="azure/gpt-4o-mini-2024-07-18",
    #             max_tokens=4000,
    #             **azure_kwargs,
    #             model_type="chat",
    #         )
    #     else:
    #         logging.warning(
    #             "No valid OpenAI API provider is provided. Cannot use default LLM configurations."
    #         )

    def init_openai_model(
        self,
        openai_type: Literal["openai", "azure", "gemini"],
        openai_api_key: Optional[str] = None,
        azure_api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        api_version: Optional[str] = None,
        temperature: Optional[float] = 0.1,
        top_p: Optional[float] = 0.1,
    ):
        """Legacy: Corresponding to the original setup in the NAACL'24 paper."""
        # Base Azure kwargs without temperature/top_p (some models like GPT-5-mini don't support them)
        # Pass the token *provider* (not a frozen token string) so every LM call
        # acquires a fresh Azure AD bearer token. This prevents long-running
        # STORM sessions from hanging with a 401 "Signature has expired" once the
        # initial ~60-minute JWT lifetime elapses.
        azure_kwargs_base = {
            "api_base": GENAI_PROXY,
            "api_version": OPEN_API_VERSION,
            "azure_ad_token_provider": token_provider,
            "extra_headers": HEADERS,
        }

        # Azure kwargs with temperature for models that support it (like GPT-5.2)
        azure_kwargs_with_temp = {
            **azure_kwargs_base,
            "temperature": 0.1,
            "top_p": 0.1,
        }

        openai_kwargs = {
            "api_key": openai_api_key,
            "temperature": temperature,
            "top_p": top_p,
            "api_base": None,
        }

        if openai_type and openai_type == "gemini":
            # Gemini on Vertex AI through the enterprise GenAI gateway
            # (LLM_PROVIDER=gemini; see knowledge_storm/gemini_gateway.py). Per-role
            # model names: STORM_*_DEPLOYMENT_NAME / LLM_DEPLOYMENT_OVERRIDE, else
            # GEMINI_MODEL. Token budget handling is in lm.py.
            from ..gemini_gateway import litellm_kwargs, litellm_model_name

            gemini_kwargs = litellm_kwargs()
            for attr, role in (
                ("conv_simulator_lm", "storm_conv_simulator"),
                ("question_asker_lm", "storm_question_asker"),
                ("outline_gen_lm", "storm_outline_gen"),
                ("article_gen_lm", "storm_article_gen"),
                ("article_polish_lm", "storm_article_polish"),
            ):
                setattr(
                    self,
                    attr,
                    LitellmModel(
                        model=litellm_model_name(resolve_model(role)),
                        max_tokens=5000,
                        **gemini_kwargs,
                    ),
                )
        elif openai_type and openai_type == "openai":
            # Public OpenAI API (OPENAI_API_KEY). Per-role model names come from
            # STORM_*_DEPLOYMENT_NAME / LLM_DEPLOYMENT_OVERRIDE, else OPENAI_MODEL
            # (see model_config.resolve_model). Reasoning models get
            # max_completion_tokens and no sampling params (lm.py).
            openai_kwargs["api_key"] = openai_api_key or os.getenv("OPENAI_API_KEY")
            for attr, role in (
                ("conv_simulator_lm", "storm_conv_simulator"),
                ("question_asker_lm", "storm_question_asker"),
                ("outline_gen_lm", "storm_outline_gen"),
                ("article_gen_lm", "storm_article_gen"),
                ("article_polish_lm", "storm_article_polish"),
            ):
                setattr(
                    self,
                    attr,
                    LitellmModel(model=resolve_model(role), max_tokens=5000, **openai_kwargs),
                )
        elif openai_type and openai_type == "azure":
            # Per-role deployment names. Defaults are the import-time
            # DEPLOYMENT_NAME / DEPLOYMENT_NAME_WRITER snapshots (unchanged
            # behaviour); STORM_*_DEPLOYMENT_NAME or LLM_DEPLOYMENT_OVERRIDE
            # override them (see knowledge_storm/model_config.py).
            def _azure(role: str, snapshot: str) -> str:
                return "azure/" + resolve_deployment_name(
                    role, default=snapshot[len("azure/"):]
                )

            conv_simulator_model = _azure("storm_conv_simulator", LLM_DEPLOYMENT_NAME)
            question_asker_model = _azure("storm_question_asker", LLM_DEPLOYMENT_NAME)
            outline_gen_model = _azure("storm_outline_gen", LLM_DEPLOYMENT_NAME)
            article_gen_model = _azure("storm_article_gen", LLM_DEPLOYMENT_NAME_WRITER)
            article_polish_model = _azure("storm_article_polish", LLM_DEPLOYMENT_NAME_WRITER)
            # Use skip_temperature=True for GPT-5-mini which doesn't support custom temperature
            self.conv_simulator_lm = LitellmModel(
                model=conv_simulator_model,
                max_tokens=5000,
                skip_temperature=True,
                **azure_kwargs_base,
            )
            self.question_asker_lm = LitellmModel(
                model=question_asker_model,
                max_tokens=5000,
                skip_temperature=True,
                **azure_kwargs_base,
            )
            self.outline_gen_lm = LitellmModel(
                model=outline_gen_model,
                max_tokens=5000,
                skip_temperature=True,
                **azure_kwargs_base,
            )
            # Use higher quality model (GPT-5.2) for article generation and polishing - supports temperature
            self.article_gen_lm = LitellmModel(
                model=article_gen_model,
                max_tokens=5000,
                **azure_kwargs_with_temp,
            )
            self.article_polish_lm = LitellmModel(
                model=article_polish_model,
                max_tokens=5000,
                **azure_kwargs_with_temp,
            )
        else:
            logging.warning(
                "No valid OpenAI API provider is provided. Cannot use default LLM configurations."
            )

    def set_conv_simulator_lm(self, model: Union[dspy.dsp.LM, dspy.dsp.HFModel]):
        self.conv_simulator_lm = model

    def set_question_asker_lm(self, model: Union[dspy.dsp.LM, dspy.dsp.HFModel]):
        self.question_asker_lm = model

    def set_outline_gen_lm(self, model: Union[dspy.dsp.LM, dspy.dsp.HFModel]):
        self.outline_gen_lm = model

    def set_article_gen_lm(self, model: Union[dspy.dsp.LM, dspy.dsp.HFModel]):
        self.article_gen_lm = model

    def set_article_polish_lm(self, model: Union[dspy.dsp.LM, dspy.dsp.HFModel]):
        self.article_polish_lm = model


@dataclass
class STORMWikiRunnerArguments:
    """Arguments for controlling the STORM Wiki pipeline."""

    output_dir: str = field(
        metadata={"help": "Output directory for the results."},
    )
    max_conv_turn: int = field(
        default=3,
        metadata={
            "help": "Maximum number of questions in conversational question asking."
        },
    )
    max_perspective: int = field(
        default=4,
        metadata={
            "help": "Maximum number of perspectives to consider in perspective-guided question asking."
        },
    )
    max_search_queries_per_turn: int = field(
        default=3,
        metadata={"help": "Maximum number of search queries to consider in each turn."},
    )
    disable_perspective: bool = field(
        default=False,
        metadata={"help": "If True, disable perspective-guided question asking."},
    )
    search_top_k: int = field(
        default=5,
        metadata={"help": "Top k search results to consider for each search query."},
    )
    retrieve_top_k: int = field(
        default=10,
        metadata={"help": "Top k collected references for each section title."},
    )
    max_thread_num: int = field(
        default=10,
        metadata={
            "help": "Maximum number of threads to use. "
            "Consider reducing it if keep getting 'Exceed rate limit' error when calling LM API."
        },
    )
    writing_purpose: str = field(
        default="",
        metadata={"help": "User-provided writing purpose to guide Storm generation."},
    )


class STORMWikiRunner(Engine):
    """STORM Wiki pipeline runner."""

    def __init__(
        self, args: STORMWikiRunnerArguments, lm_configs: STORMWikiLMConfigs, rm
    ):
        super().__init__(lm_configs=lm_configs)
        self.args = args
        self.lm_configs = lm_configs

        # Detect if using pre-embedded source (WeaviateRM) to skip bi-encoder stage
        # WeaviateRM sources already have embeddings in the vector DB, so we only need cross-encoder reranking
        self.skip_biencoder = self._is_preembedded_source(rm)
        if self.skip_biencoder:
            logging.info(
                "Detected pre-embedded source (WeaviateRM) - will skip bi-encoder and use cross-encoder reranking only"
            )

        self.retriever = Retriever(rm=rm, max_thread=self.args.max_thread_num)
        storm_persona_generator = StormPersonaGenerator(
            self.lm_configs.question_asker_lm  # type: ignore[arg-type]
        )
        self.storm_knowledge_curation_module = StormKnowledgeCurationModule(
            retriever=self.retriever,
            persona_generator=storm_persona_generator,
            conv_simulator_lm=self.lm_configs.conv_simulator_lm,  # type: ignore[arg-type]
            question_asker_lm=self.lm_configs.question_asker_lm,  # type: ignore[arg-type]
            max_search_queries_per_turn=self.args.max_search_queries_per_turn,
            search_top_k=self.args.search_top_k,
            max_conv_turn=self.args.max_conv_turn,
            max_thread_num=self.args.max_thread_num,
        )
        self.storm_outline_generation_module = StormOutlineGenerationModule(
            outline_gen_lm=self.lm_configs.outline_gen_lm  # type: ignore[arg-type]
        )
        self.storm_article_generation = StormArticleGenerationModule(
            article_gen_lm=self.lm_configs.article_gen_lm,  # type: ignore[arg-type]
            retrieve_top_k=self.args.retrieve_top_k,
            max_thread_num=self.args.max_thread_num,
            skip_biencoder=self.skip_biencoder,
        )
        self.storm_article_polishing_module = StormArticlePolishingModule(
            article_gen_lm=self.lm_configs.article_gen_lm,  # type: ignore[arg-type]
            article_polish_lm=self.lm_configs.article_polish_lm,  # type: ignore[arg-type]
        )

        self.lm_configs.init_check()
        self.apply_decorators()

    def _is_preembedded_source(self, rm) -> bool:
        """
        Check if the retrieval module is a pre-embedded source (like WeaviateRM).

        Pre-embedded sources already have vector embeddings stored in the database,
        so we don't need to re-embed with bi-encoder during article generation.
        We only need cross-encoder reranking for these sources.
        """
        # Import here to avoid circular imports
        from ..rm import WeaviateRM

        return isinstance(rm, WeaviateRM)

    def run_goal_planning(self) -> list:
        """Synthesis v2 goal planning (knowledge_storm/synthesis_v2.py): derive the questions the writing purpose
        requires and fold them into the purpose, so research (personas and questions), outline and section writing
        all target the goal; the article stage later checks they were answered. Call before research."""
        from .. import synthesis_v2 as v2

        if not v2.enabled("goal_plan") or not (self.args.writing_purpose or "").strip():
            return []
        subquestions = v2.plan_subquestions(self.lm_configs.outline_gen_lm, self.topic, self.args.writing_purpose)
        if subquestions:
            self.args.writing_purpose = v2.enrich_purpose(self.args.writing_purpose, subquestions)
            self.storm_article_generation.goal_subquestions = subquestions
            self.storm_knowledge_curation_module.goal_subquestions = subquestions
            FileIOHelper.dump_json(subquestions, os.path.join(self.article_output_dir, "goal_subquestions.json"))
        return subquestions

    def run_knowledge_curation_module(
        self,
        ground_truth_url: str = "None",
        callback_handler: BaseCallbackHandler = None,  # type: ignore[assignment]
    ) -> StormInformationTable:
        (
            information_table,
            conversation_log,
        ) = self.storm_knowledge_curation_module.research(  # type: ignore[misc]
            topic=self.topic,
            writing_purpose=self.args.writing_purpose,
            ground_truth_url=ground_truth_url,
            callback_handler=callback_handler,
            max_perspective=self.args.max_perspective,
            disable_perspective=False,
            return_conversation_log=True,
        )

        FileIOHelper.dump_json(
            conversation_log,
            os.path.join(self.article_output_dir, "conversation_log.json"),
        )
        information_table.dump_url_to_info(
            os.path.join(self.article_output_dir, "raw_search_results.json")
        )
        return information_table

    def run_outline_generation_module(
        self,
        information_table: StormInformationTable,
        callback_handler: BaseCallbackHandler = None,  # type: ignore[assignment]
    ) -> StormArticle:
        outline, draft_outline = self.storm_outline_generation_module.generate_outline(  # type: ignore[misc]
            topic=self.topic,
            writing_purpose=self.args.writing_purpose,
            information_table=information_table,
            return_draft_outline=True,
            callback_handler=callback_handler,
        )
        outline.dump_outline_to_file(
            os.path.join(self.article_output_dir, "storm_gen_outline.txt")
        )
        draft_outline.dump_outline_to_file(
            os.path.join(self.article_output_dir, "direct_gen_outline.txt")
        )
        return outline

    def run_article_generation_module(
        self,
        outline: StormArticle,
        information_table: StormInformationTable,
        callback_handler: BaseCallbackHandler = None,  # type: ignore[assignment]
    ) -> StormArticle:
        draft_article = self.storm_article_generation.generate_article(
            topic=self.topic,
            writing_purpose=self.args.writing_purpose,
            information_table=information_table,
            article_with_outline=outline,
            callback_handler=callback_handler,
        )
        draft_article.dump_article_as_plain_text(
            os.path.join(self.article_output_dir, "storm_gen_article.txt")
        )
        draft_article.dump_reference_to_file(
            os.path.join(self.article_output_dir, "url_to_info.json")
        )
        return draft_article

    def run_article_polishing_module(
        self, draft_article: StormArticle, remove_duplicate: bool = False
    ) -> StormArticle:
        polished_article = self.storm_article_polishing_module.polish_article(
            topic=self.topic,
            writing_purpose=self.args.writing_purpose,
            draft_article=draft_article,
            remove_duplicate=remove_duplicate,
        )
        FileIOHelper.write_str(
            polished_article.to_string(),
            os.path.join(self.article_output_dir, "storm_gen_article_polished.txt"),
        )
        # Polishing renumbers citations (reorder_reference_index: order of first
        # appearance), but url_to_info.json was written from the draft. Rewrite it
        # from the polished article so the citation numbers in the final text and
        # the reference mapping agree; keep the draft mapping for traceability.
        url_to_info_path = os.path.join(self.article_output_dir, "url_to_info.json")
        if os.path.exists(url_to_info_path):
            os.replace(
                url_to_info_path,
                os.path.join(self.article_output_dir, "url_to_info_draft.json"),
            )
        polished_article.dump_reference_to_file(url_to_info_path)
        return polished_article

    def post_run(self):
        """
        Post-run operations, including:
        1. Dumping the LLM call history.
        """
        llm_call_history = self.lm_configs.collect_and_reset_lm_history()
        with open(
            os.path.join(self.article_output_dir, "llm_call_history.jsonl"), "w"
        ) as f:
            for call in llm_call_history:
                if "kwargs" in call:
                    call.pop("kwargs")
                f.write(json.dumps(call) + "\n")

    def _load_information_table_from_local_fs(self, information_table_local_path):
        assert os.path.exists(information_table_local_path), makeStringRed(
            f"{information_table_local_path} not exists. Please set --do-research argument to prepare the conversation_log.json for this topic."
        )
        return StormInformationTable.from_conversation_log_file(
            information_table_local_path
        )

    def _load_outline_from_local_fs(self, topic, outline_local_path):
        assert os.path.exists(outline_local_path), makeStringRed(
            f"{outline_local_path} not exists. Please set --do-generate-outline argument to prepare the storm_gen_outline.txt for this topic."
        )
        return StormArticle.from_outline_file(topic=topic, file_path=outline_local_path)

    def _load_draft_article_from_local_fs(
        self, topic, draft_article_path, url_to_info_path
    ):
        assert os.path.exists(draft_article_path), makeStringRed(
            f"{draft_article_path} not exists. Please set --do-generate-article argument to prepare the storm_gen_article.txt for this topic."
        )
        assert os.path.exists(url_to_info_path), makeStringRed(
            f"{url_to_info_path} not exists. Please set --do-generate-article argument to prepare the url_to_info.json for this topic."
        )
        article_text = FileIOHelper.load_str(draft_article_path)
        references = FileIOHelper.load_json(url_to_info_path)
        return StormArticle.from_string(
            topic_name=topic, article_text=article_text, references=references
        )

    def run(
        self,
        topic: str,
        ground_truth_url: str = "",
        do_research: bool = True,
        do_generate_outline: bool = True,
        do_generate_article: bool = True,
        do_polish_article: bool = True,
        remove_duplicate: bool = False,
        callback_handler: BaseCallbackHandler = BaseCallbackHandler(),
    ):
        """
        Run the STORM pipeline.

        Args:
            topic: The topic to research.
            ground_truth_url: A ground truth URL including a curated article about the topic. The URL will be excluded.
            do_research: If True, research the topic through information-seeking conversation;
             if False, expect conversation_log.json and raw_search_results.json to exist in the output directory.
            do_generate_outline: If True, generate an outline for the topic;
             if False, expect storm_gen_outline.txt to exist in the output directory.
            do_generate_article: If True, generate a curated article for the topic;
             if False, expect storm_gen_article.txt to exist in the output directory.
            do_polish_article: If True, polish the article by adding a summarization section and (optionally) removing
             duplicated content.
            remove_duplicate: If True, remove duplicated content.
            callback_handler: A callback handler to handle the intermediate results.
        """
        assert (
            do_research
            or do_generate_outline
            or do_generate_article
            or do_polish_article
        ), makeStringRed(
            "No action is specified. Please set at least one of --do-research, --do-generate-outline, --do-generate-article, --do-polish-article"
        )

        self.topic = topic
        self.article_dir_name = truncate_filename(
            topic.replace(" ", "_").replace("/", "_")
        )
        self.article_output_dir = os.path.join(
            self.args.output_dir, self.article_dir_name
        )
        os.makedirs(self.article_output_dir, exist_ok=True)

        if do_research:
            self.run_goal_planning()

        # research module
        information_table: StormInformationTable = None  # type: ignore[assignment]
        if do_research:
            information_table = self.run_knowledge_curation_module(
                ground_truth_url=ground_truth_url, callback_handler=callback_handler
            )
        # outline generation module
        outline: StormArticle = None  # type: ignore[assignment]
        if do_generate_outline:
            # load information table if it's not initialized
            if information_table is None:
                information_table = self._load_information_table_from_local_fs(
                    os.path.join(self.article_output_dir, "conversation_log.json")
                )
            outline = self.run_outline_generation_module(
                information_table=information_table, callback_handler=callback_handler
            )

        # article generation module
        draft_article: StormArticle = None  # type: ignore[assignment]
        if do_generate_article:
            if information_table is None:
                information_table = self._load_information_table_from_local_fs(
                    os.path.join(self.article_output_dir, "conversation_log.json")
                )
            if outline is None:
                outline = self._load_outline_from_local_fs(
                    topic=topic,
                    outline_local_path=os.path.join(
                        self.article_output_dir, "storm_gen_outline.txt"
                    ),
                )
            draft_article = self.run_article_generation_module(
                outline=outline,
                information_table=information_table,
                callback_handler=callback_handler,
            )

        # article polishing module
        if do_polish_article:
            if draft_article is None:
                draft_article_path = os.path.join(
                    self.article_output_dir, "storm_gen_article.txt"
                )
                url_to_info_path = os.path.join(
                    self.article_output_dir, "url_to_info.json"
                )
                draft_article = self._load_draft_article_from_local_fs(
                    topic=topic,
                    draft_article_path=draft_article_path,
                    url_to_info_path=url_to_info_path,
                )
            self.run_article_polishing_module(
                draft_article=draft_article, remove_duplicate=remove_duplicate
            )
