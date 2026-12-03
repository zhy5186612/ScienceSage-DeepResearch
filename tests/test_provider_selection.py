import os
import unittest
from unittest import mock

from knowledge_storm.model_config import DEFAULT_OPENAI_MODEL, llm_provider, resolve_model


class ProviderSelectionTest(unittest.TestCase):
    def test_default_provider_is_azure(self):
        self.assertEqual(llm_provider({}), "azure")
        self.assertEqual(llm_provider({"OPENAI_API_TYPE": "azure"}), "azure")

    def test_openai_provider(self):
        self.assertEqual(llm_provider({"OPENAI_API_TYPE": "OpenAI"}), "openai")

    def test_azure_resolution_unchanged(self):
        env = {"DEPLOYMENT_NAME": "GPT-52-2025-12-11"}
        self.assertEqual(resolve_model("storm_outline_gen", environ=env), "GPT-52-2025-12-11")
        self.assertEqual(resolve_model("router", environ={}), "GPT-5-2025-08-07")

    def test_openai_ignores_azure_defaults(self):
        env = {"OPENAI_API_TYPE": "openai", "DEPLOYMENT_NAME": "GPT-52-2025-12-11"}
        self.assertEqual(resolve_model("router", environ=env), DEFAULT_OPENAI_MODEL)
        self.assertEqual(resolve_model("storm_outline_gen", environ=dict(env, OPENAI_MODEL="gpt-5-mini")), "gpt-5-mini")

    def test_openai_explicit_override_wins(self):
        env = {"OPENAI_API_TYPE": "openai", "OPENAI_MODEL": "gpt-4o", "LLM_DEPLOYMENT_OVERRIDE": "gpt-5"}
        self.assertEqual(resolve_model("screening", environ=env), "gpt-5")
        env["ROUTER_DEPLOYMENT_NAME"] = "gpt-4.1-mini"
        self.assertEqual(resolve_model("router", environ=env), "gpt-4.1-mini")


class StormOpenAIBranchTest(unittest.TestCase):
    def test_openai_branch_builds_all_roles(self):
        from knowledge_storm.storm_wiki.engine import STORMWikiLMConfigs

        env = {"OPENAI_API_TYPE": "openai", "OPENAI_MODEL": "gpt-4o", "STORM_ARTICLE_GEN_DEPLOYMENT_NAME": "gpt-5", "OPENAI_API_KEY": "sk-test"}
        with mock.patch.dict(os.environ, env, clear=False):
            for k in ("LLM_DEPLOYMENT_OVERRIDE", "STORM_OUTLINE_GEN_DEPLOYMENT_NAME"):
                os.environ.pop(k, None)
            cfg = STORMWikiLMConfigs()
            cfg.init_openai_model(openai_type="openai")
        self.assertEqual(cfg.outline_gen_lm.model, "gpt-4o")
        self.assertEqual(cfg.article_gen_lm.model, "gpt-5")
        self.assertEqual(cfg.article_gen_lm.kwargs.get("api_key"), "sk-test")


if __name__ == "__main__":
    unittest.main()
