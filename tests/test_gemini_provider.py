import os
import unittest
from unittest import mock

from knowledge_storm.model_config import (
    DEFAULT_GEMINI_MODEL,
    llm_provider,
    resolve_model,
    structured_output_method,
)

GATEWAY_ENV = {
    "GEMINI_URL": "https://gateway.example.com/gemini/",
    "GEMINI_VERTEX_PROJECT": "proj",
    "GEMINI_VERTEX_LOCATION": "global",
    "AZURE_CUSTOM_HEADERS": '{"userid": "u1", "project-name": "p1"}',
}


class GeminiProviderSelectionTest(unittest.TestCase):
    def test_selected_by_llm_provider_or_api_type(self):
        self.assertEqual(llm_provider({"LLM_PROVIDER": "gemini"}), "gemini")
        self.assertEqual(llm_provider({"OPENAI_API_TYPE": "gemini"}), "gemini")
        # LLM_PROVIDER wins over OPENAI_API_TYPE
        self.assertEqual(llm_provider({"LLM_PROVIDER": "gemini", "OPENAI_API_TYPE": "azure"}), "gemini")
        self.assertEqual(llm_provider({"LLM_PROVIDER": "azure", "OPENAI_API_TYPE": "openai"}), "azure")

    def test_model_resolution(self):
        env = {"LLM_PROVIDER": "gemini", "DEPLOYMENT_NAME": "GPT-52-2025-12-11"}
        self.assertEqual(resolve_model("storm_outline_gen", environ=env), DEFAULT_GEMINI_MODEL)
        self.assertEqual(resolve_model("router", environ=dict(env, GEMINI_MODEL="gemini-4-neon")), "gemini-4-neon")
        env["ROUTER_DEPLOYMENT_NAME"] = "gemini-4-carbon"
        self.assertEqual(resolve_model("router", environ=env), "gemini-4-carbon")

    def test_structured_output_method(self):
        self.assertEqual(structured_output_method({"LLM_PROVIDER": "gemini"}), "function_calling")
        self.assertIsNone(structured_output_method({}))


class GeminiGatewayTest(unittest.TestCase):
    def test_urls(self):
        from knowledge_storm import gemini_gateway as gg

        with mock.patch.dict(os.environ, GATEWAY_ENV, clear=False):
            os.environ.pop("GEMINI_API_VERSION", None)
            self.assertEqual(
                gg.openai_compat_base_url(),
                "https://gateway.example.com/gemini/v1/projects/proj/locations/global/endpoints/openapi",
            )
            self.assertTrue(gg.native_generate_url("gemini-4-argon").endswith(
                "/v1/projects/proj/locations/global/publishers/google/models/gemini-4-argon:generateContent"))
        self.assertEqual(gg.litellm_model_name("gemini-4-argon"), "openai/gemini-4-argon")
        self.assertEqual(gg.litellm_model_name("openai/gemini-4-argon"), "openai/gemini-4-argon")

    def test_missing_url_fails_clearly(self):
        from knowledge_storm import gemini_gateway as gg

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_URL", None)
            with self.assertRaises(RuntimeError):
                gg.openai_compat_base_url()

    def test_public_api_key_for_grounding(self):
        from knowledge_storm import gemini_gateway as gg

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=False):
            for var in ("GEMINI_URL", "GEMINI_API_BASE"):
                os.environ.pop(var, None)
            self.assertTrue(gg.uses_public_api())
            self.assertEqual(gg.native_generate_url("gemini-4-argon"),
                             "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-argon:generateContent")
            self.assertEqual(gg.request_headers(), {"x-goog-api-key": "k", "Content-Type": "application/json"})
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k", **GATEWAY_ENV}, clear=False):
            self.assertFalse(gg.uses_public_api())  # a configured gateway wins
            self.assertIn("/publishers/google/models/", gg.native_generate_url("gemini-4-argon"))

    def test_litellm_normalization_adds_thinking_headroom(self):
        from knowledge_storm.lm import _normalize_litellm_request_kwargs

        with mock.patch.dict(os.environ, {"GEMINI_THINKING_HEADROOM": "6000", "GEMINI_REASONING_EFFORT": "medium"}):
            out = _normalize_litellm_request_kwargs(
                {"model": "openai/gemini-4-argon", "max_tokens": 5000, "temperature": 0.1, "top_p": 0.9})
        self.assertEqual(out["max_tokens"], 11000)
        self.assertNotIn("temperature", out)
        self.assertNotIn("top_p", out)
        self.assertEqual(out["reasoning_effort"], "medium")

    def test_litellm_model_injects_fresh_bearer_token(self):
        from knowledge_storm import lm

        calls = []

        def fake_completion(request, cache=None):
            import ujson

            calls.append(ujson.loads(request))
            resp = mock.MagicMock()
            resp.json.return_value = {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}
            resp.__getitem__.side_effect = lambda k: {"choices": [{"text": "ok"}]}[k]
            resp.get.return_value = {}
            return resp

        tokens = iter(["tok-1", "tok-2"])
        model = lm.LitellmModel(model="openai/gemini-4-argon", api_base="https://x/openapi",
                                bearer_token_provider=lambda: next(tokens), max_tokens=10)
        with mock.patch.object(lm, "litellm_completion", side_effect=fake_completion):
            model("hi")
            model("hi again")
        self.assertEqual([c["api_key"] for c in calls], ["tok-1", "tok-2"])

    def test_storm_gemini_branch_builds_all_roles(self):
        from knowledge_storm.storm_wiki.engine import STORMWikiLMConfigs

        env = dict(GATEWAY_ENV, LLM_PROVIDER="gemini", GEMINI_MODEL="gemini-4-argon",
                   STORM_ARTICLE_GEN_DEPLOYMENT_NAME="gemini-4-neon", COGNITIVE_SERVICES="https://scope/.default")
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch("knowledge_storm.gemini_gateway.bearer_token_provider", return_value=lambda: "tok"):
            for k in ("LLM_DEPLOYMENT_OVERRIDE", "STORM_OUTLINE_GEN_DEPLOYMENT_NAME"):
                os.environ.pop(k, None)
            cfg = STORMWikiLMConfigs()
            cfg.init_openai_model(openai_type="gemini")
        self.assertEqual(cfg.outline_gen_lm.model, "openai/gemini-4-argon")
        self.assertEqual(cfg.article_gen_lm.model, "openai/gemini-4-neon")
        self.assertTrue(cfg.article_gen_lm.kwargs["api_base"].endswith("/endpoints/openapi"))
        self.assertIsNotNone(cfg.article_gen_lm._bearer_token_provider)


if __name__ == "__main__":
    unittest.main()
