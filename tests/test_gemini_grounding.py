import os
import unittest
from unittest import mock

from knowledge_storm import gemini_grounding as gg

GATEWAY_ENV = {"GEMINI_URL": "https://gateway.example.com/gemini", "GEMINI_VERTEX_PROJECT": "proj"}


def grounding_response(chunks, supports, queries=("q1", "q2")):
    return {
        "candidates": [{
            "content": {"parts": [{"text": "answer"}]},
            "groundingMetadata": {
                "webSearchQueries": list(queries),
                "groundingChunks": [{"web": {"uri": u, "title": t}} for u, t in chunks],
                "groundingSupports": [{"segment": {"text": s}, "groundingChunkIndices": idx} for s, idx in supports],
            },
        }]
    }


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


def make_client(mode, response, pages=None, resolved=None, k=3, **kw):
    posts = []

    def post(url, headers=None, json=None, timeout=None):
        posts.append({"url": url, "json": json})
        return response if isinstance(response, FakeResponse) else response.pop(0)

    resolved = resolved or {}
    with mock.patch.dict(os.environ, GATEWAY_ENV, clear=False):
        client = gg.GeminiGroundingSearch(
            mode=mode, k=k, headers_provider=lambda: {"Authorization": "Bearer t"},
            page_fetcher=lambda urls: {u: pages[u] for u in urls if pages and u in pages},
            resolver=lambda u: resolved.get(u), post=post, **kw)
    return client, posts


class ModeTest(unittest.TestCase):
    def test_patent_mode_allows_only_patent_domain(self):
        m = gg.build_modes()["patent"]
        self.assertTrue(gg.domain_allowed("https://patents.google.com/patent/US1", m))
        self.assertFalse(gg.domain_allowed("https://www.google.com/search?q=x", m))
        self.assertFalse(gg.domain_allowed("https://example.com/patents.google.com", m))

    def test_web_mode_exclude_list(self):
        with mock.patch.dict(os.environ, {"GROUNDING_EXCLUDE_DOMAINS": "researchgate.net, Taobao.com"}):
            m = gg.build_modes()["web"]
        self.assertFalse(gg.domain_allowed("https://www.researchgate.net/x", m))
        self.assertFalse(gg.domain_allowed("https://world.taobao.com/x", m))
        self.assertTrue(gg.domain_allowed("https://pmc.ncbi.nlm.nih.gov/x", m))

    def test_unknown_mode(self):
        with mock.patch.dict(os.environ, GATEWAY_ENV, clear=False):
            with self.assertRaises(ValueError):
                gg.GeminiGroundingSearch(mode="paper")

    def test_split_text_respects_chunk_size(self):
        text = ("Sentence number one is here. " * 80).strip()
        parts = gg.split_text(text, 200)
        self.assertTrue(all(len(p) <= 200 for p in parts))
        self.assertGreater(len(parts), 5)


class SearchPipelineTest(unittest.TestCase):
    def test_orders_by_support_fetches_and_falls_back(self):
        resp = FakeResponse(200, grounding_response(
            chunks=[("r://a", "a.org"), ("r://b", "b.org"), ("r://c", "c.org")],
            supports=[("Claim about B, long enough to be a useful fallback snippet for the writer.", [1]),
                      ("Second claim about B.", [1]), ("Claim about A.", [0])]))
        pages = {"https://a.org/p": {"snippets": ["page text A " * 20], "title": "Page A"}}
        client, posts = make_client("web", resp, pages=pages,
                                    resolved={"r://a": "https://a.org/p", "r://b": "https://b.org/p", "r://c": None})
        out = client.search("natural colorants")
        self.assertEqual([r["url"] for r in out], ["https://b.org/p", "https://a.org/p"])  # B has 2 supports
        self.assertFalse(out[0]["meta"]["page_fetched"])  # B: fallback to grounding segments
        self.assertIn("Claim about B", out[0]["snippets"][0])
        self.assertEqual(out[1]["title"], "Page A")
        self.assertTrue(out[1]["meta"]["page_fetched"])
        self.assertEqual(client.stats.unresolved, 1)
        body = posts[0]["json"]
        self.assertEqual(body["tools"], [{"googleSearch": {}}])
        self.assertEqual(body["generationConfig"]["thinkingConfig"]["thinkingLevel"], "LOW")
        self.assertIn("natural colorants", body["contents"][0]["parts"][0]["text"])

    def test_patent_mode_drops_other_domains_and_respects_k(self):
        chunks = [(f"r://{i}", "google.com") for i in range(5)]
        resolved = {"r://0": "https://www.google.com/x", **{f"r://{i}": f"https://patents.google.com/patent/US{i}" for i in range(1, 5)}}
        resp = FakeResponse(200, grounding_response(chunks, [("Patent claim text for this source.", [i]) for i in range(5)]))
        client, posts = make_client("patent", resp, resolved=resolved, k=2)
        out = client.search("toothpaste colorant")
        self.assertEqual(len(out), 2)
        self.assertTrue(all("patents.google.com" in r["url"] for r in out))
        self.assertEqual(client.stats.domain_filtered, 1)
        prompt = posts[0]["json"]["contents"][0]["parts"][0]["text"]
        self.assertIn("site:patents.google.com", prompt)
        self.assertIn("at most 4 searches", prompt)

    def test_exclude_urls_and_quality_gate(self):
        resp = FakeResponse(200, grounding_response(
            [("r://a", "a.org"), ("r://b", ""), ("r://c", "c.org")],
            [("Text about A.", [0]), ("short", [1]), ("Text about C.", [2])]))
        client, _ = make_client("web", resp, resolved={"r://a": "https://a.org", "r://b": "https://b.org", "r://c": "https://c.org"})
        # b has no title and only a 5-char fallback snippet -> dropped by source_quality? title falls back to host
        out = client.search("q", exclude_urls=["https://a.org"])
        urls = [r["url"] for r in out]
        self.assertNotIn("https://a.org", urls)
        self.assertIn("https://c.org", urls)

    def test_retries_then_gives_up_on_client_error(self):
        responses = [FakeResponse(429, text="rate"), FakeResponse(200, grounding_response([("r://a", "a.org")], [("A text.", [0])]))]
        client, posts = make_client("web", responses, resolved={"r://a": "https://a.org"})
        with mock.patch.object(gg.time, "sleep"):
            out = client.search("q")
        self.assertEqual(len(posts), 2)
        self.assertEqual(len(out), 1)
        client2, posts2 = make_client("web", FakeResponse(400, text="bad"), resolved={})
        with mock.patch.object(gg.time, "sleep"):
            self.assertEqual(client2.search("q"), [])
        self.assertEqual(len(posts2), 1)
        self.assertEqual(client2.stats.failed_calls, 1)

    def test_enterprise_tool_spec(self):
        client, posts = make_client("web", FakeResponse(200, grounding_response([], [])), tool="enterprise_web_search")
        client.search("q")
        self.assertEqual(posts[0]["json"]["tools"], [{"enterpriseWebSearch": {}}])

    def test_search_many_dedups(self):
        payload = grounding_response([("r://a", "a.org")], [("A text.", [0])])
        client, _ = make_client("web", FakeResponse(200, payload), resolved={"r://a": "https://a.org"})
        out = client.search_many(["q1", "q2", ""])
        self.assertEqual([r["url"] for r in out], ["https://a.org"])

    def test_rm_wrapper_interface(self):
        payload = grounding_response([("r://a", "a.org")], [("A text.", [0])])
        with mock.patch.dict(os.environ, GATEWAY_ENV, clear=False):
            rm = gg.GeminiGroundingRM(mode="web", k=2, headers_provider=lambda: {}, page_fetcher=lambda u: {},
                                      resolver=lambda u: "https://a.org", post=lambda *a, **k: FakeResponse(200, payload))
        out = rm.forward(["q1", "q2"])
        self.assertEqual(out[0]["url"], "https://a.org")
        for key in ("title", "description", "snippets", "url"):
            self.assertIn(key, out[0])
        self.assertEqual(rm.get_usage_and_reset(), {"GeminiGroundingRM[web]": 2})


class BackendFactoryTest(unittest.TestCase):
    def test_default_is_google_cse(self):
        from knowledge_storm import search_backends as sb

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WEB_SEARCH_BACKEND", None)
            self.assertEqual(sb.search_backend("web"), "google_cse")

    def test_gemini_backend_builds_grounding_rm(self):
        from knowledge_storm import search_backends as sb

        with mock.patch.dict(os.environ, dict(GATEWAY_ENV, PATENT_SEARCH_BACKEND="gemini_grounding")):
            rm = sb.make_search_rm("patent", 8)
        self.assertIsInstance(rm, gg.GeminiGroundingRM)
        self.assertEqual(rm.mode, "patent")
        self.assertEqual(rm.k, 8)

    def test_bad_backend_value(self):
        from knowledge_storm import search_backends as sb

        with mock.patch.dict(os.environ, {"WEB_SEARCH_BACKEND": "bing"}):
            with self.assertRaises(ValueError):
                sb.search_backend("web")


if __name__ == "__main__":
    unittest.main()
