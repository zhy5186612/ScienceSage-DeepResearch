import json
import os
import tempfile
import unittest
from types import SimpleNamespace

from knowledge_storm.storm_wiki.engine import STORMWikiRunner


class _FakeArticle:
    def __init__(self, mapping):
        self.mapping = mapping

    def to_string(self):
        return "# Section\\n\\nText.[1]"

    def dump_reference_to_file(self, path):
        with open(path, "w") as f:
            json.dump({"url_to_unified_index": self.mapping, "url_to_info": {}}, f)


class PolishReferenceDumpTest(unittest.TestCase):
    def test_url_to_info_rewritten_after_polishing(self):
        with tempfile.TemporaryDirectory() as d:
            draft_path = os.path.join(d, "url_to_info.json")
            with open(draft_path, "w") as f:
                json.dump({"url_to_unified_index": {"u": 2}, "url_to_info": {}}, f)
            runner = STORMWikiRunner.__new__(STORMWikiRunner)
            runner.article_output_dir = d
            runner.topic = "t"
            runner.args = SimpleNamespace(writing_purpose="")
            runner.storm_article_polishing_module = SimpleNamespace(polish_article=lambda **kw: _FakeArticle({"u": 1}))
            runner.run_article_polishing_module(draft_article=None)
            self.assertEqual(json.load(open(draft_path))["url_to_unified_index"], {"u": 1})
            self.assertEqual(json.load(open(os.path.join(d, "url_to_info_draft.json")))["url_to_unified_index"], {"u": 2})


if __name__ == "__main__":
    unittest.main()
