import unittest

from knowledge_storm.utils import ArticleTextProcessing as ATP

ARTICLE = """# Opacity

Whiteness is measured with CIE L*a*b* [8].
| Formulation | L* |
|---|---|
| Gum | 90 [8] |
When negotiating layouts, designers recommend [3].

Second paragraph [4].

```mermaid
graph TD
# not a heading inside a fence
A --> B
```
$$
x = 1
$$
## Sub
Text [1]."""


class ArticleMarkdownSpacingTest(unittest.TestCase):
    def test_parse_keeps_paragraphs_and_separates_tables(self):
        d = ATP.parse_article_into_dict(ARTICLE)
        content = d["Opacity"]["content"]
        self.assertIn("[8].\n\n| Formulation | L* |", content)
        self.assertIn("| Gum | 90 [8] |\n\nWhen negotiating", content)
        self.assertIn("[3].\n\nSecond paragraph [4].", content)
        self.assertIn("```mermaid\ngraph TD\n# not a heading inside a fence\nA --> B\n```", content)
        self.assertIn("```\n\n$$\nx = 1\n$$", content)
        self.assertEqual(list(d["Opacity"]["subsections"]), ["Sub"])
        self.assertNotIn("not a heading inside a fence", d["Opacity"]["subsections"])

    def test_ensure_block_spacing_idempotent(self):
        once = ATP.ensure_block_spacing("a\n| x |\n|---|\nb")
        self.assertEqual(once, "a\n\n| x |\n|---|\n\nb")
        self.assertEqual(ATP.ensure_block_spacing(once), once)

    def test_storm_article_roundtrip(self):
        from knowledge_storm.storm_wiki.modules.storm_dataclass import StormArticle

        art = StormArticle.from_string("Topic", ARTICLE, references={"url_to_unified_index": {}, "url_to_info": {}})
        text = art.to_string()
        self.assertIn("| Gum | 90 [8] |\n\nWhen negotiating", text)
        self.assertIn("## Sub", text)


if __name__ == "__main__":
    unittest.main()
