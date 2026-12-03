import unittest

from knowledge_storm.utils import ArticleTextProcessing as ATP

SECTION = """## Opacity

Whiteness is quantified with CIE L*a*b* [8, 3].
| Formulation | Opacifier | L* |
|---|---|---|
| Gum Detoxify | Contains TiO2 (0.2–0.5 wt%) | 90 [8] |
| Colgate Elixir | Calcium pyrophosphate | 80 [8] |

```mermaid
graph TD
I -->|Cu Substituted E141ii pH 5.5 to 8.0| J[Stable green]
```

$$
ROI = \\frac{V}{C} \\times 100\\%
$$

- Curcumin is stable between pH 3.0 and 6.5
- Chlorophyll degrades below pH 4.0 [7][7]

Formulators therefore prefer copper chlorophyllin [7]. The remaining options are being eval"""


class CleanUpSectionRichContentTest(unittest.TestCase):
    def setUp(self):
        self.out = ATP.clean_up_section(SECTION)

    def test_table_rows_with_decimals_survive_and_stay_together(self):
        self.assertIn("| Gum Detoxify | Contains TiO2 (0.2–0.5 wt%) | 90 [8] |\n| Colgate Elixir |", self.out)

    def test_mermaid_block_untouched(self):
        self.assertIn("```mermaid\ngraph TD\nI -->|Cu Substituted E141ii pH 5.5 to 8.0| J[Stable green]\n```", self.out)

    def test_display_math_untouched(self):
        self.assertIn("$$\nROI = \\frac{V}{C} \\times 100\\%\n$$", self.out)

    def test_list_items_not_truncated_and_citations_deduplicated(self):
        self.assertIn("- Curcumin is stable between pH 3.0 and 6.5", self.out)
        self.assertIn("- Chlorophyll degrades below pH 4.0 [7]", self.out)
        self.assertNotIn("[7][7]", self.out)

    def test_grouped_citations_split(self):  # same as the previous implementation: "[8, 3]" -> "[8] [3]"
        self.assertIn("Whiteness is quantified with CIE L*a*b* [8] [3].", self.out)

    def test_only_final_incomplete_sentence_removed(self):
        self.assertTrue(self.out.endswith("Formulators therefore prefer copper chlorophyllin [7]."))

    def test_summary_section_still_removed(self):
        out = ATP.clean_up_section("Body text [1].\n# Summary\nIn short, things.\n| a | b |\n## Next\nMore [2].")
        self.assertNotIn("In short", out)
        self.assertNotIn("| a | b |", out)
        self.assertIn("## Next", out)

    def test_plain_prose_behaviour_unchanged(self):
        self.assertEqual(ATP.clean_up_section("First [1, 2].\n\nSecond sentence [2]. Trailing"),
                         "First [1] [2].\n\nSecond sentence [2].")


if __name__ == "__main__":
    unittest.main()
