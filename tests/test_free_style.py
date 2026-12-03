import unittest

from knowledge_storm import prompt_styles


class FreeStyleTest(unittest.TestCase):
    def setUp(self):
        self.style = prompt_styles.load("Free")

    def test_freeform_and_listed_after_wiki_and_jtbd(self):
        self.assertEqual(self.style.outline_style, "freeform")
        self.assertEqual(self.style.scaffold, [])
        self.assertFalse(self.style.hidden)
        ids = [s["id"] for s in prompt_styles.list_styles()]
        self.assertEqual(ids[:3], ["wikipedia", "JTBDbyConsumer", "Free"])

    def test_no_wikipedia_framing(self):
        for key in (
            "storm_wiki.persona_generator.GenPersona",
            "storm_wiki.knowledge_curation.AskQuestion",
            "storm_wiki.knowledge_curation.AskQuestionWithPersona",
            "storm_wiki.knowledge_curation.AnswerQuestion",
            "storm_wiki.outline_generation.WritePageOutline",
            "storm_wiki.outline_generation.WritePageOutlineFromConv",
            "storm_wiki.article_generation.WriteSection",
            "storm_wiki.article_polish.WriteLeadSection",
            "collaborative_storm.article_generation.WriteSection",
            "collaborative_storm.warmstart_hierarchical_chat.GenerateWarmStartOutline",
        ):
            text = self.style.prompt(key)
            self.assertTrue(text, key)
            self.assertNotIn("wikipedia", text.lower(), key)

    def test_inherits_other_prompts(self):
        wiki = prompt_styles.load("wikipedia")
        key = "storm_wiki.article_polish.PolishPage"
        self.assertEqual(self.style.prompt(key), wiki.prompt(key))

    def test_answer_first_lead(self):
        self.assertIn("**Key findings**", self.style.prompt("storm_wiki.article_polish.WriteLeadSection"))


if __name__ == "__main__":
    unittest.main()
