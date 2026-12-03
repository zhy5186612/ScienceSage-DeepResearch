import unittest

from knowledge_storm.model_config import genai_headers


class GenaiHeadersTest(unittest.TestCase):
    def test_json_env_wins(self):
        env = {"AZURE_CUSTOM_HEADERS": '{"userid": "a@b.c", "project-name": "P"}', "GENAI_USERID": "x"}
        self.assertEqual(genai_headers(env), {"userid": "a@b.c", "project-name": "P"})

    def test_individual_vars(self):
        self.assertEqual(genai_headers({"GENAI_USERID": "u", "GENAI_PROJECT_NAME": "p"}), {"userid": "u", "project-name": "p"})

    def test_empty_for_public_endpoints(self):
        self.assertEqual(genai_headers({}), {})

    def test_bad_json_falls_back(self):
        self.assertEqual(genai_headers({"AZURE_CUSTOM_HEADERS": "{oops", "GENAI_USERID": "u"}), {"userid": "u"})


if __name__ == "__main__":
    unittest.main()
