import unittest

from src.retrieval.search import lexical_query


class LexicalQueryTests(unittest.TestCase):
    def test_drops_question_and_function_words(self):
        self.assertEqual(lexical_query("How does TimestampSigner enforce max_age?"),
                         "timestampsigner | enforce | max_age")

    def test_original_behaviour_available_for_ablation(self):
        self.assertEqual(lexical_query("How does it work?", drop_stopwords=False),
                         "how | does | it | work")

    def test_only_stopwords_gives_empty_query(self):
        self.assertEqual(lexical_query("What is it and how does it do that?"), "")

    def test_deduplicates_and_keeps_first_order(self):
        self.assertEqual(lexical_query("sign the key, then sign again"), "sign | key")


if __name__ == "__main__":
    unittest.main()
