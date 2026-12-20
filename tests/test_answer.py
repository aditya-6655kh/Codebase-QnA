import unittest
from unittest.mock import Mock, patch

from src.answer import ABSTAIN, answer_question, build_passages, resolve_citations, standalone_query
from src.models import CodeChunk, Repository, SearchHit


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.chunk = CodeChunk("abc", "repo", "src/a b.py", "python", "function", "run",
                               None, 5, 7, "def run():\n    x = 1\n    return x\n")
        self.repo = Repository("repo", "https://github.com/a/b", "a" * 40)

    def test_excerpt_cites_only_supplied_complete_lines(self):
        passages = build_passages([self.chunk, self.chunk], self.repo.commit_sha, per_source=60)
        self.assertEqual(len(passages), 1)
        self.assertLess(passages[0].citation.end_line, 7)
        self.assertEqual(passages[0].citation.start_line, 5)

    def test_citations_render_trusted_metadata_and_pinned_permalink(self):
        passages = build_passages([self.chunk], self.repo.commit_sha)
        text, citations = resolve_citations("It returns x. [S1]", passages, self.repo)
        self.assertIn("src/a b.py:L5-L7", text)
        self.assertIn("/blob/" + "a" * 40 + "/src/a%20b.py#L5-L7", text)
        self.assertEqual(citations[0].chunk_id, "abc")

    def test_missing_unknown_and_malformed_ids_are_rejected(self):
        passages = build_passages([self.chunk], self.repo.commit_sha)
        for text in ["It returns x.", "It returns x. [S99]", "Yes [S1] [S2]", "Yes [S1-extra]"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                resolve_citations(text, passages, self.repo)

    def test_provider_decorations_never_supply_trusted_line_numbers(self):
        passages = build_passages([self.chunk], self.repo.commit_sha)
        for marker in ["【S1】", "[S1†195‑199]", "【S1†L9999-L10000】", "[S1, S1: 5–7]"]:
            text, citations = resolve_citations("Returns x. " + marker, passages, self.repo)
            self.assertIn("src/a b.py:L5-L7", text)
            self.assertEqual((citations[0].start_line, citations[0].end_line), (5, 7))
            self.assertNotIn("9999", text)

    def test_decorated_unknown_ids_are_still_rejected(self):
        passages = build_passages([self.chunk], self.repo.commit_sha)
        with self.assertRaises(ValueError):
            resolve_citations("Returns x. [S1] 【S99†L1-L2】", passages, self.repo)

    @patch("src.answer.structural_context", return_value=[])
    @patch("src.answer.search")
    def test_invalid_answer_gets_one_repair_and_still_rejects_unknown_ids(self, search, context):
        search.return_value = [SearchHit(self.chunk)]
        conn, llm = Mock(), Mock()
        conn.execute.return_value.fetchone.return_value = {"commit_sha": self.repo.commit_sha}
        llm.complete.side_effect = ["Unknown [S99]", "It returns x [S1]"]
        result = answer_question(conn, self.repo, "question", Mock(), llm)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(llm.complete.call_count, 2)
        llm.complete.reset_mock(side_effect=True)
        llm.complete.side_effect = ["Unknown [S99]", "Still unknown [S99]"]
        with self.assertRaises(ValueError):
            answer_question(conn, self.repo, "question", Mock(), llm)
        self.assertEqual(llm.complete.call_count, 2)

    def test_abstention_needs_no_citation(self):
        text, citations = resolve_citations(ABSTAIN, [], self.repo)
        self.assertIn("not provide enough evidence", text)
        self.assertEqual(citations, ())

    def test_followup_rewrite_and_first_question(self):
        llm = Mock()
        self.assertEqual(standalone_query(llm, "What is run?", []), "What is run?")
        llm.complete.assert_not_called()
        llm.complete.return_value = "How does run return its value?"
        self.assertEqual(standalone_query(llm, "How does it do that?", [("What is run?", "A function")]),
                         "How does run return its value?")

    @patch("src.answer.structural_context", return_value=[])
    @patch("src.answer.search")
    def test_full_answer_orchestration_without_network(self, search, context):
        search.return_value = [SearchHit(self.chunk)]
        conn, embedder, llm = Mock(), Mock(), Mock()
        conn.execute.return_value.fetchone.return_value = {"commit_sha": self.repo.commit_sha}
        llm.complete.return_value = "It returns x. [S1]"
        result = answer_question(conn, self.repo, "What does run return?", embedder, llm)
        self.assertEqual(len(result.citations), 1)
        self.assertIn("L5-L7", result.text)
        embedder.query.assert_called_once_with("What does run return?")

    def test_reindexed_repository_cannot_mix_old_citations_with_new_code(self):
        conn = Mock()
        conn.execute.return_value.fetchone.return_value = {"commit_sha": "b" * 40}
        with self.assertRaisesRegex(ValueError, "reindexed"):
            answer_question(conn, self.repo, "question", Mock(), Mock())


if __name__ == "__main__":
    unittest.main()
