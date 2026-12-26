import re
import unittest
from unittest.mock import Mock, patch

from src.answer import ABSTAIN, answer_question, build_passages, resolve_citations, standalone_query
from src.models import CodeChunk, Repository, SearchHit


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.chunk = CodeChunk("abc", "repo", "src/a b.py", "python", "function", "run",
                               None, 5, 7, "def run():\n    x = 1\n    return x\n")
        self.repo = Repository("repo", "https://github.com/a/b", "a" * 40)
        overview = patch("src.answer.project_overview", return_value=[])
        self.overview = overview.start()
        self.addCleanup(overview.stop)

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

    def test_leftover_source_references_are_rejected_beside_a_valid_one(self):
        passages = build_passages([self.chunk], self.repo.commit_sha)
        for fake in ["【S99†source】", "【S1†source】", "【S99, S98 lines】", "【12†L1-L5】", "【Source 2】",
                     "[S99†source】", "[Source 99]", "[source 3, lines 1-2]", "[Sources 1 and 2]"]:
            with self.subTest(fake=fake), self.assertRaises(ValueError):
                resolve_citations(f"Real [S1]. Fake {fake}", passages, self.repo)
        for code in ["data[source:10]", "x[source1]", "x[S99a]", "【note】", "[source](a.py)"]:
            with self.subTest(code=code):
                self.assertIn(code, resolve_citations(f"Real [S1]. {code}", passages, self.repo)[0])

    def test_code_subscripts_are_not_citations(self):
        passages = build_passages([self.chunk], self.repo.commit_sha)
        for code in ["list[Signer]", "Type[Serializer]", "d[SEP]", "Box[S]", "list[S3Client]"]:
            with self.subTest(code=code):
                text, citations = resolve_citations(f"Returns `{code}` [S1]", passages, self.repo)
                self.assertIn(f"`{code}` [src/a b.py:L5-L7]", text)
                self.assertEqual(len(citations), 1)
                with self.assertRaises(ValueError):
                    resolve_citations(f"Returns `{code}`", passages, self.repo)

    def test_abstention_tolerates_punctuation_but_not_extra_claims(self):
        for text in [ABSTAIN + ".", f"`{ABSTAIN}`", f"**{ABSTAIN}**\n"]:
            with self.subTest(text=text):
                self.assertEqual(resolve_citations(text, [], self.repo)[1], ())
        with self.assertRaises(ValueError):
            resolve_citations(ABSTAIN + ". It probably returns x.", [], self.repo)

    def test_documentation_links_open_the_view_with_line_anchors(self):
        doc = CodeChunk("doc", "repo", "README.md", "markdown", "section", "Install", None, 3, 4, "## Install\nrun\n")
        text, _ = resolve_citations("Run it [S1]", build_passages([doc], self.repo.commit_sha), self.repo)
        self.assertIn("/README.md?plain=1#L3-L4", text)

    @patch("src.answer.structural_context", return_value=[])
    @patch("src.answer.search")
    def test_docs_have_their_own_budget_and_leave_code_untouched(self, search, context):
        def section(name):
            return CodeChunk(name, "repo", name, "markdown", "section", "T", None, 1, 30, ("w" * 49 + "\n") * 30)
        conn, llm = Mock(), Mock()
        conn.execute.return_value.fetchone.return_value = {"commit_sha": self.repo.commit_sha}
        llm.complete.return_value = "Yes [S1]"
        for lines in (400, 250):
            code = [CodeChunk(str(i), "repo", f"{i}.py", "python", "function", "f", None, 1, lines,
                              "x = 12345\n" * lines) for i in range(6)]
            prompts = []
            for sections, overview in (([], []), ([section(f"docs/{i}.md") for i in range(3)], [section("README.md")])):
                search.side_effect = lambda *args, docs=False, **kwargs: [
                    SearchHit(c) for c in (sections if docs else code)]
                self.overview.return_value = overview
                answer_question(conn, self.repo, "question", Mock(), llm)
                prompts.append(llm.complete.call_args.args[0][1]["content"])
            with self.subTest(lines=lines):
                self.assertTrue(prompts[1].startswith(prompts[0]))
                added = prompts[1][len(prompts[0]):]
                for name in ("README.md", "docs/0.md", "docs/1.md", "docs/2.md"):
                    self.assertIn(f"] {name} (T)", added)
                self.assertEqual(added.count("\n30: "), 4)  # Every section is complete.
                ids = [int(n) for n in re.findall(r"^\[S(\d+)\] ", prompts[1], re.MULTILINE)]
                self.assertEqual(ids, list(range(1, len(ids) + 1)))

    @patch("src.answer.structural_context", return_value=[])
    @patch("src.answer.search")
    def test_readme_opening_is_always_supplied(self, search, context):
        search.side_effect = lambda *args, docs=False, **kwargs: [] if docs else [SearchHit(self.chunk)]
        self.overview.return_value = [CodeChunk("doc", "repo", "README.md", "markdown", "section", "Tool", None,
                                                1, 2, "# Tool\nIt signs data.\n")]
        conn, llm = Mock(), Mock()
        conn.execute.return_value.fetchone.return_value = {"commit_sha": self.repo.commit_sha}
        llm.complete.return_value = "It signs data [S2]"
        result = answer_question(conn, self.repo, "What is this project for?", Mock(), llm)
        self.assertEqual(result.citations[0].file_path, "README.md")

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
