import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from src.ingestion.clone import normalize_url
from src.ingestion.filter import doc_files, is_document, python_files


class FilterTests(unittest.TestCase):
    def test_file_size_check_uses_open_handle_instead_of_pathlib_stat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_bytes(b"x = 1\n")
            with patch.object(Path, "stat", side_effect=AssertionError("Path.stat must not be used")):
                self.assertEqual(list(python_files(root)), [("a.py", "x = 1\n")])

    def test_only_small_utf8_python_outside_skipped_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_bytes(b"x = 1\r\n")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "bad.py").write_text("x = 1")
            (root / "binary.py").write_bytes(b"abc\x00def")
            (root / "invalid.py").write_bytes(b"\xff\xfe")
            (root / "large.py").write_text("x" * 100)
            (root / "poetry.lock").write_text("lock")
            (root / "empty.py").write_text(" \n")
            self.assertEqual(list(python_files(root, 20)), [("a.py", "x = 1\r\n")])

    def test_ambiguous_folder_names_are_skipped_only_when_generated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kept = ["docs/dist", "env", "pkg/vendor", "src/build", "src/env"]
            dropped = ["build", "dist", "vendor", "myenv", "tools/env", "old/lib/site-packages", "a/node_modules", "a/.venv"]
            for folder in kept + dropped:
                (root / folder).mkdir(parents=True)
                (root / folder / "a.py").write_bytes(b"x = 1\n")
                (root / folder / "a.md").write_bytes(b"# x\n")
            for folder in ("myenv", "tools/env"):
                (root / folder / "pyvenv.cfg").write_bytes(b"home = x\n")
            skipped = set()
            self.assertEqual([p for p, _ in python_files(root, skipped=skipped)], [f"{k}/a.py" for k in kept])
            self.assertEqual([p for p, _ in doc_files(root)], [f"{k}/a.md" for k in kept])
            # Only names that could be real source are worth reporting.
            self.assertEqual(skipped, {"build", "dist", "vendor", "myenv", "tools/env"})

    def test_docs_are_selected_separately_from_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_bytes(b"x = 1\n")
            (root / "README.md").write_bytes(b"# Tool\n")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "README.md").write_bytes(b"# Other\n")
            self.assertEqual(list(doc_files(root)), [("README.md", "# Tool\n")])
            self.assertEqual(list(python_files(root)), [("a.py", "x = 1\n")])

    def test_document_names(self):
        for path in ["README", "readme.TXT", "docs/guide.rst", "docs/topics/db.txt", "LICENSE", "CHANGES.md"]:
            with self.subTest(path=path):
                self.assertTrue(is_document(path))
        for path in ["a.py", "requirements.txt", "docs/requirements.txt", "data/words.txt", "Makefile",
                     "readme.py", ".github/ISSUE_TEMPLATE/bug.md", ".github/pull_request_template.md"]:
            with self.subTest(path=path):
                self.assertFalse(is_document(path))

    def test_normalize_github_url(self):
        self.assertEqual(normalize_url("https://github.com/pallets/itsdangerous.git/"),
                         "https://github.com/pallets/itsdangerous")

    def test_reject_private_local_and_non_repository_urls(self):
        for url in ["git@github.com:a/b", "https://token@github.com/a/b", "file:///tmp/repo",
                    "https://github.com/a/b/tree/main", "https://example.com/a/b",
                    "https://github.com/a/b?x=y", "https://github.com/../b"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                normalize_url(url)


if __name__ == "__main__":
    unittest.main()
