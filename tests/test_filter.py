import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from src.ingestion.clone import normalize_url
from src.ingestion.filter import python_files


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
