import unittest
import subprocess
import sys
from pathlib import Path

from src.chunking.chunker import chunk_python


class ChunkerTests(unittest.TestCase):
    def test_large_file_repeated_parsing_does_not_corrupt_native_memory(self):
        # Separate process: a native access violation must fail the test, not kill the suite.
        code = """
import gc
from src.chunking.chunker import chunk_python
source = ''.join(f'def f{i}():\\n    return {i}\\n\\n' for i in range(400))
for _ in range(10):
    chunks = chunk_python('repo', 'large.py', source)
    assert len(chunks) == 400
    assert (chunks[-1].start_line, chunks[-1].end_line) == (1198, 1199)
    assert chunks[-1].content == 'def f399():\\n    return 399\\n'
    gc.collect()
print('ok')
"""
        result = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code],
                                cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_decorated_async_function_original_span(self):
        source = 'import os\r\n\r\n@decorator\r\nasync def greet(name):\r\n    return "hi " + name\r\n'
        chunks = chunk_python("repo", "greet.py", source)
        function = next(c for c in chunks if c.chunk_type == "function")
        self.assertEqual((function.symbol_name, function.start_line, function.end_line), ("greet", 3, 5))
        self.assertEqual(function.content, '@decorator\r\nasync def greet(name):\r\n    return "hi " + name\r\n')
        self.assertEqual(chunks, chunk_python("repo", "greet.py", source))

    def test_small_class_has_no_overlapping_method_chunks(self):
        source = "class Small:\n    def run(self):\n        return 1\n"
        chunks = chunk_python("repo", "a.py", source)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_type, "class")

    def test_large_class_header_and_qualified_methods(self):
        source = "class Big:\n    value = 1\n    @property\n    def run(self):\n        return self.value\n"
        chunks = chunk_python("repo", "a.py", source, short_class_lines=3)
        method = next(c for c in chunks if c.chunk_type == "method")
        header = next(c for c in chunks if c.chunk_type == "class")
        self.assertEqual((method.symbol_name, method.parent_symbol), ("Big.run", "Big"))
        self.assertEqual((method.start_line, method.end_line), (3, 5))
        self.assertEqual(header.content, "class Big:\n")
        spans = [(c.start_line, c.end_line) for c in chunks]
        self.assertEqual(spans, [(1, 1), (2, 2), (3, 5)])

    def test_syntax_error_retains_truthful_fallback(self):
        source = "def bad(:\n    pass\n"
        chunks = chunk_python("repo", "a.py", source)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_type, "fallback")
        self.assertEqual((chunks[0].start_line, chunks[0].end_line), (1, 2))
        self.assertEqual(chunks[0].content, source)

    def assert_exact_cover(self, chunks, source):
        lines = source.split("\n")
        for c in chunks:
            self.assertEqual(c.content.rstrip("\n"), "\n".join(lines[c.start_line - 1:c.end_line]).rstrip("\n"))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        covered = [n for c in chunks for n in range(c.start_line, c.end_line + 1)]
        self.assertEqual(len(covered), len(set(covered)))
        self.assertEqual({n for n, line in enumerate(lines, 1) if line.strip()} - set(covered), set())

    def test_unsupported_syntax_only_affects_its_own_region(self):
        for broken in ["def f[T = int](x: T):\n    y = x\n    return y", "class A[T = int]:\n    def m(self):\n        return 1",
                       "type X[T = int] = list[T]", "@dec\ndef f[T = int](x: T):\n    return x"]:
            for before, after in [(True, True), (True, False), (False, True)]:
                source = ("import os\n\ndef first():\n    return 1\n\n" if before else "") + broken + "\n"
                source += "\n@dec\ndef last():\n    return 2\n\nclass C:\n    z = 1\n" if after else ""
                with self.subTest(broken=broken, before=before, after=after):
                    chunks = chunk_python("repo", "a.py", source)
                    self.assert_exact_cover(chunks, source)
                    found = {(c.chunk_type, c.symbol_name) for c in chunks}
                    self.assertLessEqual({("module", None), ("function", "first")} if before else set(), found)
                    self.assertLessEqual({("function", "last"), ("class", "C")} if after else set(), found)
                    # Methods recovered from a broken class must not pose as top-level functions.
                    self.assertNotIn(("function", "m"), found)

    def test_long_broken_region_is_split_into_windows_the_model_can_see(self):
        source = "class A[T = int]:\n" + "".join(f"    def m{i}(self):\n        return {i}\n\n" for i in range(200))
        chunks = chunk_python("repo", "a.py", source)
        self.assert_exact_cover(chunks, source)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(c.chunk_type == "fallback" and len(c.content) <= 3000 for c in chunks))

    def test_unicode_line_separator_is_not_a_source_newline(self):
        source = 'text = "a\u2028b"\ndef answer():\n    return text'
        function = chunk_python("repo", "a.py", source)[-1]
        self.assertEqual((function.start_line, function.end_line), (2, 3))
        self.assertEqual(function.content, "def answer():\n    return text")

    def test_nested_function_belongs_to_enclosing_function(self):
        source = "def outer():\n    def inner():\n        return 1\n    return inner()\n"
        chunks = chunk_python("repo", "a.py", source)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].symbol_name, "outer")

    def test_statements_sharing_a_line_give_one_chunk(self):
        # Equal chunk IDs violate the primary key and used to abort the whole index.
        for source in ["import socket  # noqa: F401\n", "import a; import b\n"]:
            with self.subTest(source=source):
                chunks = chunk_python("repo", "a.py", source)
                self.assertEqual([(c.start_line, c.end_line, c.content) for c in chunks], [(1, 1, source)])

    def test_trailing_comment_in_large_class_gives_unique_ids(self):
        source = "class Big:\n    value = 1  # note\n    other = 2\n"
        chunks = chunk_python("repo", "a.py", source, short_class_lines=2)
        self.assertEqual([(c.start_line, c.end_line) for c in chunks], [(1, 1), (2, 2), (3, 3)])
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))

    def test_content_changes_identity(self):
        a = chunk_python("repo", "a.py", "x = 1\n")[0]
        b = chunk_python("repo", "a.py", "x = 2\n")[0]
        self.assertNotEqual(a.chunk_id, b.chunk_id)


if __name__ == "__main__":
    unittest.main()
