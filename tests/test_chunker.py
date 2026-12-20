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

    def test_content_changes_identity(self):
        a = chunk_python("repo", "a.py", "x = 1\n")[0]
        b = chunk_python("repo", "a.py", "x = 2\n")[0]
        self.assertNotEqual(a.chunk_id, b.chunk_id)


if __name__ == "__main__":
    unittest.main()
