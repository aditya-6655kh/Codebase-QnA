import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import load_env


class ConfigTests(unittest.TestCase):
    def test_literal_values_and_shell_precedence(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"EXISTING": "shell"}, clear=True):
            path = Path(tmp) / ".env"
            path.write_text('# comment\nEXISTING=file\nexport MODEL="model/name"\nTOKEN=abc#def\nLITERAL=$(ignored) # comment\n')
            load_env(path)
            self.assertEqual(os.environ["EXISTING"], "shell")
            self.assertEqual(os.environ["MODEL"], "model/name")
            self.assertEqual(os.environ["TOKEN"], "abc#def")
            self.assertEqual(os.environ["LITERAL"], "$(ignored)")

    def test_invalid_entry_does_not_echo_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("secret-value-without-key")
            with self.assertRaisesRegex(ValueError, "line 1") as caught:
                load_env(path)
            self.assertNotIn("secret-value", str(caught.exception))
