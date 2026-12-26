import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from src.answer import Answer
from src.cli import make_parser, run
from src.llm import HostedLLM
from src.models import Repository


class ChatTests(unittest.TestCase):
    def test_provider_timeout_keeps_chat_and_history_alive(self):
        ok = b'{"choices": [{"message": {"content": "fine"}}]}'
        histories = []

        def fake_answer(conn, repo, question, embedder, llm, history, top_k):
            histories.append(list(history))
            return Answer(llm.complete([]), (), question)

        out, err = io.StringIO(), io.StringIO()
        with (patch.dict(os.environ, {"DATABASE_URL": "unused"}),
              patch("src.database.connection", MagicMock()),
              patch("src.database.get_repository", return_value=Repository("r", "https://github.com/a/b", "a" * 40)),
              patch("src.retrieval.embedder.Embedder", Mock()),
              patch("src.llm.HostedLLM.from_env", return_value=HostedLLM("https://example.com/v1", "m", "k")),
              patch("src.answer.answer_question", side_effect=fake_answer),
              patch("src.llm.urlopen", side_effect=[io.BytesIO(ok), TimeoutError(), io.BytesIO(ok)]),
              patch("builtins.input", side_effect=["one", "two", "three", "/exit"]),
              redirect_stdout(out), redirect_stderr(err)):
            self.assertEqual(run(make_parser().parse_args(["chat"])), 0)
        self.assertIn("LLM provider", err.getvalue())
        # The failed question is not remembered; the earlier exchange still is.
        self.assertEqual(histories, [[], [("one", "fine")], [("one", "fine")]])


class QuestionsTests(unittest.TestCase):
    def ask(self, folder, output, results):
        questions = Path(folder) / "q.txt"
        questions.write_text("one\ntwo\nthree\n", encoding="utf-8")
        answer = Mock(side_effect=results)
        err = io.StringIO()
        with (patch.dict(os.environ, {"DATABASE_URL": "unused"}),
              patch("src.database.connection", MagicMock()),
              patch("src.database.get_repository", return_value=Repository("r", "https://github.com/a/b", "a" * 40)),
              patch("src.retrieval.embedder.Embedder", Mock()),
              patch("src.llm.HostedLLM.from_env", Mock()),
              patch("src.answer.answer_question", answer),
              redirect_stdout(io.StringIO()), redirect_stderr(err)):
            try:
                code = run(make_parser().parse_args(["questions", str(questions), "--output", str(output)]))
            except OSError as exc:
                code = exc
        return code, answer.call_count, err.getvalue()

    def test_rejected_answer_is_recorded_and_the_rest_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "new" / "folder" / "out.json"
            fine = Answer("fine", (), "q")
            code, calls, err = self.ask(tmp, output, [fine, ValueError("Answer rejected"), fine])
            self.assertEqual((code, calls), (1, 3))
            self.assertIn("Answer rejected", err)
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual([(s["question"], s["answer"], s.get("error")) for s in saved],
                             [("one", "fine", None), ("two", None, "Answer rejected"), ("three", "fine", None)])
            self.assertEqual(self.ask(tmp, output, [fine] * 3)[0], 0)

    def test_unwritable_output_fails_before_any_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, calls, _ = self.ask(tmp, tmp, [])  # A folder cannot be written as a file.
            self.assertIsInstance(code, OSError)
            self.assertEqual(calls, 0)

    def test_existing_output_survives_until_answers_are_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out.json"
            output.write_text("previous", encoding="utf-8")
            seen = []
            def look(*args):
                seen.append(output.read_text(encoding="utf-8"))
                return Answer("fine", (), "q")
            self.ask(tmp, output, look)
            self.assertEqual(seen, ["previous"] * 3)


if __name__ == "__main__":
    unittest.main()
