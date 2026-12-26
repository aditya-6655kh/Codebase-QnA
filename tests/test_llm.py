import io
import json
import unittest
from http.client import IncompleteRead, RemoteDisconnected
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from src.llm import HostedLLM


class HostedLLMTests(unittest.TestCase):
    def test_rate_limit_respects_retry_after_then_recovers(self):
        response = io.BytesIO(json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode())
        error = HTTPError("https://example.com/v1", 429, "limited", {"Retry-After": "2"}, None)
        with patch("src.llm.urlopen", side_effect=[error, response]), patch("src.llm.time.sleep") as sleep:
            self.assertEqual(HostedLLM("https://example.com/v1", "model", "test").complete([]), "OK")
            sleep.assert_called_once_with(2)

    def test_persistent_rate_limit_has_bounded_retries(self):
        error = HTTPError("https://example.com/v1", 429, "limited", {"Retry-After": "1000"}, None)
        with patch("src.llm.urlopen", side_effect=error) as request, patch("src.llm.time.sleep") as sleep:
            with self.assertRaisesRegex(ValueError, "three retries"):
                HostedLLM("https://example.com/v1", "model", "test").complete([])
            self.assertEqual(request.call_count, 4)
            self.assertEqual(sleep.call_count, 3)
            self.assertTrue(all(call.args[0] == 60 for call in sleep.call_args_list))

    def test_explicit_application_user_agent_and_chat_response(self):
        payload = {"choices": [{"message": {"content": "Answer. [S1]"}}]}
        response = io.BytesIO(json.dumps(payload).encode())
        with patch("src.llm.urlopen", return_value=response) as open_url:
            llm = HostedLLM("https://api.groq.com/openai/v1", "test-model", "local-test-key")
            self.assertEqual(llm.complete([{"role": "user", "content": "Question?"}]), "Answer. [S1]")
        request = open_url.call_args.args[0]
        self.assertEqual(request.get_header("User-agent"), "codebase-qa/0.1")
        self.assertEqual(request.full_url, "https://api.groq.com/openai/v1/chat/completions")

    def test_dropped_connections_become_readable_errors(self):
        for error in [TimeoutError("read timed out"), RemoteDisconnected("closed"), ConnectionResetError()]:
            with self.subTest(error=error), patch("src.llm.urlopen", side_effect=error):
                with self.assertRaisesRegex(ValueError, "LLM provider"):
                    HostedLLM("https://example.com/v1", "model", "test").complete([])

    def test_response_cut_off_mid_body_becomes_readable_error(self):
        response = MagicMock()
        response.__enter__.return_value.read.side_effect = IncompleteRead(b"{")
        with patch("src.llm.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "LLM provider"):
                HostedLLM("https://example.com/v1", "model", "test").complete([])

    def test_empty_provider_text_is_rejected(self):
        payload = {"choices": [{"message": {"content": None}}]}
        with patch("src.llm.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())):
            with self.assertRaisesRegex(ValueError, "no answer text"):
                HostedLLM("https://example.com/v1", "model", "test").complete([])
