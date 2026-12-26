"""Thin hosted chat-completions interface, using standard-library HTTP."""
import json
import os
import sys
import time
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class HostedLLM:
    def __init__(self, base_url: str, model: str, api_key: str):
        parsed = urlparse(base_url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("LLM_BASE_URL must be an HTTPS API base URL without credentials.")
        if parsed.query or parsed.fragment:
            raise ValueError("LLM_BASE_URL cannot contain a query or fragment.")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key = model, api_key

    @classmethod
    def from_env(cls):
        values = [os.environ.get(name, "").strip() for name in
                  ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")]
        if not all(values):
            raise ValueError("Set LLM_BASE_URL, LLM_MODEL and LLM_API_KEY in your shell.")
        return cls(*values)

    def complete(self, messages: list[dict[str, str]]) -> str:
        request = Request(
            self.url, method="POST",
            data=json.dumps({"model": self.model, "messages": messages,
                             "stream": False}).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json",
                     "User-Agent": "codebase-qa/0.1"},
        )
        for attempt in range(4):
            try:
                with urlopen(request, timeout=120) as response:
                    result = json.load(response)
                break
            except HTTPError as exc:
                if exc.code == 429 and attempt < 3:
                    retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        try:
                            delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
                        except (ValueError, TypeError, OverflowError):
                            delay = 10 * (2 ** attempt)
                    delay = min(60, max(1, delay))
                    print(f"Provider rate limit; retrying in {delay:.0f}s ({attempt + 1}/3).", file=sys.stderr, flush=True)
                    time.sleep(delay)
                    continue
                # Provider bodies may contain sensitive details; do not print them.
                if exc.code == 429:
                    raise ValueError("Provider rate limit persisted after three retries. Try again later.") from None
                raise ValueError(f"LLM request failed (HTTP {exc.code}); check provider settings.") from None
            except URLError:
                raise ValueError("Cannot reach the configured LLM provider.") from None
            except (OSError, HTTPException):
                # Timeouts and dropped connections while reading are not URLErrors.
                raise ValueError("Connection to the LLM provider timed out or was lost. Try again.") from None
        try:
            answer = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ValueError("Provider did not return a chat-completions text response.") from None
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Provider returned no answer text.")
        return answer.strip()
