import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from metactl import CostPolicyBlockedError, RateLimitedError
from metactl.groq import DEFAULT_GROQ_MOCK_MODEL, GroqClient


def _http_error(code: int, body: str = "") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://api.groq.com/openai/v1/chat/completions",
        code=code,
        msg=f"HTTP {code}",
        hdrs=None,
        fp=io.BytesIO(body.encode("utf-8")),
    )


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None


class TestGroqClient(unittest.TestCase):
    def test_mock_models_and_chat(self) -> None:
        client = GroqClient()
        models = client.list_meta_models(mock=True)
        self.assertEqual(models[0]["id"], DEFAULT_GROQ_MOCK_MODEL)
        res = client.chat([{"role": "user", "content": "Hello"}], mock=True)
        self.assertEqual(res["model"], DEFAULT_GROQ_MOCK_MODEL)
        self.assertIn("[MOCK", res["content"])

    def test_blocks_non_meta_model_before_network(self) -> None:
        client = GroqClient(api_key="gsk_test")
        with self.assertRaises(CostPolicyBlockedError):
            client.chat([{"role": "user", "content": "hi"}], model="qwen/qwen3-32b")

    def test_rotates_on_429_to_next_meta_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "groq_cache.json"
            client = GroqClient(api_key="gsk_test", cache_path=cache_path, sleep_fn=lambda _: None)
            catalog_payload = {
                "data": [
                    {"id": "llama-3.3-70b-versatile", "active": True, "context_window": 131072},
                    {"id": "llama-3.1-8b-instant", "active": True, "context_window": 131072},
                ]
            }
            chat_ok = {"choices": [{"message": {"content": "Crisp Groq answer"}}]}
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=[
                    _FakeResponse(catalog_payload),
                    _http_error(429, "rate limited"),
                    _http_error(429, "rate limited"),
                    _FakeResponse(chat_ok),
                ],
            ):
                res = client.chat([{"role": "user", "content": "hi"}], max_retries=1)
            self.assertEqual(res["model"], "llama-3.1-8b-instant")
            self.assertEqual(res["content"], "Crisp Groq answer")

    def test_raises_rate_limited_when_all_models_429(self) -> None:
        client = GroqClient(api_key="gsk_test", sleep_fn=lambda _: None)
        with mock.patch("urllib.request.urlopen", side_effect=_http_error(429, "limit")):
            with self.assertRaises(RateLimitedError):
                client.chat(
                    [{"role": "user", "content": "hi"}],
                    model="llama-3.3-70b-versatile",
                    max_retries=1,
                )


if __name__ == "__main__":
    unittest.main()
