import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from metactl import CostPolicyBlockedError, ModelUnavailableError, RateLimitedError
from metactl.groq import DEFAULT_GROQ_MOCK_MODEL, GroqClient, compact_messages_for_groq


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

    def test_blocks_non_chat_model_before_network(self) -> None:
        client = GroqClient(api_key="gsk_test")
        with self.assertRaises(CostPolicyBlockedError):
            client.chat([{"role": "user", "content": "hi"}], model="openai/gpt-oss-safeguard-20b")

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

    def test_proactively_compacts_oversized_history(self) -> None:
        messages = [
            {"role": "system", "content": "You are Meta."},
            {"role": "user", "content": "old " * 2000},
            {"role": "assistant", "content": "old reply " * 2000},
            {"role": "user", "content": "Latest question?"},
        ]
        compacted = compact_messages_for_groq(messages, max_chars=200)
        self.assertEqual(compacted[0]["role"], "system")
        self.assertEqual(compacted[-1], {"role": "user", "content": "Latest question?"})
        self.assertLessEqual(sum(len(m["content"]) for m in compacted), 200)

    def test_retries_minimal_payload_on_413_and_succeeds(self) -> None:
        client = GroqClient(api_key="gsk_test", sleep_fn=lambda _: None)
        messages = [
            {"role": "system", "content": "You are Meta."},
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Reply"},
            {"role": "user", "content": "Second"},
        ]
        chat_ok = {"choices": [{"message": {"content": "Compact answer"}}]}
        sent_bodies: list[dict] = []

        def fake_urlopen(req, timeout=45):
            sent_bodies.append(json.loads(req.data.decode("utf-8")))
            if len(sent_bodies) == 1:
                raise _http_error(413, "Request too large for model")
            return _FakeResponse(chat_ok)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = client.chat(messages, model="openai/gpt-oss-120b")
        self.assertEqual(res["content"], "Compact answer")
        self.assertEqual(len(sent_bodies), 2)
        self.assertEqual(len(sent_bodies[1]["messages"]), 2)
        self.assertEqual(sent_bodies[1]["messages"][-1]["content"], "Second")

    def test_rotates_on_persistent_413_and_400_tool_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "groq_cache.json"
            client = GroqClient(api_key="gsk_test", cache_path=cache_path, sleep_fn=lambda _: None)
            catalog_payload = {
                "data": [
                    {"id": "openai/gpt-oss-120b", "active": True, "context_window": 131072},
                    {"id": "qwen/qwen3.8-27b", "active": True, "context_window": 131072},
                ]
            }
            chat_ok = {"choices": [{"message": {"content": "Recovered"}}]}
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=[
                    _FakeResponse(catalog_payload),
                    _http_error(400, "tool calling is not supported with this model"),
                    _FakeResponse(chat_ok),
                ],
            ):
                res = client.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(res["model"], "qwen/qwen3.8-27b")
            self.assertEqual(res["content"], "Recovered")

        with mock.patch("urllib.request.urlopen", side_effect=_http_error(413, "too large")):
            with self.assertRaises(ModelUnavailableError):
                client.chat([{"role": "user", "content": "hi"}], model="openai/gpt-oss-120b")


if __name__ == "__main__":
    unittest.main()
