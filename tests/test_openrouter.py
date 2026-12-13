import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from metactl import CostPolicyBlockedError, ModelUnavailableError, NetworkError, RateLimitedError
from metactl.openrouter import OpenRouterClient


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _http_error(code: int, body: str = "err") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://openrouter.ai/api/v1/chat/completions",
        code=code,
        msg=body,
        hdrs={},  # type: ignore[arg-type]
        fp=io.BytesIO(body.encode("utf-8")),
    )


class TestOpenRouterClient(unittest.TestCase):
    def test_catalog_fetch_and_ttl_cache(self) -> None:
        catalog = {
            "data": [
                {"id": "meta-llama/llama-3.3-70b-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "google/gemma-3-27b-it:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "catalog_cache.json"
            client = OpenRouterClient(api_key="test", cache_path=cache, sleep_fn=lambda _: None)
            with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(catalog)) as m:
                first = client.list_meta_free_models()
                second = client.list_meta_free_models()
            self.assertEqual(m.call_count, 1)
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0]["id"], "meta-llama/llama-3.3-70b-instruct:free")
            self.assertEqual(second[0]["id"], "meta-llama/llama-3.3-70b-instruct:free")

    def test_429_retries_then_falls_back_to_next_meta_free_model(self) -> None:
        catalog = {
            "data": [
                {"id": "meta-llama/llama-3.3-70b-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "meta-llama/llama-3.1-8b-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "catalog_cache.json"
            cache.write_text(json.dumps({"fetched_at": 9999999999, "models": catalog["data"]}), encoding="utf-8")
            client = OpenRouterClient(api_key="test", cache_path=cache, sleep_fn=lambda _: None)

            calls: list[str] = []

            def fake_urlopen(req, timeout=30):
                payload = json.loads(req.data.decode("utf-8"))
                calls.append(payload["model"])
                if payload["model"] == "meta-llama/llama-3.3-70b-instruct:free":
                    raise _http_error(429, "rate limited")
                return _FakeHTTPResponse({"choices": [{"message": {"content": "Tokyo"}}]})

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                res = client.chat([{"role": "user", "content": "Capital of Japan?"}])

            self.assertEqual(res["model"], "meta-llama/llama-3.1-8b-instruct:free")
            self.assertEqual(res["content"], "Tokyo")
            self.assertEqual(calls.count("meta-llama/llama-3.3-70b-instruct:free"), 3)

    def test_exhausted_meta_free_models_raises_rate_limited_never_non_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "catalog_cache.json"
            cache.write_text(
                json.dumps(
                    {
                        "fetched_at": 9999999999,
                        "models": [
                            {"id": "meta-llama/llama-3.3-70b-instruct:free", "pricing": {"prompt": "0", "completion": "0"}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            client = OpenRouterClient(api_key="test", cache_path=cache, sleep_fn=lambda _: None)
            with mock.patch("urllib.request.urlopen", side_effect=_http_error(429, "rate limited")):
                with self.assertRaises(RateLimitedError):
                    client.chat([{"role": "user", "content": "Hi"}])

    def test_mock_mode_still_enforces_zero_cost_guard(self) -> None:
        client = OpenRouterClient(api_key=None, sleep_fn=lambda _: None)
        with self.assertRaises(CostPolicyBlockedError):
            client.chat([{"role": "user", "content": "Hi"}], model="meta-llama/llama-3.3-70b-instruct", mock=True)
        res = client.chat([{"role": "user", "content": "What is the capital of Japan?"}], mock=True)
        self.assertTrue(res["model"].startswith(("meta/", "meta-llama/")))
        self.assertTrue(res["model"].endswith(":free"))

    def test_catalog_fetch_includes_meta_and_meta_llama_free_models(self) -> None:
        catalog = {
            "data": [
                {"id": "meta-llama/llama-3.3-70b-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "meta/muse-ember-1.1:free", "context_length": 1048576, "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "google/gemma-3-27b-it:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "catalog_cache.json"
            client = OpenRouterClient(api_key="test", cache_path=cache, sleep_fn=lambda _: None)
            with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(catalog)):
                models = client.list_meta_free_models()
            self.assertEqual(
                [m["id"] for m in models],
                ["meta/muse-ember-1.1:free", "meta-llama/llama-3.3-70b-instruct:free"],
            )

    def test_http_403_key_limit_exceeded_raises_cost_policy_blocked(self) -> None:
        err_body = json.dumps(
            {"error": {"message": "Key limit exceeded (total limit). $0.00 of $0.00 used; does not reset."}}
        )
        client = OpenRouterClient(api_key="test", sleep_fn=lambda _: None)
        with mock.patch("urllib.request.urlopen", side_effect=_http_error(403, err_body)):
            with self.assertRaises(CostPolicyBlockedError) as ctx:
                client.chat([{"role": "user", "content": "Hi"}], model="meta/muse-ember-1.1:free")
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("Key limit exceeded", ctx.exception.message)
        self.assertEqual(ctx.exception.details.get("http_status"), 403)

    def test_http_402_insufficient_credits_raises_cost_policy_blocked(self) -> None:
        err_body = json.dumps({"error": {"message": "Insufficient credits"}})
        client = OpenRouterClient(api_key="test", sleep_fn=lambda _: None)
        with mock.patch("urllib.request.urlopen", side_effect=_http_error(402, err_body)):
            with self.assertRaises(CostPolicyBlockedError) as ctx:
                client.chat([{"role": "user", "content": "Hi"}], model="meta/muse-ember-1.1:free")
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("Insufficient credits", ctx.exception.message)

    def test_http_500_includes_parsed_error_message_in_network_error(self) -> None:
        err_body = json.dumps({"error": {"message": "Upstream provider failure"}})
        client = OpenRouterClient(api_key="test", sleep_fn=lambda _: None)
        with mock.patch("urllib.request.urlopen", side_effect=_http_error(500, err_body)):
            with self.assertRaises(NetworkError) as ctx:
                client.chat([{"role": "user", "content": "Hi"}], model="meta/muse-ember-1.1:free")
        self.assertIn("Upstream provider failure", ctx.exception.message)


if __name__ == "__main__":
    unittest.main()
