import unittest
from unittest import mock

from metactl import AuthMissingError, CostPolicyBlockedError, RateLimitedError
from metactl.router import ProviderRouter


class TestProviderRouter(unittest.TestCase):
    def test_auto_uses_groq_primary_when_available(self) -> None:
        groq = mock.Mock()
        groq.api_key = "gsk_123"
        groq.chat.return_value = {"model": "llama-3.3-70b-versatile", "content": "hi", "mock": False}
        openrouter = mock.Mock()
        openrouter.api_key = "or_123"

        router = ProviderRouter(groq_client=groq, openrouter_client=openrouter)
        res = router.chat([{"role": "user", "content": "hi"}], provider="auto")

        self.assertEqual(res["provider"], "groq")
        self.assertEqual(res["model"], "llama-3.3-70b-versatile")
        openrouter.chat.assert_not_called()

    def test_auto_falls_back_to_openrouter_on_groq_rate_limit(self) -> None:
        groq = mock.Mock()
        groq.api_key = "gsk_123"
        groq.chat.side_effect = RateLimitedError("429")
        openrouter = mock.Mock()
        openrouter.api_key = "or_123"
        openrouter.chat.return_value = {
            "model": "meta-llama/llama-3.3-70b-instruct:free",
            "content": "fallback ok",
            "mock": False,
        }

        router = ProviderRouter(groq_client=groq, openrouter_client=openrouter)
        res = router.chat([{"role": "user", "content": "hi"}], provider="auto")

        self.assertEqual(res["provider"], "openrouter")
        self.assertEqual(res["fallback_from"], "groq")
        self.assertEqual(res["content"], "fallback ok")

    def test_auto_skips_groq_when_key_missing(self) -> None:
        groq = mock.Mock()
        groq.api_key = None
        openrouter = mock.Mock()
        openrouter.api_key = "or_123"
        openrouter.chat.return_value = {
            "model": "meta-llama/llama-3.3-70b-instruct:free",
            "content": "or ok",
            "mock": False,
        }

        router = ProviderRouter(groq_client=groq, openrouter_client=openrouter)
        res = router.chat([{"role": "user", "content": "hi"}], provider="auto")

        self.assertEqual(res["provider"], "openrouter")
        groq.chat.assert_not_called()

    def test_policy_block_never_falls_back(self) -> None:
        groq = mock.Mock()
        groq.api_key = "gsk_123"
        groq.chat.side_effect = CostPolicyBlockedError("blocked")
        openrouter = mock.Mock()
        openrouter.api_key = "or_123"

        router = ProviderRouter(groq_client=groq, openrouter_client=openrouter)
        with self.assertRaises(CostPolicyBlockedError):
            router.chat([{"role": "user", "content": "hi"}], provider="auto")
        openrouter.chat.assert_not_called()

    def test_explicit_openrouter_provider(self) -> None:
        groq = mock.Mock()
        groq.api_key = "gsk_123"
        openrouter = mock.Mock()
        openrouter.api_key = "or_123"
        openrouter.chat.return_value = {"model": "meta/muse-ember-1.1:free", "content": "ok", "mock": True}

        router = ProviderRouter(groq_client=groq, openrouter_client=openrouter)
        res = router.chat([{"role": "user", "content": "hi"}], provider="openrouter", mock=True)
        self.assertEqual(res["provider"], "openrouter")
        groq.chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
