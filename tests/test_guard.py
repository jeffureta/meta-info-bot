import unittest

from metactl import CostPolicyBlockedError
from metactl.guard import ZeroCostGuard


class TestZeroCostGuard(unittest.TestCase):
    def test_allows_meta_free_model_id(self) -> None:
        for allowed in ("meta/muse-ember-1.1:free", "meta-llama/llama-3.3-70b-instruct:free"):
            model = ZeroCostGuard.validate_model_id(allowed)
            self.assertEqual(model, allowed)

    def test_blocks_paid_meta_model_without_free_suffix(self) -> None:
        for paid in ("meta/muse-ember", "meta-llama/llama-3.3-70b-instruct"):
            with self.assertRaises(CostPolicyBlockedError) as ctx:
                ZeroCostGuard.validate_model_id(paid)
            self.assertEqual(ctx.exception.exit_code, 2)

    def test_blocks_non_meta_free_models(self) -> None:
        for bad in ("google/gemma-3-27b-it:free", "openrouter/free", "meta-other/foo:free", ""):
            with self.assertRaises(CostPolicyBlockedError):
                ZeroCostGuard.validate_model_id(bad)

    def test_blocks_nonzero_pricing_even_with_free_suffix(self) -> None:
        with self.assertRaises(CostPolicyBlockedError):
            ZeroCostGuard.validate_pricing({"prompt": "0.0001", "completion": "0"})
        ZeroCostGuard.validate_pricing({"prompt": "0", "completion": "0", "request": "0"})

    def test_ranks_meta_free_models_by_size_and_instruct(self) -> None:
        raw = [
            {"id": "meta-llama/llama-3.2-3b-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "google/gemma-3-27b-it:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "meta-llama/llama-3.1-8b-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "meta/muse-glimmer-30b:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "meta-llama/llama-3.3-70b-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "meta/muse-ember-1.1:free", "context_length": 1048576, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "meta-llama/llama-3.2-11b-vision-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
        ]
        ranked = ZeroCostGuard.rank_meta_free_models(raw)
        self.assertEqual(
            [m["id"] for m in ranked],
            [
                "meta/muse-ember-1.1:free",
                "meta/muse-glimmer-30b:free",
                "meta-llama/llama-3.3-70b-instruct:free",
                "meta-llama/llama-3.2-11b-vision-instruct:free",
                "meta-llama/llama-3.1-8b-instruct:free",
                "meta-llama/llama-3.2-3b-instruct:free",
            ],
        )

    def test_allows_groq_free_tier_chat_models(self) -> None:
        for allowed in (
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "allam-2-7b",
        ):
            self.assertEqual(ZeroCostGuard.validate_groq_model_id(allowed), allowed)

    def test_blocks_non_chat_or_unsupported_groq_models(self) -> None:
        for bad in (
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
            "meta-llama/llama-guard-4-12b",
            "meta-llama/llama-prompt-guard-2-86m",
            "openai/gpt-oss-safeguard-20b",
            "canopylabs/orpheus-v1-english",
            "whisper-large-v3",
            "",
        ):
            with self.assertRaises(CostPolicyBlockedError) as ctx:
                ZeroCostGuard.validate_groq_model_id(bad)
            self.assertEqual(ctx.exception.exit_code, 2)

    def test_ranks_groq_free_tier_chat_models_deterministically(self) -> None:
        raw = [
            {"id": "llama-3.1-8b-instant", "active": True, "context_window": 131072},
            {"id": "qwen/qwen3.8-27b", "active": True, "context_window": 131072},
            {"id": "openai/gpt-oss-120b", "active": True, "context_window": 131072},
            {"id": "openai/gpt-oss-safeguard-20b", "active": True, "context_window": 131072},
            {"id": "meta-llama/llama-prompt-guard-2-86m", "active": True, "context_window": 512},
            {"id": "llama-3.3-70b-versatile", "active": True, "context_window": 131072},
            {"id": "meta-llama/llama-4-scout-17b-16e-instruct", "active": True, "context_window": 131072},
            {"id": "llama-3.1-70b-versatile", "active": False, "context_window": 131072},
        ]
        ranked = ZeroCostGuard.rank_groq_meta_models(raw)
        self.assertEqual(
            [m["id"] for m in ranked],
            [
                "openai/gpt-oss-120b",
                "llama-3.3-70b-versatile",
                "qwen/qwen3.8-27b",
                "meta-llama/llama-4-scout-17b-16e-instruct",
                "llama-3.1-8b-instant",
            ],
        )


if __name__ == "__main__":
    unittest.main()
