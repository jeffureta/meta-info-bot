import unittest

from metactl import CostPolicyBlockedError
from metactl.guard import ZeroCostGuard


class TestZeroCostGuard(unittest.TestCase):
    def test_allows_meta_free_model_id(self) -> None:
        model = ZeroCostGuard.validate_model_id("meta-llama/llama-3.3-70b-instruct:free")
        self.assertEqual(model, "meta-llama/llama-3.3-70b-instruct:free")

    def test_blocks_paid_meta_model_without_free_suffix(self) -> None:
        with self.assertRaises(CostPolicyBlockedError) as ctx:
            ZeroCostGuard.validate_model_id("meta-llama/llama-3.3-70b-instruct")
        self.assertEqual(ctx.exception.exit_code, 2)

    def test_blocks_non_meta_free_models(self) -> None:
        for bad in ("google/gemma-3-27b-it:free", "openrouter/free", ""):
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
            {"id": "meta-llama/llama-3.3-70b-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "meta-llama/llama-3.2-11b-vision-instruct:free", "context_length": 131072, "pricing": {"prompt": "0", "completion": "0"}},
        ]
        ranked = ZeroCostGuard.rank_meta_free_models(raw)
        self.assertEqual(
            [m["id"] for m in ranked],
            [
                "meta-llama/llama-3.3-70b-instruct:free",
                "meta-llama/llama-3.2-11b-vision-instruct:free",
                "meta-llama/llama-3.1-8b-instruct:free",
                "meta-llama/llama-3.2-3b-instruct:free",
            ],
        )


if __name__ == "__main__":
    unittest.main()
