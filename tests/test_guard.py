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


if __name__ == "__main__":
    unittest.main()
