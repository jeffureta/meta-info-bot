"""Strict $0 Meta :free policy enforcement and deterministic model ranking."""

from __future__ import annotations

import re
from typing import Any

from metactl import CostPolicyBlockedError

_PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)b\b", re.IGNORECASE)
_PRICING_FIELDS = ("prompt", "completion", "request", "image")
_ALLOWED_PREFIXES = ("meta/", "meta-llama/")
_GROQ_ALLOWED_PREFIXES = ("llama-", "meta-llama/", "openai/gpt-oss-", "qwen/", "allam-")
_GROQ_BLOCKED_SUBSTRINGS = (
    "guard",
    "safeguard",
    "whisper",
    "tts",
    "audio",
    "orpheus",
    "prompt-guard",
)


class ZeroCostGuard:
    """Enforces that only $0 Meta (:free) models on OpenRouter are used."""

    @staticmethod
    def validate_model_id(model_id: str) -> str:
        """Validate that model_id is a Meta :free model."""
        cleaned = (model_id or "").strip()
        if not cleaned.startswith(_ALLOWED_PREFIXES) or not cleaned.endswith(":free"):
            raise CostPolicyBlockedError(
                f"Blocked model '{cleaned}': only 'meta/*:free' or 'meta-llama/*:free' models are permitted.",
                details={"model": cleaned},
            )
        return cleaned

    @staticmethod
    def validate_pricing(pricing: dict[str, Any] | None) -> None:
        """Verify all pricing fields in an OpenRouter model entry are zero."""
        if not pricing:
            return
        for field in _PRICING_FIELDS:
            if field not in pricing or pricing[field] is None:
                continue
            try:
                cost = float(pricing[field])
            except (TypeError, ValueError) as exc:
                raise CostPolicyBlockedError(
                    f"Blocked model with unparseable '{field}' pricing: {pricing[field]!r}",
                    details={"field": field, "value": pricing[field]},
                ) from exc
            if cost != 0.0:
                raise CostPolicyBlockedError(
                    f"Blocked non-zero '{field}' pricing ({cost}); strictly $0 only.",
                    details={"field": field, "cost": cost},
                )

    @classmethod
    def rank_meta_free_models(cls, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter to valid Meta :free models and rank by capability tier."""
        valid: list[dict[str, Any]] = []
        for entry in models:
            model_id = str(entry.get("id", ""))
            try:
                cls.validate_model_id(model_id)
                cls.validate_pricing(entry.get("pricing"))
            except CostPolicyBlockedError:
                continue
            valid.append(entry)

        def _sort_key(entry: dict[str, Any]) -> tuple[int, float, float, int, str]:
            mid = str(entry.get("id", "")).lower()
            match = _PARAM_RE.search(mid)
            params_b = float(match.group(1)) if match else 0.0
            is_instruct = 1 if "instruct" in mid else 0
            ctx = int(entry.get("context_length") or 0)
            if mid.startswith("meta/"):
                return (0, -float(ctx), -params_b, -is_instruct, mid)
            return (1, -params_b, -float(is_instruct), -ctx, mid)

        return sorted(valid, key=_sort_key)

    @staticmethod
    def validate_groq_model_id(model_id: str) -> str:
        """Validate that model_id is an allowed free-tier chat model on Groq."""
        cleaned = (model_id or "").strip()
        lowered = cleaned.lower()
        if not lowered.startswith(_GROQ_ALLOWED_PREFIXES) or any(
            bad in lowered for bad in _GROQ_BLOCKED_SUBSTRINGS
        ):
            raise CostPolicyBlockedError(
                f"Blocked Groq model '{cleaned}': only Groq free-tier chat models are permitted.",
                details={"model": cleaned},
            )
        return cleaned

    @classmethod
    def rank_groq_meta_models(cls, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter to active Groq Meta Llama chat models and rank deterministically."""
        valid: list[dict[str, Any]] = []
        for entry in models:
            if entry.get("active") is False:
                continue
            model_id = str(entry.get("id", ""))
            try:
                cls.validate_groq_model_id(model_id)
            except CostPolicyBlockedError:
                continue
            valid.append(entry)

        def _sort_key(entry: dict[str, Any]) -> tuple[float, int, int, str]:
            mid = str(entry.get("id", "")).lower()
            match = _PARAM_RE.search(mid)
            params_b = float(match.group(1)) if match else 0.0
            is_llama4 = 1 if "llama-4" in mid else 0
            ctx = int(entry.get("context_window") or entry.get("context_length") or 0)
            return (-params_b, -is_llama4, -ctx, mid)

        return sorted(valid, key=_sort_key)
