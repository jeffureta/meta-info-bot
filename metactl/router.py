"""Provider router for strictly $0 Meta Llama inference (Groq primary -> OpenRouter :free fallback)."""

from __future__ import annotations

from typing import Any

from metactl import (
    AuthMissingError,
    ModelUnavailableError,
    NetworkError,
    RateLimitedError,
)
from metactl.groq import GroqClient
from metactl.openrouter import OpenRouterClient

_FALLBACK_ERRORS = (
    AuthMissingError,
    RateLimitedError,
    ModelUnavailableError,
    NetworkError,
)


class ProviderRouter:
    """Routes Meta Llama requests between Groq (primary) and OpenRouter :free (fallback)."""

    def __init__(
        self,
        *,
        groq_client: GroqClient,
        openrouter_client: OpenRouterClient,
    ) -> None:
        self.groq_client = groq_client
        self.openrouter_client = openrouter_client

    def list_models(
        self,
        *,
        provider: str = "auto",
        force_refresh: bool = False,
        mock: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return (provider_used, ranked_models)."""
        if provider == "groq":
            return "groq", self.groq_client.list_meta_models(force_refresh=force_refresh, mock=mock)
        if provider == "openrouter":
            return "openrouter", self.openrouter_client.list_meta_free_models(
                force_refresh=force_refresh, mock=mock
            )

        if mock or self.groq_client.api_key:
            try:
                models = self.groq_client.list_meta_models(force_refresh=force_refresh, mock=mock)
                if models:
                    return "groq", models
            except _FALLBACK_ERRORS:
                pass

        return "openrouter", self.openrouter_client.list_meta_free_models(
            force_refresh=force_refresh, mock=mock
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        provider: str = "auto",
        model: str | None = None,
        max_retries: int = 2,
        mock: bool = False,
    ) -> dict[str, Any]:
        """Send chat completion via Groq primary with automatic OpenRouter :free fallback."""
        if provider == "groq":
            res = self.groq_client.chat(messages, model=model, max_retries=max_retries, mock=mock)
            return {**res, "provider": "groq"}

        if provider == "openrouter":
            res = self.openrouter_client.chat(messages, model=model, max_retries=max_retries, mock=mock)
            return {**res, "provider": "openrouter"}

        if mock or self.groq_client.api_key:
            try:
                res = self.groq_client.chat(messages, model=model, max_retries=max_retries, mock=mock)
                return {**res, "provider": "groq"}
            except _FALLBACK_ERRORS:
                res = self.openrouter_client.chat(
                    messages, model=model, max_retries=max_retries, mock=mock
                )
                return {**res, "provider": "openrouter", "fallback_from": "groq"}

        res = self.openrouter_client.chat(messages, model=model, max_retries=max_retries, mock=mock)
        return {**res, "provider": "openrouter"}
