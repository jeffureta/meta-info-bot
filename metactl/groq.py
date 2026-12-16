"""Groq API client enforcing strict Meta Llama chat models and free-tier rotation."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from metactl import (
    AuthMissingError,
    CostPolicyBlockedError,
    ModelUnavailableError,
    NetworkError,
    RateLimitedError,
)
from metactl.guard import ZeroCostGuard

GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MOCK_MODEL = "llama-3.3-70b-versatile"
CACHE_TTL_SECONDS = 900  # 15 minutes


class GroqClient:
    """Stdlib-only Groq client with Meta Llama ZeroCostGuard."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        cache_path: Path | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.cache_path = cache_path
        self.sleep_fn = sleep_fn

    def list_meta_models(
        self,
        *,
        force_refresh: bool = False,
        mock: bool = False,
    ) -> list[dict[str, Any]]:
        """Discover, validate, and rank active Meta Llama chat models on Groq."""
        if mock:
            return [
                {
                    "id": DEFAULT_GROQ_MOCK_MODEL,
                    "owned_by": "Meta",
                    "active": True,
                    "context_window": 131072,
                }
            ]

        if not force_refresh and self.cache_path and self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if time.time() - float(cached.get("fetched_at", 0)) < CACHE_TTL_SECONDS:
                    return ZeroCostGuard.rank_groq_meta_models(cached.get("models", []))
            except Exception:
                pass

        if not self.api_key:
            raise AuthMissingError(
                "Groq API key is required. Set GROQ_API_KEY or run 'metactl auth set --provider groq'."
            )

        req = urllib.request.Request(
            GROQ_MODELS_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "OpenMausBot-Meta/0.1",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise AuthMissingError(f"Groq authentication failed (HTTP {exc.code}).") from exc
            raise NetworkError(f"Failed to fetch Groq model catalog (HTTP {exc.code}).") from exc
        except Exception as exc:
            raise NetworkError(f"Failed to fetch Groq model catalog: {exc}") from exc

        ranked = ZeroCostGuard.rank_groq_meta_models(payload.get("data", []))
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps({"fetched_at": time.time(), "models": ranked}),
                encoding="utf-8",
            )
        return ranked

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_retries: int = 2,
        mock: bool = False,
    ) -> dict[str, Any]:
        """Send chat completion strictly to a Meta Llama model on Groq."""
        if model:
            candidates = [ZeroCostGuard.validate_groq_model_id(model)]
        elif mock:
            candidates = [DEFAULT_GROQ_MOCK_MODEL]
        else:
            ranked = self.list_meta_models()
            candidates = [m["id"] for m in ranked]
            if not candidates:
                raise ModelUnavailableError("No active Meta Llama models found in Groq catalog.")

        if mock:
            last_user = next(
                (m["content"] for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            return {
                "model": candidates[0],
                "content": f"[MOCK {candidates[0]}] Crisp answer for: {last_user}",
                "mock": True,
            }

        if not self.api_key:
            raise AuthMissingError(
                "Groq API key is required. Set GROQ_API_KEY or run 'metactl auth set --provider groq'."
            )

        saw_rate_limit = False
        saw_unavailable = False

        for candidate in candidates:
            ZeroCostGuard.validate_groq_model_id(candidate)
            for attempt in range(max_retries + 1):
                body = json.dumps({"model": candidate, "messages": messages}).encode("utf-8")
                req = urllib.request.Request(
                    GROQ_CHAT_URL,
                    data=body,
                    method="POST",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "OpenMausBot-Meta/0.1",
                    },
                )
                try:
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    content = data["choices"][0]["message"]["content"]
                    return {"model": candidate, "content": content, "mock": False}
                except urllib.error.HTTPError as exc:
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    if exc.code == 429:
                        saw_rate_limit = True
                        if attempt < max_retries:
                            self.sleep_fn(min(2.0**attempt, 4.0))
                            continue
                        break
                    if exc.code in (401, 403):
                        raise AuthMissingError(
                            f"Groq rejected API key (HTTP {exc.code}): {err_body[:200]}"
                        ) from exc
                    if exc.code in (404, 503):
                        saw_unavailable = True
                        break
                    if exc.code == 402:
                        raise CostPolicyBlockedError(
                            f"Groq billing required (HTTP 402): {err_body[:200]}"
                        ) from exc
                    raise NetworkError(f"Groq HTTP {exc.code}: {err_body[:200]}") from exc
                except Exception as exc:
                    raise NetworkError(f"Groq request failed: {exc}") from exc

        if saw_rate_limit:
            raise RateLimitedError("Groq free tier rate-limited across all candidate Meta models.")
        if saw_unavailable:
            raise ModelUnavailableError("No candidate Meta Llama models are currently available on Groq.")
        raise ModelUnavailableError("Groq inference failed without a valid response.")
