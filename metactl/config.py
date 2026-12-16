"""Credential and workspace path configuration for metactl."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from metactl import AuthMissingError

DEFAULT_KEY_PATH = Path.home() / ".config" / "metactl" / "openrouter.key"
DEFAULT_GROQ_KEY_PATH = Path.home() / ".config" / "metactl" / "groq.key"
DEFAULT_DATA_DIR = Path.cwd() / "data"

_PROVIDER_KEY_DEFAULTS = {
    "openrouter": ("OPENROUTER_API_KEY", DEFAULT_KEY_PATH),
    "groq": ("GROQ_API_KEY", DEFAULT_GROQ_KEY_PATH),
}


def _resolve_provider_key_spec(provider: str) -> tuple[str, Path]:
    spec = _PROVIDER_KEY_DEFAULTS.get(provider)
    if not spec:
        raise ValueError(f"Unsupported provider: {provider!r}")
    return spec


def get_db_path(data_dir: Path | None = None) -> Path:
    base = data_dir or DEFAULT_DATA_DIR
    return base / "meta.db"


def get_catalog_cache_path(data_dir: Path | None = None, *, provider: str = "openrouter") -> Path:
    base = data_dir or DEFAULT_DATA_DIR
    if provider == "groq":
        return base / "groq_catalog_cache.json"
    return base / "catalog_cache.json"


def check_key_permissions(key_path: Path | None = None, *, provider: str = "openrouter") -> bool:
    """Return True if key_path exists and has 0600 permissions."""
    _, default_path = _resolve_provider_key_spec(provider)
    path = key_path or default_path
    if not path.exists():
        return False
    return stat.S_IMODE(path.stat().st_mode) == 0o600


def save_api_key(api_key: str, key_path: Path | None = None, *, provider: str = "openrouter") -> Path:
    """Atomically write provider API key with 0600 permissions."""
    cleaned = api_key.strip()
    if not cleaned:
        raise AuthMissingError("API key cannot be empty.")
    _, default_path = _resolve_provider_key_spec(provider)
    path = key_path or default_path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(cleaned + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o600)
    tmp_path.replace(path)
    return path


def load_api_key(key_path: Path | None = None, *, provider: str = "openrouter") -> str:
    """Load provider API key from env var or key_path."""
    env_var, default_path = _resolve_provider_key_spec(provider)
    env_key = os.environ.get(env_var, "").strip()
    if env_key:
        return env_key
    path = key_path or default_path
    if path.exists():
        file_key = path.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise AuthMissingError(
        f"{provider} API key not found. Set {env_var} or run 'metactl auth set --provider {provider}'."
    )
