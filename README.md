# Meta (`meta-info-bot`)

Strictly **\$0 cost-free** general-information OpenMausBot backed by **Groq's free tier** (primary: `openai/gpt-oss-*`, `qwen/*`, `llama-*`) with automatic fallback to **OpenRouter `:free`** (`meta/*:free`, `meta-llama/*:free`) and a stdlib-only Python CLI (`metactl`), engineered for Apple Silicon Macs (M1 8GB RAM).

## Strictly \$0 Meta `:free` Architecture
- **`ZeroCostGuard`:** Hard-blocks paid or non-chat models (`guard`/`safeguard`/`whisper`/`tts`/`audio` on Groq; anything outside `meta/*:free` or `meta-llama/*:free` on OpenRouter; exit code `2`, `COST_POLICY_BLOCKED`).
- **Dynamic Catalog Discovery:** Fetches active free-tier chat models from Groq and OpenRouter (`15m` local TTL cache) and ranks them deterministically.
- **Resilient Free-Tier Handling:** Proactively compacts oversized Groq payloads (~8,000 TPM cap), retries minimal payloads on HTTP `413`, rotates on `429`/`404`/`503`/unsupported-tool `400`, and falls back to OpenRouter `:free`.
- **Optional \$0 Web Lookup:** Wikipedia REST API + DuckDuckGo Instant Answer (`--web`) with cited snippets.
- **Local Session Memory:** Lightweight SQLite WAL (`data/meta.db`) for bounded recent turn context.

## Installation
```bash
python3 -m venv .venv
.venv/bin/pip install --no-build-isolation --no-deps -e .
```

## Usage
```bash
.venv/bin/metactl auth set --provider groq       # stores key at $HOME/.config/metactl/groq.key (chmod 600)
.venv/bin/metactl auth set --provider openrouter # optional fallback key (openrouter.key)
.venv/bin/metactl doctor --json
.venv/bin/metactl models --json
.venv/bin/metactl ask "What is the capital of Japan?" --json
```

## Automated Tests (Offline & Mocked)
```bash
python3 -m unittest discover -s tests -v
.venv/bin/metactl ask "What is the capital of Japan?" --mock --json
```

## Contributing & Security
- Contributions are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md).
- To report a security issue privately, see [SECURITY.md](SECURITY.md).

<!-- kat:coffee:start -->
### ☕ Buy Me a Coffee

- [Stripe](https://buy.stripe.com/fZu5kD4IrgmI6ss2Jt0Ba00)
- [PayPal](https://paypal.me/jeffureta)
<!-- kat:coffee:end -->
