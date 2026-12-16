# Meta (`meta-info-bot`)

Strictly **\$0 cost-free** general-information OpenMausBot backed by **Groq's free tier** (primary, Meta Llama models) with automatic fallback to **OpenRouter `:free`** (`meta/*:free`, `meta-llama/*:free`) and a stdlib-only Python CLI (`metactl`), engineered for Apple Silicon Macs (M1 8GB RAM).

## Strictly \$0 Meta `:free` Architecture
- **`ZeroCostGuard`:** Hard-blocks any model that does not match `meta/*:free` or `meta-llama/*:free`, or reports non-zero pricing (exit code `2`, `COST_POLICY_BLOCKED`).
- **Dynamic Catalog Discovery:** Fetches active `meta/*:free` and `meta-llama/*:free` models from OpenRouter's public catalog (`15m` local TTL cache) and ranks them deterministically (`meta/*:free` by context window, then `meta-llama/*:free` by `70b` > `11b` > `8b` > `3b`).
- **Resilient Free-Tier Handling:** Bounded backoff on `429`, automatic rotation across other Meta `:free` models on `429`/`404`/`503`, `COST_POLICY_BLOCKED` (`2`) on `402`/`403` key-limit responses, and clean exit codes (`4` `RATE_LIMITED`, `5` `MODEL_UNAVAILABLE`) if exhausted — never falls back to paid or non-Meta models.
- **Optional \$0 Web Lookup:** Wikipedia REST API + DuckDuckGo Instant Answer (`--web`) with cited snippets.
- **Local Session Memory:** Lightweight SQLite WAL (`data/meta.db`) for bounded recent turn context.

## Quickstart
```bash
python3 -m venv .venv
.venv/bin/pip install --no-build-isolation --no-deps -e .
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
