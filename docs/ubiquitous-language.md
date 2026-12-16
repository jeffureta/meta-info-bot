# Ubiquitous Language (`meta-info-bot`)

- **Meta Free Model:** A strictly `$0` Meta model: either a Meta Llama chat model on Groq's free tier (`llama-*`, `meta-llama/*`, excluding guard/audio models) or an OpenRouter `:free` model (`meta/*:free`, `meta-llama/*:free`) reporting `0` for all pricing fields.
- **ZeroCostGuard:** Deterministic policy gate executed before every outbound inference call; rejects any non-Meta, non-chat, or non-free model with exit code `2` (`COST_POLICY_BLOCKED`).
- **ProviderRouter:** Deterministic router that uses Groq's free tier as primary when configured and automatically falls back to OpenRouter `:free` on `429`, `503`, `404`, or missing Groq auth.
- **Catalog Snapshot:** Locally cached list of active Meta models (`15m` TTL) per provider.
- **Grounding Snippet:** Bounded, cited text excerpt returned by `FreeWebLookup` (Wikipedia REST API + DuckDuckGo Instant Answer).
- **Session:** Named local Q&A thread persisted in `data/meta.db` (SQLite WAL).

## Exit Code Contract
- `0`: Success
- `1`: Generic Error
- `2`: `COST_POLICY_BLOCKED`
- `3`: `AUTH_MISSING`
- `4`: `RATE_LIMITED`
- `5`: `MODEL_UNAVAILABLE`
- `6`: `NETWORK_ERROR`
