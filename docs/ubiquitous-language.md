# Ubiquitous Language (`meta-info-bot`)

- **Meta Free Model:** An OpenRouter model whose ID starts with `meta/` or `meta-llama/`, ends with `:free`, and reports `0` for all pricing fields (`prompt`, `completion`, `request`, `image`).
- **ZeroCostGuard:** Deterministic policy gate executed before every outbound inference call; rejects any non-Meta or non-free model with exit code `2` (`COST_POLICY_BLOCKED`).
- **Catalog Snapshot:** Locally cached list of active Meta `:free` models fetched from OpenRouter's public `/api/v1/models` endpoint (15-minute TTL), ranking `meta/*:free` first by context window, then `meta-llama/*:free` by parameter size (`70b` > `11b` > `8b` > `3b`).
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
