"""Strictly $0 free web lookup using Wikipedia REST API and DuckDuckGo Instant Answer."""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from typing import Any

_TAG_RE = re.compile(r"<[^>]+>")
_USER_AGENT = "OpenMausBot-Meta/0.1 (https://github.com/jeffureta/meta-info-bot)"


def _clean_snippet(text: str, max_len: int = 240) -> str:
    stripped = html.unescape(_TAG_RE.sub("", text or "")).strip()
    stripped = re.sub(r"\s+", " ", stripped)
    if len(stripped) <= max_len:
        return stripped
    return stripped[: max_len - 3].rstrip() + "..."


def _fetch_json(url: str, timeout: int = 10) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class FreeWebLookup:
    """Zero-cost factual web lookup."""

    @staticmethod
    def search(query: str, max_results: int = 3) -> tuple[list[dict[str, str]], list[str]]:
        results: list[dict[str, str]] = []
        warnings: list[str] = []
        seen_urls: set[str] = set()
        encoded = urllib.parse.quote(query.strip())

        # 1. Wikipedia REST search
        try:
            wiki_url = f"https://en.wikipedia.org/w/rest.php/v1/search/page?q={encoded}&limit={max_results}"
            data = _fetch_json(wiki_url)
            for page in data.get("pages", []):
                key = page.get("key", "")
                page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(key)}" if key else ""
                if not page_url or page_url in seen_urls:
                    continue
                seen_urls.add(page_url)
                results.append(
                    {
                        "title": str(page.get("title", "")),
                        "snippet": _clean_snippet(str(page.get("excerpt", ""))),
                        "url": page_url,
                        "source": "wikipedia",
                    }
                )
        except Exception as exc:
            warnings.append(f"Wikipedia lookup failed: {exc}")

        # 2. DuckDuckGo Instant Answer
        try:
            ddg_url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
            ddg = _fetch_json(ddg_url)
            abstract = str(ddg.get("AbstractText") or "").strip()
            abstract_url = str(ddg.get("AbstractURL") or "").strip()
            if abstract and abstract_url and abstract_url not in seen_urls:
                seen_urls.add(abstract_url)
                results.append(
                    {
                        "title": str(ddg.get("Heading") or query),
                        "snippet": _clean_snippet(abstract),
                        "url": abstract_url,
                        "source": "duckduckgo",
                    }
                )
        except Exception as exc:
            warnings.append(f"DuckDuckGo lookup failed: {exc}")

        return results[:max_results], warnings
