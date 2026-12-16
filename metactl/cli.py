"""Command-line interface for metactl."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Any

from metactl import AuthMissingError, MetaError, __version__
from metactl.config import (
    DEFAULT_GROQ_KEY_PATH,
    DEFAULT_KEY_PATH,
    check_key_permissions,
    get_catalog_cache_path,
    get_db_path,
    load_api_key,
    save_api_key,
)
from metactl.groq import GroqClient
from metactl.openrouter import OpenRouterClient
from metactl.router import ProviderRouter
from metactl.store import SessionStore
from metactl.web_lookup import FreeWebLookup

SYSTEM_PROMPT = (
    "You are Meta, a crisp and direct general-information assistant. "
    "Give the core answer first in 1-2 sentences, use concise bullets when helpful, "
    "and cite any provided web lookup sources inline."
)


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    if "answer" in payload:
        print(payload["answer"])
        if payload.get("sources"):
            print("\nSources:")
            for src in payload["sources"]:
                print(f"- {src['title']}: {src['url']}")
    elif "models" in payload:
        for m in payload["models"]:
            print(m["id"])
    elif "results" in payload:
        for r in payload["results"]:
            print(f"- [{r['source']}] {r['title']}: {r['snippet']} ({r['url']})")
    else:
        print(json.dumps(payload, indent=2))


def _build_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="Emit structured JSON output")
    common.add_argument("--data-dir", type=Path, default=None, help="Override data directory")

    parser = argparse.ArgumentParser(
        prog="metactl",
        description="Strictly $0 Meta OpenRouter Info Bot CLI",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check environment, key permissions, and SQLite health")

    auth_p = sub.add_parser("auth", help="Manage provider API keys")
    auth_sub = auth_p.add_subparsers(dest="auth_cmd", required=True)
    auth_set = auth_sub.add_parser("set", help="Store provider API key with 0600 permissions")
    auth_set.add_argument("--provider", choices=["groq", "openrouter"], default="groq")
    auth_status = auth_sub.add_parser("status", help="Check API key availability")
    auth_status.add_argument("--provider", choices=["groq", "openrouter"], default=None)

    models_p = sub.add_parser("models", help="List ranked $0 Meta Llama models")
    models_p.add_argument("--provider", choices=["auto", "groq", "openrouter"], default="auto")
    models_p.add_argument("--refresh", action="store_true", help="Bypass 15-min catalog cache")
    models_p.add_argument("--mock", action="store_true", help="Use offline mock catalog")

    search_p = sub.add_parser("search", help="Run $0 free web lookup (Wikipedia + DuckDuckGo)")
    search_p.add_argument("query", help="Search query")
    search_p.add_argument("--limit", type=int, default=3)

    ask_p = sub.add_parser("ask", help="Ask Meta a general question")
    ask_p.add_argument("question", help="Question to ask")
    ask_p.add_argument("--web", action="store_true", help="Include $0 free web lookup grounding")
    ask_p.add_argument("--session", default="default", help="Session ID in SQLite WAL store")
    ask_p.add_argument("--provider", choices=["auto", "groq", "openrouter"], default="auto")
    ask_p.add_argument("--model", default=None, help="Specific Meta Llama model ID")
    ask_p.add_argument("--mock", action="store_true", help="Offline deterministic mock mode")

    hist_p = sub.add_parser("history", help="View sessions or messages")
    hist_p.add_argument("--session", default=None, help="Session ID to inspect")
    hist_p.add_argument("--limit", type=int, default=10)
    return common, parser


def main(argv: list[str] | None = None) -> int:
    common, parser = _build_parser()
    common_args, remaining = common.parse_known_args(argv)
    args = parser.parse_args(remaining)
    as_json = bool(common_args.json)
    data_dir = common_args.data_dir

    try:
        if args.command == "auth":
            if args.auth_cmd == "set":
                label = "Groq" if args.provider == "groq" else "OpenRouter"
                key = getpass.getpass(f"{label} API key: ")
                path = save_api_key(key, provider=args.provider)
                _emit({"ok": True, "provider": args.provider, "key_path": str(path), "permissions": "0600"}, as_json)
                return 0
            providers_to_check = [args.provider] if args.provider else ["groq", "openrouter"]
            status_map: dict[str, Any] = {}
            any_ok = False
            for prov in providers_to_check:
                key_ok = True
                try:
                    load_api_key(provider=prov)
                except AuthMissingError:
                    key_ok = False
                any_ok = any_ok or key_ok
                kpath = DEFAULT_GROQ_KEY_PATH if prov == "groq" else DEFAULT_KEY_PATH
                status_map[prov] = {
                    "ok": key_ok,
                    "key_path": str(kpath),
                    "permissions_0600": check_key_permissions(kpath, provider=prov),
                }
            _emit({"ok": any_ok, "providers": status_map}, as_json)
            return 0 if any_ok else 3

        if args.command == "doctor":
            store = SessionStore(get_db_path(data_dir))
            provider_status: dict[str, Any] = {}
            for prov, kpath in (("groq", DEFAULT_GROQ_KEY_PATH), ("openrouter", DEFAULT_KEY_PATH)):
                key_ok = True
                try:
                    load_api_key(provider=prov)
                except AuthMissingError:
                    key_ok = False
                provider_status[prov] = {
                    "api_key_configured": key_ok,
                    "key_permissions_0600": check_key_permissions(kpath, provider=prov),
                }
            _emit(
                {
                    "ok": True,
                    "version": __version__,
                    "python": sys.version.split()[0],
                    "providers": provider_status,
                    "db_path": str(store.db_path),
                },
                as_json,
            )
            return 0

        def _build_router(mock: bool) -> ProviderRouter:
            groq_key = None
            or_key = None
            if not mock:
                try:
                    groq_key = load_api_key(provider="groq")
                except AuthMissingError:
                    pass
                try:
                    or_key = load_api_key(provider="openrouter")
                except AuthMissingError:
                    pass
            return ProviderRouter(
                groq_client=GroqClient(api_key=groq_key, cache_path=get_catalog_cache_path(data_dir, provider="groq")),
                openrouter_client=OpenRouterClient(api_key=or_key, cache_path=get_catalog_cache_path(data_dir, provider="openrouter")),
            )

        if args.command == "models":
            router = _build_router(args.mock)
            prov_used, models = router.list_models(
                provider=args.provider,
                force_refresh=args.refresh,
                mock=args.mock,
            )
            _emit({"ok": True, "provider": prov_used, "models": models}, as_json)
            return 0

        if args.command == "search":
            results, warnings = FreeWebLookup.search(args.query, max_results=args.limit)
            _emit({"ok": True, "results": results, "warnings": warnings}, as_json)
            return 0

        if args.command == "ask":
            router = _build_router(args.mock)
            store = SessionStore(get_db_path(data_dir))
            store.ensure_session(args.session)

            sources: list[dict[str, str]] = []
            warnings: list[str] = []
            if args.web and not args.mock:
                sources, warnings = FreeWebLookup.search(args.question, max_results=3)

            messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
            for msg in store.get_recent_messages(args.session, limit=8):
                messages.append({"role": msg["role"], "content": msg["content"]})

            user_content = args.question
            if sources:
                grounding = "\n".join(
                    f"- [{s['source']}] {s['title']}: {s['snippet']} ({s['url']})"
                    for s in sources
                )
                user_content = f"{args.question}\n\nWeb Grounding:\n{grounding}"
            messages.append({"role": "user", "content": user_content})

            res = router.chat(messages, provider=args.provider, model=args.model, mock=args.mock)
            store.add_message(args.session, "user", args.question)
            store.add_message(
                args.session,
                "assistant",
                res["content"],
                model=res["model"],
                sources=sources,
            )
            payload = {
                "ok": True,
                "session": args.session,
                "provider": res["provider"],
                "model": res["model"],
                "answer": res["content"],
                "sources": sources,
                "warnings": warnings,
                "mock": res["mock"],
            }
            if "fallback_from" in res:
                payload["fallback_from"] = res["fallback_from"]
            _emit(payload, as_json)
            return 0

        if args.command == "history":
            store = SessionStore(get_db_path(data_dir))
            if args.session:
                msgs = store.get_recent_messages(args.session, limit=args.limit)
                _emit({"ok": True, "session": args.session, "messages": msgs}, as_json)
            else:
                sessions = store.list_sessions(limit=args.limit)
                _emit({"ok": True, "sessions": sessions}, as_json)
            return 0

    except MetaError as exc:
        err_payload = {
            "ok": False,
            "error": {"code": exc.code, "message": exc.message, "details": exc.details},
        }
        if as_json:
            print(json.dumps(err_payload, indent=2))
        else:
            print(f"Error [{exc.code}]: {exc.message}", file=sys.stderr)
        return exc.exit_code

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
