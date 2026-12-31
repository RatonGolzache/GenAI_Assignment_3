"""ShallowMail command line interface.

Usage:
  shallowmail query --archive <dir> --as-of <ISO-8601> --prompt "<question>"
  shallowmail index --archive <dir>
  shallowmail status --archive <dir>
  shallowmail drafts --archive <dir>
  shallowmail chat --archive <dir>

`query` prints one JSON object on stdout (ASCII-escaped, valid under any locale).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

from . import __version__


def _json_default(obj):
    return str(obj)


def _emit(obj: Any, pretty: bool = False):
    # ensure_ascii=True keeps stdout pure ASCII (safe with cp1252 pipes on Windows)
    text = json.dumps(obj, ensure_ascii=True, indent=2 if pretty else None, default=_json_default)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _print_human(result: Dict[str, Any]):
    print(result.get("answer", ""))
    draft = result.get("draft")
    if draft:
        print("\n--- UNSENT DRAFT ---")
        print(f"To: {draft.get('to', '')}")
        print(f"Subject: {draft.get('subject', '')}")
        print(draft.get("body", ""))
        print("--- (not sent) ---")
    emails = result.get("emails") or []
    if emails:
        print("\nEmails:")
        for e in emails:
            print(f"  - [{e.get('id')}] {e.get('subject')} — {e.get('from')} ({e.get('date')})")
    for g in result.get("groups") or []:
        print(f"\nGroup: {g.get('label')} — count={g.get('count')} months={', '.join(g.get('months') or [])}")
    for c in result.get("citations") or []:
        print(f"\nCitation ({c.get('attachment')}, page {c.get('page')}): \"{c.get('quote')}\"")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="shallowmail",
        description="ShallowMail — 100% offline, local-first email assistant (hybrid search, citations, unsent drafts).",
    )
    p.add_argument("--version", action="version", version=f"shallowmail {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--archive", required=True, help="Mail archive directory/file (Maildir, .eml, .jsonl, .json, .mbox + attachments)")
        sp.add_argument("--home", default=None, help="Local ShallowMail data directory (default: ~/.shallowmail or SHALLOWMAIL_HOME)")
        sp.add_argument("--engine", default="auto", choices=["auto", "local", "ollama"], help="Inference engine (default: auto -> deterministic local; ollama is opt-in)")
        sp.add_argument("--model", default=None, help="Ollama model name (e.g. qwen3.5:3b or gemma4:4b)")
        sp.add_argument("--rebuild", action="store_true", help="Rebuild the local hybrid index")
        sp.add_argument("--verbose", "-v", action="store_true")

    q = sub.add_parser("query", help="Ask a question against an archive")
    add_common(q)
    q.add_argument("--as-of", dest="as_of", default=None, help="Reference time (ISO-8601), e.g. 2026-12-30T19:00:00+01:00")
    q.add_argument("--prompt", required=True, help="User prompt (DE/EN)")
    q.add_argument("--pretty", action="store_true", help="Pretty-print JSON / human-readable")
    q.add_argument("--human", action="store_true", help="Print a human-readable answer instead of JSON")

    idx = sub.add_parser("index", help="Build/refresh the local hybrid index")
    add_common(idx)

    st = sub.add_parser("status", help="Show archive/index status")
    add_common(st)

    dr = sub.add_parser("drafts", help="List saved unsent drafts")
    add_common(dr)

    ch = sub.add_parser("chat", help="Interactive terminal chat (answers are grounded; drafts are never sent)")
    add_common(ch)
    ch.add_argument("--as-of", dest="as_of", default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "query":
            from .agent import ShallowMailAgent

            as_of = args.as_of or datetime.now().astimezone().isoformat(timespec="seconds")
            with ShallowMailAgent(
                args.archive, as_of=as_of, home=args.home, engine=args.engine,
                model=args.model, rebuild=args.rebuild, verbose=args.verbose,
            ) as agent:
                result = agent.query(args.prompt)
            if getattr(args, "human", False):
                _print_human(result)
            else:
                _emit(result, pretty=bool(getattr(args, "pretty", False)))
            return 0
        if args.command == "index":
            from .agent import ShallowMailAgent

            with ShallowMailAgent(
                args.archive, as_of=datetime.now().astimezone().isoformat(timespec="seconds"),
                home=args.home, engine="local", rebuild=args.rebuild, verbose=args.verbose,
            ) as agent:
                info = agent.status()
            _emit({
                "status": "indexed",
                "archive": info["archive"],
                "cache_db": info["cache_db"],
                "message_count": info["message_count"],
                "attachment_count": info["attachment_count"],
                "chunk_count": info["meta"].get("chunk_count"),
                "embedder": info["embedder"],
            }, pretty=True)
            return 0
        if args.command == "status":
            from .agent import ShallowMailAgent

            with ShallowMailAgent(
                args.archive, as_of=datetime.now().astimezone().isoformat(timespec="seconds"),
                home=args.home, engine="local", rebuild=False, verbose=args.verbose,
            ) as agent:
                info = agent.status()
            _emit(info, pretty=True)
            return 0
        if args.command == "drafts":
            from .agent import ShallowMailAgent

            with ShallowMailAgent(
                args.archive, as_of=datetime.now().astimezone().isoformat(timespec="seconds"),
                home=args.home, engine="local", verbose=args.verbose,
            ) as agent:
                drafts = agent.drafts()
            _emit({"drafts": drafts}, pretty=True)
            return 0
        if args.command == "chat":
            from .agent import ShallowMailAgent

            as_of = args.as_of or datetime.now().astimezone().isoformat(timespec="seconds")
            with ShallowMailAgent(
                args.archive, as_of=as_of, home=args.home, engine=args.engine,
                model=args.model, rebuild=args.rebuild, verbose=args.verbose,
            ) as agent:
                print("ShallowMail interactive mode. Drafts are saved unsent. Type 'exit' to quit.", file=sys.stderr)
                for line in sys.stdin:
                    prompt = line.strip()
                    if not prompt:
                        continue
                    if prompt.lower() in ("exit", "quit", ":q"):
                        break
                    result = agent.query(prompt)
                    _print_human(result)
                    print()
            return 0
    except FileNotFoundError as exc:
        print(f"shallowmail: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if getattr(args, "verbose", False):
            import traceback
            traceback.print_exc()
        print(f"shallowmail: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
