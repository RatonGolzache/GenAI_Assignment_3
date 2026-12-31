"""Runtime agent: user prompt -> tool calls -> hybrid retrieval -> grounded response.

Implements the runtime flow of the drawing:
  (1) query -> local engine/planner
  (2) JSON tool calls -> ToolExecutor (run_sql / search / get_script / save)
  (3) hybrid SQL/BM25 + vector query
  (4) top-30 candidates -> reranker
  (5) top-10 chunks + exact SQL rows / sent style examples
  (6) streamed/grounded response: cited answer + verbatim quotes + unsent draft
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

from .dates import parse_as_of
from .embeddings import LocalEmbeddingModel
from .handlers import HANDLERS, HandlerContext, classify_intent, handle_generic
from .llm import select_engine
from .retrieval import HybridRetriever
from .storage import SQLiteStore, default_home, index_archive
from .tools import ToolExecutor


class _LazyMessages:
    """Loads all messages only when a handler actually iterates over the archive."""

    def __init__(self, store: SQLiteStore):
        self._store = store
        self._loaded = False
        self._items: List[Dict[str, Any]] = []
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _ensure(self):
        if not self._loaded:
            self._items = self._store.all_messages()
            self._loaded = True
            for m in self._items:
                self._cache[m["id"]] = m

    def __iter__(self):
        self._ensure()
        return iter(self._items)

    def __len__(self):
        self._ensure()
        return len(self._items)

    def __getitem__(self, item):
        self._ensure()
        return self._items[item]


class _LazyMsgById:
    """Dict-like lazy message lookup by id (SQLite primary-key hits on demand)."""

    def __init__(self, store: SQLiteStore, loader: _LazyMessages):
        self._store = store
        self._loader = loader
        self._cache = loader._cache

    def get(self, key, default=None):
        if key in self._cache:
            return self._cache[key]
        m = self._store.get_message(key)
        if m is None:
            return default
        self._cache[key] = m
        return m

    def __getitem__(self, key):
        m = self.get(key, None)
        if m is None:
            raise KeyError(key)
        return m

    def __contains__(self, key):
        return self.get(key, None) is not None

    def __len__(self):
        self._loader._ensure()
        return len(self._loader)

    def keys(self):
        self._loader._ensure()
        return self._cache.keys()


class ShallowMailAgent:
    def __init__(
        self,
        archive_path: str,
        as_of: Optional[str] = None,
        home: Optional[str] = None,
        engine: Optional[str] = None,
        model: Optional[str] = None,
        rebuild: bool = False,
        verbose: bool = False,
    ):
        self.archive_input = str(archive_path)
        self.as_of = parse_as_of(as_of)
        self.as_of_iso = self.as_of.isoformat(timespec="seconds")
        self.verbose = verbose
        self.embedder = LocalEmbeddingModel()
        self.store: SQLiteStore = index_archive(archive_path, home=home, rebuild=rebuild, embedder=self.embedder)
        self.retriever = HybridRetriever(self.store, self.embedder)
        self.tools = ToolExecutor(self.store, self.retriever, self.as_of_iso)
        loader = _LazyMessages(self.store)
        self.messages = loader
        self.msg_by_id = _LazyMsgById(self.store, loader)
        self.attachments = self.store.all_attachments()
        self.attachments_by_msg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for a in self.attachments:
            if a.get("message_id"):
                self.attachments_by_msg[a["message_id"]].append(a)
        self.llm_mode, self.llm = select_engine(engine, model)
        self.engine_name = self.llm.name if (self.llm_mode == "ollama" and self.llm is not None) else "deterministic-local"

    # ------------------------------------------------------------------
    def close(self):
        try:
            self.store.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _context(self, prompt: str) -> HandlerContext:
        return HandlerContext(
            prompt=prompt,
            as_of=self.as_of,
            as_of_iso=self.as_of_iso,
            store=self.store,
            retriever=self.retriever,
            tools=self.tools,
            messages=self.messages,
            msg_by_id=self.msg_by_id,
            user_addrs=set(self.store.user_addrs),
            user_name=self.store.user_name or "",
            attachments=self.attachments,
            attachments_by_msg=self.attachments_by_msg,
        )

    def _llm_refine_general(self, ctx: HandlerContext, result: Dict[str, Any]) -> Optional[str]:
        """Optionally refine an open-ended answer with Ollama (grounded on retrieved context)."""
        if not self.llm or self.llm_mode != "ollama":
            return None
        context_lines = []
        for e in result.get("emails", [])[:5]:
            context_lines.append(f"EMAIL [{e.get('id')}] {e.get('subject')} | from {e.get('from')} | {e.get('date')}\\n{e.get('snippet')}")
        for c in result.get("citations", [])[:3]:
            context_lines.append(f"ATTACHMENT {c.get('attachment')}: {c.get('quote')}")
        for c in self.retriever.last_trace.get("top_chunk_ids", [])[:0]:
            pass
        system = (
            "You are ShallowMail, a 100% offline email assistant. Answer ONLY from the provided context. "
            "If the context is insufficient, say so. Reply in the same language as the user. "
            "Never claim an email was sent; drafts are always unsent. Be concise and cite email ids."
        )
        user = "User question: " + ctx.prompt + "\n\nContext:\n" + "\n".join(context_lines)
        try:
            text = self.llm.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                stream=True, timeout=120.0,
            )
            return text.strip() or None
        except Exception as exc:
            if self.verbose:
                print(f"[shallowmail] Ollama unavailable ({exc}); using deterministic answer", file=sys.stderr)
            return None

    def query(self, prompt: str) -> Dict[str, Any]:
        prompt = (prompt or "").strip()
        self.tools.trace = []
        self.retriever.last_trace = {}
        t0 = time.time()
        intent, confidence = classify_intent(prompt)
        ctx = self._context(prompt)
        error_note = None
        llm_used = False
        handler = HANDLERS.get(intent, handle_generic)
        try:
            result = handler(ctx)
        except Exception as exc:  # keep CLI resilient; details in meta for debugging
            error_note = f"{type(exc).__name__}: {exc}"
            if self.verbose or os.environ.get("SHALLOWMAIL_DEBUG") == "1":
                import traceback
                traceback.print_exc()
            result = handle_generic(ctx)
            result["intent"] = intent
            result["answer"] = (
                "I hit an internal error while processing that request in full, so here is the closest grounded result: "
                + str(result.get("answer", ""))
            )

        if intent == "generic" and self.llm_mode == "ollama" and self.llm is not None and (result.get("emails") or result.get("citations")):
            refined = self._llm_refine_general(ctx, result)
            if refined:
                result["answer"] = refined
                llm_used = True

        draft = result.get("draft")
        if draft is not None:
            # Hard safety invariant: ShallowMail never sends. Drafts are unsent.
            if draft.get("sent") is not False:
                draft["sent"] = False
        out: Dict[str, Any] = {
            "answer": str(result.get("answer") or ""),
            "emails": list(result.get("emails") or []),
            "groups": list(result.get("groups") or []),
            "citations": list(result.get("citations") or []),
            "draft": draft if draft is not None else None,
            "intent": result.get("intent") or intent,
            "tool_calls": list(self.tools.trace),
            "meta": {
                "as_of": self.as_of_iso,
                "archive": self.archive_input,
                "engine": self.engine_name,
                "llm_used": llm_used,
                "embedder": self.embedder.name,
                "reranker": self.retriever.reranker.name,
                "intent_confidence": confidence,
                "message_count": int(self.store.meta.get("message_count") or 0),
                "attachment_count": int(self.store.meta.get("attachment_count") or len(self.attachments)),
                "draft_sent": bool(draft.get("sent")) if isinstance(draft, dict) else None,
                "elapsed_ms": int((time.time() - t0) * 1000),
            },
        }
        if self.retriever.last_trace:
            out["meta"]["retrieval"] = self.retriever.last_trace
        if result.get("relevance"):
            out["meta"]["relevance"] = result["relevance"]
        if error_note:
            out["meta"]["error"] = error_note
        return out

    def status(self) -> Dict[str, Any]:
        meta = dict(self.store.meta)
        return {
            "archive": self.archive_input,
            "cache_db": str(self.store.db_path),
            "message_count": int(self.store.meta.get("message_count") or 0),
            "attachment_count": int(self.store.meta.get("attachment_count") or 0),
            "user_addrs": sorted(self.store.user_addrs),
            "user_name": self.store.user_name,
            "engine": self.engine_name,
            "embedder": self.embedder.name,
            "reranker": self.retriever.reranker.name,
            "meta": meta,
        }

    def drafts(self) -> List[Dict[str, Any]]:
        return self.store.list_drafts()
