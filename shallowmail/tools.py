"""Tool executor (drawing step (2)): JSON tool calls -> Python/SQL.

Tools exposed to the agent / local LLM:
  - run_sql(sql, params=None)   read-only SQL over the hybrid SQLite database
  - search(query, k=10)         hybrid FTS5 + vector retrieval + rerank
  - get_script(name=None)       extracted Markdown/text of an attachment (or list)
  - save(to, subject, body, ...) save an UNSENT draft locally; sending is impossible
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from .retrieval import HybridRetriever
from .storage import SQLiteStore
from .textutil import snippet

_READONLY_OK = re.compile(r"^\s*(?:--[^\n]*\n|/\*.*?\*/|\s)*(select|with|explain)\b", re.IGNORECASE | re.DOTALL)
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|trigger|begin|commit|rollback|savepoint)\b",
    re.IGNORECASE,
)


class ToolExecutor:
    def __init__(self, store: SQLiteStore, retriever: HybridRetriever, as_of_iso: str = ""):
        self.store = store
        self.retriever = retriever
        self.as_of_iso = as_of_iso
        self.trace: List[Dict[str, Any]] = []

    def _record(self, tool: str, args: Dict[str, Any], result: Any, ok: bool = True, summary: str = ""):
        self.trace.append({
            "step": len(self.trace) + 1,
            "tool": tool,
            "args": args,
            "ok": ok,
            "summary": summary,
        })

    def call(self, tool_name: str, **kwargs) -> Any:
        name = (tool_name or "").strip()
        if name == "run_sql":
            res = self.run_sql(kwargs.get("sql") or kwargs.get("query") or "", kwargs.get("params"))
            ok = "error" not in res
            summary = f"{res.get('row_count', 0)} row(s)" if ok else f"error: {res.get('error')}"
            self._record(name, {"sql": kwargs.get("sql") or kwargs.get("query") or "", "params": kwargs.get("params")}, res, ok, summary)
            return res
        if name == "search":
            res = self.search(
                kwargs.get("query") or "",
                k=int(kwargs.get("k") or kwargs.get("top_k") or 10),
                source=kwargs.get("source"),
                full=bool(kwargs.get("full")),
            )
            self._record(name, {"query": kwargs.get("query"), "k": kwargs.get("k") or kwargs.get("top_k") or 10, "source": kwargs.get("source")}, res, True, f"{len(res.get('candidates', []))} candidate(s)")
            return res
        if name == "get_script":
            res = self.get_script(kwargs.get("name") or kwargs.get("filename") or kwargs.get("attachment"))
            ok = "error" not in res
            self._record(name, {"name": kwargs.get("name") or kwargs.get("filename") or kwargs.get("attachment")}, res, ok, f"{res.get('length', len(res.get('attachments', [])))}")
            return res
        if name == "save":
            res = self.save(
                to=kwargs.get("to") or kwargs.get("to_addrs") or "",
                subject=kwargs.get("subject") or "",
                body=kwargs.get("body") or "",
                in_reply_to=kwargs.get("in_reply_to") or "",
                meta=kwargs.get("meta") or {},
            )
            ok = "error" not in res
            self._record(name, {"to": kwargs.get("to"), "subject": kwargs.get("subject"), "body_chars": len(str(kwargs.get("body") or ""))}, res, ok, f"draft saved (sent={res.get('sent', False)})")
            return res
        res = {"error": f"unknown tool: {name}"}
        self._record(name, kwargs, res, False, "unknown tool")
        return res

    # ------------------------------------------------------------------
    def run_sql(self, sql: str, params: Optional[List[Any]] = None, max_rows: int = 200) -> Dict[str, Any]:
        sql = (sql or "").strip()
        if not sql:
            return {"error": "empty SQL"}
        # strip a single trailing semicolon; multiple statements are rejected
        body = sql.rstrip()
        if body.endswith(";"):
            body = body[:-1].rstrip()
        if ";" in body:
            return {"error": "multiple SQL statements are not allowed"}
        if not _READONLY_OK.match(body):
            return {"error": "only read-only SELECT / WITH / EXPLAIN queries are allowed"}
        # Remove string literals before scanning for forbidden keywords
        without_strings = re.sub(r"'(?:''|[^'])*'", "''", body)
        if _FORBIDDEN.search(without_strings):
            return {"error": "write/DDL statements are not allowed through run_sql"}
        uri = self.store.db_path.resolve().as_uri() + "?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True)
            conn.row_factory = sqlite3.Row
            try:
                cur = conn.execute(body, tuple(params or []))
                rows = cur.fetchmany(max_rows + 1)
                columns = [d[0] for d in (cur.description or [])]
                truncated = len(rows) > max_rows
                rows = rows[:max_rows]
                out_rows = []
                for r in rows:
                    d = {}
                    for col in columns:
                        val = r[col]
                        if isinstance(val, (bytes, bytearray)):
                            val = "<blob>"
                        d[col] = val
                    out_rows.append(d)
                return {"columns": columns, "rows": out_rows, "row_count": len(out_rows), "truncated": truncated}
            finally:
                conn.close()
        except Exception as exc:
            return {"error": str(exc)}

    def search(self, query: str, k: int = 10, source: Optional[str] = None, full: bool = False) -> Dict[str, Any]:
        k = max(1, min(int(k or 10), 30))
        cands = self.retriever.search(query, top_k=k, source_filter=source if source in ("email", "attachment") else None)
        out = []
        for c in cands:
            out.append({
                "chunk_id": c.get("chunk_id"),
                "message_id": c.get("message_id"),
                "attachment": c.get("attachment"),
                "source_type": c.get("source_type"),
                "subject": c.get("subject"),
                "sender": c.get("sender"),
                "date": c.get("date_iso"),
                "score": round(float(c.get("score", 0.0)), 5),
                "bm25_rank": c.get("bm25_rank"),
                "vec_rank": c.get("vec_rank"),
                "text": (c.get("text") or "") if full else snippet(c.get("text", ""), 420),
            })
        return {"candidates": out, "retrieval": dict(self.retriever.last_trace)}

    def get_script(self, name: Optional[str] = None) -> Dict[str, Any]:
        if not name:
            atts = self.store.all_attachments()
            return {
                "attachments": [
                    {"id": a["id"], "filename": a["filename"], "kind": a["kind"],
                     "message_id": a["message_id"], "chars": len(a.get("text") or "")}
                    for a in atts
                ],
                "usage": "get_script(name) returns the extracted text/Markdown for an attachment",
            }
        atts = self.store.attachments_by_name(str(name))
        if not atts:
            return {"error": f"attachment not found: {name}", "available": [a["filename"] for a in self.store.all_attachments()]}
        # prefer an attachment with extracted text
        atts_sorted = sorted(atts, key=lambda a: (-(len(a.get("text") or "") > 0), -len(a.get("text") or ""), a["id"]))
        a = atts_sorted[0]
        meta = a.get("meta") or {}
        out = {
            "id": a["id"],
            "attachment": a["filename"],
            "kind": a["kind"],
            "message_id": a.get("message_id"),
            "length": len(a.get("text") or ""),
            "text": a.get("text") or "",
            "extractor": meta.get("extractor"),
        }
        if meta.get("events"):
            out["events"] = meta["events"]
        if meta.get("pages"):
            out["pages"] = meta["pages"]
        return out

    def save(self, to: str, subject: str, body: str, in_reply_to: str = "", meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not (body or "").strip():
            return {"error": "draft body is empty"}
        # Safety: drafts are ALWAYS stored unsent. There is no send path in ShallowMail.
        draft = self.store.save_draft(
            to_addrs=to or "", subject=subject or "", body=body or "",
            in_reply_to=in_reply_to or "", created_at=self.as_of_iso or None, meta=meta or {},
        )
        return draft
