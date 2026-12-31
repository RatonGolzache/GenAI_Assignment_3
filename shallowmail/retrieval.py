"""Hybrid retrieval: FTS5 BM25 + 1024-d vector search -> top-30 -> rerank -> top-10.

Implements steps (3)-(5) of the drawing:
  (3) hybrid SQL query (lexical BM25 + vector similarity)
  (4) top-30 candidate chunks
  (5) top-10 ranked chunks (+ exact SQL rows / sent style examples are added by the agent)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .embeddings import LocalEmbeddingModel, LocalReranker
from .storage import SQLiteStore
from .textutil import expand_query

RRF_K = 60


class HybridRetriever:
    def __init__(self, store: SQLiteStore, embedder: Optional[LocalEmbeddingModel] = None, reranker: Optional[LocalReranker] = None):
        self.store = store
        self.embedder = embedder or LocalEmbeddingModel()
        self.reranker = reranker or LocalReranker()
        self.last_trace: Dict[str, Any] = {}

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 30,
        pool_k: int = 60,
        source_filter: Optional[str] = None,
        rerank: bool = True,
    ) -> List[Dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            self.last_trace = {"query": query, "fts_candidates": 0, "vector_candidates": 0, "fused_candidates": 0, "returned": 0}
            return []
        q_tokens = expand_query(query)
        fts_results = self.store.fts_search(q_tokens, limit=pool_k)
        q_vec = self.embedder.embed_text(query)
        vec_results = self.store.vector_search(q_vec, limit=pool_k)

        fts_rank = {cid: i + 1 for i, (cid, _) in enumerate(fts_results)}
        fts_score = {cid: sc for cid, sc in fts_results}
        vec_rank = {cid: i + 1 for i, (cid, _) in enumerate(vec_results)}
        vec_score = {cid: sc for cid, sc in vec_results}

        rrf: Dict[int, float] = {}
        for cid, rank in fts_rank.items():
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        for cid, rank in vec_rank.items():
            # vector side slightly lower weight; exact lexical terms stay important
            rrf[cid] = rrf.get(cid, 0.0) + 0.85 / (RRF_K + rank)
        if not rrf:
            # Last-resort fallback: recent chunks (helps empty-vocabulary queries)
            rows = self.store.conn.execute("SELECT id FROM chunks ORDER BY id DESC LIMIT ?", (candidate_k,)).fetchall()
            fused_ids = [int(r["id"]) for r in rows]
        else:
            fused_ids = [cid for cid, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))]

        chunks = self.store.get_chunks(fused_ids)
        if source_filter:
            fused_ids = [cid for cid in fused_ids if cid in chunks and chunks[cid].get("source_type") == source_filter]
        fused_ids = [cid for cid in fused_ids if cid in chunks][: max(candidate_k, top_k)]
        candidates: List[Dict[str, Any]] = []
        for cid in fused_ids:
            c = chunks[cid]
            text = c.get("text") or ""
            if c.get("source_type") == "attachment":
                rerank_text = (c.get("attachment") or "") + "\n" + text
            else:
                rerank_text = (c.get("subject") or "") + "\n" + text
            c.update({
                "chunk_id": cid,
                "rerank_text": rerank_text,
                "rrf_score": float(rrf.get(cid, 0.0)),
                "bm25_rank": fts_rank.get(cid),
                "bm25": fts_score.get(cid),
                "vec_rank": vec_rank.get(cid),
                "cosine": vec_score.get(cid),
            })
            candidates.append(c)

        if rerank and candidates:
            scores = self.reranker.rerank(query, [{"text": c["rerank_text"]} for c in candidates])
            for c, s in zip(candidates, scores):
                c["score"] = float(s)
            candidates.sort(key=lambda c: (-c.get("score", 0.0), c.get("bm25_rank") or 999, c.get("vec_rank") or 999, c["chunk_id"]))
        else:
            candidates.sort(key=lambda c: (-c.get("rrf_score", 0.0), c["chunk_id"]))
            for c in candidates:
                c["score"] = float(c.get("rrf_score", 0.0))

        out = candidates[:top_k]
        self.last_trace = {
            "query": query,
            "fts_candidates": len(fts_results),
            "vector_candidates": len(vec_results),
            "fused_candidates": len(fused_ids),
            "reranked_candidates": len(candidates),
            "returned": len(out),
            "top_chunk_ids": [c["chunk_id"] for c in out],
            "embedder": self.embedder.name,
            "reranker": self.reranker.name,
        }
        return out

    def search_messages(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search chunks then deduplicate per email message."""
        cands = self.search(query, top_k=max(top_k * 3, 20))
        out: List[Dict[str, Any]] = []
        seen = set()
        for c in cands:
            if c.get("source_type") != "email":
                continue
            mid = c.get("message_id")
            if not mid or mid in seen:
                continue
            seen.add(mid)
            out.append(c)
            if len(out) >= top_k:
                break
        return out
