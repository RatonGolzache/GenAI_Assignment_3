"""Models 1 & 2 from the drawing: embedding model + reranker.

Drawing:
  MODEL 1: Embedding Model BGE-M3 (~0.6B) -> 1024-d vectors
  MODEL 2: Reranker Model BGE-Reranker-v2 (~0.6B) -> top-10 from top-30 candidates

The default implementation is a deterministic, dependency-light offline fallback
(1024-d hashed bilingual word/char-n-gram embeddings and a lexical concept
reranker). If `sentence-transformers` and local BGE model files are available
(set SHALLOWMAIL_EMBED_MODEL / SHALLOWMAIL_RERANK_MODEL), the real BGE models
are used through the same interface. Nothing is downloaded automatically.
"""
from __future__ import annotations

import functools
import hashlib
import os
import re
from typing import Dict, Iterable, List, Sequence

from .textutil import (
    STOPWORDS,
    collapse_ws,
    concept_tokens,
    content_tokens,
    content_stems,
    fold,
    stem,
    tokens,
)

EMBED_DIM = 1024


class HashingEmbedder:
    """Deterministic 1024-d embedder (BGE-M3-dimensional fallback, 100% offline)."""

    name = "hashing-bilingual-1024 (BGE-M3 fallback)"
    dim = EMBED_DIM

    def __init__(self, dim: int = EMBED_DIM):
        self.dim = dim
        self.name = f"hashing-bilingual-{dim} (BGE-M3 fallback)"

    @functools.lru_cache(maxsize=200000)
    def _token_grams(self, tok: str) -> tuple:
        if len(tok) < 4:
            return ()
        return tuple(tok[i:i + 4] for i in range(len(tok) - 3))

    @functools.lru_cache(maxsize=200000)
    def _concepts(self, tok: str) -> tuple:
        from .textutil import concepts_for_token

        return concepts_for_token(tok)

    def embed_text(self, text: str) -> np.ndarray:
        import numpy as np

        toks = [t for t in tokens(text or "") if t not in STOPWORDS and len(t) >= 2]
        stems = [stem(t) for t in toks]
        # term frequencies
        tf: Dict[str, float] = {}
        for s in stems:
            tf[s] = tf.get(s, 0.0) + 1.0
        feats: Dict[str, float] = {}
        for s, c in tf.items():
            feats["w:" + s] = 1.0 + np.log1p(c) if c > 1 else 1.0
            for g in self._token_grams(s):
                feats["g:" + g] = feats.get("g:" + g, 0.0) + 0.22
            for concept in self._concepts(s):
                feats["c:" + concept] = 1.2
        for a, b in zip(stems, stems[1:]):
            key = "b:" + a + "_" + b
            feats[key] = feats.get(key, 0.0) + 0.5
        v = np.zeros(self.dim, dtype=np.float32)
        for feat, w in feats.items():
            h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            n = int.from_bytes(h, "little")
            idx = n % self.dim
            sign = 1.0 if (n >> 63) & 1 else -1.0
            v[idx] += sign * float(w)
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v /= norm
        return v

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        import numpy as np

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.empty((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            mat[i] = self.embed_text(t)
        return mat


class LocalEmbeddingModel:
    """Facade choosing BGE-M3 via sentence-transformers if explicitly configured."""

    def __init__(self):
        self._impl = None
        self._backend = None
        model_name = os.environ.get("SHALLOWMAIL_EMBED_MODEL", "").strip()
        if model_name and os.environ.get("SHALLOWMAIL_DISABLE_HF", "") != "1":
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._impl = SentenceTransformer(model_name, device="cpu", local_files_only=True)
                dim = self._impl.get_sentence_embedding_dimension() or EMBED_DIM
                self._backend = f"bge:{model_name} (dim={dim})"
                self.dim = int(dim)
            except Exception:
                self._impl = None
        if self._impl is None:
            self._fallback = HashingEmbedder(EMBED_DIM)
            self._backend = self._fallback.name
            self.dim = EMBED_DIM

    @property
    def name(self) -> str:
        return self._backend

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if self._impl is not None:
            try:
                import numpy as np

                arr = self._impl.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
                return np.asarray(arr, dtype=np.float32)
            except Exception:
                pass
        return self._fallback.embed(texts)

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class LocalReranker:
    """BGE-Reranker-v2 compatible facade with deterministic lexical fallback."""

    def __init__(self):
        self._impl = None
        self._backend = "lexical-concept-reranker (BGE-Reranker-v2 fallback)"
        model_name = os.environ.get("SHALLOWMAIL_RERANK_MODEL", "").strip()
        if model_name and os.environ.get("SHALLOWMAIL_DISABLE_HF", "") != "1":
            try:
                from sentence_transformers import CrossEncoder  # type: ignore

                self._impl = CrossEncoder(model_name, device="cpu", local_files_only=True)
                self._backend = f"bge-reranker:{model_name}"
            except Exception:
                self._impl = None

    @property
    def name(self) -> str:
        return self._backend

    def _lexical_scores(self, query: str, texts: Sequence[str]) -> List[float]:
        q_toks = content_tokens(query)
        q_stems = {stem(t) for t in q_toks}
        q_concepts = set(concept_tokens(q_toks))
        q_fold = collapse_ws(fold(query))
        q_terms = [t for t in q_toks if len(t) >= 4]
        scores: List[float] = []
        for text in texts:
            t_fold = fold(text or "")
            d_toks = tokens(text or "")
            d_stems = {stem(t) for t in d_toks if t not in STOPWORDS}
            d_concepts = set(concept_tokens(d_toks))
            overlap = len(q_stems & d_stems) / max(1, len(q_stems))
            c_overlap = len(q_concepts & d_concepts) / max(1, len(q_concepts)) if q_concepts else 0.0
            # exact substring coverage of rare/long query terms (strong signal for German compounds)
            if q_terms:
                covered = sum(1 for t in q_terms if t in t_fold)
                term_cov = covered / len(q_terms)
            else:
                term_cov = 0.0
            phrase_bonus = 0.0
            if len(q_fold) >= 12 and q_fold in collapse_ws(t_fold):
                phrase_bonus = 1.0
            else:
                # longest contiguous query term pair found in document
                if len(q_toks) >= 2:
                    pairs = [f"{a} {b}" for a, b in zip(q_toks, q_toks[1:])]
                    hits = sum(1 for p in pairs if p in t_fold)
                    phrase_bonus = min(1.0, hits / max(1, len(pairs)))
            score = 0.40 * overlap + 0.22 * c_overlap + 0.23 * term_cov + 0.15 * phrase_bonus
            scores.append(float(score))
        return scores

    def rerank(self, query: str, candidates: Sequence[Dict]) -> List[float]:
        """Return one relevance score per candidate (higher is better)."""
        if not candidates:
            return []
        texts = [str(c.get("text", "")) for c in candidates]
        if self._impl is not None:
            try:
                pairs = [(query, t[:2000]) for t in texts]
                scores = self._impl.predict(pairs)
                return [float(s) for s in scores]
            except Exception:
                pass
        return self._lexical_scores(query, texts)
