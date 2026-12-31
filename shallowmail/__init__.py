"""ShallowMail: 100% offline, local-first email assistant.

Architecture (see drawing.jpg / README.md):
  1. Ingestion & parsing  -> deterministic parser, thread graph, attachments -> Markdown
  2. Local storage        -> immutable raw archive + SQLite (FTS5 BM25) + vector store
  3. Runtime & agent      -> query planner, tool executor (run_sql/search/get_script/save),
                             hybrid retrieval, reranker, answer + citations + unsent draft
"""

__version__ = "0.1.0"
