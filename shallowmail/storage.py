"""Local storage: immutable raw archive + SQLite hybrid database.

Drawing (section 2):
  - Raw Mail Archive: immutable copies of .eml, .pdf, .docx, .ics ...
  - Local Hybrid Database: SQLite + FTS5 (BM25) for lexical search and
    thread/sent status, invoices/dates, unsubscribe flags; a vector table
    stores 1024-d chunk embeddings (HNSW-compatible interface; brute-force
    cosine here for small/medium local archives).
  - Unsent drafts are stored locally in a `drafts` table + .eml files.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import stat
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .archive import archive_fingerprint, iter_archive_files
from .dates import to_iso, to_ts
from .embeddings import EMBED_DIM, LocalEmbeddingModel
from .textutil import content_tokens, index_tokens

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    subject TEXT,
    sender TEXT,
    sender_addr TEXT,
    sender_name TEXT,
    sender_domain TEXT,
    recipients TEXT,
    to_addrs TEXT,
    cc TEXT,
    cc_addrs TEXT,
    date_raw TEXT,
    date_iso TEXT,
    date_ts REAL,
    body TEXT,
    body_html TEXT,
    folder TEXT,
    is_sent INTEGER DEFAULT 0,
    is_draft INTEGER DEFAULT 0,
    newsletter INTEGER DEFAULT 0,
    newsletter_score REAL DEFAULT 0,
    importance REAL DEFAULT 50,
    list_unsubscribe TEXT,
    message_id TEXT,
    in_reply_to TEXT,
    refs TEXT,
    thread_id TEXT,
    parent_id TEXT,
    has_attachments INTEGER DEFAULT 0,
    source_path TEXT,
    raw_sha TEXT,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_date ON messages(date_ts);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id);
CREATE INDEX IF NOT EXISTS idx_messages_sender ON messages(sender_addr);

CREATE TABLE IF NOT EXISTS attachments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT,
    filename TEXT,
    content_type TEXT,
    size INTEGER,
    sha256 TEXT,
    kind TEXT,
    text TEXT,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_attachments_message ON attachments(message_id);
CREATE INDEX IF NOT EXISTS idx_attachments_filename ON attachments(filename);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT,
    attachment_id INTEGER,
    source_type TEXT,
    seq INTEGER,
    text TEXT,
    tokens TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_message ON chunks(message_id);
CREATE INDEX IF NOT EXISTS idx_chunks_attachment ON chunks(attachment_id);

CREATE TABLE IF NOT EXISTS vectors (
    chunk_id INTEGER PRIMARY KEY,
    dim INTEGER,
    vec BLOB
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    tokens,
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    to_addrs TEXT,
    subject TEXT,
    body TEXT,
    in_reply_to TEXT,
    sent INTEGER DEFAULT 0,
    meta TEXT
);

CREATE VIEW IF NOT EXISTS emails AS
SELECT id, subject, sender AS "from", recipients AS "to", date_iso AS date,
       folder, is_sent, is_draft, newsletter, importance, thread_id, has_attachments
FROM messages;
"""


def chunk_text(text: str, max_chars: int = 950, overlap: int = 140) -> List[str]:
    """Paragraph-aware chunker with character overlap."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]
    pieces: List[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        # split long paragraph into sentences, then hard-wrap very long sentences
        sents = re.split(r"(?<=[.!?])\s+|\n+", para)
        buf = ""
        for s in sents:
            s = s.strip()
            if not s:
                continue
            if len(s) > max_chars:
                if buf:
                    pieces.append(buf)
                    buf = ""
                for i in range(0, len(s), max_chars - overlap):
                    pieces.append(s[i:i + max_chars])
                continue
            if buf and len(buf) + 1 + len(s) > max_chars:
                pieces.append(buf)
                buf = s
            else:
                buf = (buf + " " + s).strip() if buf else s
        if buf:
            pieces.append(buf)
    chunks: List[str] = []
    cur = ""
    for piece in pieces:
        if not cur:
            cur = piece
        elif len(cur) + 2 + len(piece) <= max_chars:
            cur = cur + "\n\n" + piece
        else:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap > 0 and len(cur) > overlap else ""
            if tail and len(tail) + 2 + len(piece) <= max_chars:
                cur = tail + "\n\n" + piece
            else:
                cur = piece
    if cur:
        chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]


def _safe_name(name: str) -> str:
    name = os.path.basename(name or "file")
    name = re.sub(r"[^A-Za-z0-9._\-]+", "_", name)
    return name[:120] or "file"


def _make_readonly(path: Path):
    try:
        os.chmod(path, stat.S_IREAD)
    except Exception:
        pass


def _mirror_raw_archive(archive_path: Path, raw_dir: Path) -> None:
    """Store immutable copies of original archive files under raw/source/."""
    src_dir = raw_dir / "source"
    src_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.is_file():
        target = src_dir / archive_path.name
        if not target.exists():
            shutil.copyfile(archive_path, target)
            _make_readonly(target)
        return
    for f in iter_archive_files(archive_path):
        try:
            rel = f.relative_to(archive_path)
        except Exception:
            continue
        target = src_dir / rel
        if target.exists():
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)
            _make_readonly(target)
        except Exception:
            continue


def _store_raw_attachments(attachments, raw_dir: Path) -> None:
    att_dir = raw_dir / "attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    for att in attachments:
        if not att.data:
            continue
        target = att_dir / f"{att.sha256[:10]}_{_safe_name(att.filename)}"
        if target.exists():
            continue
        try:
            target.write_bytes(att.data)
            _make_readonly(target)
        except Exception:
            continue


def _remove_tree(path: Path):
    if not path.exists():
        return
    def _onerror(func, p, exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except Exception:
            pass
    shutil.rmtree(path, onerror=_onerror)


def default_home() -> Path:
    env = os.environ.get("SHALLOWMAIL_HOME", "").strip()
    if env:
        return Path(env).expanduser()
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if local:
        return Path(local) / "shallowmail"
    return Path.home() / ".shallowmail"


class SQLiteStore:
    def __init__(self, db_path: Path, base_dir: Optional[Path] = None):
        self.db_path = Path(db_path)
        self.base_dir = Path(base_dir) if base_dir else self.db_path.parent
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.meta: Dict[str, str] = {}
        try:
            for row in self.conn.execute("SELECT key, value FROM meta"):
                self.meta[row["key"]] = row["value"]
        except Exception:
            pass
        try:
            self.user_addrs = set(json.loads(self.meta.get("user_addrs", "[]")))
        except Exception:
            self.user_addrs = set()
        self.user_name = self.meta.get("user_name", "")
        self._vectors: Optional[Tuple[Any, Any]] = None
        self._vector_id_to_row: Optional[Dict[int, int]] = None
        self._vector_norms = None

    # -- lifecycle ---------------------------------------------------------
    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    # -- messages ----------------------------------------------------------
    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for k in ("to_addrs", "cc_addrs", "refs"):
            try:
                d[k] = json.loads(d.get(k) or "[]")
            except Exception:
                d[k] = []
        for k in ("is_sent", "is_draft", "newsletter", "has_attachments"):
            d[k] = bool(d.get(k))
        try:
            d["meta"] = json.loads(d.get("meta") or "{}")
        except Exception:
            d["meta"] = {}
        return d

    def all_messages(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM messages ORDER BY date_ts IS NULL, date_ts, id").fetchall()
        return [self._row_to_message(r) for r in rows]

    def get_message(self, mail_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM messages WHERE id = ?", (mail_id,)).fetchone()
        return self._row_to_message(row) if row else None

    def messages_by_ids(self, ids: Sequence[str]) -> List[Dict[str, Any]]:
        if not ids:
            return []
        qmarks = ",".join("?" for _ in ids)
        rows = self.conn.execute(f"SELECT * FROM messages WHERE id IN ({qmarks})", tuple(ids)).fetchall()
        return [self._row_to_message(r) for r in rows]

    # -- attachments -------------------------------------------------------
    @staticmethod
    def _row_to_attachment(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        try:
            d["meta"] = json.loads(d.get("meta") or "{}")
        except Exception:
            d["meta"] = {}
        return d

    def all_attachments(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM attachments ORDER BY id").fetchall()
        return [self._row_to_attachment(r) for r in rows]

    def get_attachment(self, att_id: int) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM attachments WHERE id = ?", (att_id,)).fetchone()
        return self._row_to_attachment(row) if row else None

    def attachments_by_name(self, filename: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM attachments WHERE lower(filename) = lower(?) ORDER BY id", (filename,)).fetchall()
        if rows:
            return [self._row_to_attachment(r) for r in rows]
        rows = self.conn.execute("SELECT * FROM attachments WHERE lower(filename) LIKE lower(?) ORDER BY id", (f"%{filename}%",)).fetchall()
        return [self._row_to_attachment(r) for r in rows]

    def attachments_for_message(self, mail_id: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM attachments WHERE message_id = ? ORDER BY id", (mail_id,)).fetchall()
        return [self._row_to_attachment(r) for r in rows]

    # -- chunks / vectors --------------------------------------------------
    def get_chunks(self, chunk_ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        if not chunk_ids:
            return {}
        qmarks = ",".join("?" for _ in chunk_ids)
        rows = self.conn.execute(
            f"""SELECT c.id AS chunk_id, c.message_id, c.attachment_id, c.source_type,
                       c.seq, c.text, m.subject, m.sender, m.date_iso, m.folder,
                       m.is_sent, m.importance, m.newsletter,
                       a.filename AS attachment
                FROM chunks c
                LEFT JOIN messages m ON m.id = c.message_id
                LEFT JOIN attachments a ON a.id = c.attachment_id
                WHERE c.id IN ({qmarks})""",
            tuple(chunk_ids),
        ).fetchall()
        return {int(r["chunk_id"]): dict(r) for r in rows}

    def fts_search(self, tokens_query: Sequence[str], limit: int = 60) -> List[Tuple[int, float]]:
        toks = [t for t in dict.fromkeys(tokens_query) if re.fullmatch(r"[a-z0-9_]+", t or "")]
        if not toks:
            return []
        match_expr = " OR ".join(toks)
        try:
            rows = self.conn.execute(
                "SELECT chunk_id, bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
                (match_expr, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(int(r["chunk_id"]), float(r["score"])) for r in rows]

    def load_vectors(self):
        if self._vectors is None:
            # Fast path: memory-mapped contiguous vectors written at index time
            vec_file = self.base_dir / "vectors.npy" if self.base_dir is not None else None
            ids_file = self.base_dir / "vector_ids.npy" if self.base_dir is not None else None
            if vec_file is not None and vec_file.exists() and ids_file.exists():
                try:
                    import numpy as np

                    mat = np.load(vec_file, mmap_mode="r")
                    ids = np.load(ids_file)
                    if mat.ndim == 2 and ids.ndim == 1 and mat.shape[0] == ids.shape[0]:
                        self._vectors = (ids.astype(np.int64, copy=False), mat)
                        return self._vectors
                except Exception:
                    pass
            import numpy as np

            ids: List[int] = []
            vecs: List[Any] = []
            for row in self.conn.execute("SELECT chunk_id, dim, vec FROM vectors ORDER BY chunk_id"):
                arr = np.frombuffer(row["vec"], dtype=np.float32)
                ids.append(int(row["chunk_id"]))
                vecs.append(arr)
            id_arr = np.asarray(ids, dtype=np.int64)
            mat = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, EMBED_DIM), dtype=np.float32)
            self._vectors = (id_arr, mat)
        return self._vectors

    def vector_search(self, query_vec, limit: int = 60) -> List[Tuple[int, float]]:
        import numpy as np

        id_arr, mat = self.load_vectors()
        if id_arr.size == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != mat.shape[1]:
            return []
        norms = self._vector_norms
        if norms is None or getattr(norms, "shape", (0,))[0] != mat.shape[0]:
            norms = np.linalg.norm(mat, axis=1)
            norms[norms == 0] = 1.0
            self._vector_norms = norms
        sims = (mat @ q) / norms
        if limit >= sims.shape[0]:
            idx = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, limit - 1)[:limit]
            idx = part[np.argsort(-sims[part])]
        return [(int(id_arr[i]), float(sims[i])) for i in idx]

    # -- drafts ------------------------------------------------------------
    def save_draft(self, to_addrs: str, subject: str, body: str, in_reply_to: str = "",
                   created_at: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        created_at = created_at or to_iso(__import__("datetime").datetime.now().astimezone())
        cur = self.conn.execute(
            "INSERT INTO drafts(created_at, to_addrs, subject, body, in_reply_to, sent, meta) VALUES (?,?,?,?,?,0,?)",
            (created_at, to_addrs, subject, body, in_reply_to, json.dumps(meta or {}, ensure_ascii=False)),
        )
        self.conn.commit()
        draft_id = int(cur.lastrowid)
        draft = {
            "id": draft_id, "to": to_addrs, "subject": subject, "body": body,
            "in_reply_to": in_reply_to, "sent": False, "created_at": created_at,
            "saved_to": "Drafts (local, unsent)",
        }
        # Store an unsent .eml copy in the local Drafts folder
        try:
            drafts_dir = self.base_dir / "drafts"
            drafts_dir.mkdir(parents=True, exist_ok=True)
            fname = f"draft_{draft_id:04d}_{_safe_name(subject)[:50]}.eml"
            eml = (
                f"From: {self.user_name or 'me'}\n"
                f"To: {to_addrs}\n"
                f"Subject: {subject}\n"
                f"Date: {created_at}\n"
                f"X-ShallowMail-Draft: true\n"
                f"X-ShallowMail-Sent: false\n"
                f"In-Reply-To: {in_reply_to}\n"
                f"Content-Type: text/plain; charset=utf-8\n"
                f"Content-Transfer-Encoding: 8bit\n\n"
                f"{body}\n"
            )
            (drafts_dir / fname).write_text(eml, encoding="utf-8")
            draft["file"] = str(drafts_dir / fname)
        except Exception:
            pass
        return draft

    def list_drafts(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM drafts ORDER BY id DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["meta"] = json.loads(d.get("meta") or "{}")
            except Exception:
                d["meta"] = {}
            d["sent"] = bool(d.get("sent"))
            d["to"] = d.pop("to_addrs", "")
            out.append(d)
        return out


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------
def index_archive(archive_path, home=None, rebuild: bool = False, embedder: Optional[LocalEmbeddingModel] = None) -> SQLiteStore:
    archive = Path(archive_path).expanduser()
    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {archive}")
    fp = archive_fingerprint(archive)
    base = Path(home).expanduser() if home else default_home()
    cache_dir = base / "cache" / fp[:24]
    db_path = cache_dir / "index.sqlite"
    if db_path.exists() and not rebuild:
        try:
            store = SQLiteStore(db_path, base_dir=cache_dir)
            if store.meta.get("fingerprint") == fp and store.meta.get("schema_version") == "2":
                return store
            store.close()
        except Exception:
            pass
    embedder = embedder or LocalEmbeddingModel()
    if rebuild and cache_dir.exists():
        _remove_tree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_dir / f"index.sqlite.tmp.{os.getpid()}"
    if tmp_path.exists():
        try:
            tmp_path.unlink()
        except Exception:
            pass

    from .ingest import load_archive

    data = load_archive(archive)
    raw_dir = cache_dir / "raw"
    try:
        _mirror_raw_archive(archive, raw_dir)
        _store_raw_attachments(data.attachments, raw_dir)
    except Exception:
        pass

    conn = sqlite3.connect(str(tmp_path))
    conn.executescript(SCHEMA)
    meta = {
        "schema_version": "2",
        "fingerprint": fp,
        "archive_path": str(archive.resolve()),
        "built_at": to_iso(__import__("datetime").datetime.now().astimezone()),
        "embedder": embedder.name,
        "embed_dim": str(embedder.dim),
        "user_addrs": json.dumps(sorted(data.user_addrs)),
        "user_name": data.user_name,
        "manifest": json.dumps(data.manifest, ensure_ascii=False, default=str),
    }

    # ---- messages ----
    for m in data.mails:
        conn.execute(
            """INSERT OR REPLACE INTO messages(
                id, subject, sender, sender_addr, sender_name, sender_domain, recipients,
                to_addrs, cc, cc_addrs, date_raw, date_iso, date_ts, body, body_html,
                folder, is_sent, is_draft, newsletter, newsletter_score, importance,
                list_unsubscribe, message_id, in_reply_to, refs, thread_id, parent_id,
                has_attachments, source_path, raw_sha, meta)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                m.id, m.subject, m.sender, m.sender_addr, m.sender_name, m.sender_domain,
                m.recipients, json.dumps(m.to_addrs, ensure_ascii=False), m.cc,
                json.dumps(m.cc_addrs, ensure_ascii=False), m.date_raw, to_iso(m.date_dt),
                to_ts(m.date_dt), m.body, m.body_html, m.folder, int(m.is_sent), int(m.is_draft),
                int(m.newsletter), float(m.newsletter_score), float(m.importance),
                m.list_unsubscribe, m.message_id, m.in_reply_to,
                json.dumps(m.references, ensure_ascii=False), m.thread_id, m.parent_id,
                int(m.has_attachments), m.source_path, m.raw_sha,
                json.dumps({"attachments": m.attachment_files}, ensure_ascii=False),
            ),
        )

    # ---- attachments ----
    att_id_by_index: Dict[int, int] = {}
    for idx, att in enumerate(data.attachments):
        cur = conn.execute(
            """INSERT INTO attachments(message_id, filename, content_type, size, sha256, kind, text, meta)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                att.message_id, att.filename, att.content_type, len(att.data or b""),
                att.sha256, att.kind, att.text,
                json.dumps(att.meta, ensure_ascii=False, default=str),
            ),
        )
        att_id_by_index[idx] = int(cur.lastrowid)

    # ---- chunks, FTS tokens, embeddings ----
    chunk_rows: List[Tuple[int, int]] = []  # (chunk_id, ...)
    texts_for_embed: List[str] = []
    insert_sql = """INSERT INTO chunks(message_id, attachment_id, source_type, seq, text, tokens)
                    VALUES (?,?,?,?,?,?)"""
    chunk_id_for_embed: List[int] = []

    for m in data.mails:
        chunks = chunk_text(m.body) if m.body.strip() else []
        if not chunks:
            chunks = [m.subject or "(empty message)"]
        for seq, ch in enumerate(chunks):
            index_text = (m.subject or "") + "\n" + ch
            toks = index_tokens(index_text)
            token_str = " ".join(dict.fromkeys(toks))
            cur = conn.execute(insert_sql, (m.id, None, "email", seq, ch, token_str))
            cid = int(cur.lastrowid)
            if token_str:
                conn.execute("INSERT INTO chunks_fts(chunk_id, tokens) VALUES (?,?)", (cid, token_str))
            chunk_id_for_embed.append(cid)
            texts_for_embed.append(index_text)

    for idx, att in enumerate(data.attachments):
        if not att.text.strip():
            continue
        aid = att_id_by_index[idx]
        chunks = chunk_text(att.text)
        for seq, ch in enumerate(chunks):
            index_text = (att.filename or "") + "\n" + ch
            toks = index_tokens(index_text)
            token_str = " ".join(dict.fromkeys(toks))
            cur = conn.execute(insert_sql, (att.message_id, aid, "attachment", seq, ch, token_str))
            cid = int(cur.lastrowid)
            if token_str:
                conn.execute("INSERT INTO chunks_fts(chunk_id, tokens) VALUES (?,?)", (cid, token_str))
            chunk_id_for_embed.append(cid)
            texts_for_embed.append(index_text)

    vectors = None
    if texts_for_embed:
        import numpy as np

        vectors = embedder.embed(texts_for_embed)
        conn.executemany(
            "INSERT INTO vectors(chunk_id, dim, vec) VALUES (?,?,?)",
            [(int(cid), int(vec.shape[0]), vec.astype(np.float32).tobytes()) for cid, vec in zip(chunk_id_for_embed, vectors)],
        )

    meta["message_count"] = str(len(data.mails))
    meta["attachment_count"] = str(len(data.attachments))
    meta["chunk_count"] = str(len(chunk_id_for_embed))
    for k, v in meta.items():
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?,?)", (k, str(v)))
    conn.commit()
    conn.close()

    # Fast mmap sidecar for vector search (DB table remains the source of truth)
    if vectors is not None:
        try:
            import numpy as np

            vec_tmp = cache_dir / f"vectors.tmp.{os.getpid()}.npy"
            ids_tmp = cache_dir / f"vector_ids.tmp.{os.getpid()}.npy"
            with open(vec_tmp, "wb") as fh:
                np.save(fh, np.asarray(vectors, dtype=np.float32))
            with open(ids_tmp, "wb") as fh:
                np.save(fh, np.asarray(chunk_id_for_embed, dtype=np.int64))
            os.replace(vec_tmp, cache_dir / "vectors.npy")
            os.replace(ids_tmp, cache_dir / "vector_ids.npy")
        except Exception:
            pass

    try:
        os.replace(tmp_path, db_path)
    except Exception:
        # e.g. concurrent writer: fall back to loading temporary DB via copy
        try:
            shutil.copyfile(tmp_path, db_path)
        finally:
            try:
                tmp_path.unlink()
            except Exception:
                pass
    return SQLiteStore(db_path, base_dir=cache_dir)
