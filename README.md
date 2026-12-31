## Models used

Free Gemini Browser App: Auto

Gemini Plus Browser App: Helium, low thinking

Gemini Plus Browser App: Helium, high thinking

OpenCode CLI: DeepSeek V4.1 Flash 1214 (Free), max thinking


# Exercise 3: ShallowMail — offline local-first email assistant

ShallowMail is a **100% offline, local-first** email assistant built from the
architecture in [`drawing.jpg`](drawing.jpg) and validated by the test suite in
[`tests/test_shallowmail.py`](tests/test_shallowmail.py).

It ingests a local mail archive, builds an immutable raw copy + a hybrid
SQLite index (FTS5 BM25 + 1024-d vector search), retrieves and reranks relevant
chunks, and answers natural-language prompts with **cited answers, verbatim
contract quotes and unsent drafts only**. Nothing is ever sent and no network
call is made unless a local Ollama / BGE model is explicitly enabled.

## Quick start

```bash
pip install -e .                 # installs the `shallowmail` command (deps: numpy)
# optional richer PDF backends (already used when installed):
pip install -e ".[pdf]"          # PyMuPDF + pypdf

# ask a question (JSON on stdout)
shallowmail query \
  --archive tests/fixtures/mini_archive \
  --as-of 2026-12-30T19:00:00+01:00 \
  --prompt "Where and when is tomorrow's experiment design exam?"

# pretty JSON / human-readable output
shallowmail query --archive ... --as-of ... --prompt "..." --pretty
shallowmail query --archive ... --as-of ... --prompt "..." --human

# other commands
shallowmail index  --archive data/mails.jsonl
shallowmail status --archive data/mails.jsonl
shallowmail drafts --archive tests/fixtures/mini_archive
shallowmail chat   --archive data/mails.jsonl
```

If the package is not installed on `PATH`, the repo-root `shallowmail.cmd`
fallback runs `python -m shallowmail` directly (from the repository root).

Run the test suite:

```bash
python -m pytest -q             # 8 passed
```

> Note on the fixture: the starter repository shipped `tests/fixtures/` empty
> (no `mini_archive`), so `scripts/build_mini_archive.py` deterministically
> recreates a small fixture covering all eight test scenarios (22 `.eml`
> emails + embedded `hausrat_2025.pdf`). `tests/conftest.py` builds it
> automatically only if `tests/fixtures/mini_archive` is missing, so an
> official fixture is never modified or mixed with it. The application itself
> is generic and reads the archive format described below.

## Architecture (mapped to `drawing.jpg`)

| Drawing component | Implementation |
|---|---|
| **1. Ingestion & parsing** | |
| Mail client sync (IMAP / local Maildir) | `shallowmail/ingest.py`: recursive archive loader for Maildir / flat `.eml`, `.jsonl`/`.ndjson` (e.g. `data/mails.jsonl`), `.json`, `.mbox` |
| Deterministic parser: thread graph, metadata, PDF/DOCX → text | `ingest.py` (metadata, union-find thread graph via `Message-ID`/`In-Reply-To`/`References`/subject fallback), `documents.py` (`.eml` MIME, HTML, PDF, DOCX, ICS parsing) |
| Raw Mail Archive: immutable `.eml`, `.pdf`, `.docx`, `.ics` copies | `storage.py`: `cache/<fingerprint>/raw/source/` + `raw/attachments/` read-only copies; originals are never modified |
| **2. Local storage** | |
| Local Hybrid Database (SQLite + FTS5 BM25 \| vector storage) | `storage.py`: SQLite tables `messages`, `attachments`, `chunks`, `vectors`, `drafts`; FTS5 table `chunks_fts` with `unicode61 remove_diacritics` and BM25; `emails` SQL view for the tool executor |
| Threads & sent status (#4), invoices/dates (#1, #6, #7), unsubscribe flags (#3) | SQL columns: `thread_id`, `is_sent`, `date_ts`, `newsletter`, `importance`, `list_unsubscribe` |
| Vector storage: email + contract PDF chunk embeddings | `vectors(chunk_id, dim, vec)` with 1024-d float32 embeddings; cosine top-k search in `storage.py` (numpy; HNSW-compatible interface) |
| **3. Runtime & agent** | |
| User prompt DE/EN → query | `cli.py` + `handlers.py` intent classifier (job tracking, seminar link, newsletter triage, reply status, drafting, schedule lookup, bill aggregation, contract QA, generic fallback) |
| Local inference engine (Ollama: Qwen 3.5 3B / Gemma 4 4B, Q4) | `llm.py`: `OllamaEngine` (`/api/chat`, streamed NDJSON). Opt-in via `--engine ollama` or `SHALLOWMAIL_LLM=ollama[:model]`; default is the deterministic local engine so everything works offline without a GPU |
| JSON tool calls → `run_sql()`, `search()`, `get_script()`, `save()` → Tool Executor (Python/SQL) | `tools.py`: read-only SQL executor (SELECT/WITH/EXPLAIN only, single statement, row cap), hybrid search, attachment text lookup (`get_script`), unsent draft save (`save`) |
| Hybrid SQL query → top-30 candidate chunks | `retrieval.py`: FTS5 BM25 top-60 + vector top-60 → reciprocal-rank fusion → top-30 |
| **MODEL 1**: Embedding model BGE-M3 (≈0.6B) → 1024-d vectors | `embeddings.py`: `LocalEmbeddingModel` (1024-d hashed bilingual word/char-n-gram + concept embeddings by default; BGE-M3 via `sentence-transformers` if `SHALLOWMAIL_EMBED_MODEL` points to local files) |
| **MODEL 2**: Reranker BGE-Reranker-v2 (≈0.6B) | `embeddings.py`: `LocalReranker` (lexical/concept reranker by default; BGE cross-encoder if `SHALLOWMAIL_RERANK_MODEL` points to local files) → top-10 chunks |
| **MODEL 3** output → streamed response | `agent.py`: grounded answer + cited `emails`, `groups`, `citations`, `draft`, tool-call trace |
| Safe outputs: cited answers + verbatim contract quotes; unsent draft saved to IMAP/Drafts folder | `handlers.py` + `tools.py` + `storage.py`: `citations` keep exact quoted text + attachment + page; `drafts` table + `.eml` copy under `<cache>/drafts/`; invariant `draft.sent == false` enforced in `agent.py` |

### End-to-end flow per query

1. CLI parses `--archive`, `--as-of`, `--prompt`.
2. `storage.index_archive()` computes an archive fingerprint and builds/reuses
   a local index under `SHALLOWMAIL_HOME` (default `%LOCALAPPDATA%\shallowmail`
   or `~/.shallowmail`). Raw originals are mirrored read-only.
3. The deterministic intent planner selects a handler (or generic retrieval).
4. Handlers call tools: `run_sql(...)`, `search(...)`, `get_script(...)`,
   `save(...)`; every call is logged in `tool_calls`.
5. Hybrid retrieval fuses FTS5 BM25 and 1024-d cosine results (RRF), reranks
   the top-30 candidates down to the top-10.
6. The answer is produced from exact SQL rows / retrieved chunks, with
   verbatim citations and, if requested, an unsent draft.
7. `query` prints a single JSON object (ASCII-escaped, safe under any Windows
   console code page):

```json
{
  "answer": "...",
  "emails": [{"id": "...", "subject": "...", "from": "...", "date": "..."}],
  "groups": [{"label": "...", "count": 6, "months": ["2026-07", "..."]}],
  "citations": [{"attachment": "hausrat_2025.pdf", "quote": "exact text", "page": 1}],
  "draft": {"to": "...", "subject": "...", "body": "...", "sent": false},
  "intent": "contract_qa",
  "tool_calls": [{"step": 1, "tool": "search", "args": {}, "ok": true}],
  "meta": {"engine": "deterministic-local", "as_of": "...", "message_count": 22}
}
```

## Archive formats supported

`--archive` can point to a directory or a single file:

- **Maildir / directory of `.eml`**: folder inferred from path segments
  (`sent`/`gesendet`/`outbox`, `draft`/`entwurf`, `trash`, `spam`, `archive`,
  otherwise `Inbox`). MIME multipart bodies and attachments (PDF, DOCX,
  calendar `.ics`, text/HTML) are parsed; filenames like `job_invite_en.eml`
  become IDs (or `X-ShallowMail-Id` / `X-Id` / Message-ID local part).
- **`.jsonl` / `.ndjson`**: one mail per line, like `data/mails.jsonl`
  (`id`, `subject`, `from`, `to`, `body`) plus optional fields: `date`,
  `folder`/`mailbox`/`labels`, `is_sent`, `is_draft`, `cc`, `headers`,
  `list_unsubscribe`, `importance`, `newsletter`, `attachments`
  (paths, base64, or extracted text).
- **`.json`**: list of mails or `{"mails": [...]}` / `{"emails": [...]}`.
- **`.mbox`**: each message parsed like `.eml`.
- **Loose documents** (`.pdf`, `.docx`, `.ics`, `.txt`, `.md`, `.html`) are
  indexed as attachments even when no email references them.
- Optional `manifest.json` / `mailbox.json` / `account.json` with user
  identity (`user`, `email`, `addresses`, `name`). Otherwise the user is
  inferred from the Sent folder / most common recipient.

Dates are parsed from `date` fields, headers, or common formats; if missing
(e.g. the Enron `data/mails.jsonl`), best-effort inference from the body/ID is
used. `--as-of` controls relative time windows (`last week`, `tomorrow`) and
draft timestamps.

## Offline & safety guarantees

- **No send path exists.** `save()` only writes to the local `drafts` table
  and `<cache>/drafts/*.eml` with `X-ShallowMail-Sent: false`; `draft.sent` is
  always `false`.
- **Read-only SQL tool.** `run_sql` rejects anything but a single
  `SELECT`/`WITH`/`EXPLAIN` statement, blocks DDL/DML keywords and opens the
  database in `mode=ro`.
- **Immutable raw archive.** Originals are copied into the cache and marked
  read-only; the source archive is never modified.
- **No hidden network access.** Default runtime makes no network calls. Real
  BGE models are loaded only from local files when configured; Ollama is used
  only when explicitly requested (`--engine ollama` or `SHALLOWMAIL_LLM=...`).
- **Bilingual (DE/EN).** A small deterministic concept lexicon expands
  queries/documents across languages (e.g. `water damage` ↔ `Wasserschaden`,
  `phone bill` ↔ `Handyrechnung`, `application` ↔ `Bewerbung`), in addition
  to char n-gram embeddings and German-aware normalisation.

## Performance notes

- **Lazy imports:** `--help`/`--version` avoid loading the agent stack; numpy and
  the ingestion/document parser are imported only when a query actually needs
  vector search or index building. SQL/scan-based intents therefore skip the
  ~200 ms numpy import.
- **Memory-mapped vectors:** index builds also write `vectors.npy` +
  `vector_ids.npy` next to the SQLite DB; retrieval memory-maps them instead of
  deserialising one SQLite blob per chunk (the SQLite `vectors` table remains
  the source of truth). Cache schema version is `2`; old caches rebuild once.
- **Lazy message loading:** an agent initialises with lazy message views, so
  generic and SQL-only queries fetch only the messages they need instead of
  loading every body up front. Handlers that scan all mail (seminar, reply,
  drafting, schedule) load them on first iteration.
- **Faster indexing:** ASCII fast path in text folding, precompiled
  promo/work pattern regexes, and single-pass attachment/vector sidecar writes.
- **Persistent mode:** `shallowmail chat` keeps the agent, index, FTS and vector
  search in memory across prompts, amortising the ~0.2 s CLI startup.
- Some specialised handlers now answer from exact SQL rows / direct attachment
  scans and only fall back to hybrid `search(...)` when needed (e.g. seminar
  fallback, reply fallback, generic questions, or contract QA without matching
  attachments).

## Configuration

| Variable | Meaning |
|---|---|
| `SHALLOWMAIL_HOME` | Local cache/home directory (index, raw copies, drafts) |
| `SHALLOWMAIL_ENGINE` / `SHALLOWMAIL_LLM` | `ollama` or `ollama:<model>` to opt into local Ollama (e.g. `qwen3.5:3b`, `gemma4:4b`) |
| `OLLAMA_HOST` | Ollama base URL (default `http://127.0.0.1:11434`) |
| `SHALLOWMAIL_EMBED_MODEL` | Local `sentence-transformers` BGE-M3 model path/name (offline `local_files_only=True`) |
| `SHALLOWMAIL_RERANK_MODEL` | Local BGE reranker model path/name |
| `SHALLOWMAIL_MIN_RELEVANCE` | Generic-answer minimum reranker score (default `0.20`, range 0–1) |
| `SHALLOWMAIL_MIN_COVERAGE` | Generic-answer minimum fraction of meaningful query terms grounded in a result (default `0.60`, range 0–1) |

### Generic-answer relevance cutoff

Open-ended questions that don’t match a specialised handler go through the
generic retrieval fallback. A result is only returned if it passes **both**:

1. the reranker relevance score (`score >= SHALLOWMAIL_MIN_RELEVANCE`, default `0.20`), and
2. query-term coverage — direct or bilingual concept match of at least
   `SHALLOWMAIL_MIN_COVERAGE` (default `0.60`) of the prompt’s meaningful terms
   (sender, subject, attachment name and chunk text are checked).

If nothing passes, ShallowMail returns no emails/citations and says it could
not find anything relevant enough in the archive instead of surfacing weak
matches. The decision is reported in `meta.relevance`. Set both variables to
`0` to disable the gate, or raise them for stricter answers.

