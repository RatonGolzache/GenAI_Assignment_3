"""Lightweight archive scanning/fingerprinting helpers (no heavy imports).

Kept separate from ingest.py so warm-cache queries can locate the cached
index without importing email/zipfile/xml PDF tooling.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List

IGNORED_DIRS = {".git", ".shallowmail", "__pycache__", ".venv", "node_modules", ".idea", ".pytest_cache"}


def iter_archive_files(root: Path) -> List[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    out: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d.lower() not in IGNORED_DIRS and not d.startswith(".shallowmail"))
        for fn in sorted(filenames):
            if fn.startswith(".") and fn not in (".eml",):
                # skip hidden/system files such as .DS_Store, Thumbs.db handled below
                if fn.lower() in (".ds_store", "thumbs.db", "desktop.ini"):
                    continue
            out.append(Path(dirpath) / fn)
    return out


def archive_fingerprint(root: Path) -> str:
    root = Path(root)
    files = iter_archive_files(root)
    h = hashlib.sha256()
    if root.is_file():
        h.update(root.name.encode("utf-8", "replace"))
        st = root.stat()
        h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    else:
        h.update(str(root.resolve()).lower().encode("utf-8", "replace"))
        for f in files:
            try:
                st = f.stat()
                rel = f.relative_to(root).as_posix()
                content_hash = ""
                if st.st_size <= 4_000_000:
                    try:
                        content_hash = hashlib.sha256(f.read_bytes()).hexdigest()
                    except Exception:
                        content_hash = ""
                h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}|{content_hash}\n".encode("utf-8", "replace"))
            except Exception:
                continue
    return h.hexdigest()
