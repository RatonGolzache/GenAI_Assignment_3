"""Ingestion & deterministic parsing (section 1 of the architecture drawing).

Reads a mail archive directory (Maildir / flat .eml / JSONL / JSON / mbox)
plus loose or MIME attachments (.pdf, .docx, .ics, .txt/.md), reconstructs
the thread graph, normalises metadata and extracts attachment text.
No original file in the archive is ever modified.
"""
from __future__ import annotations

import email
import email.utils
import hashlib
import json
import mailbox
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .dates import (
    infer_date_from_body,
    parse_datetime,
    to_iso,
    to_ts,
)
from .documents import (
    decode_attachment_payload,
    extract_docx,
    extract_ics,
    extract_pdf,
    html_to_text,
    ics_to_text,
    parse_eml_bytes,
)
from .textutil import collapse_ws, content_tokens, extract_urls, fold, tokens

IGNORED_DIRS = {".git", ".shallowmail", "__pycache__", ".venv", "node_modules", ".idea", ".pytest_cache"}
MANIFEST_NAMES = {"manifest.json", "mailbox.json", "account.json", "config.json", "user.json", "settings.json"}
TEXT_DOC_EXTS = {".pdf", ".docx", ".ics", ".txt", ".md", ".text", ".html", ".htm"}
MAIL_EXTS = {".eml", ".jsonl", ".ndjson", ".json", ".mbox"}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

SENT_TOKENS = {"sent", "gesendet", "outbox", "sentitems", "sentmail", "sent-mail", "sent_items", "gesendete", "gesendeteelemente"}
DRAFT_TOKENS = {"draft", "drafts", "entwurf", "entwurfe", "entwurfe", "entwürfe"}
TRASH_TOKENS = {"trash", "papierkorb", "deleted", "deleteditems", "geloscht", "gelöscht", "bin"}
SPAM_TOKENS = {"spam", "junk", "bulk"}
ARCHIVE_TOKENS = {"archive", "archiv", "archives", "allmail", "all-mail"}


@dataclass
class AttachmentRecord:
    message_id: Optional[str]
    filename: str
    content_type: str
    data: bytes
    kind: str
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)
    sha256: str = ""


@dataclass
class MailRecord:
    id: str
    subject: str = ""
    sender: str = ""
    sender_addr: str = ""
    sender_name: str = ""
    sender_domain: str = ""
    recipients: str = ""
    to_addrs: List[str] = field(default_factory=list)
    cc: str = ""
    cc_addrs: List[str] = field(default_factory=list)
    date_raw: str = ""
    date_dt: Optional[datetime] = None
    body: str = ""
    body_html: str = ""
    folder: str = "Inbox"
    is_sent: bool = False
    is_draft: bool = False
    list_unsubscribe: str = ""
    message_id: str = ""
    in_reply_to: str = ""
    references: List[str] = field(default_factory=list)
    headers: Dict[str, str] = field(default_factory=dict)
    source_path: str = ""
    raw_sha: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    # computed flags
    newsletter: bool = False
    newsletter_score: float = 0.0
    importance: float = 50.0
    thread_id: str = ""
    parent_id: Optional[str] = None
    has_attachments: bool = False
    explicit_importance: Optional[float] = None
    explicit_newsletter: Optional[bool] = None
    attachment_files: List[str] = field(default_factory=list)

    def combined_text(self) -> str:
        return " ".join([
            self.id, self.subject, self.sender, self.sender_addr, self.recipients,
            self.body, " ".join(self.attachment_files),
        ])


@dataclass
class ArchiveData:
    archive_path: str
    mails: List[MailRecord]
    attachments: List[AttachmentRecord]
    user_addrs: Set[str]
    user_name: str
    manifest: Dict[str, Any]
    fingerprint: str = ""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _first(d: Dict[str, Any], names: Iterable[str], default=None):
    if not isinstance(d, dict):
        return default
    lower = {str(k).lower(): k for k in d.keys()}
    for n in names:
        k = lower.get(n.lower())
        if k is not None and d[k] not in (None, ""):
            return d[k]
    return default


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(_as_text(v) for v in value if v is not None)
    if isinstance(value, dict):
        name = _first(value, ["name", "display_name", "display"])
        addr = _first(value, ["email", "address", "addr", "mail"])
        if name and addr:
            return f"{name} <{addr}>"
        return str(addr or name or "")
    return str(value)


def _addresses(value) -> List[Tuple[str, str]]:
    """Return list of (display_name, lower_email) from string/list/dict."""
    out: List[Tuple[str, str]] = []
    if value is None:
        return out
    if isinstance(value, dict):
        addr = str(_first(value, ["email", "address", "addr", "mail"], "") or "").strip().lower()
        name = str(_first(value, ["name", "display_name", "display"], "") or "").strip()
        if addr:
            out.append((name, addr))
        return out
    if isinstance(value, (list, tuple)):
        for v in value:
            out.extend(_addresses(v))
        return out
    s = str(value)
    for name, addr in email.utils.getaddresses([s]):
        addr = (addr or "").strip().lower()
        if addr:
            out.append(((name or "").strip(), addr))
    if not out:
        for m in _EMAIL_RE.finditer(s):
            out.append(("", m.group(0).lower()))
    return out


def _norm_msgid(value: str) -> str:
    if not value:
        return ""
    m = re.search(r"<([^>]+)>", value)
    v = m.group(1) if m else value
    return v.strip().strip("<>").lower()


def _ref_ids(value) -> List[str]:
    if not value:
        return []
    if isinstance(value, list):
        out = []
        for v in value:
            out.extend(_ref_ids(v))
        return out
    s = str(value)
    found = re.findall(r"<([^>]+)>", s)
    if found:
        return [f.strip().lower() for f in found if f.strip()]
    return [p.strip().lower() for p in s.split() if p.strip()]


def _folder_kind(value) -> Optional[str]:
    """Classify a folder/mailbox/label string -> 'sent'|'draft'|'trash'|'spam'|'archive'|'inbox'."""
    if not value:
        return None
    if isinstance(value, (list, tuple)):
        for v in value:
            k = _folder_kind(v)
            if k and k != "inbox":
                return k
        return "inbox" if value else None
    s = fold(str(value))
    parts = [p for p in re.split(r"[^a-z0-9]+", s) if p]
    joined = " ".join(parts)
    compacts = set(parts) | {p.replace("-", "") for p in parts} | {s.replace(" ", "")}
    def _has(tokens_set):
        return bool(compacts & tokens_set) or any(tok in s for tok in tokens_set if len(tok) >= 5)
    if _has(DRAFT_TOKENS):
        return "draft"
    if _has(SENT_TOKENS) or "sent items" in joined or "sent mail" in joined:
        return "sent"
    if _has(TRASH_TOKENS):
        return "trash"
    if _has(SPAM_TOKENS):
        return "spam"
    if _has(ARCHIVE_TOKENS):
        return "archive"
    if re.search(r"\binbox\b|\bposteingang\b", s):
        return "inbox"
    return None


def _classify_attachment(filename: str, content_type: str = "") -> str:
    ext = Path(filename or "").suffix.lower()
    ctype = (content_type or "").lower()
    if ext == ".pdf" or "pdf" in ctype:
        return "pdf"
    if ext == ".docx" or "wordprocessingml" in ctype:
        return "docx"
    if ext == ".ics" or "calendar" in ctype:
        return "ics"
    if ext in (".html", ".htm") or "html" in ctype:
        return "html"
    if ext in (".md", ".txt", ".text") or ctype.startswith("text/plain"):
        return "text"
    if ext == ".doc":
        return "doc"
    return "other"


def _decode_text_bytes(data: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except Exception:
            continue
    return data.decode("utf-8", errors="replace")


def extract_attachment(filename: str, content_type: str, data: bytes, explicit_text: Optional[str] = None, kind_hint: Optional[str] = None, meta_in: Optional[Dict] = None) -> AttachmentRecord:
    filename = os.path.basename(filename or "attachment")
    kind = kind_hint or _classify_attachment(filename, content_type)
    text = ""
    meta: Dict[str, Any] = dict(meta_in or {})
    if explicit_text is not None and str(explicit_text).strip():
        text = str(explicit_text)
        # still enumerate pages if it is a real PDF
        if kind == "pdf" and data:
            try:
                pdf = extract_pdf(data)
                if pdf.get("pages"):
                    meta.setdefault("pages", pdf["pages"])
            except Exception:
                pass
    else:
        if kind == "pdf":
            pdf = extract_pdf(data) if data else {"text": "", "pages": [], "method": "empty"}
            text = pdf.get("text", "")
            if pdf.get("pages"):
                meta["pages"] = pdf["pages"]
            meta["extractor"] = pdf.get("method")
        elif kind == "docx":
            text = extract_docx(data) if data else ""
            meta["extractor"] = "zip/xml"
        elif kind == "ics":
            raw = _decode_text_bytes(data) if data else ""
            events = extract_ics(raw)
            meta["events"] = events
            text = ics_to_text(events) if events else raw
            if raw and not text.strip():
                text = raw
            meta["raw_ics"] = raw
            meta["extractor"] = "ics"
        elif kind == "html":
            raw = _decode_text_bytes(data) if data else ""
            text = html_to_text(raw)
            meta["extractor"] = "html"
        else:
            text = _decode_text_bytes(data) if data else ""
            meta["extractor"] = "text"
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    sha = hashlib.sha256(data or b"").hexdigest() if data else hashlib.sha256(text.encode("utf-8")).hexdigest()
    return AttachmentRecord(
        message_id=None, filename=filename, content_type=content_type or "",
        data=data or b"", kind=kind, text=text, meta=meta, sha256=sha,
    )


def _explicit_bool(d: Dict[str, Any], names: Iterable[str]) -> Optional[bool]:
    for n in names:
        for k in d.keys():
            if str(k).lower() == n.lower() and d[k] is not None:
                v = d[k]
                if isinstance(v, bool):
                    return v
                if isinstance(v, (int, float)):
                    return bool(v)
                if isinstance(v, str):
                    if v.strip().lower() in ("true", "yes", "1", "ja"):
                        return True
                    if v.strip().lower() in ("false", "no", "0", "nein"):
                        return False
    return None


def _parse_importance_value(v) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        val = float(v)
        if 0 <= val <= 100:
            return val
        if 1 <= val <= 5:
            return val * 20.0
        return None
    s = str(v).strip().lower()
    if not s:
        return None
    try:
        return _parse_importance_value(float(s))
    except Exception:
        pass
    mapping = {
        "low": 15, "minimal": 10, "very low": 10, "niedrig": 15, "gering": 15,
        "unimportant": 15, "unwichtig": 15, "spam": 5,
        "medium": 45, "normal": 45, "mittel": 45, "moderate": 45,
        "high": 75, "hoch": 75, "wichtig": 75, "important": 75,
        "critical": 90, "urgent": 90, "dringend": 90, "sehr hoch": 90,
    }
    return float(mapping.get(s)) if s in mapping else None


def _explicit_importance(d: Dict[str, Any], headers: Dict[str, str]) -> Optional[float]:
    v = _first(d, ["importance_score", "importance", "priority", "importance_level"])
    res = _parse_importance_value(v)
    if res is not None:
        return res
    for h in ("x-importance", "x-priority-label", "importance"):
        if headers.get(h):
            res = _parse_importance_value(headers[h])
            if res is not None:
                return res
    return None


# ---------------------------------------------------------------------------
# Newsletter / importance heuristics
# ---------------------------------------------------------------------------
_PROMO_PATTERNS = [
    r"\bsale\b", r"\bsales\b", r"\b\d{1,2}\s*%\s*(?:off|rabatt|discount|gratis)?", r"\brabatt",
    r"\bdiscount", r"\bgutschein", r"\bcoupon", r"\bpromo(?:tion)?\b", r"\bdeal(?:s)?\b",
    r"\bblack friday\b", r"\bcyber monday\b", r"\bfree shipping\b", r"\bversandkostenfrei",
    r"\bjetzt kaufen\b", r"\bshop now\b", r"\bbuy now\b", r"\blimited time\b", r"\bsparen\b",
    r"\bsave\b", r"\bgewinnspiel\b", r"\bangebot(?:e|en)?\b", r"\baktion(?:en)?\b",
    r"\bshop\b", r"\bstore\b", r"\bfashion\b", r"\bfitness\b", r"\blifestyle\b",
    r"\btravel\b", r"\brecipe", r"\bhoroscope\b", r"\bquiz\b", r"\bexklusiv", r"\bexclusive\b",
]
_WORK_PATTERNS = [
    r"\bwork\b", r"\bworkplace\b", r"\bbusiness\b", r"\bindustry\b", r"\bprofessional\b",
    r"\bresearch\b", r"\btech(?:nology)?\b", r"\bengineering\b", r"\bfinance\b",
    r"\bmanagement\b", r"\bstrategy\b", r"\banalysis\b", r"\breport\b", r"\bjournal\b",
    r"\bconference\b", r"\bleadership\b", r"\bcareer\b", r"\bdata\b", r"\bscience\b",
    r"\bacademic\b", r"\buniversity\b", r"\benterprise\b", r"\bexecutive\b",
]


def _count_patterns(patterns: List[str], text: str) -> int:
    return sum(1 for p in patterns if re.search(p, text))


def compute_newsletter_and_importance(mail: MailRecord):
    h = mail.headers
    body_f = fold(mail.body[:20000])
    subj_f = fold(mail.subject)
    sender_f = fold(mail.sender + " " + mail.sender_addr)
    id_f = fold(re.sub(r"[_\-/]+", " ", mail.id or ""))
    full_f = id_f + "\n" + subj_f + "\n" + sender_f + "\n" + body_f

    if mail.explicit_newsletter is not None:
        is_news = bool(mail.explicit_newsletter)
        ns_score = 1.0 if is_news else 0.0
    else:
        signals = 0
        if h.get("list-unsubscribe") or h.get("list_unsubscribe") or h.get("x-list-unsubscribe"):
            signals += 2
        if h.get("list-id") or h.get("list_id"):
            signals += 1
        if fold(h.get("precedence", "")) in ("bulk", "list", "junk"):
            signals += 1
        if h.get("x-newsletter") or h.get("x-campaign") or h.get("x-mailchimp-campaign") or h.get("x-sfdc-id"):
            signals += 1
        unsub_phrases = [
            "unsubscribe", "abbestellen", "abmelden", "vom newsletter", "manage preferences",
            "manage your subscription", "email preferences", "update your preferences",
            "view in browser", "view this email in your browser", "im browser ansehen",
            "im browser betrachten", "you are receiving this", "you received this email because",
            "du erhaltst diese", "sie erhalten diese", "warum erhalten sie diese",
            "newsletter abmelden", "hier abmelden", "opt out", "opt-out",
        ]
        if any(p in body_f for p in unsub_phrases):
            signals += 2
        if re.search(r"\bnewsletter\b", subj_f) or re.search(r"\bnewsletter\b", body_f):
            signals += 1
        if re.search(r"newsletter|rundbrief", id_f):
            signals += 1
        if re.search(r"promo|werbung|werbe", id_f) and re.search(r"newsletter|digest|promo|werbung", id_f):
            signals += 1
        if re.search(r"(newsletter|news|promo|marketing|digest|offers|deals|mailer|kampagne|rundbrief|updates?)[.\-_@]", mail.sender_addr or ""):
            signals += 1
        if re.search(r"newsletter|digest|weekly|offers|deals|sale|promo|rabatt|angebote|aktion|rundbrief|% off|gutschein|black friday|cyber monday", subj_f):
            signals += 1
        is_news = signals >= 2
        ns_score = min(1.0, signals / 4.0)
    mail.newsletter = is_news
    mail.newsletter_score = ns_score

    if mail.explicit_importance is not None:
        mail.importance = max(0.0, min(100.0, float(mail.explicit_importance)))
        return

    score = 50.0
    if is_news:
        score -= 5.0
    promo_hits = _count_patterns(_PROMO_PATTERNS, full_f)
    score -= min(30.0, promo_hits * 6.0)
    # extra weight for very clear promotional words
    if re.search(r"\b(?:sale|rabatt|discount|gutschein|coupon|promo|deal|deals|black friday|% off)\b", full_f):
        score -= 6.0
    work_hits = _count_patterns(_WORK_PATTERNS, full_f)
    score += min(22.0, work_hits * 5.0)
    if re.search(r"\bwork\b", id_f):
        score += 6.0
    # transactional / important institutional mail
    if re.search(r"bewerbung|application|interview|vorstellungsgesprach|abgelehnt|absage", full_f):
        score += 8.0
    if re.search(r"supervisor|thesis|masterarbeit|abschlussarbeit|betreuer|professor|prof\.", full_f):
        score += 12.0
    if re.search(r"prufung|klausur|exam|vorlesung|lecture|seminar|einladung|invitation", full_f):
        score += 8.0
    if re.search(r"versicherung|insurance|vertrag|contract|police|police|rechnung|invoice|zahlung|payment", full_f):
        score += 6.0
    # personal direct mail
    if not is_news and re.search(r"\b(hi|hey|hello|hallo|liebe|lieber)\b", body_f[:400]) and "?" in mail.body[:800]:
        score += 20.0
    mail.importance = max(0.0, min(100.0, score))


# ---------------------------------------------------------------------------
# Archive scanning
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_archive(archive_path) -> ArchiveData:
    root = Path(archive_path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Archive not found: {root}")
    files = iter_archive_files(root)
    base_root = root if root.is_dir() else root.parent
    loose_files: Dict[str, Path] = {}
    for f in files:
        if f.suffix.lower() in TEXT_DOC_EXTS:
            loose_files.setdefault(f.name.lower(), f)

    mails: List[MailRecord] = []
    attachments: List[AttachmentRecord] = []
    manifest: Dict[str, Any] = {}
    used_ids: Set[str] = set()
    id_remap: Dict[Tuple[int, str], str] = {}
    default_tz = datetime.now().astimezone().tzinfo

    def add_mail(mail: MailRecord):
        orig_id = mail.id or "mail"
        base_id = orig_id
        n = 2
        while mail.id in used_ids:
            mail.id = f"{base_id}-{n}"
            n += 1
        if mail.id != orig_id:
            id_remap[(len(mails), orig_id)] = mail.id
        used_ids.add(mail.id)
        mails.append(mail)

    # Process files in deterministic order, mails first, loose docs after
    pending_docs: List[Path] = []
    for f in files:
        ext = f.suffix.lower()
        try:
            rel = str(f.relative_to(base_root)).replace("\\", "/") if f != base_root else f.name
        except Exception:
            rel = f.name
        if ext in TEXT_DOC_EXTS:
            pending_docs.append(f)
            continue
        if ext in (".jsonl", ".ndjson"):
            try:
                with open(f, "r", encoding="utf-8-sig", errors="replace") as fh:
                    for line_no, line in enumerate(fh, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except Exception:
                            continue
                        if isinstance(entry, dict):
                            if not _looks_like_mail(entry):
                                _merge_manifest(manifest, entry)
                                continue
                            add_mail(mail_from_dict(entry, f, rel, default_tz, used_ids, attachments, base_root, loose_files, id_suffix=f"-{line_no}"))
            except Exception:
                continue
        elif ext == ".json":
            try:
                with open(f, "r", encoding="utf-8-sig", errors="replace") as fh:
                    obj = json.load(fh)
            except Exception:
                continue
            entries = []
            if isinstance(obj, list):
                entries = obj
            elif isinstance(obj, dict):
                if _looks_like_mail(obj):
                    entries = [obj]
                else:
                    maybe = _first(obj, ["mails", "emails", "messages", "items"])
                    if isinstance(maybe, list):
                        entries = maybe
                        # other root keys may hold user/manifest info
                        _merge_manifest(manifest, {k: v for k, v in obj.items() if k not in ("mails", "emails", "messages", "items")})
                    else:
                        _merge_manifest(manifest, obj)
            for idx, entry in enumerate(entries):
                if isinstance(entry, dict) and _looks_like_mail(entry):
                    add_mail(mail_from_dict(entry, f, rel, default_tz, used_ids, attachments, base_root, loose_files, id_suffix=f"-{idx+1}"))
        elif ext == ".eml":
            try:
                raw = f.read_bytes()
                add_mail(mail_from_eml(raw, f, rel, base_root, default_tz, used_ids, attachments))
            except Exception:
                continue
        elif ext == ".mbox":
            try:
                box = mailbox.mbox(str(f), create=False)
                for idx, msg in enumerate(box):
                    raw = msg.as_bytes()
                    try:
                        m = mail_from_eml(raw, f, rel, base_root, default_tz, used_ids, attachments, id_suffix=f"-{idx+1}", from_line=msg.get_from())
                        add_mail(m)
                    except Exception:
                        continue
                box.close()
            except Exception:
                continue
        else:
            continue

    # Resolve attachments that referenced loose files
    for att in attachments:
        if not att.data and att.message_id and att.filename:
            lp = loose_files.get(att.filename.lower())
            if lp is not None and lp.exists():
                try:
                    att.data = lp.read_bytes()
                    refreshed = extract_attachment(att.filename, att.content_type, att.data, explicit_text=None, kind_hint=att.kind if att.kind != "other" else None, meta_in=att.meta)
                    att.text = refreshed.text
                    att.meta = refreshed.meta
                    att.sha256 = refreshed.sha256
                except Exception:
                    pass
        elif not att.text and att.message_id is None and att.data:
            refreshed = extract_attachment(att.filename, att.content_type, att.data)
            att.text, att.meta, att.sha256, att.kind = refreshed.text, refreshed.meta, refreshed.sha256, refreshed.kind

    referenced_names = {a.filename.lower() for a in attachments if a.filename}
    # Loose documents -> attachment records (dedupe by filename already attached in MIME)
    for f in pending_docs:
        name = f.name
        if name.lower() in referenced_names:
            continue
        try:
            data = f.read_bytes()
            att = extract_attachment(name, "", data)
            att.message_id = None
            attachments.append(att)
            referenced_names.add(name.lower())
        except Exception:
            continue

    # Attach names to mails for matching / combined text
    by_message: Dict[str, List[AttachmentRecord]] = defaultdict(list)
    for att in attachments:
        if att.message_id:
            by_message[att.message_id].append(att)
    for mail in mails:
        files_for_mail = by_message.get(mail.id, [])
        mail.attachment_files = [a.filename for a in files_for_mail]
        mail.has_attachments = bool(files_for_mail)

    # User identity
    user_addrs, user_name = infer_user_identity(mails, manifest)
    # Mark sent based on user address when archive has no explicit sent flag for those
    for mail in mails:
        if mail.sender_addr and mail.sender_addr in user_addrs and not mail.is_draft:
            if not mail.is_sent and mail.folder.lower() in ("inbox", ""):
                mail.is_sent = True
                mail.folder = "Sent"
    # Recompute folders flags in case
    for mail in mails:
        mail.is_sent = bool(mail.is_sent or _folder_kind(mail.folder) == "sent")
        mail.is_draft = bool(mail.is_draft or _folder_kind(mail.folder) == "draft")
        if mail.is_draft:
            mail.is_sent = False

    # Fields that depend on final user identity + dates fallback
    for mail in mails:
        if mail.date_dt is None:
            inferred = infer_date_from_body(mail.body, mail.id)
            if inferred is not None:
                mail.date_dt = inferred
                mail.date_raw = mail.date_raw or to_iso(inferred)
        compute_newsletter_and_importance(mail)

    # Thread graph
    build_thread_graph(mails)

    return ArchiveData(
        archive_path=str(root),
        mails=mails,
        attachments=attachments,
        user_addrs=set(sorted(user_addrs)),
        user_name=user_name,
        manifest=manifest,
        fingerprint=archive_fingerprint(root),
    )


def _looks_like_mail(d: Dict[str, Any]) -> bool:
    keys = {str(k).lower() for k in d.keys()}
    mail_keys = {"subject", "from", "sender", "to", "body", "body_text", "text", "body_html"}
    return len(keys & mail_keys) >= 2 or ("subject" in keys and ("body" in keys or "from" in keys))


def _merge_manifest(manifest: Dict[str, Any], obj: Dict[str, Any]):
    if not isinstance(obj, dict):
        return
    for k, v in obj.items():
        if k not in manifest:
            manifest[k] = v


def _clean_stem(path: Path) -> Optional[str]:
    stem = path.stem
    if not stem or len(stem) > 90:
        return None
    # Maildir / generated filenames are not meaningful IDs
    if ":" in stem or re.match(r"^\d{9,}[.\-_]", stem) or re.match(r"^[0-9a-f]{16,}$", stem.lower()):
        return None
    if stem.lower() in {"message", "email", "mail", "msg", "inbox", "sent", "draft", "attachment", "body", "content", "index", "mails", "emails", "mailbox", "archive", "data", "messages", "mini_archive"}: 
        return None
    if re.fullmatch(r"\d{1,4}", stem):
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\-]{1,89}", stem):
        return None
    return stem


def _header_get(headers: Dict[str, str], *names) -> str:
    for n in names:
        v = headers.get(n.lower())
        if v:
            return str(v)
    return ""


def _id_from_fields(entry: Dict[str, Any], headers: Dict[str, str], path: Path, id_suffix: str = "") -> str:
    v = _first(entry, ["id", "mail_id", "email_id", "message_key", "key"])
    if v:
        return str(v)
    hid = _header_get(headers, "x-shallowmail-id", "x-id", "x-mail-id", "x-email-id", "x-message-key")
    if hid:
        return hid.strip()
    stem = _clean_stem(path)
    if stem:
        return stem + id_suffix
    mid = _header_get(headers, "message-id")
    if mid:
        m = re.search(r"<([^>]+)>", mid)
        val = m.group(1) if m else mid
        local = val.split("@")[0]
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\-]{1,60}", local) and not re.fullmatch(r"\d+", local):
            return local + id_suffix
        return val + id_suffix
    return f"mail-{hashlib.sha1(str(path).encode()).hexdigest()[:8]}{id_suffix}"


def _parse_date_entry(entry: Dict[str, Any], headers: Dict[str, str], default_tz) -> Tuple[str, Optional[datetime]]:
    raw = _first(entry, ["date", "date_raw", "timestamp", "sent_at", "received_at", "time", "datetime", "created_at", "as_of"])
    if raw is None:
        raw = _header_get(headers, "date")
    if raw is None or raw == "":
        return "", None
    if isinstance(raw, (int, float)):
        dt = parse_datetime(raw, default_tz=default_tz)
        return (to_iso(dt) if dt else str(raw)), dt
    dt = parse_datetime(str(raw), default_tz=default_tz)
    return str(raw), dt


def mail_from_dict(entry: Dict[str, Any], path: Path, rel_path: str, default_tz, used_ids: Set[str],
                   attachments_out: List[AttachmentRecord], base_root: Path,
                   loose_files: Dict[str, Path], id_suffix: str = "") -> MailRecord:
    headers_in = entry.get("headers") if isinstance(entry.get("headers"), dict) else {}
    headers = {str(k).lower(): str(v) for k, v in headers_in.items()}
    # Surface header-like top-level flags as headers too
    for k in ("list_unsubscribe", "list-unsubscribe", "list_id", "list-id", "precedence", "auto_submitted"):
        v = _first(entry, [k])
        if v is not None and k.replace("_", "-") not in headers:
            headers[k.replace("_", "-")] = str(v)
    mail_id = _id_from_fields(entry, headers, path, id_suffix=id_suffix)
    subject = _as_text(_first(entry, ["subject", "title", "betreff"], headers.get("subject", "")))
    from_val = _first(entry, ["from", "sender", "from_", "author", "from_address"], headers.get("from", ""))
    from_text = _as_text(from_val)
    from_pairs = _addresses(from_val if from_val is not None else from_text)
    if not from_pairs:
        from_pairs = _addresses(headers.get("from", ""))
    sender_name, sender_addr = (from_pairs[0] if from_pairs else ("", ""))
    if not sender_name and "<" in from_text:
        sender_name = email.utils.parseaddr(from_text)[0]
    domain = sender_addr.split("@", 1)[1] if "@" in sender_addr else ""
    to_val = _first(entry, ["to", "recipients", "recipient", "to_addrs", "empfanger"], headers.get("to", ""))
    cc_val = _first(entry, ["cc", "copy"], headers.get("cc", ""))
    to_text = _as_text(to_val)
    cc_text = _as_text(cc_val)
    to_pairs = _addresses(to_val) or _addresses(to_text)
    cc_pairs = _addresses(cc_val) or _addresses(cc_text)
    date_raw, date_dt = _parse_date_entry(entry, headers, default_tz)

    body = _first(entry, ["body", "body_text", "text", "content", "plain", "body_markdown"])
    body_html = _first(entry, ["body_html", "html", "html_body"])
    if body is None and body_html is not None:
        body = html_to_text(str(body_html))
    body = str(body or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if body_html:
        # ensure URLs present in HTML survive
        for url in extract_urls(str(body_html)):
            if url not in body:
                body = (body + "\n" + url).strip()
    # If body is HTML string in "body"
    if "<html" in body.lower() or "<div" in body.lower() or "<p>" in body.lower():
        converted = html_to_text(body)
        if converted.strip():
            body = converted

    # Folders / flags
    folder_val = _first(entry, ["folder", "mailbox", "maildir", "location", "label", "labels", "tags", "flags", "path", "categories"])
    folder_hdr = _header_get(headers, "x-folder", "x-mailbox", "x-label", "x-labels", "x-gmail-labels", "folder")
    path_kind = _folder_kind(rel_path) if path.suffix.lower() == ".eml" else None
    if path_kind in ("sent", "draft", "trash", "spam", "archive"):
        folder = {"sent": "Sent", "draft": "Drafts", "trash": "Trash", "spam": "Spam", "archive": "Archive"}[path_kind]
    else:
        fk = _folder_kind(folder_val) or _folder_kind(folder_hdr)
        folder = {"sent": "Sent", "draft": "Drafts", "trash": "Trash", "spam": "Spam", "archive": "Archive", "inbox": "Inbox"}.get(fk, "Inbox")
    if _folder_kind(folder_hdr) == "sent":
        folder = "Sent"
    if _folder_kind(folder_hdr) == "draft":
        folder = "Drafts"
    explicit_sent = _explicit_bool(entry, ["is_sent", "sent", "outgoing", "is_outgoing", "is_outbox"])
    direction = fold(str(_first(entry, ["direction", "type", "status"], "") or ""))
    if direction in ("sent", "outgoing", "outbound", "send"):
        explicit_sent = True
    explicit_draft = _explicit_bool(entry, ["is_draft", "draft"])
    is_draft = bool(explicit_draft or _folder_kind(folder) == "draft")
    is_sent = bool((explicit_sent if explicit_sent is not None else _folder_kind(folder) == "sent") or _folder_kind(folder) == "sent")
    if is_draft:
        is_sent = False

    list_unsub = _header_get(headers, "list-unsubscribe", "x-list-unsubscribe") or _as_text(_first(entry, ["list_unsubscribe", "unsubscribe"], ""))
    message_id = _as_text(_first(entry, ["message_id", "message-id"], headers.get("message-id", "")))
    in_reply_to = _as_text(_first(entry, ["in_reply_to", "in-reply-to"], headers.get("in-reply-to", "")))
    references_val = _first(entry, ["references", "refs"], headers.get("references", ""))
    references = _ref_ids(references_val)
    if in_reply_to:
        refs0 = _ref_ids(in_reply_to)
        if refs0 and refs0[0] not in references:
            references.insert(0, refs0[0])
    explicit_news = _explicit_bool(entry, ["newsletter", "is_newsletter", "bulk", "is_bulk"])
    explicit_imp = _explicit_importance(entry, headers)
    # store extra JSON fields in meta for handlers (e.g. custom tags)
    meta = {str(k): v for k, v in entry.items() if str(k).lower() not in {
        "id", "subject", "from", "to", "cc", "body", "body_html", "date", "headers", "attachments",
    }}

    mail = MailRecord(
        id=mail_id, subject=subject, sender=from_text or (f"{sender_name} <{sender_addr}>" if sender_name and sender_addr else sender_addr or sender_name),
        sender_addr=sender_addr, sender_name=sender_name, sender_domain=domain,
        recipients=to_text, to_addrs=[a for _, a in to_pairs], cc=cc_text, cc_addrs=[a for _, a in cc_pairs],
        date_raw=date_raw, date_dt=date_dt, body=body, body_html=str(body_html or ""),
        folder=folder, is_sent=is_sent, is_draft=is_draft, list_unsubscribe=list_unsub,
        message_id=message_id, in_reply_to=in_reply_to, references=references,
        headers=headers, source_path=rel_path, meta=meta,
        explicit_newsletter=explicit_news, explicit_importance=explicit_imp,
    )
    _wire_attachments_from_entry(entry, mail, path, attachments_out, base_root, loose_files)
    return mail


def _wire_attachments_from_entry(entry: Dict[str, Any], mail: MailRecord, path: Path,
                                 attachments_out: List[AttachmentRecord], base_root: Path,
                                 loose_files: Dict[str, Path]):
    att_entries = entry.get("attachments") or entry.get("files") or []
    if isinstance(att_entries, (str, dict)):
        if isinstance(att_entries, dict):
            known_keys = {
                "filename", "name", "file", "path", "attachment", "data", "data_base64",
                "content_base64", "base64", "b64", "content", "text", "content_text",
                "extracted_text", "markdown", "content_type", "contentType", "mime_type",
                "type", "kind", "missing",
            }
            if not (set(str(k).lower() for k in att_entries.keys()) & known_keys):
                # mapping: {filename: path_or_spec}
                att_entries = [{"filename": k, "path": v} if isinstance(v, str) else {**v, "filename": k} for k, v in att_entries.items() if isinstance(v, (str, dict))]
                att_entries = att_entries or []
            else:
                att_entries = [att_entries]
        else:
            att_entries = [att_entries]
    for item in att_entries:
        att: Optional[AttachmentRecord] = None
        if isinstance(item, str):
            # Could be a path or just a filename
            candidate = None
            p = Path(item)
            if p.is_absolute() and p.exists():
                candidate = p
            elif (path.parent / item).exists():
                candidate = path.parent / item
            elif (base_root / item).exists():
                candidate = base_root / item
            elif item.lower() in loose_files:
                candidate = loose_files[item.lower()]
            if candidate is not None:
                try:
                    data = candidate.read_bytes()
                    att = extract_attachment(candidate.name, "", data)
                except Exception:
                    att = None
            if att is None:
                att = AttachmentRecord(message_id=None, filename=os.path.basename(item), content_type="", data=b"", kind=_classify_attachment(item), text="", meta={"missing": True})
        elif isinstance(item, dict):
            name = _as_text(_first(item, ["filename", "name", "file", "path", "attachment"], "")) or "attachment"
            content_type = _as_text(_first(item, ["content_type", "contentType", "mime_type", "type"], ""))
            data = decode_attachment_payload(item)
            explicit_text = None
            for k in ("text", "content_text", "extracted_text", "markdown", "content"):
                v = _first(item, [k])
                if isinstance(v, str) and v.strip():
                    explicit_text = v
                    break
            if data is None:
                # Resolve path / filename from disk
                fname = os.path.basename(_as_text(_first(item, ["path", "file", "filename", "name"], "")) or "")
                candidate = None
                raw_path = _first(item, ["path", "file", "filename", "name"])
                if raw_path:
                    p = Path(str(raw_path))
                    if p.is_absolute() and p.exists():
                        candidate = p
                    elif (path.parent / str(raw_path)).exists():
                        candidate = path.parent / str(raw_path)
                    elif (base_root / str(raw_path)).exists():
                        candidate = base_root / str(raw_path)
                    elif fname.lower() in loose_files:
                        candidate = loose_files[fname.lower()]
                if candidate is not None:
                    try:
                        data = candidate.read_bytes()
                    except Exception:
                        data = b""
                elif explicit_text is not None:
                    data = b""
                else:
                    data = b""
            if data is not None and _first(item, ["path", "file", "filename", "name"]) is not None and not data and explicit_text is None:
                # keep missing placeholder so chunks/attachment name is still known
                pass
            fname = os.path.basename(_as_text(_first(item, ["filename", "name"], "")) or "")
            if not fname:
                raw_path = _as_text(_first(item, ["path", "file"], ""))
                fname = os.path.basename(raw_path) if raw_path else name
            kind_hint = _first(item, ["kind"])
            att = extract_attachment(fname or name, content_type, data or b"", explicit_text=explicit_text, kind_hint=kind_hint if kind_hint in ("pdf", "docx", "ics", "html", "text") else None)
            if _first(item, ["missing"]) is not None:
                att.meta["missing"] = True
        if att is not None:
            att.message_id = mail.id
            attachments_out.append(att)


def mail_from_eml(raw: bytes, path: Path, rel_path: str, base_root: Path, default_tz,
                  used_ids: Set[str], attachments_out: List[AttachmentRecord],
                  id_suffix: str = "", from_line: Optional[str] = None) -> MailRecord:
    parsed = parse_eml_bytes(raw, default_tz=default_tz)
    headers = parsed["headers"]
    mail_id = _id_from_fields({}, headers, path, id_suffix=id_suffix)
    from_text = parsed["from"]
    from_pairs = _addresses(from_text)
    sender_name, sender_addr = (from_pairs[0] if from_pairs else ("", ""))
    domain = sender_addr.split("@", 1)[1] if "@" in sender_addr else ""
    to_pairs = _addresses(parsed["to"])
    cc_pairs = _addresses(parsed["cc"])
    date_raw = parsed["date_raw"]
    date_dt = parse_datetime(date_raw, default_tz=default_tz) if date_raw else None
    if date_dt is None and from_line:
        try:
            date_dt = parse_datetime(email.utils.parsedate_to_datetime(from_line), default_tz=default_tz)
            if date_dt is not None:
                date_raw = to_iso(date_dt)
        except Exception:
            pass
    folder_hdr = _header_get(headers, "x-folder", "x-mailbox", "x-label", "x-labels", "x-gmail-labels", "folder")
    path_kind = _folder_kind(rel_path)
    hdr_kind = _folder_kind(folder_hdr)
    kind = path_kind if path_kind in ("sent", "draft", "trash", "spam", "archive") else (hdr_kind if hdr_kind in ("sent", "draft", "trash", "spam", "archive") else "inbox")
    folder = {"sent": "Sent", "draft": "Drafts", "trash": "Trash", "spam": "Spam", "archive": "Archive", "inbox": "Inbox"}[kind]
    if hdr_kind == "sent":
        folder = "Sent"
    if hdr_kind == "draft":
        folder = "Drafts"
    is_draft = _folder_kind(folder) == "draft" or _explicit_bool(headers, ["x-draft", "x-is-draft"]) is True
    is_sent = (not is_draft) and (_folder_kind(folder) == "sent")
    list_unsub = _header_get(headers, "list-unsubscribe", "x-list-unsubscribe")
    references = _ref_ids(parsed["references"])
    in_reply_to = parsed["in_reply_to"]
    if in_reply_to:
        refs0 = _ref_ids(in_reply_to)
        if refs0 and refs0[0] not in references:
            references.insert(0, refs0[0])
    explicit_news = _explicit_bool(headers, ["x-newsletter", "x-is-newsletter"])
    if explicit_news is None and headers.get("x-shallowmail-newsletter") is not None:
        explicit_news = _explicit_bool(headers, ["x-shallowmail-newsletter"])
    explicit_imp = _explicit_importance({}, headers)
    mail = MailRecord(
        id=mail_id, subject=parsed["subject"], sender=from_text or (f"{sender_name} <{sender_addr}>" if sender_name and sender_addr else sender_addr or sender_name),
        sender_addr=sender_addr, sender_name=sender_name, sender_domain=domain,
        recipients=parsed["to"], to_addrs=[a for _, a in to_pairs], cc=parsed["cc"], cc_addrs=[a for _, a in cc_pairs],
        date_raw=date_raw, date_dt=date_dt, body=parsed["body"], body_html=parsed["body_html"],
        folder=folder, is_sent=is_sent, is_draft=is_draft, list_unsubscribe=list_unsub,
        message_id=parsed["message_id"], in_reply_to=in_reply_to, references=references,
        headers=headers, source_path=rel_path,
        raw_sha=hashlib.sha256(raw).hexdigest(),
        explicit_newsletter=explicit_news, explicit_importance=explicit_imp,
    )
    for att in parsed["attachments"]:
        rec = extract_attachment(att["filename"], att.get("content_type", ""), att.get("data", b""), kind_hint=att.get("kind_hint"))
        rec.message_id = mail.id
        attachments_out.append(rec)
    return mail


# ---------------------------------------------------------------------------
# User identity
# ---------------------------------------------------------------------------
def extract_manifest_user(manifest: Dict[str, Any]) -> Tuple[Set[str], str]:
    addrs: Set[str] = set()
    name = ""

    def walk(obj, depth=0):
        nonlocal name
        if depth > 4 or obj is None:
            return
        if isinstance(obj, str):
            for m in _EMAIL_RE.finditer(obj):
                addrs.add(m.group(0).lower())
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower()
                if kl in ("user", "me", "owner", "account", "profile", "user_email", "email", "emails", "address", "addresses", "mail", "alias", "aliases", "identity", "mailbox"):
                    walk(v, depth + 1)
                elif kl in ("name", "display_name", "displayname", "full_name", "username") and isinstance(v, str) and not name:
                    name = v.strip()
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v, depth + 1)

    walk(manifest)
    return addrs, name


def infer_user_identity(mails: List[MailRecord], manifest: Dict[str, Any]) -> Tuple[Set[str], str]:
    addrs, name = extract_manifest_user(manifest)
    sent_addrs = Counter(m.sender_addr for m in mails if m.is_sent and m.sender_addr)
    sent_names: Dict[str, str] = {}
    for m in mails:
        if m.is_sent and m.sender_addr and m.sender_name and m.sender_addr not in sent_names:
            sent_names[m.sender_addr] = m.sender_name
    if sent_addrs:
        top_count = sent_addrs.most_common(1)[0][1]
        for addr, cnt in sent_addrs.items():
            if cnt >= max(1, top_count * 0.6):
                addrs.add(addr)
        if not name:
            for addr, cnt in sent_addrs.most_common():
                if sent_names.get(addr):
                    name = sent_names[addr]
                    break
    if not addrs:
        # fall back: most common recipient across incoming mail
        rcpt = Counter()
        rcpt_names: Dict[str, str] = {}
        for m in mails:
            if m.is_sent:
                continue
            pairs = _addresses(m.recipients)
            for nm, ad in pairs:
                rcpt[ad] += 1
                if nm and ad not in rcpt_names:
                    rcpt_names[ad] = nm
        if rcpt:
            addr, cnt = rcpt.most_common(1)[0]
            if cnt >= 1:
                addrs.add(addr)
                if not name:
                    name = rcpt_names.get(addr, "")
    if not name and addrs:
        # Try display name of user address in To headers
        for m in mails:
            for nm, ad in _addresses(m.recipients):
                if ad in addrs and nm:
                    name = nm
                    break
            if name:
                break
    return addrs, name


# ---------------------------------------------------------------------------
# Thread graph (union-find)
# ---------------------------------------------------------------------------
def _norm_subject(subject: str) -> str:
    s = subject or ""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"^\s*(?:re|fw|fwd|aw|wg|tr|antwort|回复)\s*(?:\[\d+\])?\s*[:：]\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def build_thread_graph(mails: List[MailRecord]):
    n = len(mails)
    parent_uf = list(range(n))

    def find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent_uf[rb] = ra

    id_to_idx: Dict[str, int] = {}
    for i, m in enumerate(mails):
        mid = _norm_msgid(m.message_id)
        if mid and mid not in id_to_idx:
            id_to_idx[mid] = i

    # explicit thread ids from archive metadata
    explicit_threads: Dict[str, int] = {}
    for i, m in enumerate(mails):
        tid = str(m.meta.get("thread_id") or m.headers.get("x-thread-id") or "").strip()
        if tid:
            if tid in explicit_threads:
                union(i, explicit_threads[tid])
            else:
                explicit_threads[tid] = i

    parent_of: Dict[int, str] = {}
    for i, m in enumerate(mails):
        refs = []
        if m.in_reply_to:
            refs.extend(_ref_ids(m.in_reply_to))
        refs.extend(m.references)
        for ref in refs:
            j = id_to_idx.get(_norm_msgid(ref))
            if j is not None and j != i:
                union(i, j)
                if i not in parent_of:
                    parent_of[i] = mails[j].id

    # Subject-based fallback linking when participants overlap (common in mail exports)
    subj_groups: Dict[str, List[int]] = defaultdict(list)
    for i, m in enumerate(mails):
        ns = _norm_subject(m.subject)
        if ns and len(ns) >= 4 and ns not in {"hi", "hello", "hallo", "test", "question", "frage", "update", "info"}:
            subj_groups[ns].append(i)
    for ns, idxs in subj_groups.items():
        if len(idxs) < 2:
            continue
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                i, j = idxs[a_i], idxs[b_i]
                mi, mj = mails[i], mails[j]
                pi = {mi.sender_addr, *mi.to_addrs, *mi.cc_addrs} - {""}
                pj = {mj.sender_addr, *mj.to_addrs, *mj.cc_addrs} - {""}
                if pi & pj:
                    # avoid merging unrelated recurring notifications far apart in time
                    di, dj = mi.date_dt, mj.date_dt
                    if di is not None and dj is not None and abs((di - dj).total_seconds()) > 120 * 86400:
                        continue
                    union(i, j)

    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    for root, members in comps.items():
        tid = "t_" + (mails[members[0]].id if members else str(root))
        for i in members:
            mails[i].thread_id = tid
            if i in parent_of:
                mails[i].parent_id = parent_of[i]
