"""Deterministic document parsing: .eml, HTML, PDF, DOCX, ICS -> plain text/Markdown.

Attachments are converted to text so that they can be chunked, embedded and
quoted verbatim (e.g. contract clauses from hausrat_2025.pdf).
"""
from __future__ import annotations

import base64
import email
import email.policy
import html as _html
import io
import mimetypes
import re
import zipfile
from email.parser import BytesParser
from html.parser import HTMLParser
from typing import Dict, List, Optional
from xml.etree import ElementTree as ET

from .textutil import collapse_ws, extract_urls, fold


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
_BLOCK_TAGS = {
    "p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6",
    "blockquote", "section", "article", "header", "footer", "table", "ul", "ol",
    "pre", "hr",
}


class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self._skip_depth = 0
        self._href_stack: List[Optional[str]] = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in ("script", "style", "head", "noscript"):
            self._skip_depth += 1
            return
        if tag == "a":
            href = None
            for k, v in attrs:
                if k.lower() == "href" and v:
                    href = v.strip()
                    break
            self._href_stack.append(href)
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in ("td", "th"):
            self.parts.append(" ")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        tag = tag.lower()
        if tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("script", "style", "head", "noscript"):
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if tag == "a":
            href = self._href_stack.pop() if self._href_stack else None
            if href and href.lower().startswith(("http://", "https://")):
                recent = "".join(self.parts[-8:]).lower()
                if href.lower() not in recent:
                    self.parts.append(f" ({href})")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth:
            return
        self.parts.append(data)


def html_to_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    parser = _HTMLTextExtractor()
    try:
        parser.feed(raw_html)
        parser.close()
    except Exception:
        return _html.unescape(re.sub(r"<[^>]+>", " ", raw_html))
    text = "".join(parser.parts)
    text = _html.unescape(text)
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def _clean_extracted_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\xa0", " ").replace("\u00ad", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u0000", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _minimal_pdf_text(data: bytes) -> str:
    """Very small fallback PDF text extractor for uncompressed/Flate streams."""
    import zlib

    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL):
        raw = m.group(1)
        try:
            raw = zlib.decompress(raw)
        except Exception:
            pass
        # Extract literal strings used with Tj / TJ
        for s in re.finditer(rb"\((?:\\.|[^\\()])*\)\s*Tj|\[(.*?)\]\s*TJ", raw, re.DOTALL):
            token = s.group(1) if s.group(1) is not None else s.group(0)
            for lit in re.finditer(rb"\((?:\\.|[^\\()])*\)", token):
                body = lit.group(0)[1:-1]
                body = re.sub(rb"\\([nrtbf()\\])", lambda mm: {
                    b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"", b"f": b"",
                    b"(": b"(", b")": b")", b"\\": b"\\",
                }[mm.group(1)], body)
                body = re.sub(rb"\\([0-7]{1,3})", lambda mm: bytes([int(mm.group(1), 8) & 0xFF]), body)
                chunks.append(body.decode("cp1252", errors="replace"))
    text = " ".join(chunks)
    text = re.sub(r"\)\s*-?\d+(?:\.\d+)?\s*\(", "", text)
    return _clean_extracted_text(text)


def extract_pdf(data: bytes) -> Dict:
    """Extract text from PDF bytes. Returns {text, pages, method}."""
    # 1) PyMuPDF (best quality, fast)
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=data, filetype="pdf")
        pages = []
        for page in doc:
            try:
                pages.append(_clean_extracted_text(page.get_text("text") or ""))
            except Exception:
                pages.append("")
        doc.close()
        text = "\n\n".join(p for p in pages if p)
        if text.strip():
            return {"text": text, "pages": pages, "method": "pymupdf"}
    except Exception:
        pass
    # 2) pypdf
    try:
        import logging
        from pypdf import PdfReader  # type: ignore

        logging.getLogger("pypdf").setLevel(logging.ERROR)
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            try:
                pages.append(_clean_extracted_text(page.extract_text() or ""))
            except Exception:
                pages.append("")
        text = "\n\n".join(p for p in pages if p)
        if text.strip():
            return {"text": text, "pages": pages, "method": "pypdf"}
    except Exception:
        pass
    # 3) built-in minimal parser
    try:
        text = _minimal_pdf_text(data)
        if text.strip():
            return {"text": text, "pages": [text], "method": "builtin"}
    except Exception:
        pass
    return {"text": "", "pages": [], "method": "unavailable"}


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def extract_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            xml_names = [n for n in names if n == "word/document.xml"]
            if not xml_names:
                xml_names = sorted(n for n in names if re.match(r"word/(header|footer)\d*\.xml", n))
            out_parts = []
            for name in xml_names:
                root = ET.fromstring(zf.read(name))
                for p in root.iter(_W + "p"):
                    buf = []
                    for node in p.iter():
                        if node.tag == _W + "t" and node.text:
                            buf.append(node.text)
                        elif node.tag == _W + "tab":
                            buf.append("\t")
                        elif node.tag in (_W + "br", _W + "cr"):
                            buf.append("\n")
                    line = "".join(buf).strip()
                    if line:
                        out_parts.append(line)
                out_parts.append("")
            return _clean_extracted_text("\n".join(out_parts))
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# ICS (calendar)
# ---------------------------------------------------------------------------
def _ics_unescape(value: str) -> str:
    return (
        value.replace("\\n", "\n").replace("\\N", "\n")
        .replace("\\,", ",").replace("\\;", ";").replace("\\\\", "\\")
        .strip()
    )


def parse_ics_datetime(value: str):
    from datetime import datetime, timezone

    v = (value or "").strip()
    if not v:
        return None
    tz = None
    if v.endswith("Z"):
        tz = timezone.utc
        v = v[:-1]
    m = re.match(r"^(\d{8})(?:T(\d{6}))?(?:Z)?$", v)
    if not m:
        return None
    date_part, time_part = m.group(1), m.group(2)
    try:
        dt = datetime.strptime(date_part + (time_part or "000000"), "%Y%m%d%H%M%S")
    except Exception:
        return None
    if tz is not None:
        dt = dt.replace(tzinfo=tz)
    return dt


def extract_ics(text: str) -> List[Dict]:
    """Parse VEVENT blocks from an iCalendar string."""
    if not text:
        return []
    # Unfold folded lines (CRLF + whitespace)
    unfolded = re.sub(r"\r?\n[ \t]", "", text)
    events: List[Dict] = []
    in_event = False
    cur: Dict = {}
    last_key = None
    for raw_line in unfolded.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper() == "BEGIN:VEVENT":
            in_event = True
            cur = {"raw_props": {}}
            last_key = None
            continue
        if line.upper() == "END:VEVENT":
            if in_event:
                events.append(cur)
            in_event = False
            cur = {}
            last_key = None
            continue
        if not in_event:
            continue
        if ":" not in line:
            continue
        left, value = line.split(":", 1)
        parts = left.split(";")
        name = parts[0].upper()
        params = {}
        for p in parts[1:]:
            if "=" in p:
                k, v = p.split("=", 1)
                params[k.upper()] = v
        cur["raw_props"][name] = (params, value)
        val = _ics_unescape(value)
        if name == "SUMMARY":
            cur["summary"] = val
        elif name == "DESCRIPTION":
            cur["description"] = val
        elif name == "LOCATION":
            cur["location"] = val
        elif name == "UID":
            cur["uid"] = val
        elif name in ("DTSTART", "DTEND"):
            dt = parse_ics_datetime(value)
            cur[name.lower()] = dt.isoformat() if dt else val
            cur[name.lower() + "_raw"] = value
            if dt is not None:
                cur[name.lower() + "_date"] = dt.date().isoformat()
        elif name == "ORGANIZER":
            cur["organizer"] = val
    return events


def ics_to_text(events: List[Dict]) -> str:
    lines = []
    for ev in events:
        lines.append("Calendar event")
        if ev.get("summary"):
            lines.append("Summary: " + ev["summary"])
        if ev.get("dtstart"):
            lines.append("Start: " + str(ev["dtstart"]))
        if ev.get("dtend"):
            lines.append("End: " + str(ev["dtend"]))
        if ev.get("location"):
            lines.append("Location: " + ev["location"])
        if ev.get("description"):
            lines.append("Description: " + ev["description"])
        lines.append("")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# EML
# ---------------------------------------------------------------------------
def _decode_part_text(part) -> str:
    try:
        content = part.get_content()
        if isinstance(content, bytes):
            charset = part.get_content_charset() or "utf-8"
            return content.decode(charset, errors="replace")
        return content if isinstance(content, str) else str(content)
    except Exception:
        try:
            payload = part.get_payload(decode=True) or b""
            charset = part.get_content_charset() or "utf-8"
            try:
                return payload.decode(charset, errors="replace")
            except LookupError:
                return payload.decode("utf-8", errors="replace")
        except Exception:
            return ""


def parse_eml_bytes(raw: bytes, default_tz=None) -> Dict:
    """Parse a raw RFC-822 message and return structured fields + attachments."""
    msg = BytesParser(policy=email.policy.default).parsebytes(raw)
    headers: Dict[str, str] = {}
    for k, v in msg.items():
        kl = k.lower()
        try:
            sv = str(v)
        except Exception:
            sv = repr(v)
        if kl in headers:
            if kl not in ("received", "x-received"):
                headers[kl] = headers[kl] + ", " + sv
        else:
            headers[kl] = sv

    plain_parts: List[str] = []
    html_parts: List[str] = []
    html_raw_parts: List[str] = []
    attachments: List[Dict] = []
    calendar_texts: List[str] = []
    idx = 0
    for part in msg.walk():
        if part.is_multipart():
            continue
        idx += 1
        ctype = part.get_content_type()
        disposition = part.get_content_disposition()
        filename = part.get_filename()
        try:
            payload = part.get_payload(decode=True) or b""
        except Exception:
            payload = b""
        is_text_body = ctype in ("text/plain", "text/html") and disposition != "attachment" and not filename
        if is_text_body:
            if ctype == "text/plain":
                txt = _decode_part_text(part)
                if txt.strip():
                    plain_parts.append(txt)
            else:
                raw_html = _decode_part_text(part)
                html_raw_parts.append(raw_html)
                txt = html_to_text(raw_html)
                if txt.strip():
                    html_parts.append(txt)
            continue
        # Attachment or calendar part
        if ctype == "text/calendar" and not filename and disposition != "attachment":
            txt = _decode_part_text(part)
            calendar_texts.append(txt)
            attachments.append({
                "filename": f"invite_{idx}.ics",
                "content_type": ctype,
                "data": txt.encode("utf-8"),
                "kind_hint": "ics",
            })
            continue
        if disposition == "attachment" or filename or ctype.startswith(("application/", "image/", "audio/", "video/")):
            kind_hint = None
            if not filename:
                ext = mimetypes.guess_extension(ctype) or ".bin"
                if "calendar" in ctype:
                    ext = ".ics"
                filename = f"attachment_{idx}{ext}"
            attachments.append({
                "filename": filename,
                "content_type": ctype,
                "data": payload,
                "kind_hint": kind_hint,
            })
        # Skip inline images without filename / generic inline parts

    body = ""
    if plain_parts:
        body = "\n\n".join(plain_parts).replace("\r\n", "\n").replace("\r", "\n")
    elif html_parts:
        body = "\n\n".join(html_parts)
    elif calendar_texts:
        body = "\n\n".join(calendar_texts)
    # Make sure URLs that only exist in HTML hrefs survive into the plain body
    for raw_html in html_raw_parts:
        for url in extract_urls(raw_html):
            if url not in body:
                body = (body + "\n" + url).strip()
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    def _hdr(name: str) -> str:
        return (headers.get(name) or "").strip()

    return {
        "headers": headers,
        "subject": _hdr("subject"),
        "from": _hdr("from"),
        "to": _hdr("to"),
        "cc": _hdr("cc"),
        "date_raw": _hdr("date"),
        "message_id": _hdr("message-id"),
        "in_reply_to": _hdr("in-reply-to"),
        "references": _hdr("references"),
        "body": body,
        "body_html": "\n".join(html_raw_parts) if html_raw_parts else "",
        "attachments": attachments,
    }


def decode_attachment_payload(entry) -> Optional[bytes]:
    """Decode attachment data from a JSON archive entry."""
    if isinstance(entry, (bytes, bytearray)):
        return bytes(entry)
    if isinstance(entry, str):
        return entry.encode("utf-8")
    if not isinstance(entry, dict):
        return None
    for key in ("data_base64", "content_base64", "base64", "b64", "data", "content"):
        val = entry.get(key)
        if isinstance(val, (bytes, bytearray)) and key in ("data", "content"):
            return bytes(val)
        if isinstance(val, str) and len(val) >= 16:
            compact = re.sub(r"\s+", "", val)
            if re.fullmatch(r"[A-Za-z0-9+/=_-]+", compact) and len(compact) % 4 in (0, 2, 3):
                try:
                    decoded = base64.b64decode(compact + "=" * ((4 - len(compact) % 4) % 4))
                    if key in ("data_base64", "content_base64", "base64", "b64"):
                        return decoded
                    # For generic "data"/"content", only accept obvious binary payloads
                    if decoded[:4] in (b"%PDF", b"PK\x03\x04") or b"\x00" in decoded[:64]:
                        return decoded
                except Exception:
                    pass
        elif key in ("data", "content") and isinstance(val, (bytes, bytearray)):
            return bytes(val)
    return None
