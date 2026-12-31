"""Date parsing helpers (ISO-8601, RFC 2822, common regional formats)."""
from __future__ import annotations

import email.utils
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

try:  # python-dateutil is optional but present in most environments
    from dateutil import parser as _dateutil_parser
except Exception:  # pragma: no cover
    _dateutil_parser = None


def parse_as_of(value: Optional[str]) -> datetime:
    if not value:
        return datetime.now().astimezone()
    dt = parse_datetime(value)
    if dt is None:
        # Last resort: treat as UTC
        return datetime.now().astimezone()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return dt


def parse_datetime(value, default_tz=None) -> Optional[datetime]:
    """Parse many date representations into an aware datetime (or None)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)):
        try:
            ts = float(value)
            if ts > 1e12:  # milliseconds
                ts /= 1000.0
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except Exception:
            return None
    else:
        s = str(value).strip()
        if not s:
            return None
        # Unix timestamp as string
        if re.fullmatch(r"\d{10}(\.\d+)?|\d{13}", s):
            try:
                ts = float(s)
                if ts > 1e12:
                    ts /= 1000.0
                return datetime.fromtimestamp(ts, tz=timezone.utc)
            except Exception:
                pass
        dt = None
        # German/European dotted dates are day-first (dd.mm.yyyy)
        m_dot = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$", s)
        if m_dot:
            try:
                dt = datetime(
                    int(m_dot.group(3)), int(m_dot.group(2)), int(m_dot.group(1)),
                    int(m_dot.group(4) or 0), int(m_dot.group(5) or 0), int(m_dot.group(6) or 0),
                )
            except Exception:
                dt = None
        # RFC 2822 (email Date header)
        if dt is None:
            try:
                dt = email.utils.parsedate_to_datetime(s)
            except Exception:
                dt = None
        if dt is None:
            try:
                dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            except Exception:
                dt = None
        if dt is None and _dateutil_parser is not None:
            try:
                dt = _dateutil_parser.parse(s, fuzzy=False)
            except Exception:
                dt = None
        if dt is None:
            for fmt in (
                "%d.%m.%Y %H:%M", "%d.%m.%Y", "%d/%m/%Y %H:%M", "%d/%m/%Y",
                "%m/%d/%Y %H:%M", "%m/%d/%Y", "%Y-%m-%d %H:%M", "%Y%m%dT%H%M%S",
                "%Y%m%d", "%d %b %Y %H:%M", "%d %B %Y %H:%M", "%d %b %Y", "%d %B %Y",
            ):
                try:
                    dt = datetime.strptime(s, fmt)
                    break
                except Exception:
                    continue
        if dt is None:
            return None
    if dt.tzinfo is None:
        if default_tz is not None:
            dt = dt.replace(tzinfo=default_tz)
        else:
            dt = dt.astimezone()  # attach local timezone
    return dt


def to_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.isoformat(timespec="seconds")


def to_ts(dt: Optional[datetime]) -> Optional[float]:
    if dt is None:
        return None
    return dt.timestamp()


def month_key(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


MONTH_NAMES = {
    # English
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    # German
    "januar": 1, "februar": 2, "marz": 3, "maerz": 3, "mai": 5, "juni": 6,
    "juli": 7, "oktober": 10, "dezember": 12, "okt": 10, "dez": 12,
    "janner": 1,
}

GERMAN_MONTHS = [
    "", "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
    "September", "Oktober", "November", "Dezember",
]
ENGLISH_MONTHS = [
    "", "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
]


def month_from_text(text: str):
    """Find a (year, month) pair mentioned in text. Returns (year, month) or None."""
    from .textutil import fold

    if not text:
        return None
    low = fold(text)
    # YYYY-MM or YYYY_MM or YYYY/MM
    m = re.search(r"\b(20\d{2})[-_/](0?[1-9]|1[0-2])\b", low)
    if m:
        return int(m.group(1)), int(m.group(2))
    # MM/YYYY or MM.YYYY
    m = re.search(r"\b(0?[1-9]|1[0-2])[./](20\d{2})\b", low)
    if m:
        return int(m.group(2)), int(m.group(1))
    names = "|".join(sorted(MONTH_NAMES, key=len, reverse=True))
    fallback = None
    for m in re.finditer(r"\b(" + names + r")\b[\s,./-]*(20\d{2})?", low):
        month = MONTH_NAMES.get(m.group(1))
        if not month:
            continue
        year = int(m.group(2)) if m.group(2) else None
        if year is None:
            # Look for year shortly before the month name ("2026 July")
            pre = low[max(0, m.start() - 12):m.start()]
            ym = re.search(r"(20\d{2})\s*$", pre)
            if ym:
                year = int(ym.group(1))
        if year is not None:
            return year, month
        if fallback is None:
            fallback = (year, month)
    return fallback


def infer_date_from_body(body: str, id_hint: str = ""):
    """Best-effort date inference for archives without message dates (e.g. Enron)."""
    if not body and not id_hint:
        return None
    text = body or ""
    patterns = [
        r"(?:on|sent|date:?)\s+(\d{1,2}/\d{1,2}/\d{2,4})",
        r"\b(\d{1,2}/\d{1,2}/\d{2,4})\s+\d{1,2}:\d{2}",
        r"\b(20\d{2}-\d{2}-\d{2})\b",
        r"\b(\d{1,2}\.\d{1,2}\.\d{4})\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            dt = parse_datetime(m.group(1))
            if dt is not None:
                return dt
    if id_hint:
        m = re.search(r"(20\d{2})[-_](0[1-9]|1[0-2])(?:[-_](\d{1,2}))?", id_hint)
        if m:
            try:
                return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3) or 1)).astimezone()
            except Exception:
                pass
    return None


def date_reference(prompt: str, as_of: datetime):
    """Resolve a date expression in a prompt relative to as_of -> date or None."""
    from .textutil import fold

    p = fold(prompt)
    if re.search(r"\bday after tomorrow\b|\bubermorgen\b", p):
        return (as_of + timedelta(days=2)).date()
    if re.search(r"\btomorrow\b|\bmorgen\b", p):
        return (as_of + timedelta(days=1)).date()
    if re.search(r"\btoday\b|\bheute\b", p):
        return as_of.date()
    if re.search(r"\byesterday\b|\bgestern\b", p):
        return (as_of - timedelta(days=1)).date()
    # Explicit date-like tokens
    m = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", p)
    if m:
        dt = parse_datetime(m.group(1), default_tz=as_of.tzinfo)
        if dt:
            return dt.date()
    m = re.search(r"\b(\d{1,2})\.(\d{1,2})\.(20\d{2})\b", p)
    if m:
        try:
            return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1))).date()
        except Exception:
            pass
    names = "|".join(sorted(MONTH_NAMES, key=len, reverse=True))
    m = re.search(r"\b(" + names + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(20\d{2})?\b", p)
    if m:
        month = MONTH_NAMES.get(m.group(1))
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else as_of.year
        try:
            return datetime(year, month, day).date()
        except Exception:
            pass
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + names + r")\s*,?\s*(20\d{2})?\b", p)
    if m:
        month = MONTH_NAMES.get(m.group(2))
        day = int(m.group(1))
        year = int(m.group(3)) if m.group(3) else as_of.year
        try:
            return datetime(year, month, day).date()
        except Exception:
            pass
    # Weekday names
    weekdays_en = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    weekdays_de = ["montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag"]
    for i, name in enumerate(weekdays_en + weekdays_de):
        if re.search(r"\b" + name + r"\b", p):
            target_wd = i % 7  # Monday=0
            delta = (target_wd - as_of.weekday()) % 7
            if delta == 0:
                delta = 7
            return (as_of + timedelta(days=delta)).date()
    return None


def find_dates_in_text(text: str, default_year: int = None):
    """Find explicit calendar dates in text -> list of datetime.date."""
    from .textutil import fold

    found = []
    if not text:
        return found
    low = fold(text)
    m_year_hint = re.search(r"\b(20\d{2})\b", low) if default_year is None else None
    name_year = int(m_year_hint.group(1)) if m_year_hint else (default_year or datetime.now().year)
    for m in re.finditer(r"\b(20\d{2})-(\d{2})-(\d{2})\b", low):
        try:
            found.append(datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date())
        except Exception:
            pass
    for m in re.finditer(r"\b(\d{1,2})\.(\d{1,2})\.(20\d{2})\b", low):
        try:
            found.append(datetime(int(m.group(3)), int(m.group(2)), int(m.group(1))).date())
        except Exception:
            pass
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b", low):
        try:
            found.append(datetime(int(m.group(3)), int(m.group(1)), int(m.group(2))).date())
        except Exception:
            pass
    names = "|".join(sorted(MONTH_NAMES, key=len, reverse=True))
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + names + r")\b,?\s*(20\d{2})?", low):
        month = MONTH_NAMES.get(m.group(2))
        day = int(m.group(1))
        year = int(m.group(3)) if m.group(3) else name_year
        try:
            found.append(datetime(year, month, day).date())
        except Exception:
            pass
    for m in re.finditer(r"\b(" + names + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b,?\s*(20\d{2})?", low):
        month = MONTH_NAMES.get(m.group(1))
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else name_year
        try:
            found.append(datetime(year, month, day).date())
        except Exception:
            pass
    # dedupe preserving order
    out = []
    seen = set()
    for d in found:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out
