"""Text normalisation, bilingual (DE/EN) tokenisation, stemming and concept expansion.

Everything here is deterministic and works fully offline (no model downloads).
The bilingual concept layer lets English queries retrieve German documents
(e.g. "water damage" <-> "Wasserschaden", "phone bill" <-> "Handyrechnung").
"""
from __future__ import annotations

import functools
import re
import unicodedata
from typing import Iterable, List, Set

_WORD_RE = re.compile(r"[0-9A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]+")


def fold(text: str) -> str:
    """Lowercase, strip accents, expand German umlauts and ß to ASCII."""
    if not text:
        return ""
    if text.isascii():
        return text.lower()
    text = text.lower().replace("\u00df", "ss")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def tokens(text: str) -> List[str]:
    """Raw folded word tokens (order preserved, duplicates preserved)."""
    if not text:
        return []
    return _WORD_RE.findall(fold(text))


STOPWORDS: Set[str] = {
    # English
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "of", "to", "in",
    "on", "at", "by", "for", "with", "from", "as", "is", "are", "was", "were",
    "be", "been", "being", "am", "do", "does", "did", "doing", "have", "has",
    "had", "having", "i", "me", "my", "mine", "myself", "we", "our", "ours",
    "us", "you", "your", "yours", "he", "she", "it", "its", "they", "them",
    "their", "this", "that", "these", "those", "what", "which", "who", "whom",
    "whose", "when", "where", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "than", "too", "very", "can", "could", "will", "would",
    "shall", "should", "may", "might", "must", "about", "into", "over", "after",
    "before", "between", "under", "again", "further", "once", "here", "there",
    "up", "down", "out", "off", "please", "tell", "give", "get", "got", "find",
    "list", "show", "email", "emails", "mail", "mails", "message", "messages",
    "received", "recent", "recently", "last", "week", "today", "tomorrow",
    "yesterday", "short", "description", "full", "link", "unimportant",
    "ordered", "importance", "order", "did", "respond", "responded", "reply",
    "replied", "answer", "answered", "draft", "write", "compose", "asking",
    "ask", "whether", "group", "how", "many", "much", "months", "month",
    "related", "subscribed", "all", "s", "t", "also", "just", "like", "one",
    "two", "using", "used", "use", "summarize", "summarise", "summary", "overview",
    "mention", "mentions", "mentioned", "mentioning", "explain", "concerning",
    "regarding", "latest", "containing", "contain", "contains",
    # German
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem",
    "einer", "eines", "und", "oder", "aber", "wenn", "dann", "als", "von",
    "vom", "zu", "zum", "zur", "in", "im", "an", "am", "auf", "aus", "bei",
    "mit", "nach", "fur", "uber", "unter", "vor", "hinter", "zwischen", "durch",
    "gegen", "ohne", "um", "ist", "sind", "war", "waren", "sein", "bin", "bist",
    "werde", "wird", "werden", "wurde", "wurden", "habe", "hast", "hat",
    "haben", "hatte", "hatten", "ich", "mich", "mir", "mein", "meine", "meinen",
    "meinem", "meiner", "wir", "uns", "unser", "unsere", "du", "dich", "dir",
    "dein", "deine", "sie", "ihr", "ihre", "es", "er", "ihn", "ihm", "dieser",
    "diese", "dies", "dieses", "welcher", "welche", "welches", "wer", "was",
    "wann", "wo", "wie", "warum", "wieso", "weshalb", "alle", "allen", "jeder",
    "jede", "jedes", "bitte", "finde", "finden", "suche", "suchen", "zeige",
    "zeigen", "liste", "auflisten", "nenne", "nennen", "gib", "geben", "kurz",
    "beschreibung", "vollstandig", "vollstandigen", "wichtige", "unwichtige",
    "reihenfolge", "letzte", "letzten", "woche", "wochen", "heute", "morgen",
    "gestern", "empfangen", "erhalten", "erhaltene", "meine", "meiner", "einen",
    "erwahnen", "erwahnt", "erwahnte", "erwahnen", "zusammenfassen", "zusammenfassung",
    "uberblick", "erklaren", "bezuglich", "hinsichtlich",
}


def stem(tok: str) -> str:
    """Very light conservative stemmer for English/German inflections."""
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("en") and len(tok) > 5:
        return tok[:-2]
    if tok.endswith("e") and len(tok) > 4:
        return tok[:-1]
    if tok.endswith("s") and len(tok) > 3 and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


# Bilingual concept lexicon. Keys are folded/ASCII terms; values are concept ids.
_CONCEPT_TERMS_RAW = {
    "apply": [
        "application", "applications", "apply", "applying", "applied", "applicant",
        "applicants", "candidate", "candidates", "bewerbung", "bewerbungen",
        "bewerben", "beworben", "bewerber", "bewerberin", "bewerbungsunterlagen",
        "kandidat", "kandidaten", "kandidatin", "stellenangebot", "stellenanzeige",
        "stelle", "stellen", "job", "jobs", "position", "positions", "vacancy",
        "interview", "interviews", "vorstellungsgesprach", "vorstellungsgespraech",
        "recruiting", "recruiter", "recruit", "hiring", "hire", "hired", "einstellung",
        "absage", "rejection", "rejected", "reject", "career", "careers", "talent",
        "lebenslauf", "anschreiben", "personalabteilung", "hr",
    ],
    "exam": [
        "exam", "exams", "examination", "examinations", "test", "tests", "klausur",
        "klausuren", "prufung", "prufungen", "pruefung", "pruefungen", "prüfung",
        "prüfungen", "midterm", "final", "finals", "leistungsnachweis",
        "prufungstermin", "prüfungstermin", "assessment",
    ],
    "schedule": [
        "when", "where", "wann", "wo", "time", "times", "zeit", "uhrzeit", "date",
        "dates", "datum", "location", "locations", "ort", "room", "rooms", "raum",
        "horsaal", "hoersaal", "hörsaal", "horrsaal", "address", "adresse",
        "schedule", "termin", "termine", "stattfinden", "findet", "begins", "starts",
        "start", "begin", "place", "venue", "veranstaltungsort",
    ],
    "seminar": [
        "seminar", "seminars", "invitation", "invitations", "invite", "invited",
        "einladung", "einladungen", "eingeladen", "talk", "talks", "vortrag",
        "vortrage", "vorträge", "gastvortrag", "guest", "lecture", "lectures",
        "workshop", "workshops", "colloquium", "kolloquium", "symposium", "meeting",
        "meetings", "treffen", "webinar", "presentation", "praesentation",
    ],
    "teams": [
        "teams", "zoom", "webex", "meet", "meeting", "link", "links", "url",
        "meetup", "teamslink", "videocall", "videokonferenz", "call",
    ],
    "newsletter": [
        "newsletter", "newsletters", "unsubscribe", "abbestellen", "abmelden",
        "subscription", "subscriptions", "subscribed", "subscribe", "digest",
        "rundbrief", "promo", "promotion", "promotional", "marketing", "offers",
        "offer", "deals", "deal", "sale", "sales", "rabatt", "rabatte", "discount",
        "werbung", "angebote", "angebot", "gutschein", "gutscheine", "coupon",
        "coupons", "aktion", "aktionen", "newsletteranmeldung", "bulk",
    ],
    "phone": [
        "phone", "phones", "telephone", "telefon", "handy", "mobilfunk", "mobile",
        "cell", "cellular", "smartphone", "tarif", "sim", "a1", "magenta",
        "tmobile", "vodafone", "drei", "telekom", "o2", "orange", "swisscom",
        "tele2", "lycamobile", "spusu", "hot", "yesss", "educom", "mobiltelefon",
        "handytarif", "handyvertrag",
    ],
    "bill": [
        "bill", "bills", "invoice", "invoices", "rechnung", "rechnungen", "payment",
        "payments", "zahlung", "zahlungen", "paid", "pay", "bezahlt", "bezahlen",
        "receipt", "receipts", "beleg", "quittung", "confirmation", "confirmations",
        "bestatigung", "bestatigungen", "bestätigung", "bestätigungen", "charge",
        "charges", "abbuchung", "lastschrift", "zahlungseingang", "zahlungsbestaetigung",
        "zahlungsbestätigung", "amount", "betrag", "kosten", "fee", "fees", "monthly",
        "monatlich", "monatliche", "rechnungslauf",
    ],
    "insurance": [
        "insurance", "versicherung", "versicherungen", "versichert", "versichern",
        "contract", "contracts", "vertrag", "vertrage", "verträge", "policy",
        "police", "deckung", "covered", "cover", "covers", "coverage", "absicherung",
        "hausrat", "hausratversicherung", "haftpflicht", "haftpflichtversicherung",
        "leben", "lebensversicherung", "unfallversicherung", "rechtsschutz",
        "versicherungsschutz", "versicherungsschein", "bedingungen", "ausschluss",
        "ausschlusse", "ausschlüsse",
    ],
    "water": [
        "water", "wasser", "wasserschaden", "wasserschaden", "wasserschäden",
        "aquarium", "aquariums", "aquariumwasser", "leak", "leaks", "leaking",
        "leakage", "auslaufend", "auslaufendes", "auslaufen", "ausgelaufen",
        "uberschwemmung", "überschwemmung", "flood", "flooding", "rohrbruch",
        "leitungswasser", "feuchtigkeit", "nass", "wet",
    ],
    "damage": [
        "damage", "damages", "damaged", "schaden", "schaden", "schäden", "schaeden",
        "schadenfall", "schadenfalle", "schadenfälle", "loss", "losses", "beschadigt",
        "beschädigt", "zerstort", "zerstört", "defekt", "harm", "injury",
    ],
    "thesis": [
        "thesis", "theses", "dissertation", "masterarbeit", "masterthesis",
        "bachelorarbeit", "bachelorthesis", "abschlussarbeit", "diplomarbeit",
        "betreuer", "betreuerin", "betreuung", "supervisor", "supervisors",
        "supervision", "doktorvater", "doktormutter", "gutachter", "professor",
        "professorin", "prof", "lehrstuhl", "institut", "universitat", "universität",
        "university", "chapter", "kapitel", "feedback",
    ],
    "draft": [
        "draft", "drafts", "entwurf", "entwurfe", "entwürfe", "verfassen",
        "formulieren", "write", "compose", "reply", "antwort", "antworten",
        "followup", "follow", "nachfassen", "erinnerung", "reminder", "style",
    ],
    "document": [
        "attachment", "attachments", "anhang", "anhange", "anhänge", "anlage",
        "pdf", "docx", "document", "documents", "dokument", "dokumente", "file",
        "files", "datei", "dateien", "contract", "vertrag", "police", "policy",
        "versicherungsschein", "bedingungen", "clause", "klausel", "text", "quote",
        "verbatim", "exact", "wortlaut", "genau",
    ],
    "followup": [
        "followup", "follow", "nachfassen", "nachfrage", "erinnerung", "reminder",
        "checking", "check", "status", "update", "zwischenstand",
    ],
    "format": [
        "online", "offline", "person", "vor", "ort", "praesenz", "präsenz", "prasenz",
        "remote", "onsite", "onsite", "virtual", "inperson", "vorort",
    ],
}

CONCEPT_TERMS = {}
TERM_TO_CONCEPTS = {}
for _concept, _terms in _CONCEPT_TERMS_RAW.items():
    for _t in _terms:
        _ft = fold(_t)
        CONCEPT_TERMS.setdefault(_ft, set()).add(_concept)
        TERM_TO_CONCEPTS.setdefault(_ft, set()).add(_concept)
_STEM_TO_CONCEPTS = {}
_CONCEPT_TO_TERMS = {}
for _term, _cs in TERM_TO_CONCEPTS.items():
    _STEM_TO_CONCEPTS.setdefault(stem(_term), set()).update(_cs)
    for _c in _cs:
        _CONCEPT_TO_TERMS.setdefault(_c, set()).add(_term)
_LONG_TERMS = [(t, cs) for t, cs in TERM_TO_CONCEPTS.items() if len(t) >= 4]


def bilingual_expansion(text: str, max_terms: int = 36) -> str:
    """Translate query concepts across EN/DE: returns extra folded terms for retrieval."""
    raw = content_tokens(text)
    concepts: Set[str] = set()
    for t in raw:
        concepts.update(concepts_for_token(t))
    terms: Set[str] = set()
    for c in concepts:
        for term in _CONCEPT_TO_TERMS.get(c, set()):
            if len(term) >= 4:
                terms.add(term)
    # prefer rarer/longer terms first but keep deterministic
    ordered = sorted(terms, key=lambda s: (-len(s), s))[:max_terms]
    return " ".join(ordered)


@functools.lru_cache(maxsize=200000)
def concepts_for_token(tok: str) -> tuple:
    """Return concept ids for a folded token (exact, stemmed or German compound)."""
    found: Set[str] = set()
    found |= TERM_TO_CONCEPTS.get(tok, set())
    st = stem(tok)
    found |= _STEM_TO_CONCEPTS.get(st, set())
    # German compound words: "aquariumwasser" contains "aquarium" and "wasser"
    for term, cs in _LONG_TERMS:
        if term in tok:
            found |= cs
    return tuple(sorted(found))


def concept_tokens(toks: Iterable[str]) -> List[str]:
    out: Set[str] = set()
    for t in toks:
        for c in concepts_for_token(t):
            out.add("c_" + c)
    return sorted(out)


def content_tokens(text: str, keep_stop: bool = False) -> List[str]:
    out = []
    for t in tokens(text):
        if not keep_stop and (t in STOPWORDS or len(t) < 2):
            continue
        out.append(t)
    return out


def index_tokens(text: str) -> List[str]:
    """Tokens stored in FTS5 / used for lexical matching (stemmed + concepts)."""
    raw = content_tokens(text)
    stemmed = [stem(t) for t in raw]
    concepts = concept_tokens(raw)
    return stemmed + concepts


def content_stems(text: str) -> List[str]:
    return [stem(t) for t in content_tokens(text)]


def expand_query(text: str) -> List[str]:
    """Stemmed content tokens + bilingual concept tokens + raw stacked forms."""
    raw = content_tokens(text)
    out = [stem(t) for t in raw]
    out.extend(concept_tokens(raw))
    return out


def strip_accents_keep_case(text: str) -> str:
    return fold(text)


# ---------------------------------------------------------------------------
# Message-ID / subject helpers (shared by ingest and handlers)
# ---------------------------------------------------------------------------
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


def _norm_subject(subject: str) -> str:
    s = subject or ""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"^\s*(?:re|fw|fwd|aw|wg|tr|antwort|回复)\s*(?:\[\d+\])?\s*[:：]\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


# ---------------------------------------------------------------------------
# URLs, sentences, snippets
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"https?://[^\s<>\"'\]\[\)\(]+", re.IGNORECASE)


def extract_urls(text: str) -> List[str]:
    """Extract complete URLs, preserving percent-encoding and trimming wrappers."""
    if not text:
        return []
    import html as _html

    # Unwrap URLs split across lines inside angle brackets: <https://...\n...>
    candidates: List[str] = []
    for m in re.finditer(r"<((?:https?://)[^>]+)>", text, re.IGNORECASE | re.DOTALL):
        inner = re.sub(r"\s+", "", m.group(1))
        candidates.append(inner)
    for m in _URL_RE.finditer(text):
        candidates.append(m.group(0))
    seen = set()
    out: List[str] = []
    for url in candidates:
        url = _html.unescape(url).strip().strip("<>\"'")
        # Trim sentence punctuation / closing brackets that are not part of the URL
        while url and url[-1] in ".,;:!?":
            url = url[:-1]
        while url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1]
        while url.endswith("]") and url.count("]") > url.count("["):
            url = url[:-1]
        if not url or url.lower() in seen:
            continue
        seen.add(url.lower())
        out.append(url)
    return out


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\u00c4\u00d6\u00dc0-9\"'(])|\n+")


def sentences(text: str) -> List[str]:
    if not text:
        return []
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    return parts


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def snippet(text: str, max_len: int = 220) -> str:
    s = collapse_ws(text)
    if len(s) <= max_len:
        return s
    cut = s[:max_len]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + "..."


def parse_time_window(prompt: str, as_of, days_default: int = 7):
    """Parse relative time windows from a prompt -> (start_dt, end_dt) or None.

    Returns aware datetimes. Handles EN/DE expressions like "last week",
    "past 7 days", "letzte Woche", "last 2 months".
    """
    from datetime import timedelta

    p = fold(prompt)
    start = None
    days = None
    m = re.search(r"(?:last|past|recent|previous|vergangenen?|letzten?)\s+(\d+)\s*(day|days|tag|tage|tagen|week|weeks|woche|wochen|month|months|monat|monate|monaten)", p)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        if unit.startswith(("day", "tag")):
            days = n
        elif unit.startswith(("week", "woche")):
            days = 7 * n
        else:
            days = 30 * n
    elif re.search(r"\b(?:last|past|recent|previous|vergangenen?|letzten?)\s+(?:week|woche)\b", p):
        days = 7
    elif re.search(r"\b(?:last|past|previous|letzten?)\s+month\b|\bletzten?\s+monat\b", p):
        days = 30
    elif re.search(r"\byesterday\b|\bgestern\b", p):
        days = 1
    elif re.search(r"\btoday\b|\bheute\b", p):
        days = 1
    if days is None:
        return None
    if re.search(r"\byesterday\b|\bgestern\b", p):
        end = as_of.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=0)
        start = end - timedelta(days=1)
        return start, end
    if re.search(r"\btoday\b|\bheute\b", p):
        start = as_of.replace(hour=0, minute=0, second=0, microsecond=0)
        return start, as_of
    # Rolling 7-day window: include the whole first day for robustness with date-only mail dates
    start = (as_of - timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)
    # "last week" should not include far-future mails; cap at as_of
    return start, as_of
