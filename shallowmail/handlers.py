"""Query handlers (drawing section 3: runtime & agent).

The deterministic local engine classifies the user request, calls tools
(run_sql / search / get_script / save), reads exact SQL rows + hybrid
retrieval candidates and produces grounded outputs:
  - answer, emails, groups, citations, draft (always unsent)
Ollama (Model 3) can optionally refine open-ended answers; structured outputs
stay exact and grounded.
"""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from .dates import (
    ENGLISH_MONTHS,
    date_reference,
    find_dates_in_text,
    month_from_text,
)
from .ingest import _norm_msgid, _norm_subject, _ref_ids
from .textutil import (
    bilingual_expansion,
    collapse_ws,
    concepts_for_token,
    content_stems,
    content_tokens,
    extract_urls,
    fold,
    parse_time_window,
    sentences,
    snippet,
    stem,
    tokens,
)


@dataclass
class HandlerContext:
    prompt: str
    as_of: datetime
    as_of_iso: str
    store: Any
    retriever: Any
    tools: Any
    messages: List[Dict[str, Any]]
    msg_by_id: Dict[str, Dict[str, Any]]
    user_addrs: Set[str]
    user_name: str
    attachments: List[Dict[str, Any]]
    attachments_by_msg: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def brief(msg: Dict[str, Any], **extra) -> Dict[str, Any]:
    d = {
        "id": msg.get("id"),
        "subject": msg.get("subject") or "",
        "from": msg.get("sender") or "",
        "to": msg.get("recipients") or "",
        "date": msg.get("date_iso") or msg.get("date_raw") or "",
        "folder": msg.get("folder") or "",
        "snippet": snippet(msg.get("body") or "", 200),
    }
    d.update(extra)
    return d


def _id_text(msg: Dict[str, Any]) -> str:
    return re.sub(r"[_\-/]+", " ", str(msg.get("id") or ""))


def _msg_text(msg: Dict[str, Any]) -> str:
    parts = [
        _id_text(msg), msg.get("subject") or "", msg.get("sender") or "",
        msg.get("sender_addr") or "", msg.get("body") or "",
    ]
    atts = (msg.get("meta") or {}).get("attachments")
    if isinstance(atts, list):
        parts.append(" ".join(str(a) for a in atts))
    return fold(" ".join(parts))


def _msg_text_keep(msg: Dict[str, Any]) -> str:
    parts = [
        _id_text(msg), msg.get("subject") or "", msg.get("sender") or "",
        msg.get("sender_addr") or "", msg.get("body") or "",
    ]
    return "\n".join(parts)


def _date_ts(msg: Dict[str, Any]) -> float:
    ts = msg.get("date_ts")
    return float(ts) if ts is not None else float("-inf")


def _msg_date(msg: Dict[str, Any], as_of: datetime):
    ts = msg.get("date_ts")
    if ts is None:
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone(as_of.tzinfo).date()


def _fmt_date_en(d) -> str:
    if d is None:
        return ""
    try:
        return f"{d.strftime('%A')}, {d.day} {ENGLISH_MONTHS[d.month]} {d.year}"
    except Exception:
        return str(d)


def _concepts_in(text: str) -> Set[str]:
    out: Set[str] = set()
    for t in tokens(text or ""):
        out.update(concepts_for_token(t))
    return out


def _is_german_text(text: str) -> bool:
    t = fold(text)
    de = len(re.findall(r"\b(der|die|das|und|ich|sie|wir|bitte|danke|mit|freundlichen|grusse|sehr|geehrte|ihre|ihnen|nicht|ist|sind|haben|wurde|fur|uber|ein|eine|mein|meine|morgen|wann|wo)\b", t))
    en = len(re.findall(r"\b(the|and|you|please|thank|regards|dear|your|with|for|have|has|is|are|this|that|will|would|my|tomorrow|when|where)\b", t))
    return de > en


def _is_prompt_german(prompt: str) -> bool:
    p = fold(prompt)
    hits = re.findall(r"\b(der|die|das|und|bitte|meine|mein|entwirf|schreib|verfasse|formuliere|nachricht|antwort|prufung|klausur|rechnung|wann|wo|morgen|heute|letzte|letzten|woche|monat|zahlung|versicherung|vertrag|bewerbung|stellen|zeige|finde|alle|wie|viele|welche|ist|sind|hat|habe|ich|mir|mich|fur|uber|mit|von|zum|zur)\b", p)
    en = re.findall(r"\b(the|and|please|my|draft|write|compose|email|mail|exam|bill|when|where|tomorrow|last|week|month|payment|insurance|contract|application|find|list|all|how|many|which|is|are|have|i|me|for|with|from|to)\b", p)
    return len(hits) >= max(1, len(en))


def _style_profile(ctx: HandlerContext) -> Dict[str, Any]:
    sent = [m for m in ctx.messages if m.get("is_sent") and not m.get("is_draft")]
    sent.sort(key=lambda m: _date_ts(m))
    greetings: Counter = Counter()
    closings: Counter = Counter()
    greeting_words = ["Sehr geehrte", "Guten Tag", "Liebe", "Lieber", "Hallo", "Hello", "Hi", "Dear"]
    closing_words = [
        "Mit freundlichen Grüßen", "Viele Grüße", "Beste Grüße", "Liebe Grüße",
        "Kind regards", "Best regards", "Warm regards", "Best wishes", "Cheers", "Thanks", "Thank you",
    ]
    name = ctx.user_name or ""
    for m in sent:
        body = m.get("body") or ""
        for g in greeting_words:
            if re.search(r"(?im)^\s*" + re.escape(g) + r"\b", body):
                greetings[g] += 1
        body_fold = fold(body)
        for c in closing_words:
            if fold(c) in body_fold:
                closings[c] += 1
        if not name:
            lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
            if lines and len(lines[-1]) <= 40 and not fold(lines[-1]).startswith(("best", "kind", "viele", "beste", "mit freundlichen")):
                # last line might be the signature after the closing
                name = lines[-1]
    greeting = greetings.most_common(1)[0][0] if greetings else "Dear"
    closing = closings.most_common(1)[0][0] if closings else "Best regards"
    german = greeting in ("Sehr geehrte", "Guten Tag", "Liebe", "Lieber", "Hallo") or closing in ("Mit freundlichen Grüßen", "Viele Grüße", "Beste Grüße", "Liebe Grüße")
    return {
        "greeting": greeting,
        "closing": closing,
        "name": name,
        "language": "de" if german else "en",
        "source_email_ids": [m["id"] for m in sent][-3:],
        "examples": len(sent),
    }


def _looks_like_person(name: str) -> bool:
    if not name:
        return False
    if re.search(
        r"\b(team|recruiting|recruitment|talent|hr|human resources|careers?|support|service|"
        r"office|department|dept|info|noreply|no-reply|newsletter|billing|events|admin|sales|"
        r"marketing|hello|contact|academy|university|institute|institut|zentrum|center|group|"
        r"gmbh|ag|inc|ltd|llc|corp|company|solutions|systems|technologies|analytics|labs?|"
        r"versicherung|telekom|energie|bank|shop|store)\b",
        name, re.I,
    ):
        return False
    return True


def _greeting_for(ctx: HandlerContext, profile: Dict[str, Any], name: str, german: bool = False) -> str:
    name = collapse_ws(name or "").strip('"\' ')
    if german:
        if name and _looks_like_person(name):
            return f"Guten Tag {name},"
        if name:
            return f"Guten Tag {name},"
        return "Guten Tag,"
    g = profile.get("greeting") or "Dear"
    if g in ("Hi", "Hello", "Hallo") and name and _looks_like_person(name):
        return f"{g} {name.split()[0]},"
    if name:
        if _looks_like_person(name):
            return f"Dear {name},"
        return f"Dear {name} Team,"
    return "Dear Sir or Madam,"


def _closing_for(profile: Dict[str, Any], german: bool) -> str:
    closing = profile.get("closing") or ("Viele Grüße" if german else "Best regards")
    german_closing = closing in ("Mit freundlichen Grüßen", "Viele Grüße", "Beste Grüße", "Liebe Grüße")
    if german and not german_closing:
        return "Viele Grüße"
    if not german and german_closing:
        return "Best regards"
    return closing


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------
INTENT_PRIORITY = [
    "reply_status", "drafting", "contract_qa", "bill_aggregation",
    "schedule_lookup", "newsletter_triage", "seminar_link", "job_tracking",
]


def classify_intent(prompt: str) -> Tuple[str, float]:
    p = fold(prompt or "")
    scores: Dict[str, float] = {}

    def add(name: str, score: float):
        scores[name] = max(scores.get(name, 0.0), score)

    # reply status
    if re.search(r"\b(did i|have i|habe ich|hab ich|habe ich schon)\b", p) and re.search(r"\b(respond|responded|reply|replied|answer|answered|geantwortet|reagiert|beantwortet)\b", p):
        add("reply_status", 6.0)
    if re.search(r"\b(reply status|response status|did .{0,30}respond|have .{0,30}replied)\b", p):
        add("reply_status", 5.5)
    if re.search(r"\b(respond|responded|reply|replied)\b", p) and re.search(r"\b(email|mail|nachricht)\s+from\b", p) and "?" in prompt:
        add("reply_status", 4.6)

    # drafting
    if re.search(r"\b(draft|write|compose|formulate|entwirf|entwerfen|verfasse|verfassen|formuliere|schreib|schreibe)\b", p) and re.search(r"\b(email|mail|e-?mail|reply|follow.?up|answer|nachricht|antwort|brief)\b", p):
        add("drafting", 5.6)

    # contract / policy QA
    if re.search(r"\b(quote|verbatim|exact text|exact wording|wortlaut|genauen? text)\b", p) and re.search(r"\b(contract|policy|insurance|versicherung|vertrag|cover|clause|pdf|attachment|document|dokument|police)\b", p):
        add("contract_qa", 6.2)
    if re.search(r"\b(contract|policy|insurance|versicherung|vertrag|police)\b", p) and re.search(r"\b(cover|covered|coverage|deckung|versichert|excluded|ausgeschlossen|water|wasser|aquarium|schaden|damage|clause|klausel)\b", p):
        add("contract_qa", 5.2)
    if re.search(r"\b(versicherung|insurance)\b", p) and re.search(r"\b(aquarium|wasser|water)\b", p):
        add("contract_qa", 5.8)

    # bill aggregation
    bill_words = re.search(r"\b(bill|bills|invoice|invoices|rechnung|rechnungen|payment|payments|zahlung|zahlungen|paid|bezahlt)\b", p)
    agg_words = re.search(r"\b(group|grouped|aggregate|count|how many|total|sum|months|monate|monthly|recurring|tally|zusammenfassen|gruppe|gruppieren|wie viele)\b", p)
    if bill_words and agg_words:
        add("bill_aggregation", 5.4)
    if re.search(r"\b(phone|mobile|handy|telefon|mobilfunk)\b", p) and bill_words and agg_words:
        add("bill_aggregation", 6.4)

    # schedule / location lookup
    q_word = re.search(r"\b(when|where|what time|wann|wo|uhrzeit|ort|location|room|raum|schedule|timetable)\b", p)
    event_word = re.search(r"\b(exam|exams|examination|klausur|klausuren|prufung|pruefung|test|midterm|final|lecture|vorlesung|seminar|meeting|event|termin|appointment)\b", p)
    if q_word and event_word:
        add("schedule_lookup", 5.2)
    if event_word and re.search(r"\b(where and when|wann und wo|when is|where is|wann ist|wo ist)\b", p):
        add("schedule_lookup", 5.6)
    if event_word and re.search(r"\b(exam|klausur|prufung|pruefung)\b", p) and not re.search(r"\b(draft|write|compose|job|application|bewerbung|payment|bill|rechnung|newsletter|insurance|versicherung|contract|vertrag)\b", p):
        # e.g. "Is there an exam tomorrow?" still schedule-ish
        if re.search(r"\b(tomorrow|morgen|today|heute|next|nachste|wann|when|where|wo)\b", p):
            add("schedule_lookup", 4.4)

    # newsletter triage
    if re.search(r"\bnewsletters?\b", p) and re.search(r"\b(unimportant|subscribed|unsubscribe|triage|importance|ordered|order|list|promo|promotional|abmelden|abbestellen|werbung|prioriti[sz]|sort)\b", p):
        add("newsletter_triage", 5.4)
    if re.search(r"\bnewsletters?\b", p) and re.search(r"\b(list|all|show|which)\b", p):
        add("newsletter_triage", 4.2)

    # seminar invitation + link
    if re.search(r"\b(seminar|invitation|einladung|guest lecture|gastvortrag|vortrag|colloquium|kolloquium|workshop)\b", p) and re.search(r"\b(link|teams|zoom|url|description|describe|summary|short|recent|latest)\b", p):
        add("seminar_link", 5.4)
    if re.search(r"\bseminar\b", p) and re.search(r"\b(invitation|invite|einladung)\b", p):
        add("seminar_link", 4.6)

    # job application tracking
    if re.search(r"\b(job|jobs|application|applications|bewerbung|bewerbungen|career|careers|stelle|stellen)\b", p) and re.search(r"\b(email|emails|mail|mails|received|last week|recent|find|list|track|tracking|companies|company|firmen|unternehmen)\b", p):
        add("job_tracking", 5.2)
    if re.search(r"\bjob applications?\b", p):
        add("job_tracking", 5.8)

    if not scores:
        return "generic", 0.0
    best_score = max(scores.values())
    if best_score < 3.0:
        return "generic", best_score
    # highest score, tie-break by INTENT_PRIORITY
    candidates = [name for name, sc in scores.items() if abs(sc - best_score) < 1e-9]
    for name in INTENT_PRIORITY:
        if name in candidates:
            return name, best_score
    return candidates[0], best_score


# ===========================================================================
# 1) Job application tracking
# ===========================================================================
_FREE_DOMAINS = {
    "gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "yahoo.com", "ymail.com",
    "icloud.com", "me.com", "gmx.de", "gmx.at", "gmx.net", "web.de", "t-online.de",
    "live.com", "protonmail.com", "proton.me", "aol.com", "mail.com", "posteo.de",
}
_JOB_STRONG_PATTERNS = [
    r"\bjobs?(?:angebot|angebote|suche|portal|borse|börse)?\b",
    r"\bstelle(?:n)?\b|\bstellenangebot|\bstellenanzeige|\barbeitsstelle|\barbeitsplatz",
    r"\bbewerbung|\bbewerben|\bbeworben|\bbewerber|\bbewerbungs",
    r"\bapplications?\b|\bapply\b|\bapplied\b|\bapplicant",
    r"\binterviews?\b|\bvorstellungsgesprach|\bvorstellungsgespraech",
    r"\brecruit(?:ing|er|ment)?\b|\bhiring\b|\bhire[ds]?\b",
    r"\bpositions?\b|\bvacanc(?:y|ies)\b|\bopen role\b|\bcareer opportunity\b",
    r"\babsage\b|\babgelehnt\b|\brejections?\b|\brejected\b|\boffer letter\b|\beinstellung\b",
    r"\bkandidat(?:en|in)?\b|\bcandidates?\b|\btalents?\b",
]
_COMPANY_HINT = re.compile(
    r"\b(gmbh|ag|se|kg|ohg|ug|inc|ltd|llc|corp|corporation|company|group|technologies|technology|"
    r"tech|solutions|systems|consulting|analytics|labs?|software|digital|services|bank|insurance|"
    r"versicherung|holding|partners|recruiting|talent|hr|media|capital|ventures|industries|"
    r"international|global|university|universitat|institute|institut|studio|agency)\b", re.I,
)


def _is_company_sender(msg: Dict[str, Any], ctx: HandlerContext) -> bool:
    name = msg.get("sender_name") or ""
    dom = (msg.get("sender_domain") or "").lower()
    addr = (msg.get("sender_addr") or "").lower()
    if dom in _FREE_DOMAINS:
        return bool(_COMPANY_HINT.search(name))
    if dom and dom in {a.split("@", 1)[1] for a in ctx.user_addrs if "@" in a}:
        return False
    if dom and re.search(r"linkedin|newsletter|promo|marketing|mailchimp|sendgrid|substack|beehiiv", dom):
        return False
    if _COMPANY_HINT.search(name) or _COMPANY_HINT.search(dom):
        return True
    if dom and not dom.endswith((".example", ".test", ".invalid")):
        return True
    if dom:
        # Most non-free custom domains are companies / organisations
        return True
    return bool(_COMPANY_HINT.search(name))


def _job_application_score(msg: Dict[str, Any], ctx: HandlerContext) -> Tuple[float, str]:
    text_f = _msg_text(msg)
    if msg.get("newsletter"):
        return 0.0, "newsletter"
    id_sender_f = fold(_id_text(msg) + " " + (msg.get("sender") or "") + " " + (msg.get("sender_addr") or ""))
    if re.search(r"\b(linkedin|indeed|glassdoor|stepstone|xing|monster|job\s*board|job\s*alert|job\s*alerts|weekly\s*jobs|newsletter|promo(?:tion)?)\b", id_sender_f):
        return 0.0, "newsletter / job board"
    if re.search(r"\b(newsletter|digest|job alert|job alerts|weekly jobs|unsubscribe|abbestellen)\b", text_f):
        if re.search(r"\b(unsubscribe|abbestellen|newsletter|digest|job alerts?)\b", text_f):
            return 0.0, "newsletter"
    strong_hits = [p for p in _JOB_STRONG_PATTERNS if re.search(p, text_f)]
    if not strong_hits:
        return 0.0, "no job signal"
    company = _is_company_sender(msg, ctx)
    # Weak context terms add confidence
    weak = 0
    if re.search(r"\bleider\b|\bunfortunately\b|\blebenslauf\b|\bcv\b|\banschreiben\b|\bunterlagen\b|\bdocuments?\b|\btranscripts?\b|\bteam\b", text_f):
        weak += 1
    if company and len(strong_hits) >= 1:
        score = 2.0 * len(strong_hits) + 1.0 + 0.5 * weak
        return score, "company + job application"
    if len(strong_hits) >= 2:
        score = 2.0 * len(strong_hits) + 0.5 * weak
        return score, "job application (multiple signals)"
    return 0.0, "weak / not company"


def handle_job_tracking(ctx: HandlerContext) -> Dict[str, Any]:
    window = parse_time_window(ctx.prompt, ctx.as_of, days_default=7)
    if window is not None:
        start, end = window
        res = ctx.tools.call(
            "run_sql",
            sql="SELECT id, subject, sender, date_iso, date_ts FROM messages "
                "WHERE date_ts IS NOT NULL AND date_ts >= ? AND date_ts <= ? AND is_draft = 0 "
                "ORDER BY date_ts DESC, id",
            params=[start.timestamp(), end.timestamp()],
        )
        rows = res.get("rows") or []
        cand_msgs = [ctx.msg_by_id[r["id"]] for r in rows if r.get("id") in ctx.msg_by_id]
        window_label = f"the last week (since {start.date().isoformat()})"
    else:
        res = ctx.tools.call(
            "run_sql",
            sql="SELECT id, subject, sender, date_iso, date_ts FROM messages "
                "WHERE is_draft = 0 ORDER BY date_ts DESC, id",
        )
        rows = res.get("rows") or []
        cand_msgs = [ctx.msg_by_id[r["id"]] for r in rows if r.get("id") in ctx.msg_by_id]
        window_label = "the archive"

    matched: List[Tuple[float, Dict[str, Any], str]] = []
    for m in cand_msgs:
        if m.get("is_sent"):
            continue
        sc, reason = _job_application_score(m, ctx)
        if sc > 0:
            matched.append((sc, m, reason))
    matched.sort(key=lambda t: (_date_ts(t[1]), t[0]), reverse=True)

    # Also run hybrid search (keeps retrieval tools in the loop; useful trace/context)
    ctx.tools.call("search", query=ctx.prompt, k=6)

    emails = []
    for sc, m, reason in matched:
        emails.append(brief(m, match_score=round(sc, 2), reason=reason))

    if emails:
        lines = [f"I found {len(emails)} email(s) from companies related to job applications in {window_label}:"]
        for i, e in enumerate(emails, 1):
            date_part = f" ({e['date'][:10]})" if e.get("date") else ""
            lines.append(f"{i}. \"{e['subject']}\" from {e['from']}{date_part} [{e['id']}]")
        answer = "\n".join(lines)
    else:
        answer = f"I found no emails from companies related to job applications in {window_label}."
    return {"intent": "job_tracking", "answer": answer, "emails": emails, "groups": [], "citations": [], "draft": None}


# ===========================================================================
# 2) Seminar invitation + full Teams link
# ===========================================================================
_SEMINAR_RE = re.compile(r"\b(seminar|seminars|einladung|invitation|invite|guest lecture|gastvortrag|vortrag|talk|colloquium|kolloquium|workshop|symposium)\b")
_INVITE_RE = re.compile(r"\b(invitation|invite|invited|einladung|eingeladen|guest lecture|gastvortrag|vortrag|talk)\b")


def _summary_sentences(text: str, max_sentences: int = 2, max_len: int = 300) -> str:
    lines = []
    for raw in (text or "").splitlines():
        line = collapse_ws(raw)
        if not line:
            continue
        low = line.lower()
        if line.startswith(("--", "__", "==", ">")) or "unsubscribe" in low or "abbestellen" in low:
            continue
        if re.match(r"^https?://\S+$", line):
            continue
        if re.match(r"^(from|to|sent|subject|date|cc|bcc)\s*:", low):
            continue
        lines.append(line)
    joined = " ".join(lines)
    sents = [s for s in sentences(joined) if s and not re.match(r"^https?://\S+$", s.strip())]
    picked = []
    for s in sents:
        s = re.sub(r"\s*https?://\S+", "", s).strip()
        if not s:
            continue
        picked.append(s)
        if len(picked) >= max_sentences:
            break
    out = " ".join(picked)
    return snippet(out, max_len)


def handle_seminar_link(ctx: HandlerContext) -> Dict[str, Any]:
    query = ctx.prompt + " seminar invitation teams link"
    ctx.tools.call("search", query=query, k=10)
    prompt_stems = set(content_stems(ctx.prompt))
    scored: List[Tuple[float, float, Dict[str, Any]]] = []
    for m in ctx.messages:
        if m.get("is_draft") or m.get("is_sent"):
            continue
        text_f = _msg_text(m)
        has_sem = bool(_SEMINAR_RE.search(text_f))
        inv = bool(_INVITE_RE.search(text_f))
        id_bonus = 2.0 if re.search(r"seminar|invite|invitation|einladung", _id_text(m), re.I) else 0.0
        if not (has_sem or inv or id_bonus):
            continue
        urls = extract_urls(m.get("body") or "")
        team_url = any(re.search(r"teams\.(?:microsoft|live)\.com|teams\.microsoft|zoom\.us|zoom\.com|webex|meet\.google", u, re.I) for u in urls)
        doc_stems = set(content_stems(m.get("subject", "") + " " + m.get("body", "")))
        overlap = len(prompt_stems & doc_stems)
        score = 3.0 * has_sem + 2.0 * inv + (2.0 if team_url else 0.0) + id_bonus + 0.4 * min(overlap, 5)
        scored.append((score, _date_ts(m), m))
    if not scored:
        # fall back to the most recent message retrieved by hybrid search
        res = ctx.tools.call("search", query=query, k=8)
        cand_ids = [c.get("message_id") for c in res.get("candidates", []) if c.get("source_type") == "email" and c.get("message_id")]
        for cid in cand_ids:
            m = ctx.msg_by_id.get(cid)
            if m and not m.get("is_sent"):
                scored.append((1.0, _date_ts(m), m))
                break
    if not scored:
        return {
            "intent": "seminar_link",
            "answer": "I could not find a recent seminar invitation in the archive.",
            "emails": [], "groups": [], "citations": [], "draft": None,
        }
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    best = scored[0][2]
    urls = extract_urls(best.get("body") or "")
    preferred = [u for u in urls if re.search(r"teams\.(?:microsoft|live)\.com|teams\.microsoft|zoom\.us|zoom\.com|webex|meet\.google", u, re.I)]
    primary_url = preferred[0] if preferred else (urls[0] if urls else None)
    summary = _summary_sentences(best.get("body") or "")
    date_label = (best.get("date_iso") or best.get("date_raw") or "")[:10]
    answer = f'"{best.get("subject") or "(no subject)"}" from {best.get("sender") or "unknown sender"}'
    if date_label:
        answer += f" ({date_label})"
    answer += " is the most recent seminar invitation."
    if summary:
        answer += f" Short description: {summary}"
    if primary_url:
        answer += f" Full Teams link: {primary_url}"
    else:
        answer += " I could not find a meeting link in this email."
    return {
        "intent": "seminar_link",
        "answer": answer,
        "emails": [brief(best, url=primary_url)],
        "groups": [], "citations": [], "draft": None,
    }


# ===========================================================================
# 3) Newsletter triage
# ===========================================================================
def _is_newsletter_strong(m: Dict[str, Any]) -> bool:
    if m.get("newsletter"):
        return True
    if m.get("list_unsubscribe"):
        return True
    if re.search(r"newsletter|rundbrief", fold(_id_text(m))):
        return True
    meta = m.get("meta") or {}
    if meta.get("newsletter") is True or meta.get("is_newsletter") is True:
        return True
    text_f = _msg_text(m)
    body_f = fold(m.get("body") or "")
    if re.search(r"\bunsubscribe\b|\babbestellen\b|\babmelden\b|manage preferences|email preferences|view in browser|im browser ansehen", body_f):
        if re.search(r"\bnewsletter|\bdigest\b|\bpromo|\bsale\b|\brabatt|\bdeals?\b|\bangebote?\b|\bweekly\b|\bupdate", text_f):
            return True
    return False


def handle_newsletter_triage(ctx: HandlerContext) -> Dict[str, Any]:
    res = ctx.tools.call(
        "run_sql",
        sql="SELECT id, subject, sender, date_iso, date_ts, importance, newsletter FROM messages "
            "WHERE is_sent = 0 AND is_draft = 0 ORDER BY importance ASC, date_ts DESC, id ASC",
    )
    rows = res.get("rows") or []
    items = []
    for r in rows:
        m = ctx.msg_by_id.get(r.get("id"))
        if not m:
            continue
        if _is_newsletter_strong(m):
            items.append(m)
    items.sort(key=lambda m: (float(m.get("importance") or 50.0), -_date_ts(m), m.get("id") or ""))

    emails = []
    for i, m in enumerate(items, 1):
        imp = round(float(m.get("importance") or 50.0), 1)
        emails.append(brief(m, importance=imp, rank=i, newsletter=True))

    if emails:
        lines = [f"I found {len(emails)} newsletter(s) you are subscribed to, ordered from least to most important:"]
        for i, e in enumerate(emails, 1):
            lines.append(f"{i}. \"{e['subject']}\" from {e['from']} (importance {e['importance']}/100) [{e['id']}]")
        answer = "\n".join(lines)
    else:
        answer = "I found no newsletters in your inbox."
    return {"intent": "newsletter_triage", "answer": answer, "emails": emails, "groups": [], "citations": [], "draft": None}


# ===========================================================================
# 4) Reply status check + unsent reply draft
# ===========================================================================
def _extract_target_descriptor(prompt: str) -> str:
    p = prompt.strip()
    pats = [
        r"(?:respond|responded|reply|replied|answer|answered|geantwortet|reagiert|beantwortet).*?\b(?:e-?mail|email|mail|message|nachricht)\s+from\s+(.+?)(?:\?|$)",
        r"\b(?:e-?mail|email|mail|message|nachricht)\s+from\s+(.+?)(?:\?|$)",
        r"\bfrom\s+(?:my\s+|the\s+|meinem\s+|meiner\s+|dem\s+|der\s+|die\s+|das\s+)?(.+?)(?:\?|$)",
        r"\b(?:reply|respond|antworten|geantwortet)\s+(?:to|auf)\s+(?:the\s+|die\s+|das\s+|my\s+|meine\s+|meinem\s+|meiner\s+)?(.+?)(?:\?|$)",
    ]
    for pat in pats:
        m = re.search(pat, p, re.I)
        if m:
            desc = m.group(1).strip().strip("?.,! ")
            desc = re.sub(r"^(?:my|the|meine[nm]?|mein|dem|der|die|das|a|an)\s+", "", desc, flags=re.I).strip()
            if desc:
                return desc
    return ""


_SUPERVISOR_STRONG = [
    ("supervisor", 6.0), ("thesis", 4.0), ("masterarbeit", 4.0), ("masterthesis", 4.0),
    ("bachelorarbeit", 4.0), ("bachelorthesis", 4.0), ("abschlussarbeit", 4.0),
    ("diplomarbeit", 4.0), ("dissertation", 4.0), ("doktorvater", 4.0),
    ("doktormutter", 4.0), ("betreuer", 4.0), ("betreuerin", 4.0),
    ("betreuung", 3.0), ("gutachter", 3.0),
]
_SUPERVISOR_MEDIUM = ["prof", "professor", "professorin", "universitat", "university", "institut", "lehrstuhl", "chapter", "kapitel", "feedback"]


def _supervisor_mode(descriptor: str) -> bool:
    d = fold(descriptor or "")
    return bool(re.search(r"supervisor|thesis|betreuer|betreuung|doktorvater|doktormutter|masterarbeit|abschlussarbeit|diplomarbeit|dissertation|bachelorarbeit", d))


def _contact_candidate_score(msg: Dict[str, Any], descriptor: str, supervisor: bool) -> float:
    text_f = _msg_text(msg)
    if supervisor:
        score = 0.0
        matched = False
        for term, weight in _SUPERVISOR_STRONG:
            if re.search(r"\b" + re.escape(term), text_f):
                score += weight
                matched = True
        for term in _SUPERVISOR_MEDIUM:
            if re.search(r"\b" + re.escape(term), text_f):
                score += 1.0
                matched = True
        if not matched:
            return 0.0
        return score
    # generic descriptor: use content tokens
    d_toks = [stem(t) for t in content_tokens(descriptor)]
    if not d_toks:
        d_toks = [stem(t) for t in tokens(descriptor) if len(t) >= 3]
    if not d_toks:
        return 0.0
    score = 0.0
    matched = 0
    for t in d_toks:
        if len(t) >= 3 and t in text_f:
            score += 3.0
            matched += 1
    if matched == 0:
        return 0.0
    return score + (2.0 if msg.get("sender_addr") else 0.0)


def _find_replies(ctx: HandlerContext, target: Dict[str, Any]) -> List[Dict[str, Any]]:
    target_mid = _norm_msgid(target.get("message_id") or "")
    target_refs = set(_ref_ids(target.get("message_id") or "")) | set(_ref_ids(target.get("references") or [])) | {target_mid}
    target_subj = _norm_subject(target.get("subject") or "")
    target_ts = target.get("date_ts")
    target_thread = target.get("thread_id")
    replies: List[Dict[str, Any]] = []
    target_sender = (target.get("sender_addr") or "").lower()
    for s in ctx.messages:
        if s.get("id") == target.get("id") or s.get("is_draft"):
            continue
        is_user = bool(s.get("is_sent")) or (s.get("sender_addr") and s.get("sender_addr") in ctx.user_addrs)
        if not is_user:
            continue
        s_refs = set(_ref_ids(s.get("in_reply_to") or "")) | set(_ref_ids(s.get("references") or [])) | {_norm_msgid(s.get("message_id") or "")}
        s_refs.discard("")
        if target_refs & s_refs:
            replies.append(s)
            continue
        # Fallback signals (same thread / subject) must actually address the target sender
        s_to = [str(a).lower() for a in (s.get("to_addrs") or [])]
        recipient_ok = (not s_to) or (not target_sender) or (target_sender in s_to)
        if not recipient_ok:
            continue
        s_ts = s.get("date_ts")
        after = True
        if target_ts is not None and s_ts is not None:
            after = float(s_ts) >= float(target_ts) - 3600.0
        elif s_ts is None:
            after = True
        if target_thread and s.get("thread_id") == target_thread and after:
            replies.append(s)
            continue
        if target_subj and _norm_subject(s.get("subject") or "") == target_subj and after:
            replies.append(s)
            continue
    replies.sort(key=_date_ts)
    return replies


def _compose_reply(ctx: HandlerContext, target: Dict[str, Any], profile: Dict[str, Any]) -> Tuple[str, str, str]:
    original_subject = (target.get("subject") or "your email").strip()
    subject = original_subject
    if not re.match(r"^\s*(re|aw|antwort)\s*:", subject, re.I):
        subject = "Re: " + subject
    to = target.get("sender_addr") or target.get("sender") or ""
    german = _is_german_text((target.get("subject") or "") + "\n" + (target.get("body") or ""))
    name = collapse_ws(target.get("sender_name") or "").strip('"\' ')
    greeting = _greeting_for(ctx, profile, name, german=german)
    closing = _closing_for(profile, german)
    sig = profile.get("name") or ctx.user_name or ""
    if german:
        lines = [
            greeting, "",
            f'vielen Dank für Ihre E-Mail zu "{original_subject}". Ich habe sie erhalten und werde mich zeitnah darum kümmern.',
        ]
    else:
        lines = [
            greeting, "",
            f'Thank you for your email regarding "{original_subject}". I have received it and will review it carefully. I will get back to you as soon as possible.',
        ]
    lines.append("")
    lines.append(f"{closing},")
    if sig:
        lines.append(sig)
    return to, subject, "\n".join(lines).strip()


def handle_reply_status(ctx: HandlerContext) -> Dict[str, Any]:
    descriptor = _extract_target_descriptor(ctx.prompt)
    supervisor = _supervisor_mode(descriptor or ctx.prompt)
    if supervisor and not descriptor:
        descriptor = "thesis supervisor"

    scored: List[Tuple[float, float, Dict[str, Any]]] = []
    for m in ctx.messages:
        if m.get("is_sent") or m.get("is_draft"):
            continue
        sc = _contact_candidate_score(m, descriptor, supervisor)
        if sc > 0:
            scored.append((sc, _date_ts(m), m))

    if not scored:
        # Semantic fallback via hybrid search over incoming mail
        res = ctx.tools.call("search", query=ctx.prompt + " thesis supervisor", k=10)
        seen = set()
        for c in res.get("candidates", []):
            if c.get("source_type") != "email":
                continue
            m = ctx.msg_by_id.get(c.get("message_id"))
            if not m or m.get("is_sent") or m.get("is_draft") or m["id"] in seen:
                continue
            seen.add(m["id"])
            scored.append((float(c.get("score", 0.1)) + 0.01, _date_ts(m), m))
            if len(scored) >= 4:
                break
    else:
        # log hybrid search too (context / style examples are retrieved)
        ctx.tools.call("search", query=ctx.prompt, k=5)

    if not scored:
        return {
            "intent": "reply_status",
            "answer": f"No email from the {descriptor or 'contact'} was found in the archive, so there is nothing to indicate a reply.",
            "emails": [], "groups": [], "citations": [], "draft": None,
        }

    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    top_score = scored[0][0]
    target = scored[0][2]
    # Include the top-scored matching email(s); for rich matches include ties / near-ties
    chosen = [m for sc, _, m in scored if sc >= max(1.0, top_score - 1.0)][:5]
    chosen.sort(key=_date_ts, reverse=True)
    if target["id"] not in {m["id"] for m in chosen}:
        chosen.insert(0, target)

    replies = _find_replies(ctx, target)
    answered = bool(replies)
    profile = _style_profile(ctx)
    descriptor_label = descriptor or "contact"
    emails = [brief(m, role=f"target:{m['id']}") for m in chosen]

    if answered:
        latest = replies[-1]
        date_label = (latest.get("date_iso") or "")[:10]
        answer = (
            f"Yes, you responded to the email from your {descriptor_label} "
            f"(\"{target.get('subject')}\" from {target.get('sender')}). "
            f"Your reply \"{latest.get('subject')}\" was sent{(' on ' + date_label) if date_label else ''}."
        )
        draft = None
    else:
        to, subject, body = _compose_reply(ctx, target, profile)
        draft = ctx.tools.call(
            "save", to=to, subject=subject, body=body,
            in_reply_to=target.get("message_id") or "",
            meta={"kind": "reply_draft", "target_email_id": target["id"], "style": profile},
        )
        if isinstance(draft, dict) and "sent" not in draft:
            draft["sent"] = False
        date_label = (target.get("date_iso") or "")[:10]
        answer = (
            f"No, you have not responded to the email from your {descriptor_label} "
            f"(\"{target.get('subject')}\" from {target.get('sender')}"
            f"{', ' + date_label if date_label else ''}). "
            f"I created an unsent reply draft (saved to your local Drafts folder); it has not been sent."
        )
    return {
        "intent": "reply_status",
        "answer": answer,
        "emails": emails,
        "groups": [], "citations": [],
        "draft": draft,
    }


# ===========================================================================
# 5) Style-matched drafting
# ===========================================================================
def _interview_context_score(msg: Dict[str, Any], prompt_f: str) -> float:
    if msg.get("is_sent") or msg.get("is_draft") or msg.get("newsletter"):
        return 0.0
    text_f = _msg_text(msg)
    subj_f = fold(msg.get("subject") or "")
    score = 0.0
    if re.search(r"\binterview\b|\bvorstellungsgesprach|\bvorstellungsgespraech", text_f):
        score += 4.0 if re.search(r"\binterview\b|\bvorstellungsgesprach|\bvorstellungsgespraech", subj_f) else 2.5
    if re.search(r"\binvitation\b|\binvite\b|\beinladung\b|\beingeladen\b", text_f):
        score += 2.0
    if re.search(r"job|stelle|position|role|application|bewerbung", text_f):
        score += 1.0
    if re.search(r"invite|invitation|einladung", _id_text(msg), re.I):
        score += 1.5
    return score


def _build_draft_content(ctx: HandlerContext, context_msg: Optional[Dict[str, Any]], profile: Dict[str, Any]) -> Dict[str, Any]:
    p = ctx.prompt
    p_f = fold(p)
    german = _is_prompt_german(p)
    is_interview = bool(re.search(r"\binterview\b|\bvorstellungsgesprach|\bvorstellungsgespraech|\bgesprach", p_f))
    is_followup = bool(re.search(r"\bfollow[\s-]?up\b|\bnachfassen\b|\bnachfrage\b|\berinnerung\b", p_f))
    asks_format = bool(re.search(r"\bonline\b", p_f)) and bool(re.search(r"\bin[\s-]?person\b|\bvor\s*ort\b|\bprasenz\b|\bpraesenz\b|\bonsite\b|\bon-site\b", p_f))
    if is_interview and is_followup and not asks_format:
        asks_format = True

    recipient_name = ""
    if context_msg is not None:
        recipient_name = collapse_ws(context_msg.get("sender_name") or "").strip('"\' ')
    greeting = _greeting_for(ctx, profile, recipient_name, german=german)
    closing = _closing_for(profile, german)
    sig = profile.get("name") or ctx.user_name or ""

    if asks_format and is_interview:
        if german:
            body_lines = [
                greeting, "",
                "ich hoffe, es geht Ihnen gut. Ich möchte mich nach der Einladung zum Vorstellungsgespräch erkundigen und fragen, ob das Gespräch online oder vor Ort (in Präsenz) stattfindet. Bitte teilen Sie mir mit, welches Format geplant ist, damit ich mich entsprechend vorbereiten kann.",
            ]
        else:
            body_lines = [
                greeting, "",
                "I hope you are doing well. I am following up on your interview invitation and wanted to ask whether the interview will take place online or in-person. Could you please let me know which format is planned so that I can prepare accordingly?",
            ]
    else:
        # Generic grounded draft: reuse the requester's wording without inventing facts
        clause = ""
        m = re.search(r"asking\s+(?:whether|if)\s+(.+?)(?:[.?!]|$)", p, re.I)
        if m:
            clause = m.group(1).strip()
        if not clause:
            m = re.search(r"(?:about|regarding|concerning|wegen|zu)\s+(.+?)(?:[.?!]|$)", p, re.I)
            if m:
                clause = m.group(1).strip()
        if not clause:
            # strip boilerplate to get a topic phrase
            topic = re.sub(
                r"(?i)\b(please\s+)?(draft|write|compose|formulate|entwirf|schreibe|verfasse)\b|\b(an?|the|my|email|e-?mail|mail|nachricht|brief)\b|\b(follow[\s-]?up|asking|to ask)\b",
                " ", p,
            )
            clause = collapse_ws(topic).strip(" .?!,") or "the matter we discussed"
        clause = clause.rstrip("?.! ")
        if german:
            if is_followup:
                body_lines = [greeting, "", f"ich möchte mich nach dem bisherigen Stand erkundigen und frage hiermit, ob {clause} möglich ist. Bitte geben Sie mir kurz Bescheid."]
            else:
                body_lines = [greeting, "", f"ich schreibe Ihnen bezüglich {clause}. Könnten Sie mir bitte weitere Informationen dazu geben?"]
        else:
            if is_followup:
                body_lines = [greeting, "", f"I am following up on my previous message and would like to ask whether {clause}. Could you please let me know?"]
            else:
                body_lines = [greeting, "", f"I am writing to ask about {clause}. Could you please let me know?"]

    body_lines.append("")
    body_lines.append(f"{closing},")
    if sig:
        body_lines.append(sig)
    body = "\n".join(body_lines).strip()

    subject = ""
    to = ""
    in_reply_to = ""
    if context_msg is not None:
        subj = (context_msg.get("subject") or "").strip()
        subject = subj if re.match(r"^\s*(re|aw|antwort)\s*:", subj, re.I) else ("Re: " + subj if subj else "Follow-up")
        to = context_msg.get("sender_addr") or context_msg.get("sender") or ""
        in_reply_to = context_msg.get("message_id") or ""
    else:
        if is_interview:
            subject = "Follow-up: Interview"
        elif is_followup:
            subject = "Follow-up"
        else:
            subject = "Message"
    return {"to": to, "subject": subject, "body": body, "in_reply_to": in_reply_to, "language": "de" if german else "en"}


def handle_drafting(ctx: HandlerContext) -> Dict[str, Any]:
    p_f = fold(ctx.prompt)
    ctx.tools.call("search", query=ctx.prompt + " " + bilingual_expansion(ctx.prompt), k=8)
    context_msg: Optional[Dict[str, Any]] = None
    is_interview = bool(re.search(r"\binterview\b|\bvorstellungsgesprach|\bvorstellungsgespraech|\bgesprach", p_f))
    if is_interview:
        cands = []
        for m in ctx.messages:
            sc = _interview_context_score(m, p_f)
            if sc > 0:
                cands.append((sc, _date_ts(m), m))
        if cands:
            cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
            context_msg = cands[0][2]
    if context_msg is None:
        # fall back to hybrid search message hits
        res = ctx.tools.call("search", query=ctx.prompt, k=8)
        for c in res.get("candidates", []):
            if c.get("source_type") != "email":
                continue
            m = ctx.msg_by_id.get(c.get("message_id"))
            if m and not m.get("is_sent") and not m.get("is_draft"):
                context_msg = m
                break

    profile = _style_profile(ctx)
    content = _build_draft_content(ctx, context_msg, profile)
    draft = ctx.tools.call(
        "save",
        to=content["to"], subject=content["subject"], body=content["body"],
        in_reply_to=content["in_reply_to"],
        meta={
            "kind": "style_matched_draft",
            "language": content["language"],
            "style": profile,
            "context_email_id": context_msg["id"] if context_msg else None,
        },
    )
    if isinstance(draft, dict):
        draft["sent"] = False
        draft["style"] = profile

    emails = []
    if context_msg is not None:
        emails.append(brief(context_msg, role="context"))
    style_note = ""
    if profile.get("examples"):
        style_note = f" The wording and sign-off ({profile.get('greeting')} ... {profile.get('closing')}) follow your sent-mail style."
    answer = (
        f"I created an unsent draft email to {content['to'] or 'the recipient'} with the subject "
        f"\"{content['subject']}\" and saved it to your local Drafts folder. It has not been sent.{style_note}"
    )
    return {
        "intent": "drafting",
        "answer": answer,
        "emails": emails,
        "groups": [], "citations": [],
        "draft": draft,
    }


# ===========================================================================
# 6) Schedule / location lookup
# ===========================================================================
_EXAM_RE = re.compile(r"\b(exams?|examinations?|klausur(?:en)?|prufungen?|pruefungen?|tests?|midterms?|finals?|leistungsnachweis|prufungstermin|assessment)\b")
_GENERIC_EVENT_TERMS = {
    "exam", "exams", "examination", "examinations", "klausur", "klausuren", "prufung",
    "prufungen", "pruefung", "pruefungen", "test", "tests", "midterm", "final", "finals",
    "leistungsnachweis", "prufungstermin", "assessment", "schedule", "time", "uhrzeit",
    "location", "ort", "room", "raum", "date", "datum", "place", "venue", "termin",
    "appointment", "event",
}

_STREET_SEP = r"(?:Straße|Strasse|STRASSE|Str\.|Gasse|Weg|Platz|Allee|Ring|Damm|Ufer|Steig|Zeile|Street|Road|Avenue|Lane|Drive|Boulevard|Square)"
_STREET_PAT_1 = re.compile(r"\b[A-ZÄÖÜ][A-Za-zÄÖÜäöüß.\-]*\s+" + _STREET_SEP + r"\s+\d{1,4}\s?[A-Za-z]?\b")
_STREET_PAT_2 = re.compile(r"\b[A-ZÄÖÜ][A-Za-zÄÖÜäöüß.\-]*?(?:straße|strasse|gasse|weg|platz|allee|ring|damm|ufer|steig|zeile)\s+\d{1,4}\s?[A-Za-z]?\b", re.IGNORECASE)
_ROOM_RE = re.compile(
    r"\b(?:Hörsaal|Hoersaal|Horsaal|HS|Raum|Room|Seminarraum|Lecture Hall|Gebäude|Building|Festsaal)"
    r"\s+(?:[A-Za-z]?\d+(?:\.\d+)?[A-Za-z0-9\-]*|[A-Z][A-Za-z0-9\-]*)\b",
    re.IGNORECASE,
)


def _extract_address(text: str) -> Optional[str]:
    if not text:
        return None
    matches = []
    for pat in (_STREET_PAT_1, _STREET_PAT_2):
        m = pat.search(text)
        if m:
            matches.append((m.start(), collapse_ws(m.group(0))))
    if not matches:
        return None
    matches.sort(key=lambda t: t[0])
    addr = matches[0][1]
    # strip trailing punctuation
    return addr.rstrip(".,;:") or None


def _extract_room(text: str) -> Optional[str]:
    if not text:
        return None
    m = _ROOM_RE.search(text)
    if not m:
        return None
    room = collapse_ws(m.group(0)).rstrip(".,;:")
    # ignore bare ambiguous word without number (e.g. "Raum")
    if not re.search(r"\d", room):
        return None
    return room


def _extract_times(text: str) -> List[str]:
    if not text:
        return []
    found: List[Tuple[int, str]] = []
    # 1) hh:mm (never part of a date)
    for m in re.finditer(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?!\d)(?:\s*(a\.?m\.?|p\.?m\.?))?", text, re.I):
        h = int(m.group(1))
        mi = int(m.group(2))
        ap = (m.group(3) or "").lower().replace(".", "")
        if ap == "pm" and h < 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
        found.append((m.start(), f"{h:02d}:{mi:02d}"))
    if found:
        return [t for _, t in sorted(found)]
    # 2) h.mm with explicit time marker
    for m in re.finditer(r"(?<![\d.])([01]?\d|2[0-3])\.([0-5]\d)(?![\d.])(?:\s*(uhr|a\.?m\.?|p\.?m\.?))?", text, re.I):
        prefix = fold(text[max(0, m.start() - 16):m.start()])
        marker = (m.group(3) or "").lower()
        if not marker and not re.search(r"(um|at|von|from|ab|start|begin|beginn|gegen)\s*$", prefix):
            continue
        h = int(m.group(1))
        mi = int(m.group(2))
        ap = marker.replace(".", "")
        if ap == "pm" and h < 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
        found.append((m.start(), f"{h:02d}:{mi:02d}"))
    if found:
        return [t for _, t in sorted(found)]
    # 3) "9 Uhr" / "9 am" / "9 pm"
    for m in re.finditer(r"\b([01]?\d|2[0-3])\s*(uhr|a\.?m\.?|p\.?m\.?)\b", text, re.I):
        h = int(m.group(1))
        ap = m.group(2).lower().replace(".", "")
        if ap == "pm" and h < 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
        found.append((m.start(), f"{h:02d}:00"))
    return [t for _, t in sorted(found)]


def _ics_fields(events: List[Dict[str, Any]], target_date=None) -> Dict[str, Any]:
    if not events:
        return {}
    chosen = None
    if target_date is not None:
        iso = target_date.isoformat()
        for ev in events:
            if ev.get("dtstart_date") == iso:
                chosen = ev
                break
    if chosen is None:
        chosen = events[0]
    out = {}
    loc = chosen.get("location") or ""
    desc = chosen.get("description") or ""
    if loc:
        out["location"] = loc
    start = chosen.get("dtstart") or ""
    m = re.search(r"T(\d{2}):(\d{2})", str(start))
    if m:
        out["time"] = f"{m.group(1)}:{m.group(2)}"
    if chosen.get("dtstart_date"):
        out["date"] = chosen["dtstart_date"]
    if chosen.get("summary"):
        out["summary"] = chosen["summary"]
    if desc:
        out["description"] = desc
    return out


def handle_schedule_lookup(ctx: HandlerContext) -> Dict[str, Any]:
    ctx.tools.call("search", query=ctx.prompt + " exam schedule time location", k=8)
    target_date = date_reference(ctx.prompt, ctx.as_of)
    raw_prompt_tokens = content_tokens(ctx.prompt)
    spec_tokens = []
    for t in raw_prompt_tokens:
        st = stem(t)
        if t in _GENERIC_EVENT_TERMS or st in _GENERIC_EVENT_TERMS or _EXAM_RE.fullmatch(t) or _EXAM_RE.fullmatch(st):
            continue
        spec_tokens.append(st)
    spec_tokens = list(dict.fromkeys(spec_tokens))

    scored: List[Tuple[float, float, Dict[str, Any], Dict[str, Any]]] = []
    for m in ctx.messages:
        if m.get("is_draft") or m.get("is_sent"):
            continue
        atts = ctx.attachments_by_msg.get(m["id"], [])
        att_text = "\n".join(a.get("text") or "" for a in atts)
        att_names = " ".join(a.get("filename") or "" for a in atts)
        text = _msg_text_keep(m) + "\n" + att_names + "\n" + att_text
        text_f = fold(text)
        id_f = fold(_id_text(m))
        exam_hit = bool(_EXAM_RE.search(text_f))
        if not exam_hit:
            continue
        if spec_tokens:
            doc_tokens = set(tokens(text))
            doc_stems = {stem(t) for t in doc_tokens}
            hits = 0
            for st in spec_tokens:
                if st in doc_stems or any(st in dt for dt in doc_stems if len(st) >= 4) or (len(st) >= 4 and st in text_f):
                    hits += 1
            spec_cov = hits / len(spec_tokens)
            if spec_cov < 0.5:
                continue
        else:
            spec_cov = 1.0

        mail_date = _msg_date(m, ctx.as_of)
        # date match
        date_match = 0.0
        events = []
        for a in atts:
            events.extend((a.get("meta") or {}).get("events") or [])
        if target_date is not None:
            text_dates = find_dates_in_text((m.get("subject") or "") + "\n" + (m.get("body") or "") + "\n" + att_text,
                                            default_year=(mail_date.year if mail_date else ctx.as_of.year))
            ics_dates = {ev.get("dtstart_date") for ev in events if ev.get("dtstart_date")}
            if target_date in text_dates or target_date.isoformat() in ics_dates:
                date_match = 1.0
            elif mail_date is not None:
                body_f = fold((m.get("subject") or "") + " " + (m.get("body") or ""))
                if re.search(r"\btomorrow\b|\bmorgen\b", body_f) and mail_date + timedelta(days=1) == target_date:
                    date_match = 0.9
                elif re.search(r"\btoday\b|\bheute\b", body_f) and mail_date == target_date:
                    date_match = 0.9
                elif re.search(r"\byesterday\b|\bgestern\b", body_f) and mail_date - timedelta(days=1) == target_date:
                    date_match = 0.7
                elif target_date == ctx.as_of.date() and mail_date == target_date:
                    date_match = 0.3

        # updated / correction signals
        upd = 0.0
        if re.search(r"\b(updated?|update|aktualisiert|geandert|geaendert|korrigiert|corrected|revision|neu)\b", id_f):
            upd += 1.5
        subj_f = fold(m.get("subject") or "")
        if re.search(r"\b(updated?|update|aktualisiert|geandert|geaendert|anderung|aenderung|changed|changes?|correction|corrected|revised|new (?:room|time|date|location|details)|verschoben|verlegt|achtung|wichtig|important)\b", subj_f):
            upd += 1.0
        body_f = fold(m.get("body") or "")
        if re.search(r"\b(updated?|update|aktualisiert|geandert|geaendert|anderung|aenderung|changed|change|new room|new time|new date|new location|moved|verschoben|verlegt|korrektur|correction|corrected|revised|achtung|please note)\b", body_f):
            upd += 0.8
        upd_ratio = min(1.0, upd / 2.0)

        recency = 0.0
        if mail_date is not None:
            days = (ctx.as_of.date() - mail_date).days
            if 0 <= days <= 14:
                recency = 1.0
            elif 0 <= days <= 60:
                recency = 0.4

        score = 3.0 * spec_cov + 2.0 * date_match + 4.0 * upd_ratio + 1.0 * exam_hit + recency
        scored.append((score, _date_ts(m), m, {"atts": atts, "events": events, "att_text": att_text}))

    if not scored:
        return {
            "intent": "schedule_lookup",
            "answer": "I could not find an email with the schedule and location for that event.",
            "emails": [], "groups": [], "citations": [], "draft": None,
        }

    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    best_score, _, chosen, extra = scored[0]
    atts = extra["atts"]
    events = extra["events"]
    body = chosen.get("body") or ""
    att_text = extra["att_text"]
    ics = _ics_fields(events, target_date)

    # ICS attachment extraction is logged via get_script (drawing tool)
    for a in atts:
        if a.get("kind") == "ics" or (a.get("meta") or {}).get("events"):
            ctx.tools.call("get_script", name=a.get("filename") or "")
            break

    times = _extract_times(body)
    if not times and ics.get("time"):
        times = [ics["time"]]
    if not times:
        times = _extract_times(att_text)
    time_str = times[0] if times else None

    address = _extract_address(body)
    if not address and ics.get("location"):
        address = _extract_address(ics["location"])
    if not address:
        address = _extract_address(att_text)
    room = _extract_room(body)
    ics_location = ics.get("location") or ""
    if not room and ics_location:
        room = _extract_room(ics_location)
    if not room:
        room = _extract_room(att_text)

    event_date = target_date
    if event_date is None and ics.get("date"):
        try:
            event_date = datetime.strptime(ics["date"], "%Y-%m-%d").date()
        except Exception:
            event_date = None
    if event_date is None:
        text_dates = find_dates_in_text((chosen.get("subject") or "") + "\n" + body, default_year=ctx.as_of.year)
        if text_dates:
            event_date = text_dates[0]

    # Date phrase
    if event_date is not None:
        date_phrase = _fmt_date_en(event_date)
        if target_date is not None and event_date == target_date:
            p_fold = fold(ctx.prompt)
            if re.search(r"\btomorrow\b|\bmorgen\b", p_fold) and target_date == (ctx.as_of + timedelta(days=1)).date():
                date_phrase = f"tomorrow ({date_phrase})"
            elif re.search(r"\btoday\b|\bheute\b", p_fold) and target_date == ctx.as_of.date():
                date_phrase = f"today ({date_phrase})"
    else:
        date_phrase = "the scheduled date"

    # Location phrase
    location_parts = []
    if address:
        location_parts.append(address)
    elif ics_location:
        location_parts.append(collapse_ws(ics_location))
    if room and not any(fold(room) in fold(x) for x in location_parts):
        location_parts.append(room)
    location_phrase = ", ".join(location_parts) if location_parts else None

    # Label for the event
    display_spec = []
    for t in raw_prompt_tokens:
        st = stem(t)
        if t in _GENERIC_EVENT_TERMS or st in _GENERIC_EVENT_TERMS or _EXAM_RE.fullmatch(t) or _EXAM_RE.fullmatch(st):
            continue
        display_spec.append(t)
    display_spec = list(dict.fromkeys(display_spec))
    label = (" ".join(display_spec) + " exam").strip() if display_spec else (ics.get("summary") or "exam")

    parts = [f"The {label} is {date_phrase}"]
    if time_str:
        parts.append(f"at {time_str}")
    else:
        parts.append("at a time stated in the email")
    if location_phrase:
        parts.append(f"at {location_phrase}")
    else:
        parts.append("at a location stated in the email")
    answer = " ".join(parts) + "."
    if re.search(r"updated?|aktualisiert|changed|geandert|geaendert|verschoben|correction", fold((chosen.get("id") or "") + " " + (chosen.get("subject") or ""))):
        answer += f" These are the updated details from \"{chosen.get('subject')}\"."

    emails = [brief(chosen, match_score=round(best_score, 2), time=time_str, location=location_phrase)]
    return {
        "intent": "schedule_lookup",
        "answer": answer,
        "emails": emails,
        "groups": [], "citations": [], "draft": None,
    }


# ===========================================================================
# 7) Recurring bill aggregation
# ===========================================================================
_PHONE_RE = re.compile(
    r"\b(phone|phones|telephone|telefon|handy|mobilfunk|mobile|cell|cellular|smartphone|tarif|sim|"
    r"a1|magenta|t-?mobile|vodafone|drei|telekom|o2|orange|swisscom|tele2|lycamobile|spusu|yesss|"
    r"educom|mobiltelefon|handytarif|handyvertrag|handyrechnung|telefonrechnung|mobilfunkrechnung|"
    r"mobilfunkvertrag|handyangebot|handytarife|1und1|congstar|klarmobil|simyo|blau|otelo|salt|sunrise)\b"
)
_PHONE_PHRASE_RE = re.compile(
    r"phone\s+bill|mobile\s+phone(?:\s+bill)?|cell\s+phone|mobile\s+bill|phone\s+contract|"
    r"handy(?:rechnung|vertrag|tarif|angebot)|mobilfunk(?:rechnung|vertrag)|telefonrechnung|"
    r"your\s+phone|mobile\s+plan|phone\s+plan|phone\s+payment|handy\s+payment"
)
_NON_PHONE_BILL_RE = re.compile(
    r"\b(electricity|strom|energie|energy|gas|wasser|water|internet|dsl|rent|miete|"
    r"versicherung|insurance|health|kranken|gehalt|salary|tuition|studienbeitrag|"
    r"credit\s+card|kreditkarte|mortgage|hypothek)\b"
)
_PAYMENT_CONFIRM_RE = re.compile(
    r"payment\s+confirmation|payment\s+received|receipt\s+of\s+(?:your\s+)?payment|"
    r"payment\s+(?:of\s+[^.\n]{0,40}\s+)?(?:has\s+been|was)\s+(?:successfully\s+)?received|"
    r"payment\s+has\s+been\s+received|payment\s+was\s+received|"
    r"(?:we\s+have\s+|we\s+)?received\s+your\s+payment|thank(?:s|\s+you)\s+for\s+your\s+payment|"
    r"payment\s+(?:successful|completed|processed|confirmed|settled)|paid\s+successfully|"
    r"confirm(?:s|ation)?\s+(?:the\s+)?receipt|we\s+confirm\s+receipt|acknowledge\s+receipt|"
    r"payment\s+receipt|receipt\s+for\s+your\s+payment|"
    r"zahlungsbestatigung|zahlungsbestaetigung|zahlung\s+erhalten|zahlungseingang|"
    r"zahlung(?:seingang)?\s+(?:von\s+[^.\n]{0,30}\s+)?(?:ist\s+)?(?:bei\s+uns\s+)?(?:erfolgreich\s+)?(?:eingegangen|verbucht|erhalten)|"
    r"eingang\s+ihrer\s+zahlung|wir\s+bestatigen\s+den\s+eingang|"
    r"vielen\s+dank\s+fur\s+ihre\s+zahlung|danke\s+fur\s+ihre\s+zahlung|"
    r"zahlung\s+erfolgreich|zahlung\s+verbucht|rechnung\s+beglichen|bezahlt|quittung|lastschrift\s+wurde|abbuchung\s+erfolgt"
)
_PAYMENT_BAD_RE = re.compile(r"payment\s+reminder|reminder|overdue|outstanding|past\s+due|final\s+notice|mahnung|zahlungserinnerung|uberfallig|ausstehend|nicht\s+erhalten")


def _infer_month_key(m: Dict[str, Any], as_of: datetime) -> str:
    iso = m.get("date_iso")
    if iso:
        try:
            dt = datetime.fromisoformat(str(iso))
            return f"{dt.year:04d}-{dt.month:02d}"
        except Exception:
            pass
    ts = m.get("date_ts")
    if ts is not None:
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone(as_of.tzinfo)
        return f"{dt.year:04d}-{dt.month:02d}"
    text = (m.get("subject") or "") + "\n" + (m.get("body") or "") + "\n" + _id_text(m)
    ym = month_from_text(text)
    if ym is not None:
        year, month = ym
        if year is None:
            mm = re.search(r"\b(20\d{2})\b", text)
            year = int(mm.group(1)) if mm else as_of.year
        return f"{int(year):04d}-{int(month):02d}"
    mm = re.search(r"(20\d{2})[-_/](0?[1-9]|1[0-2])", m.get("id") or "")
    if mm:
        return f"{int(mm.group(1)):04d}-{int(mm.group(2)):02d}"
    return f"unknown-{m.get('id')}"


def _fmt_month_key(key: str) -> str:
    m = re.match(r"^(\d{4})-(\d{2})$", key or "")
    if not m:
        return key
    y, mo = int(m.group(1)), int(m.group(2))
    if 1 <= mo <= 12:
        return f"{ENGLISH_MONTHS[mo]} {y}"
    return key


def handle_bill_aggregation(ctx: HandlerContext) -> Dict[str, Any]:
    res = ctx.tools.call(
        "run_sql",
        sql="SELECT id, subject, sender, date_iso, date_ts, is_sent, is_draft, newsletter FROM messages "
            "WHERE is_sent = 0 AND is_draft = 0 ORDER BY date_ts, id",
    )
    rows = res.get("rows") or []
    p_fold = fold(ctx.prompt)
    phone_requested = bool(_PHONE_RE.search(p_fold))
    matched: List[Tuple[Dict[str, Any], str]] = []
    loose: List[Tuple[Dict[str, Any], str]] = []
    for r in rows:
        m = ctx.msg_by_id.get(r.get("id"))
        if not m:
            continue
        head_f = fold(" ".join([
            _id_text(m), m.get("subject") or "", m.get("sender") or "",
            m.get("sender_name") or "", m.get("sender_addr") or "",
        ]))
        atts = ctx.attachments_by_msg.get(m["id"], [])
        text_f = fold(" ".join([
            _id_text(m), m.get("subject") or "", m.get("sender") or "",
            m.get("sender_name") or "", m.get("sender_addr") or "", m.get("body") or "",
            *[a.get("filename") or "" for a in atts],
        ]))
        if m.get("newsletter"):
            continue
        confirm_hit = bool(_PAYMENT_CONFIRM_RE.search(text_f))
        bad_hit = bool(_PAYMENT_BAD_RE.search(text_f))
        non_phone_head = bool(_NON_PHONE_BILL_RE.search(head_f))
        if non_phone_head and not _PHONE_RE.search(head_f):
            phone_hit = False
        else:
            phone_hit = bool(_PHONE_RE.search(head_f)) or bool(_PHONE_PHRASE_RE.search(fold(m.get("body") or "")))
        month_key = _infer_month_key(m, ctx.as_of)
        if confirm_hit and not bad_hit:
            if phone_requested and phone_hit:
                matched.append((m, month_key))
            elif not phone_requested:
                matched.append((m, month_key))
            elif phone_hit:
                loose.append((m, month_key))
        elif phone_hit and not confirm_hit and not bad_hit:
            # loose fallback: phone bill mail that mentions payment/invoice without exact confirmation wording
            if re.search(r"\bbill\b|\binvoice\b|\brechnung\b|\bpayment\b|\bzahlung\b|\bpaid\b|\bbezahlt\b", text_f):
                loose.append((m, month_key))
    if not matched and loose:
        matched = loose

    def _month_sort_key(item):
        m, mk = item
        return (mk, _date_ts(m))

    matched.sort(key=_month_sort_key)
    known_months = sorted({mk for _, mk in matched if not mk.startswith("unknown-")})
    unknown = [mk for _, mk in matched if mk.startswith("unknown-")]
    count = len(known_months) + len(unknown)

    groups = []
    if matched:
        label = "Phone bill payment confirmations" if phone_requested else "Bill payment confirmations"
        groups.append({
            "key": "phone_bill_payments" if phone_requested else "bill_payments",
            "label": label,
            "count": count,
            "email_count": len(matched),
            "months": known_months,
            "email_ids": [m["id"] for m, _ in matched],
        })

    emails = [brief(m, month=mk) for m, mk in matched]
    if matched:
        month_text = ", ".join(_fmt_month_key(k) for k in known_months) if known_months else "the archived months"
        answer = (
            f"You paid your phone bill in {count} month{'s' if count != 1 else ''}: {month_text}. "
            f"I grouped {len(matched)} payment confirmation email{'s' if len(matched) != 1 else ''}."
        ) if phone_requested else (
            f"You paid your bill in {count} month{'s' if count != 1 else ''}: {month_text}. "
            f"I grouped {len(matched)} payment confirmation email{'s' if len(matched) != 1 else ''}."
        )
    else:
        answer = "I could not find any phone bill payment confirmations in the archive." if phone_requested else "I could not find any bill payment confirmations in the archive."
    return {"intent": "bill_aggregation", "answer": answer, "emails": emails, "groups": groups, "citations": [], "draft": None}


# ===========================================================================
# 8) Contract / policy QA with verbatim citation
# ===========================================================================
_NEGATION_PATTERNS = [
    r"\bnicht\b.{0,90}\bversichert\b", r"\bnicht\b.{0,90}\bgedeckt\b",
    r"\bkein(?:e|en|em|er)?\b.{0,90}\b(?:versichert|gedeckt|deckung|ersatz|schutz|leistung)\b",
    r"\bausgeschlossen\b", r"\bunversichert\b", r"\bnicht\s+ubernommen\b",
    r"\bnicht\s+erstattet\b", r"\bgilt\s+nicht\b", r"\bohne\s+deckung\b",
    r"\bnot\s+covered\b", r"\bdoes\s+not\s+cover\b", r"\bnot\s+insured\b",
    r"\bexcluded\b", r"\bexclusion\b", r"\bno\s+coverage\b",
]
_POSITIVE_PATTERNS = [
    r"\bversichert\b", r"\bgedeckt\b", r"\bversicherungsschutz\b", r"\bdeckung\b",
    r"\bcovered\b", r"\bcoverage\b", r"\bersetzt\b", r"\bubernimmt\b",
]


def _concept_terms_for_text(text: str) -> List[str]:
    return bilingual_expansion(text, max_terms=60).split()


def _quote_candidates(text: str) -> List[str]:
    cands: List[str] = []
    seen = set()
    lines = (text or "").replace("\r\n", "\n").split("\n")
    norm_lines = [collapse_ws(ln) for ln in lines]
    for ln in norm_lines:
        if not ln:
            continue
        for piece in [ln] + [collapse_ws(s) for s in sentences(ln)]:
            if piece and len(piece) >= 12 and piece not in seen:
                seen.add(piece)
                cands.append(piece)
    # Paragraph level (blank-line separated) and sentences across wrapped lines
    for para in re.split(r"\n\s*\n", text or ""):
        p = collapse_ws(para)
        if not p:
            continue
        if len(p) <= 600 and p not in seen:
            seen.add(p)
            cands.append(p)
        for s in sentences(p):
            s = collapse_ws(s)
            if s and len(s) >= 12 and len(s) <= 600 and s not in seen:
                seen.add(s)
                cands.append(s)
    return cands


def _choose_quote(text: str, focus_tokens: List[str], focus_concepts: Set[str], all_concepts: Set[str]) -> Tuple[str, float, Dict[str, Any]]:
    focus_terms = set(_concept_terms_for_text(" ".join(focus_tokens))) | set(focus_tokens)
    focus_terms = {t for t in focus_terms if len(t) >= 3}
    best = None
    for cand in _quote_candidates(text):
        cand_f = fold(cand)
        c_concepts = _concepts_in(cand)
        c_tokens = tokens(cand)
        c_stems = {stem(t) for t in c_tokens}
        focus_hit = len(focus_concepts & c_concepts)
        term_hits = 0
        for t in focus_tokens:
            if t and (t in cand_f or stem(t) in c_stems):
                term_hits += 1
        concept_term_hits = sum(1 for term in focus_terms if term in cand_f)
        if focus_hit == 0 and term_hits == 0 and concept_term_hits == 0:
            continue
        goal_hit = len((all_concepts - focus_concepts) & c_concepts)
        rare_bonus = sum(1.0 for t in focus_tokens if len(t) >= 5 and t in cand_f)
        statement_bonus = 1.0 if re.search(r"versichert|gedeckt|covered|ausgeschlossen|deckung|ersatz|excluded|not covered|haftung", cand_f) else 0.0
        score = 3.0 * focus_hit + 2.0 * term_hits + 1.0 * min(concept_term_hits, 6) * 0.5 + 0.3 * goal_hit + rare_bonus + statement_bonus
        if len(cand) > 450:
            score -= 1.5
        if len(cand) < 25:
            score -= 0.5
        # Prefer quotes that are complete sentences
        if re.search(r"[.!?]$", cand):
            score += 0.4
        info = {"focus_hit": focus_hit, "term_hits": term_hits, "concept_term_hits": concept_term_hits}
        if best is None or score > best[1] + 1e-9 or (abs(score - best[1]) < 1e-9 and len(cand) < len(best[0])):
            best = (cand, score, info)
    if best is None:
        # last resort: first meaningful sentence
        cands = _quote_candidates(text)
        if cands:
            return cands[0], 0.0, {"focus_hit": 0, "term_hits": 0, "concept_term_hits": 0}
        return (collapse_ws(text)[:300], 0.0, {"focus_hit": 0, "term_hits": 0, "concept_term_hits": 0})
    return best


def handle_contract_qa(ctx: HandlerContext) -> Dict[str, Any]:
    p_fold = fold(ctx.prompt)
    query = ctx.prompt + " " + bilingual_expansion(ctx.prompt)
    search_res = ctx.tools.call("search", query=query, k=15)
    search_att_candidates = [c for c in search_res.get("candidates", []) if c.get("source_type") == "attachment"]

    generic = {
        "quote", "exact", "text", "verbatim", "wortlaut", "genauen", "genaue", "does", "do",
        "cover", "covers", "covered", "insurance", "contract", "policy", "versicherung",
        "vertrag", "police", "tell", "question", "answer", "aquarium", "water", "damage",
        "wasser", "schaden", "deckung", "versichert",
    }
    all_prompt_tokens = content_tokens(ctx.prompt)
    focus_tokens = []
    for t in all_prompt_tokens:
        if t in {"quote", "exact", "text", "verbatim", "wortlaut", "genauen", "genaue", "does", "me", "my", "please", "tell"}:
            continue
        if t not in ("insurance", "contract", "cover", "covers", "covered", "policy", "versicherung", "vertrag"):
            focus_tokens.append(t)
    focus_tokens = list(dict.fromkeys(focus_tokens))
    focus_concepts = set()
    for t in focus_tokens:
        focus_concepts.update(concepts_for_token(t))
    all_concepts = _concepts_in(ctx.prompt)

    # Score every indexed attachment directly (robust against retrieval rank order)
    att_scores = []
    for att in ctx.attachments:
        text = att.get("text") or ""
        if not text.strip():
            continue
        text_f = fold(text)
        terms = set(_concept_terms_for_text(" ".join(focus_tokens)))
        matched_terms = {term for term in terms if len(term) >= 3 and term in text_f}
        cset = _concepts_in(text)
        focus_hit = len(focus_concepts & cset)
        score = 2.0 * focus_hit + len(matched_terms)
        # filename hints
        fn_f = fold(att.get("filename") or "")
        if re.search(r"hausrat|versicherung|insurance|policy|police|contract|vertrag|bedingungen", fn_f):
            score += 0.5
        if focus_hit > 0 or (not focus_tokens and matched_terms):
            att_scores.append((score, len(text), att))
    # Blend with retrieval attachment candidates
    ret_scores = {}
    for c in search_att_candidates:
        key = (c.get("attachment") or "", c.get("attachment_id"))
        ret_scores[key] = max(ret_scores.get(key, 0.0), float(c.get("score", 0.0)))
    att_scores.sort(key=lambda t: (t[0] + 0.5 * ret_scores.get((t[2].get("filename"), t[2].get("id")), 0.0), t[1]), reverse=True)
    if not att_scores and search_att_candidates:
        # fall back to retrieval attachment candidate
        name = search_att_candidates[0].get("attachment")
        if name:
            for att in ctx.store.attachments_by_name(name):
                att_scores.append((1.0, len(att.get("text") or ""), att))
    if not att_scores:
        # last resort: any attachment
        for att in ctx.attachments:
            if (att.get("text") or "").strip():
                att_scores.append((0.9, len(att.get("text") or ""), att))
    if not att_scores:
        return {
            "intent": "contract_qa",
            "answer": "No contract or policy attachment with extractable text was found in the archive.",
            "emails": [], "groups": [], "citations": [], "draft": None,
        }

    att_scores.sort(key=lambda t: (t[0] + 0.5 * ret_scores.get((t[2].get("filename"), t[2].get("id")), 0.0), t[1]), reverse=True)
    chosen_att = att_scores[0][2]
    filename = chosen_att.get("filename") or ""
    script = ctx.tools.call("get_script", name=filename)
    text = script.get("text") if isinstance(script, dict) and script.get("text") else (chosen_att.get("text") or "")
    pages = script.get("pages") if isinstance(script, dict) else None
    if not pages:
        pages = (chosen_att.get("meta") or {}).get("pages")

    quote, q_score, q_info = _choose_quote(text, focus_tokens, focus_concepts, all_concepts)
    quote = collapse_ws(quote)

    # Locate page
    page_no = None
    if pages:
        qf = fold(quote[:60])
        for i, ptxt in enumerate(pages):
            if qf and qf in fold(ptxt):
                page_no = i + 1
                break
        if page_no is None:
            for i, ptxt in enumerate(pages):
                if any(t in fold(ptxt) for t in focus_tokens if len(t) >= 4):
                    page_no = i + 1
                    break

    # Coverage determination using verbatim quote + surrounding context
    quote_f = fold(quote)
    text_f_full = fold(text)
    pos = text_f_full.find(quote_f[:80]) if quote_f else -1
    prev_context = ""
    if pos > 0:
        prev_context = text_f_full[max(0, pos - 320):pos]
    neg_quote = any(re.search(p, quote_f) for p in _NEGATION_PATTERNS)
    pos_quote = any(re.search(p, quote_f) for p in _POSITIVE_PATTERNS)
    neg_prev = bool(re.search(
        r"(nicht\s+versichert\s+sind|nicht\s+versichert|nicht\s+gedeckt|ausgeschlossen|ausschluss|ausschlüsse|"
        r"not\s+covered|does\s+not\s+cover|excluded|exclusion|no\s+coverage|ohne\s+deckung|gilt\s+nicht)",
        prev_context[-220:],
    ))
    if neg_quote:
        covered: Optional[bool] = False
    elif pos_quote:
        covered = True
    elif neg_prev and not re.search(r"\bversichert\s+sind\b.{0,160}$", prev_context[-220:]):
        covered = False
    elif neg_prev:
        covered = False
    else:
        covered = None

    citation = {
        "attachment": filename,
        "quote": quote,
        "message_id": chosen_att.get("message_id"),
        "page": page_no,
        "kind": "verbatim_contract_quote",
        "score": round(float(q_score), 3),
    }
    citations = [citation]

    # Best retrieval chunk id for traceability
    chunk_id = None
    for c in search_att_candidates:
        if c.get("attachment") == filename:
            chunk_id = c.get("chunk_id")
            break
    if chunk_id is not None:
        citation["chunk_id"] = chunk_id

    if covered is False:
        answer = (
            f"No. According to {filename}, that damage is not covered by the insurance contract. "
            f"The contract states verbatim: \"{quote}\""
        )
    elif covered is True:
        answer = (
            f"Yes. According to {filename}, that damage is covered by the insurance contract. "
            f"The contract states verbatim: \"{quote}\""
        )
    else:
        answer = f"According to {filename}, the contract states verbatim: \"{quote}\""

    emails = []
    if chosen_att.get("message_id"):
        parent = ctx.msg_by_id.get(chosen_att["message_id"])
        if parent:
            emails.append(brief(parent, role="attachment_source", attachment=filename))

    return {
        "intent": "contract_qa",
        "answer": answer,
        "emails": emails,
        "groups": [],
        "citations": citations,
        "draft": None,
    }


# ===========================================================================
# Generic fallback + dispatcher
# ===========================================================================
DEFAULT_MIN_RELEVANCE = 0.20
DEFAULT_MIN_COVERAGE = 0.60


def _env_unit_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except Exception:
        return default
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def _relevance_settings():
    return (
        _env_unit_float("SHALLOWMAIL_MIN_RELEVANCE", DEFAULT_MIN_RELEVANCE),
        _env_unit_float("SHALLOWMAIL_MIN_COVERAGE", DEFAULT_MIN_COVERAGE),
    )


def _query_coverage_terms(prompt: str):
    """Meaningful query terms: (stem, concept set, raw token), deduped by stem."""
    terms = []
    seen = set()
    for t in content_tokens(prompt):
        st = stem(t)
        if not st or st in seen:
            continue
        seen.add(st)
        terms.append((st, set(concepts_for_token(t)), t))
    return terms


def _candidate_coverage(cand: Dict[str, Any], q_terms) -> Tuple[float, List[str]]:
    """Fraction of meaningful query terms grounded in the candidate (direct stem or DE/EN concept)."""
    if not q_terms:
        return 0.0, []
    text = " ".join([
        cand.get("sender") or "",
        cand.get("subject") or "",
        cand.get("attachment") or "",
        cand.get("text") or "",
    ])
    doc_tokens = tokens(text)
    doc_stems = {stem(t) for t in doc_tokens}
    doc_concepts = set()
    for t in doc_tokens:
        doc_concepts.update(concepts_for_token(t))
    matched: List[str] = []
    for st, concepts, raw in q_terms:
        hit = st in doc_stems
        if not hit and concepts and (concepts & doc_concepts):
            hit = True
        if hit:
            matched.append(raw)
    return len(matched) / len(q_terms), matched


def _filter_relevant_candidates(cands: List[Dict[str, Any]], q_terms, min_score: float, min_coverage: float) -> List[Dict[str, Any]]:
    """Keep candidates passing both the reranker relevance cutoff and query-term coverage."""
    if not q_terms:
        return []
    kept = []
    for c in cands:
        try:
            score = float(c.get("score") or 0.0)
        except Exception:
            score = 0.0
        coverage, matched = _candidate_coverage(c, q_terms)
        if score >= min_score and coverage >= min_coverage:
            c = dict(c)
            c["_coverage"] = round(coverage, 3)
            c["_matched_terms"] = matched
            kept.append(c)
    return kept


def handle_generic(ctx: HandlerContext) -> Dict[str, Any]:
    query = ctx.prompt + " " + bilingual_expansion(ctx.prompt)
    res = ctx.tools.call("search", query=query, k=10, full=True)
    cands = res.get("candidates", [])
    min_score, min_coverage = _relevance_settings()
    q_terms = _query_coverage_terms(ctx.prompt)
    relevant = _filter_relevant_candidates(cands, q_terms, min_score, min_coverage)
    relevance_info = {
        "min_score": min_score,
        "min_coverage": min_coverage,
        "query_terms": [raw for _, _, raw in q_terms],
        "candidates_considered": len(cands),
        "candidates_kept": len(relevant),
    }
    seen = set()
    emails = []
    for c in relevant:
        if c.get("source_type") == "email" and c.get("message_id") and c["message_id"] not in seen:
            m = ctx.msg_by_id.get(c["message_id"])
            if m:
                seen.add(c["message_id"])
                emails.append(brief(m, score=c.get("score"), coverage=c.get("_coverage")))
        if len(emails) >= 5:
            break
    citations = []
    for c in relevant:
        if c.get("source_type") == "attachment" and c.get("attachment"):
            citations.append({
                "attachment": c.get("attachment"),
                "quote": snippet(c.get("text") or "", 280),
                "message_id": c.get("message_id"),
                "page": None,
                "kind": "retrieval_snippet",
                "score": c.get("score"),
                "coverage": c.get("_coverage"),
            })
        if len(citations) >= 2:
            break
    if emails:
        top = emails[0]
        answer = f'I found {len(emails)} relevant email(s). The most relevant is "{top["subject"]}" from {top["from"]}: {top["snippet"]}'
        if citations:
            answer += f' Related document "{citations[0]["attachment"]}": "{citations[0]["quote"]}"'
    elif citations:
        answer = f'From "{citations[0]["attachment"]}": "{citations[0]["quote"]}"'
    else:
        answer = (
            "I could not find anything in the archive that is relevant enough to answer your request. "
            "Try rephrasing with names, dates, or keywords that appear in your emails."
        )
    return {
        "intent": "generic",
        "answer": answer,
        "emails": emails,
        "groups": [],
        "citations": citations,
        "draft": None,
        "relevance": relevance_info,
    }


HANDLERS = {
    "job_tracking": handle_job_tracking,
    "seminar_link": handle_seminar_link,
    "newsletter_triage": handle_newsletter_triage,
    "reply_status": handle_reply_status,
    "drafting": handle_drafting,
    "schedule_lookup": handle_schedule_lookup,
    "bill_aggregation": handle_bill_aggregation,
    "contract_qa": handle_contract_qa,
    "generic": handle_generic,
}
