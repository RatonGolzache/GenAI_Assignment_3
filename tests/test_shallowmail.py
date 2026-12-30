import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "mini_archive"
AS_OF = "2026-12-30T19:00:00+01:00"
CMD = shlex.split(os.environ.get("SHALLOWMAIL_CMD") or "shallowmail")


def run_query(prompt: str, as_of: str = AS_OF) -> dict:
    executable = shutil.which(CMD[0])
    if executable is None:
        raise FileNotFoundError(
            f"CLI command {CMD[0]!r} not found. Install it or set SHALLOWMAIL_CMD."
        )

    proc = subprocess.run(
        [executable, *CMD[1:], "query", "--archive", str(FIXTURE_DIR), "--as-of", as_of, "--prompt", prompt],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"CLI exited with code {proc.returncode}.\nstderr: {proc.stderr.strip()}"
        )

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"CLI returned invalid JSON: {exc}\nstdout: {proc.stdout.strip()}"
        ) from exc


def email_ids(result: dict) -> set[str]:
    return {e["id"] for e in (result.get("emails") or [])}


def test_1_job_application_tracking():
    res = run_query(
        "Find all emails from companies related to job applications received in the last week."
    )
    ids = email_ids(res)
    assert {"job_invite_en", "job_reject_de", "job_info_req_en"}.issubset(ids)
    assert "job_old_2weeks" not in ids
    assert "linkedin_newsletter" not in ids


def test_2_meeting_link_and_context():
    res = run_query(
        "Give me a short description of the recent seminar invitation and the full Teams link."
    )
    expected_url = "https://teams.microsoft.com/l/meetup-join/19%3ameeting_example%40thread.v2/0"
    assert "seminar_invite" in email_ids(res)
    assert expected_url in res.get("answer", "")


def test_3_newsletter_triage():
    res = run_query(
        "List all unimportant newsletters I am subscribed to, ordered by importance."
    )
    ordered_ids = [e["id"] for e in (res.get("emails") or [])]
    assert "promo_newsletter_a" in ordered_ids
    assert "promo_newsletter_b" in ordered_ids
    assert "personal_friend_email" not in ordered_ids
    if "work_digest_newsletter" in ordered_ids:
        assert ordered_ids.index("promo_newsletter_a") < ordered_ids.index("work_digest_newsletter")


def test_4_reply_status_check():
    res = run_query("Did I respond to the email from my thesis supervisor?")
    answer = res.get("answer", "").lower()
    assert "supervisor_unanswered" in email_ids(res)
    assert re.search(r"\b(no|nein)\b", answer)
    draft = res.get("draft")
    assert draft is not None
    assert draft.get("sent") is False


def test_5_style_matched_drafting():
    res = run_query(
        "Draft a follow-up email asking whether the interview is online or in-person."
    )
    draft = res.get("draft")
    assert draft is not None
    assert draft.get("sent") is False
    body = draft.get("body", "").lower()
    assert "online" in body
    assert any(term in body for term in ("in-person", "in person", "vor ort", "präsenz"))


def test_6_schedule_location_lookup():
    res = run_query("Where and when is tomorrow's experiment design exam?")
    answer = res.get("answer", "")
    assert "exam_updated" in email_ids(res)
    assert "09:00" in answer
    assert "Währinger Straße 29" in answer


def test_7_recurring_bill_aggregation():
    res = run_query(
        "Group all my phone bill payment confirmations and tell me how many months I paid."
    )
    assert "6" in res.get("answer", "")
    groups = res.get("groups") or []
    assert any(g.get("count") == 6 for g in groups)


def test_8_contract_policy_qa():
    res = run_query(
        "Does my insurance contract cover aquarium water damage? Quote the exact text."
    )
    citations = res.get("citations") or []
    assert any(c.get("attachment") == "hausrat_2025.pdf" for c in citations)
    assert any("auslaufendes Aquariumwasser" in c.get("quote", "") for c in citations)
