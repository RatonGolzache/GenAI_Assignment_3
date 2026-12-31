"""Build the mini_archive test fixture used by tests/test_shallowmail.py.

The starter repository shipped tests/fixtures/ empty (missing mini_archive),
so this script deterministically recreates a small, self-contained Maildir-like
archive that exercises all eight test scenarios. Run:

    python scripts/build_mini_archive.py

Only the Python standard library is used (the PDF is written as a simple
WinAnsi-encoded Helvetica PDF so it is readable by every PDF extractor).
"""
from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "tests" / "fixtures" / "mini_archive"
USER_NAME = "Alex Nagy"
USER_EMAIL = "alex.nagy@univie.ac.at"
TZ_CET = timezone(timedelta(hours=1))
TZ_CEST = timezone(timedelta(hours=2))


def dt(y, mo, d, h=9, mi=0, summer=False):
    return datetime(y, mo, d, h, mi, 0, tzinfo=TZ_CEST if summer else TZ_CET)


# ---------------------------------------------------------------------------
# Minimal single-page PDF (Helvetica / WinAnsiEncoding -> correct umlauts)
# ---------------------------------------------------------------------------
def make_pdf(lines):
    """Create a simple PDF with text lines; cp1252 covered by WinAnsiEncoding."""

    def esc(text: str) -> bytes:
        raw = text.encode("cp1252")
        out = bytearray()
        for b in raw:
            if b in (0x28, 0x29, 0x5C):  # ( ) \
                out += b"\\" + bytes([b])
            elif b < 32 or b > 126:
                out += ("\\%03o" % b).encode("ascii")
            else:
                out.append(b)
        return bytes(out)

    ops = [b"BT /F1 11 Tf"]
    y = 770
    for line in lines:
        if line:
            ops.append(b"1 0 0 1 72 %d Tm (" % y + esc(line) + b") Tj")
        y -= 20
    ops.append(b"ET")
    content = b"\n".join(ops) + b"\n"

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(pdf)
    pdf += b"xref\n0 %d\n" % (len(objects) + 1)
    pdf += b"0000000000 65535 f \n"
    for off in offsets:
        pdf += b"%010d 00000 n \n" % off
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(pdf)


HAUSRAT_PDF = make_pdf([
    "Hausratversicherung 2025 - Versicherungsbedingungen",
    "",
    "§ 1 Versicherte Gefahren",
    "Versichert sind Schäden durch Feuer, Leitungswasser, Sturm und Hagel sowie durch Einbruchdiebstahl.",
    "Versichert sind außerdem Schäden durch bestimmungswidrig austretendes Leitungswasser.",
    "",
    "§ 2 Ausschlüsse",
    "Nicht versichert sind Schäden durch auslaufendes Aquariumwasser.",
    "Nicht versichert sind außerdem Schäden durch unsachgemäße Handhabung oder grobe Fahrlässigkeit.",
    "",
    "§ 3 Obliegenheiten",
    "Der Versicherungsnehmer hat den Schaden unverzüglich zu melden.",
])


def make_mail(sender, to, subject, date, body, *, list_unsubscribe=None, attachments=None):
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to
    msg["Subject"] = subject
    msg["Date"] = format_datetime(date)
    msg["Message-ID"] = f"<{abs(hash((sender, subject, date.isoformat()))) % 10**10}@shallowmail.example>"
    if list_unsubscribe:
        msg["List-Unsubscribe"] = list_unsubscribe
    msg.set_content(body)
    for filename, ctype, data in attachments or []:
        maintype, subtype = ctype.split("/", 1)
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)
    return msg


def write_mail(folder: str, mail_id: str, **kwargs):
    msg = make_mail(**kwargs)
    # deterministic Message-ID based on mail id
    msg.replace_header("Message-ID", f"<{mail_id}@shallowmail.example>")
    target = ARCHIVE / folder / f"{mail_id}.eml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(msg.as_bytes())


def build():
    if ARCHIVE.exists():
        shutil.rmtree(ARCHIVE)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    to_user = f"{USER_NAME} <{USER_EMAIL}>"

    # ---- Test 1: job applications in the last week (relative to 2026-12-30 19:00 +01:00)
    write_mail(
        "inbox", "job_invite_en",
        sender="TechCorp Recruiting <careers@techcorp.example>", to=to_user,
        subject="Interview invitation – Data Analyst position",
        date=dt(2026, 12, 29, 10, 15),
        body=(
            "Dear Alex,\n\n"
            "Thank you for your application for the Data Analyst position at TechCorp. "
            "We were impressed by your profile and would like to invite you to a first interview.\n\n"
            "The interview will take about 45 minutes and can be scheduled in the week of 11 January. "
            "Please let us know your availability.\n\n"
            "Best regards,\nTechCorp Recruiting Team"
        ),
    )
    write_mail(
        "inbox", "job_reject_de",
        sender="Nordwind GmbH Recruiting <recruiting@nordwind.example>", to=to_user,
        subject="Ihre Bewerbung als Softwareentwickler (m/w/d) – Absage",
        date=dt(2026, 12, 28, 14, 30),
        body=(
            "Sehr geehrter Herr Nagy,\n\n"
            "vielen Dank für Ihre Bewerbung als Softwareentwickler und Ihr Interesse an unserem Unternehmen. "
            "Leider müssen wir Ihnen nach Prüfung Ihrer Unterlagen mitteilen, dass wir Ihnen für diese Stelle absagen. "
            "Wir wünschen Ihnen für Ihre weitere Jobsuche alles Gute.\n\n"
            "Mit freundlichen Grüßen\nNordwind GmbH Recruiting"
        ),
    )
    write_mail(
        "inbox", "job_info_req_en",
        sender="Helios Analytics HR <hr@helios-analytics.example>", to=to_user,
        subject="Application for Junior Data Scientist – additional documents required",
        date=dt(2026, 12, 27, 9, 0),
        body=(
            "Dear Alex,\n\n"
            "Thank you for your application for the Junior Data Scientist position. "
            "Before we can proceed with your application, please send us a copy of your transcript of records "
            "and your degree certificate.\n\n"
            "Kind regards,\nHelios Analytics HR"
        ),
    )
    write_mail(
        "inbox", "job_old_2weeks",
        sender="OldCo Software GmbH <careers@oldco.example>", to=to_user,
        subject="Application received – Software Engineer",
        date=dt(2026, 12, 16, 11, 0),
        body=(
            "Dear Alex,\n\n"
            "Thank you for your application for the Software Engineer position. "
            "We have received your application documents and will review them shortly.\n\n"
            "Best regards,\nOldCo Software GmbH Recruiting"
        ),
    )
    write_mail(
        "inbox", "linkedin_newsletter",
        sender="LinkedIn <messages-noreply@linkedin.example>", to=to_user,
        subject="Your weekly job alerts: 25 new jobs for you",
        date=dt(2026, 12, 29, 8, 0),
        list_unsubscribe="<mailto:unsubscribe@linkedin.example>",
        body=(
            "Hi Alex,\n\n"
            "See the latest jobs and career opportunities picked for you this week. "
            "New job alerts are waiting for you.\n\n"
            "Unsubscribe | Manage your email preferences | View in browser"
        ),
    )

    # ---- Test 3: newsletters (promo_a must be before work_digest if included)
    write_mail(
        "inbox", "promo_newsletter_a",
        sender="Daily Deals <deals@shopzone.example>", to=to_user,
        subject="50% OFF Everything – Winter Sale ends tonight!",
        date=dt(2026, 12, 28, 7, 30),
        list_unsubscribe="<https://shopzone.example/unsubscribe>",
        body=(
            "MEGA WINTER SALE!\n\n"
            "Shop now and save up to 70% on fashion, lifestyle and travel deals. "
            "Limited time offer – use your exclusive coupon GUTSCHEIN50 at checkout. "
            "Free shipping on all orders today!\n\n"
            "View in browser | Unsubscribe from this newsletter"
        ),
    )
    write_mail(
        "inbox", "promo_newsletter_b",
        sender="FitLife Offers <newsletter@fitlife.example>", to=to_user,
        subject="Your weekly fitness deals & 30% off",
        date=dt(2026, 12, 24, 12, 0),
        list_unsubscribe="<mailto:unsubscribe@fitlife.example>",
        body=(
            "Hi Alex,\n\n"
            "This week's exclusive fitness deals: 30% Rabatt on gym memberships, "
            "discounts on sportswear and a free recipe guide. Shop now!\n\n"
            "Unsubscribe | Manage preferences"
        ),
    )
    write_mail(
        "inbox", "work_digest_newsletter",
        sender="Business & Technology Digest <digest@businesstechdigest.example>", to=to_user,
        subject="Work Digest: Leadership trends and industry insights",
        date=dt(2026, 12, 29, 6, 45),
        list_unsubscribe="<mailto:unsubscribe@businesstechdigest.example>",
        body=(
            "This week in business and technology: new research on leadership, strategy and data science "
            "in the workplace. Industry analysis and professional reports for executives.\n\n"
            "Unsubscribe | Email preferences"
        ),
    )
    write_mail(
        "inbox", "personal_friend_email",
        sender="Sam Miller <sam.miller@gmail.com>", to=to_user,
        subject="Weekend plans?",
        date=dt(2026, 12, 26, 18, 20),
        body=(
            "Hey Alex,\n\n"
            "Are you free on Saturday? A few of us are going to the Christmas market in the evening. "
            "Would be great if you could join!\n\n"
            "Cheers,\nSam"
        ),
    )

    # ---- Test 2: seminar invitation with full Teams link
    teams_url = "https://teams.microsoft.com/l/meetup-join/19%3ameeting_example%40thread.v2/0"
    write_mail(
        "inbox", "seminar_invite",
        sender="Institute for Data Science <events@datascience.univie.ac.at>", to=to_user,
        subject="Seminar invitation: Causal Inference in Practice",
        date=dt(2026, 12, 25, 11, 0),
        body=(
            "Dear colleagues and students,\n\n"
            "You are cordially invited to our next research seminar \"Causal Inference in Practice\" "
            "by Dr. Lena Bauer. The seminar will take place on 14 January 2027 at 16:00 in Hörsaal 3. "
            "You can also join online via Microsoft Teams.\n\n"
            f"Microsoft Teams link: {teams_url}\n\n"
            "Please register by 10 January if you plan to attend in person.\n\n"
            "Best regards,\nInstitute for Data Science"
        ),
    )

    # ---- Test 4: thesis supervisor email without a reply
    write_mail(
        "inbox", "supervisor_unanswered",
        sender="Prof. Dr. Maria Huber <maria.huber@univie.ac.at>", to=to_user,
        subject="Master's thesis – feedback on chapter 3",
        date=dt(2026, 12, 29, 17, 45),
        body=(
            "Dear Alex,\n\n"
            "I have read the draft of chapter 3 of your Master's thesis and added detailed comments. "
            "Please revise the methodology section and send me the updated version by 9 January.\n\n"
            "Best regards,\nMaria Huber"
        ),
    )

    # ---- Test 6: exam schedule/location (old vs updated email)
    write_mail(
        "inbox", "exam_old",
        sender="Examinations Office <exams@univie.ac.at>", to=to_user,
        subject="Experiment Design exam – room announcement",
        date=dt(2026, 12, 10, 13, 0),
        body=(
            "Dear students,\n\n"
            "The Experiment Design exam will take place on 31 December 2026 at 14:00 "
            "in Hörsaal 1 (NIG, Universitätsstraße 7). Please bring your student ID.\n\n"
            "Best regards,\nExaminations Office"
        ),
    )
    write_mail(
        "inbox", "exam_updated",
        sender="Examinations Office <exams@univie.ac.at>", to=to_user,
        subject="UPDATED: Experiment Design exam – new time and room",
        date=dt(2026, 12, 29, 15, 0),
        body=(
            "Dear students,\n\n"
            "Please note the updated details for the Experiment Design exam tomorrow, 31 December 2026: "
            "the exam starts at 09:00 and will take place at Währinger Straße 29, Hörsaal 6. "
            "This replaces the earlier announcement.\n\n"
            "Best regards,\nExaminations Office"
        ),
    )

    # ---- Test 7: six monthly phone bill payment confirmations + electricity distractor
    months = [
        (7, "July", dt(2026, 7, 5, 9, 0, summer=True)),
        (8, "August", dt(2026, 8, 5, 9, 0, summer=True)),
        (9, "September", dt(2026, 9, 5, 9, 0, summer=True)),
        (10, "October", dt(2026, 10, 5, 9, 0)),
        (11, "November", dt(2026, 11, 5, 9, 0)),
        (12, "December", dt(2026, 12, 5, 9, 0)),
    ]
    for num, name, date in months:
        write_mail(
            "inbox", f"phone_bill_2026_{num:02d}",
            sender="A1 Telekom Austria <billing@a1telekom.example>", to=to_user,
            subject=f"Payment confirmation – your phone bill ({name} 2026)",
            date=date,
            body=(
                "Dear Mr. Nagy,\n\n"
                f"Thank you for your payment of EUR 29.90 for your A1 mobile phone bill for {name} 2026. "
                "Your payment has been received and your account is up to date.\n\n"
                "Best regards,\nA1 Telekom Austria Billing"
            ),
        )
    write_mail(
        "inbox", "electricity_bill_2026_11",
        sender="Wien Energie <billing@wienenergie.example>", to=to_user,
        subject="Payment confirmation – your electricity bill (November 2026)",
        date=dt(2026, 11, 5, 10, 0),
        body=(
            "Dear Mr. Nagy,\n\n"
            "Thank you for your payment of EUR 85.00 for your electricity bill for November 2026. "
            "Your payment has been received.\n\n"
            "Best regards,\nWien Energie"
        ),
    )

    # ---- Test 8: insurance contract as PDF attachment
    write_mail(
        "inbox", "insurance_policy",
        sender="Hausrat Versicherung AG <service@hausrat-versicherung.example>", to=to_user,
        subject="Your household insurance policy hausrat_2025.pdf",
        date=dt(2026, 11, 12, 10, 0),
        body=(
            "Dear Mr. Nagy,\n\n"
            "Please find attached your household insurance contract hausrat_2025.pdf for the year 2025. "
            "The policy documents set out the covered risks and exclusions in detail.\n\n"
            "Best regards,\nHausrat Versicherung AG"
        ),
        attachments=[("hausrat_2025.pdf", "application/pdf", HAUSRAT_PDF)],
    )

    # ---- Sent folder: establishes the user's identity and writing style
    write_mail(
        "sent", "sent_application_docs",
        sender=f"{USER_NAME} <{USER_EMAIL}>",
        to="Helios Analytics HR <hr@helios-analytics.example>",
        subject="Re: Application for Junior Data Scientist – additional documents required",
        date=dt(2026, 12, 27, 12, 30),
        body=(
            "Dear Helios Analytics HR Team,\n\n"
            "Thank you for your email. I have attached my transcript and degree certificate as requested.\n\n"
            "Best regards,\nAlex Nagy"
        ),
    )

    print(f"Created mini archive at {ARCHIVE} with {len(list(ARCHIVE.rglob('*.eml')))} emails")


if __name__ == "__main__":
    build()
