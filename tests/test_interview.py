"""The interview room follows the candidate and stays finite."""

from __future__ import annotations

from fastapi.testclient import TestClient

from ava_voice.interview.conductor import InterviewRoom
from ava_voice.interview.router import room
from ava_voice.main import create_app

RICH = (
    "من سه سال روی سامانه‌های داخلی شرکت کار می‌کنم و هر هفته خروجی را "
    "با همکارها بررسی و مستند می‌کنم تا تصمیم محصول روشن بماند."
)


def test_short_answer_does_not_advance_and_rich_answer_is_quoted() -> None:
    box = InterviewRoom()
    session, opening = box.open("نگار")
    assert "نگار" in opening.text
    assert "بپرید" not in opening.text
    assert "نمی‌آیم" not in opening.text
    assert "مکث" in opening.text
    assert opening.stance == "cheerful"
    assert opening.stage == 0

    missed = box.answer(session.id, "سلام")
    assert missed.stage == 0
    assert "کامل" in missed.text

    worried = box.answer(session.id, "نگرانم که نتوانم تجربهٔ سه ساله‌ام را درست جمع کنم")
    assert worried.stance == "empathic"
    assert "نگران نباشید" in worried.text
    assert worried.stage == 0

    quoted = box.answer(session.id, "روی بازیابی سند کار کردم و تأخیر را به ۲۰۰ میلی‌ثانیه رساندم")
    assert "۲۰۰" in quoted.text or "بازیابی" in quoted.text
    assert "تکه‌کردن" in quoted.text
    assert quoted.stage == 0


def test_interruption_and_candidate_question_do_not_score() -> None:
    box = InterviewRoom()
    session, _ = box.open("نگار")
    held = box.answer(session.id, "حرفم تموم نشده بود، بذار بگم")
    assert held.stage == 0
    assert "ادامه بدهید" in held.text
    assert "intro" not in (session.ratings)

    asked = box.answer(session.id, "نتیجه کی می‌آید و استخدام می‌کنید؟")
    assert asked.stage == 0
    assert "انسان" in asked.text
    assert session.ratings == {}


def test_interview_reaches_a_closing_summary() -> None:
    box = InterviewRoom()
    session, _ = box.open("")
    spoken = None
    for _ in range(12):
        spoken = box.answer(session.id, RICH)
        if spoken.done:
            break
    assert spoken is not None and spoken.done
    assert spoken.scores is not None
    assert "انسان" in spoken.text
    again = box.answer(session.id, RICH)
    assert again.done


def test_studio_api_and_page(monkeypatch) -> None:
    monkeypatch.setattr(
        "ava_voice.interview.voice.synthesize",
        lambda text, stance: b"RIFFfake",
    )
    room.reset()
    with TestClient(create_app()) as client:
        page = client.get("/studio/")
        assert page.status_code == 200
        assert "مصاحبه" in page.text
        assert "micro1" not in page.text.lower()
        home = client.get("/", follow_redirects=False)
        assert home.status_code in (302, 307)
        assert home.headers["location"].endswith("/studio/")

        started = client.post("/api/interview/session", json={"name": "سارا"})
        assert started.status_code == 200
        body = started.json()
        assert body["audio_url"].startswith("/api/interview/audio/")
        assert body["stance_label"]
        clip = client.get(body["audio_url"])
        assert clip.status_code == 200
        assert clip.content == b"RIFFfake"

        nxt = client.post(
            f"/api/interview/session/{body['session_id']}/turn",
            json={"text": RICH},
        )
        assert nxt.status_code == 200
        assert "ساله" in nxt.json()["text"] or "سامانه" in nxt.json()["text"]
        missing = client.post("/api/interview/session/nope/turn", json={"text": RICH})
        assert missing.status_code == 404
