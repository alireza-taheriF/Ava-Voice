"""HTTP API and the interview page."""

from __future__ import annotations

import asyncio
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ava_voice.interview.conductor import EMOTION_LABELS, STANCE_LABELS, InterviewRoom

router = APIRouter(prefix="/api/interview", tags=["interview"])
STATIC_DIR = Path(__file__).resolve().parent / "static"
room = InterviewRoom()

_audio: dict[str, bytes] = {}
_audio_order: list[str] = []
_audio_lock = threading.Lock()
_MAX_CLIPS = 48


class StartIn(BaseModel):
    name: str = Field(default="", max_length=40)


class TurnIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def _store(wav: bytes) -> str:
    clip_id = uuid.uuid4().hex
    with _audio_lock:
        _audio[clip_id] = wav
        _audio_order.append(clip_id)
        while len(_audio_order) > _MAX_CLIPS:
            old = _audio_order.pop(0)
            _audio.pop(old, None)
    return clip_id


def _payload(session_id: str, spoken, audio_url: str) -> dict:
    return {
        "session_id": session_id,
        "text": spoken.text,
        "stance": spoken.stance,
        "stance_label": STANCE_LABELS.get(spoken.stance, spoken.stance),
        "candidate_emotion": spoken.candidate_emotion,
        "candidate_emotion_label": EMOTION_LABELS.get(spoken.candidate_emotion or "", ""),
        "stage": spoken.stage,
        "stage_label": spoken.stage_label,
        "done": spoken.done,
        "audio_url": audio_url,
        "scores": spoken.scores,
        "role": "مهندس هوش مصنوعی",
    }


async def _speak(text: str, stance: str) -> str:
    from ava_voice.interview.voice import synthesize

    wav = await asyncio.to_thread(synthesize, text, stance)
    return f"/api/interview/audio/{_store(wav)}"


@router.get("/ready")
async def ready() -> dict:
    """Load the voice so the first question is not waiting on model startup."""
    from ava_voice.interview.voice import get_voice

    try:
        voice = await asyncio.to_thread(get_voice)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="مدل صدا در دسترس نیست.") from exc
    return {"ready": True, "sample_rate": voice.sample_rate}


@router.post("/session")
async def start(body: StartIn) -> dict:
    _session, spoken = room.open(body.name)
    audio_url = await _speak(spoken.text, spoken.stance)
    return _payload(_session.id, spoken, audio_url)


@router.post("/session/{session_id}/turn")
async def turn(session_id: str, body: TurnIn) -> dict:
    session = room.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="این مصاحبه پیدا نشد.")
    async with _turn_lock(session_id):
        try:
            spoken = room.answer(session_id, body.text)
        except KeyError:
            raise HTTPException(status_code=404, detail="این مصاحبه پیدا نشد.") from None
        audio_url = await _speak(spoken.text, spoken.stance)
    return _payload(session_id, spoken, audio_url)


@router.get("/audio/{clip_id}")
async def audio(clip_id: str) -> Response:
    if not clip_id.isalnum():
        raise HTTPException(status_code=404, detail="صدا پیدا نشد.")
    with _audio_lock:
        wav = _audio.get(clip_id)
    if wav is None:
        raise HTTPException(status_code=404, detail="صدا پیدا نشد.")
    return Response(content=wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})


_locks: dict[str, asyncio.Lock] = {}
_locks_guard = threading.Lock()


def _turn_lock(session_id: str) -> asyncio.Lock:
    with _locks_guard:
        lock = _locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            _locks[session_id] = lock
        return lock
