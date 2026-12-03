"""Conversational delivery for the interview room.

The stock voice reads slowly and flat. Ava's own measurements put a natural
conversational pace at about speed 1.2 and +2 semitones; here the interviewer
sits a little livelier than that, with emotion intensity above 1 so joy,
worry and curiosity actually move pitch, tempo and melody. The emotion layer
still runs inside :class:`~ava_voice.tts.expressive.ExpressiveVoice`: each
sentence is planned, then the named stance is blended on top.
"""

from __future__ import annotations

import io
import threading
import wave

# Chosen so the interviewer is clearly faster and more expressive than the
# default reading voice, while staying inside the ranges PSOLA handles cleanly.
SPEED = 1.34
PITCH_SEMITONES = 2.6
INTENSITY = 1.45

_lock = threading.Lock()
_voice = None


def get_voice():
    """Load the expressive voice once. The first call downloads nothing; models must already be cached."""
    global _voice
    if _voice is None:
        from ava_voice.tts.expressive import ExpressiveVoice

        _voice = ExpressiveVoice(
            intensity=INTENSITY,
            breaths=True,
            speed=SPEED,
            pitch_semitones=PITCH_SEMITONES,
            default_stance="warm",
            max_pause_ms=100.0,
        )
    return _voice


def synthesize(text: str, stance: str) -> bytes:
    """Render ``text`` with ``stance`` and return a 16-bit mono WAV."""
    import numpy as np

    with _lock:
        voice = get_voice()
        wav = voice.render(text, leading_breath=False, stance=stance)
        pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        sample_rate = voice.sample_rate
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return buf.getvalue()
