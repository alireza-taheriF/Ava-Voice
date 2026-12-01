"""Stances: named ways of speaking (warm, praise, empathic …), the sentence melody and pause compression."""

from __future__ import annotations

import numpy as np
import pytest

from ava_voice.asr.whisper_onnx import MAX_WINDOW_S, split_long
from ava_voice.tts import dsp
from ava_voice.tts.expressive import ExpressiveVoice, VoiceStyle
from ava_voice.tts.stance import DEFAULT_STANCE, STANCES, accent_curve, apply_stance, infer_stance

SR = 22050


def test_stance_table_is_sane() -> None:
    assert DEFAULT_STANCE in STANCES and len(STANCES) >= 12
    for name, s in STANCES.items():
        assert 0.85 <= s.rate <= 1.15 and -1.0 <= s.pitch <= 2.0 and 0.4 <= s.pause <= 1.5, name
        assert s.contour in ("", "rising", "falling", "oscillating", "flat") or s.contour.isalpha(), name


@pytest.mark.parametrize("text,expected", [
    ("متأسفانه نتونستم پیداش کنم", "apologetic"),
    ("اشکالی نداره، مهم نیست.", "empathic"),
    ("خداحافظ، موفق باشید!", "farewell"),
    ("آفرین، عالی بود!", "praise"),
    ("سلام، وقتتون بخیر!", "cheerful"),
    ("چرا این‌طور شد؟", "curious"),
    ("عالی بود، می‌خواید بیشتر بگید؟", "curious"),  # a question stays a question
    ("", DEFAULT_STANCE),
    ("امروز هوا آفتابیه", DEFAULT_STANCE),
])
def test_infer_stance(text: str, expected: str) -> None:
    assert infer_stance(text) == expected


def test_apply_stance_blends_and_clamps() -> None:
    base = VoiceStyle()
    warm = apply_stance(base, STANCES["cheerful"])
    assert warm.pitch_semitones > base.pitch_semitones and warm.length_scale < base.length_scale
    assert apply_stance(base, STANCES["cheerful"], 0.0) == base
    loud = apply_stance(VoiceStyle(pitch_semitones=4.4, length_scale=0.72), STANCES["cheerful"], 2.0)
    assert loud.pitch_semitones <= 4.5 and loud.length_scale >= 0.7
    sad = apply_stance(base, STANCES["empathic"])
    assert sad.length_scale > base.length_scale and sad.contour == "falling"


def test_accent_curve_shape() -> None:
    ipa = "xejli xub bud ."
    n = SR
    c = accent_curve(ipa, "خیلی خوب بود.", n, SR, 0, n)
    assert c.shape == (n,) and np.all(np.abs(c) < 6.0)
    assert c[: n // 10].mean() > c[-n // 10 :].mean()  # declination: starts higher than it ends
    assert np.abs(c).max() > 0.5  # the emphasis word "خیلی" carries a visible accent
    assert not np.any(accent_curve(ipa, "x", n, SR, 0, n, strength=0.0))
    assert not np.any(accent_curve("", "", n, SR, 0, n))


def test_compress_pauses_shortens_gaps_only() -> None:
    t = np.arange(SR // 2) / SR
    tone = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    gap = np.zeros(int(SR * 0.4), np.float32)
    x = np.concatenate([np.zeros(SR // 5, np.float32), tone, gap, tone, np.zeros(SR // 5, np.float32)])
    y = dsp.compress_pauses(x, SR, max_ms=120)
    assert len(y) < len(x) - int(SR * 0.4)  # edges trimmed, the gap shortened
    assert abs(len(y) - (2 * len(tone) + int(SR * 0.12))) < SR * 0.02
    again = dsp.compress_pauses(y, SR, max_ms=120)
    assert abs(len(again) - len(y)) < SR * 0.01  # idempotent
    assert np.allclose(np.sort(np.abs(y))[-100:].max(), 0.3, atol=0.02)  # speech untouched
    assert len(dsp.compress_pauses(np.zeros(100, np.float32), SR)) == 100  # silence passes through


def test_long_audio_is_split_at_quiet_points() -> None:
    sr = 16000
    rng = np.random.default_rng(0)
    speech = (0.2 * rng.standard_normal(70 * sr)).astype(np.float32)
    for sec in (23.5, 47.0):  # a pause near each 24 s mark
        speech[int(sec * sr): int((sec + 0.4) * sr)] = 0
    parts = split_long(speech)
    assert len(parts) == 3 and all(len(p) <= MAX_WINDOW_S * sr for p in parts)
    assert sum(len(p) for p in parts) == len(speech)
    for p in parts[:-1]:  # every cut lies inside a pause
        assert np.mean(p[-200:] ** 2) < 1e-3
    assert len(split_long(speech[: 20 * sr])) == 1


class _ToneVoice:
    """Stand-in for the VITS voice: a 130 Hz harmonic tone, 60 ms per phoneme, silence at commas."""

    sample_rate = SR

    def __init__(self) -> None:
        self.calls: list[tuple[str, float | None]] = []

    def phonemize(self, text: str) -> str:
        return text

    def synthesize_ipa(self, ipa, length_scale=None, noise_scale=None, noise_w=None):
        self.calls.append((ipa, length_scale))
        t = np.arange(int(SR * 0.06 * len(ipa.replace(" ", "")) * (length_scale or 1.0))) / SR
        return (0.1 * sum(np.sin(2 * np.pi * 130 * k * t) / k for k in range(1, 12))).astype(np.float32)


def test_render_with_stance_differs_and_legacy_unchanged() -> None:
    text = "آفرین، خیلی خوب توضیح دادید."
    praise = ExpressiveVoice(_ToneVoice(), seed=1).render(text, leading_breath=False, stance="praise")
    legacy = ExpressiveVoice(_ToneVoice(), seed=1).render(text, leading_breath=False, stance="none")
    again = ExpressiveVoice(_ToneVoice(), seed=1).render(text, leading_breath=False, stance="none")
    assert np.array_equal(legacy, again)  # "none" is deterministic legacy behaviour
    assert praise.dtype == np.float32 and len(praise) > SR // 2 and np.isfinite(praise).all()
    assert len(praise) != len(legacy) or not np.allclose(praise[: SR // 2], legacy[: SR // 2])
    assert np.abs(praise).max() < 1.5
    auto = ExpressiveVoice(_ToneVoice(), seed=1).render(text, leading_breath=False, stance="auto")
    assert len(auto) > SR // 2
    with pytest.raises((KeyError, ValueError)):
        ExpressiveVoice(_ToneVoice(), seed=1).render(text, leading_breath=False, stance="no-such-stance")
