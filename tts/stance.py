"""Speaking stances: how a person *means* a sentence, on top of what it says.

Ava's emotion engine reads feeling from the words of a sentence. In a
conversation that is not enough. Most of what an interviewer, a receptionist or
a spouse says carries no emotion word at all ("بریم سراغ سؤال بعدی"), yet a
person says it with warmth, curiosity or care. A :class:`Stance` is that
attitude as a small set of delivery controls:

==========  ===========================================================
``rate``    speed multiplier (praise is brisk, sympathy is slower)
``pitch``   shift of the voice's mean, in semitones
``range``   wider or narrower pitch excursion around the mean
``contour`` sentence melody (questions rise, statements fall)
``bend``    size of the final bend, in semitones
``gain``    loudness in dB
``live``    VITS noise: more natural variation from one syllable to the next
``pause``   multiplier for pauses between and inside sentences
``breath``  extra chance of a breath before a longer sentence
``accent``  strength of word accents and the phrase melody
==========  ===========================================================

The caller can name a stance (the interview engine does) or leave it to
:func:`infer_stance`, which reads cues such as a question mark, praise,
apology or thanks. Both are applied by
:class:`~ava_voice.tts.expressive.ExpressiveVoice`.

Beyond the per-sentence controls, :func:`accent_curve` builds the **melody
inside a sentence**: a gentle pitch declination for every phrase and a pitch
accent on the words that carry the meaning (intensifiers, question words, the
last word of a phrase). A neural voice reading a sentence in one flat arc is
what listeners hear as "robotic"; this is the part that moves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Final

import numpy as np

__all__ = ["Stance", "STANCES", "infer_stance", "apply_stance", "accent_curve", "DEFAULT_STANCE"]


@dataclass(frozen=True)
class Stance:
    rate: float = 1.0
    pitch: float = 0.0
    range: float = 0.0
    contour: str = ""  # "" keeps the contour chosen from the text
    bend: float = 0.0
    gain: float = 0.0
    live: float = 0.0
    pause: float = 1.0
    breath: float = 0.0
    accent: float = 1.0


STANCES: Final[dict[str, Stance]] = {
    "neutral": Stance(accent=0.7),
    "warm": Stance(rate=1.03, pitch=0.8, range=0.15, bend=0.5, gain=0.5, live=0.05, accent=1.0),
    "cheerful": Stance(rate=1.10, pitch=1.6, range=0.30, bend=0.8, gain=1.5, live=0.07, pause=0.85, accent=1.3),
    "praise": Stance(rate=1.06, pitch=1.4, range=0.35, bend=1.0, gain=1.5, live=0.06, accent=1.6),
    "encouraging": Stance(rate=1.0, pitch=0.9, range=0.20, bend=0.6, gain=0.8, live=0.05, accent=1.2),
    "curious": Stance(rate=1.02, pitch=0.9, range=0.20, contour="rising", bend=1.6, gain=0.3, live=0.04, accent=1.1),
    "empathic": Stance(rate=0.93, pitch=-0.4, range=0.05, contour="falling", bend=0.3, gain=-1.5, live=0.03,
                       pause=1.2, breath=0.25, accent=0.6),
    "apologetic": Stance(rate=0.94, pitch=-0.2, range=0.05, contour="falling", bend=0.3, gain=-1.2, pause=1.15,
                         breath=0.15, accent=0.6),
    "reassuring": Stance(rate=0.96, pitch=0.2, range=0.05, bend=0.3, gain=-0.6, live=0.03, breath=0.1, accent=0.7),
    "serious": Stance(rate=0.97, pitch=-0.4, range=-0.05, gain=0.3, pause=1.05, accent=0.8),
    "thinking": Stance(rate=0.90, pitch=-0.2, gain=-1.0, pause=1.3, accent=0.5),
    "playful": Stance(rate=1.10, pitch=1.2, range=0.30, contour="oscillating", bend=0.8, gain=0.8, live=0.08,
                      accent=1.4),
    "farewell": Stance(rate=1.0, pitch=0.5, range=0.20, bend=1.0, gain=0.3, live=0.04, breath=0.1, accent=0.9),
}
DEFAULT_STANCE: Final[str] = "warm"

_CUES: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("apologetic", re.compile(r"متأسف|متاسف|ببخشید|شرمنده|عذر")),
    ("empathic", re.compile(r"اشکالی ندار|اشکال ندار|نگران نباش|مشکلی نیست|عیب ندار|درکتون می|درک می‌کنم|سخته|ناراحت")),
    ("farewell", re.compile(r"خداحافظ|خدانگهدار|موفق باشید|آرزوی موفقیت|روز خوبی|شب خوبی|به امید دیدار")),
    ("praise", re.compile(r"عالی|آفرین|احسنت|دقیقاً|دقیقا|درسته|کاملاً درست|خیلی خوب|بسیار خوب|چه خوب|جالب|"
                          r"ممتاز|درخشان|تبریک|حرف قشنگی|نکته‌ی خوبی|نکته خوبی|بسیار عالی")),
    ("cheerful", re.compile(r"خوشحال|خوش آمدید|خوش اومدید|خوشوقتم|سلام")),
    ("encouraging", re.compile(r"بیایید با هم|با هم فکر|راحت باشید|عجله‌ای نیست|عجله ای نیست|می‌تونید|میتونید|"
                               r"فکر کنید|اشکالی")),
    ("warm", re.compile(r"ممنون|متشکر|سپاس|قربونت|عزیزم")),
    ("thinking", re.compile(r"^(?:خب|خوب|ممم|هوم)[،,\s]*$|بذارید فکر|ببینم")),
)


def infer_stance(text: str, default: str = DEFAULT_STANCE) -> str:
    """Pick the stance a person would use for ``text`` (cues, then ``default``)."""
    t = text.strip()
    if not t:
        return default
    for name, pattern in _CUES:
        if pattern.search(t):
            # a question stays a question even when it opens with thanks or praise
            if name in ("cheerful", "warm", "praise", "encouraging") and re.search(r"[؟?]\s*$", t):
                return "curious"
            return name
    if re.search(r"[؟?]\s*$", t):
        return "curious"
    return default


def apply_stance(style, stance: Stance, strength: float = 1.0):
    """Blend ``stance`` into a :class:`~ava_voice.tts.expressive.VoiceStyle`.

    ``strength`` scales the offsets (0 = untouched). Rate is applied to the
    length scale, everything else adds to the matching style field and is kept
    inside the ranges the voice and PSOLA handle without artefacts.
    """
    k = max(0.0, min(2.0, strength))
    rate = 1.0 + k * (stance.rate - 1.0)
    return replace(
        style,
        length_scale=max(0.7, min(1.35, style.length_scale / rate)),
        noise_scale=max(0.25, min(0.7, style.noise_scale + k * stance.live)),
        noise_w=max(0.4, min(0.85, style.noise_w + k * stance.live)),
        pitch_semitones=max(-4.0, min(4.5, style.pitch_semitones + k * stance.pitch)),
        range_gain=max(-0.4, min(0.9, style.range_gain + k * stance.range)),
        contour=stance.contour or style.contour,
        contour_semitones=max(0.0, min(4.0, style.contour_semitones + k * stance.bend)),
        gain_db=max(-5.0, min(4.0, style.gain_db + k * stance.gain)),
        pause_scale=max(0.5, min(2.0, style.pause_scale * (1.0 + k * (stance.pause - 1.0)))),
        breathiness=max(0.0, min(0.95, style.breathiness + k * stance.breath)),
    )


# --------------------------------------------------------------------------- #
# Melody inside the sentence
# --------------------------------------------------------------------------- #
_VOWEL = re.compile(r"[aeiouɑæɒɔɛɪʊəɐɨ]")
_PUNCT = ",،;؛.!?؟:…"
#: Words that carry emphasis in Persian conversation: intensifiers, question words.
_EMPHASIS_WORDS: Final[frozenset[str]] = frozenset(
    "خیلی واقعاً واقعا حتماً حتما دقیقاً دقیقا عالی جالب مهم فقط همیشه هرگز اصلاً اصلا کاملاً کاملا بسیار "
    "چطور چرا چه کجا کی کدام چند چقدر هیچ همه".split()
)
_PAUSE_S: Final[dict[str, float]] = {",": 0.14, "،": 0.14, ";": 0.18, "؛": 0.18, ":": 0.14, "…": 0.2}


def _word_weight(core: str) -> float:
    w = 0.0
    for i, ch in enumerate(core):
        if ch in "ˈˌː":
            if ch == "ː":
                w += 0.5
            continue
        w += 1.5 if _VOWEL.match(ch) else 0.8
    return max(w, 0.8)


def _stress_fraction(core: str) -> float:
    """Where in the word (0..1, by weight) the stressed vowel sits."""
    total = _word_weight(core)
    acc, mark = 0.0, None
    for i, ch in enumerate(core):
        if ch == "ˈ":
            mark = acc
            continue
        if ch in "ˌː":
            continue
        acc += 1.5 if _VOWEL.match(ch) else 0.8
        if mark is not None and _VOWEL.match(ch):
            return min(1.0, (mark + 0.75) / total)
    return 0.6 if mark is None else min(1.0, mark / total + 0.3)


def accent_curve(ipa: str, text: str, n: int, sr: int, first: int, last: int,
                 strength: float = 1.0) -> np.ndarray:
    """Per-sample pitch offset in semitones that gives a sentence its melody.

    ``ipa`` is the voice's phoneme string (words separated by spaces, with
    punctuation), ``text`` the sentence, ``n`` the number of samples and
    ``[first, last)`` the audible span inside them. Word positions are
    estimated from phoneme weights (vowels weigh more) and the comma pauses
    that remain after :func:`~ava_voice.tts.dsp.compress_pauses`.

    The curve adds: a phrase declination (+0.7 st at the start of each phrase
    down to -0.5 st at its end, the way a speaker "re-sets" after a comma), a
    pitch accent on emphasis words, and a smaller one on the last word of each
    phrase and the first word of the sentence.
    """
    out = np.zeros(n, np.float64)
    words = ipa.split()
    if not words or last <= first or strength <= 0:
        return out
    toks = []  # (core, punct)
    for w in words:
        core = w.rstrip(_PUNCT)
        toks.append((core, w[len(core):]))
    t_words = [t for t in re.split(r"\s+", text.strip()) if t]
    t_core = [t.strip("".join(_PUNCT) + "«»()\"'") for t in t_words]
    aligned = len(t_core) == len(toks)

    weights = [_word_weight(c) if c else 0.0 for c, _ in toks]
    pauses = [sum(_PAUSE_S.get(ch, 0.0) for ch in p) for _, p in toks]
    span_s = (last - first) / sr
    word_time = max(0.05, span_s - sum(pauses)) / max(1e-6, sum(weights))
    # word centres / extents in seconds from `first`
    t = 0.0
    starts, ends = [], []
    for wgt, pz in zip(weights, pauses):
        starts.append(t)
        t += wgt * word_time
        ends.append(t)
        t += pz
    x = (np.arange(n) - first) / sr

    # phrase declination: restart after each pause / clause mark
    phrase_start = 0
    boundaries = [i for i, (_, p) in enumerate(toks) if p]
    if not boundaries or boundaries[-1] != len(toks) - 1:
        boundaries.append(len(toks) - 1)
    for b in boundaries:
        a_t, b_t = starts[phrase_start], ends[b]
        if b_t - a_t > 0.15:
            frac = np.clip((x - a_t) / (b_t - a_t), 0.0, 1.0)
            inside = (x >= a_t) & (x <= b_t)
            out[inside] += (0.7 - 1.2 * frac[inside]) * strength
        # accent: last word of a phrase
        _bump(out, x, (starts[b] + ends[b]) / 2 + 0.05 * (ends[b] - starts[b]), 0.9 * strength, 0.12)
        phrase_start = b + 1
    for i, (core, _p) in enumerate(toks):
        if not core:
            continue
        centre = starts[i] + _stress_fraction(core) * (ends[i] - starts[i])
        word = t_core[i] if aligned else ""
        if word in _EMPHASIS_WORDS:
            _bump(out, x, centre, 2.2 * strength, 0.16)
        elif i == 0 and len(toks) > 2:
            _bump(out, x, centre, 0.8 * strength, 0.12)
    out[(x < -0.05) | (x > span_s + 0.05)] = 0.0
    return out


def _bump(curve: np.ndarray, x: np.ndarray, centre: float, height: float, half_width: float) -> None:
    """Add a raised-cosine pitch accent of ``height`` semitones."""
    d = (x - centre) / half_width
    m = np.abs(d) < 1.0
    curve[m] += height * 0.5 * (1.0 + np.cos(np.pi * d[m]))
