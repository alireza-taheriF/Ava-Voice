"""Measure how a rendered voice *sounds*: speaking rate, pitch level and liveliness.

    python scripts/measure_prosody.py [--speed 1.3] [--pitch 2] [--intensity 1.2] \
        [--stance auto] [--sentences FILE] [--voice-dir DIR]

For every sentence the script renders speech and reports

* **rate** — syllables per second of the whole utterance, pauses included (the
  number a listener experiences as "slow" or "fast"); natural conversational
  Persian is roughly 5.5-7;
* **articulation** — syllables per second of the voiced stretch only;
* **F0 mean** — pitch level in Hz (a deep, old-sounding voice is < 110 Hz for a
  male speaker);
* **F0 spread** — standard deviation of F0 in semitones inside the utterance
  (flat/robotic < 2; lively speech 3-5);
* **pause share** — fraction of the utterance that is silence.

The numbers are computed from the audio itself, so two configurations can be
compared objectively without listening. Syllables are counted from the voice's
own IPA (one per vowel nucleus).
"""

from __future__ import annotations

import argparse
import re
import statistics
from pathlib import Path

import numpy as np

from ava_voice.tts import dsp

DEFAULT = Path(__file__).parent / "data" / "interview_fa.txt"
_VOWELS = re.compile(r"[aeiouɑæɒɔɛɪʊəɐɨ]+")


def syllables(ipa: str) -> int:
    return max(1, len(_VOWELS.findall(ipa.replace("ː", ""))))


def measure(wav: np.ndarray, sr: int, ipa: str) -> dict[str, float]:
    x = np.asarray(wav, np.float64)
    frame = int(sr * 0.02)
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1)) if n else np.zeros(0)
    thr = max(1e-4, 0.05 * float(rms.max())) if n else 1.0
    active = rms > thr
    idx = np.flatnonzero(active)
    if not len(idx):
        return {}
    first, last = idx[0], idx[-1]
    span = (last - first + 1) * 0.02
    voiced_t = float(active[first : last + 1].sum()) * 0.02
    f0, voiced = dsp.track_f0(x, sr, 5.0)
    f = f0[voiced]
    st = 12 * np.log2(f / np.median(f)) if len(f) else np.zeros(1)
    syl = syllables(ipa)
    return {
        "rate": syl / span,
        "articulation": syl / max(voiced_t, 1e-3),
        "f0_mean": float(np.exp(np.mean(np.log(f)))) if len(f) else 0.0,
        "f0_spread": float(np.std(st)),
        "pause_share": 1.0 - voiced_t / span,
        "seconds": span,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentences", default=str(DEFAULT))
    ap.add_argument("--voice-dir")
    ap.add_argument("--g2p-dir")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--pitch", type=float, default=0.0)
    ap.add_argument("--intensity", type=float, default=1.0)
    ap.add_argument("--stance", default="none",
                    help="'none' = Ava's text-only emotion (legacy), 'auto' = infer per sentence, or a stance name")
    ap.add_argument("--plain", action="store_true", help="measure the bare voice (no expressive layer)")
    ap.add_argument("--save", help="write the first N sentences to this WAV for listening")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    from ava_voice.tts.expressive import ExpressiveVoice
    from ava_voice.tts.vits import PersianVITS

    voice = PersianVITS(args.voice_dir, args.g2p_dir)
    ev = ExpressiveVoice(voice, intensity=args.intensity, seed=0, speed=args.speed, pitch_semitones=args.pitch)
    lines = [ln.strip() for ln in Path(args.sentences).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit:
        lines = lines[: args.limit]
    rows, audio = [], []
    for line in lines:
        if args.plain:
            wav = voice.synthesize(line, speed=args.speed)
        elif args.stance == "none" and not hasattr(ev, "stances"):
            wav = ev.render(line, leading_breath=False)  # before the stance layer existed
        else:
            wav = ev.render(line, leading_breath=False, stance=args.stance)
        m = measure(wav, voice.sample_rate, voice.phonemize(line))
        if m:
            rows.append(m)
        audio.append(wav)
        audio.append(np.zeros(int(voice.sample_rate * 0.5)))
    keys = ["rate", "articulation", "f0_mean", "f0_spread", "pause_share", "seconds"]
    print(f"{len(rows)} sentences  speed={args.speed} pitch={args.pitch:+} intensity={args.intensity} "
          f"stance={args.stance}{' plain' if args.plain else ''}")
    for k in keys:
        vals = [r[k] for r in rows]
        print(f"  {k:13s} mean {statistics.mean(vals):7.2f}   min {min(vals):7.2f}   max {max(vals):7.2f}")
    if args.save:
        import wave

        out = np.concatenate(audio)
        with wave.open(args.save, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(voice.sample_rate)
            w.writeframes((np.clip(out, -1, 1) * 32767).astype("<i2").tobytes())
        print("wrote", args.save)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
