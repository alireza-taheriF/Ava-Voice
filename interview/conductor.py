"""Persian recruiter that listens, reads affect, and asks the next useful question.

The conductor does not synthesize audio. It turns a candidate's words into the
next thing Ava should say, and names the speaking stance that
:class:`~ava_voice.tts.expressive.ExpressiveVoice` should use. Feeling comes
from two places: Ava's emotion engine on the candidate's answer, and the
stance chosen for Ava's own reply.
"""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass, field

from ava_voice.emotion.emotion_fusion import EmotionEngine

__all__ = ["InterviewRoom", "Spoken", "STANCE_LABELS", "EMOTION_LABELS"]

_TOKEN = re.compile(r"[A-Za-z0-9\u0600-\u06FF]+")
_STOP = frozenset(
    "و از به که را این اون آن من ما شما یه یک در با برای تا رو هم خیلی خب "
    "راستش یعنی مثلا بعد ولی اگر اگه هست هستم بود شدم میکنم می‌کنم کرده کردم "
    "روی توی تو رو".split()
)
_HEDGE = re.compile(r"نمی‌دونم|نمیدونم|فکر کنم|شاید|دقیقاً نمی‌دونم|دقیقا نمیدونم|یادم نیست")
_TOPICS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rag", re.compile(r"بازیابی|رگ\b|rag|retrieval|جاسازی|embedding|وکتور|بردار", re.I)),
    ("train", re.compile(r"فاین.?تیون|fine|لورا|lora|آموزش مدل|train", re.I)),
    ("llm", re.compile(r"مدل زبانی|llm|ترنسفورمر|transformer|جی‌پی‌تی|gpt|پرامپت", re.I)),
    ("eval", re.compile(r"ارزیابی|سنجه|متریک|دقت|توهم|hallucin", re.I)),
    ("latency", re.compile(r"تأخیر|تاخیر|latency|کند|زمان پاسخ|برخط", re.I)),
    ("data", re.compile(r"داده|دیتاست|dataset|برچسب|نویز", re.I)),
    ("deploy", re.compile(r"استقرار|deploy|داکر|docker|سرویس|api|کوانت", re.I)),
    ("agent", re.compile(r"ایجنت|عامل|agent|ابزار|tool", re.I)),
)
_PROBES = {
    "rag": "تکه‌کردن سند و رتبه‌بندی را چطور انتخاب کردید، و کجا اشتباه می‌کرد؟",
    "train": "دادهٔ ارزیابی را چطور از دادهٔ آموزش جدا کردید که نتیجهٔتان واقعی بماند؟",
    "llm": "خروجی مدل را با کدام سنجهٔ مشخص قبول یا رد می‌کنید؟",
    "eval": "یک عدد از آخرین ارزیابی‌تان بگویید و بگویید چرا به آن اعتماد دارید.",
    "latency": "گلوگاه کندی کجاست: خود مدل، بازیابی، یا مسیر سرویس؟",
    "data": "وقتی داده کم یا نویزی است، اول چه کاری می‌کنید؟",
    "deploy": "اگر مدل وسط روز خراب شود، کاربر دقیقاً چه می‌بیند و شما چه می‌کنید؟",
    "agent": "اگر ابزار به عامل جواب غلط بدهد، چطور جلوی اشتباهِ زنجیره‌ای را می‌گیرید؟",
}

STAGES: tuple[tuple[str, str, str], ...] = (
    ("intro", "معرفی", "خودتان را در یک دقیقه معرفی کنید. روی چه مسئله‌هایی کار می‌کنید؟"),
    ("project", "پروژه", "یک پروژهٔ اخیر را بگویید: مسئله چه بود، شما چه کردید، و نتیجه چه شد؟"),
    ("model", "مدل", "اگر داده کم باشد، مدل را فاین‌تیون می‌کنید یا فقط با پرامپت جلو می‌روید؟ چرا؟"),
    ("serve", "استقرار", "همین را چطور سرو می‌کنید که جواب برای کاربر کند نباشد؟"),
    ("failure", "شکست", "آخرین باری که مدل در عمل بد جواب داد چه بود، و شما چه کردید؟"),
    ("collab", "همکاری", "اگر محصول و شما سر کیفیت مدل اختلاف داشته باشید، چطور جمعش می‌کنید؟"),
)

STANCE_LABELS = {
    "warm": "گرم",
    "cheerful": "شاد",
    "praise": "تحسین",
    "encouraging": "دلگرم",
    "curious": "کنجکاو",
    "empathic": "همدل",
    "reassuring": "آرام‌بخش",
    "serious": "جدی",
    "farewell": "خداحافظی",
}
EMOTION_LABELS = {
    "joy": "شادی",
    "sadness": "ناراحتی",
    "anger": "دلخوری",
    "fear": "نگرانی",
    "calm": "آرامش",
    "humor": "شوخ‌طبعی",
    "formality": "رسمیت",
}
_MAX_FOLLOWUPS = 2
_UNFINISHED = re.compile(
    r"تموم نشده|تمام نشده|حرفم تموم|هنوز نگفتم|ادامه بدم|قطع نکن|صبر کن|بذار بگم|بگذار بگم|منقطع|اشتباه شنید"
)
_QUESTION_START = re.compile(
    r"^(?:سوال|سؤال|می‌خواستم بپرسم|میخواستم بپرسم|میشه|می‌شه|یعنی|ببخشید یک سوال|ببخشید یک سؤال)"
)


@dataclass
class Spoken:
    text: str
    stance: str
    stage: int
    stage_label: str
    done: bool
    candidate_emotion: str | None
    scores: dict[str, int] | None = None


@dataclass
class Session:
    id: str
    name: str
    stage: int = 0
    retries: int = 0
    followups: int = 0
    probed: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)
    ratings: dict[str, list[int]] = field(default_factory=dict)
    done: bool = False
    last_emotion: str | None = None
    emotion: EmotionEngine = field(default_factory=EmotionEngine)
    phase: str = "interview"
    candidate_qs: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def _echo(text: str) -> str:
    clause = re.split(r"[.!?؟\n]", text, maxsplit=1)[0].strip(" ،,.")
    words = clause.split()
    if len(words) > 8:
        clause = " ".join(words[:8])
    return clause


def _topics(text: str) -> list[str]:
    return [name for name, pattern in _TOPICS if pattern.search(text)]


def _quality(text: str, topics: list[str]) -> int:
    words = _tokens(text)
    score = 2
    if len(words) >= 12:
        score += 1
    if len(words) >= 28:
        score += 1
    if topics:
        score += 1
    if re.search(r"\d", text):
        score += 1
    if _HEDGE.search(text) and len(words) < 18:
        score -= 1
    return max(1, min(5, score))


def _feel(engine: EmotionEngine, text: str) -> str | None:
    try:
        dominant = engine.analyze(text).vector.dominant_emotion
    except Exception:
        return None
    return dominant.value if dominant is not None else None


def _stance_for(emotion: str | None, *, closing: bool, thin: bool) -> str:
    if emotion in ("fear", "sadness"):
        return "empathic"
    if emotion == "anger":
        return "reassuring"
    if closing:
        return "farewell"
    if thin:
        return "encouraging"
    if emotion == "joy":
        return "cheerful"
    return "curious"


def _ack(echo: str, emotion: str | None, quality: int) -> str:
    bit = echo if echo else "حرف‌تان"
    if emotion in ("fear", "sadness"):
        if quality >= 4:
            return f"نگران نباشید. این مشخص بود: {bit}."
        return "نگران نباشید."
    if emotion == "anger":
        return "حق دارید این برایتان مهم باشد."
    if quality >= 4:
        return f"این مشخص بود: {bit}."
    if quality <= 2:
        return "این هنوز کلی است."
    return f"پس {bit}."


def _is_question(text: str, words: list[str]) -> bool:
    if _UNFINISHED.search(text):
        return False
    if _QUESTION_START.search(text):
        return True
    return len(words) <= 14 and bool(re.search(r"[؟?]\s*$", text))


def _meta_reply(text: str) -> str:
    if re.search(r"طول|چقدر|دقیقه|زمان", text):
        return "حدود یک ربع طول می‌کشد. شش سؤال است و هر کدام حداکثر یک پیگیری."
    if re.search(r"نتیجه|استخدام|رد|قبول|نمره|کی خبر|تصمیم", text):
        return "من استخدام نمی‌کنم. یادداشت این گفت‌وگو را یک انسان می‌خواند."
    if re.search(r"تکرار|دوباره|نشنیدم|بلندتر", text):
        return "حتماً، تکرار می‌کنم."
    return "جزئیات شرکت پیش من نیست. تیم استخدام جوابش را می‌دهد."


def _scores(ratings: dict[str, list[int]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for key, _, _ in STAGES:
        vals = ratings.get(key) or []
        out[key] = round(sum(vals) / len(vals)) if vals else 0
    return out


def _close(session: Session) -> str:
    scores = _scores(session.ratings)
    strong = [label for key, label, _ in STAGES if scores.get(key, 0) >= 4]
    weak = [label for key, label, _ in STAGES if 0 < scores.get(key, 0) <= 2]
    bits = []
    if session.notes:
        bits.append("از حرف‌هایتان این ماند: " + "؛ ".join(session.notes[:3]) + ".")
    if strong:
        bits.append("در " + " و ".join(strong[:2]) + " روشن و مشخص بودید.")
    if weak:
        bits.append("در " + " و ".join(weak[:2]) + " هنوز جا دارد جزئیات بیشتری بگویید.")
    if not strong and not weak:
        bits.append("مسیر حرف‌تان قابل دنبال کردن بود.")
    bits.append("یادداشت این گفت‌وگو را یک انسان می‌خواند و برای مرحلهٔ بعد خبر می‌دهد. ممنون از وقتتان.")
    return " ".join(bits)


class InterviewRoom:
    """In-memory interview sessions. One room per process."""

    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self.sessions.clear()

    def get(self, session_id: str) -> Session | None:
        return self.sessions.get(session_id)

    def open(self, name: str) -> tuple[Session, Spoken]:
        cleaned = re.sub(r"\s+", " ", name).strip()[:40]
        if not cleaned or not _tokens(cleaned):
            cleaned = ""
        session = Session(id=uuid.uuid4().hex, name=cleaned)
        who = f"{cleaned}، " if cleaned else ""
        text = (
            f"سلام {who}من آوا هستم و مصاحبهٔ نقش مهندس هوش مصنوعی را انجام می‌دهم. "
            "چند سؤال دربارهٔ خودتان و تجربه‌تان می‌پرسم. در پایان می‌توانید سؤال بپرسید. "
            "وقتی مکث کنید، جواب را تمام‌شده می‌گیرم. "
            + STAGES[0][2]
        )
        with self._lock:
            self.sessions[session.id] = session
        return session, Spoken(text, "cheerful", 0, STAGES[0][1], False, None)

    def answer(self, session_id: str, text: str) -> Spoken:
        session = self.sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        with session.lock:
            return self._answer(session, text)

    def _answer(self, session: Session, text: str) -> Spoken:
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        text = re.sub(r"\s+", " ", text).strip()[:1200]
        label = STAGES[session.stage][1]
        if session.done:
            return Spoken(
                "گفت‌وگو تمام شده. اگر خواستید، یک مصاحبهٔ تازه شروع کنید. موفق باشید.",
                "farewell",
                session.stage,
                label,
                True,
                session.last_emotion,
                _scores(session.ratings),
            )
        words = _tokens(text)
        content = [w for w in words if w not in _STOP and len(w) > 2]
        question = STAGES[session.stage][2]
        if _UNFINISHED.search(text):
            return Spoken(
                f"ادامه بدهید. عجله‌ای نیست. {question}",
                "encouraging",
                session.stage,
                label,
                False,
                session.last_emotion,
            )
        if session.phase == "their_turn":
            return self._their_turn(session, text, words, label)
        if len(content) < 2:
            return Spoken(
                f"کامل نشنیدم. {question}",
                "encouraging",
                session.stage,
                label,
                False,
                session.last_emotion,
            )
        if _is_question(text, words):
            return Spoken(
                f"{_meta_reply(text)} برگردیم سر سؤال. {question}",
                "warm",
                session.stage,
                label,
                False,
                session.last_emotion,
            )

        emotion = _feel(session.emotion, text)
        session.last_emotion = emotion
        topics = _topics(text)
        quality = _quality(text, topics)
        key = STAGES[session.stage][0]
        session.ratings.setdefault(key, []).append(quality)
        echo = _echo(text)
        if echo and echo not in session.notes:
            session.notes.append(echo)
        session.notes = session.notes[-6:]

        ack = _ack(echo, emotion, quality)
        thin = quality <= 2
        unused = next((name for name in topics if name not in session.probed), None)

        if thin and session.retries < 1:
            session.retries += 1
            ask = "یک مثال مشخص از کار خودتان به آن اضافه کنید. " + STAGES[session.stage][2]
            stance = _stance_for(emotion, closing=False, thin=True)
            return Spoken(f"{ack} {ask}", stance, session.stage, label, False, emotion)

        if unused and session.followups < _MAX_FOLLOWUPS and quality >= 3:
            session.probed.add(unused)
            session.followups += 1
            session.retries = 0
            stance = _stance_for(emotion, closing=False, thin=False)
            return Spoken(f"{ack} {_PROBES[unused]}", stance, session.stage, label, False, emotion)

        session.retries = 0
        if session.stage >= len(STAGES) - 1:
            session.phase = "their_turn"
            return Spoken(
                f"{ack} اگر سؤالی دارید بپرسید. اگر نه، بگویید تمام.",
                "warm",
                session.stage,
                label,
                False,
                emotion,
            )

        session.stage += 1
        session.followups = 0
        nxt = STAGES[session.stage]
        stance = _stance_for(emotion, closing=False, thin=False)
        return Spoken(f"{ack} {nxt[2]}", stance, session.stage, nxt[1], False, emotion)

    def _their_turn(self, session: Session, text: str, words: list[str], label: str) -> Spoken:
        finished = bool(re.search(r"نه|ندارم|نیست|ممنون|کافیه|تمام|تموم", text)) or not _is_question(text, words)
        if finished or session.candidate_qs >= 2:
            session.done = True
            session.phase = "done"
            return Spoken(
                _close(session),
                "farewell",
                session.stage,
                label,
                True,
                session.last_emotion,
                _scores(session.ratings),
            )
        session.candidate_qs += 1
        return Spoken(
            f"{_meta_reply(text)} سؤال دیگری هست؟",
            "warm",
            session.stage,
            label,
            False,
            session.last_emotion,
        )
