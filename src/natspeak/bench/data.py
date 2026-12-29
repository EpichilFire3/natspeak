"""Load, check and generate benchmark utterances.

    uv run python -m natspeak.bench.data --stats

The hand-written set lives in data/bench/<hi|mr|gu|en>.jsonl. `load` returns contract `Utterance`
objects; `load_items` also keeps the hard-case tags. `generate` fills the templates in
`templates.py` with seeded slot values.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
from collections import Counter
from pathlib import Path

from pydantic import Field

from natspeak.bench.templates import TEMPLATES
from natspeak.contracts.models import CriticalSpan, SpanKind, Utterance

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "bench"
LANGUAGES = ("hi-IN", "mr-IN", "gu-IN", "en-IN")
SCENARIOS = (
    "collections_reminder", "emi_due", "otp", "bank_balance", "delivery_eta", "appointment",
    "bill_payment", "order_confirmation", "callback_number", "address_confirmation", "travel_time",
    "kyc_reference",
)
CANONICAL = {
    SpanKind.amount: r"(0|[1-9]\d*)(\.\d{2})?",
    SpanKind.date: r"(0000|20\d\d)-(0[1-9]|1[0-2])-(00|0[1-9]|[12]\d|3[01])",
    SpanKind.time: r"([01]\d|2[0-3]):[0-5]\d",
    SpanKind.phone: r"\d{8,13}",
    SpanKind.code: r"[A-Z0-9]+",
    SpanKind.quantity: r"(0|[1-9]\d*)(\.\d+)?",
    SpanKind.name: r"\S(.*\S)?",
    SpanKind.address: r"\S(.*\S)?",
}


class BenchItem(Utterance):
    """An `Utterance` plus the hard cases it was written to test."""

    tags: list[str] = Field(default_factory=list)

    def utterance(self) -> Utterance:
        return Utterance.model_validate(self.model_dump(exclude={"tags"}))


def _language(language: str) -> str:
    for full in LANGUAGES:
        if language in (full, full.split("-")[0]):
            return full
    raise ValueError(f"unknown language {language!r}; expected one of {LANGUAGES}")


def load_items(language: str) -> list[BenchItem]:
    path = DATA_DIR / f"{_language(language).split('-')[0]}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [BenchItem.model_validate(json.loads(line)) for line in f if line.strip()]


def load(language: str) -> list[Utterance]:
    return [item.utterance() for item in load_items(language)]


_SCALES = {"लाख": 100_000, "લાખ": 100_000, "lakh": 100_000}
_SCALES |= dict.fromkeys(("करोड़", "कोटी", "કરોડ", "crore"), 10_000_000)
_PART_OF_DAY = {
    **dict.fromkeys(("सुबह", "सकाळी", "સવારે"), lambda h: h % 12),
    **dict.fromkeys(("दोपहर", "दुपारी", "બપોરે"), lambda h: h % 12 + 12),
    **dict.fromkeys(("शाम", "संध्याकाळी", "સાંજે"), lambda h: h % 12 + 12),
    # 7 to 11 at night are before midnight; 12 and 1 to 6 are after it
    **dict.fromkeys(("रात", "रात्री", "રાત્રે"), lambda h: h + 12 if 7 <= h <= 11 else h % 12),
}


def parse_surface(kind: SpanKind, surface: str, language: str) -> str | None:
    """The canonical value the text of a span says, or None if it cannot be read."""
    if kind is SpanKind.amount:
        m = re.fullmatch(r"₹([\d,]+)(\.\d+)?(?: (\S+))?", surface)
        if not m or (m[3] and m[3] not in _SCALES):
            return None
        whole = m[1].replace(",", "")
        if m[3]:
            return str(round(float(whole + (m[2] or "")) * _SCALES[m[3]]))
        return whole + (m[2] or "")
    if kind is SpanKind.date:
        if m := re.fullmatch(r"(\d\d)/(\d\d)/(\d{4})", surface):
            return f"{m[3]}-{m[2]}-{m[1]}"
        months = _WORDS[language]["months"].split()
        m = re.fullmatch(r"(?:(\d{1,2}) )?(\S+?)(?: (\d{4}))?", surface)
        if not m or m[2] not in months:
            return None
        return f"{m[3] or '0000'}-{months.index(m[2]) + 1:02d}-{int(m[1] or 0):02d}"
    if kind is SpanKind.time:
        if m := re.fullmatch(r"(\d{1,2}):(\d\d) (AM|PM)", surface):
            return f"{int(m[1]) % 12 + (12 if m[3] == 'PM' else 0):02d}:{m[2]}"
        m = re.fullmatch(r"(\S+) (\d{1,2})(?::(\d\d))? (?:बजे|वाजता|વાગ્યે)", surface)
        if not m or m[1] not in _PART_OF_DAY:
            return None
        return f"{_PART_OF_DAY[m[1]](int(m[2])):02d}:{m[3] or '00'}"
    if kind is SpanKind.phone:
        return surface.replace(" ", "")
    if kind is SpanKind.code:
        return re.sub(r"[ -]", "", surface)
    return surface


def _real_date(value: str) -> bool:
    year, month, day = (int(x) for x in value.split("-"))
    try:
        dt.date(year or 2028, month, day or 1)  # 2028 is a leap year, so 29 February passes without a year
    except ValueError:
        return False
    return True


def validate(utterances: list[Utterance] | None = None) -> list[str]:
    """Problems found, one string each; empty when all is well. Checks the hand-written set by default."""
    if utterances is None:
        utterances = [u for language in LANGUAGES for u in load(language)]
    problems: list[str] = []
    seen: set[str] = set()
    for u in utterances:
        if u.id in seen:
            problems.append(f"{u.id}: duplicate id")
        seen.add(u.id)
        if u.scenario not in SCENARIOS:
            problems.append(f"{u.id}: unknown scenario {u.scenario!r}")
        if not 1 <= len(u.spans) <= 3:
            problems.append(f"{u.id}: {len(u.spans)} critical spans, expected 1 to 3")
        for s in u.spans:
            surface = u.text[s.char_start : s.char_end]
            if surface != surface.strip():
                problems.append(f"{u.id}: {s.kind} span {surface!r} has outer whitespace")
            if not re.fullmatch(CANONICAL[s.kind], s.value):
                problems.append(f"{u.id}: {s.kind} value {s.value!r} is not canonical")
                continue
            if s.kind is SpanKind.date and not _real_date(s.value):
                problems.append(f"{u.id}: date value {s.value!r} is not a real date")
            if parse_surface(s.kind, surface, u.language) != s.value:
                problems.append(f"{u.id}: {s.kind} value {s.value!r} differs from the text {surface!r}")
    return problems


# --- generator -----------------------------------------------------------------------------------

_WORDS = {
    "hi-IN": {
        "months": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर",
        "lakh": "लाख", "crore": "करोड़",
        "first": "प्रकाश सुनीता समीर कविता नीरज अनिता राजू मीनल रोहन पूजा",
        "last": "सिकरवार पचौरी गंगवार भदौरिया नौटियाल डोगरा श्रीमाली उपाध्याय बंसल कौशिक",
        "house": "मकान फ्लैट दुकान",
        "street": ("नीम वाली गली", "सरोवर टावर", "पीपल चौक", "गुलमोहर कुंज", "आशा भवन"),
        "area": ("कमल नगर", "चंदनपुर", "हरिपुर", "नया बाज़ार", "सेक्टर 7"),
    },
    "mr-IN": {
        "months": "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर",
        "lakh": "लाख", "crore": "कोटी",
        "first": "महेश स्वाती अमोल रेश्मा विनायक संदीप अश्विनी सचिन प्राची केतन",
        "last": "आंबेकर वडगावकर चिंचोळकर गोडबोले जोगळेकर सोनटक्के फडके पिंपळखरे रानडे लेले",
        "house": "घर सदनिका दुकान",
        "street": ("वडाची आळी", "मोगरा हाइट्स", "पिंपळ चौक", "पारिजात सोसायटी", "समर्थ संकुल"),
        "area": ("आनंदवाडी", "शिवपूर", "हरिपूर", "नवी पेठ", "तळे रस्ता"),
    },
    "gu-IN": {
        "months": "જાન્યુઆરી ફેબ્રુઆરી માર્ચ એપ્રિલ મે જૂન જુલાઈ ઑગસ્ટ સપ્ટેમ્બર ઑક્ટોબર નવેમ્બર ડિસેમ્બર",
        "lakh": "લાખ", "crore": "કરોડ",
        "first": "હિતેશ જલ્પા ચિરાગ ફાલ્ગુની નિલેશ ભાવેશ રુચા મિતેશ કિંજલ પાર્થ",
        "last": "વાછાણી ધોળકિયા માંકડ બુચ અંતાણી ભીમાણી ગજ્જર વસાવડા ત્રાંબડિયા ઠાકર",
        "house": "મકાન ફ્લેટ દુકાન",
        "street": ("આંબાવાડી શેરી", "શ્રીફળ રેસિડેન્સી", "પીપળા ચોક", "કદંબ સોસાયટી", "સહયોગ ભવન"),
        "area": ("રતનપુર", "નવરંગ ચોક", "હરિપુર", "નવું બજાર", "તળાવ રોડ"),
    },
    "en-IN": {
        "months": "January February March April May June July August September October November December",
        "lakh": "lakh", "crore": "crore",
        "first": "Rakesh Farida Joseph Neha Arvind Imran Leela Anita Daniel Kiran",
        "last": "Kuriakose Pinto Mathias Thekkedath Lobo Saldanha Barucha Dalvi Contractor Nazareth",
        "house": "House Flat Shop",
        "street": ("Tamarind Lane", "Coral Towers", "Fig Tree Circle", "Banyan Court", "Orchid Plaza"),
        "area": ("Rampura", "Lakeview Layout", "Haripur", "New Market", "Mill Road"),
    },
}
# Day part for hours 0-3, 4-11, 12-15, 16-19, 20-23, and the word that follows a clock time.
_DAYPARTS = {
    "hi-IN": (("रात", "सुबह", "दोपहर", "शाम", "रात"), "बजे"),
    "mr-IN": (("रात्री", "सकाळी", "दुपारी", "संध्याकाळी", "रात्री"), "वाजता"),
    "gu-IN": (("રાત્રે", "સવારે", "બપોરે", "સાંજે", "રાત્રે"), "વાગ્યે"),
}
# Marathi and Gujarati write these joined to a preceding word; after digits they stay separate.
_POSTPOSITION = re.compile(r" (?:च्या|पर्यंत|ना|નો|ની|નું|એ|માં)(?=[ ,.?]|$)")
_LETTERS = "ABCDEFGHJKMNPQRSTVWXYZ"  # no I, L, O, U: too easy to confuse with digits


def group_indian(n: int) -> str:
    """1234567 -> "12,34,567"."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    return re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", head) + "," + tail


def _digits(rng: random.Random, n: int) -> str:
    """n digits, one time in three built from only two of them (repeated digits are a hard case)."""
    pool = rng.sample("0123456789", 2) if rng.random() < 1 / 3 else "0123456789"
    return "".join(rng.choice(pool) for _ in range(n))


def _letters(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_LETTERS) for _ in range(n))


def _amount(rng: random.Random, lang: str, arg: str) -> tuple[str, str]:
    if arg == "big":
        unit, scale = rng.choice((("lakh", 100_000), ("crore", 10_000_000)))
        hundredths = rng.randrange(105, 995, 5)
        number = f"{hundredths / 100:.2f}".rstrip("0").rstrip(".")
        return f"₹{number} {_WORDS[lang][unit]}", str(hundredths * scale // 100)
    rupees = rng.randrange(100, rng.choice((1_000, 10_000, 100_000, 500_000)))
    if rng.random() < 0.25:
        paise = f".{rng.randrange(1, 100):02d}"
        return f"₹{group_indian(rupees)}{paise}", f"{rupees}{paise}"
    return f"₹{group_indian(rupees)}", str(rupees)


def _date(rng: random.Random, lang: str) -> tuple[str, str]:
    style = rng.choice(("numeric", "day_month", "day_month_year"))
    day = dt.date(2027, 1, 1) + dt.timedelta(days=rng.randrange(365))
    if style == "numeric":
        return day.strftime("%d/%m/%Y"), day.isoformat()
    month = _WORDS[lang]["months"].split()[day.month - 1]
    if style == "day_month":
        return f"{day.day} {month}", f"0000-{day.month:02d}-{day.day:02d}"
    return f"{day.day} {month} {day.year}", day.isoformat()


def _time(rng: random.Random, lang: str) -> tuple[str, str]:
    hour = rng.randrange(7, 23)
    minute = rng.choice((0, 5, 10, 15, 30, 45, 50, 55))  # 50, 55 and 05 are the near-the-hour cases
    value = f"{hour:02d}:{minute:02d}"
    clock = f"{(hour - 1) % 12 + 1}:{minute:02d}"
    if lang == "en-IN":
        return f"{clock} {'AM' if hour < 12 else 'PM'}", value
    parts, suffix = _DAYPARTS[lang]
    part = parts[0 if hour < 4 else 1 if hour < 12 else 2 if hour < 16 else 3 if hour < 20 else 4]
    return f"{part} {clock if minute else (hour - 1) % 12 + 1} {suffix}", value


def _phone(rng: random.Random) -> tuple[str, str]:
    number = rng.choice("6789") + _digits(rng, 9)
    return f"{number[:5]} {number[5:]}", number


def _code(rng: random.Random, arg: str) -> tuple[str, str]:
    if arg == "otp":
        code = _digits(rng, 6)
    elif arg == "pin":
        code = _digits(rng, 4)
    elif arg == "pincode":
        code = str(rng.randrange(1, 9)) + _digits(rng, 5)
    elif arg == "vehicle":
        parts = (rng.choice(("MH", "GJ", "KA", "UP")), _digits(rng, 2), _letters(rng, 2), _digits(rng, 4))
        return " ".join(parts), "".join(parts)
    elif arg == "ref":
        parts = (_letters(rng, 2), _digits(rng, 1) + _letters(rng, 1) + _digits(rng, 2), _digits(rng, 3))
        return "-".join(parts), "".join(parts)
    else:
        raise ValueError(f"unknown code kind {arg!r}")
    return code, code


def _slot(rng: random.Random, lang: str, kind: SpanKind, arg: str) -> tuple[str, str]:
    """(surface text, canonical value) for one slot."""
    words = _WORDS[lang]
    if kind is SpanKind.amount:
        return _amount(rng, lang, arg)
    if kind is SpanKind.date:
        return _date(rng, lang)
    if kind is SpanKind.time:
        return _time(rng, lang)
    if kind is SpanKind.phone:
        return _phone(rng)
    if kind is SpanKind.code:
        return _code(rng, arg)
    if kind is SpanKind.quantity:
        low, high = (int(x) for x in arg.split(":"))
        text = str(rng.randint(low, high))
        return text, text
    if kind is SpanKind.name:
        text = f"{rng.choice(words['first'].split())} {rng.choice(words['last'].split())}"
    else:
        house = f"{rng.choice(words['house'].split())} {rng.randrange(1, 999)}"
        text = f"{house}, {rng.choice(words['street'])}, {rng.choice(words['area'])}"
    return text, text


def _fill(rng: random.Random, lang: str, template: str) -> tuple[str, list[CriticalSpan]]:
    text = ""
    spans: list[CriticalSpan] = []
    for i, piece in enumerate(re.split(r"\{([^{}]+)\}", template)):
        if i % 2 == 0:
            if lang in ("mr-IN", "gu-IN") and text and not text[-1].isdigit() and _POSTPOSITION.match(piece):
                if spans and spans[-1].char_end == len(text):
                    piece = piece[1:]
            text += piece
            continue
        name, _, arg = piece.partition(":")
        kind = SpanKind(name)
        surface, value = _slot(rng, lang, kind, arg)
        spans.append(
            CriticalSpan(kind=kind, char_start=len(text), char_end=len(text) + len(surface), value=value)
        )
        text += surface
    return text, spans


def generate(
    language: str, n: int, seed: int, scenarios: list[str] | None = None
) -> list[Utterance]:
    """`n` utterances, cycling through the scenarios and their templates. Same arguments, same result."""
    lang = _language(language)
    chosen = list(SCENARIOS if scenarios is None else scenarios)
    unknown = set(chosen) - set(SCENARIOS)
    if unknown or not chosen:
        raise ValueError(f"unknown or empty scenarios: {sorted(unknown)}")
    rng = random.Random(f"{lang}:{seed}")
    out = []
    for i in range(n):
        scenario = chosen[i % len(chosen)]
        templates = TEMPLATES[lang][scenario]
        text, spans = _fill(rng, lang, templates[(i // len(chosen)) % len(templates)])
        uid = f"gen-{lang.split('-')[0]}-{seed}-{i:05d}"
        out.append(Utterance(id=uid, language=lang, text=text, spans=spans, scenario=scenario))
    return out


def stats() -> str:
    lines = []
    for language in LANGUAGES:
        items = load_items(language)
        kinds = Counter(s.kind.value for u in items for s in u.spans)
        scenarios = Counter(u.scenario for u in items)
        tags = Counter(t for u in items for t in u.tags)
        lines.append(f"{language}: {len(items)} utterances, {sum(kinds.values())} spans")
        lines.append("  scenarios: " + ", ".join(f"{s}={scenarios[s]}" for s in SCENARIOS))
        lines.append("  span kinds: " + ", ".join(f"{k.value}={kinds[k.value]}" for k in SpanKind))
        lines.append("  tags: " + ", ".join(f"{t}={c}" for t, c in sorted(tags.items())))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the benchmark set.")
    parser.add_argument("--stats", action="store_true", help="print coverage")
    args = parser.parse_args(argv)
    problems = validate()
    if args.stats:
        print(stats())
    print(f"{len(problems)} problems")
    for p in problems:
        print("  " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
