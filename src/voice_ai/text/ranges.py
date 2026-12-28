"""Ranges of two numbers with one unit, for style v3: "₹1-2 lakh", "10-12%", "10-12 people", "10-12 बजे" and
"10-12 January".

`find_ranges` is the one place that decides what is a range. The free-text path (`normalize`), the marked path
(`adapt.policy`) and the value finder (`entities.find_entities`) all ask it, so they agree. `say` gives the
words: "एक से दो लाख रुपये", "ten to twelve percent".

A hyphen also stands in codes, phone numbers, dates and flat numbers. Two numbers are a range only when the
second is the larger and something says what they count: a currency, "%", a magnitude, a month, a clock word
or AM and PM (hours may run past twelve: "11-2 PM"), or a noun after them with no label ("OTP", "room", "ref")
before them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from decimal import Decimal

from . import spoken, style_v3
from .style_v3 import _LETTER, DEFAULT, Options, _Ending

TO = {"hi": "से", "mr": "ते", "gu": "થી", "en": "to"}

_FIGURES = r"\d+(?:,\d+)*(?:\.\d+)?"
_LOW = re.compile(
    rf"(?:(?P<sign>{style_v3.SIGN})\s*(?P<money>{_FIGURES})|(?<![{_LETTER}.,/:\-\u2013])(?P<bare>{_FIGURES}))"
    r"(?!\d)",
    re.I,
)
_HIGH = re.compile(
    rf"\s*[-\u2013]\s*(?:(?P<sign>{style_v3.SIGN})\s*)?(?P<high>{_FIGURES})(?!\d|[-\u2013/:.,]\d)", re.I
)
# Before a number these make it a name, not a count.
_LABEL = re.compile(
    rf"(?<![{_LETTER}])(?:otp|pin|cvv|code|password|ref|reference|id|no|number|account|a/c|pnr|ticket|invoice|room"
    r"|flat|house|plot|block|sector|ward|gate|platform|counter|page|chapter|section|version|route|seat|row"
    r"|ओटीपी|पिन|कोड|पासवर्ड|संदर्भ|रेफ़रेंस|रेफरेंस|आईडी|आयडी|नंबर|क्रमांक|खाता|खाते|टिकट|तिकीट|इनवॉइस|कमरा|खोली"
    r"|फ्लैट|फ्लॅट|मकान|घर|प्लॉट|ब्लॉक|सेक्टर|वार्ड|गेट|प्लेटफ़ॉर्म|प्लेटफॉर्म|पेज|सीट"
    r"|ઓટીપી|પિન|કોડ|પાસવર્ડ|સંદર્ભ|આઈડી|નંબર|ખાતું|ખાતા|ટિકિટ|રૂમ|ફ્લેટ|મકાન|ઘર|પ્લોટ|બ્લોક|સેક્ટર|વોર્ડ|ગેટ|પ્લેટફોર્મ|પેજ|સીટ)"
    r"\s*\.?\s*(?:(?:is|no\.?|number|है|नंबर|क्रमांक|आहे|છે|નંબર)\s*)?[:#\-]?\s*$",
    re.I,
)
_UNIT = r"(?:kg|kgs|km|kms|cm|mm|gm|gms|ml|gb|mb|tb|hr|hrs|min|mins)\b"
_WORD = re.compile(rf"\s+(?P<word>(?!\d)[{_LETTER}]{{2,}})|\s*{_UNIT}", re.I)
# A word after the numbers that is not what they count.
_NOT_COUNTED = frozenset(
    "is are was were be been will would can could may has have had and or but for to in on at by of from "
    "with as if when while before after until till now today tomorrow please then so not the this that your "
    "you we it am pm "
    "है हैं था थे थी हो होगा को का की के से में पर तक और या तो भी अब आज कल कृपया बताएँ बताएं बताइए बोलें डालें लिखें "
    "दें दर्ज बजे "
    "आहे आहेत होते ला चा ची चे च्या ने आणि किंवा वर पर्यंत साठी मध्ये आता कृपया सांगा टाका लिहा द्या वाजता वाजेपर्यंत "
    "છે હતા હતી ને નો ની નું ના થી માં પર સુધી અને કે હવે આજે કૃપા બતાવો લખો આપો કહો વાગ્યે વાગ્યા વાગે".split()
)


@dataclass(frozen=True)
class Range:
    """Offsets into the text; a half starts at its currency sign and holds the units written on it."""

    kind: str  # "amount", "quantity", "time" (whole hours) or "date"
    low: str  # the two values in full: "₹1-2 lakh" is 100000 and 200000
    high: str
    start: int
    low_end: int
    high_start: int
    figures: tuple[int, int]  # the second number's figures
    end: int  # after the magnitude, currency or percent of the second number
    sign: str = ""  # the currency as written before a number
    own_scale: bool = False  # the first number does not share the second one's magnitude word
    known: bool = True  # hours: the text says which half of the day


def _value(figures: str) -> Decimal:
    return Decimal(style_v3.ascii_digits(figures).replace(",", ""))


def _units_after(text: str, at: int, lang: str) -> tuple[int, int, bool, bool]:
    """(size of the magnitude, where the units end, a currency is one of them, a percent is)."""
    _, size, taken, ending = style_v3.scale_at(text[at:], lang)
    end, money = at + taken, False
    if ending.written:
        return size, end, False, False
    for unit in (style_v3._SLASH_DASH, style_v3.CURRENCY_AFTER):
        if m := unit.match(text[end:]):
            end, money = end + m.end(), True
    percent = None if money else style_v3.PERCENT.match(text[end:])
    return size, end + (percent.end() if percent else 0), money, bool(percent)


def _is_counted(text: str, start: int, end: int) -> bool:
    """Whether a noun follows two bare numbers, and nothing before them makes them a reference."""
    word = _WORD.match(text[end:])
    counted = bool(word) and (word["word"] or "").lower() not in _NOT_COUNTED
    return counted and not _LABEL.search(text[:start])


CLOCK = "o'clock"
_DASH = r"\s*[-\u2013]\s*"
_ALONE = rf"(?<![{_LETTER}.,/:\-\u2013])"
_AMPM = r"\s*[ap]\.?\s?m(?![A-Za-z])\.?"
_HOURS = re.compile(
    rf"{_ALONE}(?P<low>\d{{1,2}})(?P<half>{_AMPM})?{_DASH}(?P<high>\d{{1,2}})(?!\d|[-\u2013/:.,]\d)", re.I
)


def month_words(lang: str) -> dict[str, int]:
    """Month names as a text may write them: the language's own, and English ones with their short forms."""
    out = {}
    for n, name in enumerate(spoken.MONTHS["en"], 1):
        out |= {name: n, name[:3]: n}
    for n, name in enumerate(spoken.MONTHS[lang], 1):
        name = unicodedata.normalize("NFC", name)
        out |= {name: n, name.replace("\u093c", ""): n}
    return out


def _hours(text: str, language: str) -> list[Range]:
    """"10-12 बजे", "5-7 PM", "शाम 5-7 बजे", "11 AM-2 PM". One half of the day settles the other: the hours are
    less than twelve apart."""
    out = []
    for m in _HOURS.finditer(text):
        before, after = text[: m.start()], text[m.end() :]
        half = style_v3._AMPM_AFTER.match(after)
        clock = style_v3.CLOCK_AFTER.match(after[half.end() if half else 0 :])
        ahead_part, ahead, _ = style_v3.part_beside(before, "", language)
        after_part, _, _ = style_v3.part_beside("", after[clock.end() if clock else 0 :], language)
        low, high = (int(style_v3.ascii_digits(m[k])) for k in ("low", "high"))
        marked = half or clock or style_v3.CLOCK_BENT.match(after)
        marked = marked or (language[:2] == "en" and after_part is not None)
        if not marked or max(low, high) > 23 or low == high or _LABEL.search(before):
            continue
        first = second = None
        if max(low, high) > 12 or 0 in (low, high):
            if low > high:
                continue
            first, second = low, high
        else:
            if m["half"] or ahead_part is not None:
                first = style_v3.to_24h(low, m["half"].strip()[0] if m["half"] else None, ahead_part)
            if half or after_part is not None:
                second = style_v3.to_24h(high, half["half"] if half else None, after_part)
            if first is None and second is not None:
                first = (second - ((second - low) % 12 or 12)) % 24
            elif second is None and first is not None:
                second = (first + ((high - first) % 12 or 12)) % 24
        known = first is not None
        values = (first, second) if known else (low, high)
        end = m.end() + style_v3.time_beside("", after, language, link=False)[1]
        low_end = m.end("half") if m["half"] else m.end("low")
        low_hour, high_hour = (f"{h:02d}:00" for h in values)
        start, high_start = m.start() - ahead, m.start("high")
        out.append(
            Range("time", low_hour, high_hour, start, low_end, high_start, m.span("high"), end, known=known)
        )
    return out


def _days(text: str, lang: str) -> list[Range]:
    """"10-12 January 2027" and "January 10-12"."""
    months, day = month_words(lang), r"\d{1,2}(?:st|nd|rd|th)?"
    name = "|".join(sorted(map(re.escape, months), key=len, reverse=True))
    end = rf"(?![{_LETTER}])"
    pair, year = rf"(?P<low>{day}){_DASH}(?P<high>{day})", r"(?:,?\s+(?P<year>\d{4})(?!\d|[.,]\d))?"
    out = []
    for pattern in (rf"{_ALONE}{pair}\s+(?P<month>{name}){end}{year}",
                    rf"(?<![{_LETTER}])(?P<month>{name})\s+{pair}(?![{_LETTER}/:\-\u2013]){year}"):
        for m in re.finditer(pattern, text):
            low, high = (int(re.match(r"\d+", style_v3.ascii_digits(m[k]))[0]) for k in ("low", "high"))
            if 1 <= low < high <= 31:
                values = (f"{int(m['year'] or 0):04d}-{months[m['month']]:02d}-{d:02d}" for d in (low, high))
                out.append(Range("date", *values, m.start(), m.end("low"), m.start("high"), m.span("high"),
                                 m.end()))  # fmt: skip
    return out


def find_ranges(text: str, language: str) -> list[Range]:
    """Every range in the text, none overlapping another, hours and days first."""
    out: list[Range] = []
    lang = spoken.lang_code(language)
    for r in [*_hours(text, language), *_days(text, lang), *_numbers(text, lang)]:
        if all(r.end <= o.start or r.start >= o.end for o in out):
            out.append(r)
    return sorted(out, key=lambda r: r.start)


def _numbers(text: str, lang: str) -> list[Range]:
    out, pos = [], 0
    while first := _LOW.search(text, pos):
        pos = first.end()
        low_size, low_end, low_money, low_percent = _units_after(text, first.end(), lang)
        second = _HIGH.match(text[low_end:])
        if not second:
            continue
        a, b = (low_end + n for n in second.span("high"))
        size, end, size_money, percent = _units_after(text, b, lang)
        figures = first["money"] or first["bare"], second["high"]
        if any(len(f) > 1 and f[0] in "0०૦" and "." not in f for f in figures):
            continue
        digits = style_v3.ascii_digits("".join(figures))
        if max(map(len, figures)) > 9 or (len(digits) == 10 and digits.isdigit() and digits[0] in "6789"):
            continue  # a phone number
        low, high = _value(figures[0]) * low_size, _value(figures[1]) * size
        # "₹1-2 lakh" is one lakh to two lakh; "₹50,000-1 lakh" is fifty thousand to one lakh.
        shared = low_size == 1 and size > 1 and low < _value(figures[1])
        low = low * size if shared else low
        if not low < high or (size > 1 and low_size == 1 and not shared and low < 1000):
            continue
        money = bool(size_money or first["sign"] or second["sign"]
                     or style_v3.CURRENCY_BENT.match(text[end:]))  # fmt: skip
        if (low_percent and not percent) or (low_money and not (second["sign"] or size_money)):
            continue
        if not (money or percent or size > 1 or _is_counted(text, first.start(), b)):
            continue
        high_start = low_end + second.start("sign" if second["sign"] else "high")
        out.append(Range(
            "amount" if money else "quantity", style_v3._plain(low), style_v3._plain(high), first.start(),
            low_end, high_start, (a, b), end,
            first["sign"] or second["sign"] or "",
            not shared,
        ))  # fmt: skip
        pos = end
    return out


def _without_scale(low: str, high: str, lang: str) -> str:
    """The magnitude left to the second number: "one" for "one lakh" before "two lakh", but not before "one
    crore twenty lakh"."""
    words = {spoken.WORDS[lang][k] for k in ("thousand", "lakh", "crore")} | {"million", "billion"}
    head, _, last = low.rpartition(" ")
    if not head or last not in words or [w for w in high.split() if w in words] != [last]:
        return low
    if high.split()[-1] != last or words & set(head.split()):
        return low
    return f"{head}s" if head.endswith("three quarter") else head


def _say_hours(
    r: Range, text: str, language: str, options: Options, values: tuple[str, str] | None
) -> tuple[str, str]:
    """"शाम पाँच", "सात बजे"; "five", "seven in the evening". `values` are the application's own, which may know
    the half of the day where the text does not."""
    lang = spoken.lang_code(language)
    written, known = (r.low, r.high), r.known
    if not known and values and options.part_of_day == "value":
        written, known = values, True
    hours = [int(v[:2]) for v in written]
    low, high = (spoken.TABLES[lang][h % 12 or 12] for h in hours)
    parts = [spoken.day_part(h, language, "v3") if known else "" for h in hours]
    after = text[r.figures[1] :]
    if lang == "en":
        if parts[0] == parts[1] or style_v3.part_beside(text[: r.start], "", language)[0] is not None:
            parts[0] = ""  # said once, at the end, or by the text itself: "tonight 9-11 PM"
        return f"{low} {parts[0]}".strip(), f"{high} {parts[1] or CLOCK}"
    if parts[0] == parts[1]:
        parts[1] = ""
    bent = style_v3.CLOCK_BENT.match(after) and not style_v3.CLOCK_AFTER.match(after)
    at = "" if bent else spoken._CLOCK[lang][5]  # "वाजेपर्यंत" stays in the text
    return f"{parts[0]} {low}".strip(), f"{parts[1]} {high} {at}".strip()


def say(
    r: Range, text: str, language: str, options: Options = DEFAULT, running: bool = True,
    values: tuple[str, str] | None = None,
) -> tuple[list[str], style_v3.Form, int]:
    """(ways to say the first number, the second with the unit, where what they say ends in the text).

    Where the text writes the magnitude once, the first number has two ways: "one", and in full, "one lakh".
    """
    lang = spoken.lang_code(language)
    a, b = r.figures
    after = text[b:]
    if r.kind == "time":
        low, high = _say_hours(r, text, language, options, values)
        return [low], style_v3.Form(high, []), r.end + style_v3.time_beside("", text[r.end :], language)[1]
    if r.kind == "date":
        day = int(r.low[-2:])
        low = spoken.EN_ORDINALS[day - 1] if lang == "en" else spoken.TABLES[lang][day]
        return [low], style_v3.Form(spoken.date(r.high, language), []), r.end
    read = style_v3._read(r.kind, r.high, language, text[a:b], r.sign, after, options)
    end = b + read.eat_after
    make = dict(running=running)
    if r.kind == "amount":
        second = _amount_form(r.high, language, text[a:b], r.sign, after, options, **make)
        low = replace(read, value=Decimal(r.low), digits=r.low, ending=_Ending(), tail="", bent=False,
                      bent_scale=False, oblique=False)  # fmt: skip
        if any(Decimal(v) % 1 for v in (r.low, r.high)):  # paise: each end has its own rupees
            return [(" and " if lang == "en" else " ").join(style_v3._money(low, language))], second, end
        ways = [style_v3.amount_words(Decimal(v), language, read.system) for v in (r.low, r.high)]
    else:
        second = style_v3.Form(style_v3._quantity(read, language), [])
        size = Decimal(r.high) / read.value if read.next_scale and not r.own_scale else 1
        value = Decimal(r.low) / size  # English: "lakh" stays in the text, after the second number
        low = replace(read, value=value, digits=style_v3._plain(value), scale="", ending=_Ending(), tail="",
                      next_scale=read.next_scale if size != 1 else "")  # fmt: skip
        high = replace(low, value=read.value, digits=read.digits)
        ways = [style_v3._quantity(x, language) for x in (low, high)]
    # "₹1,000-2,000" is said in full: "one to two thousand rupees" may be heard as one rupee.
    short = ways[0] if r.own_scale else _without_scale(*ways, lang)
    return list(dict.fromkeys([short, ways[0]])), second, end


def _amount_form(
    value: str, language: str, surface: str, sign: str, after: str, options: Options, running: bool
) -> style_v3.Form:
    if running:
        return style_v3.Form(style_v3.running("amount", value, language, surface, sign, after, options), [])
    return style_v3.forms("amount", value, language, surface, sign, after, options)[0]

