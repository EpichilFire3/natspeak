"""Ranges of two values of one kind, for style v3: "₹1-2 lakh", "10-12%", "10-12 people", "10:30-11:30 AM",
"10-12 January" and "27 December-2 January".

`find_ranges` is the one place that decides what is a range. The free-text path (`normalize`), the marked path
(`adapt.policy`) and the value finder (`entities.find_entities`) all ask it, so they agree. `say` gives the
words: "एक से दो लाख रुपये", "ten to twelve percent".

A hyphen, an en dash, and for times, dates and money the word "to" (से, ते, થી) can join a range. A hyphen
also stands in codes, phone numbers, dates and flat numbers. Two numbers are a range only when the second is
the larger and something says what they count: a currency, "%", a magnitude, a month, minutes after a colon, a
clock word or AM and PM (hours may run past twelve: "11-2 PM"), the same unit on both ("5 kg-10 kg"), or a
noun after them with no label ("OTP", "room", "ref") before them.

"OTP 10-12 बजे" has a cue on each side. The clock word (or AM, PM) wins: it belongs to the number it follows
and means nothing after a code, while "OTP" may be what the sentence is about: "the OTP comes between 10 and
12 o'clock".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache

from . import spoken, style_v3
from .style_v3 import _LETTER, DEFAULT, Options, _Ending

TO = {"hi": "से", "mr": "ते", "gu": "થી", "en": "to"}

_FIGURES = r"\d+(?:,\d+)*(?:\.\d+)?"
_DASH = r"\s*[-\u2013]\s*"
_LINK = rf"(?:{_DASH}|(?:\s+(?:to|से|ते|થી)|થી)\s+)"
_LOW = re.compile(
    rf"(?:(?P<sign>{style_v3.SIGN})\s*(?P<money>{_FIGURES})|(?<![{_LETTER}.,/:\-\u2013])(?P<bare>{_FIGURES}))"
    r"(?!\d)",
    re.I,
)
_HIGH = re.compile(
    rf"{_LINK}(?:(?P<sign>{style_v3.SIGN})\s*)?(?P<high>{_FIGURES})(?!\d|[-\u2013/:.,]\d)", re.I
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

    kind: str  # "amount", "quantity", "time", "date" or "year" ("2026-27")
    low: str  # the two values in full: "₹1-2 lakh" is 100000 and 200000
    high: str
    start: int
    low_end: int
    high_start: int
    figures: tuple[int, int]  # the second number's figures, minutes included
    end: int  # after the magnitude, currency or percent of the second number
    sign: str = ""  # the currency as written before a number
    own_scale: bool = False  # the first number does not share the second one's magnitude word
    known: bool = True  # hours: the text says which half of the day
    size: int = 1  # the magnitude that both numbers share: "₹1-2 lakh" is 100000
    own_month: bool = False  # days: the first has a month of its own


def _is_dash(link: str) -> bool:
    """A hyphen or dash joins the two values, not a word for "to"."""
    return "-" in link or "\u2013" in link


def _value(figures: str) -> Decimal:
    return Decimal(style_v3.ascii_digits(figures).replace(",", ""))


# The first "kg" of "5 kg-10 kg", but not the "th" of "5th-7th floor".
_OWN_UNIT = re.compile(rf"\s*(?P<unit>(?!(?:st|nd|rd|th)-)[{_LETTER}]{{2,}})(?={_DASH}\d)")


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
_ALONE = rf"(?<![{_LETTER}.,/:\-\u2013])"
_AMPM = r"\s*[ap]\.?\s?m(?![A-Za-z])\.?"
_YEARS = re.compile(
    rf"{_ALONE}(?P<low>(?:19|20)\d\d)[-\u2013](?P<high>(?:19|20)\d\d|\d\d)(?![{_LETTER}%]|[-\u2013/:.,]\d)"
)


@lru_cache
def _hours_pattern(lang: str) -> re.Pattern:
    parts = " ".join(style_v3._PART_WORDS.get(lang, ()))
    mid = rf"(?P<mid>{style_v3._pattern(parts)}\s+)?" if parts else "(?P<mid>(?!))?"
    return re.compile(
        rf"{_ALONE}(?P<low>\d{{1,2}})(?:(?P<dot>[:.])(?P<low_min>\d\d))?(?P<half>{_AMPM})?"
        rf"(?P<clock>{style_v3.CLOCK_AFTER.pattern})?(?P<link>{_LINK}){mid}"
        r"(?P<high>\d{1,2})(?:(?P<dot2>[:.])(?P<high_min>\d\d))?(?!\d|[-\u2013/:.,]\d)",
        re.I,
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


def _is_marked(m: re.Match, text: str, language: str, clock_after: bool) -> bool:
    """Whether two numbers with a dash or "to" between them are times. `clock_after`: AM, PM or a clock word
    follows. The weaker cues are minutes after a colon and, in "शाम 5-7", a part of the day."""
    dash = _is_dash(m["link"])
    if clock_after:  # "OTP 10-12 बजे" too; but "सेक्टर 5 से 7 बजे" is "from sector 5 at 7"
        return dash or not _LABEL.search(text[: m.start()])
    if _LABEL.search(text[: m.start()]) or "." in (m["dot"], m["dot2"]):
        return False
    after = text[m.end() :]
    if language[:2] == "en" and style_v3.part_beside("", after, language)[0] is not None:
        return True
    if m["dot2"]:
        return True
    if not dash or _is_counted(text, m.start(), m.end()):  # "10:30 से 2 घंटे", "रात 2-3 लोग"
        return False
    said = m["mid"] or language[:2] != "en" and style_v3.part_beside(text[: m.start()], "", language)[1]
    return bool(m["dot"] or said)


def _hours(text: str, language: str) -> list[Range]:
    """"10-12 बजे", "10:30-11:30 AM", "शाम 5-7 बजे", "11 AM-2 PM", "सुबह 11-दोपहर 2 बजे". One half of the day
    settles the other: the times are less than twelve hours apart."""
    out = []
    for m in _hours_pattern(spoken.lang_code(language)).finditer(text):
        before, after = text[: m.start()], text[m.end() :]
        if m["clock"] and not _is_dash(m["link"]):
            continue  # "10 बजे से 12 बजे": both are said in full, as written
        half = style_v3._AMPM_AFTER.match(after)
        clock = style_v3.CLOCK_AFTER.match(after[half.end() if half else 0 :])
        if not _is_marked(m, text, language, bool(half or clock or style_v3.CLOCK_BENT.match(after))):
            continue
        ahead_part, ahead, _ = style_v3.part_beside(before, "", language)
        after_part, _, _ = style_v3.part_beside("", after[clock.end() if clock else 0 :], language)
        if m["mid"]:
            after_part = style_v3.part_beside(m["mid"], "", language)[0]
        (low, low_min), (high, high_min) = (
            (int(style_v3.ascii_digits(m[k])), int(style_v3.ascii_digits(m[f"{k}_min"] or "0")))
            for k in ("low", "high")
        )
        if max(low, high) > 23 or max(low_min, high_min) > 59:
            continue
        low_half = m["half"].strip()[0] if m["half"] else None
        first = second = None
        if low_half or ahead_part is not None:
            first = style_v3.to_24h(low, low_half, ahead_part)
        if half or after_part is not None:
            second = style_v3.to_24h(high, half["half"] if half else None, after_part)
        if max(low, high) > 12 or 0 in (low, high):  # 24-hour times
            first = low if first is None else first
            if second is None:
                second = high + 12 if low > 12 and low - 12 <= high < 12 else high  # "13:30-2:30"
            if first > second and not (m["dot"] and m["dot2"]):  # "22:00-06:00" runs past midnight
                continue
        elif first is None and second is not None:
            apart = (second * 60 + high_min - low * 60 - low_min) % 720 or 720
            first = (second * 60 + high_min - apart) // 60 % 24
        elif second is None and first is not None:
            apart = (high * 60 + high_min - first * 60 - low_min) % 720 or 720
            second = (first * 60 + low_min + apart) // 60 % 24
        same = (low, low_min) == (high, high_min)
        if same and (first == second or not (m["half"] and half)):
            continue
        known = first is not None
        hours = (first, second) if known else (low, high)
        values = (f"{h:02d}:{n:02d}" for h, n in zip(hours, (low_min, high_min), strict=True))
        end = m.end() + style_v3.time_beside("", after, language, link=False)[1]
        high_start = m.start("mid") if m["mid"] else m.start("high")
        figures = m.start("high"), m.end()
        out.append(
            Range("time", *values, m.start() - ahead, m.start("link"), high_start, figures, end, known=known)
        )
    return out


def _days(text: str, lang: str) -> list[Range]:
    """"10-12 January 2027", "10 to 12 January" and "January 10-12"."""
    months, day = month_words(lang), r"\d{1,2}(?:st|nd|rd|th)?"
    name = "|".join(sorted(map(re.escape, months), key=len, reverse=True))
    end = rf"(?![{_LETTER}])"
    pair, year = rf"(?P<low>{day})(?P<link>{_LINK})(?P<high>{day})", r"(?:,?\s+(?P<year>\d{4})(?!\d|[.,]\d))?"
    out = []
    for pattern in (rf"{_ALONE}{pair}\s+(?P<month>{name}){end}{year}",
                    rf"(?<![{_LETTER}])(?P<month>{name})\s+{pair}(?![{_LETTER}/:\-\u2013]){year}"):
        for m in re.finditer(pattern, text):
            low, high = (int(re.match(r"\d+", style_v3.ascii_digits(m[k]))[0]) for k in ("low", "high"))
            if not _is_dash(m["link"]) and _LABEL.search(text[: m.start()]):
                continue  # "room 5 to 12 January"
            if 1 <= low < high <= 31:
                values = (f"{int(m['year'] or 0):04d}-{months[m['month']]:02d}-{d:02d}" for d in (low, high))
                out.append(Range("date", *values, m.start(), m.end("low"), m.start("high"), m.span("high"),
                                 m.end()))  # fmt: skip
    return out


@lru_cache
def _whole_dates_pattern(lang: str) -> re.Pattern:
    """Two dates, each with its own month, and a dash between them: named, in figures, or two bare months."""
    name = "(?:" + "|".join(sorted(map(re.escape, month_words(lang)), key=len, reverse=True)) + ")"
    end, day = rf"(?![{_LETTER}])", r"\d{1,2}(?:st|nd|rd|th)?"
    year = r"(?:,?\s+\d{4}(?!\d|[.,]\d))?"
    named = rf"(?:{day}\s+{name}{end}{year}|{name}\s+{day}(?!\d){year})"
    figures = "|".join(
        rf"\d{{4}}{s}\d{{1,2}}{s}\d{{1,2}}|\d{{1,2}}{s}\d{{1,2}}{s}\d{{4}}" for s in ("/", r"\.", "-")
    )
    return re.compile(
        rf"{_ALONE}(?:(?P<low>{named}){_DASH}(?P<high>{named})(?![{_LETTER}\d]|[/:]\d)"
        rf"|(?P<low2>{figures}){_DASH}(?P<high2>{figures})(?!\d|[/.\-]\d)"
        rf"|(?P<low3>{name}{year}){_DASH}(?P<high3>{name}{end}{year}))"
    )


def _named_date(text: str, months: dict[str, int]) -> str:
    """"27 December 2026", "December 27", "January 2027" and "January" as a canonical date."""
    month = next(w for w in re.findall(rf"[{_LETTER}]+", text) if w in months)
    figures = re.findall(r"\d+", style_v3.ascii_digits(text))
    day = next((int(n) for n in figures if len(n) < 3), 0)
    year = next((int(n) for n in figures if len(n) == 4), 0)
    return f"{year:04d}-{months[month]:02d}-{day:02d}"


def _whole_dates(text: str, language: str, date_order: str | None) -> list[Range]:
    """"27 December-2 January", "27/12/2026-02/01/2027", "January-March 2027"."""
    lang, out = spoken.lang_code(language), []
    for m in _whole_dates_pattern(lang).finditer(text):
        n = next(n for n in ("", "2", "3") if m[f"low{n}"])
        ends = m[f"low{n}"], m[f"high{n}"]
        if n == "2":
            values = [style_v3.read_date(d, language, date_order) for d in ends]
        else:
            values = [_named_date(d, month_words(lang)) for d in ends]
        if all(v and int(v[-2:]) <= 31 for v in values) and values[0] != values[1]:
            high = m.span(f"high{n}")
            out.append(Range("date", *values, m.start(), m.end(f"low{n}"), high[0], high, m.end(),
                             own_month=True))  # fmt: skip
    return out


def _years(text: str) -> list[Range]:
    """"2026-27" and "2026-2027", where they count nothing."""
    out = []
    for m in _YEARS.finditer(text):
        low, high = (style_v3.ascii_digits(m[k]) for k in ("low", "high"))
        money = style_v3.kind_of("quantity", "", text[: m.start()], text[m.end() :], "en-IN") == "amount"
        if int(high) <= int(low[-len(high) :]) or money or _LABEL.search(text[: m.start()]):
            continue
        if style_v3.scale_at(text[m.end() :], "en")[0]:
            continue
        # "2026-27 budget" is a financial year; "1950-60 calories" may be anything
        if len(high) == 4 or (int(low) + 1) % 100 != int(high):
            if _is_counted(text, m.start(), m.end()):
                continue
        second = m.span("high")
        out.append(Range("year", low, high, m.start(), m.end("low"), second[0], second, m.end()))
    return out


def find_ranges(text: str, language: str, date_order: str | None = None) -> list[Range]:
    """Every range in the text, none overlapping another, times and dates first."""
    out: list[Range] = []
    lang = spoken.lang_code(language)
    dated = [*_whole_dates(text, language, date_order), *_days(text, lang)]
    for r in [*_hours(text, language), *dated, *_numbers(text, lang), *_years(text)]:
        if all(r.end <= o.start or r.start >= o.end for o in out):
            out.append(r)
    return sorted(out, key=lambda r: r.start)


def _numbers(text: str, lang: str) -> list[Range]:
    out, pos = [], 0
    while first := _LOW.search(text, pos):
        pos = first.end()
        low_size, low_end, low_money, low_percent = _units_after(text, first.end(), lang)
        unit = _OWN_UNIT.match(text[low_end:]) if not (low_money or low_percent or first["sign"]) else None
        low_end += unit.end() if unit else 0
        second = _HIGH.match(text[low_end:])
        if not second:
            continue
        dash = _is_dash(second[0].strip()[0])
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
        if unit:  # "5 kg-10 kg", not "5 kg-10 bags"
            again = re.match(rf"\s*{re.escape(unit['unit'])}(?![{_LETTER}])", text[end:], re.I)
            if not dash or money or percent or not again:
                continue
        elif not dash:  # "10 to 12 people" is said right number by number; money is not
            sure = second["sign"] or size_money or shared
            near = high <= 10 * low and size == 1 and not _is_counted(text, first.start(), b)
            if not money or not (sure or near):  # "Pay ₹500 to 700 people", "₹5,000 to 48215507"
                continue
        elif not (money or percent or size > 1 or _is_counted(text, first.start(), b)):
            continue
        high_start = low_end + second.start("sign" if second["sign"] else "high")
        out.append(Range(
            "amount" if money else "quantity", style_v3._plain(low), style_v3._plain(high), first.start(),
            low_end, high_start, (a, b), end,
            first["sign"] or second["sign"] or "",
            not shared,
            size=size if shared else 1,
        ))  # fmt: skip
        pos = end
    return out


def _without_scale(low: str, high: str, size: int, lang: str) -> str:
    """The magnitude that both share is left to the second number: "one" for "one lakh" before "two lakh", but
    not before "one crore twenty lakh"."""
    names = {1000: "thousand", 10**5: "lakh", 10**7: "crore", 10**6: "million", 10**9: "billion"}
    words = {n: spoken.WORDS[lang].get(name, name) for n, name in names.items()}
    written = words.get(size) or (f"{words.get(size // 10**7)} {words[10**7]}" if size > 10**7 else "")
    for tail in (written, words[10**7], words[10**6], words[10**9]):  # "₹100-150 lakh" is said in crores
        heads = [said.removesuffix(f" {tail}") for said in (low, high) if said.endswith(f" {tail}")]
        # "डेढ़ हज़ार से ढाई हज़ार करोड़": thousands of crores are a count like any other
        inside = {tail} if tail == words[10**7] else set(words.values())
        if len(heads) == 2 and not any(inside & set(head.split()) for head in heads):
            break
    else:
        return low
    return f"{heads[0]}s" if heads[0].endswith("three quarter") else heads[0]


def _say_hours(
    r: Range, text: str, language: str, options: Options, values: tuple[str, str] | None
) -> tuple[str, str]:
    """"शाम पाँच", "सात बजे"; "ten thirty", "eleven thirty in the morning". `values` are the application's own,
    which may know the half of the day where the text does not. No "at" is added to a range of times."""
    lang = spoken.lang_code(language)
    written, known = (r.low, r.high), r.known
    if not known and values and options.part_of_day == "value":
        written, known = values, True
    parts = [spoken.day_part(int(v[:2]), language, "v3") if known else "" for v in written]
    after = text[r.figures[1] :]
    bent = lang != "en" and style_v3.CLOCK_BENT.match(after) and not style_v3.CLOCK_AFTER.match(after)
    beside = after if bent else ""  # "वाजेपर्यंत" stays in the text
    low, high = (style_v3.time_forms(v, language, options, False, beside)[0] for v in written)
    if lang == "en":
        if parts[0] == parts[1] or style_v3.part_beside(text[: r.start], "", language)[0] is not None:
            parts[0] = ""  # said once, at the end, or by the text itself: "tonight 9-11 PM"
        high = high.removesuffix(f" {CLOCK}") if parts[1] else high
        return f"{low.removesuffix(f' {CLOCK}')} {parts[0]}".strip(), f"{high} {parts[1]}".strip()
    if parts[0] == parts[1]:
        parts[1] = ""
    at = f" {spoken._CLOCK[lang][5]}"
    if high.endswith(at) or lang == "mr":  # "दहा ते अकरा वाजून तीस मिनिटे"
        low = low.removesuffix(at)
    if lang == "gu":  # before થી: વાગ્યા, મિનિટ
        low = re.sub("વાગ્યે$", "વાગ્યા", re.sub("મિનિટે$", "મિનિટ", low))
    return f"{parts[0]} {low}".strip(), f"{parts[1]} {high}".strip()


def say(
    r: Range, text: str, language: str, options: Options = DEFAULT, running: bool = True,
    values: tuple[str, str] | None = None,
) -> tuple[list[str], style_v3.Form, int]:
    """(ways to say the first number, the second with the unit, where what they say ends in the text).
    `values` are the two that an application marked.

    Where the text writes the magnitude once, the first number has two ways: "one", and in full, "one lakh".
    """
    lang = spoken.lang_code(language)
    a, b = r.figures
    after = text[b:]
    if r.kind == "time":
        low, high = _say_hours(r, text, language, options, values)
        return [low], style_v3.Form(high, []), r.end + style_v3.time_beside("", text[r.end :], language)[1]
    if r.kind == "date" and r.own_month:
        low, high = (spoken.date(v, language) for v in values or (r.low, r.high))
        return [low], style_v3.Form(high, []), r.end
    if r.kind == "date":
        day = int(r.low[-2:])
        low = spoken.EN_ORDINALS[day - 1] if lang == "en" else spoken.TABLES[lang][day]
        return [low], style_v3.Form(spoken.date(r.high, language), []), r.end
    if r.kind == "year":  # "twenty twenty six to twenty seven"
        low, high = (spoken.cardinal(int(v), language, year=len(v) == 4) for v in (r.low, r.high))
        return [low], style_v3.Form(high, []), r.end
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
    short = ways[0] if r.own_scale else _without_scale(*ways, r.size, lang)
    return list(dict.fromkeys([short, ways[0]])), second, end


def _amount_form(
    value: str, language: str, surface: str, sign: str, after: str, options: Options, running: bool
) -> style_v3.Form:
    if running:
        return style_v3.Form(style_v3.running("amount", value, language, surface, sign, after, options), [])
    return style_v3.forms("amount", value, language, surface, sign, after, options)[0]

